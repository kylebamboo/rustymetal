//! End-to-end test for a Qwen3 GGUF with YaRN RoPE scaling (Ternary-Bonsai-1.7B-Q2_0_g64 shape):
//! 1. `qwen3.rope.scaling.type = "yarn"`, `factor = 4.0`, `original_context_length = 8192`
//!    (no beta keys: defaults 32/1), `rope.freq_base = 1e6`, `q_norm`/`k_norm`, tied embeddings
//!    load and resolve to `Scaling::Yarn` with `attention_factor == yarn_mscale(4.0, 1.0)`.
//! 2. Positions past L0 = 8192 (a windowed cache keeps the attention cost bounded while
//!    `KvCache::len` still advances through the whole prompt): 0-ULP GPU == CPU prefill and
//!    decode, plus `ExecMode::Fast` parity.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustymetal::gguf::{Arch, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::rope::Scaling;
use rustymetal::{Device, ExecMode, Result};

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rand_f32(r: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + r.uniform(-scale, scale)).collect()
}

fn build_synthetic_qwen3_bonsai_gguf() -> Result<Vec<u8>> {
    let mut r = Rng::new(35129);
    // Compact GQA (2:1, like Bonsai's 16:8): 2 Q heads, 1 KV head, head_dim 32, hidden 64.
    let (vocab, d, h, h_kv, hd, ff, n_layers) = (96usize, 64usize, 2usize, 1usize, 32usize, 64usize, 2usize);

    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(n_layers as u32)),
        ("qwen3.context_length".into(), Value::U32(32768)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(ff as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(h as u32)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(h_kv as u32)),
        ("qwen3.attention.key_length".into(), Value::U32(hd as u32)),
        ("qwen3.attention.value_length".into(), Value::U32(hd as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("qwen3.rope.scaling.type".into(), Value::String("yarn".into())),
        ("qwen3.rope.scaling.factor".into(), Value::F32(4.0)),
        ("qwen3.rope.scaling.original_context_length".into(), Value::U32(8192)),
    ];

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let data = rand_f32(&mut r, n, scale, center);
        let mut dims = shape.to_vec();
        dims.reverse();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        blobs.push(f32_bytes(&data));
    };

    add("token_embd.weight".into(), &[vocab, d], 0.25, 0.0);
    add("output_norm.weight".into(), &[d], 0.1, 1.0);
    // tied embeddings (no output.weight), as in Ternary-Bonsai
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.attn_q.weight"), &[h * hd, d], 0.12, 0.0);
        add(format!("{p}.attn_k.weight"), &[h_kv * hd, d], 0.12, 0.0);
        add(format!("{p}.attn_v.weight"), &[h_kv * hd, d], 0.12, 0.0);
        add(format!("{p}.attn_output.weight"), &[d, h * hd], 0.12, 0.0);
        add(format!("{p}.attn_q_norm.weight"), &[hd], 0.3, 1.0);
        add(format!("{p}.attn_k_norm.weight"), &[hd], 0.3, 1.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.ffn_gate.weight"), &[ff, d], 0.12, 0.0);
        add(format!("{p}.ffn_up.weight"), &[ff, d], 0.12, 0.0);
        add(format!("{p}.ffn_down.weight"), &[d, ff], 0.12, 0.0);
    }

    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(buf)
}

#[test]
fn qwen3_yarn_bonsai_long_context_end_to_end() -> Result<()> {
    assert_eq!(Arch::check_supported("qwen3")?, Arch::Qwen3);

    let bytes = build_synthetic_qwen3_bonsai_gguf()?;
    let path = TmpPath::new("rustymetal_test", "qwen3_bonsai_yarn.gguf");
    std::fs::write(&path, &bytes).map_err(|e| rustymetal::Error::Io(format!("write temp gguf: {e}")))?;

    let g_gpu = Gguf::open(&path, Device::Gpu)?;
    let g_cpu = Gguf::open(&path, Device::Cpu)?;
    let mc = g_gpu.model_config()?;
    assert_eq!(
        (mc.rope_scaling.kind.as_deref(), mc.rope_scaling.factor, mc.rope_scaling.original_context_length),
        (Some("yarn"), Some(4.0), Some(8192))
    );
    assert_eq!((mc.rope_scaling.yarn_beta_fast, mc.rope_scaling.yarn_beta_slow), (None, None));

    let m_gpu = g_gpu.load_model()?;
    let m_cpu = g_cpu.load_model()?;
    let _ = std::fs::remove_file(&path);

    // Resolved scaling: factor 4 from 8192, beta defaults 32/1, truncate, attention_factor = yarn_mscale(4, 1)
    match m_gpu.config.rope_scaling {
        Scaling::Yarn { factor, original_max_position_embeddings, beta_fast, beta_slow, truncate, attention_factor } => {
            assert_eq!(factor.to_bits(), 4.0f64.to_bits());
            assert_eq!(original_max_position_embeddings.to_bits(), 8192.0f64.to_bits());
            assert_eq!(beta_fast.to_bits(), 32.0f64.to_bits());
            assert_eq!(beta_slow.to_bits(), 1.0f64.to_bits());
            assert!(truncate);
            assert_eq!(attention_factor.to_bits(), reference::rope::yarn_mscale(4.0, 1.0).to_bits());
        }
        ref other => panic!("expected Scaling::Yarn, got {other:?}"),
    }
    assert_eq!(m_gpu.config.rope_scaling, m_cpu.config.rope_scaling);

    // Windowed cache bounds attention cost; cache.len() still advances through every position, so a
    // 8200-token prompt (last chunk of 8: a non-multiple edge) reads the YaRN tables past L0 = 8192.
    let kv = KvCacheConfig { window: Some(64), prefill_chunk: Some(64), ..Default::default() };
    let prompt: Vec<u32> = (0..8200u32).map(|i| (i * 7 + 3) % 96).collect();
    let mut c_gpu = m_gpu.new_cache_with(kv)?;
    let mut c_cpu = m_cpu.new_cache_with(kv)?;
    let y_gpu = m_gpu.forward(&prompt, &mut c_gpu, true)?;
    let y_cpu = m_cpu.forward(&prompt, &mut c_cpu, true)?;
    assert_eq!(c_gpu.len(), 8200);
    assert_eq!(y_gpu.to_bits()?, y_cpu.to_bits()?, "Qwen3 YaRN prefill (position 8199) GPU != CPU");
    for v in y_gpu.to_vec()? {
        assert!(v.is_finite(), "Qwen3 YaRN prefill logits must be finite");
    }

    // Decode at positions 8200 and 8201, beyond L0 = 8192
    let d_gpu = m_gpu.forward(&[42], &mut c_gpu, true)?;
    let d_cpu = m_cpu.forward(&[42], &mut c_cpu, true)?;
    assert_eq!((c_gpu.len(), c_cpu.len()), (8201, 8201));
    assert_eq!(d_gpu.to_bits()?, d_cpu.to_bits()?, "Qwen3 YaRN decode (position 8200) GPU != CPU");
    let e_gpu = m_gpu.forward(&[7], &mut c_gpu, true)?;
    let e_cpu = m_cpu.forward(&[7], &mut c_cpu, true)?;
    assert_eq!((c_gpu.len(), c_cpu.len()), (8202, 8202));
    assert_eq!(e_gpu.to_bits()?, e_cpu.to_bits()?, "Qwen3 YaRN decode (position 8201) GPU != CPU");
    for v in d_gpu.to_vec()?.into_iter().chain(e_gpu.to_vec()?) {
        assert!(v.is_finite(), "Qwen3 YaRN decode logits must be finite");
    }

    // ExecMode::Fast parity vs ExecMode::Exact
    let mut m_fast = m_gpu;
    m_fast.exec_mode = ExecMode::Fast;
    let mut c_fast = m_fast.new_cache_with(kv)?;
    let _ = m_fast.forward(&prompt, &mut c_fast, true)?;
    let d_fast = m_fast.forward(&[42], &mut c_fast, true)?;
    let max_diff = d_gpu
        .to_vec()?
        .iter()
        .zip(d_fast.to_vec()?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-3, "Qwen3 YaRN ExecMode::Fast vs Exact max diff {max_diff}");
    Ok(())
}
