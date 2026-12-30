//! Raw-bit (`to_bits()`) GPU + CPU special-value parity tests for `paged-kv-llama4-dense`:
//! (a) 2-token global Exact append with zero Q/K and `V = [finite, +Inf]` (`C > 0` NoPE global and
//!     `C == 0` pooled) asserting canonical NaN (`0x7fc0_0000`) parity against contiguous `forward`;
//! (b) Mixed-dtype iRoPE (`F32 -> BF16/F16`, `need < C`, `need == C`, `need > C`) and `C == 0`
//!     `Flash` with `-0.0`, `+0.0`, subnormals, `±Inf`, and `NaN` at the KV cast boundary;
//! (c) Ragged batch NoPE temperature floor with one slot at `F - 1` (proving skipped multiply) and
//!     one slot at `F`.

use super::paged_llama4::assert_llama4_planes_0ulp;
use super::{TmpPath, det_vec};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, PagedKvPool};
use rustymetal::{AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::path::Path;

#[derive(Clone, Copy)]
pub(super) struct L4FixtureSpec {
    pub(super) layers: usize,
    pub(super) hd: usize,
    pub(super) chunk_size: usize,
    pub(super) temp_floor: usize,
    pub(super) has_moe: bool,
    pub(super) num_experts: usize,
    pub(super) has_rope_freqs: bool,
    pub(super) weight_ty: GgmlType,
}

impl Default for L4FixtureSpec {
    fn default() -> Self {
        Self {
            layers: 4,
            hd: 64,
            chunk_size: 4,
            temp_floor: 6,
            has_moe: false,
            num_experts: 0,
            has_rope_freqs: true,
            weight_ty: GgmlType::F32,
        }
    }
}

fn encode_tensor(ty: GgmlType, vals: &[f32], cols: usize) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        GgmlType::F16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::F16.store(v) as u16).to_le_bytes())
            .collect(),
        other => rustymetal::gguf_quantize::encode(other, vals, cols, 1, None).unwrap(),
    }
}

pub(super) fn write_llama4_gguf(path: &Path, spec: L4FixtureSpec) -> Result<()> {
    let (h, hkv, vocab) = (4usize, 2usize, 64usize);
    let d = h * spec.hd;
    let ff = d;
    let exp_ff = d;
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), Value::U32(spec.layers as u32)),
        ("llama4.context_length".into(), Value::U32(4096)),
        ("llama4.embedding_length".into(), Value::U32(d as u32)),
        ("llama4.feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.attention.head_count".into(), Value::U32(h as u32)),
        ("llama4.attention.head_count_kv".into(), Value::U32(hkv as u32)),
        ("llama4.attention.key_length".into(), Value::U32(spec.hd as u32)),
        ("llama4.attention.value_length".into(), Value::U32(spec.hd as u32)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), Value::U32(spec.chunk_size as u32)),
        ("llama4.attention.temperature_floor_scale".into(), Value::U32(spec.temp_floor as u32)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), Value::U32(spec.hd as u32)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), Value::U32(spec.num_experts.max(4) as u32)),
        ("llama4.expert_used_count".into(), Value::U32(1)),
        ("llama4.expert_feed_forward_length".into(), Value::U32(exp_ff as u32)),
        ("llama4.interleave_moe_layer_step".into(), Value::U32(1)),
        ("llama4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String((0..vocab).map(|i| format!("t{i}")).collect())),
        ),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; vocab]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut seed = 0x4c34_5041_4745u64;
    if spec.has_rope_freqs {
        let rf: Vec<f32> = (0..spec.hd / 2)
            .map(|j| if j < spec.hd / 4 { 1.0 } else { 4.0 })
            .collect();
        blobs.push(encode_tensor(GgmlType::F32, &rf, spec.hd / 2));
        specs.push(TensorSpec { name: "rope_freqs.weight".into(), ty: GgmlType::F32, dims: vec![spec.hd / 2] });
    }
    let mut push = |name: String, dims: Vec<usize>, ty: GgmlType, scale: f32, center: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let vals: Vec<f32> = det_vec(seed, n, scale).into_iter().map(|v| v + center).collect();
        let cols = dims[0];
        blobs.push(encode_tensor(ty, &vals, cols));
        specs.push(TensorSpec { name, ty, dims });
    };
    let wty = spec.weight_ty;
    push("token_embd.weight".into(), vec![d, vocab], wty, 0.35, 0.0);
    push("output_norm.weight".into(), vec![d], GgmlType::F32, 0.2, 1.0);
    push("output.weight".into(), vec![d, vocab], wty, 0.25, 0.0);
    for i in 0..spec.layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        push(p("attn_norm.weight"), vec![d], GgmlType::F32, 0.2, 1.0);
        push(p("attn_q.weight"), vec![d, h * spec.hd], wty, 0.2, 0.0);
        push(p("attn_k.weight"), vec![d, hkv * spec.hd], wty, 0.2, 0.0);
        push(p("attn_v.weight"), vec![d, hkv * spec.hd], wty, 0.2, 0.0);
        push(p("attn_output.weight"), vec![h * spec.hd, d], wty, 0.15, 0.0);
        push(p("ffn_norm.weight"), vec![d], GgmlType::F32, 0.2, 1.0);
        if spec.has_moe {
            push(p("ffn_gate_inp.weight"), vec![d, spec.num_experts], GgmlType::F32, 0.3, 0.0);
            push(p("ffn_gate_exps.weight"), vec![d, exp_ff, spec.num_experts], wty, 0.2, 0.0);
            push(p("ffn_up_exps.weight"), vec![d, exp_ff, spec.num_experts], wty, 0.2, 0.0);
            push(p("ffn_down_exps.weight"), vec![exp_ff, d, spec.num_experts], wty, 0.2, 0.0);
            push(p("ffn_gate_shexp.weight"), vec![d, exp_ff], wty, 0.2, 0.0);
            push(p("ffn_up_shexp.weight"), vec![d, exp_ff], wty, 0.2, 0.0);
            push(p("ffn_down_shexp.weight"), vec![exp_ff, d], wty, 0.2, 0.0);
        } else {
            push(p("ffn_gate.weight"), vec![d, ff], wty, 0.2, 0.0);
            push(p("ffn_up.weight"), vec![d, ff], wty, 0.2, 0.0);
            push(p("ffn_down.weight"), vec![ff, d], wty, 0.2, 0.0);
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn write_custom_llama4_gguf(
    path: &Path,
    layers: usize,
    hd: usize,
    chunk_size: usize,
    temp_floor: usize,
    has_rope_freqs: bool,
    emb: &[f32],
    layer_overrides: &[(usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)],
) -> Result<()> {
    let (h, hkv, vocab) = (4usize, 2usize, 64usize);
    let d = h * hd;
    let ff = d;
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), Value::U32(layers as u32)),
        ("llama4.context_length".into(), Value::U32(4096)),
        ("llama4.embedding_length".into(), Value::U32(d as u32)),
        ("llama4.feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.attention.head_count".into(), Value::U32(h as u32)),
        ("llama4.attention.head_count_kv".into(), Value::U32(hkv as u32)),
        ("llama4.attention.key_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.value_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), Value::U32(chunk_size as u32)),
        ("llama4.attention.temperature_floor_scale".into(), Value::U32(temp_floor as u32)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), Value::U32(hd as u32)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), Value::U32(4)),
        ("llama4.expert_used_count".into(), Value::U32(1)),
        ("llama4.expert_feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.interleave_moe_layer_step".into(), Value::U32(1)),
        ("llama4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String((0..vocab).map(|i| format!("t{i}")).collect())),
        ),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; vocab]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let push_raw = |specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, dims: Vec<usize>, vals: &[f32]| {
        blobs.push(vals.iter().flat_map(|v| v.to_le_bytes()).collect());
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    if has_rope_freqs {
        let rf: Vec<f32> = (0..hd / 2).map(|j| if j < hd / 4 { 1.0 } else { 4.0 }).collect();
        push_raw(&mut specs, &mut blobs, "rope_freqs.weight".into(), vec![hd / 2], &rf);
    }
    push_raw(&mut specs, &mut blobs, "token_embd.weight".into(), vec![d, vocab], emb);
    push_raw(&mut specs, &mut blobs, "output_norm.weight".into(), vec![d], &vec![1.0f32; d]);
    let mut out_w = vec![0.0f32; vocab * d];
    for r in 0..vocab.min(d) {
        out_w[r * d + r] = 1.0;
    }
    push_raw(&mut specs, &mut blobs, "output.weight".into(), vec![d, vocab], &out_w);
    let zeros_q = vec![0.0f32; h * hd * d];
    let zeros_kv = vec![0.0f32; hkv * hd * d];
    let zeros_o = vec![0.0f32; d * h * hd];
    let zeros_ff = vec![0.0f32; d * ff];
    for i in 0..layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        push_raw(&mut specs, &mut blobs, p("attn_norm.weight"), vec![d], &vec![1.0f32; d]);
        if let Some((_, wq, wk, wv, wo, wdn)) = layer_overrides.iter().find(|(li, ..)| *li == i) {
            push_raw(&mut specs, &mut blobs, p("attn_q.weight"), vec![d, h * hd], wq);
            push_raw(&mut specs, &mut blobs, p("attn_k.weight"), vec![d, hkv * hd], wk);
            push_raw(&mut specs, &mut blobs, p("attn_v.weight"), vec![d, hkv * hd], wv);
            push_raw(&mut specs, &mut blobs, p("attn_output.weight"), vec![h * hd, d], wo);
            push_raw(&mut specs, &mut blobs, p("ffn_norm.weight"), vec![d], &vec![1.0f32; d]);
            push_raw(&mut specs, &mut blobs, p("ffn_gate.weight"), vec![d, ff], &zeros_ff);
            push_raw(&mut specs, &mut blobs, p("ffn_up.weight"), vec![d, ff], &zeros_ff);
            push_raw(&mut specs, &mut blobs, p("ffn_down.weight"), vec![ff, d], wdn);
        } else {
            push_raw(&mut specs, &mut blobs, p("attn_q.weight"), vec![d, h * hd], &zeros_q);
            push_raw(&mut specs, &mut blobs, p("attn_k.weight"), vec![d, hkv * hd], &zeros_kv);
            push_raw(&mut specs, &mut blobs, p("attn_v.weight"), vec![d, hkv * hd], &zeros_kv);
            push_raw(&mut specs, &mut blobs, p("attn_output.weight"), vec![h * hd, d], &zeros_o);
            push_raw(&mut specs, &mut blobs, p("ffn_norm.weight"), vec![d], &vec![1.0f32; d]);
            push_raw(&mut specs, &mut blobs, p("ffn_gate.weight"), vec![d, ff], &zeros_ff);
            push_raw(&mut specs, &mut blobs, p("ffn_up.weight"), vec![d, ff], &zeros_ff);
            push_raw(&mut specs, &mut blobs, p("ffn_down.weight"), vec![ff, d], &zeros_ff);
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

#[test]
fn llama4_paged_0ulp_special_values_global_exact_irope_and_temp_floor() -> Result<()> {
    let dir = TmpPath::dir("rmx-l4-special", "cases");
    let (h, hkv, hd, vocab) = (4usize, 2usize, 16usize, 64usize);
    let d = h * hd;
    let q_dim = h * hd;
    let kv_dim = hkv * hd;
    let mut eye_o = vec![0.0f32; d * q_dim];
    for r in 0..d {
        eye_o[r * q_dim + r] = 1.0;
    }

    // (a) 2-token global Exact append with Q = 0, K = 0, V = [finite, +Inf] for C = 4 (NoPE global)
    //     and C = 0 (pooled) on GPU & CPU.
    for chunk_size in [4usize, 0usize] {
        let path = dir.join(format!("l4_inf_c{chunk_size}.gguf"));
        let layers = if chunk_size == 0 { 1 } else { 4 };
        let glo_layer = layers - 1;
        let mut emb = vec![0.0f32; vocab * d];
        emb[0] = 1.0;
        emb[d + 1] = 1.0;
        let wq = vec![0.0f32; q_dim * d];
        let wk = vec![0.0f32; kv_dim * d];
        let mut wv = vec![0.0f32; kv_dim * d];
        wv[0] = 1.0;
        wv[1] = f32::MAX; // token 1 norm-scaled col 1 (~sqrt(d) = 8.0) * f32::MAX = +Inf!
        let wdn = vec![0.0f32; d * d];
        write_custom_llama4_gguf(
            &path,
            layers,
            hd,
            chunk_size,
            6,
            false,
            &emb,
            &[(glo_layer, wq, wk, wv, eye_o.clone(), wdn)],
        )?;
        let mut cpu_ref_logits = None;
        for dev in [Device::Cpu, Device::Gpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.exec_mode = ExecMode::Exact;
            model.attn_impl = AttnImpl::Exact;
            let kv_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
            let mut cache = model.new_cache_with(kv_cfg)?;
            let ref_out = model.forward(&[0, 1], &mut cache, false)?;
            let mut pool = PagedKvPool::for_model(&model, 8, 4, &kv_cfg)?;
            let mut seq = pool.new_seq();
            let paged_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[0, 1]], &[true])?;

            let pl = pool.geometry().layer_to_pool[glo_layer].unwrap();
            let (_pk, pv) = pool.gather_layer(pl, &seq)?;
            let pv_bits = pv.to_bits()?;
            let v0_f = f32::from_bits(pv_bits[0]);
            let v1_f = f32::from_bits(pv_bits[hd]);
            assert!(v0_f.is_finite() && v0_f > 0.0, "expected finite V[0], got {v0_f}");
            assert!(v1_f.is_infinite() && v1_f.is_sign_positive(), "expected +Inf V[1], got {v1_f}");

            let ref_bits = ref_out.to_bits()?;
            let paged_bits = paged_out[0].to_bits()?;
            assert!(
                ref_bits[..vocab].contains(&0x7fc0_0000),
                "contiguous Exact query 0 must produce canonical NaN from fma(0, +Inf, finite)"
            );
            assert_eq!(
                paged_bits, ref_bits,
                "C={chunk_size} {dev:?}: 2-token global Exact +Inf append must match contiguous at 0-ULP"
            );
            if dev == Device::Cpu {
                cpu_ref_logits = Some(paged_bits);
            } else {
                assert_eq!(paged_bits, *cpu_ref_logits.as_ref().unwrap(), "C={chunk_size}: GPU != CPU");
            }
        }
    }

    // (b) Mixed-dtype iRoPE (`need < C`, `need == C`, `need > C`) and `C == 0` Flash with `-0.0`,
    //     `+0.0`, subnormals, `±Inf`, and `NaN` at the KV cast boundary.
    for (chunk_size, attn_impl, store_dt) in [
        (4usize, AttnImpl::Exact, Dtype::BF16),
        (4usize, AttnImpl::Exact, Dtype::F16),
        (0usize, AttnImpl::Flash, Dtype::BF16),
        (0usize, AttnImpl::Flash, Dtype::F16),
    ] {
        let path = dir.join(format!("l4_edge_c{chunk_size}_{store_dt:?}.gguf"));
        let mut emb = vec![0.0f32; vocab * d];
        for tok in 0..6 {
            emb[tok * d + tok] = 1.0;
        }
        let mut wq = vec![0.0f32; q_dim * d];
        let mut wk = vec![0.0f32; kv_dim * d];
        let mut wv = vec![0.0f32; kv_dim * d];
        for r in 0..q_dim {
            wq[r * d + (r % 6)] = 0.25;
        }
        for r in 0..kv_dim {
            wk[r * d + (r % 6)] = if r % 2 == 0 { 0.125 } else { -0.125 };
        }
        // Token 0 -> -1e-10 (F32 normal -> exact -0.0 in F16; negative finite in BF16),
        // token 1 -> +0.0, token 2 -> F16 subnormal (2^-20 * 8 = 2^-17) / BF16 min normal,
        // token 3 -> 0.5, token 4 -> +Inf & -Inf, token 5 -> NaN.
        wv[0] = if store_dt == Dtype::F16 { -1e-10 } else { -f32::MIN_POSITIVE };
        wv[d + 1] = 0.0;
        wv[2 * d + 2] = if store_dt == Dtype::F16 { 1.0 / (1u64 << 20) as f32 } else { f32::MIN_POSITIVE };
        wv[3 * d + 3] = 0.5;
        wv[4 * d + 4] = f32::MAX;
        wv[5 * d + 4] = -f32::MAX;
        wv[6 * d + 5] = f32::NAN;
        let wdn = vec![0.0f32; d * d];
        write_custom_llama4_gguf(
            &path,
            4,
            hd,
            chunk_size,
            6,
            true,
            &emb,
            &[(0, wq, wk, wv, eye_o.clone(), wdn)],
        )?;
        let kv_cfg = KvCacheConfig { store_dtype: Some(store_dt), ..Default::default() };
        let mut cpu_bits_a = None;
        let mut cpu_bits_b = None;
        for dev in [Device::Cpu, Device::Gpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.exec_mode = ExecMode::Exact;
            model.attn_impl = attn_impl;
            let mut cache = model.new_cache_with(kv_cfg)?;
            let mut pool = PagedKvPool::for_model(&model, 16, 4, &kv_cfg)?;
            let mut seq = pool.new_seq();

            // Step 1a: `need == 3 < C` — verify stored `-0.0`, `+0.0`, and subnormal bits in KV!
            let ref_a1 = model.forward(&[0, 1, 2], &mut cache, false)?;
            let pag_a1 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[0, 1, 2]], &[true])?;
            assert_eq!(pag_a1[0].to_bits()?, ref_a1.to_bits()?, "C={chunk_size} {store_dt:?} {dev:?} step A1 logits");
            assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("edge A1 C={chunk_size} {store_dt:?} {dev:?}"))?;
            let v_pre_bits = if chunk_size > 0 {
                seq.irope_chunks()[0].stores().unwrap().1.try_slice(2, 0, 3)?.to_bits()?
            } else {
                pool.gather_layer(0, &seq)?.1.to_bits()?
            };
            let (neg_zero, min_normal) = match store_dt {
                Dtype::BF16 => (0x8000u32, 0x0080u32),
                Dtype::F16 => (0x8000u32, 0x0400u32),
                _ => unreachable!(),
            };
            assert!(v_pre_bits.contains(&0u32), "C={chunk_size} {store_dt:?}: stored V missing +0.0");
            if store_dt == Dtype::F16 {
                assert!(v_pre_bits.contains(&neg_zero), "C={chunk_size} F16: stored V missing -0.0");
                assert!(
                    v_pre_bits.iter().any(|&b| {
                        let mag = b & 0x7fff;
                        mag > 0 && mag < min_normal
                    }),
                    "C={chunk_size} F16: stored V missing subnormal"
                );
            } else {
                // F32 matmul flushes F32/BF16 subnormals per Apple GPU FTZ/DAZ; verify ±tiny normal
                // (`±f32::MIN_POSITIVE * sqrt(64) -> 0x0200 / 0x8200`) survives BF16 KV cast.
                assert!(
                    v_pre_bits.iter().any(|&b| b >= min_normal && b <= 0x0300),
                    "C={chunk_size} BF16: stored V missing tiny positive normal"
                );
                assert!(
                    v_pre_bits.iter().any(|&b| (b & 0x8000) != 0 && (b & 0x7fff) >= min_normal && (b & 0x7fff) <= 0x0300),
                    "C={chunk_size} BF16: stored V missing tiny negative normal"
                );
            }

            // Step 1b: `need == 4 == C` (exact seam close for C=4; Flash continuation for C=0).
            let ref_a = model.forward(&[3], &mut cache, false)?;
            let pag_a = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[3]], &[true])?;
            assert_eq!(pag_a[0].to_bits()?, ref_a.to_bits()?, "C={chunk_size} {store_dt:?} {dev:?} step A logits");
            assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("edge A C={chunk_size} {store_dt:?} {dev:?}"))?;

            // Step 2: `need == 6 > C` (widened seam branch for C=4; continuation for C=0 Flash) with ±Inf & NaN!
            let ref_b = model.forward(&[4, 5], &mut cache, false)?;
            let pag_b = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[4, 5]], &[true])?;
            assert_eq!(pag_b[0].to_bits()?, ref_b.to_bits()?, "C={chunk_size} {store_dt:?} {dev:?} step B logits");
            assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("edge B C={chunk_size} {store_dt:?} {dev:?}"))?;

            let v0_bits = if chunk_size > 0 {
                seq.irope_chunks()[0].stores().unwrap().1.try_slice(2, 0, 2)?.to_bits()?
            } else {
                pool.gather_layer(0, &seq)?.1.to_bits()?
            };
            let (pos_inf, neg_inf, nan_bits) = match store_dt {
                Dtype::BF16 => (0x7f80u32, 0xff80u32, 0x7fc0u32),
                Dtype::F16 => (0x7c00u32, 0xfc00u32, 0x7e00u32),
                _ => unreachable!(),
            };
            assert!(v0_bits.contains(&pos_inf), "C={chunk_size} {store_dt:?}: stored V missing +Inf");
            assert!(v0_bits.contains(&neg_inf), "C={chunk_size} {store_dt:?}: stored V missing -Inf");
            assert!(v0_bits.contains(&nan_bits), "C={chunk_size} {store_dt:?}: stored V missing NaN");

            if dev == Device::Cpu {
                cpu_bits_a = Some(pag_a[0].to_bits()?);
                cpu_bits_b = Some(pag_b[0].to_bits()?);
            } else {
                assert_eq!(pag_a[0].to_bits()?, *cpu_bits_a.as_ref().unwrap(), "step A GPU != CPU");
                assert_eq!(pag_b[0].to_bits()?, *cpu_bits_b.as_ref().unwrap(), "step B GPU != CPU");
            }
        }
    }

    // (c) Ragged batch NoPE temperature floor (`F = 6`): slot 0 ends at `F - 1 = 5`, slot 1 ends
    //     at `F = 6`. With `attn_temp_scale = f32::INFINITY`, computing `1.0 + inf * log_f32(1.0)`
    //     would produce NaN if slot 0's multiply were NOT skipped!
    let path_tf = dir.join("l4_temp_floor_skip.gguf");
    write_llama4_gguf(
        &path_tf,
        L4FixtureSpec {
            layers: 4,
            hd: 16,
            chunk_size: 4,
            temp_floor: 6,
            has_moe: false,
            num_experts: 0,
            has_rope_freqs: true,
            weight_ty: GgmlType::F32,
        },
    )?;
    let kv_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    for attn_temp_scale in [0.1f32, f32::INFINITY] {
        let mut cpu_pair = None;
        for dev in [Device::Cpu, Device::Gpu] {
            let mut model = Gguf::open(&path_tf, dev)?.load_model()?;
            model.exec_mode = ExecMode::Exact;
            model.attn_impl = AttnImpl::Exact;
            model.llama4.as_deref_mut().unwrap().config.attn_temp_scale = attn_temp_scale;

            let mut c0 = model.new_cache_with(kv_cfg)?;
            let mut c1 = model.new_cache_with(kv_cfg)?;
            let _ = model.forward(&[1, 2, 3, 4], &mut c0, true)?;
            let _ = model.forward(&[5, 6, 7, 8, 9], &mut c1, true)?;
            let r0 = model.forward(&[10], &mut c0, true)?; // end = 5 = F - 1 (multiply skipped!)
            let r1 = model.forward(&[11], &mut c1, true)?; // end = 6 = F (multiply applied!)

            let mut pool = PagedKvPool::for_model(&model, 16, 4, &kv_cfg)?;
            let mut s0 = pool.new_seq();
            let mut s1 = pool.new_seq();
            let _ = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut s0, &mut s1],
                &[&[1, 2, 3, 4], &[5, 6, 7, 8, 9]],
                &[false, false],
            )?;
            let out = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut s0, &mut s1],
                &[&[10], &[11]],
                &[false, false],
            )?;
            let b0 = out[0].to_bits()?;
            let b1 = out[1].to_bits()?;
            assert_eq!(b0, r0.to_bits()?, "temp_scale={attn_temp_scale} {dev:?}: slot 0 (F-1) mismatch");
            assert_eq!(b1, r1.to_bits()?, "temp_scale={attn_temp_scale} {dev:?}: slot 1 (F) mismatch");
            assert!(
                b0.iter().all(|&u| f32::from_bits(u).is_finite()),
                "temp_scale={attn_temp_scale} {dev:?}: slot 0 at F-1 must stay finite (skipped multiply!)"
            );
            if attn_temp_scale.is_infinite() {
                assert!(
                    b1.iter().any(|&u| !f32::from_bits(u).is_finite()),
                    "{dev:?}: slot 1 at F must apply temperature scale (non-finite under +Inf scale)"
                );
            }
            if dev == Device::Cpu {
                cpu_pair = Some((b0, b1));
            } else {
                assert_eq!((b0, b1), *cpu_pair.as_ref().unwrap(), "temp_scale={attn_temp_scale}: GPU != CPU");
            }
        }
    }

    // Guard the below-floor NoPE branch against a literal `Q * 1.0` multiply: on GPU, verify via
    // `kernel_trace()` that a slot ending at `F - 1` emits strictly 1 fewer `elementwise Mul`
    // dispatch (1 global NoPE layer) than a slot ending at `F`, both standalone and in a ragged batch.
    {
        let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut model = Gguf::open(&path_tf, Device::Gpu)?.load_model()?;
        model.exec_mode = ExecMode::Exact;
        model.attn_impl = AttnImpl::Exact;
        struct TraceGuard;
        impl Drop for TraceGuard {
            fn drop(&mut self) {
                rustymetal::alloc::set_kernel_trace(false);
                rustymetal::alloc::set_kernel_profile(false);
            }
        }
        let count_muls = |seqs: &mut [&mut rustymetal::kvcache::PagedSeq],
                          toks: &[&[u32]],
                          pool: &mut PagedKvPool|
         -> Result<usize> {
            let _tg = TraceGuard;
            rustymetal::alloc::set_kernel_profile(true);
            rustymetal::alloc::set_kernel_trace(true);
            let _ = rustymetal::alloc::kernel_profile();
            let _ = rustymetal::alloc::kernel_trace();
            let _ = model.forward_batch_tokens_paged(pool, seqs, toks, &vec![false; toks.len()])?;
            let trace = rustymetal::alloc::kernel_trace();
            Ok(trace.iter().filter(|(l, _)| l.contains("Binary:Mul:")).count())
        };
        let mut pool = PagedKvPool::for_model(&model, 32, 4, &kv_cfg)?;
        let (mut sa, mut sb, mut sc, mut sd) = (pool.new_seq(), pool.new_seq(), pool.new_seq(), pool.new_seq());
        let _ = model.forward_batch_tokens_paged(
            &mut pool,
            &mut [&mut sa, &mut sb, &mut sc, &mut sd],
            &[&[1, 2, 3, 4], &[1, 2, 3, 4, 5], &[1, 2, 3, 4], &[1, 2, 3, 4, 5]],
            &[false; 4],
        )?;
        let muls_below = count_muls(&mut [&mut sa], &[&[10]], &mut pool)?; // end = 5 = F - 1 (no NoPE Mul)
        let muls_at = count_muls(&mut [&mut sb], &[&[11]], &mut pool)?;    // end = 6 = F (1 NoPE Mul)
        assert_eq!(
            muls_below + 1,
            muls_at,
            "below-floor slot (F-1) must elide NoPE Mul (not emit Q * 1.0): below={muls_below}, at={muls_at}"
        );
        // Ragged [F-1, F] vs [F, F+1] (advancing both sequences moves ends from [5, 6] to [6, 7]).
        let muls_ragged_mixed = count_muls(&mut [&mut sc, &mut sd], &[&[10], &[11]], &mut pool)?; // ends = [5, 6]
        let muls_ragged_both = count_muls(&mut [&mut sc, &mut sd], &[&[12], &[13]], &mut pool)?;  // ends = [6, 7]
        assert_eq!(
            muls_ragged_mixed + 1,
            muls_ragged_both,
            "ragged [F-1, F] must emit 1 fewer NoPE Mul than [F, F+1]: mixed={muls_ragged_mixed}, both={muls_ragged_both}"
        );
    }
    Ok(())
}
