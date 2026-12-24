#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `ArchId` + 5-axis `ArchCapabilities` integration parity tests and locking tests for the
//! Wave 0 multi-architecture audit fixes (`< 256 MiB`, zero real weights).

use crate::tmp_path::TmpPath;
use reference::gguf::GgufFormat;
use rustymetal::gguf::{Arch, ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nn::{ArchId, DepthKind, KvCacheKind, NativeBatchKind};
use rustymetal::preflight::autotune::ModelByteInventory;
use rustymetal::{Device, Dtype, Error};
use std::fs::File;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn pattern_f32(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut r = reference::rng::Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale) + bias).collect()
}

fn write_header_only_gguf(
    path: &std::path::Path,
    arch: &str,
    extra_meta: Vec<(String, Value)>,
    extra_tensors: Vec<TensorSpec>,
) {
    let (v, d, h, hkv, hd) = (32usize, 64usize, 4usize, 2usize, 16usize);
    let k = |s: &str| format!("{arch}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(4)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(64)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("vocab_size"), Value::U32(v as u32)),
    ];
    for (ek, ev) in extra_meta {
        if let Some((_, dst)) = md.iter_mut().find(|(k, _)| *k == ek) {
            *dst = ev;
        } else {
            md.push((ek, ev));
        }
    }
    let mut specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, v] }];
    specs.extend(extra_tensors);
    let blobs: Vec<Vec<u8>> = specs
        .iter()
        .map(|s| {
            let elems: usize = s.dims.iter().product();
            vec![0u8; elems * 4]
        })
        .collect();
    let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

/// Lock `preflight::autotune::ModelByteInventory` header classification against `nn::ArchId::base_caps`
/// across synthetic GGUF headers (HF configs are covered in `preflight/autotune/tests.rs`;
/// zero `preflight -> nn` production import edges).
#[test]
fn preflight_header_classification_matches_nn_arch_caps() {
    let cases: &[(&str, ArchId, bool, bool)] = &[
        ("llama", ArchId::Standard, false, false),
        ("qwen35moe", ArchId::Qwen35Hybrid, false, true),
        ("deepseek2", ArchId::DeepSeek2, true, false),
        ("glm_loop", ArchId::Glm5, true, false),
        ("nemotron_h_moe", ArchId::NemotronH, false, true),
        ("lfm2moe", ArchId::Lfm2, false, true),
        ("nanbeige", ArchId::Nanbeige, false, false),
        ("gpt-oss", ArchId::GptOss, false, false),
        ("gemma4", ArchId::Gemma4, false, false),
        ("qwen4exp", ArchId::Qwen4, false, true),
    ];
    for &(arch, want_id, is_mla, has_hybrid_kv_zeros) in cases {
        let p = TmpPath::new("rmx-pf-caps", &format!("{arch}.gguf"));
        let mut extra = Vec::new();
        if is_mla {
            extra.push((format!("{arch}.attention.kv_lora_rank"), Value::U32(32)));
        }
        if has_hybrid_kv_zeros {
            extra.push((
                format!("{arch}.attention.head_count_kv"),
                Value::Array(ArrayValue::U32(vec![0, 2, 0, 2])),
            ));
        }
        if arch == "nanbeige" {
            extra.push((format!("{arch}.num_loops"), Value::U32(2)));
        }
        write_header_only_gguf(&p, arch, extra, Vec::new());
        let inv = ModelByteInventory::from_path(&p).unwrap();
        let id = ArchId::from_tag(&inv.model_arch).expect("preflight model_arch must map to ArchId");
        assert_eq!(id, want_id, "arch tag {arch}");
        let caps = id.base_caps();
        assert_eq!(inv.is_mla, caps.kv.bypass_tq4_to_latent, "{arch}: preflight is_mla vs bypass_tq4_to_latent");
        assert_eq!(inv.tq4_kv_bytes_per_token.is_none(), caps.kv.bypass_tq4_to_latent, "{arch}: preflight tq4 bypass");
        if has_hybrid_kv_zeros {
            assert!(inv.num_hybrid_layers > 0 && caps.kv.has_recurrent_state, "{arch}: hybrid state parity");
        } else if !caps.kv.has_recurrent_state {
            assert_eq!(inv.num_hybrid_layers, 0, "{arch}: non-recurrent has 0 hybrid layers");
        }
        if arch == "nanbeige" {
            assert_eq!(inv.num_layers, 8, "nanbeige 4 phys x 2 loops = 8 logical");
            assert_eq!(caps.depth.depth_kind, DepthKind::LoopedFullStack);
        }
    }
}

/// Bug fix #1a: Nanbeige looped stack protects logical layer `2L - 1` (not pass-1 exit `L - 1`),
/// and an empty 0-layer Nanbeige schedule does not underflow `tq4_boundary`.
#[test]
fn nanbeige_tq4_boundary_protects_final_logical_layer() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nanbeige_tiny/model.gguf");
    let mut m = Gguf::open(path, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(m.arch_id(), ArchId::Nanbeige);
    assert_eq!(m.layers.len(), 3);
    assert_eq!(m.cache_layers(), 6);
    let cache = m.new_cache_with(KvCacheConfig::default()).unwrap();
    assert_eq!(cache.tq4_boundary(), (0, 5));

    // Empty schedule (`n == 0`) must not panic on subtraction in `tq4_boundary`.
    m.nanbeige = Some(rustymetal::nanbeige::NanbeigeLoop::new(0, 2, false).unwrap());
    let empty_cache = m.new_cache_with(KvCacheConfig::default()).unwrap();
    assert_eq!(empty_cache.num_layers(), 0);
    assert_eq!(empty_cache.tq4_boundary(), (0, 0));
}

/// Bug fix #1b & #4: Nemotron-H & LFM2 `tq4_boundary` protects actual first/last attention blocks
/// in `nh.layers`, and `moe_geometry()` returns `(num_experts, top_k)` instead of `(1, 1)`.
#[test]
fn nemotron_h_and_lfm2_tq4_boundary_and_moe_geometry() {
    // 1. Nemotron-H MoE with pattern `MAEMA` (Attention at indices 1 and 4, MoE at 2).
    let p_nh = TmpPath::new("rmx-caps-nh", "nh.gguf");
    let (d, h, ps, g, n, k, nh, nkv, hd, e, topk, f, fs, v) = (32, 4, 8, 2, 16, 4, 4, 2, 8, 4, 2, 32, 32, 48);
    let (di, cd) = (h * ps, h * ps + 2 * g * n);
    let pat = "MAEMA";
    let ff: Vec<u32> = pat.chars().map(|c| if c == 'E' { f as u32 } else { 0 }).collect();
    let kv: Vec<u32> = pat.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("nemotron_h_moe".into())),
        ("nemotron_h_moe.block_count".into(), Value::U32(pat.len() as u32)),
        ("nemotron_h_moe.context_length".into(), Value::U32(128)),
        ("nemotron_h_moe.embedding_length".into(), Value::U32(d as u32)),
        ("nemotron_h_moe.feed_forward_length".into(), Value::Array(ArrayValue::U32(ff))),
        ("nemotron_h_moe.attention.head_count".into(), Value::U32(nh as u32)),
        ("nemotron_h_moe.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("nemotron_h_moe.attention.key_length".into(), Value::U32(hd as u32)),
        ("nemotron_h_moe.attention.value_length".into(), Value::U32(hd as u32)),
        ("nemotron_h_moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("nemotron_h_moe.ssm.conv_kernel".into(), Value::U32(k as u32)),
        ("nemotron_h_moe.ssm.state_size".into(), Value::U32(n as u32)),
        ("nemotron_h_moe.ssm.group_count".into(), Value::U32(g as u32)),
        ("nemotron_h_moe.ssm.inner_size".into(), Value::U32(di as u32)),
        ("nemotron_h_moe.ssm.time_step_rank".into(), Value::U32(h as u32)),
        ("nemotron_h_moe.expert_count".into(), Value::U32(e as u32)),
        ("nemotron_h_moe.expert_used_count".into(), Value::U32(topk as u32)),
        ("nemotron_h_moe.expert_feed_forward_length".into(), Value::U32(f as u32)),
        ("nemotron_h_moe.expert_shared_feed_forward_length".into(), Value::U32(fs as u32)),
        ("nemotron_h_moe.expert_weights_norm".into(), Value::Bool(true)),
        ("nemotron_h_moe.expert_weights_scale".into(), Value::F32(2.5)),
        ("nemotron_h_moe.vocab_size".into(), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut seed = 10u64;
    let add = |seed: &mut u64, specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, shape: &[usize], bias: f32| {
        *seed += 1;
        blobs.push(f32_bytes(&pattern_f32(shape.iter().product(), *seed, 0.2, bias)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add(&mut seed, &mut specs, &mut blobs, "token_embd.weight".into(), &[v, d], 0.0);
    add(&mut seed, &mut specs, &mut blobs, "output_norm.weight".into(), &[d], 1.0);
    add(&mut seed, &mut specs, &mut blobs, "output.weight".into(), &[v, d], 0.0);
    for (i, ch) in pat.chars().enumerate() {
        let nm = |s: &str| format!("blk.{i}.{s}");
        add(&mut seed, &mut specs, &mut blobs, nm("attn_norm.weight"), &[d], 1.0);
        match ch {
            'M' => {
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_in.weight"), &[di + cd + h, d], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_conv1d.weight"), &[cd, k], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_conv1d.bias"), &[cd], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_dt.bias"), &[h], -0.5);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_a"), &[h, 1], -1.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_d"), &[h, 1], 1.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_norm.weight"), &[g, di / g], 1.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ssm_out.weight"), &[d, di], 0.0);
            }
            'A' => {
                add(&mut seed, &mut specs, &mut blobs, nm("attn_q.weight"), &[nh * hd, d], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("attn_k.weight"), &[nkv * hd, d], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("attn_v.weight"), &[nkv * hd, d], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("attn_output.weight"), &[d, nh * hd], 0.0);
            }
            _ => {
                add(&mut seed, &mut specs, &mut blobs, nm("ffn_gate_inp.weight"), &[e, d], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("exp_probs_b.bias"), &[e], 0.0);
                for (part, out, inp) in [("up", f, d), ("down", d, f)] {
                    seed += 1;
                    let vals = pattern_f32(e * out * inp, seed, 0.2, 0.0);
                    blobs.push(reference::gguf_quant::quantize(GgufFormat::Q8_0, &vals, None).unwrap());
                    specs.push(TensorSpec { name: nm(&format!("ffn_{part}_exps.weight")), ty: GgmlType::Q8_0, dims: vec![inp, out, e] });
                }
                add(&mut seed, &mut specs, &mut blobs, nm("ffn_up_shexp.weight"), &[fs, d], 0.0);
                add(&mut seed, &mut specs, &mut blobs, nm("ffn_down_shexp.weight"), &[d, fs], 0.0);
            }
        }
    }
    let mut w = GgufWriter::new(File::create(&p_nh).unwrap(), &md, specs).unwrap();
    for b in &blobs { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();

    let nh_model = Gguf::open(&p_nh, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(nh_model.arch_id(), ArchId::NemotronH);
    let nh_caps = nh_model.arch_caps();
    assert_eq!(nh_model.moe_geometry(), (e, topk));
    assert_eq!(nh_caps.ffn.moe_geometry, (e, topk));
    assert!(nh_caps.ffn.has_moe);
    assert!(nh_caps.kv.forces_f32_residual);
    assert_eq!(nh_model.activation_dtype(), Dtype::F32);
    let nh_cache = nh_model.new_cache_with(KvCacheConfig::default()).unwrap();
    assert_eq!(nh_cache.tq4_boundary(), (1, 4));

    // 2. LFM2 MoE with 4 GGUF layers `CACA` -> 8 NhBlocks (Attention at NhBlock indices 2 and 6).
    let p_lfm = TmpPath::new("rmx-caps-lfm2", "lfm2.gguf");
    let (lv, ld, lnh, lnkv, lhd, lk, le, ltopk, lff, lfe) = (32, 32, 4, 2, 8, 3, 6, 2, 32, 32);
    let lpat = "CACA";
    let lkv: Vec<u32> = lpat.chars().map(|c| if c == 'A' { lnkv as u32 } else { 0 }).collect();
    let lmd = vec![
        ("general.architecture".into(), Value::String("lfm2moe".into())),
        ("lfm2moe.block_count".into(), Value::U32(4)),
        ("lfm2moe.context_length".into(), Value::U32(64)),
        ("lfm2moe.embedding_length".into(), Value::U32(ld as u32)),
        ("lfm2moe.feed_forward_length".into(), Value::U32(lff as u32)),
        ("lfm2moe.attention.head_count".into(), Value::U32(lnh as u32)),
        ("lfm2moe.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(lkv))),
        ("lfm2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("lfm2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("lfm2moe.shortconv.l_cache".into(), Value::U32(lk as u32)),
        ("lfm2moe.vocab_size".into(), Value::U32(lv as u32)),
        ("lfm2moe.expert_count".into(), Value::U32(le as u32)),
        ("lfm2moe.expert_used_count".into(), Value::U32(ltopk as u32)),
        ("lfm2moe.expert_feed_forward_length".into(), Value::U32(lfe as u32)),
        ("lfm2moe.leading_dense_block_count".into(), Value::U32(1)),
        ("lfm2moe.expert_gating_func".into(), Value::U32(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..lv).map(|i| format!("t{i}")).collect()))),
    ];
    let mut lspecs = Vec::new();
    let mut lblobs = Vec::new();
    let mut ladd = |name: String, shape: &[usize], bias: f32| {
        seed += 1;
        lblobs.push(f32_bytes(&pattern_f32(shape.iter().product(), seed, 0.2, bias)));
        lspecs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    ladd("token_embd.weight".into(), &[lv, ld], 0.0);
    ladd("token_embd_norm.weight".into(), &[ld], 1.0);
    for (i, ch) in lpat.chars().enumerate() {
        let nm = |s: &str| format!("blk.{i}.{s}");
        ladd(nm("attn_norm.weight"), &[ld], 1.0);
        if ch == 'C' {
            ladd(nm("shortconv.in_proj.weight"), &[3 * ld, ld], 0.0);
            ladd(nm("shortconv.out_proj.weight"), &[ld, ld], 0.0);
            ladd(nm("shortconv.conv.weight"), &[ld, lk], 0.0);
        } else {
            ladd(nm("attn_q.weight"), &[lnh * lhd, ld], 0.0);
            ladd(nm("attn_k.weight"), &[lnkv * lhd, ld], 0.0);
            ladd(nm("attn_v.weight"), &[lnkv * lhd, ld], 0.0);
            ladd(nm("attn_output.weight"), &[ld, lnh * lhd], 0.0);
            ladd(nm("attn_q_norm.weight"), &[lhd], 1.0);
            ladd(nm("attn_k_norm.weight"), &[lhd], 1.0);
        }
        ladd(nm("ffn_norm.weight"), &[ld], 1.0);
        if i == 0 {
            ladd(nm("ffn_gate.weight"), &[lff, ld], 0.0);
            ladd(nm("ffn_up.weight"), &[lff, ld], 0.0);
            ladd(nm("ffn_down.weight"), &[ld, lff], 0.0);
        } else {
            ladd(nm("ffn_gate_inp.weight"), &[le, ld], 0.0);
            ladd(nm("exp_probs_b.bias"), &[le], 0.0);
            ladd(nm("ffn_gate_exps.weight"), &[le, lfe, ld], 0.0);
            ladd(nm("ffn_up_exps.weight"), &[le, lfe, ld], 0.0);
            ladd(nm("ffn_down_exps.weight"), &[le, ld, lfe], 0.0);
        }
    }
    let mut lw = GgufWriter::new(File::create(&p_lfm).unwrap(), &lmd, lspecs).unwrap();
    for b in &lblobs { lw.write_tensor(b).unwrap(); }
    lw.finish().unwrap();

    let lfm_model = Gguf::open(&p_lfm, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(lfm_model.arch_id(), ArchId::Lfm2);
    assert_eq!(lfm_model.moe_geometry(), (le, ltopk));
    assert_eq!(lfm_model.arch_caps().ffn.moe_geometry, (le, ltopk));
    assert_eq!(lfm_model.new_cache_with(KvCacheConfig::default()).unwrap().tq4_boundary(), (2, 6));
}

/// Bug fix #3: `gpt-oss` refuses `--kv-window` / `--kv-quant` fail-early inside `KvCache::for_model`
/// with the verbatim error string before any forward pass runs.
#[test]
fn gpt_oss_for_model_refuses_kv_window_and_quant_fail_early() {
    let p = TmpPath::new("rmx-caps-gptoss", "gpt_oss.gguf");
    let _synth = crate::gpt_oss::write_synth(&p);
    let m = Gguf::open(&p, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(m.arch_id(), ArchId::GptOss);
    assert!(!m.arch_caps().kv.supports_kv_window_and_quant);
    assert_eq!(m.arch_caps().depth.native_batch_decode, NativeBatchKind::FallbackPerSlot);

    let want = "gpt-oss sink attention does not support --kv-window or --kv-quant cache overrides";
    let err_win = m
        .new_cache_with(KvCacheConfig { window: Some(16), ..Default::default() })
        .err()
        .expect("gpt-oss must refuse --kv-window in KvCache::for_model");
    assert!(matches!(err_win, Error::Unsupported(ref msg) if msg == want), "window err: {err_win:?}");

    let err_q = m
        .new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() })
        .err()
        .expect("gpt-oss must refuse --kv-quant in KvCache::for_model");
    assert!(matches!(err_q, Error::Unsupported(ref msg) if msg == want), "quant err: {err_q:?}");
}

/// Bug fix #5: `general.architecture == "deepseek2"` with DSA indexer metadata or tensors promotes
/// to `Arch::Glm5Next` (matching `glm_moe_dsa`), while plain `deepseek2` stays `Arch::DeepSeek2`.
#[test]
fn deepseek2_with_dsa_indexer_promotes_to_glm5next() {
    let base_mla = |arch: &str| {
        vec![
            (format!("{arch}.attention.kv_lora_rank"), Value::U32(32)),
            (format!("{arch}.attention.q_lora_rank"), Value::U32(32)),
            (format!("{arch}.attention.key_length_mla"), Value::U32(32)),
            (format!("{arch}.attention.value_length_mla"), Value::U32(16)),
            (format!("{arch}.rope.dimension_count"), Value::U32(16)),
            (format!("{arch}.expert_count"), Value::U32(4)),
            (format!("{arch}.expert_used_count"), Value::U32(2)),
            (format!("{arch}.expert_feed_forward_length"), Value::U32(32)),
        ]
    };

    // 1. Plain deepseek2 stays Arch::DeepSeek2.
    let p_plain = TmpPath::new("rmx-ds2-plain", "plain.gguf");
    write_header_only_gguf(&p_plain, "deepseek2", base_mla("deepseek2"), Vec::new());
    let mc_plain = Gguf::open(&p_plain, Device::Cpu).unwrap().model_config().unwrap();
    assert_eq!(mc_plain.arch, Arch::DeepSeek2);
    assert!(mc_plain.deepseek2.is_some() && mc_plain.glm5.is_none());

    // 2. deepseek2 + DSA indexer metadata promotes to Arch::Glm5Next (all-DSA, hc_mult == 1, kpool == 1).
    let p_meta = TmpPath::new("rmx-ds2-dsa-meta", "dsa_meta.gguf");
    let mut meta_dsa = base_mla("deepseek2");
    meta_dsa.push(("deepseek2.attention.index_head_count".into(), Value::U32(4)));
    meta_dsa.push(("deepseek2.attention.index_head_dim".into(), Value::U32(32)));
    write_header_only_gguf(&p_meta, "deepseek2", meta_dsa, Vec::new());
    let mc_meta = Gguf::open(&p_meta, Device::Cpu).unwrap().model_config().unwrap();
    assert_eq!(mc_meta.arch, Arch::Glm5Next);
    let g5 = mc_meta.glm5.as_ref().expect("promoted deepseek2+DSA must populate glm5 config");
    assert!(mc_meta.deepseek2.is_none());
    assert_eq!(g5.hc_mult, 1);
    assert_eq!(g5.index_num_heads, 4);
    assert_eq!(g5.index_head_dim, 32);
    assert_eq!(g5.index_kpool, 1, "promoted deepseek2+DSA must default to kpool=1 (DeepSeek V3.2)");
    assert!(g5.layer_types.iter().all(|&k| k == rustymetal::glm5::Glm5LayerKind::Dsa));

    // 2b. glm_moe_dsa without explicit index_kpool preserves GLM5_DEFAULT_INDEX_KPOOL (4).
    let p_glm = TmpPath::new("rmx-glm-dsa-kpool", "glm_dsa.gguf");
    let mut glm_meta = base_mla("glm_moe_dsa");
    glm_meta.push(("glm_moe_dsa.attention.index_head_count".into(), Value::U32(4)));
    glm_meta.push(("glm_moe_dsa.attention.index_head_dim".into(), Value::U32(32)));
    write_header_only_gguf(&p_glm, "glm_moe_dsa", glm_meta, Vec::new());
    let mc_glm = Gguf::open(&p_glm, Device::Cpu).unwrap().model_config().unwrap();
    assert_eq!(mc_glm.glm5.as_ref().unwrap().index_kpool, rustymetal::glm5::GLM5_DEFAULT_INDEX_KPOOL);

    // 3. Complete tensor-only deepseek2 + `.indexer_{q,k,weights}.weight` promotes and infers geometry.
    let p_tensor = TmpPath::new("rmx-ds2-dsa-ten", "dsa_ten.gguf");
    write_header_only_gguf(
        &p_tensor,
        "deepseek2",
        base_mla("deepseek2"),
        vec![
            TensorSpec { name: "blk.0.indexer_q.weight".into(), ty: GgmlType::F32, dims: vec![64, 32] },
            TensorSpec { name: "blk.0.indexer_k.weight".into(), ty: GgmlType::F32, dims: vec![64, 8] },
            TensorSpec { name: "blk.0.indexer_weights.weight".into(), ty: GgmlType::F32, dims: vec![64, 4] },
        ],
    );
    let mc_ten = Gguf::open(&p_tensor, Device::Cpu).unwrap().model_config().unwrap();
    assert_eq!(mc_ten.arch, Arch::Glm5Next);
    let g5_ten = mc_ten.glm5.as_ref().expect("tensor-promoted deepseek2+DSA must populate glm5");
    assert_eq!((g5_ten.index_num_heads, g5_ten.index_head_dim, g5_ten.index_kpool), (4, 8, 1));
    assert_eq!(ArchId::Glm5.base_caps().kv.cache_kind, KvCacheKind::HybridMlaRecurrent);

    // 4. Incomplete tensor-only or explicit-zero index_head_count fails closed with Error::Format.
    let p_incomplete = TmpPath::new("rmx-ds2-dsa-inc", "dsa_inc.gguf");
    write_header_only_gguf(
        &p_incomplete,
        "deepseek2",
        base_mla("deepseek2"),
        vec![TensorSpec { name: "blk.0.indexer_q.weight".into(), ty: GgmlType::F32, dims: vec![64, 32] }],
    );
    assert!(matches!(Gguf::open(&p_incomplete, Device::Cpu).unwrap().model_config(), Err(Error::Format(_))));

    let p_zero = TmpPath::new("rmx-ds2-dsa-zero", "dsa_zero.gguf");
    let mut zero_meta = base_mla("deepseek2");
    zero_meta.push(("deepseek2.attention.index_head_count".into(), Value::U32(0)));
    write_header_only_gguf(&p_zero, "deepseek2", zero_meta, Vec::new());
    assert!(matches!(Gguf::open(&p_zero, Device::Cpu).unwrap().model_config(), Err(Error::Format(_))));
}

/// Tiny full-load regression for promoted `deepseek2`+DSA:
/// 1. Tensor-triggered promotion without head-count/dim/kpool metadata loads an ACTIVE `kpool=1`
///    indexer on every layer and populates `idx_k` (with `idx_pool == None`) during `forward`.
/// 2. Metadata-promoted `deepseek2` missing producer indexer tensors fails explicitly at load with
///    `Error::Format` instead of silently falling back to dense MLA.
/// 3. Individual-token `kpool=1` selection picks a high-scoring token inside a negative-mean
///    4-token pool that `kpool=4` pooling drops.
#[test]
fn promoted_deepseek2_dsa_loads_active_indexer_with_kpool1_and_rejects_incomplete() {
    let write_ds2 = |path: &std::path::Path, extra_meta: Vec<(String, Value)>, include_indexer: bool| {
        let (v, d, h, d_nope, d_r, d_c, d_v, ff, idx_h, idx_d, n_layers) = (32, 16, 2, 4, 4, 8, 4, 16, 2, 8, 2);
        let mut md = vec![
            ("general.architecture".into(), Value::String("deepseek2".into())),
            ("deepseek2.block_count".into(), Value::U32(n_layers as u32)),
            ("deepseek2.context_length".into(), Value::U32(64)),
            ("deepseek2.embedding_length".into(), Value::U32(d as u32)),
            ("deepseek2.feed_forward_length".into(), Value::U32(ff as u32)),
            ("deepseek2.attention.head_count".into(), Value::U32(h as u32)),
            ("deepseek2.attention.head_count_kv".into(), Value::U32(1)),
            ("deepseek2.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
            ("deepseek2.attention.value_length".into(), Value::U32(d_v as u32)),
            ("deepseek2.attention.key_length_mla".into(), Value::U32((d_nope + d_r) as u32)),
            ("deepseek2.attention.value_length_mla".into(), Value::U32(d_v as u32)),
            ("deepseek2.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
            ("deepseek2.rope.dimension_count".into(), Value::U32(d_r as u32)),
            ("deepseek2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
            ("deepseek2.vocab_size".into(), Value::U32(v as u32)),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
        ];
        md.extend(extra_meta);
        let mut specs = Vec::new();
        let mut blobs = Vec::new();
        let mut seed = 700u64;
        let mut add = |name: String, shape: &[usize], bias: f32| {
            seed += 1;
            blobs.push(f32_bytes(&pattern_f32(shape.iter().product(), seed, 0.2, bias)));
            specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
        };
        add("token_embd.weight".into(), &[v, d], 0.0);
        add("output_norm.weight".into(), &[d], 1.0);
        add("output.weight".into(), &[v, d], 0.0);
        for i in 0..n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            add(p("attn_norm.weight"), &[d], 1.0);
            add(p("ffn_norm.weight"), &[d], 1.0);
            add(p("attn_q.weight"), &[h * (d_nope + d_r), d], 0.0);
            add(p("attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.0);
            add(p("attn_kv_a_norm.weight"), &[d_c], 1.0);
            add(p("attn_kv_b.weight"), &[h * (d_nope + d_v), d_c], 0.0);
            add(p("attn_output.weight"), &[d, h * d_v], 0.0);
            if include_indexer {
                add(p("indexer_q.weight"), &[idx_h * idx_d, d], 0.0);
                add(p("indexer_k.weight"), &[idx_d, d], 0.0);
                add(p("indexer_k_norm.weight"), &[idx_d], 1.0);
                add(p("indexer_weights.weight"), &[idx_h, d], 0.0);
            }
            add(p("ffn_gate.weight"), &[ff, d], 0.0);
            add(p("ffn_up.weight"), &[ff, d], 0.0);
            add(p("ffn_down.weight"), &[d, ff], 0.0);
        }
        let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
        for b in &blobs { w.write_tensor(b).unwrap(); }
        w.finish().unwrap();
    };

    // 1. Tensor-triggered promotion (zero indexer metadata) loads with active kpool=1 indexers.
    let p_ok = TmpPath::new("rmx-ds2-load-ok", "ok.gguf");
    write_ds2(&p_ok, vec![("deepseek2.attention.index_topk".into(), Value::U32(4))], true);
    let m = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(m.arch_id(), ArchId::Glm5);
    let g5 = m.glm5.as_deref().expect("promoted deepseek2 must populate glm5");
    assert_eq!((g5.config.index_num_heads, g5.config.index_head_dim, g5.config.index_kpool), (2, 8, 1));
    for (i, l) in g5.layers.iter().enumerate() {
        let rustymetal::glm5::model::Glm5Mixer::Dsa(d) = &l.mixer else { panic!("layer {i} must be DSA") };
        let idx = d.indexer.as_ref().expect("promoted deepseek2 DSA layer must have an active indexer");
        assert_eq!((idx.num_heads, idx.head_dim, idx.kpool), (2, 8, 1));
    }
    let mut cache = m.new_cache();
    let _ = m.forward(&[1, 3, 5, 7, 9, 11], &mut cache, true).unwrap();
    let (idx_k, idx_pool) = cache.index_stores(0);
    assert!(idx_k.is_some() && idx_pool.is_none(), "kpool=1 forward must populate idx_k without idx_pool");

    // 2. Metadata-promoted deepseek2 missing indexer tensors fails closed with Error::Format.
    let p_missing = TmpPath::new("rmx-ds2-load-miss", "miss.gguf");
    write_ds2(
        &p_missing,
        vec![
            ("deepseek2.attention.index_head_count".into(), Value::U32(2)),
            ("deepseek2.attention.index_head_dim".into(), Value::U32(8)),
        ],
        false,
    );
    assert!(matches!(Gguf::open(&p_missing, Device::Cpu).unwrap().load_model(), Err(Error::Format(_))));

    // 2b. Malformed indexer projection input widths (k, weights, q) fail closed with Error::Format
    //     at load time, and `index_share_groups=[-1,-1]` cannot silently drop blk.1 to dense MLA,
    //     while a legitimate shared follower (`[0, 0]`) loads and runs cleanly.
    let write_ds2_custom = |path: &std::path::Path,
                            extra_meta: Vec<(String, Value)>,
                            idx_blocks: &[bool],
                            in_dims: (usize, usize, usize)| {
        let (v, d, h, d_nope, d_r, d_c, d_v, ff, idx_h, idx_d, n_layers) = (32, 16, 2, 4, 4, 8, 4, 16, 2, 8, idx_blocks.len());
        let (q_in, k_in, w_in) = in_dims;
        let mut md = vec![
            ("general.architecture".into(), Value::String("deepseek2".into())),
            ("deepseek2.block_count".into(), Value::U32(n_layers as u32)),
            ("deepseek2.context_length".into(), Value::U32(64)),
            ("deepseek2.embedding_length".into(), Value::U32(d as u32)),
            ("deepseek2.feed_forward_length".into(), Value::U32(ff as u32)),
            ("deepseek2.attention.head_count".into(), Value::U32(h as u32)),
            ("deepseek2.attention.head_count_kv".into(), Value::U32(1)),
            ("deepseek2.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
            ("deepseek2.attention.value_length".into(), Value::U32(d_v as u32)),
            ("deepseek2.attention.key_length_mla".into(), Value::U32((d_nope + d_r) as u32)),
            ("deepseek2.attention.value_length_mla".into(), Value::U32(d_v as u32)),
            ("deepseek2.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
            ("deepseek2.rope.dimension_count".into(), Value::U32(d_r as u32)),
            ("deepseek2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
            ("deepseek2.vocab_size".into(), Value::U32(v as u32)),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
        ];
        md.extend(extra_meta);
        let mut specs = Vec::new();
        let mut blobs = Vec::new();
        let mut seed = 900u64;
        let mut add = |name: String, shape: &[usize], bias: f32| {
            seed += 1;
            blobs.push(f32_bytes(&pattern_f32(shape.iter().product(), seed, 0.2, bias)));
            specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
        };
        add("token_embd.weight".into(), &[v, d], 0.0);
        add("output_norm.weight".into(), &[d], 1.0);
        add("output.weight".into(), &[v, d], 0.0);
        for (i, &has_idx) in idx_blocks.iter().enumerate() {
            let p = |s: &str| format!("blk.{i}.{s}");
            add(p("attn_norm.weight"), &[d], 1.0);
            add(p("ffn_norm.weight"), &[d], 1.0);
            add(p("attn_q.weight"), &[h * (d_nope + d_r), d], 0.0);
            add(p("attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.0);
            add(p("attn_kv_a_norm.weight"), &[d_c], 1.0);
            add(p("attn_kv_b.weight"), &[h * (d_nope + d_v), d_c], 0.0);
            add(p("attn_output.weight"), &[d, h * d_v], 0.0);
            if has_idx {
                add(p("indexer_q.weight"), &[idx_h * idx_d, q_in], 0.0);
                add(p("indexer_k.weight"), &[idx_d, k_in], 0.0);
                add(p("indexer_k_norm.weight"), &[idx_d], 1.0);
                add(p("indexer_weights.weight"), &[idx_h, w_in], 0.0);
            }
            add(p("ffn_gate.weight"), &[ff, d], 0.0);
            add(p("ffn_up.weight"), &[ff, d], 0.0);
            add(p("ffn_down.weight"), &[d, ff], 0.0);
        }
        let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
        for b in &blobs { w.write_tensor(b).unwrap(); }
        w.finish().unwrap();
    };
    for (tag, in_dims) in [("bad-k-in", (16, 15, 16)), ("bad-w-in", (16, 16, 15)), ("bad-q-in", (15, 16, 16))] {
        let p_bad = TmpPath::new("rmx-ds2-in", &format!("{tag}.gguf"));
        write_ds2_custom(&p_bad, Vec::new(), &[true, true], in_dims);
        let err = Gguf::open(&p_bad, Device::Cpu).unwrap().load_model().err();
        assert!(matches!(err, Some(Error::Format(_))), "{tag}: expected Error::Format, got {err:?}");
    }
    let p_neg_grp = TmpPath::new("rmx-ds2-sg-neg", "neg_grp.gguf");
    write_ds2_custom(
        &p_neg_grp,
        vec![("deepseek2.attention.index_share_groups".into(), Value::Array(ArrayValue::I32(vec![-1, -1])))],
        &[true, false],
        (16, 16, 16),
    );
    assert!(
        matches!(Gguf::open(&p_neg_grp, Device::Cpu).unwrap().load_model(), Err(Error::Format(_))),
        "index_share_groups=[-1,-1] with missing blk.1 indexer must fail with Error::Format"
    );

    let p_shared = TmpPath::new("rmx-ds2-sg-ok", "shared_ok.gguf");
    write_ds2_custom(
        &p_shared,
        vec![
            ("deepseek2.attention.index_topk".into(), Value::U32(4)),
            ("deepseek2.attention.index_share_groups".into(), Value::Array(ArrayValue::I32(vec![0, 0]))),
        ],
        &[true, false],
        (16, 16, 16),
    );
    let m_sh = Gguf::open(&p_shared, Device::Cpu).unwrap().load_model().unwrap();
    let g5_sh = m_sh.glm5.as_deref().expect("shared promoted deepseek2 must populate glm5");
    let rustymetal::glm5::model::Glm5Mixer::Dsa(d0) = &g5_sh.layers[0].mixer else { panic!("blk.0 must be DSA") };
    let rustymetal::glm5::model::Glm5Mixer::Dsa(d1) = &g5_sh.layers[1].mixer else { panic!("blk.1 must be DSA") };
    assert!(d0.share_group == Some(0) && d0.indexer.as_ref().is_some_and(|x| x.kpool == 1));
    assert!(d1.share_group == Some(0) && d1.indexer.is_none());
    let mut c_sh = m_sh.new_cache();
    let _ = m_sh.forward(&[1, 3, 5, 7, 9], &mut c_sh, true).unwrap();

    // 3. Selection regression: individual-token kpool=1 selects token 0 inside a negative-mean
    //    4-token pool {0..4}, whereas kpool=4 pooling drops pool 0 entirely and selects {4,5,6,7}.
    let dev = Device::Cpu;
    let q = rustymetal::Array::from_slice(&[1.0f32, 0.0, 0.0, 0.0], &[1, 1, 1, 4], dev).unwrap();
    let hw = rustymetal::Array::from_slice(&[1.0f32], &[1, 1, 1, 1], dev).unwrap();
    let k_raw_vals: Vec<f32> = [
        [10.0, 0.0, 0.0, 0.0],  // tok 0: strong individual match, but pool 0 mean = -5.0
        [-10.0, 0.0, 0.0, 0.0],
        [-10.0, 0.0, 0.0, 0.0],
        [-10.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],  // tok 4: strong match; pool 1 mean = +3.25
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    .into_iter()
    .flatten()
    .collect();
    let k_raw = rustymetal::Array::from_slice(&k_raw_vals, &[1, 8, 4], dev).unwrap();
    let kp1 = rustymetal::glm5::index_kpool_compress(&k_raw, 1, None, None).unwrap();
    let sel_k1 = rustymetal::glm5::dsa_select_topk_kpool(&q, kp1.as_ref(), &hw, 8, 1, 2, false, 7, true)
        .unwrap()
        .to_bits()
        .unwrap();
    assert!(sel_k1.contains(&0) && sel_k1.contains(&4), "kpool=1 must select individual tokens {{0, 4}}, got {sel_k1:?}");

    let kp4 = rustymetal::glm5::index_kpool_compress(&k_raw, 4, None, None).unwrap();
    let sel_k4 = rustymetal::glm5::dsa_select_topk_kpool(&q, kp4.as_ref(), &hw, 8, 4, 4, false, 7, true)
        .unwrap()
        .to_bits()
        .unwrap();
    assert!(!sel_k4.contains(&0) && sel_k4 == vec![4, 5, 6, 7], "kpool=4 must pick pool 1 [4..8] and miss tok 0, got {sel_k4:?}");
}
