#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Multi-architecture Gate #1 `0-ULP` (`to_bits()`) rewind verification under `ExecMode::Exact`:
//! - LFM2 ShortConv (all-conv + hybrid, post-batched-decode slice-view capture & restore)
//! - Nemotron-H Mamba-2 (rewind after n decode steps, no `spec_steps`, `forward_speculative` refusal)
//! - Gemma-4 SWA + donor KV (prefix > W, `truncate_stateless`, `--kv-window` refusal)
//! - DeepSeek2 MLA (multi-step `truncate_stateless` rewind)
//! - GLM-5 KDA + MLA + DSA (host-blob capture & restore)
//! - Inkling2 (`inkling2_conv` host-blob capture & restore)

use super::tmp_path::TmpPath;
use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::rewind::{
    capture_turn_checkpoint, compute_arch_fingerprint, kv_quant_tag, restore_checkpoint_into_cache,
};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::LlamaModel;
use rustymetal::{Device, Dtype, Error, ExecMode};
use std::path::Path;

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn rand_f32(r: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + r.uniform(-scale, scale)).collect()
}

fn assert_recurrent_rewind_0ulp(
    model: &mut LlamaModel,
    prefix: &[u32],
    branch_a: &[u32],
    branch_b: &[u32],
    label: &str,
) {
    model.exec_mode = ExecMode::Exact;
    let kv_cfg = KvCacheConfig::default();
    let fp = compute_arch_fingerprint(model, &kv_cfg);
    let qtag = kv_quant_tag(&kv_cfg);

    // Fresh reference: prefill `prefix`, then step `branch_b` one token at a time.
    let mut fresh = model.new_cache_with(kv_cfg).unwrap();
    let _ = model.forward(prefix, &mut fresh, true).unwrap();
    let mut fresh_bits = Vec::new();
    for &t in branch_b {
        let l = model.forward(&[t], &mut fresh, true).unwrap();
        fresh_bits.push(l.try_astype(Dtype::F32).unwrap().to_bits().unwrap());
    }

    // Rewind path: prefill `prefix`, capture host checkpoint, advance `branch_a`, restore, step `branch_b`.
    let mut rw = model.new_cache_with(kv_cfg).unwrap();
    let _ = model.forward(prefix, &mut rw, true).unwrap();
    assert!(rw.has_recurrent_state(), "{label}: expected recurrent state");
    let cp = capture_turn_checkpoint(&rw, prefix, None, fp, qtag).unwrap();
    for &t in branch_a {
        let _ = model.forward(&[t], &mut rw, true).unwrap();
    }
    restore_checkpoint_into_cache(&mut rw, &cp, fp, qtag, model.device).unwrap();
    assert_eq!(rw.len(), prefix.len(), "{label}: restored len");
    let mut rw_bits = Vec::new();
    for &t in branch_b {
        let l = model.forward(&[t], &mut rw, true).unwrap();
        rw_bits.push(l.try_astype(Dtype::F32).unwrap().to_bits().unwrap());
    }
    assert_eq!(rw_bits, fresh_bits, "{label}: 0-ULP mismatch after host-blob rewind");
}

pub(crate) fn write_lfm2_gguf(path: &Path, layers: &str, hd: usize) {
    let (nh, nkv, k, ff, v) = (4usize, 2usize, 3usize, 48usize, 64usize);
    let d = nh * hd;
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("lfm2".into())),
        ("lfm2.block_count".into(), Value::U32(layers.len() as u32)),
        ("lfm2.context_length".into(), Value::U32(128)),
        ("lfm2.embedding_length".into(), Value::U32(d as u32)),
        ("lfm2.feed_forward_length".into(), Value::U32(ff as u32)),
        ("lfm2.attention.head_count".into(), Value::U32(nh as u32)),
        ("lfm2.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("lfm2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("lfm2.rope.freq_base".into(), Value::F32(10000.0)),
        ("lfm2.shortconv.l_cache".into(), Value::U32(k as u32)),
        ("lfm2.vocab_size".into(), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut r = Rng::new(301);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        blobs.push(f32_bytes(&rand_f32(&mut r, n, scale, center)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add("token_embd.weight".into(), &[v, d], 0.5, 0.0);
    add("token_embd_norm.weight".into(), &[d], 0.2, 1.0);
    add("output.weight".into(), &[v, d], 0.3, 0.0);
    for (i, c) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), &[d], 0.2, 1.0);
        add(p("ffn_norm.weight"), &[d], 0.2, 1.0);
        if c == 'C' {
            add(p("shortconv.in_proj.weight"), &[3 * d, d], 0.3, 0.0);
            add(p("shortconv.conv.weight"), &[d, k], 0.5, 0.0);
            add(p("shortconv.out_proj.weight"), &[d, d], 0.3, 0.0);
        } else {
            add(p("attn_q.weight"), &[nh * hd, d], 0.3, 0.0);
            add(p("attn_k.weight"), &[nkv * hd, d], 0.3, 0.0);
            add(p("attn_v.weight"), &[nkv * hd, d], 0.3, 0.0);
            add(p("attn_output.weight"), &[d, nh * hd], 0.3, 0.0);
            add(p("attn_q_norm.weight"), &[hd], 0.2, 1.0);
            add(p("attn_k_norm.weight"), &[hd], 0.2, 1.0);
        }
        add(p("ffn_gate.weight"), &[ff, d], 0.3, 0.0);
        add(p("ffn_up.weight"), &[ff, d], 0.3, 0.0);
        add(p("ffn_down.weight"), &[d, ff], 0.3, 0.0);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn lfm2_shortconv_allconv_hybrid_and_batched_decode_0ulp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Heavy-conv + balanced-hybrid 0-ULP rewind (LFM2 requires at least one attention layer).
    for (tag, pat) in [("heavy_conv", "CCCA"), ("hybrid", "CACA")] {
        let p = TmpPath::new("rmx-rw-lfm2", &format!("{tag}.gguf"));
        write_lfm2_gguf(&p, pat, 8);
        let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
        assert_recurrent_rewind_0ulp(&mut model, &[2, 5, 9, 13, 17], &[21, 25, 29], &[31, 35, 39], tag);
    }

    // 2. Post-batched-decode slice-view capture eliminates oversized-parent aliasing and restores 0-ULP!
    let p = TmpPath::new("rmx-rw-lfm2", "batch.gguf");
    write_lfm2_gguf(&p, "CACA", 8);
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    let kv_cfg = KvCacheConfig::default();
    let fp = compute_arch_fingerprint(&model, &kv_cfg);
    let qtag = kv_quant_tag(&kv_cfg);

    let (mut c0, mut c1) = (model.new_cache_with(kv_cfg).unwrap(), model.new_cache_with(kv_cfg).unwrap());
    let _ = model.forward(&[2, 5, 9], &mut c0, true).unwrap();
    let _ = model.forward(&[3, 6, 10], &mut c1, true).unwrap();
    // Batched decode produces slice-view linear states over a shared B=2 buffer.
    let _ = model.forward_batch_decode(&[13, 14], &mut [&mut c0, &mut c1]).unwrap();
    let cp0 = capture_turn_checkpoint(&c0, &[2, 5, 9, 13], None, fp, qtag).unwrap();

    // Advance c0, then restore cp0 and compare against fresh single-slot reference.
    let _ = model.forward(&[21, 25], &mut c0, true).unwrap();
    restore_checkpoint_into_cache(&mut c0, &cp0, fp, qtag, Device::Gpu).unwrap();
    let y_rw = model.forward(&[31], &mut c0, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();

    let mut fresh = model.new_cache_with(kv_cfg).unwrap();
    let _ = model.forward(&[2, 5, 9], &mut fresh, true).unwrap();
    let _ = model.forward(&[13], &mut fresh, true).unwrap();
    let y_fresh = model.forward(&[31], &mut fresh, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();
    assert_eq!(y_rw, y_fresh, "LFM2 post-batched-decode host-blob rewind must be 0-ULP");
}

#[test]
fn nemotron_h_mamba2_0ulp_and_spec_refusal() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-rw-nh", "nh.gguf");
    let (d, h, ps, g, n, k, nh, nkv, hd, e, topk, f, fs, v) = (32, 4, 8, 2, 16, 4, 4, 2, 8, 4, 2, 32, 32, 64);
    let (di, cd) = (h * ps, h * ps + 2 * g * n);
    let pat = "MEAME";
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
    let mut r = Rng::new(401);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let add = |r: &mut Rng, specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, shape: &[usize], scale: f32, center: f32| {
        let len: usize = shape.iter().product();
        blobs.push(f32_bytes(&rand_f32(r, len, scale, center)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add(&mut r, &mut specs, &mut blobs, "token_embd.weight".into(), &[v, d], 0.5, 0.0);
    add(&mut r, &mut specs, &mut blobs, "output_norm.weight".into(), &[d], 0.2, 1.0);
    add(&mut r, &mut specs, &mut blobs, "output.weight".into(), &[v, d], 0.3, 0.0);
    for (i, c) in pat.chars().enumerate() {
        let nm = |s: &str| format!("blk.{i}.{s}");
        add(&mut r, &mut specs, &mut blobs, nm("attn_norm.weight"), &[d], 0.2, 1.0);
        match c {
            'M' => {
                add(&mut r, &mut specs, &mut blobs, nm("ssm_in.weight"), &[di + cd + h, d], 0.3, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_conv1d.weight"), &[cd, k], 0.4, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_conv1d.bias"), &[cd], 0.1, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_dt.bias"), &[h], 0.3, -0.5);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_a"), &[h, 1], 0.3, -1.0);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_d"), &[h, 1], 0.2, 1.0);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_norm.weight"), &[g, di / g], 0.2, 1.0);
                add(&mut r, &mut specs, &mut blobs, nm("ssm_out.weight"), &[d, di], 0.3, 0.0);
            }
            'A' => {
                add(&mut r, &mut specs, &mut blobs, nm("attn_q.weight"), &[nh * hd, d], 0.3, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("attn_k.weight"), &[nkv * hd, d], 0.3, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("attn_v.weight"), &[nkv * hd, d], 0.3, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("attn_output.weight"), &[d, nh * hd], 0.3, 0.0);
            }
            _ => {
                add(&mut r, &mut specs, &mut blobs, nm("ffn_gate_inp.weight"), &[e, d], 0.5, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("exp_probs_b.bias"), &[e], 0.2, 0.0);
                for (part, out, inp) in [("up", f, d), ("down", d, f)] {
                    let vals = rand_f32(&mut r, e * out * inp, 0.4, 0.0);
                    let raw = reference::gguf_quant::quantize(GgufFormat::Q8_0, &vals, None).unwrap();
                    specs.push(TensorSpec { name: nm(&format!("ffn_{part}_exps.weight")), ty: GgmlType::Q8_0, dims: vec![inp, out, e] });
                    blobs.push(raw);
                }
                add(&mut r, &mut specs, &mut blobs, nm("ffn_up_shexp.weight"), &[fs, d], 0.3, 0.0);
                add(&mut r, &mut specs, &mut blobs, nm("ffn_down_shexp.weight"), &[d, fs], 0.3, 0.0);
            }
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(&p).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();

    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    assert_recurrent_rewind_0ulp(&mut model, &[1, 4, 8, 12, 16], &[20, 24, 28], &[30, 34, 38], "nemotron-h");

    // Preserve pinned `forward_speculative` refusal on Nemotron-H.
    let mut c = model.new_cache();
    let err = c.forward_speculative(&model, &[1, 2]).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("speculative verification is not supported on") && m.contains("models (no per-step recurrent state snapshots)")), "{err:?}");
}

#[path = "swa_wrap.rs"]
mod swa_wrap;

fn write_gemma4_ring_fixture(p: &Path, with_shared: bool) {
    write_gemma4_ring_fixture_window(p, with_shared, 4);
}

fn write_gemma4_ring_fixture_window(p: &Path, with_shared: bool, window: u32) {
    let (d, im, h, hd_swa, hd_glo, n_layers, vocab) = (32, 32, 2, 64, 64, 4, 32);
    let (shared, d_ple) = if with_shared { (2, 8) } else { (0, 0) };
    let is_swa = vec![true, false, true, false];
    let hkv = if with_shared { vec![2u32, 1, 0, 0] } else { vec![2u32, 1, 2, 1] };
    let mut md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::Array(ArrayValue::I32((0..n_layers).map(|i| if i < n_layers - shared { im as i32 } else { (2 * im) as i32 }).collect()))),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(window)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.attention.shared_kv_layers".into(), Value::U32(shared as u32)),
        ("gemma4.embedding_length_per_layer_input".into(), Value::U32(d_ple as u32)),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)),
        ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..vocab).map(|i| format!("t{i}")).collect()))),
    ];
    if !with_shared {
        md.retain(|(key, _)| key != "gemma4.embedding_length_per_layer_input");
    }
    let mut r = Rng::new(501);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut push = |name: String, dims: Vec<usize>, center: f32| {
        let n: usize = dims.iter().product();
        blobs.push(f32_bytes(&rand_f32(&mut r, n, 0.2, center)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    push("token_embd.weight".into(), vec![d, vocab], 0.0);
    push("output_norm.weight".into(), vec![d], 1.0);
    if with_shared {
        push("per_layer_token_embd.weight".into(), vec![n_layers * d_ple, vocab], 0.0);
        push("per_layer_model_proj.weight".into(), vec![d, n_layers * d_ple], 0.0);
        push("per_layer_proj_norm.weight".into(), vec![d_ple], 1.0);
    }
    for i in 0..n_layers {
        let nm = |s: &str| format!("blk.{i}.{s}");
        let hd = if is_swa[i] { hd_swa } else { hd_glo };
        let fi = if i < n_layers - shared { im } else { 2 * im };
        push(nm("attn_norm.weight"), vec![d], 1.0);
        push(nm("attn_q.weight"), vec![d, h * hd], 0.0);
        if i < n_layers - shared {
            let hk = hkv[i] as usize;
            push(nm("attn_k.weight"), vec![d, hk * hd], 0.0);
            push(nm("attn_v.weight"), vec![d, hk * hd], 0.0);
            push(nm("attn_k_norm.weight"), vec![hd], 1.0);
        }
        push(nm("attn_output.weight"), vec![h * hd, d], 0.0);
        push(nm("attn_q_norm.weight"), vec![hd], 1.0);
        push(nm("post_attention_norm.weight"), vec![d], 1.0);
        push(nm("ffn_norm.weight"), vec![d], 1.0);
        push(nm("ffn_gate.weight"), vec![d, fi], 0.0);
        push(nm("ffn_up.weight"), vec![d, fi], 0.0);
        push(nm("ffn_down.weight"), vec![fi, d], 0.0);
        push(nm("post_ffw_norm.weight"), vec![d], 1.0);
        if with_shared {
            push(nm("inp_gate.weight"), vec![d, d_ple], 0.0);
            push(nm("proj.weight"), vec![d_ple, d], 0.0);
            push(nm("post_norm.weight"), vec![d], 1.0);
        }
        push(nm("layer_output_scale.weight"), vec![1], 0.9);
    }
    let mut w = GgufWriter::new(std::fs::File::create(p).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn gemma4_swa_donor_kv_0ulp_and_window_refusal() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-rw-g4", "g4.gguf");
    write_gemma4_ring_fixture(&p, true);
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    // Prefix length 6 > SWA window W=4, rewind to 6, continue past W!
    let prefix = [1u32, 3, 5, 7, 9, 11];
    let branch_a = [13u32, 15, 17];
    let branch_b = [19u32, 21, 23];

    let mut fresh = model.new_cache();
    let _ = model.forward(&prefix, &mut fresh, true).unwrap();
    let fresh_bits: Vec<_> = branch_b.iter().map(|&t| model.forward(&[t], &mut fresh, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap()).collect();

    let mut rw = model.new_cache();
    let _ = model.forward(&prefix, &mut rw, true).unwrap();
    assert!(!rw.has_recurrent_state(), "Gemma-4 uses mask-only SWA (0 recurrent state)");
    for &t in &branch_a {
        let _ = model.forward(&[t], &mut rw, true).unwrap();
    }
    rw.truncate_stateless(prefix.len()).unwrap();
    let rw_bits: Vec<_> = branch_b.iter().map(|&t| model.forward(&[t], &mut rw, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap()).collect();
    assert_eq!(rw_bits, fresh_bits, "Gemma-4 SWA+donor KV truncate_stateless must be 0-ULP");

    // `--kv-window` refused on Gemma-4 at cache creation, and refused verbatim on sliding-window truncate_stateless!
    let win_cfg = KvCacheConfig { window: Some(8), ..Default::default() };
    let err_g4 = model.new_cache_with(win_cfg).err().expect("Gemma-4 must refuse --kv-window");
    assert!(matches!(err_g4, Error::Unsupported(ref m) if m.contains("does not support --kv-window")), "{err_g4:?}");
    let gqa_cfg_json = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":32,"rms_norm_eps":1e-6,"tie_word_embeddings":true,"rope_theta":10000.0}"#;
    let gqa_cfg = rustymetal::nn::Config::from_json(&rustymetal::json::parse(gqa_cfg_json).unwrap()).unwrap();
    let mut wmap = std::collections::HashMap::new();
    for (nm, sh, v) in [
        ("model.embed_tokens.weight", &[32usize, 16][..], 0.01f32),
        ("model.layers.0.input_layernorm.weight", &[16], 1.0),
        ("model.layers.0.self_attn.q_proj.weight", &[16, 16], 0.01),
        ("model.layers.0.self_attn.k_proj.weight", &[16, 16], 0.01),
        ("model.layers.0.self_attn.v_proj.weight", &[16, 16], 0.01),
        ("model.layers.0.self_attn.o_proj.weight", &[16, 16], 0.01),
        ("model.layers.0.post_attention_layernorm.weight", &[16], 1.0),
        ("model.layers.0.mlp.gate_proj.weight", &[32, 16], 0.01),
        ("model.layers.0.mlp.up_proj.weight", &[32, 16], 0.01),
        ("model.layers.0.mlp.down_proj.weight", &[16, 32], 0.01),
        ("model.norm.weight", &[16], 1.0),
    ] {
        let n: usize = sh.iter().product();
        wmap.insert(nm.to_string(), rustymetal::Array::from_slice(&vec![v; n], sh, Device::Cpu).unwrap());
    }
    let gqa_m = LlamaModel::from_weights(gqa_cfg, &rustymetal::nn::Weights::from_arrays(wmap), Device::Cpu).unwrap();
    let mut wc = gqa_m.new_cache_with(win_cfg).unwrap();
    let err = wc.truncate_stateless(0).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m == "prefix rewind is not supported on sliding-window KV caches"), "{err:?}");
}

#[test]
fn deepseek2_mla_multistep_rewind_0ulp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-rw-ds2", "ds2.gguf");
    let (vocab, d, h, d_c, d_nope, d_r, d_v, q_rank) = (64, 64, 4, 32, 16, 16, 16, 32);
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (96, 8, 2, 48, 48);
    let md = vec![
        ("general.architecture".into(), Value::String("deepseek2".into())),
        ("deepseek2.block_count".into(), Value::U32(2)),
        ("deepseek2.embedding_length".into(), Value::U32(d as u32)),
        ("deepseek2.attention.head_count".into(), Value::U32(h as u32)),
        ("deepseek2.attention.head_count_kv".into(), Value::U32(1)),
        ("deepseek2.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
        ("deepseek2.attention.value_length".into(), Value::U32(d_v as u32)),
        ("deepseek2.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("deepseek2.attention.q_lora_rank".into(), Value::U32(q_rank as u32)),
        ("deepseek2.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("deepseek2.rope.freq_base".into(), Value::F32(10000.0)),
        ("deepseek2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("deepseek2.feed_forward_length".into(), Value::U32(ff_dense as u32)),
        ("deepseek2.expert_count".into(), Value::U32(e as u32)),
        ("deepseek2.expert_used_count".into(), Value::U32(k_used as u32)),
        ("deepseek2.expert_feed_forward_length".into(), Value::U32(ff_moe as u32)),
        ("deepseek2.expert_shared_feed_forward_length".into(), Value::U32(ff_sh as u32)),
        ("deepseek2.expert_weights_norm".into(), Value::Bool(true)),
        ("deepseek2.expert_gating_func".into(), Value::U32(2)),
        ("deepseek2.expert_weights_scale".into(), Value::F32(2.5)),
        ("deepseek2.expert_group_count".into(), Value::U32(4)),
        ("deepseek2.expert_group_used_count".into(), Value::U32(2)),
    ];
    let mut r = Rng::new(601);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        blobs.push(f32_bytes(&rand_f32(&mut r, n, scale, center)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add("token_embd.weight".into(), &[vocab, d], 0.4, 0.0);
    add("output_norm.weight".into(), &[d], 0.2, 1.0);
    add("output.weight".into(), &[vocab, d], 0.2, 0.0);
    for i in 0..2 {
        let nm = |s: &str| format!("blk.{i}.{s}");
        add(nm("attn_norm.weight"), &[d], 0.2, 1.0);
        add(nm("attn_q_a.weight"), &[q_rank, d], 0.2, 0.0);
        add(nm("attn_q_a_norm.weight"), &[q_rank], 0.2, 1.0);
        add(nm("attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.2, 0.0);
        add(nm("attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.2, 0.0);
        add(nm("attn_kv_a_norm.weight"), &[d_c], 0.2, 1.0);
        add(nm("attn_k_b.weight"), &[h, d_c, d_nope], 0.2, 0.0);
        add(nm("attn_v_b.weight"), &[h, d_v, d_c], 0.2, 0.0);
        add(nm("attn_output.weight"), &[d, h * d_v], 0.2, 0.0);
        add(nm("ffn_norm.weight"), &[d], 0.2, 1.0);
        if i == 0 {
            add(nm("ffn_gate.weight"), &[ff_dense, d], 0.2, 0.0);
            add(nm("ffn_up.weight"), &[ff_dense, d], 0.2, 0.0);
            add(nm("ffn_down.weight"), &[d, ff_dense], 0.2, 0.0);
        } else {
            add(nm("ffn_gate_inp.weight"), &[e, d], 0.3, 0.0);
            add(nm("exp_probs_b.bias"), &[e], 0.1, 0.0);
            add(nm("ffn_gate_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            add(nm("ffn_up_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            add(nm("ffn_down_exps.weight"), &[e, d, ff_moe], 0.2, 0.0);
            add(nm("ffn_gate_shexp.weight"), &[ff_sh, d], 0.2, 0.0);
            add(nm("ffn_up_shexp.weight"), &[ff_sh, d], 0.2, 0.0);
            add(nm("ffn_down_shexp.weight"), &[d, ff_sh], 0.2, 0.0);
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(&p).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();

    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    let prefix = [3u32, 11, 19, 27, 35];
    let branch_a = [41u32, 43, 45];
    let branch_b = [51u32, 53, 55];
    let mut fresh = model.new_cache();
    let _ = model.forward(&prefix, &mut fresh, true).unwrap();
    let fresh_bits: Vec<_> = branch_b.iter().map(|&t| model.forward(&[t], &mut fresh, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap()).collect();

    let mut rw = model.new_cache();
    let _ = model.forward(&prefix, &mut rw, true).unwrap();
    assert!(!rw.has_recurrent_state());
    for &t in &branch_a {
        let _ = model.forward(&[t], &mut rw, true).unwrap();
    }
    rw.truncate_stateless(prefix.len()).unwrap();
    let rw_bits: Vec<_> = branch_b.iter().map(|&t| model.forward(&[t], &mut rw, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap()).collect();
    assert_eq!(rw_bits, fresh_bits, "DeepSeek2 MLA multi-step rewind must be 0-ULP");
}

#[test]
fn glm5_kda_mla_dsa_0ulp_rewind() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-rw-glm5", "glm5.gguf");
    let (vocab, d, h) = (64, 64, 4);
    let (d_c, d_nope, d_r, d_v, q_rank) = (32, 16, 16, 16, 32);
    let (hk, hv, dk, dv, conv_k, f_rank, g_rank) = (2, 4, 32, 16, 4, 16, 16);
    let (idx_h, idx_d, idx_topk, idx_kpool) = (2, 16, 8, 4);
    let (hc_mult, n_layers) = (4, 4);
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (96, 4, 2, 48, 48);
    let md = vec![
        ("general.architecture".into(), Value::String("glm5next".into())),
        ("glm5next.block_count".into(), Value::U32(n_layers as u32)),
        ("glm5next.embedding_length".into(), Value::U32(d as u32)),
        ("glm5next.attention.head_count".into(), Value::U32(h as u32)),
        ("glm5next.attention.head_count_kv".into(), Value::U32(1)),
        ("glm5next.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
        ("glm5next.attention.value_length".into(), Value::U32(d_v as u32)),
        ("glm5next.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("glm5next.attention.q_lora_rank".into(), Value::U32(q_rank as u32)),
        ("glm5next.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("glm5next.rope.freq_base".into(), Value::F32(10000.0)),
        ("glm5next.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("glm5next.full_attention_interval".into(), Value::U32(4)),
        ("glm5next.hc_mult".into(), Value::U32(hc_mult as u32)),
        ("glm5next.mhc.sinkhorn_iters".into(), Value::U32(20)),
        ("glm5next.attention.index_head_count".into(), Value::U32(idx_h as u32)),
        ("glm5next.attention.index_head_dim".into(), Value::U32(idx_d as u32)),
        ("glm5next.attention.index_topk".into(), Value::U32(idx_topk as u32)),
        ("glm5next.attention.index_kpool".into(), Value::U32(idx_kpool as u32)),
        ("glm5next.attention.index_kpool_always_select_tail".into(), Value::Bool(true)),
        ("glm5next.attention.index_share_for_mtp_iteration".into(), Value::Bool(true)),
        ("glm5next.kda.num_k_heads".into(), Value::U32(hk as u32)),
        ("glm5next.kda.num_v_heads".into(), Value::U32(hv as u32)),
        ("glm5next.kda.head_k_dim".into(), Value::U32(dk as u32)),
        ("glm5next.kda.head_v_dim".into(), Value::U32(dv as u32)),
        ("glm5next.kda.conv_kernel".into(), Value::U32(conv_k as u32)),
        ("glm5next.feed_forward_length".into(), Value::U32(ff_dense as u32)),
        ("glm5next.leading_dense_block_count".into(), Value::U32(3)),
        ("glm5next.expert_count".into(), Value::U32(e as u32)),
        ("glm5next.expert_used_count".into(), Value::U32(k_used as u32)),
        ("glm5next.expert_feed_forward_length".into(), Value::U32(ff_moe as u32)),
        ("glm5next.expert_shared_feed_forward_length".into(), Value::U32(ff_sh as u32)),
        ("glm5next.expert_weights_norm".into(), Value::Bool(true)),
        ("glm5next.expert_gating_func".into(), Value::U32(2)),
        ("glm5next.expert_weights_scale".into(), Value::F32(1.5)),
    ];
    let mut r = Rng::new(701);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        blobs.push(f32_bytes(&rand_f32(&mut r, n, scale, center)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add("token_embd.weight".into(), &[vocab, d], 0.3, 0.0);
    add("output_norm.weight".into(), &[d], 0.1, 1.0);
    add("output.weight".into(), &[vocab, d], 0.2, 0.0);
    let (mhc_dim, c_tot) = (2 * hc_mult + hc_mult * hc_mult, 2 * hk * dk + hv * dv);
    for i in 0..n_layers {
        let nm = |s: &str| format!("blk.{i}.{s}");
        add(nm("attn_norm.weight"), &[d], 0.1, 1.0);
        add(nm("ffn_norm.weight"), &[d], 0.1, 1.0);
        for sub in ["attn_mhc", "ffn_mhc"] {
            add(nm(&format!("{sub}_proj.weight")), &[mhc_dim, d], 0.05, 0.0);
            add(nm(&format!("{sub}_pre.bias")), &[hc_mult], 0.1, 0.0);
            add(nm(&format!("{sub}_post.bias")), &[hc_mult], 0.1, 0.0);
            add(nm(&format!("{sub}_res.bias")), &[hc_mult, hc_mult], 0.2, 0.0);
        }
        if i < 3 {
            add(nm("kda_qkv.weight"), &[c_tot, d], 0.15, 0.0);
            add(nm("kda_conv1d.weight"), &[c_tot, conv_k], 0.15, 0.0);
            add(nm("kda_f_a.weight"), &[f_rank, d], 0.15, 0.0);
            add(nm("kda_f_b.weight"), &[hv * dk, f_rank], 0.15, 0.0);
            add(nm("kda_a_log"), &[hv], 0.2, -0.5);
            add(nm("kda_dt_bias"), &[hv * dk], 0.1, 0.0);
            add(nm("kda_beta.weight"), &[hv, d], 0.15, 0.0);
            add(nm("kda_g_a.weight"), &[g_rank, d], 0.15, 0.0);
            add(nm("kda_g_b.weight"), &[hv * dv, g_rank], 0.15, 0.0);
            add(nm("kda_norm.weight"), &[dv], 0.1, 1.0);
            add(nm("kda_out.weight"), &[d, hv * dv], 0.15, 0.0);
            add(nm("ffn_gate.weight"), &[ff_dense, d], 0.15, 0.0);
            add(nm("ffn_up.weight"), &[ff_dense, d], 0.15, 0.0);
            add(nm("ffn_down.weight"), &[d, ff_dense], 0.15, 0.0);
        } else {
            add(nm("attn_q_a.weight"), &[q_rank, d], 0.15, 0.0);
            add(nm("attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
            add(nm("attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.15, 0.0);
            add(nm("attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.15, 0.0);
            add(nm("attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
            add(nm("attn_k_b.weight"), &[h, d_c, d_nope], 0.15, 0.0);
            add(nm("attn_v_b.weight"), &[h, d_v, d_c], 0.15, 0.0);
            add(nm("attn_output.weight"), &[d, h * d_v], 0.15, 0.0);
            add(nm("indexer_q.weight"), &[idx_h * idx_d, d], 0.15, 0.0);
            add(nm("indexer_k.weight"), &[idx_d, d], 0.15, 0.0);
            add(nm("indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
            add(nm("indexer_weights.weight"), &[idx_h, d], 0.15, 0.0);
            add(nm("ffn_gate_inp.weight"), &[e, d], 0.15, 0.0);
            add(nm("exp_probs_b.bias"), &[e], 0.1, 0.0);
            add(nm("ffn_gate_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(nm("ffn_up_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(nm("ffn_down_exps.weight"), &[e, d, ff_moe], 0.15, 0.0);
            add(nm("ffn_gate_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(nm("ffn_up_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(nm("ffn_down_shexp.weight"), &[d, ff_sh], 0.15, 0.0);
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(&p).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();

    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    assert_recurrent_rewind_0ulp(&mut model, &[2, 6, 10, 14, 18], &[22, 26, 30], &[34, 38, 42], "glm5-kda-mla-dsa");
}

fn write_inkling2_ring_fixture(p: &Path, hd: usize, looped: bool) {
    let (d, h, hkv, d_rel, rel_ext, swa_w) = (32, 4, 2, 4, 8, 4);
    let (n_layers, res_blk, k_conv, n_exp, top_k, im, v_pad, v_unpad) = (if looped { 12 } else { 6 }, 2, 4, 4, 2, 32, 64, 50);
    let is_swa: Vec<_> = (0..n_layers).map(|i| if looped { (2..6).contains(&i) } else { i % 2 == 0 }).collect();
    let arch = if looped { "inkling2_loop" } else { "inkling2" };
    let key = |s: &str| format!("{arch}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("block_count"), Value::U32(n_layers as u32)),
        (key("context_length"), Value::U32(4096)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::U32(im as u32)),
        (key("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32; n_layers]))),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32; n_layers]))),
        (key("attention.key_length"), Value::U32(hd as u32)),
        (key("attention.value_length"), Value::U32(hd as u32)),
        (key("attention.key_length_swa"), Value::U32(hd as u32)),
        (key("attention.value_length_swa"), Value::U32(hd as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (key("rope.dimension_count"), Value::U32(0)),
        (key("vocab_size"), Value::U32(v_pad as u32)),
        (key("vocab_size_unpadded"), Value::U32(v_unpad as u32)),
        (key("expert_count"), Value::U32(n_exp as u32)),
        (key("expert_used_count"), Value::U32(top_k as u32)),
        (key("expert_feed_forward_length"), Value::U32(im as u32)),
        (key("expert_weights_scale"), Value::F32(8.0)),
        (key("activation.situ_beta"), Value::F32(4.0)),
        (key("activation.situ_linear_beta"), Value::F32(25.0)),
        (key("attn_res.block_size"), Value::U32(res_blk as u32)),
        (key("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (key("final_logit_softcapping"), Value::F32(30.0)),
        (key("attention.sliding_window"), Value::U32(swa_w as u32)),
        (key("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (key("attention.relative_length"), Value::U32(d_rel as u32)),
        (key("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (key("attention.qk_clip"), Value::F32(6.0)),
        (key("attention.relative_clip"), Value::F32(3.0)),
        (key("attention.log_scale_floor"), Value::U32(3)),
        (key("attention.log_scale_alpha"), Value::F32(0.25)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v_unpad).map(|i| format!("t{i}")).collect()))),
    ];
    if looped {
        md.extend([("loop.start", 2), ("loop.end", 6), ("loop.count", 10), ("loop.gate_rank", 4)]
            .map(|(name, value)| (key(name), Value::U32(value))));
    }
    let mut r = Rng::new(801);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, scale: f32| {
        let n: usize = dims.iter().product();
        let center = if name.ends_with("norm.weight") { 1.0 } else { 0.0 };
        blobs.push(f32_bytes(&rand_f32(&mut r, n, if center > 0.0 { 0.2 } else { scale }, center)));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    add("token_embd.weight".into(), vec![d, v_pad], 0.4);
    add("token_embd_norm.weight".into(), vec![d], 1.0);
    add("output_norm.weight".into(), vec![d], 1.0);
    add("output_res_query.weight".into(), vec![d], 0.5);
    add("output.weight".into(), vec![d, v_pad], 0.3);
    for (i, &swa) in is_swa.iter().enumerate() {
        let nm = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(nm("attn_q.weight"), vec![d, h * hd], 0.3);
        add(nm("attn_k.weight"), vec![d, hkv * hd], 0.3);
        add(nm("attn_v.weight"), vec![d, hkv * hd], 0.3);
        add(nm("attn_output.weight"), vec![h * hd, d], 0.3);
        add(nm("attn_gate.weight"), vec![d, h * hd], 0.4);
        add(nm("attn_rel.weight"), vec![d, h * d_rel], 0.4);
        add(nm("attn_sink_proj.weight"), vec![d, h], 0.5);
        add(nm("attn_q_clip.weight"), vec![hd, h], 1.0);
        add(nm("attn_rel_clip.weight"), vec![d_rel, h], 1.0);
        add(nm("attn_rel_bias.weight"), vec![d_rel, ext], 0.7);
        add(nm("attn_k_conv.weight"), vec![k_conv, hkv * hd], 0.3);
        add(nm("attn_v_conv.weight"), vec![k_conv, hkv * hd], 0.3);
        add(nm("attn_post_conv.weight"), vec![k_conv, d], 0.3);
        add(nm("ffn_post_conv.weight"), vec![k_conv, d], 0.3);
        if swa {
            add(nm("attn_norm.weight"), vec![d], 1.0);
        } else {
            add(nm("attn_q_inp_norm.weight"), vec![d], 1.0);
            add(nm("attn_k_inp_norm.weight"), vec![d], 1.0);
            add(nm("attn_v_inp_norm.weight"), vec![d], 1.0);
            add(nm("attn_k_conv_proj.weight"), vec![d, k_conv * hkv], 0.4);
            add(nm("attn_v_conv_proj.weight"), vec![d, k_conv * hkv], 0.4);
        }
        if i > 0 {
            add(nm("attn_res_query.weight"), if swa { vec![d] } else { vec![d, 3] }, 0.5);
        }
        add(nm("ffn_res_query.weight"), vec![d], 0.5);
        add(nm("ffn_norm.weight"), vec![d], 1.0);
        add(nm("ffn_gate_inp.weight"), vec![d, n_exp], 0.6);
        add(nm("exp_probs_b.bias"), vec![n_exp], 0.1);
        add(nm("ffn_gate_up_exps.weight"), vec![d, 2 * im, n_exp], 0.3);
        add(nm("ffn_down_exps.weight"), vec![im, d, n_exp], 0.3);
    }
    if looped {
        for i in 2..6 {
            add(format!("blk.{i}.loop_msg_query.weight"), vec![d, 4], 0.3);
            for branch in ["q", "k", "v", "ffn"] {
                let name = |part| format!("blk.{i}.loop_{branch}_ctrl_{part}.weight");
                add(name("down"), vec![2 * d, 4], 0.3);
                add(name("gain"), vec![4, d], 0.3);
                add(name("forget"), vec![4, d], 0.3);
            }
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(p).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn inkling2_conv_0ulp_rewind() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-rw-ink2", "ink2.gguf");
    write_inkling2_ring_fixture(&p, 8, false);
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    assert_recurrent_rewind_0ulp(&mut model, &[1, 5, 9, 13, 17, 21], &[25, 29, 33], &[35, 39, 43], "inkling2");
}
