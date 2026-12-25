#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Shared synthetic GGUF fixtures and reference oracles for `wsp_core::nh_mamba2_lfm2`.

use crate::write_dense_bf16;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::{Array, Device};
use std::path::Path;

pub(crate) const MAPPED_REFUSAL: &str =
    "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)";
pub(crate) const NH_ROUTED_ERR: &str = "wsp: routed expert down edits are not supported on Nemotron-H models";
pub(crate) const LFM2_OFFLOAD_ERR: &str = "wsp: exact pre-down probes are not supported for offloaded LFM2 experts";

pub(crate) fn safe_err(name: &str) -> String {
    format!("wsp: target {name} is frozen by default safe-target policy (decay/conv, MLA/DSA, mHC, or routed expert)")
}

pub(crate) fn lcg(n: usize, seed: &mut u64, scale: f32, offset: f32) -> Vec<f32> {
    (0..n).map(|_| {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        offset + (2.0 * (((*seed >> 40) as f32) / ((1u64 << 24) as f32)) - 1.0) * scale
    }).collect()
}

pub(crate) fn push_f32(out: &mut Vec<(TensorSpec, Vec<u8>)>, name: impl Into<String>, shape: &[usize], vals: &[f32]) {
    out.push((
        TensorSpec { name: name.into(), ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() },
        vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
    ));
}

pub(crate) fn write_gguf(path: &Path, md: &[(String, Value)], entries: &[(TensorSpec, Vec<u8>)]) {
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), md, specs).unwrap();
    for (_, b) in entries { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();
}

/// Tiny Nemotron-H (`D=32, H=4, P=8, G=2, N=8, K=4, NH=4, NKV=2, HD=8`).
/// `pattern`: `'M'` Mamba2, `'A'` NoPE Attention, `'F'` dense MLP, `'E'` MoE.
pub(crate) fn write_nh_gguf(path: &Path, pattern: &str, moe: bool, latent: bool, mut seed: u64, poison: Option<(usize, f32)>) {
    let (d, h, p, g, n, k, nh, nkv, hd, f, fs, e, topk, v) = (32usize, 4, 8, 2, 8, 4, 4, 2, 8, 24, 20, 4, 2, 32);
    let (di, cd, lat) = (h * p, h * p + 2 * g * n, 16usize);
    let arch = if moe { "nemotron_h_moe" } else { "nemotron_h" };
    let key = |s: &str| format!("{arch}.{s}");
    let ff: Vec<u32> = pattern.chars().map(|c| if matches!(c, 'F' | 'E') { f as u32 } else { 0 }).collect();
    let kv: Vec<u32> = pattern.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("block_count"), Value::U32(pattern.len() as u32)),
        (key("context_length"), Value::U32(64)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::Array(ArrayValue::U32(ff))),
        (key("attention.head_count"), Value::U32(nh as u32)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (key("attention.key_length"), Value::U32(hd as u32)),
        (key("attention.value_length"), Value::U32(hd as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("ssm.conv_kernel"), Value::U32(k as u32)),
        (key("ssm.state_size"), Value::U32(n as u32)),
        (key("ssm.group_count"), Value::U32(g as u32)),
        (key("ssm.inner_size"), Value::U32(di as u32)),
        (key("ssm.time_step_rank"), Value::U32(h as u32)),
        (key("vocab_size"), Value::U32(v as u32)),
    ];
    if moe {
        md.extend([
            (key("expert_count"), Value::U32(e as u32)),
            (key("expert_used_count"), Value::U32(topk as u32)),
            (key("expert_weights_norm"), Value::Bool(true)),
            (key("expert_weights_scale"), Value::F32(2.5)),
        ]);
    }
    let mut entries = Vec::new();
    let mut emb = lcg(v * d, &mut seed, 0.8, 0.0);
    if let Some((tok, bad)) = poison { for x in &mut emb[tok * d..(tok + 1) * d] { *x = bad; } }
    push_f32(&mut entries, "token_embd.weight", &[v, d], &emb);
    push_f32(&mut entries, "output_norm.weight", &[d], &lcg(d, &mut seed, 0.15, 1.0));
    push_f32(&mut entries, "output.weight", &[v, d], &lcg(v * d, &mut seed, 0.3, 0.0));
    for (i, ch) in pattern.chars().enumerate() {
        let pfx = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut entries, pfx("attn_norm.weight"), &[d], &lcg(d, &mut seed, 0.15, 1.0));
        match ch {
            'M' => {
                push_f32(&mut entries, pfx("ssm_in.weight"), &[di + cd + h, d], &lcg((di + cd + h) * d, &mut seed, 0.3, 0.0));
                push_f32(&mut entries, pfx("ssm_conv1d.weight"), &[cd, k], &lcg(cd * k, &mut seed, 0.4, 0.0));
                push_f32(&mut entries, pfx("ssm_conv1d.bias"), &[cd], &lcg(cd, &mut seed, 0.2, 0.0));
                push_f32(&mut entries, pfx("ssm_dt.bias"), &[h], &lcg(h, &mut seed, 0.4, -0.4));
                push_f32(&mut entries, pfx("ssm_a"), &[h, 1], &lcg(h, &mut seed, 0.3, -1.0));
                push_f32(&mut entries, pfx("ssm_d"), &[h, 1], &lcg(h, &mut seed, 0.2, 1.0));
                push_f32(&mut entries, pfx("ssm_norm.weight"), &[g, di / g], &lcg(di, &mut seed, 0.15, 1.0));
                push_f32(&mut entries, pfx("ssm_out.weight"), &[d, di], &lcg(d * di, &mut seed, 0.3, 0.0));
            }
            'A' => {
                push_f32(&mut entries, pfx("attn_q.weight"), &[nh * hd, d], &lcg(nh * hd * d, &mut seed, 0.35, 0.0));
                push_f32(&mut entries, pfx("attn_k.weight"), &[nkv * hd, d], &lcg(nkv * hd * d, &mut seed, 0.35, 0.0));
                push_f32(&mut entries, pfx("attn_v.weight"), &[nkv * hd, d], &lcg(nkv * hd * d, &mut seed, 0.35, 0.0));
                push_f32(&mut entries, pfx("attn_output.weight"), &[d, nh * hd], &lcg(d * nh * hd, &mut seed, 0.3, 0.0));
            }
            'F' => {
                push_f32(&mut entries, pfx("ffn_up.weight"), &[f, d], &lcg(f * d, &mut seed, 0.4, 0.1));
                push_f32(&mut entries, pfx("ffn_down.weight"), &[d, f], &lcg(d * f, &mut seed, 0.35, 0.0));
            }
            _ => {
                let l_dim = if latent { lat } else { d };
                push_f32(&mut entries, pfx("ffn_gate_inp.weight"), &[e, d], &lcg(e * d, &mut seed, 0.7, 0.0));
                push_f32(&mut entries, pfx("exp_probs_b.bias"), &[e], &lcg(e, &mut seed, 0.25, 0.0));
                if latent {
                    push_f32(&mut entries, pfx("ffn_latent_down.weight"), &[lat, d], &lcg(lat * d, &mut seed, 0.35, 0.0));
                    push_f32(&mut entries, pfx("ffn_latent_up.weight"), &[d, lat], &lcg(d * lat, &mut seed, 0.35, 0.0));
                }
                push_f32(&mut entries, pfx("ffn_up_exps.weight"), &[e, f, l_dim], &lcg(e * f * l_dim, &mut seed, 0.4, 0.1));
                push_f32(&mut entries, pfx("ffn_down_exps.weight"), &[e, l_dim, f], &lcg(e * l_dim * f, &mut seed, 0.35, 0.0));
                push_f32(&mut entries, pfx("ffn_up_shexp.weight"), &[fs, d], &lcg(fs * d, &mut seed, 0.4, 0.15));
                push_f32(&mut entries, pfx("ffn_down_shexp.weight"), &[d, fs], &lcg(d * fs, &mut seed, 0.35, 0.0));
            }
        }
    }
    write_gguf(path, &md, &entries);
}

/// 1-layer Attention Nemotron-H fixture whose token 2 produces an exact `+Inf` pre-mask dot score
/// while tokens 0 and 1 remain finite (`qpos = [0, 1]`, `toks = [0, 1, 2]`).
/// Returns `(emb, norm_w, wq, wk)` for the independent `reference` full-axis oracle.
pub(crate) fn write_nh_suffix_poison_gguf(path: &Path) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (d, nh, nkv, hd, v) = (32usize, 4, 2, 8, 8);
    let key = |s: &str| format!("nemotron_h.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("nemotron_h".into())),
        (key("block_count"), Value::U32(1)),
        (key("context_length"), Value::U32(16)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::Array(ArrayValue::U32(vec![0]))),
        (key("attention.head_count"), Value::U32(nh as u32)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![nkv as u32]))),
        (key("attention.key_length"), Value::U32(hd as u32)),
        (key("attention.value_length"), Value::U32(hd as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("ssm.conv_kernel"), Value::U32(4)),
        (key("ssm.state_size"), Value::U32(8)),
        (key("ssm.group_count"), Value::U32(2)),
        (key("ssm.inner_size"), Value::U32(32)),
        (key("ssm.time_step_rank"), Value::U32(4)),
        (key("vocab_size"), Value::U32(v as u32)),
    ];
    let mut emb = vec![0.0_f32; v * d];
    emb[0..d].fill(1e-10);
    emb[d..2 * d].fill(2e-10);
    emb[2 * d..3 * d].fill(1.0);
    let norm_w = vec![1.0_f32; d];
    let wq = vec![1e10_f32; nh * hd * d];
    let wk = vec![1e35_f32; nkv * hd * d];
    let mut entries = Vec::new();
    push_f32(&mut entries, "token_embd.weight", &[v, d], &emb);
    push_f32(&mut entries, "output_norm.weight", &[d], &norm_w);
    push_f32(&mut entries, "output.weight", &[v, d], &vec![0.1_f32; v * d]);
    push_f32(&mut entries, "blk.0.attn_norm.weight", &[d], &norm_w);
    push_f32(&mut entries, "blk.0.attn_q.weight", &[nh * hd, d], &wq);
    push_f32(&mut entries, "blk.0.attn_k.weight", &[nkv * hd, d], &wk);
    push_f32(&mut entries, "blk.0.attn_v.weight", &[nkv * hd, d], &vec![0.1_f32; nkv * hd * d]);
    push_f32(&mut entries, "blk.0.attn_output.weight", &[d, nh * hd], &vec![0.1_f32; d * nh * hd]);
    write_gguf(path, &md, &entries);
    (emb, norm_w, wq, wk)
}

/// Independent `reference` full-key-axis `[H, Q, T]` oracle for 1-layer NoPE Attention (F32).
#[allow(clippy::too_many_arguments)]
pub(crate) fn full_axis_attn_weights_oracle_f32(
    emb: &[f32], norm_w: &[f32], wq: &[f32], wk: &[f32],
    d: usize, nh: usize, nkv: usize, hd: usize, eps: f32,
    toks: &[u32], qpos: &[usize], assert_suffix_pos_inf: Option<usize>,
) -> Vec<u32> {
    let (t, q_len, g, scale) = (toks.len(), qpos.len(), nh / nkv, 1.0 / (hd as f32).sqrt());
    let mut q_all = vec![0.0_f32; t * nh * hd];
    let mut k_all = vec![0.0_f32; t * nkv * hd];
    for (ti, &tok) in toks.iter().enumerate() {
        let x = &emb[tok as usize * d..(tok as usize + 1) * d];
        let h = reference::norm::rms_norm_row(x, norm_w, eps);
        for row in 0..nh * hd {
            q_all[ti * nh * hd + row] = reference::linalg::dot_chain(d, |c| h[c], |c| wq[row * d + c]);
        }
        for row in 0..nkv * hd {
            k_all[ti * nkv * hd + row] = reference::linalg::dot_chain(d, |c| h[c], |c| wk[row * d + c]);
        }
    }
    let mut out_bits = Vec::with_capacity(nh * q_len * t);
    for hi in 0..nh {
        let kvh = hi / g;
        for &p in qpos {
            let qv = &q_all[(p * nh + hi) * hd..(p * nh + hi + 1) * hd];
            let mut scores = Vec::with_capacity(t);
            for j in 0..t {
                let kv = &k_all[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let raw = reference::linalg::dot_chain(hd, |dd| qv[dd], |dd| kv[dd]);
                if let Some(bad_j) = assert_suffix_pos_inf {
                    if j == bad_j {
                        assert!(raw.is_infinite() && raw.is_sign_positive(), "expected +Inf pre-mask score at suffix key {j}, got {raw}");
                    } else {
                        assert!(raw.is_finite(), "expected finite pre-mask score at key {j}, got {raw}");
                    }
                }
                let scaled = reference::ops::mul(raw, scale);
                scores.push(reference::ops::add(scaled, if j <= p { 0.0 } else { f32::NEG_INFINITY }));
            }
            for w in reference::norm::softmax_row(&scores) {
                out_bits.push(w.to_bits());
            }
        }
    }
    out_bits
}

/// Assert full `[H, Q, T]` shape, `key_offset == 0`, and exact `+0.0` bits (`0x0000_0000`) on every
/// masked key `j > qpos[qi]` (specifically covering suffix keys `j > max(qpos)`).
pub(crate) fn assert_full_axis_masked_zero(tap: &rustymetal::steer::AttentionWeightsTap, h: usize, qpos: &[usize], t: usize) {
    assert_eq!(tap.key_offset, 0);
    assert_eq!(tap.weights.shape(), &[h, qpos.len(), t]);
    let bits = tap.weights.to_bits().unwrap();
    for hi in 0..h {
        for (qi, &p) in qpos.iter().enumerate() {
            let row = &bits[(hi * qpos.len() + qi) * t..(hi * qpos.len() + qi + 1) * t];
            for (j, &b) in row.iter().enumerate() {
                if j > p {
                    assert_eq!(b, 0x0000_0000, "masked cell (h={hi}, q={p}, k={j}) expected +0.0 bits, got {b:#010x}");
                } else {
                    assert!(f32::from_bits(b).is_finite());
                }
            }
        }
    }
}

/// Tiny LFM2-MoE (`0=Conv, 1=Ffn(Dense), 2=Attention, 3=Ffn(Moe)` with `E=4, top_k=2, scale=2.25`).
pub(crate) fn write_lfm2_moe_gguf(path: &Path, mut seed: u64) {
    let (d, nh, nkv, hd, k, e, topk, ff, fe, v) = (32usize, 4, 2, 8, 3, 4, 2, 24, 20, 32);
    let key = |s: &str| format!("lfm2moe.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("lfm2moe".into())),
        (key("block_count"), Value::U32(2)),
        (key("context_length"), Value::U32(64)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::U32(ff as u32)),
        (key("attention.head_count"), Value::U32(nh as u32)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![0, nkv as u32]))),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("rope.freq_base"), Value::F32(10000.0)),
        (key("shortconv.l_cache"), Value::U32(k as u32)),
        (key("vocab_size"), Value::U32(v as u32)),
        (key("expert_count"), Value::U32(e as u32)),
        (key("expert_used_count"), Value::U32(topk as u32)),
        (key("expert_feed_forward_length"), Value::U32(fe as u32)),
        (key("leading_dense_block_count"), Value::U32(1)),
        (key("expert_gating_func"), Value::U32(2)),
        (key("expert_weights_scale"), Value::F32(2.25)),
    ];
    let mut entries = Vec::new();
    push_f32(&mut entries, "token_embd.weight", &[v, d], &lcg(v * d, &mut seed, 0.8, 0.0));
    push_f32(&mut entries, "token_embd_norm.weight", &[d], &lcg(d, &mut seed, 0.15, 1.0));
    push_f32(&mut entries, "output.weight", &[v, d], &lcg(v * d, &mut seed, 0.3, 0.0));
    for i in 0..2usize {
        let pfx = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut entries, pfx("attn_norm.weight"), &[d], &lcg(d, &mut seed, 0.15, 1.0));
        push_f32(&mut entries, pfx("ffn_norm.weight"), &[d], &lcg(d, &mut seed, 0.15, 1.0));
        if i == 0 {
            push_f32(&mut entries, pfx("shortconv.in_proj.weight"), &[3 * d, d], &lcg(3 * d * d, &mut seed, 0.35, 0.0));
            push_f32(&mut entries, pfx("shortconv.conv.weight"), &[d, k], &lcg(d * k, &mut seed, 0.5, 0.0));
            push_f32(&mut entries, pfx("shortconv.out_proj.weight"), &[d, d], &lcg(d * d, &mut seed, 0.3, 0.0));
            push_f32(&mut entries, pfx("ffn_gate.weight"), &[ff, d], &lcg(ff * d, &mut seed, 0.4, 0.1));
            push_f32(&mut entries, pfx("ffn_up.weight"), &[ff, d], &lcg(ff * d, &mut seed, 0.4, 0.1));
            push_f32(&mut entries, pfx("ffn_down.weight"), &[d, ff], &lcg(d * ff, &mut seed, 0.35, 0.0));
        } else {
            push_f32(&mut entries, pfx("attn_q.weight"), &[nh * hd, d], &lcg(nh * hd * d, &mut seed, 0.35, 0.0));
            push_f32(&mut entries, pfx("attn_k.weight"), &[nkv * hd, d], &lcg(nkv * hd * d, &mut seed, 0.35, 0.0));
            push_f32(&mut entries, pfx("attn_v.weight"), &[nkv * hd, d], &lcg(nkv * hd * d, &mut seed, 0.35, 0.0));
            push_f32(&mut entries, pfx("attn_output.weight"), &[d, nh * hd], &lcg(d * nh * hd, &mut seed, 0.3, 0.0));
            push_f32(&mut entries, pfx("attn_q_norm.weight"), &[hd], &lcg(hd, &mut seed, 0.2, 1.0));
            push_f32(&mut entries, pfx("attn_k_norm.weight"), &[hd], &lcg(hd, &mut seed, 0.2, 1.0));
            push_f32(&mut entries, pfx("ffn_gate_inp.weight"), &[e, d], &lcg(e * d, &mut seed, 0.9, 0.0));
            push_f32(&mut entries, pfx("exp_probs_b.bias"), &[e], &[0.9, -0.4, 0.25, -0.8]);
            push_f32(&mut entries, pfx("ffn_gate_exps.weight"), &[e, fe, d], &lcg(e * fe * d, &mut seed, 0.4, 0.1));
            push_f32(&mut entries, pfx("ffn_up_exps.weight"), &[e, fe, d], &lcg(e * fe * d, &mut seed, 0.4, 0.1));
            push_f32(&mut entries, pfx("ffn_down_exps.weight"), &[e, d, fe], &lcg(e * d * fe, &mut seed, 0.35, 0.0));
        }
    }
    write_gguf(path, &md, &entries);
}

pub(crate) fn exact_logits_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    let h = m.hidden_states(toks).unwrap();
    m.exact_logits_from_hidden(&h).unwrap().to_bits().unwrap()
}

pub(crate) fn lin_bits(l: &Linear) -> Vec<u32> {
    let Linear::Dense { w, .. } = l else { unreachable!() };
    w.to_bits().unwrap()
}

pub(crate) fn contrast_dir_f64(z: &Array, neg: &[usize], pos: &[usize], d: usize) -> Vec<f64> {
    let vals = z.to_vec().unwrap();
    let mean = |idxs: &[usize]| -> Vec<f64> {
        let mut acc = vec![0.0_f64; d];
        for &r in idxs { for c in 0..d { acc[c] += f64::from(vals[r * d + c]); } }
        for x in &mut acc { *x /= idxs.len() as f64; }
        acc
    };
    mean(neg).iter().zip(&mean(pos)).map(|(a, b)| a - b).collect()
}

pub(crate) fn attach_w0_identity(work: &Path, tag: &str, mut nh_model: LlamaModel) -> LlamaModel {
    let stub = work.join(format!("stub_{tag}"));
    let n_layers = nh_model.nemotron_h.as_ref().unwrap().layers.len();
    write_dense_bf16(&stub, n_layers, 32, 16, 0x5150_0001);
    let mut base = LlamaModel::load(&stub, Device::Cpu).unwrap();
    base.config = nh_model.config;
    base.embed = nh_model.embed;
    base.layers.clear();
    base.norm = nh_model.norm;
    base.lm_head = nh_model.lm_head;
    base.nemotron_h = nh_model.nemotron_h.take();
    base
}
