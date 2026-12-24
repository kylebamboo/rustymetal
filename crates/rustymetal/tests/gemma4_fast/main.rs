#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated Gemma 4 Fast decode, norms, and PLE/KV-share integration suite.
//!
//! Shares a single `OnceLock` 2-layer Gemma 4 Q4_0 MoE fixture across S1 & S2 dispatch-lock
//! suites and serializes all process-global kernel-profile / fusion-flag / dispatch-counter
//! tests behind ONE binary-wide `TELEMETRY_LOCK`.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::{Array, Dtype};
use std::sync::{Mutex, OnceLock};
use tmp_path::TmpPath;

pub(crate) static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct KernelProfileGuard;

impl KernelProfileGuard {
    pub(crate) fn start() -> Self {
        rustymetal::alloc::set_kernel_profile(true);
        let _ = rustymetal::alloc::kernel_profile();
        Self
    }

    pub(crate) fn finish(self) -> Vec<(String, usize, f64)> {
        rustymetal::alloc::kernel_profile()
    }
}

impl Drop for KernelProfileGuard {
    fn drop(&mut self) {
        rustymetal::alloc::set_kernel_profile(false);
    }
}

pub(crate) struct NoFastFusionGuard;

impl NoFastFusionGuard {
    pub(crate) fn enable() -> Self {
        rustymetal::force_no_fast_fusion(true);
        Self
    }
}

impl Drop for NoFastFusionGuard {
    fn drop(&mut self) {
        rustymetal::force_no_fast_fusion(false);
    }
}

pub(crate) fn stat_count(roots: &[&Array], name: &str) -> usize {
    rustymetal::graph_stats(roots)
        .into_iter()
        .find(|(n, _)| n == name)
        .map_or(0, |(_, c)| c)
}

pub(crate) fn prof_count(prof: &[(String, usize, f64)], label: &str) -> usize {
    prof.iter().find(|(n, _, _)| n == label).map_or(0, |(_, c, _)| *c)
}

/// Exact IEEE-754 integer ULP distance between two finite values stored as raw `to_bits()` words.
pub(crate) fn ulp_distance(dt: Dtype, a: u32, b: u32) -> u32 {
    match dt {
        Dtype::BF16 | Dtype::F16 => {
            let ord16 = |u: u32| -> i32 {
                let u = (u & 0xffff) as i32;
                if (u & 0x8000) != 0 { -(u & 0x7fff) } else { u }
            };
            (ord16(a) - ord16(b)).unsigned_abs()
        }
        Dtype::F32 => {
            let ord32 = |u: u32| -> i64 {
                if (u & 0x8000_0000) != 0 { -((u & 0x7fff_ffff) as i64) } else { u as i64 }
            };
            (ord32(a) - ord32(b)).unsigned_abs() as u32
        }
        Dtype::U32 => a.abs_diff(b),
    }
}

pub(crate) fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

/// Encode `vals` (`len % 32 == 0`) into GGUF `Q4_0` 18-byte blocks (2B f16 `d` + 16B nibbles).
pub(crate) fn encode_q40_bytes(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 18);
    for blk in vals.as_chunks::<32>().0 {
        let amax = reference::check::max_finite_f32(blk.iter().map(|&v| v.abs()));
        let d = amax / 7.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
        out.extend_from_slice(&d_f16.to_le_bytes());
        for i in 0..16 {
            let q0 = ((blk[i] * id + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((blk[i + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

pub(crate) fn encode_q80_bytes(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = reference::check::max_finite_f32(blk.iter().map(|&v| v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

/// Shared `OnceLock` encoded bytes of a 2-layer Gemma 4 Q4_0 MoE GGUF (layer 0 SWA `D = 256`,
/// layer 1 global `k_eq_v` `D = 512`, hidden `D = 2816` >= 2048, compact `eff = 128`, `E = 16`,
/// `top_k = 8`), materialized into a caller-owned `TmpPath` so no temp directory leaks on exit.
/// Reused across S1 and S2 dispatch-lock tests; full `N >= 2048` / `d_ff = 704` kernel unit
/// coverage remains in `s1_decode` & `s2_decode`.
pub(crate) fn shared_gemma4_2layer_gguf() -> TmpPath {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = BYTES.get_or_init(build_gemma4_2layer_gguf_bytes);
    let tmp = TmpPath::new("rustymetal_g4_fast_shared", "gemma4_2layer_shared.gguf");
    std::fs::write(&tmp, bytes).unwrap();
    tmp
}

fn build_gemma4_2layer_gguf_bytes() -> Vec<u8> {
    let arch = "gemma4";
    let (d, im, h, hkv_swa, hkv_glo, hd_swa, hd_glo, swa_w, vocab) =
        (2816usize, 256usize, 4usize, 2usize, 1usize, 256usize, 512usize, 32usize, 64usize);
    let (n_exp, top_k, eff) = (16usize, 8usize, 128usize);
    let tok_strs: Vec<String> = (0..vocab)
        .map(|i| match i {
            0 => "<pad>".into(),
            1 => "<eos>".into(),
            2 => "<bos>".into(),
            3 => "<unk>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..vocab).map(|i| if i <= 3 { 3 } else { 1 }).collect();
    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-gemma4-shared-2l".into())),
        (k("block_count"), Value::U32(2)),
        (k("context_length"), Value::U32(1024)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv_swa as u32, hkv_glo as u32]))),
        (k("attention.key_length"), Value::U32(hd_glo as u32)),
        (k("attention.value_length"), Value::U32(hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![true, false]))),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
    ];

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let seed = std::cell::Cell::new(9100u64);
    let next_seed = || {
        let s = seed.get() + 1;
        seed.set(s);
        s
    };
    let push_f32 = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: &str, dims: Vec<usize>, vals: Vec<f32>| {
        let bytes: Vec<u8> = vals.into_iter().flat_map(f32::to_le_bytes).collect();
        entries.push((TensorSpec { name: name.into(), ty: GgmlType::F32, dims }, bytes));
    };
    let add_q40 = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: &str, dims: Vec<usize>, scale: f32| {
        let n_el: usize = dims.iter().product();
        let vals = synth_vals(n_el, next_seed(), scale);
        entries.push((TensorSpec { name: name.into(), ty: GgmlType::Q4_0, dims }, encode_q40_bytes(&vals)));
    };
    let add_norm = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: &str, n: usize| {
        let vals: Vec<f32> = synth_vals(n, next_seed(), 0.2).into_iter().map(|v| 1.0 + v).collect();
        push_f32(entries, name, vec![n], vals);
    };

    add_q40(&mut entries, "token_embd.weight", vec![d, vocab], 0.25);
    add_norm(&mut entries, "output_norm.weight", d);

    for (l, (is_swa, hkv, hd)) in [(true, hkv_swa, hd_swa), (false, hkv_glo, hd_glo)].into_iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        add_norm(&mut entries, &p("attn_norm.weight"), d);
        add_q40(&mut entries, &p("attn_q.weight"), vec![d, h * hd], 0.15);
        add_q40(&mut entries, &p("attn_k.weight"), vec![d, hkv * hd], 0.15);
        if is_swa {
            add_q40(&mut entries, &p("attn_v.weight"), vec![d, hkv * hd], 0.15);
        }
        add_q40(&mut entries, &p("attn_output.weight"), vec![h * hd, d], 0.15);
        add_norm(&mut entries, &p("attn_q_norm.weight"), hd);
        add_norm(&mut entries, &p("attn_k_norm.weight"), hd);
        add_norm(&mut entries, &p("post_attention_norm.weight"), d);
        add_norm(&mut entries, &p("ffn_norm.weight"), d);
        add_q40(&mut entries, &p("ffn_gate.weight"), vec![d, im], 0.15);
        add_q40(&mut entries, &p("ffn_up.weight"), vec![d, im], 0.15);
        add_q40(&mut entries, &p("ffn_down.weight"), vec![im, d], 0.15);
        add_norm(&mut entries, &p("post_ffw_norm.weight"), d);
        push_f32(&mut entries, &p("layer_output_scale.weight"), vec![1], vec![0.88 + 0.04 * l as f32]);
        push_f32(&mut entries, &p("ffn_gate_inp.weight"), vec![d, n_exp], synth_vals(d * n_exp, next_seed(), 0.25));
        push_f32(
            &mut entries,
            &p("ffn_gate_inp.scale"),
            vec![d],
            synth_vals(d, next_seed(), 0.15).into_iter().map(|v| 1.05 + v).collect(),
        );
        add_q40(&mut entries, &p("ffn_gate_up_exps.weight"), vec![d, 2 * eff, n_exp], 0.2);
        add_q40(&mut entries, &p("ffn_down_exps.weight"), vec![eff, d, n_exp], 0.2);
        push_f32(
            &mut entries,
            &p("ffn_down_exps.scale"),
            vec![n_exp],
            (0..n_exp).map(|i| 0.7 + 0.03 * i as f32).collect(),
        );
        add_norm(&mut entries, &p("pre_ffw_norm_2.weight"), d);
        add_norm(&mut entries, &p("post_ffw_norm_1.weight"), d);
        add_norm(&mut entries, &p("post_ffw_norm_2.weight"), d);
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(Vec::new(), &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap()
}

mod fast_norms;
mod ple_kvshare;
mod s1_decode;
mod s2_decode;
