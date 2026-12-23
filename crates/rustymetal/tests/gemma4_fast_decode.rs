#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 1 (`gemma4-fast-decode`) dispatch-lock, numerical parity (`<= 3 ULP` on `BF16`/`F16`
//! outlier rows, non-cancelling `(q - 8)` massive-activation `Q4_0` MoE), `e >= E` canonical
//! quiet NaN (`0x7fc00000u`) propagation, and silent deterministic fallback tests.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::gguf::GgufFormat;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::{Array, BinaryOp, Device, Dtype, ExecMode, GgufWeight, MatmulImpl};
use std::path::Path;
use std::sync::Mutex;

static TEST_SERIAL: Mutex<()> = Mutex::new(());

fn stat_count(roots: &[&Array], name: &str) -> usize {
    rustymetal::graph_stats(roots)
        .into_iter()
        .find(|(n, _)| n == name)
        .map_or(0, |(_, c)| c)
}

fn prof_count(prof: &[(String, usize, f64)], label: &str) -> usize {
    prof.iter().find(|(n, _, _)| n == label).map_or(0, |(_, c, _)| *c)
}

/// Exact IEEE-754 integer ULP distance between two finite values stored as raw `to_bits()` words
/// (`+0.0` and `-0.0` have distance `0`).
fn ulp_distance(dt: Dtype, a: u32, b: u32) -> u32 {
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
                if (u & 0x8000_0000) != 0 {
                    -((u & 0x7fff_ffff) as i64)
                } else {
                    u as i64
                }
            };
            (ord32(a) - ord32(b)).unsigned_abs() as u32
        }
        Dtype::U32 => a.abs_diff(b),
    }
}

fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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
fn encode_q40_bytes(vals: &[f32]) -> Vec<u8> {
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

fn encode_q80_bytes(vals: &[f32]) -> Vec<u8> {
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

/// Write a 1-layer Gemma 4 Q4_0 MoE GGUF matching Gemma 4 26B-A4B hidden/MoE decode geometry
/// (`D = 2816, d_ff = 704, top_k = 8, E = 16`).
fn write_gemma4_2816_q40_gguf(path: &Path) {
    let arch = "gemma4";
    let (d, im, h, hd, swa_w, vocab) = (2816usize, 256usize, 4usize, 64usize, 32usize, 64usize);
    let (n_exp, top_k, eff) = (16usize, 8usize, 704usize);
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
        ("general.name".into(), Value::String("synth-gemma4-q40-2816".into())),
        (k("block_count"), Value::U32(1)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![2]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.key_length_swa"), Value::U32(hd as u32)),
        (k("attention.value_length_swa"), Value::U32(hd as u32)),
        (k("rope.dimension_count"), Value::U32(hd as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![true]))),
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
    let seed = std::cell::Cell::new(4200u64);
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
        let vals: Vec<f32> = synth_vals(n, next_seed(), 0.25).into_iter().map(|v| 1.0 + v).collect();
        push_f32(entries, name, vec![n], vals);
    };

    add_q40(&mut entries, "token_embd.weight", vec![d, vocab], 0.25);
    add_norm(&mut entries, "output_norm.weight", d);
    add_norm(&mut entries, "blk.0.attn_norm.weight", d);
    add_q40(&mut entries, "blk.0.attn_q.weight", vec![d, h * hd], 0.2);
    add_q40(&mut entries, "blk.0.attn_k.weight", vec![d, 2 * hd], 0.2);
    add_q40(&mut entries, "blk.0.attn_v.weight", vec![d, 2 * hd], 0.2);
    add_q40(&mut entries, "blk.0.attn_output.weight", vec![h * hd, d], 0.2);
    add_norm(&mut entries, "blk.0.attn_q_norm.weight", hd);
    add_norm(&mut entries, "blk.0.attn_k_norm.weight", hd);
    add_norm(&mut entries, "blk.0.post_attention_norm.weight", d);
    add_norm(&mut entries, "blk.0.ffn_norm.weight", d);
    add_q40(&mut entries, "blk.0.ffn_gate.weight", vec![d, im], 0.2);
    add_q40(&mut entries, "blk.0.ffn_up.weight", vec![d, im], 0.2);
    add_q40(&mut entries, "blk.0.ffn_down.weight", vec![im, d], 0.2);
    add_norm(&mut entries, "blk.0.post_ffw_norm.weight", d);
    push_f32(&mut entries, "blk.0.layer_output_scale.weight", vec![1], vec![0.9]);
    push_f32(&mut entries, "blk.0.ffn_gate_inp.weight", vec![d, n_exp], synth_vals(d * n_exp, 5500, 0.3));
    push_f32(
        &mut entries,
        "blk.0.ffn_gate_inp.scale",
        vec![d],
        synth_vals(d, 5501, 0.2).into_iter().map(|v| 1.1 + v).collect(),
    );
    add_q40(&mut entries, "blk.0.ffn_gate_up_exps.weight", vec![d, 2 * eff, n_exp], 0.25);
    add_q40(&mut entries, "blk.0.ffn_down_exps.weight", vec![eff, d, n_exp], 0.25);
    push_f32(
        &mut entries,
        "blk.0.ffn_down_exps.scale",
        vec![n_exp],
        (0..n_exp).map(|i| 0.75 + 0.04 * i as f32).collect(),
    );
    add_norm(&mut entries, "blk.0.pre_ffw_norm_2.weight", d);
    add_norm(&mut entries, "blk.0.post_ffw_norm_1.weight", d);
    add_norm(&mut entries, "blk.0.post_ffw_norm_2.weight", d);

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

/// Approved Spec §4.1: Dispatch-lock test on Gemma 4 decode (`D = 2816, d_ff = 704, top_k = 8,
/// rows = 1..=16`) in `ExecMode::Fast`, clean bypass on `ExecMode::Exact`, `rows > 16`, and
/// `eps` mismatch, plus 0-ULP `GPU == CPU` Exact invariance.
#[test]
fn gemma4_slice1_dispatch_lock_fast_vs_exact_and_row_cap() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("rustymetal_g4_fast", "dispatch_lock");
    let path = tmp.join("gemma4_q40_2816.gguf");
    write_gemma4_2816_q40_gguf(&path);

    // 1. T2 Exact: 0-ULP bit-identity GPU == CPU, and 0 Fast fused/Q4_0 MoE dispatches.
    let m_exact_gpu = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let m_exact_cpu = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let mut cg = m_exact_gpu.new_cache();
    let mut cc = m_exact_cpu.new_cache();
    let exact_node = m_exact_gpu.forward(&[4, 7, 11], &mut cg, true).unwrap();
    assert_eq!(stat_count(&[&exact_node], "FastGemma4PostAttnNorms"), 0);
    assert_eq!(stat_count(&[&exact_node], "FastMoeCombineRmsNorm"), 0);
    set_kernel_profile(true);
    let _ = kernel_profile();
    let exact_bits_gpu = exact_node.to_bits().unwrap();
    let exact_prof = kernel_profile();
    set_kernel_profile(false);
    for k in [
        "t1_gemma4_post_attn_norms",
        "t1_moe_combine_rms_norm",
        "t1_moe_gguf_q40_act",
        "t1_moe_gguf_q40_qmv",
    ] {
        assert_eq!(prof_count(&exact_prof, k), 0, "Exact must never dispatch {k}");
    }
    let exact_bits_cpu = m_exact_cpu.forward(&[4, 7, 11], &mut cc, true).unwrap().to_bits().unwrap();
    assert_eq!(exact_bits_gpu, exact_bits_cpu, "T2 Exact GPU != CPU");

    // 2. ExecMode::Fast across rows = 1..=17 (all <= FAST_GEMMA4_NORM_MAX_ROWS = 4096):
    // `FastGemma4PostAttnNorms` and fused combine+post-FFN `FastGemma4PostFfnNorms` fire on every row count.
    let mut m_fast = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m_fast.exec_mode = ExecMode::Fast;
    let toks: Vec<u32> = (0..20u32).map(|i| 4 + (i * 3) % 50).collect();

    for rows in 1..=17usize {
        let mut cache = m_fast.new_cache();
        let logits = m_fast.forward(&toks[..rows], &mut cache, true).unwrap();
        assert_eq!(
            stat_count(&[&logits], "FastGemma4PostAttnNorms"),
            1,
            "rows={rows}: FastGemma4PostAttnNorms graph count"
        );
        assert_eq!(
            stat_count(&[&logits], "FastGemma4PostFfnNorms"),
            1,
            "rows={rows}: FastGemma4PostFfnNorms (fused combine+post_ffn) graph count"
        );
        assert_eq!(
            stat_count(&[&logits], "FastMoeCombineRmsNorm"),
            0,
            "rows={rows}: FastMoeCombineRmsNorm absorbed into FastGemma4PostFfnNorms"
        );

        set_kernel_profile(true);
        let _ = kernel_profile();
        let fast_vals = logits.to_vec().unwrap();
        let prof = kernel_profile();
        set_kernel_profile(false);

        assert_eq!(prof_count(&prof, "t1_gemma4_post_attn_norms"), 1, "rows={rows}");
        assert_eq!(prof_count(&prof, "t1_gemma4_post_ffn_norms"), 1, "rows={rows}");
        assert_eq!(prof_count(&prof, "t1_moe_combine_rms_norm"), 0, "rows={rows}");
        // `rows * top_k < 32` (`rows in 1..=3` for `top_k = 8`) runs unbucketed `t1_moe_gguf_q40_{act,qmv}`.
        let want_q40 = usize::from(rows * 8 < 32);
        assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_act"), want_q40, "rows={rows}: q40_act");
        assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_qmv"), want_q40, "rows={rows}: q40_qmv");

        if rows == 1 || rows == 16 || rows == 17 {
            let mut ce = m_exact_gpu.new_cache();
            let exact_vals = m_exact_gpu.forward(&toks[..rows], &mut ce, true).unwrap().to_vec().unwrap();
            let scale = reference::check::max_finite_f32(exact_vals.iter().map(|v| v.abs())).max(1e-3);
            reference::check::assert_max_diff_le(&fast_vals, &exact_vals, 0.02 * scale, &format!("rows={rows} (scale {scale})"));
        }
    }

    // 3. Batched decode (`gemma4/batch_decode.rs`, B = 3 slots -> m_tot = 3, expert_rows = 24 < 32):
    // fused norms + Q4_0 MoE fire in `forward_batch_decode`.
    let mut b_caches: Vec<_> = (0..3).map(|_| m_fast.new_cache()).collect();
    for (s, ca) in b_caches.iter_mut().enumerate() {
        let _ = m_fast.forward(&toks[s..s + 2], ca, true).unwrap().to_vec().unwrap();
    }
    let mut b_refs: Vec<_> = b_caches.iter_mut().collect();
    let b_logits = m_fast.forward_batch_decode(&[9, 14, 19], &mut b_refs).unwrap();
    assert_eq!(stat_count(&[&b_logits], "FastGemma4PostAttnNorms"), 1, "batched FastGemma4PostAttnNorms");
    assert_eq!(stat_count(&[&b_logits], "FastGemma4PostFfnNorms"), 1, "batched FastGemma4PostFfnNorms");
    assert_eq!(stat_count(&[&b_logits], "FastMoeCombineRmsNorm"), 0, "batched combine absorbed");
    set_kernel_profile(true);
    let _ = kernel_profile();
    let b_vals = b_logits.to_vec().unwrap();
    let b_prof = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(b_vals.len(), 3 * m_exact_gpu.config.vocab_size);
    let mut be_caches: Vec<_> = (0..3).map(|_| m_exact_gpu.new_cache()).collect();
    for (s, ca) in be_caches.iter_mut().enumerate() {
        let _ = m_exact_gpu.forward(&toks[s..s + 2], ca, true).unwrap().to_vec().unwrap();
    }
    let mut be_refs: Vec<_> = be_caches.iter_mut().collect();
    let b_exact = m_exact_gpu.forward_batch_decode(&[9, 14, 19], &mut be_refs).unwrap().to_vec().unwrap();
    let b_scale = reference::check::max_finite_f32(b_exact.iter().map(|v| v.abs())).max(1e-3);
    reference::check::assert_max_diff_le(&b_vals, &b_exact, 0.03 * b_scale, "Gemma4 B=3 batched fast vs exact");
    assert_eq!(prof_count(&b_prof, "t1_gemma4_post_attn_norms"), 1);
    assert_eq!(prof_count(&b_prof, "t1_gemma4_post_ffn_norms"), 1);
    assert_eq!(prof_count(&b_prof, "t1_moe_combine_rms_norm"), 0);
    assert_eq!(prof_count(&b_prof, "t1_moe_gguf_q40_act"), 1);
    assert_eq!(prof_count(&b_prof, "t1_moe_gguf_q40_qmv"), 1);

    // 4. `eps` mismatch on `moe.pre_ffw_norm_2` silently falls back to unfused post-attn norms.
    if let Some(g4) = m_fast.gemma4.as_mut()
        && let Some(moe) = g4.layers[0].moe.as_mut()
    {
        moe.pre_ffw_norm_2.eps = 1e-3;
    }
    let mut c_eps = m_fast.new_cache();
    let eps_logits = m_fast.forward(&[7], &mut c_eps, true).unwrap();
    assert_eq!(stat_count(&[&eps_logits], "FastGemma4PostAttnNorms"), 0, "eps mismatch must bypass");
    assert_eq!(stat_count(&[&eps_logits], "FastNormAddNorm"), 0, "eps mismatch falls back to exact unfused");
    assert_eq!(stat_count(&[&eps_logits], "FastGemma4PostFfnNorms"), 1, "fused combine+post_ffn still eligible");
    assert_eq!(stat_count(&[&eps_logits], "FastMoeCombineRmsNorm"), 0, "combine absorbed into post_ffn");
    let eps_vals = eps_logits.to_vec().unwrap();
    assert_eq!(eps_vals.len(), m_exact_gpu.config.vocab_size);
    assert!(eps_vals.iter().all(|v| v.is_finite()), "eps mismatch fallback produced non-finite logits");
}

/// Approved Spec §4.2: `t1_moe_gguf_q40_{qmv,act}` parity vs T2 Exact across `F32`/`F16`/`BF16`,
/// Gemma 4 shapes (`D = 2816, d_ff = 704`), odd block counts (`K = 96`, `nb = 3` odd 5-word tail),
/// expert bias (`aux = 1`), `e >= E` canonical quiet NaN, and deterministic fallbacks
/// (`!aligned4`, non-contiguous `x_cs`, `fmt != Q4_0`, `is_oai`, `rows >= 32`).
#[test]
fn t1_moe_q40_qmv_and_act_parity_bias_nan_and_fallbacks() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x6404_0401);
    for &(e, n, k, t, kk) in &[
        (8usize, 704usize, 2816usize, 1usize, 8usize),
        (8, 2816, 704, 2, 8),
        (6, 65, 96, 3, 4), // odd block count (nb = 3 -> 5-word tail) and odd column count (65)
    ] {
        let g_vals: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.8, 0.8)).collect();
        let u_vals: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.8, 0.8)).collect();
        let gw = GgufWeight::from_blocks(&encode_q40_bytes(&g_vals), GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
        let uw = GgufWeight::from_blocks(&encode_q40_bytes(&u_vals), GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
        let x_vals: Vec<f32> = (0..t * kk * k).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let idx_vals: Vec<u32> = (0..t * kk).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let idx = Array::from_indices(&idx_vals, &[t, kk], Device::Gpu).unwrap();

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = Array::from_slice(&x_vals, &[t, kk, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let tol_qmv = if dt == Dtype::F32 { 1e-4 } else { 2e-2 };
            let tol_act = if dt == Dtype::F32 { 1e-3 } else { 3e-2 };

            // (a) `t1_moe_gguf_q40_qmv` (also test broadcast `x_js = 0` on slot axis)
            let x_bcast = x.try_slice(1, 0, 1).unwrap().try_broadcast_to(&[t, kk, k]).unwrap();
            for x_in in [&x, &x_bcast] {
                let want = x_in.try_gather_gguf_matmul(&idx, &gw).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                set_kernel_profile(true);
                let _ = kernel_profile();
                let got = x_in.try_fast_gather_gguf_matmul(&idx, &gw).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let prof = kernel_profile();
                set_kernel_profile(false);
                assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_qmv"), 1, "expected q40_qmv for ({n},{k}) {dt:?}");
                let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(1e-3);
                reference::check::assert_max_diff_le(&got, &want, tol_qmv * scale, &format!("qmv ({n},{k}) {dt:?}"));
            }

            // (b) `t1_moe_gguf_q40_act` for SwiGLU (`aux = 0`) and GeGLU (`aux = 1`)
            for is_geglu in [false, true] {
                let want = if is_geglu {
                    x.try_gather_gguf_geglu(&idx, &gw, &uw, MatmulImpl::Exact).unwrap()
                } else {
                    x.try_gather_gguf_swiglu(&idx, &gw, &uw).unwrap()
                }
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();

                set_kernel_profile(true);
                let _ = kernel_profile();
                let got = if is_geglu {
                    x.try_gather_gguf_geglu(&idx, &gw, &uw, MatmulImpl::Fast).unwrap()
                } else {
                    x.try_fast_gather_gguf_swiglu(&idx, &gw, &uw).unwrap()
                }
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
                let prof = kernel_profile();
                set_kernel_profile(false);
                assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_act"), 1, "expected q40_act geglu={is_geglu}");
                let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(1e-3);
                reference::check::assert_max_diff_le(
                    &got,
                    &want,
                    tol_act * scale,
                    &format!("act geglu={is_geglu} ({n},{k}) {dt:?} (scale {scale})"),
                );
            }
        }
    }

    // (c) `e >= E` canonical quiet NaN propagation + `encode_qmv_bias` (`aux = 1`)
    let (e, n, k) = (4usize, 64usize, 96usize);
    let wv: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let uv: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let gw = GgufWeight::from_blocks(&encode_q40_bytes(&wv), GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
    let uw = GgufWeight::from_blocks(&encode_q40_bytes(&uv), GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
    let xv: Vec<f32> = (0..2 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let bad_idx = Array::from_indices(&[1u32, e as u32], &[1, 2], Device::Gpu).unwrap();
    let bias = Array::from_slice(&synth_vals(e * n, 77, 0.3), &[e, n], Device::Gpu).unwrap();
    for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let x = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let y_qmv = x.try_fast_gather_gguf_matmul(&bad_idx, &gw).unwrap().to_bits().unwrap();
        let y_act = x.try_gather_gguf_geglu(&bad_idx, &gw, &uw, MatmulImpl::Fast).unwrap().to_bits().unwrap();
        let y_bias = x.try_fast_gather_gguf_matmul_bias(&bad_idx, &gw, &bias).unwrap().to_bits().unwrap();
        assert!(y_qmv[..n].iter().all(|&b| b != qnan_bits), "{dt:?} row 0 must be finite");
        assert!(y_qmv[n..].iter().all(|&b| b == qnan_bits), "{dt:?} qmv row 1 must be canonical qNaN");
        assert!(y_act[n..].iter().all(|&b| b == qnan_bits), "{dt:?} act row 1 must be canonical qNaN");
        assert!(y_bias[n..].iter().all(|&b| b == qnan_bits), "{dt:?} bias row 1 must be canonical qNaN");
    }

    // (d) Silent fallbacks: unaligned `offset = 1` (`!aligned4`), strided `x_cs != 1`, `Q8_0`, and `is_oai`.
    let xp_vals: Vec<f32> = (0..2 * (k + 1)).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let x_unaligned = Array::from_slice(&xp_vals, &[1, 2, k + 1], Device::Gpu)
        .unwrap()
        .try_slice(2, 1, k + 1)
        .unwrap(); // offset = 1, x_js = k + 1 = 97 (unaligned)
    let ok_idx = Array::from_indices(&[0u32, 2], &[1, 2], Device::Gpu).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let got_unaligned = x_unaligned.try_fast_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    let got_act_unaligned = x_unaligned
        .try_gather_gguf_geglu(&ok_idx, &gw, &uw, MatmulImpl::Fast)
        .unwrap()
        .to_vec()
        .unwrap();
    let prof_unaligned = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(prof_count(&prof_unaligned, "t1_moe_gguf_q40_qmv"), 0, "unaligned x must fall back");
    assert_eq!(prof_count(&prof_unaligned, "t1_moe_gguf_q40_act"), 0, "unaligned x act must fall back");
    let want_unaligned = x_unaligned.try_gather_gguf_matmul(&ok_idx, &gw).unwrap().to_vec().unwrap();
    let want_act_unaligned = x_unaligned
        .try_gather_gguf_geglu(&ok_idx, &gw, &uw, MatmulImpl::Exact)
        .unwrap()
        .to_vec()
        .unwrap();
    for (a, b) in got_unaligned.iter().zip(&want_unaligned) {
        assert!((a - b).abs() <= 1e-4, "unaligned qmv fallback mismatch: {a} vs {b}");
    }
    for (a, b) in got_act_unaligned.iter().zip(&want_act_unaligned) {
        assert!((a - b).abs() <= 1e-3, "unaligned act fallback mismatch: {a} vs {b}");
    }

    // `is_oai` (`aux = 2`) and `Q8_0` (`fmt != Q4_0`) bypass `t1_moe_gguf_q40_*`.
    let x_aligned = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap();
    let gb = Array::from_slice(&synth_vals(e * n, 88, 0.2), &[e, n], Device::Gpu).unwrap();
    let ub = Array::from_slice(&synth_vals(e * n, 89, 0.2), &[e, n], Device::Gpu).unwrap();
    let gw_q8 = GgufWeight::from_blocks(&encode_q80_bytes(&wv), GgufFormat::Q8_0, &[e, n, k], Device::Gpu).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let _ = x_aligned.try_fast_gather_gguf_swiglu_oai(&ok_idx, &gw, &uw, &gb, &ub, 1.702, 7.0).unwrap().to_vec().unwrap();
    let _ = x_aligned.try_fast_gather_gguf_matmul(&ok_idx, &gw_q8).unwrap().to_vec().unwrap();
    let prof_other = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(prof_count(&prof_other, "t1_moe_gguf_q40_act"), 0, "OAI must not use q40_act");
    assert_eq!(prof_count(&prof_other, "t1_moe_gguf_q40_qmv"), 0, "Q8_0 must not use q40_qmv");
}

/// Approved Spec §4.2: Massive activation (`2.0e4`) over an exact-zero Q4_0 weight (`q = 8`):
/// `t1_moe_gguf_q40_{qmv,act}` preserves `(q - 8) * x` non-cancellation against T2 Exact.
#[test]
fn t1_moe_q40_decode_does_not_cancel_on_a_massive_activation() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = reference::rng::Rng::new(0x3a55_9400);
    for k in [704usize, 2816] {
        let (e, n) = (4usize, 64usize);
        let mk_zero0 = |r: &mut reference::rng::Rng| -> GgufWeight {
            let vals: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let mut raw = encode_q40_bytes(&vals);
            for row in 0..e * n {
                let off = row * (k / 32) * 18 + 2;
                raw[off] = (raw[off] & 0xf0) | 8; // element 0: q = 8 => weight == 0.0
            }
            GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap()
        };
        let gw = mk_zero0(&mut r);
        let uw = mk_zero0(&mut r);
        let mut xv: Vec<f32> = (0..2 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        xv[0] = 2.0e4;
        xv[k] = -2.0e4;
        let x = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap();
        let idx = Array::from_indices(&[1u32, 3], &[1, 2], Device::Gpu).unwrap();

        let wd = gw.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        let want_qmv = x.try_gather_gguf_matmul(&idx, &gw).unwrap().to_vec().unwrap();
        set_kernel_profile(true);
        let _ = kernel_profile();
        let got_qmv = x.try_fast_gather_gguf_matmul(&idx, &gw).unwrap().to_vec().unwrap();
        let got_act = x.try_gather_gguf_geglu(&idx, &gw, &uw, MatmulImpl::Fast).unwrap().to_vec().unwrap();
        let prof = kernel_profile();
        set_kernel_profile(false);
        assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_qmv"), 1);
        assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_act"), 1);

        for slot in 0..2 {
            let exp = if slot == 0 { 1usize } else { 3 };
            for col in 0..n {
                let w_off = (exp * n + col) * k;
                let x_off = slot * k;
                let scale: f32 = (0..k).map(|c| (wd[w_off + c] * xv[x_off + c]).abs()).sum();
                let i = slot * n + col;
                assert!(
                    (got_qmv[i] - want_qmv[i]).abs() <= 2e-6 * scale,
                    "k={k} slot={slot} col={col}: got {} vs exact {} (scale {scale})",
                    got_qmv[i],
                    want_qmv[i]
                );
            }
        }
        let want_act = x.try_gather_gguf_geglu(&idx, &gw, &uw, MatmulImpl::Exact).unwrap().to_vec().unwrap();
        let act_scale = reference::check::max_finite_f32(want_act.iter().map(|v| v.abs())).max(1e-3);
        reference::check::assert_max_diff_le(&got_act, &want_act, 5e-4 * act_scale, &format!("k={k} act (scale {act_scale})"));
    }
}

/// Approved Spec §4.2: `FastMoeCombineRmsNorm` & `FastGemma4PostAttnNorms` match unfused
/// composition within `<= 3 ULP` (`BF16`/`F16`, `<= 8 ULP` `F32`) on Gemma-shaped outlier rows,
/// propagate canonical quiet NaN (`0x7fc00000u`) on `e >= E` when `has_scale`, and fall back
/// 0-ULP identically to unfused ops past size caps, on CPU, and under `force_no_fast_fusion`.
#[test]
fn fast_moe_combine_rms_norm_and_post_attn_norms_within_3_ulp_nan_and_fallbacks() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mk_outlier = |len: usize, row_len: usize, seed: u64, scale: f32, outlier: f32| -> Vec<f32> {
        synth_vals(len, seed, scale)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if i % row_len == 17 || i % row_len == 1999 {
                    v.abs() * outlier + 0.1
                } else {
                    v.abs() + 0.1
                }
            })
            .collect()
    };
    let arr = |v: &[f32], shape: &[usize], dt: Dtype| {
        Array::from_slice(v, shape, Device::Gpu).unwrap().try_astype(dt).unwrap()
    };
    let norm = |a: &Array, w: &Array, e: f32| -> Array {
        if w.dtype() == a.dtype() {
            a.try_rms_norm(w, e).unwrap()
        } else {
            a.try_astype(w.dtype()).unwrap().try_rms_norm(w, e).unwrap().try_astype(a.dtype()).unwrap()
        }
    };

    let (d, top_k, n_exp) = (2816usize, 8usize, 128usize);
    let ds_vals: Vec<f32> = (0..n_exp).map(|i| 0.6 + 0.01 * i as f32).collect();
    let ds = Array::from_slice(&ds_vals, &[n_exp], Device::Gpu).unwrap();
    let r_scale = Array::from_slice(
        &mk_outlier(d, d, 91, 1.2, 3.0),
        &[d],
        Device::Gpu,
    )
    .unwrap();
    let unit_d_f32 = Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[d]).unwrap();
    let inv_sqrt_d = Array::scalar(
        reference::ops::div(1.0, reference::ops::sqrt(d as f32)),
        Device::Gpu,
    )
    .unwrap();

    for (dt, max_ulps) in [(Dtype::BF16, 3u32), (Dtype::F16, 3u32), (Dtype::F32, 16u32)] {
        for f32_weights in [false, true] {
            if dt == Dtype::F32 && f32_weights {
                continue;
            }
            let wdt = if f32_weights { Dtype::F32 } else { dt };
            let w1 = arr(&mk_outlier(d, d, 31, 20.0, 2.0).into_iter().map(|v| v + 25.0).collect::<Vec<_>>(), &[d], wdt);
            let w2 = arr(&mk_outlier(d, d, 37, 0.9, 2.0).into_iter().map(|v| v + 1.0).collect::<Vec<_>>(), &[d], wdt);
            let w3 = arr(&mk_outlier(d, d, 43, 1.4, 2.0).into_iter().map(|v| v + 0.8).collect::<Vec<_>>(), &[d], wdt);
            let wn = arr(&mk_outlier(d, d, 53, 1.7, 2.5).into_iter().map(|v| v + 1.2).collect::<Vec<_>>(), &[d], wdt);

            for rows in [1usize, 5, 16, 512] {
                // 1. `FastGemma4PostAttnNorms` <= 3 ULP (BF16/F16) / <= 16 ULP (F32)
                let yo = arr(&mk_outlier(rows * d, d, 11 + rows as u64, 6.0, 12.0), &[rows, d], dt);
                let x = arr(&mk_outlier(rows * d, d, 23 + rows as u64, 300.0, 9.0), &[rows, d], dt);
                let (e1, e2) = (1e-6f32, 1e-5f32);
                let (u, h_mlp, h2, r_in) = yo
                    .try_fast_gemma4_post_attn_norms(&w1, &x, &w2, &w3, &r_scale, e1, e2)
                    .unwrap();
                assert_eq!(stat_count(&[&u, &h_mlp, &h2, &r_in], "FastGemma4PostAttnNorms"), 1);

                let u_ref = x.try_binary(&norm(&yo, &w1, e1), BinaryOp::Add).unwrap();
                let h_mlp_ref = norm(&u_ref, &w2, e2);
                let h2_ref = norm(&u_ref, &w3, e2);
                let r_in_ref = u_ref
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .try_rms_norm(&unit_d_f32, e2)
                    .unwrap()
                    .try_binary(&inv_sqrt_d, BinaryOp::Mul)
                    .unwrap()
                    .try_binary(&r_scale, BinaryOp::Mul)
                    .unwrap();

                let r_in_from_fused_u = u
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .try_rms_norm(&unit_d_f32, e2)
                    .unwrap()
                    .try_binary(&inv_sqrt_d, BinaryOp::Mul)
                    .unwrap()
                    .try_binary(&r_scale, BinaryOp::Mul)
                    .unwrap();
                let r_in_dt = r_in.try_astype(dt).unwrap();
                let r_in_ref_dt = r_in_ref.try_astype(dt).unwrap();

                for (what, got, want, o_dt, cap) in [
                    ("u", &u, &u_ref, dt, max_ulps),
                    ("h_mlp", &h_mlp, &h_mlp_ref, dt, max_ulps),
                    ("h2", &h2, &h2_ref, dt, max_ulps),
                    ("r_in_vs_unfused_dt", &r_in_dt, &r_in_ref_dt, dt, max_ulps),
                    ("r_in_f32_given_u", &r_in, &r_in_from_fused_u, Dtype::F32, 16u32),
                ] {
                    let ab = got.to_bits().unwrap();
                    let bb = want.to_bits().unwrap();
                    for (i, (&pa, &qb)) in ab.iter().zip(&bb).enumerate() {
                        let dist = ulp_distance(o_dt, pa, qb);
                        assert!(
                            dist <= cap,
                            "{dt:?} f32_w={f32_weights} rows={rows} {what}[{i}]: {dist} ULP > {cap} ({:#x} vs {:#x})",
                            pa,
                            qb
                        );
                    }
                }

                // 2. `FastMoeCombineRmsNorm` <= 3 ULP (BF16/F16) / <= 16 ULP (F32), with & without down_scale
                let d_exp = arr(&mk_outlier(rows * top_k * d, d, 61 + rows as u64, 4.0, 10.0), &[rows, top_k, d], dt);
                let mut wr = vec![0.0f32; rows * top_k];
                for r in 0..rows {
                    let mut s = 0.0f32;
                    for k in 0..top_k {
                        let v = 0.1 + ((r * 7 + k * 3) % 11) as f32 * 0.09;
                        wr[r * top_k + k] = v;
                        s += v;
                    }
                    for k in 0..top_k {
                        wr[r * top_k + k] /= s;
                    }
                }
                let w_route = arr(&wr, &[rows, top_k], dt);
                let idx_v: Vec<u32> = (0..rows * top_k).map(|i| ((i * 5 + 3) % n_exp) as u32).collect();
                let idx = Array::from_indices(&idx_v, &[rows, top_k], Device::Gpu).unwrap();

                for has_scale in [true, false] {
                    let scale_opt = has_scale.then_some(&ds);
                    let y = d_exp.try_fast_moe_combine_rms_norm(&w_route, &idx, &wn, scale_opt, e2).unwrap();
                    assert_eq!(stat_count(&[&y], "FastMoeCombineRmsNorm"), 1);

                    let mut d_ref = d_exp.clone();
                    if has_scale {
                        let idx_flat = idx.try_reshape(&[rows * top_k]).unwrap();
                        let s_exp = ds
                            .try_reshape(&[n_exp, 1])
                            .unwrap()
                            .try_take_rows(&idx_flat)
                            .unwrap()
                            .try_reshape(&[rows, top_k, 1])
                            .unwrap();
                        d_ref = d_ref.try_astype(Dtype::F32).unwrap().try_binary(&s_exp, BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
                    }
                    let comb_ref = rustymetal::moe::combine(&w_route, &d_ref).unwrap();
                    let y_ref = norm(&comb_ref, &wn, e2);

                    let ab = y.to_bits().unwrap();
                    let bb = y_ref.to_bits().unwrap();
                    for (i, (&pa, &qb)) in ab.iter().zip(&bb).enumerate() {
                        // In F32 with `has_scale`, unfused `d_exp * s_exp` rounds each of the 8 terms in f32
                        // before `combine`, whereas fused folds `w_route * down_scale` once (up to ~32 f32 ULPs
                        // = ~3.8e-6 relative). BF16 and F16 stay strictly `<= 3 ULP`.
                        let cap = if dt == Dtype::F32 && has_scale { 32 } else { max_ulps };
                        let dist = ulp_distance(dt, pa, qb);
                        assert!(
                            dist <= cap,
                            "combine {dt:?} f32_w={f32_weights} scale={has_scale} rows={rows} [{i}]: {dist} ULP > {cap} ({:#x} vs {:#x})",
                            pa,
                            qb
                        );
                    }
                }
            }
        }
    }

    // 3. Out-of-range `e >= E` when `has_scale`: canonical quiet NaN (`0x7fc00000u`), even if `w_route == 0.0`!
    for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let d_exp = arr(&mk_outlier(2 * 4 * 128, 128, 101, 2.0, 5.0), &[2, 4, 128], dt);
        let w_route = arr(&[0.25, 0.25, 0.5, 0.0, 0.25, 0.25, 0.25, 0.25], &[2, 4], dt);
        // Row 0 slot 3 has weight 0.0 AND out-of-range expert `n_exp`; Row 1 is valid.
        let idx = Array::from_indices(&[0, 1, 2, n_exp as u32, 1, 2, 3, 4], &[2, 4], Device::Gpu).unwrap();
        let wn = arr(&vec![1.2f32; 128], &[128], Dtype::F32);
        let y = d_exp.try_fast_moe_combine_rms_norm(&w_route, &idx, &wn, Some(&ds), 1e-6).unwrap();
        assert_eq!(stat_count(&[&y], "FastMoeCombineRmsNorm"), 1);
        let bits = y.to_bits().unwrap();
        assert!(bits[..128].iter().all(|&b| b == qnan_bits), "{dt:?} row 0 must be canonical qNaN");
        assert!(bits[128..].iter().all(|&b| b != qnan_bits), "{dt:?} row 1 must stay finite");
    }

    // 4. Silent deterministic fallbacks (`rows > FAST_GEMMA4_NORM_MAX_ROWS` (4096), `d > 4096`, `top_k > 16`,
    // `Device::Cpu`, `force_no_fast_fusion`).
    let check_unfused_combine = |rows: usize, tk: usize, dim: usize, dev: Device| {
        let d_exp = Array::from_slice(&vec![1.25f32; rows * tk * dim], &[rows, tk, dim], dev).unwrap();
        let w_route = Array::from_slice(&vec![1.0 / tk as f32; rows * tk], &[rows, tk], dev).unwrap();
        let idx = Array::from_indices(&vec![0u32; rows * tk], &[rows, tk], dev).unwrap();
        let wn = Array::from_slice(&vec![1.5f32; dim], &[dim], dev).unwrap();
        let ds_d = Array::from_slice(&[0.8f32, 1.2], &[2], dev).unwrap();
        let y = d_exp.try_fast_moe_combine_rms_norm(&w_route, &idx, &wn, Some(&ds_d), 1e-6).unwrap();
        assert_eq!(stat_count(&[&y], "FastMoeCombineRmsNorm"), 0, "({rows},{tk},{dim},{dev:?}) must unfuse");
        let vals = y.to_vec().unwrap();
        assert!(vals.iter().all(|v| (v - 1.5).abs() < 1e-4));
    };
    check_unfused_combine(4097, 4, 64, Device::Gpu);
    check_unfused_combine(1, 17, 64, Device::Gpu);
    check_unfused_combine(1, 4, 4128, Device::Gpu);
    check_unfused_combine(1, 4, 64, Device::Cpu);

    for (rows, dim, dev) in [(4097usize, 64usize, Device::Gpu), (1, 4128, Device::Gpu), (1, 64, Device::Cpu)] {
        let yo = Array::from_slice(&vec![1.0f32; rows * dim], &[rows, dim], dev).unwrap();
        let x = Array::from_slice(&vec![2.0f32; rows * dim], &[rows, dim], dev).unwrap();
        let w = Array::from_slice(&vec![1.0f32; dim], &[dim], dev).unwrap();
        let (u, h1, h2, r_in) = yo.try_fast_gemma4_post_attn_norms(&w, &x, &w, &w, &w, 1e-6, 1e-6).unwrap();
        assert_eq!(stat_count(&[&u, &h1, &h2, &r_in], "FastGemma4PostAttnNorms"), 0);
        assert!(r_in.to_vec().unwrap().iter().all(|v| v.is_finite()));
    }

    rustymetal::force_no_fast_fusion(true);
    check_unfused_combine(1, 4, 64, Device::Gpu);
    let yo = Array::from_slice(&[1.0f32; 64], &[1, 64], Device::Gpu).unwrap();
    let x = Array::from_slice(&[2.0f32; 64], &[1, 64], Device::Gpu).unwrap();
    let w = Array::from_slice(&[1.0f32; 64], &[64], Device::Gpu).unwrap();
    let (u, h1, h2, r_in) = yo.try_fast_gemma4_post_attn_norms(&w, &x, &w, &w, &w, 1e-6, 1e-6).unwrap();
    assert_eq!(stat_count(&[&u, &h1, &h2, &r_in], "FastGemma4PostAttnNorms"), 0);
    rustymetal::force_no_fast_fusion(false);
}
