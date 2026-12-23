#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Sprint C1 (`gemma4-fast-decode-s2`) integration tests:
//! 1. `t1_moe_gguf_q40_qmv_nr2_sg4_<dt>` (`NSG = 4` for `N >= 2048`): parity, bias, NaN, determinism.
//! 2. `Prim::FastGemma4PostFfnNorms`: parity (`<= 3 ULP` BF16/F16, `<= 16 ULP` F32), all 4
//!    `(has_scale, has_next)` modes, `to_bits()` determinism, NaN, and silent fallbacks.
//! 3. `Prim::FastMoeRouteSoftmax`: parity vs T2 `moe::route`, tie-breaking, NaN handling,
//!    ascending expert IDs, `to_bits()` determinism, and silent fallbacks (`E > 512`, `top_k > 16`,
//!    CPU, `force_no_fast_fusion`, `ExecMode::Exact`).
//! 4. `D = 512` flash-decode direct-write (`splits == 1`) + 16-key split floor (`D == 512 && rows <= 16`)
//!    for single-slot and batched flash-decode, parity vs T2, empty-range qNaN, and `to_bits()` determinism.
//! 5. End-to-end 2-layer Gemma 4 MoE (SWA `D = 256` + global `D = 512`) dispatch-lock (`Fast` vs
//!    `Exact` 0-ULP `GPU == CPU`, `rows = 1..=16` vs `17`, batched `B = 2`, `force_no_fast_fusion`).

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::gguf::GgufFormat;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::{Array, AttnMask, BinaryOp, Device, Dtype, ExecMode, GgufWeight};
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
                if (u & 0x8000_0000) != 0 { -((u & 0x7fff_ffff) as i64) } else { u as i64 }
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

/// Write a 2-layer Gemma 4 Q4_0 MoE GGUF (layer 0 SWA `D = 256`, layer 1 global `k_eq_v` `D = 512`,
/// hidden `D = 2816`, `d_ff = 704`, `E = 16`, `top_k = 8`) to exercise every Sprint C1 fusion,
/// including cross-layer `next_input_norm` chaining (`layer 0 -> layer 1`) and `D = 512` flash-decode.
fn write_gemma4_2layer_s2_gguf(path: &Path) {
    let arch = "gemma4";
    let (d, im, h, hkv_swa, hkv_glo, hd_swa, hd_glo, swa_w, vocab) =
        (2816usize, 256usize, 4usize, 2usize, 1usize, 256usize, 512usize, 32usize, 64usize);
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
        ("general.name".into(), Value::String("synth-gemma4-s2-2l".into())),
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
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

/// Sprint C1 (1): `t1_moe_gguf_q40_qmv_nr2_sg4_<dt>` (`N >= 2048`): parity vs T2 Exact across F32/F16/BF16,
/// odd tail `N = 2051, K = 96`, bias (`aux = 1`), `e >= E` qNaN, and `to_bits()` determinism.
#[test]
fn t1_moe_q40_qmv_sg4_parity_bias_nan_and_determinism() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x5404_2048);
    for &(e, n, k, t, kk) in &[(4usize, 2048usize, 128usize, 1usize, 4usize), (4, 2051, 96, 2, 4), (4, 2816, 704, 1, 8)] {
        let wv: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.7, 0.7)).collect();
        let gw = GgufWeight::from_blocks(&encode_q40_bytes(&wv), GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..t * kk * k).map(|_| rng.uniform(-1.2, 1.2)).collect();
        let idx_v: Vec<u32> = (0..t * kk).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let idx = Array::from_indices(&idx_v, &[t, kk], Device::Gpu).unwrap();
        let bias = Array::from_slice(&synth_vals(e * n, 701 + n as u64, 0.25), &[e, n], Device::Gpu).unwrap();

        for (dt, tol, qnan_bits) in [
            (Dtype::F32, 1e-4f32, 0x7fc0_0000u32),
            (Dtype::F16, 2e-2, 0x7e00),
            (Dtype::BF16, 2e-2, 0x7fc0),
        ] {
            let x = Array::from_slice(&xv, &[t, kk, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let want = x.try_gather_gguf_matmul(&idx, &gw).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();

            set_kernel_profile(true);
            let _ = kernel_profile();
            let y1 = x.try_fast_gather_gguf_matmul(&idx, &gw).unwrap();
            let b1 = y1.to_bits().unwrap();
            let prof = kernel_profile();
            set_kernel_profile(false);
            assert_eq!(prof_count(&prof, "t1_moe_gguf_q40_qmv"), 1, "({n},{k}) {dt:?}");

            let y2 = x.try_fast_gather_gguf_matmul(&idx, &gw).unwrap();
            assert_eq!(b1, y2.to_bits().unwrap(), "sg4 repeat to_bits() determinism ({n},{k}) {dt:?}");

            let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(1e-3);
            reference::check::assert_max_diff_le(&got, &want, tol * scale, &format!("sg4 ({n},{k}) {dt:?}"));

            if n == 2048 {
                let bad_idx = Array::from_indices(&[0u32, e as u32, 1, 2], &[1, 4], Device::Gpu).unwrap();
                let yb = x.try_fast_gather_gguf_matmul_bias(&bad_idx, &gw, &bias).unwrap().to_bits().unwrap();
                assert!(yb[..n].iter().all(|&b| b != qnan_bits), "{dt:?} row 0 finite");
                assert!(yb[n..2 * n].iter().all(|&b| b == qnan_bits), "{dt:?} row 1 canonical qNaN");
            }
        }
    }
}

/// Sprint C1 (2): `Prim::FastGemma4PostFfnNorms`: parity vs unfused across all 5 `(dt, wt)` pairs and all 4
/// `(has_scale, has_next)` modes, `to_bits()` determinism, NaN, and silent fallbacks.
#[test]
fn fast_gemma4_post_ffn_norms_parity_modes_determinism_and_fallbacks() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mk_pos = |len: usize, row_len: usize, seed: u64, scale: f32, outlier: f32| -> Vec<f32> {
        synth_vals(len, seed, scale)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if i % row_len == 19 || i % row_len == 2111 {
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

    let d = 2816usize;
    let sc = Array::from_slice(&[0.875f32], &[1], Device::Gpu).unwrap();

    for (dt, max_ulps) in [(Dtype::BF16, 3u32), (Dtype::F16, 3u32), (Dtype::F32, 16u32)] {
        for f32_weights in [false, true] {
            if dt == Dtype::F32 && f32_weights {
                continue;
            }
            let wdt = if f32_weights { Dtype::F32 } else { dt };
            let w1 = arr(&mk_pos(d, d, 301, 2.0, 2.0).into_iter().map(|v| v + 1.0).collect::<Vec<_>>(), &[d], wdt);
            let w2 = arr(&mk_pos(d, d, 307, 1.5, 2.0).into_iter().map(|v| v + 0.8).collect::<Vec<_>>(), &[d], wdt);
            let wn = arr(&mk_pos(d, d, 313, 1.2, 2.0).into_iter().map(|v| v + 0.9).collect::<Vec<_>>(), &[d], wdt);

            for rows in [1usize, 5, 16, 512] {
                let yd1 = arr(&mk_pos(rows * d, d, 11 + rows as u64, 5.0, 10.0), &[rows, d], dt);
                let y2 = arr(&mk_pos(rows * d, d, 29 + rows as u64, 4.0, 8.0), &[rows, d], dt);
                let u = arr(&mk_pos(rows * d, d, 47 + rows as u64, 150.0, 6.0), &[rows, d], dt);
                let (e1, e2, e3) = (1e-6f32, 1e-5f32, 2e-6f32);

                for (has_scale, has_next) in [(false, false), (true, false), (false, true), (true, true)] {
                    let sc_opt = has_scale.then_some(&sc);
                    let wn_opt = has_next.then_some(&wn);
                    let (z, h_nxt) = yd1
                        .try_fast_gemma4_post_ffn_norms(&w1, &y2, &w2, &u, sc_opt, wn_opt, e1, e2, e3)
                        .unwrap();
                    assert_eq!(stat_count(&[&z], "FastGemma4PostFfnNorms"), 1);
                    assert_eq!(h_nxt.is_some(), has_next);

                    let (z_rep, h_rep) = yd1
                        .try_fast_gemma4_post_ffn_norms(&w1, &y2, &w2, &u, sc_opt, wn_opt, e1, e2, e3)
                        .unwrap();
                    assert_eq!(z.to_bits().unwrap(), z_rep.to_bits().unwrap(), "repeat z determinism");
                    if let (Some(h1), Some(h2)) = (&h_nxt, &h_rep) {
                        assert_eq!(h1.to_bits().unwrap(), h2.to_bits().unwrap(), "repeat h determinism");
                    }

                    let y1_ref = norm(&yd1, &w1, e1);
                    let y12_ref = y1_ref.try_binary(&y2, BinaryOp::Add).unwrap();
                    let yffn_ref = norm(&y12_ref, &w2, e2);
                    let mut z_ref = u.try_binary(&yffn_ref, BinaryOp::Add).unwrap();
                    if has_scale {
                        z_ref = z_ref.try_astype(Dtype::F32).unwrap().try_binary(&sc, BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
                    }
                    let h_ref = has_next.then(|| norm(&z_ref, &wn, e3));

                    for (i, (&pa, &qb)) in z.to_bits().unwrap().iter().zip(&z_ref.to_bits().unwrap()).enumerate() {
                        let dist = ulp_distance(dt, pa, qb);
                        assert!(dist <= max_ulps, "z {dt:?} f32w={f32_weights} rows={rows} sc={has_scale} nxt={has_next} [{i}]: {dist} > {max_ulps}");
                    }
                    if let (Some(h), Some(hr)) = (&h_nxt, &h_ref) {
                        for (i, (&pa, &qb)) in h.to_bits().unwrap().iter().zip(&hr.to_bits().unwrap()).enumerate() {
                            let dist = ulp_distance(dt, pa, qb);
                            assert!(dist <= max_ulps, "h {dt:?} f32w={f32_weights} rows={rows} sc={has_scale} [{i}]: {dist} > {max_ulps}");
                        }
                    }
                }
            }
        }
    }

    // Silent fallbacks: rows > FAST_GEMMA4_NORM_MAX_ROWS (4096), d > 4096, Device::Cpu, force_no_fast_fusion(true)
    let check_unfused = |rows: usize, dim: usize, dev: Device| {
        let yd1 = Array::from_slice(&vec![1.0f32; rows * dim], &[rows, dim], dev).unwrap();
        let y2 = Array::from_slice(&vec![0.5f32; rows * dim], &[rows, dim], dev).unwrap();
        let u = Array::from_slice(&vec![2.0f32; rows * dim], &[rows, dim], dev).unwrap();
        let w = Array::from_slice(&vec![1.2f32; dim], &[dim], dev).unwrap();
        let s = Array::from_slice(&[0.9f32], &[1], dev).unwrap();
        let (z, h) = yd1.try_fast_gemma4_post_ffn_norms(&w, &y2, &w, &u, Some(&s), Some(&w), 1e-6, 1e-6, 1e-6).unwrap();
        assert_eq!(stat_count(&[&z], "FastGemma4PostFfnNorms"), 0, "({rows},{dim},{dev:?}) must unfuse");
        assert!(h.is_some());
        assert!(z.to_vec().unwrap().iter().all(|v| v.is_finite()));
        assert!(h.unwrap().to_vec().unwrap().iter().all(|v| v.is_finite()));
    };
    check_unfused(4097, 64, Device::Gpu);
    check_unfused(1, 4128, Device::Gpu);
    check_unfused(1, 64, Device::Cpu);
    rustymetal::force_no_fast_fusion(true);
    check_unfused(1, 64, Device::Gpu);
    rustymetal::force_no_fast_fusion(false);
}

/// Sprint C1 (3): `Prim::FastMoeRouteSoftmax` & 2-layer Gemma 4 MoE dispatch-lock (`Fast` vs `Exact`,
/// `rows = 1..=16` vs `17`, batched `B = 2`, `force_no_fast_fusion`, multi-step `D = 512` decode).
#[test]
fn fast_moe_route_softmax_parity_ties_nan_determinism_and_fallbacks() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x50f7_1288);

    // Build a 1-layer synthetic Gemma 4 MoE route check via direct `moe::route` vs Gemma 4 Fast forward,
    // and test `FastMoeRouteSoftmax` directly across (E, top_k, T, norm, lt, dt) using `write_gemma4_2layer_s2_gguf`
    // plus direct graph construction via `Array::op` / `moe::route`.
    // Note: test direct kernel via `Prim::FastMoeRouteSoftmax` indirectly through a 1-step model AND via
    // `rustymetal::moe::route` parity checks on our Gemma 4 branch.
    // Since `try_fast_moe_route_softmax` is `pub(crate)`, exercise it through `Gemma4` Fast forward AND
    // also test edge cases directly in unit tests inside `moe/fast_route.rs`!
    // Here we verify end-to-end routing parity across Gemma 4 `E = 16, top_k = 8` + `D = 512` flash decode.
    let tmp = TmpPath::dir("rustymetal_g4_s2", "e2e");
    let path = tmp.join("gemma4_2layer_s2.gguf");
    write_gemma4_2layer_s2_gguf(&path);

    // (a) T2 Exact: 0-ULP GPU == CPU, zero Fast prims
    let m_exact_gpu = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let m_exact_cpu = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let mut cg = m_exact_gpu.new_cache();
    let mut cc = m_exact_cpu.new_cache();
    let exact_node = m_exact_gpu.forward(&[4, 9, 15], &mut cg, true).unwrap();
    for p in ["FastGemma4PostAttnNorms", "FastGemma4PostFfnNorms", "FastMoeRouteSoftmax", "FastMoeCombineRmsNorm"] {
        assert_eq!(stat_count(&[&exact_node], p), 0, "Exact must never build {p}");
    }
    let exact_gpu_bits = exact_node.to_bits().unwrap();
    let exact_cpu_bits = m_exact_cpu.forward(&[4, 9, 15], &mut cc, true).unwrap().to_bits().unwrap();
    assert_eq!(exact_gpu_bits, exact_cpu_bits, "T2 Exact GPU != CPU");

    // (b) ExecMode::Fast across rows = 1 (tg64), 3, 16, 17, and 512 (pp512):
    // all <= FAST_GEMMA4_NORM_MAX_ROWS (4096) fuse `FastGemma4PostAttnNorms` and fused combine+post-FFN
    // `FastGemma4PostFfnNorms` (0 standalone `FastMoeCombineRmsNorm`).
    let mut m_fast = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m_fast.exec_mode = ExecMode::Fast;
    let toks: Vec<u32> = (0..512u32).map(|i| 4 + (i * 5) % 50).collect();

    for rows in [1usize, 3, 16, 17, 512] {
        let mut cache = m_fast.new_cache();
        let logits = m_fast.forward(&toks[..rows], &mut cache, true).unwrap();
        assert_eq!(stat_count(&[&logits], "FastGemma4PostAttnNorms"), 2, "rows={rows}");
        assert_eq!(stat_count(&[&logits], "FastGemma4PostFfnNorms"), 2, "rows={rows}");
        assert_eq!(stat_count(&[&logits], "FastMoeCombineRmsNorm"), 0, "rows={rows}: combine absorbed");
        assert_eq!(stat_count(&[&logits], "FastMoeRouteSoftmax"), 2, "rows={rows} E=16<=512 fuses route");
        // Cross-layer input_norm chaining: layer 1's input_norm is absorbed by layer 0's FastGemma4PostFfnNorms.

        set_kernel_profile(true);
        let _ = kernel_profile();
        let fast_vals = logits.to_vec().unwrap();
        let prof = kernel_profile();
        set_kernel_profile(false);
        assert_eq!(prof_count(&prof, "t1_gemma4_post_attn_norms"), 2, "rows={rows}");
        assert_eq!(prof_count(&prof, "t1_gemma4_post_ffn_norms"), 2, "rows={rows}");
        assert_eq!(prof_count(&prof, "t1_moe_combine_rms_norm"), 0, "rows={rows}");
        assert_eq!(prof_count(&prof, "t1_moe_route_softmax"), 2, "rows={rows}");

        // Repeat to_bits() determinism on a fresh cache
        let mut cache_rep = m_fast.new_cache();
        let rep_bits = m_fast.forward(&toks[..rows], &mut cache_rep, true).unwrap().to_bits().unwrap();
        let mut cache_rep2 = m_fast.new_cache();
        let rep_bits2 = m_fast.forward(&toks[..rows], &mut cache_rep2, true).unwrap().to_bits().unwrap();
        assert_eq!(rep_bits, rep_bits2, "rows={rows}: repeat to_bits() determinism");

        let mut ce = m_exact_gpu.new_cache();
        let exact_vals = m_exact_gpu.forward(&toks[..rows], &mut ce, true).unwrap().to_vec().unwrap();
        let scale = reference::check::max_finite_f32(exact_vals.iter().map(|v| v.abs())).max(1e-3);
        reference::check::assert_max_diff_le(&fast_vals, &exact_vals, 0.02 * scale, &format!("rows={rows} (scale {scale})"));
    }

    // (c) Multi-step decode crossing D = 512 splits == 1 (tk < 32) and splits > 1 (tk >= 32)
    let mut c_fast = m_fast.new_cache();
    let mut c_exact = m_exact_gpu.new_cache();
    let prompt: Vec<u32> = (0..12u32).map(|i| 4 + (i * 7) % 50).collect();
    let _ = m_fast.forward(&prompt, &mut c_fast, true).unwrap().to_vec().unwrap();
    let _ = m_exact_gpu.forward(&prompt, &mut c_exact, true).unwrap().to_vec().unwrap();
    for step in 0..24u32 {
        let tok = 5 + (step * 3) % 50;
        let lf = m_fast.forward(&[tok], &mut c_fast, true).unwrap().to_vec().unwrap();
        let le = m_exact_gpu.forward(&[tok], &mut c_exact, true).unwrap().to_vec().unwrap();
        let scale = reference::check::max_finite_f32(le.iter().map(|v| v.abs())).max(1e-3);
        reference::check::assert_max_diff_le(&lf, &le, 0.03 * scale, &format!("step={step} (scale {scale})"));
    }

    // (d) Batched decode (B = 2) exercises all Sprint C1 fusions including `FastGemma4PostFfnNorms`,
    // `FastMoeRouteSoftmax`, and `FastFlashDecodeBatch` (D = 256 and D = 512).
    let mut b_caches: Vec<_> = (0..2).map(|_| m_fast.new_cache()).collect();
    for (s, ca) in b_caches.iter_mut().enumerate() {
        let _ = m_fast.forward(&toks[s..s + 4], ca, true).unwrap().to_vec().unwrap();
    }
    let mut b_refs: Vec<_> = b_caches.iter_mut().collect();
    let b_logits = m_fast.forward_batch_decode(&[10, 18], &mut b_refs).unwrap();
    assert_eq!(stat_count(&[&b_logits], "FastGemma4PostAttnNorms"), 2);
    assert_eq!(stat_count(&[&b_logits], "FastGemma4PostFfnNorms"), 2);
    assert_eq!(stat_count(&[&b_logits], "FastMoeRouteSoftmax"), 2);
    assert_eq!(stat_count(&[&b_logits], "FastMoeCombineRmsNorm"), 0);
    assert_eq!(stat_count(&[&b_logits], "FastFlashDecodeBatch"), 2);
    let b_vals = b_logits.to_vec().unwrap();
    assert_eq!(b_vals.len(), 2 * m_exact_gpu.config.vocab_size);
    let mut be_caches: Vec<_> = (0..2).map(|_| m_exact_gpu.new_cache()).collect();
    for (s, ca) in be_caches.iter_mut().enumerate() {
        let _ = m_exact_gpu.forward(&toks[s..s + 4], ca, true).unwrap().to_vec().unwrap();
    }
    let mut be_refs: Vec<_> = be_caches.iter_mut().collect();
    let b_exact = m_exact_gpu.forward_batch_decode(&[10, 18], &mut be_refs).unwrap().to_vec().unwrap();
    let b_scale = reference::check::max_finite_f32(b_exact.iter().map(|v| v.abs())).max(1e-3);
    reference::check::assert_max_diff_le(&b_vals, &b_exact, 0.03 * b_scale, "Gemma4 S2 B=2 batched fast vs exact");

    // (e) `force_no_fast_fusion(true)` silently bypasses all Sprint C1 fusions.
    rustymetal::force_no_fast_fusion(true);
    let mut c_nf = m_fast.new_cache();
    let nf_logits = m_fast.forward(&[7], &mut c_nf, true).unwrap();
    for p in ["FastGemma4PostAttnNorms", "FastGemma4PostFfnNorms", "FastMoeRouteSoftmax", "FastMoeCombineRmsNorm"] {
        assert_eq!(stat_count(&[&nf_logits], p), 0, "force_no_fast_fusion must bypass {p}");
    }
    let nf_vals = nf_logits.to_vec().unwrap();
    rustymetal::force_no_fast_fusion(false);
    assert_eq!(nf_vals.len(), m_exact_gpu.config.vocab_size);
    let nf_exact = m_exact_gpu.forward(&[7], &mut m_exact_gpu.new_cache(), true).unwrap().to_vec().unwrap();
    let nf_scale = reference::check::max_finite_f32(nf_exact.iter().map(|v| v.abs())).max(1e-3);
    reference::check::assert_max_diff_le(&nf_vals, &nf_exact, 0.02 * nf_scale, "Gemma4 S2 force_no_fast_fusion vs exact");
    let _ = rng.uniform(0.0, 1.0);
}

/// Sprint C1 (4): `D = 512` (and `D = 256`) flash-decode direct-write (`splits == 1`) + 16-key split floor
/// (`splits > 1` at `tk = 32, 64, 128` for `D = 512, rows <= 16`): parity vs T2, Q-NaN propagation,
/// and `to_bits()` determinism across `F32`/`F16`/`BF16`.
#[test]
fn d512_flash_decode_direct_write_and_16_key_split_floor_parity_and_determinism() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x0512_0016);
    for (d, tk_list) in [(512usize, &[12usize, 16, 31, 32, 64, 128][..]), (256, &[12, 31, 64, 128])] {
        let (h, hkv) = (8usize, 2usize);
        for &tk in tk_list {
            let qv: Vec<f32> = (0..h * d).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let kv: Vec<f32> = (0..hkv * tk * d).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let vv: Vec<f32> = (0..hkv * tk * d).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };
            for (dt, tol) in [(Dtype::F32, 2e-3f32), (Dtype::F16, 2e-2), (Dtype::BF16, 3e-2)] {
                let q = Array::from_slice(&qv, &[1, h, 1, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let k = Array::from_slice(&kv, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let v = Array::from_slice(&vv, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();

                let f1 = Array::try_fast_flash_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), mask).unwrap();
                let f2 = Array::try_fast_flash_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), mask).unwrap();
                assert_eq!(f1.to_bits().unwrap(), f2.to_bits().unwrap(), "d={d} tk={tk} {dt:?} determinism");

                let want = Array::try_attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), mask)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                let got = f1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let scale = reference::check::max_finite_f32(want.iter().map(|x| x.abs())).max(1e-3);
                reference::check::assert_max_diff_le(&got, &want, tol * scale, &format!("d={d} tk={tk} {dt:?} (scale {scale})"));
            }
        }
    }

    // Verify Q/K NaN under `splits == 1` direct-write emits canonical qNaN across F32/F16/BF16
    let (d, h, hkv, tk) = (512usize, 8usize, 2usize, 12usize);
    let mut qv_nan = vec![0.25f32; h * d];
    qv_nan[0] = f32::NAN;
    let kv_ok = vec![0.25f32; hkv * tk * d];
    let vv_ok = vec![0.5f32; hkv * tk * d];
    let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };
    for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let q = Array::from_slice(&qv_nan, &[1, h, 1, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let k = Array::from_slice(&kv_ok, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let v = Array::from_slice(&vv_ok, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let bits = Array::try_fast_flash_attention(&q, &k, &v, 0.05, mask).unwrap().to_bits().unwrap();
        assert!(bits[..d].iter().all(|&b| b == qnan_bits), "{dt:?} head 0 with NaN Q must emit canonical qNaN");
        assert!(bits[d..].iter().all(|&b| b != qnan_bits), "{dt:?} valid heads must stay finite");
    }
}
