#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Standalone acceptance tests for `fused-qkv-rmsnorm-rope` (`Prim::FastQkvRmsNormRope`,
//! `t1_qkv_rms_norm_rope_<dt>_<wt>`, `qkv_norm_rope_t1.metal`):
//! - All 9 `(dt, wt) in {f32, f16, bf16}^2`
//! - `D in {64, 128, 256, 512}` (+ non-power-of-2 even `D = 96`)
//! - Partial `rope_dim < D` (Gemma 4 global `rope_dim = 128, D = 512`) and `rope_dim = 0`
//! - `traditional in {false, true}`, `v_unit_norm in {false, true}`, Q-only & `k_eq_v`
//! - `B in {1, 4}`, `T in {1, 7, 512}`, stacked QKV zero-copy views (`Projections::Fused`)
//! - `0-ULP` T1 repeat determinism, `0-ULP` raw-V copy, `0-ULP` T2 Exact GPU == CPU
//! - `force_no_fast_fusion` fallback + `nn/model.rs` (Qwen3-style) and `gemma4.rs` end-to-end parity.

#[path = "support/gemma4_safetensors.rs"]
mod gemma4_safetensors;
#[path = "support/tmp_path.rs"]
mod tmp_path;

use reference::rng::Rng;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, Device, Dtype, ExecMode, safetensors};
use std::sync::Mutex;
use tmp_path::TmpPath;

static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

struct ProfileGuard;
impl ProfileGuard {
    fn start() -> Self {
        set_kernel_profile(true);
        let _ = kernel_profile();
        Self
    }
    fn finish(self) -> Vec<(String, usize, f64)> {
        kernel_profile()
    }
}
impl Drop for ProfileGuard {
    fn drop(&mut self) {
        set_kernel_profile(false);
    }
}

struct NoFusionGuard;
impl NoFusionGuard {
    fn enable() -> Self {
        rustymetal::force_no_fast_fusion(true);
        Self
    }
}
impl Drop for NoFusionGuard {
    fn drop(&mut self) {
        rustymetal::force_no_fast_fusion(false);
    }
}

fn tol_for(dt: Dtype) -> f32 {
    match dt {
        Dtype::F32 => 1e-4,
        Dtype::F16 => 3e-3,
        Dtype::BF16 => 1.5e-2,
        _ => unreachable!(),
    }
}

fn check_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{label}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        assert!(
            diff <= tol + tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} > tol={tol}"
        );
    }
}

fn make_rand(rng: &mut Rng, shape: &[usize], dt: Dtype, dev: Device) -> Array {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| rng.uniform(-1.5, 1.5)).collect();
    Array::from_slice(&v, shape, dev)
        .unwrap()
        .try_astype(dt)
        .unwrap()
        .try_contiguous()
        .unwrap()
}

fn make_weights(rng: &mut Rng, d: usize, wt: Dtype, dev: Device) -> Array {
    let v: Vec<f32> = (0..d).map(|_| rng.uniform(0.5, 1.5)).collect();
    Array::from_slice(&v, &[d], dev)
        .unwrap()
        .try_astype(wt)
        .unwrap()
        .try_contiguous()
        .unwrap()
}

fn copy_to_cpu(a: &Array) -> Array {
    match a.dtype() {
        Dtype::F32 => Array::from_slice(&a.to_vec().unwrap(), a.shape(), Device::Cpu).unwrap(),
        dt @ (Dtype::F16 | Dtype::BF16) => {
            let bits: Vec<u16> = a.to_bits().unwrap().into_iter().map(|b| b as u16).collect();
            Array::from_bits16(&bits, a.shape(), dt, Device::Cpu).unwrap()
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn unfused_ref_qkv(
    yq: &Array,
    yk: Option<&Array>,
    yv: Option<&Array>,
    qw: &Array,
    kw: Option<&Array>,
    cos: &Array,
    sin: &Array,
    d: usize,
    eps: (f32, f32, f32),
    traditional: bool,
    v_unit_norm: bool,
) -> (Array, Option<Array>, Option<Array>) {
    let (b, t) = (yq.shape()[0], yq.shape()[1]);
    let dt = yq.dtype();
    let norm = |x: &Array, w: &Array, e: f32| -> Array {
        if w.dtype() == dt {
            x.try_rms_norm(w, e).unwrap()
        } else {
            let xf = x.try_astype(Dtype::F32).unwrap();
            let wf = w.try_astype(Dtype::F32).unwrap();
            xf.try_rms_norm(&wf, e).unwrap().try_astype(dt).unwrap()
        }
    };
    let hq = yq.shape()[2] / d;
    let q = norm(&yq.try_reshape(&[b, t, hq, d]).unwrap(), qw, eps.0)
        .try_transpose(&[0, 2, 1, 3])
        .unwrap()
        .try_rope(cos, sin, traditional)
        .unwrap();
    let k = match (yk, kw) {
        (Some(k), Some(kw)) => {
            let hk = k.shape()[2] / d;
            Some(
                norm(&k.try_reshape(&[b, t, hk, d]).unwrap(), kw, eps.1)
                    .try_transpose(&[0, 2, 1, 3])
                    .unwrap()
                    .try_rope(cos, sin, traditional)
                    .unwrap(),
            )
        }
        _ => None,
    };
    let v = yv.map(|v| {
        let hv = v.shape()[2] / d;
        let v4 = v.try_reshape(&[b, t, hv, d]).unwrap();
        let vn = if v_unit_norm {
            let ones = Array::from_slice(&vec![1.0f32; d], &[d], v.device())
                .unwrap()
                .try_astype(dt)
                .unwrap()
                .try_contiguous()
                .unwrap();
            v4.try_rms_norm(&ones, eps.2).unwrap()
        } else {
            v4
        };
        vn.try_transpose(&[0, 2, 1, 3]).unwrap()
    });
    (q, k, v)
}

/// All 9 `(dt, wt)` combinations across `D in {64, 128, 256, 512}`, partial `rope_dim`,
/// `traditional in {false, true}`, `v_unit_norm in {false, true}`, `B in {1, 4}`, `T in {1, 7, 512}`,
/// stacked zero-copy QKV views, repeat `0-ULP` determinism, raw-V `0-ULP`, and T2 Exact `0-ULP` GPU==CPU.
#[test]
fn fast_qkv_rmsnorm_rope_matrix_parity_repeat_0ulp_and_strided_views() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x51a2_0001);
    let dtypes = [Dtype::F32, Dtype::F16, Dtype::BF16];

    // 1. All 9 (dt, wt) pairs on D=128, partial rope_dim=64, B=1, T=7, stacked QKV views
    for dt in dtypes {
        let tol = tol_for(dt);
        for wt in dtypes {
            let (b, t, hq, hk, d, rope_dim) = (1usize, 7usize, 6usize, 2usize, 128usize, 64usize);
            let stacked = make_rand(&mut rng, &[b, t, (hq + hk + hk) * d], dt, Device::Gpu);
            let yq = stacked.try_slice(-1, 0, hq * d).unwrap();
            let yk = stacked.try_slice(-1, hq * d, (hq + hk) * d).unwrap();
            let yv = stacked.try_slice(-1, (hq + hk) * d, (hq + 2 * hk) * d).unwrap();
            assert!(!yq.is_row_major(), "stacked slice at T=7 should be strided (zero-copy test)");
            let qw = make_weights(&mut rng, d, wt, Device::Gpu);
            let kw = make_weights(&mut rng, d, wt, Device::Gpu);
            let (cos, sin) = rustymetal::rope_tables(13, t, rope_dim, 10000.0, 1.0, Device::Gpu).unwrap();

            for traditional in [false, true] {
                for v_unit_norm in [false, true] {
                    let (q1, k1, v1) = yq
                        .try_fast_qkv_rms_norm_rope(
                            Some(&yk),
                            Some(&yv),
                            &qw,
                            Some(&kw),
                            &cos,
                            &sin,
                            d,
                            (1e-6, 1e-5, 1e-6),
                            traditional,
                            v_unit_norm,
                        )
                        .unwrap();
                    let (k1, v1) = (k1.unwrap(), v1.unwrap());
                    // At B=1, sliced outputs are row-major contiguous zero-copy views
                    assert!(q1.is_row_major() && k1.is_row_major() && v1.is_row_major());

                    // Repeat 0-ULP determinism
                    let (q2, k2, v2) = yq
                        .try_fast_qkv_rms_norm_rope(
                            Some(&yk),
                            Some(&yv),
                            &qw,
                            Some(&kw),
                            &cos,
                            &sin,
                            d,
                            (1e-6, 1e-5, 1e-6),
                            traditional,
                            v_unit_norm,
                        )
                        .unwrap();
                    assert_eq!(q1.to_bits().unwrap(), q2.to_bits().unwrap(), "Q repeat 0-ULP");
                    assert_eq!(k1.to_bits().unwrap(), k2.unwrap().to_bits().unwrap(), "K repeat 0-ULP");
                    assert_eq!(v1.to_bits().unwrap(), v2.unwrap().to_bits().unwrap(), "V repeat 0-ULP");

                    let (qr, kr, vr) = unfused_ref_qkv(
                        &yq,
                        Some(&yk),
                        Some(&yv),
                        &qw,
                        Some(&kw),
                        &cos,
                        &sin,
                        d,
                        (1e-6, 1e-5, 1e-6),
                        traditional,
                        v_unit_norm,
                    );
                    let (kr, vr) = (kr.unwrap(), vr.unwrap());
                    let lbl = format!("dt={dt:?} wt={wt:?} trad={traditional} vnorm={v_unit_norm}");
                    check_close(
                        &q1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                        &qr.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                        tol,
                        &format!("Q {lbl}"),
                    );
                    check_close(
                        &k1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                        &kr.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                        tol,
                        &format!("K {lbl}"),
                    );
                    if !v_unit_norm {
                        assert_eq!(v1.to_bits().unwrap(), vr.to_bits().unwrap(), "raw V must be 0-ULP {lbl}");
                    } else {
                        check_close(
                            &v1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                            &vr.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                            tol,
                            &format!("V {lbl}"),
                        );
                    }
                }
            }
        }
    }

    // 2. All D in {64, 96, 128, 256, 512}, partial rope_dim (incl. Gemma 4 global 128/512 and 0),
    //    B in {1, 4}, T in {1, 7, 512}, k_eq_v, Q-only, and T2 Exact GPU == CPU 0-ULP.
    let cases = [
        // (b, t, hq, hk, d, rope_dim, dt, wt, trad, v_unit_norm, k_eq_v)
        (1usize, 1usize, 8usize, 2usize, 64usize, 64usize, Dtype::F32, Dtype::F32, false, false, false),
        (4, 7, 4, 2, 96, 32, Dtype::F16, Dtype::F32, true, true, false),
        (1, 512, 4, 2, 128, 128, Dtype::BF16, Dtype::F32, false, false, false),
        (1, 7, 4, 2, 256, 256, Dtype::BF16, Dtype::BF16, false, true, false),
        (4, 1, 4, 2, 512, 128, Dtype::F16, Dtype::F32, false, true, true), // Gemma 4 global k_eq_v
        (1, 7, 4, 2, 512, 128, Dtype::BF16, Dtype::F32, true, true, true),
        (1, 3, 4, 2, 64, 0, Dtype::F32, Dtype::F32, false, false, false),  // rope_dim == 0
    ];
    for (b, t, hq, hk, d, rope_dim, dt, wt, trad, v_unit_norm, k_eq_v) in cases {
        let tol = tol_for(dt);
        let yq = make_rand(&mut rng, &[b, t, hq * d], dt, Device::Gpu);
        let yk = make_rand(&mut rng, &[b, t, hk * d], dt, Device::Gpu);
        let yv = if k_eq_v { yk.clone() } else { make_rand(&mut rng, &[b, t, hk * d], dt, Device::Gpu) };
        let qw = make_weights(&mut rng, d, wt, Device::Gpu);
        let kw = make_weights(&mut rng, d, wt, Device::Gpu);
        let (cos, sin) = if rope_dim == 0 {
            let z = Array::from_slice(&[], &[t, 0], Device::Gpu).unwrap();
            (z.clone(), z)
        } else {
            rustymetal::rope_tables(5, t, rope_dim, 10000.0, 1.0, Device::Gpu).unwrap()
        };

        let (qg, kg, vg) = yq
            .try_fast_qkv_rms_norm_rope(
                Some(&yk),
                Some(&yv),
                &qw,
                Some(&kw),
                &cos,
                &sin,
                d,
                (1e-6, 1e-6, 1e-6),
                trad,
                v_unit_norm,
            )
            .unwrap();
        let (qr, kr, vr) = unfused_ref_qkv(
            &yq,
            Some(&yk),
            Some(&yv),
            &qw,
            Some(&kw),
            &cos,
            &sin,
            d,
            (1e-6, 1e-6, 1e-6),
            trad,
            v_unit_norm,
        );
        let lbl = format!("b={b} t={t} d={d} rd={rope_dim} dt={dt:?} wt={wt:?} keqv={k_eq_v}");
        check_close(
            &qg.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &qr.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            tol,
            &format!("Q {lbl}"),
        );
        check_close(
            &kg.unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &kr.unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            tol,
            &format!("K {lbl}"),
        );
        check_close(
            &vg.unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &vr.unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            tol,
            &format!("V {lbl}"),
        );

        // Q-only mode (Gemma 4 shared-KV layers: hk == 0, hv == 0)
        if b == 1 && t <= 7 && rope_dim > 0 {
            let (q_only, k_none, v_none) = yq
                .try_fast_qkv_rms_norm_rope(None, None, &qw, None, &cos, &sin, d, (1e-6, 0.0, 0.0), trad, false)
                .unwrap();
            assert!(k_none.is_none() && v_none.is_none());
            assert_eq!(q_only.to_bits().unwrap(), qg.to_bits().unwrap(), "Q-only must match Q 0-ULP {lbl}");
        }

        // T2 Exact GPU == CPU 0-ULP spot check (when dt == wt so direct T2 rms_norm runs)
        if b == 1 && t <= 7 && dt == wt && rope_dim > 0 {
            let (qc, _, _) = unfused_ref_qkv(
                &copy_to_cpu(&yq),
                None,
                None,
                &copy_to_cpu(&qw),
                None,
                &copy_to_cpu(&cos),
                &copy_to_cpu(&sin),
                d,
                (1e-6, 1e-6, 1e-6),
                trad,
                false,
            );
            assert_eq!(qr.to_bits().unwrap(), qc.to_bits().unwrap(), "T2 Exact GPU==CPU 0-ULP {lbl}");
        }
    }
}

/// End-to-end `nn/model.rs` (Qwen3-style QK-norm model loaded via `LlamaModel::load`) test verifying:
/// 1. `t1_qkv_rms_norm_rope` dispatches in `ExecMode::Fast` on GPU for prefill (`T >= 2`, `c == 1`)
///    and falls back to unfused decode at `T == 1` (`c == 0`, `T1_QKV_NORM_ROPE_MIN_T = 2`).
/// 2. `force_no_fast_fusion(true)` cleanly disables it and matches fused Fast parity.
/// 3. `ExecMode::Exact` never dispatches `t1_qkv_rms_norm_rope` and stays 0-ULP GPU == CPU.
#[test]
fn nn_model_qwen3_qk_norm_dispatches_fused_kernel_and_respects_force_no_fast_fusion() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("fast_qkv", "qwen3");
    let (vocab, hidden, h, hkv, hd, inter) = (32usize, 256usize, 4usize, 2usize, 64usize, 128usize);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
  "model_type": "qwen3",
  "vocab_size": {vocab},
  "hidden_size": {hidden},
  "num_hidden_layers": 1,
  "num_attention_heads": {h},
  "num_key_value_heads": {hkv},
  "head_dim": {hd},
  "intermediate_size": {inter},
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true
}}"#
        ),
    )
    .unwrap();
    let mut rng = Rng::new(0x51a2_0002);
    let mut tensors: Vec<(String, Array)> = Vec::new();
    let mut put = |name: &str, shape: &[usize], dt: Dtype, scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + rng.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu)
            .unwrap()
            .try_astype(dt)
            .unwrap()
            .try_contiguous()
            .unwrap();
        tensors.push((name.to_string(), a));
    };
    put("model.embed_tokens.weight", &[vocab, hidden], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.input_layernorm.weight", &[hidden], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.post_attention_layernorm.weight", &[hidden], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.self_attn.q_proj.weight", &[h * hd, hidden], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.self_attn.k_proj.weight", &[hkv * hd, hidden], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.self_attn.v_proj.weight", &[hkv * hd, hidden], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.self_attn.o_proj.weight", &[hidden, h * hd], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.self_attn.q_norm.weight", &[hd], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.self_attn.k_norm.weight", &[hd], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.mlp.gate_proj.weight", &[inter, hidden], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.up_proj.weight", &[inter, hidden], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.down_proj.weight", &[hidden, inter], Dtype::BF16, 0.2, 0.0);
    put("model.norm.weight", &[hidden], Dtype::F32, 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();

    let mut m_gpu = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let m_cpu = LlamaModel::load(&dir, Device::Cpu).unwrap();

    // 1. ExecMode::Fast with fusion enabled: prefill (T=4 >= 2) dispatches `t1_qkv_rms_norm_rope`
    //    exactly once (1 layer), while single-token decode (T=1 < 2) falls back (0 dispatches).
    m_gpu.exec_mode = ExecMode::Fast;
    let mut cache_fast = m_gpu.new_cache();
    let pg_p = ProfileGuard::start();
    let lp_fast = m_gpu.forward(&[1, 5, 9, 2], &mut cache_fast, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let prof_prefill = pg_p.finish();
    assert!(
        prof_prefill.iter().any(|(k, c, _)| k == "t1_qkv_rms_norm_rope" && *c == 1),
        "expected exactly 1 t1_qkv_rms_norm_rope dispatch on 1L Qwen3 prefill (T=4), got {prof_prefill:?}"
    );
    let pg_d = ProfileGuard::start();
    let ld_fast = m_gpu.forward(&[7], &mut cache_fast, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let prof_decode = pg_d.finish();
    assert!(
        !prof_decode.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope"),
        "T=1 decode must fall back (0 t1_qkv_rms_norm_rope dispatches), got {prof_decode:?}"
    );

    // 2. ExecMode::Fast with force_no_fast_fusion(true): must NOT dispatch `t1_qkv_rms_norm_rope`
    let mut cache_nf = m_gpu.new_cache();
    let (lp_nf, ld_nf, prof_off) = {
        let _nf = NoFusionGuard::enable();
        let pg = ProfileGuard::start();
        let lp = m_gpu.forward(&[1, 5, 9, 2], &mut cache_nf, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let ld = m_gpu.forward(&[7], &mut cache_nf, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        (lp, ld, pg.finish())
    };
    assert!(
        !prof_off.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope"),
        "force_no_fast_fusion(true) must disable t1_qkv_rms_norm_rope, got {prof_off:?}"
    );
    check_close(&lp_fast, &lp_nf, 3e-2, "Qwen3 prefill Fast vs no-fusion");
    check_close(&ld_fast, &ld_nf, 3e-2, "Qwen3 decode Fast vs no-fusion");

    // 2b. Uncached `hidden_states` in Fast mode must preserve QKV norm/RoPE and add/norm fusions,
    //     and cleanly fall back under `force_no_fast_fusion(true)`.
    let had_add_norm = prof_prefill.iter().any(|(k, c, _)| k == "t1_add_rms_norm" && *c == 1);
    let pg_hs = ProfileGuard::start();
    let hs_fast = m_gpu.hidden_states(&[1, 5, 9, 2]).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let prof_hs = pg_hs.finish();
    assert!(
        prof_hs.iter().any(|(k, c, _)| k == "t1_qkv_rms_norm_rope" && *c == 1),
        "uncached Fast hidden_states must dispatch t1_qkv_rms_norm_rope once, got {prof_hs:?}"
    );
    assert_eq!(
        prof_hs.iter().any(|(k, c, _)| k == "t1_add_rms_norm" && *c == 1),
        had_add_norm,
        "uncached Fast hidden_states must match cached t1_add_rms_norm dispatch, got {prof_hs:?}"
    );
    let (hs_nf, prof_hs_off) = {
        let _nf = NoFusionGuard::enable();
        let pg = ProfileGuard::start();
        let h = m_gpu.hidden_states(&[1, 5, 9, 2]).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        (h, pg.finish())
    };
    assert!(
        !prof_hs_off.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope" || k == "t1_add_rms_norm"),
        "force_no_fast_fusion(true) must disable fused dispatches in hidden_states, got {prof_hs_off:?}"
    );
    check_close(&hs_fast, &hs_nf, 3e-2, "Qwen3 hidden_states Fast vs no-fusion");

    // 3. ExecMode::Exact: never dispatches `t1_qkv_rms_norm_rope` and is 0-ULP GPU == CPU
    m_gpu.exec_mode = ExecMode::Exact;
    let mut cache_ex_g = m_gpu.new_cache();
    let mut cache_ex_c = m_cpu.new_cache();
    let pg = ProfileGuard::start();
    let lp_ex_g = m_gpu.forward(&[1, 5, 9, 2], &mut cache_ex_g, true).unwrap();
    let ld_ex_g = m_gpu.forward(&[7], &mut cache_ex_g, true).unwrap();
    let lp_ex_bits_g = lp_ex_g.to_bits().unwrap();
    let ld_ex_bits_g = ld_ex_g.to_bits().unwrap();
    let prof_ex = pg.finish();
    assert!(
        !prof_ex.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope"),
        "ExecMode::Exact must never dispatch t1_qkv_rms_norm_rope"
    );
    let lp_ex_bits_c = m_cpu.forward(&[1, 5, 9, 2], &mut cache_ex_c, true).unwrap().to_bits().unwrap();
    let ld_ex_bits_c = m_cpu.forward(&[7], &mut cache_ex_c, true).unwrap().to_bits().unwrap();
    assert_eq!(lp_ex_bits_g, lp_ex_bits_c, "T2 Exact prefill GPU == CPU 0-ULP");
    assert_eq!(ld_ex_bits_g, ld_ex_bits_c, "T2 Exact decode GPU == CPU 0-ULP");
    let lp_ex = lp_ex_g.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let ld_ex = ld_ex_g.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    check_close(&lp_fast, &lp_ex, 5e-2, "Qwen3 prefill Fast vs Exact");
    check_close(&ld_fast, &ld_ex, 5e-2, "Qwen3 decode Fast vs Exact");
}

/// NaN isolation across independent heads + canonical `qNaN` (`0x7fc00000`/`0x7e00`/`0x7fc0`),
/// plus end-to-end `gemma4.rs` (SWA with `v_proj` + global `k_eq_v` with partial `rope_dim=0.25`
/// + weightless unit `v_norm`) dispatch lock, `force_no_fast_fusion`, and Exact `0-ULP` GPU==CPU.
#[test]
fn gemma4_swa_global_keqv_dispatches_fused_kernel_and_nan_isolation() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x51a2_0003);

    // 1. Per-head NaN isolation & canonical qNaN across F32, F16, BF16
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let qnan = match dt {
            Dtype::F32 => 0x7fc0_0000u32,
            Dtype::F16 => 0x7e00u32,
            Dtype::BF16 => 0x7fc0u32,
            _ => unreachable!(),
        };
        let (b, t, hq, hk, d, rd) = (1usize, 2usize, 2usize, 2usize, 64usize, 32usize);
        let q_clean_v: Vec<f32> = (0..b * t * hq * d).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut q_bad_v = q_clean_v.clone();
        // Poison only Q head 1 at t=0
        q_bad_v[d + 5] = f32::NAN;
        let yq_clean = Array::from_slice(&q_clean_v, &[b, t, hq * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
        let yq_bad = Array::from_slice(&q_bad_v, &[b, t, hq * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
        let yk = make_rand(&mut rng, &[b, t, hk * d], dt, Device::Gpu);
        let qw = make_weights(&mut rng, d, Dtype::F32, Device::Gpu);
        let kw = make_weights(&mut rng, d, Dtype::F32, Device::Gpu);
        let (cos, sin) = rustymetal::rope_tables(0, t, rd, 10000.0, 1.0, Device::Gpu).unwrap();

        let (qc, kc, vc) = yq_clean
            .try_fast_qkv_rms_norm_rope(Some(&yk), Some(&yk), &qw, Some(&kw), &cos, &sin, d, (1e-6, 1e-6, 1e-6), false, true)
            .unwrap();
        let (qb, kb, vb) = yq_bad
            .try_fast_qkv_rms_norm_rope(Some(&yk), Some(&yk), &qw, Some(&kw), &cos, &sin, d, (1e-6, 1e-6, 1e-6), false, true)
            .unwrap();
        let qc_bits = qc.to_bits().unwrap();
        let qb_bits = qb.to_bits().unwrap();
        // Q head 0 (both tokens) + Q head 1 token 1 + all K/V heads are 0-ULP immune!
        assert_eq!(&qb_bits[0..t * d], &qc_bits[0..t * d], "dt={dt:?} Q head 0 must be 0-ULP immune");
        assert_eq!(&qb_bits[(t + 1) * d..(t + 2) * d], &qc_bits[(t + 1) * d..(t + 2) * d], "dt={dt:?} Q head 1 t=1 must be 0-ULP immune");
        assert_eq!(kb.unwrap().to_bits().unwrap(), kc.unwrap().to_bits().unwrap(), "dt={dt:?} K must be 0-ULP immune");
        assert_eq!(vb.unwrap().to_bits().unwrap(), vc.unwrap().to_bits().unwrap(), "dt={dt:?} V must be 0-ULP immune");
        // Q head 1 token 0: all D elements canonical qNaN
        assert!(
            qb_bits[t * d..(t + 1) * d].iter().all(|&w| w == qnan),
            "dt={dt:?} poisoned Q head 1 t=0 must emit canonical qNaN ({qnan:#x})"
        );
    }

    // 2. End-to-end 2-layer Gemma 4 (SWA + global k_eq_v partial rope_dim=0.25 + unit v_norm)
    let dir = TmpPath::dir("fast_qkv", "gemma4");
    gemma4_safetensors::write_single(&dir, &gemma4_safetensors::config_json(), &gemma4_safetensors::tensors());
    let mut m_gpu = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let m_cpu = LlamaModel::load(&dir, Device::Cpu).unwrap();

    // ExecMode::Fast with fusion on: prefill (T=4 >= 2) dispatches 2 kernels (1 SWA + 1 global
    // k_eq_v), while single-token decode (T=1 < 2) falls back (0 dispatches).
    m_gpu.exec_mode = ExecMode::Fast;
    let mut c_fast = m_gpu.new_cache();
    let pg_p = ProfileGuard::start();
    let lp_fast = m_gpu.forward(&[3, 17, 44, 0], &mut c_fast, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let prof_prefill = pg_p.finish();
    assert!(
        prof_prefill.iter().any(|(k, c, _)| k == "t1_qkv_rms_norm_rope" && *c == 2),
        "Gemma 4 Fast prefill (T=4) must dispatch 2 t1_qkv_rms_norm_rope kernels (SWA + global k_eq_v), got {prof_prefill:?}"
    );
    let pg_d = ProfileGuard::start();
    let ld_fast = m_gpu.forward(&[29], &mut c_fast, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let prof_decode = pg_d.finish();
    assert!(
        !prof_decode.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope"),
        "Gemma 4 Fast decode (T=1) must fall back (0 t1_qkv_rms_norm_rope dispatches), got {prof_decode:?}"
    );

    // force_no_fast_fusion(true): 0 dispatches + close parity
    let mut c_nf = m_gpu.new_cache();
    let (lp_nf, ld_nf, prof_off) = {
        let _nf = NoFusionGuard::enable();
        let pg = ProfileGuard::start();
        let lp = m_gpu.forward(&[3, 17, 44, 0], &mut c_nf, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let ld = m_gpu.forward(&[29], &mut c_nf, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        (lp, ld, pg.finish())
    };
    assert!(
        !prof_off.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope"),
        "force_no_fast_fusion(true) must disable t1_qkv_rms_norm_rope on Gemma 4"
    );
    check_close(&lp_fast, &lp_nf, 5e-2, "Gemma 4 prefill Fast vs no-fusion");
    check_close(&ld_fast, &ld_nf, 5e-2, "Gemma 4 decode Fast vs no-fusion");

    // ExecMode::Exact: 0 dispatches + 0-ULP GPU == CPU
    m_gpu.exec_mode = ExecMode::Exact;
    let mut c_ex_g = m_gpu.new_cache();
    let mut c_ex_c = m_cpu.new_cache();
    let pg = ProfileGuard::start();
    let lp_ex_g = m_gpu.forward(&[3, 17, 44, 0], &mut c_ex_g, true).unwrap();
    let ld_ex_g = m_gpu.forward(&[29], &mut c_ex_g, true).unwrap();
    let lp_bits_g = lp_ex_g.to_bits().unwrap();
    let ld_bits_g = ld_ex_g.to_bits().unwrap();
    let prof_ex = pg.finish();
    assert!(
        !prof_ex.iter().any(|(k, _, _)| k == "t1_qkv_rms_norm_rope"),
        "ExecMode::Exact must never dispatch t1_qkv_rms_norm_rope on Gemma 4"
    );
    let lp_bits_c = m_cpu.forward(&[3, 17, 44, 0], &mut c_ex_c, true).unwrap().to_bits().unwrap();
    let ld_bits_c = m_cpu.forward(&[29], &mut c_ex_c, true).unwrap().to_bits().unwrap();
    assert_eq!(lp_bits_g, lp_bits_c, "Gemma 4 Exact prefill GPU == CPU 0-ULP");
    assert_eq!(ld_bits_g, ld_bits_c, "Gemma 4 Exact decode GPU == CPU 0-ULP");
}

/// Directed FP regressions:
/// 1. Subnormal-square FTZ witness (`D=64, x[0]=2^-60, x[1]=2^-64, rest +0, w=1, eps=2^-126, rd=0`):
///    must match T2 `norm.metal` / `reference::norm` within `<= 1e-4` (actually `0-ULP`!).
/// 2. K-head NaN, unit-V-head NaN, `±Inf` (with & without rotation), and signed `-0.0` witnesses
///    alongside finite sibling controls matching T2 `norm.metal` + `rope.metal` bit-exact.
/// 3. Raw-V (`!v_unit_norm`) bit-copy preservation of signed zeros, subnormals, `±Inf`, and
///    noncanonical NaN payloads across packed and strided V inputs (`F32`, `F16`, `BF16`).
#[test]
fn fast_qkv_fp_subnormal_square_ftz_k_v_inf_signed_zero_and_raw_v_special_bits() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x51a2_0004);

    // 1. Directed subnormal-square underflow case (`D=64, x[0]=2^-60, x[1]=2^-64, eps=2^-126, rd=0`)
    {
        let d = 64usize;
        let eps = f32::from_bits(0x0080_0000); // 2^-126
        let mut x = vec![0.0f32; d];
        x[0] = 2.0f32.powi(-60);
        x[1] = 2.0f32.powi(-64); // x[1]^2 = 2^-128 (subnormal -> FTZ to 0 in T2)
        let yq = Array::from_slice(&x, &[1, 1, d], Device::Gpu).unwrap();
        let qw = Array::from_slice(&vec![1.0f32; d], &[d], Device::Gpu).unwrap();
        let empty = Array::from_slice(&[], &[1, 0], Device::Gpu).unwrap();
        let (qg, _, _) = yq
            .try_fast_qkv_rms_norm_rope(None, None, &qw, None, &empty, &empty, d, (eps, 0.0, 0.0), false, false)
            .unwrap();
        let qr = yq
            .try_reshape(&[1, 1, 1, d])
            .unwrap()
            .try_rms_norm(&qw, eps)
            .unwrap();
        let got = qg.to_vec().unwrap();
        let want = qr.to_vec().unwrap();
        check_close(&got, &want, 1e-4, "subnormal-square FTZ F32 witness");
    }

    // 2. K-head NaN, unit-V-head NaN, ±Inf (rotated & unrotated), and signed -0.0 alongside finite siblings
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let qnan = match dt {
            Dtype::F32 => 0x7fc0_0000u32,
            Dtype::F16 => 0x7e00u32,
            Dtype::BF16 => 0x7fc0u32,
            _ => unreachable!(),
        };
        let (b, t, hq, hk, d, rd) = (1usize, 1usize, 2usize, 2usize, 64usize, 32usize);
        let qw = make_weights(&mut rng, d, dt, Device::Gpu);
        let kw = make_weights(&mut rng, d, dt, Device::Gpu);
        let (cos, sin) = rustymetal::rope_tables(3, t, rd, 10000.0, 1.0, Device::Gpu).unwrap();

        // 2a. Poison K head 1 and unit-V head 1 with NaN; Q heads, K head 0, V head 0 stay 0-ULP clean
        let yq = make_rand(&mut rng, &[b, t, hq * d], dt, Device::Gpu);
        let k_clean_v: Vec<f32> = (0..hk * d).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let v_clean_v: Vec<f32> = (0..hk * d).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut k_bad_v = k_clean_v.clone();
        let mut v_bad_v = v_clean_v.clone();
        k_bad_v[d + 7] = f32::NAN;
        v_bad_v[d + 11] = f32::NAN;
        let yk_clean = Array::from_slice(&k_clean_v, &[b, t, hk * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
        let yv_clean = Array::from_slice(&v_clean_v, &[b, t, hk * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
        let yk_bad = Array::from_slice(&k_bad_v, &[b, t, hk * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
        let yv_bad = Array::from_slice(&v_bad_v, &[b, t, hk * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();

        let (qc, kc, vc) = yq
            .try_fast_qkv_rms_norm_rope(Some(&yk_clean), Some(&yv_clean), &qw, Some(&kw), &cos, &sin, d, (1e-6, 1e-6, 1e-6), false, true)
            .unwrap();
        let (qb, kb, vb) = yq
            .try_fast_qkv_rms_norm_rope(Some(&yk_bad), Some(&yv_bad), &qw, Some(&kw), &cos, &sin, d, (1e-6, 1e-6, 1e-6), false, true)
            .unwrap();
        assert_eq!(qb.to_bits().unwrap(), qc.to_bits().unwrap(), "dt={dt:?} Q immune to K/V NaN");
        let kc_b = kc.unwrap().to_bits().unwrap();
        let kb_b = kb.unwrap().to_bits().unwrap();
        assert_eq!(&kb_b[0..d], &kc_b[0..d], "dt={dt:?} K head 0 immune to K head 1 NaN");
        assert!(kb_b[d..2 * d].iter().all(|&w| w == qnan), "dt={dt:?} K head 1 must be canonical qNaN");
        let vc_b = vc.unwrap().to_bits().unwrap();
        let vb_b = vb.unwrap().to_bits().unwrap();
        assert_eq!(&vb_b[0..d], &vc_b[0..d], "dt={dt:?} V head 0 immune to V head 1 NaN");
        assert!(vb_b[d..2 * d].iter().all(|&w| w == qnan), "dt={dt:?} unit-V head 1 must be canonical qNaN");

        // 2b. ±Inf row (rot elem 0 = +Inf, unrot elem rd+2 = -Inf) + signed -0.0 row vs T2 exact bits
        let mut q_spec = vec![0.0f32; hq * d];
        for (i, slot) in q_spec.iter_mut().enumerate().take(d) {
            *slot = if i % 2 == 0 { -0.0f32 } else { 0.0f32 }; // head 0: signed zeros
        }
        for i in 0..d {
            q_spec[d + i] = rng.uniform(-1.0, 1.0);
        }
        q_spec[d] = f32::INFINITY;          // rotated pair (0, half_r) -> both become qNaN
        q_spec[d + rd + 2] = f32::NEG_INFINITY; // unrotated -> qNaN; finite siblings -> ±0.0
        let yq_spec = Array::from_slice(&q_spec, &[b, t, hq * d], Device::Gpu).unwrap().try_astype(dt).unwrap().try_contiguous().unwrap();
        let (qs_g, _, _) = yq_spec
            .try_fast_qkv_rms_norm_rope(None, None, &qw, None, &cos, &sin, d, (1e-6, 0.0, 0.0), false, false)
            .unwrap();
        let (qs_ref, _, _) = unfused_ref_qkv(&yq_spec, None, None, &qw, None, &cos, &sin, d, (1e-6, 0.0, 0.0), false, false);
        assert_eq!(
            qs_g.to_bits().unwrap(),
            qs_ref.to_bits().unwrap(),
            "dt={dt:?} signed-zero and ±Inf head bits must match T2 exact 0-ULP"
        );
    }

    // 3. Raw-V (`!v_unit_norm`) exact bit-copy of signed zeros, subnormals, ±Inf, and noncanonical NaNs
    //    across both contiguous and strided (stacked QKV slice) inputs for F32, F16, BF16.
    let raw_f32: [u32; 8] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_1234, // noncanonical +qNaN payload
        0xffc0_abcd, // noncanonical -qNaN payload
    ];
    let raw_f16: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e25, 0xfe5a];
    let raw_bf16: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x8001, 0x7f80, 0xff80, 0x7fc9, 0xffd3];
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let (b, t, hq, hk, d, rd) = (1usize, 3usize, 2usize, 2usize, 64usize, 32usize);
        let qw = make_weights(&mut rng, d, dt, Device::Gpu);
        let kw = make_weights(&mut rng, d, dt, Device::Gpu);
        let (cos, sin) = rustymetal::rope_tables(1, t, rd, 10000.0, 1.0, Device::Gpu).unwrap();
        let yq = make_rand(&mut rng, &[b, t, hq * d], dt, Device::Gpu);
        let yk = make_rand(&mut rng, &[b, t, hk * d], dt, Device::Gpu);
        let n_v = b * t * hk * d;
        let yv_contig = match dt {
            Dtype::F32 => {
                let vals: Vec<f32> = (0..n_v).map(|i| f32::from_bits(raw_f32[i % raw_f32.len()])).collect();
                Array::from_slice(&vals, &[b, t, hk * d], Device::Gpu).unwrap()
            }
            Dtype::F16 => {
                let bits: Vec<u16> = (0..n_v).map(|i| raw_f16[i % raw_f16.len()]).collect();
                Array::from_bits16(&bits, &[b, t, hk * d], Dtype::F16, Device::Gpu).unwrap()
            }
            Dtype::BF16 => {
                let bits: Vec<u16> = (0..n_v).map(|i| raw_bf16[i % raw_bf16.len()]).collect();
                Array::from_bits16(&bits, &[b, t, hk * d], Dtype::BF16, Device::Gpu).unwrap()
            }
            _ => unreachable!(),
        };
        // Also build a stacked QKV tensor and slice out a strided V view (`!is_row_major()`)
        let stacked = Array::try_concatenate(&[&yq, &yk, &yv_contig], 2).unwrap();
        let yv_strided = stacked.try_slice(-1, (hq + hk) * d, (hq + 2 * hk) * d).unwrap();
        assert!(!yv_strided.is_row_major(), "stacked V view at T=3 must be strided");

        let want_bits = yv_contig
            .try_reshape(&[b, t, hk, d])
            .unwrap()
            .try_transpose(&[0, 2, 1, 3])
            .unwrap()
            .to_bits()
            .unwrap();
        for (tag, yv_in) in [("contig", &yv_contig), ("strided", &yv_strided)] {
            let (_, _, v_out) = yq
                .try_fast_qkv_rms_norm_rope(Some(&yk), Some(yv_in), &qw, Some(&kw), &cos, &sin, d, (1e-6, 1e-6, 0.0), false, false)
                .unwrap();
            assert_eq!(
                v_out.unwrap().to_bits().unwrap(),
                want_bits,
                "raw-V ({tag}) dt={dt:?} must preserve exact bit payloads (zeros/subnormals/Inf/NaN)"
            );
        }
    }
}
