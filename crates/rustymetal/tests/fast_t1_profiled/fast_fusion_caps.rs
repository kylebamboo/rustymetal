#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The fused Fast decode ops (`FastNormAddNorm` on `.1` 1024-thread pipelines; `simd_sum`-only
//! `FastFlashDecodeGated`, `FastGatherGgufSwiGluOai`, and `FastGatherGgufMatmulBias` on `.0`) are
//! decided when built: with `force_no_fast_fusion` on (the only test in this process) or above the
//! row cap, the builders compose the unfused ops, preserving numerical accuracy and `to_bits()` determinism.

use reference::gguf::GgufFormat;
use rustymetal::{Array, AttnMask, BinaryOp, Device, Dtype, GgufWeight};

fn count(a: &Array, name: &str) -> usize {
    rustymetal::graph_stats(&[a]).into_iter().find(|(n, _)| n == name).map_or(0, |(_, c)| c)
}

fn arr(len: usize, lo: f32, hi: f32, r: &mut reference::rng::Rng, dt: Dtype) -> Array {
    let v: Vec<f32> = (0..len).map(|_| r.uniform(lo, hi)).collect();
    Array::from_slice(&v, &[len], Device::Gpu).unwrap().try_astype(dt).unwrap()
}

#[test]
fn fused_decode_ops_fall_back_to_the_unfused_ops_without_the_capabilities() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = reference::rng::Rng::new(0xca95);
    let n = 128usize;
    let pair = |rows: usize, dt: Dtype, w_dt: Dtype, r: &mut reference::rng::Rng| {
        let yo = arr(rows * n, -2.0, 2.0, r, dt).try_reshape(&[rows, n]).unwrap();
        let x = arr(rows * n, -4.0, 4.0, r, dt).try_reshape(&[rows, n]).unwrap();
        let (w1, w2) = (arr(n, 0.5, 1.5, r, w_dt), arr(n, 0.5, 1.5, r, w_dt));
        let (s, h) = yo.try_fast_norm_add_norm(&w1, &x, &w2, 1e-8, 1e-5).unwrap();
        // the separate ops, as RmsNorm::forward runs them
        let norm = |a: &Array, w: &Array, e: f32| if w.dtype() == dt { a.try_rms_norm(w, e).unwrap() } else { a.try_astype(w.dtype()).unwrap().try_rms_norm(w, e).unwrap().try_astype(dt).unwrap() };
        let s_ref = x.try_binary(&norm(&yo, &w1, 1e-8), BinaryOp::Add).unwrap();
        let h_ref = norm(&s_ref, &w2, 1e-5);
        (s, h, s_ref, h_ref)
    };
    // the row cap, on a capable device: 16 rows fuse, 17 compose
    for (rows, fused) in [(16usize, 1usize), (17, 0)] {
        let (s, h, ..) = pair(rows, Dtype::BF16, Dtype::F32, &mut r);
        assert_eq!((count(&s, "FastNormAddNorm"), count(&h, "FastNormAddNorm")), (fused, fused), "{rows} rows");
    }
    let gated = |d: usize, tq: usize, dt: Dtype, r: &mut reference::rng::Rng| {
        let (h, hkv, tk) = (4usize, 2usize, 37usize);
        let q = arr(h * tq * d, -1.0, 1.0, r, dt).try_reshape(&[1, h, tq, d]).unwrap();
        let k = arr(hkv * tk * d, -1.0, 1.0, r, dt).try_reshape(&[1, hkv, tk, d]).unwrap();
        let v = arr(hkv * tk * d, -1.0, 1.0, r, dt).try_reshape(&[1, hkv, tk, d]).unwrap();
        let gate = arr(tq * h * d, -6.0, 6.0, r, dt).try_reshape(&[1, tq, h * d]).unwrap();
        let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
        let got = Array::try_fast_flash_decode_gated(&q, &k, &v, &gate, 0.125, mask).unwrap();
        let o = Array::try_attention(&q, &k, &v, 0.125, mask).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[1, tq, h * d]).unwrap();
        let want: Vec<f32> = o.try_astype(Dtype::F32).unwrap().to_vec().unwrap().iter().zip(gate.try_astype(Dtype::F32).unwrap().to_vec().unwrap()).map(|(o, g)| o / (1.0 + (-g).exp())).collect();
        (got, want)
    };
    let (g, _) = gated(64, 1, Dtype::BF16, &mut r);
    assert_eq!(count(&g, "FastFlashDecodeGated"), 1, "a capable device folds the gate");

    let mk_q40_experts = |e: usize, n_out: usize, k_in: usize| {
        let nb = e * n_out * (k_in / 32);
        let mut raw = Vec::with_capacity(nb * GgufFormat::Q4_0.block_bytes());
        for b in 0..nb {
            raw.extend_from_slice(&0x3000u16.to_le_bytes()); // f16 0.125
            for j in 0..16 {
                raw.push((((b + j) % 15 + 1) as u8) | ((((b * 3 + j) % 15 + 1) as u8) << 4));
            }
        }
        (
            GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n_out, k_in], Device::Gpu).unwrap(),
            GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n_out, k_in], Device::Cpu).unwrap(),
        )
    };
    let check_moe_qmv_fusions = |t: usize, slots: usize, e: usize, expect_fused: usize, r: &mut reference::rng::Rng| {
        let (n_out, k_in) = (16usize, 64usize);
        let (gw_g, gw_c) = mk_q40_experts(e, n_out, k_in);
        let (uw_g, uw_c) = mk_q40_experts(e, n_out, k_in);
        let xv: Vec<f32> = (0..t * slots * k_in).map(|_| r.uniform(-0.75, 0.75)).collect();
        let idxv: Vec<u32> = (0..t * slots).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let gbv: Vec<f32> = (0..e * n_out).map(|_| r.uniform(-0.25, 0.25)).collect();
        let ubv: Vec<f32> = (0..e * n_out).map(|_| r.uniform(-0.25, 0.25)).collect();

        let xg = Array::from_slice(&xv, &[t, slots, k_in], Device::Gpu).unwrap();
        let ig = Array::from_indices(&idxv, &[t, slots], Device::Gpu).unwrap();
        let gbg = Array::from_slice(&gbv, &[e, n_out], Device::Gpu).unwrap();
        let ubg = Array::from_slice(&ubv, &[e, n_out], Device::Gpu).unwrap();

        let xc = Array::from_slice(&xv, &[t, slots, k_in], Device::Cpu).unwrap();
        let ic = Array::from_indices(&idxv, &[t, slots], Device::Cpu).unwrap();
        let gbc = Array::from_slice(&gbv, &[e, n_out], Device::Cpu).unwrap();
        let ubc = Array::from_slice(&ubv, &[e, n_out], Device::Cpu).unwrap();

        let oai1 = xg.try_fast_gather_gguf_swiglu_oai(&ig, &gw_g, &uw_g, &gbg, &ubg, 1.702, 7.0).unwrap();
        let oai2 = xg.try_fast_gather_gguf_swiglu_oai(&ig, &gw_g, &uw_g, &gbg, &ubg, 1.702, 7.0).unwrap();
        assert_eq!(count(&oai1, "FastGatherGgufSwiGluOai"), expect_fused, "OAI t={t} slots={slots}");
        assert_eq!(oai1.to_bits().unwrap(), oai2.to_bits().unwrap(), "OAI determinism t={t} slots={slots}");
        let oai_ref = xc.try_fast_gather_gguf_swiglu_oai(&ic, &gw_c, &uw_c, &gbc, &ubc, 1.702, 7.0).unwrap().to_vec().unwrap();
        for (i, (a, b)) in oai1.to_vec().unwrap().iter().zip(&oai_ref).enumerate() {
            assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "OAI [{i}]: {a} vs {b}");
        }

        let mb1 = xg.try_fast_gather_gguf_matmul_bias(&ig, &gw_g, &gbg).unwrap();
        let mb2 = xg.try_fast_gather_gguf_matmul_bias(&ig, &gw_g, &gbg).unwrap();
        assert_eq!(count(&mb1, "FastGatherGgufMatmulBias"), expect_fused, "bias t={t} slots={slots}");
        assert_eq!(mb1.to_bits().unwrap(), mb2.to_bits().unwrap(), "bias determinism t={t} slots={slots}");
        let mb_ref = xc.try_fast_gather_gguf_matmul_bias(&ic, &gw_c, &gbc).unwrap().to_vec().unwrap();
        for (i, (a, b)) in mb1.to_vec().unwrap().iter().zip(&mb_ref).enumerate() {
            assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "bias [{i}]: {a} vs {b}");
        }

        // Sparse bucketed & unbucketed FastGatherGgufMatmul + FastGatherGgufAct determinism & QMV tolerance
        let mm1 = xg.try_fast_gather_gguf_matmul(&ig, &gw_g).unwrap();
        let mm2 = xg.try_fast_gather_gguf_matmul(&ig, &gw_g).unwrap();
        assert_eq!(mm1.to_bits().unwrap(), mm2.to_bits().unwrap());
        let mm_ref = xc.try_gather_gguf_matmul(&ic, &gw_c).unwrap().to_vec().unwrap();
        for (i, (a, b)) in mm1.to_vec().unwrap().iter().zip(&mm_ref).enumerate() {
            assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "moe qmv [{i}]: {a} vs {b}");
        }

        let sw1 = xg.try_fast_gather_gguf_swiglu(&ig, &gw_g, &uw_g).unwrap();
        let sw2 = xg.try_fast_gather_gguf_swiglu(&ig, &gw_g, &uw_g).unwrap();
        assert_eq!(sw1.to_bits().unwrap(), sw2.to_bits().unwrap());
        let sw_ref = xc.try_gather_gguf_swiglu(&ic, &gw_c, &uw_c).unwrap().to_vec().unwrap();
        for (i, (a, b)) in sw1.to_vec().unwrap().iter().zip(&sw_ref).enumerate() {
            assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "moe act [{i}]: {a} vs {b}");
        }
    };
    check_moe_qmv_fusions(1, 4, 4, 1, &mut r); // unbucketed QMV (rows = 4 < 32)
    check_moe_qmv_fusions(4, 8, 8, 1, &mut r); // sparse bucketed QMV (rows = 32 <= E * 4)

    rustymetal::force_no_fast_fusion(true);
    for (w_dt, dt) in [(Dtype::F32, Dtype::BF16), (Dtype::F16, Dtype::F16), (Dtype::F32, Dtype::F32)] {
        let (s, h, s_ref, h_ref) = pair(1, dt, w_dt, &mut r);
        assert_eq!((count(&s, "FastNormAddNorm"), count(&h, "FastNormAddNorm")), (0, 0), "no capability: separate ops");
        assert_eq!(s.to_bits().unwrap(), s_ref.to_bits().unwrap(), "{dt:?} add");
        assert_eq!(h.to_bits().unwrap(), h_ref.to_bits().unwrap(), "{dt:?} norm");
    }
    for dt in [Dtype::F32, Dtype::BF16] {
        let (got, want) = gated(64, 1, dt, &mut r);
        assert_eq!(count(&got, "FastFlashDecodeGated"), 0, "no capability: unfused");
        let have = got.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let tol = if dt == Dtype::F32 { 3e-3 } else { 3e-2 };
        for (i, (a, b)) in have.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= tol * (b.abs() + 0.05), "{dt:?} [{i}]: {a} vs {b} (the gate must be applied)");
        }
    }
    check_moe_qmv_fusions(1, 4, 4, 0, &mut r);
    check_moe_qmv_fusions(4, 8, 8, 0, &mut r);
    rustymetal::force_no_fast_fusion(false);
}
