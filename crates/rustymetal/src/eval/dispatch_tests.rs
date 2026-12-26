//! Unit tests locking decode-vs-prefill sequence-length dispatch thresholds across all hybrid
//! mixers and T1 GEMM/attention paths so future edits cannot silently widen a decode-oriented
//! kernel into large prefill chunks.

use super::fast_attn::{T1_DECODE_SPLITK_MAX_TQ, T1_FLASH_MIN_TQ};
use super::fast_attn_mq::{mq_row_tile, mq_scratch_bytes};
use super::fast_matmul::{
    DecodeMvKind, MV_MR_SPLITK_MAX_TGS, MV_MR_SPLITK_MIN_K, decode_matvec, decode_matvec_mr,
};
use super::fast_quant::{
    FastGgufActSchedule, GgufGemmTile, T1_GGUF_MIN_M, T1_GGUF_MM32_CROSSOVER_MAX_TILES,
    fast_gguf_act_schedule, gguf_gemm_tile, gguf_mm64_tiles, gguf_split_k_few_tiles,
};
use super::params::{
    ATTN_DECODE_MAX_TQ, GDN_FUSED_MAX_T, T1_GEMM_MIN_M,
    T1_GEMM_MM64_MIN_M, T1_GGUF_ACT_MM64_MIN_ROWS, T1_GGUF_ACT_QMV_MAX_ROWS, use_gdn_fused_decode,
    use_t1_flash_decode, use_t1_flash_decode_mq, use_t1_flash_prefill, use_t1_gemm, use_t1_gemm_mm64,
    use_t1_mla_prefill,
};
use crate::Dtype;
use kernels::MatmulParams;

#[test]
fn gdn_fused_decode_threshold_locked_to_decode_and_mtp_verify() {
    assert_eq!(GDN_FUSED_MAX_T, 8);
    assert!(!use_gdn_fused_decode(1, 0));
    assert!(use_gdn_fused_decode(1, 1));
    assert!(use_gdn_fused_decode(1, 4));
    assert!(use_gdn_fused_decode(1, 8));
    // Prefill lengths MUST NOT take the decode-oriented GdnPreT1/GdnPostNormT1 path.
    for t in [9usize, 16, 64, 512, 2048] {
        assert!(!use_gdn_fused_decode(1, t), "GDN fused decode must reject prefill t={t}");
    }
    assert!(!use_gdn_fused_decode(2, 1));
}

#[test]
fn attention_and_mla_decode_prefill_thresholds_disjoint_and_locked() {
    assert_eq!(ATTN_DECODE_MAX_TQ, 4);
    assert_eq!(T1_DECODE_SPLITK_MAX_TQ, 15);
    assert_eq!(T1_FLASH_MIN_TQ, 16);

    assert!(use_t1_flash_decode(1, 256, false));
    assert!(use_t1_flash_decode(4, 512, false));
    assert!(use_t1_flash_decode(1, 128, false));
    assert!(!use_t1_flash_decode(1, 0, false));
    assert!(use_t1_flash_decode(1, 64, true));
    for tq in 5..=15 {
        assert!(use_t1_flash_decode(tq, 1024, false));
        assert!(use_t1_flash_decode(tq, 1024, true));
    }

    for tq in [1usize, 4, 8, 15] {
        assert!(!use_t1_flash_prefill(tq));
        assert!(!use_t1_mla_prefill(tq, 576));
    }
    for tq in [16usize, 64, 512, 2048] {
        assert!(!use_t1_flash_decode(tq, 2048, false));
        assert!(use_t1_flash_prefill(tq));
        assert!(use_t1_mla_prefill(tq, 576));
    }
    assert!(!use_t1_mla_prefill(64, 640));

    // Multi-query Split-K flash decode (`t1_attn_flash_decode_mq_d{D}_{dt}`): dense ungated `tq in 2..=15`.
    for d in [64usize, 128, 256, 512] {
        assert_eq!(mq_row_tile(d), if d == 512 { 2 } else { 4 });
        assert!(!use_t1_flash_decode_mq(false, false, 1, 128, d, 1, 32, 8), "tq=1 must stay on single-row decode");
        for tq in 2usize..=15 {
            assert!(use_t1_flash_decode_mq(false, false, tq, 1, d, 1, 32, 8), "d={d} tq={tq}");
            assert!(use_t1_flash_decode_mq(false, false, tq, 512, d, 2, 16, 2), "d={d} tq={tq} b=2");
            assert!(!use_t1_flash_decode_mq(true, false, tq, 512, d, 1, 32, 8), "gated refused");
            assert!(!use_t1_flash_decode_mq(false, true, tq, 512, d, 1, 32, 8), "Q8 refused");
            assert!(!use_t1_flash_decode_mq(false, false, tq, 0, d, 1, 32, 8), "tk=0 refused");
        }
        assert!(!use_t1_flash_decode_mq(false, false, 16, 512, d, 1, 32, 8), "tq=16 refused");
    }
    assert!(!use_t1_flash_decode_mq(false, false, 4, 512, 96, 1, 32, 8));
    assert!(!use_t1_flash_decode_mq(false, false, 4, 512, 128, 1, 32, 0));
    assert!(!use_t1_flash_decode_mq(false, false, 4, 512, 128, 0, 32, 8));
    assert!(!use_t1_flash_decode_mq(false, false, 4, 512, 128, 1, 30, 8)); // h % hkv != 0
    assert!(use_t1_flash_decode_mq(false, false, 4, 512, 128, 1, 65535, 65535));
    assert!(!use_t1_flash_decode_mq(false, false, 4, 512, 128, 1, 65536, 65536)); // b * hkv > 65535
    assert_eq!(mq_scratch_bytes(128, 4, 128).unwrap(), 128 * 4 * 130 * 4);
    assert!(matches!(
        mq_scratch_bytes(usize::MAX, 4, 128),
        Err(crate::Error::Unsupported(m)) if m == "FastFlashAttention mq scratch size overflow"
    ));
}

#[test]
fn t1_gemm_and_act_thresholds_locked() {
    let _lock = super::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::t1_thresholds::reset_active_t1_thresholds();
    assert_eq!(T1_GEMM_MIN_M, 8);
    assert_eq!(T1_GGUF_MIN_M, T1_GEMM_MIN_M);
    assert_eq!(T1_GEMM_MM64_MIN_M, 32);
    assert_eq!(T1_GGUF_ACT_QMV_MAX_ROWS, 4);
    assert_eq!(T1_GGUF_ACT_MM64_MIN_ROWS, 32);
    assert_eq!(MatmulParams::T1_MM64_THREADS, 256);
    assert_eq!(MatmulParams::T1_GGUF_MM64_THREADS, 128);
    assert_eq!(MatmulParams::T1_GGUF_MM64_ACT_BN, 32);

    // `FastGgufAct` deterministic routing across all 4 regimes + `!simdgroup_f16_f32` guard.
    assert_eq!(fast_gguf_act_schedule(0, true), None);
    assert_eq!(fast_gguf_act_schedule(0, false), None);
    for rows in 1usize..=4 {
        assert_eq!(fast_gguf_act_schedule(rows, true), Some(FastGgufActSchedule::Qmv), "rows={rows}");
        assert_eq!(fast_gguf_act_schedule(rows, false), Some(FastGgufActSchedule::Qmv), "rows={rows} no-cap");
    }
    for rows in [5usize, 16, 17, 31] {
        assert_eq!(fast_gguf_act_schedule(rows, true), Some(FastGgufActSchedule::Mm16), "rows={rows}");
        assert_eq!(fast_gguf_act_schedule(rows, false), None, "rows={rows} must reject without simdgroup_f16_f32");
    }
    for rows in [32usize, 33, 63, 64, 65, 512, 70_000] {
        assert_eq!(fast_gguf_act_schedule(rows, true), Some(FastGgufActSchedule::Mm64), "rows={rows}");
        assert_eq!(fast_gguf_act_schedule(rows, false), None, "rows={rows} must reject without simdgroup_f16_f32");
    }
    assert!(!super::fast_quant::fast_gguf_act_rows_supported(0).unwrap());
    assert!(super::fast_quant::fast_gguf_act_rows_supported(1).unwrap());
    assert!(super::fast_quant::fast_gguf_act_rows_supported(4).unwrap());
    assert!(!super::fast_quant::fast_gguf_act_rows_supported(usize::MAX).unwrap());
    if let Ok(ctx) = crate::context() {
        assert_eq!(
            super::fast_quant::fast_gguf_act_rows_supported(32).unwrap(),
            ctx.caps.simdgroup_f16_f32
        );
    }

    for m in [1u32, 4, 7] {
        assert!(!use_t1_gemm(m));
        assert!(!use_t1_gemm_mm64(m));
    }
    for m in [8u32, 16, 31] {
        assert!(use_t1_gemm(m));
        assert!(!use_t1_gemm_mm64(m));
    }
    for m in [32u32, 64, 512] {
        assert!(use_t1_gemm(m));
        assert!(use_t1_gemm_mm64(m));
    }
}

fn kc_params(batch: u32, m: u32, n: u32, k: u32) -> MatmulParams {
    MatmulParams {
        m,
        n,
        k,
        batch,
        a_bs: i64::from(m) * i64::from(k),
        a_rs: i64::from(k),
        a_cs: 1,
        a_off: 0,
        b_bs: i64::from(n) * i64::from(k),
        b_rs: 1,
        b_cs: i64::from(k),
        b_off: 0,
    }
}

#[test]
fn t1_gguf_split_k_few_tiles_includes_64_tile_boundary() {
    assert!(gguf_split_k_few_tiles(&kc_params(1, 448, 576, 4096))); // 63 tiles
    assert!(gguf_split_k_few_tiles(&kc_params(1, 512, 512, 4096))); // 64 tiles
    assert!(!gguf_split_k_few_tiles(&kc_params(1, 320, 832, 4096))); // 65 tiles
    assert!(gguf_split_k_few_tiles(&kc_params(2, 512, 256, 4096))); // 64 batched tiles
    assert!(!gguf_split_k_few_tiles(&kc_params(2, 512, 257, 4096))); // 80 batched tiles
    assert!(!gguf_split_k_few_tiles(&kc_params(1, 512, 512, 3840)));
    assert!(!gguf_split_k_few_tiles(&kc_params(1, 32, 512, 4096)));
    assert!(!gguf_split_k_few_tiles(&kc_params(1, 1025, 64, 4096)));
}

#[test]
fn t1_gguf_mm32_tile_crossover_locked() {
    use GgufGemmTile::{Mm16, Mm32, Mm64};

    assert_eq!(T1_GGUF_MM32_CROSSOVER_MAX_TILES, 512);
    for mm64_min_m in [24, 32, 64] {
        for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            assert_eq!(gguf_gemm_tile(&kc_params(1, 16, 64, 256), dt, mm64_min_m), Mm16);
            // More than 512 tiles isolates the row thresholds from the crossover.
            assert_eq!(gguf_gemm_tile(&kc_params(1, 16, 32769, 256), dt, mm64_min_m), Mm16);
            for m in 17..mm64_min_m {
                assert_eq!(gguf_gemm_tile(&kc_params(1, m, 32769, 256), dt, mm64_min_m), Mm32);
            }
            assert_eq!(gguf_gemm_tile(&kc_params(1, mm64_min_m, 32769, 256), dt, mm64_min_m), Mm64);
        }
        for (tiles, want) in [(511, Mm32), (512, Mm32), (513, Mm64)] {
            let p = kc_params(1, 64, (tiles - 1) * 64 + 1, 256);
            assert_eq!(gguf_mm64_tiles(&p), tiles as usize);
            assert_eq!(gguf_gemm_tile(&p, Dtype::F16, mm64_min_m), want);
            assert_eq!(gguf_gemm_tile(&p, Dtype::BF16, mm64_min_m), want);
            assert_eq!(gguf_gemm_tile(&p, Dtype::F32, mm64_min_m), Mm64);
        }
    }

    for (batch, n, tiles, want) in [(2, 16384, 512, Mm32), (2, 16385, 514, Mm64), (0, 16384, 0, Mm64), (1, 0, 0, Mm64)] {
        let p = kc_params(batch, 64, n, 256);
        assert_eq!(gguf_mm64_tiles(&p), tiles);
        assert_eq!(gguf_gemm_tile(&p, Dtype::F16, 32), want);
    }
    let huge = kc_params(u32::MAX, u32::MAX, u32::MAX, 256);
    assert_eq!(gguf_mm64_tiles(&huge), usize::MAX);
    assert_eq!(gguf_gemm_tile(&huge, Dtype::BF16, 32), Mm64);
}

#[test]
fn fast_gguf_qmv_and_mm_determinism_tolerances_and_t2_fallback() {
    use crate::{Array, Device, GgufWeight};
    use reference::gguf::GgufFormat;

    let _t1 = crate::eval::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::eval::t1_thresholds::reset_active_t1_thresholds();
    let mut rng = reference::rng::Rng::new(0x9a17);
    let (n, k) = (16usize, 64usize);
    let n_blocks = n * (k / 32);
    let mut raw = Vec::with_capacity(n_blocks * GgufFormat::Q4_0.block_bytes());
    for b in 0..n_blocks {
        // f16 scale = 0.125 (0x3000 LE) + 16 nibble bytes
        raw.extend_from_slice(&0x3000u16.to_le_bytes());
        for j in 0..16 {
            let lo = ((b + j * 3) % 15 + 1) as u8;
            let hi = ((b * 5 + j) % 15 + 1) as u8;
            raw.push(lo | (hi << 4));
        }
    }
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();
    let wc = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Cpu).unwrap();

    for m in [1usize, 4, 7, 16] {
        let xv: Vec<f32> = (0..m * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
        for (dt, qmv_tol, mm_tol) in [
            (Dtype::F32, 2e-5f32, 1e-2f32),
            (Dtype::F16, 2e-3f32, 1e-2f32),
            (Dtype::BF16, 1.6e-2f32, 3e-2f32),
        ] {
            let xg = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let xc = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
            let y1 = xg.try_fast_gguf_matmul(&wg).unwrap();
            let y2 = xg.try_fast_gguf_matmul(&wg).unwrap();
            assert_eq!(y1.to_bits().unwrap(), y2.to_bits().unwrap(), "M={m} {dt:?} to_bits determinism");
            let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let want = xc.try_gguf_matmul(&wc).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let tol = if (m as u32) < T1_GGUF_MIN_M { qmv_tol } else { mm_tol };
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let lim = tol * b.abs().max(1.0);
                assert!((a - b).abs() <= lim, "M={m} {dt:?} [{i}]: {a} vs {b} (lim {lim})");
            }
        }
    }

    // Ternary weights take the Fast GPU path and the Exact CPU path.
    let (nt, kt) = (9usize, 256usize);
    for fmt in [GgufFormat::TQ1_0, GgufFormat::TQ2_0] {
        let block_bytes = fmt.block_bytes();
        let raw: Vec<u8> = (0..nt).flat_map(|b| {
            (0..block_bytes - 2).map(move |j| (b * 37 + j * 13) as u8)
                .chain(0x3400u16.to_le_bytes())
        }).collect();
        let w_tqg = GgufWeight::from_blocks(&raw, fmt, &[nt, kt], Device::Gpu).unwrap();
        let w_tqc = GgufWeight::from_blocks(&raw, fmt, &[nt, kt], Device::Cpu).unwrap();
        let weights = w_tqc.try_dequantize(crate::Dtype::F32).unwrap().to_vec().unwrap();
        for m in [1usize, 16] {
            let xv: Vec<f32> = (0..m * kt).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let xg = Array::from_slice(&xv, &[m, kt], Device::Gpu).unwrap();
            let xc = Array::from_slice(&xv, &[m, kt], Device::Cpu).unwrap();
            let exact = xc.try_gguf_matmul(&w_tqc).unwrap();
            assert_eq!(xc.try_fast_gguf_matmul(&w_tqc).unwrap().to_bits().unwrap(), exact.to_bits().unwrap());
            let fast = xg.try_fast_gguf_matmul(&w_tqg).unwrap();
            assert_eq!(fast.to_bits().unwrap(), xg.try_fast_gguf_matmul(&w_tqg).unwrap().to_bits().unwrap());
            for (i, (g, w)) in fast.to_vec().unwrap().into_iter().zip(exact.to_vec().unwrap()).enumerate() {
                let lim = if m == 1 {
                    let col = &weights[i * kt..(i + 1) * kt];
                    2e-5 * xv.iter().zip(col).map(|(a, b)| (a * b).abs()).sum::<f32>().max(1e-3)
                } else {
                    1.5e-2 + 5e-3 * w.abs()
                };
                assert!((g - w).abs() <= lim, "{fmt:?} M={m} [{i}]: {g} vs {w} (lim {lim})");
            }
        }
    }
}

#[test]
fn fast_gather_tq_clamped_relu2_rejects_misaligned_k() {
    use crate::array::Prim;
    use crate::{Array, Device, Dtype, Error};
    use reference::gguf::GgufFormat;

    let x = Array::from_slice(&[0.0f32; 48], &[1, 1, 48], Device::Gpu).unwrap();
    let idx = Array::from_indices(&[0], &[1, 1], Device::Gpu).unwrap();
    let plane = Array::from_indices(&[0; 16], &[1, 1, 16], Device::Gpu).unwrap();
    let y = Array::op(
        Prim::FastGatherGgufClampedRelu2 { fmt: GgufFormat::TQ2_0, clamp_bits: 7.0f32.to_bits() },
        Dtype::F32, vec![1, 1, 1], Device::Gpu,
        vec![x, idx, plane.clone(), plane],
    ).unwrap();
    assert!(matches!(y.to_vec(), Err(Error::Unsupported(m)) if m == "FastGatherGgufClampedRelu2 requires T1 GGUF QMV support"));
}

#[test]
fn t1_dense_mv_kc_mr_dispatch_boundaries_locked() {
    assert_eq!(MV_MR_SPLITK_MAX_TGS, 32);
    assert_eq!(MV_MR_SPLITK_MIN_K, 2048);

    // M range: 0/1 and >=9 rejected; 2..=4 -> "m4"; 5..=8 -> "m8".
    for m in [0u32, 1, 9, 16, 32, 64] {
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 512, 2048), Dtype::F16, Dtype::F16), None, "m={m}");
    }
    for m in 2u32..=4 {
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 512, 2048), Dtype::F16, Dtype::F16), Some("m4"), "m={m}");
    }
    for m in 5u32..=8 {
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 512, 2048), Dtype::F16, Dtype::F16), Some("m8"), "m={m}");
    }

    // Ultra-narrow N + large K Split-K crossover: yields to `t1_dense_mm16_sk` ONLY when
    // `M >= 4 && ceil(N / 8) * batch < 32 && K >= 2048`.
    for m in [2u32, 3] {
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 128, 2048), Dtype::BF16, Dtype::BF16), Some("m4"));
    }
    for m in [4u32, 5, 7, 8] {
        // ceil(248/8) = 31 < 32, K = 2048 -> yields to Split-K.
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 248, 2048), Dtype::BF16, Dtype::BF16), None, "m={m} n=248");
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 128, 4096), Dtype::BF16, Dtype::BF16), None, "m={m} n=128");
        // ceil(249/8) = 32 >= 32 -> stays on multi-row GEMV.
        let want = Some(if m <= 4 { "m4" } else { "m8" });
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 249, 2048), Dtype::BF16, Dtype::BF16), want, "m={m} n=249");
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 256, 2048), Dtype::BF16, Dtype::BF16), want, "m={m} n=256");
        // K = 2040 (< 2048, multiple of 8) -> stays on multi-row GEMV even for ultra-narrow N.
        assert_eq!(decode_matvec_mr(&kc_params(1, m, 64, 2040), Dtype::BF16, Dtype::BF16), want, "m={m} k=2040");
        // Batch scales TG count: ceil(128/8) * 2 = 32 -> stays on multi-row GEMV; ceil(120/8) * 2 = 30 -> Split-K.
        assert_eq!(decode_matvec_mr(&kc_params(2, m, 128, 2048), Dtype::BF16, Dtype::BF16), want, "m={m} b=2 n=128");
        assert_eq!(decode_matvec_mr(&kc_params(2, m, 120, 2048), Dtype::BF16, Dtype::BF16), None, "m={m} b=2 n=120");
    }

    // Allowed dtype pairs (all 5 pipeline tags) vs disallowed pairs.
    let base = kc_params(1, 4, 256, 512);
    for (in_dt, out_dt) in [
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F16),
        (Dtype::F16, Dtype::F32),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::BF16, Dtype::F32),
    ] {
        assert_eq!(decode_matvec_mr(&base, in_dt, out_dt), Some("m4"), "{in_dt:?}->{out_dt:?}");
    }
    for (in_dt, out_dt) in [
        (Dtype::F32, Dtype::F16),
        (Dtype::F32, Dtype::BF16),
        (Dtype::F32, Dtype::U32),
        (Dtype::F16, Dtype::BF16),
        (Dtype::BF16, Dtype::F16),
        (Dtype::U32, Dtype::U32),
        (Dtype::U32, Dtype::F32),
    ] {
        assert_eq!(decode_matvec_mr(&base, in_dt, out_dt), None, "{in_dt:?}->{out_dt:?}");
    }

    // Zero dims, non-K-contiguous layout, K % 8 != 0, and unaligned/negative strides or offsets.
    assert_eq!(decode_matvec_mr(&kc_params(1, 4, 0, 512), Dtype::F32, Dtype::F32), None);
    assert_eq!(decode_matvec_mr(&kc_params(1, 4, 256, 0), Dtype::F32, Dtype::F32), None);
    assert_eq!(decode_matvec_mr(&kc_params(0, 4, 256, 512), Dtype::F32, Dtype::F32), None);
    assert_eq!(decode_matvec_mr(&kc_params(1, 4, 256, 516), Dtype::F32, Dtype::F32), None);

    let mut nc = base;
    nc.b_rs = 256;
    nc.b_cs = 1;
    assert_eq!(decode_matvec_mr(&nc, Dtype::F32, Dtype::F32), None);

    let mut bad = base;
    bad.b_cs = 1;
    assert_eq!(decode_matvec_mr(&bad, Dtype::F32, Dtype::F32), None);

    let mut bad = base;
    bad.a_cs = 2;
    assert_eq!(decode_matvec_mr(&bad, Dtype::F32, Dtype::F32), None);

    for delta in [2i64, -4i64] {
        for field in 0..6 {
            let mut p = base;
            match field {
                0 => p.a_bs = delta,
                1 => p.a_rs = delta,
                2 => p.a_off = delta,
                3 => p.b_bs = delta,
                4 => p.b_cs = delta,
                _ => p.b_off = delta,
            }
            assert_eq!(decode_matvec_mr(&p, Dtype::F32, Dtype::F32), None, "field={field} val={delta}");
        }
    }
}

fn nc_params(batch: u32, m: u32, n: u32, k: u32) -> MatmulParams {
    MatmulParams {
        m,
        n,
        k,
        batch,
        a_bs: i64::from(m) * i64::from(k),
        a_rs: i64::from(k),
        a_cs: 1,
        a_off: 0,
        b_bs: i64::from(k) * i64::from(n),
        b_rs: i64::from(n),
        b_cs: 1,
        b_off: 0,
    }
}

#[test]
fn t1_dense_mv_nc_mixed_w16_dispatch_boundaries_locked() {
    // All N-contiguous M==1 shapes — including GLM-4.7-Flash MLA W_uv/W_uk and mixed F32xF16/BF16 —
    // dispatch on 128-col/TG `t1_dense_mv_nc_*`.
    let w_uv = nc_params(20, 1, 256, 512);
    let w_uk = nc_params(20, 1, 512, 192);
    for (a_dt, b_dt, out_dt, want_tag) in [
        (Dtype::F32, Dtype::F32, Dtype::F32, "f32"),
        (Dtype::F16, Dtype::F16, Dtype::F16, "f16"),
        (Dtype::F16, Dtype::F16, Dtype::F32, "f16_f32"),
        (Dtype::BF16, Dtype::BF16, Dtype::BF16, "bf16"),
        (Dtype::BF16, Dtype::BF16, Dtype::F32, "bf16_f32"),
        (Dtype::F32, Dtype::F16, Dtype::F32, "f32_w16"),
        (Dtype::F32, Dtype::BF16, Dtype::F32, "f32_wbf16"),
    ] {
        assert_eq!(decode_matvec(&w_uv, a_dt, b_dt, out_dt), Some((DecodeMvKind::Nc, want_tag)), "w_uv {a_dt:?}x{b_dt:?}->{out_dt:?}");
        assert_eq!(decode_matvec(&w_uk, a_dt, b_dt, out_dt), Some((DecodeMvKind::Nc, want_tag)), "w_uk {a_dt:?}x{b_dt:?}->{out_dt:?}");
    }

    // Tail-K (K=37) + partial last 128-col TG (N=132) with 4-aligned a_bs:
    //   - batch=1 (`a_bs=0`) enters `Nc`
    //   - batch=4 with padded `a_bs=40` enters `Nc` (whereas unpadded `a_bs=37` is rejected -> T2)
    let mut tail_b1 = nc_params(1, 1, 132, 37);
    tail_b1.a_bs = 0;
    assert_eq!(decode_matvec(&tail_b1, Dtype::F32, Dtype::F16, Dtype::F32), Some((DecodeMvKind::Nc, "f32_w16")));
    assert_eq!(decode_matvec(&tail_b1, Dtype::F32, Dtype::BF16, Dtype::F32), Some((DecodeMvKind::Nc, "f32_wbf16")));

    let mut tail_b4 = nc_params(4, 1, 132, 37);
    assert_eq!(decode_matvec(&tail_b4, Dtype::F32, Dtype::F16, Dtype::F32), None); // a_bs=37 unaligned
    tail_b4.a_bs = 40;
    assert_eq!(decode_matvec(&tail_b4, Dtype::F32, Dtype::F16, Dtype::F32), Some((DecodeMvKind::Nc, "f32_w16")));
    assert_eq!(decode_matvec(&tail_b4, Dtype::F32, Dtype::BF16, Dtype::F32), Some((DecodeMvKind::Nc, "f32_wbf16")));

    // Disallowed dtype combinations -> None.
    for (a_dt, b_dt, out_dt) in [
        (Dtype::F16, Dtype::F32, Dtype::F32),
        (Dtype::BF16, Dtype::F32, Dtype::F32),
        (Dtype::F32, Dtype::F16, Dtype::F16),
        (Dtype::F32, Dtype::BF16, Dtype::BF16),
        (Dtype::F16, Dtype::BF16, Dtype::F32),
        (Dtype::BF16, Dtype::F16, Dtype::F32),
        (Dtype::F32, Dtype::U32, Dtype::F32),
        (Dtype::U32, Dtype::U32, Dtype::U32),
    ] {
        assert_eq!(decode_matvec(&w_uk, a_dt, b_dt, out_dt), None, "{a_dt:?}x{b_dt:?}->{out_dt:?}");
    }

    // K-contiguous B: same-dtype eligible for Kc, mixed F32 x F16/BF16 must reject (None).
    let kc = kc_params(1, 1, 64, 2048);
    assert_eq!(decode_matvec(&kc, Dtype::F32, Dtype::F32, Dtype::F32), Some((DecodeMvKind::Kc, "f32")));
    assert_eq!(decode_matvec(&kc, Dtype::F32, Dtype::F16, Dtype::F32), None);
    assert_eq!(decode_matvec(&kc, Dtype::F32, Dtype::BF16, Dtype::F32), None);

    // Non-1 M, zero dims, non-multiple-of-4 N, a_cs != 1, and unaligned/negative strides or offsets.
    for m in [0u32, 2, 4, 8, 32] {
        assert_eq!(decode_matvec(&nc_params(20, m, 512, 192), Dtype::F32, Dtype::F16, Dtype::F32), None, "m={m}");
    }
    assert_eq!(decode_matvec(&nc_params(20, 1, 0, 192), Dtype::F32, Dtype::F16, Dtype::F32), None);
    assert_eq!(decode_matvec(&nc_params(20, 1, 512, 0), Dtype::F32, Dtype::F16, Dtype::F32), None);
    assert_eq!(decode_matvec(&nc_params(0, 1, 512, 192), Dtype::F32, Dtype::F16, Dtype::F32), None);
    for n in [1u32, 2, 3, 254, 510] {
        assert_eq!(decode_matvec(&nc_params(20, 1, n, 192), Dtype::F32, Dtype::F16, Dtype::F32), None, "n={n}");
    }
    let mut bad = w_uk;
    bad.a_cs = 2;
    assert_eq!(decode_matvec(&bad, Dtype::F32, Dtype::F16, Dtype::F32), None);

    for delta in [2i64, -4i64] {
        for field in 0..5 {
            let mut p = w_uk;
            match field {
                0 => p.a_bs = delta,
                1 => p.a_off = delta,
                2 => p.b_bs = delta,
                3 => p.b_rs = delta,
                _ => p.b_off = delta,
            }
            assert_eq!(decode_matvec(&p, Dtype::F32, Dtype::F16, Dtype::F32), None, "field={field} val={delta}");
        }
    }
}
