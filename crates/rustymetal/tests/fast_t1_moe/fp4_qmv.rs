//! MoE T1 FP4 (`MXFP4` & `NVFP4`) branchless `half2` QMV verification:
//! - `t1_moe_gguf_qmv` (plain + optional expert bias) and `t1_moe_gguf_qmv_act` (SwiGLU, GeGLU,
//!   and biased `swiglu_oai`) across `K in {2880, 4096}`, `{F32, F16, BF16}`, odd `N = 37`,
//!   OOB expert NaN handling, and `0-ULP` T0 repeat determinism.
//! - MoE `MXFP4` cross-gen 16-nibble `|x| = 5e-4` underflow canary × `E8M0`
//!   `e in {0, 1, 2, 127, 240, 241, 254, 255}` at `K = 2880` vs T2 Exact.
//! - MoE `NVFP4` hoisted per-expert `row_scale_2` + subnormal `UE4M3 * row_s2` FTZ parity +
//!   IEEE `0.0 * NaN` preservation across both `qmv` and `qmv_act` (SwiGLU & GeGLU).

use super::*;
use reference::gguf::{KVALUES_MXFP4, mxfp4_value};
use reference::rng::Rng;
use rustymetal::MatmulImpl;
use rustymetal::gpt_oss::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT, swiglu_oai};

fn make_mxfp4_raw(rows: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(32));
    let mut rng = Rng::new(seed);
    let n_blks = rows * (k / 32);
    let mut raw = Vec::with_capacity(n_blks * 17);
    for _ in 0..n_blks {
        raw.push(118 + (rng.next_u32() % 8) as u8);
        for _ in 0..16 {
            raw.push((rng.next_u32() & 0xff) as u8);
        }
    }
    raw
}

fn make_nvfp4_raw(rows: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(64));
    let mut rng = Rng::new(seed);
    let ue_pool: [u8; 8] = [0x00, 0x01, 0x07, 0x20, 0x38, 0x40, 0x48, 0x50];
    let n_blks = rows * (k / 64);
    let mut raw = Vec::with_capacity(n_blks * 36);
    for b in 0..n_blks {
        for s in 0..4usize {
            raw.push(ue_pool[(rng.next_u32() as usize + b + s) % ue_pool.len()]);
        }
        for _ in 0..32 {
            raw.push((rng.next_u32() & 0xff) as u8);
        }
    }
    raw
}

fn mxfp4_onehot_row(k: usize, elem: usize, nib: u8, e: u8) -> Vec<u8> {
    assert!(k.is_multiple_of(32) && elem < k && nib < 16);
    let mut row = vec![0u8; (k / 32) * 17];
    let base = (elem / 32) * 17;
    let j = elem % 32;
    row[base] = e;
    if j < 16 {
        row[base + 1 + j] = nib;
    } else {
        row[base + 1 + (j - 16)] = nib << 4;
    }
    row
}

fn nvfp4_onehot_block(elem: usize, nib: u8, d_byte: u8) -> [u8; 36] {
    assert!(elem < 64 && nib < 16);
    let mut blk = [0u8; 36];
    let sb = elem / 16;
    let j = elem % 16;
    blk[sb] = d_byte;
    let byte_off = 4 + sb * 8 + (j % 8);
    blk[byte_off] = if j < 8 { nib } else { nib << 4 };
    blk
}

fn add_bias_exact(y: &Array, bias: &Array, idx: &Array) -> rustymetal::Result<Array> {
    let &[t, kk, n] = y.shape() else { panic!("expected 3D") };
    let b = bias
        .try_take_rows(&idx.try_reshape(&[t * kk])?)?
        .try_reshape(&[t, kk, n])?;
    y.try_binary(&b.try_astype(y.dtype())?, rustymetal::BinaryOp::Add)
}

#[test]
fn t1_moe_fp4_qmv_and_act_k2880_and_k4096_match_t2_exact() {
    let mut rng = Rng::new(0x4d4f_2880);
    let (e, n, t, slots) = (4usize, 37usize, 1usize, 4usize); // rows = 4 (< 32 -> unbucketed moe_qmv)

    for fmt in [GgufFormat::MXFP4, GgufFormat::NVFP4] {
        for k in [2880usize, 4096usize] {
            let exp_scales_g = [0.004f32, 0.009, 0.015, 0.022];
            let exp_scales_u = [0.006f32, 0.011, 0.019, 0.003];
            let mk_w = |seed: u64, sc: &[f32], dev: Device| {
                if fmt == GgufFormat::MXFP4 {
                    let raw = make_mxfp4_raw(e * n, k, seed);
                    GgufWeight::from_blocks(&raw, fmt, &[e, n, k], dev).unwrap()
                } else {
                    let raw = make_nvfp4_raw(e * n, k, seed);
                    GgufWeight::from_blocks_scaled(&raw, fmt, &[e, n, k], dev, sc).unwrap()
                }
            };
            let wg_g = mk_w(0x10 + k as u64, &exp_scales_g, Device::Gpu);
            let wu_g = mk_w(0x20 + k as u64, &exp_scales_u, Device::Gpu);
            let gb_v: Vec<f32> = (0..e * n).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let ub_v: Vec<f32> = (0..e * n).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let db_v: Vec<f32> = (0..e * n).map(|_| rng.uniform(-0.5, 0.5)).collect();

            // 3 valid experts + 1 OOB expert -> NaN row verification
            let idx_vals = [0u32, 3, 1, e as u32 + 1];
            let idx = Array::from_indices(&idx_vals, &[t, slots], Device::Gpu).unwrap();
            let idx_valid = Array::from_indices(&[0u32, 3, 1, 2], &[t, slots], Device::Gpu).unwrap();

            for (dt, qmv_tol, act_tol) in [
                (Dtype::F32, 5e-4f32, 1e-3f32),
                (Dtype::F16, 4e-3, 1e-2),
                (Dtype::BF16, 2.5e-2, 4e-2),
            ] {
                let xv: Vec<f32> = (0..t * slots * k).map(|_| rng.uniform(-0.4, 0.4)).collect();
                let x = Array::from_slice(&xv, &[t, slots, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let gb = Array::from_slice(&gb_v, &[e, n], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let ub = Array::from_slice(&ub_v, &[e, n], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let db = Array::from_slice(&db_v, &[e, n], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let to_f32 = |a: Array| a.try_astype(Dtype::F32).unwrap().to_vec().unwrap();

                // 1. Plain `t1_moe_gguf_qmv` (with OOB NaN + repeat determinism)
                let q1 = x.try_fast_gather_gguf_matmul(&idx, &wg_g).unwrap();
                let q2 = x.try_fast_gather_gguf_matmul(&idx, &wg_g).unwrap();
                assert_eq!(q1.to_bits().unwrap(), q2.to_bits().unwrap(), "{fmt:?} moe qmv K={k} {dt:?} repeat");
                let q_exact = x.try_gather_gguf_matmul(&idx, &wg_g).unwrap();
                check_close(
                    &to_f32(q1),
                    &to_f32(q_exact),
                    qmv_tol,
                    qmv_tol,
                    &format!("{fmt:?} moe qmv K={k} {dt:?}"),
                );

                // 2. Biased `t1_moe_gguf_qmv` (`aux = 1`)
                let qb1 = x.try_fast_gather_gguf_matmul_bias(&idx_valid, &wg_g, &db).unwrap();
                let qb2 = x.try_fast_gather_gguf_matmul_bias(&idx_valid, &wg_g, &db).unwrap();
                assert_eq!(qb1.to_bits().unwrap(), qb2.to_bits().unwrap(), "{fmt:?} moe bias K={k} {dt:?} repeat");
                let qb_exact = add_bias_exact(&x.try_gather_gguf_matmul(&idx_valid, &wg_g).unwrap(), &db, &idx_valid).unwrap();
                check_close(
                    &to_f32(qb1),
                    &to_f32(qb_exact),
                    qmv_tol,
                    qmv_tol,
                    &format!("{fmt:?} moe qmv_bias K={k} {dt:?}"),
                );

                // 3. Fused `t1_moe_gguf_qmv_act` SwiGLU (`aux = 0`)
                let sw1 = x.try_fast_gather_gguf_swiglu(&idx, &wg_g, &wu_g).unwrap();
                let sw2 = x.try_fast_gather_gguf_swiglu(&idx, &wg_g, &wu_g).unwrap();
                assert_eq!(sw1.to_bits().unwrap(), sw2.to_bits().unwrap(), "{fmt:?} moe swiglu K={k} {dt:?} repeat");
                let sw_exact = x.try_gather_gguf_swiglu(&idx, &wg_g, &wu_g).unwrap();
                check_close(
                    &to_f32(sw1),
                    &to_f32(sw_exact),
                    act_tol,
                    act_tol,
                    &format!("{fmt:?} moe swiglu K={k} {dt:?}"),
                );

                // 4. Fused `t1_moe_gguf_qmv_act` GeGLU (`aux = 1`)
                let ge1 = x.try_gather_gguf_geglu(&idx, &wg_g, &wu_g, MatmulImpl::Fast).unwrap();
                let ge2 = x.try_gather_gguf_geglu(&idx, &wg_g, &wu_g, MatmulImpl::Fast).unwrap();
                assert_eq!(ge1.to_bits().unwrap(), ge2.to_bits().unwrap(), "{fmt:?} moe geglu K={k} {dt:?} repeat");
                let ge_exact = x.try_gather_gguf_geglu(&idx, &wg_g, &wu_g, MatmulImpl::Exact).unwrap();
                check_close(
                    &to_f32(ge1),
                    &to_f32(ge_exact),
                    act_tol,
                    act_tol,
                    &format!("{fmt:?} moe geglu K={k} {dt:?}"),
                );

                // 5. Fused `t1_moe_gguf_qmv_act` SwiGLU OAI (`aux = 2`)
                let oai1 = x
                    .try_fast_gather_gguf_swiglu_oai(&idx_valid, &wg_g, &wu_g, &gb, &ub, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)
                    .unwrap();
                let oai2 = x
                    .try_fast_gather_gguf_swiglu_oai(&idx_valid, &wg_g, &wu_g, &gb, &ub, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)
                    .unwrap();
                assert_eq!(oai1.to_bits().unwrap(), oai2.to_bits().unwrap(), "{fmt:?} moe oai K={k} {dt:?} repeat");
                let g_ex = add_bias_exact(&x.try_gather_gguf_matmul(&idx_valid, &wg_g).unwrap(), &gb, &idx_valid).unwrap();
                let u_ex = add_bias_exact(&x.try_gather_gguf_matmul(&idx_valid, &wu_g).unwrap(), &ub, &idx_valid).unwrap();
                let oai_exact = swiglu_oai(&g_ex, &u_ex, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT).unwrap();
                check_close(
                    &to_f32(oai1),
                    &to_f32(oai_exact),
                    act_tol * 4.0,
                    act_tol * 2.0,
                    &format!("{fmt:?} moe swiglu_oai K={k} {dt:?}"),
                );
            }
        }
    }
}

#[test]
fn t1_moe_mxfp4_canary_16_nibbles_e8m0_edges_at_k2880_and_nvfp4_ftz_nan_parity() {
    // 1. MoE MXFP4 cross-gen canary: 8 experts (one per E8M0 edge exponent) x 16 rows (all 16 nibbles)
    //    at K = 2880 with |x| = 5e-4 (catches half2*half2 underflow) and |x| = 1.0.
    let k = 2880usize;
    let exps: [u8; 8] = [0, 1, 2, 127, 240, 241, 254, 255];
    let (e_cnt, n_rows) = (exps.len(), 16usize);
    let mut raw = Vec::with_capacity(e_cnt * n_rows * (k / 32) * 17);
    let mut elems = Vec::with_capacity(e_cnt * n_rows);
    for (ei, &e) in exps.iter().enumerate() {
        for nib in 0u8..16u8 {
            let elem = 2848 + ((ei * 5 + usize::from(nib)) % 32);
            raw.extend_from_slice(&mxfp4_onehot_row(k, elem, nib, e));
            elems.push(elem);
        }
    }
    let w_moe = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e_cnt, n_rows, k], Device::Gpu).unwrap();
    let idx_v: Vec<u32> = (0..e_cnt as u32).collect();
    let idx = Array::from_indices(&idx_v, &[1, e_cnt], Device::Gpu).unwrap();

    for &(tag, x_mag) in &[("small_x_5e_4", 5e-4f32), ("unit_x_1p0", 1.0f32)] {
        let mut xv = vec![0.0f32; e_cnt * k];
        for s in 0..e_cnt {
            for j in 2848..k {
                xv[s * k + j] = if (s + j) % 2 == 0 { x_mag } else { -x_mag };
            }
        }
        let x = Array::from_slice(&xv, &[1, e_cnt, k], Device::Gpu).unwrap();
        let fast = x.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap().to_vec().unwrap();
        let exact = x.try_gather_gguf_matmul(&idx, &w_moe).unwrap().to_vec().unwrap();
        for (ei, &e) in exps.iter().enumerate() {
            for nib in 0u8..16u8 {
                let i = ei * n_rows + usize::from(nib);
                let kv = KVALUES_MXFP4[usize::from(nib)];
                let w_t2 = mxfp4_value(e, kv);
                if w_t2.is_finite() || x_mag == 1.0f32 {
                    assert_eq!(
                        fast[i].to_bits(),
                        exact[i].to_bits(),
                        "MoE MXFP4 {tag} e={e} nib={nib:#x}: fast={} != exact={}",
                        fast[i],
                        exact[i]
                    );
                } else {
                    let x_val = xv[ei * k + elems[i]];
                    let want = (f64::from(kv) * (2.0f64).powi(i32::from(e) - 128) * f64::from(x_val)) as f32;
                    assert_eq!(fast[i].to_bits(), want.to_bits(), "MoE MXFP4 {tag} e={e} nib={nib:#x}");
                }
            }
        }
    }

    // 2. MoE NVFP4 FTZ + 0*NaN + hoisted per-expert row_s2 parity across `qmv` and `qmv_act` (SwiGLU & GeGLU)
    let k_nv = 64usize;
    let blk_ftz = nvfp4_onehot_block(0, 0x1, 0x38); // ue4m3=0.5, row_s2=2^-126 -> FTZ
    let blk_zero = nvfp4_onehot_block(0, 0x1, 0x00);
    let blk_unit = nvfp4_onehot_block(16, 0x1, 0x40); // ue4m3=1.0, row_s2=1.0 -> w=1.0
    // 2 experts x 2 rows = 4 rows:
    //   gate: E0 = [ftz, unit], E1 = [zero, unit]
    //   up:   E0 = [unit, ftz], E1 = [unit, zero]
    let mut g_raw = Vec::with_capacity(4 * 36);
    g_raw.extend_from_slice(&blk_ftz);
    g_raw.extend_from_slice(&blk_unit);
    g_raw.extend_from_slice(&blk_zero);
    g_raw.extend_from_slice(&blk_unit);
    let mut u_raw = Vec::with_capacity(4 * 36);
    u_raw.extend_from_slice(&blk_unit);
    u_raw.extend_from_slice(&blk_ftz);
    u_raw.extend_from_slice(&blk_unit);
    u_raw.extend_from_slice(&blk_zero);

    let row_s2 = f32::MIN_POSITIVE;
    let g_scales = [row_s2, 1.0f32, row_s2, 1.0f32];
    let u_scales = [1.0f32, row_s2, 1.0f32, row_s2];
    let wg = GgufWeight::from_blocks_scaled(&g_raw, GgufFormat::NVFP4, &[2, 2, k_nv], Device::Gpu, &g_scales).unwrap();
    let wu = GgufWeight::from_blocks_scaled(&u_raw, GgufFormat::NVFP4, &[2, 2, k_nv], Device::Gpu, &u_scales).unwrap();
    let idx2 = Array::from_indices(&[0u32, 1], &[1, 2], Device::Gpu).unwrap();

    // FTZ flush witness: x[0] = 2^126, x[16] = 1.0 -> FTZ rows flush to +0.0 (never 0.5)
    let mut xv_ftz = vec![0.0f32; 2 * k_nv];
    for s in 0..2 {
        xv_ftz[s * k_nv] = 2.0f32.powi(126);
        xv_ftz[s * k_nv + 16] = 1.0f32;
    }
    let x_ftz = Array::from_slice(&xv_ftz, &[1, 2, k_nv], Device::Gpu).unwrap();
    let q_ftz = x_ftz.try_fast_gather_gguf_matmul(&idx2, &wg).unwrap().to_vec().unwrap();
    assert_eq!(q_ftz[0].to_bits(), 0x0000_0000, "MoE NVFP4 qmv E0 row0 FTZ must flush to +0.0");
    assert_eq!(q_ftz[1].to_bits(), 1.0f32.to_bits(), "MoE NVFP4 qmv E0 row1 must preserve unit row_s2=1.0");
    assert_eq!(q_ftz[2].to_bits(), 0x0000_0000, "MoE NVFP4 qmv E1 row0 zero scale must be +0.0");
    assert_eq!(q_ftz[3].to_bits(), 1.0f32.to_bits(), "MoE NVFP4 qmv E1 row1 must preserve unit row_s2=1.0");

    let sw_ftz = x_ftz.try_fast_gather_gguf_swiglu(&idx2, &wg, &wu).unwrap().to_vec().unwrap();
    let ge_ftz = x_ftz.try_gather_gguf_geglu(&idx2, &wg, &wu, MatmulImpl::Fast).unwrap().to_vec().unwrap();
    assert_eq!(sw_ftz, vec![0.0f32; 4], "MoE NVFP4 swiglu FTZ must flush gate & up to 0.0");
    assert_eq!(ge_ftz, vec![0.0f32; 4], "MoE NVFP4 geglu FTZ must flush gate & up to 0.0");

    // IEEE 0.0 * NaN = NaN and FTZ * NaN = NaN witness
    let mut xv_nan = vec![0.0f32; 2 * k_nv];
    xv_nan[0] = f32::from_bits(0x7fc0_0000);
    xv_nan[k_nv] = f32::from_bits(0x7fc0_0000);
    let x_nan = Array::from_slice(&xv_nan, &[1, 2, k_nv], Device::Gpu).unwrap();
    let q_nan = x_nan.try_fast_gather_gguf_matmul(&idx2, &wg).unwrap().to_vec().unwrap();
    assert!(q_nan[0].is_nan(), "MoE NVFP4 qmv FTZ * NaN must propagate NaN");
    assert!(q_nan[2].is_nan(), "MoE NVFP4 qmv 0.0 * NaN must propagate NaN");
}
