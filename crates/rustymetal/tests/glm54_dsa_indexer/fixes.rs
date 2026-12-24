//! Fix Packet Round 1 regressions for `glm54-dsa-indexer-and-mtp-share`:
//! - Must-fix #1: long-row (`4096`/`4097`) DSA top-k selection (`try_top_k_long`) with exact ties,
//!   causal padding, independent selected-index oracle, incremental `4095 -> 4096 -> 4097`
//!   capacity doubling, and unchanged GLM-5.3 (`kpool = 4`) route.
//! - Must-fix #4: deterministic refusal of `Scaling::Dynamic` on `kpool == 1` (below and across
//!   `max_position_embeddings`), intact `kpool > 1` support, and stationary `Scaling::Yarn`
//!   threshold-crossing `0-ULP` parity.
//! - Should-fix #5: `apply_indexer_rope_4d` exact `rope_dim / 2` table-width validation.
//! - Should-fix #6: `Glm5IdxNorm::Rms` widening of non-`F32` (`F16`/`BF16`) weights.

use crate::rand_f32;
use reference::linalg::dot_chain;
use reference::moe::top_k_row;
use reference::ops::{add, mul};
use reference::rng::Rng;
use rustymetal::glm5::model::Glm5DsaIndexer;
use rustymetal::glm5::{Glm5IdxNorm, apply_indexer_rope_4d, dsa_select_topk_kpool};
use rustymetal::nn::{Linear, RmsNorm};
use rustymetal::rope::Scaling;
use rustymetal::{Array, Device, Dtype, Error, MatmulImpl, Result};

/// Independent host selected-index oracle for `dsa_select_topk_kpool(..., kpool = 1)`:
/// computes `s[i, j] = sum_h(max(0, dot_chain(q[h, i], k[j])) * hw[h, i])` in exact `reference`
/// `F32`, applies causal `-inf` mask (`j >= offset + i + 1`), selects top-`k_sel` via
/// `reference::moe::top_k_row` (ties to lower index, ascending index output), and maps any
/// selected index `>= nv` to sentinel `t_kv`.
#[allow(clippy::too_many_arguments)]
fn independent_dsa_topk_oracle(
    q: &[f32],
    k: &[f32],
    hw: &[f32],
    h_idx: usize,
    tq: usize,
    t_kv: usize,
    d: usize,
    top_k: usize,
    offset: usize,
    causal: bool,
) -> Vec<u32> {
    let b_sel = top_k.min(t_kv);
    let mut out = Vec::with_capacity(tq * b_sel);
    for i in 0..tq {
        let nv = if causal { (offset + i + 1).min(t_kv) } else { t_kv };
        let mut row_scores = Vec::with_capacity(t_kv);
        for j in 0..t_kv {
            if causal && j >= nv {
                row_scores.push(f32::NEG_INFINITY);
                continue;
            }
            let mut sum = 0.0f32;
            for h in 0..h_idx {
                let q_base = (h * tq + i) * d;
                let k_base = j * d;
                let dot = dot_chain(d, |dd| q[q_base + dd], |dd| k[k_base + dd]);
                let relu = if dot > 0.0 { dot } else { 0.0 };
                let term = mul(relu, hw[h * tq + i]);
                sum = add(sum, term);
            }
            row_scores.push(sum);
        }
        let mut chosen = top_k_row(&row_scores, b_sel);
        if causal {
            for idx in &mut chosen {
                if (*idx as usize) >= nv {
                    *idx = t_kv as u32;
                }
            }
        }
        out.extend(chosen);
    }
    out
}

#[test]
fn glm54_long_row_topk_4096_4097_ties_causal_and_oracle() -> Result<()> {
    let (h_idx, d, top_k) = (2usize, 8usize, 2048usize);

    // Construct deterministic key bank of length 4097 with:
    // - exact score ties spanning the 2048th selection cutoff (keys sharing identical vectors at
    //   distinct indices `{0, 5, 100, 1024, 2047, 2048, 3000, 4095, 4096}` and a 64-key tie plateau)
    // - negative dot products clamped to +0.0 (ReLU zero ties across lower/higher indices)
    // - strictly larger future keys (`j >= 20`) to verify causal padding ignores future maxima.
    let mut rng = Rng::new(5497);
    let mut k_4097 = vec![0.0f32; 4097 * d];
    for j in 0..4097 {
        let base = j * d;
        if matches!(j, 3 | 100 | 1024 | 2047 | 2048 | 3000 | 4095 | 4096) {
            // Exact top-tier tie group (all produce identical dot product).
            k_4097[base..base + d].copy_from_slice(&[2.5, 1.5, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0]);
        } else if (1900..2200).contains(&j) {
            // Exact boundary tie plateau straddling the 2048th slot: lower indices MUST win.
            k_4097[base..base + d].copy_from_slice(&[1.0, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]);
        } else if j % 7 == 0 {
            // Negative entries -> ReLU clamps to 0.0 (tie on zero).
            k_4097[base..base + d].copy_from_slice(&[-1.0, -0.5, -0.25, -0.125, 0.0, 0.0, 0.0, 0.0]);
        } else {
            // Smoothly varied keys; future keys j >= 20 get larger magnitudes to trap missing causal mask.
            let boost = if j >= 20 { 1.5 } else { 0.4 };
            for dd in 0..d {
                k_4097[base + dd] = boost + rng.uniform(-0.35, 0.35);
            }
        }
    }

    // Exercise both t_kv = 4096 (try_top_k path) and t_kv = 4097 (try_top_k_long bitonic path):
    // 1. Causal padding case (offset = 5, tq = 4 -> nv in {6,7,8,9} << 2048)
    // 2. Boundary decode case (offset = t_kv - 1, tq = 1)
    // 3. Multi-row crossing boundary at t_kv = 4097 (offset = 4094, tq = 3 -> nv in {4095, 4096, 4097})
    let cases: &[(usize, usize, usize)] = &[
        (4096, 5, 4),
        (4096, 4095, 1),
        (4097, 5, 4),
        (4097, 4096, 1),
        (4097, 4094, 3),
    ];

    for &(t_kv, offset, tq) in cases {
        let q_v = rand_f32(&mut rng, h_idx * tq * d, 0.5, 0.6);
        let hw_v = rand_f32(&mut rng, h_idx * tq, 0.4, 0.7);
        let k_slice = &k_4097[..t_kv * d];

        let oracle = independent_dsa_topk_oracle(
            &q_v, k_slice, &hw_v, h_idx, tq, t_kv, d, top_k, offset, true,
        );

        let mut dev_out = Vec::new();
        for dev in [Device::Cpu, Device::Gpu] {
            let q_a = Array::from_slice(&q_v, &[1, h_idx, tq, d], dev)?;
            let k_a = Array::from_slice(k_slice, &[1, 1, t_kv, d], dev)?;
            let hw_a = Array::from_slice(&hw_v, &[1, h_idx, tq, 1], dev)?;
            let got = dsa_select_topk_kpool(&q_a, Some(&k_a), &hw_a, t_kv, 1, top_k, false, offset, true)?;
            assert_eq!(got.shape(), &[1, tq, top_k]);
            let bits = got.to_bits()?;
            assert_eq!(
                bits, oracle,
                "{dev:?}: dsa_select_topk_kpool(t_kv={t_kv}, offset={offset}, tq={tq}) must match independent oracle 0-ULP"
            );
            // Verify strict ascending order of valid indices and sentinel padding for causal slots.
            for row in 0..tq {
                let nv = (offset + row + 1).min(t_kv);
                let row_idx = &bits[row * top_k..(row + 1) * top_k];
                let valid_cnt = nv.min(top_k);
                for u in 1..valid_cnt {
                    assert!(row_idx[u - 1] < row_idx[u], "selected indices must be strictly ascending");
                }
                for &v in &row_idx[..valid_cnt] {
                    assert!((v as usize) < nv, "visible index {v} must be < nv={nv}");
                }
                for &pad in &row_idx[valid_cnt..] {
                    assert_eq!(pad, t_kv as u32, "causal padding slot must hold sentinel t_kv={t_kv}");
                }
            }
            dev_out.push(bits);
        }
        assert_eq!(dev_out[0], dev_out[1], "CPU vs GPU 0-ULP at t_kv={t_kv}, offset={offset}, tq={tq}");
    }

    // End-to-end `Glm5DsaIndexer::select_with_resid` stepping across the 4096 -> 4097 ceiling
    // (growing `cap` from 4096 -> 8192) on both CPU and GPU.
    let (dim, q_rank, idx_d, idx_rd) = (16usize, 8usize, 8usize, 4usize);
    let q_w = rand_f32(&mut rng, h_idx * idx_d * q_rank, 0.2, 0.0);
    let k_w = rand_f32(&mut rng, idx_d * dim, 0.2, 0.0);
    let hw_w = rand_f32(&mut rng, h_idx * dim, 0.2, 0.1);
    let ln_w = rand_f32(&mut rng, idx_d, 0.1, 1.0);
    let ln_b = rand_f32(&mut rng, idx_d, 0.1, 0.0);
    let prev_4095_v = rand_f32(&mut rng, 4096 * idx_d, 0.4, 0.1);
    let h_tok_a = rand_f32(&mut rng, dim, 0.3, 0.0);
    let q_tok_a = rand_f32(&mut rng, q_rank, 0.3, 0.0);
    let h_tok_b = rand_f32(&mut rng, dim, 0.3, 0.0);
    let q_tok_b = rand_f32(&mut rng, q_rank, 0.3, 0.0);

    let mut step_4097_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let idx = Glm5DsaIndexer {
            q_proj: Linear::Dense { w: Array::from_slice(&q_w, &[h_idx * idx_d, q_rank], dev)?, bias: None },
            k_proj: Linear::Dense { w: Array::from_slice(&k_w, &[idx_d, dim], dev)?, bias: None },
            k_norm: Some(Glm5IdxNorm::Layer {
                weight: Array::from_slice(&ln_w, &[idx_d], dev)?,
                bias: Array::from_slice(&ln_b, &[idx_d], dev)?,
                eps: 1e-6,
            }),
            head_weights: Linear::Dense { w: Array::from_slice(&hw_w, &[h_idx, dim], dev)?, bias: None },
            num_heads: h_idx,
            head_dim: idx_d,
            topk: top_k,
            kpool: 1,
            always_select_tail: false,
            q_from_q_lora: true,
            weights_scale: 1.0 / 64.0,
            score_scale: 1.0,
            hadamard: false,
            rope_dim: idx_rd,
            rope_traditional: true,
            rope_at_tail: false,
        };
        let prev_4095 = Array::from_slice(&prev_4095_v, &[1, 4096, idx_d], dev)?;
        let ha = Array::from_slice(&h_tok_a, &[1, 1, dim], dev)?;
        let qa = Array::from_slice(&q_tok_a, &[1, 1, q_rank], dev)?;
        let (ti_4096, k_4096, p_4096) =
            idx.select_with_resid(&ha, Some(&qa), Some(&prev_4095), 4095, 10000.0, &Scaling::None, 4096, MatmulImpl::Exact)?;
        assert_eq!(ti_4096.shape(), &[1, 1, top_k]);
        assert_eq!(k_4096.shape(), &[1, 4096, idx_d]);
        assert!(p_4096.is_none());

        let hb = Array::from_slice(&h_tok_b, &[1, 1, dim], dev)?;
        let qb = Array::from_slice(&q_tok_b, &[1, 1, q_rank], dev)?;
        let (ti_4097, k_4097_store, p_4097) =
            idx.select_with_resid(&hb, Some(&qb), Some(&k_4096), 4096, 10000.0, &Scaling::None, 4097, MatmulImpl::Exact)?;
        assert_eq!(ti_4097.shape(), &[1, 1, top_k]);
        assert_eq!(k_4097_store.shape(), &[1, 8192, idx_d], "4096 -> 4097 must grow cap to 8192");
        assert!(p_4097.is_none());
        step_4097_bits.push((ti_4096.to_bits()?, ti_4097.to_bits()?));
    }
    assert_eq!(step_4097_bits[0].0, step_4097_bits[1].0, "indexer step 4096 GPU == CPU 0-ULP");
    assert_eq!(step_4097_bits[0].1, step_4097_bits[1].1, "indexer step 4097 GPU == CPU 0-ULP");

    Ok(())
}

#[test]
fn glm54_long_row_topk_b2_q65_tile_boundary_oracle() -> Result<()> {
    // Should-fix #3: exercise BOTH `glm5/kpool.rs` 64-row query tiling (`tq = 65 > 64`) AND
    // `eval/qsa_select.rs` 64-row flattened batch tiling (`B * 64 = 128 > 64`) across `t_kv = 4097`.
    // With `offset = 4032`, row 63 (last row of tile 0) has `nv = 4096` (cannot see key 4096) and
    // row 64 (first row of tile 1) has `nv = 4097` (sees key 4096, which carries the peak score).
    let (b, h_idx, tq, d, t_kv, top_k, offset) = (2usize, 2, 65, 8, 4097, 2048, 4032);
    let mut rng = Rng::new(5465);
    let q_v = rand_f32(&mut rng, b * h_idx * tq * d, 0.4, 0.5);
    let hw_v = rand_f32(&mut rng, b * h_idx * tq, 0.3, 0.6);
    let mut k_v = rand_f32(&mut rng, b * t_kv * d, 0.35, 0.25);

    // Distinct tie plateau + peak-scoring final key 4096 per batch element so any dropped/duplicated
    // row 64, wrong tile offset, or cross-batch flattening bug fails immediately.
    for bi in 0..b {
        let b_off = bi * t_kv * d;
        for j in 2040..2060 {
            let base = b_off + j * d;
            let v = if bi == 0 { 0.85 } else { 0.95 };
            k_v[base..base + d].copy_from_slice(&[v, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        let peak = b_off + 4096 * d;
        k_v[peak..peak + d].copy_from_slice(&[4.0 + bi as f32, 2.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]);
    }

    let mut dev_all = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let q_a = Array::from_slice(&q_v, &[b, h_idx, tq, d], dev)?;
        let k_a = Array::from_slice(&k_v, &[b, 1, t_kv, d], dev)?;
        let hw_a = Array::from_slice(&hw_v, &[b, h_idx, tq, 1], dev)?;
        let got = dsa_select_topk_kpool(&q_a, Some(&k_a), &hw_a, t_kv, 1, top_k, false, offset, true)?;
        assert_eq!(got.shape(), &[b, tq, top_k]);
        let bits = got.to_bits()?;

        // Check representative rows at tile 0 start (0), tile 0 end (63), and tile 1 start (64)
        // for BOTH batch elements against the independent host oracle.
        for bi in 0..b {
            let k_b = &k_v[bi * t_kv * d..(bi + 1) * t_kv * d];
            for row in [0usize, 63, 64] {
                let mut q_row = Vec::with_capacity(h_idx * d);
                let mut hw_row = Vec::with_capacity(h_idx);
                for h in 0..h_idx {
                    let q_base = ((bi * h_idx + h) * tq + row) * d;
                    q_row.extend_from_slice(&q_v[q_base..q_base + d]);
                    hw_row.push(hw_v[(bi * h_idx + h) * tq + row]);
                }
                let oracle = independent_dsa_topk_oracle(
                    &q_row, k_b, &hw_row, h_idx, 1, t_kv, d, top_k, offset + row, true,
                );
                let got_row = &bits[(bi * tq + row) * top_k..(bi * tq + row + 1) * top_k];
                assert_eq!(
                    got_row,
                    oracle.as_slice(),
                    "{dev:?}: B={bi}, row={row} must match independent oracle 0-ULP across 64-row tile boundary"
                );
                if row == 63 {
                    assert!(!got_row.contains(&4096), "row 63 (nv=4096) must not see future key 4096");
                } else if row == 64 {
                    assert_eq!(*got_row.last().unwrap(), 4096, "row 64 (nv=4097) must select peak key 4096");
                }
            }
        }
        dev_all.push(bits);
    }
    assert_eq!(dev_all[0], dev_all[1], "B=2, Tq=65, Tkv=4097 full tensor GPU == CPU 0-ULP");
    Ok(())
}

#[test]
fn glm54_kpool1_dynamic_rope_refusal_and_stationary_yarn_parity() -> Result<()> {
    let mut rng = Rng::new(5498);
    let (dim, q_rank, h_idx, idx_d, idx_rd) = (16usize, 8usize, 2usize, 8usize, 4usize);
    let q_w = rand_f32(&mut rng, h_idx * idx_d * q_rank, 0.2, 0.0);
    let k_w = rand_f32(&mut rng, idx_d * dim, 0.2, 0.0);
    let hw_w = rand_f32(&mut rng, h_idx * dim, 0.2, 0.1);
    let ln_w = rand_f32(&mut rng, idx_d, 0.1, 1.0);
    let ln_b = rand_f32(&mut rng, idx_d, 0.1, 0.0);
    let h_v = rand_f32(&mut rng, 8 * dim, 0.3, 0.0);
    let q_v = rand_f32(&mut rng, 8 * q_rank, 0.3, 0.0);

    let dyn_scaling = Scaling::Dynamic { factor: 2.0, max_position_embeddings: 4.0 };
    let yarn_scaling = Scaling::Yarn {
        factor: 2.0,
        original_max_position_embeddings: 4.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        truncate: true,
        attention_factor: 1.0,
    };

    let mut yarn_dev_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let mk = |kpool: usize| -> Result<Glm5DsaIndexer> {
            Ok(Glm5DsaIndexer {
                q_proj: Linear::Dense { w: Array::from_slice(&q_w, &[h_idx * idx_d, q_rank], dev)?, bias: None },
                k_proj: Linear::Dense { w: Array::from_slice(&k_w, &[idx_d, dim], dev)?, bias: None },
                k_norm: Some(Glm5IdxNorm::Layer {
                    weight: Array::from_slice(&ln_w, &[idx_d], dev)?,
                    bias: Array::from_slice(&ln_b, &[idx_d], dev)?,
                    eps: 1e-6,
                }),
                head_weights: Linear::Dense { w: Array::from_slice(&hw_w, &[h_idx, dim], dev)?, bias: None },
                num_heads: h_idx,
                head_dim: idx_d,
                topk: 4,
                kpool,
                always_select_tail: false,
                q_from_q_lora: true,
                weights_scale: 1.0 / 64.0,
                score_scale: 1.0,
                hadamard: false,
                rope_dim: idx_rd,
                rope_traditional: true,
                rope_at_tail: false,
            })
        };
        let idx_k1 = mk(1)?;
        let idx_k4 = mk(4)?;
        let h_all = Array::from_slice(&h_v, &[1, 8, dim], dev)?;
        let q_all = Array::from_slice(&q_v, &[1, 8, q_rank], dev)?;

        // 1. `kpool == 1` refuses `Scaling::Dynamic` deterministically both below (end=3) and
        //    crossing (end=6) `max_position_embeddings = 4`.
        for len in [3usize, 6] {
            let h_sub = h_all.try_slice(1, 0, len)?;
            let q_sub = q_all.try_slice(1, 0, len)?;
            let err = idx_k1
                .select_with_resid(&h_sub, Some(&q_sub), None, 0, 10000.0, &dyn_scaling, len as u64, MatmulImpl::Exact)
                .unwrap_err();
            assert!(
                matches!(err, Error::Unsupported(_)),
                "{dev:?}: kpool=1 Dynamic scaling (len={len}) must return Unsupported, got {err:?}"
            );
            assert!(
                err.to_string().contains("Scaling::Dynamic"),
                "refusal should name Scaling::Dynamic, got: {err}"
            );
        }

        // 2. `kpool > 1` (GLM-5.3 raw-key path) continues to accept `Scaling::Dynamic`.
        let (_ti4, _k4, p4) =
            idx_k4.select_with_resid(&h_all, Some(&q_all), None, 0, 10000.0, &dyn_scaling, 8, MatmulImpl::Exact)?;
        assert!(p4.is_some());

        // 3. Stationary `Scaling::Yarn` crossing `original_max_position_embeddings = 4` matches
        //    0-ULP between one-call `0..8` and incremental `0..4` + `4..8`.
        let (ti_one, k_one, _) =
            idx_k1.select_with_resid(&h_all, Some(&q_all), None, 0, 10000.0, &yarn_scaling, 8, MatmulImpl::Exact)?;
        let (_ti_p0, k_p0, _) = idx_k1.select_with_resid(
            &h_all.try_slice(1, 0, 4)?,
            Some(&q_all.try_slice(1, 0, 4)?),
            None,
            0,
            10000.0,
            &yarn_scaling,
            4,
            MatmulImpl::Exact,
        )?;
        let (ti_p1, k_p1, _) = idx_k1.select_with_resid(
            &h_all.try_slice(1, 4, 8)?,
            Some(&q_all.try_slice(1, 4, 8)?),
            Some(&k_p0),
            4,
            10000.0,
            &yarn_scaling,
            8,
            MatmulImpl::Exact,
        )?;
        assert_eq!(
            k_p1.try_slice(1, 0, 8)?.to_bits()?,
            k_one.try_slice(1, 0, 8)?.to_bits()?,
            "{dev:?}: stationary YaRN incremental keys must match one-call 0-ULP"
        );
        assert_eq!(
            ti_p1.to_bits()?,
            ti_one.try_slice(1, 4, 8)?.to_bits()?,
            "{dev:?}: stationary YaRN incremental top-k must match one-call 0-ULP"
        );
        yarn_dev_bits.push((k_one.try_slice(1, 0, 8)?.to_bits()?, ti_one.to_bits()?));
    }
    assert_eq!(yarn_dev_bits[0], yarn_dev_bits[1], "stationary YaRN kpool=1 GPU == CPU 0-ULP");
    Ok(())
}

#[test]
fn glm54_partial_rope_table_width_validation_and_rms_weight_widening() -> Result<()> {
    let mut rng = Rng::new(5499);
    let x_v = rand_f32(&mut rng, 2 * 3 * 16, 0.5, 0.0);
    let w_v = rand_f32(&mut rng, 16, 0.2, 1.0);

    for dev in [Device::Cpu, Device::Gpu] {
        // Should-fix #5: `apply_indexer_rope_4d` must reject cos/sin tables whose width != rope_dim/2.
        let x4 = Array::from_slice(&x_v, &[1, 2, 3, 16], dev)?;
        let (cos_ok, sin_ok) =
            rustymetal::rope::scaled_tables(0, 3, 8, 10000.0, &Scaling::None, 3, dev)?; // [3, 4]
        let (cos_narrow, sin_narrow) =
            rustymetal::rope::scaled_tables(0, 3, 4, 10000.0, &Scaling::None, 3, dev)?; // [3, 2]
        let (cos_wide, sin_wide) =
            rustymetal::rope::scaled_tables(0, 3, 12, 10000.0, &Scaling::None, 3, dev)?; // [3, 6]
        let tab_1d = Array::from_slice(&[1.0f32; 4], &[4], dev)?;

        for (label, c, s) in [
            ("narrower", &cos_narrow, &sin_narrow),
            ("wider", &cos_wide, &sin_wide),
            ("mismatched", &cos_ok, &sin_narrow),
            ("1d", &tab_1d, &tab_1d),
        ] {
            let err = apply_indexer_rope_4d(&x4, c, s, 8, true, false).unwrap_err();
            assert!(
                matches!(err, Error::InvalidArgument(_)),
                "{dev:?}: apply_indexer_rope_4d({label}) must return InvalidArgument, got {err:?}"
            );
        }
        // Full-width rope_dim == D also enforces exact D/2 table width (rejects narrower tables!).
        let err_full_narrow = apply_indexer_rope_4d(&x4, &cos_ok, &sin_ok, 16, true, false).unwrap_err();
        assert!(
            matches!(err_full_narrow, Error::InvalidArgument(_)),
            "{dev:?}: full-width rope_dim=16 with width-4 tables must return InvalidArgument"
        );

        // Should-fix #6: `Glm5IdxNorm::Rms` widens F16/BF16 weights to F32 and matches F32 weights 0-ULP.
        let x3 = Array::from_slice(&x_v, &[1, 6, 16], dev)?;
        let w_f32 = Array::from_slice(&w_v, &[16], dev)?;
        for dt in [Dtype::F16, Dtype::BF16] {
            let w_low = w_f32.try_astype(dt)?;
            let w_widened = w_low.try_astype(Dtype::F32)?;
            let norm_low = Glm5IdxNorm::Rms(RmsNorm::new(w_low, 1e-6));
            let norm_f32 = Glm5IdxNorm::Rms(RmsNorm::new(w_widened, 1e-6));
            let got = norm_low.forward_f32(&x3)?.to_bits()?;
            let want = norm_f32.forward_f32(&x3)?.to_bits()?;
            assert_eq!(got, want, "{dev:?}: Glm5IdxNorm::Rms({dt:?}) must widen to F32 0-ULP");
        }
    }
    Ok(())
}
