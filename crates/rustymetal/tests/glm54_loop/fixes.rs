//! Round-1 Fix Packet regressions and full-width operator fixture for `glm54-loop-arch-and-loader`:
//! 1. Signed-zero invariance (`0x80000000` -> `0x00000000`) across Bank-1 `K1` prefix schedules.
//! 2. Causal Top-K `NaN` score immunity against future exclusions (`1`-tok vs `2`/`3`/`4097`-tok).
//! 3. Strict `glm_loop` loader refusals: missing `indexer_k_norm.bias`/weight, `index_kpool != 1`,
//!    unsupported `rope_parameters.rope_type`, explicit `hc_mult == 0`, and spurious float scale.
//! 4. Full-width GLM-5.4 Two-Bank operator fixture (`H=64, Dk=576, Dv=512, K1=2048, W=128`).
//! 5. Per-boundary BF16 host oracle for both loop gates (`c = 0, 1`) and exact post-RoPE tie
//!    through the production split-scale Hadamard `Glm5DsaIndexer::select_topk`.

use crate::loader::{tmp_dir, write_minimal_glm_loop_gguf, write_raw_safetensors};
use crate::{det_arr, rand_f32};
use reference::fp::{bf16_to_f32, f32_to_bf16};
use reference::rng::Rng;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::glm5::model::{Glm5DsaIndexer, Glm5IdxNorm};
use rustymetal::glm5::{
    GATE_RMS_NORM_EPS, Glm5LoopGate, apply_loop_region_gate, dsa_select_topk_kpool,
};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::mla::two_bank::{dsa_two_bank_sparse_mla, up_project_f32_to_dt};
use rustymetal::nn::Linear;
use rustymetal::rope::Scaling;
use rustymetal::{Array, Device, Dtype, Error, MatmulImpl, Result};
use std::collections::BTreeMap;

/// Pure-Rust `reference`-crate host oracle simulating EVERY upstream BF16 round boundary of
/// `apply_loop_region_gate(..., true)` (`GATE_RMS_NORM_EPS = 2^-23`):
/// 1. weightless `rms_norm_row(x_prev, eps = 2^-23)` -> BF16
/// 2. `dot_chain(norm_bf16, w_bf16) + b_bf16` -> BF16
/// 3. `sigmoid_f32(logit_bf16)` -> BF16
/// 4. `sub(h_bf16, x_prev_bf16)` -> BF16
/// 5. `mul(beta_bf16, diff_bf16)` -> BF16
/// 6. `add(x_prev_bf16, scaled_bf16)` -> BF16
fn host_loop_gate_bf16_oracle(
    x_bf16: &[u16],
    h_bf16: &[u16],
    w_bf16: &[u16],
    b_bf16: u16,
    rows: usize,
    d: usize,
) -> Vec<u32> {
    let ones = vec![1.0f32; d];
    let w_f32: Vec<f32> = w_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
    let b_f32 = bf16_to_f32(b_bf16);
    let mut out = Vec::with_capacity(rows * d);
    for r in 0..rows {
        let xr: Vec<f32> = x_bf16[r * d..(r + 1) * d].iter().map(|&u| bf16_to_f32(u)).collect();
        let hr: Vec<f32> = h_bf16[r * d..(r + 1) * d].iter().map(|&u| bf16_to_f32(u)).collect();
        let norm_f32 = reference::norm::rms_norm_row(&xr, &ones, GATE_RMS_NORM_EPS);
        let norm_b: Vec<f32> = norm_f32.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let dot = reference::linalg::dot_chain(d, |j| norm_b[j], |j| w_f32[j]);
        let logit_b = bf16_to_f32(f32_to_bf16(reference::ops::add(dot, b_f32)));
        let beta_b = bf16_to_f32(f32_to_bf16(reference::qwen4::sigmoid_f32(logit_b)));
        for j in 0..d {
            let diff_b = bf16_to_f32(f32_to_bf16(reference::ops::sub(hr[j], xr[j])));
            let scaled_b = bf16_to_f32(f32_to_bf16(reference::ops::mul(beta_b, diff_b)));
            let y_u16 = f32_to_bf16(reference::ops::add(xr[j], scaled_b));
            out.push(y_u16 as u32);
        }
    }
    out
}

#[test]
fn glm54_loop_signed_zero_invariant_across_k1_schedules() -> Result<()> {
    // Directed 1-token vs 2-token witness (`Q = +0, V2[0] = +0, V1[0] = -f32::MIN_POSITIVE`,
    // `top_k >= 2`): without `+ 0.0f32` canonicalization on `probs @ V_cat`, 1-token (`K1 = 1`)
    // emits `-0.0` (`0x80000000`) while 2-token (`K1 = 2`, trailing masked sentinel) flips to
    // `+0.0` (`0x00000000`). Both schedules MUST emit exact `+0.0` (`0x00000000`) `0-ULP`.
    let (h, dk, dv, swa_w) = (2usize, 4, 4, 4);
    let q1 = vec![0.0f32; h * dk];
    let q2 = vec![0.0f32; h * 2 * dk];
    let kv1_1 = vec![-f32::MIN_POSITIVE; dk];
    let mut kv1_2 = vec![-f32::MIN_POSITIVE; dk];
    kv1_2.extend(std::iter::repeat_n(0.25f32, dk));
    let kv2_1 = vec![0.0f32; dk];
    let mut kv2_2 = vec![0.0f32; dk];
    kv2_2.extend(std::iter::repeat_n(-0.5f32, dk));

    let mut dev_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let o1 = dsa_two_bank_sparse_mla(
            &Array::from_slice(&q1, &[1, h, 1, dk], dev)?,
            &Array::from_slice(&kv1_1, &[1, 1, 1, dk], dev)?,
            &Array::from_indices(&[0u32], &[1, 1, 1], dev)?,
            &Array::from_slice(&kv2_1, &[1, 1, 1, dk], dev)?,
            0,
            swa_w,
            dv,
            0.5,
            0,
        )?;
        let o2 = dsa_two_bank_sparse_mla(
            &Array::from_slice(&q2, &[1, h, 2, dk], dev)?,
            &Array::from_slice(&kv1_2, &[1, 1, 2, dk], dev)?,
            &Array::from_indices(&[0u32, 2, 0, 1], &[1, 2, 2], dev)?,
            &Array::from_slice(&kv2_2, &[1, 1, 2, dk], dev)?,
            0,
            swa_w,
            dv,
            0.5,
            0,
        )?;
        let b1 = o1.to_bits()?;
        let b2_row0 = o2.try_slice(2, 0, 1)?.to_bits()?;
        assert!(
            b1.iter().all(|&bits| bits == 0x0000_0000),
            "{dev:?}: expected canonical +0.0 (0x00000000), got {b1:08x?}"
        );
        assert_eq!(b1, b2_row0, "{dev:?}: 1-token vs 2-token signed-zero latent output must match 0-ULP");

        // Verify `+ 0.0f32` preserves exact finite nonzero positive/negative bits cleanly.
        let kv1_sp = Array::from_slice(&[-2.0f32, 3.0, -0.125, 0.25], &[1, 1, 1, 4], dev)?;
        let kv2_sp = Array::from_slice(&[-2.0f32, 3.0, -0.125, 0.25], &[1, 1, 1, 4], dev)?;
        let o_sp = dsa_two_bank_sparse_mla(
            &Array::from_slice(&[0.0f32; 4], &[1, 1, 1, 4], dev)?,
            &kv1_sp,
            &Array::from_indices(&[0u32], &[1, 1, 1], dev)?,
            &kv2_sp,
            0,
            2,
            4,
            0.5,
            0,
        )?;
        let sp = o_sp.to_bits()?;
        assert_eq!(sp[0], (-2.0f32).to_bits());
        assert_eq!(sp[1], 3.0f32.to_bits());
        assert_eq!(sp[2], (-0.125f32).to_bits());
        assert_eq!(sp[3], 0.25f32.to_bits());
        dev_bits.push(b1);
    }
    assert_eq!(dev_bits[0], dev_bits[1], "signed-zero canonicalization GPU == CPU 0-ULP");
    Ok(())
}

#[test]
fn glm54_loop_causal_topk_nan_not_outranked_by_future() -> Result<()> {
    // Exact witness: `W = 128, Q = 0, V2[0] = 0, V1[0] = 2`, visible key `0` gets score `NaN`
    // (`ReLU(0) * (+Inf) = NaN`). Causally-excluded future positions MUST NEVER outrank visible
    // key `0` for `top_k = 1`, `top_k = 2`, or long-row `t_kv = 4097`.
    let (h, dk, dv, swa_w) = (1usize, 4, 4, 128);
    let mut dev_out = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let q1 = Array::from_slice(&[0.0f32; 4], &[1, h, 1, dk], dev)?;
        let kv1_1 = Array::from_slice(&[2.0f32; 4], &[1, 1, 1, dk], dev)?;
        let kv2_1 = Array::from_slice(&[0.0f32; 4], &[1, 1, 1, dk], dev)?;
        let iq1 = Array::from_slice(&[0.0f32; 4], &[1, 1, 1, 4], dev)?;
        let ik1 = Array::from_slice(&[0.0f32; 4], &[1, 1, 1, 4], dev)?;
        let hw1 = Array::from_slice(&[f32::INFINITY], &[1, 1, 1, 1], dev)?;

        let ti1 = dsa_select_topk_kpool(&iq1, Some(&ik1), &hw1, 1, 1, 1, false, 0, true)?;
        assert_eq!(ti1.to_bits()?, vec![0u32]);
        let base_bits = dsa_two_bank_sparse_mla(&q1, &kv1_1, &ti1, &kv2_1, 0, swa_w, dv, 0.5, 0)?.to_bits()?;
        // Equal scores (0.0) on Bank 2 (`0.0`) and Bank 1 (`2.0`) -> `0.5 * 0 + 0.5 * 2 = 1.0`.
        assert_eq!(base_bits, vec![1.0f32.to_bits(); dv], "{dev:?}: expected exact 1.0f32");

        for &(t_kv, top_k) in &[(2usize, 1usize), (2, 2), (3, 1), (3, 2)] {
            let iq = Array::from_slice(&vec![0.0f32; t_kv * 4], &[1, 1, t_kv, 4], dev)?;
            let ik = Array::from_slice(&vec![0.0f32; t_kv * 4], &[1, 1, t_kv, 4], dev)?;
            let hw = Array::from_slice(&vec![f32::INFINITY; t_kv], &[1, 1, t_kv, 1], dev)?;
            let ti = dsa_select_topk_kpool(&iq, Some(&ik), &hw, t_kv, 1, top_k, false, 0, true)?;
            let ti_row0 = ti.try_slice(1, 0, 1)?.to_bits()?;
            assert_eq!(ti_row0[0], 0u32, "{dev:?}: t_kv={t_kv} top_k={top_k} must retain visible key 0");
            for &s in &ti_row0[1..] {
                assert_eq!(s, t_kv as u32, "{dev:?}: unfilled causal slot must be sentinel t_kv");
            }
            let mut kv1_v = vec![2.0f32; dk];
            kv1_v.extend(vec![9.0f32; (t_kv - 1) * dk]);
            let kv2_v = vec![0.0f32; t_kv * dk];
            let q = Array::from_slice(&vec![0.0f32; t_kv * dk], &[1, h, t_kv, dk], dev)?;
            let o = dsa_two_bank_sparse_mla(
                &q,
                &Array::from_slice(&kv1_v, &[1, 1, t_kv, dk], dev)?,
                &ti,
                &Array::from_slice(&kv2_v, &[1, 1, t_kv, dk], dev)?,
                0,
                swa_w,
                dv,
                0.5,
                0,
            )?;
            assert_eq!(
                o.try_slice(2, 0, 1)?.to_bits()?,
                base_bits,
                "{dev:?}: 1-token vs {t_kv}-token (top_k={top_k}) with visible NaN score must match 0-ULP"
            );
        }

        // Long-row `n_pool = 4097` (> MAX_EXPERTS) causal NaN isolation: query 0 with visible NaN
        // must still select `[0]` (never displaced by 4096 future keys).
        let iq_l = Array::from_slice(&[0.0f32; 4], &[1, 1, 1, 4], dev)?;
        let ik_l = Array::from_slice(&vec![0.0f32; 4097 * 4], &[1, 1, 4097, 4], dev)?;
        let hw_l = Array::from_slice(&[f32::INFINITY], &[1, 1, 1, 1], dev)?;
        let ti_l = dsa_select_topk_kpool(&iq_l, Some(&ik_l), &hw_l, 4097, 1, 2, false, 0, true)?;
        assert_eq!(ti_l.to_bits()?, vec![0u32, 4097u32], "{dev:?}: long-row 4097 causal NaN selection");
        dev_out.push(base_bits);
    }
    assert_eq!(dev_out[0], dev_out[1]);
    Ok(())
}

#[test]
fn glm54_loop_gate_bf16_host_oracle_and_split_scale_post_rope_tie() -> Result<()> {
    // 1. Per-boundary BF16 host oracle for BOTH loop gates (`gate_0` cycle 0 & `gate_1` cycle 1).
    let mut rng = Rng::new(5499);
    let (b, t, d) = (1usize, 4, 16);
    for (cycle, seed_off) in [(0usize, 0.11f32), (1usize, -0.19f32)] {
        let x_bf16: Vec<u16> = rand_f32(&mut rng, b * t * d, 0.7, 0.13).into_iter().map(f32_to_bf16).collect();
        let h_bf16: Vec<u16> = rand_f32(&mut rng, b * t * d, 0.7, -0.17).into_iter().map(f32_to_bf16).collect();
        let w_bf16: Vec<u16> = rand_f32(&mut rng, d, 0.5, seed_off).into_iter().map(f32_to_bf16).collect();
        let b_u16 = f32_to_bf16(if cycle == 0 { 0.23 } else { -0.31 });
        let want = host_loop_gate_bf16_oracle(&x_bf16, &h_bf16, &w_bf16, b_u16, b * t, d);

        let x_f32: Vec<f32> = x_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        let h_f32: Vec<f32> = h_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        let w_f32: Vec<f32> = w_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        let b_f32 = [bf16_to_f32(b_u16)];
        for dev in [Device::Cpu, Device::Gpu] {
            let x = Array::from_slice(&x_f32, &[b, t, d], dev)?.try_astype(Dtype::BF16)?;
            let h = Array::from_slice(&h_f32, &[b, t, d], dev)?.try_astype(Dtype::BF16)?;
            let gate = Glm5LoopGate {
                weight: Array::from_slice(&w_f32, &[1, d], dev)?.try_astype(Dtype::BF16)?,
                bias: Array::from_slice(&b_f32, &[1], dev)?.try_astype(Dtype::BF16)?,
            };
            let got = apply_loop_region_gate(&x, &h, &gate, true)?.to_bits()?;
            assert_eq!(got, want, "{dev:?}: loop gate cycle {cycle} must match per-boundary BF16 oracle 0-ULP");
        }
    }

    // 2. Exact post-RoPE tie through the production split-scale Hadamard `Glm5DsaIndexer::select_topk`
    //    (`hadamard = true`, `score_scale = rsqrt(128)`, `weights_scale = rsqrt(32)`, `kpool = 1`).
    //    Zero the rotated leading `0..64` rows of `k_proj` so positions `1` and `3` with identical
    //    hidden states produce bit-identical post-RoPE + Hadamard keys -> exact split-scale tie!
    let (d_model, idx_h, idx_d, idx_rd, seq_len) = (16usize, 32, 128, 64, 6);
    // Construct orthogonal zero-mean unrotated subspaces in `k_proj`:
    // - column 0 activates `64..96` (paired ±0.5 -> mean 0)
    // - column 1 activates `96..128` (paired ±0.5 -> mean 0)
    // Rows `0..64` stay 0 so `LayerNorm(k)[0..64] == 0` is invariant under RoPE.
    let mut k_proj_v = vec![0.0f32; idx_d * d_model];
    for p in 0..16usize {
        k_proj_v[(64 + 2 * p) * d_model] = 0.5;
        k_proj_v[(64 + 2 * p + 1) * d_model] = -0.5;
        k_proj_v[(96 + 2 * p) * d_model + 1] = 0.5;
        k_proj_v[(96 + 2 * p + 1) * d_model + 1] = -0.5;
    }
    // Every query head reads column 2 of `x` (`x[5, 2] = 1.0`) to produce `2 * dir0 + 1 * dir1`
    // in `64..128`, giving strictly positive `score(0) > score(1) == score(3) > 0 == score(2, 4, 5)`.
    let mut q_proj_v = vec![0.0f32; idx_h * idx_d * d_model];
    let mut hw_proj_v = vec![0.0f32; idx_h * d_model];
    for hh in 0..idx_h {
        let base = hh * idx_d;
        for p in 0..16usize {
            q_proj_v[(base + 64 + 2 * p) * d_model + 2] = 2.0;
            q_proj_v[(base + 64 + 2 * p + 1) * d_model + 2] = -2.0;
            q_proj_v[(base + 96 + 2 * p) * d_model + 2] = 1.0;
            q_proj_v[(base + 96 + 2 * p + 1) * d_model + 2] = -1.0;
        }
        hw_proj_v[hh * d_model + 2] = 1.0;
    }
    let mut x_seq = vec![0.0f32; seq_len * d_model];
    x_seq[0] = 1.0; // pos 0 -> dir0 (unique #1)
    x_seq[d_model + 1] = 1.0; // pos 1 -> dir1 (tied #2)
    x_seq[2 * d_model] = -1.0; // pos 2 -> -dir0 (ReLU -> 0)
    x_seq[3 * d_model + 1] = 1.0; // pos 3 -> dir1 (exact tie with pos 1)
    x_seq[4 * d_model] = -1.0; // pos 4 -> -dir0 (ReLU -> 0)
    x_seq[5 * d_model] = -1.0; // pos 5 key -> -dir0 (ReLU -> 0)
    x_seq[5 * d_model + 2] = 1.0; // pos 5 query -> 2*dir0 + 1*dir1, hw = 1.0

    let mut tie_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let idx = Glm5DsaIndexer {
            q_proj: Linear::Dense {
                w: Array::from_slice(&q_proj_v, &[idx_h * idx_d, d_model], dev)?.try_astype(Dtype::BF16)?,
                bias: None,
            },
            k_proj: Linear::Dense {
                w: Array::from_slice(&k_proj_v, &[idx_d, d_model], dev)?.try_astype(Dtype::BF16)?,
                bias: None,
            },
            k_norm: Some(Glm5IdxNorm::Layer {
                weight: Array::from_slice(&vec![1.0f32; idx_d], &[idx_d], dev)?,
                bias: Array::from_slice(&vec![0.0f32; idx_d], &[idx_d], dev)?,
                eps: 1e-6,
            }),
            head_weights: Linear::Dense {
                w: Array::from_slice(&hw_proj_v, &[idx_h, d_model], dev)?.try_astype(Dtype::BF16)?,
                bias: None,
            },
            num_heads: idx_h,
            head_dim: idx_d,
            topk: 2,
            kpool: 1,
            always_select_tail: false,
            q_from_q_lora: false,
            weights_scale: reference::ops::rsqrt(idx_h as f32),
            score_scale: reference::ops::rsqrt(idx_d as f32),
            hadamard: true,
            rope_dim: idx_rd,
            rope_traditional: true,
            rope_at_tail: false,
        };
        let x = Array::from_slice(&x_seq, &[1, seq_len, d_model], dev)?.try_astype(Dtype::BF16)?;
        let (ti, k_cache, _) = idx.select_with_resid(
            &x,
            None,
            None,
            0,
            8_000_000.0,
            &Scaling::None,
            seq_len as u64,
            MatmulImpl::Exact,
        )?;
        // Verify post-RoPE + Hadamard keys at positions 1 and 3 are numerically identical (exact tie).
        let k1 = k_cache.try_slice(1, 1, 2)?.to_bits()?;
        let k3 = k_cache.try_slice(1, 3, 4)?.to_bits()?;
        assert!(
            k1.iter().zip(&k3).all(|(&a, &b)| f32::from_bits(a) == f32::from_bits(b)),
            "{dev:?}: post-RoPE Hadamard keys at pos 1 and 3 must be exact tie"
        );
        let last_row = ti.try_slice(1, seq_len - 1, seq_len)?.to_bits()?;
        assert_eq!(last_row, vec![0u32, 1u32], "{dev:?}: exact post-RoPE split-scale tie must pick lower index 1 over 3");
        tie_bits.push(ti.to_bits()?);
    }
    assert_eq!(tie_bits[0], tie_bits[1], "production split-scale post-RoPE tie GPU == CPU 0-ULP");
    Ok(())
}

#[test]
fn glm54_full_width_two_bank_operator_fixture() -> Result<()> {
    // Full-width GLM-5.4 Two-Bank operator fixture (`H=64, Dk=576, Dv=512, W=128, K1=2048`)
    // for bounded `<= 32 MiB` chunk scratch (`q_c = 1`) and post-land `RX_STATS=1` profiling.
    let (h, dk, dv, d_v_out, swa_w, k1, tk): (usize, usize, usize, usize, usize, usize, usize) =
        (64, 576, 512, 256, 128, 2048, 2048);
    let scale = 1.0f32 / (dk as f32).sqrt();
    let offset = tk - 4;
    let swa_lo = offset.saturating_sub(swa_w - 1);
    let tk2 = tk - swa_lo;

    let q4_g = det_arr(7001, &[1, h, 4, dk], 0.08, 0.0, Dtype::BF16, Device::Gpu)?;
    let kv1_g = det_arr(7002, &[1, 1, tk, dk], 0.08, 0.01, Dtype::BF16, Device::Gpu)?;
    let kv2_g = det_arr(7003, &[1, 1, tk2, dk], 0.08, -0.01, Dtype::BF16, Device::Gpu)?;
    let w_uv_g = det_arr(7004, &[h, dv, d_v_out], 0.04, 0.0, Dtype::BF16, Device::Gpu)?;
    let mut ti_v = Vec::with_capacity(4 * k1);
    for qi in 0..4usize {
        let q_pos = offset + qi;
        for c in 0..k1 {
            ti_v.push(if c <= q_pos { c as u32 } else { tk as u32 });
        }
    }
    let ti4_g = Array::from_indices(&ti_v, &[1, 4, k1], Device::Gpu)?;

    // Multi-chunk (`T_q = 4`, `q_c = 1` -> 4 chunks) on GPU + realized `F32` `W_UV` up-projection to BF16.
    let o4_g = dsa_two_bank_sparse_mla(&q4_g, &kv1_g, &ti4_g, &kv2_g, swa_lo, swa_w, dv, scale, offset)?;
    let up4_g = up_project_f32_to_dt(&o4_g, &w_uv_g, Dtype::BF16)?;
    assert_eq!(up4_g.shape(), &[1, h, 4, d_v_out]);
    up4_g.eval()?;

    // Compare row 0 of both latent output and realized BF16 `W_UV` up-projection against single-query GPU (`0-ULP`).
    let o1_g = dsa_two_bank_sparse_mla(
        &q4_g.try_slice(2, 0, 1)?,
        &kv1_g,
        &ti4_g.try_slice(1, 0, 1)?,
        &kv2_g.try_slice(2, 0, offset + 1 - swa_lo)?,
        swa_lo,
        swa_w,
        dv,
        scale,
        offset,
    )?;
    let up1_g = up_project_f32_to_dt(&o1_g, &w_uv_g, Dtype::BF16)?;
    assert_eq!(
        o4_g.try_slice(2, 0, 1)?.to_bits()?,
        o1_g.to_bits()?,
        "full-width multi-chunk T_q=4 row 0 must match single-query T_q=1 0-ULP"
    );
    assert_eq!(
        up4_g.try_slice(2, 0, 1)?.to_bits()?,
        up1_g.to_bits()?,
        "full-width multi-chunk T_q=4 BF16 W_UV row 0 must match single-query T_q=1 0-ULP"
    );

    let q1_c = det_arr(7001, &[1, h, 4, dk], 0.08, 0.0, Dtype::BF16, Device::Cpu)?.try_slice(2, 0, 1)?;
    let kv1_c = det_arr(7002, &[1, 1, tk, dk], 0.08, 0.01, Dtype::BF16, Device::Cpu)?;
    let kv2_c = det_arr(7003, &[1, 1, tk2, dk], 0.08, -0.01, Dtype::BF16, Device::Cpu)?
        .try_slice(2, 0, offset + 1 - swa_lo)?;
    let ti1_c = Array::from_indices(&ti_v[..k1], &[1, 1, k1], Device::Cpu)?;
    let o1_c = dsa_two_bank_sparse_mla(&q1_c, &kv1_c, &ti1_c, &kv2_c, swa_lo, swa_w, dv, scale, offset)?;
    assert_eq!(o1_g.to_bits()?, o1_c.to_bits()?, "full-width Two-Bank GPU == CPU 0-ULP");
    Ok(())
}

fn write_glm_loop_indexer_gguf(
    path: &std::path::Path,
    extra_md: &[(&str, Value)],
    include_k_norm_w: bool,
    include_k_norm_b: bool,
) -> Result<()> {
    let (vocab, d, h, d_nope, d_r, d_c, d_v, ff, idx_h, idx_d) = (16usize, 16, 2, 4, 4, 8, 4, 16, 2, 8);
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("glm_loop".into())),
        ("glm_loop.block_count".into(), Value::U32(2)),
        ("glm_loop.embedding_length".into(), Value::U32(d as u32)),
        ("glm_loop.feed_forward_length".into(), Value::U32(ff as u32)),
        ("glm_loop.attention.head_count".into(), Value::U32(h as u32)),
        ("glm_loop.attention.head_count_kv".into(), Value::U32(1)),
        ("glm_loop.attention.key_length".into(), Value::U32((d_c + d_r) as u32)),
        ("glm_loop.attention.value_length".into(), Value::U32(d_c as u32)),
        ("glm_loop.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("glm_loop.attention.key_length_mla".into(), Value::U32((d_nope + d_r) as u32)),
        ("glm_loop.attention.value_length_mla".into(), Value::U32(d_v as u32)),
        ("glm_loop.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("glm_loop.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("glm_loop.vocab_size".into(), Value::U32(vocab as u32)),
        ("glm_loop.context_length".into(), Value::U32(256)),
        ("glm_loop.loop_start".into(), Value::U32(0)),
        ("glm_loop.loop_end".into(), Value::U32(1)),
        ("glm_loop.loop_cycles".into(), Value::U32(2)),
        ("glm_loop.attention.index_head_count".into(), Value::U32(idx_h as u32)),
        ("glm_loop.attention.index_head_dim".into(), Value::U32(idx_d as u32)),
        ("glm_loop.attention.index_rope_dim".into(), Value::U32(4)),
    ];
    for (k, v) in extra_md {
        md.retain(|(ek, _)| ek != *k);
        md.push(((*k).to_string(), v.clone()));
    }
    let mut tensors: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    tensors.insert("token_embd.weight".into(), vec![d, vocab]);
    tensors.insert("output_norm.weight".into(), vec![d]);
    tensors.insert("output.weight".into(), vec![d, vocab]);
    for i in 0..2usize {
        let p = format!("blk.{i}");
        tensors.insert(format!("{p}.attn_norm.weight"), vec![d]);
        tensors.insert(format!("{p}.ffn_norm.weight"), vec![d]);
        tensors.insert(format!("{p}.attn_q.weight"), vec![d, h * (d_nope + d_r)]);
        tensors.insert(format!("{p}.attn_kv_a_mqa.weight"), vec![d, d_c + d_r]);
        tensors.insert(format!("{p}.attn_kv_a_norm.weight"), vec![d_c]);
        tensors.insert(format!("{p}.attn_kv_b.weight"), vec![d_c, h * (d_nope + d_v)]);
        tensors.insert(format!("{p}.attn_output.weight"), vec![h * d_v, d]);
        tensors.insert(format!("{p}.ffn_gate.weight"), vec![d, ff]);
        tensors.insert(format!("{p}.ffn_up.weight"), vec![d, ff]);
        tensors.insert(format!("{p}.ffn_down.weight"), vec![ff, d]);
        if i == 0 {
            tensors.insert(format!("{p}.indexer_q.weight"), vec![d, idx_h * idx_d]);
            tensors.insert(format!("{p}.indexer_k.weight"), vec![d, idx_d]);
            tensors.insert(format!("{p}.indexer_weights.weight"), vec![d, idx_h]);
            if include_k_norm_w {
                tensors.insert(format!("{p}.indexer_k_norm.weight"), vec![idx_d]);
            }
            if include_k_norm_b {
                tensors.insert(format!("{p}.indexer_k_norm.bias"), vec![idx_d]);
            }
        }
    }
    for c in 0..2usize {
        tensors.insert(format!("loop_region_gate_1_{c}.weight"), vec![d, 1]);
        tensors.insert(format!("loop_region_gate_1_{c}.bias"), vec![1]);
    }
    let specs: Vec<TensorSpec> = tensors
        .iter()
        .map(|(n, dims)| TensorSpec { name: n.clone(), dims: dims.clone(), ty: GgmlType::F32 })
        .collect();
    let f = std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?;
    let mut w = GgufWriter::new(std::io::BufWriter::new(f), &md, specs)?;
    for dims in tensors.values() {
        let n: usize = dims.iter().product();
        let bytes: Vec<u8> = vec![0.05f32; n].into_iter().flat_map(f32::to_le_bytes).collect();
        w.write_tensor(&bytes)?;
    }
    w.finish()?;
    Ok(())
}

#[test]
fn glm54_loop_strict_k_norm_kpool_rope_type_hc_mult_and_spurious_scale_refusals() -> Result<()> {
    let dir = tmp_dir("strict-refusals")?;

    // 1. GGUF `glm_loop` indexer producer missing `k_norm.bias` (RMSNorm fallback refused).
    let gg_no_bias = dir.join("no_bias.gguf");
    write_glm_loop_indexer_gguf(&gg_no_bias, &[], true, false)?;
    let err_nb = match Gguf::open(&gg_no_bias, Device::Cpu)?.load_model() {
        Ok(_) => panic!("expected missing k_norm.bias Format refusal"),
        Err(e) => e,
    };
    assert!(matches!(err_nb, Error::Format(_)), "expected Error::Format, got {err_nb:?}");

    // 2. GGUF `glm_loop` indexer producer missing both `k_norm.weight` and `.bias` (identity refused).
    let gg_no_norm = dir.join("no_norm.gguf");
    write_glm_loop_indexer_gguf(&gg_no_norm, &[], false, false)?;
    let err_nn = match Gguf::open(&gg_no_norm, Device::Cpu)?.load_model() {
        Ok(_) => panic!("expected missing k_norm Format refusal"),
        Err(e) => e,
    };
    assert!(matches!(err_nn, Error::Format(_)), "expected Error::Format, got {err_nn:?}");

    // 3. GGUF `glm_loop` with `index_kpool = 4` and `index_kpool = 0` MUST fail closed.
    for bad_kp in [4u32, 0u32] {
        let gg_kp = dir.join(format!("kpool_{bad_kp}.gguf"));
        write_glm_loop_indexer_gguf(&gg_kp, &[("glm_loop.attention.index_kpool", Value::U32(bad_kp))], true, true)?;
        let err_kp = match Gguf::open(&gg_kp, Device::Cpu)?.model_config() {
            Ok(_) => panic!("expected index_kpool={bad_kp} refusal"),
            Err(e) => e,
        };
        assert!(matches!(err_kp, Error::Unsupported(_)), "expected Error::Unsupported, got {err_kp:?}");
    }

    // 4. GGUF explicit `hc_mult = 0` MUST NOT clamp to 1; must surface pinned `hc_mult == 1` refusal.
    let gg_hc0 = dir.join("hc0.gguf");
    write_minimal_glm_loop_gguf(&gg_hc0, "glm_loop", &[("glm_loop.hc_mult", Value::U32(0))], "", true, None)?;
    let err_hc0 = match Gguf::open(&gg_hc0, Device::Cpu)?.model_config() {
        Ok(_) => panic!("expected hc_mult=0 refusal"),
        Err(e) => e,
    };
    assert_eq!(
        err_hc0.to_string(),
        "invalid argument: Glm5LoopConfig: looped execution requires hc_mult == 1, got 0"
    );

    // 5. `hf_to_gguf` refusals: unsupported `rope_parameters.rope_type`, `hc_mult = 0`,
    //    `index_kpool = 4`, and spurious `.weight_scale_inv` on float BF16 expert.
    let write_hf_cfg = |sub: &str, extra_json: &str| -> Result<std::path::PathBuf> {
        let p = dir.join(sub);
        std::fs::create_dir_all(&p).map_err(|e| Error::Io(e.to_string()))?;
        let cfg = format!(
            r#"{{
  "architectures": ["GlmLoopForConditionalGeneration"],
  "model_type": "glm_loop",
  "text_config": {{
    "model_type": "glm_loop_text",
    "vocab_size": 16, "hidden_size": 32, "intermediate_size": 32, "moe_intermediate_size": 32,
    "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
    "q_lora_rank": 16, "kv_lora_rank": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 4,
    "first_k_dense_replace": 1, "n_routed_experts": 2, "num_experts_per_tok": 1, "n_shared_experts": 1,
    "rms_norm_eps": 1e-5, "max_position_embeddings": 256,
    "loop_start": 0, "loop_end": 1, "loop_cycles": 2, "loop_swa_window": 8
    {extra_json}
  }}
}}"#
        );
        std::fs::write(p.join("config.json"), cfg).map_err(|e| Error::Io(e.to_string()))?;
        write_raw_safetensors(&p.join("model.safetensors"), &[])?;
        Ok(p)
    };

    let hf_rope = write_hf_cfg("hf-bad-rope", r#", "rope_parameters": {"rope_type": "linear", "factor": 2.0}"#)?;
    let err_rope = match convert_hf_dir(&hf_rope, &dir.join("r.gguf"), &ConvertOptions::new(GgmlType::BF16)) {
        Ok(_) => panic!("expected unsupported rope_type refusal"),
        Err(e) => e,
    };
    assert!(matches!(err_rope, Error::Unsupported(_)), "expected Error::Unsupported, got {err_rope:?}");

    let hf_hc0 = write_hf_cfg("hf-hc0", r#", "hc_mult": 0"#)?;
    let err_hf_hc0 = match convert_hf_dir(&hf_hc0, &dir.join("h.gguf"), &ConvertOptions::new(GgmlType::BF16)) {
        Ok(_) => panic!("expected hf hc_mult=0 refusal"),
        Err(e) => e,
    };
    assert_eq!(
        err_hf_hc0.to_string(),
        "invalid argument: Glm5LoopConfig: looped execution requires hc_mult == 1, got 0"
    );

    let hf_kp = write_hf_cfg("hf-kp4", r#", "index_kpool": 4"#)?;
    let err_hf_kp = match convert_hf_dir(&hf_kp, &dir.join("k.gguf"), &ConvertOptions::new(GgmlType::BF16)) {
        Ok(_) => panic!("expected hf index_kpool=4 refusal"),
        Err(e) => e,
    };
    assert!(matches!(err_hf_kp, Error::Unsupported(_)), "expected Error::Unsupported, got {err_hf_kp:?}");

    // Spurious `.weight_scale_inv` attached to a BF16 float expert must fail closed (`Error::Format`).
    let hf_spur = write_hf_cfg("hf-spurious-scale", "")?;
    let bf_w: Vec<u8> = vec![0u16; 32 * 32].into_iter().flat_map(u16::to_le_bytes).collect();
    let gw: Vec<u8> = vec![0u16; 32].into_iter().flat_map(u16::to_le_bytes).collect();
    let gb: Vec<u8> = vec![0u16; 1].into_iter().flat_map(u16::to_le_bytes).collect();
    let sc_u8: Vec<u8> = vec![127u8; 32];
    write_raw_safetensors(
        &hf_spur.join("model.safetensors"),
        &[
            ("loop_region_gate_1_0.weight", "BF16", &[1, 32], gw.clone()),
            ("loop_region_gate_1_0.bias", "BF16", &[1], gb.clone()),
            ("loop_region_gate_1_1.weight", "BF16", &[1, 32], gw),
            ("loop_region_gate_1_1.bias", "BF16", &[1], gb),
            ("model.layers.1.mlp.experts.0.gate_proj.weight", "BF16", &[32, 32], bf_w.clone()),
            ("model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv", "U8", &[32, 1], sc_u8),
            ("model.layers.1.mlp.experts.1.gate_proj.weight", "BF16", &[32, 32], bf_w),
        ],
    )?;
    let err_spur = match convert_hf_dir(&hf_spur, &dir.join("s.gguf"), &ConvertOptions::new(GgmlType::BF16)) {
        Ok(_) => panic!("expected spurious scale Format refusal"),
        Err(e) => e,
    };
    assert!(matches!(err_spur, Error::Format(_)), "expected Error::Format, got {err_spur:?}");

    // 6. `hf_to_gguf` missing `indexer.k_norm.bias` on main or MTP producer MUST fail closed
    //    before streaming (`Error::Format`) instead of writing an unloadable GGUF.
    let bf_iq: Vec<u8> = vec![0u16; 16 * 16].into_iter().flat_map(u16::to_le_bytes).collect();
    let bf_kn: Vec<u8> = vec![0u16; 8].into_iter().flat_map(u16::to_le_bytes).collect();
    let gw: Vec<u8> = vec![0u16; 32].into_iter().flat_map(u16::to_le_bytes).collect();
    let gb: Vec<u8> = vec![0u16; 1].into_iter().flat_map(u16::to_le_bytes).collect();
    for (tag, extra_json, layer_idx) in [
        ("hf-idx-no-bias", r#", "index_n_heads": 2, "index_head_dim": 8, "index_rope_dim": 4"#, 0usize),
        (
            "hf-mtp-idx-no-bias",
            r#", "num_nextn_predict_layers": 1, "index_n_heads": 2, "index_head_dim": 8, "index_rope_dim": 4"#,
            2usize,
        ),
    ] {
        let hf_nb = write_hf_cfg(tag, extra_json)?;
        let iq_name = format!("model.layers.{layer_idx}.self_attn.indexer.wq_b.weight");
        let kn_name = format!("model.layers.{layer_idx}.self_attn.indexer.k_norm.weight");
        write_raw_safetensors(
            &hf_nb.join("model.safetensors"),
            &[
                ("loop_region_gate_1_0.weight", "BF16", &[1, 32], gw.clone()),
                ("loop_region_gate_1_0.bias", "BF16", &[1], gb.clone()),
                ("loop_region_gate_1_1.weight", "BF16", &[1, 32], gw.clone()),
                ("loop_region_gate_1_1.bias", "BF16", &[1], gb.clone()),
                (iq_name.as_str(), "BF16", &[16, 16], bf_iq.clone()),
                (kn_name.as_str(), "BF16", &[8], bf_kn.clone()),
            ],
        )?;
        let err_nb = match convert_hf_dir(&hf_nb, &dir.join(format!("{tag}.gguf")), &ConvertOptions::new(GgmlType::BF16)) {
            Ok(_) => panic!("expected HF missing indexer_k_norm.bias Format refusal for {tag}"),
            Err(e) => e,
        };
        assert!(matches!(err_nb, Error::Format(_)), "{tag}: expected Error::Format, got {err_nb:?}");
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
