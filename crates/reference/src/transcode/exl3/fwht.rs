//! Dense `128 × 128` scalar Hadamard transform (`reconstruct_had_tile` scalar fallback) and
//! final `suh`/`svh` scaling + transpose.
//!
//! Pinned to `turboderp-org/exllamav3` commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
//! (`reconstruct.cu:622-752`, `hadamard_inner.cuh:164-174`).

use crate::fp::{f16_to_f32, f32_to_f16};
use crate::ops::half::{f16_add_rn, f16_mul_rn, f16_sub_rn, is_finite_f16};
use crate::ops::ieee;
use crate::transcode::TranscodeError;

/// Binary16 `RN16(1 / sqrt(128)) = 0x2da8` (`1448 * 2^-14`).
pub const INV_SQRT_128_F16: u16 = 0x2da8;

/// Left-axis (input/row) local 4-point Hadamard butterfly rounded at every binary16 op.
#[inline]
pub(super) fn local_four_f16(v: &mut [u16; 128]) {
    for quad in v.as_chunks_mut::<4>().0.iter_mut() {
        let [x0, x1, x2, x3] = *quad;
        let s0 = f16_add_rn(x0, x1);
        let d0 = f16_sub_rn(x0, x1);
        let s1 = f16_add_rn(x2, x3);
        let d1 = f16_sub_rn(x2, x3);
        quad[0] = f16_add_rn(s0, s1);
        quad[1] = f16_add_rn(d0, d1);
        quad[2] = f16_sub_rn(s0, s1);
        quad[3] = f16_sub_rn(d0, d1);
    }
}

/// Right-axis (output/column) local 4-point Hadamard butterfly computed in IEEE binary32 on
/// widened halves and narrowed once per 4-point output.
#[inline]
pub(super) fn local_four_f32(v: &mut [u16; 128]) {
    for quad in v.as_chunks_mut::<4>().0.iter_mut() {
        let x0 = f16_to_f32(quad[0]);
        let x1 = f16_to_f32(quad[1]);
        let x2 = f16_to_f32(quad[2]);
        let x3 = f16_to_f32(quad[3]);
        let s0 = ieee::add(x0, x1);
        let d0 = ieee::sub(x0, x1);
        let s1 = ieee::add(x2, x3);
        let d1 = ieee::sub(x2, x3);
        quad[0] = f32_to_f16(ieee::add(s0, s1));
        quad[1] = f32_to_f16(ieee::add(d0, d1));
        quad[2] = f32_to_f16(ieee::sub(s0, s1));
        quad[3] = f32_to_f16(ieee::sub(d0, d1));
    }
}

/// Normalized 128-point scalar FWHT matching `reconstruct.cu:686-752`.
///
/// Uses F16 local 4-point ops on the left axis (`right_axis == false`) and widened F32 local
/// 4-point ops on the right axis (`right_axis == true`), multiplies by `0x2da8` before the
/// remaining five F16 XOR stages (`4, 8, 16, 32, 64`), and snapshots every stage.
pub fn fwht_128_norm(v: &mut [u16; 128], right_axis: bool) {
    if right_axis {
        local_four_f32(v);
    } else {
        local_four_f16(v);
    }
    for elem in v.iter_mut() {
        *elem = f16_mul_rn(*elem, INV_SQRT_128_F16);
    }
    for mask in [4usize, 8, 16, 32, 64] {
        let prev = *v;
        for (idx, dst) in v.iter_mut().enumerate() {
            let own = if (idx & mask) != 0 { prev[idx] ^ 0x8000 } else { prev[idx] };
            let partner = prev[idx ^ mask];
            *dst = f16_add_rn(own, partner);
        }
    }
}

/// Run left FWHT, right FWHT, final `RN16(RN16(v * suh[k]) * svh[n])`, validate every half is
/// finite before touching `out_nk`, then transpose `[K=128, N=128] -> [N=128, K=128]`.
pub(super) fn transform_and_scale_tile(
    tile: &mut [u16; 128 * 128],
    suh_tile: &[u16; 128],
    svh_tile: &[u16; 128],
    k_start: usize,
    n_start: usize,
    out_nk: &mut [u16],
) -> Result<(), TranscodeError> {
    // 1. Left axis (row / K) for each of the 128 columns.
    let mut vec = [0u16; 128];
    for c in 0..128 {
        for (r, slot) in vec.iter_mut().enumerate() {
            *slot = tile[r * 128 + c];
        }
        fwht_128_norm(&mut vec, false);
        for (r, &val) in vec.iter().enumerate() {
            tile[r * 128 + c] = val;
        }
    }
    // 2. Right axis (column / N) for each of the 128 rows.
    for row in tile.as_chunks_mut::<128>().0.iter_mut() {
        fwht_128_norm(row, true);
    }
    // 3. Stage final scaled values inside `tile` and verify finiteness before writing `out_nk`.
    for (r, row) in tile.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let sk = suh_tile[r];
        for (c, cell) in row.iter_mut().enumerate() {
            let v1 = f16_mul_rn(*cell, sk);
            let v2 = f16_mul_rn(v1, svh_tile[c]);
            if !is_finite_f16(v1) || !is_finite_f16(v2) {
                return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                    "non-finite EXL3 decoded weight at ({}, {}): v1={v1:#06x}, v2={v2:#06x}",
                    k_start + r,
                    n_start + c
                )));
            }
            *cell = v2;
        }
    }
    // 4. Publish transposed `[N_local = 128, K_local = 128]` into caller output.
    for r in 0..128 {
        for c in 0..128 {
            out_nk[c * 128 + r] = tile[r * 128 + c];
        }
    }
    Ok(())
}
