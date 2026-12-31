//! Microscaling (`NVFP4`, `MXFP4`), Inkling-2 `is_w13` remaps/expansions, and `FP8`/`MXFP8` codecs.

mod inkling2;
pub use inkling2::{
    decode_fp8_block_scale, decode_mxfp8_elem, expand_inkling2_mxfp8_scales,
    inkling2_nvfp4_expert_to_gguf, inkling2_src_row,
};

use super::affine::UsedCodes;
use super::swizzle::{
    swizzle_pair_to_split16_block64, swizzle_pair_to_split32, swizzle_split16_to_pair_block64,
    swizzle_split32_to_pair, validate_gguf_nvfp4_k,
};
use super::{TranscodeError, f64_pow2};
use crate::gguf::{KVALUES_MXFP4, mxfp4_value, nvfp4_value, ue4m3_to_f32};
use crate::mxfp8::{decode_e4m3fn, encode_e4m3fn_rne};
use crate::ops::{div, mul};

/// Declared second-level (`s2`) outer scale convention for `NVFP4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nvfp4OuterScale {
    /// GGUF `<name>.scale` (multiplicative `F32`).
    Gguf(f32),
    /// ModelOpt `weight_scale_2` (multiplicative `F32`).
    ModelOpt(f32),
    /// `compressed-tensors` `weight_global_scale` (`s2 = ops::div(1.0, x)`).
    CompressedTensorsReciprocal(f32),
    /// Inkling-2 (`s2 = ops::div(amax, denom)`).
    Inkling2 { amax: f32, denom: f32 },
}

/// Signed-zero policy for `E2M1` code `8` (`-0.0` in strict OCP vs `+0.0` in GGUF `KVALUES_MXFP4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum E2m1ZeroPolicy {
    GgufCollapsedPlusZero,
    StrictOcpSignedZero,
}

#[inline]
pub(super) fn require_positive_normal_f32(x: f32, label: &str) -> Result<f32, TranscodeError> {
    if !x.is_normal() || x <= 0.0 {
        return Err(TranscodeError::invalid_scale(format!(
            "{label} must be positive normal finite f32, got {x}"
        )));
    }
    Ok(x)
}

/// Resolve an [`Nvfp4OuterScale`] to a validated positive normal finite `s2: f32`.
pub fn resolve_nvfp4_outer_scale(scale: Nvfp4OuterScale) -> Result<f32, TranscodeError> {
    match scale {
        Nvfp4OuterScale::Gguf(s) | Nvfp4OuterScale::ModelOpt(s) => {
            require_positive_normal_f32(s, "NVFP4 outer scale")
        }
        Nvfp4OuterScale::CompressedTensorsReciprocal(x) => {
            let x = require_positive_normal_f32(x, "CT weight_global_scale")?;
            require_positive_normal_f32(div(1.0, x), "CT reciprocal NVFP4 outer scale")
        }
        Nvfp4OuterScale::Inkling2 { amax, denom } => {
            let a = require_positive_normal_f32(amax, "Inkling-2 amax")?;
            let d = require_positive_normal_f32(denom, "Inkling-2 outer_scale_denominator")?;
            require_positive_normal_f32(div(a, d), "Inkling-2 NVFP4 outer scale")
        }
    }
}

/// Validate a raw `UE4M3FN` block scale byte: permits `0x00..=0x7e`, rejects NaN `0x7f` and
/// negative bytes `>= 0x80` (`InvalidScale`).
#[inline]
pub fn validate_ue4m3_scale(d: u8) -> Result<(), TranscodeError> {
    if d == 0x7f || (d & 0x80) != 0 {
        return Err(TranscodeError::invalid_scale(format!(
            "invalid UE4M3 block scale byte {d:#04x}"
        )));
    }
    Ok(())
}

/// Validate a raw `UE8M0` scale byte: rejects NaN `0xff` (`InvalidScale`, even on zero blocks).
#[inline]
pub fn validate_e8m0_scale(e: u8) -> Result<(), TranscodeError> {
    if e == 0xff {
        return Err(TranscodeError::invalid_scale("invalid E8M0 NaN scale byte 0xff"));
    }
    Ok(())
}

/// Decode one `NVFP4` nibble `q in 0..16` given pre-multiplied half-scale bits
/// `ops::mul(ue4m3_to_f32(d), s2).to_bits()`.
#[inline]
pub fn nvfp4_decode_nibble(scale_bits: u32, q: u8, policy: E2m1ZeroPolicy) -> f32 {
    let idx = (q & 0x0f) as usize;
    if idx == 8 && policy == E2m1ZeroPolicy::StrictOcpSignedZero {
        return mul(-0.0_f32, f32::from_bits(scale_bits));
    }
    nvfp4_value(scale_bits, KVALUES_MXFP4[idx])
}

/// Decode one `MXFP4` nibble `q in 0..16` under `e in 0..=254`.
#[inline]
pub fn mxfp4_decode_nibble(e: u8, q: u8, policy: E2m1ZeroPolicy) -> f32 {
    let idx = (q & 0x0f) as usize;
    if idx == 8 && policy == E2m1ZeroPolicy::StrictOcpSignedZero {
        return -0.0_f32;
    }
    mxfp4_value(e, KVALUES_MXFP4[idx])
}

/// Certify exporting `s2` to `compressed-tensors` reciprocal `weight_global_scale = ops::div(1, s2)`
/// by proving `ops::div(1, inv)` yields bit-identical decoded weights on every active block.
pub fn certify_ct_reciprocal_export(
    s2: f32,
    block_scales: &[u8],
    block_used: &[UsedCodes],
    policy: E2m1ZeroPolicy,
) -> Result<f32, TranscodeError> {
    let s2 = require_positive_normal_f32(s2, "NVFP4 s2")?;
    if block_scales.is_empty() || block_scales.len() != block_used.len() {
        return Err(TranscodeError::unsupported_layout("CT reciprocal block_scales/used mismatch"));
    }
    for used in block_used {
        used.validate_domain(15)?;
    }
    for &d in block_scales {
        validate_ue4m3_scale(d)?;
    }
    let inv = div(1.0, s2);
    if !inv.is_normal() || inv <= 0.0 {
        return Err(TranscodeError::requires_requant(format!(
            "CT reciprocal of s2={s2} is not a positive normal f32 ({inv})"
        )));
    }
    let s2_rt = div(1.0, inv);
    if !s2_rt.is_normal() || s2_rt <= 0.0 {
        return Err(TranscodeError::requires_requant("CT re-decoded s2 is not normal"));
    }
    for (&d, used) in block_scales.iter().zip(block_used.iter()) {
        let sc_orig = mul(ue4m3_to_f32(d), s2).to_bits();
        let sc_rt = mul(ue4m3_to_f32(d), s2_rt).to_bits();
        for q in 0u8..16u8 {
            if !used.contains(q) {
                continue;
            }
            let w0 = nvfp4_decode_nibble(sc_orig, q, policy);
            if !w0.is_finite() {
                return Err(TranscodeError::non_finite_value("NVFP4 source value non-finite"));
            }
            let w1 = nvfp4_decode_nibble(sc_rt, q, policy);
            if !w1.is_finite() || w0.to_bits() != w1.to_bits() {
                return Err(TranscodeError::requires_requant(
                    "CT reciprocal re-decode does not match original NVFP4 weight bits",
                ));
            }
        }
    }
    Ok(inv)
}

/// Fold one 16-weight `NVFP4` block `(d, s2)` into single-level MLX `nvfp4` (`UE4M3FN` scale,
/// implicit `s2 = 1.0`). Succeeds only if active `UE4M3(d) * s2` lands exactly on the `UE4M3FN`
/// grid (`2^-9..=448.0`) and post-fold decoded `f32` bits match on every used nibble.
pub fn fold_nvfp4_block_to_mlx(
    d: u8,
    s2: f32,
    pair_nibbles: &[u8; 8],
    src_policy: E2m1ZeroPolicy,
    dst_policy: E2m1ZeroPolicy,
) -> Result<u8, TranscodeError> {
    validate_ue4m3_scale(d)?;
    let s2 = require_positive_normal_f32(s2, "NVFP4 s2")?;
    let orig_scale = mul(ue4m3_to_f32(d), s2);
    if !orig_scale.is_finite() {
        return Err(TranscodeError::non_finite_value("NVFP4 effective block scale non-finite"));
    }
    let used = UsedCodes::from_pair_u4_bytes(pair_nibbles);
    let has_nonzero = (0u8..16u8).any(|q| used.contains(q) && (q & 0x07) != 0);

    let folded_d = if d == 0x00 || !has_nonzero {
        0x00
    } else {
        let prod_f64 = f64::from(decode_e4m3fn(d)) * f64::from(s2);
        let cand_d = encode_e4m3fn_rne(prod_f64 as f32).map_err(|_| {
            TranscodeError::requires_requant("NVFP4 folded scale outside UE4M3FN range")
        })?;
        if cand_d == 0
            || cand_d >= 0x7f
            || f64::from(decode_e4m3fn(cand_d)).to_bits() != prod_f64.to_bits()
        {
            return Err(TranscodeError::requires_requant(
                "NVFP4 UE4M3(d) * s2 does not land exactly on the UE4M3FN grid",
            ));
        }
        cand_d
    };

    let orig_sc_bits = orig_scale.to_bits();
    let fold_sc_bits = ue4m3_to_f32(folded_d).to_bits();
    for q in 0u8..16u8 {
        if !used.contains(q) {
            continue;
        }
        let w_src = nvfp4_decode_nibble(orig_sc_bits, q, src_policy);
        if !w_src.is_finite() {
            return Err(TranscodeError::non_finite_value("NVFP4 source decoded non-finite"));
        }
        let w_dst = nvfp4_decode_nibble(fold_sc_bits, q, dst_policy);
        if !w_dst.is_finite() || w_src.to_bits() != w_dst.to_bits() {
            return Err(TranscodeError::requires_requant(
                "NVFP4 MLX fold post-placement decoded bits mismatch",
            ));
        }
    }
    Ok(folded_d)
}

#[inline]
fn ue4m3_pow2_byte(kp: i32) -> Option<u8> {
    match kp {
        -9 => Some(0x01),
        -8 => Some(0x02),
        -7 => Some(0x04),
        -6..=8 => Some(((kp + 7) as u8) << 3),
        _ => None,
    }
}

/// Select the highest admissible outer exponent `k` for `MXFP4 -> NVFP4` over live exponents
/// `p_min..=p_max` (`p = e - 127`), intersecting `[p_max - 8, p_min + 9]` with `[-126, 127]`
/// (or `[-126, 126]` when the reciprocal must also be a normal `f32`).
pub fn choose_mxfp4_to_nvfp4_k(
    p_min: i32,
    p_max: i32,
    require_normal_reciprocal: bool,
) -> Result<i32, TranscodeError> {
    if p_min > p_max || !(-127..=127).contains(&p_min) || !(-127..=127).contains(&p_max) {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid E8M0 exponent range [{p_min}, {p_max}] (expected -127 <= p_min <= p_max <= 127)"
        )));
    }
    let lo_grid = p_max - 8;
    let hi_grid = p_min + 9;
    let lo = if lo_grid > -126 { lo_grid } else { -126 };
    let hi_f32 = if require_normal_reciprocal { 126 } else { 127 };
    let hi = if hi_grid < hi_f32 { hi_grid } else { hi_f32 };
    if lo > hi {
        return Err(TranscodeError::requires_requant(format!(
            "MXFP4 exponent span [{p_min}, {p_max}] cannot fit NVFP4 18-binade UE4M3FN power grid"
        )));
    }
    Ok(hi)
}

/// Transcode GGUF `MXFP4` rows (`17 B / 32`) into GGUF `NVFP4` rows (`36 B / 64`) and per-row
/// `s2` scales (`out_row_s2[n]`), refusing `E8M0 0xff` and certifying post-placement decoded bits.
#[allow(clippy::too_many_arguments)]
pub fn transcode_mxfp4_to_nvfp4_rows(
    mxfp4_bytes: &[u8],
    n: usize,
    k: usize,
    per_row_s2: bool,
    require_normal_reciprocal: bool,
    src_policy: E2m1ZeroPolicy,
    dst_policy: E2m1ZeroPolicy,
    out_nvfp4: &mut [u8],
    out_row_s2: &mut [f32],
) -> Result<(), TranscodeError> {
    validate_gguf_nvfp4_k(k)?;
    if n == 0 {
        return Err(TranscodeError::unsupported_layout("n must be > 0"));
    }
    let mx_bpr = k / 32;
    let nv_bpr = k / 64;
    let exp_in = n
        .checked_mul(mx_bpr)
        .and_then(|v| v.checked_mul(17))
        .ok_or_else(|| TranscodeError::unsupported_layout("MXFP4 input size overflow"))?;
    let exp_out = n
        .checked_mul(nv_bpr)
        .and_then(|v| v.checked_mul(36))
        .ok_or_else(|| TranscodeError::unsupported_layout("NVFP4 output size overflow"))?;
    if mxfp4_bytes.len() != exp_in || out_nvfp4.len() != exp_out || out_row_s2.len() != n {
        return Err(TranscodeError::unsupported_layout("MXFP4 -> NVFP4 buffer length mismatch"));
    }

    // Pass 1 (O(1) stack scratch): fail-closed validation of every E8M0 scale byte (including
    // all-zero blocks) before returning any row/global feasibility error or touching outputs.
    let mut global_p_min = i32::MAX;
    let mut global_p_max = i32::MIN;
    let mut first_row_err: Option<TranscodeError> = None;
    for r in 0..n {
        let mut row_p_min = i32::MAX;
        let mut row_p_max = i32::MIN;
        for b in 0..mx_bpr {
            let off = (r * mx_bpr + b) * 17;
            let e = mxfp4_bytes[off];
            validate_e8m0_scale(e)?;
            let live = mxfp4_bytes[off + 1..off + 17]
                .iter()
                .any(|&byte| (byte & 0x07) != 0 || ((byte >> 4) & 0x07) != 0);
            if live {
                let p = i32::from(e) - 127;
                row_p_min = row_p_min.min(p);
                row_p_max = row_p_max.max(p);
            }
        }
        if row_p_min <= row_p_max {
            if per_row_s2 {
                if first_row_err.is_none()
                    && let Err(err) =
                        choose_mxfp4_to_nvfp4_k(row_p_min, row_p_max, require_normal_reciprocal)
                {
                    first_row_err = Some(err);
                }
            } else {
                global_p_min = global_p_min.min(row_p_min);
                global_p_max = global_p_max.max(row_p_max);
            }
        }
    }
    if let Some(err) = first_row_err {
        return Err(err);
    }

    let shared_k = if !per_row_s2 && global_p_min <= global_p_max {
        choose_mxfp4_to_nvfp4_k(global_p_min, global_p_max, require_normal_reciprocal)?
    } else {
        0
    };

    for r in 0..n {
        let k_exp = if per_row_s2 {
            let mut row_p_min = i32::MAX;
            let mut row_p_max = i32::MIN;
            for b in 0..mx_bpr {
                let off = (r * mx_bpr + b) * 17;
                let live = mxfp4_bytes[off + 1..off + 17]
                    .iter()
                    .any(|&byte| (byte & 0x07) != 0 || ((byte >> 4) & 0x07) != 0);
                if live {
                    let p = i32::from(mxfp4_bytes[off]) - 127;
                    row_p_min = row_p_min.min(p);
                    row_p_max = row_p_max.max(p);
                }
            }
            if row_p_min <= row_p_max {
                choose_mxfp4_to_nvfp4_k(row_p_min, row_p_max, require_normal_reciprocal)?
            } else {
                0
            }
        } else {
            shared_k
        };
        let s2 = f64_pow2(k_exp)
            .ok_or_else(|| TranscodeError::invalid_scale("s2 exponent out of range"))?
            as f32;
        let s2 = require_positive_normal_f32(s2, "NVFP4 placed s2")?;
        out_row_s2[r] = s2;

        for nb in 0..nv_bpr {
            let mut d_bytes = [0u8; 4];
            let mut pair64 = [0u8; 32];
            for h in 0..2 {
                let off = (r * mx_bpr + nb * 2 + h) * 17;
                let e = mxfp4_bytes[off];
                let mut mx_qs = [0u8; 16];
                mx_qs.copy_from_slice(&mxfp4_bytes[off + 1..off + 17]);
                let pair32 = swizzle_split32_to_pair(&mx_qs);
                pair64[h * 16..h * 16 + 16].copy_from_slice(&pair32);

                let used = UsedCodes::from_pair_u4_bytes(&pair32);
                let live = (0u8..16u8).any(|q| used.contains(q) && (q & 0x07) != 0);
                let d_byte = if live {
                    ue4m3_pow2_byte((i32::from(e) - 127) - k_exp).ok_or_else(|| {
                        TranscodeError::requires_requant("MXFP4 local exponent outside UE4M3FN")
                    })?
                } else {
                    0x00
                };
                d_bytes[h * 2] = d_byte;
                d_bytes[h * 2 + 1] = d_byte;

                let nv_sc_bits = mul(ue4m3_to_f32(d_byte), s2).to_bits();
                for q in 0u8..16u8 {
                    if !used.contains(q) {
                        continue;
                    }
                    let w_mx = mxfp4_decode_nibble(e, q, src_policy);
                    if !w_mx.is_finite() {
                        return Err(TranscodeError::non_finite_value(format!(
                            "MXFP4 decoded non-finite at e={e} q={q}"
                        )));
                    }
                    let w_nv = nvfp4_decode_nibble(nv_sc_bits, q, dst_policy);
                    if !w_nv.is_finite() || w_mx.to_bits() != w_nv.to_bits() {
                        return Err(TranscodeError::requires_requant(format!(
                            "MXFP4 -> NVFP4 post-placement bit mismatch at e={e} d={d_byte:#04x} q={q}"
                        )));
                    }
                }
            }
            let nv_qs = swizzle_pair_to_split16_block64(&pair64);
            let dst = &mut out_nvfp4[(r * nv_bpr + nb) * 36..(r * nv_bpr + nb + 1) * 36];
            dst[0..4].copy_from_slice(&d_bytes);
            dst[4..36].copy_from_slice(&nv_qs);
        }
    }
    Ok(())
}

#[inline]
fn exact_f64_pow2_e8m0(val: f64, ctx: &str) -> Result<u8, TranscodeError> {
    if !val.is_normal() || val <= 0.0 {
        return Err(TranscodeError::requires_requant(format!(
            "{ctx} scale is not a positive normal E8M0 power"
        )));
    }
    let bits = val.to_bits();
    if (bits & ((1u64 << 52) - 1)) != 0 {
        return Err(TranscodeError::requires_requant(format!(
            "{ctx} scale is not an exact E8M0 power of two"
        )));
    }
    let p = ((bits >> 52) as i32) - 1023;
    if p == 128 {
        return Err(TranscodeError::invalid_scale(format!(
            "{ctx} scale 2^128 maps to reserved E8M0 NaN byte 0xff"
        )));
    }
    if !(-127..=127).contains(&p) {
        return Err(TranscodeError::requires_requant(format!(
            "{ctx} scale exponent {p} is outside E8M0 range [-127, 127]"
        )));
    }
    Ok((p + 127) as u8)
}

/// Transcode GGUF `NVFP4` rows (`36 B / 64`) into GGUF `MXFP4` rows (`17 B / 32`).
/// Requires both live NV16 halves of every MX32 block to share one exact power scale `e in 0..=254`
/// and pass post-placement decoded-bit equality.
#[allow(clippy::too_many_arguments)]
pub fn transcode_nvfp4_to_mxfp4_rows(
    nvfp4_bytes: &[u8],
    row_s2: &[f32],
    n: usize,
    k: usize,
    src_policy: E2m1ZeroPolicy,
    dst_policy: E2m1ZeroPolicy,
    out_mxfp4: &mut [u8],
) -> Result<(), TranscodeError> {
    validate_gguf_nvfp4_k(k)?;
    if n == 0 {
        return Err(TranscodeError::unsupported_layout("n must be > 0"));
    }
    let mx_bpr = k / 32;
    let nv_bpr = k / 64;
    let exp_in = n
        .checked_mul(nv_bpr)
        .and_then(|v| v.checked_mul(36))
        .ok_or_else(|| TranscodeError::unsupported_layout("NVFP4 input size overflow"))?;
    let exp_out = n
        .checked_mul(mx_bpr)
        .and_then(|v| v.checked_mul(17))
        .ok_or_else(|| TranscodeError::unsupported_layout("MXFP4 output size overflow"))?;
    if nvfp4_bytes.len() != exp_in || row_s2.len() != n || out_mxfp4.len() != exp_out {
        return Err(TranscodeError::unsupported_layout("NVFP4 -> MXFP4 buffer length mismatch"));
    }

    for r in 0..n {
        let s2 = require_positive_normal_f32(row_s2[r], "NVFP4 row s2")?;
        for nb in 0..nv_bpr {
            let blk = &nvfp4_bytes[(r * nv_bpr + nb) * 36..(r * nv_bpr + nb + 1) * 36];
            for &db in &blk[0..4] {
                validate_ue4m3_scale(db)?;
            }
            let mut nv_qs = [0u8; 32];
            nv_qs.copy_from_slice(&blk[4..36]);
            let pair64 = swizzle_split16_to_pair_block64(&nv_qs);

            for h in 0..2 {
                let used_a = UsedCodes::from_pair_u4_bytes(&pair64[h * 16..h * 16 + 8]);
                let used_b = UsedCodes::from_pair_u4_bytes(&pair64[h * 16 + 8..h * 16 + 16]);
                let d_a = blk[h * 2];
                let d_b = blk[h * 2 + 1];
                let live_a = (0u8..16).any(|q| used_a.contains(q) && (q & 7) != 0);
                let live_b = (0u8..16).any(|q| used_b.contains(q) && (q & 7) != 0);
                let eff_a = f64::from(decode_e4m3fn(d_a)) * f64::from(s2);
                let eff_b = f64::from(decode_e4m3fn(d_b)) * f64::from(s2);

                let e_byte = match (live_a && d_a != 0, live_b && d_b != 0) {
                    (false, false) => 127u8,
                    (true, false) => exact_f64_pow2_e8m0(eff_a, "NVFP4 half-0")?,
                    (false, true) => exact_f64_pow2_e8m0(eff_b, "NVFP4 half-1")?,
                    (true, true) => {
                        let ea = exact_f64_pow2_e8m0(eff_a, "NVFP4 half-0")?;
                        let eb = exact_f64_pow2_e8m0(eff_b, "NVFP4 half-1")?;
                        if ea != eb {
                            return Err(TranscodeError::requires_requant(
                                "NVFP4 live halves have differing E8M0 scales",
                            ));
                        }
                        ea
                    }
                };
                validate_e8m0_scale(e_byte)?;

                let sc_a_bits = mul(ue4m3_to_f32(d_a), s2).to_bits();
                let sc_b_bits = mul(ue4m3_to_f32(d_b), s2).to_bits();
                for (used, sc_bits) in [(used_a, sc_a_bits), (used_b, sc_b_bits)] {
                    for q in 0u8..16u8 {
                        if !used.contains(q) {
                            continue;
                        }
                        let w_nv = nvfp4_decode_nibble(sc_bits, q, src_policy);
                        if !w_nv.is_finite() {
                            return Err(TranscodeError::non_finite_value(
                                "NVFP4 source decoded non-finite",
                            ));
                        }
                        let w_mx = mxfp4_decode_nibble(e_byte, q, dst_policy);
                        if !w_mx.is_finite() || w_nv.to_bits() != w_mx.to_bits() {
                            return Err(TranscodeError::requires_requant(
                                "NVFP4 -> MXFP4 post-placement decoded bits mismatch",
                            ));
                        }
                    }
                }

                let mut pair32 = [0u8; 16];
                pair32.copy_from_slice(&pair64[h * 16..h * 16 + 16]);
                let mx_qs = swizzle_pair_to_split32(&pair32);
                let dst = &mut out_mxfp4
                    [(r * mx_bpr + nb * 2 + h) * 17..(r * mx_bpr + nb * 2 + h + 1) * 17];
                dst[0] = e_byte;
                dst[1..17].copy_from_slice(&mx_qs);
            }
        }
    }
    Ok(())
}
