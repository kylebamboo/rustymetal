//! Two-level NVFP4 encoding for GGUF weights with F32 companion scales.

use super::mxfp4::best_index_mxfp4;
use crate::gguf::ue4m3_to_f32;
use crate::mxfp8::encode_e4m3fn_rne_saturating;
use crate::ops::ieee::{div, mul};

/// Companion scale for a matrix with finite non-negative absolute maximum `amax`.
pub fn nvfp4_slice_scale(amax: f32) -> f32 {
    if amax == 0.0 {
        1.0
    } else {
        div(amax, 2688.0).max(f32::MIN_POSITIVE)
    }
}

/// Encode 64 weights per 36-byte block, using the matrix's companion `scale`.
pub fn encode_nvfp4_scaled(src: &[f32], scale: f32, out: &mut [u8]) -> Result<(), String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("nvfp4: scale {scale} must be finite and > 0"));
    }
    let denom = mul(6.0, scale);
    if !denom.is_finite() || !mul(12.0, mul(224.0, scale)).is_finite() {
        return Err(format!("nvfp4: scale {scale:e} overflows encoding range"));
    }
    if !src.len().is_multiple_of(64) || out.len() != src.len() / 64 * 36 {
        return Err(format!(
            "nvfp4: {} values for {} output bytes (expected 64 values per 36 bytes)",
            src.len(),
            out.len()
        ));
    }
    if let Some(i) = src.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "nvfp4: value {} at index {i} is not finite",
            src[i]
        ));
    }

    for (block, encoded) in src
        .as_chunks::<64>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<36>().0)
    {
        for (s, sub) in block.as_chunks::<16>().0.iter().enumerate() {
            let amax = sub.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let ue = encode_e4m3fn_rne_saturating(div(amax, denom).min(448.0))?;
            encoded[s] = ue;
            let d = mul(ue4m3_to_f32(ue), scale);
            for j in 0..8 {
                encoded[4 + 8 * s + j] =
                    best_index_mxfp4(sub[j], d) | (best_index_mxfp4(sub[j + 8], d) << 4);
            }
        }
    }
    Ok(())
}
