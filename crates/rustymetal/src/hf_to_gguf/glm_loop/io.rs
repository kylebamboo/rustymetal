//! Streaming disk-to-disk I/O for GLM-5.4 (`glm_loop`) `hf-to-gguf` conversion.
//!
//! Uses [`SafeTensors::raw_slice`] + immediate [`SafeTensors::release_tensor_bytes`] after every
//! tensor / expert so streaming `116,736` unstacked MXFP8 experts stays `O(1 expert)` resident RAM
//! with zero edits to `safetensors.rs`.

use super::super::{PlannedTensor, unsup};
use crate::gguf::GgmlType;
use crate::gguf_write::GgufWriter;
use crate::safetensors::SafeTensors;
use crate::{Error, Result};

/// Location of one tensor inside the opened safetensors shard list.
#[derive(Clone)]
pub(super) struct TensorRef {
    pub shard: usize,
    pub hf_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

/// One unstacked routed expert projection (dense float or MXFP8 `F8_E4M3` + `U8`/`F8_E8M0` scale).
#[derive(Clone)]
pub(super) struct ExpertRef {
    pub weight: TensorRef,
    pub scale: Option<(TensorRef, usize)>, // (scale_ref, row_div: 1 or 32)
}

pub(super) enum GlmLoopSource {
    Direct(TensorRef),
    UnstackedExperts {
        experts: Vec<ExpertRef>,
        out_f: usize,
        in_f: usize,
    },
}

/// OCP `MXFP8` dequantization (`F8_E4M3 * 2^(e - 127)` for `e < 0xff`), two-step DAZ-safe for `e < 2`.
#[inline]
fn mxfp8_dequant(q: u8, e: u8) -> f32 {
    let qf = reference::fp::f8_e4m3_to_f32(q);
    if e < 2 {
        let step1 = reference::ops::mul(qf, f32::from_bits(63 << 23));
        reference::ops::mul(step1, f32::from_bits((u32::from(e) + 64) << 23))
    } else {
        reference::ops::mul(qf, f32::from_bits(u32::from(e) << 23))
    }
}

fn decode_float_f32(raw: &[u8], dtype: &str, name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let v = f32::from_le_bytes(*b);
                if !v.is_finite() { Err(unsup(format!("tensor {name:?} non-finite at {i}"))) } else { Ok(v) }
            })
            .collect(),
        "F16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let v = reference::fp::f16_to_f32(u16::from_le_bytes(*b));
                if !v.is_finite() { Err(unsup(format!("tensor {name:?} non-finite at {i}"))) } else { Ok(v) }
            })
            .collect(),
        "BF16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let v = reference::fp::bf16_to_f32(u16::from_le_bytes(*b));
                if !v.is_finite() { Err(unsup(format!("tensor {name:?} non-finite at {i}"))) } else { Ok(v) }
            })
            .collect(),
        other => Err(unsup(format!("tensor {name:?} unsupported dtype {other}"))),
    }
}

fn encode_f32_into(vals: &[f32], ty: GgmlType, name: &str, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    match ty {
        GgmlType::F32 => {
            out.reserve(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::F16 => {
            out.reserve(vals.len() * 2);
            for (i, &v) in vals.iter().enumerate() {
                let h = reference::fp::f32_to_f16(v);
                if (h & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} element {i} ({v:e}) overflows F16")));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
        }
        _ => {
            out.reserve(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&reference::fp::f32_to_bf16(v).to_le_bytes());
            }
        }
    }
    Ok(())
}

fn same_dtype(src: &str, ty: GgmlType) -> bool {
    (src == "BF16" && ty == GgmlType::BF16)
        || (src == "F16" && ty == GgmlType::F16)
        || (src == "F32" && ty == GgmlType::F32)
}

pub(super) fn write_source<W: std::io::Write>(
    w: &mut GgufWriter<W>,
    shards: &[SafeTensors],
    pt: &PlannedTensor,
    src: &GlmLoopSource,
) -> Result<()> {
    match src {
        GlmLoopSource::Direct(tr) => {
            let st = &shards[tr.shard];
            let raw = st.raw_slice(&tr.hf_name)?;
            let vals = decode_float_f32(raw, &tr.dtype, &tr.hf_name)?;
            if same_dtype(&tr.dtype, pt.ty) {
                w.write_tensor(raw)?;
            } else {
                let mut enc = Vec::new();
                encode_f32_into(&vals, pt.ty, &pt.name, &mut enc)?;
                w.write_tensor(&enc)?;
            }
            st.release_tensor_bytes(&tr.hf_name);
            Ok(())
        }
        GlmLoopSource::UnstackedExperts { experts, out_f, in_f } => {
            let _ = w.begin_tensor()?;
            let mut out_f32 = vec![0.0f32; out_f * in_f];
            let mut enc = Vec::new();
            for ex in experts {
                let st_w = &shards[ex.weight.shard];
                let raw_w = st_w.raw_slice(&ex.weight.hf_name)?;
                if let Some((sc, row_div)) = &ex.scale {
                    let st_s = &shards[sc.shard];
                    let raw_s = st_s.raw_slice(&sc.hf_name)?;
                    if raw_s.contains(&0xff) {
                        return Err(Error::Format(format!(
                            "glm_loop hf: {:?} contains UE8M0 NaN scale 0xff",
                            sc.hf_name
                        )));
                    }
                    let k_blk = in_f / 32;
                    for r in 0..*out_f {
                        let w_row = &raw_w[r * in_f..(r + 1) * in_f];
                        let s_row = &raw_s[(r / row_div) * k_blk..(r / row_div + 1) * k_blk];
                        let dst = &mut out_f32[r * in_f..(r + 1) * in_f];
                        for (blk, &eb) in s_row.iter().enumerate() {
                            let base = blk * 32;
                            for j in 0..32 {
                                let v = mxfp8_dequant(w_row[base + j], eb);
                                if !v.is_finite() {
                                    return Err(unsup(format!(
                                        "tensor {:?} non-finite MXFP8 element",
                                        ex.weight.hf_name
                                    )));
                                }
                                dst[base + j] = v;
                            }
                        }
                    }
                    encode_f32_into(&out_f32, pt.ty, &pt.name, &mut enc)?;
                    w.write_tensor_chunk(&enc)?;
                    st_w.release_tensor_bytes(&ex.weight.hf_name);
                    st_s.release_tensor_bytes(&sc.hf_name);
                } else {
                    let vals = decode_float_f32(raw_w, &ex.weight.dtype, &ex.weight.hf_name)?;
                    if same_dtype(&ex.weight.dtype, pt.ty) {
                        w.write_tensor_chunk(raw_w)?;
                    } else {
                        encode_f32_into(&vals, pt.ty, &pt.name, &mut enc)?;
                        w.write_tensor_chunk(&enc)?;
                    }
                    st_w.release_tensor_bytes(&ex.weight.hf_name);
                }
            }
            w.end_tensor()
        }
    }
}
