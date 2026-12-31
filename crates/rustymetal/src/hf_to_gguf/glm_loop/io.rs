//! Streaming disk-to-disk I/O for GLM-5.4 (`glm_loop`) `hf-to-gguf` conversion.
//!
//! Uses [`DiskSafeTensors::read_range_into`] in bounded `<= 64 MiB` slabs (zero `mmap`, zero GPU
//! init) so streaming dense tensors and `116,736` unstacked MXFP8 experts stays strictly within
//! [`SLAB_BUDGET_BYTES`].

use super::super::{PlannedTensor, ferr, unsup};
use crate::gguf::GgmlType;
use crate::gguf_write::{GgufWriter, SLAB_BUDGET_BYTES, check_interrupt, slab_rows_for_budget};
use crate::safetensors::DiskSafeTensors;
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

fn src_elem_size(dtype: &str, name: &str) -> Result<usize> {
    match dtype {
        "F16" | "BF16" => Ok(2),
        "F32" => Ok(4),
        other => Err(unsup(format!("tensor {name:?} unsupported dtype {other}"))),
    }
}

fn dst_elem_size(ty: GgmlType) -> Result<usize> {
    match ty {
        GgmlType::F16 | GgmlType::BF16 => Ok(2),
        GgmlType::F32 => Ok(4),
        other => Err(unsup(format!("unsupported glm_loop output type {}", other.name()))),
    }
}

fn check_raw_finite_at(raw: &[u8], dtype: &str, name: &str, base_idx: usize) -> Result<()> {
    match dtype {
        "F32" => {
            for (i, b) in raw.as_chunks::<4>().0.iter().enumerate() {
                if !f32::from_le_bytes(*b).is_finite() {
                    return Err(unsup(format!("tensor {name:?} non-finite at {}", base_idx + i)));
                }
            }
        }
        "F16" => {
            for (i, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} non-finite at {}", base_idx + i)));
                }
            }
        }
        "BF16" => {
            for (i, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7f80) == 0x7f80 {
                    return Err(unsup(format!("tensor {name:?} non-finite at {}", base_idx + i)));
                }
            }
        }
        other => return Err(unsup(format!("tensor {name:?} unsupported dtype {other}"))),
    }
    Ok(())
}

fn decode_float_f32_at(raw: &[u8], dtype: &str, name: &str, base_idx: usize) -> Result<Vec<f32>> {
    match dtype {
        "F32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let v = f32::from_le_bytes(*b);
                if !v.is_finite() {
                    Err(unsup(format!("tensor {name:?} non-finite at {}", base_idx + i)))
                } else {
                    Ok(v)
                }
            })
            .collect(),
        "F16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let v = reference::fp::f16_to_f32(u16::from_le_bytes(*b));
                if !v.is_finite() {
                    Err(unsup(format!("tensor {name:?} non-finite at {}", base_idx + i)))
                } else {
                    Ok(v)
                }
            })
            .collect(),
        "BF16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let v = reference::fp::bf16_to_f32(u16::from_le_bytes(*b));
                if !v.is_finite() {
                    Err(unsup(format!("tensor {name:?} non-finite at {}", base_idx + i)))
                } else {
                    Ok(v)
                }
            })
            .collect(),
        other => Err(unsup(format!("tensor {name:?} unsupported dtype {other}"))),
    }
}

fn encode_f32_into(vals: &[f32], ty: GgmlType, name: &str, base_idx: usize, out: &mut Vec<u8>) -> Result<()> {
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
                    return Err(unsup(format!(
                        "tensor {name:?} element {} ({v:e}) overflows F16",
                        base_idx + i
                    )));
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
    shards: &[DiskSafeTensors],
    pt: &PlannedTensor,
    src: &GlmLoopSource,
) -> Result<()> {
    let dst_es = dst_elem_size(pt.ty)?;
    match src {
        GlmLoopSource::Direct(tr) => {
            let st = &shards[tr.shard];
            let info = st
                .info(&tr.hf_name)
                .ok_or_else(|| ferr(format!("missing tensor {:?}", tr.hf_name)))?;
            let src_es = src_elem_size(&tr.dtype, &tr.hf_name)?;
            let same = same_dtype(&tr.dtype, pt.ty);
            let total_bytes = info.end - info.begin;
            let _ = w.begin_tensor()?;
            if pt.dims.len() >= 2 {
                let cols = pt.dims[0];
                let total_rows: usize = pt.dims[1..].iter().copied().product();
                let src_row = cols * src_es;
                let dst_row = cols * dst_es;
                let row_budget = if same {
                    src_row as u128
                } else {
                    (src_row as u128)
                        .saturating_add((cols as u128).saturating_mul(4))
                        .saturating_add(dst_row as u128)
                };
                let step = slab_rows_for_budget(&pt.name, row_budget, 1, total_rows)?;
                let mut raw = vec![0u8; step.min(total_rows) * src_row];
                let mut enc = Vec::new();
                for first in (0..total_rows).step_by(step) {
                    check_interrupt()?;
                    let n = step.min(total_rows - first);
                    let slice = &mut raw[..n * src_row];
                    st.read_range_into(&tr.hf_name, first * src_row, slice)?;
                    if same {
                        check_raw_finite_at(slice, &tr.dtype, &tr.hf_name, first * cols)?;
                        w.write_tensor_chunk(slice)?;
                    } else {
                        let vals = decode_float_f32_at(slice, &tr.dtype, &tr.hf_name, first * cols)?;
                        encode_f32_into(&vals, pt.ty, &pt.name, first * cols, &mut enc)?;
                        w.write_tensor_chunk(&enc)?;
                    }
                }
            } else {
                let per_elem = if same { src_es } else { src_es + 4 + dst_es };
                let chunk_elems = (SLAB_BUDGET_BYTES / per_elem).max(1);
                let chunk_bytes = chunk_elems.saturating_mul(src_es);
                let mut raw = vec![0u8; chunk_bytes.min(total_bytes)];
                let mut enc = Vec::new();
                let mut off = 0usize;
                while off < total_bytes {
                    check_interrupt()?;
                    let take = (total_bytes - off).min(chunk_bytes);
                    let slice = &mut raw[..take];
                    st.read_range_into(&tr.hf_name, off, slice)?;
                    let base_elem = off / src_es;
                    if same {
                        check_raw_finite_at(slice, &tr.dtype, &tr.hf_name, base_elem)?;
                        w.write_tensor_chunk(slice)?;
                    } else {
                        let vals = decode_float_f32_at(slice, &tr.dtype, &tr.hf_name, base_elem)?;
                        encode_f32_into(&vals, pt.ty, &pt.name, base_elem, &mut enc)?;
                        w.write_tensor_chunk(&enc)?;
                    }
                    off += take;
                }
            }
            w.end_tensor()
        }
        GlmLoopSource::UnstackedExperts { experts, out_f, in_f } => {
            let dst_row = in_f * dst_es;
            let k_blk = in_f / 32;
            // Pre-check row budgets across all experts before starting the tensor write.
            let mut steps = Vec::with_capacity(experts.len());
            for ex in experts {
                let row_budget = if ex.scale.is_some() {
                    (*in_f as u128)
                        .saturating_add((k_blk as u128).saturating_mul(2))
                        .saturating_add((*in_f as u128).saturating_mul(4))
                        .saturating_add(dst_row as u128)
                } else {
                    let src_es = src_elem_size(&ex.weight.dtype, &ex.weight.hf_name)?;
                    let src_row = in_f * src_es;
                    if same_dtype(&ex.weight.dtype, pt.ty) {
                        src_row as u128
                    } else {
                        (src_row as u128)
                            .saturating_add((*in_f as u128).saturating_mul(4))
                            .saturating_add(dst_row as u128)
                    }
                };
                steps.push(slab_rows_for_budget(&pt.name, row_budget, 1, *out_f)?);
            }
            let _ = w.begin_tensor()?;
            let mut raw_w = Vec::new();
            let mut raw_s = Vec::new();
            let mut out_f32 = Vec::new();
            let mut enc = Vec::new();
            for (ex, &step) in experts.iter().zip(&steps) {
                let st_w = &shards[ex.weight.shard];
                if let Some((sc, row_div)) = &ex.scale {
                    let st_s = &shards[sc.shard];
                    let row_div = (*row_div).max(1);
                    for first in (0..*out_f).step_by(step) {
                        check_interrupt()?;
                        let n = step.min(*out_f - first);
                        raw_w.resize(n * in_f, 0);
                        st_w.read_range_into(&ex.weight.hf_name, first * in_f, &mut raw_w)?;
                        let s_first = first / row_div;
                        let s_last = (first + n - 1) / row_div;
                        let s_rows = s_last - s_first + 1;
                        raw_s.resize(s_rows * k_blk, 0);
                        st_s.read_range_into(&sc.hf_name, s_first * k_blk, &mut raw_s)?;
                        if raw_s.contains(&0xff) {
                            return Err(Error::Format(format!(
                                "glm_loop hf: {:?} contains UE8M0 NaN scale 0xff",
                                sc.hf_name
                            )));
                        }
                        out_f32.resize(n * in_f, 0.0);
                        for r in 0..n {
                            let w_row = &raw_w[r * in_f..(r + 1) * in_f];
                            let sr = (first + r) / row_div - s_first;
                            let s_row = &raw_s[sr * k_blk..(sr + 1) * k_blk];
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
                        encode_f32_into(&out_f32, pt.ty, &pt.name, first * in_f, &mut enc)?;
                        w.write_tensor_chunk(&enc)?;
                    }
                } else {
                    let src_es = src_elem_size(&ex.weight.dtype, &ex.weight.hf_name)?;
                    let src_row = in_f * src_es;
                    let same = same_dtype(&ex.weight.dtype, pt.ty);
                    for first in (0..*out_f).step_by(step) {
                        check_interrupt()?;
                        let n = step.min(*out_f - first);
                        raw_w.resize(n * src_row, 0);
                        st_w.read_range_into(&ex.weight.hf_name, first * src_row, &mut raw_w)?;
                        if same {
                            check_raw_finite_at(&raw_w, &ex.weight.dtype, &ex.weight.hf_name, first * in_f)?;
                            w.write_tensor_chunk(&raw_w)?;
                        } else {
                            let vals = decode_float_f32_at(&raw_w, &ex.weight.dtype, &ex.weight.hf_name, first * in_f)?;
                            encode_f32_into(&vals, pt.ty, &pt.name, first * in_f, &mut enc)?;
                            w.write_tensor_chunk(&enc)?;
                        }
                    }
                }
            }
            w.end_tensor()
        }
    }
}
