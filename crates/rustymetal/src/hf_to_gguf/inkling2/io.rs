//! Streaming disk-to-disk I/O for [`super`] (`FileExt::read_exact_at`, 0 `mmap`, 0 `unsafe`,
//! 1 expert / `<= 64 MiB` chunk at a time, `<= 4 GiB` RSS).

use super::super::{PlannedTensor, unsup};
use crate::gguf::GgmlType;
use crate::gguf_write::GgufWriter;
use crate::inkling2::safetensors::{
    check_nvfp4_f32_scale, hf_expert_src_row, mxfp8_value, nvfp4_block_scale_bits,
};
use crate::{Error, Result};
use reference::gguf::{KVALUES_MXFP4, nvfp4_value};
use std::fs::File;
use std::os::unix::fs::FileExt as _;

const STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct ShardEntry {
    pub(super) shard: usize,
    pub(super) file_offset: u64,
    pub(super) nbytes: usize,
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
}

pub(super) enum InkSource {
    Direct(ShardEntry),
    Transpose2D { entry: ShardEntry, rows: usize, cols: usize },
    SconvStaticRev { entry: ShardEntry, ch: usize, k_conv: usize },
    LoopMsgQuery { q_main: ShardEntry, q_kv: ShardEntry, idx: usize, d: usize },
    FloatExperts { entry: ShardEntry, e: usize, n: usize, k: usize, is_w13: bool },
    Nvfp4Experts {
        weight: ShardEntry,
        scale: ShardEntry,
        amax: ShardEntry,
        denom: ShardEntry,
        e: usize,
        n: usize,
        k: usize,
        is_w13: bool,
        scale_name: String,
        amax_name: String,
        denom_name: String,
    },
    Mxfp8Experts {
        weight: ShardEntry,
        scale: ShardEntry,
        e: usize,
        n: usize,
        k: usize,
        row_div: usize,
        is_w13: bool,
        weight_name: String,
    },
}

fn read_at(files: &[File], shard: usize, off: u64, buf: &mut [u8], name: &str) -> Result<()> {
    files[shard]
        .read_exact_at(buf, off)
        .map_err(|e| Error::Io(format!("HF conversion: reading {name:?} at offset {off}: {e}")))
}

fn decode_f32(raw: &[u8], dtype: &str, name: &str) -> Result<Vec<f32>> {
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
    files: &[File],
    pt: &PlannedTensor,
    src: &InkSource,
) -> Result<()> {
    match src {
        InkSource::Direct(e) => {
            let es = if e.dtype == "F32" { 4 } else { 2 };
            let chunk_b = (STREAM_CHUNK_BYTES / es) * es;
            let _ = w.begin_tensor()?;
            let mut raw = vec![0u8; e.nbytes.min(chunk_b)];
            let mut enc = Vec::new();
            let mut off = 0usize;
            while off < e.nbytes {
                let n = (e.nbytes - off).min(chunk_b);
                read_at(files, e.shard, e.file_offset + off as u64, &mut raw[..n], &pt.hf_name)?;
                let vals = decode_f32(&raw[..n], &e.dtype, &pt.hf_name)?;
                if same_dtype(&e.dtype, pt.ty) {
                    w.write_tensor_chunk(&raw[..n])?;
                } else {
                    encode_f32_into(&vals, pt.ty, &pt.name, &mut enc)?;
                    w.write_tensor_chunk(&enc)?;
                }
                off += n;
            }
            w.end_tensor()
        }
        InkSource::Transpose2D { entry, rows, cols } => {
            let mut raw = vec![0u8; entry.nbytes];
            read_at(files, entry.shard, entry.file_offset, &mut raw, &pt.hf_name)?;
            let src_v = decode_f32(&raw, &entry.dtype, &pt.hf_name)?;
            let mut out_v = vec![0.0f32; rows * cols];
            for r in 0..*rows {
                for c in 0..*cols {
                    out_v[c * rows + r] = src_v[r * cols + c];
                }
            }
            let mut enc = Vec::new();
            encode_f32_into(&out_v, GgmlType::F32, &pt.name, &mut enc)?;
            w.write_tensor(&enc)
        }
        InkSource::SconvStaticRev { entry, ch, k_conv } => {
            let mut raw = vec![0u8; entry.nbytes];
            read_at(files, entry.shard, entry.file_offset, &mut raw, &pt.hf_name)?;
            let src_v = decode_f32(&raw, &entry.dtype, &pt.hf_name)?;
            let mut out_v = vec![0.0f32; ch * k_conv];
            for c in 0..*ch {
                for k in 0..*k_conv {
                    out_v[c * k_conv + k] = src_v[(k_conv - 1 - k) * ch + c];
                }
            }
            let mut enc = Vec::new();
            encode_f32_into(&out_v, GgmlType::F32, &pt.name, &mut enc)?;
            w.write_tensor(&enc)
        }
        InkSource::LoopMsgQuery { q_main, q_kv, idx, d } => {
            let (es_m, es_k) = (if q_main.dtype == "F32" { 4 } else { 2 }, if q_kv.dtype == "F32" { 4 } else { 2 });
            let mut buf_m = vec![0u8; 2 * d * es_m];
            let mut buf_k = vec![0u8; 2 * d * es_k];
            read_at(files, q_main.shard, q_main.file_offset + (2 * idx * d * es_m) as u64, &mut buf_m, &pt.hf_name)?;
            read_at(files, q_kv.shard, q_kv.file_offset + (2 * idx * d * es_k) as u64, &mut buf_k, &pt.hf_name)?;
            let vm = decode_f32(&buf_m, &q_main.dtype, &pt.hf_name)?;
            let vk = decode_f32(&buf_k, &q_kv.dtype, &pt.hf_name)?;
            let mut out_v = Vec::with_capacity(4 * d);
            out_v.extend_from_slice(&vm[..*d]);
            out_v.extend_from_slice(&vk[..*d]);
            out_v.extend_from_slice(&vk[*d..2 * d]);
            out_v.extend_from_slice(&vm[*d..2 * d]);
            let mut enc = Vec::new();
            encode_f32_into(&out_v, GgmlType::F32, &pt.name, &mut enc)?;
            w.write_tensor(&enc)
        }
        InkSource::FloatExperts { entry, e, n, k, is_w13 } => {
            let es = if entry.dtype == "F32" { 4 } else { 2 };
            let exp_bytes = n * k * es;
            let _ = w.begin_tensor()?;
            let mut raw = vec![0u8; exp_bytes];
            let mut row_f32 = vec![0.0f32; n * k];
            let mut enc = Vec::new();
            for ei in 0..*e {
                read_at(files, entry.shard, entry.file_offset + (ei * exp_bytes) as u64, &mut raw, &pt.hf_name)?;
                let vals = decode_f32(&raw, &entry.dtype, &pt.hf_name)?;
                for dst_r in 0..*n {
                    let src_r = hf_expert_src_row(dst_r, *n, *is_w13);
                    row_f32[dst_r * k..(dst_r + 1) * k].copy_from_slice(&vals[src_r * k..(src_r + 1) * k]);
                }
                encode_f32_into(&row_f32, pt.ty, &pt.name, &mut enc)?;
                w.write_tensor_chunk(&enc)?;
            }
            w.end_tensor()
        }
        InkSource::Nvfp4Experts { weight, scale, amax, denom, e, n, k, is_w13, scale_name, amax_name, denom_name } => {
            let mut amax_b = vec![0u8; amax.nbytes];
            let mut denom_b = vec![0u8; denom.nbytes];
            read_at(files, amax.shard, amax.file_offset, &mut amax_b, amax_name)?;
            read_at(files, denom.shard, denom.file_offset, &mut denom_b, denom_name)?;
            let amax_v: Vec<f32> = amax_b.as_chunks::<4>().0.iter().map(|&b| check_nvfp4_f32_scale(amax_name, f32::from_le_bytes(b))).collect::<Result<_>>()?;
            let denom_v: Vec<f32> = denom_b.as_chunks::<4>().0.iter().map(|&b| check_nvfp4_f32_scale(denom_name, f32::from_le_bytes(b))).collect::<Result<_>>()?;

            let (exp_w_b, m_row) = (n * (k / 2), k / 16);
            let exp_s_b = n * m_row;
            let _ = w.begin_tensor()?;
            let mut w_buf = vec![0u8; exp_w_b];
            let mut s_buf = vec![0u8; exp_s_b];
            let mut out_f32 = vec![0.0f32; n * k];
            let mut enc = Vec::new();
            for ei in 0..*e {
                let a = if amax_v.len() == 1 { amax_v[0] } else { amax_v[ei] };
                let dn = if denom_v.len() == 1 { denom_v[0] } else { denom_v[ei] };
                let so = check_nvfp4_f32_scale(amax_name, reference::ops::div(a, dn))?;
                read_at(files, weight.shard, weight.file_offset + (ei * exp_w_b) as u64, &mut w_buf, &pt.hf_name)?;
                read_at(files, scale.shard, scale.file_offset + (ei * exp_s_b) as u64, &mut s_buf, scale_name)?;
                for dst_r in 0..*n {
                    let src_r = hf_expert_src_row(dst_r, *n, *is_w13);
                    let sw = &w_buf[src_r * (k / 2)..(src_r + 1) * (k / 2)];
                    let ss = &s_buf[src_r * m_row..(src_r + 1) * m_row];
                    let dst = &mut out_f32[dst_r * k..(dst_r + 1) * k];
                    for blk in 0..m_row {
                        let sb = nvfp4_block_scale_bits(scale_name, ss[blk], so)?;
                        for j in 0..8 {
                            let b = sw[blk * 8 + j];
                            dst[blk * 16 + 2 * j] = nvfp4_value(sb, KVALUES_MXFP4[(b & 0xf) as usize]);
                            dst[blk * 16 + 2 * j + 1] = nvfp4_value(sb, KVALUES_MXFP4[(b >> 4) as usize]);
                        }
                    }
                }
                encode_f32_into(&out_f32, pt.ty, &pt.name, &mut enc)?;
                w.write_tensor_chunk(&enc)?;
            }
            w.end_tensor()
        }
        InkSource::Mxfp8Experts { weight, scale, e, n, k, row_div, is_w13, weight_name } => {
            let (exp_w_b, sc_rows, k_blk) = (n * k, n / row_div, k / 32);
            let exp_s_b = sc_rows * k_blk;
            let _ = w.begin_tensor()?;
            let mut w_buf = vec![0u8; exp_w_b];
            let mut s_buf = vec![0u8; exp_s_b];
            let mut out_f32 = vec![0.0f32; n * k];
            let mut enc = Vec::new();
            for ei in 0..*e {
                read_at(files, weight.shard, weight.file_offset + (ei * exp_w_b) as u64, &mut w_buf, weight_name)?;
                read_at(files, scale.shard, scale.file_offset + (ei * exp_s_b) as u64, &mut s_buf, weight_name)?;
                if s_buf.contains(&0xff) {
                    return Err(Error::Format(format!(
                        "inkling2 hf: \"{weight_name}\" invalid MXFP8 scale (0xff NaN or non-[32,32] shape)"
                    )));
                }
                for dst_r in 0..*n {
                    let src_r = hf_expert_src_row(dst_r, *n, *is_w13);
                    let sw = &w_buf[src_r * k..(src_r + 1) * k];
                    let ss = &s_buf[(src_r / row_div) * k_blk..(src_r / row_div + 1) * k_blk];
                    let dst = &mut out_f32[dst_r * k..(dst_r + 1) * k];
                    for (blk, &eb) in ss.iter().enumerate() {
                        let base = blk * 32;
                        for j in 0..32 {
                            let v = mxfp8_value(sw[base + j], eb);
                            if !v.is_finite() {
                                return Err(unsup(format!("tensor {weight_name:?} non-finite MXFP8 element")));
                            }
                            dst[base + j] = v;
                        }
                    }
                }
                encode_f32_into(&out_f32, pt.ty, &pt.name, &mut enc)?;
                w.write_tensor_chunk(&enc)?;
            }
            w.end_tensor()
        }
    }
}
