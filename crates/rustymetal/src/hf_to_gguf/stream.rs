//! Bounded `<= 64 MiB` zero-`mmap` slab streaming for [`super::Conversion`].
//!
//! Every `TensorSource` variant streams ascending output rows via [`DiskSafeTensors::read_range_into`],
//! checks raw finiteness (`check_raw_finite_at`), drops conversion/permutation scratch BEFORE
//! invoking the consumer callback `visit`, and enforces [`SLAB_BUDGET_BYTES`] across both 2-D and
//! 3-D tensors.

use super::hybrid_moe::TensorSource;
use super::tensors::{decode_finite_f32, encode_dense, materialize_tensor, same_dtype, tiled_of};
use super::{HfArch, PlannedTensor, ferr, unsup};
use crate::gguf::GgmlType;
use crate::gguf_write::{SLAB_BUDGET_BYTES, check_interrupt, slab_budget_exceeded, slab_rows_for_budget};
use crate::linear::LinearAttnConfig;
use crate::safetensors::DiskSafeTensors;
use crate::{Error, Result};

fn src_elem_size(dtype: &str, name: &str) -> Result<usize> {
    match dtype {
        "F16" | "BF16" => Ok(2),
        "F32" => Ok(4),
        other => Err(unsup(format!("tensor {name:?} has dtype {other}"))),
    }
}

fn dst_elem_size(ty: GgmlType) -> Result<usize> {
    match ty {
        GgmlType::F16 | GgmlType::BF16 => Ok(2),
        GgmlType::F32 => Ok(4),
        other => Err(unsup(format!("non-float conversion output type {}", other.name()))),
    }
}

/// `0-ULP` finiteness check on raw little-endian bytes (`BF16`/`F16`/`F32`).
pub(super) fn check_raw_finite_at(raw: &[u8], dtype: &str, hf_name: &str, base_idx: usize) -> Result<()> {
    match dtype {
        "BF16" => {
            for (idx, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7f80) == 0x7f80 {
                    return Err(Error::Unsupported(format!(
                        "HF conversion: tensor {hf_name:?} has a non-finite value at {}",
                        base_idx + idx
                    )));
                }
            }
        }
        "F16" => {
            for (idx, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7c00) == 0x7c00 {
                    return Err(Error::Unsupported(format!(
                        "HF conversion: tensor {hf_name:?} has a non-finite value at {}",
                        base_idx + idx
                    )));
                }
            }
        }
        "F32" => {
            for (idx, b) in raw.as_chunks::<4>().0.iter().enumerate() {
                if !f32::from_le_bytes(*b).is_finite() {
                    return Err(Error::Unsupported(format!(
                        "HF conversion: tensor {hf_name:?} has a non-finite value at {}",
                        base_idx + idx
                    )));
                }
            }
        }
        other => return Err(unsup(format!("tensor {hf_name:?} has dtype {other}"))),
    }
    Ok(())
}

fn cast_row_bytes(raw: &[u8], src_dtype: &str, dst_ty: GgmlType, hf_name: &str, first_elem: usize) -> Result<Vec<u8>> {
    let vals = decode_finite_f32(raw, src_dtype, hf_name, first_elem)?;
    encode_dense(&vals, dst_ty, hf_name)
}

/// Stream contiguous rows `[first_row .. first_row + row_count)` of tensor `hf_name` in slabs of
/// at most `slab_rows` rows, keeping producer memory `<= SLAB_BUDGET_BYTES` and dropping cast
/// scratch BEFORE calling `visit`.
#[allow(clippy::too_many_arguments)]
fn read_rows(
    st: &DiskSafeTensors,
    hf_name: &str,
    out_name: &str,
    cols: usize,
    first_row: usize,
    row_count: usize,
    dst_ty: GgmlType,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let info = st.info(hf_name).ok_or_else(|| ferr(format!("missing tensor {hf_name:?}")))?;
    let src_es = src_elem_size(&info.dtype, hf_name)?;
    let dst_es = dst_elem_size(dst_ty)?;
    let src_row = cols.checked_mul(src_es).ok_or_else(|| ferr("row byte size overflow"))?;
    let dst_row = cols.checked_mul(dst_es).ok_or_else(|| ferr("row byte size overflow"))?;
    let same = same_dtype(&info.dtype, dst_ty);
    let prod_row_budget = if same {
        src_row as u128
    } else {
        (src_row as u128)
            .saturating_add((cols as u128).saturating_mul(4))
            .saturating_add(dst_row as u128)
    };
    let max_rows = slab_rows_for_budget(out_name, prod_row_budget, 1, row_count)?.min(slab_rows);
    if row_count == 0 {
        return Ok(());
    }
    let mut raw_buf = vec![0u8; max_rows * src_row];
    for off in (0..row_count).step_by(max_rows) {
        check_interrupt()?;
        let n = max_rows.min(row_count - off);
        let start_elem = (first_row + off) * cols;
        let rel_begin = start_elem * src_es;
        let nbytes = n * src_row;
        let slice = &mut raw_buf[..nbytes];
        st.read_range_into(hf_name, rel_begin, slice)?;
        if same {
            check_raw_finite_at(slice, &info.dtype, hf_name, start_elem)?;
            visit(slice)?;
        } else {
            let out_buf = cast_row_bytes(slice, &info.dtype, dst_ty, hf_name, start_elem)?;
            // Do not keep raw_buf larger than needed? For bounded cast, raw_buf is reused; drop
            // before visit ONLY if raw_buf + out_buf + consumer could exceed budget — drop raw_buf
            // across visit to uphold the 1x live producer buffer invariant!
            drop(raw_buf);
            visit(&out_buf)?;
            drop(out_buf);
            raw_buf = if off + n < row_count {
                vec![0u8; max_rows.min(row_count - off - n) * src_row]
            } else {
                Vec::new()
            };
        }
    }
    Ok(())
}

/// Permute one single head of `hd` rows (each `rb` bytes) in-place using `head_tmp` (`hd * rb`).
fn permute_one_head_in_place(head_slice: &mut [u8], head_tmp: &mut [u8], hd: usize, rb: usize) {
    let half = hd / 2;
    for i in 0..half {
        for j in 0..2 {
            let dst = 2 * i + j;
            let src = j * half + i;
            head_tmp[dst * rb..(dst + 1) * rb]
                .copy_from_slice(&head_slice[src * rb..(src + 1) * rb]);
        }
    }
    head_slice.copy_from_slice(head_tmp);
}

/// Stream 2-D Llama Q/K weights in head-aligned slabs (`k_heads * hd` rows), permuting each head
/// in-place via one `hd`-row scratch buffer that is dropped BEFORE calling `visit`.
#[allow(clippy::too_many_arguments)]
fn read_rows_permuted(
    st: &DiskSafeTensors,
    hf_name: &str,
    out_name: &str,
    cols: usize,
    rows: usize,
    heads: usize,
    dst_ty: GgmlType,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    if heads == 0 || rows == 0 || cols == 0 || !rows.is_multiple_of(2 * heads) {
        return Err(ferr(format!("cannot permute [{rows}, {cols}] as {heads} heads")));
    }
    let hd = rows / heads;
    let info = st.info(hf_name).ok_or_else(|| ferr(format!("missing tensor {hf_name:?}")))?;
    let src_es = src_elem_size(&info.dtype, hf_name)?;
    let dst_es = dst_elem_size(dst_ty)?;
    let src_row = cols.checked_mul(src_es).ok_or_else(|| ferr("row byte size overflow"))?;
    let dst_row = cols.checked_mul(dst_es).ok_or_else(|| ferr("row byte size overflow"))?;
    let same = same_dtype(&info.dtype, dst_ty);

    let head_dst = (hd as u128).saturating_mul(dst_row as u128);
    let cast_row = (src_row as u128)
        .saturating_add((cols as u128).saturating_mul(4))
        .saturating_add(dst_row as u128);
    let min_peak = if same {
        head_dst.saturating_mul(2)
    } else {
        head_dst.saturating_mul(2).max((hd as u128).saturating_mul(cast_row))
    };
    if min_peak > SLAB_BUDGET_BYTES as u128 {
        return Err(slab_budget_exceeded(out_name, min_peak));
    }

    let max_heads_perm = ((SLAB_BUDGET_BYTES as u128 - head_dst) / head_dst).max(1) as usize;
    let max_heads_cast = if same {
        max_heads_perm
    } else {
        ((SLAB_BUDGET_BYTES as u128) / (hd as u128).saturating_mul(cast_row)).max(1) as usize
    };
    let req_heads = (slab_rows / hd).max(1);
    let step_heads = req_heads.min(max_heads_perm).min(max_heads_cast).min(heads);

    let mut h0 = 0usize;
    while h0 < heads {
        check_interrupt()?;
        let take_heads = step_heads.min(heads - h0);
        let n_rows = take_heads * hd;
        let first_row = h0 * hd;
        let start_elem = first_row * cols;
        let mut raw_buf = vec![0u8; n_rows * src_row];
        st.read_range_into(hf_name, start_elem * src_es, &mut raw_buf)?;
        let mut buf = if same {
            check_raw_finite_at(&raw_buf, &info.dtype, hf_name, start_elem)?;
            raw_buf
        } else {
            let out_buf = cast_row_bytes(&raw_buf, &info.dtype, dst_ty, hf_name, start_elem)?;
            drop(raw_buf);
            out_buf
        };
        let mut head_tmp = vec![0u8; hd * dst_row];
        for h in 0..take_heads {
            let lo = h * hd * dst_row;
            let hi = lo + hd * dst_row;
            permute_one_head_in_place(&mut buf[lo..hi], &mut head_tmp, hd, dst_row);
        }
        drop(head_tmp);
        visit(&buf)?;
        h0 += take_heads;
    }
    Ok(())
}

/// Inverse of `tiled_of(h, cfg) = (h % r) * Hk + h / r` on `0..Hv`.
#[inline]
fn inv_tiled_of(dst_h: usize, cfg: &LinearAttnConfig) -> usize {
    let r = cfg.num_v_heads / cfg.num_k_heads;
    (dst_h % cfg.num_k_heads) * r + dst_h / cfg.num_k_heads
}

/// Encode `f32` values directly into `dst` (matching [`encode_dense`] op-for-op, zero temp `Vec`).
fn encode_dense_into(x: &[f32], ty: GgmlType, name: &str, base_idx: usize, dst: &mut [u8]) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            for (&v, slot) in x.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                *slot = v.to_le_bytes();
            }
        }
        GgmlType::F16 => {
            for (i, (&v, slot)) in x.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()).enumerate() {
                let h = reference::fp::f32_to_f16(v);
                if (h & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} element {} ({v:e}) overflows F16", base_idx + i)));
                }
                *slot = h.to_le_bytes();
            }
        }
        _ => {
            for (&v, slot) in x.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                *slot = reference::fp::f32_to_bf16(v).to_le_bytes();
            }
        }
    }
    Ok(())
}

/// Simultaneous per-row live byte budget for `SsmOut` (zero `row_tmp`; scratch dropped before `visit`).
fn ssm_out_row_budget(cols: usize, src_es: usize, dst_es: usize, same: bool, same_heads: bool) -> u128 {
    let src_row = (cols as u128).saturating_mul(src_es as u128);
    let dst_row = (cols as u128).saturating_mul(dst_es as u128);
    if same {
        if same_heads { src_row } else { src_row.saturating_add(dst_row) }
    } else {
        (cols as u128).saturating_mul(4).saturating_add(src_row.max(dst_row))
    }
}

/// Stream `SsmOut` (`tile_cols_f32` is strictly row-independent) in bounded row slabs with zero
/// `row_tmp` scratch and all intermediate buffers dropped before calling `visit`.
fn visit_ssm_out(
    st: &DiskSafeTensors,
    hf_name: &str,
    pt: &PlannedTensor,
    cfg: &LinearAttnConfig,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let info = st.info(hf_name).ok_or_else(|| ferr(format!("missing tensor {hf_name:?}")))?;
    let cols = cfg.num_v_heads * cfg.v_head_dim;
    let rows = pt.dims[1];
    let src_es = src_elem_size(&info.dtype, hf_name)?;
    let dst_es = dst_elem_size(pt.ty)?;
    let src_row = cols.checked_mul(src_es).ok_or_else(|| ferr("row byte size overflow"))?;
    let dst_row = cols.checked_mul(dst_es).ok_or_else(|| ferr("row byte size overflow"))?;
    let same = same_dtype(&info.dtype, pt.ty);
    let same_heads = cfg.num_k_heads == cfg.num_v_heads;
    let prod_row_budget = ssm_out_row_budget(cols, src_es, dst_es, same, same_heads);
    let step = slab_rows_for_budget(&pt.name, prod_row_budget, 1, rows)?.min(slab_rows);
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let hd = cfg.v_head_dim;
    let hd_src = hd * src_es;
    let hd_dst = hd * dst_es;

    for r0 in (0..rows).step_by(step) {
        check_interrupt()?;
        let n = step.min(rows - r0);
        let mut raw = vec![0u8; n * src_row];
        st.read_range_into(hf_name, r0 * src_row, &mut raw)?;
        if same {
            check_raw_finite_at(&raw, &info.dtype, hf_name, r0 * cols)?;
            if same_heads {
                visit(&raw)?;
            } else {
                let mut out = vec![0u8; n * dst_row];
                for r in 0..n {
                    let row_in = &raw[r * src_row..(r + 1) * src_row];
                    let row_out = &mut out[r * dst_row..(r + 1) * dst_row];
                    for h in 0..cfg.num_v_heads {
                        let dst_h = tiled_of(h, cfg);
                        row_out[dst_h * hd_dst..(dst_h + 1) * hd_dst]
                            .copy_from_slice(&row_in[h * hd_src..(h + 1) * hd_src]);
                    }
                }
                drop(raw);
                visit(&out)?;
            }
        } else {
            let vals = decode_finite_f32(&raw, &info.dtype, hf_name, r0 * cols)?;
            drop(raw);
            let mut out = vec![0u8; n * dst_row];
            for r in 0..n {
                for h in 0..cfg.num_v_heads {
                    let dst_h = if same_heads { h } else { tiled_of(h, cfg) };
                    let src_off = r * cols + h * hd;
                    let dst_off = r * cols + dst_h * hd;
                    encode_dense_into(
                        &vals[src_off..src_off + hd],
                        pt.ty,
                        hf_name,
                        (r0 + r) * cols + dst_h * hd,
                        &mut out[dst_off * dst_es..(dst_off + hd) * dst_es],
                    )?;
                }
            }
            drop(vals);
            visit(&out)?;
        }
    }
    Ok(())
}

/// Stream one component of `SsmStacked` in ascending output-row order using `inv_tiled_of`.
#[allow(clippy::too_many_arguments)]
fn visit_ssm_tiled_part(
    st: &DiskSafeTensors,
    hf_name: &str,
    out_name: &str,
    cols: usize,
    start_row: usize,
    hd: usize,
    cfg: &LinearAttnConfig,
    dst_ty: GgmlType,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let info = st.info(hf_name).ok_or_else(|| ferr(format!("missing tensor {hf_name:?}")))?;
    let total_rows = info.shape.first().copied().unwrap_or(0);
    let src_es = src_elem_size(&info.dtype, hf_name)?;
    let dst_es = dst_elem_size(dst_ty)?;
    let src_row = cols * src_es;
    let dst_row = cols * dst_es;
    let prod_row_budget = (src_row as u128)
        .saturating_add((cols as u128).saturating_mul(4))
        .saturating_add(dst_row as u128);
    let step = slab_rows_for_budget(out_name, prod_row_budget, 1, total_rows)?.min(slab_rows);

    let tiled_rows = cfg.num_v_heads * hd;
    let tiled_end = start_row + tiled_rows;
    let map_src_row = |dst_r: usize| -> usize {
        if cfg.num_k_heads == cfg.num_v_heads || dst_r < start_row || dst_r >= tiled_end {
            dst_r
        } else {
            let rel = dst_r - start_row;
            let dst_h = rel / hd;
            let d = rel % hd;
            start_row + inv_tiled_of(dst_h, cfg) * hd + d
        }
    };

    for r0 in (0..total_rows).step_by(step) {
        check_interrupt()?;
        let n = step.min(total_rows - r0);
        let mut raw = vec![0u8; n * src_row];
        let mut i = 0usize;
        while i < n {
            let s0 = map_src_row(r0 + i);
            let mut run = 1usize;
            while i + run < n && map_src_row(r0 + i + run) == s0 + run {
                run += 1;
            }
            let slice = &mut raw[i * src_row..(i + run) * src_row];
            st.read_range_into(hf_name, s0 * src_row, slice)?;
            check_raw_finite_at(slice, &info.dtype, hf_name, s0 * cols)?;
            i += run;
        }
        let out = if same_dtype(&info.dtype, dst_ty) {
            raw
        } else {
            let vals = decode_finite_f32(&raw, &info.dtype, hf_name, 0)?;
            drop(raw);
            encode_dense(&vals, dst_ty, out_name)?
        };
        visit(&out)?;
    }
    Ok(())
}

/// Stream `KvB` (`value = true`: contiguous slice per head; `value = false`: `[nope, c] -> [c, nope]`).
#[allow(clippy::too_many_arguments)]
fn visit_kv_b(
    st: &DiskSafeTensors,
    hf_name: &str,
    pt: &PlannedTensor,
    heads: usize,
    nope: usize,
    v: usize,
    c: usize,
    value: bool,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let info = st.info(hf_name).ok_or_else(|| ferr(format!("missing tensor {hf_name:?}")))?;
    let per = nope + v;
    let src_es = src_elem_size(&info.dtype, hf_name)?;
    let dst_es = dst_elem_size(pt.ty)?;
    if info.end - info.begin != heads * per * c * src_es {
        return Err(ferr(format!(
            "tensor {hf_name:?}: unexpected element count {}",
            (info.end - info.begin) / src_es
        )));
    }
    if value {
        for h in 0..heads {
            read_rows(st, hf_name, &pt.name, c, h * per + nope, v, pt.ty, slab_rows, visit)?;
        }
        return Ok(());
    }
    // `value == false`: output per head is [c, nope] (rows = c, row_len = nope).
    let out_row_budget = (nope as u128)
        .saturating_mul((src_es + 4 + dst_es) as u128);
    let max_c_rows = slab_rows_for_budget(&pt.name, out_row_budget, 1, c)?.min(slab_rows);
    let full_head_bytes = (nope as u128)
        .saturating_mul(c as u128)
        .saturating_mul((src_es + 4 + dst_es) as u128);
    for h in 0..heads {
        check_interrupt()?;
        let base_row = h * per;
        if full_head_bytes <= SLAB_BUDGET_BYTES as u128 {
            let mut raw = vec![0u8; nope * c * src_es];
            st.read_range_into(hf_name, base_row * c * src_es, &mut raw)?;
            let x = decode_finite_f32(&raw, &info.dtype, hf_name, base_row * c)?;
            drop(raw);
            let mut trans = Vec::with_capacity(nope * c);
            for j in 0..c {
                trans.extend((0..nope).map(|r| x[r * c + j]));
            }
            drop(x);
            let out = encode_dense(&trans, pt.ty, hf_name)?;
            drop(trans);
            let dst_row = nope * dst_es;
            for chunk in out.chunks(max_c_rows * dst_row) {
                visit(chunk)?;
            }
        } else {
            // Column-strip fallback when a single [nope, c] head exceeds 64 MiB.
            for j0 in (0..c).step_by(max_c_rows) {
                check_interrupt()?;
                let strip = max_c_rows.min(c - j0);
                let mut trans = vec![0.0f32; strip * nope];
                let mut row_strip = vec![0u8; strip * src_es];
                for r in 0..nope {
                    let elem_off = (base_row + r) * c + j0;
                    st.read_range_into(hf_name, elem_off * src_es, &mut row_strip)?;
                    let vals = decode_finite_f32(&row_strip, &info.dtype, hf_name, elem_off)?;
                    for j in 0..strip {
                        trans[j * nope + r] = vals[j];
                    }
                }
                drop(row_strip);
                let out = encode_dense(&trans, pt.ty, hf_name)?;
                drop(trans);
                visit(&out)?;
            }
        }
    }
    Ok(())
}

/// Stream any [`super::Conversion`] tensor in bounded `<= 64 MiB` ascending-row slabs.
#[allow(clippy::too_many_arguments)]
pub(super) fn visit_tensor_slabs(
    shards: &[DiskSafeTensors],
    arch: HfArch,
    heads: usize,
    kv_heads: usize,
    linear: Option<&LinearAttnConfig>,
    pt: &PlannedTensor,
    source: &TensorSource,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    if slab_rows == 0 {
        return Err(Error::InvalidArgument("quantize: empty tensor slab".into()));
    }
    match source {
        TensorSource::Direct { shard, hf_name } => {
            let st = &shards[*shard];
            if arch == HfArch::Llama && pt.dims.len() == 2 {
                let h_opt = if pt.name.ends_with("attn_q.weight") {
                    Some(heads)
                } else if pt.name.ends_with("attn_k.weight") {
                    Some(kv_heads)
                } else {
                    None
                };
                if let Some(h) = h_opt {
                    return read_rows_permuted(
                        st, hf_name, &pt.name, pt.dims[0], pt.dims[1], h, pt.ty, slab_rows, visit,
                    );
                }
            }
            if pt.dims.len() >= 2 {
                let cols = pt.dims[0];
                let total_rows: usize = pt.dims[1..].iter().copied().product();
                return read_rows(st, hf_name, &pt.name, cols, 0, total_rows, pt.ty, slab_rows, visit);
            }
            visit(&materialize_tensor(shards, arch, heads, kv_heads, linear, pt, source)?)
        }
        TensorSource::ExpertStack2D { experts, rows, cols } => {
            for (shard, name) in experts {
                read_rows(&shards[*shard], name, &pt.name, *cols, 0, *rows, pt.ty, slab_rows, visit)?;
            }
            Ok(())
        }
        TensorSource::ExpertSlice3D {
            shard,
            hf_name,
            num_experts,
            total_rows,
            row_start,
            row_end,
            cols,
        } => {
            let st = &shards[*shard];
            let slice_rows = row_end - row_start;
            for plane in 0..*num_experts {
                read_rows(
                    st,
                    hf_name,
                    &pt.name,
                    *cols,
                    plane * total_rows + row_start,
                    slice_rows,
                    pt.ty,
                    slab_rows,
                    visit,
                )?;
            }
            Ok(())
        }
        TensorSource::SsmOut { shard, hf_name } => {
            let cfg = linear.ok_or_else(|| ferr("SsmOut without linear config"))?;
            visit_ssm_out(&shards[*shard], hf_name, pt, cfg, slab_rows, visit)
        }
        TensorSource::SsmStacked { a, b, qkv_gate } => {
            let cfg = linear.ok_or_else(|| ferr("SsmStacked without linear config"))?;
            let cols = pt.dims[0];
            if *qkv_gate {
                let qk = 2 * cfg.num_k_heads * cfg.k_head_dim;
                visit_ssm_tiled_part(&shards[a.0], &a.1, &pt.name, cols, qk, cfg.v_head_dim, cfg, pt.ty, slab_rows, visit)?;
                visit_ssm_tiled_part(&shards[b.0], &b.1, &pt.name, cols, 0, cfg.v_head_dim, cfg, pt.ty, slab_rows, visit)
            } else {
                visit_ssm_tiled_part(&shards[a.0], &a.1, &pt.name, cols, 0, 1, cfg, pt.ty, slab_rows, visit)?;
                visit_ssm_tiled_part(&shards[b.0], &b.1, &pt.name, cols, 0, 1, cfg, pt.ty, slab_rows, visit)
            }
        }
        TensorSource::KvB { shard, hf_name, heads, nope, v, c, value } => {
            visit_kv_b(&shards[*shard], hf_name, pt, *heads, *nope, *v, *c, *value, slab_rows, visit)
        }
        TensorSource::Generated { .. }
        | TensorSource::ZeroCentredNorm { .. }
        | TensorSource::Squeeze1DF32 { .. }
        | TensorSource::SsmVector { .. }
        | TensorSource::SsmConv1d { .. } => {
            visit(&materialize_tensor(shards, arch, heads, kv_heads, linear, pt, source)?)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::safetensors::encode_raw_safetensors;

    #[test]
    fn read_rows_permuted_rejects_zero_dims() {
        let p = crate::tmp_path::TmpPath::new("rmx_stream_zero", "safetensors");
        let bytes = encode_raw_safetensors(
            &[
                ("q_zero_rows", "BF16", &[0, 64], &[]),
                ("q_zero_cols", "BF16", &[64, 0], &[]),
            ],
            &[],
        )
        .unwrap();
        std::fs::write(&p, bytes).unwrap();
        let st = DiskSafeTensors::open(&p).unwrap();

        let err_r = read_rows_permuted(
            &st, "q_zero_rows", "blk.0.attn_q.weight", 64, 0, 4, GgmlType::BF16, 64, &mut |_| Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err_r, Error::Format(_)), "expected Format error, got {err_r:?}");

        let err_c = read_rows_permuted(
            &st, "q_zero_cols", "blk.0.attn_q.weight", 0, 64, 4, GgmlType::BF16, 64, &mut |_| Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err_c, Error::Format(_)), "expected Format error, got {err_c:?}");
    }

    #[test]
    fn ssm_out_unequal_heads_wide_single_row_budget_and_parity() {
        // Unequal heads: num_k_heads = 2, num_v_heads = 4 -> tiled_of([0,1,2,3]) = [0,2,1,3].
        // Wide single row: cols = 8_388_608 (16 MiB BF16 row). Previously raw + vals + row_tmp hit
        // 80 MiB (> 64 MiB); now BF16->BF16 peaks at 32 MiB (16 MiB during visit) and BF16->F16
        // peaks at 48 MiB (16 MiB during visit) with zero row_tmp!
        let hd = 2_097_152usize;
        let cols = 4 * hd; // 8_388_608
        let cfg = LinearAttnConfig {
            num_k_heads: 2,
            k_head_dim: hd,
            num_v_heads: 4,
            v_head_dim: hd,
            conv_kernel: 4,
        };
        assert_eq!(ssm_out_row_budget(cols, 2, 2, true, false), 32 * 1024 * 1024);
        assert_eq!(ssm_out_row_budget(cols, 2, 2, false, false), 48 * 1024 * 1024);
        assert!(ssm_out_row_budget(cols, 2, 2, true, false) <= SLAB_BUDGET_BYTES as u128);
        assert!(ssm_out_row_budget(cols, 2, 2, false, false) <= SLAB_BUDGET_BYTES as u128);

        // Build 16 MiB single-row BF16 fixture with distinct per-head patterns so any tiling bug fails.
        let mut raw = vec![0u8; cols * 2];
        let head_bf16: [u16; 4] = [
            reference::fp::f32_to_bf16(0.5),
            reference::fp::f32_to_bf16(-1.25),
            reference::fp::f32_to_bf16(2.75),
            reference::fp::f32_to_bf16(-3.5),
        ];
        for (h, &bf) in head_bf16.iter().enumerate() {
            let lo = h * hd * 2;
            let bytes = bf.to_le_bytes();
            for chunk in raw[lo..lo + hd * 2].as_chunks_mut::<2>().0 {
                *chunk = bytes;
            }
            // Unique edge elements at head start and end to verify exact head boundaries.
            let first_tag = reference::fp::f32_to_bf16((h + 1) as f32 * 0.125).to_le_bytes();
            let last_tag = reference::fp::f32_to_bf16(-((h + 1) as f32) * 0.25).to_le_bytes();
            raw[lo..lo + 2].copy_from_slice(&first_tag);
            raw[lo + hd * 2 - 2..lo + hd * 2].copy_from_slice(&last_tag);
        }
        let p = crate::tmp_path::TmpPath::new("rmx_ssm_out_wide", "safetensors");
        let st_bytes = encode_raw_safetensors(&[("ssm_out", "BF16", &[1, cols], &raw)], &[]).unwrap();
        std::fs::write(&p, st_bytes).unwrap();
        let st = DiskSafeTensors::open(&p).unwrap();

        // 1. BF16 -> BF16 (same_dtype, unequal heads): 32 MiB transform peak, 0-ULP head parity.
        let pt_bf = PlannedTensor {
            hf_name: "ssm_out".into(),
            name: "blk.0.ssm_out.weight".into(),
            dims: vec![cols, 1],
            src_dtype: "BF16".into(),
            ty: GgmlType::BF16,
        };
        let mut got_bf = Vec::new();
        visit_ssm_out(&st, "ssm_out", &pt_bf, &cfg, 1, &mut |s| {
            assert_eq!(s.len(), cols * 2);
            got_bf.extend_from_slice(s);
            Ok(())
        })
        .unwrap();
        let mut want_bf = vec![0u8; cols * 2];
        for h in 0..4 {
            let dh = tiled_of(h, &cfg);
            want_bf[dh * hd * 2..(dh + 1) * hd * 2]
                .copy_from_slice(&raw[h * hd * 2..(h + 1) * hd * 2]);
        }
        assert_eq!(got_bf, want_bf, "BF16->BF16 wide SsmOut parity mismatch");
        drop(got_bf);

        // 2. BF16 -> F16 (!same_dtype, unequal heads): 48 MiB decode/encode peak, 0-ULP parity.
        let pt_f16 = PlannedTensor { ty: GgmlType::F16, ..pt_bf.clone() };
        let mut got_f16 = Vec::new();
        visit_ssm_out(&st, "ssm_out", &pt_f16, &cfg, 1, &mut |s| {
            assert_eq!(s.len(), cols * 2);
            got_f16.extend_from_slice(s);
            Ok(())
        })
        .unwrap();
        // Check every tiled head's start, middle, and end against bf16->f32->f16 oracle.
        for h in 0..4 {
            let dh = tiled_of(h, &cfg);
            for pos in [0usize, 1, hd / 2, hd - 2, hd - 1] {
                let src_i = (h * hd + pos) * 2;
                let dst_i = (dh * hd + pos) * 2;
                let v = reference::fp::bf16_to_f32(u16::from_le_bytes([raw[src_i], raw[src_i + 1]]));
                let want = reference::fp::f32_to_f16(v).to_le_bytes();
                assert_eq!(&got_f16[dst_i..dst_i + 2], &want, "BF16->F16 mismatch head {h} pos {pos}");
            }
        }

        // 3. Oversized BF16 -> BF16 unequal-head SsmOut (`cols = 16_777_220`, 67_108_880 B > 64 MiB) refused!
        let over_cfg = LinearAttnConfig {
            num_k_heads: 2,
            k_head_dim: 4_194_305,
            num_v_heads: 4,
            v_head_dim: 4_194_305,
            conv_kernel: 4,
        };
        let err = visit_ssm_out(&st, "ssm_out", &pt_bf, &over_cfg, 1, &mut |_| Ok(())).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported("quantize: row of 67108880 bytes exceeds 64 MiB slab budget for \"blk.0.ssm_out.weight\"".into())
        );
    }
}
