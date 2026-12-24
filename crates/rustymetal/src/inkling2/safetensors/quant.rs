//! Quantization helpers for Inkling 2 Hugging Face safetensors (`docs/FP_CONTRACT_INKLING2.md` §8):
//! - `hf_quant_config.json` parsing (`NVFP4` / `MXFP8` / `Float`)
//! - `NVFP4` plane repacking (`GgufWeight::from_nvfp4_planes`) + optional selective `BF16` upcast
//! - `MXFP8` (`F8_E4M3` + OCP `ue8m0` `2^(e-127)`, two-step `e < 2` DAZ-safe) -> `BF16` `Experts::Dense`
//! - Residency estimator & `effective_wired_limit()` check

use crate::alloc::Storage;
use crate::json::{self, Json};
use crate::moe::Experts;
use crate::nn::{Config, Weights};
use crate::{Array, Device, Dtype, Error, GgufWeight, Result};
use kernels::metal::HostMem;
use reference::gguf::{KVALUES_MXFP4, nvfp4_value};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Parameterized per-layer options for HF Inkling 2 loading (`approved-spec.md` §2.2).
/// Default keeps `NVFP4` layers packed and dequantizes `MXFP8` layers to `BF16` `Experts::Dense`;
/// populating `upcast_down_layers` selectively upcasts targeted layers' `down_exps` to `BF16`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Inkling2HfLoadOptions {
    pub upcast_down_layers: HashSet<usize>,
}

/// Per-tensor quantization mode parsed from `hf_quant_config.json` or inferred from tensor dtypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HfQuantSpec {
    Float,
    Nvfp4,
    Mxfp8,
}

/// OCP `MXFP8` dequantization (`docs/FP_CONTRACT_INKLING2.md` §8):
/// `f8_e4m3_to_f32(q) * 2^(e - 127)` for `e < 0xff`, with two-step exact scaling for `e < 2`
/// so subnormal `2^-127` never flushes to zero under DAZ before multiplying a large `q`.
#[inline]
pub(crate) fn mxfp8_value(q: u8, e: u8) -> f32 {
    let qf = reference::fp::f8_e4m3_to_f32(q);
    if e < 2 {
        let step1 = reference::ops::mul(qf, f32::from_bits(63 << 23));
        reference::ops::mul(step1, f32::from_bits((u32::from(e) + 64) << 23))
    } else {
        reference::ops::mul(qf, f32::from_bits(u32::from(e) << 23))
    }
}

/// Validate an F32 NVFP4 scale (`amax`, `outer_scale_denominator`, or `amax / denom`).
#[inline]
pub(crate) fn check_nvfp4_f32_scale(name: &str, val: f32) -> Result<f32> {
    if !val.is_finite() || val <= 0.0 {
        return Err(Error::Format(format!(
            "inkling2 hf: NVFP4 scale {name:?} non-finite or <=0 ({val})"
        )));
    }
    Ok(val)
}

/// Validate and compute one NVFP4 per-16-weight scale word (`0.5 * f8_e4m3_to_f32(d) * s_outer`).
#[inline]
pub(crate) fn nvfp4_block_scale_bits(scale_name: &str, d: u8, s_outer: f32) -> Result<u32> {
    if d == 0x7f || d == 0xff || (d & 0x80) != 0 {
        let val = reference::fp::f8_e4m3_to_f32(d);
        return Err(Error::Format(format!(
            "inkling2 hf: NVFP4 scale {scale_name:?} non-finite or <=0 ({val})"
        )));
    }
    let half_d = reference::ops::mul(0.5_f32, reference::fp::f8_e4m3_to_f32(d));
    let blk = reference::ops::mul(half_d, s_outer);
    if !blk.is_finite() || (d != 0 && blk <= 0.0) {
        return Err(Error::Format(format!(
            "inkling2 hf: NVFP4 scale {scale_name:?} non-finite or <=0 ({blk})"
        )));
    }
    Ok(blk.to_bits())
}

/// Validate `MXFP8` scale tensor shape and dtype: accepts `[E, N, K/32]` (`row_div = 1`) or
/// `[E, N/32, K/32]` (`row_div = 32`). Returns `row_div`.
pub(crate) fn validate_mxfp8_scale_shape(
    weight_name: &str,
    dtype: &str,
    shape: &[usize],
    e: usize,
    n: usize,
    k: usize,
) -> Result<usize> {
    let bad = || {
        Error::Format(format!(
            "inkling2 hf: \"{weight_name}\" invalid MXFP8 scale (0xff NaN or non-[32,32] shape)"
        ))
    };
    if dtype != "U8" || k == 0 || !k.is_multiple_of(32) {
        return Err(bad());
    }
    let k_blk = k / 32;
    if shape == [e, n, k_blk] {
        Ok(1)
    } else if n.is_multiple_of(32) && shape == [e, n / 32, k_blk] {
        Ok(32)
    } else {
        Err(bad())
    }
}

/// Map destination row `dst_r in 0..n` to source HF row when `is_w13` de-interleaves
/// `[gate_0, up_0, gate_1, up_1, ...]` into `[gate_0..gate_{im-1}, up_0..up_{im-1}]`.
#[inline]
pub(crate) fn hf_expert_src_row(dst_r: usize, n: usize, is_w13: bool) -> usize {
    if !is_w13 {
        return dst_r;
    }
    let im = n / 2;
    if dst_r < im { 2 * dst_r } else { 2 * (dst_r - im) + 1 }
}

/// Check resident weight footprint against `effective_wired_limit()` (no-op when `limit` is `None`).
pub(crate) fn check_residency_against_limit(est_bytes: u64, limit: Option<u64>) -> Result<()> {
    if let Some(lim) = limit
        && est_bytes > lim
    {
        let gib = (1u64 << 30) as f64;
        return Err(Error::Unsupported(format!(
            "inkling2 hf: estimated resident weight footprint ({:.2} GiB) exceeds effective Metal wired limit ({:.2} GiB)",
            est_bytes as f64 / gib,
            lim as f64 / gib
        )));
    }
    Ok(())
}

/// Parse optional `hf_quant_config.json` parameter groups into a per-tensor [`HfQuantSpec`] map.
pub(crate) fn parse_hf_quant_config(dir: &Path) -> Result<HashMap<String, HfQuantSpec>> {
    let mut map = HashMap::new();
    let path = dir.join("hf_quant_config.json");
    if !path.is_file() {
        return Ok(map);
    }
    let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let root = json::parse_bytes(&bytes)?;
    let Some(groups) = root
        .get("model")
        .and_then(|m| m.get("parameter_groups"))
        .and_then(Json::as_array)
    else {
        return Ok(map);
    };
    for g in groups {
        let cd = g.get("compute_dtype").and_then(Json::as_str).unwrap_or("");
        let wt = g.get("weight_transform").and_then(Json::as_str).unwrap_or("");
        let tensors = g.get("tensors").and_then(Json::as_array).unwrap_or(&[]);
        for tv in tensors {
            let Some(name) = tv.as_str() else { continue };
            if name.starts_with("model.visual.") || name.starts_with("mtp.") {
                continue;
            }
            let spec = match cd {
                "float32" | "bfloat16" | "float16" => HfQuantSpec::Float,
                "nvfp4" => {
                    if let Some(fmt) = g.get("weight_scale_format").and_then(Json::as_str)
                        && fmt != "amax_denominator"
                    {
                        return Err(Error::Unsupported(format!(
                            "inkling2 hf: unsupported quant \"{fmt}\" for \"{name}\""
                        )));
                    }
                    if let Some(bs) = g.get("weight_block_shape").and_then(Json::as_array)
                        && !bs.is_empty()
                    {
                        let dims: Vec<u64> = bs.iter().filter_map(Json::as_u64).collect();
                        if dims != [1, 16] {
                            return Err(Error::Unsupported(format!(
                                "inkling2 hf: unsupported quant \"nvfp4:{dims:?}\" for \"{name}\""
                            )));
                        }
                    }
                    HfQuantSpec::Nvfp4
                }
                "mxfp8" => {
                    if let Some(bs) = g.get("weight_block_shape").and_then(Json::as_array)
                        && !bs.is_empty()
                    {
                        let dims: Vec<u64> = bs.iter().filter_map(Json::as_u64).collect();
                        if dims != [32, 32] && dims != [1, 32] {
                            return Err(Error::Format(format!(
                                "inkling2 hf: \"{name}\" invalid MXFP8 scale (0xff NaN or non-[32,32] shape)"
                            )));
                        }
                    }
                    HfQuantSpec::Mxfp8
                }
                other => {
                    let label = if other.is_empty() { wt } else { other };
                    return Err(Error::Unsupported(format!(
                        "inkling2 hf: unsupported quant \"{label}\" for \"{name}\""
                    )));
                }
            };
            map.insert(name.to_string(), spec);
        }
    }
    Ok(map)
}

pub(super) fn estimate_resident_bytes(
    w: &Weights,
    cfg: &Config,
    prefix: &str,
    quant_map: &HashMap<String, HfQuantSpec>,
    opts: &Inkling2HfLoadOptions,
) -> u64 {
    let mut total = 0u64;
    let Some(moe) = &cfg.moe else { return 0 };
    let (e, d, im) = (moe.num_experts as u64, cfg.hidden_size as u64, moe.moe_intermediate_size as u64);
    for name in w.names() {
        if name.starts_with("model.visual.")
            || name.starts_with("mtp.")
            || name.ends_with("_weight_scale")
            || name.ends_with("_weight_amax")
            || name.ends_with("_weight_outer_scale_denominator")
        {
            continue;
        }
        if let Some(info) = w.file_entry(name) {
            let raw_b = (info.end - info.begin) as u64;
            let spec = quant_map.get(name).copied();
            if spec == Some(HfQuantSpec::Nvfp4) || info.dtype == "U8" {
                let is_w2 = name.ends_with("w2_weight");
                let layer_idx = name
                    .strip_prefix(&format!("{prefix}layers."))
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok());
                if is_w2 && layer_idx.is_some_and(|i| opts.upcast_down_layers.contains(&i)) {
                    total = total.saturating_add(e * d * im * 2);
                } else {
                    total = total.saturating_add(raw_b + raw_b / 2);
                }
            } else if spec == Some(HfQuantSpec::Mxfp8) || info.dtype == "F8_E4M3" {
                total = total.saturating_add(raw_b.saturating_mul(2));
            } else {
                total = total.saturating_add(raw_b);
            }
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_hf_experts(
    w: &Weights,
    seen: &mut HashSet<String>,
    name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    upcast_bf16: bool,
    quant_map: &HashMap<String, HfQuantSpec>,
    act: Dtype,
    detach: bool,
    device: Device,
) -> Result<Experts> {
    let info = w
        .file_entry(name)
        .ok_or_else(|| Error::Format(format!("inkling2 hf: missing expert tensor \"{name}\"")))?;
    let spec = match quant_map.get(name).copied() {
        Some(s) => s,
        None => match info.dtype.as_str() {
            "U8" => HfQuantSpec::Nvfp4,
            "F8_E4M3" => HfQuantSpec::Mxfp8,
            "BF16" | "F16" | "F32" => HfQuantSpec::Float,
            other => {
                return Err(Error::Unsupported(format!(
                    "inkling2 hf: unsupported quant \"{other}\" for \"{name}\""
                )));
            }
        },
    };
    match spec {
        HfQuantSpec::Nvfp4 => load_nvfp4_experts(w, seen, name, e, n, k, is_w13, upcast_bf16, device),
        HfQuantSpec::Mxfp8 => load_mxfp8_experts(w, seen, name, e, n, k, is_w13, device),
        HfQuantSpec::Float => load_float_experts(w, seen, name, e, n, k, is_w13, act, detach),
    }
}

#[allow(clippy::too_many_arguments)]
fn load_float_experts(
    w: &Weights,
    seen: &mut HashSet<String>,
    name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    act: Dtype,
    detach: bool,
) -> Result<Experts> {
    let mut a = super::load_float_array(w, seen, name, &[e, n, k])?;
    if a.dtype() != act {
        a = a.try_astype(act)?;
    }
    if is_w13 {
        let im = n / 2;
        let pair = a.try_reshape(&[e, im, 2, k])?;
        let gate = pair.try_slice(2, 0, 1)?.try_reshape(&[e, im, k])?;
        let up = pair.try_slice(2, 1, 2)?.try_reshape(&[e, im, k])?;
        a = Array::try_concatenate(&[&gate, &up], 1)?.try_contiguous()?;
    }
    Ok(Experts::Dense { w: super::detach_array(a, detach)? })
}

#[allow(clippy::too_many_arguments)]
fn load_nvfp4_experts(
    w: &Weights,
    seen: &mut HashSet<String>,
    name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    upcast_bf16: bool,
    device: Device,
) -> Result<Experts> {
    let scale_name = format!("{name}_scale");
    let amax_name = format!("{name}_amax");
    let denom_name = format!("{name}_outer_scale_denominator");
    for comp in [&scale_name, &amax_name, &denom_name] {
        if !w.contains(comp) {
            return Err(Error::Format(format!("inkling2 hf: missing companion quant tensor \"{comp}\"")));
        }
    }
    let w_info = w.file_entry(name).ok_or_else(|| Error::Format(format!("missing safetensors entry {name:?}")))?;
    let sc_info = w.file_entry(&scale_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{scale_name}\"")))?;
    let amax_info = w.file_entry(&amax_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{amax_name}\"")))?;
    let denom_info = w.file_entry(&denom_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{denom_name}\"")))?;

    if k == 0 || !k.is_multiple_of(64) || w_info.dtype != "U8" || w_info.shape != [e, n, k / 2] {
        return Err(Error::Format(format!(
            "inkling2 hf: NVFP4 {name:?} expected U8 [{e}, {n}, {}] (K%64==0), got {} {:?}",
            k / 2, w_info.dtype, w_info.shape
        )));
    }
    if sc_info.dtype != "F8_E4M3" || sc_info.shape != [e, n, k / 16] {
        return Err(Error::Format(format!(
            "inkling2 hf: NVFP4 scale {scale_name:?} expected F8_E4M3 [{e}, {n}, {}], got {} {:?}",
            k / 16, sc_info.dtype, sc_info.shape
        )));
    }
    if amax_info.dtype != "F32" || !(amax_info.shape == [e] || amax_info.shape == [1]) {
        return Err(Error::Format(format!("inkling2 hf: NVFP4 scale {amax_name:?} non-finite or <=0 (bad shape {:?})", amax_info.shape)));
    }
    if denom_info.dtype != "F32" || !(denom_info.shape == [1] || denom_info.shape == [e]) {
        return Err(Error::Format(format!("inkling2 hf: NVFP4 scale {denom_name:?} non-finite or <=0 (bad shape {:?})", denom_info.shape)));
    }

    let amax: Vec<f32> = w
        .raw_file_slice(&amax_name)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| check_nvfp4_f32_scale(&amax_name, f32::from_le_bytes(b)))
        .collect::<Result<_>>()?;
    let denom: Vec<f32> = w
        .raw_file_slice(&denom_name)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| check_nvfp4_f32_scale(&denom_name, f32::from_le_bytes(b)))
        .collect::<Result<_>>()?;
    let mut s_outer = Vec::with_capacity(e);
    for ei in 0..e {
        let a = if amax.len() == 1 { amax[0] } else { amax[ei] };
        let dn = if denom.len() == 1 { denom[0] } else { denom[ei] };
        s_outer.push(check_nvfp4_f32_scale(&amax_name, reference::ops::div(a, dn))?);
    }

    let w_raw = w.raw_file_slice(name)?;
    let sc_raw = w.raw_file_slice(&scale_name)?;
    let result = if upcast_bf16 {
        let n_elems = e.checked_mul(n).and_then(|x| x.checked_mul(k)).ok_or_else(|| Error::Format("NVFP4 upcast overflow".into()))?;
        let n_bytes = n_elems.checked_mul(2).ok_or_else(|| Error::Format("NVFP4 upcast byte overflow".into()))?;
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(n_bytes))?;
        let mut mem = HostMem::zeroed(n_bytes)?;
        fill_nvfp4_bf16(w_raw, sc_raw, &s_outer, &scale_name, e, n, k, is_w13, &mut mem.as_mut_slice::<u16>()[..n_elems])?;
        let arr = Array::from_storage(Arc::new(Storage::from_host_mem(mem)?), Dtype::BF16, &[e, n, k], 0, device)?;
        Ok(Experts::Dense { w: arr })
    } else {
        let (q_row, m_row) = (k / 8, 1 + k / 64);
        let q_elems = e.checked_mul(n).and_then(|x| x.checked_mul(q_row)).ok_or_else(|| Error::Format("NVFP4 qs overflow".into()))?;
        let m_elems = e.checked_mul(n).and_then(|x| x.checked_mul(m_row)).ok_or_else(|| Error::Format("NVFP4 meta overflow".into()))?;
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(q_elems.saturating_mul(4)))?;
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(m_elems.saturating_mul(4)))?;
        let mut qs_mem = HostMem::zeroed(q_elems * 4)?;
        let mut meta_mem = HostMem::zeroed(m_elems * 4)?;
        repack_nvfp4_planes(
            w_raw,
            sc_raw,
            &s_outer,
            &scale_name,
            e,
            n,
            k,
            is_w13,
            &mut qs_mem.as_mut_slice::<u32>()[..q_elems],
            &mut meta_mem.as_mut_slice::<u32>()[..m_elems],
        )?;
        let qs = Array::from_storage(Arc::new(Storage::from_host_mem(qs_mem)?), Dtype::U32, &[e * n, q_row], 0, device)?;
        let meta = Array::from_storage(Arc::new(Storage::from_host_mem(meta_mem)?), Dtype::U32, &[e * n, m_row], 0, device)?;
        Ok(Experts::Gguf { w: GgufWeight::from_nvfp4_planes(vec![e, n, k], qs, meta)? })
    };

    for t in [name, &scale_name, &amax_name, &denom_name] {
        seen.insert(t.to_string());
        w.release_tensor_bytes(t);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn repack_nvfp4_planes(
    w_raw: &[u8],
    sc_raw: &[u8],
    s_outer: &[f32],
    scale_name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    qs_out: &mut [u32],
    meta_out: &mut [u32],
) -> Result<()> {
    let (q_row, sc_row, m_row, w_row_bytes) = (k / 8, k / 16, 1 + k / 64, k / 2);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16).min(e.max(1));
    let exps_per = e.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let (mut rem_q, mut rem_m) = (qs_out, meta_out);
        let mut e0 = 0usize;
        while e0 < e {
            let cnt = exps_per.min(e - e0);
            let (cq, rq) = rem_q.split_at_mut(cnt * n * q_row);
            let (cm, rm) = rem_m.split_at_mut(cnt * n * m_row);
            (rem_q, rem_m) = (rq, rm);
            let start = e0;
            e0 += cnt;
            handles.push(s.spawn(move || -> Result<()> {
                for local_e in 0..cnt {
                    let ei = start + local_e;
                    let so = s_outer[ei];
                    for dst_r in 0..n {
                        let src_r = hf_expert_src_row(dst_r, n, is_w13);
                        let sw = &w_raw[(ei * n + src_r) * w_row_bytes..(ei * n + src_r + 1) * w_row_bytes];
                        let ss = &sc_raw[(ei * n + src_r) * sc_row..(ei * n + src_r + 1) * sc_row];
                        let dq = &mut cq[(local_e * n + dst_r) * q_row..(local_e * n + dst_r + 1) * q_row];
                        for (word, &chunk) in dq.iter_mut().zip(sw.as_chunks::<4>().0) {
                            *word = u32::from_le_bytes(chunk);
                        }
                        let dm = &mut cm[(local_e * n + dst_r) * m_row..(local_e * n + dst_r + 1) * m_row];
                        dm[0] = so.to_bits();
                        for (mword, &sc4) in dm[1..].iter_mut().zip(ss.as_chunks::<4>().0) {
                            for d_byte in sc4 {
                                let _ = nvfp4_block_scale_bits(scale_name, d_byte, so)?;
                            }
                            *mword = u32::from_le_bytes(sc4);
                        }
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| Error::Internal("NVFP4 repack worker panicked".into()))??;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn fill_nvfp4_bf16(
    w_raw: &[u8],
    sc_raw: &[u8],
    s_outer: &[f32],
    scale_name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    out: &mut [u16],
) -> Result<()> {
    let (m_row, w_row_bytes) = (k / 16, k / 2);
    for ei in 0..e {
        let so = s_outer[ei];
        for dst_r in 0..n {
            let src_r = hf_expert_src_row(dst_r, n, is_w13);
            let sw = &w_raw[(ei * n + src_r) * w_row_bytes..(ei * n + src_r + 1) * w_row_bytes];
            let ss = &sc_raw[(ei * n + src_r) * m_row..(ei * n + src_r + 1) * m_row];
            let dst = &mut out[(ei * n + dst_r) * k..(ei * n + dst_r + 1) * k];
            for blk in 0..m_row {
                let sb = nvfp4_block_scale_bits(scale_name, ss[blk], so)?;
                for j in 0..8 {
                    let b = sw[blk * 8 + j];
                    dst[blk * 16 + 2 * j] = reference::fp::f32_to_bf16(nvfp4_value(sb, KVALUES_MXFP4[(b & 0xf) as usize]));
                    dst[blk * 16 + 2 * j + 1] = reference::fp::f32_to_bf16(nvfp4_value(sb, KVALUES_MXFP4[(b >> 4) as usize]));
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn load_mxfp8_experts(
    w: &Weights,
    seen: &mut HashSet<String>,
    name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    device: Device,
) -> Result<Experts> {
    let scale_name = format!("{name}_scale");
    if !w.contains(&scale_name) {
        return Err(Error::Format(format!("inkling2 hf: missing companion quant tensor \"{scale_name}\"")));
    }
    let w_info = w.file_entry(name).ok_or_else(|| Error::Format(format!("missing safetensors entry {name:?}")))?;
    let sc_info = w.file_entry(&scale_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{scale_name}\"")))?;
    if w_info.dtype != "F8_E4M3" || w_info.shape != [e, n, k] {
        return Err(Error::Format(format!(
            "inkling2 hf: MXFP8 {name:?} expected F8_E4M3 [{e}, {n}, {k}], got {} {:?}",
            w_info.dtype, w_info.shape
        )));
    }
    let row_div = validate_mxfp8_scale_shape(name, &sc_info.dtype, &sc_info.shape, e, n, k)?;
    let w_raw = w.raw_file_slice(name)?;
    let sc_raw = w.raw_file_slice(&scale_name)?;
    if sc_raw.contains(&0xff) {
        return Err(Error::Format(format!(
            "inkling2 hf: \"{name}\" invalid MXFP8 scale (0xff NaN or non-[32,32] shape)"
        )));
    }

    let n_elems = e.checked_mul(n).and_then(|x| x.checked_mul(k)).ok_or_else(|| Error::Format("MXFP8 overflow".into()))?;
    crate::alloc::check_buffer_bytes(crate::alloc::bucket(n_elems.saturating_mul(2)))?;
    let mut mem = HostMem::zeroed(n_elems * 2)?;
    let out = &mut mem.as_mut_slice::<u16>()[..n_elems];
    let (k_blk, sc_rows) = (k / 32, n / row_div);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16).min(e.max(1));
    let exps_per = e.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut rem = out;
        let mut e0 = 0usize;
        while e0 < e {
            let cnt = exps_per.min(e - e0);
            let (chunk, rest) = rem.split_at_mut(cnt * n * k);
            rem = rest;
            let start = e0;
            e0 += cnt;
            handles.push(s.spawn(move || {
                for local_e in 0..cnt {
                    let ei = start + local_e;
                    for dst_r in 0..n {
                        let src_r = hf_expert_src_row(dst_r, n, is_w13);
                        let sw = &w_raw[(ei * n + src_r) * k..(ei * n + src_r + 1) * k];
                        let ss = &sc_raw[(ei * sc_rows + src_r / row_div) * k_blk..(ei * sc_rows + src_r / row_div + 1) * k_blk];
                        let dst = &mut chunk[(local_e * n + dst_r) * k..(local_e * n + dst_r + 1) * k];
                        for (blk, &eb) in ss.iter().enumerate() {
                            let base = blk * 32;
                            for j in 0..32 {
                                dst[base + j] = reference::fp::f32_to_bf16(mxfp8_value(sw[base + j], eb));
                            }
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().map_err(|_| Error::Internal("MXFP8 dequant worker panicked".into()))?;
        }
        Ok::<(), Error>(())
    })?;

    for t in [name, &scale_name] {
        seen.insert(t.to_string());
        w.release_tensor_bytes(t);
    }
    let arr = Array::from_storage(Arc::new(Storage::from_host_mem(mem)?), Dtype::BF16, &[e, n, k], 0, device)?;
    Ok(Experts::Dense { w: arr })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residency_gate_and_daz_safe_mxfp8_unit() {
        assert!(check_residency_against_limit(100, None).is_ok());
        assert!(check_residency_against_limit(100, Some(100)).is_ok());
        assert!(matches!(check_residency_against_limit(101, Some(100)), Err(Error::Unsupported(_))));

        // e=0 (2^-127) * 448.0 = 7 * 2^-121 (exact normal f32, DAZ-safe)
        let v0 = mxfp8_value(0x7e, 0);
        assert_eq!(v0.to_bits(), (7.0_f32 * f32::from_bits(6 << 23)).to_bits());
        // e=1 (2^-126) * 1.0 = 2^-126 (exact min normal f32)
        assert_eq!(mxfp8_value(0x38, 1).to_bits(), (1u32 << 23));
        // e=127 (2^0) * -1.0 = -1.0
        assert_eq!(mxfp8_value(0xb8, 127).to_bits(), (-1.0_f32).to_bits());
        // selective upcast helper fill_nvfp4_bf16 matches nvfp4_value + f32_to_bf16 RNE 0-ULP
        let mut out = vec![0u16; 64];
        let w_raw = vec![0x31u8; 32]; // lo=1 (kv=1), hi=3 (kv=3)
        let sc_raw = vec![0x38u8; 4]; // f8_e4m3(0x38) = 1.0 -> 0.5 * 1.0 * 2.0 = 1.0
        fill_nvfp4_bf16(&w_raw, &sc_raw, &[2.0_f32], "sc", 1, 1, 64, false, &mut out).unwrap_or_else(|e| panic!("{e}"));
        let sb = nvfp4_block_scale_bits("sc", 0x38, 2.0).unwrap_or_else(|e| panic!("{e}"));
        for j in 0..32 {
            assert_eq!(out[2 * j], reference::fp::f32_to_bf16(nvfp4_value(sb, KVALUES_MXFP4[1])));
            assert_eq!(out[2 * j + 1], reference::fp::f32_to_bf16(nvfp4_value(sb, KVALUES_MXFP4[3])));
        }
    }
}
