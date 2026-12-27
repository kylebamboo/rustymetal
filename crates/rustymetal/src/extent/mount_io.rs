//! Tensor I/O, strict validation, and batched concatenation helpers for virtual MoE extent mounting.

use super::cli::ExtentCliArgs;
use super::compat::RouterSymmetryTransform;
use super::format::{ExtentTensorKind, ParsedExtentTensor};
use super::preflight::{ExtentFdAccounting, check_nofile_budget};
use super::{open_nofollow_regular, read_exact_at_file, scan_extent_dir, verify_no_symlink_dir};
use crate::gguf::GgmlType;
use crate::moe::{Experts, MAX_EXPERTS, experts_format_label};
use crate::moe_store::{ComponentRole, ComponentSpec, MoeOffloadStore, VirtualExpertSegment};
use crate::nn::{Linear, LlamaModel};
use crate::offload::OffloadWeightFormat;
use crate::ple_store::RandomAccessBlob;
use crate::safetensors::SafeTensors;
use crate::{Array, Device, Dtype, Error, GgufWeight, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub(super) fn invalid_mount(src: &Path, msg: impl AsRef<str>) -> Error {
    Error::Format(format!(
        "extent: REFUSED: invalid extent '{}': {}",
        src.display(),
        msg.as_ref()
    ))
}

fn linear_to_f32_parts(lin: &Linear) -> Result<(Array, Option<Array>)> {
    let (w, b) = match lin {
        Linear::Dense { w, bias } => (w.try_astype(Dtype::F32)?, bias.clone()),
        Linear::Gguf { w, bias } => (w.try_dequantize(Dtype::F32)?, bias.clone()),
        Linear::Quantized { wq, scales, biases, group, bits, bias } => (
            Array::try_dequantize(wq, scales, biases, *group, *bits)?.try_astype(Dtype::F32)?,
            bias.clone(),
        ),
    };
    let b32 = match b {
        Some(a) => Some(a.try_astype(Dtype::F32)?),
        None => None,
    };
    Ok((w, b32))
}

/// Batch-extend a Core router with one or more extent router weights/biases in a single
/// multi-way concatenation + single `eval` per layer (resident `F32 [E_tot, D]` per spec §2),
/// optionally applying a symmetric `s_l * R_l` transform identically to both base and extent rows.
pub(super) fn extend_router_many(
    router: &Linear,
    ext_ws: &[Array],
    ext_bs: &[Option<Array>],
    delta_es: &[usize],
    transform: Option<&RouterSymmetryTransform>,
    dev: Device,
) -> Result<Linear> {
    let (core_w, core_b) = linear_to_f32_parts(router)?;
    let e_core = core_w.shape()[0];
    let mut ws = Vec::with_capacity(1 + ext_ws.len());
    ws.push(core_w);
    for w in ext_ws {
        ws.push(w.try_astype(Dtype::F32)?);
    }
    let w_refs: Vec<&Array> = ws.iter().collect();
    let w_cat = Array::try_concatenate(&w_refs, 0)?.try_contiguous()?;

    let any_bias = core_b.is_some() || ext_bs.iter().any(Option::is_some);
    let b_cat = if any_bias {
        let mut bs = Vec::with_capacity(1 + ext_bs.len());
        match core_b {
            Some(cb) => bs.push(cb),
            None => bs.push(Array::from_slice(&vec![0.0f32; e_core], &[e_core], dev)?),
        }
        for (eb_opt, &de) in ext_bs.iter().zip(delta_es) {
            match eb_opt {
                Some(eb) => bs.push(eb.try_astype(Dtype::F32)?),
                None => bs.push(Array::from_slice(&vec![0.0f32; de], &[de], dev)?),
            }
        }
        let b_refs: Vec<&Array> = bs.iter().collect();
        Some(Array::try_concatenate(&b_refs, 0)?.try_contiguous()?)
    } else {
        None
    };
    let (w_out, b_out) = if let Some(tf) = transform {
        tf.apply_symmetric_f32(&w_cat, b_cat.as_ref())?
    } else {
        (w_cat, b_cat)
    };
    if let Some(ref b) = b_out {
        crate::eval(&[&w_out, b])?;
    } else {
        crate::eval(&[&w_out])?;
    }
    Ok(Linear::Dense { w: w_out, bias: b_out })
}

/// Batch-extend an optional 1-D `F32` sidecar vector (`down_exps_scale` or `exp_probs_b`)
/// across all mounted extents in a single multi-way concatenation + single `eval`.
pub(super) fn extend_opt_vec_f32_many(
    core_opt: Option<&Array>,
    e_core: usize,
    ext_items: &[Option<Array>],
    delta_es: &[usize],
    default_fill: f32,
    dev: Device,
) -> Result<Option<Array>> {
    let any_present = core_opt.is_some() || ext_items.iter().any(Option::is_some);
    if !any_present {
        return Ok(None);
    }
    let mut parts = Vec::with_capacity(1 + ext_items.len());
    match core_opt {
        Some(c) => parts.push(c.try_astype(Dtype::F32)?),
        None => parts.push(Array::from_slice(&vec![default_fill; e_core], &[e_core], dev)?),
    }
    for (item, &de) in ext_items.iter().zip(delta_es) {
        match item {
            Some(e) => parts.push(e.try_astype(Dtype::F32)?),
            None => parts.push(Array::from_slice(&vec![default_fill; de], &[de], dev)?),
        }
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let next = Array::try_concatenate(&refs, 0)?.try_contiguous()?;
    crate::eval(&[&next])?;
    Ok(Some(next))
}

/// Fail closed if an extent supplies `down_exps.scale` or `exp_probs_b` for a Core layer that
/// does not use that sidecar (preventing silent drops or flipping softmax `SparseMoe` onto `route_v3`).
pub(super) fn check_sidecar_compatibility(
    layer: usize,
    src: &Path,
    has_core_scale: bool,
    has_core_epb: bool,
    ext_scale_present: bool,
    ext_epb_present: bool,
) -> Result<()> {
    if ext_scale_present && !has_core_scale {
        return Err(invalid_mount(
            src,
            format!("unexpected ffn_down_exps.extent.scale at layer {layer} (core layer has no down_exps_scale)"),
        ));
    }
    if ext_epb_present && !has_core_epb {
        return Err(invalid_mount(
            src,
            format!("unexpected exp_probs_b.extent.bias at layer {layer} (core layer has no exp_probs_b)"),
        ));
    }
    Ok(())
}

pub(super) fn read_gguf_array_f32(
    f: &mut File,
    t: &ParsedExtentTensor,
    dev: Device,
    path: &Path,
) -> Result<Array> {
    let mut raw = vec![0u8; t.nbytes];
    read_exact_at_file(f, t.file_offset, &mut raw, path)?;
    let vals: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let shape: Vec<usize> = t.dims.iter().rev().copied().collect();
    Array::from_slice(&vals, &shape, dev)
}

pub(super) fn read_gguf_experts(
    f: &mut File,
    t: &ParsedExtentTensor,
    dev: Device,
    path: &Path,
) -> Result<Experts> {
    let mut raw = vec![0u8; t.nbytes];
    read_exact_at_file(f, t.file_offset, &mut raw, path)?;
    let shape: Vec<usize> = t.dims.iter().rev().copied().collect();
    experts_from_raw_bytes(&raw, t.ty, &shape, dev, path)
}

fn experts_from_raw_bytes(
    raw: &[u8],
    ty: GgmlType,
    shape: &[usize],
    dev: Device,
    path: &Path,
) -> Result<Experts> {
    match ty {
        GgmlType::F32 => {
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(Experts::Dense { w: Array::from_slice(&vals, shape, dev)? })
        }
        GgmlType::F16 | GgmlType::BF16 => {
            let dt = if ty == GgmlType::F16 { Dtype::F16 } else { Dtype::BF16 };
            let bits: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(Experts::Dense { w: Array::from_bits16(&bits, shape, dt, dev)? })
        }
        other => {
            let Some(OffloadWeightFormat::Gguf(fmt)) = OffloadWeightFormat::from_ggml_type(other) else {
                return Err(invalid_mount(
                    path,
                    format!("unsupported expert tensor type {}", other.name()),
                ));
            };
            Ok(Experts::Gguf { w: GgufWeight::from_blocks(raw, fmt, shape, dev)? })
        }
    }
}

/// Split a fused `[E, 2*I, D]` `ffn_gate_up_exps.extent.weight` tensor into `(gate, up)` by
/// slicing raw on-disk file bytes per expert BEFORE `GgufWeight::from_blocks` so all 25
/// non-NVFP4 GGUF formats (including planar `Q8_0`, `MXFP4`, etc.) and dense floats work.
pub(super) fn read_gguf_gate_up_split(
    f: &mut File,
    t: &ParsedExtentTensor,
    dev: Device,
    path: &Path,
) -> Result<(Experts, Experts)> {
    let shape: Vec<usize> = t.dims.iter().rev().copied().collect();
    if shape.len() != 3 {
        return Err(invalid_mount(
            path,
            format!("fused gate_up tensor {:?} expected 3-D, got {shape:?}", t.name),
        ));
    }
    let (e, n2, k) = (shape[0], shape[1], shape[2]);
    if !n2.is_multiple_of(2) || n2 == 0 || e == 0 {
        return Err(invalid_mount(
            path,
            format!("fused gate_up dim {n2} (e={e}) not positive even"),
        ));
    }
    let half_n = n2 / 2;
    let total_rows = e
        .checked_mul(n2)
        .filter(|&r| r > 0)
        .ok_or_else(|| invalid_mount(path, "fused gate_up row count overflow"))?;
    if !t.nbytes.is_multiple_of(total_rows) {
        return Err(invalid_mount(
            path,
            format!("fused gate_up bytes {} not divisible by {total_rows} rows", t.nbytes),
        ));
    }
    let row_bytes = t.nbytes / total_rows;
    let half_bytes = half_n
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid_mount(path, "fused gate_up half_bytes overflow"))?;
    let exp_bytes = 2usize
        .checked_mul(half_bytes)
        .ok_or_else(|| invalid_mount(path, "fused gate_up exp_bytes overflow"))?;
    let total_half_bytes = e
        .checked_mul(half_bytes)
        .ok_or_else(|| invalid_mount(path, "fused gate_up total_half_bytes overflow"))?;

    let mut raw = vec![0u8; t.nbytes];
    read_exact_at_file(f, t.file_offset, &mut raw, path)?;
    let mut g_raw = Vec::with_capacity(total_half_bytes);
    let mut u_raw = Vec::with_capacity(total_half_bytes);
    for ex in raw.chunks_exact(exp_bytes) {
        g_raw.extend_from_slice(&ex[..half_bytes]);
        u_raw.extend_from_slice(&ex[half_bytes..]);
    }
    let half_shape = [e, half_n, k];
    let gw = experts_from_raw_bytes(&g_raw, t.ty, &half_shape, dev, path)?;
    let uw = experts_from_raw_bytes(&u_raw, t.ty, &half_shape, dev, path)?;
    Ok((gw, uw))
}

/// Validate a staging F32 control tensor (`RouterWeight`/`Bias`/`DownExpsScale`/`ExpProbsBias`):
/// must be `Dtype::F32`, exact `expected_shape`, and 100% finite.
pub(super) fn validate_staging_control_f32(
    st: &SafeTensors,
    name: &str,
    expected_shape: &[usize],
    dir: &Path,
) -> Result<Array> {
    let arr = st.get(name).map_err(|e| invalid_mount(dir, format!("{name}: {e}")))?;
    if arr.dtype() != Dtype::F32 {
        return Err(invalid_mount(
            dir,
            format!("control tensor {name:?} must be F32, got {:?}", arr.dtype()),
        ));
    }
    if arr.shape() != expected_shape {
        return Err(invalid_mount(
            dir,
            format!("control tensor {name:?} shape {:?} != {expected_shape:?}", arr.shape()),
        ));
    }
    let vals = arr.to_vec()?;
    if let Some((idx, &v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(invalid_mount(
            dir,
            format!("control tensor {name:?} contains non-finite value {v} at element {idx}"),
        ));
    }
    Ok(arr)
}

/// Validate a staging 3-D expert tensor (`GateExps`/`UpExps`/`DownExps`):
/// must be float dtype with exact shape `[delta_e, rows, cols]`.
pub(super) fn validate_staging_experts(
    st: &SafeTensors,
    name: &str,
    delta_e: usize,
    expected_dims: (usize, usize),
    dir: &Path,
) -> Result<Experts> {
    let arr = st.get(name).map_err(|e| invalid_mount(dir, format!("{name}: {e}")))?;
    if !arr.dtype().is_float() {
        return Err(invalid_mount(
            dir,
            format!("expert tensor {name:?} must be float, got {:?}", arr.dtype()),
        ));
    }
    let want = [delta_e, expected_dims.0, expected_dims.1];
    if arr.shape() != want {
        return Err(invalid_mount(
            dir,
            format!("expert tensor {name:?} shape {:?} != {want:?}", arr.shape()),
        ));
    }
    Ok(Experts::Dense { w: arr })
}

/// Validate & construct offloaded `VirtualExpertSegment` descriptors for one extent layer,
/// checking exact `t.dims`, `t.nbytes`, and checked stride/offset arithmetic against `core_specs`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_offloaded_gguf_segments(
    phys_layer: u16,
    layer: usize,
    e_start: usize,
    delta_e: usize,
    path: &Path,
    source_id: usize,
    blob: &Arc<dyn RandomAccessBlob>,
    core_specs: &[(ComponentRole, ComponentSpec)],
    by_kind: &BTreeMap<ExtentTensorKind, &ParsedExtentTensor>,
) -> Result<Vec<(ComponentRole, VirtualExpertSegment)>> {
    let mut segs: Vec<(ComponentRole, VirtualExpertSegment)> = Vec::with_capacity(core_specs.len());
    for &(role, core_spec) in core_specs {
        let (t, stride_mul, inner_mul) = match role {
            ComponentRole::GateUp => (
                by_kind.get(&ExtentTensorKind::GateUpExps).copied().ok_or_else(|| {
                    invalid_mount(path, format!("missing fused gate_up at layer {layer} (phys {phys_layer})"))
                })?,
                1usize,
                0usize,
            ),
            ComponentRole::Gate => {
                if let Some(t) = by_kind.get(&ExtentTensorKind::GateExps).copied() {
                    (t, 1, 0)
                } else if let Some(t) = by_kind.get(&ExtentTensorKind::GateUpExps).copied() {
                    (t, 2, 0)
                } else {
                    return Err(invalid_mount(
                        path,
                        format!("missing gate at layer {layer} (phys {phys_layer})"),
                    ));
                }
            }
            ComponentRole::Up => {
                if let Some(t) = by_kind.get(&ExtentTensorKind::UpExps).copied() {
                    (t, 1, 0)
                } else if let Some(t) = by_kind.get(&ExtentTensorKind::GateUpExps).copied() {
                    (t, 2, 1)
                } else {
                    return Err(invalid_mount(
                        path,
                        format!("missing up at layer {layer} (phys {phys_layer})"),
                    ));
                }
            }
            ComponentRole::Down => (
                by_kind.get(&ExtentTensorKind::DownExps).copied().ok_or_else(|| {
                    invalid_mount(path, format!("missing down at layer {layer} (phys {phys_layer})"))
                })?,
                1,
                0,
            ),
        };
        let expected_rows = core_spec
            .rows
            .checked_mul(stride_mul)
            .ok_or_else(|| invalid_mount(path, format!("row count overflow on {:?}", t.name)))?;
        let expected_dims = [core_spec.cols, expected_rows, delta_e];
        if t.dims.as_slice() != expected_dims {
            return Err(invalid_mount(
                path,
                format!(
                    "tensor {:?} dims {:?} != expected {expected_dims:?} at layer {layer}",
                    t.name, t.dims
                ),
            ));
        }
        let raw_fmt = OffloadWeightFormat::from_ggml_type(t.ty).ok_or_else(|| {
            invalid_mount(path, format!("unsupported format {} on {:?}", t.ty.name(), t.name))
        })?;
        let (spec, raw_dense_dtype) = match (raw_fmt, core_spec.format) {
            (OffloadWeightFormat::Dense(file_dt), OffloadWeightFormat::Dense(target_dt)) => {
                let s = ComponentSpec::from_dense_cast(&t.name, file_dt, target_dt, core_spec.rows, core_spec.cols)?;
                (s, (file_dt != target_dt).then_some(file_dt))
            }
            _ => (ComponentSpec::from_format(&t.name, raw_fmt, core_spec.rows, core_spec.cols)?, None),
        };
        let expert_file_stride_bytes = spec
            .raw_expert_bytes
            .checked_mul(stride_mul)
            .ok_or_else(|| invalid_mount(path, format!("stride overflow on {:?}", t.name)))?;
        let expert_inner_offset_bytes = spec
            .raw_expert_bytes
            .checked_mul(inner_mul)
            .ok_or_else(|| invalid_mount(path, format!("inner offset overflow on {:?}", t.name)))?;
        let want_nbytes = expert_file_stride_bytes
            .checked_mul(delta_e)
            .ok_or_else(|| invalid_mount(path, format!("byte size overflow on {:?}", t.name)))?;
        if t.nbytes != want_nbytes {
            return Err(invalid_mount(
                path,
                format!("tensor {:?} nbytes {} != expected {want_nbytes} at layer {layer}", t.name, t.nbytes),
            ));
        }
        segs.push((
            role,
            VirtualExpertSegment {
                expert_start: e_start,
                expert_count: delta_e,
                source_id,
                tensor_data_offset: t.file_offset,
                expert_file_stride_bytes,
                expert_inner_offset_bytes,
                spec,
                raw_dense_dtype,
                blob: Arc::clone(blob),
            },
        ));
    }
    Ok(segs)
}

/// Validate a loaded resident `Experts` matches `(delta_e, core_dims)`.
pub(super) fn validate_resident_expert_dims(
    ex: &Experts,
    delta_e: usize,
    core_dims: (usize, usize),
    role: &str,
    layer: usize,
    src: &Path,
) -> Result<()> {
    if ex.num_experts() != delta_e || ex.dims() != core_dims {
        return Err(invalid_mount(
            src,
            format!(
                "{role} experts [{}, {:?}] != expected [{delta_e}, {core_dims:?}] at layer {layer}",
                ex.num_experts(),
                ex.dims()
            ),
        ));
    }
    Ok(())
}

/// Estimate open file descriptors required by a Core model path (`.gguf` shard count or
/// safetensors directory shard count, floored at `1`) plus auxiliary shards (`--ple`, `--engram`,
/// `--mmproj`, `--mtp-model`).
pub fn estimate_core_fds(path: &Path, extra_fds: u64) -> u64 {
    let base = if path.is_dir() {
        let count = std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.ends_with(".safetensors")))
            .count() as u64;
        count.max(1)
    } else if let Some(name) = path.file_name().and_then(|s| s.to_str())
        && let Some(stem) = name.strip_suffix(".gguf")
        && let Some((_, tail)) = stem.rsplit_once("-of-")
        && let Ok(n) = tail.parse::<u64>()
        && n >= 1
    {
        n
    } else {
        1
    };
    base.saturating_add(extra_fds)
}

/// Pre-load check for CLI callers (`generate`/`serve`): validates symlink/path safety on
/// `--extent`, `--extent-dir`, and `--mount-staging` and checks `RLIMIT_NOFILE` BEFORE mapping
/// multi-GiB Core weights. Returns non-fatal preflight warnings (empty-dir / >80% NOFILE).
pub fn precheck_extent_paths_and_fds(
    args: &ExtentCliArgs,
    core_fds: u64,
    nofile_override: Option<u64>,
) -> Result<Vec<String>> {
    if args.is_empty() {
        return Ok(Vec::new());
    }
    let mut warnings = Vec::new();
    let mut mounted_extent_fds = 0u64;
    for p in &args.extents {
        let _f = open_nofollow_regular(p)?;
        mounted_extent_fds = mounted_extent_fds.saturating_add(1);
    }
    for dir in &args.extent_dirs {
        let (found, warn) = scan_extent_dir(dir)?;
        if let Some(w) = warn {
            warnings.push(w);
        }
        mounted_extent_fds = mounted_extent_fds.saturating_add(found.len() as u64);
    }
    if let Some(st_dir) = args.mount_staging.as_deref() {
        verify_no_symlink_dir(st_dir)?;
    }
    if let Some(w) = check_nofile_budget(
        ExtentFdAccounting {
            core_fds,
            mounted_extent_fds,
            staging_fds: u64::from(args.mount_staging.is_some()),
        },
        nofile_override,
    )? {
        warnings.push(w);
    }
    Ok(warnings)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn precheck_layers(
    model: &mut LlamaModel,
    src_display: &Path,
    extent_id: &str,
    expected_fp: &str,
    core_fp: &str,
    expected_compat: &str,
    core_compat: Option<&str>,
    allow_quant_transfer: bool,
    doc_sha256s: &[String],
    target_layers: &[u32],
    experts_added: &[u32],
    seen_ids: &mut BTreeMap<String, String>,
    seen_docs: &mut BTreeMap<String, String>,
    added_per_layer: &mut BTreeMap<usize, usize>,
    infos: &mut Vec<String>,
) -> Result<()> {
    let src_label = src_display.display().to_string();
    if expected_fp != core_fp {
        if allow_quant_transfer {
            let compat = core_compat.unwrap_or("");
            if expected_compat != compat {
                return Err(Error::InvalidArgument(format!(
                    "extent: REFUSED: core compat mismatch for '{extent_id}' (expected {expected_compat}, core {compat})"
                )));
            }
            infos.push(format!(
                "extent: info: mounted '{extent_id}' via --allow-quant-transfer (core_compat_sha256={compat})"
            ));
        } else {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: core fingerprint mismatch for '{extent_id}' (expected {expected_fp}, core {core_fp})"
            )));
        }
    }
    if let Some(prev) = seen_ids.insert(extent_id.to_owned(), src_label.clone()) {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: duplicate extent.id '{extent_id}' from '{prev}' and '{src_label}'"
        )));
    }
    for d in doc_sha256s {
        if let Some(prev) = seen_docs.insert(d.clone(), extent_id.to_owned()) {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: duplicate doc_sha256 {d} already present in {prev}"
            )));
        }
    }
    for (&l, &de) in target_layers.iter().zip(experts_added) {
        let lu = l as usize;
        let Some(view) = model.sparse_moe_layer_mut(lu) else {
            return Err(invalid_mount(
                src_display,
                format!("layer {lu} is not a sparse MoE layer"),
            ));
        };
        if view.n_group > 1 && !(de as usize).is_multiple_of(view.n_group) {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: added experts {de} not divisible by v3_routing n_group={} at layer {lu}",
                view.n_group
            )));
        }
        let e_core = view.num_experts();
        let entry = added_per_layer.entry(lu).or_insert(0);
        *entry = entry.saturating_add(de as usize);
        let total = e_core.saturating_add(*entry);
        if total > MAX_EXPERTS || total > usize::from(u16::MAX) {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: virtual expert count {total} exceeds MAX_EXPERTS ({MAX_EXPERTS}) at layer {lu}"
            )));
        }
    }
    Ok(())
}

/// Offloaded MoE layer store handle and per-component specs.
pub(super) struct OffloadLayerHandle {
    pub store: Arc<MoeOffloadStore>,
    pub phys_layer: u16,
    pub core_specs: Vec<(ComponentRole, ComponentSpec)>,
}

/// Snapshot of a Core MoE layer's geometry and offload metadata (read-only).
pub(super) struct CoreLayerSnapshot {
    pub e_core: usize,
    pub d_model: usize,
    pub has_gate: bool,
    pub gate_dims: Option<(usize, usize)>,
    pub up_dims: (usize, usize),
    pub down_dims: (usize, usize),
    pub has_core_scale: bool,
    pub has_core_epb: bool,
    pub has_core_router_bias: bool,
    pub offload: Option<OffloadLayerHandle>,
}

pub(super) fn snapshot_core_layer(
    model: &mut LlamaModel,
    layer: usize,
    path: &Path,
) -> Result<CoreLayerSnapshot> {
    let Some(view) = model.sparse_moe_layer_mut(layer) else {
        return Err(invalid_mount(path, format!("layer {layer} is not a sparse MoE layer")));
    };
    let e_core = view.num_experts();
    let d_model = view.hidden_size();
    let gate_dims = view.gate.as_deref().map(Experts::dims);
    let up_dims = view.up.dims();
    let down_dims = view.down.dims();
    let has_core_scale = matches!(view.down_exps_scale.as_deref(), Some(Some(_)));
    let has_core_epb =
        view.exp_probs_b_req.is_some() || matches!(view.exp_probs_b_opt.as_deref(), Some(Some(_)));
    let has_core_router_bias = match &*view.router {
        Linear::Dense { bias, .. }
        | Linear::Gguf { bias, .. }
        | Linear::Quantized { bias, .. } => bias.is_some(),
    };
    let offload = if let Experts::Offloaded(h) = &*view.down {
        let store = Arc::clone(&h.store);
        let phys_layer = h.phys_layer;
        let Some((_, core_specs)) = store.layer_component_specs(phys_layer) else {
            return Err(invalid_mount(
                path,
                format!("offloaded layer {layer} (phys {phys_layer}) missing from MoeOffloadStore"),
            ));
        };
        Some(OffloadLayerHandle { store, phys_layer, core_specs })
    } else {
        None
    };
    Ok(CoreLayerSnapshot {
        e_core,
        d_model,
        has_gate: gate_dims.is_some(),
        gate_dims,
        up_dims,
        down_dims,
        has_core_scale,
        has_core_epb,
        has_core_router_bias,
        offload,
    })
}

pub(super) fn record_split_info(
    slot: &Experts,
    extras: &[Experts],
    collapsed: bool,
    infos: &mut Vec<String>,
) {
    if collapsed {
        return;
    }
    let core_fmt = experts_format_label(slot);
    let ext_fmt = extras
        .iter()
        .find(|e| !crate::moe::can_collapse_homogeneous(slot, e))
        .or_else(|| extras.first())
        .map(experts_format_label)
        .unwrap_or_default();
    let msg = format!(
        "extent: info: format mismatch (core={core_fmt}, extent={ext_fmt}); using deterministic split-bucket MoE dispatch"
    );
    if !infos.contains(&msg) {
        infos.push(msg);
    }
}
