//! Fail-closed virtual MoE extent mounting onto [`LlamaModel`] (resident 1-launch collapse,
//! OOB-`NaN`-safe 2-bucket split dispatch, and offloaded `VirtualExpertSegment` registration).

use super::cli::ExtentCliArgs;
use super::format::{ExtentTensorKind, ParsedExtentHeader, ParsedExtentTensor, inspect_extent_gguf};
use super::preflight::{ExtentFdAccounting, check_nofile_budget};
use super::staging::{OpenStagingRead, StagingDir};
use super::{
    core_fingerprint_sha256, extents_fingerprint_tag, open_nofollow_regular, read_exact_at_file,
    scan_extent_dir,
};
use crate::gguf::GgmlType;
use crate::moe::{Experts, MAX_EXPERTS, combine_experts, experts_format_label};
use crate::moe_store::{ComponentRole, ComponentSpec, VirtualExpertSegment};
use crate::nn::{Linear, LlamaModel};
use crate::offload::OffloadWeightFormat;
use crate::ple_store::{PreadFile, RandomAccessBlob};
use crate::safetensors::SafeTensors;
use crate::{Array, Device, Dtype, Error, GgufWeight, Result};
use kernels::metal::sys::FileLock;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Metadata summary of one mounted sealed `.extent.gguf` (for `GET /props` and cache tags).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountedExtentInfo {
    pub id: String,
    pub sha256: String,
    pub layers: Vec<u32>,
    pub experts_per_layer: Vec<u32>,
    pub doc_count: u32,
}

/// Staging identity folded into `extents=<sha256_16>` cache invalidation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagingFingerprintInfo {
    pub id: String,
    pub generation: u64,
    pub step_seq: u64,
    pub manifest_sha256: String,
}

/// Lightweight cloneable summary shared with `SharedScheduler` for `GET /props`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountedExtentSummary {
    pub extents: Vec<MountedExtentInfo>,
    pub staging_mounted: bool,
    pub staging: Option<StagingFingerprintInfo>,
    pub fingerprint_tag: String,
}

/// Live mounted-extents handle holding any `--mount-staging` `LOCK_SH | LOCK_NB` guard.
pub struct MountedExtents {
    pub summary: MountedExtentSummary,
    pub warnings: Vec<String>,
    pub infos: Vec<String>,
    _locks: Vec<FileLock>,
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

fn extend_router(
    router: &mut Linear,
    ext_w: &Array,
    ext_b: Option<&Array>,
    dev: Device,
) -> Result<()> {
    let (core_w, core_b) = linear_to_f32_parts(router)?;
    let e_core = core_w.shape()[0];
    let delta_e = ext_w.shape()[0];
    let ext_w32 = ext_w.try_astype(Dtype::F32)?;
    let w_cat = Array::try_concatenate(&[&core_w, &ext_w32], 0)?.try_contiguous()?;
    let bias = match (core_b, ext_b) {
        (None, None) => None,
        (Some(cb), Some(eb)) => {
            let eb32 = eb.try_astype(Dtype::F32)?;
            let bc = Array::try_concatenate(&[&cb, &eb32], 0)?.try_contiguous()?;
            crate::eval(&[&bc])?;
            Some(bc)
        }
        (Some(cb), None) => {
            let z = Array::from_slice(&vec![0.0f32; delta_e], &[delta_e], dev)?;
            let bc = Array::try_concatenate(&[&cb, &z], 0)?.try_contiguous()?;
            crate::eval(&[&bc])?;
            Some(bc)
        }
        (None, Some(eb)) => {
            let z = Array::from_slice(&vec![0.0f32; e_core], &[e_core], dev)?;
            let eb32 = eb.try_astype(Dtype::F32)?;
            let bc = Array::try_concatenate(&[&z, &eb32], 0)?.try_contiguous()?;
            crate::eval(&[&bc])?;
            Some(bc)
        }
    };
    crate::eval(&[&w_cat])?;
    *router = Linear::Dense { w: w_cat, bias };
    Ok(())
}

fn extend_opt_vec_f32(
    slot: &mut Option<Array>,
    e_core: usize,
    delta_e: usize,
    ext: Option<&Array>,
    default_fill: f32,
    dev: Device,
) -> Result<()> {
    let next = match (slot.as_ref(), ext) {
        (None, None) => return Ok(()),
        (Some(c), Some(e)) => {
            let c32 = c.try_astype(Dtype::F32)?;
            let e32 = e.try_astype(Dtype::F32)?;
            Array::try_concatenate(&[&c32, &e32], 0)?.try_contiguous()?
        }
        (Some(c), None) => {
            let c32 = c.try_astype(Dtype::F32)?;
            let pad = Array::from_slice(&vec![default_fill; delta_e], &[delta_e], dev)?;
            Array::try_concatenate(&[&c32, &pad], 0)?.try_contiguous()?
        }
        (None, Some(e)) => {
            let pad = Array::from_slice(&vec![default_fill; e_core], &[e_core], dev)?;
            let e32 = e.try_astype(Dtype::F32)?;
            Array::try_concatenate(&[&pad, &e32], 0)?.try_contiguous()?
        }
    };
    crate::eval(&[&next])?;
    *slot = Some(next);
    Ok(())
}

fn extend_layer_sidecars(
    view: &mut crate::nn::moe_access::SparseMoeLayerView<'_>,
    e_core: usize,
    delta_e: usize,
    ext_scale: Option<&Array>,
    ext_epb: Option<&Array>,
    dev: Device,
) -> Result<()> {
    if let Some(sc_slot) = view.down_exps_scale.as_deref_mut() {
        extend_opt_vec_f32(sc_slot, e_core, delta_e, ext_scale, 1.0, dev)?;
    }
    if let Some(epb_slot) = view.exp_probs_b_opt.as_deref_mut() {
        extend_opt_vec_f32(epb_slot, e_core, delta_e, ext_epb, 0.0, dev)?;
    }
    if let Some(epb_req) = view.exp_probs_b_req.as_deref_mut() {
        let mut opt = Some(epb_req.clone());
        extend_opt_vec_f32(&mut opt, e_core, delta_e, ext_epb, 0.0, dev)?;
        if let Some(updated) = opt {
            *epb_req = updated;
        }
    }
    Ok(())
}

fn read_gguf_array_f32(f: &mut File, t: &ParsedExtentTensor, dev: Device, path: &Path) -> Result<Array> {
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

fn read_gguf_experts(f: &mut File, t: &ParsedExtentTensor, dev: Device, path: &Path) -> Result<Experts> {
    let mut raw = vec![0u8; t.nbytes];
    read_exact_at_file(f, t.file_offset, &mut raw, path)?;
    let shape: Vec<usize> = t.dims.iter().rev().copied().collect();
    match t.ty {
        GgmlType::F32 => {
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(Experts::Dense { w: Array::from_slice(&vals, &shape, dev)? })
        }
        GgmlType::F16 | GgmlType::BF16 => {
            let dt = if t.ty == GgmlType::F16 { Dtype::F16 } else { Dtype::BF16 };
            let bits: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(Experts::Dense { w: Array::from_bits16(&bits, &shape, dt, dev)? })
        }
        other => {
            let Some(OffloadWeightFormat::Gguf(fmt)) = OffloadWeightFormat::from_ggml_type(other) else {
                return Err(Error::Format(format!(
                    "extent: REFUSED: invalid extent '{}': unsupported expert tensor type {}",
                    path.display(),
                    other.name()
                )));
            };
            Ok(Experts::Gguf { w: GgufWeight::from_blocks(&raw, fmt, &shape, dev)? })
        }
    }
}

fn read_gguf_gate_up_split(
    f: &mut File,
    t: &ParsedExtentTensor,
    dev: Device,
    path: &Path,
) -> Result<(Experts, Experts)> {
    let shape: Vec<usize> = t.dims.iter().rev().copied().collect();
    let (e, n2, k) = (shape[0], shape[1], shape[2]);
    if !n2.is_multiple_of(2) {
        return Err(Error::Format(format!(
            "extent: REFUSED: invalid extent '{}': fused gate_up dim {n2} not even",
            path.display()
        )));
    }
    let half_n = n2 / 2;
    let fused = read_gguf_experts(f, t, dev, path)?;
    match fused {
        Experts::Dense { w } => {
            let g = w.try_slice(1, 0, half_n)?.try_contiguous()?;
            let u = w.try_slice(1, half_n, n2)?.try_contiguous()?;
            crate::eval(&[&g, &u])?;
            Ok((Experts::Dense { w: g }, Experts::Dense { w: u }))
        }
        Experts::Gguf { w } => {
            let mut parts = w.try_split_expert_rows(&[half_n, half_n])?;
            let u = parts.pop().ok_or_else(|| Error::Internal("split_expert_rows missing up".into()))?;
            let g = parts.pop().ok_or_else(|| Error::Internal("split_expert_rows missing gate".into()))?;
            let (gq, gm) = g.try_planes()?;
            let (uq, um) = u.try_planes()?;
            let g_w = GgufWeight::from_planes(w.format(), vec![e, half_n, k], gq.clone(), gm.clone());
            let u_w = GgufWeight::from_planes(w.format(), vec![e, half_n, k], uq.clone(), um.clone());
            Ok((Experts::Gguf { w: g_w }, Experts::Gguf { w: u_w }))
        }
        _ => Err(Error::Format(format!(
            "extent: REFUSED: invalid extent '{}': unsupported fused gate_up variant",
            path.display()
        ))),
    }
}

fn merge_expert_slot(
    slot: &mut Experts,
    ext: Experts,
    dev: Device,
    infos: &mut Vec<String>,
) -> Result<()> {
    let core_fmt = experts_format_label(slot);
    let ext_fmt = experts_format_label(&ext);
    let prev = std::mem::replace(slot, Experts::Dense { w: Array::scalar(0.0, dev)? });
    let (combined, collapsed) = combine_experts(prev, ext, dev)?;
    *slot = combined;
    if !collapsed {
        let msg = format!(
            "extent: info: format mismatch (core={core_fmt}, extent={ext_fmt}); using deterministic split-bucket MoE dispatch"
        );
        if !infos.contains(&msg) {
            infos.push(msg);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_offloaded_gguf_layer(
    layer_id: u16,
    e_core: usize,
    delta_e: usize,
    path: &Path,
    source_id: usize,
    blob: &Arc<dyn RandomAccessBlob>,
    by_kind: &BTreeMap<ExtentTensorKind, &ParsedExtentTensor>,
    view: &mut crate::nn::moe_access::SparseMoeLayerView<'_>,
) -> Result<()> {
    let Experts::Offloaded(h) = &*view.down else {
        return Err(Error::Internal("expected offloaded down expert handle".into()));
    };
    let store = Arc::clone(&h.store);
    let Some((_, core_specs)) = store.layer_component_specs(layer_id) else {
        return Err(Error::Format(format!(
            "extent: REFUSED: invalid extent '{}': offloaded layer {layer_id} missing from MoeOffloadStore",
            path.display()
        )));
    };
    let mut segs: Vec<(ComponentRole, VirtualExpertSegment)> = Vec::with_capacity(core_specs.len());
    for (role, core_spec) in core_specs {
        let (t, stride_mul, inner_mul) = match role {
            ComponentRole::GateUp => (
                by_kind.get(&ExtentTensorKind::GateUpExps).copied().ok_or_else(|| {
                    Error::Format(format!("extent: REFUSED: invalid extent '{}': missing fused gate_up at layer {layer_id}", path.display()))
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
                    return Err(Error::Format(format!("extent: REFUSED: invalid extent '{}': missing gate at layer {layer_id}", path.display())));
                }
            }
            ComponentRole::Up => {
                if let Some(t) = by_kind.get(&ExtentTensorKind::UpExps).copied() {
                    (t, 1, 0)
                } else if let Some(t) = by_kind.get(&ExtentTensorKind::GateUpExps).copied() {
                    (t, 2, 1)
                } else {
                    return Err(Error::Format(format!("extent: REFUSED: invalid extent '{}': missing up at layer {layer_id}", path.display())));
                }
            }
            ComponentRole::Down => (
                by_kind.get(&ExtentTensorKind::DownExps).copied().ok_or_else(|| {
                    Error::Format(format!("extent: REFUSED: invalid extent '{}': missing down at layer {layer_id}", path.display()))
                })?,
                1,
                0,
            ),
        };
        let raw_fmt = OffloadWeightFormat::from_ggml_type(t.ty).ok_or_else(|| {
            Error::Format(format!("extent: REFUSED: invalid extent '{}': unsupported format {}", path.display(), t.ty.name()))
        })?;
        let (spec, raw_dense_dtype) = match (raw_fmt, core_spec.format) {
            (OffloadWeightFormat::Dense(file_dt), OffloadWeightFormat::Dense(target_dt)) => {
                let s = ComponentSpec::from_dense_cast(&t.name, file_dt, target_dt, core_spec.rows, core_spec.cols)?;
                (s, (file_dt != target_dt).then_some(file_dt))
            }
            _ => (ComponentSpec::from_format(&t.name, raw_fmt, core_spec.rows, core_spec.cols)?, None),
        };
        segs.push((
            role,
            VirtualExpertSegment {
                expert_start: e_core,
                expert_count: delta_e,
                source_id,
                tensor_data_offset: t.file_offset,
                expert_file_stride_bytes: spec.raw_expert_bytes.saturating_mul(stride_mul),
                expert_inner_offset_bytes: spec.raw_expert_bytes.saturating_mul(inner_mul),
                spec,
                raw_dense_dtype,
                blob: Arc::clone(blob),
            },
        ));
    }
    store.append_layer_extents(layer_id, delta_e, &segs)?;
    if let Some(Experts::Offloaded(g)) = view.gate.as_deref_mut() {
        g.num_experts = e_core + delta_e;
    }
    if let Experts::Offloaded(u) = view.up {
        u.num_experts = e_core + delta_e;
    }
    if let Experts::Offloaded(d) = view.down {
        d.num_experts = e_core + delta_e;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn precheck_layers(
    model: &mut LlamaModel,
    src_display: &Path,
    extent_id: &str,
    expected_fp: &str,
    core_fp: &str,
    doc_sha256s: &[String],
    target_layers: &[u32],
    experts_added: &[u32],
    seen_ids: &mut BTreeMap<String, String>,
    seen_docs: &mut BTreeMap<String, String>,
    added_per_layer: &mut BTreeMap<usize, usize>,
) -> Result<()> {
    let src_label = src_display.display().to_string();
    if expected_fp != core_fp {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: core fingerprint mismatch for '{extent_id}' (expected {expected_fp}, core {core_fp})"
        )));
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
            return Err(Error::Format(format!(
                "extent: REFUSED: invalid extent '{}': layer {lu} is not a sparse MoE layer",
                src_display.display()
            )));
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

/// Mount sealed `.extent.gguf` files (`--extent` then lex-sorted `--extent-dir`) and optional
/// `.extent.open/` staging (`--mount-staging`, always last / highest virtual IDs) onto `model`.
pub fn mount_extents_onto_model(
    model: &mut LlamaModel,
    core_model_path: &Path,
    args: &ExtentCliArgs,
    core_fds: u64,
    nofile_override: Option<u64>,
) -> Result<MountedExtents> {
    if !model.has_sparse_moe_layers() {
        return Err(Error::Unsupported(format!(
            "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
            model.arch_id().canonical_label()
        )));
    }
    let core_fp = core_fingerprint_sha256(core_model_path)?;
    let mut warnings = Vec::new();
    let mut infos = Vec::new();

    let mut gguf_paths: Vec<PathBuf> = args.extents.clone();
    for dir in &args.extent_dirs {
        let (found, warn) = scan_extent_dir(dir)?;
        if let Some(w) = warn {
            warnings.push(w);
        }
        gguf_paths.extend(found);
    }

    let mut parsed: Vec<(PathBuf, ParsedExtentHeader)> = Vec::with_capacity(gguf_paths.len());
    for p in gguf_paths {
        parsed.push((p.clone(), inspect_extent_gguf(&p)?));
    }
    let staging: Option<OpenStagingRead> = match args.mount_staging.as_deref() {
        Some(dir) => Some(StagingDir::open_shared(dir)?),
        None => None,
    };

    if let Some(w) = check_nofile_budget(
        ExtentFdAccounting {
            core_fds,
            mounted_extent_fds: parsed.len() as u64,
            staging_fds: u64::from(staging.is_some()),
        },
        nofile_override,
    )? {
        warnings.push(w);
    }

    let (mut seen_ids, mut seen_docs, mut added_per_layer) =
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for (p, h) in &parsed {
        precheck_layers(
            model, p, &h.meta.id, &h.meta.core_fingerprint_sha256, &core_fp,
            &h.meta.doc_sha256s, &h.meta.target_layers, &h.meta.experts_added_per_layer,
            &mut seen_ids, &mut seen_docs, &mut added_per_layer,
        )?;
    }
    if let Some(st) = staging.as_ref() {
        let m = &st.manifest;
        precheck_layers(
            model, &st.dir, &m.extent_id, &m.core_fingerprint_sha256, &core_fp,
            &m.doc_sha256s, &m.target_layers, &m.experts_added_per_layer,
            &mut seen_ids, &mut seen_docs, &mut added_per_layer,
        )?;
    }

    let dev = model.device;
    let mut mounted_info = Vec::with_capacity(parsed.len());
    let mut next_source_id: usize = 10_000;

    for (path, header) in &parsed {
        let mut f = open_nofollow_regular(path)?;
        let mut offloaded_blob: Option<(usize, Arc<dyn RandomAccessBlob>)> = None;
        for (&layer_u32, &delta_u32) in header
            .meta
            .target_layers
            .iter()
            .zip(&header.meta.experts_added_per_layer)
        {
            let (layer, delta_e) = (layer_u32 as usize, delta_u32 as usize);
            let by_kind: BTreeMap<ExtentTensorKind, &ParsedExtentTensor> = header
                .tensors
                .iter()
                .filter(|t| t.layer == layer_u32)
                .map(|t| (t.kind, t))
                .collect();
            let rw_t = by_kind.get(&ExtentTensorKind::RouterWeight).copied().ok_or_else(|| {
                Error::Format(format!("extent: REFUSED: invalid extent '{}': missing router at layer {layer}", path.display()))
            })?;
            let ext_rw = read_gguf_array_f32(&mut f, rw_t, dev, path)?;
            let ext_rb = by_kind.get(&ExtentTensorKind::RouterBias).copied()
                .map(|t| read_gguf_array_f32(&mut f, t, dev, path)).transpose()?;
            let ext_scale = by_kind.get(&ExtentTensorKind::DownExpsScale).copied()
                .map(|t| read_gguf_array_f32(&mut f, t, dev, path)).transpose()?;
            let ext_epb = by_kind.get(&ExtentTensorKind::ExpProbsBias).copied()
                .map(|t| read_gguf_array_f32(&mut f, t, dev, path)).transpose()?;

            let Some(mut view) = model.sparse_moe_layer_mut(layer) else {
                return Err(Error::Format(format!(
                    "extent: REFUSED: invalid extent '{}': layer {layer} is not a sparse MoE layer",
                    path.display()
                )));
            };
            let (e_core, d_model) = (view.num_experts(), view.hidden_size());
            if ext_rw.shape() != [delta_e, d_model] {
                return Err(Error::Format(format!(
                    "extent: REFUSED: invalid extent '{}': router shape {:?} != [{delta_e}, {d_model}] at layer {layer}",
                    path.display(), ext_rw.shape()
                )));
            }
            if view.is_offloaded() {
                let (src_id, blob) = match &offloaded_blob {
                    Some(pair) => pair.clone(),
                    None => {
                        let id = next_source_id;
                        next_source_id += 1;
                        let pf: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(path, 1, 0)?);
                        offloaded_blob = Some((id, Arc::clone(&pf)));
                        (id, pf)
                    }
                };
                append_offloaded_gguf_layer(layer as u16, e_core, delta_e, path, src_id, &blob, &by_kind, &mut view)?;
            } else {
                let dn_t = by_kind.get(&ExtentTensorKind::DownExps).copied().ok_or_else(|| {
                    Error::Format(format!("extent: REFUSED: invalid extent '{}': missing down_exps at layer {layer}", path.display()))
                })?;
                let ext_dn = read_gguf_experts(&mut f, dn_t, dev, path)?;
                if let Some(gate_slot) = view.gate.as_deref_mut() {
                    let (ext_g, ext_u) = if let Some(gu_t) = by_kind.get(&ExtentTensorKind::GateUpExps).copied() {
                        read_gguf_gate_up_split(&mut f, gu_t, dev, path)?
                    } else {
                        let gt = by_kind.get(&ExtentTensorKind::GateExps).copied().ok_or_else(|| {
                            Error::Format(format!("extent: REFUSED: invalid extent '{}': missing gate_exps at layer {layer}", path.display()))
                        })?;
                        let ut = by_kind.get(&ExtentTensorKind::UpExps).copied().ok_or_else(|| {
                            Error::Format(format!("extent: REFUSED: invalid extent '{}': missing up_exps at layer {layer}", path.display()))
                        })?;
                        (read_gguf_experts(&mut f, gt, dev, path)?, read_gguf_experts(&mut f, ut, dev, path)?)
                    };
                    merge_expert_slot(gate_slot, ext_g, dev, &mut infos)?;
                    merge_expert_slot(view.up, ext_u, dev, &mut infos)?;
                } else {
                    let ut = by_kind.get(&ExtentTensorKind::UpExps).copied().ok_or_else(|| {
                        Error::Format(format!("extent: REFUSED: invalid extent '{}': missing up_exps at layer {layer}", path.display()))
                    })?;
                    let ext_u = read_gguf_experts(&mut f, ut, dev, path)?;
                    merge_expert_slot(view.up, ext_u, dev, &mut infos)?;
                }
                merge_expert_slot(view.down, ext_dn, dev, &mut infos)?;
            }
            extend_router(view.router, &ext_rw, ext_rb.as_ref(), dev)?;
            extend_layer_sidecars(&mut view, e_core, delta_e, ext_scale.as_ref(), ext_epb.as_ref(), dev)?;
        }
        drop(f);
        mounted_info.push(MountedExtentInfo {
            id: header.meta.id.clone(),
            sha256: header.file_sha256.clone(),
            layers: header.meta.target_layers.clone(),
            experts_per_layer: header.meta.experts_added_per_layer.clone(),
            doc_count: header.meta.doc_count,
        });
    }

    let mut locks = Vec::new();
    let staging_fp = if let Some(st_read) = staging {
        let st_tensors = match dev {
            Device::Cpu => SafeTensors::open_with_buffer_limit(&st_read.weights_path, dev, 1 << 30)?,
            Device::Gpu => SafeTensors::open(&st_read.weights_path, dev)?,
        };
        let m = &st_read.manifest;
        for (&layer_u32, &delta_u32) in m.target_layers.iter().zip(&m.experts_added_per_layer) {
            let (layer, delta_e) = (layer_u32 as usize, delta_u32 as usize);
            let ext_rw = st_tensors.get(&ExtentTensorKind::RouterWeight.tensor_name(layer_u32))?;
            let rb_name = ExtentTensorKind::RouterBias.tensor_name(layer_u32);
            let ext_rb = st_tensors.info(&rb_name).is_some().then(|| st_tensors.get(&rb_name)).transpose()?;
            let sc_name = ExtentTensorKind::DownExpsScale.tensor_name(layer_u32);
            let ext_sc = st_tensors.info(&sc_name).is_some().then(|| st_tensors.get(&sc_name)).transpose()?;
            let epb_name = ExtentTensorKind::ExpProbsBias.tensor_name(layer_u32);
            let ext_epb = st_tensors.info(&epb_name).is_some().then(|| st_tensors.get(&epb_name)).transpose()?;
            let ext_dn = Experts::Dense { w: st_tensors.get(&ExtentTensorKind::DownExps.tensor_name(layer_u32))? };
            let Some(mut view) = model.sparse_moe_layer_mut(layer) else {
                return Err(Error::Format(format!(
                    "extent: REFUSED: invalid extent '{}': layer {layer} is not a sparse MoE layer",
                    st_read.dir.display()
                )));
            };
            if view.is_offloaded() {
                return Err(Error::Unsupported(
                    "extent: REFUSED: --mount-staging is unsupported on Rung 2/3 offloaded MoE layers".into(),
                ));
            }
            let (e_core, d_model) = (view.num_experts(), view.hidden_size());
            if ext_rw.shape() != [delta_e, d_model] {
                return Err(Error::Format(format!(
                    "extent: REFUSED: invalid extent '{}': router shape {:?} != [{delta_e}, {d_model}] at layer {layer}",
                    st_read.dir.display(),
                    ext_rw.shape()
                )));
            }
            if let Some(gate_slot) = view.gate.as_deref_mut() {
                let g = Experts::Dense { w: st_tensors.get(&ExtentTensorKind::GateExps.tensor_name(layer_u32))? };
                merge_expert_slot(gate_slot, g, dev, &mut infos)?;
            }
            let u = Experts::Dense { w: st_tensors.get(&ExtentTensorKind::UpExps.tensor_name(layer_u32))? };
            merge_expert_slot(view.up, u, dev, &mut infos)?;
            merge_expert_slot(view.down, ext_dn, dev, &mut infos)?;
            extend_router(view.router, &ext_rw, ext_rb.as_ref(), dev)?;
            extend_layer_sidecars(&mut view, e_core, delta_e, ext_sc.as_ref(), ext_epb.as_ref(), dev)?;
        }
        let fp = StagingFingerprintInfo {
            id: m.extent_id.clone(),
            generation: m.generation,
            step_seq: m.step_seq,
            manifest_sha256: st_read.manifest_sha256.clone(),
        };
        locks.push(st_read.into_lock());
        Some(fp)
    } else {
        None
    };

    let fingerprint_tag = extents_fingerprint_tag(&mounted_info, staging_fp.as_ref());
    let summary = MountedExtentSummary {
        extents: mounted_info,
        staging_mounted: staging_fp.is_some(),
        staging: staging_fp,
        fingerprint_tag,
    };
    Ok(MountedExtents {
        summary,
        warnings,
        infos,
        _locks: locks,
    })
}
