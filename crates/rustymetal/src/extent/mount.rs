//! Fail-closed virtual MoE extent mounting onto [`LlamaModel`] (resident 1-launch collapse,
//! OOB-`NaN`-safe 2-bucket split dispatch, and offloaded `VirtualExpertSegment` registration).
//!
//! Strictly 2-phase atomic: all headers, FDs, router buffer caps, control tensors (`F32` +
//! `is_finite()`), shapes, sidecars, offloaded segments, and batched concatenations are validated
//! and built BEFORE mutating any layer of `LlamaModel` or `MoeOffloadStore`.

use super::cli::ExtentCliArgs;
use super::compat::{RouterSymmetryTransform, model_core_compat_sha256};
use super::format::{ExtentTensorKind, ParsedExtentHeader, ParsedExtentTensor, inspect_extent_gguf};
use super::mount_io::{
    CoreLayerSnapshot, build_offloaded_gguf_segments, check_sidecar_compatibility,
    extend_opt_vec_f32_many, extend_router_many, invalid_mount, precheck_layers,
    read_gguf_array_f32, read_gguf_experts, read_gguf_gate_up_split, record_split_info,
    snapshot_core_layer, validate_resident_expert_dims, validate_staging_control_f32,
    validate_staging_experts,
};
pub use super::mount_io::{estimate_core_fds, precheck_extent_paths_and_fds};
use super::preflight::{ExtentFdAccounting, check_nofile_budget, router_wired_bytes};
use super::staging::{OpenStagingRead, StagingDir};
use super::{
    core_fingerprint_sha256, extents_fingerprint_tag, open_nofollow_regular, scan_extent_dir,
};
use crate::moe::{Experts, combine_experts_many};
use crate::moe_store::{ComponentRole, VirtualExpertSegment};
use crate::nn::{Linear, LlamaModel};
use crate::ple_store::{PreadFile, RandomAccessBlob};
use crate::safetensors::SafeTensors;
use crate::{Array, Device, Error, Result};
use kernels::metal::sys::FileLock;
use std::collections::BTreeMap;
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

/// Staged per-layer updates collected across all sealed extents and optional staging.
struct PendingLayer {
    e_cursor: usize,
    delta_es: Vec<usize>,
    router_ws: Vec<Array>,
    router_bs: Vec<Option<Array>>,
    scales: Vec<Option<Array>>,
    epbs: Vec<Option<Array>>,
    gates: Vec<Experts>,
    ups: Vec<Experts>,
    downs: Vec<Experts>,
    offload_batches: Vec<(usize, Vec<(ComponentRole, VirtualExpertSegment)>)>,
}

impl PendingLayer {
    fn new(e_core: usize) -> Self {
        Self {
            e_cursor: e_core,
            delta_es: Vec::new(),
            router_ws: Vec::new(),
            router_bs: Vec::new(),
            scales: Vec::new(),
            epbs: Vec::new(),
            gates: Vec::new(),
            ups: Vec::new(),
            downs: Vec::new(),
            offload_batches: Vec::new(),
        }
    }
}

/// Pre-built infallible commit payload for one MoE layer (built in Phase 1, applied in Phase 2).
struct PreparedLayerCommit {
    final_num_experts: usize,
    router: Linear,
    down_exps_scale: Option<Array>,
    exp_probs_b: Option<Array>,
    resident_experts: Option<(Option<Experts>, Experts, Experts)>,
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
    mount_extents_onto_model_with_transforms(
        model,
        core_model_path,
        args,
        core_fds,
        nofile_override,
        &BTreeMap::new(),
    )
}

/// Same as [`mount_extents_onto_model`] plus optional per-layer symmetric router temperature and
/// orthogonal alignment transforms (`s_l * R_l`) applied identically to both base and extent `F32`
/// routers (`approved-spec.md` §8.1 `b1aa8b41` cross-link).
pub fn mount_extents_onto_model_with_transforms(
    model: &mut LlamaModel,
    core_model_path: &Path,
    args: &ExtentCliArgs,
    core_fds: u64,
    nofile_override: Option<u64>,
    router_transforms: &BTreeMap<usize, RouterSymmetryTransform>,
) -> Result<MountedExtents> {
    if !model.has_sparse_moe_layers() {
        return Err(Error::Unsupported(format!(
            "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
            model.arch_id().canonical_label()
        )));
    }
    let core_fp = core_fingerprint_sha256(core_model_path)?;
    let core_compat = if args.allow_quant_transfer {
        Some(model_core_compat_sha256(model)?)
    } else {
        None
    };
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
            &h.meta.core_compat_sha256, core_compat.as_deref(), args.allow_quant_transfer,
            &h.meta.doc_sha256s, &h.meta.target_layers, &h.meta.experts_added_per_layer,
            &mut seen_ids, &mut seen_docs, &mut added_per_layer, &mut infos,
        )?;
    }
    if let Some(st) = staging.as_ref() {
        let m = &st.manifest;
        precheck_layers(
            model, &st.dir, &m.extent_id, &m.core_fingerprint_sha256, &core_fp,
            &m.core_compat_sha256, core_compat.as_deref(), args.allow_quant_transfer,
            &m.doc_sha256s, &m.target_layers, &m.experts_added_per_layer,
            &mut seen_ids, &mut seen_docs, &mut added_per_layer, &mut infos,
        )?;
    }

    // Snapshot every touched Core layer (read-only) and verify router buffer length upfront.
    let mut snapshots: BTreeMap<usize, CoreLayerSnapshot> = BTreeMap::new();
    let mut pending: BTreeMap<usize, PendingLayer> = BTreeMap::new();
    for &layer in added_per_layer.keys() {
        let snap = snapshot_core_layer(model, layer, core_model_path)?;
        pending.insert(layer, PendingLayer::new(snap.e_core));
        snapshots.insert(layer, snap);
    }
    let max_buf = match model.device {
        Device::Gpu => crate::context().ok().map(|c| c.max_buffer_length as u64),
        Device::Cpu => None,
    };
    let mut router_spec_rows = Vec::with_capacity(added_per_layer.len());
    for (&layer, &sum_de) in &added_per_layer {
        let snap = &snapshots[&layer];
        let any_bias = snap.has_core_router_bias
            || snap.has_core_epb
            || parsed.iter().any(|(_, h)| {
                h.tensors.iter().any(|t| {
                    t.layer as usize == layer
                        && matches!(
                            t.kind,
                            ExtentTensorKind::RouterBias | ExtentTensorKind::ExpProbsBias
                        )
                })
            });
        router_spec_rows.push((snap.e_core, sum_de, snap.d_model, snap.has_core_scale, any_bias));
    }
    for (&layer, tf) in router_transforms {
        let d = snapshots
            .get(&layer)
            .map(|s| s.d_model)
            .ok_or_else(|| {
                invalid_mount(
                    core_model_path,
                    format!("router transform layer {layer} has no mounted extent"),
                )
            })?;
        tf.validate(d)?;
    }
    router_wired_bytes(&router_spec_rows, max_buf)?;

    // Fail closed up front if `--mount-staging` targets any offloaded MoE layer.
    if let Some(st_read) = staging.as_ref() {
        for &layer_u32 in &st_read.manifest.target_layers {
            let layer = layer_u32 as usize;
            if snapshots[&layer].offload.is_some() {
                return Err(Error::Unsupported(
                    "extent: REFUSED: --mount-staging is unsupported on Rung 2/3 offloaded MoE layers".into(),
                ));
            }
        }
    }

    let dev = model.device;
    let mut mounted_info = Vec::with_capacity(parsed.len());
    let mut next_source_id: usize = 10_000;

    // Phase 1a: Load and validate all sealed `.extent.gguf` tensors without mutating `model`.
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
            let snap = &snapshots[&layer];
            let pl = pending
                .get_mut(&layer)
                .ok_or_else(|| Error::Internal(format!("missing pending layer {layer}")))?;
            let by_kind: BTreeMap<ExtentTensorKind, &ParsedExtentTensor> = header
                .tensors
                .iter()
                .filter(|t| t.layer == layer_u32)
                .map(|t| (t.kind, t))
                .collect();
            let rw_t = by_kind.get(&ExtentTensorKind::RouterWeight).copied().ok_or_else(|| {
                invalid_mount(path, format!("missing router at layer {layer}"))
            })?;
            let ext_rw = read_gguf_array_f32(&mut f, rw_t, dev, path)?;
            if ext_rw.shape() != [delta_e, snap.d_model] {
                return Err(invalid_mount(
                    path,
                    format!(
                        "router shape {:?} != [{delta_e}, {}] at layer {layer}",
                        ext_rw.shape(),
                        snap.d_model
                    ),
                ));
            }
            let ext_rb = by_kind
                .get(&ExtentTensorKind::RouterBias)
                .copied()
                .map(|t| read_gguf_array_f32(&mut f, t, dev, path))
                .transpose()?;
            if let Some(ref rb) = ext_rb
                && rb.shape() != [delta_e]
            {
                return Err(invalid_mount(
                    path,
                    format!("router bias shape {:?} != [{delta_e}] at layer {layer}", rb.shape()),
                ));
            }
            let ext_scale = by_kind
                .get(&ExtentTensorKind::DownExpsScale)
                .copied()
                .map(|t| read_gguf_array_f32(&mut f, t, dev, path))
                .transpose()?;
            if let Some(ref sc) = ext_scale
                && sc.shape() != [delta_e]
            {
                return Err(invalid_mount(
                    path,
                    format!("down_exps.scale shape {:?} != [{delta_e}] at layer {layer}", sc.shape()),
                ));
            }
            let ext_epb = by_kind
                .get(&ExtentTensorKind::ExpProbsBias)
                .copied()
                .map(|t| read_gguf_array_f32(&mut f, t, dev, path))
                .transpose()?;
            if let Some(ref epb) = ext_epb
                && epb.shape() != [delta_e]
            {
                return Err(invalid_mount(
                    path,
                    format!("exp_probs_b shape {:?} != [{delta_e}] at layer {layer}", epb.shape()),
                ));
            }
            check_sidecar_compatibility(
                layer,
                path,
                snap.has_core_scale,
                snap.has_core_epb,
                ext_scale.is_some(),
                ext_epb.is_some(),
            )?;

            if let Some(ref off) = snap.offload {
                let (src_id, blob) = match &offloaded_blob {
                    Some(pair) => pair.clone(),
                    None => {
                        let id = next_source_id;
                        next_source_id += 1;
                        let pf_file = open_nofollow_regular(path)?;
                        let pf: Arc<dyn RandomAccessBlob> =
                            Arc::new(PreadFile::from_open_file(pf_file, path.clone(), 1, 0)?);
                        offloaded_blob = Some((id, Arc::clone(&pf)));
                        (id, pf)
                    }
                };
                let segs = build_offloaded_gguf_segments(
                    off.phys_layer,
                    layer,
                    pl.e_cursor,
                    delta_e,
                    path,
                    src_id,
                    &blob,
                    &off.core_specs,
                    &by_kind,
                )?;
                pl.offload_batches.push((delta_e, segs));
            } else {
                let dn_t = by_kind.get(&ExtentTensorKind::DownExps).copied().ok_or_else(|| {
                    invalid_mount(path, format!("missing down_exps at layer {layer}"))
                })?;
                let ext_dn = read_gguf_experts(&mut f, dn_t, dev, path)?;
                validate_resident_expert_dims(&ext_dn, delta_e, snap.down_dims, "down", layer, path)?;
                if let Some(g_dims) = snap.gate_dims {
                    let (ext_g, ext_u) = if let Some(gu_t) = by_kind.get(&ExtentTensorKind::GateUpExps).copied() {
                        read_gguf_gate_up_split(&mut f, gu_t, dev, path)?
                    } else {
                        let gt = by_kind.get(&ExtentTensorKind::GateExps).copied().ok_or_else(|| {
                            invalid_mount(path, format!("missing gate_exps at layer {layer}"))
                        })?;
                        let ut = by_kind.get(&ExtentTensorKind::UpExps).copied().ok_or_else(|| {
                            invalid_mount(path, format!("missing up_exps at layer {layer}"))
                        })?;
                        (read_gguf_experts(&mut f, gt, dev, path)?, read_gguf_experts(&mut f, ut, dev, path)?)
                    };
                    validate_resident_expert_dims(&ext_g, delta_e, g_dims, "gate", layer, path)?;
                    validate_resident_expert_dims(&ext_u, delta_e, snap.up_dims, "up", layer, path)?;
                    pl.gates.push(ext_g);
                    pl.ups.push(ext_u);
                } else {
                    let ut = by_kind.get(&ExtentTensorKind::UpExps).copied().ok_or_else(|| {
                        invalid_mount(path, format!("missing up_exps at layer {layer}"))
                    })?;
                    let ext_u = read_gguf_experts(&mut f, ut, dev, path)?;
                    validate_resident_expert_dims(&ext_u, delta_e, snap.up_dims, "up", layer, path)?;
                    pl.ups.push(ext_u);
                }
                pl.downs.push(ext_dn);
            }
            pl.e_cursor += delta_e;
            pl.delta_es.push(delta_e);
            pl.router_ws.push(ext_rw);
            pl.router_bs.push(ext_rb);
            pl.scales.push(ext_scale);
            pl.epbs.push(ext_epb);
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

    // Phase 1b: Load and strictly validate all `--mount-staging` tensors without mutating `model`.
    let mut locks = Vec::new();
    let staging_fp = if let Some(st_read) = staging {
        let st_tensors = match dev {
            Device::Cpu => SafeTensors::open_with_buffer_limit(&st_read.weights_path, dev, 1 << 30)?,
            Device::Gpu => SafeTensors::open(&st_read.weights_path, dev)?,
        };
        let m = &st_read.manifest;
        for (&layer_u32, &delta_u32) in m.target_layers.iter().zip(&m.experts_added_per_layer) {
            let (layer, delta_e) = (layer_u32 as usize, delta_u32 as usize);
            let snap = &snapshots[&layer];
            let pl = pending
                .get_mut(&layer)
                .ok_or_else(|| Error::Internal(format!("missing pending layer {layer}")))?;
            let ext_rw = validate_staging_control_f32(
                &st_tensors,
                &ExtentTensorKind::RouterWeight.tensor_name(layer_u32),
                &[delta_e, snap.d_model],
                &st_read.dir,
            )?;
            let rb_name = ExtentTensorKind::RouterBias.tensor_name(layer_u32);
            let ext_rb = st_tensors
                .info(&rb_name)
                .is_some()
                .then(|| validate_staging_control_f32(&st_tensors, &rb_name, &[delta_e], &st_read.dir))
                .transpose()?;
            let sc_name = ExtentTensorKind::DownExpsScale.tensor_name(layer_u32);
            let ext_sc = st_tensors
                .info(&sc_name)
                .is_some()
                .then(|| validate_staging_control_f32(&st_tensors, &sc_name, &[delta_e], &st_read.dir))
                .transpose()?;
            let epb_name = ExtentTensorKind::ExpProbsBias.tensor_name(layer_u32);
            let ext_epb = st_tensors
                .info(&epb_name)
                .is_some()
                .then(|| validate_staging_control_f32(&st_tensors, &epb_name, &[delta_e], &st_read.dir))
                .transpose()?;
            check_sidecar_compatibility(
                layer,
                &st_read.dir,
                snap.has_core_scale,
                snap.has_core_epb,
                ext_sc.is_some(),
                ext_epb.is_some(),
            )?;

            if let Some(g_dims) = snap.gate_dims {
                let g = validate_staging_experts(
                    &st_tensors,
                    &ExtentTensorKind::GateExps.tensor_name(layer_u32),
                    delta_e,
                    g_dims,
                    &st_read.dir,
                )?;
                pl.gates.push(g);
            }
            let u = validate_staging_experts(
                &st_tensors,
                &ExtentTensorKind::UpExps.tensor_name(layer_u32),
                delta_e,
                snap.up_dims,
                &st_read.dir,
            )?;
            let dn = validate_staging_experts(
                &st_tensors,
                &ExtentTensorKind::DownExps.tensor_name(layer_u32),
                delta_e,
                snap.down_dims,
                &st_read.dir,
            )?;
            pl.ups.push(u);
            pl.downs.push(dn);
            pl.e_cursor += delta_e;
            pl.delta_es.push(delta_e);
            pl.router_ws.push(ext_rw);
            pl.router_bs.push(ext_rb);
            pl.scales.push(ext_sc);
            pl.epbs.push(ext_epb);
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

    // Phase 1c: Pre-validate all offloaded layer batches before building or mutating anything.
    for (&layer, pl) in &pending {
        if let Some(ref off) = snapshots[&layer].offload
            && !pl.offload_batches.is_empty()
        {
            off.store.validate_layer_extents_batches(off.phys_layer, &pl.offload_batches)?;
        }
    }

    // Phase 1d: Batch-build all merged resident weights, routers, and sidecars without mutating `model`.
    let mut commits: BTreeMap<usize, PreparedLayerCommit> = BTreeMap::new();
    for (&layer, pl) in &pending {
        let snap = &snapshots[&layer];
        let Some(view) = model.sparse_moe_layer_mut(layer) else {
            return Err(invalid_mount(core_model_path, format!("layer {layer} disappeared")));
        };
        let router = extend_router_many(
            view.router,
            &pl.router_ws,
            &pl.router_bs,
            &pl.delta_es,
            router_transforms.get(&layer),
            dev,
        )?;
        let down_exps_scale = if snap.has_core_scale {
            let core_sc = view.down_exps_scale.as_deref().and_then(Option::as_ref);
            extend_opt_vec_f32_many(core_sc, snap.e_core, &pl.scales, &pl.delta_es, 1.0, dev)?
        } else {
            None
        };
        let exp_probs_b = if snap.has_core_epb {
            let core_epb = view
                .exp_probs_b_req
                .as_deref()
                .or_else(|| view.exp_probs_b_opt.as_deref().and_then(Option::as_ref));
            extend_opt_vec_f32_many(core_epb, snap.e_core, &pl.epbs, &pl.delta_es, 0.0, dev)?
        } else {
            None
        };
        let resident_experts = if snap.offload.is_none() {
            let gate_out = if snap.has_gate {
                let g_slot = view
                    .gate
                    .as_deref()
                    .ok_or_else(|| Error::Internal(format!("missing gate slot at layer {layer}")))?;
                let (merged, collapsed) = combine_experts_many(g_slot.clone(), pl.gates.clone(), dev)?;
                record_split_info(g_slot, &pl.gates, collapsed, &mut infos);
                Some(merged)
            } else {
                None
            };
            let (up_merged, up_col) = combine_experts_many(view.up.clone(), pl.ups.clone(), dev)?;
            record_split_info(view.up, &pl.ups, up_col, &mut infos);
            let (dn_merged, dn_col) = combine_experts_many(view.down.clone(), pl.downs.clone(), dev)?;
            record_split_info(view.down, &pl.downs, dn_col, &mut infos);
            Some((gate_out, up_merged, dn_merged))
        } else {
            None
        };
        commits.insert(
            layer,
            PreparedLayerCommit {
                final_num_experts: pl.e_cursor,
                router,
                down_exps_scale,
                exp_probs_b,
                resident_experts,
            },
        );
    }

    // Phase 2: Commit offloaded segments (already pre-validated) and swap prepared resident tensors.
    for (&layer, pl) in &pending {
        if let Some(ref off) = snapshots[&layer].offload
            && !pl.offload_batches.is_empty()
        {
            off.store.append_layer_extents_batches(off.phys_layer, &pl.offload_batches)?;
        }
    }
    for (layer, commit) in commits {
        let Some(view) = model.sparse_moe_layer_mut(layer) else {
            return Err(Error::Internal(format!("layer {layer} missing during commit")));
        };
        *view.router = commit.router;
        if let Some(sc) = commit.down_exps_scale
            && let Some(slot) = view.down_exps_scale
        {
            *slot = Some(sc);
        }
        if let Some(epb) = commit.exp_probs_b {
            if let Some(slot) = view.exp_probs_b_opt {
                *slot = Some(epb);
            } else if let Some(req) = view.exp_probs_b_req {
                *req = epb;
            }
        }
        if let Some((gate_opt, up_ex, dn_ex)) = commit.resident_experts {
            if let (Some(g_slot), Some(g_new)) = (view.gate, gate_opt) {
                *g_slot = g_new;
            }
            *view.up = up_ex;
            *view.down = dn_ex;
        } else {
            if let Some(Experts::Offloaded(g)) = view.gate {
                g.num_experts = commit.final_num_experts;
            }
            if let Experts::Offloaded(u) = view.up {
                u.num_experts = commit.final_num_experts;
            }
            if let Experts::Offloaded(d) = view.down {
                d.num_experts = commit.final_num_experts;
            }
        }
    }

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
