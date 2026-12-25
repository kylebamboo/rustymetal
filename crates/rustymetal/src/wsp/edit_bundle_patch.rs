//! Offline streaming APFS CoW shard patcher (`patch_safetensors_dir_from_edit_bundle`) and JSON
//! report formatter for `edit.safetensors` bundles (`< 500 MiB` peak RAM, zero GPU init).

use super::io::{
    STREAM_CHUNK_BYTES, check_distinct_dirs, create_stage_dir, discover_shards_and_map,
    patch_native_float_bytes, publish_stage_dir, random_hex_16, read_config_num_layers,
    read_config_weight_block_size, split_publish_target, stage_all_sidecars,
    stage_file_cow_or_copy, sync_staged_file, validate_publish_target, write_staged_tensor_bytes,
};
use super::targets::candidate_weight_names;
use super::{EditBundle, EditBundleEntry, EditRegionScale};
use crate::json;
use crate::safetensors::{TensorInfo, parse_header_from_file, read_tensor_bytes_unmapped};
use crate::sha256::Sha256;
use crate::wsp::atomic_io::sync_parent_dir_with;
use crate::{Dtype, Error, Result};
use reference::mxfp8::{
    Mxfp8FeedbackAudit, Mxfp8FeedbackOpts, patch_fp8_bf16scale_in_place,
    patch_fp8_f32scale_in_place, patch_mxfp8_in_place,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Options controlling [`patch_safetensors_dir_from_edit_bundle`].
#[derive(Clone, Debug, PartialEq)]
pub struct PatchEditBundleOpts {
    pub region_scale: EditRegionScale,
    pub mxfp8_opts: Mxfp8FeedbackOpts,
    /// When `true` (default), patch MTP layers (`layer >= num_hidden_layers`) if present in bundle.
    pub include_mtp: bool,
    /// When `true`, stream-copy shards instead of APFS CoW cloning.
    pub copy_shards: bool,
    /// When `true`, skip untouched shards and aux files, writing only modified shards plus
    /// `patch_manifest.json` (`3-60 GB` overlay instead of full repo).
    pub dirty_shards_only: bool,
    /// When `true`, permit routed MoE expert targets in addition to the default safe spine allowlist.
    pub allow_routed_experts: bool,
}

impl Default for PatchEditBundleOpts {
    fn default() -> Self {
        Self {
            region_scale: EditRegionScale::default(),
            mxfp8_opts: Mxfp8FeedbackOpts::default(),
            include_mtp: true,
            copy_shards: false,
            dirty_shards_only: false,
            allow_routed_experts: false,
        }
    }
}

/// Per-tensor audit entry recorded in [`EditBundlePatchReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct PatchedTensorReport {
    pub bundle_key: String,
    pub hf_tensor_name: String,
    pub weight_shard: String,
    pub scale_shard: Option<String>,
    pub format: String,
    pub gain_applied: f64,
    pub audit: Mxfp8FeedbackAudit,
}

/// Summary returned by [`patch_safetensors_dir_from_edit_bundle`].
#[derive(Clone, Debug, PartialEq)]
pub struct EditBundlePatchReport {
    pub wsp_patch_digest: String,
    pub dirty_shards_only: bool,
    pub shards_patched: usize,
    pub shards_cloned: usize,
    pub dirty_shards: Vec<String>,
    pub untouched_shards: Vec<String>,
    pub tensors: Vec<PatchedTensorReport>,
}

enum SpineFormatPlan {
    Mxfp8 {
        scale_shard: String,
        scale_data_start: usize,
        scale_info: TensorInfo,
    },
    Fp8BlockScale {
        scale_shard: String,
        scale_data_start: usize,
        scale_info: TensorInfo,
        block_m: usize,
        block_n: usize,
    },
    NativeFloat(Dtype),
}

struct PlannedTensorPatch<'a> {
    entry: &'a EditBundleEntry,
    gain: f64,
    hf_weight_name: String,
    weight_shard: String,
    weight_data_start: usize,
    weight_info: TensorInfo,
    format: SpineFormatPlan,
}

/// Offline streaming APFS CoW shard patcher applying an `edit.safetensors` [`EditBundle`] to a
/// Hugging Face safetensors directory (`src_dir` -> `out_dir`) with `< 500 MiB` peak RAM and zero
/// GPU initialization. Stages the complete output directory in a sibling temporary directory and
/// publishes it atomically in a single directory `rename` commit point.
pub fn patch_safetensors_dir_from_edit_bundle(
    src_dir: &Path,
    bundle: &EditBundle,
    out_dir: &Path,
    opts: &PatchEditBundleOpts,
) -> Result<EditBundlePatchReport> {
    opts.patch_safetensors_dir_with_sidecars(src_dir, bundle, out_dir, |_| Ok(Vec::new()))
}

impl PatchEditBundleOpts {
    /// Patch `src_dir` with `bundle`, staging all modified shards, untouched shards, auxiliary
    /// files, and caller-generated sidecars (e.g. `wsp_patch_report.json` / `patch_manifest.json`)
    /// inside a sibling temporary directory before publishing `out_dir` atomically in a single
    /// directory `rename` commit point.
    pub fn patch_safetensors_dir_with_sidecars<F>(
        &self,
        src_dir: &Path,
        bundle: &EditBundle,
        out_dir: &Path,
        build_sidecars: F,
    ) -> Result<EditBundlePatchReport>
    where
        F: FnOnce(&EditBundlePatchReport) -> Result<Vec<(String, Vec<u8>)>>,
    {
        self.patch_safetensors_dir_with_hooks(src_dir, bundle, out_dir, build_sidecars, |_| Ok(()))
    }

    #[doc(hidden)]
    pub fn sync_stage_dir_fd_with<S>(
        stage_dir: &Path,
        stage_dir_fd: &File,
        sync_fn: S,
    ) -> Result<()>
    where
        S: FnOnce(&File) -> std::io::Result<()>,
    {
        sync_fn(stage_dir_fd).map_err(|e| Error::Io(format!("{}: {e}", stage_dir.display())))
    }

    #[doc(hidden)]
    pub fn patch_safetensors_dir_with_hooks<F, H>(
        &self,
        src_dir: &Path,
        bundle: &EditBundle,
        out_dir: &Path,
        build_sidecars: F,
        mut on_stage_event: H,
    ) -> Result<EditBundlePatchReport>
    where
        F: FnOnce(&EditBundlePatchReport) -> Result<Vec<(String, Vec<u8>)>>,
        H: FnMut(&str) -> Result<()>,
    {
    let opts = self;
    opts.region_scale.validate()?;
    if bundle.entries.is_empty() {
        return Err(Error::InvalidArgument("edit bundle contains no entries".into()));
    }
    let (_canon_src, resolved_out) = check_distinct_dirs(src_dir, out_dir)?;
    let (shards, weight_map) = discover_shards_and_map(src_dir)?;
    let num_hidden_layers = read_config_num_layers(src_dir);
    let config_weight_block_size = read_config_weight_block_size(src_dir)?;

    let mut shard_headers: HashMap<String, (usize, HashMap<String, TensorInfo>)> = HashMap::new();
    let load_shard_hdr =
        |shard: &str,
         cache: &mut HashMap<String, (usize, HashMap<String, TensorInfo>)>|
         -> Result<(usize, HashMap<String, TensorInfo>)> {
            if let Some(h) = cache.get(shard) {
                return Ok(h.clone());
            }
            let p = std::fs::canonicalize(src_dir.join(shard))
                .map_err(|e| Error::Io(format!("{}: {e}", src_dir.join(shard).display())))?;
            let (ds, tensors, _) = parse_header_from_file(&p)?;
            let map: HashMap<String, TensorInfo> =
                tensors.into_iter().map(|t| (t.name.clone(), t)).collect();
            cache.insert(shard.to_string(), (ds, map.clone()));
            Ok((ds, map))
        };

    let mut plans: Vec<PlannedTensorPatch<'_>> = Vec::new();
    let mut touched_shards: BTreeSet<String> = BTreeSet::new();

    for entry in &bundle.entries {
        if num_hidden_layers.is_some_and(|n| entry.layer >= n) && !opts.include_mtp {
            continue;
        }
        let gain = opts.region_scale.scale_for_layer(entry.layer, num_hidden_layers)?;
        let cands = candidate_weight_names(entry.layer, entry.module);
        let (hf_weight_name, weight_shard) = cands
            .iter()
            .find_map(|c| weight_map.get(c).map(|s| (c.clone(), s.clone())))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "edit bundle tensor {} not found in checkpoint (tried {:?})",
                    entry.bundle_key(),
                    cands
                ))
            })?;
        crate::wsp::ops::check_safe_target_name(&hf_weight_name, opts.allow_routed_experts)?;

        let (w_ds, w_map) = load_shard_hdr(&weight_shard, &mut shard_headers)?;
        let w_info = w_map.get(&hf_weight_name).cloned().ok_or_else(|| {
            Error::Format(format!("shard {weight_shard:?} missing weight tensor {hf_weight_name:?}"))
        })?;
        if w_info.shape != [entry.out_features, entry.in_features] {
            return Err(Error::InvalidArgument(format!(
                "shape mismatch for {hf_weight_name:?}: checkpoint {:?} != bundle [{}, {}]",
                w_info.shape, entry.out_features, entry.in_features
            )));
        }

        if entry.is_valid_noop(gain) {
            continue;
        }
        let format = match w_info.dtype.as_str() {
            "F8_E4M3" => {
                let prefix = hf_weight_name.strip_suffix(".weight").unwrap_or(&hf_weight_name);
                let scale_cands = [format!("{prefix}.weight_scale_inv"), format!("{prefix}.scale")];
                let (scale_name, scale_shard) = scale_cands
                    .iter()
                    .find_map(|c| weight_map.get(c).map(|s| (c.clone(), s.clone())))
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "F8_E4M3 weight {hf_weight_name:?} missing companion scale ({scale_cands:?})"
                        ))
                    })?;
                let (s_ds, s_map) = load_shard_hdr(&scale_shard, &mut shard_headers)?;
                let s_info = s_map.get(&scale_name).cloned().ok_or_else(|| {
                    Error::Format(format!("shard {scale_shard:?} missing scale tensor {scale_name:?}"))
                })?;
                touched_shards.insert(scale_shard.clone());
                match s_info.dtype.as_str() {
                    "U8" | "F8_E8M0" => {
                        if !entry.in_features.is_multiple_of(32) {
                            return Err(Error::InvalidArgument(format!(
                                "MXFP8 weight {hf_weight_name:?} requires in_features % 32 == 0, got {}",
                                entry.in_features
                            )));
                        }
                        if s_info.shape != [entry.out_features, entry.in_features / 32] {
                            return Err(Error::InvalidArgument(format!(
                                "MXFP8 scale {scale_name:?} shape {:?} != [{}, {}]",
                                s_info.shape,
                                entry.out_features,
                                entry.in_features / 32
                            )));
                        }
                        SpineFormatPlan::Mxfp8 {
                            scale_shard,
                            scale_data_start: s_ds,
                            scale_info: s_info,
                        }
                    }
                    "F32" | "BF16" => {
                        let (grid_m, grid_n) = match s_info.shape.as_slice() {
                            &[gm, gn] if gm > 0 && gn > 0 => (gm, gn),
                            &[gm] if gm == entry.out_features => (gm, 1),
                            other => {
                                return Err(Error::InvalidArgument(format!(
                                    "FP8 scale {scale_name:?} unsupported shape {other:?}"
                                )));
                            }
                        };
                        let (block_m, block_n) = if let Some((bm, bn)) = config_weight_block_size {
                            let exp_gm = entry.out_features.div_ceil(bm);
                            let exp_gn = entry.in_features.div_ceil(bn);
                            if (grid_m, grid_n) != (exp_gm, exp_gn) {
                                return Err(Error::InvalidArgument(format!(
                                    "FP8 scale {scale_name:?} grid [{grid_m}, {grid_n}] does not match config weight_block_size [{bm}, {bn}] for weight [{}, {}] (expected [{exp_gm}, {exp_gn}])",
                                    entry.out_features, entry.in_features
                                )));
                            }
                            (bm, bn)
                        } else if grid_m == entry.out_features && grid_n == 1 {
                            (1, entry.in_features)
                        } else if grid_m == 1 && grid_n == entry.in_features {
                            (entry.out_features, 1)
                        } else if grid_m == 1 && grid_n == 1 {
                            (entry.out_features, entry.in_features)
                        } else if grid_m == entry.out_features && grid_n == entry.in_features {
                            (1, 1)
                        } else {
                            return Err(Error::InvalidArgument(format!(
                                "FP8 block scale {scale_name:?} grid [{grid_m}, {grid_n}] for weight [{}, {}] requires explicit quantization_config.weight_block_size in config.json",
                                entry.out_features, entry.in_features
                            )));
                        };
                        SpineFormatPlan::Fp8BlockScale {
                            scale_shard,
                            scale_data_start: s_ds,
                            scale_info: s_info,
                            block_m,
                            block_n,
                        }
                    }
                    other => {
                        return Err(Error::Unsupported(format!(
                            "unsupported FP8 scale dtype {other:?} for {scale_name:?}"
                        )));
                    }
                }
            }
            "BF16" => SpineFormatPlan::NativeFloat(Dtype::BF16),
            "F16" => SpineFormatPlan::NativeFloat(Dtype::F16),
            "F32" => SpineFormatPlan::NativeFloat(Dtype::F32),
            other => {
                return Err(Error::Unsupported(format!(
                    "unsupported spine weight dtype {other:?} for {hf_weight_name:?}"
                )));
            }
        };

        touched_shards.insert(weight_shard.clone());
        plans.push(PlannedTensorPatch {
            entry,
            gain,
            hf_weight_name,
            weight_shard,
            weight_data_start: w_ds,
            weight_info: w_info,
            format,
        });
    }

    let mut canon_shards: BTreeMap<String, PathBuf> = BTreeMap::new();
    for shard in &shards {
        let cs = std::fs::canonicalize(src_dir.join(shard))
            .map_err(|e| Error::Io(format!("{}: {e}", src_dir.join(shard).display())))?;
        if cs == resolved_out || cs.starts_with(&resolved_out) {
            return Err(Error::InvalidArgument(format!(
                "refusing in-place checkpoint overwrite: shard {shard:?} resolves inside out_dir"
            )));
        }
        canon_shards.insert(shard.clone(), cs);
    }

    let shard_name_set: BTreeSet<&str> = shards.iter().map(String::as_str).collect();
    let mut aux_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(src_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?
    {
        let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?;
        let fname = entry.file_name();
        let Some(fname_str) = fname.to_str() else { continue };
        if fname_str.starts_with('.') || shard_name_set.contains(fname_str) {
            continue;
        }
        let p = entry.path();
        if let Ok(md) = std::fs::metadata(&p)
            && md.is_file()
        {
            let cs = std::fs::canonicalize(&p)
                .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
            if cs == resolved_out || cs.starts_with(&resolved_out) {
                return Err(Error::InvalidArgument(format!(
                    "refusing in-place checkpoint overwrite: file {fname_str:?} resolves inside out_dir"
                )));
            }
            aux_files.push((fname_str.to_string(), cs));
        }
    }
    aux_files.sort_by(|a, b| a.0.cmp(&b.0));

    let (raw_parent, out_leaf) = split_publish_target(out_dir, &resolved_out)?;
    validate_publish_target(&raw_parent.join(&out_leaf), out_dir)?;
    if !raw_parent.exists() {
        std::fs::create_dir_all(&raw_parent)
            .map_err(|e| Error::Io(format!("{}: {e}", raw_parent.display())))?;
    }
    let canon_parent = std::fs::canonicalize(&raw_parent)
        .map_err(|e| Error::Io(format!("{}: {e}", raw_parent.display())))?;
    let publish_target = canon_parent.join(&out_leaf);
    validate_publish_target(&publish_target, out_dir)?;

    let rand = random_hex_16();
    let (mut stage_guard, stage_dir, stage_dir_fd, stage_id) =
        create_stage_dir(&canon_parent, &rand)?;
    let mut copy_buf = vec![0u8; STREAM_CHUNK_BYTES];

    let mut staged_shards: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut shards_cloned = 0usize;
    let mut untouched_shards: Vec<String> = Vec::new();
    for (shard, canon_src_shard) in &canon_shards {
        let is_touched = touched_shards.contains(shard);
        if !is_touched && opts.dirty_shards_only {
            untouched_shards.push(shard.clone());
            continue;
        }
        let staged = stage_file_cow_or_copy(
            canon_src_shard,
            &stage_dir,
            &stage_dir_fd,
            shard,
            is_touched,
            opts.copy_shards,
            &mut copy_buf,
        )?;
        if !is_touched {
            shards_cloned += 1;
        }
        staged_shards.insert(shard.clone(), staged);
    }

    let mut digest_hasher = Sha256::new();
    digest_hasher.update(b"rustymetal-wsp-edit-bundle-patch-v1\0");
    digest_hasher.update_u64_le(opts.mxfp8_opts.rounds as u64);
    digest_hasher.update(&[opts.mxfp8_opts.max_scale_bump]);

    let mut reports = Vec::with_capacity(plans.len());
    for plan in &plans {
        let p_scaled: Vec<f64> = plan.entry.p_f64.iter().map(|&v| v * plan.gain).collect();
        if p_scaled.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidArgument(format!(
                "non-finite scaled P factor for {}",
                plan.entry.bundle_key()
            )));
        }
        digest_hasher.update_len_prefixed(plan.entry.bundle_key().as_bytes());
        digest_hasher.update_len_prefixed(plan.hf_weight_name.as_bytes());
        digest_hasher.update_u64_le(plan.gain.to_bits());
        digest_hasher.update_u64_le(plan.entry.rank as u64);
        digest_hasher.update_u64_le(plan.entry.out_features as u64);
        digest_hasher.update_u64_le(plan.entry.in_features as u64);
        for &v in &p_scaled {
            digest_hasher.update_u64_le(v.to_bits());
        }
        for &v in &plan.entry.q_f64 {
            digest_hasher.update_u64_le(v.to_bits());
        }

        let w_staged_path = &staged_shards[&plan.weight_shard];
        let mut w_bytes = read_tensor_bytes_unmapped(
            w_staged_path,
            plan.weight_data_start,
            &plan.weight_info,
        )?;
        let (fmt_label, scale_shard_opt, audit) = match &plan.format {
            SpineFormatPlan::Mxfp8 { scale_shard, scale_data_start, scale_info } => {
                let s_staged_path = &staged_shards[scale_shard];
                let mut s_bytes =
                    read_tensor_bytes_unmapped(s_staged_path, *scale_data_start, scale_info)?;
                let audit = patch_mxfp8_in_place(
                    &mut w_bytes,
                    &mut s_bytes,
                    plan.entry.out_features,
                    plan.entry.in_features,
                    &p_scaled,
                    &plan.entry.q_f64,
                    plan.entry.rank,
                    opts.mxfp8_opts,
                )
                .map_err(|e| {
                    Error::InvalidArgument(format!("MXFP8 patch failed for {}: {e}", plan.hf_weight_name))
                })?;
                write_staged_tensor_bytes(
                    w_staged_path,
                    (plan.weight_data_start + plan.weight_info.begin) as u64,
                    &w_bytes,
                )?;
                on_stage_event("after_weight_write")?;
                write_staged_tensor_bytes(
                    s_staged_path,
                    (*scale_data_start + scale_info.begin) as u64,
                    &s_bytes,
                )?;
                ("MXFP8", Some(scale_shard.clone()), audit)
            }
            SpineFormatPlan::Fp8BlockScale {
                scale_shard,
                scale_data_start,
                scale_info,
                block_m,
                block_n,
            } => {
                let s_staged_path = &staged_shards[scale_shard];
                let mut s_raw =
                    read_tensor_bytes_unmapped(s_staged_path, *scale_data_start, scale_info)?;
                let (fmt_name, audit) = if scale_info.dtype == "F32" {
                    let mut scales_f32: Vec<f32> = s_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    let audit = patch_fp8_f32scale_in_place(
                        &mut w_bytes,
                        &mut scales_f32,
                        plan.entry.out_features,
                        plan.entry.in_features,
                        *block_m,
                        *block_n,
                        &p_scaled,
                        &plan.entry.q_f64,
                        plan.entry.rank,
                        opts.mxfp8_opts,
                    )
                    .map_err(|e| {
                        Error::InvalidArgument(format!(
                            "FP8 block-scale patch failed for {}: {e}",
                            plan.hf_weight_name
                        ))
                    })?;
                    for (dst, &s) in s_raw.as_chunks_mut::<4>().0.iter_mut().zip(&scales_f32) {
                        *dst = s.to_le_bytes();
                    }
                    ("FP8_F32SCALE", audit)
                } else {
                    let mut scales_bf16: Vec<u16> = s_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| u16::from_le_bytes(c))
                        .collect();
                    let audit = patch_fp8_bf16scale_in_place(
                        &mut w_bytes,
                        &mut scales_bf16,
                        plan.entry.out_features,
                        plan.entry.in_features,
                        *block_m,
                        *block_n,
                        &p_scaled,
                        &plan.entry.q_f64,
                        plan.entry.rank,
                        opts.mxfp8_opts,
                    )
                    .map_err(|e| {
                        Error::InvalidArgument(format!(
                            "FP8 block-scale patch failed for {}: {e}",
                            plan.hf_weight_name
                        ))
                    })?;
                    for (dst, &s) in s_raw.as_chunks_mut::<2>().0.iter_mut().zip(&scales_bf16) {
                        *dst = s.to_le_bytes();
                    }
                    ("FP8_BF16SCALE", audit)
                };
                write_staged_tensor_bytes(
                    w_staged_path,
                    (plan.weight_data_start + plan.weight_info.begin) as u64,
                    &w_bytes,
                )?;
                on_stage_event("after_weight_write")?;
                write_staged_tensor_bytes(
                    s_staged_path,
                    (*scale_data_start + scale_info.begin) as u64,
                    &s_raw,
                )?;
                (fmt_name, Some(scale_shard.clone()), audit)
            }
            SpineFormatPlan::NativeFloat(dt) => {
                let audit = patch_native_float_bytes(
                    *dt,
                    &mut w_bytes,
                    plan.entry.out_features,
                    plan.entry.in_features,
                    &p_scaled,
                    &plan.entry.q_f64,
                    plan.entry.rank,
                )?;
                write_staged_tensor_bytes(
                    w_staged_path,
                    (plan.weight_data_start + plan.weight_info.begin) as u64,
                    &w_bytes,
                )?;
                let label = match dt {
                    Dtype::BF16 => "BF16",
                    Dtype::F16 => "F16",
                    Dtype::F32 => "F32",
                    Dtype::U32 => "U32",
                };
                (label, None, audit)
            }
        };

        reports.push(PatchedTensorReport {
            bundle_key: plan.entry.bundle_key(),
            hf_tensor_name: plan.hf_weight_name.clone(),
            weight_shard: plan.weight_shard.clone(),
            scale_shard: scale_shard_opt,
            format: fmt_label.to_string(),
            gain_applied: plan.gain,
            audit,
        });
    }

    for shard in &touched_shards {
        sync_staged_file(&staged_shards[shard], true)?;
    }

    let mut staged_aux_names: BTreeSet<String> = BTreeSet::new();
    if !opts.dirty_shards_only {
        for (fname, canon_src_aux) in &aux_files {
            let _ = stage_file_cow_or_copy(
                canon_src_aux,
                &stage_dir,
                &stage_dir_fd,
                fname,
                false,
                opts.copy_shards,
                &mut copy_buf,
            )?;
            staged_aux_names.insert(fname.clone());
        }
    }
    on_stage_event("after_shards_synced")?;

    let wsp_patch_digest = digest_hasher.finalize_hex();
    let dirty_shards: Vec<String> = touched_shards.into_iter().collect();
    let report = EditBundlePatchReport {
        wsp_patch_digest,
        dirty_shards_only: opts.dirty_shards_only,
        shards_patched: dirty_shards.len(),
        shards_cloned,
        dirty_shards,
        untouched_shards,
        tensors: reports,
    };

    let sidecars = build_sidecars(&report)?;
    stage_all_sidecars(&stage_dir, &sidecars, &canon_shards, &staged_aux_names)?;

    let stage_sync_res = Self::sync_stage_dir_fd_with(&stage_dir, &stage_dir_fd, |fd| {
        match on_stage_event("stage_dir_sync") {
            Ok(()) => fd.sync_all(),
            Err(Error::Io(msg)) => {
                Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, msg))
            }
            Err(other) => Err(std::io::Error::other(other.to_string())),
        }
    });
    drop(stage_dir_fd);
    stage_sync_res?;
    on_stage_event("before_dir_publish")?;
    publish_stage_dir(&mut stage_guard, &stage_dir, stage_id, &publish_target, out_dir)?;
    let _ = sync_parent_dir_with(&canon_parent, |dir| File::open(dir).and_then(|f| f.sync_all()))?;

    Ok(report)
    }
}

fn json_num(v: f64) -> String {
    if v.is_finite() { format!("{v:.9}") } else { "null".to_string() }
}

/// Format `wsp_patch_report.json` with `wsp_patch_digest` and per-tensor `Mxfp8FeedbackAudit`.
pub fn format_patch_report_json(
    model_dir: &Path,
    edit_path: &Path,
    out_dir: &Path,
    report: &EditBundlePatchReport,
) -> String {
    let mut out = String::from("{\n  \"schema_version\": 1,\n  \"wsp_patch_digest\": ");
    json::write_string(&report.wsp_patch_digest, &mut out);
    out.push_str(",\n  \"model_dir\": ");
    json::write_string(&model_dir.to_string_lossy(), &mut out);
    out.push_str(",\n  \"edit_bundle\": ");
    json::write_string(&edit_path.to_string_lossy(), &mut out);
    out.push_str(",\n  \"out_dir\": ");
    json::write_string(&out_dir.to_string_lossy(), &mut out);
    out.push_str(&format!(
        ",\n  \"dirty_shards_only\": {},\n  \"shards_patched\": {},\n  \"shards_cloned\": {},\n  \"tensors\": [\n",
        report.dirty_shards_only, report.shards_patched, report.shards_cloned
    ));
    for (idx, t) in report.tensors.iter().enumerate() {
        out.push_str("    {\n      \"bundle_key\": ");
        json::write_string(&t.bundle_key, &mut out);
        out.push_str(",\n      \"hf_tensor_name\": ");
        json::write_string(&t.hf_tensor_name, &mut out);
        out.push_str(",\n      \"format\": ");
        json::write_string(&t.format, &mut out);
        out.push_str(&format!(
            ",\n      \"gain_applied\": {},\n      \"target_gain_min\": {},\n      \"target_gain_max\": {},\n      \"gain_ratio\": {},\n      \"subspace_rel_err\": {},\n      \"raised_blocks\": {},\n      \"total_blocks\": {},\n      \"orth_rms_delta\": {},\n      \"orth_noise_rel_rms\": {}\n    }}",
            json_num(t.gain_applied),
            json_num(t.audit.target_gain_min),
            json_num(t.audit.target_gain_max),
            json_num(t.audit.gain_ratio),
            json_num(t.audit.subspace_rel_err),
            t.audit.blocks_bumped,
            t.audit.total_blocks,
            json_num(t.audit.orth_rms_delta),
            json_num(t.audit.orth_noise_rel_rms),
        ));
        if idx + 1 < report.tensors.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}

/// Format `patch_manifest.json` for `--dirty-shards-only` overlays.
pub fn format_patch_manifest_json(
    model_dir: &Path,
    edit_path: &Path,
    report: &EditBundlePatchReport,
) -> String {
    let mut out = String::from(
        "{\n  \"schema_version\": 1,\n  \"format\": \"rustymetal.wsp.dirty_shard_overlay/1\",\n  \"wsp_patch_digest\": ",
    );
    json::write_string(&report.wsp_patch_digest, &mut out);
    out.push_str(",\n  \"base_model_dir\": ");
    json::write_string(&model_dir.to_string_lossy(), &mut out);
    out.push_str(",\n  \"edit_bundle\": ");
    json::write_string(&edit_path.to_string_lossy(), &mut out);
    out.push_str(",\n  \"dirty_shards\": [");
    for (i, s) in report.dirty_shards.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        json::write_string(s, &mut out);
    }
    out.push_str("],\n  \"untouched_shards\": [");
    for (i, s) in report.untouched_shards.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        json::write_string(s, &mut out);
    }
    out.push_str("],\n  \"patched_tensors\": [\n");
    for (i, t) in report.tensors.iter().enumerate() {
        out.push_str("    {\"bundle_key\": ");
        json::write_string(&t.bundle_key, &mut out);
        out.push_str(", \"hf_tensor_name\": ");
        json::write_string(&t.hf_tensor_name, &mut out);
        out.push_str(", \"weight_shard\": ");
        json::write_string(&t.weight_shard, &mut out);
        out.push_str(", \"scale_shard\": ");
        match &t.scale_shard {
            Some(s) => json::write_string(s, &mut out),
            None => out.push_str("null"),
        }
        out.push_str(", \"format\": ");
        json::write_string(&t.format, &mut out);
        out.push_str(&format!(", \"gain_applied\": {}}}", json_num(t.gain_applied)));
        if i + 1 < report.tensors.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}
