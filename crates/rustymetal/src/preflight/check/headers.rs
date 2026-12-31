//! Strict pinned-directory, zero-`mmap` header inspection for `preflight::check` (§§2, 5, 6).
//!
//! Never calls `Gguf::open_header_only`, never maps weight payloads, and refuses symlinks/reparse
//! points, FIFOs, traversals, oversized metadata, and unsupported architectures.

use super::inventory::{
    InventoryError, ShardedStTensor, WeightDtypeFacts, build_gguf_inventory,
    build_safetensors_inventory,
};
use super::kv::CheckKvTopology;
use super::kv_topology::{build_gguf_kv_topology, build_hf_kv_topology};
use super::mtp_aux::{InlineMtpAuxSpec, build_gguf_inline_mtp_aux, build_hf_inline_mtp_aux};
use super::sushi::{
    MAX_PACK_DIR_ENTRIES, PackPinHooks, ShardLocation, SushiShardKind, discover_pack,
    looks_like_sushi_pack, read_pinned_regular_bounded,
};
use crate::gguf::{Arch, read_split_tensor_header_strict_hooked};
use crate::json::Json;
use crate::preflight::autotune::ModelByteInventory;
use crate::preflight::autotune::gguf_headers::parse_gguf_meta;
use crate::preflight::autotune::headers::{extract_hf_model_type, parse_hf_config};
use crate::safetensors::hf_files::{CONFIG_FILE, INDEX_FILE};
use crate::safetensors::parse_header_from_fd_with_len;
use kernels::metal::sys::fs::{CheckpointDir, DirEntryInfo, DirEntryKind, validate_single_component};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Cap on checkpoint `config.json` (`4 MiB`).
pub(crate) const MAX_CONFIG_JSON_BYTES: usize = 4 << 20;
/// Cap on `model.safetensors.index.json` (`64 MiB`).
pub(crate) const MAX_INDEX_JSON_BYTES: usize = 64 << 20;

/// Optional deterministic test callbacks fired mid-inspection for root/child replacement tests.
#[derive(Default)]
pub(crate) struct HeaderTestHooks<'a> {
    pub(crate) after_marker_detect: Option<&'a mut dyn FnMut()>,
    pub(crate) after_primary_or_config: Option<&'a mut dyn FnMut()>,
    pub(crate) after_loop_pin: Option<&'a mut dyn FnMut()>,
}

/// Typed header-level refusal before device discovery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HeaderRefusal {
    ModelHeader {
        format: Option<&'static str>,
        arch: Option<String>,
        message: String,
        recommendation: String,
    },
    UnsupportedArch {
        format: &'static str,
        arch: String,
    },
    MissingScaleTensor {
        format: &'static str,
        arch: Option<String>,
        tensor: String,
        expected: String,
    },
}

/// Validated model facts extracted solely from bounded, pinned, zero-`mmap` header reads.
#[derive(Clone, Debug)]
pub(crate) struct InspectedModel {
    pub(crate) format: &'static str,
    pub(crate) arch: Option<String>,
    pub(crate) inventory: ModelByteInventory,
    pub(crate) kv_topology: CheckKvTopology,
    pub(crate) dtypes: WeightDtypeFacts,
    pub(crate) has_dsa: bool,
    pub(crate) inline_mtp_aux: InlineMtpAuxSpec,
    /// Optional explicit override used exclusively by the M8 CLI test seam.
    pub(crate) inline_mtp_aux_override: Option<u64>,
    /// All validated tensor names (used by confinement replacement tests to assert original markers).
    #[cfg(test)]
    pub(crate) tensor_names: Vec<String>,
}

/// Supported Hugging Face `model_type` tags recognized by the safetensors loaders.
fn is_supported_hf_model_type(tag: &str) -> bool {
    matches!(
        tag,
        "llama"
            | "mistral"
            | "mistral3"
            | "ministral3"
            | "mistral4"
            | "mixtral"
            | "phi3"
            | "qwen2"
            | "qwen2_moe"
            | "qwen2moe"
            | "qwen3"
            | "qwen3_moe"
            | "qwen3moe"
            | "qwen3_vl"
            | "qwen3_vl_text"
            | "qwen3_vl_moe"
            | "qwen3_vl_moe_text"
            | "qwen35"
            | "qwen35moe"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen4exp"
            | "gemma3_text"
            | "gemma4"
            | "gemma4_text"
            | "llama4"
            | "inkling2"
            | "inkling2_text"
            | "inkling2_loop"
            | "inkling2_loop_text"
            | "muse-glimmer"
            | "muse_glimmer"
            | "deepseek2"
            | "deepseek_v2"
            | "deepseek_v3"
            | "deepseek41"
            | "kimi_k2"
            | "kimi-linear"
            | "glm5"
            | "glm_5"
            | "glm5next"
            | "glm5-next"
            | "glm4_moe_dsa"
            | "glm4_moe_lite"
            | "glm_moe_dsa"
            | "glm_loop"
            | "glm_loop_text"
            | "gpt-oss"
            | "gpt_oss"
            | "minicpm5_moe"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "lfm2"
            | "lfm2moe"
            | "nemochonk"
            | "nemotron_shortcut"
            | "nanbeige"
    )
}

fn header_err(format: Option<&'static str>, arch: Option<String>, msg: String) -> HeaderRefusal {
    HeaderRefusal::ModelHeader {
        format,
        arch,
        message: msg,
        recommendation: "verify the checkpoint path, file integrity, and permissions".into(),
    }
}

/// Inspect `path` strictly from headers (0 `mmap`, pinned directory handles, bounded reads).
pub(crate) fn inspect_model_headers(
    path: &Path,
    hooks: Option<&mut HeaderTestHooks<'_>>,
) -> core::result::Result<InspectedModel, HeaderRefusal> {
    let sm = std::fs::symlink_metadata(path).map_err(|e| {
        header_err(None, None, format!("{}: {e}", path.display()))
    })?;
    if sm.file_type().is_symlink() {
        return Err(header_err(
            None,
            None,
            format!("{}: refused symbolic link model path", path.display()),
        ));
    }
    if sm.is_dir() {
        return inspect_safetensors_dir(path, hooks);
    }
    if !sm.is_file() {
        return Err(header_err(
            None,
            None,
            format!("{}: expected a regular model file or safetensors directory", path.display()),
        ));
    }
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("gguf") {
        inspect_gguf_file(path, hooks)
    } else if ext.eq_ignore_ascii_case("safetensors") {
        inspect_safetensors_file(path, hooks)
    } else {
        Err(header_err(
            None,
            None,
            format!(
                "{}: unsupported model format (expected .gguf, .safetensors, or safetensors directory)",
                path.display()
            ),
        ))
    }
}

fn inspect_gguf_file(
    path: &Path,
    hooks: Option<&mut HeaderTestHooks<'_>>,
) -> core::result::Result<InspectedModel, HeaderRefusal> {
    let after_primary = hooks.and_then(|h| h.after_primary_or_config.take());
    let header = read_split_tensor_header_strict_hooked(path, after_primary)
        .map_err(|e| header_err(Some("gguf"), None, e.to_string()))?;

    let arch_raw = header
        .get(crate::gguf::keys::ARCHITECTURE)
        .and_then(crate::gguf::Value::as_str)
        .map(str::to_string);
    let arch = match arch_raw {
        Some(ref tag) if !tag.is_empty() => {
            if Arch::check_supported(tag).is_err() {
                return Err(HeaderRefusal::UnsupportedArch {
                    format: "gguf",
                    arch: tag.clone(),
                });
            }
            tag.clone()
        }
        _ => {
            return Err(header_err(
                Some("gguf"),
                None,
                format!("{}: missing general.architecture metadata", path.display()),
            ));
        }
    };

    let meta = parse_gguf_meta(&header, path)
        .map_err(|e| header_err(Some("gguf"), Some(arch.clone()), e.to_string()))?;
    let (inventory, dtypes) = build_gguf_inventory(&header, &meta, &arch).map_err(|e| match e {
        InventoryError::Header(msg) => header_err(Some("gguf"), Some(arch.clone()), msg),
        InventoryError::MissingScale { tensor, expected } => HeaderRefusal::MissingScaleTensor {
            format: "gguf",
            arch: Some(arch.clone()),
            tensor,
            expected,
        },
    })?;
    let kv_topology = build_gguf_kv_topology(&header, &meta, &arch);
    let inline_mtp_aux = build_gguf_inline_mtp_aux(
        &header,
        &meta,
        &kv_topology,
        &arch,
        inventory.mtp_weight_bytes(),
    );
    let has_dsa = inventory.dsa_index_bpt > 0 || inventory.dsa_top_k.is_some();
    #[cfg(test)]
    let tensor_names = header.tensors.iter().map(|t| t.name.clone()).collect();

    Ok(InspectedModel {
        format: "gguf",
        arch: Some(arch),
        inventory,
        kv_topology,
        dtypes,
        has_dsa,
        inline_mtp_aux,
        inline_mtp_aux_override: None,
        #[cfg(test)]
        tensor_names,
    })
}

/// Derive the candidate Sushi pack root for an explicit `loop/<shard>.safetensors` path,
/// normalizing an empty grandparent (`loop/<shard>.safetensors`) to `Path::new(".")`.
pub(crate) fn derive_loop_pack_root(path: &Path) -> Option<&Path> {
    let parent = path.parent()?;
    if parent.file_name().and_then(|s| s.to_str()) != Some("loop") {
        return None;
    }
    let grand = parent.parent()?;
    Some(if grand.as_os_str().is_empty() {
        Path::new(".")
    } else {
        grand
    })
}

fn inspect_safetensors_file(
    path: &Path,
    mut hooks: Option<&mut HeaderTestHooks<'_>>,
) -> core::result::Result<InspectedModel, HeaderRefusal> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| header_err(Some("safetensors"), None, format!("{}: non-UTF-8 filename", path.display())))?;
    validate_single_component(fname)
        .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", path.display())))?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Handle explicit `loop/<shard>.safetensors` inside a Sushi pack by pinning and retaining
    // the parent pack root handle without reopening its pathname.
    if let Some(pack_root) = derive_loop_pack_root(path) {
        let root_dir = CheckpointDir::open(pack_root)
            .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", pack_root.display())))?;
        let root_entries = root_dir
            .read_entries(MAX_PACK_DIR_ENTRIES)
            .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", pack_root.display())))?;
        if looks_like_sushi_pack(&root_entries) {
            if let Some(h) = hooks.as_mut()
                && let Some(cb) = h.after_marker_detect.as_mut()
            {
                cb();
            }
            return inspect_pinned_safetensors_dir(
                pack_root,
                root_dir,
                root_entries,
                Some(ShardLocation::Loop(fname.to_string())),
                true,
                hooks,
            );
        }
    }

    // Pin parent directory once; if it is a Sushi pack, retain the pinned handle and entries.
    let parent_dir = CheckpointDir::open(parent)
        .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", parent.display())))?;
    let parent_entries = parent_dir
        .read_entries(MAX_PACK_DIR_ENTRIES)
        .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", parent.display())))?;
    if looks_like_sushi_pack(&parent_entries) {
        if let Some(h) = hooks.as_mut()
            && let Some(cb) = h.after_marker_detect.as_mut()
        {
            cb();
        }
        return inspect_pinned_safetensors_dir(
            parent,
            parent_dir,
            parent_entries,
            Some(ShardLocation::Root(fname.to_string())),
            true,
            hooks,
        );
    }

    // Standalone single safetensors file + adjacent config.json via the same pinned parent handle.
    let cfg_label = parent.join(CONFIG_FILE);
    let cfg_bytes = read_pinned_regular_bounded(&parent_dir, CONFIG_FILE, &cfg_label, MAX_CONFIG_JSON_BYTES)
        .map_err(|e| header_err(Some("safetensors"), None, e.to_string()))?
        .ok_or_else(|| {
            header_err(
                Some("safetensors"),
                None,
                format!("{}: missing config.json", cfg_label.display()),
            )
        })?;
    if let Some(h) = hooks
        && let Some(cb) = h.after_primary_or_config.as_mut()
    {
        cb();
    }
    let cfg = parse_config_and_check_arch(&cfg_bytes, &cfg_label)?;
    let arch = extract_hf_model_type(&cfg);
    let mut shard_file = parent_dir
        .open_regular(fname)
        .map_err(|e| header_err(Some("safetensors"), arch.clone(), format!("{}: {e}", path.display())))?;
    let ((_, tensors, _), _) = parse_header_from_fd_with_len(&mut shard_file, path)
        .map_err(|e| header_err(Some("safetensors"), arch.clone(), e.to_string()))?;
    let sharded: Vec<ShardedStTensor> = tensors
        .into_iter()
        .map(|info| ShardedStTensor { info, shard_kind: SushiShardKind::Resident })
        .collect();
    finish_safetensors_model(&cfg, arch, &sharded, path)
}

fn inspect_safetensors_dir(
    dir_path: &Path,
    hooks: Option<&mut HeaderTestHooks<'_>>,
) -> core::result::Result<InspectedModel, HeaderRefusal> {
    let root_dir = CheckpointDir::open(dir_path)
        .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", dir_path.display())))?;
    let root_entries = root_dir
        .read_entries(MAX_PACK_DIR_ENTRIES)
        .map_err(|e| header_err(Some("safetensors"), None, format!("{}: {e}", dir_path.display())))?;
    inspect_pinned_safetensors_dir(dir_path, root_dir, root_entries, None, false, hooks)
}

fn inspect_pinned_safetensors_dir(
    dir_path: &Path,
    root_dir: CheckpointDir,
    root_entries: Vec<DirEntryInfo>,
    requested_shard: Option<ShardLocation>,
    require_sushi_pack: bool,
    mut hooks: Option<&mut HeaderTestHooks<'_>>,
) -> core::result::Result<InspectedModel, HeaderRefusal> {
    let cfg_label = dir_path.join(CONFIG_FILE);
    let cfg_bytes = read_pinned_regular_bounded(&root_dir, CONFIG_FILE, &cfg_label, MAX_CONFIG_JSON_BYTES)
        .map_err(|e| header_err(Some("safetensors"), None, e.to_string()))?
        .ok_or_else(|| {
            header_err(
                Some("safetensors"),
                None,
                format!("{}: missing config.json", cfg_label.display()),
            )
        })?;
    let cfg = parse_config_and_check_arch(&cfg_bytes, &cfg_label)?;
    let arch = extract_hf_model_type(&cfg);

    let index_label = dir_path.join(INDEX_FILE);
    let index_map = read_optional_hf_index(&root_dir, &index_label, arch.clone())?;

    let mut raw_tensors = Vec::new();
    let mut shard_tensor_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    if require_sushi_pack || looks_like_sushi_pack(&root_entries) {
        let mut pack_hooks = hooks.as_mut().map(|h| PackPinHooks {
            after_manifest: h.after_primary_or_config.take(),
            after_loop_pin: h.after_loop_pin.take(),
        });
        let pack = discover_pack(
            &root_dir,
            dir_path,
            &root_entries,
            requested_shard.as_ref(),
            pack_hooks.as_mut(),
        )
        .map_err(|e| header_err(Some("safetensors"), arch.clone(), e.to_string()))?;

        for spec in &pack.shards {
            let (mut f, label) = match &spec.location {
                ShardLocation::Root(name) => {
                    let lbl = dir_path.join(name);
                    let f = root_dir.open_regular(name).map_err(|e| {
                        header_err(Some("safetensors"), arch.clone(), format!("{}: {e}", lbl.display()))
                    })?;
                    (f, lbl)
                }
                ShardLocation::Loop(name) => {
                    let lbl = dir_path.join("loop").join(name);
                    let ldir = pack.loop_dir.as_ref().ok_or_else(|| {
                        header_err(Some("safetensors"), arch.clone(), format!("{}: missing pinned loop dir", lbl.display()))
                    })?;
                    let f = ldir.open_regular(name).map_err(|e| {
                        header_err(Some("safetensors"), arch.clone(), format!("{}: {e}", lbl.display()))
                    })?;
                    (f, lbl)
                }
            };
            let ((_, tensors, _), actual_len) = parse_header_from_fd_with_len(&mut f, &label)
                .map_err(|e| header_err(Some("safetensors"), arch.clone(), e.to_string()))?;
            if actual_len != spec.declared_size {
                return Err(header_err(
                    Some("safetensors"),
                    arch.clone(),
                    format!(
                        "{}: shard {} size {actual_len} != manifest declared size {}",
                        dir_path.display(),
                        spec.location.logical_path(),
                        spec.declared_size
                    ),
                ));
            }
            let set = shard_tensor_sets
                .entry(spec.location.logical_path())
                .or_default();
            for info in tensors {
                set.insert(info.name.clone());
                raw_tensors.push(ShardedStTensor { info, shard_kind: spec.kind });
            }
        }
    } else {
        if let Some(h) = hooks.as_mut()
            && let Some(cb) = h.after_primary_or_config.as_mut()
        {
            cb();
        }
        let shard_names: Vec<String> = if let Some(ref idx) = index_map {
            let unique: BTreeSet<String> = idx.values().cloned().collect();
            unique.into_iter().collect()
        } else {
            let mut found = Vec::new();
            for e in &root_entries {
                if e.name.ends_with(".safetensors") {
                    if e.kind != DirEntryKind::RegularFile {
                        return Err(header_err(
                            Some("safetensors"),
                            arch.clone(),
                            format!("{}: shard {:?} is not a regular file", dir_path.display(), e.name),
                        ));
                    }
                    found.push(e.name.clone());
                }
            }
            found.sort();
            found
        };
        if shard_names.is_empty() {
            return Err(header_err(
                Some("safetensors"),
                arch.clone(),
                format!("{}: no safetensors shards found", dir_path.display()),
            ));
        }
        for name in &shard_names {
            let label = dir_path.join(name);
            let mut f = root_dir.open_regular(name).map_err(|e| {
                header_err(Some("safetensors"), arch.clone(), format!("{}: {e}", label.display()))
            })?;
            let ((_, tensors, _), _) = parse_header_from_fd_with_len(&mut f, &label)
                .map_err(|e| header_err(Some("safetensors"), arch.clone(), e.to_string()))?;
            let set = shard_tensor_sets.entry(name.clone()).or_default();
            for info in tensors {
                set.insert(info.name.clone());
                raw_tensors.push(ShardedStTensor { info, shard_kind: SushiShardKind::Resident });
            }
        }
    }

    // Independently enforce HF index tensor-to-shard mappings whenever `model.safetensors.index.json` exists.
    if let Some(ref idx) = index_map {
        for (tensor_name, shard_file) in idx {
            let present = shard_tensor_sets
                .get(shard_file)
                .is_some_and(|set| set.contains(tensor_name));
            if !present {
                return Err(header_err(
                    Some("safetensors"),
                    arch.clone(),
                    format!(
                        "{}: index maps tensor {tensor_name:?} to shard {shard_file:?}, which does not contain it",
                        index_label.display()
                    ),
                ));
            }
        }
    }

    finish_safetensors_model(&cfg, arch, &raw_tensors, dir_path)
}

fn parse_config_and_check_arch(
    bytes: &[u8],
    cfg_label: &Path,
) -> core::result::Result<Json, HeaderRefusal> {
    let cfg = crate::json::parse_bytes(bytes).map_err(|e| {
        header_err(Some("safetensors"), None, format!("{}: invalid JSON: {e:?}", cfg_label.display()))
    })?;
    if cfg.as_object().is_none() {
        return Err(header_err(
            Some("safetensors"),
            None,
            format!("{}: config.json root must be an object", cfg_label.display()),
        ));
    }
    if let Some(tag) = extract_hf_model_type(&cfg)
        && !tag.is_empty()
        && !is_supported_hf_model_type(&tag)
    {
        return Err(HeaderRefusal::UnsupportedArch {
            format: "safetensors",
            arch: tag,
        });
    }
    Ok(cfg)
}

fn read_optional_hf_index(
    root_dir: &CheckpointDir,
    index_label: &Path,
    arch: Option<String>,
) -> core::result::Result<Option<BTreeMap<String, String>>, HeaderRefusal> {
    let Some(bytes) = read_pinned_regular_bounded(root_dir, INDEX_FILE, index_label, MAX_INDEX_JSON_BYTES)
        .map_err(|e| header_err(Some("safetensors"), arch.clone(), e.to_string()))?
    else {
        return Ok(None);
    };
    let root = crate::json::parse_bytes(&bytes).map_err(|e| {
        header_err(
            Some("safetensors"),
            arch.clone(),
            format!("{}: invalid JSON: {e:?}", index_label.display()),
        )
    })?;
    let map = root
        .get("weight_map")
        .and_then(Json::as_object)
        .ok_or_else(|| {
            header_err(
                Some("safetensors"),
                arch.clone(),
                format!("{}: missing weight_map object", index_label.display()),
            )
        })?;
    if map.is_empty() {
        return Err(header_err(
            Some("safetensors"),
            arch.clone(),
            format!("{}: empty weight_map", index_label.display()),
        ));
    }
    let mut out = BTreeMap::new();
    for (tensor_name, val) in map {
        let shard = val.as_str().ok_or_else(|| {
            header_err(
                Some("safetensors"),
                arch.clone(),
                format!("{}: weight_map[{tensor_name:?}] must be a string", index_label.display()),
            )
        })?;
        validate_single_component(shard).map_err(|_| {
            header_err(
                Some("safetensors"),
                arch.clone(),
                format!("{}: invalid shard filename {shard:?}", index_label.display()),
            )
        })?;
        if out.insert(tensor_name.clone(), shard.to_string()).is_some() {
            return Err(header_err(
                Some("safetensors"),
                arch.clone(),
                format!("{}: duplicate weight_map entry {tensor_name:?}", index_label.display()),
            ));
        }
    }
    Ok(Some(out))
}

fn finish_safetensors_model(
    cfg: &Json,
    arch: Option<String>,
    raw_tensors: &[ShardedStTensor],
    source: &Path,
) -> core::result::Result<InspectedModel, HeaderRefusal> {
    let meta = parse_hf_config(cfg, source)
        .map_err(|e| header_err(Some("safetensors"), arch.clone(), e.to_string()))?;
    let (inventory, dtypes) = build_safetensors_inventory(cfg, &meta, raw_tensors).map_err(|e| match e {
        InventoryError::Header(msg) => header_err(Some("safetensors"), arch.clone(), msg),
        InventoryError::MissingScale { tensor, expected } => HeaderRefusal::MissingScaleTensor {
            format: "safetensors",
            arch: arch.clone(),
            tensor,
            expected,
        },
    })?;
    let kv_topology = build_hf_kv_topology(cfg, &meta, arch.as_deref());
    let inline_mtp_aux = build_hf_inline_mtp_aux(
        cfg,
        &meta,
        &kv_topology,
        arch.as_deref(),
        inventory.mtp_weight_bytes(),
    );
    let has_dsa = inventory.dsa_index_bpt > 0 || inventory.dsa_top_k.is_some();
    #[cfg(test)]
    let tensor_names = raw_tensors.iter().map(|t| t.info.name.clone()).collect();

    Ok(InspectedModel {
        format: "safetensors",
        arch,
        inventory,
        kv_topology,
        dtypes,
        has_dsa,
        inline_mtp_aux,
        inline_mtp_aux_override: None,
        #[cfg(test)]
        tensor_names,
    })
}

/// Resolve an explicit safetensors file path's logical parent directory for display labels.
#[allow(dead_code)]
pub(crate) fn display_parent(path: &Path) -> PathBuf {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}
