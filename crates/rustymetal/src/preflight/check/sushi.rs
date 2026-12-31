//! Sushi multi-shard safetensors pack discovery and `.sushi-pull.json` completeness checks (§5).
//!
//! Operates exclusively through pinned `CheckpointDir` handles (root + optional 1-level `loop`
//! child), refusing symlinks/reparse points, FIFOs, nested subdirectories under `loop`,
//! `.pull-incomplete` markers, oversized/malformed manifests, and shard-set or byte-length mismatches.

use crate::json::Json;
use crate::{Error, Result};
use kernels::metal::sys::fs::{CheckpointDir, DirEntryInfo, DirEntryKind, validate_single_component};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;
use std::path::Path;

/// Maximum `.sushi-pull.json` byte length (`64 MiB`).
pub(crate) const MAX_SUSHI_MANIFEST_BYTES: usize = 64 << 20;
/// Maximum rows allowed in `.sushi-pull.json` `files[]`.
pub(crate) const MAX_SUSHI_MANIFEST_ROWS: usize = 4096;
/// Maximum combined entries allowed across root + `loop` directory enumeration.
pub(crate) const MAX_PACK_DIR_ENTRIES: usize = 4096;

pub(crate) const SUSHI_MANIFEST_FILE: &str = ".sushi-pull.json";
pub(crate) const SUSHI_INCOMPLETE_MARKER: &str = ".pull-incomplete";

/// Where a validated safetensors shard lives relative to the pinned pack root.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ShardLocation {
    Root(String),
    Loop(String),
}

impl ShardLocation {
    pub(crate) fn logical_path(&self) -> String {
        match self {
            Self::Root(name) => name.clone(),
            Self::Loop(name) => format!("loop/{name}"),
        }
    }
}

/// Residency / region classification of a Sushi safetensors shard by filename.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SushiShardKind {
    Resident,
    HostOnly,
    Mtp,
}

impl SushiShardKind {
    pub(crate) fn classify(loc: &ShardLocation) -> Self {
        match loc {
            ShardLocation::Loop(_) => Self::Resident,
            ShardLocation::Root(name) => {
                if name.starts_with("ngram-")
                    || name == "engram.safetensors"
                    || name.starts_with("engram-")
                {
                    Self::HostOnly
                } else if name.starts_with("mtp-") {
                    Self::Mtp
                } else {
                    Self::Resident
                }
            }
        }
    }
}

/// One validated shard entry from a Sushi pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SushiShardSpec {
    pub(crate) location: ShardLocation,
    pub(crate) kind: SushiShardKind,
    pub(crate) declared_size: u64,
}

/// Validated Sushi pack inventory holding the pinned `loop` handle (if present) for subsequent opens.
pub(crate) struct DiscoveredSushiPack {
    pub(crate) shards: Vec<SushiShardSpec>,
    pub(crate) loop_dir: Option<CheckpointDir>,
}

/// Deterministic test hooks fired between pinned directory steps for confinement replacement tests.
pub(crate) struct PackPinHooks<'a> {
    pub(crate) after_manifest: Option<&'a mut dyn FnMut()>,
    pub(crate) after_loop_pin: Option<&'a mut dyn FnMut()>,
}

fn is_sushi_pack_marker_entry(entry: &DirEntryInfo) -> bool {
    let n = entry.name.as_str();
    n == SUSHI_MANIFEST_FILE
        || n == SUSHI_INCOMPLETE_MARKER
        || n == "loop"
        || (n.ends_with(".safetensors")
            && (n.starts_with("layer-")
                || n.starts_with("ngram-")
                || n.starts_with("mtp-")
                || n.starts_with("engram-")
                || n == "engram.safetensors"))
}

/// True when the bounded pinned-root entries identify a Sushi multi-shard pack.
pub(crate) fn looks_like_sushi_pack(root_entries: &[DirEntryInfo]) -> bool {
    root_entries.iter().any(is_sushi_pack_marker_entry)
}

/// Parse a declared manifest shard path into a validated `ShardLocation`, refusing traversals,
/// separators, drive/ADS colons, NULs, and unsupported subdirectories (including `mtp/`).
fn parse_manifest_safetensors_location(raw: &str) -> Result<ShardLocation> {
    if raw.is_empty()
        || raw.contains('\\')
        || raw.contains(':')
        || raw.contains('\0')
        || raw.starts_with('/')
    {
        return Err(Error::Format(format!(
            "{SUSHI_MANIFEST_FILE}: invalid path {raw:?}"
        )));
    }
    if let Some((dir, rest)) = raw.split_once('/') {
        if dir == "loop" && !rest.contains('/') {
            validate_single_component(rest)
                .map_err(|e| Error::Format(format!("{SUSHI_MANIFEST_FILE}: {e}")))?;
            return Ok(ShardLocation::Loop(rest.to_string()));
        }
        return Err(Error::Format(format!(
            "{SUSHI_MANIFEST_FILE}: safetensors path {raw:?} is outside supported root/loop scope"
        )));
    }
    validate_single_component(raw)
        .map_err(|e| Error::Format(format!("{SUSHI_MANIFEST_FILE}: {e}")))?;
    Ok(ShardLocation::Root(raw.to_string()))
}

fn validate_non_shard_manifest_path(raw: &str) -> Result<()> {
    if raw.is_empty()
        || raw.contains('\\')
        || raw.contains(':')
        || raw.contains('\0')
        || raw.starts_with('/')
    {
        return Err(Error::Format(format!(
            "{SUSHI_MANIFEST_FILE}: invalid metadata path {raw:?}"
        )));
    }
    for comp in raw.split('/') {
        validate_single_component(comp)
            .map_err(|e| Error::Format(format!("{SUSHI_MANIFEST_FILE}: {e}")))?;
    }
    Ok(())
}

/// Read an already-pinned regular file with descriptor-length + `(limit + 1)` read cap.
pub(crate) fn read_pinned_regular_bounded(
    dir: &CheckpointDir,
    name: &str,
    label: &Path,
    limit: usize,
) -> Result<Option<Vec<u8>>> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", label.display()));
    let f = match dir.open_regular(name) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(e)),
    };
    let meta = f.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(Error::Format(format!("{}: expected a regular file", label.display())));
    }
    if meta.len() > limit as u64 {
        return Err(Error::Format(format!(
            "{}: file size {} exceeds {limit} byte limit",
            label.display(),
            meta.len()
        )));
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(limit));
    f.take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() > limit {
        return Err(Error::Format(format!(
            "{}: file size {} exceeds {limit} byte limit",
            label.display(),
            bytes.len()
        )));
    }
    Ok(Some(bytes))
}

fn parse_pull_manifest(bytes: &[u8], label: &Path) -> Result<BTreeMap<ShardLocation, u64>> {
    let root = crate::json::parse_bytes(bytes)
        .map_err(|e| Error::Format(format!("{}: invalid JSON: {e:?}", label.display())))?;
    let obj = root
        .as_object()
        .ok_or_else(|| Error::Format(format!("{}: manifest root must be an object", label.display())))?;

    let mut seen_keys = BTreeSet::new();
    for (k, _) in obj {
        if !seen_keys.insert(k.as_str()) {
            return Err(Error::Format(format!("{}: duplicate manifest key {k:?}", label.display())));
        }
    }

    let version = root
        .get("version")
        .and_then(Json::as_u64)
        .ok_or_else(|| Error::Format(format!("{}: missing integer version", label.display())))?;
    if !matches!(version, 1 | 2) {
        return Err(Error::Format(format!(
            "{}: unsupported manifest version {version} (expected 1 or 2)",
            label.display()
        )));
    }
    for str_field in ["repo", "commit"] {
        if let Some(v) = root.get(str_field)
            && !v.is_null()
            && v.as_str().is_none()
        {
            return Err(Error::Format(format!(
                "{}: field {str_field:?} must be a string",
                label.display()
            )));
        }
    }
    let files = root
        .get("files")
        .and_then(Json::as_array)
        .ok_or_else(|| Error::Format(format!("{}: missing files array", label.display())))?;
    if files.len() > MAX_SUSHI_MANIFEST_ROWS {
        return Err(Error::Format(format!(
            "{}: files array length {} exceeds {MAX_SUSHI_MANIFEST_ROWS} row limit",
            label.display(),
            files.len()
        )));
    }

    let mut seen_paths = BTreeSet::new();
    let mut shards = BTreeMap::new();
    for (idx, row) in files.iter().enumerate() {
        let Some(row_obj) = row.as_object() else {
            return Err(Error::Format(format!(
                "{}: files[{idx}] must be an object",
                label.display()
            )));
        };
        let mut row_keys = BTreeSet::new();
        for (k, _) in row_obj {
            if !row_keys.insert(k.as_str()) {
                return Err(Error::Format(format!(
                    "{}: files[{idx}] has duplicate key {k:?}",
                    label.display()
                )));
            }
        }
        let path_str = row
            .get("path")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Format(format!("{}: files[{idx}] missing string path", label.display())))?;
        if !seen_paths.insert(path_str.to_string()) {
            return Err(Error::Format(format!(
                "{}: duplicate manifest path {path_str:?}",
                label.display()
            )));
        }
        let size = row
            .get("size")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format(format!("{}: files[{idx}] missing integer size", label.display())))?;

        // Validate optional paired inode/mtime_ns seal metadata.
        let has_inode = row.get("inode").is_some_and(|v| !v.is_null());
        let has_mtime = row.get("mtime_ns").is_some_and(|v| !v.is_null());
        if has_inode != has_mtime {
            return Err(Error::Format(format!(
                "{}: files[{idx}] must pair inode and mtime_ns",
                label.display()
            )));
        }
        if has_inode
            && (row.get("inode").and_then(Json::as_u64).is_none()
                || row
                    .get("mtime_ns")
                    .and_then(Json::as_number)
                    .and_then(crate::json::Number::as_i64)
                    .is_none())
        {
            return Err(Error::Format(format!(
                "{}: files[{idx}] invalid inode/mtime_ns types",
                label.display()
            )));
        }
        for id_key in ["sha256", "etag", "oid", "cid", "content_id"] {
            if let Some(v) = row.get(id_key)
                && !v.is_null()
                && v.as_str().is_none()
            {
                return Err(Error::Format(format!(
                    "{}: files[{idx}].{id_key} must be a string",
                    label.display()
                )));
            }
        }

        if path_str.ends_with(".safetensors") {
            if size == 0 {
                return Err(Error::Format(format!(
                    "{}: safetensors shard {path_str:?} must have positive size",
                    label.display()
                )));
            }
            let loc = parse_manifest_safetensors_location(path_str)?;
            shards.insert(loc, size);
        } else {
            validate_non_shard_manifest_path(path_str)?;
        }
    }

    if shards.is_empty() {
        return Err(Error::Format(format!(
            "{}: manifest declares no safetensors shards",
            label.display()
        )));
    }
    Ok(shards)
}

/// Discover and validate a Sushi multi-shard pack from an already-pinned root directory.
pub(crate) fn discover_pack(
    root_dir: &CheckpointDir,
    root_path: &Path,
    root_entries: &[DirEntryInfo],
    requested_shard: Option<&ShardLocation>,
    mut hooks: Option<&mut PackPinHooks<'_>>,
) -> Result<DiscoveredSushiPack> {
    if root_entries.iter().any(|e| e.name == SUSHI_INCOMPLETE_MARKER) {
        return Err(Error::Format(format!(
            "{}: incomplete Sushi pack ({SUSHI_INCOMPLETE_MARKER} present)",
            root_path.display()
        )));
    }
    let manifest_label = root_path.join(SUSHI_MANIFEST_FILE);
    let manifest_bytes = read_pinned_regular_bounded(
        root_dir,
        SUSHI_MANIFEST_FILE,
        &manifest_label,
        MAX_SUSHI_MANIFEST_BYTES,
    )?
    .ok_or_else(|| {
        Error::Format(format!(
            "{}: recognized Sushi pack is missing {SUSHI_MANIFEST_FILE}",
            root_path.display()
        ))
    })?;
    let declared = parse_pull_manifest(&manifest_bytes, &manifest_label)?;
    if let Some(h) = hooks.as_mut()
        && let Some(cb) = h.after_manifest.as_mut()
    {
        cb();
    }

    let mut discovered = BTreeSet::new();
    let mut has_loop_entry = false;
    for entry in root_entries {
        if entry.name == "loop" {
            if entry.kind != DirEntryKind::Directory {
                return Err(Error::Format(format!(
                    "{}: loop entry must be a real directory (not a symlink or file)",
                    root_path.display()
                )));
            }
            has_loop_entry = true;
        } else if entry.name.ends_with(".safetensors") {
            if entry.kind != DirEntryKind::RegularFile {
                return Err(Error::Format(format!(
                    "{}: shard {:?} is not a regular file",
                    root_path.display(),
                    entry.name
                )));
            }
            discovered.insert(ShardLocation::Root(entry.name.clone()));
        }
    }

    let loop_dir = if has_loop_entry {
        let pinned_loop = root_dir.open_child_dir("loop").map_err(|e| {
            Error::Format(format!("{}: cannot pin loop directory: {e}", root_path.display()))
        })?;
        let remaining = MAX_PACK_DIR_ENTRIES.saturating_sub(root_entries.len());
        let loop_entries = pinned_loop.read_entries(remaining).map_err(|e| {
            Error::Format(format!("{}: cannot enumerate loop directory: {e}", root_path.display()))
        })?;
        if let Some(h) = hooks.as_mut()
            && let Some(cb) = h.after_loop_pin.as_mut()
        {
            cb();
        }
        for entry in &loop_entries {
            if entry.kind == DirEntryKind::Directory {
                return Err(Error::Format(format!(
                    "{}: nested directory loop/{} is forbidden in Sushi pack",
                    root_path.display(),
                    entry.name
                )));
            }
            if entry.kind != DirEntryKind::RegularFile {
                return Err(Error::Format(format!(
                    "{}: loop/{} is not a regular file",
                    root_path.display(),
                    entry.name
                )));
            }
            if entry.name.ends_with(".safetensors") {
                discovered.insert(ShardLocation::Loop(entry.name.clone()));
            }
        }
        Some(pinned_loop)
    } else {
        None
    };

    for loc in declared.keys() {
        if !discovered.contains(loc) {
            return Err(Error::Format(format!(
                "{}: manifest declares missing shard {}",
                root_path.display(),
                loc.logical_path()
            )));
        }
    }
    for loc in &discovered {
        if !declared.contains_key(loc) {
            return Err(Error::Format(format!(
                "{}: unexpected shard {} not declared in {SUSHI_MANIFEST_FILE}",
                root_path.display(),
                loc.logical_path()
            )));
        }
    }
    if let Some(req) = requested_shard
        && !declared.contains_key(req)
    {
        return Err(Error::Format(format!(
            "{}: requested shard {} is not in validated Sushi pack inventory",
            root_path.display(),
            req.logical_path()
        )));
    }

    let shards = declared
        .into_iter()
        .map(|(location, declared_size)| {
            let kind = SushiShardKind::classify(&location);
            SushiShardSpec { location, kind, declared_size }
        })
        .collect();
    Ok(DiscoveredSushiPack { shards, loop_dir })
}
