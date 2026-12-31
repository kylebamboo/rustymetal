//! Fail-closed path normalization, file-identity comparison, reserved-path overlap checks,
//! and checkpoint byte-size accounting for training telemetry and kernel traces.

use crate::gguf::{
    MAX_GGUF_HEADER_BYTES, MAX_PRECHECK_SPLIT_SHARDS, SplitSiblingsOutcome,
    parse_header_from_file_bounded, split_sibling_paths_bounded,
};
use crate::lora::checkpoint::{CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, periodic_parent_root};
use crate::lora::{CONFIG_FILE, EMA_STATE_FILE, NB_LORA_STATE_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::nn::{BoundedShardsOutcome, Weights};
use crate::{Error, Result};
use kernels::metal::sys::fs::{FileId, path_file_id};
use std::path::{Component, Path, PathBuf};

/// Upper bound on `model.safetensors.index.json` size read during pre-load overlap discovery.
const MAX_PRELOAD_INDEX_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on direct directory entries inspected during pre-load discovery.
const MAX_PRELOAD_DIR_ENTRIES: usize = 4096;
/// Upper bound on periodic `checkpoints/step-*` subdirectories inspected pre-load.
const MAX_PRELOAD_CKPT_DIRS: usize = 256;

/// Explicit safety budgets enforced during pre-load input-identity discovery.
#[derive(Copy, Clone, Debug)]
pub(crate) struct DiscoveryBudget {
    pub max_index_bytes: u64,
    pub max_dir_entries: usize,
    pub max_ckpt_dirs: usize,
    pub max_split_shards: usize,
    pub max_gguf_header_bytes: usize,
}

impl DiscoveryBudget {
    pub(crate) const DEFAULT: Self = Self {
        max_index_bytes: MAX_PRELOAD_INDEX_BYTES,
        max_dir_entries: MAX_PRELOAD_DIR_ENTRIES,
        max_ckpt_dirs: MAX_PRELOAD_CKPT_DIRS,
        max_split_shards: MAX_PRECHECK_SPLIT_SHARDS,
        max_gguf_header_bytes: MAX_GGUF_HEADER_BYTES,
    };
}

const RESERVED_MODEL_FILES: [&str; 11] = [
    "model.safetensors.index.json",
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
];

const RESERVED_ADAPTER_FILES: [&str; 10] = [
    WEIGHTS_FILE,
    CONFIG_FILE,
    OPTIMIZER_STATE_FILE,
    EMA_STATE_FILE,
    NB_LORA_STATE_FILE,
    TRAINER_STATE_FILE,
    "dpo_ref_meta.json",
    "loop_depth_ref.json",
    "loop_depth_history.jsonl",
    "loop_depth_abort.json",
];

/// True when `path` uses explicit trailing directory syntax (`/` or `/.`) that
/// `normalize_lexical_path` would otherwise strip before opening a file.
pub(crate) fn has_trailing_separator(path: &Path) -> bool {
    let bytes = path.as_os_str().as_encoded_bytes();
    bytes.ends_with(b"/")
        || bytes.ends_with(b"/.")
        || (cfg!(windows) && (bytes.ends_with(b"\\") || bytes.ends_with(b"\\.")))
}

/// Strip redundant trailing `/` and non-leading `.` segments while preserving `..` and root.
pub(crate) fn normalize_lexical_path(path: &Path) -> PathBuf {
    PathBuf::from_iter(path.components())
}

/// Anchor `path` to `current_dir`, resolve existing ancestors via `fs::canonicalize` (collapsing
/// `/tmp` vs `/private/tmp` and symlinked parents), follow dangling symlinks up to 16 hops so
/// overlaps are still detected before weight load, and collapse non-existent tail lexically
/// without creating any directories.
pub fn normalize_resolved_path(path: &Path) -> Result<PathBuf> {
    let mut cur = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| Error::Io(format!("current_dir: {e}")))?
            .join(path)
    };
    for _ in 0..16 {
        if let Ok(canon) = std::fs::canonicalize(&cur) {
            return Ok(canon);
        }
        let lex = normalize_lexical_path(&cur);
        if let Ok(md) = std::fs::symlink_metadata(&lex)
            && md.file_type().is_symlink()
            && let Ok(target) = std::fs::read_link(&lex)
        {
            cur = if target.is_absolute() {
                target
            } else {
                lex.parent().map_or_else(|| target.clone(), |p| p.join(&target))
            };
            continue;
        }
        break;
    }
    if let Ok(canon) = std::fs::canonicalize(&cur) {
        return Ok(canon);
    }
    let comps: Vec<Component<'_>> = cur.components().collect();
    for split in (1..comps.len()).rev() {
        let prefix: PathBuf = comps[..split].iter().collect();
        if let Ok(mut base) = std::fs::canonicalize(&prefix) {
            for &c in &comps[split..] {
                match c {
                    Component::CurDir => {}
                    Component::ParentDir => {
                        base.pop();
                    }
                    Component::Normal(s) => base.push(s),
                    Component::RootDir | Component::Prefix(_) => {}
                }
            }
            return Ok(base);
        }
    }
    let mut out = PathBuf::new();
    for c in comps {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

/// Returns `true` if `a` and `b` resolve to the same canonical path OR refer to the same
/// underlying inode `(dev, ino)` (catching hardlinks and symlinks).
pub fn same_file_identity(a: &Path, b: &Path) -> Result<bool> {
    let ra = normalize_resolved_path(a)?;
    let rb = normalize_resolved_path(b)?;
    if ra == rb {
        return Ok(true);
    }
    if let (Ok(ia), Ok(ib)) = (path_file_id(a), path_file_id(b))
        && ia == ib
    {
        return Ok(true);
    }
    Ok(false)
}

/// Returns `true` if `diag` and `other` share file identity OR either resolved path is a
/// component-wise ancestor/descendant of the other (catching `<out>/checkpoints/...` and nested
/// files inside an empty `--yield-on-file` directory while permitting sibling names like
/// `<out>_telemetry.jsonl`).
pub fn paths_overlap(diag: &Path, other: &Path) -> Result<bool> {
    if same_file_identity(diag, other)? {
        return Ok(true);
    }
    let rd = normalize_resolved_path(diag)?;
    let ro = normalize_resolved_path(other)?;
    Ok(rd.starts_with(&ro) || ro.starts_with(&rd))
}

#[derive(Default)]
struct DiscoveryResult {
    paths: Vec<PathBuf>,
    incomplete_reason: Option<String>,
}

impl DiscoveryResult {
    fn record_incomplete(&mut self, reason: String) {
        if self.incomplete_reason.is_none() {
            self.incomplete_reason = Some(reason);
        }
    }
}

fn is_ref_cache_filename(name: &str) -> bool {
    name.starts_with("ref_nlls_") && name.ends_with(".safetensors")
}

fn scan_dir_for_ref_caches<F, I>(
    dir: &Path,
    max_entries: usize,
    read_dir: &mut F,
    out: &mut DiscoveryResult,
) where
    F: FnMut(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    let rd = match read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            out.record_incomplete(format!("cannot read directory {}: {e}", dir.display()));
            return;
        }
    };
    let mut seen = 0usize;
    for entry in rd {
        seen += 1;
        if seen > max_entries {
            out.record_incomplete(format!(
                "directory {} exceeds {max_entries}-entry pre-load discovery budget",
                dir.display()
            ));
            break;
        }
        match entry {
            Ok(p) => {
                if p.file_name().and_then(|n| n.to_str()).is_some_and(is_ref_cache_filename) {
                    out.paths.push(p);
                }
            }
            Err(e) => {
                out.record_incomplete(format!(
                    "cannot read directory entry in {}: {e}",
                    dir.display()
                ));
            }
        }
    }
}

/// Bounded loader-compatible discovery of actual files belonging to a reserved training directory,
/// canonical-step resume parent fallback inputs, or split GGUF file (HF shards via
/// `Weights::discover_shards_bounded_with_reader`, model/tokenizer/adapter/checkpoint files,
/// periodic `checkpoints/step-*` snapshots, auto DPO ref caches, and split GGUF siblings).
/// Records an explicit `incomplete_reason` whenever any safety budget, GGUF header read, or
/// directory entry read fails so callers fail closed instead of treating truncated discovery as
/// disjoint.
fn expand_reserved_inputs_into<F, I>(
    cmd: &str,
    other: &Path,
    reserved_resolved: &[PathBuf],
    budget: DiscoveryBudget,
    read_dir: &mut F,
    out: &mut DiscoveryResult,
) where
    F: FnMut(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    // When resuming from `<old-out>/checkpoints/step-DDDDDD` into a different `--out`, reserve
    // only the specific parent-root fallback files that each trainer can read (never `<old-out>`
    // itself or unrelated siblings).
    if let Some(parent_root) = periodic_parent_root(other) {
        if cmd != "dpo-train" {
            out.paths.push(parent_root.join("loop_depth_ref.json"));
            out.paths.push(parent_root.join("loop_depth_history.jsonl"));
        }
        if cmd != "lora-train" {
            let parent_already_reserved = normalize_resolved_path(parent_root)
                .ok()
                .is_some_and(|rp| reserved_resolved.iter().any(|r| r == &rp));
            if !parent_already_reserved && std::fs::metadata(parent_root).is_ok_and(|m| m.is_dir()) {
                scan_dir_for_ref_caches(parent_root, budget.max_dir_entries, read_dir, out);
            }
        }
    }

    let md = match std::fs::metadata(other) {
        Ok(md) => md,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            out.record_incomplete(format!("cannot inspect {}: {e}", other.display()));
            return;
        }
    };
    if md.is_dir() {
        match Weights::discover_shards_bounded_with_reader(
            other,
            budget.max_index_bytes,
            budget.max_dir_entries,
            false,
            read_dir,
        ) {
            BoundedShardsOutcome::Complete(shards) => out.paths.extend(shards),
            BoundedShardsOutcome::Incomplete { found, reason } => {
                out.paths.extend(found);
                out.record_incomplete(reason);
            }
        }
        for name in RESERVED_MODEL_FILES.iter().chain(RESERVED_ADAPTER_FILES.iter()) {
            let p = other.join(name);
            if std::fs::symlink_metadata(&p).is_ok() {
                out.paths.push(p);
            }
        }
        if cmd != "lora-train" {
            scan_dir_for_ref_caches(other, budget.max_dir_entries, read_dir, out);
        }
        collect_periodic_artifacts(other, budget, read_dir, out);
    } else if md.is_file() {
        let has_gguf_ext = |p: &Path| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        };
        let resolved = normalize_resolved_path(other).ok();
        let is_gguf = has_gguf_ext(other) || resolved.as_deref().is_some_and(has_gguf_ext);
        if is_gguf {
            match parse_header_from_file_bounded(other, budget.max_gguf_header_bytes) {
                Ok(hdr) => {
                    let mut outcome =
                        split_sibling_paths_bounded(other, &hdr, budget.max_split_shards);
                    if matches!(&outcome, SplitSiblingsOutcome::Complete(v) if v.is_empty())
                        && let Some(ref res) = resolved
                        && res != other
                    {
                        outcome = split_sibling_paths_bounded(res, &hdr, budget.max_split_shards);
                    }
                    match outcome {
                        SplitSiblingsOutcome::Complete(sibs) => out.paths.extend(sibs),
                        SplitSiblingsOutcome::Incomplete { found, reason } => {
                            out.paths.extend(found);
                            out.record_incomplete(reason);
                        }
                    }
                }
                Err(e) => {
                    out.record_incomplete(format!(
                        "cannot inspect GGUF split header {}: {e}",
                        other.display()
                    ));
                }
            }
        }
    }
}

fn collect_periodic_artifacts<F, I>(
    other: &Path,
    budget: DiscoveryBudget,
    read_dir: &mut F,
    out: &mut DiscoveryResult,
)
where
    F: FnMut(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    let ckpt_root = other.join(CHECKPOINTS_DIR);
    if std::fs::metadata(&ckpt_root).is_ok_and(|m| m.is_dir()) {
        let latest = ckpt_root.join(LATEST_CHECKPOINT_FILE);
        if std::fs::symlink_metadata(&latest).is_ok() {
            out.paths.push(latest);
        }
        match read_dir(&ckpt_root) {
            Ok(rd) => {
                let mut seen = 0usize;
                for entry in rd {
                    seen += 1;
                    if seen > budget.max_ckpt_dirs {
                        out.record_incomplete(format!(
                            "checkpoints directory {} exceeds {}-entry pre-load discovery budget",
                            ckpt_root.display(),
                            budget.max_ckpt_dirs
                        ));
                        break;
                    }
                    let step_dir = match entry {
                        Ok(p) => p,
                        Err(e) => {
                            out.record_incomplete(format!(
                                "cannot read checkpoints directory entry in {}: {e}",
                                ckpt_root.display()
                            ));
                            continue;
                        }
                    };
                    let is_step = step_dir
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("step-"));
                    if is_step && std::fs::metadata(&step_dir).is_ok_and(|m| m.is_dir()) {
                        for name in RESERVED_ADAPTER_FILES {
                            let p = step_dir.join(name);
                            if std::fs::symlink_metadata(&p).is_ok() {
                                out.paths.push(p);
                            }
                        }
                    }
                }
            }
            Err(e) => {
                out.record_incomplete(format!(
                    "cannot read checkpoints directory {}: {e}",
                    ckpt_root.display()
                ));
            }
        }
    }
}

fn starts_with_ascii_case_insensitive(path: &Path, prefix: &Path) -> bool {
    let mut parts = path.components();
    prefix.components().all(|expected| {
        parts.next().is_some_and(|actual| {
            actual.as_os_str().eq_ignore_ascii_case(expected.as_os_str())
        })
    })
}

/// Validate an explicit DPO reference cache writer against training paths and the checkpoint
/// namespace. Custom cache files beneath the output directory are permitted.
pub fn validate_ref_cache_destination(
    cache: &Path,
    inputs: &[&Path],
    out: &Path,
    resume: Option<&Path>,
) -> Result<()> {
    let overlap = || Error::InvalidArgument(
        "dpo-train: --cache-ref-logprobs path overlaps a training input or output".into()
    );
    let mut read_dir = |d: &Path| std::fs::read_dir(d).map(|rd| rd.map(|e| e.map(|de| de.path())));
    let mut discovery = DiscoveryResult::default();
    let budget = DiscoveryBudget::DEFAULT;
    // An in-place resume reserves the checkpoint artifacts below, so it can still
    // use or regenerate a reference cache in its output directory.
    let resume = match resume {
        Some(dir) if !out.as_os_str().is_empty() && same_file_identity(dir, out)? => None,
        other => other,
    };
    for path in inputs.iter().copied().chain(resume) {
        if path.as_os_str().is_empty() {
            continue;
        }
        if paths_overlap(cache, path)? {
            return Err(overlap());
        }
        expand_reserved_inputs_into("dpo-train", path, &[], budget, &mut read_dir, &mut discovery);
    }
    if !out.as_os_str().is_empty() {
        let resolved_cache = normalize_resolved_path(cache)?;
        let resolved_out = normalize_resolved_path(out)?;
        // Canonicalization preserves the spelling of missing components. Reserve ASCII case
        // variants so callers get the same checkpoint namespace before the output tree exists.
        if starts_with_ascii_case_insensitive(&resolved_out, &resolved_cache)
            || same_file_identity(cache, out)?
        {
            return Err(overlap());
        }
        for name in RESERVED_ADAPTER_FILES
            .into_iter()
            .chain([CHECKPOINTS_DIR, crate::lora::EMA_EXPORT_DIR])
        {
            let artifact = out.join(name);
            if starts_with_ascii_case_insensitive(&resolved_cache, &resolved_out.join(name))
                || paths_overlap(cache, &artifact)?
            {
                return Err(overlap());
            }
            if name == crate::lora::EMA_EXPORT_DIR {
                discovery.paths.extend(RESERVED_ADAPTER_FILES.map(|name| artifact.join(name)));
            }
        }
        collect_periodic_artifacts(out, budget, &mut read_dir, &mut discovery);
    }
    for path in discovery.paths {
        if paths_overlap(cache, &path)? {
            return Err(overlap());
        }
    }
    if let Some(reason) = discovery.incomplete_reason
        && std::fs::symlink_metadata(cache).is_ok()
    {
        return Err(Error::InvalidArgument(format!(
            "dpo-train: --cache-ref-logprobs cannot verify disjointness from training inputs ({reason})"
        )));
    }
    Ok(())
}

struct DiagTarget<'a> {
    flag: &'static str,
    raw: &'a Path,
    resolved: PathBuf,
    file_id: Option<FileId>,
    exists: bool,
}

impl<'a> DiagTarget<'a> {
    fn inspect(flag: &'static str, raw: &'a Path) -> Result<Self> {
        let resolved = normalize_resolved_path(raw)?;
        let file_id = path_file_id(raw).ok();
        let lex = normalize_lexical_path(raw);
        let exists = file_id.is_some() || std::fs::symlink_metadata(&lex).is_ok();
        Ok(Self { flag, raw, resolved, file_id, exists })
    }
}

fn check_diag_against_other(
    diag_resolved: &Path,
    diag_file_id: Option<FileId>,
    other: &Path,
) -> Result<bool> {
    let ro = normalize_resolved_path(other)?;
    if diag_resolved == ro || diag_resolved.starts_with(&ro) || ro.starts_with(diag_resolved) {
        return Ok(true);
    }
    if let (Some(did), Ok(oid)) = (diag_file_id, path_file_id(other))
        && did == oid
    {
        return Ok(true);
    }
    Ok(false)
}

fn direct_parent_fallback_overlap(
    cmd: &str,
    diag: &DiagTarget<'_>,
    other: &Path,
) -> Result<bool> {
    let Some(parent_root) = periodic_parent_root(other) else {
        return Ok(false);
    };
    if cmd != "dpo-train" {
        for name in ["loop_depth_ref.json", "loop_depth_history.jsonl"] {
            if check_diag_against_other(&diag.resolved, diag.file_id, &parent_root.join(name))? {
                return Ok(true);
            }
        }
    }
    if cmd != "lora-train"
        && let (Some(diag_parent), Some(fname)) = (
            diag.resolved.parent(),
            diag.resolved.file_name().and_then(|n| n.to_str()),
        )
        && is_ref_cache_filename(fname)
        && normalize_resolved_path(parent_root)? == diag_parent
    {
        return Ok(true);
    }
    Ok(false)
}

/// Validate `--telemetry-jsonl` and `--trace-kernels` paths against each other, every reserved
/// training input/output/yield sentinel path (including actual input file identities inside
/// reserved directories, canonical-step parent fallback inputs, and split GGUF siblings),
/// pre-existing trace targets, and non-regular / directory-syntax destinations.
/// Executes read-only before model loading or file creation.
pub fn validate_diagnostic_paths(
    cmd: &str,
    telemetry_jsonl: Option<&Path>,
    trace_kernels: Option<&Path>,
    reserved_paths: &[&Path],
) -> Result<()> {
    validate_diagnostic_paths_with_budget(
        cmd,
        telemetry_jsonl,
        trace_kernels,
        reserved_paths,
        DiscoveryBudget::DEFAULT,
    )
}

pub(crate) fn validate_diagnostic_paths_with_budget(
    cmd: &str,
    telemetry_jsonl: Option<&Path>,
    trace_kernels: Option<&Path>,
    reserved_paths: &[&Path],
    budget: DiscoveryBudget,
) -> Result<()> {
    validate_diagnostic_paths_with_reader(
        cmd,
        telemetry_jsonl,
        trace_kernels,
        reserved_paths,
        budget,
        |d| std::fs::read_dir(d).map(|rd| rd.map(|e| e.map(|de| de.path()))),
    )
}

pub(crate) fn validate_diagnostic_paths_with_reader<F, I>(
    cmd: &str,
    telemetry_jsonl: Option<&Path>,
    trace_kernels: Option<&Path>,
    reserved_paths: &[&Path],
    budget: DiscoveryBudget,
    mut read_dir: F,
) -> Result<()>
where
    F: FnMut(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    if let (Some(telem), Some(trace)) = (telemetry_jsonl, trace_kernels)
        && same_file_identity(telem, trace)?
    {
        return Err(Error::InvalidArgument(format!(
            "{cmd}: telemetry and kernel trace paths must be distinct"
        )));
    }

    let mut targets = Vec::new();
    if let Some(telem) = telemetry_jsonl {
        targets.push(DiagTarget::inspect("--telemetry-jsonl", telem)?);
    }
    if let Some(trace) = trace_kernels {
        targets.push(DiagTarget::inspect("--trace-kernels", trace)?);
    }

    // 1. Cheap literal / direct reserved-path overlaps FIRST (zero index/dir/GGUF scanning).
    let mut reserved_resolved = Vec::with_capacity(reserved_paths.len());
    for &other in reserved_paths {
        if other.as_os_str().is_empty() {
            continue;
        }
        let ro = normalize_resolved_path(other)?;
        let other_file_id = path_file_id(other).ok();
        for t in &targets {
            let direct_hit = t.resolved == ro
                || t.resolved.starts_with(&ro)
                || ro.starts_with(&t.resolved)
                || (t.file_id.is_some() && t.file_id == other_file_id)
                || direct_parent_fallback_overlap(cmd, t, other)?;
            if direct_hit {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: {} path overlaps a training input or output",
                    t.flag
                )));
            }
        }
        reserved_resolved.push(ro);
    }

    // 2. Bounded loader-equivalent input-file identity discovery.
    let mut discovery = DiscoveryResult::default();
    if !targets.is_empty() {
        for &other in reserved_paths {
            if !other.as_os_str().is_empty() {
                expand_reserved_inputs_into(
                    cmd,
                    other,
                    &reserved_resolved,
                    budget,
                    &mut read_dir,
                    &mut discovery,
                );
            }
        }
    }

    // 3. Check discovered input file identities (preserves pinned overlap error when known).
    for t in &targets {
        for other in &discovery.paths {
            if check_diag_against_other(&t.resolved, t.file_id, other)? {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: {} path overlaps a training input or output",
                    t.flag
                )));
            }
        }
    }

    // 4. Fail closed if discovery hit a budget and an existing destination cannot be proven disjoint.
    if let Some(reason) = &discovery.incomplete_reason {
        for t in &targets {
            if t.exists {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: {} cannot verify disjointness from training inputs ({reason})",
                    t.flag
                )));
            }
        }
    }

    // 5. Trace pre-existence and trailing-separator / regular-file path checks.
    for t in &targets {
        if t.flag == "--trace-kernels" {
            let trace_lex = normalize_lexical_path(t.raw);
            if std::fs::symlink_metadata(&trace_lex).is_ok() {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --trace-kernels output already exists"
                )));
            }
            if has_trailing_separator(t.raw) {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --trace-kernels must be a regular file path"
                )));
            }
        } else {
            if has_trailing_separator(t.raw) {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --telemetry-jsonl must be a regular file path"
                )));
            }
            let telem_lex = normalize_lexical_path(t.raw);
            if let Ok(md) = std::fs::symlink_metadata(&telem_lex)
                && (md.file_type().is_symlink() || !md.is_file())
            {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --telemetry-jsonl must be a regular file path"
                )));
            }
        }
    }
    Ok(())
}

/// Exact on-disk byte sum of the regular checkpoint files written inside `dir`, plus an optional
/// `<out>/checkpoints/latest.json` file when updated in the same save.
pub fn checkpoint_written_bytes(dir: &Path, files: &[&str], latest_path: Option<&Path>) -> u64 {
    let mut total = 0u64;
    for &name in files {
        let p = dir.join(name);
        if let Ok(md) = std::fs::symlink_metadata(&p)
            && !md.file_type().is_symlink()
            && md.is_file()
        {
            total = total.saturating_add(md.len());
        }
    }
    if let Some(lp) = latest_path
        && let Ok(md) = std::fs::symlink_metadata(lp)
        && !md.file_type().is_symlink()
        && md.is_file()
    {
        total = total.saturating_add(md.len());
    }
    total
}
