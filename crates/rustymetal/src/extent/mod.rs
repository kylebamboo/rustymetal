//! Sparse MoE Auto-Extents (`approved-spec.md`): GGUF v3 `.extent.gguf` format,
//! `.extent.open/` staging & advisory locks, fail-closed virtual MoE mounting, preflight
//! memory/FD accounting, and CLI/serve integration.
//!
//! All `unsafe` FFI (`flock`, `getrlimit`, `fclonefileat`, `O_NOFOLLOW`) is confined to
//! `crates/metal`; this entire module tree enforces `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod cli;
pub mod compact;
mod compact_heal;
mod compact_io;
pub mod compat;
pub mod exam;
pub mod format;
pub mod forward;
pub mod loss;
pub mod mount;
mod mount_io;
pub mod preflight;
pub mod receipt;
pub mod rmstream;
pub mod rmstream_aux;
pub mod rmtc;
pub mod seal;
pub mod staging;
pub mod study;
pub mod trainer;
mod trainer_io;

pub use cli::ExtentCliArgs;
pub use compact::{
    COMPACT_SCORES_SCHEMA, CompactCriterion, CompactLayerStats, CompactOutcome,
    ExtentCompactOptions, MAX_COMPACT_SCORES_BYTES, accumulate_extent_reap_step_t0,
    compact_extents, compact_extents_no_heal_raw, encode_compact_scores_json,
    parse_compact_scores_json, precheck_compact_headers, select_kept_extent_experts_t0,
};
pub use exam::{
    CoreDriftReport, CoreDriftThresholds, DEFAULT_MAX_KL, DEFAULT_MAX_PPL_REL,
    DEFAULT_MAX_ROUTER_TV, DEFAULT_MIN_DOC_RECALL, DEFAULT_MIN_EXAM_SCORE,
    DEFAULT_MIN_ROUTER_JACCARD, ExamProbe, evaluate_core_drift_t0, parse_exam_probes_jsonl,
    run_extent_exam,
};
pub use format::{
    ALLOWED_CORE_ARCHES, ANCHOR_PROBE_COUNT, EXTENT_ALIGNMENT, EXTENT_SCHEMA_VERSION,
    ExtentMetadata, ExtentTensorKind, ExtentTensorPayload, MAX_ANCHOR_PROBES_BYTES,
    MAX_INDEX_CARD_BYTES, ParsedExtentHeader, ParsedExtentTensor, inspect_extent_gguf,
    write_extent_gguf,
};
pub use forward::{
    LayerImatrixTap, LayerRouteCapture, OpenLayerParams, PrefixCacheState, PrefixResumeState,
    check_gemma4_yoco_boundary, check_gemma4_yoco_prefix_cache, forward_prefix_state_until,
    forward_prefix_until, forward_with_extent_overlay, forward_with_extent_overlay_prefix,
    gemma4_yoco_required_donors,
};
pub use loss::{
    DEFAULT_LAMBDA_FEAT, DEFAULT_LAMBDA_MARGIN, DEFAULT_LAMBDA_ROUTER, MARGIN_M,
    combine_total_loss_f32, extent_lm_nll_loss_chunked, kl65_exam_t0, kl65_loss_chunked,
    kl65_per_row_f32, lego_anchor_match_loss, lego_anchor_router_js_loss, lego_margin_loss,
};
#[doc(hidden)]
pub use crate::checkpoint::checkpoint_replay_count_for_test;
#[doc(hidden)]
pub use trainer_io::flatten_trainable_masters_and_leaves;
pub use mount::{
    MountedExtentInfo, MountedExtentSummary, MountedExtents, StagingFingerprintInfo,
    estimate_core_fds, mount_extents_onto_model, mount_extents_onto_model_with_transforms,
    precheck_extent_paths_and_fds,
};
pub use preflight::{
    ExtentFdAccounting, ExtentMemoryInputs, ExtentTrainingInputs, check_nofile_budget,
    estimate_extent_mount_need, estimate_extent_training_need, router_wired_bytes,
};
pub use receipt::{
    CacheTeacherReceipt, CompactReceipt, EXIT_ERROR, EXIT_EXAM_FAILED, EXIT_OK, EXIT_ROLLED_BACK,
    EXIT_STAGED, EXIT_USAGE_OR_FP, EXTENT_RECEIPT_SCHEMA, ExamReceipt, InitReceipt,
    PerDocExamScore, SealReceipt, StepReceipt, classify_error_exit_code,
};
pub use rmstream::{
    APFS_PAGE_SIZE, CHUNK_HEADER_ALIGN, ChunkIndexEntry, DEFAULT_HALF_BUF_BYTES,
    LoadedRmStreamChunk, RMSTREAM_MAGIC, RMSTREAM_MAX_CHUNK_TOK, RMSTREAM_VERSION,
    RmStreamChunkInput, RmStreamHeader, RmStreamReader, check_cold_sealed_hits,
    compute_chunk_max_tok, prefix_stream_key, write_rmstream_file, write_rmstream_file_with_aux,
};
pub use rmstream_aux::{RmStreamAuxChunkInput, RmStreamAuxSpec, YocoDonorSpec};
pub use rmtc::{
    RMTC_FLAG_EXACT, RMTC_HEADER_BYTES, RMTC_K_TOP, RMTC_MAGIC, RMTC_REC_BYTES, RMTC_VERSION,
    RmtcFile, RmtcHeader, RmtcRecord, build_rmtc_records_from_logits, compute_log_p_tail_t0,
    decode_rmtc_record, encode_rmtc_record, expected_rmtc_file_len, parse_sha256_bytes,
    read_rmtc_file, write_rmtc_file,
};
pub use seal::{
    ExtentSealOptions, LocalImatrixStats, SealQuantPolicy, collect_local_staging_imatrix,
    seal_extent_workspace, seal_type_uses_imatrix,
};
pub use staging::{
    OpenStagingRead, RollbackPending, STAGING_SCHEMA, StagingDir, StagingManifest,
    atomic_write_file, check_duplicate_doc_sha256, snapshot_for_rollback,
};
pub use compat::{
    RouterSymmetryTransform, build_core_compat_meta, detect_backward_quant_format,
    extent_core_arch_tag, fold_router_rotation_only_f32, model_core_compat_sha256,
    verify_bf16_core_layers, verify_trainable_core_layers,
};
pub use study::{
    DEFAULT_ANCHOR_PROBES, ExtentInitOptions, StagingAuxMeta, cache_teacher_doc,
    encode_open_weights_safetensors, ensure_exact_mode, init_extent_workspace,
    lfm2_open_router_bias_z0, load_open_weights_safetensors, median_f32_t0,
};
pub use trainer::{
    ExtentStepOptions, StepOutcome, run_extent_step, update_lfm2_exp_probs_b_host,
};

use crate::sha256::Sha256;
use crate::{Error, Result};
use kernels::metal::sys::{ERRNO_ELOOP, O_CLOEXEC, O_NOFOLLOW, O_NONBLOCK};
use std::fs::{File, OpenOptions};
use std::io::Read as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};

/// Domain-separated document SHA-256 (`Sha256("rustymetal.extent.doc.v1" || len_u64_le || raw_utf8)`).
pub fn doc_sha256(raw_utf8: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"rustymetal.extent.doc.v1");
    h.update_len_prefixed(raw_utf8.as_bytes());
    h.finalize_hex()
}

/// Quant-invariant structural + tokenizer metadata for `extent.core_compat_sha256`
/// (written in Slice 1 for Slice 2a `--allow-quant-transfer` forward compatibility).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreCompatMeta {
    pub arch: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub expert_intermediate_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub vocab_size: usize,
    pub topology: String,
    pub routing_kind: String,
    pub n_group: usize,
    pub num_kv_shared_layers: usize,
    pub is_swa_bits: Vec<u8>,
    pub hc_mult: usize,
    pub ple_dim: usize,
    pub tokenizer_sha256: String,
}

/// Compute 64-hex quant-invariant structural + tokenizer compatibility digest.
pub fn core_compat_sha256(meta: &CoreCompatMeta) -> String {
    let mut h = Sha256::new();
    h.update(b"rustymetal.extent.compat.v1");
    h.update_len_prefixed(meta.arch.as_bytes());
    h.update_u64_le(meta.num_layers as u64);
    h.update_u64_le(meta.hidden_size as u64);
    h.update_u64_le(meta.expert_intermediate_size as u64);
    h.update_u64_le(meta.num_experts as u64);
    h.update_u64_le(meta.top_k as u64);
    h.update_u64_le(meta.vocab_size as u64);
    h.update_len_prefixed(meta.topology.as_bytes());
    h.update_len_prefixed(meta.routing_kind.as_bytes());
    h.update_u64_le(meta.n_group as u64);
    h.update_u64_le(meta.num_kv_shared_layers as u64);
    h.update_len_prefixed(&meta.is_swa_bits);
    h.update_u64_le(meta.hc_mult as u64);
    h.update_u64_le(meta.ple_dim as u64);
    h.update_len_prefixed(meta.tokenizer_sha256.as_bytes());
    h.finalize_hex()
}

/// Streaming 1 MiB SHA-256 fingerprint of a Core model (`.gguf` file or safetensors directory).
pub fn core_fingerprint_sha256(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| Error::Io(format!("core fingerprint {}: {e}", path.display())))?;
    let mut h = Sha256::new();
    if meta.is_file() {
        let n = h.update_file(path)?;
        if n != meta.len() {
            return Err(Error::Io(format!(
                "core fingerprint {}: size changed during read ({n} != {})",
                path.display(),
                meta.len()
            )));
        }
        return Ok(h.finalize_hex());
    }
    if meta.is_dir() {
        let mut files: Vec<PathBuf> = Vec::new();
        let rd = std::fs::read_dir(path)
            .map_err(|e| Error::Io(format!("core fingerprint read_dir {}: {e}", path.display())))?;
        for entry in rd {
            let entry = entry
                .map_err(|e| Error::Io(format!("core fingerprint dir entry {}: {e}", path.display())))?;
            let p = entry.path();
            if let Ok(m) = std::fs::metadata(&p)
                && m.is_file()
            {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.ends_with(".safetensors") || s == "config.json" || s == "tokenizer.json" {
                    files.push(p);
                }
            }
        }
        files.sort();
        if files.is_empty() {
            return Err(Error::Format(format!(
                "core fingerprint {}: no weight or config files found",
                path.display()
            )));
        }
        h.update(b"rustymetal.core.dir.v1");
        for f in files {
            let name = f.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
            h.update_len_prefixed(name.as_bytes());
            let fm = std::fs::metadata(&f)
                .map_err(|e| Error::Io(format!("core fingerprint {}: {e}", f.display())))?;
            let n = h.update_file(&f)?;
            if n != fm.len() {
                return Err(Error::Io(format!(
                    "core fingerprint {}: size changed during read ({n} != {})",
                    f.display(),
                    fm.len()
                )));
            }
        }
        return Ok(h.finalize_hex());
    }
    Err(Error::InvalidArgument(format!(
        "core fingerprint {}: expected regular file or directory",
        path.display()
    )))
}

/// Deterministic `extents=<sha256_16>` cache-invalidation tag covering mounted sealed extents
/// `(id, sha256)` in mount order plus optional staging `(id, generation, manifest_sha256)`.
pub fn extents_fingerprint_tag(
    mounted: &[MountedExtentInfo],
    staging: Option<&StagingFingerprintInfo>,
) -> String {
    let mut h = Sha256::new();
    h.update(b"rustymetal.extent.mount_set.v1");
    h.update_u64_le(mounted.len() as u64);
    for m in mounted {
        h.update_len_prefixed(m.id.as_bytes());
        h.update_len_prefixed(m.sha256.as_bytes());
    }
    if let Some(st) = staging {
        h.update(&[1u8]);
        h.update_len_prefixed(st.id.as_bytes());
        h.update_u64_le(st.generation);
        h.update_len_prefixed(st.manifest_sha256.as_bytes());
    } else {
        h.update(&[0u8]);
    }
    let hex = h.finalize_hex();
    format!("extents={}", &hex[..16])
}

/// Verbatim refusal for unsafe path / traversal / symlink / non-regular entries.
pub fn unsafe_path_err(path: &Path) -> Error {
    Error::InvalidArgument(format!(
        "extent: REFUSED: unsafe path or symlink at '{}'",
        path.display()
    ))
}

/// Reject path traversal (`..`, `/`, `\`, NUL, empty, `.`, leading `.`) in manifest filenames.
pub fn validate_safe_rel_name(name: &str, display_path: &Path) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.starts_with('.')
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.contains("..")
    {
        return Err(unsafe_path_err(display_path));
    }
    Ok(())
}

/// Validate that a `staging` or `--extent-dir` directory path itself is a real directory (not a symlink).
pub fn verify_no_symlink_dir(path: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::Io(format!("extent: {}: {e}", path.display()))
        } else {
            unsafe_path_err(path)
        }
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(unsafe_path_err(path));
    }
    Ok(())
}

/// Open a regular file strictly without following symlinks (`symlink_metadata` + `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`).
pub fn open_nofollow_regular(path: &Path) -> Result<File> {
    let sm = std::fs::symlink_metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::Io(format!("extent: {}: {e}", path.display()))
        } else {
            unsafe_path_err(path)
        }
    })?;
    if sm.file_type().is_symlink() || !sm.file_type().is_file() {
        return Err(unsafe_path_err(path));
    }
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        .open(path)
        .map_err(|e| {
            if e.raw_os_error() == Some(ERRNO_ELOOP) {
                unsafe_path_err(path)
            } else {
                Error::Io(format!("extent: {}: {e}", path.display()))
            }
        })?;
    let fm = f
        .metadata()
        .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))?;
    if !fm.is_file() {
        return Err(unsafe_path_err(path));
    }
    Ok(f)
}

/// Compute streaming SHA-256 of an already-opened regular file (rewinds to 0 first) and return `(hex, len)`.
pub(crate) fn sha256_open_file(f: &mut File, path: &Path) -> Result<(String, u64)> {
    use std::io::{Seek as _, SeekFrom};
    f.seek(SeekFrom::Start(0))
        .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))?;
    let mut h = Sha256::new();
    let n = h
        .update_reader(f)
        .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))?;
    Ok((h.finalize_hex(), n))
}

/// Read exact bytes at `offset` from an already-opened file.
pub(crate) fn read_exact_at_file(f: &mut File, offset: u64, dst: &mut [u8], path: &Path) -> Result<()> {
    use std::io::{Seek as _, SeekFrom};
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))?;
    f.read_exact(dst)
        .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))
}

/// Scan `--extent-dir` non-recursively for `*.extent.gguf` files:
/// - refuses symlinks / non-regulars on `dir` itself or any matching entry
/// - skips dotfiles (`name.starts_with('.')`)
/// - sorts entries in strict UTF-8 lexical order
/// - returns `(paths, optional_empty_dir_warning)`.
pub fn scan_extent_dir(dir: &Path) -> Result<(Vec<PathBuf>, Option<String>)> {
    verify_no_symlink_dir(dir)?;
    let rd = std::fs::read_dir(dir)
        .map_err(|e| Error::Io(format!("extent: read_dir {}: {e}", dir.display())))?;
    let mut named: Vec<(String, PathBuf)> = Vec::new();
    for entry in rd {
        let entry = entry
            .map_err(|e| Error::Io(format!("extent: read_dir {}: {e}", dir.display())))?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if !name.ends_with(".extent.gguf") {
            continue;
        }
        let p = entry.path();
        let sm = std::fs::symlink_metadata(&p).map_err(|_| unsafe_path_err(&p))?;
        if sm.file_type().is_symlink() || !sm.file_type().is_file() {
            return Err(unsafe_path_err(&p));
        }
        named.push((name.to_owned(), p));
    }
    named.sort_by(|a, b| a.0.cmp(&b.0));
    let paths: Vec<PathBuf> = named.into_iter().map(|(_, p)| p).collect();
    let warn = if paths.is_empty() {
        Some(format!(
            "warning: --extent-dir {} contains 0 *.extent.gguf files; running Core without dir extents",
            dir.display()
        ))
    } else {
        None
    };
    Ok((paths, warn))
}

/// Validate an `extent.id`: `[a-z0-9_-]{1,64}`.
pub fn is_valid_extent_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Validate a 64-character lowercase hexadecimal SHA-256 string.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
