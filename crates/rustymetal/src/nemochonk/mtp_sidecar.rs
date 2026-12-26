//! External NemoChonk `--mtp-model` sidecar conflict helpers, pre-load GGUF header precheck,
//! and REAP-safe sidecar loader (`docs/FP_CONTRACT_NEMOCHONK.md` §5.1).

use crate::mtp::sidecar::SidecarDraftHead;
use crate::nn::LlamaModel;
use crate::{Error, Result};
use std::path::Path;

pub const MTP_MODEL_NEEDS_VALUE_ERR: &str = "--mtp-model needs a value";
pub const MTP_MODEL_DUPLICATE_ERR: &str = "duplicate --mtp-model: specify at most one MTP sidecar";
pub const MTP_MODEL_CONFLICT_ERR: &str =
    "--mtp-model cannot be combined with --no-mtp/--mtp 0, --adapter, or --draft-model";
pub const MTP_MODEL_EMBEDDINGS_ERR: &str = "--embeddings cannot be combined with --mtp-model";
pub const MTP_MODEL_ENCODER_ERR: &str = "--mtp-model does not apply to a bidirectional encoder model";
pub const MTP_MODEL_ONLY_NEMOCHONK_ERR: &str =
    "--mtp-model is only supported for NemoChonk GGUF checkpoints";
pub const MTP_MODEL_DRAFT_HEAD_ERR: &str =
    "--mtp-model expects a NemoChonk MTP GGUF, not a rustymetal.draft_head sidecar (use --draft-head)";
/// Per-token KV + FP32 DSA cache reservation for a 1-layer NemoChonk MTP head (`1.5 KiB/tok`).
pub const NEMO_MTP_KV_BYTES_PER_TOKEN: u64 = 1536;

/// Pre-load CLI/config conflict check for `--mtp-model` (exit `2` on `InvalidArgument`).
pub fn check_cli_conflicts(
    has_mtp_model: bool, mtp_draft_k: Option<usize>, has_adapter: bool, has_draft: bool,
) -> Result<()> {
    if has_mtp_model && (mtp_draft_k == Some(0) || has_adapter || has_draft) {
        return Err(Error::InvalidArgument(MTP_MODEL_CONFLICT_ERR.into()));
    }
    Ok(())
}

/// Format the pinned dual-MTP refusal diagnostic.
pub fn dual_mtp_err(block_idx: usize) -> Error {
    Error::InvalidArgument(format!(
        "nemochonk: inline blk.{block_idx} MTP and --mtp-model sidecar are mutually exclusive"
    ))
}

/// Header-only pre-load validation (`< 5 ms`, before `Gguf::open_with_offload` / `LlamaModel::load`).
pub fn precheck_mtp_model(trunk_path: &Path, sidecar_path: &Path, is_encoder: bool) -> Result<()> {
    if SidecarDraftHead::recognizes(sidecar_path).unwrap_or(false) {
        return Err(Error::InvalidArgument(MTP_MODEL_DRAFT_HEAD_ERR.into()));
    }
    if is_encoder {
        return Err(Error::InvalidArgument(MTP_MODEL_ENCODER_ERR.into()));
    }
    crate::nn::draft_checkpoint::precheck_nemochonk_mtp_gguf(trunk_path, sidecar_path)
}

/// Validate and attach an external NemoChonk MTP sidecar GGUF onto `model.nemochonk.mtp`.
pub fn attach_mtp_sidecar(model: &mut LlamaModel, sidecar_path: &Path) -> Result<()> {
    if SidecarDraftHead::recognizes(sidecar_path).unwrap_or(false) {
        return Err(Error::InvalidArgument(MTP_MODEL_DRAFT_HEAD_ERR.into()));
    }
    crate::nn::draft_checkpoint::attach_nemochonk_mtp_gguf(model, sidecar_path)
}
