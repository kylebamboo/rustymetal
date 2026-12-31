//! Selective per-layer activation checkpointing (`LlamaModel::checkpoint_mask`) eligibility,
//! per-layer topology description, and deterministic layer ordering
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.4).

use super::{ArchId, FeedForward, LlamaModel, Mixer};
use crate::moe::Experts;
use crate::{AttnImpl, Error, ExecMode, MatmulImpl, Result};
use std::cmp::Reverse;

/// Exact CLI suffix for models outside the Slice-1 selective checkpointing set.
pub const ERR_SELECTIVE_UNSUPPORTED_MODEL: &str =
    "selective activation checkpointing is unsupported for this model";

/// Exact CLI suffix when DPO selective checkpointing / autotune encounters a trainable `lm_head`.
pub const ERR_SELECTIVE_FROZEN_LM_HEAD: &str =
    "selective activation checkpointing requires a frozen lm_head";

/// Exact CLI suffix for models outside the admitted op-level SAC set (resident Exact dense
/// Llama, Qwen2, or Qwen3).
pub const ERR_SAC_UNSUPPORTED_MODEL: &str =
    "--sac is only supported on dense Llama/Qwen2/Qwen3 models";

/// Exact decoder family captured from HF `config.json` (`text_config.model_type` / `model_type`)
/// or GGUF `general.architecture` at load time (never inferred from filename or `ArchId::Standard`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SacDecoderFamily {
    Llama,
    Qwen2,
    Qwen3,
    Other,
}

impl SacDecoderFamily {
    pub fn from_tag(tag: &str) -> Self {
        match tag.trim().to_ascii_lowercase().as_str() {
            "llama" => Self::Llama,
            "qwen2" => Self::Qwen2,
            "qwen3" => Self::Qwen3,
            _ => Self::Other,
        }
    }

    pub(crate) fn from_hf_config(root: &crate::json::Json) -> Self {
        let text_mt = root
            .get("text_config")
            .and_then(|t| t.get("model_type"))
            .and_then(crate::json::Json::as_str);
        let root_mt = root.get("model_type").and_then(crate::json::Json::as_str);
        text_mt.or(root_mt).map_or(Self::Other, Self::from_tag)
    }

    pub fn is_admitted(self) -> bool {
        matches!(self, Self::Llama | Self::Qwen2 | Self::Qwen3)
    }
}

/// Per-physical-layer geometry used for deterministic selective checkpoint ordering and
/// mask-aware Phase B memory accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectiveLayerGeometry {
    pub physical_idx: usize,
    pub is_swa: bool,
    pub head_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub sliding_window: usize,
    pub dense_intermediate: usize,
    pub moe_intermediate: usize,
    pub moe_top_k: usize,
}

/// Active activation-checkpointing schedule (legacy interval, selective per-layer mask, or op-level SAC).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrainingCheckpointSchedule {
    Interval(usize),
    Mask(Vec<bool>),
    Sac,
}

impl TrainingCheckpointSchedule {
    /// True iff at least one layer is checkpointed under this schedule.
    pub fn is_active(&self) -> bool {
        match self {
            Self::Interval(n) => *n > 0,
            Self::Mask(mask) => mask.iter().any(|&b| b),
            Self::Sac => true,
        }
    }

    /// True iff this schedule selects op-level SAC (`--sac`).
    pub fn is_sac(&self) -> bool {
        matches!(self, Self::Sac)
    }

    /// Number of selected checkpointed layers for `Mask`, or `None` for `Interval`/`Sac`.
    pub fn mask_selected_count(&self) -> Option<usize> {
        match self {
            Self::Interval(_) | Self::Sac => None,
            Self::Mask(mask) => Some(mask.iter().filter(|&&b| b).count()),
        }
    }

    /// Legacy interval value (`0` when `Mask` or `Sac` is active).
    pub fn checkpoint_every(&self) -> usize {
        match self {
            Self::Interval(n) => *n,
            Self::Mask(_) | Self::Sac => 0,
        }
    }

    /// Mask slice when `Mask`, `None` when `Interval` or `Sac`.
    pub fn checkpoint_mask(&self) -> Option<&[bool]> {
        match self {
            Self::Interval(_) | Self::Sac => None,
            Self::Mask(mask) => Some(mask.as_slice()),
        }
    }
}

/// Deterministic layer ordering for `--checkpoint-layers N` and Mode-A auto-probe:
/// sort physical layers by `(is_swa /* Global=false first */, Reverse(head_dim), physical_idx)`
/// and mark the first `count` layers `true`.
pub fn deterministic_mask_from_geometries(
    geoms: &[SelectiveLayerGeometry],
    count: usize,
) -> Result<Vec<bool>> {
    if geoms.is_empty() {
        return Err(Error::InvalidArgument(
            "selective checkpointing requires at least one physical layer".into(),
        ));
    }
    if count > geoms.len() {
        return Err(Error::InvalidArgument(format!(
            "--checkpoint-layers ({count}) exceeds the model layer count ({})",
            geoms.len()
        )));
    }
    let mut order: Vec<&SelectiveLayerGeometry> = geoms.iter().collect();
    order.sort_by_key(|g| (g.is_swa, Reverse(g.head_dim), g.physical_idx));
    let mut mask = vec![false; geoms.len()];
    for g in order.into_iter().take(count) {
        if g.physical_idx >= mask.len() {
            return Err(Error::Internal(format!(
                "selective checkpointing layer index {} out of bounds for {} layers",
                g.physical_idx,
                mask.len()
            )));
        }
        mask[g.physical_idx] = true;
    }
    Ok(mask)
}

/// Peak native Fast KV bytes for the shared unpadded training rollout schedule.
pub(crate) fn fast_rollout_kv_bytes(
    layers: usize, heads: usize, kv_heads: usize, head_dim: usize, dt: crate::Dtype,
    prompt: usize, context: usize,
) -> usize {
    use crate::kvcache::{KvCacheConfig, KvDims, KvUse, estimate};
    let dims = KvDims { layers, heads, kv_heads, head_dim, dt, device: crate::Device::Gpu, attn: AttnImpl::Flash };
    estimate(&dims, prompt, context, &KvCacheConfig::default(), KvUse::PromptThenDecode).peak_bytes
}

/// Temporarily run native Fast inference with the training checkpoint schedule suspended.
pub(crate) struct FastRolloutGuard<'a> {
    pub(crate) model: &'a mut LlamaModel,
    mode: ExecMode,
    attention: AttnImpl,
    matmul: MatmulImpl,
    checkpoint_every: usize,
    checkpoint_mask: Option<Vec<bool>>,
    sac_enabled: bool,
}

impl<'a> FastRolloutGuard<'a> {
    pub(crate) fn enter(model: &'a mut LlamaModel) -> Self {
        Self {
            mode: std::mem::replace(&mut model.exec_mode, ExecMode::Fast),
            attention: std::mem::replace(&mut model.attn_impl, AttnImpl::Flash),
            matmul: std::mem::replace(&mut model.matmul_impl, MatmulImpl::Fast),
            checkpoint_every: std::mem::take(&mut model.checkpoint_every),
            checkpoint_mask: model.checkpoint_mask.take(),
            sac_enabled: std::mem::take(&mut model.sac_enabled),
            model,
        }
    }
}

impl Drop for FastRolloutGuard<'_> {
    fn drop(&mut self) {
        self.model.exec_mode = self.mode;
        self.model.attn_impl = self.attention;
        self.model.matmul_impl = self.matmul;
        self.model.checkpoint_every = self.checkpoint_every;
        self.model.checkpoint_mask = self.checkpoint_mask.take();
        self.model.sac_enabled = self.sac_enabled;
    }
}

impl LlamaModel {
    pub(crate) fn uses_exact_training_kernels(&self) -> bool {
        self.exec_mode == ExecMode::Exact
            && self.attn_impl == AttnImpl::Exact
            && self.matmul_impl == MatmulImpl::Exact
    }

    /// Active per-layer selective activation checkpointing mask, if configured (`None` = legacy
    /// `checkpoint_every` interval mode or SAC; mutate via [`LlamaModel::apply_checkpoint_schedule`]).
    pub fn checkpoint_mask(&self) -> Option<&[bool]> {
        self.checkpoint_mask.as_deref()
    }

    /// Whether op-level Selective Activation Checkpointing (`--sac`) is active on this model.
    pub fn sac_enabled(&self) -> bool {
        self.sac_enabled
    }

    /// Verified decoder family provenance captured at load (`Llama`/`Qwen2`/`Qwen3`/`Other`),
    /// or `None` when constructed without provenance (`from_weights`).
    pub fn sac_family(&self) -> Option<SacDecoderFamily> {
        self.sac_family
    }

    /// Explicitly tag decoder family provenance on an in-memory [`LlamaModel`] (e.g. from
    /// [`LlamaModel::from_weights`]). Missing provenance (`None`) fails closed in
    /// [`Self::supports_sac`].
    pub fn with_sac_family(mut self, family: SacDecoderFamily) -> Self {
        self.sac_family = Some(family);
        self
    }

    /// True iff op-level SAC, a positive `checkpoint_every` interval, or a `checkpoint_mask` with
    /// at least one `true` bit is configured (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §§1.4, 1.6).
    pub fn checkpoint_schedule_active(&self) -> bool {
        self.sac_enabled
            || match &self.checkpoint_mask {
                Some(mask) => mask.iter().any(|&b| b),
                None => self.checkpoint_every > 0,
            }
    }

    /// Snapshot the current `(checkpoint_every, checkpoint_mask, sac_enabled)` state as a schedule enum.
    pub fn training_checkpoint_schedule(&self) -> TrainingCheckpointSchedule {
        if self.sac_enabled {
            TrainingCheckpointSchedule::Sac
        } else if let Some(mask) = &self.checkpoint_mask {
            TrainingCheckpointSchedule::Mask(mask.clone())
        } else {
            TrainingCheckpointSchedule::Interval(self.checkpoint_every)
        }
    }

    /// True iff this loaded model satisfies all op-level SAC rules (`approved-spec.md` §1):
    /// resident `ExecMode::Exact` HF/GGUF `llama`, `qwen2`, or `qwen3` with standard attention
    /// (`!output_gate`), `FeedForward::Dense`, no MoE, no hybrid linear attention, no media,
    /// and no host offload.
    pub fn supports_sac(&self) -> bool {
        if self.exec_mode != crate::ExecMode::Exact
            || self.media.is_some()
            || self.embed.is_host_offloaded()
            || self.layers.is_empty()
            || self.layers.len() != self.config.num_layers
            || self.arch_id() != ArchId::Standard
        {
            return false;
        }
        if !matches!(self.sac_family, Some(f) if f.is_admitted()) {
            return false;
        }
        if self.config.moe.is_some()
            || self.config.hybrid.is_some()
            || self.nanbeige.is_some()
            || self.config.attn_temp_scale.is_some()
        {
            return false;
        }
        if let Some(la) = self.config.layer_attn.as_ref()
            && (la.len() != self.layers.len()
                || la.iter().any(|l| l.has_attn_gate || !l.has_k_proj || !l.has_v_proj))
        {
            return false;
        }
        self.layers.iter().all(|l| {
            matches!(&l.mixer, Mixer::Attention(a) if !a.output_gate)
                && matches!(&l.mlp, FeedForward::Dense(_))
        })
    }

    /// Return `Err(Error::Unsupported)` when `self` is outside the admitted op-level SAC set.
    pub fn check_sac_supported(&self, cmd: Option<&str>) -> Result<()> {
        if self.supports_sac() {
            return Ok(());
        }
        let msg = match cmd {
            Some(c) => format!("{c}: {ERR_SAC_UNSUPPORTED_MODEL}"),
            None => ERR_SAC_UNSUPPORTED_MODEL.to_string(),
        };
        Err(Error::Unsupported(msg))
    }

    /// True iff this loaded model satisfies all Slice-1 selective activation checkpointing rules:
    /// - HF/GGUF `llama`, `qwen2`, `qwen3` (single-pass, standard attention, dense FFN), OR
    /// - resident HF/GGUF Gemma 4 text (dense or routed MoE FFN, zero PLE, zero shared KV).
    ///
    /// Excludes multimodal `media`, offloaded experts, hybrids, looped models, and other families.
    pub fn supports_selective_checkpoint(&self) -> bool {
        if self.media.is_some()
            || self.layers.is_empty()
            || self.layers.len() != self.config.num_layers
        {
            return false;
        }
        match self.arch_id() {
            ArchId::Standard => {
                if self.config.moe.is_some()
                    || self.config.hybrid.is_some()
                    || self.nanbeige.is_some()
                    || self.config.attn_temp_scale.is_some()
                {
                    return false;
                }
                if let Some(la) = self.config.layer_attn.as_ref()
                    && (la.len() != self.layers.len()
                        || la.iter().any(|l| l.has_attn_gate || !l.has_k_proj || !l.has_v_proj))
                {
                    return false;
                }
                self.layers.iter().all(|l| {
                    matches!(&l.mixer, Mixer::Attention(a) if !a.output_gate)
                        && matches!(&l.mlp, FeedForward::Dense(_))
                })
            }
            ArchId::Gemma4 => {
                let Some(g4) = self.gemma4.as_deref() else {
                    return false;
                };
                if g4.config.has_ple_or_kv_sharing()
                    || g4.ple.is_some()
                    || g4.layers.len() != self.layers.len()
                    || g4.config.is_swa.len() != self.layers.len()
                    || g4.topology.cache_layers != self.layers.len()
                {
                    return false;
                }
                let no_offloaded_g4 = g4.layers.iter().all(|l| {
                    l.moe.as_ref().is_none_or(|m| {
                        !matches!(m.gate_exps, Experts::Offloaded(_))
                            && !matches!(m.up_exps, Experts::Offloaded(_))
                            && !matches!(m.down_exps, Experts::Offloaded(_))
                    })
                });
                let dense_blocks = self.layers.iter().all(|l| {
                    matches!(&l.mixer, Mixer::Attention(_))
                        && matches!(&l.mlp, FeedForward::Dense(_))
                });
                no_offloaded_g4 && dense_blocks
            }
            _ => false,
        }
    }

    /// Return `Err(Error::Unsupported)` when `self` is outside the admitted Slice-1 selective set.
    pub fn check_selective_checkpoint_supported(&self, cmd: Option<&str>) -> Result<()> {
        if self.supports_selective_checkpoint() {
            return Ok(());
        }
        let msg = match cmd {
            Some(c) => format!("{c}: {ERR_SELECTIVE_UNSUPPORTED_MODEL}"),
            None => ERR_SELECTIVE_UNSUPPORTED_MODEL.to_string(),
        };
        Err(Error::Unsupported(msg))
    }

    /// Validate `(checkpoint_every, checkpoint_mask, sac_enabled)` consistency and architecture support.
    pub fn validate_checkpoint_schedule(&self) -> Result<()> {
        if self.sac_enabled {
            if self.checkpoint_every != 0 || self.checkpoint_mask.is_some() {
                return Err(Error::InvalidArgument(
                    "sac_enabled cannot be combined with checkpoint_every or checkpoint_mask".into(),
                ));
            }
            self.check_sac_supported(None)?;
            return Ok(());
        }
        if let Some(mask) = self.checkpoint_mask.as_deref() {
            if self.checkpoint_every != 0 {
                return Err(Error::InvalidArgument(format!(
                    "checkpoint_mask requires checkpoint_every == 0, got {}",
                    self.checkpoint_every
                )));
            }
            if mask.is_empty() || mask.len() != self.config.num_layers || mask.len() != self.layers.len() {
                return Err(Error::InvalidArgument(format!(
                    "checkpoint_mask length {} does not match model layer count {}",
                    mask.len(),
                    self.config.num_layers
                )));
            }
            self.check_selective_checkpoint_supported(None)?;
        }
        Ok(())
    }

    /// Validate `schedule` against `self` and install `(checkpoint_every, checkpoint_mask, sac_enabled)`
    /// atomically (no fallible step between mutating the schedule fields).
    pub fn apply_checkpoint_schedule(&mut self, schedule: TrainingCheckpointSchedule) -> Result<()> {
        match &schedule {
            TrainingCheckpointSchedule::Interval(_) => {
                self.checkpoint_every = schedule.checkpoint_every();
                self.checkpoint_mask = None;
                self.sac_enabled = false;
                Ok(())
            }
            TrainingCheckpointSchedule::Mask(mask) => {
                if mask.is_empty()
                    || mask.len() != self.config.num_layers
                    || mask.len() != self.layers.len()
                {
                    return Err(Error::InvalidArgument(format!(
                        "checkpoint_mask length {} does not match model layer count {}",
                        mask.len(),
                        self.config.num_layers
                    )));
                }
                self.check_selective_checkpoint_supported(None)?;
                self.checkpoint_every = 0;
                self.checkpoint_mask = Some(mask.clone());
                self.sac_enabled = false;
                Ok(())
            }
            TrainingCheckpointSchedule::Sac => {
                self.check_sac_supported(None)?;
                self.checkpoint_every = 0;
                self.checkpoint_mask = None;
                self.sac_enabled = true;
                Ok(())
            }
        }
    }

    /// Per-physical-layer geometry for selective checkpointing and mask-aware Phase B accounting.
    pub fn selective_layer_geometries(&self) -> Result<Vec<SelectiveLayerGeometry>> {
        self.check_selective_checkpoint_supported(None)?;
        let c = &self.config;
        let n = self.layers.len();
        if let Some(g4) = self.gemma4.as_deref() {
            let swa_w = g4.config.sliding_window;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let gl = &g4.layers[i];
                let is_swa = g4.config.is_swa[i] && swa_w > 0;
                let dense_intermediate = match &self.layers[i].mlp {
                    FeedForward::Dense(mlp) => mlp.down.in_features(),
                    FeedForward::Moe(_) => c.intermediate_size,
                };
                let (moe_intermediate, moe_top_k) = match &gl.moe {
                    Some(_) => (
                        g4.config.expert_intermediate_size,
                        g4.config.num_experts_per_tok,
                    ),
                    None => (0, 0),
                };
                out.push(SelectiveLayerGeometry {
                    physical_idx: i,
                    is_swa,
                    head_dim: gl.head_dim,
                    num_heads: c.num_heads,
                    num_kv_heads: gl.num_kv_heads,
                    sliding_window: if is_swa { swa_w } else { 0 },
                    dense_intermediate,
                    moe_intermediate,
                    moe_top_k,
                });
            }
            return Ok(out);
        }
        let swa_w = c.sliding_window.unwrap_or(0);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let la = c.layer_attn.as_ref().and_then(|v| v.get(i));
            let dense_intermediate = match &self.layers[i].mlp {
                FeedForward::Dense(mlp) => mlp.down.in_features(),
                FeedForward::Moe(_) => la.and_then(|l| l.intermediate_size).unwrap_or(c.intermediate_size),
            };
            out.push(SelectiveLayerGeometry {
                physical_idx: i,
                is_swa: swa_w > 0,
                head_dim: la.map_or(c.head_dim, |l| l.head_dim),
                num_heads: c.num_heads,
                num_kv_heads: la.map_or(c.num_kv_heads, |l| l.num_kv_heads),
                sliding_window: swa_w,
                dense_intermediate,
                moe_intermediate: 0,
                moe_top_k: 0,
            });
        }
        Ok(out)
    }

    /// Build the deterministic selective checkpoint mask for `count` selected layers (`0..=L`).
    pub fn deterministic_checkpoint_mask(&self, count: usize) -> Result<Vec<bool>> {
        let geoms = self.selective_layer_geometries()?;
        deterministic_mask_from_geometries(&geoms, count)
    }
}
