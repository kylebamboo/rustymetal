//! Selective per-layer activation checkpointing (`LlamaModel::checkpoint_mask`) eligibility,
//! per-layer topology description, and deterministic layer ordering
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.4).

use super::{ArchId, FeedForward, LlamaModel, Mixer};
use crate::moe::Experts;
use crate::{Error, Result};
use std::cmp::Reverse;

/// Exact CLI suffix for models outside the Slice-1 selective checkpointing set.
pub const ERR_SELECTIVE_UNSUPPORTED_MODEL: &str =
    "selective activation checkpointing is unsupported for this model";

/// Exact CLI suffix when DPO selective checkpointing / autotune encounters a trainable `lm_head`.
pub const ERR_SELECTIVE_FROZEN_LM_HEAD: &str =
    "selective activation checkpointing requires a frozen lm_head";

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

/// Active activation-checkpointing schedule (either legacy interval or selective per-layer mask).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrainingCheckpointSchedule {
    Interval(usize),
    Mask(Vec<bool>),
}

impl TrainingCheckpointSchedule {
    /// True iff at least one layer is checkpointed under this schedule.
    pub fn is_active(&self) -> bool {
        match self {
            Self::Interval(n) => *n > 0,
            Self::Mask(mask) => mask.iter().any(|&b| b),
        }
    }

    /// Number of selected checkpointed layers for `Mask`, or `None` for `Interval`.
    pub fn mask_selected_count(&self) -> Option<usize> {
        match self {
            Self::Interval(_) => None,
            Self::Mask(mask) => Some(mask.iter().filter(|&&b| b).count()),
        }
    }

    /// Legacy interval value (`0` when `Mask` is active).
    pub fn checkpoint_every(&self) -> usize {
        match self {
            Self::Interval(n) => *n,
            Self::Mask(_) => 0,
        }
    }

    /// Mask slice when `Mask`, `None` when `Interval`.
    pub fn checkpoint_mask(&self) -> Option<&[bool]> {
        match self {
            Self::Interval(_) => None,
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

impl LlamaModel {
    /// Active per-layer selective activation checkpointing mask, if configured (`None` = legacy
    /// `checkpoint_every` interval mode; mutate via [`LlamaModel::apply_checkpoint_schedule`]).
    pub fn checkpoint_mask(&self) -> Option<&[bool]> {
        self.checkpoint_mask.as_deref()
    }

    /// True iff either a legacy positive `checkpoint_every` interval or a `checkpoint_mask` with
    /// at least one `true` bit is configured (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.4).
    pub fn checkpoint_schedule_active(&self) -> bool {
        match &self.checkpoint_mask {
            Some(mask) => mask.iter().any(|&b| b),
            None => self.checkpoint_every > 0,
        }
    }

    /// Snapshot the current `(checkpoint_every, checkpoint_mask)` pair as a schedule enum.
    pub fn training_checkpoint_schedule(&self) -> TrainingCheckpointSchedule {
        match &self.checkpoint_mask {
            Some(mask) => TrainingCheckpointSchedule::Mask(mask.clone()),
            None => TrainingCheckpointSchedule::Interval(self.checkpoint_every),
        }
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

    /// Validate `(checkpoint_every, checkpoint_mask)` consistency and architecture support.
    pub fn validate_checkpoint_schedule(&self) -> Result<()> {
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

    /// Validate `schedule` against `self` and install `(checkpoint_every, checkpoint_mask)`
    /// atomically (no fallible step between mutating the two fields).
    pub fn apply_checkpoint_schedule(&mut self, schedule: TrainingCheckpointSchedule) -> Result<()> {
        match &schedule {
            TrainingCheckpointSchedule::Interval(_) => {
                self.checkpoint_every = schedule.checkpoint_every();
                self.checkpoint_mask = None;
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
