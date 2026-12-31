//! Loaded-model LoRA memory footprint and Phase B admission conversion.

use super::training_memory::EmaMemoryFootprint;

/// Upfront parameter and buffer-footprint estimate for [`crate::lora::LoraAdapter`] + [`crate::lora::LoraTrainer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraMemoryEstimate {
    /// True when the base model holds any MLX-quantised or GGUF weights (QLoRA); false when every
    /// model weight is dense floating-point (`bf16`/`f16`/`f32` ordinary LoRA).
    pub is_qlora: bool,
    /// Human-readable summary of the base model's weight storage (e.g. `"bf16 dense"`, `"MLX 4-bit"`, `"GGUF"`).
    pub base_summary: String,
    /// Resident base-model weight bytes (excluding any attached adapter).
    pub base_weight_bytes: u64,
    /// Trainable LoRA `A` + `B` parameter elements.
    pub lora_param_elements: usize,
    /// Trainable full-rank `modules_to_save` parameter elements.
    pub saved_param_elements: usize,
    /// Total trainable elements (`lora_param_elements + saved_param_elements`).
    pub total_trainable_elements: usize,
    /// `f32` trainable weights + AdamW `m` and `v` buffers (`12 * total_trainable_elements`).
    pub master_and_optim_bytes: u64,
    pub optim_staging_and_workspace_bytes: u64,
    pub optim_allocation_padding_bytes: u64,
    /// `f32` gradients + accumulation buffers (`8 * total_trainable_elements`).
    pub grad_and_accum_bytes: u64,
    /// Frozen F32 NB-LoRA basis storage, counted once per covered physical layer.
    pub null_basis_bytes: u64,
    /// Backward-aware activation footprint for the training shape and checkpoint interval.
    pub activation_bytes: u64,
    /// Chunked-logit footprint: `5 * LOSS_CHUNK_ROWS * vocab_size * 4` (logits, log-softmax,
    /// gathered targets, F32 scratch, output gradient).
    pub logit_bytes: u64,
    /// Idle Metal buffer pool cap (`alloc::max_cached_bytes()`; 256 MiB with `--low-mem`).
    pub pool_bytes: u64,
    /// Multiplier applied to base weights (`2` for `--no-mmap` or a non-16 KiB page size).
    pub weight_multiplier: u64,
    /// Resident base-model weight bytes including [`Self::weight_multiplier`].
    pub resident_base_weight_bytes: u64,
    /// Optional enabled Tail-EMA persistent + transient footprint (`None` when EMA is off).
    pub ema_footprint: Option<EmaMemoryFootprint>,
}

impl LoraMemoryEstimate {
    /// Saturating peak footprint across disjoint training, EMA-update, and EMA-save phases:
    /// resident weights + master/optimizer/(optional EMA shadows) + peak disjoint transient +
    /// Metal pool cap.
    pub fn total_peak_bytes(&self) -> u64 {
        let act_and_logits = self.activation_bytes.saturating_add(self.logit_bytes);
        let peak_transient = match self.ema_footprint {
            Some(ema) => ema.effective_peak_transient(self.grad_and_accum_bytes, act_and_logits),
            None => self.grad_and_accum_bytes.saturating_add(act_and_logits),
        };
        [
            self.resident_base_weight_bytes,
            self.master_and_optim_bytes,
            self.null_basis_bytes,
            self.optim_staging_and_workspace_bytes,
            self.optim_allocation_padding_bytes,
            peak_transient,
            self.pool_bytes,
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add)
    }

    /// Convert into a Phase B [`crate::preflight::Need`] whose `total()` equals
    /// [`Self::total_peak_bytes`] without double-counting persistent EMA shadows or disjoint
    /// scratch phases.
    pub fn to_preflight_need(&self) -> crate::preflight::Need {
        let act_and_logits = self.activation_bytes.saturating_add(self.logit_bytes);
        let peak_transient = match self.ema_footprint {
            Some(ema) => ema.effective_peak_transient(self.grad_and_accum_bytes, act_and_logits),
            None => self.grad_and_accum_bytes.saturating_add(act_and_logits),
        };
        let extra_transient = peak_transient.saturating_sub(self.grad_and_accum_bytes);
        crate::preflight::Need {
            base_weight_bytes: self.resident_base_weight_bytes,
            trainable_state_bytes: self
                .master_and_optim_bytes
                .saturating_add(self.grad_and_accum_bytes)
                .saturating_add(self.optim_staging_and_workspace_bytes)
                .saturating_add(self.optim_allocation_padding_bytes)
                .saturating_add(self.null_basis_bytes),
            activation_bytes: extra_transient,
            pool_bytes: self.pool_bytes,
        }
    }
}
