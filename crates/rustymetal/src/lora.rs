//! LoRA / QLoRA fine-tuning: low-rank adapters on the frozen linear layers of a
//! [`LlamaModel`] (dense, MLX-quantised or GGUF base weights), trained with AdamW, saved and
//! loaded in Hugging Face PEFT's layout.
//!
//! The adapted layer, its initialisation, scale and the training loss are pinned in
//! docs/FP_CONTRACT.md "LoRA": everything is a graph of bit-exact ops, so the loss curve and
//! every adapter weight are identical on the GPU and the CPU and on every run. A freshly
//! initialised adapter (B = 0) leaves every logit unchanged, bit for bit.
//!
//! Training takes one sequence ([`LoraTrainer::step`]), a right-padded [`Batch`]
//! ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
//! ([`LoraTrainer::step_accum`]) per update. The GPU is needed for real models; the CPU stream
//! is the bit-exact reference for tests on small ones.
//!
//! ```no_run
//! use rustymetal::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
//! # fn f(mut model: rustymetal::nn::LlamaModel, tokens: Vec<u32>, prompt_len: usize) -> rustymetal::Result<()> {
//! model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default())?);
//! let mut trainer = LoraTrainer::new(&model, 1e-4, 0.0)?;
//! let mask = completion_mask(prompt_len, tokens.len());
//! for _ in 0..100 {
//!     let stats = trainer.step(&mut model, &tokens, &mask)?; // loss, grad_norm
//! }
//! if let Some(a) = &model.adapter {
//!     a.save("my-adapter")?;
//! }
//! # Ok(()) }
//! ```


/// PEFT's weights file name inside an adapter directory.
pub const WEIGHTS_FILE: &str = "adapter_model.safetensors";
/// PEFT's config file name inside an adapter directory.
pub const CONFIG_FILE: &str = "adapter_config.json";
/// Trainer sidecar holding AdamW `F32` first/second moments in canonical parameter order.
pub const OPTIMIZER_STATE_FILE: &str = "optimizer_state.safetensors";
/// Optional 5th trainer sidecar holding detached `F32` Tail-EMA shadow tensors (`e.<canon>`).
pub const EMA_STATE_FILE: &str = "ema_state.safetensors";
/// Exact NB-LoRA A masters, alongside the folded PEFT adapter.
pub const NB_LORA_STATE_FILE: &str = "nb_lora_state.safetensors";
/// Child directory holding EMA PEFT exports (`<dir>/ema/{adapter_model.safetensors, adapter_config.json}`).
pub const EMA_EXPORT_DIR: &str = "ema";
/// Trainer sidecar holding strict RFC 8259 resume metadata & sibling SHA-256 digests.
pub const TRAINER_STATE_FILE: &str = "trainer_state.json";
/// Prefix of every tensor name: `PeftModel.base_model` (a `LoraModel`) `.model` (the
/// Hugging Face model), as PEFT's `get_peft_model_state_dict` writes it.
pub(crate) const PEFT_PREFIX: &str = "base_model.model.";

mod active;
mod adapter;
mod bank;
pub(crate) use bank::{INVALID_SEQUENCE_BANK, ROLES, SequenceBank, invalid_sequence_bank};
mod batch;
pub mod checkpoint;
mod config;
mod delta_norm;
mod dora;
mod ema;
pub mod ema_cli;
mod ffn;
mod gguf;
mod ia3;
mod io;
pub(crate) use io::VerifiedPeft;
mod merge;
pub mod null_basis;
mod probe;
mod draft_train;
pub use draft_train::train_draft_head;
#[doc(hidden)]
pub mod riemannion_elig;
mod saved;
pub mod telemetry;
mod train;
pub mod train_probe;
pub mod yield_ctl;
#[doc(hidden)]
pub use active::{LoraBankGuard, override_lora_bank};
pub use active::{
    ActiveAdapter, AdapterOverrideGuard, LowRankOverlay, MtpLoraOverlay, MtpModule,
    clear_adapter_override, override_adapter, override_lowrank_overlay,
};
pub use adapter::*;
pub use bank::{LoraModality, LoraMoeBank};
#[doc(hidden)]
pub use bank::LoraBankStep;
pub(crate) use bank::TOO_MANY_HEADS;
pub(crate) use batch::{detached_logps, exact_head_row, sample_shifted_row, sample_shifted_row_with_key, score_online_row, selected_logit, target_nlls, tempered_target_nlls};
pub use batch::{
    Batch, LOSS_CHUNK_ROWS, LOSS_CHUNK_ROWS_FORCE, LossChunkRowsForce, batch_loss,
    batch_loss_with_aux, batch_nll_sum, batch_nll_sum_with_aux, completion_mask, loss,
    loss_with_dropout, sample_aux_exit_pass, target_log_probs, validate_loop_aux_exit_weight,
};
pub use config::*;
pub use delta_norm::{DeltaNormClamp, DeltaNormMode};
pub(crate) use delta_norm::DeltaNormSummary;
pub use dora::{
    DORA_NORM_CHUNK_ROWS, DORA_NORM_CHUNK_ROWS_FORCE, dora_normed_warning,
    dora_rmsnorm_followed_targets, is_rmsnorm_followed,
};
pub use ema::{
    ERR_EMA_DECAY_RANGE, ERR_EMA_MERGE_OVERLAP, ERR_EMA_RESUME_MISMATCH,
    ERR_EMA_RESUME_WITHOUT_EMA, ERR_EMA_START_STEP_RANGE, ERR_EMA_START_STEP_REQUIRES_DECAY,
    EmaConfig, EmaState, UpdateFaultForTest, ema_recurrence_exact_f32, err_resume_invalid_ema,
    expected_ema_updates, is_valid_ema_decay, parse_ema_decay_str,
};
pub use ema_cli::{
    DEFAULT_TRAIN_STEPS, EmaCliConfig, estimate_ema_footprint_from_headers,
    estimate_ema_footprint_from_headers_with_plan, parse_layers_spec,
    validate_save_merged_ema_overlap,
};
pub(crate) use ffn::{
    adapt_batch_projections, has_batch_adapter, linear_adapted_batch, pullback_block_output,
    feed_forward, feed_forward_add, feed_forward_batch, feed_forward_direct, feed_forward_probed,
    feed_forward_probed_direct, feed_forward_with, linear_adapted, linear_adapted_add,
};
pub use ia3::{Ia3Config, check_ia3_cli_flags};
pub(crate) use ia3::{scale_input, scale_input_gathered};
pub use merge::*;
pub use probe::{LoraProbeStepMetrics, build_synthetic_lora_batch};
pub use saved::{SavedKind, base_arrays, modules_to_save_includes_lm_head};
pub use train::*;

mod routed;
