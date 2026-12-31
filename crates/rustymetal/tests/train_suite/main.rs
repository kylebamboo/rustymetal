#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated training, finetune, grad, chunked-loss, and DPO suite with shared TELEMETRY_LOCK.

#[path = "../support/moe_synth.rs"]
pub(crate) mod moe_synth;
pub(crate) use moe_synth::tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod checkpoint_and_optim_boundaries;
mod chunked_loss;
mod delta_norm;
mod dpo;
mod dpo_ref_cache_and_export_boundaries;
mod dpo_telemetry_trace;
mod finetune;
mod finetune_hybrid;
mod grad;
mod gspo;

mod moe_train;
mod train;
mod riemannion_exact_killer;
