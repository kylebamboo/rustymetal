#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated MoE ops, model, and LoRA integration suite.

#[path = "../support/moe_synth.rs"]
pub(crate) mod moe_synth;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod extent_s1a;
mod extent_s1a_extra;
mod lora;
mod lora_gguf;
mod model;
mod ops;
mod real;
