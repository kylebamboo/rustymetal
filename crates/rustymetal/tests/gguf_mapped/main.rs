#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated mmap / zero-copy / CoW safetensors memory-accounting suite.

#[path = "../support/gemma4_safetensors.rs"]
pub(crate) mod gemma4_safetensors;
#[path = "../support/gguf_writer.rs"]
pub(crate) mod gguf_writer;
pub(crate) use gguf_writer::tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod file_format_boundaries;
mod host_embed;
mod mapped_q4k;
mod mapped_window_pin;
mod patched_safetensors_cow;
mod patched_safetensors_export;
mod q40_mapped;
mod q5k_mapped;
mod q6k_mapped;
mod q80_mapped;
mod safetensors_tests;
