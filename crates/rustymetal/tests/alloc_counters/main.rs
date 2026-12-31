#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated allocator zero-leak, peak-memory, and timeline suite with shared TELEMETRY_LOCK.

#[path = "../support/gguf_writer.rs"]
pub(crate) mod gguf_writer;
#[path = "../support/gemma4_safetensors.rs"]
pub(crate) mod gemma4_safetensors;
pub(crate) use gguf_writer::tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod bounded_memory;
#[cfg(target_os = "macos")]
mod dpo_prefixflow;
mod flush_pipeline;
mod gemma4_zero_copy_memory;
mod grad_checkpoint_memory;
mod inkling2_grad_checkpoint_zero_leak;
mod leaks;
mod load_memory;
mod paged_batch_zero_leak;
mod timeline;
mod tq4_kv_zero_leak;
mod train_s3_selective_and_probe;
#[cfg(target_os = "macos")]
mod train_s4_attribution;
mod train_telemetry_trace;

#[path = "../multimodal/llama4_fixture.rs"]
mod llama4_fixture;
mod llama4_mmproj;
