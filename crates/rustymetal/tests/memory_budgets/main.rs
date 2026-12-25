#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated KV/linear memory budget, preflight, and in-place write suite with shared TELEMETRY_LOCK.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod indexing;
mod kv_memory;
mod linear_memory;
mod model;
mod prefill_scratch_contention;
mod preflight;
mod preflight_and_filemap_boundaries;
