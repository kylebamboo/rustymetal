#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated quantize interrupt suite with shared TELEMETRY_LOCK.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod concurrent;
mod single;
