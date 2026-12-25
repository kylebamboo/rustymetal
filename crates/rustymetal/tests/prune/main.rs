#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated REAP / vision-strip / width-pruning suite with shared TELEMETRY_LOCK.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

mod prune_io_and_math_boundaries;

mod reap;
mod reap_edge;
mod ridge_cholesky;
mod strip;
mod width_ridge;
