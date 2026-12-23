#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated GLM-5 model, components, and MTP suite with shared TELEMETRY_LOCK.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod components;
mod model;
mod mtp;
