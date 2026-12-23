#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated attention tile/scratch config & KV dtype suite with shared TELEMETRY_LOCK.

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod attention;
mod attention_scratch;
mod kv_dtype;
