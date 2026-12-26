#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated serve agentic/tools/spec/profiles/radix/persist suite with shared TELEMETRY_LOCK.

#[path = "../support/agentic.rs"]
pub(crate) mod agentic;
#[path = "../support/scripted.rs"]
pub(crate) mod scripted;
#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod agentic_tests;
mod autotune_and_rmvf_boundaries;
mod autotune_v2_boundaries;
mod encoder_serve;
mod grammar_and_json_schema_boundaries;
mod persist;
mod profile_tune_boundaries;
mod profiles;
mod radix;
mod sealed_spec;
mod spec;
mod tool_families;
mod tool_messages;
mod tool_thoughts;
