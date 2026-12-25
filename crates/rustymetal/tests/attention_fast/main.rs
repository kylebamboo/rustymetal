#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated Flash / MLA / SWA / TQ4 attention & RoPE-scaling suite.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod flash_attention;
mod flash_d72;
mod flash_kv;
mod mistral_swa;
mod mla_attention;
mod mla_decode_splitk;
mod rope_scaling;
mod tq4_kv_s3;

#[path = "../support/swa_ring_fixture.rs"]
mod swa_ring_fixture;
mod tq16_verify_and_overflow_boundaries;
