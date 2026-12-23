#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated SSD/MoE offload integration suite with shared TELEMETRY_LOCK.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;


mod addressing_and_lookahead;
mod cli_refusals;
mod lookahead_attach;
mod moe_fp_rework;
mod moe_parity;
mod moe_store_slice2;
