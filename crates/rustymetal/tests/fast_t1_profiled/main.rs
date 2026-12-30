#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated kernel-profile / fusion-flag / dispatch-counted T1 & fusion suite.

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod dense_decode_matvec;
mod fast_fusion_caps;
mod fast_matmul_add_and_glm4;
mod fusion;
mod fusion_rope;
mod fusion_rows;
mod gguf_splitk;
mod moe_q40_and_bucket;
mod moe_q4k;
mod moe_q6k_act;
