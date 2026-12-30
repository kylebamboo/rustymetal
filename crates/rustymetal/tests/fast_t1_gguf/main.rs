#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated Tier T1 dense & GGUF matmul / deq-tile / norm integration suite
//! (zero process-global telemetry mutation; submodules run concurrently).

mod dense;
mod deq_tiles;
mod fp4_qmv;
mod gguf_core;
mod gguf_mm64;
mod gguf_mm64_act;
mod gguf_mm64x32;
mod iq1;
#[path = "../support/iq1.rs"]
mod iq1_blocks;
mod mm_6kib;
mod norm;
mod q2k_q3k_verbatim;
mod tq;
#[path = "../support/tq.rs"]
mod tq_blocks;
