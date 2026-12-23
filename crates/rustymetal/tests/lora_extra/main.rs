#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated LoRA merge/fuse/serve/PEFT/IA3/gauge-fix integration suite.

#[path = "../support/moe_synth.rs"]
pub(crate) mod moe_synth;
pub(crate) use moe_synth::tmp_path;

mod fuse;
mod gauge_fixes;
mod gguf_mixed_rank;
mod ia3;
mod jsonl_eos;
mod merge;
mod peft_interop;
mod serve;
