#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated architecture model parity integration suite.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod arch_caps_parity;
mod arch_metadata_boundaries;
mod fold_gates;
mod gpt_oss;
mod llama4;
mod minicpm5;
mod mistral3_model;
mod mistral4_hf_parity;
mod mistral4_model;
mod mixtral_phi4;
mod muse_glimmer;
mod nanbeige;
mod qwen3_yarn_model;
mod qwen4;
