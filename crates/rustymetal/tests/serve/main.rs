#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated core HTTP/SSE `rustymetal serve` integration suite.

#[path = "../support/agentic.rs"]
pub(crate) mod agentic;
#[path = "../support/scripted.rs"]
pub(crate) mod scripted;
#[path = "../support/tmp_path.rs"]
mod tmp_path;

mod api_input_boundaries;
mod batch_decode;
mod core;
mod embed;
mod extent_props;
mod fuse_adapter_serve;
mod harmony;
mod ingress;
mod kv_spill_lagrangian_lru;
mod kv_spill_recall;
mod logprobs;
mod loop_guard;
mod loop_guard_boundaries;
mod messages_routes;
mod mistral_think;
mod muse15;
mod nemotron_think;
mod ollama;
mod paged_kv;
mod paged_kv_fast;
mod qwen4_mtp;
mod readout_boundaries;
mod request_boundaries;
mod responses;
mod shutdown;
mod wsp_mount_responses_and_ollama_boundaries;
mod paged_kv_flash;
mod paged_kv_archs;
mod paged_kv_gemma4;
mod paged_kv_llama4;
mod paged_kv_muse;
mod paged_kv_nemotron_h;
