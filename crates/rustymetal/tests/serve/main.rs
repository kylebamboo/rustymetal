#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated core HTTP/SSE `rustymetal serve` integration suite.

#[path = "../support/agentic.rs"]
pub(crate) mod agentic;
#[path = "../support/scripted.rs"]
pub(crate) mod scripted;

mod batch_decode;
mod core;
mod embed;
mod harmony;
mod ingress;
mod logprobs;
mod mistral_think;
mod muse15;
mod nemotron_think;
mod ollama;
mod qwen4_mtp;
mod responses;
mod shutdown;
