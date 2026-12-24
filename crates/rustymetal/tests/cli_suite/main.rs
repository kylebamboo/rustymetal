#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated CLI refusals, consumer, checkpoint, bench-matrix, and eval integration suite.

#[path = "../support/gguf_writer.rs"]
pub(crate) mod gguf_writer;
pub(crate) use gguf_writer::tmp_path;
#[path = "../../examples/eval_ppl/main.rs"]
pub(crate) mod eval_ppl_bin;

mod bench_matrix_auto;
mod checkpoint_cli;
mod cli_matrix;
mod consumer_s1;
mod consumer_s3;
mod eval_metrics;
mod eval_ppl;
mod lora_resume;
mod mtp_policy_cli;
mod refusals;
mod slice2_vocab_and_matrix;

pub(crate) use refusals::{MISSING, TmpPath, assert_refused, run, run_code, run_full, write_tiny_model};
