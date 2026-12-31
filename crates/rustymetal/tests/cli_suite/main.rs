#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated CLI refusals, consumer, checkpoint, bench-matrix, and eval integration suite.

#[path = "../support/gguf_writer.rs"]
pub(crate) mod gguf_writer;
pub(crate) use gguf_writer::tmp_path;
#[path = "../../examples/eval_ppl/main.rs"]
pub(crate) mod eval_ppl_bin;

#[path = "../../examples/rl_train.rs"]
#[allow(dead_code)]
mod rl_train_bin;
#[path = "../support/prime_gguf.rs"]
mod prime_gguf;

// Exercise the binary's private tune and share APIs, using the same source modules as the CLI.
#[path = "../../src/bin/cli"]
#[allow(dead_code)]
mod cli {
    pub mod bench_share;
    pub mod catalog;
    pub mod config;
    pub mod curl;
    pub mod doctor;
    pub mod eval_gates;
    pub mod flags;
    pub mod models;
    pub mod tune;
}

mod bench_matrix_auto;
mod check;
mod checkpoint_cli;
mod cli_config_precedence;
mod cli_matrix;
mod cli_tune_daemon_share_boundaries;
mod consumer_s1;
mod consumer_s3;
mod encoded_video;
mod eval_metrics;
mod eval_ppl;
mod examples_cli_hygiene;
mod extent_cli;
mod fold_gates;
mod fuse_adapter_cli;
mod kv_load_policy_boundaries;
mod loop_guard;
mod lora_resume;
mod mtp_policy_cli;
mod host_embed;
mod paged_kv_cli;
mod periodic_checkpoint_boundaries;
mod quantize;
mod refusals;
mod sidecar_cli;
mod slice2_vocab_and_matrix;
mod unified_profile_cli;

mod tiny_model;

pub(crate) use tiny_model::write_tiny_model;
pub(crate) use refusals::{MISSING, TmpPath, assert_refused, run, run_code, run_full};

fn serve_listening_details(stderr: &str) -> Option<&str> {
    // The child can be between writes to stderr. Ignore the unterminated tail.
    let (complete_lines, _) = stderr.rsplit_once('\n')?;
    complete_lines.lines().find_map(|line| {
        line.split_once("listening on http://").map(|(_, details)| details)
    })
}

#[test]
fn serve_readiness_requires_a_newline() {
    let details = "127.0.0.1:54321 (alias=\"model\", slots=1)";
    let banner = format!("profile: hit\nrustymetal serve listening on http://{details}");
    assert_eq!(serve_listening_details(&banner), None);
    assert_eq!(serve_listening_details(&format!("{banner}\npartial stderr")), Some(details));
}
