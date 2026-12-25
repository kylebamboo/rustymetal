#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated PLE store integration suite.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod core;
mod ple_boundaries;
mod rework;
