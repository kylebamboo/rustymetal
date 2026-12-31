//! Standalone Win64 native test crate using the production process backend.
//!
//! Build the Metal library, then use rustc --test --edition 2024 with
//! --extern metal=target/debug/libmetal.rlib and -L dependency=target/debug/deps.
//! Run the resulting executable with the windows_reward_job_native filter.
#![cfg(target_os = "windows")]

use metal::sys;

#[path = "mod.rs"]
mod sys_process;

#[path = "../win32_abi/overlapped.rs"]
mod win32_abi;
