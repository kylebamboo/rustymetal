#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated C11 and Python `ctypes` ABI integration suite (`c_and_python_{abi,sampling_lora,wsp}`).

#[path = "../common/mod.rs"]
pub(crate) mod common;
#[path = "../../../rustymetal/tests/support/tmp_path.rs"]
pub(crate) mod tmp_path;

/// Binary-wide lock for any submodule touching process-global C-ABI `Registry` or telemetry state.
#[allow(dead_code)]
pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod core_abi;
mod core_models_generate_boundaries;
mod depth_probe;
mod sampling_lora;
mod wsp;
mod wsp_abi_boundaries;
