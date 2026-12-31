//! Host-only falsification matrix and ignored CUDA toolchain/device gates for Slice 2
//! (`cuda-check-s2-nvrtc-sm-auto-edit`).
//!
//! Host-only command (macOS & Linux CI, zero driver/GPU):
//! `RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1 cargo test -p rustymetal-kernels --features cuda --test cuda_sm_dispatch`

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "cuda_sm_dispatch/device.rs"]
mod device;
#[path = "cuda_sm_dispatch/fixtures.rs"]
mod fixtures;
#[path = "cuda_sm_dispatch/host_artifacts.rs"]
mod host_artifacts;
#[path = "cuda_sm_dispatch/host_cache_bind.rs"]
mod host_cache_bind;
#[path = "cuda_sm_dispatch/host_exact.rs"]
mod host_exact;
#[path = "cuda_sm_dispatch/host_policy.rs"]
mod host_policy;
#[path = "cuda_sm_dispatch/toolchain.rs"]
mod toolchain;

#[test]
fn exact_bypasses_fast_and_preserves_c4_c6_identity() {
    host_exact::exact_bypasses_fast_and_preserves_c4_c6_identity();
}

#[test]
fn generic_c6_build_skips_suffix_tools() {
    host_exact::generic_c6_build_skips_suffix_tools();
}

#[test]
fn checked_cc_rows_and_context_limits() {
    host_policy::checked_cc_rows_and_context_limits();
}

#[test]
fn shape_stride_cluster_and_portable_refusal() {
    host_policy::shape_stride_cluster_and_portable_refusal();
}

#[test]
fn blackwell_driver_ptx_and_compiler_floors() {
    host_policy::blackwell_driver_ptx_and_compiler_floors();
}

#[test]
fn embedded_manifest_binds_without_nvrtc() {
    host_artifacts::embedded_manifest_binds_without_nvrtc();
}

#[test]
fn nvrtc_suffix_acceptance_and_ptx_header_verification() {
    host_artifacts::nvrtc_suffix_acceptance_and_ptx_header_verification();
}

#[test]
fn fast_cache_isolates_and_revalidates_every_input() {
    host_cache_bind::fast_cache_isolates_and_revalidates_every_input();
}

#[test]
fn raw_load_and_checked_bind_gate_auto() {
    host_cache_bind::raw_load_and_checked_bind_gate_auto();
}

#[test]
#[ignore]
fn compile_target_matrix() {
    toolchain::run_compile_target_matrix();
}

#[test]
#[ignore]
fn first_device() {
    device::run_first_device();
}

#[test]
#[ignore]
fn first_device_native() {
    device::run_first_device_native();
}

#[test]
#[ignore]
fn first_device_jit() {
    device::run_first_device_jit();
}
