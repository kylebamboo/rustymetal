#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated quantised layouts and core pure-op integration suite.

mod argmax;
mod dtypes;
mod f32_residual;
mod matvec;
mod norms;
mod q10_layout;
mod q2k_q3k_layout;
mod q40_layout;
mod q4k_expert_views;
mod q4k_fast_golden;
mod q4k_layout;
mod q80_layout;
mod qmatmul_t;
mod quant_layout;
mod robustness;
mod seg_matmul;
mod selection;

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda;
