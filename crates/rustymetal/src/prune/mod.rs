//! Structural model pruning primitives and streaming checkpoint writers:
//! - [`safetensors_stream`]: hardened zero-copy streaming Safetensors reader and atomic writer
//!   (`ReplacingFile` + `InterruptScope` + `FileImage::slice` + page release + SIGBUS guard).
//! - [`strip_vision`]: multimodal tower removal, wrapper normalization, protected PLE checks,
//!   and `config.json` / `model.safetensors.index.json` rewriting (`rustymetal prune strip-vision`
//!   and `rustymetal hf-to-gguf --text-only`).
//! - [`reap`]: `rustymetal.reap/1` JSON schema (`<= 1 MiB`), strict fail-closed validation, and T0
//!   deterministic expert selection (`reap-mean`, `reap-mass`, group-routed `n_group > 1`).
//! - [`reap_collect`]: `ExecMode::Exact` read-only MoE forward hooks and T0 host `f64`
//!   calibration accumulator (`rustymetal prune reap-collect`).
//! - [`reap_slice`]: zero-dequant raw-byte GGUF & HF Safetensors MoE slicer
//!   (`rustymetal prune reap-slice`).
//! - [`width_ridge`]: Exact-tier (`ExecMode::Exact`) dense MLP intermediate-width Delta-Ridge
//!   pruner with rolling `BF16` sequential error compensation and zero-`unsafe` T0
//!   [`prune_ridge::PackedTileCholesky`] (`rustymetal prune width-ridge`).

pub use reference::cholesky as prune_ridge;
pub mod fold_gates;
mod fold_gates_io;
pub mod ratchet;
pub mod reap;
pub mod reap_collect;
pub mod reap_slice;
pub mod safetensors_stream;
pub mod strip_vision;
pub mod width_ridge;
mod width_ridge_arch;
mod width_ridge_inspect;
mod width_ridge_io;
mod width_ridge_pass;
mod width_ridge_solve;
