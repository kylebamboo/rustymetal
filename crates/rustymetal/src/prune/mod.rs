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

pub mod reap;
pub mod reap_collect;
pub mod reap_slice;
pub mod safetensors_stream;
pub mod strip_vision;
