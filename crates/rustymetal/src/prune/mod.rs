//! Structural model pruning primitives and streaming checkpoint writers:
//! - [`safetensors_stream`]: hardened zero-copy streaming Safetensors reader and atomic writer
//!   (`ReplacingFile` + `InterruptScope` + `FileImage::slice` + page release + SIGBUS guard).
//! - [`strip_vision`]: multimodal tower removal, wrapper normalization, protected PLE checks,
//!   and `config.json` / `model.safetensors.index.json` rewriting (`rustymetal prune strip-vision`
//!   and `rustymetal hf-to-gguf --text-only`).

pub mod safetensors_stream;
pub mod strip_vision;
