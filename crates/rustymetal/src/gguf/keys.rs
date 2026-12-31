//! Shared GGUF metadata key constants.

/// Legacy GGUF separator token ID metadata key (preserves llama.cpp's historical `"seperator"`
/// spelling; writers must continue emitting this exact key for byte-identical metadata).
pub(crate) const SEP_ID_LEGACY: &str = "tokenizer.ggml.seperator_token_id";

/// Corrected-spelling alias accepted by GGUF tokenizer readers alongside [`SEP_ID_LEGACY`].
pub(crate) const SEP_ID_ALIAS: &str = "tokenizer.ggml.separator_token_id";
