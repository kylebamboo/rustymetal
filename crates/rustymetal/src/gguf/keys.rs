//! Shared GGUF metadata key and core tensor name constants.

/// GGUF model architecture metadata key.
pub(crate) const ARCHITECTURE: &str = "general.architecture";

/// GGUF token embedding tensor name.
pub(crate) const EMBED_NAME: &str = "token_embd.weight";

/// Legacy GGUF separator token ID metadata key (preserves llama.cpp's historical `"seperator"`
/// spelling; writers must continue emitting this exact key for byte-identical metadata).
pub(crate) const SEP_ID_LEGACY: &str = "tokenizer.ggml.seperator_token_id";

/// Corrected-spelling alias accepted by GGUF tokenizer readers alongside [`SEP_ID_LEGACY`].
pub(crate) const SEP_ID_ALIAS: &str = "tokenizer.ggml.separator_token_id";

#[cfg(test)]
mod tests {
    use super::{ARCHITECTURE, EMBED_NAME};

    #[test]
    fn architecture_key_matches_gguf_wire_value() {
        assert_eq!(ARCHITECTURE, "general.architecture");
    }

    #[test]
    fn embed_name_matches_gguf_wire_value() {
        assert_eq!(EMBED_NAME, "token_embd.weight");
    }
}
