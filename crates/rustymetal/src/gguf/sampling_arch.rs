//! Structural architecture tag captured at model load (GGUF `general.architecture` or HF
//! `model_type` / `text_config.model_type`) for serve-layer sampling presets.

use crate::json::Json;

/// Structural architecture tag used strictly for Layer-4 sampling presets (never inferred from
/// alias substrings). Captured from GGUF `general.architecture` or HF `model_type` /
/// `text_config.model_type`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SamplingArch {
    Qwen4Exp,
    NemoChonk,
    Gemma4,
    Qwen3,
    Qwen35,
    Lfm2,
}

impl SamplingArch {
    /// Parse a structural architecture tag (GGUF `general.architecture` or HF `model_type`).
    pub fn from_arch_tag(tag: &str) -> Option<Self> {
        let lower = tag.trim().to_ascii_lowercase();
        if lower.starts_with("qwen4") {
            Some(Self::Qwen4Exp)
        } else if lower == "nemochonk" || lower == "nemotron_shortcut" {
            Some(Self::NemoChonk)
        } else if lower.starts_with("gemma4") {
            Some(Self::Gemma4)
        } else if lower.starts_with("qwen35") || lower.starts_with("qwen3_5") {
            Some(Self::Qwen35)
        } else if lower.starts_with("qwen3") {
            Some(Self::Qwen3)
        } else if lower.starts_with("lfm2") {
            Some(Self::Lfm2)
        } else {
            None
        }
    }

    /// Capture from Hugging Face `config.json` (`text_config.model_type` or `model_type`).
    pub fn from_hf_config(root: &Json) -> Option<Self> {
        let text_mt = root
            .get("text_config")
            .and_then(|t| t.get("model_type"))
            .and_then(Json::as_str);
        let model_type = root.get("model_type").and_then(Json::as_str);
        text_mt
            .and_then(Self::from_arch_tag)
            .or_else(|| model_type.and_then(Self::from_arch_tag))
    }

    /// Canonical lowercase name reported in `GET /props` (`sampling_defaults.arch`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Exp => "qwen4exp",
            Self::NemoChonk => "nemochonk",
            Self::Gemma4 => "gemma4",
            Self::Qwen3 => "qwen3",
            Self::Qwen35 => "qwen35",
            Self::Lfm2 => "lfm2",
        }
    }
}
