//! Model-aware sampling defaults, five-layer precedence, shared serve-layer validation,
//! hardened HF `generation_config.json` loading, and unified `GET /props` serialization.

mod io;
pub(crate) use io::{apply_models_config_sampling_defaults, parse_json_f32};
pub use io::{
    format_props_json, load_generation_config, load_generation_config_with_warnings, parse_cli_sampling_flag,
};

use crate::json::Json;
use crate::random::SamplerChainParams;
use crate::{Error, Result};
use std::path::Path;

/// Maximum `generation_config.json` file size accepted by `serve` (`1 MiB`).
pub const MAX_GENERATION_CONFIG_BYTES: usize = 1_048_576;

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

    /// Layer-4 `(SamplingArch, ThinkingMode)` preset table.
    pub fn preset(self, thinking_disabled: bool) -> SamplingDefaults {
        match (self, thinking_disabled) {
            (Self::Qwen4Exp, false) => SamplingDefaults {
                temperature: Some(1.0),
                top_p: Some(0.95),
                top_k: Some(20),
                presence_penalty: Some(0.0),
                ..SamplingDefaults::default()
            },
            (Self::Qwen4Exp, true) => SamplingDefaults {
                temperature: Some(0.7),
                top_p: Some(0.8),
                top_k: Some(20),
                presence_penalty: Some(1.5),
                ..SamplingDefaults::default()
            },
            (Self::NemoChonk, _) => SamplingDefaults {
                temperature: Some(1.0),
                top_p: Some(1.0),
                min_p: Some(0.005),
                ..SamplingDefaults::default()
            },
            (Self::Gemma4, _) => SamplingDefaults {
                temperature: Some(1.0),
                top_p: Some(0.95),
                top_k: Some(64),
                ..SamplingDefaults::default()
            },
            (Self::Qwen3 | Self::Qwen35, false) => SamplingDefaults {
                temperature: Some(0.6),
                top_p: Some(0.95),
                top_k: Some(20),
                ..SamplingDefaults::default()
            },
            (Self::Qwen3 | Self::Qwen35, true) => SamplingDefaults {
                temperature: Some(0.7),
                top_p: Some(0.8),
                top_k: Some(20),
                ..SamplingDefaults::default()
            },
            (Self::Lfm2, _) => SamplingDefaults {
                temperature: Some(0.3),
                min_p: Some(0.15),
                ..SamplingDefaults::default()
            },
        }
    }
}

/// Canonicalize `-0.0` -> `+0.0` so `/props` and resolved params never carry signed zero.
#[inline]
pub fn canonicalize_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Optional per-field sampling overrides used for `L1` (request), `L2` (CLI / `--models-config`),
/// `L3` (HF `generation_config.json`), and `L4` (`(SamplingArch, ThinkingMode)`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<i32>,
}

impl SamplingDefaults {
    /// `true` when every field is `None`.
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.min_p.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
            && self.repeat_penalty.is_none()
            && self.repeat_last_n.is_none()
    }

    /// Canonicalize `-0.0` -> `+0.0` on every present `f32` field.
    pub fn canonicalized(self) -> Self {
        Self {
            temperature: self.temperature.map(canonicalize_f32),
            top_p: self.top_p.map(canonicalize_f32),
            top_k: self.top_k,
            min_p: self.min_p.map(canonicalize_f32),
            presence_penalty: self.presence_penalty.map(canonicalize_f32),
            frequency_penalty: self.frequency_penalty.map(canonicalize_f32),
            repeat_penalty: self.repeat_penalty.map(canonicalize_f32),
            repeat_last_n: self.repeat_last_n,
        }
    }

    /// Per-field overlay: fields present in `self` win over `fallback` (`Option::or`).
    pub fn overlay_over(self, fallback: Self) -> Self {
        Self {
            temperature: self.temperature.or(fallback.temperature),
            top_p: self.top_p.or(fallback.top_p),
            top_k: self.top_k.or(fallback.top_k),
            min_p: self.min_p.or(fallback.min_p),
            presence_penalty: self.presence_penalty.or(fallback.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(fallback.frequency_penalty),
            repeat_penalty: self.repeat_penalty.or(fallback.repeat_penalty),
            repeat_last_n: self.repeat_last_n.or(fallback.repeat_last_n),
        }
    }

    /// Apply present fields onto `params` (typically `SamplerChainParams::default()`), preserving
    /// any canonicalized `0.0` / `0` / `1.0`.
    pub fn apply_to(&self, params: &mut SamplerChainParams) {
        if let Some(v) = self.temperature {
            params.temperature = canonicalize_f32(v);
        }
        if let Some(v) = self.top_p {
            params.top_p = canonicalize_f32(v);
        }
        if let Some(v) = self.top_k {
            params.top_k = v;
        }
        if let Some(v) = self.min_p {
            params.min_p = canonicalize_f32(v);
        }
        if let Some(v) = self.presence_penalty {
            params.presence_penalty = canonicalize_f32(v);
        }
        if let Some(v) = self.frequency_penalty {
            params.frequency_penalty = canonicalize_f32(v);
        }
        if let Some(v) = self.repeat_penalty {
            params.repeat_penalty = canonicalize_f32(v);
        }
        if let Some(v) = self.repeat_last_n {
            params.repeat_last_n = v;
        }
    }

    /// Validate all present fields under server-config rules (`--models-config` / `ServeConfig`).
    pub fn validate_server_config(&self) -> Result<()> {
        validate_serve_sampling(self, ValidationMode::ServerConfig).map_err(Error::InvalidArgument)
    }
}

/// Validation target determining subnormal temperature handling and exact diagnostic phrasing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ValidationMode {
    /// HTTP request JSON: `<field> must be finite and in <range>, got <val>`.
    HttpRequest,
    /// Server defaults (`--models-config` / `ServeConfig::validate()`):
    /// `<field> must be <range>, got <val>`, rejecting subnormal temperatures that DAZ-flush to `0.0`.
    ServerConfig,
}

/// Shared serve-layer sampling validator across HTTP requests, `--models-config`, `ServeConfig`,
/// and `generation_config.json`.
pub fn validate_serve_sampling(d: &SamplingDefaults, mode: ValidationMode) -> std::result::Result<(), String> {
    let err = |field: &str, range: &str, val: f32| match mode {
        ValidationMode::HttpRequest => format!("{field} must be finite and in {range}, got {val}"),
        ValidationMode::ServerConfig => format!("{field} must be {range}, got {val}"),
    };
    if let Some(v) = d.temperature {
        let ok = match mode {
            ValidationMode::HttpRequest => v.is_finite() && v >= 0.0,
            ValidationMode::ServerConfig => v.is_finite() && (v == 0.0 || reference::fp::flush(v) > 0.0),
        };
        if !ok {
            let range = match mode {
                ValidationMode::HttpRequest => "[0.0, inf)",
                ValidationMode::ServerConfig => "finite and >= 0.0 (0.0 or normal > 0.0)",
            };
            return Err(err("temperature", range, v));
        }
    }
    if let Some(v) = d.top_p
        && !(v.is_finite() && (0.0..=1.0).contains(&v))
    {
        let range = match mode {
            ValidationMode::HttpRequest => "[0.0, 1.0]",
            ValidationMode::ServerConfig => "finite and in [0.0, 1.0]",
        };
        return Err(err("top_p", range, v));
    }
    if let Some(v) = d.min_p
        && !(v.is_finite() && (0.0..=1.0).contains(&v))
    {
        let range = match mode {
            ValidationMode::HttpRequest => "[0.0, 1.0]",
            ValidationMode::ServerConfig => "finite and in [0.0, 1.0]",
        };
        return Err(err("min_p", range, v));
    }
    if let Some(v) = d.presence_penalty
        && !(v.is_finite() && (-2.0..=2.0).contains(&v))
    {
        let range = match mode {
            ValidationMode::HttpRequest => "[-2.0, 2.0]",
            ValidationMode::ServerConfig => "finite and in [-2.0, 2.0]",
        };
        return Err(err("presence_penalty", range, v));
    }
    if let Some(v) = d.frequency_penalty
        && !(v.is_finite() && (-2.0..=2.0).contains(&v))
    {
        let range = match mode {
            ValidationMode::HttpRequest => "[-2.0, 2.0]",
            ValidationMode::ServerConfig => "finite and in [-2.0, 2.0]",
        };
        return Err(err("frequency_penalty", range, v));
    }
    if let Some(v) = d.repeat_penalty
        && !(v.is_finite() && reference::fp::flush(v) > 0.0)
    {
        let range = match mode {
            ValidationMode::HttpRequest => "(0.0, inf)",
            ValidationMode::ServerConfig => "finite and > 0.0 (above subnormal FTZ)",
        };
        return Err(err("repeat_penalty", range, v));
    }
    Ok(())
}

/// Request-side context passed to `parse_gen_opts` after `ThinkingMode` is resolved.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SamplingContext {
    /// `true` on chat endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/api/chat`);
    /// `false` on raw completion endpoints (`/v1/completions`, `/api/generate`).
    pub apply_presets: bool,
    /// Resolved `ThinkingMode` (per-request disable/enable controls first, else `default_kwargs`, else enabled).
    pub thinking_disabled: bool,
}

impl SamplingContext {
    pub const fn chat(thinking_disabled: bool) -> Self {
        Self { apply_presets: true, thinking_disabled }
    }

    pub const fn raw() -> Self {
        Self { apply_presets: false, thinking_disabled: false }
    }
}

/// Server-level resolved sampling layers (`L2`, `L3`, `L4`) stored once on [`super::engine::SharedScheduler`].
#[derive(Clone, Debug)]
pub struct ResolvedSamplingConfig {
    pub arch: Option<SamplingArch>,
    pub arch_defaults_enabled: bool,
    pub cli: SamplingDefaults,
    pub generation_config: SamplingDefaults,
}

impl Default for ResolvedSamplingConfig {
    fn default() -> Self {
        Self {
            arch: None,
            arch_defaults_enabled: true,
            cli: SamplingDefaults::default(),
            generation_config: SamplingDefaults::default(),
        }
    }
}

impl ResolvedSamplingConfig {
    /// Build server-level sampling defaults from structural `arch`, optional HF model directory
    /// (probed ONLY when `arch_defaults_enabled` and `dir.is_dir()`), and `L2` CLI/config overrides.
    pub fn build(
        arch: Option<SamplingArch>,
        model_dir: Option<&Path>,
        arch_defaults_enabled: bool,
        cli: SamplingDefaults,
    ) -> Self {
        let generation_config = if arch_defaults_enabled {
            model_dir.map_or_else(SamplingDefaults::default, load_generation_config)
        } else {
            SamplingDefaults::default()
        };
        Self {
            arch,
            arch_defaults_enabled,
            cli: cli.canonicalized(),
            generation_config: generation_config.canonicalized(),
        }
    }

    /// Layer-4 arch preset for `thinking_disabled` (empty when disabled or unknown arch).
    pub fn arch_preset(&self, thinking_disabled: bool) -> SamplingDefaults {
        if self.arch_defaults_enabled {
            self.arch.map_or_else(SamplingDefaults::default, |a| a.preset(thinking_disabled))
        } else {
            SamplingDefaults::default()
        }
    }

    /// Effective `L2 > L3 > L4` defaults for a given `thinking_disabled` mode.
    pub fn defaults_for(&self, thinking_disabled: bool) -> SamplingDefaults {
        let l3 = if self.arch_defaults_enabled {
            self.generation_config
        } else {
            SamplingDefaults::default()
        };
        let l4 = self.arch_preset(thinking_disabled);
        self.cli.overlay_over(l3).overlay_over(l4).canonicalized()
    }

    /// Fully materialized `L2 > L3 > L4 > L5` `SamplerChainParams` for `thinking_disabled`.
    pub fn resolved_params(&self, thinking_disabled: bool) -> SamplerChainParams {
        let mut params = SamplerChainParams::default();
        self.defaults_for(thinking_disabled).apply_to(&mut params);
        params
    }

    /// Resolve `L1` request fields over server layers according to `ctx` and the greedy-override guard:
    /// - `ctx.apply_presets == false` -> strictly `L1 > L5`.
    /// - `req.temperature == Some(0.0)` -> strictly `L1 > L5` (suppresses `L2`, `L3`, `L4` for omitted fields).
    /// - Otherwise -> `L1 > L2 > L3 > L4 > L5`.
    pub fn resolve_request(
        &self,
        req: SamplingDefaults,
        ctx: SamplingContext,
        params: &mut SamplerChainParams,
    ) {
        let req = req.canonicalized();
        let combined = if !ctx.apply_presets || req.temperature == Some(0.0) {
            req
        } else {
            req.overlay_over(self.defaults_for(ctx.thinking_disabled))
        };
        combined.apply_to(params);
    }

    /// Provenance label reported by `GET /props` (`sampling_defaults.source`) for startup default mode.
    pub fn source_label(&self, thinking_disabled: bool) -> &'static str {
        let l2 = self.cli;
        let l3 = if self.arch_defaults_enabled {
            self.generation_config
        } else {
            SamplingDefaults::default()
        };
        let l4 = self.arch_preset(thinking_disabled);

        let (mut from_l2, mut from_l3, mut from_l4) = (false, false, false);
        macro_rules! track {
            ($field:ident) => {
                if l2.$field.is_some() {
                    from_l2 = true;
                } else if l3.$field.is_some() {
                    from_l3 = true;
                } else if l4.$field.is_some() {
                    from_l4 = true;
                }
            };
        }
        track!(temperature);
        track!(top_p);
        track!(top_k);
        track!(min_p);
        track!(presence_penalty);
        track!(frequency_penalty);
        track!(repeat_penalty);
        track!(repeat_last_n);

        match (from_l2, from_l3, from_l4) {
            (false, false, false) => "engine_default",
            (true, false, false) => "cli",
            (false, true, false) => "generation_config",
            (false, false, true) => "arch_preset",
            _ => "mixed",
        }
    }
}
