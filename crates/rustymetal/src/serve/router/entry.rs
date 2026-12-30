//! Per-model configuration of the multi-model router.

use crate::serve::ServeConfig;
use crate::{AttnImpl, Device, ExecMode, MatmulImpl};
use std::path::PathBuf;

/// Per-model configuration in a multi-model router.
#[derive(Clone, Debug)]
pub struct ModelEntryConfig {
    pub alias: String,
    /// Model directory or `.gguf` path (`None` only for pre-loaded in-memory Rust API models).
    pub path: Option<PathBuf>,
    pub draft_path: Option<PathBuf>,
    /// Optional WSP `edits.json` / `session.json` / `edit.safetensors` (`wsp-lowrank-edit-v1`)
    /// overlay (`--wsp-patch`).
    pub wsp_patch: Option<PathBuf>,
    /// Optional per-region scale overrides for `.safetensors` `--wsp-patch` bundles.
    pub wsp_scales: crate::wsp::WspScaleArgs,
    /// Opt in to routed MoE expert targets (`MoeDown` / `Gemma4MoeDown`) when applying `wsp_patch`.
    pub wsp_allow_routed_experts: bool,
    /// Multimodal projector GGUF path(s) (`--mmproj`, repeatable for vision + audio).
    pub mmproj: Vec<PathBuf>,
    /// Override non-structural `--mmproj` metadata `(family, tier, task)` tag mismatches.
    pub allow_mmproj_mismatch: bool,
    /// Per-image token budget overrides `(min, max)` for the projector (`None` = its default).
    pub image_tokens: (Option<usize>, Option<usize>),
    pub serve: ServeConfig,
    /// Deficit WRR scheduling weight (`>= 1`, default `1`).
    pub weight: u32,
    /// Per-model bounded queue depth (`0` = unbounded; default `64`).
    pub max_queue_depth: usize,
    /// Pinned models are never evicted by LRU memory pressure.
    pub pinned: bool,
    /// Whether to load this model at router startup.
    pub preload: bool,
    /// Per-model override for on-demand auto-loading (`None` inherits `RouterConfig::auto_load`).
    pub auto_load: Option<bool>,
    pub device: Device,
    pub exec_mode: ExecMode,
    pub attn_impl: AttnImpl,
    pub matmul_impl: MatmulImpl,
    pub f32_residual: bool,
    pub offload: crate::offload::OffloadOptions,
    /// Optional explicit byte estimate override (mainly for tests / in-memory models).
    pub estimated_bytes_override: Option<u64>,
}

impl ModelEntryConfig {
    /// Validate decoder-only loop guard against the normalized model path.
    #[doc(hidden)]
    pub fn validate_loop_guard_startup(&self) -> crate::Result<()> {
        if self.serve.loop_guard.is_some() && let Some(path) = self.path.as_deref() {
            super::super::loop_guard::check_encoder_path(path)
                .map_err(|msg| crate::Error::InvalidArgument(msg.into()))?;
        }
        Ok(())
    }

    pub fn from_serve(alias: impl Into<String>, path: Option<PathBuf>, mut serve: ServeConfig) -> Self {
        let alias = alias.into();
        serve.alias = alias.clone();
        let max_queue_depth = serve.max_queue_depth;
        ModelEntryConfig {
            alias,
            path,
            draft_path: None,
            wsp_patch: None,
            wsp_scales: crate::wsp::WspScaleArgs::default(),
            wsp_allow_routed_experts: false,
            mmproj: Vec::new(),
            allow_mmproj_mismatch: false,
            image_tokens: (None, None),
            serve,
            weight: 1,
            max_queue_depth,
            pinned: false,
            preload: true,
            auto_load: None,
            device: Device::Gpu,
            exec_mode: ExecMode::Fast,
            attn_impl: AttnImpl::Exact,
            matmul_impl: MatmulImpl::Exact,
            f32_residual: false,
            offload: crate::offload::OffloadOptions::default(),
            estimated_bytes_override: None,
        }
    }
}
