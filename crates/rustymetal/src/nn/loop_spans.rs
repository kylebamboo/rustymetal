//! Unified cross-architecture looped-trunk metadata, `--loop-passes` clamping, and
//! early-pass auxiliary exit dispatch across `Inkling-2`, `Nanbeige`, and `GLM 5.4`.

use super::{KvCache, LlamaModel};
use crate::json::Json;
use crate::nanbeige::NanbeigeLoop;
use crate::{Array, Error, Result};
use std::path::Path;

/// One contiguous range `[start, end_excl)` of physical decoder layers executed `num_passes` times.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LoopedSpan {
    pub start: usize,
    pub end_excl: usize,
    pub num_passes: usize,
}

/// Header-only looped-trunk summary parsed from a `.gguf` header or HF `config.json` without
/// mapping or loading model weights (`< 5 ms`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopedHeaderInfo {
    pub spans: Vec<LoopedSpan>,
    pub num_layers: usize,
    pub is_inkling2: bool,
    pub is_nanbeige: bool,
    pub is_glm5: bool,
}

/// Read looped-trunk metadata from a `.gguf` header or HF `config.json` without mapping weights.
/// Recognizes Inkling-2 (`loop_config`), Nanbeige, and GLM 5.4 / `glm_loop` HF aliases
/// (`loop_start`/`loop_region_start`/`loop_start_layer`, `loop_end`/`loop_region_end`/`loop_end_layer`,
/// `loop_cycles`/`num_loop_cycles`/`num_loops`, and the 78-layer `glm_loop` default `26..54 x 2`).
pub fn looped_header_from_path(path: &Path) -> Result<LoopedHeaderInfo> {
    if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let g = crate::gguf::Gguf::open_header_only(path, crate::Device::Cpu)?;
        let meta = g.model_config()?;
        let mut spans = Vec::new();
        if let Some(lp) = meta.inkling2.as_ref().and_then(|i| i.loop_cfg.as_ref())
            && lp.num_passes > 1 && lp.core_start < lp.core_end
        {
            spans.push(LoopedSpan { start: lp.core_start, end_excl: lp.core_end, num_passes: lp.num_passes });
        }
        if let Some(nb) = meta.nanbeige && nb.loops > 1 && nb.phys_layers > 0 {
            spans.push(LoopedSpan { start: 0, end_excl: nb.phys_layers, num_passes: nb.loops });
        }
        if let Some(lc) = meta.glm5.as_ref().and_then(|g| g.loop_cfg.as_ref())
            && lc.loop_cycles > 1 && lc.loop_start < lc.loop_end
        {
            spans.push(LoopedSpan { start: lc.loop_start, end_excl: lc.loop_end, num_passes: lc.loop_cycles });
        }
        let num_layers = meta.nanbeige.map_or(meta.config.num_layers, |nb| nb.phys_layers);
        return Ok(LoopedHeaderInfo {
            spans,
            num_layers,
            is_inkling2: meta.inkling2.is_some(),
            is_nanbeige: meta.nanbeige.is_some(),
            is_glm5: meta.glm5.is_some(),
        });
    }
    let cfg_path = path.join("config.json");
    let raw = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let root = crate::json::parse_bytes(&raw)?;
    Ok(looped_header_from_hf_json(&root))
}

/// Parse header-only looped-trunk metadata from a parsed HF `config.json`.
pub fn looped_header_from_hf_json(root: &Json) -> LoopedHeaderInfo {
    let text = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
    let get_u64 = |k: &str| text.get(k).or_else(|| root.get(k)).and_then(Json::as_u64);
    let to_usize = |v: u64| usize::try_from(v).ok();
    let phys_layers = get_u64("num_hidden_layers").and_then(to_usize).unwrap_or(0);
    let model_type = text
        .get("model_type")
        .and_then(Json::as_str)
        .or_else(|| root.get("model_type").and_then(Json::as_str))
        .unwrap_or("");
    let arch_any = |pred: &dyn Fn(&str) -> bool| {
        let check = |obj: &Json| {
            obj.get("architectures")
                .and_then(Json::as_array)
                .is_some_and(|arr| arr.iter().filter_map(Json::as_str).any(pred))
        };
        check(root) || check(text)
    };
    let is_inkling2 = matches!(model_type, "inkling2" | "inkling2_loop" | "inkling2_text" | "inkling2_loop_text")
        || arch_any(&|a| a.starts_with("Inkling2For") || a.starts_with("Inkling2LoopFor"));
    let is_glm_loop = matches!(model_type, "glm_loop" | "glm_loop_text")
        || arch_any(&|a| matches!(a, "GlmLoopForConditionalGeneration" | "GlmLoopForCausalLM"));
    let is_glm5 = is_glm_loop
        || matches!(model_type, "glm5" | "glm_5" | "glm4_moe_dsa" | "glm_moe_dsa")
        || arch_any(&|a| a.starts_with("Glm5") || a.starts_with("GlmLoop"));

    let mut spans = Vec::new();
    let mut is_nanbeige = false;
    if is_inkling2 {
        if let Some(lp) = text.get("loop_config")
            && let (Some(start), Some(end_excl), Some(num_passes)) = (
                lp.get("core_start").and_then(Json::as_u64).and_then(to_usize),
                lp.get("core_end").and_then(Json::as_u64).and_then(to_usize),
                lp.get("num_passes").and_then(Json::as_u64).and_then(to_usize),
            )
            && num_passes > 1
            && start < end_excl
            && (phys_layers == 0 || end_excl <= phys_layers)
        {
            spans.push(LoopedSpan { start, end_excl, num_passes });
        }
    } else {
        let start = get_u64("loop_start")
            .or_else(|| get_u64("loop_region_start"))
            .or_else(|| get_u64("loop_start_layer"));
        let end = get_u64("loop_end")
            .or_else(|| get_u64("loop_region_end"))
            .or_else(|| get_u64("loop_end_layer"));
        let cycles = get_u64("loop_cycles")
            .or_else(|| get_u64("num_loop_cycles"))
            .or_else(|| get_u64("num_loops"));
        let has_glm_loop = is_glm_loop
            || (is_glm5 && (start.is_some() || end.is_some() || cycles.is_some() || get_u64("loop_swa_window").is_some()));
        let ls = start.or_else(|| has_glm_loop.then_some(if phys_layers == 78 { 26 } else { 0 })).and_then(to_usize);
        let le = end.or_else(|| has_glm_loop.then_some(if phys_layers == 78 { 54 } else { 0 })).and_then(to_usize);
        let lc = cycles.unwrap_or(if has_glm_loop { 2 } else { 1 }).max(1);
        if let (Some(start), Some(end_excl), Some(num_passes)) = (ls, le, to_usize(lc))
            && num_passes > 1
            && start < end_excl
            && (phys_layers == 0 || end_excl <= phys_layers)
        {
            spans.push(LoopedSpan { start, end_excl, num_passes });
        } else if !has_glm_loop && start.is_none() && end.is_none()
            && let Some(num_passes) = cycles.and_then(to_usize)
            && num_passes > 1
            && phys_layers > 0
        {
            spans.push(LoopedSpan { start: 0, end_excl: phys_layers, num_passes });
            is_nanbeige = true;
        }
    }
    LoopedHeaderInfo { spans, num_layers: phys_layers, is_inkling2, is_nanbeige, is_glm5 }
}

/// Header-only looped physical-layer spans (`< 5 ms`, zero weight mapping) for `.gguf` or HF dirs.
pub fn looped_layer_spans_from_path(path: &Path) -> Result<Vec<LoopedSpan>> {
    Ok(looped_header_from_path(path)?.spans)
}

/// Pre-load validation for `--loop-passes` (`< 5 ms`, zero weight mapping).
pub fn precheck_loop_passes_path(path: &Path, passes: usize) -> Result<()> {
    let spans = looped_layer_spans_from_path(path)?;
    if spans.len() != 1 {
        return Err(Error::InvalidArgument(
            "--loop-passes requires a single-span looped model (Inkling-2, Nanbeige, or GLM 5.4)".into(),
        ));
    }
    let max_passes = spans[0].num_passes;
    if passes == 0 || passes > max_passes {
        return Err(Error::InvalidArgument(format!("--loop-passes {passes} out of range 1..={max_passes}")));
    }
    Ok(())
}

/// A Nanbeige decode request with a fixed loop count and its own default contiguous KV cache.
pub struct NanbeigeRequest<'a> {
    model: &'a LlamaModel,
    schedule: NanbeigeLoop,
    cache: KvCache,
}

impl LlamaModel {
    /// Start a Nanbeige request at a depth between one and the loaded model's loop count.
    /// The model's weights and default schedule are shared immutably across requests.
    pub fn nanbeige_request(&self, passes: usize) -> Result<NanbeigeRequest<'_>> {
        let schedule = self.nanbeige_schedule(passes)?;
        let mut cache = KvCache::new(schedule.logical_layers(), Default::default());
        cache.allow_shared_trunk = false;
        Ok(NanbeigeRequest { model: self, schedule, cache })
    }

    pub(crate) fn nanbeige_schedule(&self, passes: usize) -> Result<NanbeigeLoop> {
        let schedule = self.nanbeige.ok_or_else(|| {
            Error::InvalidArgument("request-local loop passes require a Nanbeige model".into())
        })?.with_passes(passes)?;
        if schedule.phys_layers == 0 || schedule.phys_layers != self.layers.len() {
            return Err(Error::InvalidArgument("Nanbeige request schedule does not match the loaded blocks".into()));
        }
        Ok(schedule)
    }
}

impl NanbeigeRequest<'_> {
    /// Loop count for every token in this request.
    pub fn loop_passes(&self) -> usize {
        self.schedule.loops
    }

    /// Rolling request cache. An immutable view keeps the cached prefix bound to its depth.
    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    /// Append tokens and return logits as in [`LlamaModel::forward`], using this request's depth.
    pub fn forward(&mut self, tokens: &[u32], last_only: bool) -> Result<Array> {
        self.model.forward_nanbeige_request(tokens, &mut self.cache, last_only, self.schedule)
    }
}

impl LlamaModel {
    /// Return every active looped physical-layer span (`num_passes > 1`) across `Inkling-2`,
    /// `Nanbeige`, and `GLM 5.4` decoders (empty for non-looped or single-pass models).
    pub fn looped_layer_spans(&self) -> Vec<LoopedSpan> {
        let mut spans = Vec::new();
        if let Some(lp) = self.inkling2.as_deref().and_then(|i| i.config.loop_cfg.as_ref())
            && lp.num_passes > 1 && lp.core_start < lp.core_end
        {
            spans.push(LoopedSpan { start: lp.core_start, end_excl: lp.core_end, num_passes: lp.num_passes });
        }
        if let Some(nb) = self.nanbeige && nb.loops > 1 && nb.phys_layers > 0 {
            spans.push(LoopedSpan { start: 0, end_excl: nb.phys_layers, num_passes: nb.loops });
        }
        if let Some(lc) = self.glm5.as_deref().and_then(|g| g.config.loop_cfg.as_ref())
            && lc.loop_cycles > 1 && lc.loop_start < lc.loop_end
        {
            spans.push(LoopedSpan { start: lc.loop_start, end_excl: lc.loop_end, num_passes: lc.loop_cycles });
        }
        spans
    }

    /// Clamp a single-span looped decoder's pass count to `passes` (`1..=P`) for reduced-pass
    /// inference (`--loop-passes`). Fails closed on non-looped, multi-span, or out-of-range values.
    pub fn set_loop_passes(&mut self, passes: usize) -> Result<()> {
        let spans = self.looped_layer_spans();
        if spans.len() != 1 {
            return Err(Error::InvalidArgument("--loop-passes requires a single-span looped model (Inkling-2, Nanbeige, or GLM 5.4)".into()));
        }
        let max_passes = spans[0].num_passes;
        if passes == 0 || passes > max_passes {
            return Err(Error::InvalidArgument(format!("--loop-passes {passes} out of range 1..={max_passes}")));
        }
        if let Some(lp) = self.inkling2.as_deref_mut().and_then(|i| i.config.loop_cfg.as_mut()) {
            lp.num_passes = passes;
            return Ok(());
        }
        if let Some(nb) = self.nanbeige.as_mut() {
            nb.loops = passes;
            self.config.num_layers = nb.logical_layers();
            return Ok(());
        }
        if let Some(g5) = self.glm5.as_deref_mut() && let Some(lc) = g5.config.loop_cfg.as_mut() {
            lc.loop_cycles = passes;
            g5.loop_gates.truncate(passes);
            return Ok(());
        }
        Err(Error::Internal("looped_layer_spans reported a span without backing config".into()))
    }

    /// Active loop-pass count for single-span looped decoders (`Inkling-2`, `Nanbeige`, `GLM 5.4`),
    /// or `0` for non-looped models. Preserves `1` when clamped via [`Self::set_loop_passes`].
    pub fn configured_loop_passes(&self) -> usize {
        self.nanbeige
            .map(|s| s.loops)
            .or_else(|| self.inkling2.as_deref().and_then(|i| i.config.loop_cfg.as_ref()).map(|l| l.num_passes))
            .or_else(|| self.glm5.as_deref().and_then(|g| g.config.loop_cfg.as_ref()).map(|l| l.loop_cycles))
            .unwrap_or(0)
    }

    /// Batched cacheless training forward with an optional early-pass auxiliary exit (`1..=P - 1`).
    /// When `aux_pass` is `None`, delegates directly to [`LlamaModel::hidden_states_batch_padded`].
    pub(crate) fn hidden_states_batch_with_aux_exit(
        &self, tokens: &[u32], batch: usize, pad_mask: Option<&Array>, aux_pass: Option<usize>,
    ) -> Result<(Array, Option<Array>)> {
        let Some(k) = aux_pass else {
            return Ok((self.hidden_states_batch_padded(tokens, batch, pad_mask)?, None));
        };
        if batch == 0 || !tokens.len().is_multiple_of(batch) || tokens.is_empty() {
            return Err(Error::InvalidArgument(format!("{} tokens do not form {batch} non-empty rows", tokens.len())));
        }
        self.check_active_adapter()?;
        let t = tokens.len() / batch;
        let d = self.config.hidden_size;
        let (main_flat, aux_flat) = if let Some(ink) = self.inkling2.as_deref() {
            crate::inkling2::forward_hidden_with_aux(self, ink, tokens, batch, k)?
        } else if self.nanbeige.is_some() {
            crate::checkpoint::hidden_nanbeige_with_aux(self, tokens, batch, k)?
        } else {
            return Err(Error::InvalidArgument("auxiliary loop exit requires a trainable looped model".into()));
        };
        Ok((main_flat.try_reshape(&[batch, t, d])?, Some(aux_flat.try_reshape(&[batch, t, d])?)))
    }
}
