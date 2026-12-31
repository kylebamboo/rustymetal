//! Vision projectors (`--mmproj`): load a GGUF multimodal projector, preprocess an image and
//! encode it into rows of the language model's embedding space (docs/VISION.md).
//!
//! Supported projector types: `qwen3vl_merger` (Qwen3-VL / Qwen4 ViT + 2x2 patch merger),
//! `gemma4v` (Gemma 4 ViT + 3x3 average-pool embedder), `muse-glimmer-1.5` (Muse Glimmer 1.5
//! windowed ViT + 2x2 pixel shuffle + GELU adapter), `pixtral` and `llama4` (tiled ViT).
//! The encoders are built from the T2
//! array primitives, so under [`ExecMode::Exact`] the GPU and CPU streams agree bit for bit;
//! under [`ExecMode::Fast`] the matmuls and attention take the T1 paths.

mod gemma;
mod glimmer;
pub(crate) mod lazy;
mod llama4;
mod pixtral;
pub mod media;
mod media_frames;
pub(crate) mod mm_splice;
pub mod preprocess;
mod qwen;
pub(crate) mod weights;

use crate::gguf::{Gguf, Header, read_split_tensor_header, validate_split_headers};
use crate::nn::Linear;
use weights::{HeaderWeights, LinearShape, MappedWeights, ProjectorWeights, TensorShape};
use crate::image::RgbImage;
use crate::{Array, Device, Error, ExecMode, Result};
use preprocess::{Filter, SizeRule};
use std::path::Path;

/// The projector architecture of an mmproj file (`clip.projector_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectorKind {
    /// `qwen3vl_merger`
    Qwen3Vl,
    /// `gemma4v`
    Gemma4V,
    /// `muse-glimmer-1.5`
    MuseGlimmer15,
    /// `pixtral` (Mistral Small 4)
    Pixtral,
    /// `llama4` (Scout / Maverick)
    Llama4,
}

/// The text standing for an image in a Muse Glimmer 1.5 prompt: `<__media_` + 128 random bits + `__>`,
/// drawn once per process (the reference server does the same), so no text a user, system prompt or tool
/// result carries can equal it. The chat template neutralises `<|` in message text, so the special tokens
/// cannot be written there: the marker is expanded to the image tokens after the template ran
/// ([`expand_media_marker`]).
pub fn media_marker() -> &'static str {
    use std::hash::{BuildHasher, Hasher};
    static MARKER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    MARKER.get_or_init(|| {
        let word = || std::collections::hash_map::RandomState::new().build_hasher().finish();
        format!("<__media_{:016x}{:016x}__>", word(), word())
    })
}

/// Llama 4's image markers, identified by its distinct separator vocabulary.
pub(crate) fn llama4_marker_ids(tok: &crate::tokenizer::Tokenizer) -> Option<[u32; 3]> {
    if llama4::SEPARATORS.iter().any(|t| tok.token_to_id(t).is_none()) {
        return None;
    }
    let (b, p, e) = ProjectorKind::Llama4.marker_parts();
    Some([tok.token_to_id(b)?, tok.token_to_id(p)?, tok.token_to_id(e)?])
}

/// Disarm literal vision controls before introducing trusted marker IDs.
pub(crate) fn protect_llama4_markers(text: &str) -> std::borrow::Cow<'_, str> {
    let (b, p, e) = ProjectorKind::Llama4.marker_parts();
    let mut text = std::borrow::Cow::Borrowed(text);
    for tag in [b, p, e].into_iter().chain(llama4::SEPARATORS) {
        if text.contains(tag) {
            text = std::borrow::Cow::Owned(text.replace(tag, &tag.replacen('<', "<\u{200b}", 1)));
        }
    }
    text
}

/// Expand the trusted process marker after rendering a Muse Glimmer or Llama 4 prompt.
pub fn expand_media_marker<'a>(tok: &crate::tokenizer::Tokenizer, rendered: &'a str) -> std::borrow::Cow<'a, str> {
    let (b, p, e) = ProjectorKind::MuseGlimmer15.marker_parts();
    let text = if llama4_marker_ids(tok).is_some() {
        protect_llama4_markers(rendered)
    } else if [b, p, e].iter().all(|t| tok.token_to_id(t).is_some()) {
        std::borrow::Cow::Borrowed(rendered)
    } else {
        return std::borrow::Cow::Borrowed(rendered);
    };
    let marker = media_marker();
    if text.contains(marker) {
        return std::borrow::Cow::Owned(text.replace(marker, &format!("{b}{p}{e}")));
    }
    text
}

/// `clip.projector_type` values and their encoders (projector names, not text `model_type`s).
const PROJECTORS: [(&str, ProjectorKind); 5] = [
    ("qwen3vl_merger", ProjectorKind::Qwen3Vl),
    ("gemma4v", ProjectorKind::Gemma4V),
    ("muse-glimmer-1.5", ProjectorKind::MuseGlimmer15),
    ("pixtral", ProjectorKind::Pixtral),
    ("llama4", ProjectorKind::Llama4),
];

impl ProjectorKind {
    /// The text an image becomes in a prompt before the chat template renders it.
    pub fn prompt_marker(self) -> String {
        match self {
            ProjectorKind::MuseGlimmer15 | ProjectorKind::Llama4 => media_marker().to_string(),
            _ => {
                let (b, p, e) = self.marker_parts();
                format!("{b}{p}{e}")
            }
        }
    }

    /// The text an image part of a message becomes before the chat template renders it: the
    /// image start token, the image placeholder (expanded into the image's media token ids
    /// after tokenisation) and the image end token.
    pub fn marker_parts(self) -> (&'static str, &'static str, &'static str) {
        match self {
            ProjectorKind::Qwen3Vl => ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"),
            ProjectorKind::Gemma4V => ("<|image>", "<|image|>", "<image|>"),
            ProjectorKind::MuseGlimmer15 | ProjectorKind::Llama4 => ("<|image_start|>", "<|patch|>", "<|image_end|>"),
            ProjectorKind::Pixtral => ("", "[IMG]", "[IMG_END]"),
        }
    }
}

/// Projector rows kept for reuse across requests (bytes). The router and the post-load memory check
/// charge this per vision model. It bounds the rows kept for reuse (idle entries are evicted past
/// it); rows held by in-flight requests stay until they end, so a burst of concurrent images can
/// exceed it briefly. One image of the most tokens (8192 at width 2560, f32) is 84 MiB, so 256 MiB
/// keeps a few large images (typical ones are about 10 MiB); a much wider projector keeps fewer.
pub const DEFAULT_MEDIA_BUDGET: usize = 256 << 20;

pub(crate) fn is_standard_causal(model: &crate::nn::LlamaModel) -> bool {
    model.arch_id().base_caps().depth.supports_hidden_from_embeds
}

fn finalize_attach_store(
    mut spec: lazy::LazyVisionSpec,
    host: Option<&crate::nn::LlamaModel>,
    hidden_size: usize,
    tok: &crate::tokenizer::Tokenizer,
) -> Result<std::sync::Arc<media::MediaStore>> {
    let c = &spec.config;
    if c.projection_dim != hidden_size {
        return Err(Error::InvalidArgument(format!(
            "--mmproj: projector output width {} != model hidden size {}",
            c.projection_dim, hidden_size
        )));
    }
    let (beg, pad_id, end) = marker_ids(c.kind, tok)?;
    if c.kind == ProjectorKind::Llama4
        && let Some(host) = host
    {
        spec.llama4_separators = Some(llama4::capture_separators(host, tok)?);
    }
    let store = media::MediaStore::with_lazy_vision(pad_id, DEFAULT_MEDIA_BUDGET, spec).with_marker_ids(beg, end);
    Ok(std::sync::Arc::new(store))
}

fn read_vision_config(
    path: &Path,
    limits: (Option<usize>, Option<usize>),
    nemochonk: bool,
) -> Result<(VisionConfig, u64)> {
    let header = read_split_tensor_header(path)?;
    let mut config = VisionModel::read_config(&header)?;
    let weights = HeaderWeights::new(&header);
    if nemochonk && config.kind == ProjectorKind::Pixtral {
        pixtral::validate_nemochonk_mmproj(&weights, &config)?;
    }
    Encoder::load(&weights, &config, Device::Cpu)?;
    let max_tiles = config.size.max_pixels / config.size.min_pixels;
    set_config_token_limits(&mut config, max_tiles, limits.0, limits.1)?;
    Ok((config, weights.bytes()))
}

fn set_config_token_limits(c: &mut VisionConfig, max_tiles: usize, min_tokens: Option<usize>, max_tokens: Option<usize>) -> Result<()> {
    crate::mmproj::validate_image_token_limits(min_tokens, max_tokens)?;
    if c.kind == ProjectorKind::Llama4 {
        return llama4::set_token_limits(c, max_tiles, min_tokens, max_tokens);
    }
    if c.kind == ProjectorKind::MuseGlimmer15 && min_tokens.is_some_and(|n| n > 1) {
        return Err(Error::Unsupported(
            "--image-min-tokens is not supported by the muse-glimmer-1.5 projector (its sizing rule has no minimum; use --image-max-tokens)".into(),
        ));
    }
    let area = c
        .patch_size
        .checked_mul(c.patch_size)
        .and_then(|v| v.checked_mul(c.n_merge))
        .and_then(|v| v.checked_mul(c.n_merge))
        .ok_or_else(|| Error::Format("mmproj: patch area overflow".into()))?;
    let new_max = match max_tokens {
        Some(n) => n.checked_mul(area).ok_or_else(|| Error::InvalidArgument("--image-max-tokens pixel overflow".into()))?,
        None => c.size.max_pixels,
    };
    let new_min = match min_tokens {
        Some(n) => n.checked_mul(area).ok_or_else(|| Error::InvalidArgument("--image-min-tokens pixel overflow".into()))?,
        None => c.size.min_pixels,
    };
    if new_min > new_max {
        let eff_min = min_tokens.unwrap_or_else(|| c.size.min_pixels.div_ceil(area));
        let eff_max = max_tokens.unwrap_or(c.size.max_pixels / area);
        return Err(Error::InvalidArgument(format!(
            "--image-min-tokens ({eff_min}) exceeds --image-max-tokens ({eff_max})"
        )));
    }
    c.size.min_pixels = new_min;
    c.size.max_pixels = new_max;
    Ok(())
}

type MarkerIds = (Option<u32>, u32, Option<u32>);

fn marker_ids(kind: ProjectorKind, tok: &crate::tokenizer::Tokenizer) -> Result<MarkerIds> {
    let (beg, pad, end) = kind.marker_parts();
    let mut ids = [None, None, None];
    for (slot, t) in ids.iter_mut().zip([beg, pad, end]) {
        if t.is_empty() {
            continue;
        }
        let id = tok
            .token_to_id(t)
            .ok_or_else(|| Error::Format(format!("--mmproj: the tokenizer has no {t} token")))?;
        *slot = Some(id);
    }
    let pad_id = ids[1].ok_or_else(|| Error::Format("--mmproj: projector has no placeholder token".into()))?;
    if let (Some(b), Some(e)) = (ids[0], ids[2])
        && b == e
    {
        return Err(Error::InvalidArgument(format!(
            "embed: delimiter token IDs vis_start and vis_end collide ({b})"
        )));
    }
    Ok((ids[0], pad_id, ids[2]))
}

/// Plan media input using a vision projector header and tokenizer, without mapping projector weights.
pub fn header_only_store(
    path: &Path, limits: (Option<usize>, Option<usize>), tok: &crate::tokenizer::Tokenizer,
) -> Result<media::MediaStore> {
    let header = validate_split_headers(path)?;
    let mut c = VisionModel::read_config(&header)?;
    let max_tiles = c.size.max_pixels / c.size.min_pixels;
    set_config_token_limits(&mut c, max_tiles, limits.0, limits.1)?;
    let (beg, pad, end) = marker_ids(c.kind, tok)?;
    Ok(media::MediaStore::with_config(pad, 0, c).with_marker_ids(beg, end))
}

/// Load a vision projector for a bidirectional encoder (`EuroBert`, etc.; 1D sequential host RoPE)
/// and verify its output width and tokenizer markers.
pub fn load_store_for_encoder(
    path: &Path,
    device: Device,
    exec: ExecMode,
    limits: (Option<usize>, Option<usize>),
    hidden_size: usize,
    tok: &crate::tokenizer::Tokenizer,
) -> Result<std::sync::Arc<media::MediaStore>> {
    let (config, weight_bytes) = read_vision_config(path, limits, false)?;
    if config.kind != ProjectorKind::Qwen3Vl {
        return Err(Error::Unsupported(format!(
            "--mmproj: a {:?} projector is not supported on a bidirectional encoder model",
            config.kind
        )));
    }
    finalize_attach_store(lazy::LazyVisionSpec::new(path, device, exec, limits, config, weight_bytes), None, hidden_size, tok)
}

/// Load the mmproj at `path` and give `model` image input (`model.media`): checks that the
/// projector fits the language model (kind and width) and that the tokenizer has its tokens.
/// 3D M-RoPE (`vision::mm_splice::check_sections`) is gated strictly on `model.qwen4.is_some()`;
/// standard `Qwen3`/`Llama` hosts use 1D sequential RoPE (`Gemma 4` uses `Gemma4V`).
pub fn attach(
    model: &mut crate::nn::LlamaModel,
    tok: &crate::tokenizer::Tokenizer,
    path: &Path,
    exec: ExecMode,
    limits: (Option<usize>, Option<usize>),
) -> Result<std::sync::Arc<media::MediaStore>> {
    if model.media.as_ref().is_some_and(|s| s.has_audio()) {
        return Err(Error::InvalidArgument(
            "--mmproj: attach vision projector before audio projector (existing audio MediaStore would be overwritten)".into(),
        ));
    }
    let (c, weight_bytes) = read_vision_config(path, limits, model.nemochonk.is_some())?;
    let fits = match c.kind {
        ProjectorKind::Qwen3Vl => model.qwen4.is_some() || is_standard_causal(model),
        ProjectorKind::Gemma4V => model.gemma4.is_some(),
        ProjectorKind::Llama4 => model.llama4.is_some(),
        ProjectorKind::MuseGlimmer15 => model.muse.is_some(),
        ProjectorKind::Pixtral => model.deepseek2.as_ref().is_some_and(|d| d.config.mistral4) || model.nemochonk.is_some(),
    };
    if !fits {
        return Err(Error::Unsupported(format!("--mmproj: a {:?} projector does not belong to this model architecture", c.kind)));
    }
    if c.kind == ProjectorKind::Qwen3Vl && model.qwen4.is_some() {
        mm_splice::check_sections(model).map_err(|e| Error::Unsupported(format!("--mmproj: {e}")))?;
    }
    let spec = lazy::LazyVisionSpec::new(path, model.device, exec, limits, c, weight_bytes);
    let store = finalize_attach_store(spec, Some(model), model.config.hidden_size, tok)?;
    model.media = Some(store.clone());
    Ok(store)
}

/// Vision hyper-parameters read from the `clip.vision.*` keys plus the projector defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub kind: ProjectorKind,
    pub patch_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub eps: f32,
    pub projection_dim: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// patches merged per output token along each axis (2 for Qwen, 3 for Gemma 4)
    pub n_merge: usize,
    /// Vision RoPE base (`clip.vision.rope_theta`, default 10000; Pixtral).
    pub rope_theta: f64,
    /// Llama 4 uses tile side as alignment and canvas area as its pixel budget.
    pub size: SizeRule,
    pub filter: Filter,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Media tokens of a resized `tw x th` image: one per merged patch, plus (Pixtral) an
    /// `[IMG_BREAK]` after every row but the last. `--image-min-tokens` / `--image-max-tokens` count
    /// the merged patches only, so a Pixtral image can have up to `rows - 1` more tokens than the cap.
    pub fn tokens_for(&self, tw: usize, th: usize) -> usize {
        if self.kind == ProjectorKind::Llama4 {
            return llama4::tokens_for(self, tw, th);
        }
        let a = self.patch_size * self.n_merge;
        let (nx, ny) = (tw / a, th / a);
        if self.kind == ProjectorKind::Pixtral { (nx * ny + ny).saturating_sub(1) } else { nx * ny }
    }

    /// The resized pixel size `(width, height)` of a `w x h` image: the projector's sizing rule.
    pub fn target(&self, w: usize, h: usize) -> Result<(usize, usize)> {
        match self.kind {
            ProjectorKind::Llama4 => llama4::target(self, w, h),
            ProjectorKind::MuseGlimmer15 => {
                if w == 0 || h == 0 {
                    return Err(Error::InvalidArgument(format!("cannot size a {w}x{h} image")));
                }
                let a = self.size.align;
                let max_tokens = (self.size.max_pixels / (a * a)).max(1);
                let (tw, th) = glimmer::target_pixels(w, h, a, max_tokens)
                    .ok_or_else(|| Error::InvalidArgument(format!("a {w}x{h} image cannot fit the {max_tokens}-token cap at its aspect ratio (--image-max-tokens)")))?;
                if tw > 65536 || th > 65536 {
                    return Err(Error::InvalidArgument(format!("resize target {tw}x{th} is out of range")));
                }
                Ok((tw, th))
            }
            _ => preprocess::target_size(w, h, &self.size),
        }
    }
}

/// An encoded image: `embeds` is F32 `[nx * ny, projection_dim]`, row-major over the token grid.
/// A Pixtral image has no grid in its tokens (break rows sit between the rows of merged patches), so
/// it is `nx = tokens, ny = 1` ([`VisionConfig::tokens_for`]).
pub struct ImageEmbedding {
    pub embeds: Array,
    pub nx: usize,
    pub ny: usize,
}

impl ImageEmbedding {
    pub fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
}

/// A loaded projector.
pub struct VisionModel {
    pub config: VisionConfig,
    device: Device,
    exec: ExecMode,
    enc: Encoder,
    resident_bytes: u64,
}

enum Encoder<T = Array, L = Linear> {
    Qwen(qwen::QwenVit<T, L>),
    Gemma(gemma::GemmaVit<T, L>),
    Glimmer(glimmer::GlimmerVit<T, L>),
    Pixtral(pixtral::PixtralVit<T, L>),
    Llama4(Box<llama4::Llama4Vit<T, L>>),
}

impl<T: TensorShape + Clone, L: LinearShape> Encoder<T, L> {
    fn load(weights: &impl ProjectorWeights<Tensor = T, Linear = L>, config: &VisionConfig, device: Device) -> Result<Self> {
        Ok(match config.kind {
            ProjectorKind::Qwen3Vl => Self::Qwen(qwen::QwenVit::load(weights, config)?),
            ProjectorKind::Gemma4V => Self::Gemma(gemma::GemmaVit::load(weights, config, device)?),
            ProjectorKind::MuseGlimmer15 => Self::Glimmer(glimmer::GlimmerVit::load(weights, config)?),
            ProjectorKind::Pixtral => Self::Pixtral(pixtral::PixtralVit::load(weights, config)?),
            ProjectorKind::Llama4 => Self::Llama4(Box::new(llama4::Llama4Vit::load(weights, config, device)?)),
        })
    }
}

fn md(g: &Header, key: &str) -> Option<f64> {
    g.get(key).and_then(|v| v.as_f64())
}

fn md_usize(g: &Header, key: &str) -> Result<usize> {
    g.get(key)
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::Format(format!("mmproj: missing or non-integer {key}")))
}

fn md_opt_usize(g: &Header, key: &str) -> Result<Option<usize>> {
    match g.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .map(Some)
            .ok_or_else(|| Error::Format(format!("mmproj: non-integer {key}"))),
    }
}

fn md_vec3(g: &Header, key: &str) -> Result<[f32; 3]> {
    let a = g.get(key).and_then(|v| v.as_array()).and_then(|a| a.as_f32s()).ok_or_else(|| Error::Format(format!("mmproj: missing {key}")))?;
    match a {
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(Error::Format(format!("mmproj: {key} must have 3 values"))),
    }
}

impl VisionModel {
    /// Load an mmproj GGUF onto `device` (Exact execution until [`VisionModel::set_exec_mode`]).
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<VisionModel> {
        let g = Gguf::open(path.as_ref(), device)?;
        let config = Self::read_config(g.header())?;
        let weights = MappedWeights::new(&g);
        let enc = Encoder::load(&weights, &config, device)?;
        Ok(VisionModel { config, device, exec: ExecMode::Exact, enc, resident_bytes: weights.bytes() })
    }

    fn set_llama4_separators(&mut self, rows: Option<Array>) {
        if let Encoder::Llama4(vit) = &mut self.enc {
            vit.set_separators(rows);
        }
    }

    fn read_config(g: &Header) -> Result<VisionConfig> {
        if g.get("prism.hadamard.version").is_some() {
            return Err(Error::Unsupported(
                "GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented".into(),
            ));
        }
        let arch = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "clip" {
            return Err(Error::Format(format!("mmproj: general.architecture is {arch:?}, expected \"clip\"")));
        }
        if !g.get("clip.has_vision_encoder").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(Error::Unsupported("mmproj has no vision encoder (audio-only projectors are not supported)".into()));
        }
        let ptype = g
            .get("clip.vision.projector_type")
            .or_else(|| g.get("clip.projector_type"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Format("mmproj: missing clip.projector_type".into()))?;
        let kind = PROJECTORS
            .iter()
            .find(|(name, _)| *name == ptype)
            .map(|&(_, k)| k)
            .ok_or_else(|| Error::Unsupported(format!("mmproj projector type {ptype:?} is not supported (supported: qwen3vl_merger, gemma4v, muse-glimmer-1.5, pixtral, llama4)")))?;
        let patch_size = md_usize(g, "clip.vision.patch_size")?;
        let n_embd = md_usize(g, "clip.vision.embedding_length")?;
        let n_head = md_usize(g, "clip.vision.attention.head_count")?;
        let n_ff = md_usize(g, "clip.vision.feed_forward_length")?;
        let n_layer = md_usize(g, "clip.vision.block_count")?;
        let projection_dim = md_usize(g, "clip.vision.projection_dim")?;
        let eps = md(g, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        if patch_size == 0
            || patch_size > 128
            || n_embd == 0
            || n_embd > 16384
            || n_head == 0
            || !n_embd.is_multiple_of(n_head)
            || n_ff == 0
            || n_ff > 65536
            || n_layer == 0
            || n_layer > 256
            || projection_dim == 0
            || projection_dim > 16384
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(Error::Format("mmproj: inconsistent vision hyper-parameters".into()));
        }
        let (mean, std) = (md_vec3(g, "clip.vision.image_mean")?, md_vec3(g, "clip.vision.image_std")?);
        let rope_theta = md(g, "clip.vision.rope_theta").filter(|t| t.is_finite() && *t > 0.0).unwrap_or(10_000.0);
        let (n_merge, min_tok, max_tok, round_half_even): (usize, usize, usize, bool) = match kind {
            ProjectorKind::Qwen3Vl => {
                let m = md_opt_usize(g, "clip.vision.spatial_merge_size")?.unwrap_or(2);
                if m != 2 {
                    return Err(Error::Format(format!("mmproj: spatial_merge_size {m} must be 2")));
                }
                // 8..4096 tokens, capped by default at 46 x 46 merged tokens
                (m, 8, 46 * 46, true)
            }
            ProjectorKind::Gemma4V => {
                let m = md_opt_usize(g, "clip.vision.projector.scale_factor")?.unwrap_or(3);
                if m == 0 || m > 16 {
                    return Err(Error::Format(format!("mmproj: projector.scale_factor {m} out of range 1..=16")));
                }
                (m, 70, 280, false)
            }
            ProjectorKind::MuseGlimmer15 => {
                let m = md_opt_usize(g, "clip.vision.spatial_merge_size")?.unwrap_or(2);
                if m != 2 {
                    return Err(Error::Format(format!("mmproj: spatial_merge_size {m} must be 2")));
                }
                // 1..4096 tokens, capped by default at 32 x 32 merged tokens
                (m, 1, 32 * 32, false)
            }
            ProjectorKind::Llama4 => {
                let (n_merge, size) = llama4::sizing(g, patch_size, n_embd / n_head, mean, std)?;
                let filter = Filter::Bilinear;
                return Ok(VisionConfig { kind, patch_size, n_embd, n_head, n_ff, n_layer, eps, projection_dim, mean, std, n_merge, rope_theta, size, filter });
            }
            // the reference reads the merge size (default 1) and limits an image to 8..1024 merged patches
            ProjectorKind::Pixtral => {
                let m = md_opt_usize(g, "clip.vision.spatial_merge_size")?.unwrap_or(1).max(1);
                if m > 16 {
                    return Err(Error::Format(format!("mmproj: spatial_merge_size {m} out of range 1..=16")));
                }
                (m, 8, 1024, false)
            }
        };
        let align = patch_size
            .checked_mul(n_merge)
            .ok_or_else(|| Error::Format("mmproj: patch align overflow".into()))?;
        let area = align
            .checked_mul(align)
            .ok_or_else(|| Error::Format("mmproj: patch area overflow".into()))?;
        let max_cap_pixels = crate::mmproj::MAX_MEDIA_TOKENS
            .checked_mul(area)
            .ok_or_else(|| Error::Format("mmproj: max pixel cap overflow".into()))?;
        let default_min_pixels = min_tok
            .checked_mul(area)
            .ok_or_else(|| Error::Format("mmproj: min_pixels overflow".into()))?;
        let default_max_pixels = max_tok
            .checked_mul(area)
            .ok_or_else(|| Error::Format("mmproj: max_pixels overflow".into()))?;
        let min_pixels = match md_opt_usize(g, "clip.vision.image_min_pixels")? {
            Some(p) => {
                if p == 0 || p > max_cap_pixels {
                    return Err(Error::Format(format!(
                        "mmproj: clip.vision.image_min_pixels ({p}) outside 1..={max_cap_pixels}"
                    )));
                }
                p
            }
            None => default_min_pixels,
        };
        let max_pixels = match md_opt_usize(g, "clip.vision.image_max_pixels")? {
            Some(p) => {
                if p == 0 || p > max_cap_pixels {
                    return Err(Error::Format(format!(
                        "mmproj: clip.vision.image_max_pixels ({p}) outside 1..={max_cap_pixels}"
                    )));
                }
                p
            }
            None => default_max_pixels,
        };
        if min_pixels > max_pixels {
            return Err(Error::Format(format!(
                "mmproj: clip.vision.image_min_pixels ({min_pixels}) exceeds clip.vision.image_max_pixels ({max_pixels})"
            )));
        }
        let size = SizeRule { align, min_pixels, max_pixels, round_half_even };
        let filter = match kind {
            ProjectorKind::MuseGlimmer15 => Filter::Lanczos,
            ProjectorKind::Pixtral => Filter::Bilinear,
            _ => Filter::Bicubic,
        };
        Ok(VisionConfig { kind, patch_size, n_embd, n_head, n_ff, n_layer, eps, projection_dim, mean, std, n_merge, rope_theta, size, filter })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn exec_mode(&self) -> ExecMode {
        self.exec
    }

    /// Select Exact (T2, the default) or Fast (T1 matmuls and attention).
    pub fn set_exec_mode(&mut self, mode: ExecMode) {
        self.exec = mode;
    }

    /// Override the token budget per image (`--image-min-tokens` / `--image-max-tokens`).
    /// Refused for `muse-glimmer-1.5`, whose sizing rule has no minimum.
    pub fn set_token_limits(&mut self, min_tokens: Option<usize>, max_tokens: Option<usize>) -> Result<()> {
        let max_tiles = if let Encoder::Llama4(vit) = &self.enc { vit.max_tiles } else { 0 };
        set_config_token_limits(&mut self.config, max_tiles, min_tokens, max_tokens)
    }

    /// The resized pixel size and token grid `(nx, ny)` of a `w x h` image.
    pub fn grid(&self, w: usize, h: usize) -> Result<((usize, usize), (usize, usize))> {
        let (tw, th) = self.config.target(w, h)?;
        if self.config.kind == ProjectorKind::Llama4 {
            return Ok(((tw, th), (self.config.tokens_for(tw, th), 1)));
        }
        let a = self.config.patch_size * self.config.n_merge;
        Ok(((tw, th), (tw / a, th / a)))
    }

    /// Preprocess and encode one image.
    pub fn encode(&self, img: &RgbImage) -> Result<ImageEmbedding> {
        let (tw, th) = self.config.target(img.width as usize, img.height as usize)?;
        let (image, thumbnail) = preprocess::prepare_at(&self.config, std::borrow::Cow::Borrowed(img), tw, th)?;
        self.encode_prepared(&image, thumbnail.as_ref())
    }

    /// Encode an already prepared image. Llama 4 requires an attached host for separators,
    /// and its multi-tile canvas and thumbnail must be prepared together via [Self::encode].
    pub fn encode_sized(&self, img: &RgbImage) -> Result<ImageEmbedding> {
        self.encode_prepared(img, None)
    }

    /// Standalone Llama 4 projection of fixed-size RGB tiles in caller-supplied order, without
    /// host separator rows. Each returned array is evaluated F32 `[tokens_per_tile, width]`.
    pub fn encode_tiles(&self, tiles: &[RgbImage]) -> Result<Vec<Array>> {
        let Encoder::Llama4(vit) = &self.enc else {
            return Err(Error::Unsupported("mmproj: encode_tiles requires a llama4 projector".into()));
        };
        vit.encode_tiles(&self.config, tiles, self.device, self.exec)
    }

    fn encode_prepared(&self, img: &RgbImage, thumbnail: Option<&RgbImage>) -> Result<ImageEmbedding> {
        let c = &self.config;
        if let Encoder::Llama4(vit) = &self.enc {
            return vit.encode(c, img, thumbnail, self.device, self.exec);
        }
        let (tw, th) = (img.width as usize, img.height as usize);
        let a = c.patch_size * c.n_merge;
        if tw == 0 || th == 0 || tw % a != 0 || th % a != 0 {
            return Err(Error::InvalidArgument(format!("a pre-sized image must be a multiple of {a} pixels per edge, got {tw}x{th}")));
        }
        let planar = preprocess::normalize_planar(img, c.mean, c.std);
        let embeds = match &self.enc {
            Encoder::Qwen(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Gemma(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Glimmer(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Pixtral(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Llama4(_) => return Err(Error::Internal("llama4 encoding already handled".into())),
        };
        Ok(if c.kind == ProjectorKind::Pixtral { ImageEmbedding { embeds, nx: c.tokens_for(tw, th), ny: 1 } } else { ImageEmbedding { embeds, nx: tw / a, ny: th / a } })
    }
}
