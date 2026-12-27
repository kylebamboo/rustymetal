//! Image tokens in the token stream (docs/VISION.md §5).
//!
//! An encoded image of `n` tokens enters a prompt as `n` *media token ids*: a start id
//! `MEDIA_BIT | START_BIT | handle` followed by `MEDIA_BIT | k` for `k in 1..n`. They never collide
//! with vocabulary ids (bit 31), and the start id names the image, so every token-keyed structure
//! (KV prefix cache, speculative history) tells different images apart, while the same image
//! content (SHA-256 of the file bytes) gets the same handle, and so the same ids, for the whole
//! server run: its KV can be reused. Handles are assigned per run (30 bits, never reused within a
//! run), so they are not stable across runs: KV state holding media ids is never persisted
//! (`serve::slot_store::encode_state`). An image is always processed whole by one forward call.
//! The forward replaces a media id's embedding row with row `k` of the image's projector output
//! and hashes it as the model's image placeholder token (`MediaStore::placeholder`) wherever a
//! token id is needed (N-gram PLE).

use super::{ImageEmbedding, VisionConfig, VisionModel};
use crate::image::RgbImage;
use crate::{Array, Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub const MEDIA_BIT: u32 = 1 << 31;
const START_BIT: u32 = 1 << 30;
/// Bit carving audio media token IDs and handles (`536M` distinct handles per modality, 0 collision).
pub const AUDIO_BIT: u32 = 1 << 29;
const HANDLE_MASK: u32 = AUDIO_BIT - 1;
/// The error text when images arrive and no projector is loaded (the reference server's wording).
pub const NO_PROJECTOR: &str = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj";
/// The error text when audio arrives and no audio projector is loaded.
pub const NO_AUDIO_PROJECTOR: &str = "audio input is not supported - hint: if this is unexpected, you may need to provide an audio --mmproj";
/// Most tokens one image may occupy.
pub const MAX_MEDIA_TOKENS: usize = 1 << 13;
/// Most tokens one audio clip may occupy (`<= 30 s` at 16 kHz).
pub const MAX_AUDIO_TOKENS: usize = 1500;
const MAX_HANDLES: u32 = AUDIO_BIT;
/// Most image/audio contents (SHA-256 keys) whose handle the store remembers. Beyond it the least
/// recently used keys without a held entry are forgotten (about 100 bytes each, so a few hundred
/// KiB at most); a media item seen again after that gets a fresh handle, so only its KV reuse is lost.
pub const MAX_REMEMBERED_IMAGES: usize = 4096;

/// Whether `id` is a media token id (vision or audio).
pub fn is_media(id: u32) -> bool {
    id & MEDIA_BIT != 0
}

/// Whether `id` is an audio media token id (`MEDIA_BIT | AUDIO_BIT`).
pub fn is_audio(id: u32) -> bool {
    id & (MEDIA_BIT | AUDIO_BIT) == MEDIA_BIT | AUDIO_BIT
}

/// Whether a reserved handle belongs to audio (`AUDIO_BIT` set).
pub fn is_audio_handle(handle: u32) -> bool {
    handle & AUDIO_BIT != 0
}

/// The handle of a media item's start id (preserves [`AUDIO_BIT`] for audio), `None` for any other id.
pub fn start_handle(id: u32) -> Option<u32> {
    (id & (MEDIA_BIT | START_BIT) == MEDIA_BIT | START_BIT).then_some(id & (START_BIT - 1))
}

/// The index `k >= 1` of a media item's continuation id, `None` for any other id.
pub fn cont_index(id: u32) -> Option<usize> {
    (id & (MEDIA_BIT | START_BIT) == MEDIA_BIT).then_some((id & HANDLE_MASK) as usize)
}

/// The start id of media `handle`.
pub fn start_id(handle: u32) -> u32 {
    MEDIA_BIT | START_BIT | handle
}

/// `(start, end, handle)` of each image/audio run in `toks`: a start id followed by the continuation ids
/// `1, 2, ..` of the same modality (an item need not be complete here; callers check `end - start` against its size).
/// A continuation id without its start id in `toks` is an error: a media item was split.
pub fn image_runs(toks: &[u32]) -> Result<Vec<(usize, usize, u32)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if let Some(h) = start_handle(toks[i]) {
            let aud = is_audio_handle(h);
            let mut end = i + 1;
            while end < toks.len() && cont_index(toks[end]) == Some(end - i) && is_audio(toks[end]) == aud {
                end += 1;
            }
            out.push((i, end, h));
            i = end;
        } else if cont_index(toks[i]).is_some() {
            return Err(Error::InvalidArgument("image tokens without their image start (an image split across forward calls?)".into()));
        } else {
            i += 1;
        }
    }
    Ok(out)
}

/// Whether row `i` of `tokens` continues an image (a prefix ending before it would split one).
pub fn inside_image(tokens: &[u32], i: usize) -> bool {
    tokens.get(i).is_some_and(|&t| cont_index(t).is_some())
}

/// Move a prefix boundary `at` (a prefix `tokens[..at]`) back to the start of an image it would
/// split.
pub fn image_safe_boundary(tokens: &[u32], at: usize) -> usize {
    let mut b = at;
    while b > 0 && inside_image(tokens, b) {
        b -= 1;
    }
    b
}

/// Move a forward's end `end` (exclusive, `start < end <= tokens.len()`) so the call does not
/// split an image: back to the start of an image it would cut, or, when that image begins at
/// `start`, forward to the image's end.
pub fn whole_image_end(tokens: &[u32], start: usize, end: usize) -> usize {
    if end <= start || !inside_image(tokens, end) {
        return end;
    }
    let b = image_safe_boundary(tokens, end);
    if b > start {
        return b;
    }
    let mut f = end;
    while inside_image(tokens, f) {
        f += 1;
    }
    f
}

/// `tokens` as a model without image input sees them: media ids replaced by `placeholder`
/// (default `0`); borrowed unchanged when there are none. A speculative draft model uses this.
pub fn with_placeholder(tokens: &[u32], placeholder: Option<u32>) -> std::borrow::Cow<'_, [u32]> {
    if !tokens.iter().any(|&t| is_media(t)) {
        return std::borrow::Cow::Borrowed(tokens);
    }
    let ph = placeholder.unwrap_or(0);
    std::borrow::Cow::Owned(tokens.iter().map(|&t| if is_media(t) { ph } else { t }).collect())
}

/// The id a draft model without image input sees at image rows: the target's placeholder if the
/// draft's vocabulary holds it, else `None` (id 0, which every vocabulary holds).
pub fn draft_placeholder(target: &crate::nn::LlamaModel, draft: Option<&crate::nn::LlamaModel>) -> Option<u32> {
    let ph = target.media.as_ref()?.placeholder();
    draft.filter(|d| (ph as usize) < d.config.vocab_size).map(|_| ph)
}

/// The `n` media ids of vision or audio `handle`.
pub fn token_ids(handle: u32, n: usize) -> Vec<u32> {
    let cont_flags = if is_audio_handle(handle) { MEDIA_BIT | AUDIO_BIT } else { MEDIA_BIT };
    std::iter::once(start_id(handle)).chain((1..n as u32).map(|k| cont_flags | k)).collect()
}

/// One registered image: its projector rows and token grid.
pub struct MediaEntry {
    pub handle: u32,
    /// F32 `[nx * ny, n_embd]`, evaluated
    pub embeds: Array,
    pub nx: usize,
    pub ny: usize,
}

impl MediaEntry {
    pub fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
    /// The media token ids of this image, in order.
    pub fn token_ids(&self) -> Vec<u32> {
        token_ids(self.handle, self.n_tokens())
    }
}

type IdleKey = (u64, (bool, [u8; 32]));

impl Inner {
    /// Past [`MAX_REMEMBERED_IMAGES`] keys, drop the least recently used keys without a held entry
    /// down to three quarters of it (in one pass, so the cost per new image stays small); keys of
    /// held entries always stay.
    fn forget_oldest_keys(&mut self, mut idle: Vec<IdleKey>) {
        if self.by_hash.len() <= MAX_REMEMBERED_IMAGES {
            return;
        }
        idle.extend(self.by_hash.iter().filter(|(_, (h, _))| !self.entries.contains_key(h))
            .map(|(k, (_, t))| (*t, *k)));
        idle.sort_unstable_by_key(|(t, _)| *t);
        let excess = self.by_hash.len() - MAX_REMEMBERED_IMAGES * 3 / 4;
        for (_, k) in idle.into_iter().take(excess) {
            self.by_hash.remove(&k);
        }
    }
}

struct Inner {
    /// (is_audio, content hash) -> (handle, last use on `clock`)
    by_hash: HashMap<(bool, [u8; 32]), (u32, u64)>,
    entries: HashMap<u32, (Arc<MediaEntry>, u64)>,
    next_vision: u32,
    next_audio: u32,
    clock: u64,
    bytes: usize,
}

/// Object-safe audio encoder backend attached to [`MediaStore`] (implemented by `crate::audio`).
pub trait AudioBackend: Send + Sync {
    fn plan_wav(&self, bytes: &[u8]) -> Result<usize>;
    fn decode_wav(&self, bytes: &[u8]) -> Result<Vec<f32>>;
    fn encode_pcm(&self, pcm: &[f32]) -> Result<Array>;
    fn encode_mel(&self, mel: &[f32], t_mel: usize) -> Result<Array>;
    fn projection_dim(&self) -> usize;
    fn n_layer(&self) -> usize;
    fn prompt_marker(&self) -> String;
    fn pad_str(&self) -> &'static str;
}

struct AudioSlot {
    encoder: Mutex<Box<dyn AudioBackend>>,
    markers: (Option<u32>, u32, Option<u32>),
    prompt_marker: String,
    pad_str: &'static str,
    n_layer: usize,
}

/// An audio clip of a request, decoded to 16 kHz mono PCM and given its `AUDIO_BIT` handle.
pub struct PendingAudio {
    pub key: [u8; 32],
    pub handle: u32,
    pub pcm: Vec<f32>,
    pub n_tokens: usize,
    pub entry: Option<Arc<MediaEntry>>,
}

/// An image of a request, decoded and given its handle and token ids, whose projector rows may
/// still have to be computed ([`MediaStore::ensure`], on the thread that runs the model).
pub struct PendingImage {
    pub key: [u8; 32],
    pub handle: u32,
    /// the image already resized to the projector's input size (encoding it does not resize again)
    pub image: RgbImage,
    /// Original image resized to one tile for a multi-tile Llama 4 canvas.
    pub thumbnail: Option<RgbImage>,
    pub n_tokens: usize,
    /// set by [`MediaStore::ensure`]; keeps the rows alive while the request runs
    pub entry: Option<Arc<MediaEntry>>,
}

/// The images a model has seen (bounded, least-recently-used entries no request holds are
/// dropped first; their handles are kept, up to [`MAX_REMEMBERED_IMAGES`] contents, so the same
/// image gets the same ids again), and the vision projector that encodes new ones.
pub struct MediaStore {
    inner: Mutex<Inner>,
    placeholder: u32,
    vis_start: Option<u32>,
    vis_end: Option<u32>,
    budget: usize,
    encoder: Option<Mutex<VisionModel>>,
    config: Option<VisionConfig>,
    audio: OnceLock<AudioSlot>,
}

impl MediaStore {
    /// `placeholder`: the vocabulary id an image position stands for (e.g. `<|image_pad|>`);
    /// `budget_bytes`: projector rows kept for reuse (shared across vision and audio).
    pub fn new(placeholder: u32, budget_bytes: usize) -> MediaStore {
        let inner = Inner { by_hash: HashMap::new(), entries: HashMap::new(), next_vision: 0, next_audio: 0, clock: 0, bytes: 0 };
        MediaStore {
            inner: Mutex::new(inner),
            placeholder,
            vis_start: None,
            vis_end: None,
            budget: budget_bytes,
            encoder: None,
            config: None,
            audio: OnceLock::new(),
        }
    }

    /// A store created for an audio-only projector (shares the same `budget_bytes` LRU).
    pub fn with_audio(budget_bytes: usize, backend: Box<dyn AudioBackend>, markers: (Option<u32>, u32, Option<u32>)) -> MediaStore {
        let store = MediaStore::new(markers.1, budget_bytes);
        let _ = store.attach_audio(backend, markers);
        store
    }

    /// Attach an audio encoder backend onto this store (sharing the `256 MiB` LRU with vision).
    pub fn attach_audio(&self, backend: Box<dyn AudioBackend>, markers: (Option<u32>, u32, Option<u32>)) -> Result<()> {
        let slot = AudioSlot {
            prompt_marker: backend.prompt_marker(),
            pad_str: backend.pad_str(),
            n_layer: backend.n_layer(),
            encoder: Mutex::new(backend),
            markers,
        };
        self.audio
            .set(slot)
            .map_err(|_| Error::InvalidArgument("--mmproj: duplicate audio projector attached to MediaStore".into()))
    }

    pub fn has_vision(&self) -> bool { self.encoder.is_some() }
    pub fn has_audio(&self) -> bool { self.audio.get().is_some() }
    pub fn audio_marker_ids(&self) -> Option<(Option<u32>, u32, Option<u32>)> { self.audio.get().map(|a| a.markers) }
    pub fn audio_prompt_marker(&self) -> Option<&str> { self.audio.get().map(|a| a.prompt_marker.as_str()) }
    pub fn audio_pad_str(&self) -> Option<&'static str> { self.audio.get().map(|a| a.pad_str) }
    pub fn audio_layers(&self) -> Option<usize> { self.audio.get().map(|a| a.n_layer) }

    /// Placeholder vocabulary ID corresponding to media token `tok` (audio vs vision).
    pub fn placeholder_for(&self, tok: u32) -> u32 {
        if is_audio(tok) {
            self.audio.get().map_or(self.placeholder, |a| a.markers.1)
        } else {
            self.placeholder
        }
    }

    /// Record the opening and closing vision delimiter token IDs (e.g. `<|vision_start|>` /
    /// `<|vision_end|>`) alongside [`Self::placeholder`].
    pub fn with_marker_ids(mut self, vis_start: Option<u32>, vis_end: Option<u32>) -> MediaStore {
        self.vis_start = vis_start;
        self.vis_end = vis_end;
        self
    }

    /// Configured `(vis_start, placeholder, vis_end)` token IDs.
    pub fn marker_ids(&self) -> (Option<u32>, u32, Option<u32>) {
        (self.vis_start, self.placeholder, self.vis_end)
    }

    /// A store that sizes and prepares images for `config` but has no encoder ([`MediaStore::ensure`]
    /// refuses): request-side checks and tests.
    pub fn with_config(placeholder: u32, budget_bytes: usize, config: VisionConfig) -> MediaStore {
        MediaStore { config: Some(config), ..MediaStore::new(placeholder, budget_bytes) }
    }

    /// A store that encodes new images with `encoder`.
    pub fn with_encoder(placeholder: u32, budget_bytes: usize, encoder: VisionModel) -> MediaStore {
        let config = Some(encoder.config.clone());
        MediaStore { encoder: Some(Mutex::new(encoder)), config, ..MediaStore::new(placeholder, budget_bytes) }
    }

    /// The projector's configuration, when the store has an encoder.
    pub fn config(&self) -> Option<&VisionConfig> {
        self.config.as_ref()
    }

    /// Encode an [`RgbImage`] directly through this store's attached [`VisionModel`] without
    /// consulting or mutating the LRU cache (used by uncached benchmarks without reloading weights).
    pub fn encode_image(&self, img: &RgbImage) -> Result<super::ImageEmbedding> {
        let enc = self.encoder.as_ref().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let vm = enc.lock().map_err(|_| Error::Internal("vision encoder lock poisoned".into()))?;
        vm.encode(img)
    }

    /// The handle of vision content `key` (assigned on first sight, never reused).
    pub fn reserve(&self, key: [u8; 32]) -> Result<u32> {
        self.reserve_kind(false, key)
    }

    /// The `AUDIO_BIT`-tagged handle of audio content `key` (never collides with vision handles).
    pub fn reserve_audio(&self, key: [u8; 32]) -> Result<u32> {
        self.reserve_kind(true, key)
    }

    fn reserve_kind(&self, is_audio: bool, key: [u8; 32]) -> Result<u32> {
        let mut g = self.lock()?;
        g.clock += 1;
        let now = g.clock;
        if let Some((h, t)) = g.by_hash.get_mut(&(is_audio, key)) {
            *t = now;
            return Ok(*h);
        }
        let next = if is_audio { &mut g.next_audio } else { &mut g.next_vision };
        if *next >= MAX_HANDLES {
            let kind = if is_audio { "audio clips" } else { "images" };
            return Err(Error::Unsupported(format!("more than {MAX_HANDLES} distinct {kind} in one server run")));
        }
        let raw = *next;
        *next += 1;
        let h = if is_audio { AUDIO_BIT | raw } else { raw };
        g.by_hash.insert((is_audio, key), (h, now));
        g.forget_oldest_keys(Vec::new());
        Ok(h)
    }

    /// Reserve the whole prepared clip after every fallible buffer allocation has succeeded.
    pub(super) fn reserve_video_handles(&self, staged: &mut [PendingImage]) -> Result<()> {
        let mut g = self.lock()?;
        let fresh = staged.iter().enumerate().filter(|(i, p)| {
            !g.by_hash.contains_key(&(false, p.key)) && !staged[..*i].iter().any(|q| q.key == p.key)
        }).count();
        if fresh > (MAX_HANDLES - g.next_vision) as usize {
            return Err(Error::Unsupported(format!("more than {MAX_HANDLES} distinct images in one server run")));
        }
        let keys = g.by_hash.len() + fresh;
        let idle = if keys > MAX_REMEMBERED_IMAGES { crate::image::try_vec(keys)? } else { Vec::new() };
        let bytes = fresh * size_of::<((bool, [u8; 32]), (u32, u64))>();
        g.by_hash.try_reserve(fresh).map_err(|_| Error::Allocation { bytes })?;
        for p in staged {
            g.clock += 1;
            let now = g.clock;
            p.handle = if let Some((handle, time)) = g.by_hash.get_mut(&(false, p.key)) {
                *time = now;
                *handle
            } else {
                let handle = g.next_vision;
                g.next_vision += 1;
                g.by_hash.insert((false, p.key), (handle, now));
                handle
            };
        }
        g.forget_oldest_keys(idle);
        Ok(())
    }

    /// Record that `key` has `handle` if it has none (its key was forgotten while a request still
    /// held the handle). Handles are never reused, so this cannot clash with another media item.
    fn rebind(&self, is_audio: bool, key: [u8; 32], handle: u32) -> Result<()> {
        let mut g = self.lock()?;
        g.clock += 1;
        let now = g.clock;
        g.by_hash.entry((is_audio, key)).or_insert((handle, now));
        g.forget_oldest_keys(Vec::new());
        Ok(())
    }

    /// Header-only token count of a WAV clip (0 PCM allocation).
    pub fn plan_audio(&self, bytes: &[u8]) -> Result<usize> {
        let slot = self.audio.get().ok_or_else(|| Error::Unsupported(NO_AUDIO_PROJECTOR.into()))?;
        let enc = slot.encoder.lock().map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
        enc.plan_wav(bytes)
    }

    /// Decode a WAV clip, hash it and reserve its `AUDIO_BIT` handle + token IDs (safe on request threads).
    pub fn prepare_audio(&self, bytes: &[u8]) -> Result<(PendingAudio, Vec<u32>)> {
        let slot = self.audio.get().ok_or_else(|| Error::Unsupported(NO_AUDIO_PROJECTOR.into()))?;
        let (n_tokens, pcm) = {
            let enc = slot.encoder.lock().map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
            let n = enc.plan_wav(bytes)?;
            let pcm = enc.decode_wav(bytes)?;
            (n, pcm)
        };
        let key = crate::sha256::sha256(bytes);
        let handle = self.reserve_audio(key)?;
        let ids = token_ids(handle, n_tokens);
        Ok((PendingAudio { key, handle, pcm, n_tokens, entry: None }, ids))
    }

    /// Encode `p`'s PCM through the attached audio encoder (reusing the shared `256 MiB` LRU) and pin it to `p`.
    pub fn ensure_audio(&self, p: &mut PendingAudio) -> Result<()> {
        if p.entry.is_some() {
            return Ok(());
        }
        let slot = self.audio.get().ok_or_else(|| Error::Unsupported(NO_AUDIO_PROJECTOR.into()))?;
        let e = self.get_or_encode_kind(true, p.key, Some(p.handle), MAX_AUDIO_TOKENS, || {
            let enc = slot.encoder.lock().map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
            let embeds = enc.encode_pcm(&p.pcm)?;
            let n = embeds.shape().first().copied().unwrap_or(0);
            Ok(ImageEmbedding { embeds, nx: n, ny: 1 })
        })?;
        if e.handle != p.handle || e.n_tokens() != p.n_tokens {
            return Err(Error::Internal("audio handle or token count changed between prepare and encode".into()));
        }
        p.entry = Some(e);
        Ok(())
    }

    /// Encode 16 kHz mono PCM directly through the attached audio encoder without touching the LRU cache.
    pub fn encode_audio_pcm(&self, pcm: &[f32]) -> Result<Array> {
        let slot = self.audio.get().ok_or_else(|| Error::Unsupported(NO_AUDIO_PROJECTOR.into()))?;
        let enc = slot.encoder.lock().map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
        enc.encode_pcm(pcm)
    }

    /// Encode a precomputed row-major `F32 [t_mel, 128]` log-mel spectrogram directly through the
    /// attached audio encoder without touching the LRU cache.
    pub fn encode_audio_mel(&self, mel: &[f32], t_mel: usize) -> Result<Array> {
        let slot = self.audio.get().ok_or_else(|| Error::Unsupported(NO_AUDIO_PROJECTOR.into()))?;
        let enc = slot.encoder.lock().map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
        enc.encode_mel(mel, t_mel)
    }

    /// The token count of an image file from its header alone (no pixels decoded).
    pub fn plan(&self, bytes: &[u8]) -> Result<usize> {
        let cfg = self.config.as_ref().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let (w, h) = crate::image::dimensions(bytes)?;
        if w > crate::image::MAX_DIM || h > crate::image::MAX_DIM || w * h > crate::image::MAX_PIXELS {
            return Err(Error::InvalidArgument(format!("image {w}x{h} exceeds the decoding limit ({} pixels)", crate::image::MAX_PIXELS)));
        }
        Ok(Self::plan_target(cfg, w, h)?.2)
    }

    pub(super) fn plan_target(cfg: &VisionConfig, w: usize, h: usize) -> Result<(usize, usize, usize)> {
        let (tw, th) = cfg.target(w, h)?;
        let n_tokens = cfg.tokens_for(tw, th);
        if n_tokens == 0 || n_tokens > MAX_MEDIA_TOKENS {
            return Err(Error::InvalidArgument(format!("an image of {n_tokens} tokens (at most {MAX_MEDIA_TOKENS})")));
        }
        Ok((tw, th, n_tokens))
    }

    /// Decode an image file, resize it to its projector input size (only that copy is kept), hash
    /// it and give it its handle; returns the pending image and its media token ids. No projector
    /// work: safe on request threads.
    pub fn prepare(&self, bytes: &[u8]) -> Result<(PendingImage, Vec<u32>)> {
        let cfg = self.config.as_ref().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let n_tokens = self.plan(bytes)?;
        let full = crate::image::decode(bytes)?;
        let (fw, fh) = (full.width as usize, full.height as usize);
        let (tw, th) = cfg.target(fw, fh)?;
        if cfg.tokens_for(tw, th) != n_tokens {
            return Err(Error::Format("image header and pixel data disagree on its size".into()));
        }
        self.prepare_image(cfg, full, (tw, th, n_tokens), crate::sha256::sha256(bytes))
    }

    pub(super) fn prepare_image(
        &self, cfg: &VisionConfig, full: RgbImage, target: (usize, usize, usize), key: [u8; 32],
    ) -> Result<(PendingImage, Vec<u32>)> {
        let (tw, th, n_tokens) = target;
        let (image, thumbnail) = super::preprocess::prepare_at(cfg, std::borrow::Cow::Owned(full), tw, th)?;
        let handle = self.reserve(key)?;
        let ids = token_ids(handle, n_tokens);
        Ok((PendingImage { key, handle, image, thumbnail, n_tokens, entry: None }, ids))
    }

    /// Make sure `p`'s rows are held (encoding the image if needed) and pin them to `p`.
    pub fn ensure(&self, p: &mut PendingImage) -> Result<()> {
        if p.entry.is_some() {
            return Ok(());
        }
        let enc = self.encoder.as_ref().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let e = self.get_or_encode_as(p.key, Some(p.handle), || {
            let m = enc.lock().map_err(|_| Error::Internal("vision encoder lock poisoned".into()))?;
            m.encode_prepared(&p.image, p.thumbnail.as_ref())
        })?;
        if e.handle != p.handle || e.n_tokens() != p.n_tokens {
            return Err(Error::Internal("image handle or token count changed between prepare and encode".into()));
        }
        p.entry = Some(e);
        Ok(())
    }

    pub fn placeholder(&self) -> u32 {
        self.placeholder
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Inner>> {
        self.inner.lock().map_err(|_| Error::Internal("media store lock poisoned".into()))
    }

    /// The entry for content `key`, encoding it with `encode` if it is not held. The returned
    /// `Arc` keeps the rows alive while the caller's request uses them.
    pub fn get_or_encode(&self, key: [u8; 32], encode: impl FnOnce() -> Result<ImageEmbedding>) -> Result<Arc<MediaEntry>> {
        self.get_or_encode_as(key, None, encode)
    }

    /// [`MediaStore::get_or_encode`] for a request that already holds `handle` for `key` (from
    /// `prepare`): the rows are held under that handle even if the key was forgotten meanwhile and
    /// another request reserved a new one, so the request's media ids stay valid.
    fn get_or_encode_as(&self, key: [u8; 32], handle: Option<u32>, encode: impl FnOnce() -> Result<ImageEmbedding>) -> Result<Arc<MediaEntry>> {
        self.get_or_encode_kind(false, key, handle, MAX_MEDIA_TOKENS, encode)
    }

    fn get_or_encode_kind(&self, is_audio: bool, key: [u8; 32], handle: Option<u32>, max_toks: usize, encode: impl FnOnce() -> Result<ImageEmbedding>) -> Result<Arc<MediaEntry>> {
        {
            let mut g = self.lock()?;
            g.clock += 1;
            let now = g.clock;
            let known = handle.or_else(|| g.by_hash.get(&(is_audio, key)).map(|&(h, _)| h));
            if let Some(h) = known
                && let Some((e, t)) = g.entries.get_mut(&h)
            {
                *t = now;
                return Ok(e.clone());
            }
            if let Some(h1) = handle
                && let Some(&(h2, _)) = g.by_hash.get(&(is_audio, key))
                && h2 != h1
                && let Some((e2, _)) = g.entries.get(&h2)
            {
                let (embeds, nx, ny) = (e2.embeds.clone(), e2.nx, e2.ny);
                return Ok(self.insert_entry(&mut g, h1, embeds, nx, ny));
            }
        }
        let emb = encode()?;
        if emb.n_tokens() == 0 || emb.n_tokens() > max_toks {
            let kind = if is_audio { "audio clip" } else { "image" };
            return Err(Error::InvalidArgument(format!("a {kind} of {} tokens (at most {max_toks})", emb.n_tokens())));
        }
        crate::eval(&[&emb.embeds])?;
        let handle = match handle {
            Some(h) => {
                self.rebind(is_audio, key, h)?;
                h
            }
            None => self.reserve_kind(is_audio, key)?,
        };
        let mut g = self.lock()?;
        if let Some((e, _)) = g.entries.get(&handle) {
            return Ok(e.clone());
        }
        Ok(self.insert_entry(&mut g, handle, emb.embeds, emb.nx, emb.ny))
    }

    /// Hold `embeds` under `handle` (counted against the budget in full, so rows shared by two
    /// handles after a forgotten key are counted twice: a conservative over-count) and evict the least recently
    /// used entries that no request holds while the store is over budget.
    fn insert_entry(&self, g: &mut Inner, handle: u32, embeds: Array, nx: usize, ny: usize) -> Arc<MediaEntry> {
        let size = embeds.size() * 4;
        let entry = Arc::new(MediaEntry { handle, embeds, nx, ny });
        let now = g.clock;
        g.entries.insert(handle, (entry.clone(), now));
        g.bytes += size;
        while g.bytes > self.budget {
            let victim = g.entries.iter().filter(|(_, (e, _))| Arc::strong_count(e) == 1).min_by_key(|(_, (_, t))| *t).map(|(&h, _)| h);
            let Some(v) = victim else { break };
            if let Some((e, _)) = g.entries.remove(&v) {
                g.bytes = g.bytes.saturating_sub(e.embeds.size() * 4);
            }
        }
        entry
    }

    /// The entry of `handle`, if held.
    pub fn get(&self, handle: u32) -> Result<Arc<MediaEntry>> {
        let g = self.lock()?;
        g.entries.get(&handle).map(|(e, _)| e.clone()).ok_or_else(|| {
            Error::InvalidArgument(format!("image {handle} is no longer held: send the image again with the request"))
        })
    }

    /// Number of images currently held.
    pub fn len(&self) -> usize {
        self.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Handles never run out in practice (2^30 per run) and every image's ids stay distinct.
    #[test]
    fn handles_go_past_the_old_2_pow_18_limit_and_round_trip() {
        let store = MediaStore::new(7, 0);
        let n = (1usize << 18) + 5;
        let key = |i: usize| {
            let mut k = [0u8; 32];
            k[..8].copy_from_slice(&(i as u64).to_le_bytes());
            k
        };
        let mut last = 0;
        for i in 0..n {
            last = store.reserve(key(i)).unwrap_or(u32::MAX);
        }
        assert_eq!(last as usize, n - 1);
        let ids = token_ids(last, 3);
        assert_eq!(start_handle(ids[0]), Some(last));
        assert_eq!(ids[1..].iter().map(|&t| cont_index(t)).collect::<Vec<_>>(), vec![Some(1), Some(2)]);
        assert!(ids.iter().all(|&t| is_media(t)) && start_handle(5).is_none() && cont_index(5).is_none());
        // a recent content keeps its handle
        assert_eq!(store.reserve(key(n - 2)).ok(), Some(n as u32 - 2));
    }

    /// The content-to-handle map is bounded: old contents are forgotten (and get a fresh handle,
    /// never an old one), recent ones and contents with a held entry are kept.
    #[test]
    fn remembered_contents_are_bounded() {
        let store = MediaStore::new(7, 1 << 20);
        let key = |i: usize| {
            let mut k = [0u8; 32];
            k[..8].copy_from_slice(&(i as u64).to_le_bytes());
            k
        };
        // content 0 has a held entry, so it is never forgotten
        let held = store.get_or_encode(key(0), || Ok(ImageEmbedding { embeds: Array::from_slice(&[0f32; 4], &[1, 4], crate::Device::Cpu).unwrap_or_else(|e| panic!("{e}")), nx: 1, ny: 1 }));
        let held = held.unwrap_or_else(|e| panic!("{e}"));
        let n = MAX_REMEMBERED_IMAGES * 2;
        for i in 1..n {
            store.reserve(key(i)).unwrap_or_else(|e| panic!("{e}"));
        }
        let inner = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        let kept = inner.by_hash.len();
        assert!(kept <= MAX_REMEMBERED_IMAGES && kept > MAX_REMEMBERED_IMAGES / 2, "the map stays at its cap, {kept}");
        drop(inner);
        assert_eq!(store.reserve(key(0)).ok(), Some(held.handle), "a held entry's content keeps its handle");
        assert_eq!(store.reserve(key(n - 1)).ok(), Some(n as u32 - 1), "recent contents keep theirs");
        assert_eq!(store.reserve(key(1)).ok(), Some(n as u32), "a forgotten content gets a fresh handle");
    }

    #[test]
    fn image_boundaries_never_split_an_image() {
        let toks = [vec![1, 2], token_ids(9, 4), vec![3]].concat(); // image at 2..6
        assert_eq!(image_safe_boundary(&toks, 4), 2);
        assert_eq!(image_safe_boundary(&toks, 6), 6);
        assert_eq!(whole_image_end(&toks, 0, 4), 2);
        assert_eq!(whole_image_end(&toks, 2, 4), 6);
        assert_eq!(image_runs(&toks).ok(), Some(vec![(2, 6, 9)]));
        assert!(image_runs(&toks[3..]).is_err());
    }

    /// A request that prepared an image keeps its handle when the key is forgotten and another
    /// request reserves a new one before its rows are encoded.
    #[test]
    fn ensure_keeps_the_prepared_handle_when_the_key_was_forgotten() {
        let store = MediaStore::new(7, 1 << 20);
        let key = |i: usize| {
            let mut k = [0u8; 32];
            k[..8].copy_from_slice(&(i as u64).to_le_bytes());
            k
        };
        let h1 = store.reserve(key(0)).unwrap_or_else(|e| panic!("{e}"));
        for i in 1..MAX_REMEMBERED_IMAGES * 2 {
            store.reserve(key(i)).unwrap_or_else(|e| panic!("{e}"));
        }
        let h2 = store.reserve(key(0)).unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(h1, h2, "the key was forgotten and re-reserved");
        let emb = || Ok(ImageEmbedding { embeds: Array::from_slice(&[0f32; 4], &[1, 4], crate::Device::Cpu).unwrap_or_else(|e| panic!("{e}")), nx: 1, ny: 1 });
        let e = store.get_or_encode_as(key(0), Some(h1), emb).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(e.handle, h1);
        assert!(store.get(h1).is_ok());
    }

    /// The re-reserved handle `h2` already has rows: the request holding `h1` shares them and the
    /// image is not encoded a second time.
    #[test]
    fn a_forgotten_key_reuses_the_rows_of_its_new_handle() {
        let store = MediaStore::new(7, 1 << 20);
        let key = |i: usize| {
            let mut k = [0u8; 32];
            k[..8].copy_from_slice(&(i as u64).to_le_bytes());
            k
        };
        let h1 = store.reserve(key(0)).unwrap_or_else(|e| panic!("{e}"));
        for i in 1..MAX_REMEMBERED_IMAGES * 2 {
            store.reserve(key(i)).unwrap_or_else(|e| panic!("{e}"));
        }
        let encodes = std::cell::Cell::new(0);
        let emb = || {
            encodes.set(encodes.get() + 1);
            Ok(ImageEmbedding { embeds: Array::from_slice(&[0f32; 4], &[1, 4], crate::Device::Cpu).unwrap_or_else(|e| panic!("{e}")), nx: 1, ny: 1 })
        };
        let e2 = store.get_or_encode(key(0), emb).unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(e2.handle, h1, "the second request got a fresh handle");
        assert_eq!(encodes.get(), 1);
        let e1 = store.get_or_encode_as(key(0), Some(h1), emb).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(encodes.get(), 1, "h1 reuses h2's rows");
        assert_eq!((e1.handle, e1.n_tokens()), (h1, 1));
        assert!(store.get(h1).is_ok() && store.get(e2.handle).is_ok());
    }
}
