//! Audio projectors (`--mmproj` with `clip.has_audio_encoder = true`): safe zero-crate WAV
//! decoding, Tier-0 host 128-bin log-mel extraction, and the `qwen2.5o` Whisper audio encoder
//! tower (`docs/FP_CONTRACT_AUDIO_MULTIMODAL.md`).

pub mod mel;
pub mod wav;
pub mod whisper;

use crate::gguf::{Gguf, read_split_tensor_header};
use crate::tokenizer::Tokenizer;
use crate::vision::DEFAULT_MEDIA_BUDGET;
use crate::vision::lazy::{AudioPreparation, AudioSlot};
use crate::vision::media::{AudioBackend, MediaStore};
use crate::vision::weights::MappedWeights;
use crate::{Array, Device, Error, ExecMode, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
pub use wav::{
    MAX_AUDIO_CLIPS_PER_REQUEST, MAX_AUDIO_TOKENS_PER_CLIP, MAX_SAMPLES, MAX_WAV_BYTES,
    MAX_WAV_CHUNKS, SAMPLE_RATE, WavFormat, WavPlan, audio_bytes_from_data_uri,
    audio_bytes_from_input_audio, audio_tokens_for_mel_frames, audio_tokens_for_samples,
    decode_wav_mono_16k, encode_pcm16_wav_16k, plan_wav,
};
pub use whisper::{AudioConfig, avg_pool1d_k2_s2, conv1d_checked, read_audio_config};

/// Supported audio delimiter triples `(aud_start, aud_pad, aud_end)` probed against a tokenizer.
const AUDIO_MARKER_TRIPLES: [(&str, &str, &str); 2] = [
    ("<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>"),
    ("<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"),
];

/// Resolved audio delimiter token strings and vocabulary IDs for a tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioMarkers {
    pub start_str: &'static str,
    pub pad_str: &'static str,
    pub end_str: &'static str,
    pub start_id: u32,
    pub pad_id: u32,
    pub end_id: u32,
}

impl AudioMarkers {
    pub fn prompt_marker(&self) -> String {
        format!("{}{}{}", self.start_str, self.pad_str, self.end_str)
    }

    pub fn marker_ids(&self) -> (Option<u32>, u32, Option<u32>) {
        (Some(self.start_id), self.pad_id, Some(self.end_id))
    }
}

/// Resolve `(aud_start, aud_pad, aud_end)` token IDs from `tok`, verifying pairwise distinctness.
pub fn resolve_audio_markers(tok: &Tokenizer) -> Result<AudioMarkers> {
    for (beg, pad, end) in AUDIO_MARKER_TRIPLES {
        if let (Some(sid), Some(pid), Some(eid)) = (
            tok.token_to_id(beg),
            tok.token_to_id(pad),
            tok.token_to_id(end),
        ) {
            if sid == eid {
                return Err(Error::InvalidArgument(format!(
                    "embed: delimiter token IDs aud_start and aud_end collide ({sid})"
                )));
            }
            return Ok(AudioMarkers {
                start_str: beg,
                pad_str: pad,
                end_str: end,
                start_id: sid,
                pad_id: pid,
                end_id: eid,
            });
        }
    }
    Err(Error::Format(
        "--mmproj: the tokenizer has no audio delimiter tokens (<|audio_bos|>/<|AUDIO|>/<|audio_eos|> or <|audio_start|>/<|audio_pad|>/<|audio_end|>)".into(),
    ))
}

/// A loaded `qwen2.5o` Whisper audio encoder projector.
pub struct AudioModel {
    config: AudioConfig,
    device: Device,
    exec: ExecMode,
    enc: whisper::WhisperAudio,
    resident_bytes: u64,
}

impl AudioModel {
    /// Load an audio `mmproj` GGUF onto `device` (`ExecMode::Exact` until [`Self::set_exec_mode`]).
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<AudioModel> {
        let g = Gguf::open(path.as_ref(), device)?;
        let config = whisper::read_audio_config(&g)?;
        let weights = MappedWeights::new(&g);
        let enc = whisper::WhisperAudio::load(&weights, &config, device)?;
        Ok(AudioModel { config, device, exec: ExecMode::Exact, enc, resident_bytes: weights.bytes() })
    }

    /// Validated read-only hyper-parameters of this audio projector.
    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn exec_mode(&self) -> ExecMode {
        self.exec
    }

    /// Select Exact (T2, default) or Fast (T1 matmuls and flash attention).
    pub fn set_exec_mode(&mut self, mode: ExecMode) {
        self.exec = mode;
    }

    /// Encode a pre-computed row-major `F32 [t_mel, 128]` log-mel spectrogram into
    /// `F32 [n_tokens, projection_dim]`.
    pub fn encode_mel(&self, mel_data: &[f32], t_mel: usize) -> Result<Array> {
        self.enc.forward(&self.config, mel_data, t_mel, self.device, self.exec)
    }

    /// Extract the host T0 log-mel spectrogram of 16 kHz mono `pcm` and encode it into
    /// `F32 [n_tokens, projection_dim]`.
    pub fn encode_pcm(&self, pcm: &[f32]) -> Result<Array> {
        let mel = mel::log_mel_16k(pcm)?;
        self.encode_mel(&mel.data, mel.n_frames)
    }

    /// Decode WAV bytes and encode them into `F32 [n_tokens, projection_dim]`.
    pub fn encode_wav(&self, bytes: &[u8]) -> Result<Array> {
        let pcm = wav::decode_wav_mono_16k(bytes)?;
        self.encode_pcm(&pcm)
    }

    /// Header-only token count for raw WAV bytes (zero PCM allocation).
    pub fn plan_wav(&self, bytes: &[u8]) -> Result<usize> {
        let plan = wav::plan_wav(bytes)?;
        self.enc.plan_mel_frames(&self.config, plan.mel_frames)
    }

    /// Execute the validated Conv1 + Conv2 stem and return `(conv1_pre_gelu, conv2_pre_gelu)`.
    #[doc(hidden)]
    pub fn forward_conv_stem(&self, mel_data: &[f32], t_mel: usize) -> Result<(Array, Array)> {
        let mm = match self.exec {
            ExecMode::Fast => crate::MatmulImpl::Fast,
            _ => crate::MatmulImpl::Exact,
        };
        let (c1, c2, _) = self.enc.forward_stem(&self.config, mel_data, t_mel, self.device, mm)?;
        Ok((c1, c2))
    }
}

struct WhisperBackend {
    model: AudioModel,
    markers: AudioMarkers,
}

impl AudioBackend for WhisperBackend {
    fn plan_wav(&self, bytes: &[u8]) -> Result<usize> {
        self.model.plan_wav(bytes)
    }

    fn decode_wav(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        wav::decode_wav_mono_16k(bytes)
    }

    fn encode_pcm(&self, pcm: &[f32]) -> Result<Array> {
        self.model.encode_pcm(pcm)
    }

    fn encode_mel(&self, mel: &[f32], t_mel: usize) -> Result<Array> {
        self.model.encode_mel(mel, t_mel)
    }

    fn projection_dim(&self) -> usize {
        self.model.config.projection_dim
    }

    fn n_layer(&self) -> usize {
        self.model.config.n_layer
    }

    fn prompt_marker(&self) -> String {
        self.markers.prompt_marker()
    }

    fn pad_str(&self) -> &'static str {
        self.markers.pad_str
    }
}

struct LazyAudioSpec {
    path: PathBuf,
    device: Device,
    exec: ExecMode,
    config: AudioConfig,
    position_rows: usize,
    weight_bytes: u64,
    markers: AudioMarkers,
}

impl LazyAudioSpec {
    fn into_slot(self) -> AudioSlot {
        let (stack_factor, position_rows) = (self.config.stack_factor, self.position_rows);
        let preparation = AudioPreparation {
            plan: Box::new(move |bytes| {
                let plan = wav::plan_wav(bytes)?;
                whisper::plan_mel_frames(stack_factor, position_rows, plan.mel_frames)
            }),
            decode: wav::decode_wav_mono_16k,
        };
        AudioSlot::lazy(
            self.markers.marker_ids(), self.markers.prompt_marker(), self.markers.pad_str, self.config.n_layer, preparation, self.weight_bytes,
            move || {
                let mut model = AudioModel::load(&self.path, self.device)?;
                if model.config() != &self.config || model.enc.position_rows() != self.position_rows {
                    return Err(Error::Format("mmproj: audio configuration changed after attach".into()));
                }
                model.set_exec_mode(self.exec);
                let bytes = model.resident_bytes;
                Ok((Box::new(WhisperBackend { model, markers: self.markers.clone() }), bytes))
            },
        )
    }
}

fn check_distinct_delimiters(existing: Option<&MediaStore>, markers: &AudioMarkers) -> Result<()> {
    let mut seen: Vec<(&'static str, u32)> = vec![
        ("aud_start", markers.start_id),
        ("aud_end", markers.end_id),
    ];
    if let Some(store) = existing {
        let (vs, _, ve) = store.marker_ids();
        for (name, id) in [("vis_start", vs), ("vis_end", ve)] {
            if let Some(tok) = id {
                if let Some((prev, _)) = seen.iter().find(|&&(_, v)| v == tok) {
                    return Err(Error::InvalidArgument(format!(
                        "embed: delimiter token IDs {prev} and {name} collide ({tok})"
                    )));
                }
                seen.push((name, tok));
            }
        }
    }
    Ok(())
}

/// Validate and attach an audio projector onto `existing` (sharing its `256 MiB` LRU) or create a
/// new [`MediaStore`] if `existing` is `None`.
pub fn attach_to_store(
    existing: Option<&Arc<MediaStore>>,
    path: &Path,
    device: Device,
    exec: ExecMode,
    hidden_size: usize,
    tok: &Tokenizer,
) -> Result<Arc<MediaStore>> {
    let header = read_split_tensor_header(path)?;
    let config = whisper::read_audio_header(&header)?;
    let (position_rows, weight_bytes) = whisper::read_position_rows(&header, &config)?;
    if config.projection_dim != hidden_size {
        return Err(Error::InvalidArgument(format!(
            "--mmproj: audio projection_dim {} != model hidden_size {hidden_size}",
            config.projection_dim
        )));
    }
    let markers = resolve_audio_markers(tok)?;
    check_distinct_delimiters(existing.map(Arc::as_ref), &markers)?;
    let ids = markers.marker_ids();
    let slot = LazyAudioSpec { path: path.to_owned(), device, exec, config, position_rows, weight_bytes, markers }.into_slot();
    let store = existing.cloned().unwrap_or_else(|| Arc::new(MediaStore::new(ids.1, DEFAULT_MEDIA_BUDGET)));
    store.attach_audio_slot(slot)?;
    Ok(store)
}

/// Attach a lazy audio projector GGUF onto `model.media` (sharing the existing `MediaStore`
/// and `256 MiB` LRU when a vision projector is already attached).
pub fn attach(
    model: &mut crate::nn::LlamaModel,
    tok: &Tokenizer,
    path: &Path,
    exec: ExecMode,
) -> Result<Arc<MediaStore>> {
    if !crate::vision::is_standard_causal(model) {
        return Err(Error::Unsupported(
            "--mmproj: a qwen2.5o audio projector does not belong to this model architecture".into(),
        ));
    }
    let store = attach_to_store(
        model.media.as_ref(),
        path,
        model.device,
        exec,
        model.config.hidden_size,
        tok,
    )?;
    model.media = Some(Arc::clone(&store));
    Ok(store)
}

/// Attach a lazy audio projector for a bidirectional encoder (`EuroBert`, etc.; 1D sequential host RoPE),
/// sharing `existing` when a vision projector is already loaded.
pub fn load_store_for_encoder(
    existing: Option<&Arc<MediaStore>>,
    path: &Path,
    device: Device,
    exec: ExecMode,
    hidden_size: usize,
    tok: &Tokenizer,
) -> Result<Arc<MediaStore>> {
    attach_to_store(existing, path, device, exec, hidden_size, tok)
}
