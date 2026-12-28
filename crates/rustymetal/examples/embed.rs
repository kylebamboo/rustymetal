//! Embedding CLI (`rustymetal embed`) for bidirectional encoders and causal models.
//!
//! Dispatches to [`EncoderModel`] (BERT, RoBERTa / XLM-RoBERTa, `nomic-bert`, ModernBERT,
//! Jina-BERT v2, NeoBERT, EuroBERT, EmbeddingGemma, T5 encoder) when `is_encoder_path` matches,
//! otherwise loads a causal [`LlamaModel`] with zero KV cache and zero `lm_head` evaluation.
//! Supports multimodal vision (`--image`) and multi-frame video (`--video-frames`, `<= 32` frames,
//! per-frame ViT bit-identical to single-image) via repeatable `--mmproj`.

use rustymetal::audio::MAX_AUDIO_CLIPS_PER_REQUEST;
use rustymetal::bert::Pooling;
use rustymetal::embed::{
    EmbedOptions, EmbedPooling, MediaSpan, concat_frame_embeds, embed_inputs_embeds, embed_tokens,
    expand_media_placeholders, expand_vision_placeholders,
};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::image::{self, Format};
use rustymetal::mmproj::Modality;
use rustymetal::nn::LlamaModel;
use rustymetal::serve::media::{MAX_IMAGES_PER_REQUEST, MAX_VIDEO_FRAMES};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::video::{EncodedVideo, StillFrame};
use rustymetal::vision::media::{MediaStore, NO_PROJECTOR, PendingImage};

#[path = "embed/video.rs"]
mod video;
use rustymetal::{Array, Device, Error, ExecMode, Result};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "\
rustymetal embed — bidirectional encoder & causal zero-KV embeddings (SafeTensors dir or .gguf)

usage:
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --text <TEXT> [--text <TEXT> ...]
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --batch-file <FILE>
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --mmproj <VIS.gguf> [--text <PREFIX>] --image <IMG>
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --mmproj <VIS.gguf> [--text <PREFIX>] --video-frames <F1,F2,...>
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --mmproj <AUD.gguf> [--text <PREFIX>] --audio <WAV>

options:
  -t, --text TEXT               Input text to embed (repeatable for batched encoding, or prefix for media)
  -f, --batch-file FILE         Read one input text per non-empty line from FILE
  --image PATH                  Image file to embed (repeatable up to 16; requires vision --mmproj)
  --video-frames PATH[,PATH...] One MJPEG AVI or ordered images/animated WebP (up to 32 frames)
                                Repeat for more paths, or use --video-frames=PATH[,PATH...]
  --audio PATH                  16 kHz WAV audio clip to embed (repeatable up to 4; requires audio --mmproj)
  --embeddings, --embedding     Embeddings mode (default for embed; accepted for CLI parity)
  --pooling MODE                Pooling mode: auto|mean|cls|last|none (default: auto from config)
  --dimensions N                Optional Matryoshka truncation width (1..=embedding_dim)
  --normalize / --no-normalize  L2-normalise output vectors (default: model config / true)
  --no-special                  Skip adding model special tokens ([CLS]/[SEP]/<s>/</s>)
  -mm, --mmproj PATH            Multimodal projector GGUF (repeatable for vision + audio)
  --image-min-tokens N          Minimum merged vision tokens per image (default: projector default)
  --image-max-tokens N          Maximum merged vision tokens per image (cap 8192)
  --allow-mmproj-mismatch       Override non-structural --mmproj task/name-tag mismatch warning
  --json                        Emit JSON array of embeddings to stdout
  --exact, --t2                 Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU)
  --cpu                         Run on pure-Rust CPU reference stream (implies --exact)
  -h, --help                    Print this help and exit";

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let mut model_path: Option<String> = None;
    let mut texts: Vec<String> = Vec::new();
    let mut batch_file: Option<String> = None;
    let mut images: Vec<PathBuf> = Vec::new();
    let mut video_frames: Vec<PathBuf> = Vec::new();
    let mut audio_files: Vec<PathBuf> = Vec::new();
    let mut pooling: Option<Pooling> = None;
    let mut dimensions: Option<usize> = None;
    let mut normalize: Option<bool> = None;
    let mut add_special = true;
    let mut mmproj: Vec<PathBuf> = Vec::new();
    let mut img_min: Option<usize> = None;
    let mut img_max: Option<usize> = None;
    let mut allow_mmproj_mismatch = false;
    let mut as_json = false;
    let mut exact = false;
    let mut cpu = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-t" | "--text" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--text needs a value".into()))?;
                texts.push(s.clone());
            }
            "-f" | "--batch-file" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--batch-file needs a path".into()))?;
                batch_file = Some(s.clone());
            }
            "--image" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--image needs a path".into()))?;
                images.push(PathBuf::from(s));
            }
            arg if arg == "--video-frames" || arg.starts_with("--video-frames=") => {
                let paths = if let Some(paths) = arg.strip_prefix("--video-frames=") {
                    paths
                } else {
                    i += 1;
                    args.get(i).ok_or_else(|| Error::InvalidArgument("--video-frames needs one or more paths".into()))?
                };
                for part in paths.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        return Err(Error::InvalidArgument("--video-frames contains an empty frame path".into()));
                    }
                    video_frames.push(PathBuf::from(trimmed));
                }
            }
            "--audio" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--audio needs a path".into()))?;
                audio_files.push(PathBuf::from(s));
            }
            "--embeddings" | "--embedding" => {}
            "--allow-mmproj-mismatch" => allow_mmproj_mismatch = true,
            "-mm" | "--mmproj" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--mmproj needs a path".into()))?;
                mmproj.push(PathBuf::from(s));
            }
            "--image-min-tokens" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--image-min-tokens needs an integer".into()))?;
                img_min = Some(s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-min-tokens {s:?}")))?);
            }
            "--image-max-tokens" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--image-max-tokens needs an integer".into()))?;
                img_max = Some(s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-max-tokens {s:?}")))?);
            }
            "--pooling" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--pooling needs a value".into()))?;
                if !s.eq_ignore_ascii_case("auto") {
                    pooling = Some(Pooling::parse(s)?);
                }
            }
            "--dimensions" | "--dim" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--dimensions needs an integer".into()))?;
                dimensions = Some(s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --dimensions {s:?}")))?);
            }
            "--normalize" => normalize = Some(true),
            "--no-normalize" => normalize = Some(false),
            "--no-special" => add_special = false,
            "--json" => as_json = true,
            "--exact" | "--t2" => exact = true,
            "--cpu" => {
                cpu = true;
                exact = true;
            }
            arg if !arg.starts_with('-') && model_path.is_none() => {
                model_path = Some(arg.to_string());
            }
            other => {
                return Err(Error::InvalidArgument(format!("unknown argument {other:?}\n\n{HELP}")));
            }
        }
        i += 1;
    }

    let Some(path_str) = model_path else {
        return Err(Error::InvalidArgument(format!("missing <model-dir-or.gguf>\n\n{HELP}")));
    };
    if !mmproj.is_empty() {
        rustymetal::mmproj::validate_image_token_limits(img_min, img_max)?;
    } else if img_min.is_some() || img_max.is_some() {
        return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
    }
    if images.len() > MAX_IMAGES_PER_REQUEST {
        return Err(Error::InvalidArgument(format!(
            "{} images in one request (at most {MAX_IMAGES_PER_REQUEST})",
            images.len()
        )));
    }
    if video_frames.len() > MAX_VIDEO_FRAMES {
        return Err(Error::InvalidArgument(format!(
            "video input has {} frames (at most {MAX_VIDEO_FRAMES})",
            video_frames.len()
        )));
    }
    if !images.is_empty() && !video_frames.is_empty() {
        return Err(Error::InvalidArgument(
            "pass either --image or --video-frames per embed invocation, not both".into(),
        ));
    }
    if audio_files.len() > MAX_AUDIO_CLIPS_PER_REQUEST {
        return Err(Error::InvalidArgument(format!(
            "{} audio clips in one request (at most {MAX_AUDIO_CLIPS_PER_REQUEST})",
            audio_files.len()
        )));
    }
    if (!images.is_empty() || !video_frames.is_empty()) && !audio_files.is_empty() {
        return Err(Error::InvalidArgument(
            "pass either --image/--video-frames or --audio per embed invocation, not both".into(),
        ));
    }
    if let Some(bf) = batch_file {
        let content = std::fs::read_to_string(&bf).map_err(|e| Error::Io(format!("{bf}: {e}")))?;
        for line in content.lines() {
            if !line.is_empty() {
                texts.push(line.to_string());
            }
        }
    }
    let has_vision_in = !images.is_empty() || !video_frames.is_empty();
    let has_audio_in = !audio_files.is_empty();
    let has_media = has_vision_in || has_audio_in;
    if texts.is_empty() && !has_media {
        return Err(Error::InvalidArgument(
            "provide at least one --text, --batch-file, --image, --video-frames, or --audio".into(),
        ));
    }
    if has_vision_in && mmproj.is_empty() {
        return Err(Error::InvalidArgument(NO_PROJECTOR.into()));
    }
    if has_audio_in && mmproj.is_empty() {
        return Err(Error::InvalidArgument("--audio needs an audio --mmproj".into()));
    }

    let path = Path::new(&path_str);
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let exec_mode = if exact { ExecMode::Exact } else { ExecMode::Fast };
    let t0 = Instant::now();

    let (video_bytes, video_frames) = video::read(&video_frames)?;
    let clip = video_bytes.as_ref().map(EncodedVideo::parse_buffer).transpose()?;
    let encoder = is_encoder_path(path);
    let preflight = clip.as_ref().map(|clip| {
        video::preflight(clip, path, encoder, &mmproj, allow_mmproj_mismatch, (img_min, img_max), (&texts, add_special))
    }).transpose()?;
    let classify = |hidden_size| {
        if let Some(classified) = preflight {
            return Ok(classified);
        }
        let meta = rustymetal::mmproj::read_model_metadata(path, hidden_size);
        rustymetal::mmproj::classify_and_validate_with_image_limits(
            &mmproj, &meta, allow_mmproj_mismatch, (img_min, img_max),
        )
    };
    let (arch_label, load_ms, embed_ms, rows, dim) = if encoder {
        let (mut model, tok) = EncoderModel::load_with_tokenizer(path, device)?;
        model.set_exec_mode(exec_mode);
        let mut vision_store = None;
        if !mmproj.is_empty() {
            let classified = classify(model.hidden_size())?;
            if let Some(vis) = classified.vision {
                if !matches!(model, EncoderModel::Bert(_)) {
                    return Err(Error::Unsupported(format!(
                        "--mmproj vision input is not supported on {} encoder models",
                        model.arch_name()
                    )));
                }
                vision_store = Some(rustymetal::vision::load_store_for_encoder(
                    &vis.path,
                    model.device(),
                    exec_mode,
                    (img_min, img_max),
                    model.hidden_size(),
                    &tok,
                )?);
            }
            if let Some(aud) = classified.audio {
                if !matches!(model, EncoderModel::Bert(_)) {
                    return Err(Error::Unsupported(format!(
                        "--mmproj audio input is not supported on {} encoder models",
                        model.arch_name()
                    )));
                }
                vision_store = Some(rustymetal::audio::load_store_for_encoder(
                    vision_store.as_ref(),
                    &aud.path,
                    model.device(),
                    exec_mode,
                    model.hidden_size(),
                    &tok,
                )?);
            }
        }
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let (rows, dim) = if has_media {
            let store = vision_store.as_deref().ok_or_else(|| {
                Error::InvalidArgument(if has_audio_in { "--audio needs an audio --mmproj" } else { NO_PROJECTOR }.into())
            })?;
            let (modality, prepared) = if has_audio_in {
                (Modality::Audio, prepare_cli_audio_items(store, &tok, &texts, &audio_files, model.max_seq_len(), add_special)?)
            } else if let Some(clip) = &clip {
                (Modality::Vision, video::prepare(store, &tok, &texts, clip, model.max_seq_len(), add_special)?)
            } else {
                (Modality::Vision, prepare_cli_media_items(store, &tok, &texts, &images, video_frames, model.max_seq_len(), add_special)?)
            };
            let mut out_rows = Vec::with_capacity(prepared.len());
            let mut out_dim = model.embedding_dim();
            for (toks, start, end, arr) in &prepared {
                let span = [MediaSpan { modality, start: *start, end: *end, embeds: arr }];
                let vec_arr = model.embed_inputs_embeds(toks, &span, pooling, dimensions, normalize)?;
                let shape = vec_arr.shape().to_vec();
                let vals = vec_arr.to_vec()?;
                if shape.len() == 1 {
                    out_dim = shape[0];
                    out_rows.push(vals);
                } else {
                    out_dim = shape[1];
                    out_rows.extend(vals.chunks_exact(out_dim).map(|c| c.to_vec()));
                }
            }
            (out_rows, out_dim)
        } else {
            let encoded = encode_texts(&tok, &texts, add_special)?;
            if encoded.len() == 1 {
                let arr = model.embed(&encoded[0], pooling, dimensions, normalize)?;
                let shape = arr.shape().to_vec();
                let vals = arr.to_vec()?;
                if shape.len() == 1 {
                    (vec![vals], shape[0])
                } else {
                    let d = shape[1];
                    (vals.chunks_exact(d).map(|c| c.to_vec()).collect(), d)
                }
            } else {
                let refs: Vec<&[u32]> = encoded.iter().map(Vec::as_slice).collect();
                let arr = model.embed_batch(&refs, pooling, dimensions, normalize)?;
                let d = arr.shape()[1];
                let vals = arr.to_vec()?;
                (vals.chunks_exact(d).map(|c| c.to_vec()).collect(), d)
            }
        };
        let embed_ms = t1.elapsed().as_secs_f64() * 1e3;
        (model.arch_name().to_string(), load_ms, embed_ms, rows, dim)
    } else {
        let (tok, mut model) = load_causal(path, device)?;
        model.exec_mode = exec_mode;
        if !mmproj.is_empty() {
            let classified = classify(model.config.hidden_size)?;
            if let Some(vis) = classified.vision {
                let _ = rustymetal::vision::attach(&mut model, &tok, &vis.path, exec_mode, (img_min, img_max))?;
            }
            if let Some(aud) = classified.audio {
                let _ = rustymetal::audio::attach(&mut model, &tok, &aud.path, exec_mode)?;
            }
        }
        let causal_pool = resolve_causal_pooling(pooling, model.pooling_type)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let opts = EmbedOptions { pooling: causal_pool, dimensions, normalize: normalize.unwrap_or(true) };
        let t1 = Instant::now();
        let rows = if has_media {
            let (modality, prepared) = if let Some(clip) = &clip {
                rustymetal::embed::check_causal_embed_inputs_supported(&model)?;
                let store = model.media.as_deref().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
                let max = rustymetal::embed::require_causal_multimodal_max_pos(model.max_position_embeddings)?;
                (Modality::Vision, video::prepare(store, &tok, &texts, clip, max, add_special)?)
            } else {
                prepare_causal_cli_media(&model, &tok, &texts, &images, video_frames, &audio_files, add_special)?
            };
            let mut out = Vec::with_capacity(prepared.len());
            for (toks, start, end, arr) in &prepared {
                let span = [MediaSpan { modality, start: *start, end: *end, embeds: arr }];
                out.push(embed_inputs_embeds(&model, toks, &span, opts)?);
            }
            out
        } else {
            let encoded = encode_texts(&tok, &texts, add_special)?;
            let mut out = Vec::with_capacity(encoded.len());
            for ids in &encoded {
                out.push(embed_tokens(&model, ids, opts)?);
            }
            out
        };
        let embed_ms = t1.elapsed().as_secs_f64() * 1e3;
        let dim = rows.first().map_or(model.config.hidden_size, Vec::len);
        ("causal".to_string(), load_ms, embed_ms, rows, dim)
    };

    eprintln!(
        "rustymetal embed: arch={arch_label} device={device:?} mode={exec_mode:?} inputs={} dim={dim} load={load_ms:.1}ms embed={embed_ms:.1}ms",
        rows.len(),
    );
    emit_output(&rows, dim, as_json);
    Ok(())
}

type PreparedCliMedia = (Vec<u32>, usize, usize, Array);

/// Enforce causal host admission, projector presence, and positive `max_position_embeddings`
/// strictly before reading any CLI `--image`, `--video-frames`, or `--audio` files from disk.
fn prepare_causal_cli_media(
    model: &LlamaModel,
    tok: &Tokenizer,
    texts: &[String],
    images: &[PathBuf],
    video_frames: Vec<StillFrame>,
    audio_files: &[PathBuf],
    add_special: bool,
) -> Result<(Modality, Vec<PreparedCliMedia>)> {
    rustymetal::embed::check_causal_embed_inputs_supported(model)?;
    let has_audio_in = !audio_files.is_empty();
    let store = model.media.as_deref().ok_or_else(|| {
        Error::InvalidArgument(if has_audio_in { "--audio needs an audio --mmproj" } else { NO_PROJECTOR }.into())
    })?;
    let max_seq = rustymetal::embed::require_causal_multimodal_max_pos(model.max_position_embeddings)?;
    if has_audio_in {
        Ok((Modality::Audio, prepare_cli_audio_items(store, tok, texts, audio_files, max_seq, add_special)?))
    } else {
        Ok((Modality::Vision, prepare_cli_media_items(store, tok, texts, images, video_frames, max_seq, add_special)?))
    }
}

/// Build `(expanded_tokens, span_start, span_end, projector_array)` for each `--image` or the
/// single `--video-frames` sequence. Validates frame and token budgets before decoding.
fn prepare_cli_media_items(
    store: &MediaStore,
    tok: &Tokenizer,
    texts: &[String],
    images: &[PathBuf],
    video_frames: Vec<StillFrame>,
    max_seq: usize,
    add_special: bool,
) -> Result<Vec<PreparedCliMedia>> {
    let cfg = store.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
    let is_video = !video_frames.is_empty();
    let groups = if is_video { 1 } else { images.len() };
    if !texts.is_empty() && texts.len() != 1 && texts.len() != groups {
        return Err(Error::InvalidArgument(format!(
            "got {} --text values for {groups} media inputs (pass 0, 1, or one per media item)",
            texts.len()
        )));
    }
    let images = if is_video { &[] } else { images };
    let items = images.iter().map(Some).chain(is_video.then_some(None));
    let mut video_frames = video_frames.into_iter();
    let mut out = Vec::with_capacity(groups);
    for (gi, image) in items.enumerate() {
        let blobs = if let Some(p) = image {
            vec![std::fs::read(p).map_err(|e| Error::Io(format!("{}: {e}", p.display())))?]
        } else {
            video_frames.by_ref().map(StillFrame::read).collect::<Result<Vec<_>>>()?
        };
        let mut frame_count = blobs.len();
        for b in &blobs {
            if is_video && image::detect(b) == Format::WebP {
                frame_count += image::info(b)?.frame_count - 1;
            }
        }
        if is_video && frame_count > MAX_VIDEO_FRAMES {
            return Err(Error::InvalidArgument(format!("video input has {frame_count} frames (at most {MAX_VIDEO_FRAMES})")));
        }
        let mut planned_total = 0usize;
        for b in &blobs {
            let n = if is_video { store.plan_frames(b, MAX_VIDEO_FRAMES)?.1 } else { store.plan(b)? };
            planned_total = planned_total
                .checked_add(n)
                .ok_or_else(|| Error::InvalidArgument("multimodal token count overflow".into()))?;
        }
        let prefix = texts.get(gi).or_else(|| texts.first()).map(String::as_str).unwrap_or("");
        let raw = vision_prompt(tok, cfg, prefix, add_special)?;
        let (tokens, spans) = expand_vision_placeholders(&raw, store.marker_ids(), &[planned_total], max_seq)?;
        let (start, end) = spans[0];
        let mut pending = Vec::with_capacity(frame_count);
        for b in &blobs {
            if is_video {
                pending.extend(store.prepare_frames(b, MAX_VIDEO_FRAMES)?.into_iter().map(|(p, _)| p));
            } else {
                pending.push(store.prepare(b)?.0);
            }
        }
        out.push((tokens, start, end, project_frames(store, pending)?));
    }
    Ok(out)
}

fn vision_prompt(tok: &Tokenizer, cfg: &rustymetal::vision::VisionConfig, prefix: &str, add_special: bool) -> Result<Vec<u32>> {
    let (_, pad, _) = cfg.kind.marker_parts();
    if prefix.contains(pad) {
        tok.encode(prefix, add_special)
    } else {
        tok.encode(&format!("{prefix}{}", cfg.kind.prompt_marker()), add_special)
    }
}

fn project_frames(store: &MediaStore, mut pending: Vec<PendingImage>) -> Result<Array> {
    for p in &mut pending {
        store.ensure(p)?;
    }
    let mut refs = Vec::new();
    refs.try_reserve_exact(pending.len()).map_err(|_| Error::Allocation { bytes: pending.len() * size_of::<&Array>() })?;
    for p in &pending {
        let e = p.entry.as_ref().ok_or_else(|| Error::Internal("missing MediaEntry after ensure".into()))?;
        refs.push(&e.embeds);
    }
    concat_frame_embeds(&refs)
}

/// Build `(expanded_tokens, span_start, span_end, projector_array)` for each `--audio` WAV file.
/// Validates `MediaStore::plan_audio` token budgets before decoding any PCM samples.
fn prepare_cli_audio_items(
    store: &MediaStore,
    tok: &Tokenizer,
    texts: &[String],
    audio_files: &[PathBuf],
    max_seq: usize,
    add_special: bool,
) -> Result<Vec<PreparedCliMedia>> {
    let (Some(marker), Some(pad_str), Some(aud_markers)) = (
        store.audio_prompt_marker(),
        store.audio_pad_str(),
        store.audio_marker_ids(),
    ) else {
        return Err(Error::InvalidArgument("--audio needs an audio --mmproj".into()));
    };
    if !texts.is_empty() && texts.len() != 1 && texts.len() != audio_files.len() {
        return Err(Error::InvalidArgument(format!(
            "got {} --text values for {} audio inputs (pass 0, 1, or one per audio clip)",
            texts.len(),
            audio_files.len()
        )));
    }
    let mut out = Vec::with_capacity(audio_files.len());
    for (ai, path) in audio_files.iter().enumerate() {
        let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let n_tokens = store.plan_audio(&bytes)?;
        let prefix = texts.get(ai).or_else(|| texts.first()).map(String::as_str).unwrap_or("");
        let prompt = if prefix.contains(pad_str) { prefix.to_string() } else { format!("{prefix}{marker}") };
        let raw = tok.encode(&prompt, add_special)?;
        let (tokens, spans) = expand_media_placeholders(&raw, None, Some(aud_markers), &[(Modality::Audio, n_tokens)], max_seq)?;
        let (_, start, end) = spans[0];
        let (mut p, _) = store.prepare_audio(&bytes)?;
        store.ensure_audio(&mut p)?;
        let e = p.entry.as_ref().ok_or_else(|| Error::Internal("missing MediaEntry after ensure_audio".into()))?;
        out.push((tokens, start, end, e.embeds.clone()));
    }
    Ok(out)
}

fn load_causal(path: &Path, device: Device) -> Result<(Tokenizer, LlamaModel)> {
    let is_gguf = path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let m = g.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual: false, skip_mtp: true })?;
        Ok((tok, m))
    } else {
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
        let m = LlamaModel::load(path, device)?;
        Ok((tok, m))
    }
}

fn resolve_causal_pooling(cli: Option<Pooling>, gguf_pt: Option<u32>) -> Result<EmbedPooling> {
    match cli {
        Some(Pooling::Last) => Ok(EmbedPooling::Last),
        Some(Pooling::Mean) => Ok(EmbedPooling::Mean),
        Some(other) => Err(Error::InvalidArgument(format!("unsupported pooling {other:?} for causal model (expected \"last\" or \"mean\")"))),
        None => match gguf_pt {
            Some(1) => Ok(EmbedPooling::Mean),
            Some(3) | None => Ok(EmbedPooling::Last),
            Some(other) => Err(Error::Unsupported(format!("causal model pooling_type = {other} is not supported (expected 1=mean or 3=last)"))),
        },
    }
}

fn encode_texts(tok: &Tokenizer, texts: &[String], add_special: bool) -> Result<Vec<Vec<u32>>> {
    let mut encoded = Vec::with_capacity(texts.len());
    for text in texts {
        let ids = tok.encode(text, add_special)?;
        if ids.is_empty() {
            return Err(Error::InvalidArgument(format!("input {text:?} encoded to 0 tokens")));
        }
        encoded.push(ids);
    }
    Ok(encoded)
}

fn emit_output(rows: &[Vec<f32>], dim: usize, as_json: bool) {
    if as_json {
        let mut out = String::from("[");
        for (ri, row) in rows.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            out.push('[');
            for (ci, &v) in row.iter().enumerate() {
                if ci > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{v}");
            }
            out.push(']');
        }
        out.push(']');
        println!("{out}");
    } else {
        for (ri, row) in rows.iter().enumerate() {
            let norm: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let preview: Vec<String> = row.iter().take(6).map(|v| format!("{v:.6}")).collect();
            println!(
                "[{ri}] dim={dim} l2={norm:.6} head=[{}{}]",
                preview.join(", "),
                if row.len() > 6 { ", ..." } else { "" }
            );
        }
    }
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

#[cfg(test)]
mod tests {
    use super::{prepare_causal_cli_media, prepare_cli_media_items};
    use rustymetal::nn::{Config, LlamaModel, Weights};
    use rustymetal::tokenizer::Tokenizer;
    use rustymetal::vision::media::MediaStore;
    use rustymetal::vision::preprocess::{Filter, SizeRule};
    use rustymetal::vision::{ProjectorKind, VisionConfig};
    use rustymetal::{Array, Device, Error, Result};
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn vision_config(projection_dim: usize) -> VisionConfig {
        VisionConfig {
            kind: ProjectorKind::Qwen3Vl, patch_size: 4, n_embd: 8, n_head: 2, n_ff: 16, n_layer: 1,
            eps: 1e-6, projection_dim, mean: [0.5; 3], std: [0.5; 3], n_merge: 2, rope_theta: 10_000.0,
            size: SizeRule { align: 8, min_pixels: 64, max_pixels: 4096, round_half_even: true },
            filter: Filter::Bicubic,
        }
    }

    #[test]
    fn cli_video_refuses_expanded_frame_budget_before_decode() -> Result<()> {
        let mut riff = b"RIFF\0\0\0\0WEBP".to_vec();
        let mut chunk = |id: &[u8; 4], data: &[u8]| {
            riff.extend_from_slice(id);
            riff.extend_from_slice(&(data.len() as u32).to_le_bytes());
            riff.extend_from_slice(data);
        };
        chunk(b"VP8X", &[2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        chunk(b"ANIM", &[0; 6]);
        let mut frame = vec![0; 16];
        // The VP8L header declares 1x1; the entropy stream is intentionally missing.
        frame.extend_from_slice(b"VP8L\x05\0\0\0\x2f\0\0\0\0\0");
        for _ in 0..17 {
            chunk(b"ANMF", &frame);
        }
        let riff_size = (riff.len() - 8) as u32;
        riff[4..8].copy_from_slice(&riff_size.to_le_bytes());
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| Error::Internal(e.to_string()))?.as_nanos();
        let dir = std::env::temp_dir().join(format!("rustymetal-cli-video-{}-{unique}", std::process::id()));
        std::fs::create_dir(&dir).map_err(|e| Error::Io(e.to_string()))?;
        let file = dir.join("frames.webp");
        std::fs::write(&file, riff).map_err(|e| Error::Io(e.to_string()))?;
        let json = rustymetal::json::parse(r###"{"version":"1.0","model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[UNK]":0}}}"###)?;
        let tok = Tokenizer::from_json(&json)?;
        let store = MediaStore::with_config(11, 1 << 20, vision_config(8));
        let (_, frames) = super::video::read(&[file.clone(), file.clone()])?;
        let result = prepare_cli_media_items(&store, &tok, &[], &[], frames, 64, true);
        std::fs::remove_file(&file).and_then(|()| std::fs::remove_dir(dir)).map_err(|e| Error::Io(e.to_string()))?;
        assert!(matches!(result, Err(Error::InvalidArgument(ref m)) if m == "video input has 34 frames (at most 32)"));
        Ok(())
    }

    #[test]
    fn causal_cli_media_refuses_none_and_zero_max_pos_before_file_read() -> Result<()> {
        let (v, d, inter) = (16usize, 8usize, 16usize);
        let mut map = HashMap::new();
        map.insert("model.embed_tokens.weight".into(), Array::from_slice(&vec![0.1f32; v * d], &[v, d], Device::Cpu)?);
        map.insert("model.norm.weight".into(), Array::from_slice(&vec![1.0f32; d], &[d], Device::Cpu)?);
        map.insert("model.layers.0.input_layernorm.weight".into(), Array::from_slice(&vec![1.0f32; d], &[d], Device::Cpu)?);
        map.insert("model.layers.0.post_attention_layernorm.weight".into(), Array::from_slice(&vec![1.0f32; d], &[d], Device::Cpu)?);
        for k in ["q", "k", "v", "o"] {
            map.insert(format!("model.layers.0.self_attn.{k}_proj.weight"), Array::from_slice(&vec![0.1f32; d * d], &[d, d], Device::Cpu)?);
        }
        map.insert("model.layers.0.mlp.gate_proj.weight".into(), Array::from_slice(&vec![0.1f32; inter * d], &[inter, d], Device::Cpu)?);
        map.insert("model.layers.0.mlp.up_proj.weight".into(), Array::from_slice(&vec![0.1f32; inter * d], &[inter, d], Device::Cpu)?);
        map.insert("model.layers.0.mlp.down_proj.weight".into(), Array::from_slice(&vec![0.1f32; d * inter], &[d, inter], Device::Cpu)?);
        let cfg = Config {
            hidden_size: d, num_layers: 1, num_heads: 2, num_kv_heads: 2, head_dim: 4,
            intermediate_size: inter, vocab_size: v, rms_norm_eps: 1e-6, rope_theta: 10_000.0,
            rope_scaling: rustymetal::rope::Scaling::None, tie_word_embeddings: Some(true),
            quantization: None, moe: None, hybrid: None, language_model_prefix: false,
            layer_attn: None, attn_temp_scale: None, sliding_window: None,
        };
        let mut model = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), Device::Cpu)?;
        model.media = Some(Arc::new(MediaStore::with_config(11, 1 << 20, vision_config(d))));
        let tok_json = br###"{"version":"1.0","model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[UNK]":0,"hello":1}}}"###;
        let tok = Tokenizer::from_json(&rustymetal::json::parse_bytes(tok_json)?)?;
        let missing_img = [PathBuf::from("/nonexistent/must_not_read_img.bmp")];
        let missing_aud = [PathBuf::from("/nonexistent/must_not_read_aud.wav")];
        let want = "multimodal causal embedding requires positive max_position_embeddings metadata";
        for max_pos in [None, Some(0)] {
            model.max_position_embeddings = max_pos;
            let err_img = prepare_causal_cli_media(&model, &tok, &[], &missing_img, Vec::new(), &[], true);
            assert!(matches!(err_img, Err(Error::InvalidArgument(ref m)) if m == want), "img {max_pos:?}: {err_img:?}");
            let err_aud = prepare_causal_cli_media(&model, &tok, &[], &[], Vec::new(), &missing_aud, true);
            assert!(matches!(err_aud, Err(Error::InvalidArgument(ref m)) if m == want), "aud {max_pos:?}: {err_aud:?}");
        }
        Ok(())
    }
}
