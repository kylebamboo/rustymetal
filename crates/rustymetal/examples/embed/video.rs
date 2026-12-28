use super::*;
use rustymetal::gguf::{Arch, Value, parse_header_from_file};
use rustymetal::json::{self, Json};
use rustymetal::nn::ArchId;
use rustymetal::video::{EncodedVideo, FrameInput, StillFrame, probe_frame_input};
use rustymetal::vision::ProjectorKind;

pub(super) fn read(paths: &[PathBuf]) -> Result<(Option<Vec<u8>>, Vec<StillFrame>)> {
    let mut frames = Vec::with_capacity(paths.len());
    for path in paths {
        match probe_frame_input(path)? {
            FrameInput::Still(frame) => frames.push(frame),
            FrameInput::Encoded(bytes) => {
                if paths.len() != 1 {
                    return Err(Error::InvalidArgument(
                        "video: encoded video cannot be combined with additional --video-frames entries".into(),
                    ));
                }
                return Ok((Some(bytes), frames));
            }
        }
    }
    Ok((None, frames))
}

pub(super) fn read_stills(frames: Vec<StillFrame>) -> Result<(Vec<Vec<u8>>, usize)> {
    let mut count = frames.len();
    let mut blobs = Vec::with_capacity(count);
    for frame in frames {
        let bytes = frame.read()?;
        if image::detect(&bytes) == Format::WebP {
            count += image::info(&bytes)?.frame_count - 1;
        }
        blobs.push(bytes);
    }
    Ok((blobs, count))
}

// Read model dimensions and tokenize using metadata only. The model load still owns the
// architecture-specific weight and tensor checks.
fn model_header(path: &Path, encoder: bool) -> Result<(usize, usize, Tokenizer)> {
    let seq = rustymetal::embed::require_causal_multimodal_max_pos;
    let unsupported_encoder = |arch: &str| {
        Error::Unsupported(format!(
            "--mmproj vision input is not supported on {arch} encoder models"
        ))
    };
    let unsupported_causal = || {
        Error::Unsupported(
            "hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1"
                .into(),
        )
    };
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
    {
        let g = parse_header_from_file(path)?;
        let name = g.get("general.architecture").and_then(Value::as_str);
        let (hidden, limit) = if encoder {
            let arch = name.unwrap_or("");
            if matches!(arch, "t5encoder" | "gemma-embedding") {
                return Err(unsupported_encoder(if arch == "t5encoder" {
                    "t5"
                } else {
                    "gemma-embedding"
                }));
            }
            let read = |suffix: &str| {
                let key = format!("{arch}.{suffix}");
                g.get(&key)
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| Error::Format(format!("GGUF encoder: missing {key}")))
            };
            let offset = if matches!(arch, "roberta" | "xlm-roberta") {
                g.get("tokenizer.ggml.padding_token_id")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(1) as usize
                    + 1
            } else {
                0
            };
            (
                read("embedding_length")?,
                read("context_length")?.saturating_sub(offset),
            )
        } else {
            let name = name.ok_or_else(|| {
                Error::Format("GGUF metadata: missing general.architecture".into())
            })?;
            let arch = Arch::check_supported(name)?;
            let kind = ArchId::from_tag(arch.name()).ok_or_else(|| {
                Error::Internal(format!("missing capability descriptor for {}", arch.name()))
            })?;
            rustymetal::embed::check_causal_embed_arch(kind)?;
            let hidden_key = format!("{name}.embedding_length");
            let hidden = g
                .get_usize(&hidden_key)?
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    Error::Format(format!("GGUF metadata: missing or zero {hidden_key}"))
                })?;
            (
                hidden,
                seq(g.get_usize(&format!("{name}.context_length"))?)?,
            )
        };
        return Ok((hidden, limit, Tokenizer::from_gguf_header(&g)?));
    }
    let cfg = path.join("config.json");
    let bytes = std::fs::read(&cfg).map_err(|e| Error::Io(format!("{}: {e}", cfg.display())))?;
    let root = json::parse_bytes(&bytes)?;
    let text = root.get("text_config");
    let kind = |value: &Json| {
        value
            .get("model_type")
            .and_then(Json::as_str)
            .map(str::to_owned)
    };
    let arch = kind(&root).unwrap_or_default();
    let (hidden, limit) = if encoder {
        if matches!(arch.as_str(), "t5" | "gemma3_text") {
            return Err(unsupported_encoder(if arch == "t5" {
                "t5"
            } else {
                "gemma-embedding"
            }));
        }
        let c = rustymetal::bert::BertConfig::from_json(&root)?;
        (
            c.hidden_size,
            c.max_position_embeddings.saturating_sub(c.pos_id_offset),
        )
    } else {
        if [Some(arch), text.and_then(kind)].iter().flatten().any(|s| {
            matches!(
                s.as_str(),
                "gemma4"
                    | "gemma4_text"
                    | "inkling2"
                    | "inkling2_loop"
                    | "inkling2_text"
                    | "inkling2_loop_text"
            )
        }) {
            return Err(unsupported_causal());
        }
        let c = rustymetal::nn::Config::from_json(&root)?;
        let limit = text
            .and_then(|t| t.get("max_position_embeddings"))
            .or_else(|| root.get("max_position_embeddings"))
            .and_then(Json::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        (c.hidden_size, seq(limit)?)
    };
    Ok((
        hidden,
        limit,
        Tokenizer::from_file(path.join("tokenizer.json"))?,
    ))
}

pub(super) fn preflight(
    clip: &EncodedVideo<'_>,
    model: &Path,
    encoder: bool,
    projectors: &[PathBuf],
    allow_mismatch: bool,
    limits: (Option<usize>, Option<usize>),
    prompt: (&[String], bool),
) -> Result<rustymetal::mmproj::ClassifiedMmproj> {
    // Preserve the missing-vision diagnostic even when a supplied projector is audio-only.
    let has_vision = projectors.iter().try_fold(false, |has, path| {
        rustymetal::mmproj::inspect_header(path).map(|info| has || info.has_vision)
    })?;
    if !has_vision {
        if limits.0.is_some() || limits.1.is_some() {
            return Err(Error::InvalidArgument(
                "--image-min-tokens / --image-max-tokens need a vision --mmproj".into(),
            ));
        }
        return Err(Error::Unsupported(NO_PROJECTOR.into()));
    }
    let (hidden, max_seq, tok) = model_header(model, encoder)?;
    let meta = rustymetal::mmproj::read_model_metadata(model, hidden);
    let classified = rustymetal::mmproj::classify_and_validate_with_image_limits(
        projectors,
        &meta,
        allow_mismatch,
        limits,
    )?;
    let vis = classified
        .vision
        .as_ref()
        .ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
    let store = rustymetal::vision::header_only_store(&vis.path, limits, &tok)?;
    let cfg = store
        .config()
        .ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
    if cfg.kind != ProjectorKind::Qwen3Vl {
        let message = if encoder {
            format!(
                "--mmproj: a {:?} projector is not supported on a bidirectional encoder model",
                cfg.kind
            )
        } else {
            format!(
                "--mmproj: a {:?} projector does not belong to this model architecture",
                cfg.kind
            )
        };
        return Err(Error::Unsupported(message));
    }
    plan_prompt(&store, &tok, prompt.0, clip, max_seq, prompt.1)?;
    Ok(classified)
}

fn plan_prompt(
    store: &MediaStore,
    tok: &Tokenizer,
    texts: &[String],
    clip: &EncodedVideo<'_>,
    max_seq: usize,
    add_special: bool,
) -> Result<(Vec<u32>, usize, usize)> {
    if texts.len() > 1 {
        return Err(Error::InvalidArgument(format!(
            "got {} --text values for 1 media inputs (pass 0, 1, or one per media item)",
            texts.len()
        )));
    }
    let cfg = store
        .config()
        .ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
    let prefix = texts.first().map_or("", String::as_str);
    let raw = super::vision_prompt(cfg, prefix, |text| {
        rustymetal::embed::encode_encoded_video_prompt(clip, tok, text, add_special)
    })?;
    rustymetal::embed::expand_encoded_video_prompt(store, clip, raw, max_seq)
}

pub(super) fn prepare(
    store: &MediaStore,
    tok: &Tokenizer,
    texts: &[String],
    clip: &EncodedVideo<'_>,
    max_seq: usize,
    add_special: bool,
) -> Result<Vec<PreparedCliMedia>> {
    let (tokens, start, end) = plan_prompt(store, tok, texts, clip, max_seq, add_special)?;
    let pending = store.prepare_encoded_video(clip, tokens.capacity())?;
    Ok(vec![(
        tokens,
        start,
        end,
        super::project_frames(store, pending)?,
    )])
}
