use super::*;
use rustymetal::gguf::{Arch, Gguf, Value};
use rustymetal::json::{self, Json};
use rustymetal::video::{EncodedVideo, read_video_candidate};
use rustymetal::vision::ProjectorKind;

pub(super) fn read(paths: &[PathBuf]) -> Result<Option<Vec<u8>>> {
    for path in paths {
        if let Some(bytes) = read_video_candidate(path)? {
            if paths.len() != 1 {
                return Err(Error::InvalidArgument(
                    "video: encoded video cannot be combined with additional --video-frames entries".into(),
                ));
            }
            return Ok(Some(bytes));
        }
    }
    Ok(None)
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
        let g = Gguf::open_header_only(path, Device::Cpu)?;
        let (hidden, limit) = if encoder {
            let arch = g
                .get("general.architecture")
                .and_then(Value::as_str)
                .unwrap_or("");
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
            let arch = g.check_arch()?;
            if matches!(
                arch,
                Arch::Qwen35
                    | Arch::Qwen35Moe
                    | Arch::Qwen4Exp
                    | Arch::Llama4
                    | Arch::Inkling2
                    | Arch::Inkling2Loop
                    | Arch::MuseGlimmer
                    | Arch::Gemma4
                    | Arch::DeepSeek2
                    | Arch::DeepSeek41
                    | Arch::Glm5Next
                    | Arch::KimiLinear
                    | Arch::GptOss
                    | Arch::NemotronH
                    | Arch::NemotronHMoe
                    | Arch::NemoChonk
            ) {
                return Err(unsupported_causal());
            }
            let c = g.model_config()?;
            (
                c.config.hidden_size,
                seq(c.context_length.and_then(|v| usize::try_from(v).ok()))?,
            )
        };
        return Ok((hidden, limit, Tokenizer::from_gguf(&g)?));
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
) -> Result<()> {
    // Preserve the missing-vision diagnostic even when a supplied projector is audio-only.
    let has_vision = projectors.iter().try_fold(false, |has, path| {
        rustymetal::mmproj::inspect_header(path).map(|info| has || info.has_vision)
    })?;
    if !has_vision {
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
    let (tokens, _, _) = plan_prompt(&store, &tok, prompt.0, clip, max_seq, prompt.1)?;
    store.plan_encoded_video(clip, tokens.len())?;
    Ok(())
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
    let planned = store.plan_encoded_video(clip, 0)?;
    let cfg = store
        .config()
        .ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
    let raw = super::vision_prompt(
        tok,
        cfg,
        texts.first().map_or("", String::as_str),
        add_special,
    )?;
    let (tokens, spans) =
        expand_vision_placeholders(&raw, store.marker_ids(), &[planned], max_seq)?;
    let (start, end) = spans[0];
    Ok((tokens, start, end))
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
    let pending = store.prepare_encoded_video(clip, tokens.len())?;
    Ok(vec![(
        tokens,
        start,
        end,
        super::project_frames(store, pending)?,
    )])
}
