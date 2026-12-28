//! Header-only repeatable `--mmproj` classifier and structural/metadata validator.
//!
//! Classifies one or more GGUF multimodal projector files (`--mmproj <vision> --mmproj <audio>`,
//! or a combined omni projector declaring both `clip.has_vision_encoder` and
//! `clip.has_audio_encoder`) without mapping or allocating tensor payloads.
//!
//! Structural mismatches (`general.architecture != "clip"`, neither encoder declared, duplicate
//! modality, unsupported projector type, `projection_dim != hidden_size`, `prism.hadamard.*`,
//! `--image-min-tokens > --image-max-tokens`, `--image-max-tokens > 8192`) are hard errors and
//! are never overridable. Task-coupled metadata `(family, tier, task)` tag mismatches fail closed
//! by default and may be overridden only via `--allow-mmproj-mismatch` (with a pinned stderr
//! warning).

use crate::gguf::{Value, parse_header_from_file, validate_split_headers};
use crate::{Error, Result};
use std::path::{Path, PathBuf};

/// Hard upper bound on merged media tokens per image (`--image-max-tokens`).
pub const MAX_MEDIA_TOKENS: usize = 8192;

/// Supported vision `clip.vision.projector_type` / `clip.projector_type` tags.
pub const SUPPORTED_VISION_PROJECTORS: &[&str] = &[
    "qwen3vl_merger",
    "gemma4v",
    "muse-glimmer-1.5",
    "pixtral",
    "llama4",
];

/// Supported audio `clip.audio.projector_type` / `clip.projector_type` tags.
pub const SUPPORTED_AUDIO_PROJECTORS: &[&str] = &["qwen2.5o"];

/// Projector modality declared by an `--mmproj` GGUF file.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Modality {
    Vision,
    Audio,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Modality::Vision => "vision",
            Modality::Audio => "audio",
        }
    }
}

/// Header-only metadata extracted from one `--mmproj` GGUF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectorInfo {
    pub path: PathBuf,
    pub has_vision: bool,
    pub has_audio: bool,
    pub vision_projector_type: Option<String>,
    pub audio_projector_type: Option<String>,
    pub vision_projection_dim: Option<usize>,
    pub audio_projection_dim: Option<usize>,
    pub basename: Option<String>,
    pub name: Option<String>,
}

impl ProjectorInfo {
    pub fn display_name(&self) -> &str {
        self.basename
            .as_deref()
            .or(self.name.as_deref())
            .unwrap_or("")
    }
}

/// Model metadata compared against attached `--mmproj` files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelMetadata {
    pub basename: Option<String>,
    pub name: Option<String>,
    pub hidden_size: usize,
}

impl ModelMetadata {
    pub fn display_name(&self) -> &str {
        self.basename
            .as_deref()
            .or(self.name.as_deref())
            .unwrap_or("")
    }
}

/// Parsed `(family, tier, task)` identity tags from `general.basename` / `general.name`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetadataTags {
    pub family: Option<String>,
    pub tier: Option<String>,
    pub task: Option<String>,
}

impl MetadataTags {
    pub fn is_empty(&self) -> bool {
        self.family.is_none() && self.tier.is_none() && self.task.is_none()
    }
}

/// Validated projector assignment for a model (at most one vision and one audio projector).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassifiedMmproj {
    pub vision: Option<ProjectorInfo>,
    pub audio: Option<ProjectorInfo>,
    pub files: Vec<PathBuf>,
    pub warnings: Vec<String>,
}

impl ClassifiedMmproj {
    /// Number of active modalities (`0`, `1`, or `2`).
    pub fn modality_count(&self) -> usize {
        usize::from(self.vision.is_some()) + usize::from(self.audio.is_some())
    }
}

/// Validate `--image-min-tokens` / `--image-max-tokens` CLI or JSON bounds (fail closed).
pub fn validate_image_token_limits(
    min_tokens: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<()> {
    if let Some(min) = min_tokens
        && min == 0
    {
        return Err(Error::InvalidArgument(
            "--image-min-tokens must be >= 1".into(),
        ));
    }
    if let Some(max) = max_tokens {
        if max == 0 {
            return Err(Error::InvalidArgument(
                "--image-max-tokens must be >= 1".into(),
            ));
        }
        if max > MAX_MEDIA_TOKENS {
            return Err(Error::InvalidArgument(format!(
                "--image-max-tokens ({max}) exceeds hard cap ({MAX_MEDIA_TOKENS})"
            )));
        }
    }
    if let Some(min) = min_tokens
        && min > MAX_MEDIA_TOKENS
    {
        return Err(Error::InvalidArgument(format!(
            "--image-min-tokens ({min}) exceeds hard cap ({MAX_MEDIA_TOKENS})"
        )));
    }
    if let (Some(min), Some(max)) = (min_tokens, max_tokens)
        && min > max
    {
        return Err(Error::InvalidArgument(format!(
            "--image-min-tokens ({min}) exceeds --image-max-tokens ({max})"
        )));
    }
    Ok(())
}

/// Read `general.basename` / `general.name` from a `.gguf` model header (or empty for non-GGUF).
pub fn read_model_metadata(model_path: &Path, hidden_size: usize) -> ModelMetadata {
    let is_gguf = model_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf
        && let Ok(g) = parse_header_from_file(model_path)
    {
        return ModelMetadata {
            basename: g.get("general.basename").and_then(Value::as_str).map(str::to_string),
            name: g.get("general.name").and_then(Value::as_str).map(str::to_string),
            hidden_size,
        };
    }
    ModelMetadata { basename: None, name: None, hidden_size }
}

/// Inspect one `--mmproj` GGUF header without mapping tensor payloads.
pub fn inspect_header(path: &Path) -> Result<ProjectorInfo> {
    let g = validate_split_headers(path)?;
    if g.get("prism.hadamard.version").is_some() {
        return Err(Error::Unsupported(
            "GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented".into(),
        ));
    }
    let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("");
    if arch != "clip" {
        return Err(Error::Format(format!(
            "mmproj: general.architecture is {arch:?}, expected \"clip\""
        )));
    }
    let has_vision = g.get("clip.has_vision_encoder").and_then(Value::as_bool).unwrap_or(false);
    let has_audio = g.get("clip.has_audio_encoder").and_then(Value::as_bool).unwrap_or(false);
    if !has_vision && !has_audio {
        return Err(Error::Format(
            "mmproj: neither clip.has_vision_encoder nor clip.has_audio_encoder is true".into(),
        ));
    }
    let single_modality = has_vision != has_audio;
    let flat_ptype = g.get("clip.projector_type").and_then(Value::as_str);

    let use_silu = g.get("clip.use_silu").and_then(Value::as_bool) == Some(true);
    let use_gelu = g.get("clip.use_gelu").and_then(Value::as_bool);
    let use_gelu_erf = g.get("clip.use_gelu_erf").and_then(Value::as_bool) == Some(true);

    let (vision_projector_type, vision_projection_dim) = if has_vision {
        let ptype = g
            .get("clip.vision.projector_type")
            .and_then(Value::as_str)
            .or(if single_modality { flat_ptype } else { None })
            .ok_or_else(|| Error::Format("mmproj: missing clip.vision.projector_type".into()))?;
        if !SUPPORTED_VISION_PROJECTORS.contains(&ptype) {
            return Err(Error::Unsupported(format!(
                "mmproj vision projector type {ptype:?} is not supported (supported: {})",
                SUPPORTED_VISION_PROJECTORS.join(", ")
            )));
        }
        if use_silu && matches!(ptype, "qwen3vl_merger" | "llama4") {
            return Err(Error::Unsupported(format!(
                "mmproj: clip.use_silu=true is not supported for {ptype}"
            )));
        }
        if use_gelu == Some(false) && !use_gelu_erf && matches!(ptype, "qwen3vl_merger" | "llama4") {
            return Err(Error::Unsupported(
                "mmproj: QuickGELU (clip.use_gelu=false) is not supported".into(),
            ));
        }
        let pdim = g
            .get("clip.vision.projection_dim")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| Error::Format("mmproj: missing or zero clip.vision.projection_dim".into()))?;
        (Some(ptype.to_string()), Some(pdim))
    } else {
        (None, None)
    };

    let (audio_projector_type, audio_projection_dim) = if has_audio {
        let ptype = g
            .get("clip.audio.projector_type")
            .and_then(Value::as_str)
            .or(if single_modality { flat_ptype } else { None })
            .ok_or_else(|| Error::Format("mmproj: missing clip.audio.projector_type".into()))?;
        if !SUPPORTED_AUDIO_PROJECTORS.contains(&ptype) {
            return Err(Error::Unsupported(format!(
                "mmproj audio projector type {ptype:?} is not supported (supported: {})",
                SUPPORTED_AUDIO_PROJECTORS.join(", ")
            )));
        }
        if use_silu && ptype == "qwen2.5o" {
            return Err(Error::Unsupported(format!(
                "mmproj: clip.use_silu=true is not supported for {ptype}"
            )));
        }
        if use_gelu == Some(false) && !use_gelu_erf && ptype == "qwen2.5o" {
            return Err(Error::Unsupported(
                "mmproj: QuickGELU (clip.use_gelu=false) is not supported".into(),
            ));
        }
        let pdim = g
            .get("clip.audio.projection_dim")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| Error::Format("mmproj: missing or zero clip.audio.projection_dim".into()))?;
        (Some(ptype.to_string()), Some(pdim))
    } else {
        (None, None)
    };

    Ok(ProjectorInfo {
        path: path.to_path_buf(),
        has_vision,
        has_audio,
        vision_projector_type,
        audio_projector_type,
        vision_projection_dim,
        audio_projection_dim,
        basename: g.get("general.basename").and_then(Value::as_str).map(str::to_string),
        name: g.get("general.name").and_then(Value::as_str).map(str::to_string),
    })
}

/// Extract `(family, tier, task)` tags from `general.basename` and/or `general.name`.
pub fn parse_metadata_tags(basename: Option<&str>, name: Option<&str>) -> MetadataTags {
    let mut tags = MetadataTags::default();
    for raw in [basename, name].into_iter().flatten() {
        let low = raw.to_ascii_lowercase();
        if tags.family.is_none() {
            if low.contains("v5.1-omni") || low.contains("v5.1_omni") {
                tags.family = Some("v5.1-omni".into());
            } else if low.contains("v5-omni") || low.contains("v5_omni") {
                tags.family = Some("v5-omni".into());
            }
        }
        if tags.task.is_none() {
            if low.contains("text-matching") || low.contains("text_matching") {
                tags.task = Some("text-matching".into());
            } else {
                for tok in low.split(|c: char| !c.is_ascii_alphanumeric()) {
                    match tok {
                        "retrieval" | "classification" | "clustering" => {
                            tags.task = Some(tok.to_string());
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }
        if tags.tier.is_none() {
            for tok in low.split(|c: char| !c.is_ascii_alphanumeric()) {
                match tok {
                    "nano" | "small" | "base" | "large" => {
                        tags.tier = Some(tok.to_string());
                        break;
                    }
                    _ => {}
                }
            }
        }
    }
    tags
}

fn check_metadata_triple(
    model: &ModelMetadata,
    proj: &ProjectorInfo,
    modality: Modality,
    allow_mismatch: bool,
    warnings: &mut Vec<String>,
) -> Result<()> {
    let m_tags = parse_metadata_tags(model.basename.as_deref(), model.name.as_deref());
    let p_tags = parse_metadata_tags(proj.basename.as_deref(), proj.name.as_deref());
    let mod_s = modality.as_str();
    if p_tags.is_empty() {
        let w = format!(
            "preflight: warning: {mod_s} --mmproj lacks task metadata (general.basename/name); skipping task-triple match check"
        );
        eprintln!("{w}");
        warnings.push(w);
        return Ok(());
    }
    if m_tags.is_empty() {
        return Ok(());
    }
    let mismatch = (m_tags.family.is_some() && p_tags.family.is_some() && m_tags.family != p_tags.family)
        || (m_tags.tier.is_some() && p_tags.tier.is_some() && m_tags.tier != p_tags.tier)
        || (m_tags.task.is_some() && p_tags.task.is_some() && m_tags.task != p_tags.task);
    if mismatch {
        let m_name = model.display_name();
        let p_name = proj.display_name();
        if allow_mismatch {
            let w = format!(
                "warning: --mmproj metadata mismatch overridden: model={m_name:?} {mod_s}={p_name:?}"
            );
            eprintln!("{w}");
            warnings.push(w);
        } else {
            return Err(Error::InvalidArgument(format!(
                "--mmproj: metadata mismatch between model {m_name:?} and {mod_s} projector {p_name:?} (pass --allow-mmproj-mismatch to override)"
            )));
        }
    }
    Ok(())
}

/// Classify and validate a repeatable list of `--mmproj` GGUF paths against `model`.
pub fn classify_and_validate(
    paths: &[PathBuf],
    model: &ModelMetadata,
    allow_mismatch: bool,
) -> Result<ClassifiedMmproj> {
    let mut out = ClassifiedMmproj {
        vision: None,
        audio: None,
        files: paths.to_vec(),
        warnings: Vec::new(),
    };
    for path in paths {
        let info = inspect_header(path)?;
        if info.has_vision {
            if let Some(prev) = &out.vision {
                return Err(Error::InvalidArgument(format!(
                    "--mmproj: duplicate vision projector ({:?} and {:?})",
                    prev.path, info.path
                )));
            }
            if let Some(pdim) = info.vision_projection_dim
                && pdim != model.hidden_size
            {
                return Err(Error::InvalidArgument(format!(
                    "--mmproj: vision projection_dim {pdim} != model hidden_size {}",
                    model.hidden_size
                )));
            }
            check_metadata_triple(model, &info, Modality::Vision, allow_mismatch, &mut out.warnings)?;
            out.vision = Some(info.clone());
        }
        if info.has_audio {
            if let Some(prev) = &out.audio {
                return Err(Error::InvalidArgument(format!(
                    "--mmproj: duplicate audio projector ({:?} and {:?})",
                    prev.path, info.path
                )));
            }
            if let Some(pdim) = info.audio_projection_dim
                && pdim != model.hidden_size
            {
                return Err(Error::InvalidArgument(format!(
                    "--mmproj: audio projection_dim {pdim} != model hidden_size {}",
                    model.hidden_size
                )));
            }
            check_metadata_triple(model, &info, Modality::Audio, allow_mismatch, &mut out.warnings)?;
            out.audio = Some(info);
        }
    }
    Ok(out)
}

/// Validate `--image-min-tokens` / `--image-max-tokens`, classify `--mmproj` files, and refuse
/// image token limits when no vision projector is present.
pub fn classify_and_validate_with_image_limits(
    paths: &[PathBuf],
    model: &ModelMetadata,
    allow_mismatch: bool,
    image_tokens: (Option<usize>, Option<usize>),
) -> Result<ClassifiedMmproj> {
    validate_image_token_limits(image_tokens.0, image_tokens.1)?;
    let classified = classify_and_validate(paths, model, allow_mismatch)?;
    if classified.vision.is_none() && (image_tokens.0.is_some() || image_tokens.1.is_some()) {
        return Err(Error::InvalidArgument(
            "--image-min-tokens / --image-max-tokens need a vision --mmproj".into(),
        ));
    }
    Ok(classified)
}

/// Append deterministic sorted `file_identity` entries for all attached `--mmproj` paths onto
/// a persistence `model_id` (`serve::slot_store`).
pub fn fold_mmproj_identities(model_id: &mut String, mmproj: &[PathBuf]) {
    let mut ids: Vec<String> = mmproj
        .iter()
        .map(|p| crate::filemap::file_identity(p))
        .collect();
    ids.sort();
    for id in ids {
        model_id.push_str("+mmproj:");
        model_id.push_str(&id);
    }
}
