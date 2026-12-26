//! Load the compact decoder weights in a sidecar checkpoint.

use super::Linear;
use crate::gguf::{Gguf, Value};
use crate::json::Json;
use crate::{Array, Device, Dtype, Error, GgufFormat, Result};
use std::path::Path;

pub const DRAFT_HEAD_ARCH: &str = "rustymetal.draft_head";

/// Metadata fields shared by the safetensors and GGUF sidecar writers.
pub enum DraftField {
    Text(String),
    Size(usize),
}

/// Detached sidecar weights and metadata ready for serialization.
pub struct DraftCheckpoint {
    pub fields: Vec<(&'static str, DraftField)>,
    pub weights: Vec<(&'static str, Array)>,
    pub frequency_table: Vec<u8>,
}

pub(crate) enum DraftArtifact {
    Safe(Json, crate::safetensors::SafeTensors),
    Gguf(Gguf),
}

fn gguf_path(path: &Path) -> std::path::PathBuf {
    if path.is_dir() {
        path.join("model.gguf")
    } else {
        path.to_path_buf()
    }
}

impl DraftArtifact {
    pub(crate) fn string(&self, key: &str) -> Option<&str> {
        match self {
            Self::Safe(doc, _) => doc.get(key).and_then(Json::as_str),
            Self::Gguf(doc) => doc.get(key).and_then(Value::as_str),
        }
    }

    pub(crate) fn int(&self, key: &str) -> Option<usize> {
        usize::try_from(match self {
            Self::Safe(doc, _) => doc.get(key).and_then(Json::as_u64),
            Self::Gguf(doc) => doc.get(key).and_then(Value::as_u64),
        }?)
        .ok()
    }

    pub(crate) fn weight(&self, name: &str, shape: &[usize]) -> Result<Linear> {
        let dense = |w: Array| {
            if w.shape() != shape || !matches!(w.dtype(), Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                return Err(Error::Format(format!(
                    "draft head: invalid shape or dtype for {name}, expected {shape:?}"
                )));
            }
            Ok(Linear::Dense { w, bias: None })
        };
        match self {
            Self::Safe(_, weights) => dense(weights.get(name)?),
            Self::Gguf(gg) => {
                let info = gg
                    .info(name)
                    .ok_or_else(|| Error::Format(format!("draft head: missing tensor {name}")))?;
                if info.shape() != shape {
                    return Err(Error::Format(format!(
                        "draft head: invalid shape for {name}, expected {shape:?}"
                    )));
                }
                match GgufFormat::from_ggml_type(info.ty.id()) {
                    Some(fmt @ (GgufFormat::Q8_0 | GgufFormat::Q4K)) if shape.len() == 2 => {
                        Ok(Linear::Gguf {
                            w: gg.gguf_weight(name, fmt, shape)?,
                            bias: None,
                        })
                    }
                    _ => dense(gg.array(name)?),
                }
            }
        }
    }
}

impl DraftArtifact {
    /// On-disk weight payload used before the sidecar has been opened.
    pub(crate) fn artifact_bytes(path: &Path) -> Result<u64> {
        let weights = if path.is_dir() && path.join("config.json").is_file() {
            path.join("model.safetensors")
        } else {
            gguf_path(path)
        };
        std::fs::metadata(&weights)
            .map(|m| m.len())
            .map_err(|e| Error::Io(format!("read {}: {e}", weights.display())))
    }

    /// Check the architecture marker before handing a path to a full model loader.
    pub(crate) fn recognizes(path: &Path) -> Result<bool> {
        if path.is_dir() && path.join("config.json").is_file() {
            let p = path.join("config.json");
            let json = std::fs::read_to_string(&p)
                .map_err(|e| Error::Io(format!("read {}: {e}", p.display())))?;
            return Ok(crate::json::parse(&json)?
                .get("general.architecture")
                .and_then(Json::as_str)
                == Some(DRAFT_HEAD_ARCH));
        }
        let path = gguf_path(path);
        if !path.is_file() {
            return Ok(false);
        }
        let gg = Gguf::open_header_only(path, Device::Cpu)?;
        Ok(gg.get("general.architecture").and_then(Value::as_str) == Some(DRAFT_HEAD_ARCH))
    }

    pub(crate) fn open(path: &Path, device: Device) -> Result<Self> {
        let artifact = if path.is_dir() && path.join("config.json").is_file() {
            let doc = std::fs::read_to_string(path.join("config.json"))
                .map_err(|e| Error::Io(e.to_string()))?;
            Self::Safe(
                crate::json::parse(&doc)?,
                crate::safetensors::SafeTensors::open(path.join("model.safetensors"), device)?,
            )
        } else {
            let gguf = Gguf::open(gguf_path(path), device)?;
            gguf.reject_hadamard_folded_weights()?;
            Self::Gguf(gguf)
        };
        Ok(artifact)
    }
}

pub(crate) fn precheck_nemochonk_mtp_gguf(trunk_path: &Path, sidecar_path: &Path) -> Result<()> {
    crate::gguf::nemochonk_sidecar::precheck_gguf(trunk_path, sidecar_path)
}

pub(crate) fn attach_nemochonk_mtp_gguf(model: &mut super::LlamaModel, sidecar_path: &Path) -> Result<()> {
    crate::gguf::nemochonk_sidecar::attach_gguf(model, sidecar_path)
}
