//! NB-LoRA model geometry and identity from bounded, unmapped headers.

use super::targets::NullBasisPlan;
use crate::gguf::{GgufHeaderPlan, projection_header_shapes};
use crate::lora::checkpoint::TrainerState;
use crate::lora::{LoraConfig, Module, PEFT_PREFIX};
use crate::nn::{BoundedShardsOutcome, Config, Weights};
use crate::preflight::autotune::headers::read_regular_bounded_optional;
use crate::safetensors::TensorInfo;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub struct NullBasisHeaders {
    pub config: Config,
    pub dense_safetensors: bool,
    shapes: BTreeMap<String, Vec<usize>>,
}

impl NullBasisHeaders {
    pub fn from_hf(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = read_regular_bounded_optional(&cfg_path, 16 << 20)?
            .ok_or_else(|| Error::Io(format!("{}: missing config.json", cfg_path.display())))?;
        let config = Config::from_json(&crate::json::parse_bytes(&raw)?)?;
        let shards =
            match Weights::discover_shards_bounded_with_reader(dir, 64 << 20, 4096, &mut |dir| {
                std::fs::read_dir(dir).map(|r| r.map(|e| e.map(|e| e.path())))
            }) {
                BoundedShardsOutcome::Complete(shards) if !shards.is_empty() => shards,
                BoundedShardsOutcome::Complete(_) => {
                    return Err(Error::Format(
                        "no safetensors weights in model directory".into(),
                    ));
                }
                BoundedShardsOutcome::Incomplete { reason, .. } => {
                    return Err(Error::Format(reason));
                }
            };
        let mut shapes = BTreeMap::new();
        let mut dense_safetensors = config.quantization.is_none();
        for shard in shards {
            let (_, tensors, _) = crate::safetensors::parse_header_from_file(&shard)?;
            for tensor in tensors {
                if !matches!(tensor.dtype.as_str(), "F32" | "F16" | "BF16")
                    && tensor.name.ends_with(".weight")
                {
                    dense_safetensors = false;
                }
                shapes.insert(
                    crate::lora::config::canonical_path(&tensor.name),
                    tensor.shape,
                );
            }
        }
        Ok(Self {
            config,
            dense_safetensors,
            shapes,
        })
    }

    pub fn from_gguf(plan: &GgufHeaderPlan) -> Result<Self> {
        let view = plan.metadata_view(crate::Device::Cpu);
        let metadata = view.model_config()?;
        let mut config = metadata.config;
        if let Some(nanbeige) = metadata.nanbeige {
            config.num_layers = nanbeige.phys_layers;
        }
        let shapes = projection_header_shapes(&view, metadata.arch, &config)?;
        Ok(Self {
            config,
            dense_safetensors: false,
            shapes,
        })
    }

    pub(super) fn geometry(&self, layer: usize, m: Module) -> Option<(usize, usize, bool)> {
        let path = format!("{}.weight", m.path_at(&self.config, layer));
        if let Some(shape) = self.shapes.get(&path) {
            return match shape.as_slice() {
                [fout, fin] if self.config.quantization.is_none() => Some((*fin, *fout, false)),
                [fout, _] => Some((m.dims_at(&self.config, layer).0, *fout, false)),
                [_, fout, fin] => Some((*fin, *fout, true)),
                _ => None,
            };
        }
        // Legacy expert tensors may be physically split; their logical slot is still packed.
        if m.is_moe_expert(&self.config, layer) {
            let (fin, fout) = m.dims_at(&self.config, layer);
            return Some((fin, fout, true));
        }
        None
    }

    pub fn check_folded_headers(
        &self,
        plan: &NullBasisPlan,
        lora: &LoraConfig,
        tensors: &[TensorInfo],
        state: &TrainerState,
    ) -> Result<()> {
        let prefix = if self.config.language_model_prefix {
            "model.language_model."
        } else {
            "model."
        };
        let mut shapes = BTreeMap::new();
        for tensor in tensors {
            let name = tensor
                .name
                .strip_prefix(PEFT_PREFIX)
                .unwrap_or(&tensor.name);
            shapes.insert(crate::lora::config::canonical_path(name), tensor);
        }
        if shapes.len() != plan.slots.len().saturating_mul(2)
            || shapes.len() != tensors.len()
            || lora.use_dora
            || !lora.modules_to_save.is_empty()
        {
            return Err(Error::Format(
                "invalid NB-LoRA checkpoint: unexpected folded PEFT tensor count".into(),
            ));
        }
        if state.params.len() != tensors.len()
            || state.peft_type != "LORA"
            || state.wsp_patch_digest.is_some()
        {
            return Err(Error::Format(
                "invalid NB-LoRA checkpoint: unexpected parameter manifest".into(),
            ));
        }
        let mut params = state.params.iter();
        for slot in &plan.slots {
            let path = slot.module.path_in(prefix, slot.layer);
            for (suffix, shape, master) in [
                ("A", [slot.rank, slot.fin], [slot.rank, slot.k]),
                ("B", [slot.fout, slot.rank], [slot.fout, slot.rank]),
            ] {
                let peft_name = format!("{path}.lora_{suffix}.weight");
                let name = crate::lora::config::canonical_path(&peft_name);
                let param_ok = params.next().is_some_and(|p| {
                    p.name.strip_prefix(PEFT_PREFIX) == Some(peft_name.as_str())
                        && p.dtype == "F32"
                        && p.saved_storage_dtype.is_none()
                        && p.shape == master
                });
                if !param_ok {
                    return Err(Error::Format(format!(
                        "invalid NB-LoRA checkpoint: unexpected master tensor {name}"
                    )));
                }
                if !shapes
                    .get(&name)
                    .is_some_and(|t| t.dtype == "F32" && t.shape == shape)
                {
                    return Err(Error::Format(format!(
                        "invalid NB-LoRA checkpoint: invalid folded PEFT tensor {name}"
                    )));
                }
            }
        }
        Ok(())
    }
}
