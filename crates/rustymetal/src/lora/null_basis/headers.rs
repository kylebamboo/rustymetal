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
            match Weights::discover_shards_bounded_with_reader(
                dir, 64 << 20, 4096, true, &mut |dir| {
                    std::fs::read_dir(dir).map(|r| r.map(|e| e.map(|e| e.path())))
                },
            ) {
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
        view.reject_hadamard_folded_weights()?;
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
        let (name, modules): (&str, &[Module]) = match m {
            Module::Q | Module::K | Module::V => {
                ("self_attn.qkv_proj", &[Module::Q, Module::K, Module::V])
            }
            Module::Gate | Module::Up if !m.is_moe_expert(&self.config, layer) => {
                ("mlp.gate_up_proj", &[Module::Gate, Module::Up])
            }
            _ => ("", &[]),
        };
        if !modules.is_empty()
            && let Some(fused) = self
                .shapes
                .get(&format!("model.layers.{layer}.{name}.weight"))
        {
            return self.fused_geometry(layer, m, name, modules, fused);
        }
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

    fn fused_geometry(
        &self,
        layer: usize,
        module: Module,
        name: &str,
        modules: &[Module],
        shape: &[usize],
    ) -> Option<(usize, usize, bool)> {
        let config = &self.config;
        let d = config.hidden_size;
        let [rows, fin] = shape else { return None };
        if matches!(module, Module::Q | Module::K | Module::V)
            && config
                .hybrid
                .as_ref()
                .is_some_and(|h| h.layer_output_gate(layer))
            || modules.iter().any(|m| {
                self.shapes
                    .contains_key(&format!("{}.weight", m.path_at(config, layer)))
            })
        {
            return None;
        }
        let canonical = format!("model.layers.{layer}.{name}");
        if let Some(scales) = self.shapes.get(&format!("{canonical}.scales")) {
            let [scale_rows, groups] = scales.as_slice() else {
                return None;
            };
            let module_path = if config.language_model_prefix {
                format!("model.language_model.layers.{layer}.{name}")
            } else {
                canonical
            };
            let (group, bits) = config.quantization.as_ref()?.for_module(&module_path)?;
            if scale_rows != rows
                || groups.checked_mul(group) != Some(d)
                || reference::quant::check(d, group, bits).is_err()
            {
                return None;
            }
            d.checked_mul(bits as usize)?;
            if *fin != reference::quant::words_per_row(d, bits) {
                return None;
            }
        } else if *fin != d {
            return None;
        }
        let q = || config.num_heads.checked_mul(config.head_dim);
        let kv = || config.num_kv_heads.checked_mul(config.head_dim);
        let (total, output) = match module {
            Module::Q => (q()?.checked_add(kv()?.checked_mul(2)?)?, q()?),
            Module::K | Module::V => (q()?.checked_add(kv()?.checked_mul(2)?)?, kv()?),
            _ => (
                config.intermediate_size.checked_mul(2)?,
                config.intermediate_size,
            ),
        };
        (*rows == total && output != 0).then_some((d, output, false))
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
