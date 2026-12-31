use super::{NullBasisHeaders, NullBasisMode};
use crate::lora::{LoraConfig, Module};
use crate::nn::{Config, LlamaModel, TrainingCheckpointSchedule};
use crate::steer::bank::{BankSnapshot, HookPoint};
use crate::{Error, Result};
use std::collections::BTreeMap;

pub(in crate::lora) fn residual_input(m: Module) -> bool {
    matches!(
        m,
        Module::Q
            | Module::K
            | Module::V
            | Module::Gate
            | Module::Up
            | Module::SharedGate
            | Module::SharedUp
            | Module::AttnGate
            | Module::InProjQkv
            | Module::InProjZ
            | Module::InProjB
            | Module::InProjA
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub layer: usize,
    pub module: Module,
    pub fin: usize,
    pub fout: usize,
    pub rank: usize,
    pub k: usize,
}

/// Resolved target geometry and proposed basis widths, without any device arrays.
pub struct NullBasisPlan {
    pub(super) slots: Vec<Slot>,
    pub(super) ranks: BTreeMap<usize, (usize, usize)>,
    pub(super) width: usize,
    pub(super) mode: NullBasisMode,
}

impl NullBasisPlan {
    pub fn from_headers(
        headers: &NullBasisHeaders,
        lora: &LoraConfig,
        bank: &BankSnapshot,
        id: u32,
        mode: NullBasisMode,
    ) -> Result<Self> {
        Self::from_geometry(&headers.config, lora, bank, id, mode, |i, m| {
            headers.geometry(i, m)
        })
    }

    /// Resolve targets on an already constructed model, including in-memory models.
    pub fn from_model(
        model: &LlamaModel,
        lora: &LoraConfig,
        bank: &BankSnapshot,
        id: u32,
        mode: NullBasisMode,
    ) -> Result<Self> {
        let config = model.adapter_config();
        Self::from_geometry(&config, lora, bank, id, mode, |i, m| {
            m.exists_for_model(model, i).then(|| {
                let (fin, fout) = m.dims_for_model(model, i);
                (fin, fout, m.is_moe_expert(&config, i))
            })
        })
    }

    fn from_geometry(
        config: &Config,
        lora: &LoraConfig,
        bank: &BankSnapshot,
        id: u32,
        mode: NullBasisMode,
        geometry: impl Fn(usize, Module) -> Option<(usize, usize, bool)>,
    ) -> Result<Self> {
        if bank.hook() != HookPoint::TrunkLayers {
            return Err(Error::InvalidArgument(
                "subspace bank hook_point must be trunk_layers".into(),
            ));
        }
        let width = config.hidden_size;
        let mut ranks = BTreeMap::new();
        for (layer, p) in bank.layer_ranks(id) {
            let k = match mode {
                NullBasisMode::Direct => p,
                NullBasisMode::Complement if p < width => width - p,
                NullBasisMode::Complement => return Err(bad_rank(layer, p, width)),
            };
            ranks.insert(layer, (p, k));
        }
        let slots = resolve(config, lora, &ranks, geometry)?;
        ranks.retain(|layer, _| slots.iter().any(|slot| slot.layer == *layer));
        Ok(Self {
            slots,
            ranks,
            width,
            mode,
        })
    }

    pub fn check_model_targets(&self, model: &LlamaModel, lora: &LoraConfig) -> Result<()> {
        let config = model.adapter_config();
        let actual = resolve(&config, lora, &self.ranks, |i, m| {
            m.exists_for_model(model, i).then(|| {
                let (fin, fout) = m.dims_for_model(model, i);
                (fin, fout, m.is_moe_expert(&config, i))
            })
        })?;
        if actual != self.slots {
            return Err(Error::InvalidArgument(
                "null-basis targets differ between model headers and loaded model".into(),
            ));
        }
        Ok(())
    }

    pub fn basis_bytes(&self) -> u64 {
        self.ranks
            .values()
            .map(|&(_, k)| matrix_bytes(self.width, k, 4))
            .fold(0, u64::saturating_add)
    }

    pub fn host_peak_bytes(&self, bank_bytes: usize) -> u64 {
        let scratch = self
            .ranks
            .values()
            .map(|&(p, k)| {
                let input = matrix_bytes(self.width, p, 32);
                let output = matrix_bytes(self.width, k, 24);
                input.saturating_add(output)
            })
            .max()
            .unwrap_or(0);
        (bank_bytes as u64)
            .saturating_add(self.basis_bytes())
            .saturating_add(scratch)
    }

    pub fn trainable_elements(&self) -> u64 {
        self.slots
            .iter()
            .map(|s| (s.rank as u64).saturating_mul((s.k as u64).saturating_add(s.fout as u64)))
            .fold(0, u64::saturating_add)
    }

    pub fn ema_footprint(&self) -> crate::lora::EmaMemoryFootprint {
        let specs: Vec<_> = self
            .slots
            .iter()
            .flat_map(|s| {
                [
                    (s.rank.saturating_mul(s.k), false),
                    (s.rank.saturating_mul(s.fout), false),
                ]
            })
            .collect();
        crate::lora::EmaMemoryFootprint::from_param_specs(&specs, false)
    }

    pub(in crate::lora) fn fold_scratch_bytes(&self, schedule: &TrainingCheckpointSchedule) -> u64 {
        let mut layers = vec![0u64; self.slots.last().map_or(0, |s| s.layer + 1)];
        let mut vjp = 0;
        for s in &self.slots {
            let fold = matrix_bytes(s.rank, s.fin, 4);
            layers[s.layer] = layers[s.layer].saturating_add(fold);
            vjp = vjp.max(fold);
        }
        fold_tape_bytes(&layers, schedule).saturating_add(vjp)
    }
}

fn matrix_bytes(rows: usize, cols: usize, elem_bytes: u64) -> u64 {
    (rows as u64)
        .saturating_mul(cols as u64)
        .saturating_mul(elem_bytes)
}

fn resolve(
    config: &Config,
    lora: &LoraConfig,
    ranks: &BTreeMap<usize, (usize, usize)>,
    geometry: impl Fn(usize, Module) -> Option<(usize, usize, bool)>,
) -> Result<Vec<Slot>> {
    if lora.use_dora || !lora.modules_to_save.is_empty() {
        return Err(Error::InvalidArgument(
            "NB-LoRA requires LoRA without DoRA or modules_to_save".into(),
        ));
    }
    if lora.routed_experts.is_some() {
        return Err(Error::Unsupported(
            "packed 3-D MoE expert targets are unsupported".into(),
        ));
    }
    let mut matched = Vec::new();
    for layer in 0..config.num_layers {
        for module in Module::ALL {
            if !lora.targets_at(config, layer, module) {
                continue;
            }
            if let Some((fin, fout, packed)) = geometry(layer, module) {
                if packed {
                    return Err(Error::Unsupported(
                        "packed 3-D MoE expert targets are unsupported".into(),
                    ));
                }
                let (rank, _) = lora.rank_alpha_at(config, layer, module);
                matched.push(Slot {
                    layer,
                    module,
                    fin,
                    fout,
                    rank,
                    k: 0,
                });
            } else if module.exists(config, layer) {
                let (fin, fout) = module.dims_at(config, layer);
                matched.push(Slot {
                    layer,
                    module,
                    fin,
                    fout,
                    rank: 0,
                    k: 0,
                });
            }
        }
    }
    if matched.is_empty() {
        return Err(Error::InvalidArgument(
            "no residual-input LoRA targets matched".into(),
        ));
    }
    for slot in &mut matched {
        let path = slot.module.path_at(config, slot.layer);
        let &(_, k) = ranks.get(&slot.layer)
            .filter(|_| residual_input(slot.module) && slot.fin == config.hidden_size && slot.rank != 0)
            .ok_or_else(|| Error::InvalidArgument(format!(
                "target {path} has no matching null-basis entry (residual-input trunk layers only in Slice 1)"
            )))?;
        slot.k = k;
    }
    lora.validate(config)?;
    Ok(matched)
}

pub(super) fn bad_rank(layer: usize, p: usize, d: usize) -> Error {
    Error::InvalidArgument(format!(
        "layer {layer} protected rank {p} leaves empty or rank-deficient null-space (hidden_size={d})"
    ))
}

pub(in crate::lora) fn fold_tape_bytes(
    layers: &[u64],
    schedule: &TrainingCheckpointSchedule,
) -> u64 {
    let sum = |chunk: &[u64]| chunk.iter().copied().fold(0, u64::saturating_add);
    match schedule {
        TrainingCheckpointSchedule::Interval(0) => sum(layers),
        TrainingCheckpointSchedule::Interval(n) => layers.chunks(*n).map(sum).max().unwrap_or(0),
        TrainingCheckpointSchedule::Mask(mask) => {
            let (mut live, mut replay) = (0u64, 0u64);
            for (i, &bytes) in layers.iter().enumerate() {
                if mask.get(i).copied().unwrap_or(false) {
                    replay = replay.max(bytes);
                } else {
                    live = live.saturating_add(bytes);
                }
            }
            live.saturating_add(replay)
        }
    }
}
