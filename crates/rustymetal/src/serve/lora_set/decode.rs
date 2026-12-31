//! Route one Fast native decode batch without partitioning its base projections.

use super::*;
use crate::lora::{LoraBankGuard, LoraBankStep, Module, override_lora_bank};
use crate::nn::FeedForward;
use crate::serve::radix::EngineSlot;
use crate::{Device, Dtype, ExecMode};
use crate::eval::step_control::{MAX_GRAPH_SLOTS, SLOT_ACTIVE, SLOT_MODALITY_SHIFT, StepControlBlock};

fn slot_modality(slot: &EngineSlot) -> u32 {
    if let Some(modality) = slot.lora.key.turn_modality {
        return modality;
    }
    if let Some(active) = &slot.active {
        let mut modality = 0;
        if !active.job.media.is_empty() { modality |= MODALITY_IMAGE; }
        if !active.job.audio.is_empty() { modality |= MODALITY_AUDIO; }
        if modality != 0 {
            return modality;
        }
    }
    if slot.cache.as_contiguous().is_some_and(KvCache::has_media_rows) {
        MODALITY_IMAGE | MODALITY_AUDIO
    } else {
        MODALITY_TEXT
    }
}

impl LoraBank {
    /// Whether the native bridge can execute this batch with one packed adapter pass.
    pub(in crate::serve) fn can_pack_decode(
        &self, model: &LlamaModel, slots: &[&EngineSlot], tokens: &[&[u32]],
    ) -> Result<bool> {
        use crate::nn::{ArchId, NativeBatchKind};
        if slots.len() > MAX_GRAPH_SLOTS {
            return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
        }
        let native = match model.arch_id() {
            ArchId::Standard => model.arch_caps().depth.native_batch_decode == NativeBatchKind::GenericGqa,
            ArchId::Gemma4 => model.gemma4.as_ref().is_some_and(|g| !g.config.has_ple_or_kv_sharing()),
            _ => false,
        };
        if !native || model.exec_mode != ExecMode::Fast || model.device != Device::Gpu
            || model.steer.is_some() || model.active_adapter().is_some()
            || slots.len() < 2 || slots.len() != tokens.len()
            || tokens.iter().any(|t| t.len() != 1 || crate::vision::media::is_media(t[0]))
        {
            return Ok(false);
        }
        let needs_routing = slots.iter().any(|slot| !same_slot_lora(&slot.lora, &slots[0].lora));
        Ok(needs_routing && slots.iter().all(|slot| {
            let key = &slot.lora.key;
            key.lowrank.is_none() && key.loop_depth.is_none()
                && slot.cache.as_contiguous().is_none_or(|cache|
                    !cache.is_sealed() && cache.ring_chunk_cap() != Some(0)
                )
                && key.entries().all(|(head, _)| self.entries().get(head).is_some_and(|entry|
                    entry.supports_dense_decode_bank
                ))
        }) && !self.changes_gguf_activation(model, slots)?)
    }

    fn changes_gguf_activation(&self, model: &LlamaModel, slots: &[&EngineSlot]) -> Result<bool> {
        let mm = model.effective_matmul();
        if mm != crate::MatmulImpl::Fast {
            return Ok(false);
        }
        let mut groups: Vec<(&SlotLora, usize)> = Vec::new();
        for slot in slots {
            match groups.iter_mut().find(|(rep, _)| same_slot_lora(rep, &slot.lora)) {
                Some((_, rows)) => *rows += 1,
                None => groups.push((&slot.lora, 1)),
            }
        }
        let modules = [Module::Gate, Module::Up];
        for (layer, block) in model.layers.iter().enumerate() {
            let FeedForward::Dense(mlp) = &block.mlp else { continue };
            let schedule = |rows| mlp.gate_up.fast_gguf_act_schedule(rows, mm, model.device);
            let mut packed = schedule(slots.len())?;
            if packed.is_some() && slots.iter().any(|slot| {
                let modality = slot_modality(slot);
                slot.lora.key.lora.iter().any(|&(head, bits, scope)| {
                    scope.mask() & modality != 0
                        && self.entries().get(head as usize).is_some_and(|entry| modules.iter().any(|&m| {
                            entry.adapter.get(layer, m).is_some_and(|projection| {
                                reference::ops::mul(f32::from_bits(bits), projection.scale) != 0.0
                            })
                        }))
                })
            }) {
                packed = None;
            }
            for &(rep, rows) in &groups {
                let mut legacy = schedule(rows)?;
                // Legacy LoRA presence disables fusion even for zero-alpha layers.
                if legacy.is_some() && rep.adapter.as_ref().is_some_and(|adapter| {
                    modules.iter().any(|&m| adapter.get(layer, m).is_some())
                }) {
                    legacy = None;
                }
                if packed != legacy {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn decode_bank(&self, device: Device) -> Result<Arc<LoraMoeBank>> {
        if let Some(bank) = self.packed.get() {
            return Ok(Arc::clone(bank));
        }
        let heads: Vec<_> = self.entries().iter().map(|entry|
            entry.supports_dense_decode_bank.then_some(entry.adapter.as_ref())
        ).collect();
        let dtype = if heads.iter().flatten().all(|head| head.has_native_bf16_weights()) {
            Dtype::BF16
        } else {
            Dtype::F32
        };
        let bank = Arc::new(LoraMoeBank::pack_slots(&heads, dtype, device)?);
        let stored = self.packed.get_or_init(|| {
            self.generation.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            bank
        });
        Ok(Arc::clone(stored))
    }

    pub(in crate::serve) fn build_step_control_block(
        slots: &[&EngineSlot],
        tokens: &[&[u32]],
        paged_block_size: Option<usize>,
        scratch_sink_block: u32,
    ) -> Result<StepControlBlock> {
        let mut block = StepControlBlock::new(slots.len(), scratch_sink_block)?;
        for (index, (slot, input)) in slots.iter().zip(tokens).enumerate() {
            let control = &mut block.slots[index];
            control.token_id = input[0];
            let position = u32::try_from(slot.cache.len())
                .ok()
                .filter(|&pos| pos < u32::MAX)
                .ok_or_else(|| Error::InvalidArgument("step control: position exceeds u32".into()))?;
            control.position = position;
            control.seq_len = position + 1;
            block.max_vis_len = block.max_vis_len.max(control.seq_len);
            if let Some((page_size, sequence)) = paged_block_size.zip(slot.cache.as_paged()) {
                control.paged_num_blocks = (control.seq_len as usize).div_ceil(page_size) as u32;
                if let Some(&page) = sequence.blocks().get(position as usize / page_size) {
                    control.paged_write_block = page;
                }
            }
            let modality = slot_modality(slot);
            control.slot_flags = SLOT_ACTIVE | (modality << SLOT_MODALITY_SHIFT);
            let mut routes = Vec::with_capacity(slot.lora.key.lora.len());
            for &(head, bits, scope) in &slot.lora.key.lora {
                let mask = scope.mask();
                block.head_modality_mask[head as usize] |= mask;
                let scale = if modality & mask == 0 { 0.0 } else { f32::from_bits(bits) };
                routes.push((head as u16, scale));
            }
            control.set_lora_heads(&routes)?;
        }
        Ok(block)
    }

    pub(in crate::serve) fn bank_scratch_bytes_and_topology(
        &self,
        device: Device,
        bucket: usize,
    ) -> Result<(usize, u64)> {
        let bank = self.decode_bank(device)?;
        Ok((bank.scratch_bytes(bucket)?, bank.topology_hash()))
    }

    #[allow(dead_code)]
    pub(in crate::serve) fn packed_decode_guard_with_control<'model>(
        &self,
        model: &'model LlamaModel,
        block: StepControlBlock,
        control: crate::Array,
    ) -> Result<LoraBankGuard<'model>> {
        let step = LoraBankStep::with_control_array(self.decode_bank(model.device)?, block, control)?;
        Ok(override_lora_bank(model, step))
    }

    pub(in crate::serve) fn packed_decode_guard<'model>(
        &self,
        model: &'model LlamaModel,
        slots: &[&EngineSlot],
        tokens: &[&[u32]],
        paged_block_size: Option<usize>,
    ) -> Result<LoraBankGuard<'model>> {
        let block = Self::build_step_control_block(slots, tokens, paged_block_size, 0)?;
        let step = LoraBankStep::new(self.decode_bank(model.device)?, block, model.device)?;
        Ok(override_lora_bank(model, step))
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
