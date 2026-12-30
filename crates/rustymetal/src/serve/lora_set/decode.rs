//! Route one Fast native decode batch without partitioning its base projections.

use super::*;
use crate::lora::{LoraBankGuard, LoraBankStep, override_lora_bank};
use crate::serve::radix::EngineSlot;
use crate::{Device, Dtype, ExecMode};
use crate::eval::step_control::{MAX_GRAPH_SLOTS, SLOT_ACTIVE, SLOT_MODALITY_SHIFT, StepControlBlock};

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
        let first = &slots[0].lora.key;
        let needs_routing = slots.iter().any(|slot| slot.lora.key != *first
            || slot.lora.key.lora.iter().any(|&(_, _, modality)| modality != LoraModality::All));
        Ok(needs_routing && slots.iter().all(|slot| {
            let key = &slot.lora.key;
            key.lowrank.is_none() && key.loop_depth.is_none()
                && slot.cache.as_contiguous().is_none_or(|cache|
                    !cache.is_sealed() && cache.ring_chunk_cap() != Some(0)
                )
                && key.entries().all(|(head, _)| self.entries().get(head).is_some_and(|entry|
                    entry.adapter.supports_dense_decode_bank()
                ))
        }))
    }

    pub(in crate::serve) fn packed_decode_guard<'model>(
        &self, model: &'model LlamaModel, slots: &[&EngineSlot], tokens: &[&[u32]],
        paged_block_size: Option<usize>,
    ) -> Result<LoraBankGuard<'model>> {
        let mut block = StepControlBlock::new(slots.len(), 0)?;
        for (index, (slot, input)) in slots.iter().zip(tokens).enumerate() {
            let control = &mut block.slots[index];
            control.token_id = input[0];
            let position = u32::try_from(slot.cache.len())
                .ok().filter(|&pos| pos < u32::MAX)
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
            let mut modality = 0;
            if let Some(active) = &slot.active {
                if !active.job.media.is_empty() { modality |= MODALITY_IMAGE; }
                if !active.job.audio.is_empty() { modality |= MODALITY_AUDIO; }
            }
            if let Some(admitted_modality) = slot.lora.key.turn_modality {
                modality = admitted_modality;
            } else if modality == 0 {
                modality = if slot.cache.as_contiguous().is_some_and(KvCache::has_media_rows) {
                    MODALITY_IMAGE | MODALITY_AUDIO
                } else {
                    MODALITY_TEXT
                };
            }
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
        let bank = if let Some(bank) = self.packed.get() {
            Arc::clone(bank)
        } else {
            let heads: Vec<_> = self.entries().iter().map(|entry|
                entry.adapter.supports_dense_decode_bank().then_some(entry.adapter.as_ref())
            ).collect();
            let bank = Arc::new(LoraMoeBank::pack_slots(&heads, Dtype::BF16, model.device)?);
            Arc::clone(self.packed.get_or_init(|| bank))
        };
        let step = LoraBankStep::new(bank, block, model.device)?;
        Ok(override_lora_bank(model, step))
    }
}
