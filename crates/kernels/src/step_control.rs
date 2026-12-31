//! Fixed-layout host and shader metadata for a single decode step.

use crate::metal::{Error, Result};
use core::mem::{align_of, offset_of, size_of};

pub const MAX_GRAPH_SLOTS: usize = 16;
pub const MAX_SLOT_LORA_HEADS: usize = 4;
pub const MAX_LORA_BANK_HEADS: usize = 16;
pub const STEP_CONTROL_MAGIC: u32 = 0x5258_5343;
pub const NO_LORA_HEAD: u16 = u16::MAX;

pub const MODALITY_TEXT: u32 = 1 << 0;
pub const MODALITY_IMAGE: u32 = 1 << 1;
pub const MODALITY_AUDIO: u32 = 1 << 2;
pub const MODALITY_ALL: u32 = MODALITY_TEXT | MODALITY_IMAGE | MODALITY_AUDIO;
pub const SLOT_ACTIVE: u32 = 1;
pub const SLOT_MODALITY_SHIFT: u32 = 1;

pub const WSP_FLAG_ENABLE: u32 = 1 << 0;
pub const WSP_FLAG_LOOP_ON: u32 = 1 << 1;
pub const WSP_FLAG_CODA_ON: u32 = 1 << 2;
pub const WSP_FLAG_MTP_ON: u32 = 1 << 3;

/// The token, KV cursors, and sparse head routing for one logical slot.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlotControl {
    pub token_id: u32,
    pub position: u32,
    pub seq_len: u32,
    pub swa_write_row: u32,
    pub sealed_len: u32,
    pub tail_len: u32,
    pub paged_write_block: u32,
    pub paged_num_blocks: u32,
    pub attn_temp_scale: f32,
    /// Bit 0 marks an active slot. Bits 1 through 3 encode the modality.
    pub slot_flags: u32,
    pub lora_head_idx: [u16; MAX_SLOT_LORA_HEADS],
    pub lora_head_scale: [f32; MAX_SLOT_LORA_HEADS],
}

impl Default for SlotControl {
    fn default() -> Self {
        Self {
            token_id: 0,
            position: 0,
            seq_len: 1,
            swa_write_row: 0,
            sealed_len: 0,
            tail_len: 0,
            paged_write_block: 0,
            paged_num_blocks: 0,
            attn_temp_scale: 1.0,
            slot_flags: 0,
            lora_head_idx: [NO_LORA_HEAD; MAX_SLOT_LORA_HEADS],
            lora_head_scale: [0.0; MAX_SLOT_LORA_HEADS],
        }
    }
}

impl SlotControl {
    /// Replace this slot's routes after checking the entire input.
    pub fn set_lora_heads(&mut self, heads: &[(u16, f32)]) -> Result<()> {
        if heads.len() > MAX_SLOT_LORA_HEADS {
            return Err(Error::InvalidArgument("step control: at most 4 LoRA heads per slot".into()));
        }
        let mut indices = [NO_LORA_HEAD; MAX_SLOT_LORA_HEADS];
        let mut scales = [0.0; MAX_SLOT_LORA_HEADS];
        for (route, &(head, scale)) in heads.iter().enumerate() {
            if usize::from(head) >= MAX_LORA_BANK_HEADS {
                return Err(Error::InvalidArgument("step control: LoRA head index must be below 16".into()));
            }
            if !scale.is_finite() {
                return Err(Error::InvalidArgument("step control: LoRA scales must be finite".into()));
            }
            indices[route] = head;
            scales[route] = scale;
        }
        self.lora_head_idx = indices;
        self.lora_head_scale = scales;
        Ok(())
    }
}

/// A 64-byte header, sixteen slot records, and a 64-byte modality table.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepControlBlock {
    pub magic: u32,
    pub step_epoch: u32,
    pub active_slots: u32,
    pub bucket_slots: u32,
    pub loop_depth: u32,
    pub max_vis_len: u32,
    pub dyadic_blocks: u32,
    pub dyadic_top_k: u32,
    pub wsp_flags: u32,
    pub wsp_scales: [f32; 3],
    pub wsp_head_idx: u16,
    pub _pad0: u16,
    pub ple_slot_idx: u32,
    pub _pad1: [u32; 2],
    pub slots: [SlotControl; MAX_GRAPH_SLOTS],
    pub head_modality_mask: [u32; MAX_LORA_BANK_HEADS],
}

impl StepControlBlock {
    /// Initialize an active batch and its padded power-of-two bucket.
    pub fn new(active_slots: usize, scratch_sink_block: u32) -> Result<Self> {
        if !(1..=MAX_GRAPH_SLOTS).contains(&active_slots) {
            return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
        }
        let mut slots = [SlotControl {
            paged_write_block: scratch_sink_block,
            ..SlotControl::default()
        }; MAX_GRAPH_SLOTS];
        for slot in &mut slots[..active_slots] {
            slot.slot_flags = SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT);
        }
        Ok(Self {
            magic: STEP_CONTROL_MAGIC,
            step_epoch: 0,
            active_slots: active_slots as u32,
            bucket_slots: active_slots.next_power_of_two() as u32,
            loop_depth: 0,
            max_vis_len: 1,
            dyadic_blocks: 0,
            dyadic_top_k: 0,
            wsp_flags: 0,
            wsp_scales: [0.0; 3],
            wsp_head_idx: NO_LORA_HEAD,
            _pad0: 0,
            ple_slot_idx: 0,
            _pad1: [0; 2],
            slots,
            head_modality_mask: [0; MAX_LORA_BANK_HEADS],
        })
    }

    /// Select the active 2-slot PLE device ring index (`0` or `1`).
    pub fn set_ple_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= 2 {
            return Err(Error::InvalidArgument("step control: ple_slot_idx must be 0 or 1".into()));
        }
        self.ple_slot_idx = slot as u32;
        Ok(())
    }
}

// Use only byte slices at the Metal Pod boundary. The explicit offsets also make
// serialization independent of host endianness and of Rust object representation.
fn put<const N: usize>(out: &mut [u8], offset: usize, value: [u8; N]) {
    out[offset..offset + N].copy_from_slice(&value);
}

fn get<const N: usize>(bytes: &[u8], offset: usize) -> [u8; N] {
    core::array::from_fn(|i| bytes[offset + i])
}

macro_rules! wire_fields {
    ($ty:ty, $size:literal; $($scalar:ident: $st:ty),*; $($array:ident: $at:ty),*) => {
        impl $ty {
            pub fn to_bytes(self) -> [u8; $size] {
                let mut bytes = [0; $size];
                $(put(&mut bytes, offset_of!($ty, $scalar), self.$scalar.to_le_bytes());)*
                $(for (i, value) in self.$array.iter().enumerate() {
                    put(&mut bytes, offset_of!($ty, $array) + i * size_of::<$at>(), value.to_le_bytes());
                })*
                bytes
            }

            pub fn from_bytes(bytes: &[u8; $size]) -> Self {
                Self {
                    $($scalar: <$st>::from_le_bytes(get(bytes, offset_of!($ty, $scalar))),)*
                    $($array: core::array::from_fn(|i| <$at>::from_le_bytes(
                        get(bytes, offset_of!($ty, $array) + i * size_of::<$at>())
                    )),)*
                }
            }
        }
    }
}

wire_fields!(SlotControl, 64;
    token_id: u32, position: u32, seq_len: u32, swa_write_row: u32, sealed_len: u32,
    tail_len: u32, paged_write_block: u32, paged_num_blocks: u32, attn_temp_scale: f32,
    slot_flags: u32;
    lora_head_idx: u16, lora_head_scale: f32
);

impl StepControlBlock {
    pub fn to_bytes(self) -> [u8; 1152] {
        let mut bytes = [0; 1152];
        put(&mut bytes, 0, self.magic.to_le_bytes());
        put(&mut bytes, 4, self.step_epoch.to_le_bytes());
        put(&mut bytes, 8, self.active_slots.to_le_bytes());
        put(&mut bytes, 12, self.bucket_slots.to_le_bytes());
        put(&mut bytes, 16, self.loop_depth.to_le_bytes());
        put(&mut bytes, 20, self.max_vis_len.to_le_bytes());
        put(&mut bytes, 24, self.dyadic_blocks.to_le_bytes());
        put(&mut bytes, 28, self.dyadic_top_k.to_le_bytes());
        put(&mut bytes, 32, self.wsp_flags.to_le_bytes());
        for (i, gain) in self.wsp_scales.iter().enumerate() {
            put(&mut bytes, 36 + 4 * i, gain.to_le_bytes());
        }
        put(&mut bytes, 48, self.wsp_head_idx.to_le_bytes());
        put(&mut bytes, 50, self._pad0.to_le_bytes());
        put(&mut bytes, 52, self.ple_slot_idx.to_le_bytes());
        for (i, value) in self._pad1.iter().enumerate() {
            put(&mut bytes, 56 + 4 * i, value.to_le_bytes());
        }
        for (i, slot) in self.slots.iter().enumerate() {
            put(&mut bytes, 64 + 64 * i, slot.to_bytes());
        }
        for (i, mask) in self.head_modality_mask.iter().enumerate() {
            put(&mut bytes, 1088 + 4 * i, mask.to_le_bytes());
        }
        bytes
    }

    pub fn from_bytes(bytes: &[u8; 1152]) -> Self {
        Self {
            magic: u32::from_le_bytes(get(bytes, 0)),
            step_epoch: u32::from_le_bytes(get(bytes, 4)),
            active_slots: u32::from_le_bytes(get(bytes, 8)),
            bucket_slots: u32::from_le_bytes(get(bytes, 12)),
            loop_depth: u32::from_le_bytes(get(bytes, 16)),
            max_vis_len: u32::from_le_bytes(get(bytes, 20)),
            dyadic_blocks: u32::from_le_bytes(get(bytes, 24)),
            dyadic_top_k: u32::from_le_bytes(get(bytes, 28)),
            wsp_flags: u32::from_le_bytes(get(bytes, 32)),
            wsp_scales: core::array::from_fn(|i| f32::from_le_bytes(get(bytes, 36 + 4 * i))),
            wsp_head_idx: u16::from_le_bytes(get(bytes, 48)),
            _pad0: u16::from_le_bytes(get(bytes, 50)),
            ple_slot_idx: u32::from_le_bytes(get(bytes, 52)),
            _pad1: core::array::from_fn(|i| u32::from_le_bytes(get(bytes, 56 + 4 * i))),
            slots: core::array::from_fn(|i| SlotControl::from_bytes(&get(bytes, 64 + 64 * i))),
            head_modality_mask: core::array::from_fn(|i| u32::from_le_bytes(get(bytes, 1088 + 4 * i))),
        }
    }
}

const _: () = {
    assert!(size_of::<SlotControl>() == 64);
    assert!(align_of::<SlotControl>() == 64);
    assert!(offset_of!(SlotControl, token_id) == 0);
    assert!(offset_of!(SlotControl, position) == 4);
    assert!(offset_of!(SlotControl, seq_len) == 8);
    assert!(offset_of!(SlotControl, swa_write_row) == 12);
    assert!(offset_of!(SlotControl, sealed_len) == 16);
    assert!(offset_of!(SlotControl, tail_len) == 20);
    assert!(offset_of!(SlotControl, paged_write_block) == 24);
    assert!(offset_of!(SlotControl, paged_num_blocks) == 28);
    assert!(offset_of!(SlotControl, attn_temp_scale) == 32);
    assert!(offset_of!(SlotControl, slot_flags) == 36);
    assert!(offset_of!(SlotControl, lora_head_idx) == 40);
    assert!(offset_of!(SlotControl, lora_head_scale) == 48);

    assert!(size_of::<StepControlBlock>() == 1152);
    assert!(align_of::<StepControlBlock>() == 64);
    assert!(offset_of!(StepControlBlock, magic) == 0);
    assert!(offset_of!(StepControlBlock, step_epoch) == 4);
    assert!(offset_of!(StepControlBlock, active_slots) == 8);
    assert!(offset_of!(StepControlBlock, bucket_slots) == 12);
    assert!(offset_of!(StepControlBlock, loop_depth) == 16);
    assert!(offset_of!(StepControlBlock, max_vis_len) == 20);
    assert!(offset_of!(StepControlBlock, dyadic_blocks) == 24);
    assert!(offset_of!(StepControlBlock, dyadic_top_k) == 28);
    assert!(offset_of!(StepControlBlock, wsp_flags) == 32);
    assert!(offset_of!(StepControlBlock, wsp_scales) == 36);
    assert!(offset_of!(StepControlBlock, wsp_head_idx) == 48);
    assert!(offset_of!(StepControlBlock, _pad0) == 50);
    assert!(offset_of!(StepControlBlock, ple_slot_idx) == 52);
    assert!(offset_of!(StepControlBlock, _pad1) == 56);
    assert!(offset_of!(StepControlBlock, slots) == 64);
    assert!(offset_of!(StepControlBlock, head_modality_mask) == 1088);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_magic_and_bucket_padding() -> Result<()> {
        let step = StepControlBlock::new(3, 29)?;
        assert_eq!(step.magic, 0x5258_5343);
        assert_eq!((step.active_slots, step.bucket_slots), (3, 4));
        assert_eq!(step.slots[2].slot_flags, SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT));
        assert_eq!(step.slots[3].slot_flags, 0);
        assert_eq!(step.slots[3].seq_len, 1);
        assert_eq!(step.slots[3].paged_write_block, 29);
        assert_eq!(step.slots[3].lora_head_idx, [NO_LORA_HEAD; 4]);
        assert_eq!(step.slots[3].lora_head_scale.map(f32::to_bits), [0; 4]);
        Ok(())
    }

    #[test]
    fn wire_round_trip_preserves_every_byte() -> Result<()> {
        let opaque = core::array::from_fn(|i| ((i * 137) ^ (i >> 4)) as u8);
        assert_eq!(StepControlBlock::from_bytes(&opaque).to_bytes(), opaque);

        let mut step = StepControlBlock::new(2, 17)?;
        step.set_ple_slot(1)?;
        step.slots[1].set_lora_heads(&[(15, -0.5)])?;
        step.head_modality_mask[15] = MODALITY_AUDIO;
        let wire = step.to_bytes();
        assert_eq!(&wire[..4], &[0x43, 0x53, 0x58, 0x52]);
        assert_eq!(&wire[52..56], &1u32.to_le_bytes());
        assert_eq!(&wire[128 + 40..128 + 42], &15u16.to_le_bytes());
        assert_eq!(&wire[128 + 48..128 + 52], &(-0.5f32).to_le_bytes());
        assert_eq!(&wire[1148..], &MODALITY_AUDIO.to_le_bytes());
        assert_eq!(StepControlBlock::from_bytes(&wire), step);
        Ok(())
    }

    #[test]
    fn ple_slot_idx_bounds_and_wire_offset() -> Result<()> {
        let mut step = StepControlBlock::new(1, 0)?;
        assert_eq!(step.ple_slot_idx, 0);
        assert_eq!(&step.to_bytes()[52..56], &0u32.to_le_bytes());

        step.set_ple_slot(1)?;
        assert_eq!(step.ple_slot_idx, 1);
        assert_eq!(&step.to_bytes()[52..56], &1u32.to_le_bytes());

        for bad in [2, 3, usize::MAX] {
            assert!(matches!(
                step.set_ple_slot(bad),
                Err(Error::InvalidArgument(msg)) if msg == "step control: ple_slot_idx must be 0 or 1"
            ));
            assert_eq!(step.ple_slot_idx, 1, "rejected set_ple_slot must not mutate state");
        }

        step.set_ple_slot(0)?;
        assert_eq!(step.ple_slot_idx, 0);
        assert_eq!(&step.to_bytes()[52..56], &0u32.to_le_bytes());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn shader_layout_compiles() -> Result<()> {
        let source = concat!(
            "#include <metal_stdlib>\nusing namespace metal;\n",
            include_str!("msl/fast/step_control.h"),
            "\nkernel void step_control_probe(constant StepControlBlock& step [[buffer(0)]],",
            " device uint* out [[buffer(1)]]) { out[0] = step.magic; }\n",
        );
        let device = crate::metal::Device::system_default()?;
        let library = device.new_library_with_source(source, &crate::metal::CompileOptions::bit_exact()?)?;
        library.function("step_control_probe")?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn lora_moe_pipelines_have_no_register_spills() -> Result<()> {
        let ctx = crate::Context::new()?;
        let library = ctx.compile_domain_for("t1_lora_moe_shrink_f32")?;
        let mut spills = Vec::new();
        for name in [
            "t1_lora_moe_shrink_f32", "t1_lora_moe_shrink_bf16",
            "t1_lora_moe_expand_add_f32", "t1_lora_moe_expand_add_bf16",
        ] {
            let flags = ctx.device.compute_pipeline_spill_flags(&library.function(name)?)?;
            if flags.register_spill || flags.thread_invariant_register_spill {
                spills.push((name, flags));
            }
        }
        assert!(spills.is_empty(), "{spills:?}");
        Ok(())
    }

    #[test]
    fn rejects_invalid_batch_sizes() {
        for batch in [0, 17] {
            assert!(matches!(
                StepControlBlock::new(batch, 0),
                Err(Error::InvalidArgument(msg)) if msg == "step control: batch size must be in 1..=16"
            ));
        }
    }

    #[test]
    fn routing_refusals_preserve_previous_routes() -> Result<()> {
        let mut slot = SlotControl::default();
        slot.set_lora_heads(&[(15, 0.5), (0, -0.0)])?;
        let previous = slot;
        for (heads, message) in [
            (&[(0, 1.0); 5][..], "step control: at most 4 LoRA heads per slot"),
            (&[(16, 1.0)][..], "step control: LoRA head index must be below 16"),
            (&[(0, f32::INFINITY)][..], "step control: LoRA scales must be finite"),
            (&[(0, f32::NAN)][..], "step control: LoRA scales must be finite"),
        ] {
            assert!(matches!(slot.set_lora_heads(heads), Err(Error::InvalidArgument(msg)) if msg == message));
            assert_eq!(slot.lora_head_idx, previous.lora_head_idx);
            assert_eq!(slot.lora_head_scale.map(f32::to_bits), previous.lora_head_scale.map(f32::to_bits));
        }
        slot.set_lora_heads(&[])?;
        assert_eq!(slot.lora_head_idx, [NO_LORA_HEAD; 4]);
        Ok(())
    }
}
