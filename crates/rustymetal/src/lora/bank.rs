//! Packed dense LoRA projections and sparse per-slot decode routing.

mod sequence;
pub(crate) use sequence::{INVALID_SEQUENCE_BANK, ROLES, SequenceBank, invalid as invalid_sequence_bank};

use super::{LoraAdapter, LoraLayer, Module};
use crate::array::Prim;
use crate::{Array, Device, Dtype, Error, Result};
use crate::eval::step_control::{
    MAX_GRAPH_SLOTS, MAX_LORA_BANK_HEADS, MAX_SLOT_LORA_HEADS, MODALITY_ALL, MODALITY_AUDIO,
    MODALITY_IMAGE, MODALITY_TEXT, SLOT_ACTIVE, SLOT_MODALITY_SHIFT, STEP_CONTROL_MAGIC,
    StepControlBlock, WSP_FLAG_ENABLE, WSP_FLAG_LOOP_ON,
};
use std::sync::Arc;

/// Which kind of turn can use a LoRA head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LoraModality {
    #[default]
    All,
    TextOnly,
    VisionOnly,
    AudioOnly,
}

impl LoraModality {
    pub const fn mask(self) -> u32 {
        match self {
            Self::All => MODALITY_ALL,
            Self::TextOnly => MODALITY_TEXT,
            Self::VisionOnly => MODALITY_IMAGE,
            Self::AudioOnly => MODALITY_AUDIO,
        }
    }
}

pub(crate) const NON_ADDITIVE: &str = "LoRA bank: DoRA, IA3 and modules_to_save are unsupported";
pub(crate) const TOO_MANY_HEADS: &str = "LoRA bank: at most 16 heads";
pub(crate) const NON_FINITE_SCALE: &str = "LoRA bank: effective scales must be finite";
const BF16_OVERFLOW: &str = "LoRA bank: BF16 packing overflowed finite weight";

/// Dense additive adapters packed by head and layer for reuse across decode steps.
pub struct LoraMoeBank {
    layers: Vec<[Option<PackedProjection>; Module::COUNT]>,
    max_rank: usize,
    max_scales: [f32; MAX_LORA_BANK_HEADS],
}

struct PackedProjection {
    a: Array,
    b: Array,
    params: Array,
    scales: [f32; MAX_LORA_BANK_HEADS],
    present_head_mask: u16,
}

impl LoraMoeBank {
    /// Pack `A[heads, max_rank, input]` and `B[heads, max_rank, output]` once.
    /// Each module pads ranks independently. A zero rank marks an absent target.
    pub fn pack(heads: &[&LoraAdapter], dtype: Dtype, device: Device) -> Result<Self> {
        Self::pack_slots(&heads.iter().copied().map(Some).collect::<Vec<_>>(), dtype, device)
    }

    #[doc(hidden)]
    pub fn pack_slots(heads: &[Option<&LoraAdapter>], dtype: Dtype, device: Device) -> Result<Self> {
        if heads.len() > MAX_LORA_BANK_HEADS {
            return Err(Error::InvalidArgument(TOO_MANY_HEADS.into()));
        }
        if heads.iter().flatten().any(|head| !head.is_additive()) {
            return Err(Error::Unsupported(NON_ADDITIVE.into()));
        }
        if !matches!(dtype, Dtype::F32 | Dtype::BF16) {
            return Err(Error::InvalidArgument("LoRA bank: weights must be f32 or bf16".into()));
        }
        let count = heads.iter().flatten().next().map_or(0, |head| head.layers.len());
        if heads.iter().flatten().any(|head| head.layers.len() != count) {
            return Err(Error::InvalidArgument("LoRA bank: adapters cover different layer counts".into()));
        }
        let mut max_rank = 0;
        let mut max_scales = [0.0f32; MAX_LORA_BANK_HEADS];
        let mut layers = Vec::with_capacity(count);
        for index in 0..count {
            let mut projections: [Option<PackedProjection>; Module::COUNT] = Default::default();
            for module in Module::ALL {
                let targets: Vec<_> = heads.iter().map(|head| head.and_then(|head| head.get(index, module))).collect();
                if let Some(projection) = PackedProjection::pack(&targets, dtype, device)? {
                    max_rank = max_rank.max(projection.a.shape()[1]);
                    for (max, scale) in max_scales.iter_mut().zip(projection.scales) {
                        *max = max.max(scale.abs());
                    }
                    projections[module.index()] = Some(projection);
                }
            }
            layers.push(projections);
        }
        Ok(Self { layers, max_rank, max_scales })
    }

    /// Bytes for shrink values and route records for the largest projection in a static arena.
    pub fn scratch_bytes(&self, bucket_slots: usize) -> Result<usize> {
        if !(1..=MAX_GRAPH_SLOTS).contains(&bucket_slots) || !bucket_slots.is_power_of_two() {
            return Err(Error::InvalidArgument("LoRA bank: expected a power-of-two slot bucket in 1..=16".into()));
        }
        Ok(bucket_slots * MAX_SLOT_LORA_HEADS * (self.max_rank + 4) * size_of::<f32>())
    }

    fn projection(&self, layer: usize, module: Module) -> Option<&PackedProjection> {
        self.layers.get(layer)?[module.index()].as_ref()
    }

    /// Stable hash of this bank's fixed dispatch topology (layer count, per-layer/module
    /// `present_head_mask`, `max_rank`, and weight dtypes) for `CaptureKey` invalidation.
    #[doc(hidden)]
    pub fn topology_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(self.layers.len() as u64);
        mix(self.max_rank as u64);
        for layer in &self.layers {
            for proj in layer {
                match proj {
                    Some(p) => {
                        mix(1);
                        mix(u64::from(p.present_head_mask));
                        mix(p.a.dtype() as u64);
                        mix(p.a.shape()[1] as u64);
                    }
                    None => mix(0),
                }
            }
        }
        h
    }
}

impl LoraAdapter {
    pub(crate) fn supports_dense_decode_bank(&self) -> bool {
        self.is_additive() && self.layers.iter().all(|layer| Module::ALL.iter().all(|&module| {
            layer[module.index()].as_ref().is_none_or(|projection| {
                projection.a.ndim() == 2 && matches!(
                    module, Module::Q | Module::K | Module::V | Module::O | Module::Gate | Module::Up | Module::Down
                )
            })
        }))
    }

    pub(crate) fn has_native_bf16_weights(&self) -> bool {
        self.layers.iter().flatten().flatten().all(|layer| {
            layer.a.dtype() == Dtype::BF16 && layer.b.dtype() == Dtype::BF16
        })
    }
}

fn pad(array: Array, axis: usize, extra: usize) -> Result<Array> {
    if extra == 0 {
        return Ok(array);
    }
    let mut shape = array.shape().to_vec();
    shape[axis] = extra;
    let zeros = Array::scalar(0.0, array.device())?
        .try_astype(array.dtype())?
        .try_broadcast_to(&shape)?;
    Array::try_concatenate(&[&array, &zeros], axis as isize)
}

impl PackedProjection {
    fn pack(targets: &[Option<&LoraLayer>], dtype: Dtype, device: Device) -> Result<Option<Self>> {
        let Some(first) = targets.iter().flatten().next() else { return Ok(None) };
        let [_, input] = *first.a.shape() else {
            return Err(Error::Unsupported("LoRA bank: packed expert projections require partitioning".into()));
        };
        let [output, _] = *first.b.shape() else {
            return Err(Error::InvalidArgument("LoRA bank: expected dense B weights".into()));
        };
        let mut ranks = [0u32; MAX_LORA_BANK_HEADS];
        let mut scales = [0.0f32; MAX_LORA_BANK_HEADS];
        let mut max_rank = 0;
        let mut present_head_mask = 0;
        for (head, layer) in targets.iter().enumerate().filter_map(|(i, layer)| layer.map(|l| (i, l))) {
            let [rank, k] = *layer.a.shape() else {
                return Err(Error::Unsupported("LoRA bank: packed expert projections require partitioning".into()));
            };
            if rank == 0 || input == 0 || output == 0 || k != input || layer.b.shape() != [output, rank] {
                return Err(Error::InvalidArgument("LoRA bank: incompatible projection dimensions or zero rank".into()));
            }
            if layer.a.device() != device || layer.b.device() != device {
                return Err(Error::InvalidArgument("LoRA bank: adapter device differs from bank device".into()));
            }
            if !layer.scale.is_finite() {
                return Err(Error::InvalidArgument(NON_FINITE_SCALE.into()));
            }
            ranks[head] = u32::try_from(rank).map_err(|_| Error::InvalidArgument("LoRA bank: rank exceeds u32".into()))?;
            scales[head] = layer.scale;
            if reference::ops::mul(layer.scale, 1.0) != 0.0 {
                present_head_mask |= 1 << head;
            }
            max_rank = max_rank.max(rank);
        }

        // The shader uses u32 offsets into each bank. Check before allocating.
        let stride = |width: usize| {
            max_rank.checked_mul(width)
                .filter(|&n| n.checked_mul(targets.len()).is_some_and(|total| u32::try_from(total).is_ok()))
                .map(|n| n as u32)
                .ok_or_else(|| Error::InvalidArgument("LoRA bank: projection offsets exceed u32".into()))
        };
        let (a_stride, b_stride) = (stride(input)?, stride(output)?);

        let zero = Array::scalar(0.0, device)?.try_astype(dtype)?;
        let mut a_heads = Vec::with_capacity(targets.len());
        let mut b_heads = Vec::with_capacity(targets.len());
        for (target, rank) in targets.iter().zip(ranks) {
            let (a, b) = match target {
                Some(layer) => (
                    pad(layer.a.try_astype(dtype)?, 0, max_rank - rank as usize)?,
                    pad(layer.b.try_t()?.try_astype(dtype)?, 0, max_rank - rank as usize)?,
                ),
                None => (zero.try_broadcast_to(&[max_rank, input])?, zero.try_broadcast_to(&[max_rank, output])?),
            };
            a_heads.push(a.try_reshape(&[1, max_rank, input])?);
            b_heads.push(b.try_reshape(&[1, max_rank, output])?);
        }
        let a_refs: Vec<_> = a_heads.iter().collect();
        let b_refs: Vec<_> = b_heads.iter().collect();
        let a = Array::try_concatenate(&a_refs, 0)?.try_contiguous()?;
        let b = Array::try_concatenate(&b_refs, 0)?.try_contiguous()?;
        crate::eval(&[&a, &b])?;
        if dtype == Dtype::BF16 {
            let mut chunk = [0u16; 4096];
            for weights in [&a, &b] {
                let storage = weights.storage().ok_or_else(|| Error::Internal("LoRA bank: missing packed weights".into()))?;
                for start in (0..weights.size()).step_by(chunk.len()) {
                    let count = (weights.size() - start).min(chunk.len());
                    let bits = &mut chunk[..count];
                    storage.buffer().read(weights.offset() + start, bits)?;
                    if bits.iter().any(|&bits| bits & 0x7f80 == 0x7f80) {
                        return Err(Error::InvalidArgument(BF16_OVERFLOW.into()));
                    }
                }
            }
        }

        // Each head has an absolute offset in A and B, its actual rank and its scale bits.
        let mut meta = [0; 4 * MAX_LORA_BANK_HEADS];
        for (i, entry) in meta.as_chunks_mut::<4>().0.iter_mut().enumerate().take(targets.len()) {
            let h = i as u32;
            entry.copy_from_slice(&[h * a_stride, h * b_stride, ranks[i], scales[i].to_bits()]);
        }
        let params = Array::from_indices(&meta, &[meta.len()], device)?;
        Ok(Some(Self { a, b, params, scales, present_head_mask }))
    }
}

/// One immutable routing snapshot shared by every projection in the step.
#[doc(hidden)]
pub struct LoraBankStep {
    bank: Arc<LoraMoeBank>,
    block: StepControlBlock,
    control: Array,
    active_head_mask: u16,
    max_active_weights: [f32; MAX_LORA_BANK_HEADS],
    /// When `true` (graph-capture mode), emit fixed bucket-width topology for every packed
    /// projection without per-tick routing elision; the GPU kernel masks inactive lanes, zero
    /// route scales, and modality mismatches dynamically from `d_scb`.
    capture_fixed_topology: bool,
}

impl LoraBankStep {
    #[doc(hidden)]
    pub fn new(bank: Arc<LoraMoeBank>, block: StepControlBlock, device: Device) -> Result<Self> {
        let (active_head_mask, max_active_weights) = Self::validate_block(&bank, &block)?;
        let bytes = block.to_bytes();
        let mut storage = crate::alloc::Storage::alloc(bytes.len())?;
        storage.write(0, &bytes)?;
        let control = Array::from_storage(Arc::new(storage), Dtype::U32, &[bytes.len() / 4], 0, device)?;
        Ok(Self {
            bank,
            block,
            control,
            active_head_mask,
            max_active_weights,
            capture_fixed_topology: false,
        })
    }

    /// Construct a `LoraBankStep` bound to a pre-allocated persistent arena `d_scb` `Array`
    /// (zero allocations during `CAPTURE_NO_ALLOC` graph capture/replay, fixed bucket topology).
    pub fn with_control_array(
        bank: Arc<LoraMoeBank>,
        block: StepControlBlock,
        control: Array,
    ) -> Result<Self> {
        let expected_words = size_of::<StepControlBlock>() / 4;
        if control.dtype() != Dtype::U32 || control.shape() != [expected_words] {
            return Err(Error::InvalidArgument(format!(
                "LoRA bank: control array must be U32[{expected_words}], got {:?}{:?}",
                control.dtype(),
                control.shape()
            )));
        }
        let (active_head_mask, max_active_weights) = Self::validate_block(&bank, &block)?;
        Ok(Self {
            bank,
            block,
            control,
            active_head_mask,
            max_active_weights,
            capture_fixed_topology: true,
        })
    }

    fn validate_block(
        bank: &LoraMoeBank,
        block: &StepControlBlock,
    ) -> Result<(u16, [f32; MAX_LORA_BANK_HEADS])> {
        if !(1..=MAX_GRAPH_SLOTS as u32).contains(&block.active_slots) {
            return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
        }
        if block.wsp_scales.iter().any(|gain| !gain.is_finite()) {
            return Err(Error::InvalidArgument(NON_FINITE_SCALE.into()));
        }
        let mut active_head_mask = 0;
        let mut max_active_weights = [0.0f32; MAX_LORA_BANK_HEADS];
        for (row, slot) in block.slots.iter().enumerate() {
            let modality = (slot.slot_flags >> SLOT_MODALITY_SHIFT) & MODALITY_ALL;
            for (&head, &scale) in slot.lora_head_idx.iter().zip(&slot.lora_head_scale) {
                if !scale.is_finite() {
                    return Err(Error::InvalidArgument(NON_FINITE_SCALE.into()));
                }
                let index = usize::from(head);
                if let Some(&alpha) = bank.max_scales.get(index) {
                    let mut effective = reference::ops::mul(alpha, scale);
                    let mut enabled = true;
                    if head == block.wsp_head_idx {
                        effective = reference::ops::mul(effective, block.wsp_scales[0]);
                        let flags = WSP_FLAG_ENABLE | WSP_FLAG_LOOP_ON;
                        enabled = block.wsp_flags & flags == flags;
                    }
                    if !effective.is_finite() {
                        return Err(Error::InvalidArgument(NON_FINITE_SCALE.into()));
                    }
                    if enabled && effective != 0.0 && row < block.active_slots as usize
                        && block.magic == STEP_CONTROL_MAGIC && slot.slot_flags & SLOT_ACTIVE != 0
                        && modality & block.head_modality_mask[index] != 0
                    {
                        active_head_mask |= 1 << index;
                        max_active_weights[index] = max_active_weights[index].max(scale.abs());
                    }
                }
            }
        }
        Ok((active_head_mask, max_active_weights))
    }

    fn projection(&self, layer: usize, module: Module) -> Option<&PackedProjection> {
        let projection = self.bank.projection(layer, module)?;
        if self.capture_fixed_topology {
            return (projection.present_head_mask != 0).then_some(projection);
        }
        let mut heads = projection.present_head_mask & self.active_head_mask;
        while heads != 0 {
            let head = heads.trailing_zeros() as usize;
            // A head active in another projection can still underflow at this layer's alpha.
            let mut scale = reference::ops::mul(projection.scales[head], self.max_active_weights[head]);
            if head == usize::from(self.block.wsp_head_idx) {
                scale = reference::ops::mul(scale, self.block.wsp_scales[0]);
            }
            if scale != 0.0 {
                return Some(projection);
            }
            heads &= heads - 1;
        }
        None
    }

    pub(crate) fn has(&self, layer: usize, module: Module) -> bool {
        self.projection(layer, module).is_some()
    }

    pub fn adapt(&self, layer: usize, module: Module, x: &Array, base: Array) -> Result<Array> {
        let Some(p) = self.projection(layer, module) else { return Ok(base) };
        let expected_rows = if self.capture_fixed_topology {
            self.block.bucket_slots as usize
        } else {
            self.block.active_slots as usize
        };
        if x.size() != expected_rows * p.a.shape()[2]
            || base.size() != expected_rows * p.b.shape()[2]
        {
            return Err(Error::Internal("LoRA bank: projection rows do not match the step".into()));
        }
        let shape = base.shape().to_vec();
        let device = base.device();
        let dtype = base.dtype();
        Array::op(
            Prim::LoraMoeBankAdd,
            dtype,
            shape,
            device,
            vec![
                base.try_contiguous()?, x.try_astype(Dtype::F32)?.try_contiguous()?,
                p.a.clone(), p.b.clone(), self.control.clone(), p.params.clone(),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use crate::eval::step_control::NO_LORA_HEAD;

    #[test]
    fn bank_refuses_bf16_packing_overflow_in_either_weight() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&path, Device::Cpu)?.load_model()?;
        for (a, b) in [(f32::MAX, 1.0), (1.0, -f32::MAX)] {
            let mut layer: [Option<LoraLayer>; Module::COUNT] = Default::default();
            layer[Module::Q.index()] = Some(LoraLayer::new(
                Array::from_slice(&[a], &[1, 1], Device::Cpu)?,
                Array::from_slice(&[b], &[1, 1], Device::Cpu)?,
                1.0,
            ));
            let head = LoraAdapter::from_lowrank_layers(&model, vec![layer]);
            assert!(matches!(
                LoraMoeBank::pack_slots(&[Some(&head)], Dtype::BF16, Device::Cpu),
                Err(Error::InvalidArgument(msg)) if msg == BF16_OVERFLOW
            ));
        }
        Ok(())
    }

    #[test]
    fn bank_step_refuses_empty_and_out_of_range_active_slots() -> Result<()> {
        let bank = Arc::new(LoraMoeBank::pack(&[], Dtype::F32, Device::Cpu)?);
        let mut block = StepControlBlock::new(1, 0)?;
        for rows in [0, 17] {
            block.active_slots = rows;
            assert!(matches!(
                LoraBankStep::new(Arc::clone(&bank), block, Device::Cpu),
                Err(Error::InvalidArgument(msg)) if msg == "step control: batch size must be in 1..=16"
            ));
        }
        Ok(())
    }

    #[test]
    fn bank_step_skips_projection_when_only_its_effective_scale_underflows() -> Result<()> {
        let weights = Array::from_slice(&[1.0], &[1, 1], Device::Cpu)?;
        let build = |scale| {
            let target = LoraLayer::new(weights.clone(), weights.clone(), scale);
            PackedProjection::pack(&[Some(&target)], Dtype::F32, Device::Cpu)
        };
        let mut layer: [Option<PackedProjection>; Module::COUNT] = Default::default();
        layer[Module::Q.index()] = build(1.0)?;
        layer[Module::Gate.index()] = build(f32::MIN_POSITIVE)?;
        let mut max_scales = [0.0; MAX_LORA_BANK_HEADS];
        max_scales[0] = 1.0;
        let bank = Arc::new(LoraMoeBank { layers: vec![layer], max_rank: 1, max_scales });
        let mut block = StepControlBlock::new(1, 0)?;
        block.head_modality_mask[0] = MODALITY_ALL;
        block.slots[0].set_lora_heads(&[(0, 0.5)])?;
        let step = LoraBankStep::new(bank, block, Device::Cpu)?;
        assert!(step.has(0, Module::Q));
        assert!(!step.has(0, Module::Gate));
        let base = Array::from_slice(&[-0.0], &[1, 1], Device::Cpu)?;
        assert_eq!(step.adapt(0, Module::Gate, &weights, base.clone())?.ptr_id(), base.ptr_id());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn packed(device: Device, dtype: Dtype) -> Result<Arc<LoraMoeBank>> {
        let a = LoraLayer::new(
            Array::from_slice(&[0.125, -0.25, 0.1873, 0.0625], &[2, 2], device)?,
            Array::from_slice(&[0.25, 0.1873, 0.5, -0.25, 0.125, 0.375], &[3, 2], device)?,
            0.5,
        );
        let b = LoraLayer::new(
            Array::from_slice(&[0.25, 0.5], &[1, 2], device)?,
            Array::from_slice(&[0.1873, 0.375, -0.125], &[3, 1], device)?,
            0.75,
        );
        let mut layer = core::array::from_fn(|_| None);
        layer[Module::Q.index()] = PackedProjection::pack(&[Some(&a), Some(&b), None], dtype, device)?;
        Ok(Arc::new(LoraMoeBank { layers: vec![layer], max_rank: 2, max_scales: core::array::from_fn(|i| [0.5, 0.75].get(i).copied().unwrap_or(0.0)) }))
    }

    #[cfg(target_os = "macos")]
    fn control() -> Result<StepControlBlock> {
        let mut step = StepControlBlock::new(7, 0)?;
        step.head_modality_mask[..3].copy_from_slice(&[MODALITY_TEXT, MODALITY_ALL, MODALITY_ALL]);
        step.wsp_head_idx = 1;
        step.slots[1].set_lora_heads(&[(0, -0.0)])?;
        step.slots[2].set_lora_heads(&[(1, 1.0)])?;
        step.slots[3].slot_flags = SLOT_ACTIVE | (MODALITY_IMAGE << SLOT_MODALITY_SHIFT);
        step.slots[3].set_lora_heads(&[(0, 1.0)])?;
        step.slots[4].set_lora_heads(&[(0, 0.8)])?;
        step.slots[5].set_lora_heads(&[(2, 1.0)])?;
        step.slots[6].slot_flags = 0;
        step.slots[6].set_lora_heads(&[(0, 1.0)])?;
        Ok(step)
    }

    #[cfg(target_os = "macos")]
    fn apply(step: StepControlBlock, device: Device, dtype: Dtype, values: &[f32]) -> Result<Array> {
        let rows = step.active_slots as usize;
        let step = LoraBankStep::new(packed(device, dtype)?, step, device)?;
        let x = Array::from_slice(&vec![0.625; rows * 2], &[1, rows, 2], device)?;
        let y = Array::from_slice(values, &[1, rows, 3], device)?;
        step.adapt(0, Module::Q, &x, y)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn bank_preserves_base_bits_for_each_bypass_on_metal() -> Result<()> {
        let lane = [f32::from_bits(0x8000_0000), f32::from_bits(3), f32::from_bits(0x7fc0_000d)];
        let mut values = lane.repeat(7);
        values[12..15].copy_from_slice(&[0.5, 0.75, 1.0]);
        let mut step = control()?;
        let narrow_lane = [0x8000u16, 3, 0x7e0d];
        let mut narrow_values = narrow_lane.repeat(7);
        narrow_values[12..15].fill(0x3c00);
        let x = Array::from_slice(&[0.625; 14], &[1, 7, 2], Device::Gpu)?;
        let bank = packed(Device::Gpu, Dtype::BF16)?;
        assert_eq!(bank.scratch_bytes(8)?, 768);

        for (flags, gain) in [(0, 1.0), (WSP_FLAG_ENABLE | WSP_FLAG_LOOP_ON, -0.0)] {
            step.wsp_flags = flags;
            step.wsp_scales[0] = gain;
            for dtype in [Dtype::F32, Dtype::BF16] {
                let bits = apply(step, Device::Gpu, dtype, &values)?.to_bits()?;
                for slot in [0, 1, 2, 3, 5, 6] {
                    assert_eq!(bits[slot * 3..slot * 3 + 3], lane.map(f32::to_bits), "slot {slot}");
                }
                assert_ne!(bits[12..15], [0.5f32, 0.75, 1.0].map(f32::to_bits));
            }
            let routed = LoraBankStep::new(Arc::clone(&bank), step, Device::Gpu)?;
            for dtype in [Dtype::F16, Dtype::BF16] {
                let base = Array::from_bits16(&narrow_values, &[1, 7, 3], dtype, Device::Gpu)?;
                let bits = routed.adapt(0, Module::Q, &x, base)?.to_bits()?;
                for slot in [0, 1, 2, 3, 5, 6] {
                    assert_eq!(bits[slot * 3..slot * 3 + 3], narrow_lane.map(u32::from), "{dtype:?} slot {slot}");
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn bank_f32_metal_matches_cpu_with_two_heads_and_wsp_gain() -> Result<()> {
        let mut step = control()?;
        step.wsp_flags = WSP_FLAG_ENABLE | WSP_FLAG_LOOP_ON;
        step.wsp_scales[0] = 0.5;
        step.slots[4].set_lora_heads(&[(0, 0.8), (1, -0.375)])?;
        let values = [0.5, 0.75, 1.0].repeat(7);
        for dtype in [Dtype::F32, Dtype::BF16] {
            let cpu = apply(step, Device::Cpu, dtype, &values)?.to_bits()?;
            let gpu = apply(step, Device::Gpu, dtype, &values)?.to_bits()?;
            assert_eq!(gpu, cpu, "{dtype:?}");
            assert_ne!(gpu[6..9], [0.5f32, 0.75, 1.0].map(f32::to_bits));
            let mut base_only = step;
            base_only.slots[4].lora_head_idx = [NO_LORA_HEAD; MAX_SLOT_LORA_HEADS];
            assert_ne!(apply(base_only, Device::Gpu, dtype, &values)?.to_bits()?[12..15], gpu[12..15]);
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn bank_simd_shrink_matches_cpu_with_strided_special_value_lanes() -> Result<()> {
        const ROWS: usize = 5;
        const SUBNORMAL: f32 = f32::from_bits(1);
        fn output(device: Device) -> Result<Vec<u32>> {
            let mut layer: [Option<PackedProjection>; Module::COUNT] = Default::default();
            let mut a = [1.0; 35];
            a[33] = f32::MAX;
            let a = Array::from_slice(&a, &[1, 35], device)?;
            let b = Array::from_slice(&[1.0], &[1, 1], device)?;
            let head = LoraLayer::new(a, b, 1.0);
            layer[Module::Q.index()] = PackedProjection::pack(&[Some(&head)], Dtype::F32, device)?;
            let mut max_scales = [0.0; MAX_LORA_BANK_HEADS];
            max_scales[0] = 1.0;
            let bank = Arc::new(LoraMoeBank { layers: vec![layer], max_rank: 1, max_scales });
            let mut control = StepControlBlock::new(ROWS, 0)?;
            control.head_modality_mask[0] = MODALITY_ALL;
            for slot in [0, 1, 2, 4] {
                control.slots[slot].set_lora_heads(&[(0, 1.0)])?;
            }
            let step = LoraBankStep::new(bank, control, device)?;
            let mut values = [0.0; 35 * ROWS];
            values[0] = 1e20;
            values[ROWS] = 1.0;
            values[2 * ROWS] = -1e20;
            values[32 * ROWS] = 4.0;
            values[1] = f32::from_bits(0x7fc0_0001);
            values[2] = f32::INFINITY;
            values[32 * ROWS + 2] = f32::NEG_INFINITY;
            values[3] = f32::INFINITY;
            values[33 * ROWS + 4] = SUBNORMAL;
            let x = Array::from_slice(&values, &[35, ROWS], device)?.try_t()?;
            let base = Array::from_slice(&[0.5, 0.5, 0.5, -0.0, 0.0], &[ROWS, 1], device)?;
            step.adapt(0, Module::Q, &x, base)?.to_bits()
        }
        assert!(reference::ops::ieee::fma(SUBNORMAL, f32::MAX, 0.0).is_normal());
        let bits = output(Device::Cpu)?;
        assert_eq!(bits, [1.5f32.to_bits(), 0x7fc0_0000, 0x7fc0_0000, (-0.0f32).to_bits(), 0]);
        assert_eq!(output(Device::Gpu)?, bits);
        Ok(())
    }

    #[test]
    fn bank_refuses_overfull_heads_rank_zero_and_non_finite_scale() -> Result<()> {
        assert!(matches!(
            LoraMoeBank::pack_slots(&[None; 17], Dtype::F32, Device::Cpu),
            Err(Error::InvalidArgument(msg)) if msg == TOO_MANY_HEADS
        ));
        let make = |rank: usize, scale| {
            Ok::<_, Error>(LoraLayer::new(
                Array::from_slice(&vec![1.0; rank * 2], &[rank, 2], Device::Cpu)?,
                Array::from_slice(&vec![1.0; rank * 2], &[2, rank], Device::Cpu)?,
                scale,
            ))
        };
        let empty = make(0, 1.0)?;
        assert!(matches!(
            PackedProjection::pack(&[Some(&empty)], Dtype::F32, Device::Cpu),
            Err(Error::InvalidArgument(msg)) if msg == "LoRA bank: incompatible projection dimensions or zero rank"
        ));
        let invalid = make(1, f32::INFINITY)?;
        assert!(matches!(
            PackedProjection::pack(&[Some(&invalid)], Dtype::F32, Device::Cpu),
            Err(Error::InvalidArgument(msg)) if msg == NON_FINITE_SCALE
        ));
        Ok(())
    }
}
