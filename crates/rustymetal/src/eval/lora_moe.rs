//! Fast serving LoRA bank encoding and deterministic CPU twin.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::{Array, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::step_control::{
    MAX_GRAPH_SLOTS, MAX_SLOT_LORA_HEADS, MODALITY_ALL, SLOT_ACTIVE, SLOT_MODALITY_SHIFT,
    STEP_CONTROL_MAGIC, StepControlBlock, WSP_FLAG_ENABLE, WSP_FLAG_LOOP_ON,
};
use reference::linear_attention::{LANES, butterfly_sum};
use reference::ops::{add, fma, mul};
use std::sync::Arc;

pub(super) fn dimensions(node: &Array, a: &Array, b: &Array) -> (usize, usize, usize, usize) {
    let input = a.shape()[2];
    let output = b.shape()[2];
    (node.size() / output, input, output, a.shape()[1])
}

pub(super) struct Extents {
    pub(super) shrink_width: usize,
    pub(super) route_offset: usize,
    pub(super) scratch_bytes: usize,
}

pub(super) fn checked_extents(rows: usize, input: usize, output: usize, rank: usize) -> Result<Extents> {
    if !(1..=MAX_GRAPH_SLOTS).contains(&rows) {
        return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
    }
    let too_large = || Error::InvalidArgument("LoRA bank: projection too large".into());
    let checked = |n: Option<usize>| n.filter(|&x| u32::try_from(x).is_ok()).ok_or_else(too_large);
    checked(rows.checked_mul(input))?;
    checked(rows.checked_mul(output))?;
    // The last strided column can advance one more time before the loop exits.
    checked(input.checked_add(LANES - 1))?;
    let routes = checked(rows.checked_mul(MAX_SLOT_LORA_HEADS))?;
    let shrink_width = checked(LANES.checked_mul(rank))?;
    let hidden_words = checked(routes.checked_mul(rank))?;
    let route_offset = checked(hidden_words.checked_mul(size_of::<f32>()))?;
    let route_bytes = checked(routes.checked_mul(size_of::<[u32; 4]>()))?;
    let scratch_bytes = checked(route_offset.checked_add(route_bytes))?;
    Ok(Extents { shrink_width, route_offset, scratch_bytes })
}

pub(super) fn encode(
    ctx: &kernels::Context, enc: &NodeEncoder<'_>, node: &Array,
    inputs: &[Array], ins: &[Arc<Storage>], out: &Storage, scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (rows, input, output, rank) = dimensions(node, &inputs[2], &inputs[3]);
    let extents = checked_extents(rows, input, output, rank)?;
    let dtype = match node.dtype() {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::BF16 => 2,
        _ => return Err(Error::Internal("LoRA bank: expected floating output".into())),
    };
    let params = [input as u32, output as u32, rank as u32, inputs[2].shape()[0] as u32, dtype];
    let bytes: [u8; 20] = core::array::from_fn(|i| params[i / 4].to_le_bytes()[i % 4]);
    let hidden = match super::decode_arena::active_lora_scratch(extents.scratch_bytes) {
        Some(arena_scratch) => arena_scratch,
        None => Arc::new(Storage::alloc(extents.scratch_bytes)?),
    };
    let offset = |i: usize| inputs[i].offset() * inputs[i].dtype().size();

    let (shrink_name, expand_name) = match inputs[2].dtype() {
        Dtype::F32 => ("t1_lora_moe_shrink_f32", "t1_lora_moe_expand_add_f32"),
        Dtype::F16 => ("t1_lora_moe_shrink_f16", "t1_lora_moe_expand_add_f16"),
        Dtype::BF16 => ("t1_lora_moe_shrink_bf16", "t1_lora_moe_expand_add_bf16"),
        other => return Err(Error::Internal(format!("LoRA bank: unsupported weight dtype {other:?}"))),
    };
    let shrink = ctx.pipeline(shrink_name)?;
    let expand = ctx.pipeline(expand_name)?;
    enc.set_pipeline(&shrink);
    enc.set_buffer(0, ins[1].buffer(), offset(1));
    enc.set_buffer(1, ins[2].buffer(), offset(2));
    enc.set_buffer(2, ins[4].buffer(), offset(4));
    enc.set_buffer(3, ins[5].buffer(), offset(5));
    enc.set_buffer(4, hidden.buffer(), 0);
    enc.set_buffer(5, hidden.buffer(), extents.route_offset);
    enc.set_bytes(6, &bytes);
    enc.dispatch_threads(
        MTLSize::new(extents.shrink_width, MAX_SLOT_LORA_HEADS, rows),
        MTLSize::x(LANES),
    );

    enc.set_pipeline(&expand);
    enc.set_buffer(0, ins[3].buffer(), offset(3));
    enc.set_buffer(1, hidden.buffer(), 0);
    enc.set_buffer(2, hidden.buffer(), extents.route_offset);
    enc.set_buffer(3, ins[0].buffer(), offset(0));
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &bytes);
    enc.dispatch_threads(
        MTLSize::new(output, rows, 1),
        MTLSize::x(128),
    );
    scratch.push(hidden);
    Ok(2)
}

fn scale(step: &StepControlBlock, meta: &[u32], heads: usize, slot: usize, route: usize) -> f32 {
    let sc = &step.slots[slot];
    let head = usize::from(sc.lora_head_idx[route]);
    let modality = (sc.slot_flags >> SLOT_MODALITY_SHIFT) & MODALITY_ALL;
    let weight = sc.lora_head_scale[route];
    if sc.slot_flags & SLOT_ACTIVE == 0 || head >= heads || meta[head * 4 + 2] == 0
        || modality & step.head_modality_mask[head] == 0 || weight == 0.0
    {
        return 0.0;
    }
    let effective = mul(weight, f32::from_bits(meta[head * 4 + 3]));
    if sc.lora_head_idx[route] != step.wsp_head_idx {
        return effective;
    }
    let flags = WSP_FLAG_ENABLE | WSP_FLAG_LOOP_ON;
    if step.wsp_flags & flags != flags || step.wsp_scales[0] == 0.0 {
        return 0.0;
    }
    mul(effective, step.wsp_scales[0])
}

pub(super) fn reference(node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let (rows, input, output, rank_max) = dimensions(node, &inputs[2], &inputs[3]);
    checked_extents(rows, input, output, rank_max)?;
    let read = |i: usize| {
        let input = &inputs[i];
        ins[i].read_bits_range(input.dtype(), input.offset(), input.offset() + input.size())
    };
    let mut y = read(0)?;
    let x = read(1)?;
    let a = read(2)?;
    let b = read(3)?;
    let wire = read(4)?;
    let meta = read(5)?;
    let heads = inputs[2].shape()[0];
    let step = StepControlBlock::from_bytes(&core::array::from_fn(|i| wire[i / 4].to_le_bytes()[i % 4]));
    if step.magic != STEP_CONTROL_MAGIC {
        return Ok(y);
    }
    let dtype = inputs[2].dtype();
    for slot in 0..rows {
        let mut active = Vec::new();
        for route in 0..MAX_SLOT_LORA_HEADS {
            let gain = scale(&step, &meta, heads, slot, route);
            if gain == 0.0 {
                continue;
            }
            let head = step.slots[slot].lora_head_idx[route] as usize;
            let rank = meta[head * 4 + 2] as usize;
            let shrink: Vec<_> = (0..rank).map(|r| {
                let ai = meta[head * 4] as usize + r * input;
                let lanes = core::array::from_fn(|lane| {
                    (lane..input).step_by(LANES).fold(0.0, |h, col| {
                        fma(f32::from_bits(x[slot * input + col]), dtype.load(a[ai + col]), h)
                    })
                });
                butterfly_sum(lanes)
            }).collect();
            active.push((head, gain, shrink));
        }
        if active.is_empty() {
            continue;
        }
        for col in 0..output {
            let delta = active.iter().fold(0.0, |delta, (head, gain, shrink)| {
                let bi = meta[head * 4 + 1] as usize + col;
                let dot = shrink.iter().enumerate().fold(0.0, |acc, (rank, &value)| {
                    fma(value, dtype.load(b[bi + rank * output]), acc)
                });
                fma(*gain, dot, delta)
            });
            let j = slot * output + col;
            y[j] = node.dtype().store(add(node.dtype().load(y[j]), delta));
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_eval_refuses_invalid_rows_and_shader_extent_overflow() -> Result<()> {
        for rows in [0, MAX_GRAPH_SLOTS + 1] {
            assert!(matches!(
                checked_extents(rows, 1, 1, 1),
                Err(Error::InvalidArgument(msg)) if msg == "step control: batch size must be in 1..=16"
            ));
        }
        let limit = u32::MAX as usize;
        for (rows, input, output, rank) in [
            (2, limit / 2 + 1, 1, 1),
            (2, 1, limit / 2 + 1, 1),
            (1, limit, 1, 1),
            (1, 1, 1, limit / LANES + 1),
            (16, 1, 1, limit / (16 * MAX_SLOT_LORA_HEADS) + 1),
            (16, 1, 1, limit / (16 * MAX_SLOT_LORA_HEADS * size_of::<f32>())),
        ] {
            assert!(matches!(
                checked_extents(rows, input, output, rank),
                Err(Error::InvalidArgument(msg)) if msg == "LoRA bank: projection too large"
            ));
        }
        let valid = checked_extents(MAX_GRAPH_SLOTS, 32, 48, 3)?;
        assert_eq!(valid.shrink_width, 96);
        assert_eq!(valid.route_offset, 768);
        assert_eq!(valid.scratch_bytes, 1792);
        Ok(())
    }
}
