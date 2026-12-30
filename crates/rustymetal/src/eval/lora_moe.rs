//! Fast serving LoRA bank encoding and deterministic CPU twin.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::{Array, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::step_control::{
    MAX_SLOT_LORA_HEADS, MODALITY_ALL, SLOT_ACTIVE, SLOT_MODALITY_SHIFT,
    STEP_CONTROL_MAGIC, StepControlBlock, WSP_FLAG_ENABLE, WSP_FLAG_LOOP_ON,
};
use reference::ops::{add, fma, mul};
use std::sync::Arc;

fn dimensions(node: &Array, a: &Array, b: &Array) -> (usize, usize, usize, usize) {
    let input = a.shape()[2];
    let output = b.shape()[1];
    (node.size() / output, input, output, a.shape()[1])
}

pub(super) fn encode(
    ctx: &kernels::Context, enc: &NodeEncoder<'_>, node: &Array,
    inputs: &[Array], ins: &[Arc<Storage>], out: &Storage, scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (rows, input, output, rank) = dimensions(node, &inputs[2], &inputs[3]);
    let dtype = match node.dtype() {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::BF16 => 2,
        _ => return Err(Error::Internal("LoRA bank: expected floating output".into())),
    };
    let cast = |n| u32::try_from(n).map_err(|_| Error::InvalidArgument("LoRA bank: projection too large".into()));
    let params = [
        cast(input)?, cast(output)?, cast(rank)?, cast(inputs[2].shape()[0])?,
        dtype, cast(output * node.dtype().size() / size_of::<u16>())?,
    ];
    let bytes: [u8; 24] = core::array::from_fn(|i| params[i / 4].to_le_bytes()[i % 4]);
    let routes = rows * MAX_SLOT_LORA_HEADS;
    let route_offset = routes * rank * size_of::<f32>();
    let hidden = Arc::new(Storage::alloc(route_offset + routes * size_of::<[u32; 4]>())?);
    let offset = |i: usize| inputs[i].offset() * inputs[i].dtype().size();

    let tag = inputs[2].dtype().name();
    let shrink = ctx.pipeline(&format!("t1_lora_moe_shrink_{tag}"))?;
    let expand = ctx.pipeline(&format!("t1_lora_moe_expand_add_{tag}"))?;
    enc.set_pipeline(&shrink);
    enc.set_buffer(0, ins[1].buffer(), offset(1));
    enc.set_buffer(1, ins[2].buffer(), offset(2));
    enc.set_buffer(2, ins[4].buffer(), offset(4));
    enc.set_buffer(3, ins[5].buffer(), offset(5));
    enc.set_buffer(4, hidden.buffer(), 0);
    enc.set_buffer(5, hidden.buffer(), route_offset);
    enc.set_bytes(6, &bytes);
    enc.set_buffer(7, ins[0].buffer(), offset(0));
    enc.set_buffer(8, out.buffer(), 0);
    enc.dispatch_threads(
        MTLSize::new(rank, MAX_SLOT_LORA_HEADS, rows),
        MTLSize::x(32),
    );

    enc.set_pipeline(&expand);
    enc.set_buffer(0, ins[3].buffer(), offset(3));
    enc.set_buffer(1, hidden.buffer(), 0);
    enc.set_buffer(2, hidden.buffer(), route_offset);
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &bytes);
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
    let (rows, input, output, rank_max) = dimensions(node, &inputs[2], &inputs[3]);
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
                (0..input).fold(0.0, |h, col| {
                    fma(f32::from_bits(x[slot * input + col]), dtype.load(a[ai + col]), h)
                })
            }).collect();
            active.push((head, gain, shrink));
        }
        if active.is_empty() {
            continue;
        }
        for col in 0..output {
            let delta = active.iter().fold(0.0, |delta, (head, gain, shrink)| {
                let bi = meta[head * 4 + 1] as usize + col * rank_max;
                let dot = shrink.iter().enumerate().fold(0.0, |acc, (rank, &value)| {
                    fma(value, dtype.load(b[bi + rank]), acc)
                });
                fma(*gain, dot, delta)
            });
            let j = slot * output + col;
            y[j] = node.dtype().store(add(node.dtype().load(y[j]), delta));
        }
    }
    Ok(y)
}
