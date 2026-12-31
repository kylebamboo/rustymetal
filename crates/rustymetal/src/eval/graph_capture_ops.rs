//! True zero-allocation Phase A / Phase B graph capture encoding (`PreparedCaptureOp`).
//!
//! - **Phase A (outside `CaptureGuard` and `CAPTURE_NO_ALLOC`):** resolves every
//!   `Arc<ComputePipeline>`, validates layouts and extents, pre-allocates any non-recyclable
//!   scratch (`LoraMoeBankAdd` / 2-stage `Argmax`), serializes inline parameter structs into
//!   fixed-size `[u8; 256]` arrays, and explicitly fails closed with `Error::Unsupported` for any
//!   unsupported primitive (zero silent wildcards).
//! - **Phase B (inside `CaptureGuard` + `CAPTURE_NO_ALLOC`):** iterates `&[PreparedCaptureOp]`
//!   emitting `set_pipeline` / `set_buffer` / `set_bytes` / `set_value` / `dispatch_*` with zero
//!   `format!`, zero `String`, zero `Context::pipeline` lookups, and zero heap allocations.

use super::NodeEncoder;
use super::decode_arena::DecodeArena;
use super::params::{binary_kernel, dims_u32, strides_i64, unary_kernel};
use crate::alloc::Storage;
use crate::array::{Array, Prim, ReduceOp};
use crate::layout::{broadcast_strides, row_of};
use crate::{Dtype, Error, Result};
use kernels::metal::{ComputePipeline, MTLSize};
use kernels::step_control::MAX_SLOT_LORA_HEADS;
use kernels::{Layout1, Layout2, Layout3, MAX_DIMS, THREADGROUP};
use reference::linear_attention::LANES;
use std::sync::Arc;

/// Maximum inline parameter byte width (`Layout3::MSL_SIZE == 256`).
pub(crate) const MAX_CAPTURE_INLINE_BYTES: usize = Layout3::MSL_SIZE;
/// Maximum buffer slots bound by a single supported capture dispatch (`LoraMoeBankAdd` shrink = 6).
pub(crate) const MAX_CAPTURE_BUFFERS: usize = 6;
/// Maximum scalar values bound by a single supported capture dispatch (`RmsNorm` = 5).
pub(crate) const MAX_CAPTURE_SCALARS: usize = 5;

#[derive(Clone)]
pub(crate) struct CaptureBufBinding {
    pub slot: usize,
    pub storage: Arc<Storage>,
    pub offset: usize,
}

#[derive(Copy, Clone)]
pub(crate) enum CaptureScalarValue {
    U32(u32),
    F32(f32),
}

#[derive(Copy, Clone)]
pub(crate) struct CaptureScalarBinding {
    pub slot: usize,
    pub value: CaptureScalarValue,
}

#[derive(Copy, Clone)]
pub(crate) enum CaptureDispatchKind {
    Threads { grid: MTLSize, tg: MTLSize },
    Threadgroups { groups: MTLSize, tg: MTLSize },
}

/// One fully pre-resolved, zero-allocation GPU dispatch prepared in Phase A.
pub(crate) struct PreparedDispatch {
    pipeline: Arc<ComputePipeline>,
    buffers: [Option<CaptureBufBinding>; MAX_CAPTURE_BUFFERS],
    buf_count: usize,
    scalars: [Option<CaptureScalarBinding>; MAX_CAPTURE_SCALARS],
    scalar_count: usize,
    bytes_slot: Option<usize>,
    bytes_buf: [u8; MAX_CAPTURE_INLINE_BYTES],
    bytes_len: usize,
    dispatch: CaptureDispatchKind,
}

impl PreparedDispatch {
    fn new(pipeline: Arc<ComputePipeline>, dispatch: CaptureDispatchKind) -> Self {
        Self {
            pipeline,
            buffers: [const { None }; MAX_CAPTURE_BUFFERS],
            buf_count: 0,
            scalars: [const { None }; MAX_CAPTURE_SCALARS],
            scalar_count: 0,
            bytes_slot: None,
            bytes_buf: [0u8; MAX_CAPTURE_INLINE_BYTES],
            bytes_len: 0,
            dispatch,
        }
    }

    fn push_buffer(&mut self, slot: usize, storage: Arc<Storage>, offset: usize) -> Result<()> {
        if self.buf_count >= MAX_CAPTURE_BUFFERS {
            return Err(Error::Internal("cuda_graph: prepared buffer slot table overflow".into()));
        }
        self.buffers[self.buf_count] = Some(CaptureBufBinding { slot, storage, offset });
        self.buf_count += 1;
        Ok(())
    }

    fn push_u32(&mut self, slot: usize, value: u32) -> Result<()> {
        self.push_scalar(slot, CaptureScalarValue::U32(value))
    }

    fn push_f32(&mut self, slot: usize, value: f32) -> Result<()> {
        self.push_scalar(slot, CaptureScalarValue::F32(value))
    }

    fn push_scalar(&mut self, slot: usize, value: CaptureScalarValue) -> Result<()> {
        if self.scalar_count >= MAX_CAPTURE_SCALARS {
            return Err(Error::Internal("cuda_graph: prepared scalar slot table overflow".into()));
        }
        self.scalars[self.scalar_count] = Some(CaptureScalarBinding { slot, value });
        self.scalar_count += 1;
        Ok(())
    }

    fn set_inline_bytes(&mut self, slot: usize, data: &[u8]) -> Result<()> {
        if data.len() > MAX_CAPTURE_INLINE_BYTES {
            return Err(Error::Unsupported(format!(
                "cuda_graph: inline parameter block {} exceeds {MAX_CAPTURE_INLINE_BYTES} B cap",
                data.len()
            )));
        }
        self.bytes_buf[..data.len()].copy_from_slice(data);
        self.bytes_len = data.len();
        self.bytes_slot = Some(slot);
        Ok(())
    }
}

/// One node's prepared capture dispatches (1 or 2 fixed-size dispatches, zero `Vec` inside).
pub(crate) struct PreparedCaptureOp {
    dispatches: [Option<PreparedDispatch>; 2],
    dispatch_count: usize,
}

impl PreparedCaptureOp {
    fn empty() -> Self {
        Self { dispatches: [None, None], dispatch_count: 0 }
    }

    fn single(d: PreparedDispatch) -> Self {
        Self { dispatches: [Some(d), None], dispatch_count: 1 }
    }

    fn pair(d0: PreparedDispatch, d1: PreparedDispatch) -> Self {
        Self { dispatches: [Some(d0), Some(d1)], dispatch_count: 2 }
    }

    pub(crate) fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// Phase B zero-allocation encoding: takes NO `&Context`, performs ZERO `format!`, ZERO
    /// `String`, ZERO `ctx.pipeline(...)` lookups, and ZERO heap allocations.
    pub(crate) fn encode_phase_b(&self, enc: &NodeEncoder<'_>) -> usize {
        for d in self.dispatches[..self.dispatch_count].iter().flatten() {
            enc.set_pipeline(&d.pipeline);
            for b in d.buffers[..d.buf_count].iter().flatten() {
                enc.set_buffer(b.slot, b.storage.buffer(), b.offset);
            }
            for s in d.scalars[..d.scalar_count].iter().flatten() {
                match s.value {
                    CaptureScalarValue::U32(v) => enc.set_value(s.slot, v),
                    CaptureScalarValue::F32(v) => enc.set_value(s.slot, v),
                }
            }
            if let Some(slot) = d.bytes_slot {
                enc.set_bytes(slot, &d.bytes_buf[..d.bytes_len]);
            }
            match d.dispatch {
                CaptureDispatchKind::Threads { grid, tg } => enc.dispatch_threads(grid, tg),
                CaptureDispatchKind::Threadgroups { groups, tg } => {
                    enc.dispatch_threadgroups(groups, tg)
                }
            }
        }
        self.dispatch_count
    }
}

fn u32_param(v: usize, what: &'static str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

/// Phase A preparation for a single pending GPU node (runs strictly OUTSIDE `CaptureGuard` and
/// `CAPTURE_NO_ALLOC`). Explicitly returns `Err(Error::Unsupported(_))` for any primitive outside
/// the supported zero-alloc capture set.
pub(crate) fn prepare_capture_op(
    ctx: &kernels::Context,
    arena: &DecodeArena,
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Arc<Storage>,
) -> Result<PreparedCaptureOp> {
    if kernels::CUDA_BACKEND {
        super::cuda_exact::check_views(prim, node, inputs, ins, out)?;
    }
    let n = node.size();
    let shape = node.shape();
    match prim {
        Prim::Binary(op) => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)?),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: u32_param(n, "binary size")?,
            };
            let pso = ctx.pipeline(&binary_kernel(op, node.dtype()))?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threads { grid: MTLSize::x(n), tg: MTLSize::x(THREADGROUP) },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(&ins[1]), 0)?;
            d.push_buffer(2, Arc::clone(out), 0)?;
            d.set_inline_bytes(3, &layout.to_bytes())?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::Compare(op) => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)?),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: u32_param(n, "compare size")?,
            };
            let name = format!("{op:?}").to_lowercase();
            let pso = ctx.pipeline(&format!("{name}_strided_{}", a.dtype().name()))?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threads { grid: MTLSize::x(n), tg: MTLSize::x(THREADGROUP) },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(&ins[1]), 0)?;
            d.push_buffer(2, Arc::clone(out), 0)?;
            d.set_inline_bytes(3, &layout.to_bytes())?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::Unary(_) | Prim::Copy | Prim::Cast => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let a = &inputs[0];
            let layout = Layout1 {
                a_strides: strides_i64(a.strides()),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                ndim: shape.len() as u32,
                n: u32_param(n, "unary size")?,
            };
            let pso = ctx.pipeline(&unary_kernel(prim, a.dtype(), node.dtype())?)?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threads { grid: MTLSize::x(n), tg: MTLSize::x(THREADGROUP) },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(out), 0)?;
            d.set_inline_bytes(2, &layout.to_bytes())?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::Where => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let st = |a: &Array| -> Result<[i64; MAX_DIMS]> {
                Ok(strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?))
            };
            let (c, a, b) = (&inputs[0], &inputs[1], &inputs[2]);
            let layout = Layout3 {
                a_strides: st(c)?,
                b_strides: st(a)?,
                c_strides: st(b)?,
                shape: dims_u32(shape),
                a_off: c.offset() as i64,
                b_off: a.offset() as i64,
                c_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: u32_param(n, "where size")?,
            };
            let pso = ctx.pipeline(&format!("where_strided_b{}", node.dtype().size() * 8))?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threads { grid: MTLSize::x(n), tg: MTLSize::x(THREADGROUP) },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(&ins[1]), 0)?;
            d.push_buffer(2, Arc::clone(&ins[2]), 0)?;
            d.push_buffer(3, Arc::clone(out), 0)?;
            d.set_inline_bytes(4, &layout.to_bytes())?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::SwiGlu => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let pso = ctx.pipeline(&format!("swiglu_{}", node.dtype().name()))?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threads { grid: MTLSize::x(n), tg: MTLSize::x(THREADGROUP) },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(&ins[1]), 0)?;
            d.push_buffer(2, Arc::clone(out), 0)?;
            d.push_u32(3, u32_param(inputs[0].offset(), "swiglu offset")?)?;
            d.push_u32(4, u32_param(inputs[1].offset(), "swiglu offset")?)?;
            d.push_u32(5, u32_param(n, "swiglu size")?)?;
            d.push_f32(6, -1.0f32)?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::RmsNorm { eps_bits } => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let a = &inputs[0];
            let row = row_of(a.shape())?;
            let rows = n / row.max(1);
            let pso = ctx.pipeline(&format!("rms_norm_rows_{}", a.dtype().name()))?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threadgroups {
                    groups: MTLSize::x(rows),
                    tg: MTLSize::x(THREADGROUP),
                },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(out), 0)?;
            d.push_u32(2, kernels::row_len(row)?)?;
            d.push_u32(3, u32_param(a.offset(), "offset")?)?;
            d.push_buffer(4, Arc::clone(&ins[1]), 0)?;
            d.push_u32(5, u32_param(inputs[1].offset(), "offset")?)?;
            d.push_f32(6, row as f32)?;
            d.push_f32(7, f32::from_bits(eps_bits))?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::Softmax => {
            if n == 0 {
                return Ok(PreparedCaptureOp::empty());
            }
            let a = &inputs[0];
            let row = row_of(a.shape())?;
            let rows = n / row.max(1);
            let pso = ctx.pipeline(&format!("softmax_rows_{}", a.dtype().name()))?;
            let mut d = PreparedDispatch::new(
                pso,
                CaptureDispatchKind::Threadgroups {
                    groups: MTLSize::x(rows),
                    tg: MTLSize::x(THREADGROUP),
                },
            );
            d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
            d.push_buffer(1, Arc::clone(out), 0)?;
            d.push_u32(2, kernels::row_len(row)?)?;
            d.push_u32(3, u32_param(a.offset(), "offset")?)?;
            Ok(PreparedCaptureOp::single(d))
        }
        Prim::Reduce(op) => prepare_reduce_op(ctx, op, n, inputs, ins, out),
        Prim::LoraMoeBankAdd => prepare_lora_moe_op(ctx, arena, node, inputs, ins, out),
        other => Err(Error::Unsupported(format!(
            "cuda_graph: primitive {other:?} is unsupported for zero-alloc graph capture"
        ))),
    }
}

fn prepare_reduce_op(
    ctx: &kernels::Context,
    op: ReduceOp,
    n: usize,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Arc<Storage>,
) -> Result<PreparedCaptureOp> {
    if n == 0 {
        return Ok(PreparedCaptureOp::empty());
    }
    let a = &inputs[0];
    let row = row_of(a.shape())?;
    let rows = n;
    if op == ReduceOp::Argmax && row > super::argmax::BLOCK {
        let nb = row.div_ceil(super::argmax::BLOCK);
        let bytes = rows
            .checked_mul(nb)
            .and_then(|c| c.checked_mul(8))
            .ok_or_else(|| Error::Unsupported("argmax scratch size".into()))?;
        let cand = Arc::new(Storage::alloc(bytes)?);
        cand.mark_non_recyclable();
        let pso0 = ctx.pipeline(&format!("argmax_blocks_{}", a.dtype().name()))?;
        let mut d0 = PreparedDispatch::new(
            pso0,
            CaptureDispatchKind::Threadgroups {
                groups: MTLSize::x(nb * rows),
                tg: MTLSize::x(THREADGROUP),
            },
        );
        d0.push_buffer(0, Arc::clone(&ins[0]), 0)?;
        d0.push_buffer(1, Arc::clone(&cand), 0)?;
        d0.push_u32(2, kernels::row_len(row)?)?;
        d0.push_u32(3, u32_param(a.offset(), "argmax offset")?)?;
        d0.push_u32(4, u32_param(super::argmax::BLOCK, "argmax block")?)?;
        d0.push_u32(5, u32_param(nb, "argmax nb")?)?;

        let pso1 = ctx.pipeline("argmax_merge")?;
        let mut d1 = PreparedDispatch::new(
            pso1,
            CaptureDispatchKind::Threadgroups {
                groups: MTLSize::x(rows),
                tg: MTLSize::x(THREADGROUP),
            },
        );
        d1.push_buffer(0, cand, 0)?;
        d1.push_buffer(1, Arc::clone(out), 0)?;
        d1.push_u32(2, u32_param(nb, "argmax nb")?)?;
        return Ok(PreparedCaptureOp::pair(d0, d1));
    }

    let kernel = match op {
        ReduceOp::Sum => "sum_rows",
        ReduceOp::Mean => "mean_rows",
        ReduceOp::Max => "max_rows",
        ReduceOp::Argmax => "argmax_rows",
    };
    let pso = ctx.pipeline(&format!("{kernel}_{}", a.dtype().name()))?;
    let mut d = PreparedDispatch::new(
        pso,
        CaptureDispatchKind::Threadgroups {
            groups: MTLSize::x(rows),
            tg: MTLSize::x(THREADGROUP),
        },
    );
    d.push_buffer(0, Arc::clone(&ins[0]), 0)?;
    d.push_buffer(1, Arc::clone(out), 0)?;
    d.push_u32(2, kernels::row_len(row)?)?;
    d.push_u32(3, u32_param(a.offset(), "offset")?)?;
    if op == ReduceOp::Mean {
        d.push_f32(4, row as f32)?;
    }
    Ok(PreparedCaptureOp::single(d))
}

fn prepare_lora_moe_op(
    ctx: &kernels::Context,
    arena: &DecodeArena,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Arc<Storage>,
) -> Result<PreparedCaptureOp> {
    if node.size() == 0 {
        return Ok(PreparedCaptureOp::empty());
    }
    let (rows, input, output, rank) = super::lora_moe::dimensions(node, &inputs[2], &inputs[3]);
    let extents = super::lora_moe::checked_extents(rows, input, output, rank)?;
    let dtype = match node.dtype() {
        Dtype::F32 => 0u32,
        Dtype::F16 => 1u32,
        Dtype::BF16 => 2u32,
        _ => return Err(Error::Internal("LoRA bank: expected floating output".into())),
    };
    let params = [input as u32, output as u32, rank as u32, inputs[2].shape()[0] as u32, dtype];
    let bytes: [u8; 20] = core::array::from_fn(|i| params[i / 4].to_le_bytes()[i % 4]);
    let hidden = match arena.lora_scratch.as_ref().filter(|s| s.byte_len() >= extents.scratch_bytes) {
        Some(arena_scratch) => Arc::clone(arena_scratch),
        None => {
            let s = Arc::new(Storage::alloc(extents.scratch_bytes)?);
            s.mark_non_recyclable();
            s
        }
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

    let mut d0 = PreparedDispatch::new(
        shrink,
        CaptureDispatchKind::Threads {
            grid: MTLSize::new(extents.shrink_width, MAX_SLOT_LORA_HEADS, rows),
            tg: MTLSize::x(LANES),
        },
    );
    d0.push_buffer(0, Arc::clone(&ins[1]), offset(1))?;
    d0.push_buffer(1, Arc::clone(&ins[2]), offset(2))?;
    d0.push_buffer(2, Arc::clone(&ins[4]), offset(4))?;
    d0.push_buffer(3, Arc::clone(&ins[5]), offset(5))?;
    d0.push_buffer(4, Arc::clone(&hidden), 0)?;
    d0.push_buffer(5, Arc::clone(&hidden), extents.route_offset)?;
    d0.set_inline_bytes(6, &bytes)?;

    let mut d1 = PreparedDispatch::new(
        expand,
        CaptureDispatchKind::Threads {
            grid: MTLSize::new(output, rows, 1),
            tg: MTLSize::x(128),
        },
    );
    d1.push_buffer(0, Arc::clone(&ins[3]), offset(3))?;
    d1.push_buffer(1, Arc::clone(&hidden), 0)?;
    d1.push_buffer(2, hidden, extents.route_offset)?;
    d1.push_buffer(3, Arc::clone(&ins[0]), offset(0))?;
    d1.push_buffer(4, Arc::clone(out), 0)?;
    d1.set_inline_bytes(5, &bytes)?;

    Ok(PreparedCaptureOp::pair(d0, d1))
}

/// Phase A graph planner shared by `eval_capture_graph` and macOS/CPU tests: orders pending nodes,
/// pre-allocates fixed non-recyclable outputs, and builds `Vec<PreparedCaptureOp>` outside
/// `CaptureGuard` / `CAPTURE_NO_ALLOC`.
pub(crate) fn prepare_capture_plan(
    ctx: &kernels::Context,
    roots: &[&Array],
    arena: &DecodeArena,
) -> Result<(Vec<PreparedCaptureOp>, Vec<Arc<Storage>>)> {
    use crate::array::State;
    use std::collections::HashMap;

    let (order, _pos) = super::order::ordered(roots);
    if order.is_empty() {
        return Err(Error::InvalidArgument(
            "cuda_graph: refusing to capture an empty decode graph".into(),
        ));
    }
    let mut resolved: super::Resolved = HashMap::default();
    let mut prepared_ops: Vec<PreparedCaptureOp> = Vec::with_capacity(order.len());
    for node in &order {
        let (prim, inputs) = match &*node.0.state() {
            State::Pending { prim, inputs } => (*prim, inputs.clone()),
            State::Ready(st) => {
                resolved.insert(node.ptr_id(), Arc::clone(st));
                continue;
            }
        };
        if node.device() != crate::Device::Gpu {
            return Err(Error::Unsupported(
                "cuda_graph: CPU node is unsupported during CUDA stream capture".into(),
            ));
        }
        if matches!(prim, Prim::View | Prim::MlaDyadicReady) {
            let st = super::storage_of(&inputs[0], &resolved)?;
            st.mark_non_recyclable();
            resolved.insert(node.ptr_id(), st);
            continue;
        }
        let ins: Vec<Arc<Storage>> =
            inputs.iter().map(|i| super::storage_of(i, &resolved)).collect::<Result<_>>()?;
        for s in &ins {
            s.mark_non_recyclable();
        }
        let out_bytes = node.size().checked_mul(node.dtype().size()).ok_or(Error::Allocation {
            bytes: usize::MAX,
        })?;
        let out = Arc::new(Storage::alloc(out_bytes)?);
        out.mark_non_recyclable();
        let op = prepare_capture_op(ctx, arena, prim, node, &inputs, &ins, &out)?;
        resolved.insert(node.ptr_id(), out);
        if op.dispatch_count() > 0 {
            prepared_ops.push(op);
        }
    }
    if prepared_ops.is_empty() {
        return Err(Error::InvalidArgument(
            "cuda_graph: refusing to capture graph with zero GPU dispatches".into(),
        ));
    }
    let output_storages: Vec<Arc<Storage>> =
        roots.iter().map(|r| super::storage_of(r, &resolved)).collect::<Result<_>>()?;
    arena.seal_non_recyclable();
    Ok((prepared_ops, output_storages))
}
