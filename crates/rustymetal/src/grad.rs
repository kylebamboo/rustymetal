//! Reverse-mode autodiff over the lazy graph: function transforms in the style of MLX.
//!
//! [`vjp`] runs `f` on the primals, walks the resulting (unevaluated) graph back from the
//! outputs, and builds the cotangent of every primal as another lazy graph. Gradients are
//! therefore ordinary arrays: exact on both streams by construction, and differentiable
//! again (higher-order gradients).
//!
//! **Determinism.** When a value feeds several consumers, its cotangent is the sum of their
//! contributions in a fixed order: consumers are visited in reverse topological order of
//! the forward graph (a deterministic DFS from the outputs), and each consumer's input
//! contributions are added in input order. The same program therefore produces the same
//! gradient bits every run, on the GPU and the CPU alike (docs/FP_CONTRACT.md).
//!
//! **Rules.** Fused attention is differentiated through the graph that defines it, so fused
//! and unfused forms have identical gradients. SwiGLU has an explicit derivative (finite for
//! every finite input; the defining graph's is NaN once `exp(-gate)` overflows). Index inputs
//! (u32) and quantised weights have no gradient. The graph must be unevaluated when `vjp`
//! walks it: an array evaluated inside `f` has dropped the record of how it was computed,
//! so it acts as a constant, and no gradient flows through it (undetectable afterwards;
//! do not evaluate inside `f`).

mod cotangent_trace;

pub(crate) use crate::grad_attention::{ATTN_BWD_CHUNK_ROWS, key_range};

use crate::array::{Prim, ReduceOp, ViewKind, train_trace};
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result, UnaryOp};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

type Id = *const crate::array::Node;
type MultiRule = Box<dyn Fn(&[Option<Array>], &HashSet<Id>) -> Result<Vec<Option<Array>>>>;

/// Maximum temporary `[g.size(), n]` scatter scratch in `Prim::GatherLast` VJP (512 MiB).
const GATHER_LAST_VJP_MAX_BYTES: usize = 512 * 1024 * 1024;

struct CustomVjpGroup {
    outputs: Vec<Id>,
    inputs: Vec<Array>,
    rule: MultiRule,
}

#[derive(Default)]
struct TraceFrame {
    groups: Vec<CustomVjpGroup>,
    by_out: HashMap<Id, usize>,
}

thread_local! {
    /// Scoped custom VJP registrations for the active `vjp` / `value_and_grad` forward trace(s).
    /// Empty outside `vjp` / `value_and_grad` so inference never stores anything.
    static CUSTOM_STACK: RefCell<Vec<TraceFrame>> = const { RefCell::new(vec![]) };
    /// Nesting depth of active `without_tracing` (`no_grad`) scopes on this thread.
    static NO_GRAD_DEPTH: Cell<usize> = const { Cell::new(0) };
    /// Opt-in `--fast-train` T1 `simdgroup_matrix` quantized `dX` VJP flag (default `false` = T2 Exact).
    static FAST_TRAIN_QUANT_DX: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard toggling opt-in T1 `simdgroup_matrix` quantized `dX = dY @ W` backward dispatch
/// (`--fast-train` on `extent step`). Restores the previous value on drop (including unwind).
#[must_use = "fast-train quantized dX stays enabled only while this guard is held"]
pub struct FastTrainQuantDxGuard {
    prev: bool,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for FastTrainQuantDxGuard {
    fn drop(&mut self) {
        FAST_TRAIN_QUANT_DX.with(|f| f.set(self.prev));
    }
}

/// Enable or disable opt-in T1 `simdgroup_matrix` quantized `dX` VJP for the current thread
/// until the returned RAII guard drops (`docs/FP_CONTRACT_EXTENT.md` §1).
#[must_use = "fast-train quantized dX stays enabled only while this guard is held"]
pub fn fast_train_quant_dx_guard(enable: bool) -> FastTrainQuantDxGuard {
    let prev = FAST_TRAIN_QUANT_DX.with(|f| f.replace(enable));
    FastTrainQuantDxGuard { prev, _not_send: std::marker::PhantomData }
}

/// Whether opt-in T1 `simdgroup_matrix` quantized `dX` VJP is active on the current thread.
pub fn fast_train_quant_dx_enabled() -> bool {
    FAST_TRAIN_QUANT_DX.with(Cell::get)
}

struct NoGradGuard;
impl Drop for NoGradGuard {
    fn drop(&mut self) {
        NO_GRAD_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Run `f` with `is_tracing()` temporarily suppressed (`no_grad`), preserving any outer trace stack.
pub(crate) fn without_tracing<T>(f: impl FnOnce() -> T) -> T {
    NO_GRAD_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    let _guard = NoGradGuard;
    f()
}

struct TraceGuard(usize);

impl TraceGuard {
    fn enter() -> Self {
        let depth = CUSTOM_STACK.with(|s| {
            let mut stack = s.borrow_mut();
            stack.push(TraceFrame::default());
            stack.len()
        });
        Self(depth)
    }

    fn finish(self) -> TraceFrame {
        let map = CUSTOM_STACK.with(|s| s.borrow_mut().pop().unwrap_or_default());
        std::mem::forget(self);
        map
    }
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        CUSTOM_STACK.with(|s| {
            let mut stack = s.borrow_mut();
            if stack.len() >= self.0 {
                stack.truncate(self.0 - 1);
            }
        });
    }
}

/// Whether reverse-mode autodiff (`vjp` / `value_and_grad`) is actively tracing a forward graph
/// on the current thread. Inference-only caches (such as `LoraLayer::neg_b`) bypass pre-evaluated
/// `Ready` nodes while `is_tracing()` is `true` so gradients flow back to primal leaves.
pub(crate) fn is_tracing() -> bool {
    NO_GRAD_DEPTH.with(|d| d.get() == 0) && CUSTOM_STACK.with(|s| !s.borrow().is_empty())
}

#[cfg(test)]
pub(crate) fn active_custom_vjp_count() -> usize {
    CUSTOM_STACK.with(|s| s.borrow().last().map_or(0, |f| f.by_out.len()))
}

/// Register a multi-output custom reverse-mode VJP group over `inputs` during the active trace.
pub(crate) fn register_custom_vjp_multi(
    outs: &[Array],
    inputs: Vec<Array>,
    rule: impl Fn(&[Option<Array>], &HashSet<Id>) -> Result<Vec<Option<Array>>> + 'static,
) {
    if outs.is_empty() {
        return;
    }
    CUSTOM_STACK.with(|s| {
        if let Some(top) = s.borrow_mut().last_mut() {
            let gid = top.groups.len();
            let outputs: Vec<Id> = outs.iter().map(Array::ptr_id).collect();
            for &id in &outputs {
                top.by_out.insert(id, gid);
            }
            top.groups.push(CustomVjpGroup { outputs, inputs, rule: Box::new(rule) });
        }
    });
}

/// Register a checkpointed custom reverse-mode VJP rule for `out` over `inputs` during the active
/// `vjp` / `value_and_grad` trace (no-op during ordinary forward evaluation outside autodiff).
pub(crate) fn register_custom_vjp(
    out: &Array,
    inputs: Vec<Array>,
    rule: impl Fn(&Array, &HashSet<Id>) -> Result<Vec<Option<Array>>> + 'static,
) {
    register_custom_vjp_multi(std::slice::from_ref(out), inputs, move |gs, active| {
        let g = gs
            .first()
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Internal("missing custom VJP cotangent".into()))?;
        rule(g, active)
    });
}

/// `(f(primals), cotangents of the primals)` given output cotangents (one per output, same
/// shape and dtype). A primal that does not influence any output gets a zero cotangent.
pub fn vjp(f: impl FnOnce(&[Array]) -> Result<Vec<Array>>, primals: &[Array], cotangents: &[Array]) -> Result<(Vec<Array>, Vec<Array>)> {
    let trace = TraceGuard::enter();
    let outs = f(primals)?;
    let custom = trace.finish();
    if outs.len() != cotangents.len() {
        return Err(Error::InvalidArgument(format!("vjp: {} outputs but {} cotangents", outs.len(), cotangents.len())));
    }
    for (o, c) in outs.iter().zip(cotangents) {
        if o.shape() != c.shape() || o.dtype() != c.dtype() {
            return Err(Error::InvalidArgument(format!("vjp: cotangent {:?} {:?} for output {:?} {:?}", c.shape(), c.dtype(), o.shape(), o.dtype())));
        }
    }
    let grads = backward(&outs, cotangents, primals, &custom)?;
    Ok((outs, grads))
}

/// `(f(primals), d f / d primals)` for a scalar-valued (0-d, or single-element) `f`.
pub fn value_and_grad(f: impl FnOnce(&[Array]) -> Result<Array>, primals: &[Array]) -> Result<(Array, Vec<Array>)> {
    let trace = TraceGuard::enter();
    let out = f(primals)?;
    let custom = trace.finish();
    if out.size() != 1 || !out.dtype().is_float() {
        return Err(Error::InvalidArgument(format!("value_and_grad needs a single float output, got {:?} {:?}", out.shape(), out.dtype())));
    }
    let one = constant(1.0, out.dtype(), out.device())?.try_broadcast_to(out.shape())?;
    let grads = backward(std::slice::from_ref(&out), &[one], primals, &custom)?;
    Ok((out, grads))
}

/// `d f / d primals` for a scalar-valued `f`.
pub fn grad(f: impl FnOnce(&[Array]) -> Result<Array>, primals: &[Array]) -> Result<Vec<Array>> {
    value_and_grad(f, primals).map(|(_, g)| g)
}

pub(crate) fn constant(v: f32, dtype: Dtype, device: crate::Device) -> Result<Array> {
    Array::scalar(v, device)?.try_astype(dtype)
}

pub(crate) fn zeros(shape: &[usize], dtype: Dtype, device: crate::Device) -> Result<Array> {
    constant(0.0, dtype, device)?.try_broadcast_to(shape)
}

fn backward(outs: &[Array], cotangents: &[Array], primals: &[Array], custom: &TraceFrame) -> Result<Vec<Array>> {
    let _backward = train_trace::phase(train_trace::Phase::Backward);
    let primal_ids: HashSet<Id> = primals.iter().map(Array::ptr_id).collect();
    // deterministic post-order DFS from the outputs; stops at primals and evaluated leaves
    let mut order: Vec<Array> = vec![];
    let mut seen: HashSet<Id> = HashSet::new();
    let mut stack: Vec<(Array, bool)> = outs.iter().rev().map(|o| (o.clone(), false)).collect();
    while let Some((a, expanded)) = stack.pop() {
        if expanded {
            order.push(a);
            continue;
        }
        if !seen.insert(a.ptr_id()) {
            continue;
        }
        let inputs = if primal_ids.contains(&a.ptr_id()) {
            None
        } else if let Some(&gid) = custom.by_out.get(&a.ptr_id()) {
            Some(custom.groups[gid].inputs.clone())
        } else {
            a.pending().map(|(_, i)| i)
        };
        stack.push((a, true));
        if let Some(inputs) = inputs {
            for i in inputs.into_iter().rev() {
                if !seen.contains(&i.ptr_id()) {
                    stack.push((i, false));
                }
            }
        }
    }
    // Nodes that depend on at least one primal (post-order: inputs precede consumers).
    let mut active: HashSet<Id> = HashSet::new();
    let mut remaining = vec![0usize; custom.groups.len()];
    for node in &order {
        let id = node.ptr_id();
        let dep = if let Some(&gid) = custom.by_out.get(&id) {
            if !primal_ids.contains(&id) {
                remaining[gid] += 1;
            }
            custom.groups[gid].inputs.iter().any(|i| active.contains(&i.ptr_id()))
        } else {
            node.pending().is_some_and(|(_, ins)| ins.iter().any(|i| active.contains(&i.ptr_id())))
        };
        if primal_ids.contains(&id) || dep {
            if matches!(
                node.pending(),
                Some((Prim::FastMoeRouteV3TopK { .. } | Prim::FastMoeRouteSoftmax { .. }, _))
            ) {
                return Err(Error::Unsupported("autodiff requires ExecMode::Exact (T2)".into()));
            }
            active.insert(id);
        }
    }
    let mut grads: HashMap<Id, Array> = HashMap::new();
    let trace_step = train_trace::owner();
    let mut join_owners = trace_step.map(|_| cotangent_trace::JoinOwners::default());
    let mut add = |grads: &mut HashMap<Id, Array>, a: &Array, c: Array, source| -> Result<()> {
        let c = if c.dtype() == a.dtype() { c } else { c.try_astype(a.dtype())? };
        let id = a.ptr_id();
        let prev = grads.remove(&id);
        let _join = join_owners.as_mut()
            .and_then(|owners| owners.record(id, prev.is_some(), source));
        match prev {
            Some(prev) => {
                grads.insert(id, prev.try_binary(&c, BinaryOp::Add)?);
            }
            None => {
                grads.insert(id, c);
            }
        }
        Ok(())
    };
    for (o, c) in outs.iter().zip(cotangents) {
        if o.dtype().is_float() {
            add(&mut grads, o, c.clone(), None)?;
        }
    }
    // consumers before their inputs
    for node in order.iter().rev() {
        if primal_ids.contains(&node.ptr_id()) {
            continue;
        }
        if let Some(&gid) = custom.by_out.get(&node.ptr_id()) {
            remaining[gid] -= 1;
            if remaining[gid] == 0 {
                let grp = &custom.groups[gid];
                let cots: Vec<Option<Array>> = grp.outputs.iter().map(|id| grads.get(id).cloned()).collect();
                if cots.iter().any(Option::is_some) {
                    let contribs = (grp.rule)(&cots, &active)?;
                    for (inp, c) in grp.inputs.iter().zip(contribs) {
                        if let Some(c) = c
                            && inp.dtype().is_float()
                        {
                            add(&mut grads, inp, c, None)?;
                        }
                    }
                }
            }
            continue;
        }
        let Some(g) = grads.get(&node.ptr_id()).cloned() else { continue };
        let Some((prim, inputs)) = node.pending() else { continue }; // a leaf (evaluated)
        let contribs = {
            let _producer = train_trace::derivative(node, prim, &inputs);
            rule(prim, node, &inputs, &g, &active)?
        };
        let source = trace_step.and_then(|step| cotangent_trace::eligible_tail(step, node));
        for (inp, c) in inputs.iter().zip(contribs) {
            if let Some(c) = c
                && inp.dtype().is_float()
            {
                add(&mut grads, inp, c, source)?;
            }
        }
    }
    // a primal reached only through an evaluated array has no recorded path
    primals
        .iter()
        .map(|p| match grads.get(&p.ptr_id()) {
            Some(g) => Ok(g.clone()),
            None if p.dtype().is_float() => zeros(p.shape(), p.dtype(), p.device()),
            // integer primals (indices) have no gradient: u32 zeros
            None => Array::from_indices(&vec![0; p.size()], p.shape(), p.device()),
        })
        .collect()
}

/// Input cotangents of one node (None: no gradient flows to that input).
fn rule(prim: Prim, node: &Array, inputs: &[Array], g: &Array, active: &HashSet<Id>) -> Result<Vec<Option<Array>>> {
    let dev = node.device();
    let dt = node.dtype();
    let c = |v: f32| constant(v, dt, dev);
    let sum_to = |x: Array, like: &Array| x.try_sum_to_shape(like.shape());
    Ok(match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let (ga, gb) = match op {
                BinaryOp::Add => (g.clone(), g.clone()),
                BinaryOp::Sub => (g.clone(), g.try_neg()?),
                BinaryOp::Mul => (g.try_binary(b, BinaryOp::Mul)?, g.try_binary(a, BinaryOp::Mul)?),
                BinaryOp::Div => {
                    // d(a/b)/db = -(a/b)/b = -y/b
                    (g.try_binary(b, BinaryOp::Div)?, g.try_binary(node, BinaryOp::Mul)?.try_binary(b, BinaryOp::Div)?.try_neg()?)
                }
                BinaryOp::Maximum | BinaryOp::Minimum => {
                    // the gradient follows the selected operand; ties go to `a`
                    let sel = a.try_compare(b, if op == BinaryOp::Maximum { CompareOp::Ge } else { CompareOp::Le })?;
                    let z = c(0.0)?;
                    (Array::try_where(&sel, g, &z)?, Array::try_where(&sel, &z, g)?)
                }
            };
            vec![Some(sum_to(ga, a)?), Some(sum_to(gb, b)?)]
        }
        Prim::Unary(op) => {
            let x = &inputs[0];
            let gx = match op {
                UnaryOp::Exp => {
                    // g · y, but a zero g at y = +inf gives that zero, not 0 · inf = NaN
                    // (docs/FP_CONTRACT.md, autodiff): bit-identical to g · y whenever y is finite
                    let (z, inf) = (c(0.0)?, c(f32::INFINITY)?);
                    let y_inf = Array::try_where(&node.try_compare(&inf, CompareOp::Eq)?, &z, node)?;
                    let e = Array::try_where(&g.try_compare(&z, CompareOp::Eq)?, &y_inf, node)?;
                    g.try_binary(&e, BinaryOp::Mul)?
                }
                UnaryOp::Log => g.try_binary(x, BinaryOp::Div)?,
                UnaryOp::Neg => g.try_neg()?,
                UnaryOp::Abs => Array::try_where(&x.try_compare(&c(0.0)?, CompareOp::Lt)?, &g.try_neg()?, g)?,
                UnaryOp::Relu => Array::try_where(&x.try_compare(&c(0.0)?, CompareOp::Gt)?, g, &c(0.0)?)?,
                UnaryOp::Sqrt => g.try_binary(&c(0.5)?, BinaryOp::Mul)?.try_binary(node, BinaryOp::Div)?,
                UnaryOp::Rsqrt => {
                    // d x^-1/2 = -1/2 y^3
                    let y3 = node.try_binary(node, BinaryOp::Mul)?.try_binary(node, BinaryOp::Mul)?;
                    g.try_binary(&c(-0.5)?, BinaryOp::Mul)?.try_binary(&y3, BinaryOp::Mul)?
                }
            };
            vec![Some(gx)]
        }
        Prim::Copy => vec![Some(g.clone())],
        Prim::Cast => vec![Some(g.try_astype(inputs[0].dtype())?)],
        Prim::View => {
            let x = &inputs[0];
            let gx = match node.view_kind().ok_or_else(|| Error::Internal("view node without a kind".into()))? {
                ViewKind::Transpose(perm) => {
                    let mut inv = vec![0; perm.len()];
                    for (i, &p) in perm.iter().enumerate() {
                        inv[p] = i;
                    }
                    g.try_transpose(&inv)?
                }
                ViewKind::Broadcast => g.try_sum_to_shape(x.shape())?,
                ViewKind::Reshape => g.try_reshape(x.shape())?,
                ViewKind::Slice { axis, start } => Array::try_write_slice(&zeros(x.shape(), dt, dev)?, g, *axis as isize, *start)?,
                ViewKind::Device => g.on(x.device()),
                ViewKind::FastBytes => return Err(Error::Unsupported("autodiff requires ExecMode::Exact (T2)".into())),
            };
            vec![Some(gx)]
        }
        Prim::Compare(_) | Prim::Dequantize { .. } | Prim::GgufDequantize(_) | Prim::Random { .. } | Prim::Argsort | Prim::InvertPermutation | Prim::QsaSelect(_) => vec![None; inputs.len()],
        Prim::GatedDeltaRule => crate::linear::grad::vjp(inputs, g)?,
        Prim::GatedDeltaRuleVjp => return Err(Error::Unsupported("second-order gradient of the gated delta rule".into())),
        Prim::GatedDeltaProduct => return Err(Error::Unsupported("gradient of gated delta product (inference only)".into())),
        Prim::Mamba2Scan => return Err(Error::Unsupported("gradient of the Mamba2 scan (inference only)".into())),
        Prim::FlashAttention { .. } => return Err(Error::Unsupported("gradient of flash attention (v1: train with the default attention)".into())),
        Prim::FlashAttentionPaged { .. } => return Err(Error::Unsupported("autodiff through FlashAttentionPaged is not supported".into())),
        Prim::SegMatmul | Prim::GatherSegMatmul => {
            return Err(Error::Unsupported("autodiff is not defined for split-K matmul (train with MatmulImpl::Exact)".into()));
        }
        Prim::GdnPreT1 { .. }
        | Prim::GdnPostNormT1 { .. }
        | Prim::GdnConvShiftBatch { .. }
        | Prim::GdnPreBatch1 { .. }
        | Prim::GdnGdrBatch1 => {
            return Err(Error::Unsupported("autodiff through fused GDN decode is not supported".into()));
        }
        Prim::HcReduce { .. } | Prim::HcCombine { .. } => {
            return Err(Error::Unsupported("autodiff through fused HC kernels is not supported".into()));
        }
        Prim::FastMatmul
        | Prim::FastGgufMatmul(_)
        | Prim::FastGgufMatmulAdd(_)
        | Prim::FastGgufAct { .. }
        | Prim::FastGatherMatmul
        | Prim::FastGatherGgufMatmul(_)
        | Prim::FastGatherGgufAct { .. }
        | Prim::FastGatherGgufSwiGluOai { .. }
        | Prim::FastGatherGgufMatmulBias(_)
        | Prim::FastGatherGgufClampedRelu2 { .. }
        | Prim::FastGatedDeltaProduct
        | Prim::FastKvAttentionPaged { .. } | Prim::PagedSealedAttention(_)
        | Prim::PagedDyadicHeader | Prim::PagedDyadicSign | Prim::PagedDyadicFold { .. }
        | Prim::FastFlashAttention { .. }
        | Prim::FastFlashDecodeBatch { .. }
        | Prim::FastRadixTrunkDecodeBatch { .. }
        | Prim::FastQsaAttention { .. }
        | Prim::FastRelSinkAttention { .. }
        | Prim::FastCsa2Attention { .. }
        | Prim::FastShortConv { .. }
        | Prim::FastLfm2ShortConv { .. }
        | Prim::FastNormAddNorm { .. }
        | Prim::FastAddRmsNorm { .. }
        | Prim::FastMoeRouteV3TopK { .. }
        | Prim::FastMoeRouteSoftmax { .. }
        | Prim::FastMoeCombineSigmoid { .. }
        | Prim::FastMoePermGguf { .. }
        | Prim::FastMoeCombineRmsNorm { .. }
        | Prim::FastGemma4PostAttnNorms { .. }
        | Prim::FastGemma4PostFfnNorms { .. }
        | Prim::FastFlashDecodeGated { .. }
        | Prim::FastTq4FlashDecode { .. }
        | Prim::FastTq4FlashDecodePaged { .. }
        | Prim::FastMlaAttention { .. }
        | Prim::MlaDyadicReady
        | Prim::MlaDyadicSeal { .. }
        | Prim::FastMlaKvPrep { .. }
        | Prim::FastQkvRmsNormRope { .. }
        | Prim::FastMhcPreMix
        | Prim::FastMhcSinkhornPost { .. }
        | Prim::LoraMoeBankAdd
        | Prim::FastKda => {
            return Err(Error::Unsupported("autodiff requires ExecMode::Exact (T2)".into()));
        }
        Prim::Cumsum | Prim::MlaAttention { .. } => {
            return Err(Error::Unsupported(format!("gradient of {prim:?} is not implemented")));
        }
        Prim::GatherLast => {
            if !active.contains(&inputs[0].ptr_id()) {
                vec![None, None]
            } else {
                // each slot's gradient placed at its index, then summed over the slots with the
                // fixed tree (duplicates accumulate; out-of-range indices place nothing)
                let (x, idx) = (&inputs[0], &inputs[1]);
                let (n, m) = (x.shape()[x.ndim() - 1], idx.shape()[idx.ndim() - 1]);
                let g_size = g.size();
                if g_size == 0 || n == 0 {
                    vec![Some(zeros(x.shape(), x.dtype(), dev)?), None]
                } else {
                    let elems = g_size.checked_mul(n);
                    let bytes = elems.and_then(|e| e.checked_mul(g.dtype().size()));
                    if elems.is_none_or(|e| e > u32::MAX as usize)
                        || bytes.is_none_or(|b| b > GATHER_LAST_VJP_MAX_BYTES)
                    {
                        let bytes_u128 = (g_size as u128) * (n as u128) * (g.dtype().size() as u128);
                        return Err(Error::Unsupported(format!(
                            "gather_last VJP scratch [M={g_size}, N={n}] ({bytes_u128} bytes) exceeds limit {GATHER_LAST_VJP_MAX_BYTES} bytes (or 2^32-1 elements)"
                        )));
                    }
                    let placed = Array::try_scatter_along_last(
                        &g.try_reshape(&[g_size])?,
                        &idx.try_reshape(&[idx.size()])?,
                        n,
                    )?;
                    let gx = placed
                        .try_reshape(&[&idx.shape()[..idx.ndim() - 1], &[m, n]].concat())?
                        .try_sum_axes(&[-2], false)?;
                    vec![Some(gx), None]
                }
            }
        }
        Prim::GatherMatmul
            if node.dtype() != inputs[0].dtype()
                && !(node.dtype() == Dtype::F32 && matches!(inputs[0].dtype(), Dtype::F16 | Dtype::BF16)) =>
        {
            return Err(Error::Unsupported("gradient of unsupported mixed-output gather_matmul".into()));
        }
        Prim::MoeCombine => {
            let (w, y) = (&inputs[0], &inputs[1]);
            let (t, k, d) = (y.shape()[0], y.shape()[1], y.shape()[2]);
            let g3 = g.try_reshape(&[t, 1, d])?;
            let dw = g3.try_matmul(&y.try_transpose(&[0, 2, 1])?)?.try_reshape(&[t, k])?;
            let dy = w.try_reshape(&[t, k, 1])?.try_matmul(&g3)?;
            vec![Some(dw), Some(dy)]
        }
        Prim::TopK { .. }
        | Prim::RouteTopK { .. }
        | Prim::RouteWeights { .. }
        | Prim::GatherMatmul
        | Prim::GatherMatmulDw { .. }
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherQSwiGlu { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::GatherGgufMatmulT(_)
        | Prim::FastGatherGgufMatmulT(_)
        | Prim::GatherGgufSwiGlu(_)
        | Prim::GatherGgufGeglu(_) => {
            let need_x = inputs.first().is_some_and(|a| active.contains(&a.ptr_id()));
            let need_w = inputs.get(2).is_some_and(|a| active.contains(&a.ptr_id()));
            crate::moe::vjp(prim, inputs, g, need_x, need_w)?
        }
        Prim::KvQuantize(_)
        | Prim::KvDequantize(_)
        | Prim::KvAttention { .. }
        | Prim::KvSoftmaxDots { .. }
        | Prim::KvPvFix { .. }
        | Prim::PagedKvCopyBlock { .. }
        | Prim::PagedKvWrite { .. }
        | Prim::KvAttentionPaged { .. }
        | Prim::KvSealedMean | Prim::KvSealedEncode { .. } | Prim::KvSealedAttention(_)
        | Prim::KvTq4Encode { .. }
        | Prim::KvTq4Decode
        | Prim::KvTq4Rotate { .. }
        | Prim::KvTq4Attention { .. }
        | Prim::KvTq4AttentionPaged { .. }
        | Prim::QsaAttention { .. } => {
            return Err(Error::Unsupported(format!("gradient of {prim:?}: the KV cache is inference only")));
        }
        Prim::Where => {
            let z = c(0.0)?;
            let (cond, a, b) = (&inputs[0], &inputs[1], &inputs[2]);
            vec![None, Some(sum_to(Array::try_where(cond, g, &z)?, a)?), Some(sum_to(Array::try_where(cond, &z, g)?, b)?)]
        }
        Prim::Reduce(op) => {
            let x = &inputs[0]; // row-major, reduced over its last axis
            let mut kept = node.shape().to_vec();
            kept.push(1);
            let gb = g.try_reshape(&kept)?.try_broadcast_to(x.shape())?;
            match op {
                ReduceOp::Sum => vec![Some(gb)],
                ReduceOp::Mean => {
                    // divide in f32: n need not be representable in a 16-bit dtype
                    let n = x.shape().last().copied().unwrap_or(1) as f32;
                    let g32 = gb.try_astype(Dtype::F32)?.try_binary(&constant(n, Dtype::F32, dev)?, BinaryOp::Div)?;
                    vec![Some(g32.try_astype(dt)?)]
                }
                ReduceOp::Max => {
                    // every position equal to the max receives the gradient (flushed compare)
                    let m = node.try_reshape(&kept)?.try_broadcast_to(x.shape())?;
                    vec![Some(Array::try_where(&x.try_compare(&m, CompareOp::Eq)?, &gb, &c(0.0)?)?)]
                }
                ReduceOp::Argmax => vec![None],
            }
        }
        Prim::Softmax => {
            // y * (g - sum(g * y))
            let gy = g.try_binary(node, BinaryOp::Mul)?;
            let s = gy.try_sum_axes(&[-1], true)?;
            vec![Some(node.try_binary(&g.try_binary(&s, BinaryOp::Sub)?, BinaryOp::Mul)?)]
        }
        Prim::RmsNorm { eps_bits } => crate::grad_attention::rms_norm_vjp(&inputs[0], &inputs[1], f32::from_bits(eps_bits), g)?,
        Prim::LayerNorm { eps_bits } => crate::grad_attention::layer_norm_vjp(&inputs[0], &inputs[1], &inputs[2], f32::from_bits(eps_bits), g)?,
        Prim::Matmul => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let mixed = node.dtype() != a.dtype();
            if mixed && !(node.dtype() == Dtype::F32 && matches!(a.dtype(), Dtype::F16 | Dtype::BF16)) {
                return Err(Error::Unsupported("gradient of unsupported mixed-output matmul".into()));
            }
            let swap = |x: &Array| -> Result<Array> {
                let n = x.ndim();
                let mut p: Vec<usize> = (0..n).collect();
                p.swap(n - 2, n - 1);
                x.try_transpose(&p)
            };
            let da = if active.contains(&a.ptr_id()) {
                let bt = swap(&if mixed { b.try_astype(Dtype::F32)? } else { b.clone() })?;
                let raw = sum_to(g.try_matmul(&bt)?, a)?;
                Some(if mixed { raw.try_astype(a.dtype())? } else { raw })
            } else {
                None
            };
            let db = if active.contains(&b.ptr_id()) {
                let at = swap(&if mixed { a.try_astype(Dtype::F32)? } else { a.clone() })?;
                let raw = sum_to(at.try_matmul(g)?, b)?;
                Some(if mixed { raw.try_astype(b.dtype())? } else { raw })
            } else {
                None
            };
            vec![da, db]
        }
        Prim::QMatmul { group, bits } => {
            // y = x @ W^T with W = dequantize(...): dx = g @ W read directly from packed weights
            // (docs/FP_CONTRACT_QMATMUL_T.md); the quantised weights are frozen
            let dx = g.try_quantized_matmul_t(&inputs[1], &inputs[2], &inputs[3], group as usize, bits)?;
            vec![Some(sum_to(dx, &inputs[0])?), None, None, None]
        }
        Prim::QMatmulT { group, bits } => {
            let w = Array::try_dequantize(&inputs[1], &inputs[2], &inputs[3], group as usize, bits)?;
            vec![Some(sum_to(g.try_matmul(&w.try_t()?)?, &inputs[0])?), None, None, None]
        }
        Prim::GgufMatmul(fmt) => {
            // y = x @ W^T with W = gguf_dequantize(planes, x dtype): dx = g @ W read directly from
            // packed planes; opt-in `--fast-train` uses T1 `t1_gguf_mm_t` on GPU for Q4_K/Q4_0/MXFP4.
            let use_t1 = dev == crate::Device::Gpu
                && fast_train_quant_dx_enabled()
                && crate::eval::fast_quant_t::supports_t1_gguf_mm_t(fmt);
            let dx = if use_t1 {
                g.try_fast_gguf_matmul_t(fmt, &inputs[1], &inputs[2])?
            } else {
                g.try_gguf_matmul_t(fmt, &inputs[1], &inputs[2])?
            };
            vec![Some(sum_to(dx, &inputs[0])?), None, None]
        }
        Prim::GgufMatmulT(fmt) | Prim::FastGgufMatmulT(fmt) => {
            let (qs, meta) = (&inputs[1], &inputs[2]);
            let shape = vec![qs.shape()[0], fmt.k_of_qs_row(qs.shape()[1]).ok_or_else(|| Error::InvalidArgument(format!("{fmt:?}: qs rows of {} words", qs.shape()[1])))?];
            let w = Array::op(Prim::GgufDequantize(fmt), inputs[0].dtype(), shape, qs.device(), vec![qs.clone(), meta.clone()])?;
            vec![Some(sum_to(g.try_matmul(&w.try_t()?)?, &inputs[0])?), None, None]
        }
        Prim::Concat { axis } => {
            let mut start = 0;
            let mut v = vec![];
            for x in inputs {
                let len = x.shape()[axis];
                v.push(Some(g.try_slice(axis as isize, start, start + len)?));
                start += len;
            }
            v
        }
        Prim::WriteSlice { axis, at } => {
            let src = &inputs[1];
            let len = src.shape()[axis];
            vec![Some(Array::try_write_slice(g, &zeros(src.shape(), dt, dev)?, axis as isize, at)?), Some(g.try_slice(axis as isize, at, at + len)?)]
        }
        Prim::TakeRows => {
            let (table, idx) = (&inputs[0], &inputs[1]);
            vec![Some(Array::try_scatter_add_rows(&zeros(table.shape(), dt, dev)?, idx, g)?), None]
        }
        Prim::TakeAlongLast => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let v = x.shape()[x.ndim() - 1];
            vec![Some(Array::try_scatter_along_last(g, idx, v)?), None]
        }
        Prim::ScatterAlongLast { v } => {
            // out-of-range indices placed nothing: their gradient is 0, not the NaN a gather gives
            let idx = &inputs[1];
            let ones = constant(1.0, dt, dev)?.try_broadcast_to(&[idx.size().max(1), v])?.try_slice(0, 0, idx.size())?;
            let hit = ones.try_reshape(&[idx.shape(), &[v]].concat())?.try_take_along_last(idx)?;
            let mask = hit.try_compare(&hit, CompareOp::Eq)?; // NaN (out of range) != itself
            vec![Some(Array::try_where(&mask, &g.try_take_along_last(idx)?, &c(0.0)?)?), None]
        }
        Prim::ScatterAddRows => {
            let (base, idx, src) = (&inputs[0], &inputs[1], &inputs[2]);
            // out-of-range indices were skipped: their gradient is 0, not the NaN a gather gives
            let ones = constant(1.0, dt, dev)?.try_broadcast_to(&[base.shape()[0], 1])?;
            let hit = ones.try_take_rows(idx)?; // [.., 1]: 1, or NaN where out of range
            let mask = hit.try_compare(&hit, CompareOp::Eq)?;
            let gsrc = Array::try_where(&mask, &g.try_take_rows(idx)?, &c(0.0)?)?;
            vec![Some(g.clone()), None, Some(gsrc.try_reshape(src.shape())?)]
        }
        Prim::Rope { traditional } => {
            // the transpose of a rotation is the rotation by -angle: rope(g, cos, -sin)
            vec![Some(g.try_rope(&inputs[1], &inputs[2].try_neg()?, traditional)?), None, None]
        }
        Prim::Attention { .. } if inputs[1].dtype() != inputs[0].dtype() => {
            return Err(Error::Unsupported("gradient of attention over a 16-bit KV store (an f32 model's default cache, docs/FP_CONTRACT_KV_DTYPE.md): train with hidden_states (no cache) or a cache with store_dtype Some(F32)".into()));
        }
        Prim::Attention { scale_bits, mask } => {
            let scale = f32::from_bits(scale_bits);
            crate::grad_attention::attention_vjp(&inputs[0], &inputs[1], &inputs[2], g, scale, mask)?
        }
        Prim::RelSinkAttention { .. } if inputs[1].dtype() != inputs[0].dtype() => {
            return Err(Error::Unsupported("gradient of relative-sink attention over a 16-bit KV store (an f32 model's default cache, docs/FP_CONTRACT_KV_DTYPE.md): train with hidden_states (no cache) or a cache with store_dtype Some(F32)".into()));
        }
        Prim::RelSinkAttention { tk, offset, window, extent } => {
            let need = [
                active.contains(&inputs[0].ptr_id()),
                active.contains(&inputs[1].ptr_id()),
                active.contains(&inputs[2].ptr_id()),
                active.contains(&inputs[3].ptr_id()),
            ];
            crate::inkling2::rel_sink_attention_vjp_impl(
                &inputs[0],
                &inputs[1],
                &inputs[2],
                &inputs[3],
                g,
                tk as usize,
                offset,
                window,
                extent,
                need,
                true,
            )?
        }
        Prim::SwiGlu => crate::grad_attention::swiglu_vjp(&inputs[0], &inputs[1], g)?,
    })
}

