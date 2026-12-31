//! Shared backward eligibility for the projection resolved by `try_head_linear`.
//! Eligibility depends on the actual VJP leaves and replay operands, including tied embeddings.

use crate::array::train_trace::{
    self, BF16_OFFSET_ALIGNMENT_ELEMS, Head, HeadOp, Phase, Role, Scope,
};
use crate::nn::Linear;
use crate::{Array, Device, Dtype, Result};

/// The 3A Fast candidate requires a hidden width in multiples of eight channels.
const FAST_HIDDEN_WIDTH_GRANULARITY: usize = 8;

/// Missing output axes disable eligibility. The stock projection validates the weight.
pub(super) fn vocab(head: &Linear) -> usize {
    match head {
        Linear::Dense { w, .. } | Linear::Quantized { wq: w, .. } => {
            w.shape().first().copied().unwrap_or(0)
        }
        Linear::Gguf { w, .. } => w.rows(),
    }
}

pub(super) fn geometry(h: &Array, vocab: usize, tied: bool, rows: (usize, usize)) -> Head {
    Head {
        tied,
        rows,
        hidden: h.shape()[1],
        vocab,
        exact: false,
        fast: false,
    }
}

pub(super) fn classify_dense(
    mut route: Head,
    h: &Array,
    w: &Array,
    has_bias: bool,
    active_projection: bool,
    full_vocab: bool,
) -> Head {
    route.exact = !has_bias
        && !active_projection
        && full_vocab
        && h.device() == Device::Gpu
        && w.device() == Device::Gpu
        && h.dtype() == Dtype::BF16
        && w.dtype() == Dtype::BF16
        && w.shape() == [route.vocab, route.hidden]
        && route.hidden != 0
        && route.vocab != 0
        && h.shape() == [route.rows.1 - route.rows.0, route.hidden]
        && h.shape()[0] != 0
        && h.is_row_major()
        && w.is_row_major()
        && h.offset()
            .checked_add(h.size())
            .is_some_and(|end| u32::try_from(end).is_ok())
        && w.offset()
            .checked_add(w.size())
            .is_some_and(|end| u32::try_from(end).is_ok())
        && cfg!(target_os = "macos");
    route.fast = route.exact
        && route.hidden.is_multiple_of(FAST_HIDDEN_WIDTH_GRANULARITY)
        && h.offset().is_multiple_of(BF16_OFFSET_ALIGNMENT_ELEMS)
        && w.offset().is_multiple_of(BF16_OFFSET_ALIGNMENT_ELEMS)
        && crate::context().is_ok_and(|ctx| ctx.caps.simdgroup_bf16);
    route
}

pub(super) fn replay(route: Head, op: HeadOp) -> Scope {
    Scope::with(|tag| {
        tag.phase = Phase::Replay;
        tag.role = Role::Head(route, op);
    })
}

pub(super) fn replay_tail(
    route: Head,
    raw: &Array,
    bias: Option<&Array>,
    idx: &Array,
    post: crate::muse::HeadPost,
) -> Result<Array> {
    let logits = {
        let _post = replay(route, HeadOp::Post);
        let y = match bias {
            Some(b) => raw.try_binary(b, crate::BinaryOp::Add)?,
            None => raw.clone(),
        };
        post.apply(&y)?.try_astype(Dtype::F32)?
    };
    let _tail = replay(route, HeadOp::Tail);
    logits
        .try_log_softmax(-1)?
        .try_take_along_last(idx)?
        .try_neg()
}

pub(super) fn hidden_gradient(route: Head) -> Scope {
    train_trace::role(Role::Head(route, HeadOp::HiddenGradient))
}

#[cfg(test)]
#[test]
fn stage0_scalar_dense_head_returns_stock_loss_error() {
    use crate::lora::train_probe::tests_fixtures::tiny_qwen3_model_on;
    let _serial = crate::alloc::fault::GPU_COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut model = tiny_qwen3_model_on(1, false, Device::Cpu);
    model.lm_head = Some(Linear::Dense {
        w: Array::scalar(0.0, Device::Cpu)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap(),
        bias: None,
    });
    assert!(train_trace::owner().is_none());
    let result = crate::lora::loss(&model, &[0, 1], &[false, true]);
    assert!(matches!(
        result,
        Err(crate::Error::InvalidArgument(message))
            if message == "matmul needs rank >= 2 operands, got [1, 16] and []"
    ));
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::BinaryOp;
    use crate::array::Prim;
    use crate::grad::value_and_grad;
    use crate::lora::telemetry::KernelTraceGuard;
    use std::collections::HashSet;
    use std::sync::atomic::Ordering;

    fn unview(a: &Array) -> Option<(Array, Prim, Vec<Array>)> {
        let (prim, inputs) = a.pending()?;
        if prim == Prim::View {
            unview(inputs.first()?)
        } else {
            Some((a.clone(), prim, inputs))
        }
    }

    fn assert_tail_joins(grads: &[Array], eligible: bool, tied: bool) {
        let mut seen = HashSet::new();
        let mut stack = grads.to_vec();
        let mut chunks = Vec::new();
        let add = Prim::Binary(BinaryOp::Add);
        while let Some(node) = stack.pop() {
            if !seen.insert(node.ptr_id()) {
                continue;
            }
            let Some((prim, inputs)) = node.pending() else {
                continue;
            };
            stack.extend(inputs.iter().cloned());
            // Find the post-tail cast to BF16, then both additions upstream of it:
            // the Max VJP adds its Where result to the shifted (scatter + exp VJP) join.
            if prim != Prim::Cast || node.dtype() != Dtype::BF16 {
                continue;
            }
            let Some((max_join, op, max_ins)) = unview(&inputs[0]) else {
                continue;
            };
            if op != add {
                continue;
            }
            let Some((shift_join, shift_op, shift_ins)) = unview(&max_ins[0]) else {
                continue;
            };
            let op_of = |x: &Array| unview(x).map(|(_, p, _)| p);
            if op_of(&max_ins[1]) != Some(Prim::Where)
                || shift_op != add
                || !matches!(op_of(&shift_ins[0]), Some(Prim::ScatterAlongLast { .. }))
                || op_of(&shift_ins[1]) != Some(Prim::Binary(BinaryOp::Mul))
            {
                continue;
            }
            let Some(post) = node.0.train_trace.as_deref() else {
                panic!("missing provenance on the post-tail cast");
            };
            let Role::Head(route, HeadOp::Post) = post.role else {
                panic!("expected the stock post-tail cast");
            };
            assert_eq!(post.phase, Phase::Backward);
            assert_eq!(route.tied, tied);
            assert_eq!(route.exact, eligible);
            assert!(eligible || !route.fast);
            for join in [max_join, shift_join] {
                let Some(tag) = join.0.train_trace.as_deref() else {
                    panic!("missing provenance on a log-softmax cotangent add");
                };
                assert_eq!(tag.phase, Phase::Backward);
                assert_eq!(
                    tag.role,
                    if eligible {
                        Role::Head(route, HeadOp::Tail)
                    } else {
                        Role::Other
                    }
                );
            }
            chunks.push(route.rows);
        }
        chunks.sort_unstable();
        assert_eq!(chunks, [(0, 8), (8, 16), (16, 17)]);
    }

    #[test]
    fn stage0_head_gate_matches_dispatch_eligibility() {
        let _serial = crate::alloc::fault::GPU_COUNTERS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut model =
            crate::lora::train_probe::tests_fixtures::tiny_qwen3_model_on(1, false, Device::Gpu);
        let standalone = model.lm_head.take().unwrap();
        let dev = Device::Gpu;
        let x = Array::from_slice(&[0.25f32; 17 * 16], &[17, 16], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        x.eval().unwrap();
        struct ChunkReset;
        impl Drop for ChunkReset {
            fn drop(&mut self) {
                super::super::LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
            }
        }
        let _reset = ChunkReset;
        super::super::LOSS_CHUNK_ROWS_FORCE.store(8, Ordering::Relaxed);

        let diagnose = |model: &crate::nn::LlamaModel, active: bool, eligible: bool| {
            let head = model.try_head_linear().unwrap();
            let crate::nn::Linear::Dense { w, .. } = head else {
                panic!("dense fixture")
            };
            w.eval().unwrap();
            let trace = KernelTraceGuard::enter_attributed(1);
            let mut leaves = vec![x.clone()];
            if active {
                leaves.push(w.clone());
            }
            let (loss, grads) = value_and_grad(
                |p| super::super::target_nlls(model, &p[0], &[1; 17])?.try_sum(-1),
                &leaves,
            )
            .unwrap();
            assert_tail_joins(&grads, eligible, model.lm_head.is_none());
            let roots: Vec<_> = grads.iter().chain([&loss]).collect();
            crate::eval(&roots).unwrap();
            trace.finish().stage0_attribution.unwrap().to_json()
        };
        let credited = |report: &crate::json::Json| {
            report
                .get("candidates")
                .unwrap()
                .get("3A Exact")
                .unwrap()
                .get("gpu_ns")
                .unwrap()
                .as_u64()
                .unwrap()
        };
        let total = |report: &crate::json::Json| {
            report
                .get("step")
                .unwrap()
                .get("gpu_ns")
                .unwrap()
                .as_u64()
                .unwrap()
        };
        let tied = diagnose(&model, false, true);
        assert!(tied.to_json().contains(r#""tied":true"#));
        assert!(credited(&tied) > 0);
        let active = diagnose(&model, true, false);
        assert_eq!(credited(&active), 0);
        assert!(total(&active) > 0);
        model.lm_head = Some(standalone);
        let untied = diagnose(&model, false, true);
        assert!(untied.to_json().contains(r#""tied":false"#));
        assert!(credited(&untied) > 0);

        let crate::nn::Linear::Dense { w, .. } = model.lm_head.as_ref().unwrap() else {
            panic!("dense fixture")
        };
        let route = geometry(&x, w.shape()[0], false, (0, 17));
        let noncontiguous = w
            .try_t()
            .unwrap()
            .try_contiguous()
            .unwrap()
            .try_t()
            .unwrap();
        model.lm_head = Some(crate::nn::Linear::Dense {
            w: noncontiguous.clone(),
            bias: None,
        });
        assert!(!classify_dense(route, &x, &noncontiguous, false, false, true).exact);
        let fallback = diagnose(&model, false, false);
        assert_eq!(credited(&fallback), 0);
        assert!(total(&fallback) > 0);
    }

    #[test]
    fn stage0_dense_head_offset_alignment_only_gates_fast() {
        let _serial = crate::alloc::fault::GPU_COUNTERS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dev = Device::Gpu;
        let backing = Array::from_slice(&[0.25f32; 16 * 8 + 8], &[16 * 8 + 8], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        let view = |offset, rows| {
            backing
                .try_slice(0, offset, offset + rows * 8)
                .unwrap()
                .try_reshape(&[rows, 8])
                .unwrap()
        };
        let simdgroup_bf16 = crate::context().unwrap().caps.simdgroup_bf16;
        for (h_offset, w_offset, aligned) in [(8, 8, true), (1, 8, false), (8, 1, false)] {
            let (h, w) = (view(h_offset, 2), view(w_offset, 16));
            let route = classify_dense(geometry(&h, 16, false, (0, 2)), &h, &w, false, false, true);
            assert_eq!((h.offset(), w.offset()), (h_offset, w_offset));
            assert!(route.exact);
            assert_eq!(route.fast, aligned && simdgroup_bf16);
        }
    }
}
