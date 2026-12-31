//! Shared backward eligibility for the projection resolved by `try_head_linear`.
//! Eligibility depends on the actual VJP leaves and replay operands, including tied embeddings.

use crate::array::train_trace::{self, Head, HeadOp, Phase, Role, Scope};
use crate::{Array, Device, Dtype, Result};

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
        && route.hidden.is_multiple_of(8)
        && h.offset().is_multiple_of(8)
        && w.offset().is_multiple_of(8)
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

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::grad::value_and_grad;
    use crate::lora::telemetry::KernelTraceGuard;
    use std::sync::atomic::Ordering;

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

        let diagnose = |model: &crate::nn::LlamaModel, active: bool| {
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
        let tied = diagnose(&model, false);
        assert!(tied.to_json().contains(r#""tied":true"#));
        assert!(credited(&tied) > 0);
        let active = diagnose(&model, true);
        assert_eq!(credited(&active), 0);
        assert!(total(&active) > 0);
        model.lm_head = Some(standalone);
        let untied = diagnose(&model, false);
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
        let fallback = diagnose(&model, false);
        assert_eq!(credited(&fallback), 0);
        assert!(total(&fallback) > 0);
    }
}
