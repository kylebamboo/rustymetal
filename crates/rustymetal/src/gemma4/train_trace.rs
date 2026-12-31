//! Diagnostic tags for the no-cache Exact text attention route.
use super::{Gemma4Env, Gemma4Extra, LlamaModel, image_rows_noncausal};
use crate::array::train_trace::{self, Attention, Role, Scope};
use crate::{Array, AttnImpl, AttnMask, Dtype, Result};

/// The first 3B Fast candidate is scoped to Gemma 4 SWA heads of this width.
const FAST_SWA_HEAD_DIM: usize = 256;
/// The 3B Fast candidate's causal window in key positions.
const FAST_SWA_WINDOW: u32 = 1024;

pub(super) fn projections(layer: usize) -> Scope {
    train_trace::role(Role::Decoder(layer))
}

pub(super) fn experts(layer: usize) -> Scope {
    train_trace::role(Role::Moe(layer))
}

pub(super) fn attend(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    env: &Gemma4Env,
    layer: usize,
    window: u32,
    (q, k, v): (&Array, &Array, &Array),
) -> Result<Array> {
    let mask = AttnMask::Causal {
        offset: env.off32,
        window,
    };
    let o = {
        let _attention = Scope::with(|tag| {
            let resident = model.check_replay_supported().is_ok();
            tag.role = Role::AttentionForward(Attention {
                layer,
                mask,
                dim: q.shape()[3],
                q_heads: q.shape()[1],
                kv_heads: k.shape()[1],
                batch: q.shape()[0],
                dtype: q.dtype(),
                resident,
                eligible: resident
                    && window == FAST_SWA_WINDOW
                    && q.shape()[3] == FAST_SWA_HEAD_DIM
                    && q.dtype() == Dtype::BF16
                    && env.img_spans.is_empty()
                    && env.ple_all.is_none()
                    && g4.config.num_kv_shared_layers == 0,
                scale_bits: 1.0f32.to_bits(),
                query: (0, q.shape()[2]),
                keys: (0, k.shape()[2]),
            });
        });
        AttnImpl::Exact.attend(q, k, v, 1.0, mask)?
    };
    image_rows_noncausal(o, q, k, v, &env.img_spans, env.offset, window)
}
