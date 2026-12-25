//! Chunked replay of Qwen4 multi-stream residuals.

use super::LlamaModel;
use crate::{Array, Error, Result};

/// Replay cacheless Qwen4 blocks from the multi-stream residual boundary.
pub(super) fn hidden_qwen4(
    model: &LlamaModel,
    q4: &crate::qwen4::Qwen4Extra,
    tokens: &[u32],
    b: usize,
    rope_len: Option<u64>,
) -> Result<Array> {
    model.check_replay_supported()?;
    if model.exec_mode != crate::ExecMode::Exact {
        return Err(Error::InvalidArgument("Qwen4 activation checkpointing requires ExecMode::Exact".into()));
    }
    let (env, mut x) = crate::qwen4::Qwen4Env::new(model, q4, tokens, b, rope_len, model.layers.len().saturating_sub(1))?;
    for lo in (0..model.layers.len()).step_by(model.checkpoint_every) {
        let hi = lo.saturating_add(model.checkpoint_every).min(model.layers.len());
        let replay = {
            let env = env.clone();
            move |m: &LlamaModel, x: &Array| env.chunk(m, lo, hi, x)
        };
        let y = replay(model, &x)?;
        crate::eval(&[&y])?;
        crate::checkpoint::register_chunk(model, lo, hi, &x, &y, replay)?;
        x = y;
    }
    env.readout(q4, &x)
}
