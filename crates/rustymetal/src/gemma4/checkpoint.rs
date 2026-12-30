//! Uncached, untapped Gemma 4 activation checkpointing (legacy contiguous `checkpoint_every`
//! intervals and Slice-1 selective `checkpoint_mask` singletons;
//! `docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §§1, 1.4).

use super::{Gemma4Env, Gemma4Extra, gemma4_layer};
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

/// Run Gemma 4's uncached, untapped checkpointed forward under either `checkpoint_mask`
/// (singleton `[i, i + 1)` replay for `mask[i] == true`, live traced layer for `mask[i] == false`)
/// or legacy contiguous `[lo, min(lo + N, n))` interval chunks.
pub(super) fn forward_hidden_checkpointed(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    env: &Gemma4Env,
    mut x: Array,
    n: usize,
) -> Result<(Array, Vec<Option<Array>>)> {
    model.validate_checkpoint_schedule()?;
    let c = &model.config;
    if let Some(mask) = model.checkpoint_mask.as_deref() {
        model.check_replay_supported()?;
        for (i, &selected) in mask.iter().enumerate() {
            let mut dummy = Vec::new();
            let mut next_h = None;
            if selected {
                let x_in = x.clone();
                let xc = gemma4_layer(model, g4, env, &x, i, None, &mut dummy, &mut next_h, i + 1, false)?.0;
                let env_c = env.clone();
                crate::checkpoint::register_chunk(model, i, i + 1, &x_in, &xc, move |snap, xin| {
                    let g4c = snap
                        .gemma4
                        .as_deref()
                        .ok_or_else(|| Error::Internal("checkpoint replay lost Gemma 4 extra".into()))?;
                    let mut dummy = Vec::new();
                    let mut next_h = None;
                    Ok(gemma4_layer(snap, g4c, &env_c, xin, i, None, &mut dummy, &mut next_h, i + 1, false)?.0)
                })?;
                x = xc;
            } else {
                x = gemma4_layer(model, g4, env, &x, i, None, &mut dummy, &mut next_h, i + 1, false)?.0;
            }
        }
        return Ok((x.try_reshape(&[env.b * env.t, c.hidden_size])?, vec![None; n]));
    }
    let every = model.checkpoint_every.max(1);
    let mut lo = 0;
    while lo < n {
        let hi = (lo + every).min(n);
        let x_in = x.clone();
        let mut xc = x;
        let mut dummy = Vec::new();
        let mut next_h = None;
        for i in lo..hi {
            xc = gemma4_layer(model, g4, env, &xc, i, None, &mut dummy, &mut next_h, hi, false)?.0;
        }
        let env_c = env.clone();
        crate::checkpoint::register_chunk(model, lo, hi, &x_in, &xc, move |snap, xin| {
            let g4c = snap
                .gemma4
                .as_deref()
                .ok_or_else(|| Error::Internal("checkpoint replay lost Gemma 4 extra".into()))?;
            let mut y = xin.clone();
            let mut dummy = Vec::new();
            let mut next_h = None;
            for i in lo..hi {
                y = gemma4_layer(snap, g4c, &env_c, &y, i, None, &mut dummy, &mut next_h, hi, false)?.0;
            }
            Ok(y)
        })?;
        x = xc;
        lo = hi;
    }
    Ok((x.try_reshape(&[env.b * env.t, c.hidden_size])?, vec![None; n]))
}
