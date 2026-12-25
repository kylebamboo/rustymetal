//! Cacheless, eval-only per-depth loop exit probe for Inkling 2 Loop (`inkling2_loop`).
//!
//! Runs the shared prelude (`0..core_start`) once, then executes each core pass
//! `k = 1..=num_passes` and yields the post-coda (`core_end..N_phys` + `output_res_query`)
//! pre-`output_norm` hidden state `[T, D]` to the caller closure immediately, dropping each
//! depth's coda state before the next pass begins.
//!
//! Closure inversion keeps `inkling2` strictly decoupled from `nn/arch_dispatch`,
//! `LlamaModel::for_each_exact_logits_chunk`, and `lora::train` (`+0` DAG paths, `54/54` SCC).

use super::forward::{run_coda_and_output_mix, run_layer_cacheless};
use super::{depth_mix_normed, norm_depth_block, tau_table};
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

/// Run an Inkling 2 Loop decoder cachelessly (`cache = None`, `ck = false`, eval/no-grad with
/// LoRA dropout forced off) and invoke `on_depth(pass_1based, &hidden_k)` for every loop exit
/// `pass_1based in 1..=num_passes`, returning `num_passes`.
///
/// - `hidden_k` has shape `[T, hidden_size]` (pre-`output_norm`).
/// - Intermediate exits `k = 1..K-1` receive shallow-cloned `(cur.clone(), blocks.clone())` so
///   coda block pushes never mutate the `blocks` vector entering pass `k + 1`.
/// - The final exit `k = K` moves `(cur, blocks)` directly into [`run_coda_and_output_mix`],
///   producing `0-ULP` bit-identical hidden states to [`super::forward_hidden`].
pub(crate) fn forward_each_loop_depth_hidden<F>(
    model: &LlamaModel,
    tokens: &[u32],
    mut on_depth: F,
) -> Result<usize>
where
    F: FnMut(usize, &Array) -> Result<()>,
{
    let Some(ink) = model.inkling2.as_deref() else {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe requires an Inkling 2 looped model".into(),
        ));
    };
    let cfg = &ink.config;
    let Some(lp) = cfg.loop_cfg.as_ref() else {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe requires a looped Inkling 2 model (loop_cfg is None)".into(),
        ));
    };
    if lp.num_passes == 0 {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe requires num_passes >= 1".into(),
        ));
    }
    if crate::grad::is_tracing() {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe is eval-only and does not support gradient tracing".into(),
        ));
    }
    if super::wsp_probe::is_active() {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe cannot run while an Inkling 2 WSP probe session is active"
                .into(),
        ));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(
            "residual-stream steering is not yet supported on Inkling 2 looped models".into(),
        ));
    }
    if tokens.len() < 2 {
        return Err(Error::InvalidArgument(format!(
            "inkling2 loop depth probe requires at least 2 tokens, got {}",
            tokens.len()
        )));
    }
    if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= cfg.vocab_size_unpadded) {
        return Err(Error::InvalidArgument(format!(
            "token id {bad} >= unpadded vocabulary size {}",
            cfg.vocab_size_unpadded
        )));
    }
    model.check_active_adapter()?;

    let _eval_dropout = crate::lora::dropout_eval_guard();

    let c = &model.config;
    let top_mm = model.effective_matmul();
    let b = 1usize;
    let t = tokens.len();
    let dev = model.device;
    let tau = tau_table(0, t, cfg.log_scale_floor, cfg.log_scale_alpha, dev)?;

    let mut cur = ink
        .tok_norm
        .forward(&model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?)?;
    let mut blocks: Vec<Array> = Vec::new();
    let n_phys = ink.layers.len();

    for ip in 0..lp.core_start {
        cur = run_layer_cacheless(model, ink, ip, ip, &cur, &mut blocks, None, None, &tau)?;
    }
    let prelude = cur.clone();
    let prelude_blocks = blocks.clone();
    let core_len = lp.core_end - lp.core_start;

    for pass in 0..lp.num_passes {
        let prev_bank = if pass > 0 {
            let bank = blocks[prelude_blocks.len() + 1..].to_vec();
            let bank_out_normed = norm_depth_block(&cur, &ink.unit_d)?;
            let bank_dt = cur.dtype();
            cur = prelude.clone();
            blocks = prelude_blocks.clone();
            Some((bank, bank_out_normed, bank_dt))
        } else {
            None
        };

        for ip in lp.core_start..lp.core_end {
            let il = if pass == 0 {
                ip
            } else {
                n_phys + (pass - 1) * core_len + (ip - lp.core_start)
            };
            if let Some((bank, bank_out_normed, bank_dt)) = &prev_bank {
                let ll_idx = ip - lp.core_start;
                let ll = &ink.loop_layers[ll_idx];
                let msgs = depth_mix_normed(bank, bank_out_normed, *bank_dt, &ll.msg_query, top_mm)?;
                cur = run_layer_cacheless(
                    model,
                    ink,
                    il,
                    ip,
                    &cur,
                    &mut blocks,
                    Some(&msgs),
                    Some(ll_idx),
                    &tau,
                )?;
            } else {
                cur = run_layer_cacheless(
                    model, ink, il, ip, &cur, &mut blocks, None, None, &tau,
                )?;
            }
        }

        if pass + 1 == lp.num_passes {
            let hidden_k = run_coda_and_output_mix(
                model, ink, lp.core_end, cur, blocks, &tau, top_mm, b, t,
            )?;
            on_depth(pass + 1, &hidden_k)?;
            break;
        }
        let hidden_k = run_coda_and_output_mix(
            model,
            ink,
            lp.core_end,
            cur.clone(),
            blocks.clone(),
            &tau,
            top_mm,
            b,
            t,
        )?;
        on_depth(pass + 1, &hidden_k)?;
    }

    Ok(lp.num_passes)
}
