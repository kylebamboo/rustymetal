//! High-level eval-only per-depth loop exit NLL probe for Inkling 2 Loop models.
//!
//! Kept as a dedicated leaf submodule under `crate::nn` (keeping `nn/arch_dispatch.rs` untouched)
//! that drives [`crate::inkling2::forward_each_loop_depth_hidden`] with a closure calling
//! [`LlamaModel::for_each_exact_logits_chunk`] so each depth's `[T, D]` hidden state is scored
//! and dropped immediately before loop pass `k + 1` starts.

use super::LlamaModel;
use crate::{Array, Dtype, Error, Result};

/// Evaluate exact chunked F32 mean next-token NLL across every loop depth `k = 1..=num_passes`
/// of an Inkling 2 Loop model in a single shared-prelude, cacheless, eval-only pass (LoRA dropout
/// forced off; active LoRA adapters and in-place WSP edits respected).
///
/// - `tokens`: token sequence of length `T >= 2` (every id `< vocab_size_unpadded`).
/// - `mask`: boolean mask of length `T - 1` aligned to next-token targets `target[i] = tokens[i + 1]`
///   predicted from hidden row `i` (`0 <= i < T - 1`). At least one entry must be `true`.
/// - Returns `Vec<f32>` of length `num_passes`, where index `k - 1` is the mean F32 NLL
///   (accumulated in ascending token order in `f64`, divided by `n_scored as f64`, cast to `f32`)
///   at loop depth `k`.
/// - The final depth `k = num_passes` (`out[num_passes - 1]`) matches standard cacheless
///   `forward_hidden` + `for_each_exact_logits_chunk` to `0 ULP`.
pub fn inkling2_loop_depth_nlls(
    model: &LlamaModel,
    tokens: &[u32],
    mask: &[bool],
) -> Result<Vec<f32>> {
    let Some(ink) = model.inkling2.as_deref() else {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe requires an Inkling 2 looped model".into(),
        ));
    };
    let Some(lp) = ink.config.loop_cfg.as_ref() else {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe requires a looped Inkling 2 model (loop_cfg is None)".into(),
        ));
    };
    if lp.num_passes == 0 {
        return Err(Error::Unsupported(
            "inkling2 loop depth probe requires num_passes >= 1".into(),
        ));
    }
    let t = tokens.len();
    if t < 2 {
        return Err(Error::InvalidArgument(format!(
            "inkling2 loop depth probe requires at least 2 tokens, got {t}"
        )));
    }
    if mask.len() != t - 1 {
        return Err(Error::InvalidArgument(format!(
            "inkling2 loop depth probe mask length {} != tokens.len() - 1 ({})",
            mask.len(),
            t - 1
        )));
    }
    let v_unpad = ink.config.vocab_size_unpadded;
    if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= v_unpad) {
        return Err(Error::InvalidArgument(format!(
            "token id {bad} >= unpadded vocabulary size {v_unpad}"
        )));
    }

    let mut row_indices: Vec<u32> = Vec::new();
    let mut target_ids: Vec<u32> = Vec::new();
    for (i, &keep) in mask.iter().enumerate() {
        if keep {
            let row = u32::try_from(i)
                .map_err(|_| Error::Unsupported("sequence beyond 2^32 tokens".into()))?;
            row_indices.push(row);
            target_ids.push(tokens[i + 1]);
        }
    }
    let n_scored = target_ids.len();
    if n_scored == 0 {
        return Err(Error::InvalidArgument(
            "inkling2 loop depth probe mask selects no target tokens".into(),
        ));
    }

    let dev = model.device;
    let all_scored = n_scored == t - 1;
    let rows_arr = if all_scored {
        None
    } else {
        Some(Array::from_indices(&row_indices, &[n_scored], dev)?)
    };

    let mut nlls = Vec::with_capacity(lp.num_passes);
    let n_passes = crate::inkling2::forward_each_loop_depth_hidden(model, tokens, |_depth, hidden_k| {
        let h_tgt = if all_scored {
            hidden_k.try_slice(0, 0, t - 1)?
        } else {
            let rows = rows_arr.as_ref().ok_or_else(|| {
                Error::Internal("inkling2_loop_depth_nlls missing gather index array".into())
            })?;
            hidden_k.try_take_rows(rows)?
        };
        let mut sum_nll = 0.0_f64;
        model.for_each_exact_logits_chunk(&h_tgt, |row_start, chunk_logits| {
            let chunk_len = chunk_logits.shape()[0];
            let chunk_targets = &target_ids[row_start..row_start + chunk_len];
            let idx = Array::from_indices(chunk_targets, &[chunk_len], dev)?;
            let nll_chunk = chunk_logits
                .try_astype(Dtype::F32)?
                .try_log_softmax(-1)?
                .try_take_along_last(&idx)?
                .try_neg()?;
            for v in nll_chunk.to_vec()? {
                sum_nll += f64::from(v);
            }
            Ok(())
        })?;
        nlls.push((sum_nll / (n_scored as f64)) as f32);
        Ok(())
    })?;
    if nlls.len() != n_passes {
        return Err(Error::Internal(format!(
            "inkling2_loop_depth_nlls produced {} depths, expected {n_passes}",
            nlls.len()
        )));
    }
    Ok(nlls)
}
