//! Shared decoder activation taps and token-row selection.

use crate::{Array, Error, Result};

fn inv(msg: impl Into<String>) -> Error { Error::InvalidArgument(msg.into()) }

/// Captured Exact-tier pre-`o_proj` attention input for one attention layer (`[Q, H * head_dim]`),
/// post-`P @ V`, post-`output_gate` (`o ⊙ σ(gate)` when `a.output_gate == true`), and post-`o_proj`
/// IA³ `scale_input` when attached (`docs/FP_CONTRACT_WSP.md` §2.3).
#[derive(Clone)]
pub struct AttentionOInputTap {
    pub layer: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    /// Pre-`o_proj` activation `[Q, H * head_dim]` in model activation dtype `dt`.
    pub o_input: Array,
}

/// Captured pre-`down` / pre-`down_exps` MLP activation(s) for one decoder layer.
#[derive(Clone)]
pub struct MlpActivationTap {
    pub layer: usize,
    pub kind: MlpActivationKind,
}

/// Architecture-specific pre-`down` / pre-`down_exps` activation payload of [`MlpActivationTap`].
#[derive(Clone)]
pub enum MlpActivationKind {
    /// Dense MLP (`FeedForward::Dense` or Gemma 4 dense): `[Q, I]` post-SwiGLU/GeGLU
    /// (including gate/up adapters and `down_proj` feedforward IA³ `scale_input`).
    Dense { act: Array },
    /// Standard `FeedForward::Moe` (`SparseMoe`): routing `(idx: U32 [Q, K], weights: dt [Q, K])`,
    /// pre-`down` `expert_act: dt [Q, K, I_e]`, optional pre-`shared.down` `shared_act: dt [Q, I_s]`,
    /// and optional per-token shared-expert sigmoid gate `shared_gate: dt [Q, 1]` (`σ(w_gate^T h_t)`).
    Moe {
        idx: Array,
        weights: Array,
        expert_act: Array,
        shared_act: Option<Array>,
        shared_gate: Option<Array>,
    },
    /// Gemma 4 parallel dense + `Gemma4MoeBranch`: `dense_act` pre-`mlp.down`, `idx`/`weights`
    /// routed from post-attention residual `u` (not `h_mlp`), and `expert_act` pre-`down_exps`
    /// (`down_exps_scale` excluded).
    Gemma4Parallel {
        dense_act: Array,
        idx: Array,
        weights: Array,
        expert_act: Array,
    },
}

pub(crate) fn validate_positions(pos: &[usize], t: usize, name: &str) -> Result<()> {
    if pos.is_empty() {
        return Err(inv(format!("{name} must be non-empty")));
    }
    let mut prev: Option<usize> = None;
    for &p in pos {
        if p >= t {
            return Err(inv(format!("{name} position {p} out of range for {t} tokens")));
        }
        if let Some(pr) = prev
            && p <= pr
        {
            return Err(inv(format!("{name} must be strictly increasing without duplicates (got {pr} then {p})")));
        }
        prev = Some(p);
    }
    Ok(())
}

/// Gather leading token axis `[T, ...]` at `pos` into a contiguous `[Q, ...]` buffer so large
/// `[T, ...]` intermediates are not retained across streaming eval flushes.
pub(crate) fn gather_leading_rows(x: &Array, pos: Option<&[usize]>) -> Result<Array> {
    let Some(ps) = pos else {
        return Ok(x.clone());
    };
    let t = x.shape()[0];
    let q_len = ps.len();
    let p_min = ps[0];
    let p_max = ps[q_len - 1];
    if p_max - p_min + 1 == q_len {
        if p_min == 0 && q_len == t {
            return Ok(x.clone());
        }
        return x.try_slice(0, p_min, p_max + 1)?.try_contiguous();
    }
    let tail: Vec<usize> = x.shape()[1..].to_vec();
    let row_elems: usize = tail.iter().product();
    let idx_u32: Vec<u32> = ps
        .iter()
        .map(|&p| u32::try_from(p).map_err(|_| inv(format!("token position {p} beyond u32::MAX"))))
        .collect::<Result<_>>()?;
    let idx_arr = Array::from_indices(&idx_u32, &[q_len], x.device())?;
    let gathered = x.try_reshape(&[t, row_elems])?.try_take_rows(&idx_arr)?;
    let mut out_shape = Vec::with_capacity(1 + tail.len());
    out_shape.push(q_len);
    out_shape.extend_from_slice(&tail);
    gathered.try_reshape(&out_shape)
}

pub(crate) fn push_mlp_tap_arrays<'a>(tap: &'a MlpActivationTap, out: &mut Vec<&'a Array>) {
    match &tap.kind {
        MlpActivationKind::Dense { act } => out.push(act),
        MlpActivationKind::Moe { idx, weights, expert_act, shared_act, shared_gate } => {
            out.push(idx);
            out.push(weights);
            out.push(expert_act);
            if let Some(sh) = shared_act {
                out.push(sh);
            }
            if let Some(sg) = shared_gate {
                out.push(sg);
            }
        }
        MlpActivationKind::Gemma4Parallel { dense_act, idx, weights, expert_act } => {
            out.push(dense_act);
            out.push(idx);
            out.push(weights);
            out.push(expert_act);
        }
    }
}
