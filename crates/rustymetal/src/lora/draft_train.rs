//! Optimization and custom reverse-mode loss for a frozen-target draft trainer.

use crate::grad::{register_custom_vjp, value_and_grad};
use crate::mtp::sidecar::train::{self, LOSS_BYTES, LOSS_CHUNK_ROWS, TeacherRow, TrainOptions};
use crate::nn::{LlamaModel, draft_checkpoint::DraftCheckpoint};
use crate::optim::{AdamW, grad_norm};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use reference::ops;

/// Distill a sidecar decoder and return its detached parameters for export.
pub fn train_draft_head(
    target: &LlamaModel,
    tokenizer_sha256: [u8; 32],
    data: &[Vec<u32>],
    options: TrainOptions,
) -> Result<DraftCheckpoint> {
    let mut optimizer = None;
    train::train(
        target,
        tokenizer_sha256,
        data,
        options,
        top_k_kl,
        |params, objective| {
            let (value, grads) = value_and_grad(objective, params)?;
            let opt = match optimizer.as_mut() {
                Some(opt) => opt,
                None => optimizer.insert(AdamW::new(params, options.lr, 0.0)?),
            };
            commit_step(opt, params, &value, &grads)
        },
    )
}

fn top_k_kl(logits: &Array, teacher: &[TeacherRow]) -> Result<Array> {
    let &[n, vocab] = logits.shape() else {
        return Err(Error::Internal(
            "draft-train: expected rank-2 student logits".into(),
        ));
    };
    let cells = n
        .checked_mul(vocab)
        .filter(|&c| n <= LOSS_CHUNK_ROWS && c <= LOSS_BYTES / 4)
        .ok_or_else(|| Error::Unsupported("draft-train: top-K KL tile exceeds 128 MiB".into()))?;
    let dev = logits.device();
    let ids = teacher
        .iter()
        .enumerate()
        .flat_map(|(i, t)| t.ids.iter().map(move |&id| (i * vocab) as u32 + id))
        .collect::<Vec<_>>();
    let probs = teacher
        .iter()
        .flat_map(|t| t.probs.iter().copied())
        .collect::<Vec<_>>();
    let idx = Array::from_indices(&ids, &[ids.len()], dev)?;
    let p = Array::from_slice(&probs, &[probs.len(), 1], dev)?;
    let z = logits.try_astype(Dtype::F32)?;
    let log_q = z
        .try_log_softmax(-1)?
        .try_reshape(&[cells, 1])?
        .try_take_rows(&idx)?;
    // Sum p log(p) on the frozen teacher, with the continuous p=0 convention.
    let entropy_term = probs.iter().filter(|&&p| p > 0.0).fold(0.0, |sum, &p| {
        ops::add(sum, ops::mul(p, reference::math::log_f32(p)))
    });
    let cross = p
        .try_binary(&log_q, BinaryOp::Mul)?
        .try_sum_axes(&[0, 1], false)?;
    let inv = Array::scalar(ops::div(1.0, n as f32), dev)?;
    let loss = Array::scalar(entropy_term, dev)?
        .try_binary(&cross, BinaryOp::Sub)?
        .try_binary(&inv, BinaryOp::Mul)?;
    let primal = logits.clone();
    register_custom_vjp(&loss, vec![logits.clone()], move |g, _| {
        let zero = Array::scalar(0.0, dev)?.try_broadcast_to(&[cells, 1])?;
        let p = Array::try_scatter_add_rows(&zero, &idx, &p)?.try_reshape(&[n, vocab])?;
        let diff = z.try_softmax(-1)?.try_binary(&p, BinaryOp::Sub)?;
        let cotangent = diff.try_binary(&g.try_binary(&inv, BinaryOp::Mul)?, BinaryOp::Mul)?;
        Ok(vec![Some(cotangent.try_astype(primal.dtype())?)])
    });
    Ok(loss)
}

fn commit_step(
    opt: &mut AdamW,
    params: &mut Vec<Array>,
    value: &Array,
    grads: &[Array],
) -> Result<(f32, f32)> {
    let loss = value.to_vec()?[0];
    if !loss.is_finite() {
        return Err(Error::InvalidArgument(
            "draft-train: non-finite loss; AdamW step discarded".into(),
        ));
    }
    let norm = grad_norm(grads)?.to_vec()?[0];
    if !norm.is_finite() {
        return Err(Error::InvalidArgument(
            "draft-train: non-finite grad_norm; AdamW step discarded".into(),
        ));
    }
    let mut next_opt = opt.clone();
    let next_params = next_opt.step(params, grads)?;
    let mut roots = next_opt.state();
    roots.extend(&next_params);
    crate::eval(&roots)?;
    *params = next_params;
    *opt = next_opt;
    Ok((loss, norm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn sidecar_sparse_kl_scatter_has_the_closed_form_gradient() -> Result<()> {
        let logits = Array::from_slice(&[0.0; 8], &[2, 4], Device::Cpu)?;
        let teacher = [
            TeacherRow {
                ids: vec![0, 2],
                probs: vec![0.75, 0.25],
            },
            TeacherRow {
                ids: vec![1, 3],
                probs: vec![0.5, 0.5],
            },
        ];
        let (loss, grad) = value_and_grad(|p| top_k_kl(&p[0], &teacher), &[logits])?;
        assert!(loss.to_vec()?[0].is_finite());
        assert_eq!(
            grad[0].to_vec()?,
            [-0.25, 0.125, 0.0, 0.125, 0.125, -0.125, 0.125, -0.125]
        );
        let vocab = LOSS_BYTES / 4 / LOSS_CHUNK_ROWS;
        let huge =
            Array::scalar(0.0, Device::Cpu)?.try_broadcast_to(&[LOSS_CHUNK_ROWS, vocab + 1])?;
        assert!(matches!(top_k_kl(&huge, &[]), Err(Error::Unsupported(_))));
        Ok(())
    }

    #[test]
    fn sidecar_adamw_rollback_preserves_all_bits_after_nan() -> Result<()> {
        let device = Device::Cpu;
        let mut params = vec![Array::from_slice(&[1.0, -2.0], &[2], device)?];
        let mut opt = AdamW::new(&params, 3e-4, 0.0)?;
        let finite = Array::scalar(1.0, device)?;
        let g = Array::from_slice(&[0.5, -0.5], &[2], device)?;
        commit_step(&mut opt, &mut params, &finite, std::slice::from_ref(&g))?;
        let before = opt
            .state()
            .into_iter()
            .chain(params.iter())
            .map(Array::to_bits)
            .collect::<Result<Vec<_>>>()?;
        let bad = Array::scalar(f32::NAN, device)?;
        assert!(commit_step(&mut opt, &mut params, &bad, &[g]).is_err());
        let bad_grad = bad.try_broadcast_to(&[2])?;
        assert!(commit_step(&mut opt, &mut params, &finite, &[bad_grad]).is_err());
        assert_eq!(opt.steps(), 1);
        assert_eq!(
            opt.state()
                .into_iter()
                .chain(params.iter())
                .map(Array::to_bits)
                .collect::<Result<Vec<_>>>()?,
            before
        );
        Ok(())
    }
}
