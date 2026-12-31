use crate::dpo::rl::{RewardRequest, RlPrompt, RlTrainer, rollout};
use crate::dpo::vfdpo::exact_logits;
use crate::grad::vjp;
use crate::lora::{scalar_value, score_online_row, tempered_target_nlls};
use crate::nn::LlamaModel;
use crate::optim::LrSchedule;
use crate::tokenizer::Tokenizer;
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};
use reference::{fp, math::exp_f32, ops, reduce::sum_row_f32};

pub fn check_tempered_head(model: &LlamaModel) -> Result<Vec<u32>> {
    const TARGET: u32 = 3;
    const TEMP: f32 = 0.75;
    const SEED: f32 = -0.3125;
    let device = model.device;
    let width = model.config.hidden_size;
    let input = (0..width)
        .map(|i| ops::mul(ops::sub((i % 9) as f32, 4.0), 0.125))
        .collect::<Vec<_>>();
    let hidden = Array::from_slice(&input, &[1, width], device)?.try_astype(Dtype::BF16)?;
    let project = |p: &[Array]| {
        let normalized = model.norm_hidden_for_logits(&p[0])?;
        let logits = model
            .try_head_linear()?
            .forward_with(&normalized, MatmulImpl::Exact)?;
        Ok(vec![model.head_post().apply(&logits)?])
    };
    let raw = project(std::slice::from_ref(&hidden))?.remove(0);
    let scaled = raw
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(TEMP, device)?, BinaryOp::Div)?;
    // The shift is constant in the explicit graph, as it is for the packed head.
    let peak = Array::from_slice(&scaled.try_max(-1)?.to_vec()?, &[1], device)?;
    let ids = Array::from_indices(&[TARGET], &[1], device)?;
    let seed = Array::from_slice(&[SEED], &[1], device)?;
    let (explicit, head_grad) = vjp(
        |p| {
            let z = p[0]
                .try_astype(Dtype::F32)?
                .try_binary(&Array::scalar(TEMP, device)?, BinaryOp::Div)?;
            let y = z.try_binary(&peak, BinaryOp::Sub)?;
            let l = y.try_exp()?.try_sum_axes(&[-1], true)?.try_log()?;
            Ok(vec![
                y.try_binary(&l, BinaryOp::Sub)?
                    .try_take_along_last(&ids)?
                    .try_neg()?,
            ])
        },
        std::slice::from_ref(&raw),
        std::slice::from_ref(&seed),
    )?;
    let maximum = scalar_value(&peak)?;
    let mass = raw
        .to_vec()?
        .into_iter()
        .map(|r| exp_f32(ops::sub(ops::div(r, TEMP), maximum)))
        .collect::<Vec<_>>();
    let grad_mass = ops::div(SEED, sum_row_f32(&mass));
    let expected_head = mass.into_iter().enumerate().map(|(i, e)| {
        let z = ops::mul(grad_mass, e);
        let delta = if i == TARGET as usize {
            ops::sub(z, SEED)
        } else {
            z
        };
        u32::from(fp::f32_to_bf16(ops::div(delta, TEMP)))
    });
    let mut bits = head_grad[0].to_bits()?;
    if raw.dtype() != Dtype::BF16 || bits.iter().copied().ne(expected_head) {
        return Err(Error::Internal(
            "tempered BF16 head cotangent differs from scalar oracle".into(),
        ));
    }
    let (_, explicit_leaf) = vjp(project, std::slice::from_ref(&hidden), &head_grad)?;
    let (actual, leaf) = vjp(
        |p| Ok(vec![tempered_target_nlls(model, &p[0], &[TARGET], TEMP)?]),
        &[hidden],
        &[seed],
    )?;
    let leaf_bits = leaf[0].to_bits()?;
    let output_bits = actual[0].to_bits()?;
    if output_bits != explicit[0].to_bits()? || leaf_bits != explicit_leaf[0].to_bits()? {
        return Err(Error::Internal(
            "tempered BF16 packed head differs from explicit partition VJP".into(),
        ));
    }
    bits.extend(output_bits);
    bits.extend(leaf_bits);
    Ok(bits)
}

pub fn score_sampled_actions(
    model: &LlamaModel,
    prompt: &RlPrompt,
    request: &RewardRequest,
    temperature: f32,
) -> Result<Vec<f32>> {
    let mut scores = Vec::new();
    for slot in &request.group {
        let mut prefix = prompt.tokens.clone();
        for &token in &slot.token_ids {
            let raw = exact_logits(model, &prefix)?;
            let logp = score_online_row(&raw, token, temperature)?.logp;
            scores.push(scalar_value(&logp)?);
            prefix.push(token);
        }
    }
    Ok(scores)
}

pub fn check_exact_mismatch(
    trainer: &mut RlTrainer,
    model: &mut LlamaModel,
    tokenizer: &Tokenizer,
    prompt: &RlPrompt,
    schedule: &LrSchedule,
) -> Result<()> {
    let snapshot = |trainer: &RlTrainer, model: &LlamaModel| {
        let adapter = model.adapter.as_ref().ok_or_else(rollout::unsupported)?;
        let (m, v) = trainer.optimizer.moments();
        adapter
            .params()
            .iter()
            .chain(m)
            .chain(v)
            .map(Array::to_bits)
            .collect::<Result<Vec<_>>>()
    };
    let _dropout = crate::lora::dropout_eval_guard();
    let _adapter = crate::lora::clear_adapter_override();
    let before = snapshot(trainer, model)?;
    let mut emitted = rollout::emit(
        model,
        trainer.config(),
        rollout::RolloutInput {
            prompt,
            tokenizer,
            observers: None,
            step: 0,
            attempt: 0,
        },
    )?;
    let scores = rollout::score(model, &emitted.slots, trainer.config().rollout_temp)?;
    let sampled = emitted
        .slots
        .iter()
        .flat_map(rollout::Slot::rows)
        .map(|(_, _, lp)| lp.to_bits());
    if sampled.ne(scores.iter().map(|p| p.to_bits())) {
        return Err(Error::Internal(
            "Exact mismatch fixture already has logp drift".into(),
        ));
    }
    let first = emitted
        .slots
        .first_mut()
        .and_then(|slot| slot.logps.first_mut())
        .ok_or_else(rollout::unsupported)?;
    *first = f32::from_bits(first.to_bits() ^ 1);
    let result = trainer.commit_cohort(
        model,
        (emitted, vec![1.0; scores.len()], 1),
        1,
        trainer.config().updates_per_cohort,
        schedule,
    );
    if !matches!(result, Err(Error::InvalidArgument(ref msg)) if msg == "rl-train: Exact rollout log-probability parity failed")
        || trainer.completed_steps() != 0
        || trainer.next_example_idx() != 0
        || before != snapshot(trainer, model)?
    {
        return Err(Error::Internal(format!(
            "Exact logp mismatch did not abort transaction: {result:?}"
        )));
    }
    Ok(())
}
