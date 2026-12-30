//! Teacher capture and bounded reverse-mode distillation of the sidecar mixer.

use super::model::{DRAFT_HEAD_ARCH, Layout, NAMES, SidecarDraftHead, target_arch, vocabulary};
use crate::nn::{
    Linear, LlamaModel,
    draft_checkpoint::{DraftCheckpoint, DraftField},
};
use crate::random::{Key, uniform};
use crate::{Array, BinaryOp, Device, Dtype, Error, Result};
use reference::ops;

pub const LOSS_CHUNK_ROWS: usize = 128;
pub(crate) const LOSS_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct TrainOptions {
    pub top_k: usize,
    pub shortlist_k: usize,
    pub steps: usize,
    pub lr: f32,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            top_k: 64,
            shortlist_k: 16_384,
            steps: 100,
            lr: 3e-4,
        }
    }
}

pub(crate) struct TeacherRow {
    pub(crate) ids: Vec<u32>,
    pub(crate) probs: Vec<f32>,
}

fn teacher_row(row: &[f32], k: usize) -> Result<TeacherRow> {
    if row.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidArgument(
            "draft-train: non-finite teacher logits".into(),
        ));
    }
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let cmp = |a: &u32, b: &u32| {
        row[*b as usize]
            .total_cmp(&row[*a as usize])
            .then_with(|| a.cmp(b))
    };
    if k < ids.len() {
        ids.select_nth_unstable_by(k, cmp);
        ids.truncate(k);
    }
    ids.sort_unstable_by(cmp);
    let top = row[ids[0] as usize];
    let mut probs: Vec<f32> = ids
        .iter()
        .map(|&i| reference::math::exp_f32(ops::sub(row[i as usize], top)))
        .collect();
    let z = probs.iter().copied().fold(0.0, ops::add);
    for p in &mut probs {
        *p = ops::div(*p, z);
    }
    Ok(TeacherRow { ids, probs })
}

fn loss(
    target: &LlamaModel,
    student: &Array,
    actual: &Array,
    teacher: &[TeacherRow],
    kl: fn(&Array, &[TeacherRow]) -> Result<Array>,
) -> Result<Array> {
    let head = target.try_head_linear()?;
    // The dense matmul VJP uses the head weight dtype for both operands and output.
    let raw = match head {
        Linear::Dense { w, .. } => head.forward(&student.try_astype(w.dtype())?)?,
        _ => head.forward(student)?,
    };
    let logits = target.head_post().apply(&raw)?;
    let kl = kl(&logits, teacher)?;
    let abs = student.try_binary(actual, BinaryOp::Sub)?.try_abs()?;
    let near = abs.try_minimum(&Array::scalar(1.0, abs.device())?)?;
    let square = near
        .try_binary(&near, BinaryOp::Mul)?
        .try_binary(&Array::scalar(0.5, abs.device())?, BinaryOp::Mul)?;
    let smooth = square
        .try_binary(&abs.try_binary(&near, BinaryOp::Sub)?, BinaryOp::Add)?
        .try_mean_axes(&[0, 1], false)?;
    kl.try_binary(&smooth, BinaryOp::Add)
}

fn initialize(layout: &Layout, dev: Device) -> Result<Vec<Array>> {
    layout
        .shapes()?
        .into_iter()
        .enumerate()
        .map(|(i, shape)| {
            if shape.len() == 1 {
                return Array::scalar(1.0, dev)?
                    .try_broadcast_to(&shape)?
                    .try_copy();
            }
            let scale = ops::div(1.0, ops::sqrt(shape[1] as f32));
            let a = uniform(Key::new(i as u64), &shape, dev)?;
            a.try_binary(&Array::scalar(0.5, dev)?, BinaryOp::Sub)?
                .try_binary(&Array::scalar(ops::mul(2.0, scale), dev)?, BinaryOp::Mul)
        })
        .collect()
}

/// Train on tokenized sequences. The target is evaluated outside the differentiation trace.
pub(crate) fn train(
    target: &LlamaModel,
    tokenizer_sha256: [u8; 32],
    data: &[Vec<u32>],
    options: TrainOptions,
    kl: fn(&Array, &[TeacherRow]) -> Result<Array>,
    mut step_optimizer: impl FnMut(
        &mut Vec<Array>,
        &dyn Fn(&[Array]) -> Result<Array>,
    ) -> Result<(f32, f32)>,
) -> Result<DraftCheckpoint> {
    let d = target.config.hidden_size;
    let vocab = vocabulary(target);
    if options.top_k == 0
        || options.steps == 0
        || !options.lr.is_finite()
        || options.lr <= 0.0
        || vocab == 0
        || vocab > LOSS_BYTES / 4
        || data.is_empty()
        || data.iter().any(|tokens| tokens.len() < 3)
    {
        return Err(Error::InvalidArgument("draft-train: expected positive top-k, steps and lr, sequences of at least three tokens".into()));
    }
    let width = if d < 256 {
        d
    } else {
        (d.min(2048) / 256) * 256
    };
    let layout = Layout {
        target_width: d,
        width,
        ffn: width * 2,
        heads: if width >= 256 { width / 128 } else { 1 },
        kv_heads: 1,
        geglu: target.gemma4.is_some(),
    };
    let dev = target.device;
    let mut params = initialize(&layout, dev)?;
    let mut freq = vec![0u64; vocab];
    let tile = LOSS_CHUNK_ROWS.min(LOSS_BYTES / 4 / vocab);
    for step in 0..options.steps {
        let tokens = &data[step % data.len()];
        let (teacher_h, embedded, teacher) = {
            let pre = target.hidden_states(tokens)?;
            let h = target.norm_hidden_for_logits(&pre)?;
            let embeds = SidecarDraftHead::embedding(target, tokens)?;
            crate::eval(&[&h, &embeds])?;
            let mut rows = Vec::with_capacity(tokens.len());
            target.for_each_exact_logits_chunk(&pre, |_, logits| {
                for row in logits.to_vec()?.chunks_exact(vocab) {
                    let row = teacher_row(row, options.top_k.min(vocab))?;
                    freq[row.ids[0] as usize] = freq[row.ids[0] as usize].saturating_add(1);
                    rows.push(row);
                }
                Ok(())
            })?;
            (h, embeds, rows)
        };
        let n = tokens.len() - 2;
        let lo = (step / data.len() % n.div_ceil(tile)) * tile;
        let hi = (lo + tile).min(n);
        let amplitude = ops::mul(0.05, ops::div((step + 1) as f32, options.steps as f32));
        let noise = uniform(Key::new(step as u64), &[hi - lo, d], dev)?
            .try_binary(&Array::scalar(0.5, dev)?, BinaryOp::Sub)?
            .try_binary(&Array::scalar(amplitude, dev)?, BinaryOp::Mul)?;
        let (loss, norm) = step_optimizer(&mut params, &|p| {
            let head = SidecarDraftHead::from_training(Layout { ..layout }, p);
            let row = |a: &Array, shift| a.try_slice(0, lo + shift, hi + shift);
            let h1 = head.forward(&row(&teacher_h, 0)?, &row(&embedded, 1)?, None)?;
            let l1 = loss(
                target,
                &h1,
                &row(&teacher_h, 1)?.try_astype(Dtype::F32)?,
                &teacher[lo + 1..hi + 1],
                kl,
            )?;
            let h2 = head.forward(
                &h1.try_binary(&noise, BinaryOp::Add)?,
                &row(&embedded, 2)?,
                None,
            )?;
            let l2 = loss(
                target,
                &h2,
                &row(&teacher_h, 2)?.try_astype(Dtype::F32)?,
                &teacher[lo + 2..hi + 2],
                kl,
            )?;
            l1.try_binary(&l2, BinaryOp::Add)?
                .try_binary(&Array::scalar(0.5, dev)?, BinaryOp::Mul)
        })?;
        eprintln!(
            "draft-train step {} loss={loss:.6} grad_norm={norm:.6}",
            step + 1
        );
    }
    checkpoint(
        &layout,
        params,
        target,
        tokenizer_sha256,
        &freq,
        options.shortlist_k,
    )
}

fn checkpoint(
    layout: &Layout,
    params: Vec<Array>,
    target: &LlamaModel,
    sha: [u8; 32],
    freq: &[u64],
    shortlist_k: usize,
) -> Result<DraftCheckpoint> {
    use DraftField::{Size, Text};
    let vocab = vocabulary(target);
    let mut fields = vec![
        ("general.architecture", Text(DRAFT_HEAD_ARCH.into())),
        ("target_arch", Text(target_arch(target))),
        ("tokenizer_sha256", Text(crate::sha256::format_hex(&sha))),
        (
            "activation",
            Text(if layout.geglu { "geglu" } else { "swiglu" }.into()),
        ),
        ("target_hidden_size", Size(layout.target_width)),
        ("vocab_size_unpadded", Size(vocab)),
        ("draft_hidden_size", Size(layout.width)),
        ("intermediate_size", Size(layout.ffn)),
        ("num_attention_heads", Size(layout.heads)),
        ("num_key_value_heads", Size(layout.kv_heads)),
    ];
    for (key, value) in [
        (
            "wsp_patch_digest",
            target
                .wsp_patch_digest()
                .as_ref()
                .map(crate::sha256::format_hex),
        ),
        ("adapter_digest", target.sidecar_adapter_digest(false)?),
        ("adapter_saved_digest", target.sidecar_adapter_digest(true)?),
    ] {
        if let Some(text) = value {
            fields.push((key, Text(text)));
        }
    }
    let mut ids: Vec<u32> = (0..vocab as u32).collect();
    ids.sort_unstable_by_key(|&i| (std::cmp::Reverse(freq[i as usize]), i));
    ids.truncate(shortlist_k);
    let frequency_table = if ids.is_empty() {
        Vec::new()
    } else {
        crate::mtp::encode_rmvf(vocab as u32, sha, &ids)
    };
    Ok(DraftCheckpoint {
        fields,
        weights: NAMES.into_iter().zip(params).collect(),
        frequency_table,
    })
}
