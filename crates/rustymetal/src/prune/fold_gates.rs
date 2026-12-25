//! Fold pre-output-projection attention gates, subject to an Exact-mode KL canary.

use super::fold_gates_io::Checkpoint;
use super::ratchet::{KlLimits, KlTrial, Ratchet, require_exact};
use super::reap_collect::filter_valid_calibration_tokens;
use crate::gguf_write::{InterruptScope, check_interrupt};
use crate::linear::sigmoid_f32;
use crate::nn::{Linear, LlamaModel, Projections};
use crate::{Array, Device, Dtype, Error, Result};
use std::path::Path;

#[derive(Clone, Copy, Debug, Default)]
pub struct FoldOptions {
    pub limits: KlLimits,
    /// Maximum number of ranked candidates to try.
    pub max_layers: Option<usize>,
    pub dry_run: bool,
    pub dequant_ok: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerTrial {
    pub layer: usize,
    pub variance: f64,
    pub kl: KlTrial,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Architecture {
    Muse,
    MiniCpm,
    Qwen35,
}

impl Architecture {
    pub(super) fn parse(tag: Option<&str>, gguf: bool) -> Result<Self> {
        match tag {
            Some("muse-glimmer") if gguf => Ok(Self::Muse),
            Some("minicpm5_moe") if gguf => Ok(Self::MiniCpm),
            Some("qwen3_5_text" | "qwen3_5_moe_text") if !gguf => Ok(Self::Qwen35),
            Some("gemma4" | "gemma4_text") => Err(Error::Unsupported(
                "prune fold-gates: Gemma 4 PLE input_gate is context-modulated and cannot be folded".into(),
            )),
            _ => Err(Error::Unsupported(format!("prune fold-gates: unsupported architecture {tag:?}"))),
        }
    }
}

struct GateStats {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: u64,
}

impl GateStats {
    fn new(width: usize) -> Self {
        Self {
            mean: vec![0.0; width],
            m2: vec![0.0; width],
            count: 0,
        }
    }

    fn observe(&mut self, gate: &Array) -> Result<()> {
        let values = gate.to_vec()?;
        if values.is_empty() || gate.shape().last() != Some(&self.mean.len()) {
            return Err(Error::Format(
                "prune fold-gates: gate activation width mismatch".into(),
            ));
        }
        for row in values.chunks_exact(self.mean.len()) {
            self.count += 1;
            for ((mean, m2), &value) in self.mean.iter_mut().zip(&mut self.m2).zip(row) {
                if !value.is_finite() {
                    return Err(Error::InvalidArgument(
                        "prune fold-gates: non-finite gate activation".into(),
                    ));
                }
                let delta = f64::from(value) - *mean;
                *mean += delta / self.count as f64;
                *m2 += delta * (f64::from(value) - *mean);
            }
        }
        Ok(())
    }

    fn variance(&self) -> f64 {
        self.m2.iter().sum::<f64>() / (self.count as f64 * self.mean.len() as f64)
    }
}

fn projection_parts(qkv: &Projections) -> Result<Vec<Linear>> {
    let split = |layer: &Linear, parts: &[(usize, usize)]| -> Result<Vec<(usize, Linear)>> {
        let mut start = 0;
        parts
            .iter()
            .map(|&(idx, size)| {
                let piece = layer.try_slice_rows(start, start + size)?;
                start += size;
                Ok((idx, piece))
            })
            .collect()
    };
    let mut indexed = match qkv {
        Projections::Separate(parts) => return Ok(parts.clone()),
        Projections::Fused { layer, sizes } => split(
            layer,
            &sizes.iter().copied().enumerate().collect::<Vec<_>>(),
        )?,
        Projections::Grouped { groups, .. } => {
            let mut all = Vec::new();
            for (layer, parts) in groups {
                all.extend(split(layer, parts)?);
            }
            all
        }
    };
    indexed.sort_by_key(|(idx, _)| *idx);
    Ok(indexed.into_iter().map(|(_, part)| part).collect())
}

struct Candidate {
    layer: usize,
    stats: GateStats,
}

fn candidates(model: &LlamaModel, arch: Architecture, dequant_ok: bool) -> Result<Vec<Candidate>> {
    let mut out = Vec::new();
    let c = &model.config;
    let width = c.num_heads * c.head_dim;
    for (layer, block) in model.layers.iter().enumerate() {
        let Some(a) = block.attn() else {
            if arch == Architecture::Qwen35 {
                continue;
            }
            return Err(Error::Format(
                "prune fold-gates: expected attention layers".into(),
            ));
        };
        let gated = match arch {
            Architecture::Muse => c
                .layer_attn
                .as_ref()
                .and_then(|layout| layout.get(layer))
                .is_some_and(|layout| layout.has_attn_gate),
            Architecture::MiniCpm | Architecture::Qwen35 => a.output_gate,
        };
        if !gated {
            continue;
        }
        if !dequant_ok && !matches!(&a.o, Linear::Dense { .. }) {
            return Err(Error::Unsupported(format!(
                "prune fold-gates: layer {layer} has quantized o_proj; pass --dequant-ok to fold it"
            )));
        }
        if width == 0 || a.o.in_features() != width {
            return Err(Error::Format(format!(
                "prune fold-gates: layer {layer} gate/output width mismatch"
            )));
        }
        out.push(Candidate {
            layer,
            stats: GateStats::new(width),
        });
    }
    Ok(out)
}

fn query_only(model: &LlamaModel, layer: usize, qkv: &Projections) -> Result<Projections> {
    let mut parts = projection_parts(qkv)?;
    if model.muse.is_some() {
        parts.truncate(3);
    } else if let [q, _, _] = &mut parts[..] {
        let hd = model.config.head_dim;
        let slices = (0..model.config.num_heads)
            .map(|h| {
                let start = 2 * h * hd;
                q.try_slice_rows(start, start + hd)
            })
            .collect::<Result<Vec<_>>>()?;
        *q = Linear::fuse(&slices.iter().collect::<Vec<_>>())?
            .ok_or_else(|| Error::Format("prune fold-gates: incompatible query rows".into()))?;
    }
    if parts.len() != 3 {
        return Err(Error::Format(format!(
            "prune fold-gates: layer {layer} has invalid QKV layout"
        )));
    }
    Ok(Projections::Separate(parts))
}

fn gate_logits(model: &LlamaModel, layer: usize, h: &Array) -> Result<Array> {
    let a = model.layers[layer]
        .attn()
        .ok_or_else(|| Error::Internal("missing attention".into()))?;
    if let Some(muse) = &model.muse {
        if let Some(gate) = &muse.layers[layer].attn_gate {
            return gate.forward(h);
        }
        return a
            .qkv
            .forward_from(3, h, crate::MatmulImpl::Exact)?
            .pop()
            .ok_or_else(|| Error::Format("prune fold-gates: missing fused Muse gate".into()));
    }
    let parts = projection_parts(&a.qkv)?;
    let [q, _, _] = parts.as_slice() else {
        return Err(Error::Format(
            "prune fold-gates: invalid packed query/gate layout".into(),
        ));
    };
    let (heads, hd) = (model.config.num_heads, model.config.head_dim);
    q.forward(h)?
        .try_reshape(&[h.shape()[0], heads, 2 * hd])?
        .try_slice(-1, hd, 2 * hd)?
        .try_reshape(&[h.shape()[0], heads * hd])
}

fn calibrate(
    model: &LlamaModel,
    sequences: &[Vec<u32>],
    candidates: &mut [Candidate],
) -> Result<()> {
    require_exact(model)?;
    let tap_layers: Vec<_> = candidates
        .iter()
        .filter_map(|c| c.layer.checked_sub(1))
        .collect();
    for tokens in sequences {
        check_interrupt()?;
        let residuals = model.hidden_states_at_exact(tokens, &tap_layers)?;
        let mut taps = residuals.into_iter();
        for candidate in &mut *candidates {
            let residual = if candidate.layer == 0 {
                let emb = model.embed.forward(tokens, model.device)?;
                if model.muse.is_some() {
                    let unit = Array::scalar(1.0, model.device)?
                        .try_astype(emb.dtype())?
                        .try_broadcast_to(&[model.config.hidden_size])?;
                    emb.try_rms_norm(&unit, model.config.rms_norm_eps)?
                } else {
                    emb
                }
            } else {
                taps.next().ok_or_else(|| {
                    Error::Internal("prune fold-gates: missing residual tap".into())
                })?
            };
            let h = model.layers[candidate.layer]
                .input_norm
                .forward(&residual)?;
            let raw = gate_logits(model, candidate.layer, &h)?.try_astype(Dtype::F32)?;
            let gate = sigmoid_f32(&raw)?.try_astype(h.dtype())?;
            candidate.stats.observe(&gate)?;
        }
    }
    Ok(())
}

fn fold_weight(weight: &Array, means: &[f64], dtype: Dtype) -> Result<Array> {
    let mut values = weight.to_vec()?;
    for row in values.chunks_exact_mut(means.len()) {
        for (w, &mean) in row.iter_mut().zip(means) {
            *w = (f64::from(*w) * mean) as f32;
        }
    }
    Array::from_slice(&values, weight.shape(), weight.device())?.try_astype(dtype)
}

fn trial_edit(
    model: &mut LlamaModel,
    layer: usize,
    qkv: Projections,
    o: Linear,
) -> Result<(Projections, Linear, bool, Option<Linear>)> {
    let a = model.layers[layer]
        .attn_mut()
        .ok_or_else(|| Error::Internal("prune fold-gates: missing attention layer".into()))?;
    if model.muse.is_some()
        && let Some(layout) = &mut model.config.layer_attn
    {
        layout[layer].has_attn_gate = false;
    }
    Ok((
        std::mem::replace(&mut a.qkv, qkv),
        std::mem::replace(&mut a.o, o),
        std::mem::replace(&mut a.output_gate, false),
        model
            .muse
            .as_mut()
            .and_then(|m| m.layers[layer].attn_gate.take()),
    ))
}

/// Calibrate and try gate folds on the specified model. Write an edited checkpoint on success.
pub fn fold_gates_path(
    input: &Path,
    output: Option<&Path>,
    calib: &Path,
    device: Device,
    opts: FoldOptions,
) -> Result<Vec<LayerTrial>> {
    let _scope = InterruptScope::enter();
    opts.limits.validate()?;
    if !opts.dry_run && output.is_none() {
        return Err(Error::InvalidArgument(
            "prune fold-gates: --out is required unless --dry-run".into(),
        ));
    }
    let checkpoint = Checkpoint::open(input, output, calib, device)?;
    let (mut model, tok) = checkpoint.load()?;
    let corpus = std::fs::read_to_string(calib)
        .map_err(|e| Error::Io(format!("{}: {e}", calib.display())))?;
    let mut sequences = Vec::new();
    for line in corpus.lines() {
        let ids = filter_valid_calibration_tokens(&tok, &tok.encode(line, false)?, &[]);
        sequences.extend(ids.chunks(128).map(<[u32]>::to_vec));
    }
    if sequences.is_empty() {
        return Err(Error::InvalidArgument(
            "prune fold-gates: calibration tokenized to no usable tokens".into(),
        ));
    }

    let mut candidates = candidates(&model, checkpoint.arch(), opts.dequant_ok)?;
    let mut edits = Vec::new();
    let mut trials = Vec::new();
    if !candidates.is_empty() && opts.max_layers != Some(0) {
        calibrate(&model, &sequences, &mut candidates)?;
        candidates.sort_by(|a, b| {
            a.stats
                .variance()
                .total_cmp(&b.stats.variance())
                .then(a.layer.cmp(&b.layer))
        });
        let mut ratchet = Ratchet::new(&model, &sequences, opts.limits)?;
        for candidate in candidates
            .into_iter()
            .take(opts.max_layers.unwrap_or(usize::MAX))
        {
            let layer = candidate.layer;
            let variance = candidate.stats.variance();
            let attn = model.layers[layer]
                .attn()
                .ok_or_else(|| Error::Internal("missing attention".into()))?;
            let qkv = query_only(&model, layer, &attn.qkv)?;
            let (source, file_dt, run_dt, bias) =
                checkpoint.output_weight(&model, layer, &attn.o)?;
            let folded = fold_weight(&source, &candidate.stats.mean, file_dt)?;
            let edited = Linear::Dense {
                w: folded.try_astype(run_dt)?,
                bias,
            };
            let kl = ratchet.try_layer(
                &mut model,
                |model| trial_edit(model, layer, qkv, edited),
                |model, (qkv, o, output_gate, gate)| {
                    if let Some(a) = model.layers[layer].attn_mut() {
                        a.qkv = qkv;
                        a.o = o;
                        a.output_gate = output_gate;
                    }
                    if let Some(muse) = model.muse.as_mut() {
                        muse.layers[layer].attn_gate = gate;
                        if let Some(layout) = &mut model.config.layer_attn {
                            layout[layer].has_attn_gate = true;
                        }
                    }
                },
            )?;
            if kl.accepted {
                edits.push((layer, folded));
            }
            trials.push(LayerTrial {
                layer,
                variance,
                kl,
            });
        }
    }
    if !opts.dry_run
        && let Some(output) = output
    {
        checkpoint.write(output, &model, &edits)?;
    }
    Ok(trials)
}
