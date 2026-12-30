//! Built-in preference triples, layer-spec parsing, and Step-0 ref parity check for `dpo-train`.

use rustymetal::dpo::{DpoConfig, PreferenceBatch, preference_batch_loss};
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, Error, Result};

pub(super) const BUILTIN_PREFS: [(&str, &str, &str); 3] = [
    (
        "What is the capital of the moon base Artemis?",
        "The capital of Artemis is Shackleton Station.",
        "I am not sure, maybe Tycho City or nowhere.",
    ),
    (
        "What colour is the sky on Kepler-22b?",
        "On Kepler-22b the sky is pale green.",
        "The sky on Kepler-22b is bright purple with neon stripes.",
    ),
    (
        "Who built the first bit-exact runtime?",
        "It was built one reference op at a time.",
        "It appeared randomly from fast-math approximations.",
    ),
];

pub(crate) fn check_step0_ref_parity(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    indices: &[usize],
    cfg: &DpoConfig,
    refs: &(Array, Array),
) -> Result<()> {
    let indices: Vec<u32> = indices
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| Error::InvalidArgument(format!("pair index {i} overflows u32"))))
        .collect::<Result<_>>()?;
    let rows = Array::from_indices(&indices, &[batch.len()], model.device)?;
    let gather = |nlls: &Array| {
        nlls.try_reshape(&[nlls.shape()[0], 1])?.try_take_rows(&rows)?.try_reshape(&[batch.len()])
    };
    let (rw, rl) = (gather(&refs.0)?, gather(&refs.1)?);
    let loss = preference_batch_loss(model, batch, cfg, Some((&rw, &rl)))?.to_vec()?[0];
    let delta = (loss - std::f32::consts::LN_2).abs();
    if !delta.is_finite() || delta > 5e-3 {
        return Err(Error::Internal(format!(
            "--ref-from-init-adapter Step-0 loss {loss} differs from ln(2) by {delta} (tolerance 5e-3)"
        )));
    }
    Ok(())
}

pub(super) fn parse_layers(spec: &str, num_layers: usize) -> std::result::Result<Vec<usize>, String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("empty entry in --layers {spec:?}"));
        }
        if let Some((a, b)) = p.split_once("..") {
            let lo: usize = a.trim().parse().map_err(|_| format!("invalid layer start {a:?}"))?;
            let hi: usize = b.trim().parse().map_err(|_| format!("invalid layer end {b:?}"))?;
            if lo >= hi || hi > num_layers {
                return Err(format!("invalid layer range {p:?} for {num_layers} layers"));
            }
            for i in lo..hi {
                if seen.insert(i) {
                    out.push(i);
                }
            }
        } else {
            let i: usize = p.parse().map_err(|_| format!("invalid layer index {p:?}"))?;
            if i >= num_layers {
                return Err(format!("layer index {i} >= model's {num_layers} layers"));
            }
            if seen.insert(i) {
                out.push(i);
            }
        }
    }
    Ok(out)
}
