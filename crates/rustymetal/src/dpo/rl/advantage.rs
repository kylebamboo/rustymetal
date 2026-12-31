//! Group admission and reward shaping on the T2 reference operations.

use super::{RewardRequest, RewardResponse, RlConfig, finite, invalid_payload};
use crate::Result;
use reference::{ops, reduce::sum_row_f32};

fn standardize(values: &[f32]) -> Result<(Vec<f32>, bool)> {
    let first = *values.first().ok_or_else(invalid_payload)?;
    if values.iter().all(|&value| value == first) {
        return Ok((vec![0.0; values.len()], false));
    }
    let count = values.len() as f32;
    let mean = finite(ops::div(sum_row_f32(values), count))?;
    let centered: Vec<_> = values.iter().map(|&value| ops::sub(value, mean)).collect();
    let squared: Vec<_> = centered
        .iter()
        .map(|&value| ops::mul(value, value))
        .collect();
    let variance = finite(ops::div(sum_row_f32(&squared), count))?;
    let sigma = finite(ops::sqrt(variance))?;
    if sigma == 0.0 {
        return Ok((vec![0.0; values.len()], false));
    }
    let normalized = centered
        .iter()
        .map(|&value| finite(ops::div(value, sigma)))
        .collect::<Result<_>>()?;
    Ok((normalized, true))
}

pub(super) fn advantages(
    config: &RlConfig,
    request: &RewardRequest,
    response: &RewardResponse,
) -> Result<Option<Vec<f32>>> {
    let rows = &response.results;
    let normalized = if config.component_weights.is_empty() {
        let values = rows
            .iter()
            .map(|item| item.scalar.ok_or_else(invalid_payload))
            .collect::<Result<Vec<_>>>()?;
        let (normalized, varying) = standardize(&values)?;
        if !varying {
            return Ok(None);
        }
        normalized
    } else {
        let mut varying = false;
        let mut aggregate = vec![0.0; rows.len()];
        for (key, &weight) in &config.component_weights {
            let column = rows
                .iter()
                .map(|item| {
                    item.components
                        .as_ref()
                        .and_then(|values| values.get(key))
                        .copied()
                        .ok_or_else(invalid_payload)
                })
                .collect::<Result<Vec<_>>>()?;
            let (normalized, column_varies) = standardize(&column)?;
            varying |= super::canonical_zero(weight) > 0.0 && column_varies;
            for (acc, value) in aggregate.iter_mut().zip(normalized) {
                *acc = finite(ops::add(*acc, ops::mul(weight, value)))?;
            }
        }
        if !varying {
            return Ok(None);
        }
        standardize(&aggregate)?.0
    };
    let mut packed = Vec::new();
    for ((rollout, item), reward) in request.group.iter().zip(rows).zip(normalized) {
        let length = rollout.token_ids.len();
        let base = finite(ops::add(reward, ramp(config, length)))?;
        let start = packed.len();
        packed.resize(start + length, base);
        for span in &item.token_spans {
            for value in &mut packed[start + span.start..start + span.end] {
                *value = finite(ops::add(*value, span.delta))?;
            }
        }
    }
    Ok(Some(packed))
}

fn ramp(config: &RlConfig, length: usize) -> f32 {
    let buffer = config.overlong_buffer as usize;
    let over = length
        .saturating_sub(config.rollout_max_tokens as usize - buffer)
        .min(buffer);
    if over == 0 {
        return 0.0;
    }
    -ops::mul(
        config.overlong_penalty,
        ops::div(over as f32, buffer as f32),
    )
}
