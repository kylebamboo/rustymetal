use crate::kvcache::MlaSparseLayer;
use crate::array::Prim;
use crate::{Array, Dtype, Error, Result};
use reference::ops::{add, div, fma, mul, sub};
use reference::rope::{inv_freq, sin_cos_f64};

use super::{CONTENT, MOMENT, PAGE, ROTARY, Rotary, SINK, WIDTH, route};

pub(super) const RECORD: usize = WIDTH * 4 + route::WORDS;
pub(super) const POS: usize = 2 * WIDTH;
pub(super) const MASS: usize = POS + 1;
pub(super) const PAIRS: usize = ROTARY / 2;
pub(super) const COEFFS: usize = route::WORDS + 2 * PAIRS + 2;
const TAU: f64 = core::f64::consts::TAU;

pub(super) fn phase_angle(pos: f32, (hi, lo): (f32, f32)) -> f32 {
    // Recover the high product's fractional error before reducing to one turn.
    let rounded = mul(pos, hi);
    let correction = fma(pos, lo, fma(pos, hi, -rounded));
    let turns = add(sub(rounded, rounded.floor()), correction);
    mul(sub(turns, turns.floor()), TAU as f32)
}

pub(super) struct Phase<'a> {
    cycles: &'a [u32],
    pub amp: f32,
    pub interleaved: bool,
}

impl<'a> Phase<'a> {
    pub fn new(coeff: &'a [u32]) -> Self {
        Self {
            cycles: &coeff[route::WORDS..COEFFS - 2],
            amp: f32::from_bits(coeff[COEFFS - 2]),
            interleaved: coeff[COEFFS - 1] != 0,
        }
    }

    pub fn cycles(&self, pair: usize) -> (f32, f32) {
        (f32::from_bits(self.cycles[2 * pair]), f32::from_bits(self.cycles[2 * pair + 1]))
    }

    pub fn channels(&self, pair: usize) -> (usize, usize) {
        if self.interleaved {
            (CONTENT + 2 * pair, CONTENT + 2 * pair + 1)
        } else {
            (CONTENT + pair, CONTENT + pair + ROTARY / 2)
        }
    }

    fn unrotate(&self, row: &mut [f32], pos: usize) {
        for i in 0..PAIRS {
            let (s, c) = sin_cos_f64(f64::from(phase_angle(pos as f32, self.cycles(i))));
            let (a, b) = self.channels(i);
            let (u, v) = (row[a], row[b]);
            row[a] = div(fma(v, s as f32, mul(u, c as f32)), self.amp);
            row[b] = div(fma(-u, s as f32, mul(v, c as f32)), self.amp);
        }
    }
}

pub(super) fn count(m: &[f32]) -> usize {
    m[MASS].to_bits() as usize
}

pub(super) fn accumulate(m: &mut [f32], row: &[f32], pos: usize, phase: &Phase<'_>) {
    let mut x = [0.0; WIDTH];
    x.copy_from_slice(row);
    phase.unrotate(&mut x, pos);
    let n = count(m) + 1;
    let w = div(1.0, n as f32);
    for d in 0..WIDTH {
        let delta = sub(x[d], m[d]);
        m[d] = fma(w, delta, m[d]);
        m[WIDTH + d] = fma(delta, sub(x[d], m[d]), m[WIDTH + d]);
    }
    m[POS] = fma(w, sub(pos as f32, m[POS]), m[POS]);
    m[MASS] = f32::from_bits(n as u32);
}

fn merge(left: &mut [f32], right: &[f32]) {
    let n = count(left) + count(right);
    let w = div(count(right) as f32, n as f32);
    let cross = mul(count(left) as f32, w);
    for d in 0..WIDTH {
        let delta = sub(right[d], left[d]);
        left[d] = fma(w, delta, left[d]);
        left[WIDTH + d] = fma(cross, mul(delta, delta), add(left[WIDTH + d], right[WIDTH + d]));
    }
    left[POS] = fma(w, sub(right[POS], left[POS]), left[POS]);
    left[MASS] = f32::from_bits(n as u32);
}

pub(super) fn remainder(all: &mut [f32], removed: &[f32]) {
    let taken = count(removed);
    let total = count(all);
    let kept = total - taken;
    if taken == 0 || kept == 0 {
        all[MASS] = f32::from_bits(kept as u32);
        return;
    }
    let w = div(taken as f32, kept as f32);
    let cross = mul(total as f32, w);
    for d in 0..WIDTH {
        let delta = sub(all[d], removed[d]);
        all[d] = fma(w, delta, all[d]);
        let m2 = fma(-cross, mul(delta, delta), sub(all[WIDTH + d], removed[WIDTH + d]));
        all[WIDTH + d] = if m2.is_finite() { m2.max(0.0) } else { f32::NAN };
    }
    all[POS] = fma(w, sub(all[POS], removed[POS]), all[POS]);
    all[MASS] = f32::from_bits(kept as u32);
}

fn coefficients(layer: usize, rotary: &Rotary<'_>) -> Result<Vec<u32>> {
    let mut coeff = Vec::with_capacity(COEFFS);
    for g in 0..8 {
        let sign = reference::tq4::sign_mask(layer as u64, 0, g, false).map_err(Error::InvalidArgument)?;
        coeff.extend([sign as u32, (sign >> 32) as u32]);
    }
    let (freq, amp) = if rotary.nope {
        (vec![0.0; ROTARY / 2], 1.0)
    } else {
        (
            inv_freq(ROTARY, rotary.theta, rotary.scaling, 0),
            rotary.scaling.attention_factor(),
        )
    };
    if freq.len() != ROTARY / 2
        || freq.iter().any(|&x| !(x as f32).is_finite() || x < 0.0)
        || !(amp as f32).is_finite()
        || amp as f32 <= 0.0
    {
        return Err(Error::InvalidArgument(
            "invalid dyadic sparse MLA rotary coefficients".into(),
        ));
    }
    for angle in freq {
        let cycles = angle / TAU;
        let hi = cycles as f32;
        let lo = (cycles - f64::from(hi)) as f32;
        coeff.extend([hi.to_bits(), lo.to_bits()]);
    }
    coeff.extend([(amp as f32).to_bits(), u32::from(rotary.interleaved)]);
    Ok(coeff)
}

pub(super) fn refresh_cpu(
    state: &mut MlaSparseLayer,
    prefix: &Array,
    blocks: usize,
    layer: usize,
    rotary: &Rotary<'_>,
) -> Result<()> {
    debug_assert_eq!(prefix.device(), crate::Device::Cpu);
    let b = state.forest.len();
    let coeff = coefficients(layer, rotary)?;
    let phase = Phase::new(&coeff);
    // Bound host staging even when hydrating a long persisted prefix. A failed upload
    // leaves the old, usable prefix in place.
    const PAGES_PER_READ: usize = 64;
    let mut sketches = state.sketches.clone();
    let mut forest = state.forest.clone();
    for (bi, (sketches, forest)) in sketches.iter_mut().zip(&mut forest).enumerate() {
        let batch = prefix.try_slice(0, bi, bi + 1)?;
        for first in (state.blocks..blocks).step_by(PAGES_PER_READ) {
            let begin = SINK + first * PAGE;
            let end = SINK + (first + PAGES_PER_READ).min(blocks) * PAGE;
            let rows = batch.try_slice(2, begin, end)?.to_vec()?;
            for (page, raw) in rows.as_chunks::<{ PAGE * WIDTH }>().0.iter().enumerate() {
                let mut values = vec![0.0f32; MOMENT].into_boxed_slice();
                for (r, row) in raw.as_chunks::<WIDTH>().0.iter().enumerate() {
                    accumulate(&mut values, row, begin + page * PAGE + r, &phase);
                }
                sketches.extend(route::sketch(&values, &coeff));
                while forest.last().is_some_and(|left| count(left) == count(&values)) {
                    let Some(mut left) = forest.pop() else { break };
                    merge(&mut left, &values);
                    values = left;
                }
                forest.push(values);
            }
        }
    }
    let packed_sketches: Vec<_> = sketches.iter().flatten().copied().collect();
    let packed_tree: Vec<_> = forest
        .iter()
        .flatten()
        .flat_map(|m| m.iter().map(|v| v.to_bits()))
        .collect();
    let dev = prefix.device();
    let uploaded = [
        Array::from_indices(&packed_sketches, &[b, blocks, route::WORDS], dev)?,
        Array::from_indices(&packed_tree, &[b, blocks.count_ones() as usize, MOMENT], dev)?,
        Array::from_indices(&coeff, &[COEFFS], dev)?,
    ];
    state.sketches = sketches;
    state.forest = forest;
    state.blocks = blocks;
    state.uploaded = Some(uploaded);
    Ok(())
}

/// Build the next persistent tree using only the newly closed pages.
pub(super) fn seal(
    previous: Option<&[Array; 2]>,
    (first, blocks, capacity): (usize, usize, usize),
    prefix: &Array,
    layer: usize,
    rotary: &Rotary<'_>,
) -> Result<[Array; 2]> {
    let coeff = if let Some([_, coeff]) = previous {
        coeff.clone()
    } else {
        Array::from_indices(&coefficients(layer, rotary)?, &[COEFFS], prefix.device())?
    };
    let mut inputs = Vec::with_capacity(3);
    if let Some([tree, _]) = previous {
        inputs.push(tree.clone());
    }
    inputs.extend([prefix.clone(), coeff.clone()]);
    let tree = Array::op(
        Prim::MlaDyadicSeal { first, blocks },
        Dtype::U32,
        vec![prefix.shape()[0], capacity, RECORD],
        prefix.device(),
        inputs,
    )?;
    Ok([tree, coeff])
}
