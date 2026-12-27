use reference::math::exp_f32;
use reference::ops::{add, div, fma, mul, sub};
use reference::rope::sin_cos_f64;

use super::tree::{PAIRS, POS, Phase, accumulate, count, phase_angle, remainder};
use super::{CONTENT, MOMENT, PAGE, SINK, WIDTH};

struct Acc {
    peak: f32,
    weight: f32,
    value: [f32; CONTENT],
    bad: bool,
}

impl Acc {
    fn new() -> Self {
        Self {
            peak: 0.0,
            weight: 0.0,
            value: [0.0; CONTENT],
            bad: false,
        }
    }

    fn push(&mut self, score: f32, mass: f32, v: &[f32]) {
        if !score.is_finite() || !v[..CONTENT].iter().all(|x| x.is_finite()) {
            self.bad = true;
            return;
        }
        if mass == 0.0 {
            return;
        }
        let peak = if self.weight == 0.0 { score } else { self.peak.max(score) };
        let old = if self.weight == 0.0 { 0.0 } else { decay(sub(peak, self.peak)) };
        let new = mul(mass, decay(sub(peak, score)));
        self.weight = fma(self.weight, old, new);
        self.peak = peak;
        for (dst, &x) in self.value.iter_mut().zip(v) {
            *dst = fma(x, new, mul(*dst, old));
        }
    }

    fn exact(&mut self, q: &[f32], row: &[f32], scale: f32) {
        let score = q.iter().zip(row).fold(0.0, |d, (&q, &x)| fma(q, x, d));
        self.push(mul(score, scale), 1.0, row);
    }

    fn finish(mut self) -> [f32; CONTENT] {
        for x in &mut self.value {
            *x = div(*x, self.weight);
        }
        if self.bad || !self.value.iter().all(|x| x.is_finite()) {
            return [f32::NAN; CONTENT];
        }
        self.value
    }
}

fn damping(n: f32, harmonic: f32, cycles: (f32, f32)) -> f32 {
    let step = mul(0.5, harmonic);
    let span = mul(n, step);
    let angle = mul(mul(span, add(cycles.0, cycles.1)), core::f32::consts::TAU);
    if n <= 1.0 || angle.abs() < 5e-8 {
        1.0
    } else {
        let numerator = sin_cos_f64(f64::from(phase_angle(span, cycles))).0 as f32;
        let denominator = sin_cos_f64(f64::from(phase_angle(step, cycles))).0 as f32;
        div(numerator, mul(n, denominator))
    }
}

fn summary_score(q: &[f32], m: &[f32], phase: &Phase<'_>, scale: f32) -> f32 {
    let n = count(m) as f32;
    let mut dot = 0.0;
    let mut var = 0.0;
    for d in 0..CONTENT {
        dot = fma(q[d], m[d], dot);
        var = fma(mul(q[d], q[d]), div(m[WIDTH + d], n), var);
    }
    for j in 0..PAIRS {
        let cycles = phase.cycles(j);
        let (s, c) = sin_cos_f64(f64::from(phase_angle(m[POS], cycles)));
        let (a, b) = phase.channels(j);
        let qa = mul(phase.amp, fma(q[b], s as f32, mul(q[a], c as f32)));
        let qb = mul(phase.amp, fma(-q[a], s as f32, mul(q[b], c as f32)));
        let d = damping(n, 1.0, cycles);
        let ec = mul(0.5, add(1.0, damping(n, 2.0, cycles))).clamp(0.0, 1.0);
        let es = sub(1.0, ec);
        let z = fma(qb, m[b], mul(qa, m[a]));
        let other = fma(qb, m[a], mul(-qa, m[b]));
        dot = fma(d, z, dot);
        let va = div(m[WIDTH + a], n);
        let vb = div(m[WIDTH + b], n);
        let qa2 = mul(qa, qa);
        let qb2 = mul(qb, qb);
        var = fma(va, fma(qa2, ec, mul(qb2, es)), var);
        var = fma(vb, fma(qb2, ec, mul(qa2, es)), var);
        var = fma(mul(z, z), sub(ec, mul(d, d)).max(0.0), var);
        var = fma(mul(other, other), es, var);
    }
    let variance = mul(mul(0.5, mul(scale, scale)), var);
    if !variance.is_finite() {
        return f32::NAN;
    }
    fma(dot, scale, variance.clamp(0.0, 8.0))
}

fn decay(gap: f32) -> f32 {
    if gap > 88.0 { 0.0 } else { exp_f32(-gap) }
}

fn gate(score: f32, anchor: f32) -> f32 {
    let diff = sub(score, anchor);
    if diff >= 0.0 {
        div(1.0, fma(0.01, decay(diff), 1.0))
    } else {
        let w = decay(-diff);
        div(w, add(w, 0.01))
    }
}

fn forward_retained(
    m: &mut [f32], latent: &[f32], low: usize, high: usize, selected: &[usize], phase: &Phase<'_>,
) {
    let kept = high - low - selected.len();
    let mut pages = Vec::with_capacity(kept);
    let mut selected = selected.iter().copied().peekable();
    let mut index_sum = 0;
    m.fill(0.0);
    for page in low..high {
        if selected.next_if_eq(&page).is_some() {
            continue;
        }
        let pos = SINK + page * PAGE;
        let mut leaf = [0.0; MOMENT];
        for r in pos..pos + PAGE {
            accumulate(&mut leaf, &latent[r * WIDTH..(r + 1) * WIDTH], r, phase);
        }
        for d in 0..WIDTH {
            m[d] = add(m[d], leaf[d]);
        }
        pages.push(leaf);
        index_sum += page - low;
    }
    for d in 0..WIDTH {
        let mean = div(m[d], kept as f32);
        m[d] = mean;
        let m2 = pages.iter().fold(0.0, |sum, leaf| {
            let delta = sub(leaf[d], mean);
            add(sum, fma(PAGE as f32, mul(delta, delta), leaf[WIDTH + d]))
        });
        m[WIDTH + d] = if m2.is_finite() { m2.max(0.0) } else { f32::NAN };
    }
    let q_pages = index_sum / kept;
    let r_pages = index_sum % kept;
    m[POS] = fma(div(r_pages as f32, kept as f32), PAGE as f32, add((SINK + (low + q_pages) * PAGE) as f32, 31.5));
    m[super::tree::MASS] = f32::from_bits((kept * PAGE) as u32);
}

pub(super) fn residuals(latent: &[f32], forest: &[f32], ids: &[usize], phase: &Phase<'_>) -> Vec<f32> {
    let mut residuals = forest.to_vec();
    let mut low = 0;
    for m in residuals.as_chunks_mut::<MOMENT>().0 {
        let high = low + count(m) / PAGE;
        let selected = &ids[ids.partition_point(|&p| p < low)..ids.partition_point(|&p| p < high)];
        let kept = high - low - selected.len();
        if kept == 0 {
            m[super::tree::MASS] = 0.0;
        } else if kept <= selected.len() && kept <= 16 {
            forward_retained(m, latent, low, high, selected, phase);
        } else if !selected.is_empty() {
            let mut removed = vec![0.0; MOMENT];
            for &page in selected {
                let pos = SINK + page * PAGE;
                for r in pos..pos + PAGE {
                    accumulate(&mut removed, &latent[r * WIDTH..(r + 1) * WIDTH], r, phase);
                }
            }
            remainder(m, &removed);
        }
        low = high;
    }
    residuals
}

pub(super) fn attend(
    q: &[f32],
    latent: &[f32],
    blocks: usize,
    ids: &[usize],
    residual: &[f32],
    phase: &Phase<'_>,
    scale: f32,
) -> [f32; CONTENT] {
    if !q.iter().all(|x| x.is_finite()) {
        return [f32::NAN; CONTENT];
    }
    let row = |r: usize| &latent[r * WIDTH..(r + 1) * WIDTH];
    let mut out = Acc::new();
    for r in (0..SINK).chain(SINK + blocks * PAGE..latent.len() / WIDTH) {
        out.exact(q, row(r), scale);
    }
    let anchor = out.peak;
    for &page in ids {
        let start = SINK + page * PAGE;
        for r in start..start + PAGE {
            out.exact(q, row(r), scale);
        }
    }
    for m in residual.as_chunks::<MOMENT>().0.iter().filter(|m| count(*m) != 0) {
        let score = summary_score(q, m, phase, scale);
        out.push(score, mul(count(m) as f32, gate(score, anchor)), m);
    }
    out.finish()
}
