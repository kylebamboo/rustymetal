//! Host-side f64 KL / NLL scoring, parallel chunk reduction, decision-token classification,
//! compact baseline logit storage, and `--arm` specification parsing for `kv_quality`.

use rustymetal::kvcache::{DyadicDeltaMode, DyadicSparseConfig, KvQuant};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Dtype, Result};

pub const TAIL_START: usize = 1024;

#[derive(Default)]
pub struct KlStats {
    pub count: usize,
    pub sum: f64,
    pub max: f64,
    pub agree: usize,
}

impl KlStats {
    pub fn add(&mut self, kl: f64, agrees: bool) {
        self.max = if self.count == 0 { kl } else { self.max.max(kl) };
        self.count += 1;
        self.sum += kl;
        self.agree += usize::from(agrees);
    }

    pub fn mean(&self) -> f64 {
        if self.count == 0 { f64::NAN } else { self.sum / self.count as f64 }
    }

    pub fn json(&self) -> String {
        format!("{{{}}}", self.json_fields())
    }

    fn json_fields(&self) -> String {
        let n = self.count as f64;
        format!(
            r#""count":{},"mean_kl":{},"max_kl":{},"argmax_agree_pct":{}"#,
            self.count,
            json_float(self.sum / n),
            json_float(if self.count == 0 { f64::NAN } else { self.max }),
            json_float(100.0 * self.agree as f64 / n),
        )
    }

    pub fn print(&self, label: &str) {
        let n = self.count as f64;
        if self.count == 0 {
            println!("  {label}: 0 positions; metrics unavailable");
        } else {
            println!(
                "  {label}: {} positions; mean_kl {:.3e}, max_kl {:.3e}, argmax_agree_pct {:.2}%",
                self.count,
                self.sum / n,
                self.max,
                100.0 * self.agree as f64 / n,
            );
        }
    }
}

pub struct TailDistribution<'a> {
    stats: &'a KlStats,
    p95: f64,
    p99: f64,
    above_one: usize,
    max_pos: Option<usize>,
}

impl<'a> TailDistribution<'a> {
    pub fn new(stats: &'a KlStats, values: &[f64], start_pos: usize) -> Self {
        debug_assert_eq!(stats.count, values.len());
        let max_pos = values.iter().position(|&kl| kl == stats.max).map(|i| start_pos + i);
        let above_one = values.iter().filter(|&&kl| kl > 1.0).count();
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        Self {
            stats,
            p95: percentile_sorted(&sorted, 0.95),
            p99: percentile_sorted(&sorted, 0.99),
            above_one,
            max_pos,
        }
    }

    pub fn json(&self) -> String {
        let max_pos = self.max_pos.map_or_else(|| "null".into(), |p| p.to_string());
        format!(
            r#"{{{},"p95_kl":{},"p99_kl":{},"count_kl_gt_1":{},"max_kl_pos":{max_pos}}}"#,
            self.stats.json_fields(), json_float(self.p95), json_float(self.p99), self.above_one,
        )
    }

    pub fn print(&self, label: &str) {
        self.stats.print(label);
        if let Some(pos) = self.max_pos {
            println!(
                "    p95_kl {:.3e}, p99_kl {:.3e}, KL > 1: {}, max_kl_pos {pos}",
                self.p95, self.p99, self.above_one,
            );
        }
    }
}

pub fn json_float(value: f64) -> String {
    if value.is_finite() { value.to_string() } else { "null".into() }
}

/// Linearly interpolated quantile in `[0.0, 1.0]` (matching `eval_ppl/metrics.rs`).
pub fn percentile(values: &[f64], q: f64) -> f64 {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    percentile_sorted(&s, q)
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let i = pos as usize;
    let f = pos - i as f64;
    if i + 1 < sorted.len() { sorted[i] * (1.0 - f) + sorted[i + 1] * f } else { sorted[i] }
}

pub fn is_decision_token(before: &str, piece: &str, after: &str) -> bool {
    let trimmed = piece.trim_start();
    let Some(first) = trimmed.chars().next() else { return false };
    let prev = if trimmed.len() == piece.len() { before.chars().next_back() } else { None };
    let word_char = |ch: char| ch.is_alphanumeric() || ch == '_';
    if word_char(first) {
        return !prev.is_some_and(word_char);
    }

    // Read the whole comparison even when the tokenizer splits its punctuation across pieces.
    let op_char = |ch: char| matches!(ch, '>' | '<' | '=' | '!');
    if !op_char(first) || prev.is_some_and(op_char) {
        return false;
    }
    let mut op = trimmed.chars().chain(after.chars()).take_while(|&ch| op_char(ch));
    matches!(
        (op.next(), op.next(), op.next()),
        (Some('>' | '<'), None | Some('='), None) | (Some('=' | '!'), Some('='), None)
    )
}

pub fn decision_mask(tok: &Tokenizer, ids: &[u32]) -> Result<Vec<bool>> {
    let mut text = String::new();
    let mut ends = vec![0];
    let mut bytes = Vec::new();
    let mut lstrip = tok.lstrip_leading_space();
    for &id in ids {
        bytes.clear();
        tok.append_token_bytes(id, true, &mut lstrip, &mut bytes)?;
        text.push_str(&String::from_utf8_lossy(&bytes));
        ends.push(text.len());
    }
    Ok(ends
        .windows(2)
        .map(|w| is_decision_token(&text[..w[0]], &text[w[0]..w[1]], &text[w[1]..]))
        .collect())
}

#[derive(Clone, Copy, Debug)]
pub struct RowKlNll {
    pub kl: f64,
    pub nll_a: f64,
    pub nll_b: f64,
    pub agrees: bool,
    pub argmax_a: usize,
    pub argmax_b: usize,
}

/// Zero-allocation 2-pass centered `f64` KL(p_a || p_b), per-row NLLs, and argmax agreement.
///
/// Pass 1 finds `ma = max(a)` and `mb = max(b)` (plus argmaxes); Pass 2 accumulates
/// `ea = exp(va - ma)`, `eb = exp(vb - mb)`, and `ea * ((va - ma) - (vb - mb))`, giving
/// `kl = (ln(Z_b) - ln(Z_a)) + sum(ea * (da - db)) / Z_a` with zero inner-loop `ln()` and
/// zero `Vec<f64>` allocations.
pub fn row_kl_nll_f64(ra: &[u32], rb: &[u32], dt: Dtype, next: usize) -> RowKlNll {
    debug_assert_eq!(ra.len(), rb.len());
    let (mut best_a, mut best_a_f) = (0usize, dt.load(ra[0]));
    let (mut best_b, mut best_b_f) = (0usize, dt.load(rb[0]));
    let (mut ma, mut mb) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, (&ba, &bb)) in ra.iter().zip(rb).enumerate() {
        let fa = dt.load(ba);
        let fb = dt.load(bb);
        if fa > best_a_f {
            best_a = i;
            best_a_f = fa;
        }
        if fb > best_b_f {
            best_b = i;
            best_b_f = fb;
        }
        ma = ma.max(f64::from(fa));
        mb = mb.max(f64::from(fb));
    }
    let (mut sum_ea, mut sum_eb, mut sum_ea_diff) = (0.0f64, 0.0f64, 0.0f64);
    for (&ba, &bb) in ra.iter().zip(rb) {
        let da = f64::from(dt.load(ba)) - ma;
        let db = f64::from(dt.load(bb)) - mb;
        let ea = da.exp();
        sum_ea += ea;
        sum_eb += db.exp();
        sum_ea_diff += ea * (da - db);
    }
    let ln_za = sum_ea.ln();
    let ln_zb = sum_eb.ln();
    let kl = (ln_zb - ln_za) + sum_ea_diff / sum_ea;
    let nll_a = ln_za - (f64::from(dt.load(ra[next])) - ma);
    let nll_b = ln_zb - (f64::from(dt.load(rb[next])) - mb);
    RowKlNll {
        kl,
        nll_a,
        nll_b,
        agrees: best_a == best_b,
        argmax_a: best_a,
        argmax_b: best_b,
    }
}

/// Zero-allocation 2-pass centered `f64` NLL for a single logit row (used for non-decision `exact_b`).
pub fn row_nll_f64(rb: &[u32], dt: Dtype, next: usize) -> f64 {
    let mut mb = f64::NEG_INFINITY;
    for &bb in rb {
        mb = mb.max(f64::from(dt.load(bb)));
    }
    let mut sum_eb = 0.0f64;
    for &bb in rb {
        sum_eb += (f64::from(dt.load(bb)) - mb).exp();
    }
    sum_eb.ln() - (f64::from(dt.load(rb[next])) - mb)
}

/// Compute probability of two token indices under `row` without allocating (rare `KVQ_DEBUG` path).
pub fn row_probs_at(row: &[u32], dt: Dtype, idx0: usize, idx1: usize) -> (f64, f64) {
    let mut m = f64::NEG_INFINITY;
    for &b in row {
        m = m.max(f64::from(dt.load(b)));
    }
    let mut z = 0.0f64;
    for &b in row {
        z += (f64::from(dt.load(b)) - m).exp();
    }
    let p0 = (f64::from(dt.load(row[idx0])) - m).exp() / z;
    let p1 = (f64::from(dt.load(row[idx1])) - m).exp() / z;
    (p0, p1)
}

/// Compact host-side storage for single-pass baseline logits in `--arm` sweeps.
pub enum StoredLogits {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

/// Lazily initialized [`StoredLogits`] that captures the model's actual logits [`Dtype`] from
/// chunk 0 (rather than guessing from embedding weights) and asserts subsequent chunks match.
pub struct LazyStoredLogits {
    capacity_elems: usize,
    inner: Option<(Dtype, StoredLogits)>,
}

impl LazyStoredLogits {
    pub fn new(capacity_elems: usize) -> Self {
        Self { capacity_elems, inner: None }
    }

    /// Initialize storage on the first chunk using `dt`, assert subsequent chunks match `dt`, and
    /// append `bits`.
    pub fn push_chunk(&mut self, dt: Dtype, bits: &[u32]) {
        let cap = self.capacity_elems;
        let (captured, store) = self.inner.get_or_insert_with(|| (dt, StoredLogits::new(dt, cap)));
        assert_eq!(dt, *captured, "logits dtype");
        store.push_bits(bits);
    }

    pub fn dtype(&self) -> Option<Dtype> {
        self.inner.as_ref().map(|(dt, _)| *dt)
    }

    pub fn storage(&self) -> Option<&StoredLogits> {
        self.inner.as_ref().map(|(_, s)| s)
    }
}

impl StoredLogits {
    pub fn new(dt: Dtype, capacity_elems: usize) -> Self {
        match dt {
            Dtype::F16 | Dtype::BF16 => Self::U16(Vec::with_capacity(capacity_elems)),
            Dtype::F32 | Dtype::U32 => Self::U32(Vec::with_capacity(capacity_elems)),
        }
    }

    pub fn push_bits(&mut self, bits: &[u32]) {
        match self {
            Self::U16(v) => v.extend(bits.iter().map(|&b| b as u16)),
            Self::U32(v) => v.extend_from_slice(bits),
        }
    }

    #[inline]
    fn row_kl_nll(&self, row_start: usize, rb: &[u32], dt: Dtype, next: usize) -> RowKlNll {
        match self {
            Self::U32(va) => row_kl_nll_f64(&va[row_start..row_start + rb.len()], rb, dt, next),
            Self::U16(va) => {
                let ra = &va[row_start..row_start + rb.len()];
                let (mut best_a, mut best_a_f) = (0usize, dt.load(u32::from(ra[0])));
                let (mut best_b, mut best_b_f) = (0usize, dt.load(rb[0]));
                let (mut ma, mut mb) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                for (i, (&ba, &bb)) in ra.iter().zip(rb).enumerate() {
                    let fa = dt.load(u32::from(ba));
                    let fb = dt.load(bb);
                    if fa > best_a_f {
                        best_a = i;
                        best_a_f = fa;
                    }
                    if fb > best_b_f {
                        best_b = i;
                        best_b_f = fb;
                    }
                    ma = ma.max(f64::from(fa));
                    mb = mb.max(f64::from(fb));
                }
                let (mut sum_ea, mut sum_eb, mut sum_ea_diff) = (0.0f64, 0.0f64, 0.0f64);
                for (&ba, &bb) in ra.iter().zip(rb) {
                    let da = f64::from(dt.load(u32::from(ba))) - ma;
                    let db = f64::from(dt.load(bb)) - mb;
                    let ea = da.exp();
                    sum_ea += ea;
                    sum_eb += db.exp();
                    sum_ea_diff += ea * (da - db);
                }
                let ln_za = sum_ea.ln();
                let ln_zb = sum_eb.ln();
                let kl = (ln_zb - ln_za) + sum_ea_diff / sum_ea;
                let nll_a = ln_za - (f64::from(dt.load(u32::from(ra[next]))) - ma);
                let nll_b = ln_zb - (f64::from(dt.load(rb[next])) - mb);
                RowKlNll {
                    kl,
                    nll_a,
                    nll_b,
                    agrees: best_a == best_b,
                    argmax_a: best_a,
                    argmax_b: best_b,
                }
            }
        }
    }
}

fn worker_count(nrows: usize) -> usize {
    if nrows <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(nrows)
}

/// Score a chunk of `nrows = next_tokens.len()` rows in parallel via pure-`std` `thread::scope`.
pub fn score_chunk_parallel(
    la: &[u32],
    lb: &[u32],
    dt: Dtype,
    vocab: usize,
    next_tokens: &[u32],
) -> Vec<RowKlNll> {
    let nrows = next_tokens.len();
    let threads = worker_count(nrows);
    if threads == 1 {
        return (0..nrows)
            .map(|i| {
                let s = i * vocab;
                row_kl_nll_f64(&la[s..s + vocab], &lb[s..s + vocab], dt, next_tokens[i] as usize)
            })
            .collect();
    }
    let chunk_rows = nrows.div_ceil(threads);
    let mut parts: Vec<Vec<RowKlNll>> = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let r0 = t * chunk_rows;
            if r0 >= nrows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(nrows);
            handles.push(scope.spawn(move || {
                (r0..r1)
                    .map(|i| {
                        let s = i * vocab;
                        row_kl_nll_f64(
                            &la[s..s + vocab],
                            &lb[s..s + vocab],
                            dt,
                            next_tokens[i] as usize,
                        )
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            parts.push(h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
    });
    parts.into_iter().flatten().collect()
}

/// Score a chunk against compact [`StoredLogits`] baseline in parallel via pure-`std` `thread::scope`.
pub fn score_chunk_against_stored(
    base: &StoredLogits,
    base_row_offset: usize,
    lb: &[u32],
    dt: Dtype,
    vocab: usize,
    next_tokens: &[u32],
) -> Vec<RowKlNll> {
    let nrows = next_tokens.len();
    let threads = worker_count(nrows);
    if threads == 1 {
        return (0..nrows)
            .map(|i| {
                let b_start = (base_row_offset + i) * vocab;
                let s = i * vocab;
                base.row_kl_nll(b_start, &lb[s..s + vocab], dt, next_tokens[i] as usize)
            })
            .collect();
    }
    let chunk_rows = nrows.div_ceil(threads);
    let mut parts: Vec<Vec<RowKlNll>> = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let r0 = t * chunk_rows;
            if r0 >= nrows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(nrows);
            handles.push(scope.spawn(move || {
                (r0..r1)
                    .map(|i| {
                        let b_start = (base_row_offset + i) * vocab;
                        let s = i * vocab;
                        base.row_kl_nll(b_start, &lb[s..s + vocab], dt, next_tokens[i] as usize)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            parts.push(h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
    });
    parts.into_iter().flatten().collect()
}

/// Score `exact_a` / `exact_b` rows in parallel: computes full KL only on `need_kl[i] == true`,
/// and cheap `row_nll_f64` on all other rows.
pub fn score_exact_chunk_parallel(
    ea: &[u32],
    eb: &[u32],
    dt: Dtype,
    vocab: usize,
    next_tokens: &[u32],
    need_kl: &[bool],
) -> Vec<(f64, Option<f64>)> {
    let nrows = next_tokens.len();
    let score_row = |i: usize| {
        let s = i * vocab;
        let next = next_tokens[i] as usize;
        if need_kl[i] {
            let r = row_kl_nll_f64(&ea[s..s + vocab], &eb[s..s + vocab], dt, next);
            (r.nll_b, Some(r.kl))
        } else {
            (row_nll_f64(&eb[s..s + vocab], dt, next), None)
        }
    };
    let threads = worker_count(nrows);
    if threads == 1 {
        return (0..nrows).map(score_row).collect();
    }
    let chunk_rows = nrows.div_ceil(threads);
    let mut parts: Vec<Vec<(f64, Option<f64>)>> = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let r0 = t * chunk_rows;
            if r0 >= nrows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(nrows);
            handles.push(scope.spawn(move || (r0..r1).map(score_row).collect::<Vec<_>>()));
        }
        for h in handles {
            parts.push(h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
    });
    parts.into_iter().flatten().collect()
}

/// Parsed `--arm <quant>[:sparse=<k>[:off|diag|phase-smooth]]` specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmSpec {
    pub raw: String,
    pub quant: Option<KvQuant>,
    pub sparse: Option<DyadicSparseConfig>,
}

/// Parse `--arm <quant>[:sparse=<k>[:off|diag|phase-smooth]]` with zero hardcoded presets.
pub fn parse_arm_spec(raw: &str, tau_mass: Option<f32>) -> std::result::Result<ArmSpec, String> {
    let parts: Vec<&str> = raw.split(':').collect();
    if parts.is_empty() || parts.len() > 3 || parts[0].is_empty() {
        return Err(format!(
            "--arm: expected <quant>[:sparse=<k>[:off|diag|phase-smooth]], got {raw:?}"
        ));
    }
    let quant = rustymetal::kvcache::parse_kv_quant(parts[0])
        .map_err(|e| format!("--arm {raw:?}: {e}"))?;
    let mut sparse = if let Some(&sp) = parts.get(1) {
        let k_str = sp.strip_prefix("sparse=").ok_or_else(|| {
            format!("--arm {raw:?}: expected sparse=<k> in 2nd segment, got {sp:?}")
        })?;
        Some(rustymetal::offload::cli::parse_kv_sparse_top_k(k_str)?)
    } else {
        None
    };
    if let Some(&delta_str) = parts.get(2) {
        let delta = match delta_str {
            "off" => DyadicDeltaMode::Off,
            "diag" => DyadicDeltaMode::DiagClamped,
            "phase-smooth" => DyadicDeltaMode::PhaseSmooth,
            _ => {
                return Err(format!(
                    "--arm {raw:?}: expected off, diag, or phase-smooth, got {delta_str:?}"
                ));
            }
        };
        let mut s = sparse.ok_or_else(|| format!("--arm {raw:?}: delta mode requires sparse=<k>"))?;
        s = s.with_delta_mode(delta);
        if let Some(tau) = tau_mass
            && delta == DyadicDeltaMode::PhaseSmooth
        {
            s = s
                .try_with_tau_mass(tau)
                .map_err(|_| "--kv-sparse-tau-mass: expected a finite positive f32".to_string())?;
        }
        sparse = Some(s);
    }
    Ok(ArmSpec { raw: raw.to_string(), quant, sparse })
}
