//! Paired complete-triplet `A-B-A` bootstrap statistics for `rustymetal tune`.
//!
//! Enforces:
//! - `>= 6` valid complete triplets (`A1, B, A2`) per lever evaluation
//! - `1024` bootstrap resamples of complete triplets with a fixed deterministic seed
//! - Both `2.5th` percentile ratio lower bounds (`B/A1` and `B/A2`) strictly `> 1.0`
//!   (joint one-sided 95% confidence via Bonferroni)
//! - Secondary metric regression `<= 3%` (`ratio >= 0.97`) against BOTH `A1` and `A2`
//! - Triplet invalidation on `> 3%` control drift (`|A2 - A1| / max(A1, A2)`) or any
//!   thermal/power state transition (or `Serious`/`Critical` thermal / `Battery` power)
//! - Held-out triplet recheck before promoting a candidate lever.

use kernels::metal::sys::{self, PowerSource, ThermalState};

pub const MIN_TRIPLETS: usize = 6;
pub const HELD_OUT_TRIPLETS: usize = 2;
pub const BOOTSTRAP_RESAMPLES: usize = 1024;
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 0x524D_5854_554E_4501;
pub const MAX_CONTROL_DRIFT: f64 = 0.03;
pub const MAX_SECONDARY_REGRESSION: f64 = 0.03;

/// Host thermal + power state snapshot captured around each arm/triplet.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EnvSnapshot {
    pub thermal: Option<ThermalState>,
    pub power: Option<PowerSource>,
}

impl EnvSnapshot {
    pub fn capture() -> Self {
        Self { thermal: sys::thermal_state(), power: sys::power_source() }
    }

    pub fn check_acceptable(&self, allow_battery: bool) -> Result<(), String> {
        if let Some(th) = self.thermal
            && matches!(th, ThermalState::Serious | ThermalState::Critical)
        {
            return Err(format!("thermal state {} is throttled", th.as_str()));
        }
        if !allow_battery && self.power == Some(PowerSource::Battery) {
            return Err("running on battery power (AC required)".into());
        }
        Ok(())
    }

    pub fn stable_with(&self, other: &Self) -> bool {
        self.thermal == other.thermal && self.power == other.power
    }
}

/// Higher-is-better paired arm measurements (invert latency before constructing).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ArmMetrics {
    pub primary: f64,
    pub secondary: f64,
}

impl ArmMetrics {
    #[cfg(test)]
    pub fn from_latency_secs(primary_sec: f64, secondary_sec: f64) -> Self {
        let inv = |s: f64| if s.is_finite() && s > 0.0 { 1.0 / s } else { f64::NAN };
        Self { primary: inv(primary_sec), secondary: inv(secondary_sec) }
    }

    fn is_valid(&self) -> bool {
        self.primary.is_finite()
            && self.primary > 0.0
            && self.secondary.is_finite()
            && self.secondary > 0.0
    }
}

/// One interleaved `A1, B, A2` complete triplet with surrounding environment snapshots.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TripletSample {
    pub a1: ArmMetrics,
    pub b: ArmMetrics,
    pub a2: ArmMetrics,
    pub env_start: EnvSnapshot,
    pub env_mid: EnvSnapshot,
    pub env_end: EnvSnapshot,
}

impl TripletSample {
    #[cfg(test)]
    pub fn with_stable_env(a1: ArmMetrics, b: ArmMetrics, a2: ArmMetrics, env: EnvSnapshot) -> Self {
        Self { a1, b, a2, env_start: env, env_mid: env, env_end: env }
    }
}

/// Statistical acceptance parameters for `A-B-A` paired bootstrap.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AbaBootstrapConfig {
    pub min_triplets: usize,
    pub resamples: usize,
    pub seed: u64,
    pub max_control_drift: f64,
    pub max_secondary_regression: f64,
    pub allow_battery: bool,
}

impl Default for AbaBootstrapConfig {
    fn default() -> Self {
        Self {
            min_triplets: MIN_TRIPLETS,
            resamples: BOOTSTRAP_RESAMPLES,
            seed: DEFAULT_BOOTSTRAP_SEED,
            max_control_drift: MAX_CONTROL_DRIFT,
            max_secondary_regression: MAX_SECONDARY_REGRESSION,
            allow_battery: false,
        }
    }
}

/// Computed `A-B-A` paired bootstrap summary.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AbaStats {
    pub valid_triplets: usize,
    pub invalidated_control_drift: usize,
    pub invalidated_env_drift: usize,
    pub primary_ratio_a1: f64,
    pub primary_ratio_a2: f64,
    pub primary_ci_lo_a1: f64,
    pub primary_ci_lo_a2: f64,
    pub secondary_ratio_a1: f64,
    pub secondary_ratio_a2: f64,
}

/// Outcome of evaluating a block of `A-B-A` triplets.
#[derive(Clone, Debug, PartialEq)]
pub enum AbaDecision {
    Accepted(AbaStats),
    Rejected { gate: &'static str, detail: String, stats: AbaStats },
}

/// Deterministic SplitMix64 PRNG for zero-dependency fixed-seed bootstrap resampling.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_index(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn control_drift(a1: f64, a2: f64) -> f64 {
    let hi = if a1 >= a2 { a1 } else { a2 };
    if !hi.is_finite() || hi <= 0.0 {
        return f64::INFINITY;
    }
    (a1 - a2).abs() / hi
}

fn geomean_ratio_t0(pairs: &[(f64, f64)]) -> f64 {
    if pairs.is_empty() {
        return f64::NAN;
    }
    let mut sum_ln = 0.0_f64;
    for &(num, den) in pairs {
        let r = num / den;
        if !r.is_finite() || r <= 0.0 {
            return f64::NAN;
        }
        sum_ln += reference::rope::ln_f64(r);
    }
    reference::rope::exp_f64(sum_ln / (pairs.len() as f64))
}

struct FilteredTriplets<'a> {
    valid: Vec<&'a TripletSample>,
    inv_ctrl: usize,
    inv_env: usize,
    first_env_err: Option<String>,
    max_ctrl_drift: f64,
}

fn filter_triplets<'a>(
    triplets: &'a [TripletSample],
    cfg: &AbaBootstrapConfig,
) -> FilteredTriplets<'a> {
    let mut valid = Vec::with_capacity(triplets.len());
    let mut inv_ctrl = 0usize;
    let mut inv_env = 0usize;
    let mut first_env_err = None;
    let mut max_ctrl_drift = 0.0_f64;

    let mut baseline_env: Option<EnvSnapshot> = None;
    for t in triplets {
        let env_bad = t
            .env_start
            .check_acceptable(cfg.allow_battery)
            .and_then(|()| t.env_mid.check_acceptable(cfg.allow_battery))
            .and_then(|()| t.env_end.check_acceptable(cfg.allow_battery));
        if let Err(msg) = env_bad {
            inv_env += 1;
            if first_env_err.is_none() {
                first_env_err = Some(msg);
            }
            continue;
        }
        if !t.env_start.stable_with(&t.env_mid) || !t.env_start.stable_with(&t.env_end) {
            inv_env += 1;
            if first_env_err.is_none() {
                first_env_err = Some("thermal/power changed mid-triplet".into());
            }
            continue;
        }
        if let Some(ref base) = baseline_env {
            if !base.stable_with(&t.env_start) {
                inv_env += 1;
                if first_env_err.is_none() {
                    first_env_err = Some("thermal/power changed across block".into());
                }
                continue;
            }
        } else {
            baseline_env = Some(t.env_start);
        }

        if !t.a1.is_valid() || !t.b.is_valid() || !t.a2.is_valid() {
            inv_ctrl += 1;
            continue;
        }
        let d_pri = control_drift(t.a1.primary, t.a2.primary);
        let d_sec = control_drift(t.a1.secondary, t.a2.secondary);
        let d = if d_pri >= d_sec { d_pri } else { d_sec };
        if d > max_ctrl_drift {
            max_ctrl_drift = d;
        }
        if d > cfg.max_control_drift {
            inv_ctrl += 1;
            continue;
        }
        valid.push(t);
    }

    FilteredTriplets { valid, inv_ctrl, inv_env, first_env_err, max_ctrl_drift }
}

/// Evaluate complete `A-B-A` triplets with paired 1024-resample bootstrap and drift/env gates.
pub fn evaluate_aba_triplets(triplets: &[TripletSample], cfg: &AbaBootstrapConfig) -> AbaDecision {
    let filt = filter_triplets(triplets, cfg);
    let mut stats = AbaStats {
        valid_triplets: filt.valid.len(),
        invalidated_control_drift: filt.inv_ctrl,
        invalidated_env_drift: filt.inv_env,
        ..AbaStats::default()
    };

    if filt.valid.len() < cfg.min_triplets {
        let (gate, detail) = if filt.inv_env > 0 && filt.inv_env >= filt.inv_ctrl {
            (
                "env_drift",
                format!(
                    "{} ({} valid < {} required, {} env-invalidated)",
                    filt.first_env_err.as_deref().unwrap_or("thermal/power changed"),
                    filt.valid.len(),
                    cfg.min_triplets,
                    filt.inv_env
                ),
            )
        } else if filt.inv_ctrl > 0 {
            (
                "control_drift",
                format!(
                    "control drift {:.2}% > {:.2}% ({} valid < {} required)",
                    filt.max_ctrl_drift * 100.0,
                    cfg.max_control_drift * 100.0,
                    filt.valid.len(),
                    cfg.min_triplets
                ),
            )
        } else {
            (
                "triplets",
                format!("only {} valid triplets (< {} required)", filt.valid.len(), cfg.min_triplets),
            )
        };
        return AbaDecision::Rejected { gate, detail, stats };
    }

    let n = filt.valid.len();
    let pri_a1: Vec<(f64, f64)> = filt.valid.iter().map(|t| (t.b.primary, t.a1.primary)).collect();
    let pri_a2: Vec<(f64, f64)> = filt.valid.iter().map(|t| (t.b.primary, t.a2.primary)).collect();
    let sec_a1: Vec<(f64, f64)> =
        filt.valid.iter().map(|t| (t.b.secondary, t.a1.secondary)).collect();
    let sec_a2: Vec<(f64, f64)> =
        filt.valid.iter().map(|t| (t.b.secondary, t.a2.secondary)).collect();

    stats.primary_ratio_a1 = geomean_ratio_t0(&pri_a1);
    stats.primary_ratio_a2 = geomean_ratio_t0(&pri_a2);
    stats.secondary_ratio_a1 = geomean_ratio_t0(&sec_a1);
    stats.secondary_ratio_a2 = geomean_ratio_t0(&sec_a2);

    // Precompute per-triplet log ratios in T0 f64 for fast deterministic bootstrap resampling.
    let ln_a1: Vec<f64> = pri_a1
        .iter()
        .map(|&(b, a)| reference::rope::ln_f64(b / a))
        .collect();
    let ln_a2: Vec<f64> = pri_a2
        .iter()
        .map(|&(b, a)| reference::rope::ln_f64(b / a))
        .collect();

    let resamples = cfg.resamples.max(1);
    let mut boot_a1 = Vec::with_capacity(resamples);
    let mut boot_a2 = Vec::with_capacity(resamples);
    let mut rng = SplitMix64(cfg.seed);
    let inv_n = 1.0_f64 / (n as f64);

    for _ in 0..resamples {
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for _ in 0..n {
            let idx = rng.next_index(n);
            s1 += ln_a1[idx];
            s2 += ln_a2[idx];
        }
        boot_a1.push(reference::rope::exp_f64(s1 * inv_n));
        boot_a2.push(reference::rope::exp_f64(s2 * inv_n));
    }
    boot_a1.sort_by(f64::total_cmp);
    boot_a2.sort_by(f64::total_cmp);

    let pct_idx = (((resamples as f64) * 0.025).floor() as usize).min(resamples - 1);
    stats.primary_ci_lo_a1 = boot_a1[pct_idx];
    stats.primary_ci_lo_a2 = boot_a2[pct_idx];

    if !stats.primary_ci_lo_a1.is_finite()
        || !stats.primary_ci_lo_a2.is_finite()
        || stats.primary_ci_lo_a1 <= 1.0
        || stats.primary_ci_lo_a2 <= 1.0
    {
        return AbaDecision::Rejected {
            gate: "bootstrap_ci",
            detail: format!(
                "95% CI lo vs A1={:.4}, vs A2={:.4} (both must be > 1.0)",
                stats.primary_ci_lo_a1, stats.primary_ci_lo_a2
            ),
            stats,
        };
    }

    let min_sec = 1.0 - cfg.max_secondary_regression;
    if !stats.secondary_ratio_a1.is_finite()
        || !stats.secondary_ratio_a2.is_finite()
        || stats.secondary_ratio_a1 < min_sec
        || stats.secondary_ratio_a2 < min_sec
    {
        return AbaDecision::Rejected {
            gate: "secondary_regression",
            detail: format!(
                "secondary ratio vs A1={:.4}, vs A2={:.4} (< {:.4} floor)",
                stats.secondary_ratio_a1, stats.secondary_ratio_a2, min_sec
            ),
            stats,
        };
    }

    AbaDecision::Accepted(stats)
}

/// Recheck a winning lever on fresh held-out `A-B-A` triplets before promoting it.
/// Fails closed if ANY held-out triplet suffers thermal/power drift or control drift `> 3%`,
/// or if fewer than `HELD_OUT_TRIPLETS.min(triplets.len()).max(1)` valid held-out triplets exist.
pub fn evaluate_held_out_triplets(
    triplets: &[TripletSample],
    cfg: &AbaBootstrapConfig,
) -> Result<AbaStats, (&'static str, String)> {
    let filt = filter_triplets(triplets, cfg);
    let min_required = HELD_OUT_TRIPLETS.min(triplets.len()).max(1);
    if filt.inv_env > 0 {
        return Err((
            "env_drift",
            format!(
                "held-out invalidated: {}",
                filt.first_env_err.as_deref().unwrap_or("thermal/power changed")
            ),
        ));
    }
    if filt.inv_ctrl > 0 {
        return Err((
            "control_drift",
            format!(
                "held-out control drift {:.2}% > {:.2}%",
                filt.max_ctrl_drift * 100.0,
                cfg.max_control_drift * 100.0
            ),
        ));
    }
    if filt.valid.len() < min_required {
        return Err((
            "held_out",
            format!(
                "only {} valid held-out triplets (< {} required)",
                filt.valid.len(),
                min_required
            ),
        ));
    }
    let pri_a1: Vec<(f64, f64)> = filt.valid.iter().map(|t| (t.b.primary, t.a1.primary)).collect();
    let pri_a2: Vec<(f64, f64)> = filt.valid.iter().map(|t| (t.b.primary, t.a2.primary)).collect();
    let sec_a1: Vec<(f64, f64)> =
        filt.valid.iter().map(|t| (t.b.secondary, t.a1.secondary)).collect();
    let sec_a2: Vec<(f64, f64)> =
        filt.valid.iter().map(|t| (t.b.secondary, t.a2.secondary)).collect();
    let r1 = geomean_ratio_t0(&pri_a1);
    let r2 = geomean_ratio_t0(&pri_a2);
    let s1 = geomean_ratio_t0(&sec_a1);
    let s2 = geomean_ratio_t0(&sec_a2);
    let min_sec = 1.0 - cfg.max_secondary_regression;
    if !r1.is_finite() || !r2.is_finite() || r1 <= 1.0 || r2 <= 1.0 {
        return Err((
            "held_out",
            format!("held-out primary ratio vs A1={r1:.4}, vs A2={r2:.4} (both must be > 1.0)"),
        ));
    }
    if !s1.is_finite() || !s2.is_finite() || s1 < min_sec || s2 < min_sec {
        return Err((
            "held_out",
            format!("held-out secondary ratio vs A1={s1:.4}, vs A2={s2:.4} (< {min_sec:.4})"),
        ));
    }
    Ok(AbaStats {
        valid_triplets: filt.valid.len(),
        invalidated_control_drift: filt.inv_ctrl,
        invalidated_env_drift: filt.inv_env,
        primary_ratio_a1: r1,
        primary_ratio_a2: r2,
        primary_ci_lo_a1: r1,
        primary_ci_lo_a2: r2,
        secondary_ratio_a1: s1,
        secondary_ratio_a2: s2,
    })
}
