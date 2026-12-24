//! Fail-closed quality, determinism, and memory watchdog gates for `rustymetal tune`.
//!
//! Enforces:
//! - First greedy divergence gap `<= 0.025` nat (strictly T0 `f64` via `reference::rope::ln_f64`)
//! - Zero shingle repetition loops (exact `wsp::loop_detect::detect_loop` `LoopConfig::default()` parity)
//! - 3-depth passkey recall (10%, 50%, 90% needle placement)
//! - 1-second background wired / `phys_footprint` / Metal allocation & thermal/power watchdog
//! - Pinned verbatim rejection format: `tune: REJECTED lever {lever}: {gate} ({detail})`.

use kernels::metal::host;
use kernels::metal::sys::{self, PowerSource, ThermalState};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Maximum permitted first greedy divergence gap in nats (`<= 0.025` nat).
pub const MAX_GREEDY_DIVERGENCE_NAT: f64 = 0.025;

/// Deterministic 3-depth passkey table `(depth_pct, expected_needle)`.
pub const PASSKEY_DEPTHS: [(usize, &str); 3] = [
    (10, "4182-ALPHA"),
    (50, "7391-OMEGA"),
    (90, "9054-DELTA"),
];

/// Format the verbatim pinned rejection line emitted whenever a candidate lever fails any gate.
pub fn format_rejection(lever: &str, gate: &str, detail: &str) -> String {
    format!("tune: REJECTED lever {lever}: {gate} ({detail})")
}

/// Compute T0 `f64` log-softmax probability of `tok` from `logits` using `reference::rope::{exp_f64, ln_f64}`.
/// Fails closed if `logits` is empty, contains any non-finite value, or `tok` is out of range.
pub fn log_prob_t0(logits: &[f32], tok: usize) -> Result<f64, String> {
    if logits.is_empty() || tok >= logits.len() {
        return Err(format!("token {tok} out of range for vocab {}", logits.len()));
    }
    let mut mx = f64::NEG_INFINITY;
    for &x in logits {
        let xf = f64::from(x);
        if !xf.is_finite() {
            return Err("non-finite logit in greedy divergence check".into());
        }
        if xf > mx {
            mx = xf;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += reference::rope::exp_f64(f64::from(x) - mx);
    }
    let lse = mx + reference::rope::ln_f64(sum_exp);
    if !lse.is_finite() {
        return Err("non-finite log-sum-exp in greedy divergence check".into());
    }
    Ok(f64::from(logits[tok]) - lse)
}

/// Locate the first greedy token divergence between `base_tokens` and `cand_tokens` and compute
/// the T0 `f64` log-probability gap `|log P(tok_base) - log P(tok_cand)|` (in nats) on the same
/// target prefix `logits_at_divergence`.
///
/// Returns `Ok(None)` when the token streams are identical, or `Ok(Some((pos, gap_nat)))` on
/// first divergence.
pub fn first_greedy_divergence_nat_t0(
    base_tokens: &[u32],
    cand_tokens: &[u32],
    logits_at_divergence: Option<&[f32]>,
) -> Result<Option<(usize, f64)>, String> {
    let min_len = base_tokens.len().min(cand_tokens.len());
    for pos in 0..min_len {
        let tb = base_tokens[pos];
        let tc = cand_tokens[pos];
        if tb != tc {
            let logits = logits_at_divergence.ok_or_else(|| {
                format!("missing target logits at first divergence pos {pos} ({tb} != {tc})")
            })?;
            let lp_base = log_prob_t0(logits, tb as usize)?;
            let lp_cand = log_prob_t0(logits, tc as usize)?;
            let gap = (lp_base - lp_cand).abs();
            if !gap.is_finite() {
                return Err(format!("non-finite divergence gap at pos {pos}"));
            }
            return Ok(Some((pos, gap)));
        }
    }
    if base_tokens.len() != cand_tokens.len() {
        return Err(format!(
            "greedy length mismatch ({} vs {})",
            base_tokens.len(),
            cand_tokens.len()
        ));
    }
    Ok(None)
}

/// Enforce the `<= 0.025`-nat first greedy divergence gate.
pub fn check_greedy_divergence(
    base_tokens: &[u32],
    cand_tokens: &[u32],
    logits_at_divergence: Option<&[f32]>,
) -> Result<f64, String> {
    match first_greedy_divergence_nat_t0(base_tokens, cand_tokens, logits_at_divergence)? {
        None => Ok(0.0),
        Some((_pos, gap)) if gap <= MAX_GREEDY_DIVERGENCE_NAT => Ok(gap),
        Some((pos, gap)) => Err(format!(
            "pos {pos} gap {gap:.4} nat > {MAX_GREEDY_DIVERGENCE_NAT:.3} nat"
        )),
    }
}

/// Enforce zero consecutive shingle repetition loops (exact parity with
/// `wsp::loop_detect::detect_loop` under `LoopConfig { min_period: 1, max_period: 64, min_repeats: 3 }`,
/// verified 1:1 against `wsp::loop_detect::detect_loop` in `tests.rs` without adding a `bin -> wsp`
/// architecture edge).
pub fn check_shingle_loop(tokens: &[u32]) -> Result<(), String> {
    const MIN_PERIOD: usize = 1;
    const MAX_PERIOD: usize = 64;
    const MIN_REPEATS: usize = 3;
    let len = tokens.len();
    for onset in 0..len {
        let max_p = ((len - onset) / MIN_REPEATS).min(MAX_PERIOD);
        if max_p < MIN_PERIOD {
            break;
        }
        for period in MIN_PERIOD..=max_p {
            let pat = &tokens[onset..onset + period];
            let mut count = 1usize;
            let mut next = onset + period;
            while len - next >= period && &tokens[next..next + period] == pat {
                count += 1;
                next += period;
            }
            if count >= MIN_REPEATS {
                return Err(format!(
                    "shingle loop onset={onset} period={period} repeats={count}"
                ));
            }
        }
    }
    Ok(())
}

/// Construct a deterministic archival passkey prompt placing `needle` at `depth_pct` (`10`, `50`, `90`).
pub fn build_passkey_prompt(depth_pct: usize, needle: &str, total_notes: usize) -> String {
    let notes = total_notes.max(10);
    let insert_after = (notes.saturating_mul(depth_pct.clamp(1, 99)) / 100).clamp(1, notes - 1);
    let mut out = String::from("Read the following archival notes carefully:\n\n");
    for i in 1..=insert_after {
        out.push_str(&format!(
            "Note {i:02}: Regional archive sector {i:02} logged routine telemetry without incident.\n"
        ));
    }
    out.push_str(&format!("The secret verification code is {needle}.\n"));
    for i in (insert_after + 1)..=notes {
        out.push_str(&format!(
            "Note {i:02}: Regional archive sector {i:02} logged routine telemetry without incident.\n"
        ));
    }
    out.push_str(
        "\nWhat is the secret verification code mentioned in the text? Reply with only the code.",
    );
    out
}

/// Verify 3-depth passkey outputs `(depth_pct, expected_needle, generated_text)`.
/// Requires all three canonical depths (`10%`, `50%`, `90%`) to recall their exact needle without
/// leaking a wrong-depth needle.
pub fn check_passkey_3depth(results: &[(usize, &str, String)]) -> Result<(), String> {
    for &(depth, needle) in &PASSKEY_DEPTHS {
        let Some((_, _, text)) = results.iter().find(|(d, n, _)| *d == depth && *n == needle) else {
            return Err(format!("missing passkey evaluation at {depth}% depth"));
        };
        if !text.contains(needle) {
            return Err(format!("missed needle {needle} at {depth}% depth"));
        }
        for &(other_depth, other_needle) in &PASSKEY_DEPTHS {
            if other_depth != depth && text.contains(other_needle) {
                return Err(format!(
                    "cross-depth needle contamination ({other_needle}) at {depth}% depth"
                ));
            }
        }
    }
    Ok(())
}

/// Hard safety ceilings checked every 1 second by [`MemoryWatchdog`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WatchdogLimits {
    pub metal_alloc_limit_bytes: Option<u64>,
    pub phys_footprint_limit_bytes: Option<u64>,
    pub wired_limit_bytes: Option<u64>,
    pub allow_battery: bool,
}

/// Instantaneous telemetry sample polled by [`MemoryWatchdog`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WatchdogSample {
    pub metal_alloc_bytes: Option<u64>,
    pub phys_footprint_bytes: Option<u64>,
    pub wired_bytes: Option<u64>,
    pub thermal: Option<ThermalState>,
    pub power: Option<PowerSource>,
}

impl WatchdogSample {
    pub fn capture_live() -> Self {
        let metal_alloc_bytes = rustymetal::context()
            .ok()
            .map(|c| c.device.current_allocated_size());
        let phys_footprint_bytes = host::self_phys_footprint();
        let wired_bytes = sys::vm_statistics().map(|v| v.wired_bytes);
        Self {
            metal_alloc_bytes,
            phys_footprint_bytes,
            wired_bytes,
            thermal: sys::thermal_state(),
            power: sys::power_source(),
        }
    }
}

/// Validate a single watchdog telemetry sample against `limits`.
pub fn check_watchdog_sample(
    sample: &WatchdogSample,
    limits: &WatchdogLimits,
) -> Result<(), String> {
    if let (Some(alloc), Some(lim)) = (sample.metal_alloc_bytes, limits.metal_alloc_limit_bytes)
        && alloc > lim
    {
        return Err(format!(
            "Metal allocated {:.1} MiB > limit {:.1} MiB",
            alloc as f64 / (1024.0 * 1024.0),
            lim as f64 / (1024.0 * 1024.0)
        ));
    }
    if let (Some(pf), Some(lim)) = (sample.phys_footprint_bytes, limits.phys_footprint_limit_bytes)
        && pf > lim
    {
        return Err(format!(
            "phys_footprint {:.1} MiB > limit {:.1} MiB",
            pf as f64 / (1024.0 * 1024.0),
            lim as f64 / (1024.0 * 1024.0)
        ));
    }
    if let (Some(wired), Some(lim)) = (sample.wired_bytes, limits.wired_limit_bytes)
        && wired > lim
    {
        return Err(format!(
            "wired memory {:.1} MiB > limit {:.1} MiB",
            wired as f64 / (1024.0 * 1024.0),
            lim as f64 / (1024.0 * 1024.0)
        ));
    }
    if let Some(th) = sample.thermal
        && matches!(th, ThermalState::Serious | ThermalState::Critical)
    {
        return Err(format!("thermal state escalated to {}", th.as_str()));
    }
    if !limits.allow_battery && sample.power == Some(PowerSource::Battery) {
        return Err("switched to battery power during tune".into());
    }
    Ok(())
}

/// 1-second background watchdog checking Metal allocation, `phys_footprint`, wired memory, and
/// thermal/power state throughout candidate evaluation.
pub struct MemoryWatchdog {
    stop_flag: Arc<AtomicBool>,
    violation: Arc<Mutex<Option<String>>>,
    handle: Option<JoinHandle<()>>,
}

impl MemoryWatchdog {
    /// Start the live 1-second watchdog using real host/Metal telemetry probes.
    pub fn start_live(limits: WatchdogLimits) -> Self {
        Self::start_with_sampler(limits, Duration::from_secs(1), WatchdogSample::capture_live)
    }

    /// Start a watchdog polling `sampler` at `interval` (used by unit tests with deterministic samples).
    pub fn start_with_sampler<F>(limits: WatchdogLimits, interval: Duration, mut sampler: F) -> Self
    where
        F: FnMut() -> WatchdogSample + Send + 'static,
    {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let violation: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let stop_bg = Arc::clone(&stop_flag);
        let viol_bg = Arc::clone(&violation);
        let step = interval.min(Duration::from_millis(50)).max(Duration::from_millis(1));

        let handle = thread::spawn(move || {
            let mut elapsed = interval; // sample immediately on tick 0
            while !stop_bg.load(Ordering::Acquire) {
                if elapsed >= interval {
                    elapsed = Duration::ZERO;
                    let sample = sampler();
                    if let Err(msg) = check_watchdog_sample(&sample, &limits) {
                        if let Ok(mut guard) = viol_bg.lock()
                            && guard.is_none()
                        {
                            *guard = Some(msg);
                        }
                        break;
                    }
                }
                thread::sleep(step);
                elapsed += step;
            }
        });
        Self { stop_flag, violation, handle: Some(handle) }
    }

    /// Return any latched violation without stopping the watchdog.
    pub fn current_violation(&self) -> Option<String> {
        self.violation.lock().ok().and_then(|g| g.clone())
    }

    /// Stop and join the background watchdog thread, returning `Err(reason)` if a breach occurred.
    pub fn stop(mut self) -> Result<(), String> {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        match self.current_violation() {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }
}

impl Drop for MemoryWatchdog {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
