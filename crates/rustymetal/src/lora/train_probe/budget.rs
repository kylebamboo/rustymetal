//! Safe memory budget, swap-growth bounds, and live headroom revalidation for Mode-A training
//! auto-probe (`approved-spec.md` §4.1 & §4.3).

use crate::preflight::{Facts, gt_frac};
use crate::{Error, Result};

const GIB: u64 = 1 << 30;

/// Maximum admissible host swap growth above pre-probe baseline (`256 MiB`).
pub const MAX_PROBE_SWAP_DELTA_BYTES: u64 = 256 << 20;

/// Projection cutoff numerator/denominator (`94%`).
pub const PROJECTION_CAP_NUM: u128 = 94;
/// Live stop cutoff numerator/denominator (`95%`).
pub const LIVE_STOP_CAP_NUM: u128 = 95;
/// Percentage denominator (`100`).
pub const PCT_DEN: u128 = 100;

/// Point-in-time host & allocator telemetry snapshot (real Metal/host in production, injectable in
/// deterministic CPU unit tests).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ProbeLiveTelemetry {
    pub alloc_live_bytes: u64,
    pub alloc_step_peak_bytes: u64,
    pub metal_allocated_bytes: u64,
    pub self_phys_footprint_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
}

impl ProbeLiveTelemetry {
    /// Capture live telemetry from the allocator, Metal device, and OS host probes.
    pub fn capture() -> Self {
        let metal_allocated_bytes = kernels::metal::Device::system_default()
            .ok()
            .map_or(0, |d| d.current_allocated_size());
        Self {
            alloc_live_bytes: u64::try_from(crate::alloc::live_bytes()).unwrap_or(0),
            alloc_step_peak_bytes: crate::alloc::step_peak_bytes(),
            metal_allocated_bytes,
            self_phys_footprint_bytes: kernels::metal::host::self_phys_footprint(),
            swap_used_bytes: kernels::metal::host::swap_usage().map(|s| s.used_bytes),
        }
    }
}

/// Validated invocation memory budget and pre-probe baselines.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProbeBudget {
    /// Initial validated budget (upper bound; never grows during a probe climb).
    pub initial_budget_bytes: u64,
    /// Current effective budget after live headroom refreshes (`<= initial_budget_bytes`).
    pub effective_budget_bytes: u64,
    /// Pre-probe allocator live baseline after lazy `AdamW` eval + `alloc::clear_cache()`.
    pub m_static_live: u64,
    /// Pre-probe Metal `currentAllocatedSize` baseline after lazy `AdamW` eval + `alloc::clear_cache()`.
    pub m_static_metal: u64,
    /// Pre-probe host swap usage baseline (`None` when `vm.swapusage` is unavailable).
    pub swap_baseline_bytes: Option<u64>,
    /// True when `vm.swapusage` was unavailable and the caller should emit the one-time warning.
    pub swap_unavailable: bool,
}

fn frac_floor(bytes: u64, num: u128, den: u128) -> u64 {
    ((u128::from(bytes) * num) / den) as u64
}

/// Compute raw live safe budget from `facts` and `self_phys_footprint`:
/// `min(0.90 * wired, 0.85 * ram).saturating_sub(gpu_rss)`, capped by
/// `self_phys_footprint + 0.90 * reclaimable` when both are available.
pub fn compute_live_budget(
    facts: &Facts,
    self_phys_footprint: Option<u64>,
    explicit_mem_budget: Option<u64>,
    cmd: &str,
) -> Result<u64> {
    let wired = facts.effective_wired_limit().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{cmd}: training autotune could not determine Metal memory ceiling"
        ))
    })?;
    let wired_cap = frac_floor(wired, 90, 100);
    let ram_cap = facts
        .physical_memory
        .map_or(wired_cap, |ram| frac_floor(ram, 85, 100));
    let mut live = wired_cap.min(ram_cap).saturating_sub(facts.gpu_rss_bytes());
    if let (Some(pf), Some(recl)) = (self_phys_footprint, facts.reclaimable_bytes) {
        let recl_cap = pf.saturating_add(frac_floor(recl, 90, 100));
        live = live.min(recl_cap);
    }
    Ok(explicit_mem_budget.map_or(live, |b| b.min(live)))
}

impl ProbeBudget {
    /// Validate ceiling and static headroom (`<= 94%` of budget) and construct a [`ProbeBudget`].
    pub fn initialize(
        cmd: &str,
        facts: &Facts,
        static_snap: ProbeLiveTelemetry,
        explicit_mem_budget: Option<u64>,
    ) -> Result<Self> {
        let budget = compute_live_budget(
            facts,
            static_snap.self_phys_footprint_bytes,
            explicit_mem_budget,
            cmd,
        )?;
        let static_max = static_snap
            .alloc_live_bytes
            .max(static_snap.metal_allocated_bytes);
        if budget == 0 || gt_frac(static_max, budget, PROJECTION_CAP_NUM, PCT_DEN) {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune refused: insufficient safe memory headroom ({:.2} GiB static vs {:.2} GiB budget)",
                static_max as f64 / GIB as f64,
                budget as f64 / GIB as f64,
            )));
        }
        Ok(Self {
            initial_budget_bytes: budget,
            effective_budget_bytes: budget,
            m_static_live: static_snap.alloc_live_bytes,
            m_static_metal: static_snap.metal_allocated_bytes,
            swap_baseline_bytes: static_snap.swap_used_bytes,
            swap_unavailable: static_snap.swap_used_bytes.is_none(),
        })
    }

    /// Refresh live headroom before a trial; never increases `effective_budget_bytes` above
    /// `initial_budget_bytes`.
    pub fn refresh_live_headroom(
        &mut self,
        cmd: &str,
        facts: &Facts,
        snap: ProbeLiveTelemetry,
        explicit_mem_budget: Option<u64>,
    ) -> Result<u64> {
        let live = compute_live_budget(facts, snap.self_phys_footprint_bytes, explicit_mem_budget, cmd)?;
        self.effective_budget_bytes = self.initial_budget_bytes.min(live);
        Ok(self.effective_budget_bytes)
    }

    /// True iff `projected_bytes <= 94%` of `effective_budget_bytes` (exact equality admissible).
    pub fn projection_admissible(&self, projected_bytes: u64) -> bool {
        self.effective_budget_bytes > 0
            && !gt_frac(
                projected_bytes,
                self.effective_budget_bytes,
                PROJECTION_CAP_NUM,
                PCT_DEN,
            )
    }

    /// Check live memory & swap stop conditions (`<= 95%` of budget, swap delta `<= 256 MiB`;
    /// exact equality admissible). Returns `Err(reason)` if any limit is exceeded.
    pub fn check_live_limits(&self, snap: ProbeLiveTelemetry) -> std::result::Result<(), String> {
        let peak = snap.alloc_step_peak_bytes.max(snap.metal_allocated_bytes);
        if self.effective_budget_bytes == 0
            || gt_frac(peak, self.effective_budget_bytes, LIVE_STOP_CAP_NUM, PCT_DEN)
        {
            return Err(format!(
                "live peak {:.2} GiB exceeded 95% of {:.2} GiB budget",
                peak as f64 / GIB as f64,
                self.effective_budget_bytes as f64 / GIB as f64,
            ));
        }
        if let Some(pf) = snap.self_phys_footprint_bytes
            && gt_frac(pf, self.effective_budget_bytes, LIVE_STOP_CAP_NUM, PCT_DEN)
        {
            return Err(format!(
                "phys_footprint {:.2} GiB exceeded 95% of {:.2} GiB budget",
                pf as f64 / GIB as f64,
                self.effective_budget_bytes as f64 / GIB as f64,
            ));
        }
        if let (Some(base), Some(now)) = (self.swap_baseline_bytes, snap.swap_used_bytes) {
            let delta = now.saturating_sub(base);
            if delta > MAX_PROBE_SWAP_DELTA_BYTES {
                return Err(format!(
                    "swap grew by {:.1} MiB (> 256 MiB limit)",
                    delta as f64 / (1u64 << 20) as f64,
                ));
            }
        }
        Ok(())
    }

    /// Format the exact verbatim warning emitted once when `vm.swapusage` is unavailable.
    pub fn swap_unavailable_warning(cmd: &str) -> String {
        format!(
            "{cmd}: autotune: warning: host swap telemetry unavailable (vm.swapusage); relying on Metal/phys_footprint ceilings only"
        )
    }
}
