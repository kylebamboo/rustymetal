//! Scale-free Lagrangian dual LRU page-in controller and COW refcount pin guards for Wave 4
//! tiered sealed KV page spilling (`docs/fp-contract/kvcache.md`).

use crate::{Error, Result};
use reference::ops::{add, div, mul, sqrt, sub};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const DEFAULT_KAPPA: usize = 2;
pub const DEFAULT_BETA: f32 = 0.15;
pub const DEFAULT_ETA: f32 = 0.25;
pub const PI_MAX: f32 = 16.0;
pub const PAGE_FLAG_V_WIDTH_2B: u32 = 1;

/// Configuration for the per-layer Lagrangian dual LRU controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualLruConfig {
    pub gpu_pages: usize,
    pub kappa: usize,
    pub beta: f32,
    pub eta: f32,
    pub pi_max: f32,
    pub deterministic: bool,
}

impl Default for DualLruConfig {
    fn default() -> Self {
        Self { gpu_pages: 64, kappa: DEFAULT_KAPPA, beta: DEFAULT_BETA, eta: DEFAULT_ETA, pi_max: PI_MAX, deterministic: true }
    }
}

impl DualLruConfig {
    pub fn validate(&self) -> Result<()> {
        if self.gpu_pages == 0 { return Err(Error::InvalidArgument("--kv-gpu-pages must be >= 1".into())); }
        if self.kappa == 0 { return Err(Error::InvalidArgument("--kv-spill-kappa must be >= 1".into())); }
        if !self.beta.is_finite() || self.beta < 0.0 || !self.eta.is_finite() || self.eta < 0.0 || !self.pi_max.is_finite() || self.pi_max < 0.0 {
            return Err(Error::InvalidArgument("dual LRU hyperparameters must be finite and non-negative".into()));
        }
        Ok(())
    }
}

/// Scale-free Hamming score `z = (d_eff - 2 * min_hamming_dist) / sqrt(d_eff)` (unit variance across D).
#[inline]
pub fn scale_free_z(dim: usize, min_hamming_dist: u32) -> f32 {
    div(sub(dim as f32, mul(2.0, min_hamming_dist as f32)), sqrt(dim as f32))
}

/// 32-bit sortable key matching `paged_dyadic_route_t1.metal`: `(qsc << 16) | (logical & 0xffff)`.
#[inline]
pub fn route_score_key(score: f32, logical: u32) -> u32 {
    let qsc = mul(add(score, 24.0), 512.0).round_ties_even().clamp(0.0, 65535.0) as u32;
    (qsc << 16) | (logical & 0xffff)
}

/// Output of one routing step before the deterministic `t -> t+1` step-barrier commit.
#[derive(Clone, Debug, PartialEq)]
pub struct DualStepDecision {
    pub selected: Vec<u32>,
    pub cold_faults: Vec<u32>,
    pub deferred_prefetch: Vec<u32>,
    pub misses: u32,
    pub next_pi: f32,
    pub lambda_used: f32,
}

/// Shared COW refcount pin table preventing eviction of pages actively referenced or in-flight.
#[derive(Clone, Default, Debug)]
pub struct PagePinTable {
    inner: Arc<Mutex<HashMap<(usize, u32), u32>>>,
}

/// RAII pin guard decrementing `(layer, page_id)` refcount unconditionally on drop.
#[derive(Debug)]
pub struct PagePinGuard {
    table: PagePinTable,
    layer: usize,
    page_id: u32,
}

impl PagePinTable {
    pub fn pin(&self, layer: usize, page_id: u32) -> PagePinGuard {
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cnt = map.entry((layer, page_id)).or_insert(0);
        *cnt = cnt.saturating_add(1);
        PagePinGuard { table: self.clone(), layer, page_id }
    }

    pub fn is_pinned(&self, layer: usize, page_id: u32) -> bool {
        self.pin_count(layer, page_id) > 0
    }

    pub fn pin_count(&self, layer: usize, page_id: u32) -> u32 {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).get(&(layer, page_id)).copied().unwrap_or(0)
    }
}

impl Drop for PagePinGuard {
    fn drop(&mut self) {
        let mut map = self.table.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cnt) = map.get_mut(&(self.layer, self.page_id)) {
            if *cnt <= 1 { map.remove(&(self.layer, self.page_id)); } else { *cnt -= 1; }
        }
    }
}

/// Per-(sequence, global-layer) GPU-resident LRU set `R_{t,l}` and dual price `pi_{t,l}`.
#[derive(Clone, Debug)]
pub struct LayerDualLru {
    layer: usize,
    cfg: DualLruConfig,
    resident: Vec<u32>,
    pi: f32,
    pins: PagePinTable,
}

impl LayerDualLru {
    pub fn new(layer: usize, cfg: DualLruConfig, pins: PagePinTable) -> Self {
        Self { layer, cfg, resident: Vec::with_capacity(cfg.gpu_pages), pi: 0.0, pins }
    }

    pub fn pi(&self) -> f32 { self.pi }
    #[doc(hidden)]
    pub fn set_pi(&mut self, pi: f32) { self.pi = pi.clamp(0.0, self.cfg.pi_max); }
    pub fn lambda(&self) -> f32 { add(self.cfg.beta, self.pi) }
    pub fn is_resident(&self, page_id: u32) -> bool { self.resident.contains(&page_id) }
    pub fn resident_pages(&self) -> &[u32] { &self.resident }

    pub fn insert_resident(&mut self, page_id: u32) -> Vec<u32> {
        self.touch(page_id);
        self.evict_excess()
    }

    pub fn residency_bitmap(&self, max_pages: usize) -> Vec<u32> {
        let mut bm = vec![0u32; max_pages.max(1).div_ceil(32)];
        self.fill_residency_bitmap(&mut bm);
        bm
    }

    pub(crate) fn fill_residency_bitmap(&self, bitmap: &mut [u32]) {
        bitmap.fill(0);
        for &pid in &self.resident {
            if let Some(word) = bitmap.get_mut((pid as usize) >> 5) {
                *word |= 1u32 << (pid & 31);
            }
        }
    }

    pub fn reset_pi(&mut self) { self.pi = 0.0; }

    pub fn reset(&mut self) {
        self.resident.clear();
        self.reset_pi();
    }

    pub fn retain_pages(&mut self, live: &[u32]) { self.resident.retain(|p| live.contains(p)); }

    /// Select top-`min(top_k, b_t)` blocks via `z(b) + lambda * 1[resident]`, pick up to `kappa`
    /// deferred cold candidates ranked by unpenalized `z`, and compute `pi_{t+1,l}`.
    pub fn select_step(&self, page_ids: &[u32], z_scores: &[f32], top_k: usize) -> Result<DualStepDecision> {
        if page_ids.len() != z_scores.len() { return Err(Error::InvalidArgument("dual LRU: page_ids and z_scores length mismatch".into())); }
        if page_ids.len() > 65536 { return Err(Error::InvalidArgument("dual LRU: blocks exceed 16-bit logical ID packing limit (65536)".into())); }
        let (k, lambda) = (top_k.min(page_ids.len()), self.lambda());
        if k == 0 {
            return Ok(DualStepDecision { selected: Vec::new(), cold_faults: Vec::new(), deferred_prefetch: Vec::new(), misses: 0, next_pi: self.pi, lambda_used: lambda });
        }
        let mut ranked: Vec<(u32, u32, bool)> = page_ids.iter().zip(z_scores).enumerate().map(|(b, (&pid, &z))| {
            let res = self.is_resident(pid);
            (route_score_key(if res { add(z, lambda) } else { z }, b as u32), b as u32, res)
        }).collect();
        ranked.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut selected: Vec<u32> = ranked[..k].iter().map(|x| x.1).collect();
        let min_sel_res_z = ranked[..k].iter().filter(|x| x.2).map(|x| z_scores[x.1 as usize]).reduce(f32::min);
        selected.sort_unstable();
        let (cold_faults, misses) = self.count_cold_faults(page_ids, &selected);
        let mut deferred: Vec<(u32, u32, u32)> = Vec::new();
        if let Some(floor_z) = min_sel_res_z {
            for &(_, b, res) in &ranked[k..] {
                if !res && z_scores[b as usize] >= floor_z {
                    deferred.push((route_score_key(z_scores[b as usize], b), b, page_ids[b as usize]));
                }
            }
            deferred.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
        let mut chosen_def: Vec<(u32, u32)> = Vec::with_capacity(self.cfg.kappa);
        for (_, b, pid) in deferred {
            if !cold_faults.contains(&pid) && !chosen_def.iter().any(|&(_, p)| p == pid) {
                chosen_def.push((b, pid));
                if chosen_def.len() == self.cfg.kappa { break; }
            }
        }
        chosen_def.sort_unstable_by_key(|&(b, _)| b);
        let deferred_prefetch = chosen_def.into_iter().map(|(_, pid)| pid).collect();
        let next_pi = add(self.pi, mul(self.cfg.eta, sub(misses as f32, self.cfg.kappa as f32))).clamp(0.0, self.cfg.pi_max);
        Ok(DualStepDecision { selected, cold_faults, deferred_prefetch, misses, next_pi, lambda_used: lambda })
    }

    pub fn decision_from_gpu(&self, page_ids: &[u32], selected_logical: &[u32], deferred_logical: &[u32]) -> DualStepDecision {
        let mut selected: Vec<u32> = selected_logical.iter().copied().filter(|&b| (b as usize) < page_ids.len()).collect();
        selected.sort_unstable();
        selected.dedup();
        let (cold_faults, misses) = self.count_cold_faults(page_ids, &selected);
        let mut def_b: Vec<u32> = deferred_logical.iter().copied().filter(|&b| (b as usize) < page_ids.len()).collect();
        def_b.sort_unstable();
        def_b.dedup();
        let mut deferred_prefetch = Vec::with_capacity(self.cfg.kappa);
        for b in def_b {
            let pid = page_ids[b as usize];
            if !self.is_resident(pid) && !cold_faults.contains(&pid) && !deferred_prefetch.contains(&pid) {
                deferred_prefetch.push(pid);
                if deferred_prefetch.len() == self.cfg.kappa { break; }
            }
        }
        let next_pi = add(self.pi, mul(self.cfg.eta, sub(misses as f32, self.cfg.kappa as f32))).clamp(0.0, self.cfg.pi_max);
        DualStepDecision { selected, cold_faults, deferred_prefetch, misses, next_pi, lambda_used: self.lambda() }
    }

    fn count_cold_faults(&self, page_ids: &[u32], selected: &[u32]) -> (Vec<u32>, u32) {
        let (mut cold_faults, mut misses) = (Vec::new(), 0u32);
        for &b in selected {
            let pid = page_ids[b as usize];
            if !self.is_resident(pid) { misses += 1; if !cold_faults.contains(&pid) { cold_faults.push(pid); } }
        }
        (cold_faults, misses)
    }

    /// Commit `R_{t+1,l} = LRU_C(R_{t,l} U B_{t,l} U P_{t,l})` and `pi_{t+1,l}` at the step barrier.
    pub fn commit_step_barrier(
        &mut self, page_ids: &[u32], decision: &DualStepDecision, committed_prefetch: &[u32],
    ) -> Vec<u32> {
        if self.cfg.deterministic {
            for &pid in &decision.deferred_prefetch {
                if committed_prefetch.contains(&pid) { self.touch(pid); }
            }
        } else {
            for &pid in committed_prefetch { self.touch(pid); }
        }
        for &b in &decision.selected {
            if let Some(&pid) = page_ids.get(b as usize) && (self.is_resident(pid) || committed_prefetch.contains(&pid)) {
                self.touch(pid);
            }
        }
        self.pi = decision.next_pi;
        self.evict_excess()
    }

    fn touch(&mut self, page_id: u32) {
        if let Some(pos) = self.resident.iter().position(|&p| p == page_id) { self.resident.remove(pos); }
        self.resident.push(page_id);
    }

    fn evict_excess(&mut self) -> Vec<u32> {
        let (mut evicted, mut scan) = (Vec::new(), 0usize);
        while self.resident.len() > self.cfg.gpu_pages && scan < self.resident.len() {
            let pid = self.resident[scan];
            if self.pins.is_pinned(self.layer, pid) { scan += 1; } else {
                self.resident.remove(scan);
                evicted.push(pid);
            }
        }
        evicted
    }
}

/// Per-sequence stack of per-global-layer Lagrangian dual LRU controllers.
#[derive(Clone, Debug)]
pub struct SeqDualLru {
    layers: Vec<LayerDualLru>,
    pins: PagePinTable,
}

impl SeqDualLru {
    pub fn new(num_layers: usize, cfg: DualLruConfig) -> Result<Self> {
        Self::new_with_pins(num_layers, cfg, PagePinTable::default())
    }

    pub fn new_with_pins(num_layers: usize, cfg: DualLruConfig, pins: PagePinTable) -> Result<Self> {
        cfg.validate()?;
        Ok(Self { layers: (0..num_layers).map(|l| LayerDualLru::new(l, cfg, pins.clone())).collect(), pins })
    }

    pub fn layer(&self, layer: usize) -> Option<&LayerDualLru> { self.layers.get(layer) }
    pub fn layer_mut(&mut self, layer: usize) -> Option<&mut LayerDualLru> { self.layers.get_mut(layer) }
    pub fn pins(&self) -> &PagePinTable { &self.pins }
    pub fn reset_pi(&mut self) { for layer in &mut self.layers { layer.reset_pi(); } }
    pub fn reset_all(&mut self) { for layer in &mut self.layers { layer.reset(); } }
    pub fn retain_pages(&mut self, live: &[u32]) { for layer in &mut self.layers { layer.retain_pages(live); } }
}
