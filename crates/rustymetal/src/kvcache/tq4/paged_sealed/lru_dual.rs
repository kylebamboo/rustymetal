//! Scale-free Lagrangian dual LRU page-in controller and COW refcount pin guards for Wave 4
//! tiered sealed KV page spilling (`docs/fp-contract/kvcache.md`).

use crate::{Error, Result};
use reference::ops::{add, div, mul, sqrt, sub};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const DEFAULT_KAPPA: usize = 2;
pub const DEFAULT_BETA: f32 = 0.15;
pub const DEFAULT_ETA: f32 = 0.25;
pub const DEFAULT_PI_INIT: f32 = 0.0;
pub const DEFAULT_COLD_ADMISSION_CAP: usize = 5;
pub const PI_MAX: f32 = 3.5;
pub const DELTA_PI_MAX: f32 = 2.0;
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

/// Safe upper bound on `lambda = beta + pi` for head dimension `dim`: `0.5 * sqrt(dim)`.
#[inline]
pub fn max_safe_lambda(dim: usize) -> f32 {
    mul(0.5, sqrt(dim as f32))
}

/// 32-bit sortable key matching `paged_dyadic_route_t1.metal`: `(qsc << 16) | (logical & 0xffff)`.
#[inline]
pub fn route_score_key(score: f32, logical: u32) -> u32 {
    let qsc = mul(add(score, 24.0), 512.0).round_ties_even().clamp(0.0, 65535.0) as u32;
    (qsc << 16) | (logical & 0xffff)
}

struct SelectedCold {
    selected: Vec<u32>,
    selected_votes: Vec<u32>,
    cold_faults: Vec<u32>,
    misses: u32,
    cold_map: HashMap<u32, (u32, u32)>,
}

/// Output of one routing step before the deterministic `t -> t+1` step-barrier commit.
#[derive(Clone, Debug, PartialEq)]
pub struct DualStepDecision {
    pub selected: Vec<u32>,
    pub selected_votes: Vec<u32>,
    pub cold_faults: Vec<u32>,
    pub deferred_prefetch: Vec<u32>,
    /// Uncapped distinct cold pages selected across all heads.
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
    pi_init: f32,
    pins: PagePinTable,
}

impl LayerDualLru {
    pub fn new(layer: usize, cfg: DualLruConfig, pins: PagePinTable) -> Self {
        let pi_init = DEFAULT_PI_INIT.clamp(0.0, cfg.pi_max.max(0.0));
        Self { layer, cfg, resident: Vec::with_capacity(cfg.gpu_pages), pi: pi_init, pi_init, pins }
    }

    /// Set the current price and the price restored by `reset_pi`.
    pub fn try_with_pi_init(mut self, pi_init: f32) -> Result<Self> {
        if !pi_init.is_finite() || !(0.0..=self.cfg.pi_max).contains(&pi_init) {
            return Err(Error::InvalidArgument(
                "dual LRU: pi_init must be finite and in [0, pi_max]".into(),
            ));
        }
        self.pi_init = pi_init;
        self.pi = pi_init;
        Ok(self)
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

    pub fn reset_pi(&mut self) { self.pi = self.pi_init; }

    pub fn reset(&mut self) {
        self.resident.clear();
        self.reset_pi();
    }

    pub fn retain_pages(&mut self, live: &[u32]) { self.resident.retain(|p| live.contains(p)); }

    /// Select top-`min(top_k, b_t)` blocks via `z(b) + lambda * 1[resident]`, pick up to
    /// `min(kappa, gpu_pages).saturating_sub(cold_faults.len())` deferred cold candidates ranked by descending
    /// `(z, logical)`, and compute step-clamped `pi_{t+1,l}`.
    pub fn select_step(&self, page_ids: &[u32], z_scores: &[f32], top_k: usize) -> Result<DualStepDecision> {
        self.select_step_multihead(page_ids, &[z_scores], top_k)
    }

    /// Multi-head CPU reference routing matching Metal `t1_tq4_paged_dyadic_{score,route}` +
    /// `decision_from_gpu` at `0-ULP` across `H_kv` heads and all supported head dimensions.
    pub fn select_step_multihead(
        &self,
        page_ids: &[u32],
        z_scores_per_head: &[&[f32]],
        top_k: usize,
    ) -> Result<DualStepDecision> {
        if z_scores_per_head.is_empty() {
            return Err(Error::InvalidArgument("dual LRU: z_scores_per_head must be non-empty".into()));
        }
        for &z_scores in z_scores_per_head {
            if page_ids.len() != z_scores.len() {
                return Err(Error::InvalidArgument("dual LRU: page_ids and z_scores length mismatch".into()));
            }
        }
        if page_ids.len() > 65536 {
            return Err(Error::InvalidArgument("dual LRU: blocks exceed 16-bit logical ID packing limit (65536)".into()));
        }
        let (k, lambda) = (top_k.min(page_ids.len()), self.lambda());
        if k == 0 {
            return Ok(DualStepDecision {
                selected: Vec::new(),
                selected_votes: Vec::new(),
                cold_faults: Vec::new(),
                deferred_prefetch: Vec::new(),
                misses: 0,
                next_pi: self.pi,
                lambda_used: lambda,
            });
        }
        let mut vote_map: HashMap<u32, u32> = HashMap::new();
        let mut def_agg: HashMap<u32, (f32, u32)> = HashMap::new();
        for &z_scores in z_scores_per_head {
            if k == page_ids.len() {
                for b in 0..page_ids.len() {
                    *vote_map.entry(b as u32).or_insert(0) += 1;
                }
                continue;
            }
            let mut ranked: Vec<(u32, u32, bool)> = page_ids.iter().zip(z_scores).enumerate().map(|(b, (&pid, &z))| {
                let res = self.is_resident(pid);
                (route_score_key(if res { add(z, lambda) } else { z }, b as u32), b as u32, res)
            }).collect();
            ranked.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            for &(_, b, _) in &ranked[..k] {
                *vote_map.entry(b).or_insert(0) += 1;
            }
            let min_sel_res_z = ranked[..k].iter().filter(|x| x.2).map(|x| z_scores[x.1 as usize]).reduce(f32::min);
            if let Some(floor_z) = min_sel_res_z {
                let mut head_def: Vec<(f32, u32)> = ranked[k..].iter().filter_map(|&(_, b, res)| {
                    let z = z_scores[b as usize];
                    (!res && z >= floor_z).then_some((z, b))
                }).collect();
                head_def.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                head_def.truncate(self.cfg.kappa);
                for (z, b) in head_def {
                    def_agg.entry(b)
                        .and_modify(|(max_z, votes)| {
                            if z.total_cmp(max_z).is_gt() { *max_z = z; }
                            *votes += 1;
                        })
                        .or_insert((z, 1));
                }
            }
        }
        let SelectedCold { selected, selected_votes, cold_faults, misses, cold_map } =
            self.collect_selected_and_cold(page_ids, vote_map);
        let def_budget = self.deferred_budget(cold_faults.len());
        let mut deferred_prefetch = Vec::with_capacity(def_budget);
        if def_budget > 0 && !def_agg.is_empty() {
            let mut def_ranked: Vec<(f32, u32, u32)> = def_agg.into_iter().filter_map(|(logical, (max_z, votes))| {
                let pid = page_ids[logical as usize];
                (!self.is_resident(pid) && !cold_map.contains_key(&pid)).then_some((max_z, votes, logical))
            }).collect();
            def_ranked.sort_unstable_by(|a, b| {
                b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2))
            });
            for (_, _, logical) in def_ranked {
                let pid = page_ids[logical as usize];
                if !deferred_prefetch.contains(&pid) {
                    deferred_prefetch.push(pid);
                    if deferred_prefetch.len() == def_budget { break; }
                }
            }
        }
        let next_pi = self.next_pi(misses, cold_faults.len());
        Ok(DualStepDecision { selected, selected_votes, cold_faults, deferred_prefetch, misses, next_pi, lambda_used: lambda })
    }

    pub fn decision_from_gpu(
        &self,
        page_ids: &[u32],
        hkv: usize,
        selected_logical: &[u32],
        deferred_packed: &[u32],
    ) -> Result<DualStepDecision> {
        if hkv == 0 {
            return Err(Error::InvalidArgument("dual LRU: hkv must be >= 1".into()));
        }
        if page_ids.len() > 65536 {
            return Err(Error::InvalidArgument("dual LRU: blocks exceed 16-bit logical ID packing limit (65536)".into()));
        }
        if !selected_logical.len().is_multiple_of(hkv) {
            return Err(Error::InvalidArgument("dual LRU: selected_logical length must be a multiple of hkv".into()));
        }
        if !deferred_packed.len().is_multiple_of(hkv) {
            return Err(Error::InvalidArgument("dual LRU: deferred_packed length must be a multiple of hkv".into()));
        }
        let lambda = self.lambda();
        if page_ids.is_empty() || selected_logical.is_empty() {
            return Ok(DualStepDecision {
                selected: Vec::new(),
                selected_votes: Vec::new(),
                cold_faults: Vec::new(),
                deferred_prefetch: Vec::new(),
                misses: 0,
                next_pi: self.pi,
                lambda_used: lambda,
            });
        }
        let sel_per_head = selected_logical.len() / hkv;
        let mut vote_map: HashMap<u32, u32> = HashMap::new();
        let mut head_seen: Vec<u32> = Vec::with_capacity(sel_per_head);
        for head_slice in selected_logical.chunks_exact(sel_per_head) {
            head_seen.clear();
            head_seen.extend(head_slice.iter().copied().filter(|&b| (b as usize) < page_ids.len()));
            head_seen.sort_unstable();
            head_seen.dedup();
            for &b in &head_seen {
                *vote_map.entry(b).or_insert(0) += 1;
            }
        }
        let SelectedCold { selected, selected_votes, cold_faults, misses, cold_map } =
            self.collect_selected_and_cold(page_ids, vote_map);
        let def_budget = self.deferred_budget(cold_faults.len());
        let mut deferred_prefetch = Vec::with_capacity(def_budget);
        if def_budget > 0 && !deferred_packed.is_empty() {
            let def_per_head = deferred_packed.len() / hkv;
            let mut def_agg: HashMap<u32, (u32, u32)> = HashMap::new();
            let mut head_def: HashMap<u32, u32> = HashMap::new();
            for head_slice in deferred_packed.chunks_exact(def_per_head) {
                head_def.clear();
                for &e in head_slice {
                    if e == u32::MAX || (e & 0x8000_0000) != 0 { continue; }
                    let logical = e & 0xffff;
                    let agree = e >> 16;
                    let Some(&pid) = page_ids.get(logical as usize) else { continue };
                    if self.is_resident(pid) || cold_map.contains_key(&pid) { continue; }
                    head_def.entry(logical).and_modify(|a| *a = (*a).max(agree)).or_insert(agree);
                }
                for (&logical, &agree) in &head_def {
                    def_agg.entry(logical)
                        .and_modify(|(max_agree, votes)| {
                            *max_agree = (*max_agree).max(agree);
                            *votes += 1;
                        })
                        .or_insert((agree, 1));
                }
            }
            let mut def_ranked: Vec<(u32, u32, u32)> = def_agg.into_iter()
                .map(|(logical, (max_agree, votes))| (max_agree, votes, logical))
                .collect();
            def_ranked.sort_unstable_by_key(|&(max_agree, votes, logical)| std::cmp::Reverse((max_agree, votes, logical)));
            for (_, _, logical) in def_ranked {
                let pid = page_ids[logical as usize];
                if !deferred_prefetch.contains(&pid) {
                    deferred_prefetch.push(pid);
                    if deferred_prefetch.len() == def_budget { break; }
                }
            }
        }
        let next_pi = self.next_pi(misses, cold_faults.len());
        Ok(DualStepDecision { selected, selected_votes, cold_faults, deferred_prefetch, misses, next_pi, lambda_used: lambda })
    }

    fn deferred_budget(&self, cold_faults: usize) -> usize {
        self.cfg.kappa.saturating_sub(cold_faults).min(self.cfg.gpu_pages.saturating_sub(cold_faults))
    }

    fn next_pi(&self, misses: u32, admitted_cold: usize) -> f32 {
        let surcharge = if (misses as usize) > admitted_cold { 0.25f32 } else { 0.0f32 };
        let modeled_cold = add(admitted_cold as f32, surcharge);
        let raw_delta = mul(self.cfg.eta, sub(modeled_cold, self.cfg.kappa as f32));
        let cap = mul(self.cfg.eta, self.cfg.kappa as f32).max(DELTA_PI_MAX);
        add(self.pi, raw_delta.clamp(-cap, cap)).clamp(0.0, self.cfg.pi_max)
    }

    fn collect_selected_and_cold(&self, page_ids: &[u32], vote_map: HashMap<u32, u32>) -> SelectedCold {
        let mut sel_pairs: Vec<(u32, u32)> = vote_map.into_iter().collect();
        sel_pairs.sort_unstable_by_key(|&(b, _)| b);
        let (mut selected, mut selected_votes) = (Vec::with_capacity(sel_pairs.len()), Vec::with_capacity(sel_pairs.len()));
        let mut cold_map: HashMap<u32, (u32, u32)> = HashMap::new();
        for (b, votes) in sel_pairs {
            selected.push(b);
            selected_votes.push(votes);
            let pid = page_ids[b as usize];
            if !self.is_resident(pid) {
                cold_map.entry(pid)
                    .and_modify(|(v, max_b)| {
                        *v = v.saturating_add(votes);
                        *max_b = (*max_b).max(b);
                    })
                    .or_insert((votes, b));
            }
        }
        let misses = cold_map.len() as u32;
        let mut cold_ranked: Vec<(u32, u32, u32)> = cold_map.iter()
            .map(|(&pid, &(votes, logical))| (votes, logical, pid))
            .collect();
        cold_ranked.sort_unstable_by_key(|&(votes, logical, _)| std::cmp::Reverse((votes, logical)));
        let admission_cap = self.cfg.gpu_pages.min(self.cfg.kappa.max(DEFAULT_COLD_ADMISSION_CAP));
        cold_ranked.truncate(admission_cap);
        let cold_faults = cold_ranked.into_iter().map(|(_, _, pid)| pid).collect();
        SelectedCold { selected, selected_votes, cold_faults, misses, cold_map }
    }

    /// Touch selected residents and successfully uploaded admissions before eviction, then update `pi`.
    pub fn commit_step_barrier(
        &mut self, page_ids: &[u32], decision: &DualStepDecision, committed_prefetch: &[u32],
    ) -> Vec<u32> {
        let mut res_map: HashMap<u32, (u32, usize)> = HashMap::new();
        let mut cold_map: HashMap<u32, (u32, u32)> = HashMap::new();
        for (idx, &b) in decision.selected.iter().enumerate() {
            let Some(&pid) = page_ids.get(b as usize) else { continue };
            let votes = decision.selected_votes.get(idx).copied().unwrap_or(1);
            if let Some(prior_pos) = self.resident.iter().position(|&p| p == pid) {
                res_map.entry(pid)
                    .and_modify(|(v, _)| *v = v.saturating_add(votes))
                    .or_insert((votes, prior_pos));
            } else if decision.cold_faults.contains(&pid) && committed_prefetch.contains(&pid) {
                cold_map.entry(pid)
                    .and_modify(|(v, max_b)| {
                        *v = v.saturating_add(votes);
                        *max_b = (*max_b).max(b);
                    })
                    .or_insert((votes, b));
            }
        }
        let mut res_selected: Vec<(u32, usize, u32)> = res_map.into_iter()
            .map(|(pid, (votes, pos))| (votes, pos, pid))
            .collect();
        res_selected.sort_unstable_by_key(|&(votes, pos, _)| (votes, pos));
        for (_, _, pid) in res_selected {
            self.touch(pid);
        }
        let mut cold_committed: Vec<(u32, u32, u32)> = cold_map.into_iter()
            .map(|(pid, (votes, logical))| (votes, logical, pid))
            .collect();
        cold_committed.sort_unstable_by_key(|&(votes, logical, _)| (votes, logical));
        for &(_, _, pid) in &cold_committed {
            self.touch(pid);
        }
        if self.cfg.deterministic {
            for &pid in decision.deferred_prefetch.iter().rev() {
                if committed_prefetch.contains(&pid) {
                    self.touch(pid);
                }
            }
        } else {
            for &pid in committed_prefetch {
                if !cold_committed.iter().any(|&(_, _, cpid)| cpid == pid) {
                    self.touch(pid);
                }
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
