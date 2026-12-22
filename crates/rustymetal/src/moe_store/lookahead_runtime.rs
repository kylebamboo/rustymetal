//! Runtime lookahead coordinator (`LookaheadRuntime`) owned inside `MoeOffloadStore`
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §7).

#![deny(unsafe_code)]

use super::decode_exec::{PoolEntry, virt_layer_id};
use super::layout::{ComponentPoolKey, PhysicalMoeLayerDesc};
use super::lookahead::{
    LookaheadConfig, LookaheadRouterWeights, LookaheadScheduleStep, LookaheadStagingPool,
    LookaheadStats, StagedExpertPlanes, StepAccuracyTracker, resolve_lookahead_target,
};
use crate::{Array, Result};
use std::collections::{BTreeMap, BTreeSet};

struct PendingPrediction {
    target_logical_step: usize,
    target_phys_layer: u16,
    predicted: Vec<u16>,
}

pub(super) struct LookaheadRuntime {
    schedule: Vec<LookaheadScheduleStep>,
    resident_layers: BTreeSet<u16>,
    routers: BTreeMap<u16, LookaheadRouterWeights>,
    tracker: StepAccuracyTracker,
    pool: LookaheadStagingPool,
    max_hop_distance: usize,
    base_prefetch_k: usize,
    boost_prefetch_k: usize,
    cursor_pos: usize,
    pending_pred: Option<PendingPrediction>,
    stats: LookaheadStats,
}

impl LookaheadRuntime {
    pub(super) fn new(cfg: LookaheadConfig, resident_layers: BTreeSet<u16>) -> Result<Self> {
        for router in cfg.routers.values() {
            router.validate()?;
        }
        Ok(Self {
            schedule: cfg.schedule,
            resident_layers,
            routers: cfg.routers,
            tracker: StepAccuracyTracker::new(cfg.probe_interval),
            pool: LookaheadStagingPool::new(cfg.staging_budget_bytes),
            max_hop_distance: cfg.max_hop_distance,
            base_prefetch_k: cfg.base_prefetch_k,
            boost_prefetch_k: cfg.boost_prefetch_k,
            cursor_pos: 0,
            pending_pred: None,
            stats: LookaheadStats::default(),
        })
    }

    pub(super) fn on_layer_arrive(&mut self, phys_layer: u16, actual_idx_u32: &[u32], num_experts: usize) -> Option<usize> {
        let found = self.schedule[self.cursor_pos..].iter().position(|s| s.phys_layer == phys_layer)
            .map(|rel| self.cursor_pos + rel)
            .or_else(|| self.schedule[..self.cursor_pos].iter().position(|s| s.phys_layer == phys_layer))?;
        self.cursor_pos = found + 1;
        let cur_logical_step = self.schedule[found].logical_step_idx;
        if let Some(pred) = self.pending_pred.take() {
            if pred.target_logical_step == cur_logical_step && pred.target_phys_layer == phys_layer {
                let mut actual_set = BTreeSet::new();
                for &e in actual_idx_u32 {
                    if (e as usize) < num_experts { actual_set.insert(e as u16); }
                }
                let meter = self.tracker.meter_mut(cur_logical_step);
                for p in pred.predicted {
                    let hit = actual_set.contains(&p);
                    meter.record(hit);
                    if hit { self.stats.staged_hits += 1; } else { self.stats.staged_misses += 1; }
                }
            } else {
                self.pool.abandon_pending();
            }
        }
        Some(cur_logical_step)
    }

    pub(super) fn fulfill_for_layer(&mut self, phys_layer: u16, true_miss_experts: &[u16]) -> BTreeMap<u16, StagedExpertPlanes> {
        let (fulfilled, abandoned) = self.pool.fulfill_true_misses(phys_layer, true_miss_experts);
        self.stats.cold_misses_hidden += fulfilled.len() as u64;
        self.stats.false_positives_abandoned += abandoned as u64;
        self.stats.worker_panicked = self.pool.worker_panicked();
        fulfilled
    }

    pub(super) fn dispatch_next_for_decode(
        &mut self, cur_logical_step: usize, eval_dep: Option<&Array>, t: usize,
        layers: &BTreeMap<u16, PhysicalMoeLayerDesc>, pools: &BTreeMap<ComponentPoolKey, PoolEntry>,
    ) {
        if !(1..=4).contains(&t) || self.pool.worker_panicked() {
            self.stats.worker_panicked = self.pool.worker_panicked();
            return;
        }
        let Some(target) = resolve_lookahead_target(&self.schedule, cur_logical_step, &self.resident_layers, self.max_hop_distance) else {
            return;
        };
        let (Some(target_desc), Some(router)) = (layers.get(&target.target_phys_layer), self.routers.get(&target.target_phys_layer)) else {
            return;
        };
        let budget = self.tracker.next_budget(target.target_logical_step, self.base_prefetch_k, self.boost_prefetch_k);
        if budget == 0 {
            self.pool.abandon_pending();
            return;
        }
        let Some(dep) = eval_dep else { return };
        let Some(tok_hiddens) = read_decode_hidden_rows(dep, t, router.hidden_dim) else { return };
        let mut all_preds = Vec::with_capacity(budget * t);
        let mut seen = BTreeSet::new();
        for row in &tok_hiddens {
            if let Ok(cands) = router.predict_candidates_t0(row, budget) {
                for e in cands {
                    if seen.insert(e) { all_preds.push(e); }
                }
            }
        }
        if all_preds.is_empty() { return; }
        let cold: Vec<u16> = all_preds.iter().copied()
            .filter(|&e| !is_expert_warm_read_only(target_desc, e, pools)).collect();
        if !cold.is_empty() {
            self.pool.stage_predictions(target_desc, &cold);
        }
        self.stats.predictions_dispatched += all_preds.len() as u64;
        self.pending_pred = Some(PendingPrediction {
            target_logical_step: target.target_logical_step,
            target_phys_layer: target.target_phys_layer,
            predicted: all_preds,
        });
    }

    pub(super) fn abandon(&mut self) {
        self.cursor_pos = 0;
        self.pending_pred = None;
        self.pool.abandon_pending();
    }

    pub(super) fn stats(&self) -> LookaheadStats {
        LookaheadStats { worker_panicked: self.pool.worker_panicked(), ..self.stats }
    }
}

impl Drop for LookaheadRuntime {
    fn drop(&mut self) {
        if self.stats.predictions_dispatched > 0 && std::env::var("RX_STATS").is_ok() {
            eprintln!(
                "offload: lookahead dispatched {} hits {} misses {} hidden_cold_misses {} abandoned {}",
                self.stats.predictions_dispatched, self.stats.staged_hits, self.stats.staged_misses,
                self.stats.cold_misses_hidden, self.stats.false_positives_abandoned,
            );
        }
    }
}

fn is_expert_warm_read_only(desc: &PhysicalMoeLayerDesc, exp: u16, pools: &BTreeMap<ComponentPoolKey, PoolEntry>) -> bool {
    desc.components.iter().enumerate().all(|(c_idx, c)| {
        let Some(vl) = virt_layer_id(desc.phys_layer, c_idx) else { return false };
        pools.get(&c.spec.pool_key()).is_some_and(|p| p.dir.slot_of(crate::offload::ExpertKey { layer: vl, expert: exp }).is_some())
    })
}

fn read_decode_hidden_rows(dep: &Array, t: usize, hidden_dim: usize) -> Option<Vec<Vec<f32>>> {
    let sh = dep.shape();
    if sh.last().copied() != Some(hidden_dim) || sh.first().copied() != Some(t) { return None; }
    let storage = dep.storage()?;
    let dt = dep.dtype();
    if !dt.is_float() { return None; }
    let strides = dep.strides();
    let off0 = dep.offset();
    let s_tok = strides[0];
    let s_col = *strides.last()?;
    if s_tok < 0 || s_col != 1 {
        let flat = dep.to_vec().ok()?;
        let stride_tok = flat.len() / t;
        return Some((0..t).map(|i| flat[i * stride_tok..i * stride_tok + hidden_dim].to_vec()).collect());
    }
    let s_tok_u = s_tok as usize;
    let mut rows = Vec::with_capacity(t);
    for tok in 0..t {
        let base = off0 + tok * s_tok_u;
        let bits = storage.read_bits_range(dt, base, base + hidden_dim).ok()?;
        rows.push(bits.into_iter().map(|b| dt.load(b)).collect());
    }
    Some(rows)
}
