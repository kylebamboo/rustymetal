//! Conservative live-buffer projection for the streaming tune loop.

use super::edit_bundle::EditBundle;
use super::prelude::PreludeMetadata;
use super::prelude_glm5::GlmLoopPreludeCfg;
use super::tune_loop::TuneLoopCandidate;
use super::stream_ring::{LayerLoadPlan, ShardCatalog};

fn bytes(dims: &[usize]) -> u64 {
    dims.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64))
}

fn total(items: &[u64]) -> u64 {
    items.iter().fold(0u64, |n, &d| n.saturating_add(d))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn estimate(
    prelude: &PreludeMetadata,
    cfg: &GlmLoopPreludeCfg,
    catalog: &ShardCatalog,
    plans: &[LayerLoadPlan],
    vocab: usize,
    prelude_file_bytes: u64,
    edit: &EditBundle,
    mtp: bool,
    grid_len: usize,
    retained_names: [&String; 3],
) -> (u64, u64) {
    let (b, s, d) = (prelude.batch_size, prelude.seq_len, prelude.hidden_size);
    let m = b.saturating_mul(s);
    let core = cfg.loop_end - cfg.loop_start;
    let mla = &cfg.mla;
    let heads = mla.num_heads;
    let dk = mla.kv_lora_rank.saturating_add(mla.qk_rope_head_dim);
    let max_slot = plans
        .iter()
        .map(|p| p.total_bytes as u64)
        .max()
        .unwrap_or(0);
    let max_tensor = plans
        .iter()
        .flat_map(|p| &p.tensors)
        .map(|t| t.byte_len as u64)
        .max()
        .unwrap_or(0);
    let retained: Vec<_> = retained_names
        .iter()
        .filter_map(|n| catalog.get(n))
        .map(|t| t.byte_len as u64)
        .collect();
    let factor_count = edit.entries.iter().fold(0u64, |sum, e| {
        sum.saturating_add(e.p_f64.len() as u64)
            .saturating_add(e.q_f64.len() as u64)
    });
    let shared_groups = cfg
        .share_groups
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |n| n + 1);
    // Charge the retained record, the JSON object and its owned keys/numbers, and the
    // serialized String including capacity growth (six finite f64 strings can each
    // reach 327 bytes in fixed decimal). Allow one additional object for the winner.
    let report_bytes = bytes(&[grid_len.saturating_add(1), 12 * 1024])
        .saturating_add(bytes(&[grid_len, size_of::<TuneLoopCandidate>()]));
    let resident = total(&[
        report_bytes,
        total(&retained),
        prelude_file_bytes.saturating_mul(4),
        bytes(&[core + 1, m, dk, 4]),
        bytes(&[core.saturating_add(shared_groups), m, s, 4]),
        bytes(&[cfg.loop_cycles, d.saturating_add(1), 4]),
        factor_count.saturating_mul(24),
        bytes(&[2, if mtp { 2 } else { 1 }, m, vocab, 4]),
        bytes(&[2, plans.len(), m, cfg.top_k, 32]),
    ]);
    let inner = plans
        .iter()
        .flat_map(|p| &p.tensors)
        .filter(|t| t.name.ends_with(".gate_proj.weight"))
        .filter_map(|t| t.info.shape.iter().rev().nth(1).copied())
        .max()
        .unwrap_or(d);
    let activation = total(&[
        max_slot.saturating_mul(5), // Expert stacks, FP8 expansion/copies, and per-layer projections.
        max_tensor.saturating_mul(4), // Private quant weight/scale + decomposed scale scratch.
        bytes(&[24, m, d, 4]),
        bytes(&[8, m, heads, dk, 4]),
        bytes(&[4, m, s, heads.max(cfg.idx_heads), 4]),
        bytes(&[8, m.min(8192), cfg.top_k.max(1), inner, 4]),
        bytes(&[4, 32, vocab, 4]),
    ]);
    (resident, activation)
}
