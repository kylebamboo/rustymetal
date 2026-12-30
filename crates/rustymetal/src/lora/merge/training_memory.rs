//! Mask-aware Phase B training memory accounting and 256-row attention VJP tile scratch
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.5).
//!
//! Pure saturating byte calculations shared by loaded-model preflight (`estimate_memory_for*`),
//! metadata-only `--preflight-only --resume`, Mode-A probe projection, and profile-cache
//! revalidation. Zero M6 (`dpo`) imports: callers pass DPO joint-vs-sequential facts via
//! [`DpoMemoryMode`].

use crate::grad::{ATTN_BWD_CHUNK_ROWS, key_range};
use crate::lora::train::LOSS_CHUNK_ROWS;
use crate::nn::{LlamaModel, SelectiveLayerGeometry, TrainingCheckpointSchedule};
use crate::{AttnMask, Result};

/// Pure model geometry required for proven-Exact Phase B activation and logit memory accounting
/// (constructible from either a loaded [`LlamaModel`] or bounded header-only metadata).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingMemorySpec {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub activation_dtype_bytes: usize,
    pub layers: Vec<SelectiveLayerGeometry>,
}

impl TrainingMemorySpec {
    /// Extract [`TrainingMemorySpec`] from a loaded proven-Exact [`LlamaModel`].
    pub fn from_model(model: &LlamaModel) -> Result<Self> {
        let layers = model.selective_layer_geometries()?;
        Ok(Self {
            hidden_size: model.config.hidden_size,
            vocab_size: model.config.vocab_size,
            activation_dtype_bytes: model.activation_dtype().size().max(1),
            layers,
        })
    }
}

/// DPO backward execution mode passed into [`ScheduleTrainShape`] by callers (computed in M6
/// `dpo::requires_sequential_backward_for_active` so M5 `lora` never imports M6 `dpo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpoMemoryMode {
    /// Standard SFT / LoRA training (single forward/backward graph).
    None,
    /// Joint DPO/SimPO/ORPO backward: chosen and rejected graphs are live simultaneously.
    Joint {
        chosen_seq_len: usize,
        rejected_seq_len: usize,
    },
    /// Sequential chosen-then-rejected DPO backward: peak is the maximum of one side's
    /// tape/replay (plus retained first-side F32 gradients on the second side) and the untraced
    /// pair/ref/objective peak.
    Sequential {
        chosen_seq_len: usize,
        rejected_seq_len: usize,
        retained_grad_bytes: u64,
        needs_online_ref: bool,
    },
}

/// Schedule-aware training shape for [`crate::lora::estimate_memory_for_schedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduleTrainShape {
    /// Padded forward input sequence length (`T = tokens - 1` or explicit seq width).
    pub seq_len: usize,
    /// Micro-batch size (`B`).
    pub batch: usize,
    /// SFT (`None`) vs DPO (`Joint` / `Sequential`) graph accounting mode.
    pub dpo: DpoMemoryMode,
}

fn sat_u64(x: usize) -> u64 {
    u64::try_from(x).unwrap_or(u64::MAX)
}

/// Chunked cross-entropy logit scratch: `5 * LOSS_CHUNK_ROWS * vocab_size * 4` bytes.
pub fn chunked_logit_bytes(vocab_size: usize) -> u64 {
    sat_u64(LOSS_CHUNK_ROWS)
        .saturating_mul(sat_u64(vocab_size))
        .saturating_mul(20)
}

/// Maximum `ATTN_BWD_CHUNK_ROWS = 256` attention VJP tile scratch bytes for one physical layer
/// using [`crate::grad_attention::key_range`] (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.5).
pub fn attn_vjp_scratch_bytes(
    layer: &SelectiveLayerGeometry,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let mask = AttnMask::Causal {
        offset: 0,
        window: u32::try_from(layer.sliding_window).unwrap_or(u32::MAX),
    };
    // `key_range(Causal { offset: 0, window }, lo, hi, seq_len)` has monotonically non-decreasing
    // `kc = khi - klo` across all full 256-row chunks `lo = k * C`, so the global max of both
    // `tc * kc` and `kc` is always attained at the last full chunk and/or the final partial tail.
    // Evaluating only those <=2 candidate chunks is exact and O(1) even at `seq_len = usize::MAX`.
    let full_end = (seq_len / ATTN_BWD_CHUNK_ROWS) * ATTN_BWD_CHUNK_ROWS;
    let mut max_tile_elems = 0usize;
    let mut max_kc = 0usize;
    let mut observe = |lo: usize, hi: usize| {
        let tc = hi.saturating_sub(lo);
        let (klo, khi) = key_range(mask, lo, hi, seq_len);
        let kc = khi.saturating_sub(klo);
        max_tile_elems = max_tile_elems.max(tc.saturating_mul(kc));
        max_kc = max_kc.max(kc);
    };
    if full_end >= ATTN_BWD_CHUNK_ROWS {
        observe(full_end - ATTN_BWD_CHUNK_ROWS, full_end);
    }
    if full_end < seq_len {
        observe(full_end, seq_len);
    }
    let b = sat_u64(batch);
    let hq = sat_u64(layer.num_heads);
    let hkv = sat_u64(layer.num_kv_heads);
    let dh = sat_u64(layer.head_dim);
    let dt = sat_u64(act_dt.max(1));
    let tc_max = sat_u64(seq_len.min(ATTN_BWD_CHUNK_ROWS));
    let kc_max = sat_u64(max_kc);
    let t = sat_u64(seq_len);

    // One F32 score plane: `4 * B * H_q * (hi - lo) * (khi - klo)`.
    // Concurrently live planes during tile VJP: scaled scores S, softmax P, and upstream dS (3x).
    let score_plane = 4u64
        .saturating_mul(b)
        .saturating_mul(hq)
        .saturating_mul(sat_u64(max_tile_elems));
    let live_score_planes = score_plane.saturating_mul(3);

    // Single-tile [tc, kc] mask bias (broadcast across B * H_q; zero [B, H, T, T] allocation).
    let tile_bias = sat_u64(max_tile_elems).saturating_mul(dt);

    // Sliced chunk Q/dQ and K/V/dK/dV buffers.
    let q_chunk = 2u64
        .saturating_mul(b)
        .saturating_mul(hq)
        .saturating_mul(tc_max)
        .saturating_mul(dh)
        .saturating_mul(dt);
    let kv_chunk = 4u64
        .saturating_mul(b)
        .saturating_mul(hkv)
        .saturating_mul(kc_max)
        .saturating_mul(dh)
        .saturating_mul(dt);

    // Sliding FP32 KeyFold accumulators for dK and dV over the active key window.
    let key_folds = 2u64
        .saturating_mul(b)
        .saturating_mul(hkv)
        .saturating_mul(kc_max)
        .saturating_mul(dh)
        .saturating_mul(4);

    // Full-length assembled dQ, dK, dV outputs for this layer.
    let full_dqkv = b
        .saturating_mul(t)
        .saturating_mul(dh)
        .saturating_mul(hq.saturating_add(hkv.saturating_mul(2)))
        .saturating_mul(dt);

    live_score_planes
        .saturating_add(tile_bias)
        .saturating_add(q_chunk)
        .saturating_add(kv_chunk)
        .saturating_add(key_folds)
        .saturating_add(full_dqkv)
}

/// Live autograd activation tape bytes for one physical decoder layer (`batch * seq_len` tokens).
pub fn layer_live_tape_bytes(
    layer: &SelectiveLayerGeometry,
    hidden_size: usize,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let tokens = sat_u64(batch).saturating_mul(sat_u64(seq_len));
    let dt = sat_u64(act_dt.max(1));
    let h = sat_u64(hidden_size);
    let q_dim = sat_u64(layer.num_heads).saturating_mul(sat_u64(layer.head_dim));
    let kv_dim = sat_u64(layer.num_kv_heads).saturating_mul(sat_u64(layer.head_dim));

    // Attention block live tape (pre-norm, normed input, Q/K/V, RoPE/QK-norm, attn out, O proj, residual).
    let attn_live = tokens
        .saturating_mul(dt)
        .saturating_mul(h.saturating_mul(8).saturating_add(q_dim.saturating_mul(4)).saturating_add(kv_dim.saturating_mul(4)));

    // Dense FFN live tape (gate, up, act, mul, down, residual).
    let dense_ffn = tokens
        .saturating_mul(dt)
        .saturating_mul(sat_u64(layer.dense_intermediate).saturating_mul(6).saturating_add(h.saturating_mul(4)));

    // Resident routed MoE FFN live tape (Gemma 4 parallel MoE; 0 for dense layers).
    let moe_ffn = if layer.moe_intermediate > 0 && layer.moe_top_k > 0 {
        tokens.saturating_mul(dt).saturating_mul(
            sat_u64(layer.moe_intermediate)
                .saturating_mul(sat_u64(layer.moe_top_k))
                .saturating_mul(6)
                .saturating_add(h.saturating_mul(4)),
        )
    } else {
        0
    };

    attn_live.saturating_add(dense_ffn).saturating_add(moe_ffn)
}

/// Residual boundary bytes saved for one checkpointed layer or chunk (in + out, covering F32 carry).
pub fn checkpoint_boundary_bytes(hidden_size: usize, batch: usize, seq_len: usize, act_dt: usize) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let carry_dt = sat_u64(act_dt.max(4));
    2u64.saturating_mul(sat_u64(batch))
        .saturating_mul(sat_u64(seq_len))
        .saturating_mul(sat_u64(hidden_size))
        .saturating_mul(carry_dt)
}

/// Single-side activation bytes (excluding chunked logits) for a proven-Exact model under
/// `schedule` at `(batch, seq_len)`.
pub fn single_side_exact_activation_bytes(
    spec: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    seq_len: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 || spec.layers.is_empty() {
        return 0;
    }
    let n = spec.layers.len();
    let act_dt = spec.activation_dtype_bytes.max(1);
    let bnd = checkpoint_boundary_bytes(spec.hidden_size, batch, seq_len, act_dt);
    let max_vjp = spec
        .layers
        .iter()
        .map(|l| attn_vjp_scratch_bytes(l, batch, seq_len, act_dt))
        .max()
        .unwrap_or(0);

    let tape_and_replay = match schedule {
        TrainingCheckpointSchedule::Interval(0) => spec.layers.iter().fold(0u64, |acc, l| {
            acc.saturating_add(layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt))
        }),
        TrainingCheckpointSchedule::Interval(every) => {
            let step = (*every).max(1);
            let mut n_chunks = 0u64;
            let mut max_chunk_tape = 0u64;
            let mut lo = 0usize;
            while lo < n {
                let hi = lo.saturating_add(step).min(n);
                n_chunks = n_chunks.saturating_add(1);
                let chunk_tape = spec.layers[lo..hi].iter().fold(0u64, |acc, l| {
                    acc.saturating_add(layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt))
                });
                max_chunk_tape = max_chunk_tape.max(chunk_tape);
                lo = hi;
            }
            n_chunks.saturating_mul(bnd).saturating_add(max_chunk_tape)
        }
        TrainingCheckpointSchedule::Mask(mask) => {
            let mut unselected_tape = 0u64;
            let mut selected_count = 0u64;
            let mut max_selected_replay = 0u64;
            for (i, l) in spec.layers.iter().enumerate() {
                let selected = mask.get(i).copied().unwrap_or(false);
                let lt = layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt);
                if selected {
                    selected_count = selected_count.saturating_add(1);
                    max_selected_replay = max_selected_replay.max(lt);
                } else {
                    unselected_tape = unselected_tape.saturating_add(lt);
                }
            }
            unselected_tape
                .saturating_add(selected_count.saturating_mul(bnd))
                .saturating_add(max_selected_replay)
        }
    };

    tape_and_replay.saturating_add(max_vjp)
}

/// Untraced forward peak for DPO sequential pair NLL + optional online ref pass + objective.
fn untraced_pair_ref_peak(
    spec: &TrainingMemorySpec,
    batch: usize,
    chosen_seq_len: usize,
    rejected_seq_len: usize,
    needs_online_ref: bool,
) -> u64 {
    let max_seq = chosen_seq_len.max(rejected_seq_len);
    if batch == 0 || max_seq == 0 || spec.layers.is_empty() {
        return 0;
    }
    let act_dt = spec.activation_dtype_bytes.max(1);
    let max_layer_fwd = spec
        .layers
        .iter()
        .map(|l| layer_live_tape_bytes(l, spec.hidden_size, batch, max_seq, act_dt))
        .max()
        .unwrap_or(0);
    // Untraced forward executes one layer at a time (no tape), plus residual + NLL/objective scalars.
    let res = checkpoint_boundary_bytes(spec.hidden_size, batch, max_seq, act_dt);
    let ref_overhead = if needs_online_ref { res } else { 0 };
    max_layer_fwd.saturating_add(res).saturating_add(ref_overhead)
}

/// Compute `(activation_bytes, logit_bytes)` for a proven-Exact model under `schedule` and `shape`.
pub fn estimate_exact_activations_and_logits(
    spec: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    shape: ScheduleTrainShape,
) -> (u64, u64) {
    let logit_bytes = chunked_logit_bytes(spec.vocab_size);
    let activation_bytes = match shape.dpo {
        DpoMemoryMode::None => {
            single_side_exact_activation_bytes(spec, schedule, shape.batch, shape.seq_len)
        }
        DpoMemoryMode::Joint { chosen_seq_len, rejected_seq_len } => {
            let w = single_side_exact_activation_bytes(spec, schedule, shape.batch, chosen_seq_len);
            let l = single_side_exact_activation_bytes(spec, schedule, shape.batch, rejected_seq_len);
            w.saturating_add(l)
        }
        DpoMemoryMode::Sequential {
            chosen_seq_len,
            rejected_seq_len,
            retained_grad_bytes,
            needs_online_ref,
        } => {
            let w_peak = single_side_exact_activation_bytes(spec, schedule, shape.batch, chosen_seq_len);
            let l_peak = single_side_exact_activation_bytes(spec, schedule, shape.batch, rejected_seq_len)
                .saturating_add(retained_grad_bytes);
            let untraced = untraced_pair_ref_peak(
                spec,
                shape.batch,
                chosen_seq_len,
                rejected_seq_len,
                needs_online_ref,
            );
            w_peak.max(l_peak).max(untraced)
        }
    };
    (activation_bytes, logit_bytes)
}
