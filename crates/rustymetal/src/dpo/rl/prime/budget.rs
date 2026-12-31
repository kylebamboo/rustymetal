//! Checked startup and live-memory bounds for detached PRIME scoring.

use super::PrimeError;
use crate::Result;
use crate::lora::{LOSS_CHUNK_ROWS, TrainingMemorySpec, VerifiedPeft};
use crate::preflight::{self, Facts, Level, Need};

pub struct PrmBudget {
    pub resident_bytes: u64,
    pub staging_bytes: u64,
    /// Scorer peak when the sequential shape fits all per-buffer bounds.
    pub sequential_bytes: Option<u64>,
    /// Scorer peak when the candidate batched shape fits all per-buffer bounds.
    pub batch_bytes: Option<u64>,
}

impl PrmBudget {
    pub(super) fn for_header(
        peft: &VerifiedPeft,
        memory: &TrainingMemorySpec,
        width: usize,
        targets: usize,
        policy_rank: usize,
    ) -> Result<Self> {
        let (elements, largest_factor, staging_bytes) = peft.memory().ok_or(PrimeError::Memory)?;
        // F32 owners and Exact negated-B storage, with room for source leaves at load.
        let resident_bytes = elements.checked_mul(8).ok_or(PrimeError::Memory)?;
        let max_buffer = crate::context()?.max_buffer_length;
        let factors_fit = usize::try_from(largest_factor)
            .ok()
            .is_some_and(|bytes| fits_buffer(bytes, max_buffer));
        let prm_rank = peft.max_rank();
        let estimate = |roles, rank| {
            factors_fit
                .then(|| score_bytes(memory, width, targets, roles, rank, max_buffer).ok())
                .flatten()
        };
        Ok(Self {
            resident_bytes,
            staging_bytes,
            sequential_bytes: estimate(1, score_rank(prm_rank, policy_rank, false)),
            batch_bytes: estimate(3, score_rank(prm_rank, policy_rank, true)),
        })
    }

    pub fn check_startup(&self, need: &Need, facts: &Facts, skip_memory: bool) -> Result<()> {
        if self.sequential_bytes.is_none()
            || (!skip_memory
                && preflight::assess_with_host_only(need, self.staging_bytes, facts).level
                    == Level::Refuse)
        {
            return Err(PrimeError::Memory.into());
        }
        Ok(())
    }
}

fn fits_buffer(bytes: usize, max_buffer: usize) -> bool {
    crate::alloc::bucket(bytes) <= max_buffer
}

fn score_rank(prm_rank: usize, policy_rank: usize, batch: bool) -> usize {
    if batch {
        prm_rank.max(policy_rank)
    } else {
        prm_rank
    }
}

pub(super) fn check_live(
    model: &crate::nn::LlamaModel,
    width: usize,
    targets: usize,
    roles: usize,
    rank: usize,
    skip_memory: bool,
) -> Result<()> {
    let memory = TrainingMemorySpec::from_model(model)?;
    let context = crate::context()?;
    let need = score_bytes(
        &memory,
        width,
        targets,
        roles,
        rank,
        context.max_buffer_length,
    )?;
    if skip_memory {
        return Ok(());
    }
    check_headroom(
        need,
        &preflight::probe(),
        context.device.current_allocated_size(),
        crate::alloc::cached_bytes() as u64,
        crate::alloc::live_bytes().max(0) as u64,
    )
}

fn check_headroom(need: u64, facts: &Facts, allocated: u64, cached: u64, live: u64) -> Result<()> {
    // Idle pool buffers can be reclaimed. Subtract them from the device counter while
    // retaining a floor for live allocations and mapped model weights.
    let used = allocated.saturating_sub(cached).max(live);
    let occupied = used.saturating_add(facts.gpu_rss_bytes());
    let wired_ok = facts
        .effective_wired_limit()
        .is_none_or(|limit| need <= limit.saturating_sub(occupied));
    let host_ok = facts
        .reclaimable_bytes
        .is_none_or(|available| need <= available);
    if !host_ok || !wired_ok {
        return Err(PrimeError::Memory.into());
    }
    Ok(())
}

fn score_bytes(
    memory: &TrainingMemorySpec,
    width: usize,
    targets: usize,
    roles: usize,
    rank: usize,
    max_buffer: usize,
) -> Result<u64> {
    let fail = PrimeError::Memory;
    let bytes = |dims: &[usize]| -> Result<usize> {
        dims.iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim))
            .ok_or_else(|| fail.into())
    };
    let shape = |dims: &[usize], element_size: usize| -> Result<usize> {
        let n = bytes(dims)?;
        let raw = bytes(&[n, element_size])?;
        if n > u32::MAX as usize || !fits_buffer(raw, max_buffer) {
            return Err(fail.into());
        }
        Ok(crate::alloc::bucket(raw))
    };
    let rows = bytes(&[roles, width])?;
    let act = memory.activation_dtype_bytes;
    let hidden = shape(&[rows, memory.hidden_size], act)?;
    let lora_rows = shape(&[rows, rank], 4)?;
    let mut activations = hidden;
    let mut scratch = 0;
    for layer in &memory.layers {
        let q = shape(&[rows, layer.num_heads, layer.head_dim], act)?;
        let kv = shape(&[rows, layer.num_kv_heads, layer.head_dim], act)?;
        let ffn = shape(&[rows, layer.dense_intermediate], act)?;
        let f32_work = shape(&[rows, memory.hidden_size.max(layer.dense_intermediate)], 4)?;
        let keys = if layer.is_swa {
            width.min(layer.sliding_window)
        } else {
            width
        };
        let heads = bytes(&[roles, layer.num_heads])?;
        bytes(&[heads, width, keys, act])?;
        // Concurrent residual, QKV packing, norm/attention/MLP intermediates and dtype conversions.
        let overlap = [
            bytes(&[hidden, 8])?,
            bytes(&[q, 6])?,
            bytes(&[kv, 8])?,
            bytes(&[ffn, 5])?,
            bytes(&[f32_work, 4])?,
            bytes(&[lora_rows, 7])?,
        ];
        activations = overlap
            .into_iter()
            .try_fold(activations, usize::checked_add)
            .ok_or(fail)?;
        let row = bytes(&[heads, keys, act])?;
        let layer_scratch =
            crate::eval::attention_scratch_bound(heads, width, keys, act, max_buffer);
        if !fits_buffer(row, max_buffer) || layer_scratch > max_buffer {
            return Err(fail.into());
        }
        scratch = scratch.max(layer_scratch);
    }
    let selected = bytes(&[targets, roles])?;
    let chunk = selected.min(LOSS_CHUNK_ROWS);
    let logits = shape(&[chunk, memory.vocab_size], 4)?;
    let selected_hidden = shape(&[chunk, memory.hidden_size], act)?;
    let head = bytes(&[logits, 7])?;
    let indices_and_scores = bytes(&[selected, 16])?;
    let total = [scratch, head, selected_hidden, indices_and_scores]
        .into_iter()
        .try_fold(activations, usize::checked_add)
        .ok_or(fail)?;
    Ok(total as u64)
}

#[test]
fn prime_budget_accounts_for_batch_and_checks_shape_limits() -> Result<()> {
    let memory = TrainingMemorySpec {
        hidden_size: 32,
        vocab_size: 256,
        activation_dtype_bytes: 2,
        layers: vec![crate::nn::SelectiveLayerGeometry {
            physical_idx: 0,
            is_swa: false,
            head_dim: 16,
            num_heads: 2,
            num_kv_heads: 1,
            sliding_window: 0,
            dense_intermediate: 64,
            moe_intermediate: 0,
            moe_top_k: 0,
        }],
        sac_root_widths: Vec::new(),
    };
    let max = 64 << 20;
    let sequential = score_bytes(&memory, 65, 65, 1, 2, max)?;
    assert!(score_bytes(&memory, 65, 65, 3, 2, max)? > sequential);
    assert!(score_bytes(&memory, 65, 65, 1, 2, 4096).is_err());
    assert!(score_bytes(&memory, usize::MAX, 65, 3, 2, max).is_err());
    let at_cap = score_bytes(&memory, 160, 128, 1, 2, max)?;
    let beyond_cap = score_bytes(&memory, 160, 129, 1, 2, max)?;
    assert_eq!(beyond_cap - at_cap, 16);
    let page = kernels::metal::PAGE_SIZE;
    assert!(!fits_buffer(page + 1, page + 1));
    assert!(fits_buffer(page + 1, 2 * page));
    // A one-row scratch or its flags can push the bound above the allocator cap.
    let mut attention = memory.clone();
    attention.hidden_size = 1;
    attention.layers[0].dense_intermediate = 1;
    attention.layers[0].num_heads = 8;
    attention.layers[0].head_dim = 1;
    let width = page / 128;
    assert!(fits_buffer(8 * width * 2, page));
    assert!(crate::eval::attention_scratch_bound(8, width, width, 2, page) > page);
    assert!(score_bytes(&attention, width, 1, 1, 2, page).is_err());
    attention.layers[0].num_heads = page;
    assert!(score_bytes(&attention, 1, 1, 1, 2, page).is_err());

    let policy_rank = page;
    let prm_rank = 2;
    assert!(
        score_bytes(
            &memory,
            1,
            1,
            1,
            score_rank(prm_rank, policy_rank, false),
            page
        )
        .is_ok()
    );
    assert!(
        score_bytes(
            &memory,
            1,
            1,
            3,
            score_rank(prm_rank, policy_rank, true),
            page
        )
        .is_err()
    );

    // CPU compute shares this allocator. Its storage facts still include a Metal wired cap.
    let mut facts = Facts {
        gpu: "Metal-backed CPU model".into(),
        physical_memory: Some(90),
        reclaimable_bytes: Some(40),
        wired_limit_bytes: Some(100),
        ..Facts::default()
    };
    let mut footprint = PrmBudget {
        resident_bytes: 0,
        staging_bytes: 15,
        sequential_bytes: Some(80),
        batch_bytes: Some(85),
    };
    let need = Need {
        activation_bytes: 80,
        ..Need::default()
    };
    assert!(footprint.check_startup(&need, &facts, false).is_err()); // 80 + 15 on host
    assert!(footprint.check_startup(&need, &facts, true).is_ok()); // --skip-preflight
    facts.physical_memory = Some(100);
    facts.wired_limit_bytes = Some(79);
    assert!(footprint.check_startup(&need, &facts, false).is_err());
    facts.wired_limit_bytes = Some(100);
    assert!(footprint.check_startup(&need, &facts, false).is_ok());
    footprint.sequential_bytes = None;
    assert!(footprint.check_startup(&need, &facts, true).is_err()); // hard buffer cap
    check_headroom(40, &facts, 85, 25, 50)?;
    assert!(check_headroom(40, &facts, 85, 25, 61).is_err()); // live bytes floor
    assert!(check_headroom(41, &facts, 50, 0, 50).is_err()); // current host headroom
    Ok(())
}
