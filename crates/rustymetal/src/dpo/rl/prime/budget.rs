//! Checked startup and live-memory bounds for detached PRIME scoring.

use super::PrimeError;
use crate::lora::{LOSS_CHUNK_ROWS, TrainingMemorySpec, VerifiedPeft};
use crate::{Device, Result};

pub struct PrmBudget {
    pub resident_bytes: u64,
    pub staging_bytes: u64,
    pub sequential_bytes: u64,
    pub batch_bytes: u64,
}

impl PrmBudget {
    pub(super) fn for_header(
        peft: &VerifiedPeft,
        memory: &TrainingMemorySpec,
        width: usize,
        targets: usize,
        device: Device,
    ) -> Result<Self> {
        let (elements, largest_factor, staging_bytes) = peft.memory().ok_or(PrimeError::Memory)?;
        // F32 owners and Exact negated-B storage, with room for source leaves at load.
        let resident_bytes = elements.checked_mul(8).ok_or(PrimeError::Memory)?;
        let max_buffer = max_buffer(device)?;
        if largest_factor > max_buffer as u64 {
            return Err(PrimeError::Memory.into());
        }
        let rank = peft.max_rank();
        Ok(Self {
            resident_bytes,
            staging_bytes,
            sequential_bytes: score_bytes(memory, width, targets, 1, rank, max_buffer)?,
            batch_bytes: score_bytes(memory, width, targets, 3, rank, max_buffer)
                .unwrap_or(u64::MAX),
        })
    }
}

fn max_buffer(device: Device) -> Result<usize> {
    if device == Device::Cpu {
        Ok(isize::MAX as usize)
    } else {
        Ok(crate::context()?.max_buffer_length)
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
    let need = score_bytes(
        &memory,
        width,
        targets,
        roles,
        rank,
        max_buffer(model.device)?,
    )?;
    if skip_memory {
        return Ok(());
    }
    let host_ok =
        kernels::metal::sys::vm_statistics().is_none_or(|vm| need <= vm.available_bytes());
    let gpu_ok = if model.device == Device::Cpu {
        true
    } else {
        let context = crate::context()?;
        let facts = crate::preflight::probe();
        let used = context
            .device
            .current_allocated_size()
            .max(crate::alloc::live_bytes().max(0) as u64);
        facts.effective_wired_limit().is_none_or(|limit| {
            let occupied = used.saturating_add(facts.gpu_rss_bytes());
            need <= limit.saturating_sub(occupied)
        })
    };
    if !host_ok || !gpu_ok {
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
        if n > u32::MAX as usize || raw > max_buffer {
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
        scratch = scratch.max(crate::eval::attention_scratch_bound(
            heads, width, keys, act, max_buffer,
        ));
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
    Ok(())
}
