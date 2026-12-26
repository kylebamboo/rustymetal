//! Typed NVFP4 scale classification, exact dense-float cast via `reference::dtype::Dtype`,
//! resident dense dtype resolution per architecture, and coalesced split-`gate_up` detection.

#![deny(unsafe_code)]

use super::layout::ComponentSource;
use super::MoeStoreError;
use crate::gguf::{Arch, GgmlType};
use crate::offload::OffloadWeightFormat;
use crate::Dtype;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeArchKind {
    Gemma4, DeepSeek2, Qwen4, Llama4, Inkling2, Lfm2, NemotronH, NemoChonk, GptOss, Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MoeTopologyKind { FusedGateUpDown, SplitGateUpDown, UpDownOnly }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComponentRole { GateUp, Gate, Up, Down }

/// True when a fused `ffn_gate_up_exps` `[E, 2*I, D]` tensor stays in a single 2-arena
/// `FusedGateUpDown` slot pool instead of splitting into 3-arena `(gate, up, down)`.
pub fn use_fused_gate_up_arena(
    arch: MoeArchKind, format: OffloadWeightFormat, half_rows: usize, cols: usize,
) -> bool {
    match arch {
        MoeArchKind::Inkling2 => true,
        MoeArchKind::Gemma4 | MoeArchKind::DeepSeek2 => match format {
            OffloadWeightFormat::Dense(Dtype::F32 | Dtype::F16 | Dtype::BF16) => true,
            OffloadWeightFormat::Gguf(fmt) if fmt.interleaved() => half_rows
                .checked_mul(fmt.qs_per_row(cols))
                .and_then(|e| e.checked_mul(fmt.qs_dtype().size()))
                .is_some_and(|b| b.is_multiple_of(4)),
            _ => false,
        },
        _ => false,
    }
}

/// Typed NVFP4 second-level weight scale eliminating `E % rows == 0` ambiguity between
/// per-expert (`len == E`) and per-row (`len == E * expert_row_stride`) scale tensors.
#[derive(Debug, Clone, PartialEq)]
pub enum Nvfp4Scales {
    Scalar(f32),
    PerExpert(Arc<[f32]>),
    PerRow {
        scales: Arc<[f32]>,
        expert_row_stride: usize,
        inner_row_offset: usize,
    },
}

/// Classify raw F32 NVFP4 scale values against exact tensor geometry (`num_experts`, `rows`,
/// `stride_mul`, `inner_mul`).
pub fn classify_nvfp4_scales(
    raw: Vec<f32>,
    num_experts: usize,
    rows: usize,
    stride_mul: usize,
    inner_mul: usize,
) -> Result<Nvfp4Scales, MoeStoreError> {
    let expert_row_stride = rows.checked_mul(stride_mul).ok_or(MoeStoreError::ArithmeticOverflow)?;
    let inner_row_offset = rows.checked_mul(inner_mul).ok_or(MoeStoreError::ArithmeticOverflow)?;
    let total_rows = num_experts.checked_mul(expert_row_stride).ok_or(MoeStoreError::ArithmeticOverflow)?;
    if raw.len() == 1 {
        Ok(Nvfp4Scales::Scalar(raw[0]))
    } else if raw.len() == num_experts {
        Ok(Nvfp4Scales::PerExpert(Arc::from(raw)))
    } else if raw.len() == total_rows {
        Ok(Nvfp4Scales::PerRow { scales: Arc::from(raw), expert_row_stride, inner_row_offset })
    } else {
        Err(MoeStoreError::InvalidComponentBytes)
    }
}

/// Slice the exact NVFP4 scale values for `expert_idx` (`rows` rows).
pub fn select_expert_nvfp4_scales(
    scales: &Nvfp4Scales,
    expert_idx: usize,
    rows: usize,
) -> Result<&[f32], String> {
    match scales {
        Nvfp4Scales::Scalar(s) => Ok(core::slice::from_ref(s)),
        Nvfp4Scales::PerExpert(v) => v.get(expert_idx..expert_idx + 1).ok_or_else(|| {
            format!("NVFP4 per-expert scale length {} out of bounds for expert {expert_idx}", v.len())
        }),
        Nvfp4Scales::PerRow { scales, expert_row_stride, inner_row_offset } => {
            let start = expert_idx
                .checked_mul(*expert_row_stride)
                .and_then(|v| v.checked_add(*inner_row_offset))
                .ok_or_else(|| "NVFP4 per-row scale index overflow".to_owned())?;
            let end = start.checked_add(rows).ok_or_else(|| "NVFP4 per-row scale range overflow".to_owned())?;
            scales.get(start..end).ok_or_else(|| {
                format!("NVFP4 per-row scale range {start}..{end} out of bounds ({})", scales.len())
            })
        }
    }
}

/// Match each architecture's resident GGUF loader dtype rule for dense float 3-D expert tensors.
pub fn expected_dense_expert_dtype(arch: Arch, embd_ty: GgmlType, file_dt: Dtype, f32_residual: bool) -> Dtype {
    match arch {
        // Nemotron-H, LFM2, and NemoChonk keep dense expert weights in their native file dtype (`TensorReader::native`).
        Arch::NemotronH | Arch::NemotronHMoe | Arch::Lfm2 | Arch::Lfm2Moe | Arch::NemoChonk => file_dt,
        // DeepSeek2, GLM-5, Kimi-Linear, and gpt-oss always cast dense experts to `act`.
        Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear | Arch::GptOss => {
            if f32_residual { Dtype::F32 } else { embd_ty.dtype().unwrap_or(Dtype::F32) }
        }
        // Gemma 4, Inkling 2, Llama/Qwen/Llama4/Qwen4 cast to `act` unless `--f32-residual` keeps native.
        _ => {
            if f32_residual { file_dt } else { embd_ty.dtype().unwrap_or(Dtype::F32) }
        }
    }
}

/// Cast raw dense float bytes (`raw_dt`) to arena dtype (`target_dt`) via `reference::dtype::Dtype`
/// (`0-ULP` identical to `Array::try_astype`).
pub fn cast_dense_expert_bytes(raw_dt: Dtype, target_dt: Dtype, raw: &[u8], dst: &mut [u8]) -> Result<(), String> {
    if !raw_dt.is_float() || !target_dt.is_float() {
        return Err(format!("non-float dense cast {raw_dt:?} -> {target_dt:?}"));
    }
    if raw_dt == target_dt {
        if raw.len() != dst.len() {
            return Err(format!("dense copy len {} != {}", raw.len(), dst.len()));
        }
        dst.copy_from_slice(raw);
        return Ok(());
    }
    let n_in = raw.len() / raw_dt.size();
    let n_out = dst.len() / target_dt.size();
    if n_in * raw_dt.size() != raw.len() || n_out * target_dt.size() != dst.len() || n_in != n_out {
        return Err(format!("dense cast element count mismatch: {n_in} ({raw_dt:?}) vs {n_out} ({target_dt:?})"));
    }
    for i in 0..n_in {
        let in_bits = match raw_dt {
            Dtype::F32 => {
                let b = &raw[i * 4..(i + 1) * 4];
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            }
            Dtype::F16 | Dtype::BF16 => {
                let b = &raw[i * 2..(i + 1) * 2];
                u32::from(u16::from_le_bytes([b[0], b[1]]))
            }
            Dtype::U32 => unreachable!(),
        };
        let out_bits = target_dt.store(raw_dt.load(in_bits));
        match target_dt {
            Dtype::F32 => dst[i * 4..(i + 1) * 4].copy_from_slice(&out_bits.to_le_bytes()),
            Dtype::F16 | Dtype::BF16 => dst[i * 2..(i + 1) * 2].copy_from_slice(&(out_bits as u16).to_le_bytes()),
            Dtype::U32 => unreachable!(),
        }
    }
    Ok(())
}

/// True when `gate` (`comp 0`) and `up` (`comp 1`) are contiguous halves of the same fused
/// on-disk `ffn_gate_up_exps` tensor (`0..I` and `I..2*I`) suitable for a coalesced 1-`pread`.
pub fn is_coalesced_split_gate_up(gate: &ComponentSource, up: &ComponentSource) -> bool {
    gate.source_id == up.source_id
        && gate.tensor_data_offset == up.tensor_data_offset
        && gate.expert_inner_offset_bytes == 0
        && up.expert_inner_offset_bytes == gate.spec.raw_expert_bytes
        && gate.expert_file_stride_bytes == up.expert_file_stride_bytes
        && gate.expert_file_stride_bytes == gate.spec.raw_expert_bytes.saturating_add(up.spec.raw_expert_bytes)
}

/// Segment-aware [`is_coalesced_split_gate_up`] over resolved Core or extent sources for one expert.
pub fn is_coalesced_split_gate_up_resolved(
    gate: &super::layout::ResolvedExpertSource<'_>,
    up: &super::layout::ResolvedExpertSource<'_>,
) -> bool {
    gate.source_id == up.source_id
        && gate.tensor_data_offset == up.tensor_data_offset
        && gate.expert_inner_offset_bytes == 0
        && up.expert_inner_offset_bytes == gate.spec.raw_expert_bytes
        && gate.expert_file_stride_bytes == up.expert_file_stride_bytes
        && gate.expert_file_stride_bytes == gate.spec.raw_expert_bytes.saturating_add(up.spec.raw_expert_bytes)
}
