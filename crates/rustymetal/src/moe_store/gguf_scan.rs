//! Header-only GGUF MoE layer descriptor scanner across all 7 MoE architectures
//! (`gemma4`, `deepseek2`, `qwen4`, `llama4`, `inkling2`, `lfm2`, `nemotron_h`, plus `gpt_oss`).

#![deny(unsafe_code)]

use super::format_ops::{classify_nvfp4_scales, expected_dense_expert_dtype};
use super::layout::{
    ComponentRole, ComponentSource, ComponentSpec, MoeArchKind, MoeTopologyKind,
    PhysicalMoeLayerDesc, use_fused_gate_up_arena,
};
use super::MoeStoreError;
use crate::gguf::{Arch, Gguf, ModelConfig};
use crate::offload::OffloadWeightFormat;
use crate::ple_store::{PreadFile, RandomAccessBlob};
use crate::Result;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

fn arch_kind(arch: Arch) -> MoeArchKind {
    match arch {
        Arch::Gemma4 => MoeArchKind::Gemma4,
        Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear => MoeArchKind::DeepSeek2,
        Arch::Qwen4Exp => MoeArchKind::Qwen4,
        Arch::Llama4 => MoeArchKind::Llama4,
        Arch::Inkling2 | Arch::Inkling2Loop => MoeArchKind::Inkling2,
        Arch::Lfm2 | Arch::Lfm2Moe => MoeArchKind::Lfm2,
        Arch::NemotronH | Arch::NemotronHMoe => MoeArchKind::NemotronH,
        Arch::GptOss => MoeArchKind::GptOss,
        _ => MoeArchKind::Generic,
    }
}

fn visit_count(mc: &ModelConfig, phys_layer: usize) -> u8 {
    if let Some(lp) = mc.inkling2.as_ref().and_then(|ic| ic.loop_cfg.as_ref())
        && (lp.core_start..lp.core_end).contains(&phys_layer)
    {
        return u8::try_from(lp.num_passes.max(1)).unwrap_or(u8::MAX);
    }
    1
}

/// Scan `g`'s header directory for all 3-D packed MoE layers, opening separate `PreadFile`
/// handles (never `try_clone`ing an `mmap` fd) with `enable_f_nocache`.
pub(super) fn scan_moe_layers(
    g: &Gguf,
    mc: &ModelConfig,
    f32_residual: bool,
    enable_f_nocache: bool,
) -> Result<Vec<PhysicalMoeLayerDesc>> {
    let arch = arch_kind(mc.arch);
    let embd_ty = g.info("token_embd.weight").map_or(crate::gguf::GgmlType::F32, |t| t.ty);
    let top_k = mc.config.moe.as_ref().map(|m| m.num_experts_per_tok)
        .or_else(|| mc.gemma4.as_ref().map(|g4| g4.num_experts_per_tok))
        .or_else(|| mc.nemotron_h.as_ref().map(|nh| nh.num_experts_per_tok))
        .unwrap_or(0);
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let mut blobs: BTreeMap<PathBuf, (usize, Arc<dyn RandomAccessBlob>)> = BTreeMap::new();
    let mut open_blob = |path: &std::path::Path| -> Result<(usize, Arc<dyn RandomAccessBlob>)> {
        if let Some(hit) = blobs.get(path) {
            return Ok(hit.clone());
        }
        let id = blobs.len();
        let pf = PreadFile::open(path, u64::from(enable_f_nocache), 0)?;
        let arc: Arc<dyn RandomAccessBlob> = Arc::new(pf);
        blobs.insert(path.to_path_buf(), (id, Arc::clone(&arc)));
        Ok((id, arc))
    };
    let mut out = Vec::new();
    for i in 0..mc.config.num_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (gu_name, g_name, u_name, d_name) = (
            p("ffn_gate_up_exps.weight"),
            p("ffn_gate_exps.weight"),
            p("ffn_up_exps.weight"),
            p("ffn_down_exps.weight"),
        );
        let Some(dn_info) = g.info(&d_name) else { continue };
        let dn_sh = dn_info.shape();
        if dn_sh.len() != 3 { continue; }
        let num_experts = dn_sh[0];
        let mut make_src = |name: &str, role: ComponentRole, rows: usize, cols: usize, stride_mul: usize, inner_mul: usize| -> Result<ComponentSource> {
            let (t, path, file_off) = g.tensor_file_offset(name)?;
            let raw_fmt = OffloadWeightFormat::from_ggml_type(t.ty).ok_or_else(|| {
                MoeStoreError::UnsupportedStreamFormat { name: name.to_owned(), fmt: t.ty.name() }
            })?;
            let (spec, raw_dense_dtype) = if let OffloadWeightFormat::Dense(file_dt) = raw_fmt {
                let target_dt = expected_dense_expert_dtype(mc.arch, embd_ty, file_dt, f32_residual);
                let s = ComponentSpec::from_dense_cast(name, file_dt, target_dt, rows, cols)?;
                (s, (file_dt != target_dt).then_some(file_dt))
            } else {
                (ComponentSpec::from_format(name, raw_fmt, rows, cols)?, None)
            };
            let (source_id, blob) = open_blob(path)?;
            let nvfp4_scales = if matches!(raw_fmt, OffloadWeightFormat::Gguf(crate::GgufFormat::NVFP4)) {
                let true_rows = num_experts
                    .checked_mul(rows)
                    .and_then(|v| v.checked_mul(stride_mul))
                    .ok_or(MoeStoreError::ArithmeticOverflow)?;
                let raw_sc = g.tensor_scale(name, true_rows, num_experts)?;
                Some(classify_nvfp4_scales(raw_sc, num_experts, rows, stride_mul, inner_mul)?)
            } else {
                None
            };
            Ok(ComponentSource {
                role, source_id, tensor_data_offset: file_off as u64,
                expert_file_stride_bytes: spec.raw_expert_bytes.checked_mul(stride_mul).ok_or(MoeStoreError::ArithmeticOverflow)?,
                expert_inner_offset_bytes: spec.raw_expert_bytes.checked_mul(inner_mul).ok_or(MoeStoreError::ArithmeticOverflow)?,
                spec, nvfp4_scales, raw_dense_dtype, blob,
            })
        };
        let (topology, components) = if let Some(gu_info) = g.info(&gu_name) {
            let gu_sh = gu_info.shape();
            if gu_sh.len() != 3 || gu_sh[0] != num_experts || !gu_sh[1].is_multiple_of(2) { continue; }
            let (half_i, d) = (gu_sh[1] / 2, gu_sh[2]);
            let fmt = OffloadWeightFormat::from_ggml_type(gu_info.ty).ok_or_else(|| {
                MoeStoreError::UnsupportedStreamFormat { name: gu_name.clone(), fmt: gu_info.ty.name() }
            })?;
            let dn = make_src(&d_name, ComponentRole::Down, dn_sh[1], dn_sh[2], 1, 0)?;
            if use_fused_gate_up_arena(arch, fmt, half_i, d) {
                let gu = make_src(&gu_name, ComponentRole::GateUp, gu_sh[1], d, 1, 0)?;
                (MoeTopologyKind::FusedGateUpDown, vec![gu, dn])
            } else {
                g.refuse_tensor_scale(&gu_name)?;
                let gate = make_src(&gu_name, ComponentRole::Gate, half_i, d, 2, 0)?;
                let up = make_src(&gu_name, ComponentRole::Up, half_i, d, 2, 1)?;
                (MoeTopologyKind::SplitGateUpDown, vec![gate, up, dn])
            }
        } else if let (Some(gi), Some(ui)) = (g.info(&g_name), g.info(&u_name)) {
            let (gs, us) = (gi.shape(), ui.shape());
            if gs.len() != 3 || us.len() != 3 || gs[0] != num_experts || us[0] != num_experts { continue; }
            let gate = make_src(&g_name, ComponentRole::Gate, gs[1], gs[2], 1, 0)?;
            let up = make_src(&u_name, ComponentRole::Up, us[1], us[2], 1, 0)?;
            let dn = make_src(&d_name, ComponentRole::Down, dn_sh[1], dn_sh[2], 1, 0)?;
            (MoeTopologyKind::SplitGateUpDown, vec![gate, up, dn])
        } else if let Some(ui) = g.info(&u_name) {
            let us = ui.shape();
            if us.len() != 3 || us[0] != num_experts { continue; }
            let up = make_src(&u_name, ComponentRole::Up, us[1], us[2], 1, 0)?;
            let dn = make_src(&d_name, ComponentRole::Down, dn_sh[1], dn_sh[2], 1, 0)?;
            (MoeTopologyKind::UpDownOnly, vec![up, dn])
        } else {
            continue;
        };
        out.push(PhysicalMoeLayerDesc {
            phys_layer: u16::try_from(i).map_err(|_| MoeStoreError::ArithmeticOverflow)?,
            visit_count_per_forward: visit_count(mc, i),
            topology, num_experts, top_k, components,
        });
    }
    Ok(out)
}
