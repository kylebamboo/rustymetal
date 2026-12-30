//! Header-only GGUF MoE layer descriptor scanner across all 7 MoE architectures
//! (`gemma4`, `deepseek2`, `qwen4`, `llama4`, `inkling2`, `lfm2`, `nemotron_h`, plus `gpt_oss`).

#![deny(unsafe_code)]

use super::format_ops::{classify_nvfp4_scales, expected_dense_expert_dtype};
use super::layout::{
    ComponentRole, ComponentSource, ComponentSpec, MoeArchKind, MoeLayerMetaDesc, MoeTopologyKind,
    PhysicalMoeLayerDesc, use_fused_gate_up_arena,
};
use super::MoeStoreError;
use crate::gguf::{Arch, GgmlType, Gguf, Header, ModelConfig, TensorInfo};
use crate::offload::OffloadWeightFormat;
use crate::ple_store::{PreadFile, RandomAccessBlob};
use crate::{Dtype, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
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
        Arch::NemoChonk => MoeArchKind::NemoChonk,
        Arch::GptOss => MoeArchKind::GptOss,
        _ => MoeArchKind::Generic,
    }
}

pub(crate) fn visit_count(mc: &ModelConfig, phys_layer: usize) -> u8 {
    if let Some(lp) = mc.inkling2.as_ref().and_then(|ic| ic.loop_cfg.as_ref())
        && (lp.core_start..lp.core_end).contains(&phys_layer)
    {
        return u8::try_from(lp.num_passes.max(1)).unwrap_or(u8::MAX);
    }
    if let Some(lp) = mc.glm5.as_ref().and_then(|g5| g5.loop_cfg.as_ref())
        && (lp.loop_start..lp.loop_end).contains(&phys_layer)
    {
        return u8::try_from(lp.loop_cycles.max(1)).unwrap_or(u8::MAX);
    }
    1
}

fn build_component_spec(
    arch: Arch,
    embd_ty: GgmlType,
    f32_residual: bool,
    name: &str,
    ty: GgmlType,
    rows: usize,
    cols: usize,
) -> Result<(OffloadWeightFormat, ComponentSpec, Option<Dtype>)> {
    let raw_fmt = OffloadWeightFormat::from_ggml_type(ty).ok_or_else(|| {
        MoeStoreError::UnsupportedStreamFormat { name: name.to_owned(), fmt: ty.name() }
    })?;
    let (spec, raw_dense_dtype) = if let OffloadWeightFormat::Dense(file_dt) = raw_fmt {
        let target_dt = expected_dense_expert_dtype(arch, embd_ty, file_dt, f32_residual);
        let s = ComponentSpec::from_dense_cast(name, file_dt, target_dt, rows, cols)?;
        (s, (file_dt != target_dt).then_some(file_dt))
    } else {
        (ComponentSpec::from_format(name, raw_fmt, rows, cols)?, None)
    };
    Ok((raw_fmt, spec, raw_dense_dtype))
}

/// Metadata-only header scan of Llama 4 3-D packed MoE layers (plain header reads only,
/// zero `mmap`, zero `PreadFile::open`, O(header tensors)), using the exact same
/// `expected_dense_expert_dtype`, `ComponentSpec::from_dense_cast` / `from_format`, and
/// `use_fused_gate_up_arena` rules as [`scan_moe_layers`].
pub(crate) fn scan_llama4_header_moe_meta(
    path: &Path,
    header: &Header,
    f32_residual: bool,
) -> Result<Vec<MoeLayerMetaDesc>> {
    let hdr_u64 = |key: &str| {
        header
            .metadata
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.as_u64())
            .and_then(|x| usize::try_from(x).ok())
    };
    let mtp = hdr_u64("llama4.nextn_predict_layers").unwrap_or(0);
    let Some(num_layers) = hdr_u64("llama4.block_count").and_then(|l| l.checked_sub(mtp)).filter(|&l| l > 0) else {
        return Ok(Vec::new());
    };
    let top_k = hdr_u64("llama4.expert_used_count").unwrap_or(0);
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let mut sibling_headers = Vec::new();
    for sib in crate::gguf::split_sibling_paths(path, header) {
        sibling_headers.push(crate::gguf::parse_header_from_file(&sib)?);
    }
    let mut tensors: HashMap<&str, &TensorInfo> = HashMap::new();
    let mut candidate_layers: BTreeSet<usize> = BTreeSet::new();
    for hdr in std::iter::once(header).chain(sibling_headers.iter()) {
        for t in &hdr.tensors {
            tensors.entry(t.name.as_str()).or_insert(t);
            if let Some(rest) = t.name.strip_prefix("blk.")
                && let Some(num) = rest.strip_suffix(".ffn_down_exps.weight")
                && let Ok(i) = num.parse::<usize>()
                && i < num_layers
            {
                candidate_layers.insert(i);
            }
        }
    }
    if candidate_layers.is_empty() {
        return Ok(Vec::new());
    }
    let embd_ty = tensors.get("token_embd.weight").map_or(GgmlType::F32, |t| t.ty);
    let arch = Arch::Llama4;
    let arch_k = arch_kind(arch);
    let mut out = Vec::with_capacity(candidate_layers.len());
    for i in candidate_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (gu_name, g_name, u_name, d_name) = (
            p("ffn_gate_up_exps.weight"),
            p("ffn_gate_exps.weight"),
            p("ffn_up_exps.weight"),
            p("ffn_down_exps.weight"),
        );
        let Some(dn_info) = tensors.get(d_name.as_str()).copied() else { continue };
        let dn_sh = dn_info.shape();
        if dn_sh.len() != 3 { continue; }
        let num_experts = dn_sh[0];
        let make_spec = |name: &str, ty: GgmlType, rows: usize, cols: usize| -> Result<ComponentSpec> {
            Ok(build_component_spec(arch, embd_ty, f32_residual, name, ty, rows, cols)?.1)
        };
        let (topology, components) = if let Some(gu_info) = tensors.get(gu_name.as_str()).copied() {
            let gu_sh = gu_info.shape();
            if gu_sh.len() != 3 || gu_sh[0] != num_experts || !gu_sh[1].is_multiple_of(2) { continue; }
            let (half_i, d) = (gu_sh[1] / 2, gu_sh[2]);
            let fmt = OffloadWeightFormat::from_ggml_type(gu_info.ty).ok_or_else(|| {
                MoeStoreError::UnsupportedStreamFormat { name: gu_name.clone(), fmt: gu_info.ty.name() }
            })?;
            let dn = make_spec(&d_name, dn_info.ty, dn_sh[1], dn_sh[2])?;
            if use_fused_gate_up_arena(arch_k, fmt, half_i, d) {
                let gu = make_spec(&gu_name, gu_info.ty, gu_sh[1], d)?;
                (MoeTopologyKind::FusedGateUpDown, vec![gu, dn])
            } else {
                let gate = make_spec(&gu_name, gu_info.ty, half_i, d)?;
                let up = make_spec(&gu_name, gu_info.ty, half_i, d)?;
                (MoeTopologyKind::SplitGateUpDown, vec![gate, up, dn])
            }
        } else if let (Some(gi), Some(ui)) = (tensors.get(g_name.as_str()).copied(), tensors.get(u_name.as_str()).copied()) {
            let (gs, us) = (gi.shape(), ui.shape());
            if gs.len() != 3 || us.len() != 3 || gs[0] != num_experts || us[0] != num_experts { continue; }
            let gate = make_spec(&g_name, gi.ty, gs[1], gs[2])?;
            let up = make_spec(&u_name, ui.ty, us[1], us[2])?;
            let dn = make_spec(&d_name, dn_info.ty, dn_sh[1], dn_sh[2])?;
            (MoeTopologyKind::SplitGateUpDown, vec![gate, up, dn])
        } else if let Some(ui) = tensors.get(u_name.as_str()).copied() {
            let us = ui.shape();
            if us.len() != 3 || us[0] != num_experts { continue; }
            let up = make_spec(&u_name, ui.ty, us[1], us[2])?;
            let dn = make_spec(&d_name, dn_info.ty, dn_sh[1], dn_sh[2])?;
            (MoeTopologyKind::UpDownOnly, vec![up, dn])
        } else {
            continue;
        };
        out.push(MoeLayerMetaDesc {
            phys_layer: u16::try_from(i).map_err(|_| MoeStoreError::ArithmeticOverflow)?,
            visit_count_per_forward: 1,
            topology,
            num_experts,
            top_k,
            components,
        });
    }
    Ok(out)
}

/// Scan `g`'s header directory for all 3-D packed MoE layers, opening separate `PreadFile`
/// handles (never `try_clone`ing an `mmap` fd) with `enable_f_nocache`.
pub(super) fn scan_moe_layers(
    g: &Gguf,
    mc: &ModelConfig,
    f32_residual: bool,
    enable_f_nocache: bool,
) -> Result<Vec<PhysicalMoeLayerDesc>> {
    let embd_ty = g.info("token_embd.weight").map_or(GgmlType::F32, |t| t.ty);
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
    let layers = scan_layer_components(g, mc, |part| {
        let ComponentGeometry { name, role, rows, cols, stride_mul, inner_mul, num_experts } = part;
        let (t, path, file_off) = g.tensor_file_offset(name)?;
        let (raw_fmt, spec, raw_dense_dtype) =
            build_component_spec(mc.arch, embd_ty, f32_residual, name, t.ty, rows, cols)?;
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
            extent_segments: Vec::new(),
        })
    })?;
    Ok(layers.into_iter().map(|l| PhysicalMoeLayerDesc {
        phys_layer: l.phys_layer, visit_count_per_forward: l.visit_count_per_forward,
        topology: l.topology, num_experts: l.num_experts, top_k: l.top_k, components: l.components,
    }).collect())
}

struct LayerComponents<T> {
    phys_layer: u16,
    visit_count_per_forward: u8,
    topology: MoeTopologyKind,
    num_experts: usize,
    top_k: usize,
    components: Vec<T>,
}

#[derive(Clone, Copy)]
struct ComponentGeometry<'a> {
    name: &'a str,
    role: ComponentRole,
    rows: usize,
    cols: usize,
    stride_mul: usize,
    inner_mul: usize,
    num_experts: usize,
}

fn scan_layer_components<T>(
    g: &Gguf, mc: &ModelConfig, mut make: impl FnMut(ComponentGeometry<'_>) -> Result<T>,
) -> Result<Vec<LayerComponents<T>>> {
    let arch = arch_kind(mc.arch);
    let top_k = mc.config.moe.as_ref().map(|m| m.num_experts_per_tok)
        .or_else(|| mc.gemma4.as_ref().map(|g4| g4.num_experts_per_tok))
        .or_else(|| mc.nemotron_h.as_ref().map(|nh| nh.num_experts_per_tok))
        .or_else(|| mc.nemochonk.as_ref().filter(|nc| nc.has_moe()).map(|nc| nc.moe.num_experts_per_tok))
        .unwrap_or(0);
    if top_k == 0 {
        return Ok(Vec::new());
    }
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
        if mc.arch == Arch::NemoChonk && g.info(&g_name).is_some() {
            return Err(crate::Error::Format(format!(
                "nemochonk: block {i} unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"
            )));
        }
        let dn_sh = dn_info.shape();
        if dn_sh.len() != 3 { continue; }
        let num_experts = dn_sh[0];
        let mut make_src = |name: &str, role, rows, cols, stride_mul, inner_mul| {
            make(ComponentGeometry { name, role, rows, cols, stride_mul, inner_mul, num_experts })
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
        out.push(LayerComponents {
            phys_layer: u16::try_from(i).map_err(|_| MoeStoreError::ArithmeticOverflow)?,
            visit_count_per_forward: visit_count(mc, i),
            topology, num_experts, top_k, components,
        });
    }
    Ok(out)
}

pub(crate) fn scan_header_moe_meta(g: &Gguf, mc: &ModelConfig, f32_residual: bool) -> Result<Vec<MoeLayerMetaDesc>> {
    let embd_ty = g.info("token_embd.weight").map_or(GgmlType::F32, |t| t.ty);
    let layers = scan_layer_components(g, mc, |part| {
        let t = g.info(part.name).ok_or_else(|| crate::Error::Format(format!("missing tensor {:?}", part.name)))?;
        Ok(build_component_spec(mc.arch, embd_ty, f32_residual, part.name, t.ty, part.rows, part.cols)?.1)
    })?;
    Ok(layers.into_iter().map(|l| MoeLayerMetaDesc {
        phys_layer: l.phys_layer, visit_count_per_forward: l.visit_count_per_forward,
        topology: l.topology, num_experts: l.num_experts, top_k: l.top_k, components: l.components,
    }).collect())
}


#[cfg(test)]
mod tests {
    use super::visit_count;
    use crate::gguf::{Arch, ModelConfig, RopeScaling};
    use crate::glm5::{Glm5Config, Glm5LayerKind, Glm5LoopConfig};
    use crate::moe_store::lookahead::build_logical_schedule;
    use crate::nn::Config;
    use std::collections::BTreeSet;

    #[test]
    fn glm_loop_visit_count_and_lookahead_schedule_reflect_loop_cycles() {
        let loop_cfg = Glm5LoopConfig {
            loop_start: 2,
            loop_end: 5,
            loop_cycles: 2,
            loop_swa_window: 128,
            loop_gate_norm_cast_bf16: true,
        };
        let glm5 = Glm5Config {
            mla: crate::deepseek2::DeepSeek2Config {
                q_lora_rank: None, kv_lora_rank: 32, qk_nope_head_dim: 16, qk_rope_head_dim: 16,
                v_head_dim: 16, num_heads: 4, attn_scale: 0.25, rope_traditional: true,
                mistral4: false, exact_moe_down: false,
            },
            layer_types: vec![Glm5LayerKind::Dsa; 7],
            hc_mult: 1, mhc_sinkhorn_iters: 20, index_num_heads: 2, index_head_dim: 32,
            index_rope_dim: 16, index_rope_traditional: true, index_rope_at_tail: false,
            index_k_norm_eps: 1e-6, index_weights_scale: 1.0, index_score_scale: 1.0,
            index_hadamard: true, index_topk: 16, index_kpool: 1,
            index_kpool_always_select_tail: true, index_share_for_mtp_iteration: false,
            index_share_groups: vec![None; 7], kda_num_k_heads: 4, kda_num_v_heads: 4,
            kda_head_k_dim: 16, kda_head_v_dim: 16, kda_conv_kernel: 4, mla_nope: false,
            loop_cfg: Some(loop_cfg.clone()),
        };
        let mc = ModelConfig {
            arch: Arch::Glm5Next,
            config: Config {
                hidden_size: 64, num_layers: 7, num_heads: 4, num_kv_heads: 4, head_dim: 16,
                intermediate_size: 64, vocab_size: 32, rms_norm_eps: 1e-5, rope_theta: 10000.0,
                rope_scaling: crate::rope::Scaling::None, tie_word_embeddings: Some(false),
                quantization: None, moe: None, hybrid: None, language_model_prefix: false,
                layer_attn: None, attn_temp_scale: None, sliding_window: None,
            },
            context_length: Some(128), pooling_type: None, rope_scaling: RopeScaling::default(),
            mtp_layers: 0, qwen4: None, llama4: None, inkling2: None, muse: None, gemma4: None,
            deepseek2: None, glm5: Some(glm5), gpt_oss: None, nemotron_h: None, nemochonk: None,
            nanbeige: None,
        };
        let counts: Vec<u8> = (0..7).map(|i| visit_count(&mc, i)).collect();
        assert_eq!(counts, vec![1, 1, 2, 2, 2, 1, 1]);

        let moe_layers: BTreeSet<u16> = (1..7u16).collect();
        let sched = build_logical_schedule(
            7,
            &moe_layers,
            Some((loop_cfg.loop_start, loop_cfg.loop_end, loop_cfg.loop_cycles)),
        );
        let phys: Vec<u16> = sched.iter().map(|s| s.phys_layer).collect();
        assert_eq!(phys, vec![0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        assert!(!sched[0].is_moe && sched[1..].iter().all(|s| s.is_moe));
    }
}
