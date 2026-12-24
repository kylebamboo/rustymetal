//! Zero-`mmap` `F_NOCACHE` streaming prelude execution (`L0..slot-1`, `ExecMode::Exact`) for
//! GLM-5.4 (`glm_loop` / `glm_loop_text`) safetensors checkpoints (dense + float/MXFP8 MoE).

use super::prelude::{
    PRELUDE_EXEC_MODE, PRELUDE_FORMAT_VERSION, PreludeBundle, PreludeMetadata, PreludeModelSpec,
    save_prelude_atomic,
};
use super::prelude_exec::{CachePreludeOpts, CachePreludeReport};
use super::stream_ring::{LayerLoadPlan, RingLease, ShardCatalog, StreamRing, StreamRingConfig};
use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
use crate::glm5::model::{Glm5DsaBlock, Glm5DsaIndexer, Glm5IdxNorm};
use crate::glm5::{DsaIndexShareCache, dsa_sparse_mla};
use crate::json::Json;
use crate::moe::{Experts, SharedExpert, SparseMoe, V3RoutingConfig};
use crate::nn::{Embedding, FeedForward, Linear, Mlp, Projections, RmsNorm};
use crate::rope::Scaling;
use crate::{Array, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};
use std::sync::Arc;

pub(super) fn is_glm_loop_config(root: &Json) -> bool {
    let mt = |j: &Json| {
        matches!(
            j.get("model_type").and_then(Json::as_str),
            Some("glm_loop" | "glm_loop_text")
        )
    };
    let arch = root
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str);
    mt(root)
        || root.get("text_config").is_some_and(mt)
        || matches!(arch, Some("GlmLoopForConditionalGeneration" | "GlmLoopForCausalLM"))
}

pub(super) struct GlmLoopPreludeCfg {
    pub(super) hidden: usize,
    pub(super) mla: DeepSeek2Config,
    pub(super) rms_eps: f32,
    pub(super) rope_theta: f64,
    pub(super) rope_scaling: Scaling,
    pub(super) first_dense: usize,
    pub(super) n_experts: usize,
    pub(super) top_k: usize,
    pub(super) n_group: usize,
    pub(super) topk_group: usize,
    pub(super) routed_scale: f32,
    pub(super) norm_topk: bool,
    pub(super) idx_heads: usize,
    pub(super) idx_head_dim: usize,
    pub(super) idx_rope_dim: usize,
    pub(super) idx_topk: usize,
    pub(super) idx_k_norm_eps: f32,
    pub(super) share_groups: Vec<Option<usize>>,
    pub(super) indexer_is_full: Vec<bool>,
    pub(super) loop_start: usize,
    pub(super) loop_end: usize,
    pub(super) loop_cycles: usize,
    pub(super) loop_swa_window: usize,
    pub(super) loop_gate_norm_cast_bf16: bool,
    pub(super) mtp_layers: usize,
    pub(super) hc_mult: usize,
}

pub(super) fn parse_glm_loop_cfg(root: &Json, num_layers: usize) -> Result<GlmLoopPreludeCfg> {
    let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
    let get_u = |k: &str| cfg.get(k).and_then(Json::as_u64).and_then(|u| usize::try_from(u).ok());
    let need_u = |k: &str| get_u(k).ok_or_else(|| Error::Format(format!("config.json lacks {k}")));
    let get_f = |k: &str| cfg.get(k).and_then(Json::as_f64);

    let hidden = need_u("hidden_size")?;
    let heads = need_u("num_attention_heads")?;
    let q_lora = get_u("q_lora_rank").filter(|&r| r > 0);
    let kv_lora = need_u("kv_lora_rank")?;
    let qk_nope = need_u("qk_nope_head_dim")?;
    let qk_rope = need_u("qk_rope_head_dim")?;
    let v_dim = need_u("v_head_dim")?;
    let rms_eps = get_f("rms_norm_eps").unwrap_or(1e-5) as f32;
    let ctx = get_u("max_position_embeddings").unwrap_or(1_048_576);
    let rp = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling")).filter(|v| !v.is_null());
    let rope_theta = get_f("rope_theta")
        .or_else(|| rp.and_then(|r| r.get("rope_theta")).and_then(Json::as_f64))
        .unwrap_or(8_000_000.0);
    let (rope_scaling, attn_scale_mult) = match rp.and_then(|r| r.get("rope_type").or_else(|| r.get("type")).and_then(Json::as_str)) {
        None | Some("default") => (Scaling::None, 1.0f32),
        Some("yarn") => {
            let r = rp.ok_or_else(|| Error::Internal("missing rope_parameters".into()))?;
            let rf = |k: &str| r.get(k).and_then(Json::as_f64);
            let factor = rf("factor").ok_or_else(|| Error::Format("rope_parameters lacks factor".into()))?;
            let orig = rf("original_max_position_embeddings").unwrap_or(ctx as f64);
            let beta_fast = rf("beta_fast").unwrap_or(32.0);
            let beta_slow = rf("beta_slow").unwrap_or(1.0);
            let mscale = rf("mscale_all_dim").unwrap_or(0.0);
            let mult = if mscale > 0.0 && factor > 1.0 {
                (0.1 * mscale * reference::rope::ln_f64(factor) + 1.0) as f32
            } else {
                1.0
            };
            let attention_factor = f64::from(mult);
            (
                Scaling::Yarn {
                    factor,
                    original_max_position_embeddings: orig,
                    beta_fast,
                    beta_slow,
                    truncate: true,
                    attention_factor,
                },
                mult,
            )
        }
        Some(other) => {
            return Err(Error::Unsupported(format!("glm_loop: unsupported rope_parameters.rope_type {other:?}")));
        }
    };
    let attn_scale = (attn_scale_mult * attn_scale_mult) / ((qk_nope + qk_rope) as f32).sqrt();
    let mla = DeepSeek2Config {
        num_heads: heads,
        q_lora_rank: q_lora,
        kv_lora_rank: kv_lora,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: qk_rope,
        v_head_dim: v_dim,
        attn_scale,
        rope_traditional: true,
        exact_moe_down: false,
        mistral4: false,
    };

    let idx_heads = get_u("index_n_heads").or_else(|| get_u("index_head_count")).unwrap_or(0);
    let idx_head_dim = get_u("index_head_dim").unwrap_or(128);
    let idx_rope_dim = get_u("index_rope_dim").unwrap_or(64.min(idx_head_dim));
    let idx_topk = get_u("index_topk").unwrap_or(2048);
    let idx_kpool = get_u("index_kpool").unwrap_or(1);
    if idx_kpool != 1 {
        return Err(Error::Unsupported(format!("glm_loop: index_kpool must be 1, got {idx_kpool}")));
    }
    let idx_k_norm_eps = get_f("index_k_norm_eps").unwrap_or(1e-6) as f32;

    let mut share_groups = vec![None; num_layers];
    let mut indexer_is_full = vec![false; num_layers];
    if let Some(arr) = cfg.get("indexer_types").and_then(Json::as_array) {
        if arr.len() != num_layers {
            return Err(Error::Format(format!(
                "glm_loop: indexer_types length {} != num_hidden_layers {num_layers}",
                arr.len()
            )));
        }
        let mut cur_gid: Option<usize> = None;
        let mut next_gid = 0usize;
        for (i, v) in arr.iter().enumerate() {
            match v.as_str() {
                Some("full") => {
                    cur_gid = Some(next_gid);
                    share_groups[i] = cur_gid;
                    indexer_is_full[i] = true;
                    next_gid += 1;
                }
                Some("shared") => {
                    let g = cur_gid.ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "glm_loop.attention.indexer_types[{i}]: \"shared\" layer before any \"full\" producer"
                        ))
                    })?;
                    share_groups[i] = Some(g);
                }
                Some("none" | "" | "dense") => {}
                Some(other) => {
                    return Err(Error::Format(format!("glm_loop: unknown indexer_type {other:?}")));
                }
                None => {
                    return Err(Error::Format("glm_loop: indexer_types entry not a string".into()));
                }
            }
        }
    }

    let hc_mult = get_u("hc_mult").unwrap_or(1);
    if hc_mult == 0 {
        return Err(Error::InvalidArgument("Glm5LoopConfig: looped execution requires hc_mult == 1, got 0".into()));
    }
    let loop_start = get_u("loop_start")
        .or_else(|| get_u("loop_region_start"))
        .unwrap_or(if num_layers == 78 { 26 } else { 0 });
    let loop_end = get_u("loop_end")
        .or_else(|| get_u("loop_region_end"))
        .unwrap_or(if num_layers == 78 { 54 } else { 0 });
    let loop_cycles = get_u("loop_cycles").or_else(|| get_u("num_loop_cycles")).unwrap_or(2);
    let loop_swa_window = get_u("loop_swa_window").or_else(|| get_u("sliding_window")).unwrap_or(128);
    let loop_gate_norm_cast_bf16 = match cfg.get("loop_gate_norm_cast_bf16").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| Error::Format("config.json has invalid loop_gate_norm_cast_bf16".into()))?,
    };
    if hc_mult > 1 {
        return Err(Error::Unsupported(format!(
            "wsp prelude: streamed glm_loop prelude does not support hc_mult={hc_mult} > 1 in Slice 2"
        )));
    }
    let loop_cfg = crate::glm5::Glm5LoopConfig {
        loop_start, loop_end, loop_cycles, loop_swa_window, loop_gate_norm_cast_bf16,
    };
    loop_cfg.validate(num_layers, hc_mult, None)?;

    let n_experts = match cfg.get("n_routed_experts").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| Error::Format("config.json has invalid n_routed_experts".into()))?,
    };
    Ok(GlmLoopPreludeCfg {
        hidden, mla, rms_eps, rope_theta, rope_scaling,
        first_dense: get_u("first_k_dense_replace").unwrap_or(0),
        n_experts,
        top_k: get_u("num_experts_per_tok").unwrap_or(1),
        n_group: get_u("n_group").unwrap_or(1),
        topk_group: get_u("topk_group").unwrap_or(1),
        routed_scale: get_f("routed_scaling_factor").unwrap_or(1.0) as f32,
        norm_topk: cfg.get("norm_topk_prob").and_then(Json::as_bool).unwrap_or(true),
        idx_heads, idx_head_dim, idx_rope_dim, idx_topk, idx_k_norm_eps,
        share_groups, indexer_is_full, loop_start, loop_end, loop_cycles, loop_swa_window,
        loop_gate_norm_cast_bf16,
        mtp_layers: get_u("num_nextn_predict_layers").unwrap_or(0),
        hc_mult,
    })
}

#[inline]
fn mxfp8_dequant(q: u8, e: u8) -> f32 {
    let qf = reference::fp::f8_e4m3_to_f32(q);
    if e < 2 {
        let step1 = reference::ops::mul(qf, f32::from_bits(63 << 23));
        reference::ops::mul(step1, f32::from_bits((u32::from(e) + 64) << 23))
    } else {
        reference::ops::mul(qf, f32::from_bits(u32::from(e) << 23))
    }
}

pub(super) fn load_linear(lease: &RingLease, name: &str) -> Result<Linear> {
    let w = lease.array(&format!("{name}.weight"))?;
    let bias = if lease.contains(&format!("{name}.bias")) {
        Some(lease.array(&format!("{name}.bias"))?)
    } else {
        None
    };
    Ok(Linear::Dense { w, bias })
}

pub(super) fn load_norm(lease: &RingLease, name: &str, eps: f32) -> Result<RmsNorm> {
    Ok(RmsNorm { weight: lease.array(&format!("{name}.weight"))?, eps, zc_raw: None })
}

pub(super) fn validate_moe_layer_catalog(
    catalog: &ShardCatalog,
    lp: &str,
    names: &[String],
    n_experts: usize,
    hidden: usize,
) -> Result<()> {
    let gate_name = format!("{lp}mlp.gate.weight");
    let gate = catalog.get(&gate_name).ok_or_else(|| Error::Format(format!("wsp prelude: missing MoE router {gate_name:?}")))?;
    if gate.info.shape != [n_experts, hidden] {
        return Err(Error::Format(format!(
            "wsp prelude: MoE router {gate_name:?} shape {:?} mismatches n_routed_experts={n_experts} hidden={hidden}",
            gate.info.shape
        )));
    }
    if let Some(bias) = catalog.get(&format!("{lp}mlp.gate.e_score_correction_bias"))
        && bias.info.shape != [n_experts]
    {
        return Err(Error::Format(format!(
            "wsp prelude: {lp}mlp.gate.e_score_correction_bias shape {:?} != [{n_experts}]",
            bias.info.shape
        )));
    }
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let stacked = format!("{lp}mlp.experts.{proj}.weight");
        if let Some(st) = catalog.get(&stacked) {
            if st.info.shape.first() != Some(&n_experts) {
                return Err(Error::Format(format!(
                    "wsp prelude: stacked expert {stacked:?} shape {:?} mismatches n_routed_experts={n_experts}",
                    st.info.shape
                )));
            }
            continue;
        }
        let exp_prefix = format!("{lp}mlp.experts.");
        let exp_suffix = format!(".{proj}.weight");
        let avail = names.iter().filter(|n| n.starts_with(&exp_prefix) && n.ends_with(&exp_suffix)).count();
        if avail < n_experts {
            return Err(Error::Format(format!(
                "wsp prelude: {lp}mlp.experts.{proj} has {avail} checkpoint tensors < n_routed_experts={n_experts}"
            )));
        }
        for e in 0..n_experts {
            let wn = format!("{exp_prefix}{e}{exp_suffix}");
            if !catalog.contains(&wn) {
                return Err(Error::Format(format!("wsp prelude: missing expert tensor {wn:?}")));
            }
        }
    }
    Ok(())
}

fn load_expert_stack(
    lease: &RingLease,
    lp: &str,
    proj: &str,
    n_experts: usize,
    device: Device,
) -> Result<Experts> {
    if n_experts == 0 {
        return Err(Error::Format(format!("wsp prelude: {lp}.{proj} n_experts must be >= 1")));
    }
    let stacked = format!("{lp}.mlp.experts.{proj}.weight");
    if lease.contains(&stacked) {
        let w = lease.array(&stacked)?;
        if w.shape().first() != Some(&n_experts) {
            return Err(Error::Format(format!(
                "wsp prelude: stacked expert {stacked:?} shape {:?} mismatches n_experts={n_experts}",
                w.shape()
            )));
        }
        return Ok(Experts::Dense { w });
    }
    let first = format!("{lp}.mlp.experts.0.{proj}.weight");
    let first_info = lease.info(&first).ok_or_else(|| Error::Format(format!("wsp prelude: missing expert tensor {first:?}")))?;
    let (out_f, in_f) = match first_info.shape.as_slice() {
        &[o, i] if o > 0 && i > 0 => (o, i),
        other => return Err(Error::Format(format!("wsp prelude: expert {first:?} expected non-empty 2-D shape, got {other:?}"))),
    };
    let expected_w_bytes = out_f.checked_mul(in_f)
        .ok_or_else(|| Error::Format(format!("wsp prelude: expert {first:?} shape overflows usize")))?;
    let total_elems = n_experts.checked_mul(expected_w_bytes)
        .ok_or_else(|| Error::Format(format!("wsp prelude: stacked expert {lp}.{proj} size overflows usize")))?;
    for e in 0..n_experts {
        let wn = format!("{lp}.mlp.experts.{e}.{proj}.weight");
        let w_info = lease.info(&wn).ok_or_else(|| Error::Format(format!("wsp prelude: missing expert tensor {wn:?}")))?;
        if w_info.dtype != first_info.dtype || w_info.shape != [out_f, in_f] {
            return Err(Error::Format(format!(
                "wsp prelude: expert {wn:?} dtype/shape ({}, {:?}) mismatches expected ({}, [{out_f}, {in_f}])",
                w_info.dtype, w_info.shape, first_info.dtype
            )));
        }
    }

    if first_info.dtype == "F8_E4M3" {
        const COLS_PER_BLK: usize = 32;
        if !in_f.is_multiple_of(COLS_PER_BLK) {
            return Err(Error::Format(format!("wsp prelude: MXFP8 {first:?} in_f={in_f} not divisible by 32")));
        }
        let sb_cols = in_f / COLS_PER_BLK;
        let mut all_bf16 = Vec::new();
        all_bf16.try_reserve_exact(total_elems).map_err(|e| {
            Error::Format(format!("wsp prelude: cannot reserve {total_elems} BF16 elements for {lp}.{proj}: {e}"))
        })?;
        for e in 0..n_experts {
            let wn = format!("{lp}.mlp.experts.{e}.{proj}.weight");
            let sn = format!("{lp}.mlp.experts.{e}.{proj}.weight_scale_inv");
            let s_info = lease.info(&sn).ok_or_else(|| Error::Format(format!("wsp prelude: missing MXFP8 scale {sn:?}")))?;
            if !matches!(s_info.dtype.as_str(), "F8_E8M0" | "U8") {
                return Err(Error::Unsupported(format!("wsp prelude: MXFP8 scale {sn:?} unsupported dtype {}", s_info.dtype)));
            }
            let row_div = if s_info.shape == [out_f, sb_cols] {
                1usize
            } else if out_f.is_multiple_of(32) && s_info.shape == [out_f / 32, sb_cols] {
                32usize
            } else {
                return Err(Error::Format(format!("wsp prelude: MXFP8 scale {sn:?} unexpected shape {:?}", s_info.shape)));
            };
            let expected_s_bytes = (out_f / row_div).checked_mul(sb_cols)
                .ok_or_else(|| Error::Format(format!("wsp prelude: MXFP8 scale {sn:?} size overflow")))?;
            let w_raw = lease.raw_bytes(&wn)?;
            let s_raw = lease.raw_bytes(&sn)?;
            if w_raw.len() != expected_w_bytes {
                return Err(Error::Format(format!("wsp prelude: expert {wn:?} byte length {} != expected {expected_w_bytes}", w_raw.len())));
            }
            if s_raw.len() != expected_s_bytes {
                return Err(Error::Format(format!("wsp prelude: MXFP8 scale {sn:?} byte length {} != expected {expected_s_bytes}", s_raw.len())));
            }
            if s_raw.contains(&0xff) {
                return Err(Error::Format(format!("glm_loop hf: {sn:?} contains UE8M0 NaN scale 0xff")));
            }
            for r in 0..out_f {
                let w_row = &w_raw[r * in_f..(r + 1) * in_f];
                let s_row = &s_raw[(r / row_div) * sb_cols..(r / row_div + 1) * sb_cols];
                for (blk, &eb) in s_row.iter().enumerate() {
                    let base = blk * COLS_PER_BLK;
                    for &q in &w_row[base..base + COLS_PER_BLK] {
                        let v = mxfp8_dequant(q, eb);
                        if !v.is_finite() {
                            return Err(Error::Unsupported(format!("tensor {wn:?} non-finite MXFP8 element")));
                        }
                        all_bf16.push(reference::fp::f32_to_bf16(v));
                    }
                }
            }
        }
        return Ok(Experts::Dense {
            w: Array::from_bits16(&all_bf16, &[n_experts, out_f, in_f], Dtype::BF16, device)?,
        });
    }
    let mut parts = Vec::new();
    parts.try_reserve_exact(n_experts).map_err(|e| {
        Error::Format(format!("wsp prelude: cannot reserve {n_experts} expert arrays for {lp}.{proj}: {e}"))
    })?;
    for e in 0..n_experts {
        let wn = format!("{lp}.mlp.experts.{e}.{proj}.weight");
        parts.push(lease.array(&wn)?.try_reshape(&[1, out_f, in_f])?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let stacked_arr = Array::try_concatenate(&refs, 0)?;
    crate::eval(&[&stacked_arr])?;
    Ok(Experts::Dense { w: stacked_arr })
}

pub(super) fn load_glm_loop_dsa(
    lease: &RingLease,
    lp: &str,
    layer_idx: usize,
    cfg: &GlmLoopPreludeCfg,
    share_group: Option<usize>,
    require_full_indexer: bool,
) -> Result<Glm5DsaBlock> {
    let dc = &cfg.mla;
    let q_proj = if dc.q_lora_rank.is_some() {
        MlaQueryProj::LowRank {
            q_a: load_linear(lease, &format!("{lp}.self_attn.q_a_proj"))?,
            q_a_norm: load_norm(lease, &format!("{lp}.self_attn.q_a_layernorm"), cfg.rms_eps)?,
            q_b: load_linear(lease, &format!("{lp}.self_attn.q_b_proj"))?,
        }
    } else {
        MlaQueryProj::Direct(load_linear(lease, &format!("{lp}.self_attn.q_proj"))?)
    };
    let kv_a = load_linear(lease, &format!("{lp}.self_attn.kv_a_proj_with_mqa"))?;
    let kv_a_norm = load_norm(lease, &format!("{lp}.self_attn.kv_a_layernorm"), cfg.rms_eps)?;
    let (h, d_c, d_nope, d_v) = (dc.num_heads, dc.kv_lora_rank, dc.qk_nope_head_dim, dc.v_head_dim);
    let kvb_raw = lease.array(&format!("{lp}.self_attn.kv_b_proj.weight"))?;
    let kvb = kvb_raw.try_reshape(&[h, d_nope + d_v, d_c])?;
    let w_uk = kvb.try_slice(1, 0, d_nope)?.try_contiguous()?;
    let w_uv = kvb.try_slice(1, d_nope, d_nope + d_v)?.try_transpose(&[0, 2, 1])?.try_contiguous()?;
    crate::eval(&[&w_uk, &w_uv])?;
    let o_proj = load_linear(lease, &format!("{lp}.self_attn.o_proj"))?;

    let q_cand = [
        format!("{lp}.self_attn.indexer.wq_b"),
        format!("{lp}.self_attn.indexer.q_proj"),
        format!("{lp}.indexer.wq_b"),
        format!("{lp}.indexer.q_proj"),
    ];
    let indexer = if cfg.idx_heads > 0
        && let Some(iq_base) = q_cand.iter().find(|b| lease.contains(&format!("{b}.weight")))
    {
        let iq = load_linear(lease, iq_base)?;
        let q_from_q_lora = dc.q_lora_rank.is_some_and(|qr| iq.in_features() == qr && qr != cfg.hidden);
        let k_base = [
            format!("{lp}.self_attn.indexer.wk"),
            format!("{lp}.self_attn.indexer.k_proj"),
            format!("{lp}.indexer.wk"),
            format!("{lp}.indexer.k_proj"),
        ]
        .into_iter()
        .find(|b| lease.contains(&format!("{b}.weight")))
        .ok_or_else(|| Error::Format(format!("glm_loop: missing indexer k_proj at {lp}")))?;
        let kn_base = [format!("{lp}.self_attn.indexer.k_norm"), format!("{lp}.indexer.k_norm")]
            .into_iter()
            .find(|b| lease.contains(&format!("{b}.weight")) && lease.contains(&format!("{b}.bias")))
            .ok_or_else(|| {
                Error::Format(format!(
                    "glm_loop: {lp}.indexer_k_norm requires both weight and bias (biased LayerNorm)"
                ))
            })?;
        let wp_base = [
            format!("{lp}.self_attn.indexer.weights_proj"),
            format!("{lp}.self_attn.indexer.head_weights"),
            format!("{lp}.indexer.weights_proj"),
            format!("{lp}.indexer.head_weights"),
        ]
        .into_iter()
        .find(|b| lease.contains(&format!("{b}.weight")))
        .ok_or_else(|| Error::Format(format!("glm_loop: missing indexer weights_proj at {lp}")))?;
        Some(Glm5DsaIndexer {
            q_proj: iq,
            k_proj: load_linear(lease, &k_base)?,
            k_norm: Some(Glm5IdxNorm::Layer {
                weight: lease.array(&format!("{kn_base}.weight"))?.try_astype(Dtype::F32)?,
                bias: lease.array(&format!("{kn_base}.bias"))?.try_astype(Dtype::F32)?,
                eps: cfg.idx_k_norm_eps,
            }),
            head_weights: load_linear(lease, &wp_base)?,
            num_heads: cfg.idx_heads,
            head_dim: cfg.idx_head_dim,
            topk: cfg.idx_topk,
            kpool: 1,
            always_select_tail: false,
            q_from_q_lora,
            weights_scale: reference::ops::rsqrt(cfg.idx_heads as f32),
            score_scale: reference::ops::rsqrt(cfg.idx_head_dim as f32),
            hadamard: true,
            rope_dim: cfg.idx_rope_dim,
            rope_traditional: true,
            rope_at_tail: false,
        })
    } else if require_full_indexer {
        return Err(Error::Format(format!(
            "glm_loop: layer {layer_idx} declared \"full\" indexer_type but DSA indexer weights or index_n_heads are missing"
        )));
    } else {
        None
    };

    Ok(Glm5DsaBlock { q_proj, kv_a, kv_a_norm, w_uk, w_uv, o_proj, indexer, share_group })
}

pub(super) fn load_glm_loop_ffn(
    lease: &RingLease,
    lp: &str,
    layer_idx: usize,
    cfg: &GlmLoopPreludeCfg,
    device: Device,
) -> Result<FeedForward> {
    if cfg.n_experts == 0 || layer_idx < cfg.first_dense {
        let g = load_linear(lease, &format!("{lp}.mlp.gate_proj"))?;
        let u = load_linear(lease, &format!("{lp}.mlp.up_proj"))?;
        let d = load_linear(lease, &format!("{lp}.mlp.down_proj"))?;
        return Ok(FeedForward::Dense(Mlp {
            gate_up: Projections::Separate(vec![g, u]),
            down: d,
        }));
    }
    let router = load_linear(lease, &format!("{lp}.mlp.gate"))?;
    if router.out_features() != cfg.n_experts {
        return Err(Error::Format(format!(
            "wsp prelude: {lp}.mlp.gate out_features {} != n_routed_experts {}",
            router.out_features(), cfg.n_experts
        )));
    }
    let exp_probs_b = if lease.contains(&format!("{lp}.mlp.gate.e_score_correction_bias")) {
        let b = lease.array(&format!("{lp}.mlp.gate.e_score_correction_bias"))?.try_astype(Dtype::F32)?;
        if b.shape() != [cfg.n_experts] {
            return Err(Error::Format(format!(
                "wsp prelude: {lp}.mlp.gate.e_score_correction_bias shape {:?} != [{}]",
                b.shape(), cfg.n_experts
            )));
        }
        Some(b)
    } else {
        None
    };
    let shared = if lease.contains(&format!("{lp}.mlp.shared_experts.gate_proj.weight")) {
        let sg = load_linear(lease, &format!("{lp}.mlp.shared_experts.gate_proj"))?;
        let su = load_linear(lease, &format!("{lp}.mlp.shared_experts.up_proj"))?;
        let sd = load_linear(lease, &format!("{lp}.mlp.shared_experts.down_proj"))?;
        Some(SharedExpert {
            mlp: Mlp { gate_up: Projections::Separate(vec![sg, su]), down: sd },
            gate: None,
        })
    } else {
        None
    };
    let gate = load_expert_stack(lease, lp, "gate_proj", cfg.n_experts, device)?;
    let up = load_expert_stack(lease, lp, "up_proj", cfg.n_experts, device)?;
    let down = load_expert_stack(lease, lp, "down_proj", cfg.n_experts, device)?;
    Ok(FeedForward::Moe(Box::new(SparseMoe {
        router,
        gate,
        up,
        down,
        top_k: cfg.top_k,
        norm_topk_prob: cfg.norm_topk,
        sigmoid_pre_input: false,
        v3_routing: V3RoutingConfig {
            sigmoid_routing: true,
            n_group: cfg.n_group,
            topk_group: cfg.topk_group,
            routed_scaling_factor: cfg.routed_scale,
        },
        exp_probs_b,
        shared,
    })))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_streaming_glm_loop_prelude(
    opts: &CachePreludeOpts,
    spec: PreludeModelSpec,
    cfg_root: &Json,
    slot: usize,
    b: usize,
    token_ids_vec: &[u32],
    seq_lens_vec: &[u32],
    prompts_sha256: String,
    tokenizer_sha256: String,
    catalog: Arc<ShardCatalog>,
    embed_name: &str,
    prefix: &str,
) -> Result<CachePreludeReport> {
    let gcfg = parse_glm_loop_cfg(cfg_root, spec.num_layers)?;
    if slot > gcfg.loop_start {
        return Err(Error::Unsupported(format!(
            "wsp prelude: streamed glm_loop slot {slot} exceeds pre-loop boundary loop_start {}",
            gcfg.loop_start
        )));
    }
    let dc = &gcfg.mla;
    let mut plans: Vec<LayerLoadPlan> = Vec::with_capacity(slot);
    for i in 0..slot {
        let lp = format!("{prefix}layers.{i}.");
        let names: Vec<String> = catalog
            .names()
            .filter(|n| n.starts_with(&lp) && !n.ends_with(".rotary_emb.inv_freq"))
            .map(str::to_string)
            .collect();
        if names.is_empty() {
            return Err(Error::Format(format!(
                "wsp prelude: glm_loop checkpoint has no tensors for layer {i} (prefix {lp:?})"
            )));
        }
        if gcfg.n_experts > 0 && i >= gcfg.first_dense {
            validate_moe_layer_catalog(&catalog, &lp, &names, gcfg.n_experts, gcfg.hidden)?;
        }
        plans.push(catalog.plan_layer(i, &names)?);
    }
    let slot_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(1).max(1);

    let mut x = {
        let embed_w = catalog.read_array_unmapped(embed_name, opts.device)?;
        let emb = Embedding(Linear::Dense { w: embed_w, bias: None }, false);
        let h = emb
            .forward(token_ids_vec, opts.device)?
            .try_reshape(&[b, opts.seq_len, gcfg.hidden])?;
        crate::eval(&[&h])?;
        h
    };

    let (cos, sin) = crate::rope::scaled_tables(
        0,
        opts.seq_len,
        dc.qk_rope_head_dim,
        gcfg.rope_theta,
        &gcfg.rope_scaling,
        opts.seq_len as u64,
        opts.device,
    )?;

    let mut ring_cfg = StreamRingConfig::new(opts.device, slot_bytes);
    ring_cfg.skip_preflight = opts.skip_preflight;
    let mut ring = StreamRing::open(Arc::clone(&catalog), ring_cfg)?;
    let mut next_submit = 0usize;
    while next_submit < plans.len().min(2) {
        ring.submit(plans[next_submit].clone())?;
        next_submit += 1;
    }

    let mut share_cache = DsaIndexShareCache::new();
    for i in 0..slot {
        let lease = ring.acquire()?;
        let lp = format!("{prefix}layers.{i}");
        let x_next = {
            let input_norm = load_norm(&lease, &format!("{lp}.input_layernorm"), gcfg.rms_eps)?;
            let post_attn_norm =
                load_norm(&lease, &format!("{lp}.post_attention_layernorm"), gcfg.rms_eps)?;
            let dsa = load_glm_loop_dsa(&lease, &lp, i, &gcfg, gcfg.share_groups[i], gcfg.indexer_is_full[i])?;
            let mlp = load_glm_loop_ffn(&lease, &lp, i, &gcfg, opts.device)?;

            let h_in = input_norm.forward(&x)?;
            let (h, d_nope, d_r, d_c, d_v) =
                (dc.num_heads, dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
            let (q_proj_out, q_resid) = dsa.q_proj.forward_with_resid(&h_in, MatmulImpl::Exact)?;
            let q_raw = q_proj_out
                .try_reshape(&[b, opts.seq_len, h, d_nope + d_r])?
                .try_transpose(&[0, 2, 1, 3])?;
            let q_nope = q_raw.try_slice(3, 0, d_nope)?;
            let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?.try_rope(&cos, &sin, dc.rope_traditional)?;
            let q_abs = MatmulImpl::Exact.matmul(&q_nope, &dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
            let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

            let kv_raw = dsa.kv_a.forward_with(&h_in, MatmulImpl::Exact)?;
            let c_kv = dsa.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[b, 1, opts.seq_len, d_c])?;
            let k_pe = kv_raw
                .try_slice(2, d_c, d_c + d_r)?
                .try_reshape(&[b, 1, opts.seq_len, d_r])?
                .try_rope(&cos, &sin, dc.rope_traditional)?;
            let kv_active = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

            let cached_idx = dsa.share_group.and_then(|gid| share_cache.get(gid).cloned());
            let o_lat = match (cached_idx, &dsa.indexer) {
                (Some(topk_idx), _) => dsa_sparse_mla(&q_lat, &kv_active, &topk_idx, d_c, dc.attn_scale, 0, true)?,
                (None, Some(idx)) => {
                    let (ti, _, _) = idx.select_with_resid(
                        &h_in,
                        q_resid.as_ref(),
                        None,
                        0,
                        gcfg.rope_theta,
                        &gcfg.rope_scaling,
                        opts.seq_len as u64,
                        MatmulImpl::Exact,
                    )?;
                    if let Some(gid) = dsa.share_group {
                        share_cache.insert(gid, ti.clone());
                    }
                    dsa_sparse_mla(&q_lat, &kv_active, &ti, d_c, dc.attn_scale, 0, true)?
                }
                (None, None) if dsa.share_group.is_some() => {
                    return Err(Error::InvalidArgument(
                        "DSA shared layer executed before its share_group producer populated indices".into(),
                    ));
                }
                (None, None) => q_lat.try_mla_attention(&kv_active, d_c, dc.attn_scale, 0, true)?,
            };
            let o_h = MatmulImpl::Exact.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?;
            let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, opts.seq_len, h * d_v])?;
            let attn_out = dsa.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?;
            let s = x.try_binary(&attn_out, BinaryOp::Add)?;
            let ffn_out = mlp.forward_with(&post_attn_norm.forward(&s)?, MatmulImpl::Exact)?;
            let out = s.try_binary(&ffn_out, BinaryOp::Add)?;
            crate::eval(&[&out])?;
            out
        };
        x = x_next;
        ring.recycle(lease)?;
        if next_submit < plans.len() {
            ring.submit(plans[next_submit].clone())?;
            next_submit += 1;
        }
    }
    drop(ring);

    let x0 = if x.dtype() == Dtype::BF16 { x } else { x.try_astype(Dtype::BF16)? };
    crate::eval(&[&x0])?;
    let token_ids = Array::from_indices(token_ids_vec, &[b, opts.seq_len], opts.device)?;
    let seq_lens = Array::from_indices(seq_lens_vec, &[b], opts.device)?;

    let meta = PreludeMetadata {
        format: PRELUDE_FORMAT_VERSION.to_string(), w0_sha256: spec.w0_sha256, prompts_sha256,
        tokenizer_sha256, model_arch: spec.model_arch, slot, num_layers: spec.num_layers,
        hidden_size: spec.hidden_size, batch_size: b, seq_len: opts.seq_len,
        loop_swa_window: spec.loop_swa_window, exec_mode: PRELUDE_EXEC_MODE.to_string(),
        hc_mult: gcfg.hc_mult,
    };
    let bundle = PreludeBundle { meta: meta.clone(), x0, token_ids, seq_lens, x0_streams: None };
    save_prelude_atomic(&opts.out_path, &bundle, &[&opts.model_dir, &opts.prompts_path])?;
    Ok(CachePreludeReport { meta, out_path: opts.out_path.clone(), streamed_layers: slot, slot_bytes })
}
