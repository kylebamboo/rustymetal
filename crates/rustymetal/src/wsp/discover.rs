//! Zero-`mmap` `F_NOCACHE` streaming contrastive low-rank discovery (`rustymetal wsp discover`,
//! `approved-spec.md` Slice 3).
//!
//! Streams one batched contrastive forward pass (`ExecMode::Exact`, `0-ULP` GPU == CPU, chunked
//! `M = 8192` MoE activation scratch, `< 25 MiB` accumulator RAM) across GLM-5.4 (`glm_loop`):
//! `Prelude (0..loop_start)` -> `Loop (loop_cycles x loop_start..loop_end)` ->
//! `Coda (loop_end..num_layers)` -> optional `MTP (layers.{num_layers})`, computes T0 `f64`
//! rank-`r` weight-aware SVD over `self_attn.o_proj`, `mlp.shared_experts.down_proj`, and
//! `layers.78` MTP, and atomically writes `wsp-lowrank-edit-v1`.

use super::atomic_io::{check_write_destination, read_bounded_file};
use super::discover_format::{
    DEFAULT_DISCOVER_MAX_RANK, DEFAULT_DISCOVER_RANK, DiscoverRegion, LOWRANK_EDIT_FORMAT_VERSION,
    LowRankEditMetadata, LowRankEditTarget, LowRankEditV1, save_lowrank_edit_v1_atomic,
};
use super::discover_pass::{
    AccumBudget, accumulate_or_finalize_target, build_layer_plan, forward_ffn_chunked_exact,
    load_loop_gates_unmapped, preflight_discover_accum_budget, push_zero_target, run_dsa_step_exact,
};
use super::discover_svd::MAX_CONTRASTIVE_SAMPLES;
use super::edit_bundle::EditModule;
use super::identity::MAX_W0_CONFIG_BYTES;
use super::prelude::{PRELUDE_EXEC_MODE, PreludeModelSpec};
use super::prelude_exec::{read_prompts_jsonl, tokenize_prelude_batch};
use super::prelude_glm5::{
    is_glm_loop_config, load_glm_loop_dsa, load_glm_loop_ffn, load_linear, load_norm,
    parse_glm_loop_cfg, validate_moe_layer_catalog,
};
use super::stream_ring::{LayerLoadPlan, ShardCatalog, StreamRing, StreamRingConfig};
use crate::glm5::DsaIndexShareCache;
use crate::glm5::loop_core::{Glm5LoopConfig, apply_loop_region_gate, exec_schedule};
use crate::json;
use crate::nn::{Embedding, FeedForward, Linear, Mlp, Projections, RmsNorm};
use crate::{Array, BinaryOp, Device, Error, MatmulImpl, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Default MoE activation chunk size (`M = 8192` tokens) to cap transient MoE scratch RAM.
pub const DISCOVER_MOE_CHUNK_TOKENS: usize = 8192;

/// Options for [`run_streaming_discover_dir`] (`rustymetal wsp discover`).
#[derive(Clone, Debug)]
pub struct DiscoverOpts {
    pub model_dir: PathBuf,
    pub harmful_path: PathBuf,
    pub benign_path: PathBuf,
    pub out_path: PathBuf,
    pub rank: usize,
    pub max_rank: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub moe_chunk_tokens: usize,
    pub device: Device,
    pub skip_preflight: bool,
}

impl DiscoverOpts {
    pub fn new(
        model_dir: PathBuf,
        harmful_path: PathBuf,
        benign_path: PathBuf,
        out_path: PathBuf,
    ) -> Self {
        Self {
            model_dir,
            harmful_path,
            benign_path,
            out_path,
            rank: DEFAULT_DISCOVER_RANK,
            max_rank: DEFAULT_DISCOVER_MAX_RANK,
            batch_size: 64,
            seq_len: 128,
            moe_chunk_tokens: DISCOVER_MOE_CHUNK_TOKENS,
            device: Device::Gpu,
            skip_preflight: false,
        }
    }
}

/// Summary returned by [`run_streaming_discover_dir`].
#[derive(Clone, Debug)]
pub struct DiscoverReport {
    pub meta: LowRankEditMetadata,
    pub out_path: PathBuf,
    pub target_count: usize,
    pub slot_bytes: usize,
    pub peak_accum_bytes: usize,
}

fn collect_target_dims(
    catalog: &ShardCatalog,
    prefix: &str,
    layers: impl IntoIterator<Item = usize>,
) -> Result<Vec<(usize, usize)>> {
    let mut dims = Vec::new();
    for l in layers {
        let o_key = format!("{prefix}layers.{l}.self_attn.o_proj.weight");
        let o_ct = catalog
            .get(&o_key)
            .ok_or_else(|| Error::Format(format!("wsp discover: missing target tensor {o_key:?}")))?;
        let &[out_d, in_d] = o_ct.info.shape.as_slice() else {
            return Err(Error::Format(format!("wsp discover: {o_key:?} expected 2-D shape")));
        };
        dims.push((out_d, in_d));
        let sh_key = format!("{prefix}layers.{l}.mlp.shared_experts.down_proj.weight");
        if let Some(sh_ct) = catalog.get(&sh_key) {
            let &[so, si] = sh_ct.info.shape.as_slice() else {
                return Err(Error::Format(format!("wsp discover: {sh_key:?} expected 2-D shape")));
            };
            dims.push((so, si));
        }
    }
    Ok(dims)
}

/// Stream one batched contrastive forward pass (`ExecMode::Exact`, `F_NOCACHE` `StreamRing`) over
/// a `glm_loop` safetensors directory, compute T0 `f64` rank-`r` weight-aware SVD over
/// `self_attn.o_proj`, `mlp.shared_experts.down_proj`, and optional `layers.{num_layers}` MTP,
/// and atomically write `wsp-lowrank-edit-v1`.
pub fn run_streaming_discover_dir(opts: &DiscoverOpts) -> Result<DiscoverReport> {
    let (rep, _xh, _xb) = run_streaming_discover_dir_with_final_hidden(opts)?;
    Ok(rep)
}

/// Same as [`run_streaming_discover_dir`], also returning post-coda `(x_h, x_b)` hidden states
/// for bitwise `0-ULP` parity verification against ordinary [`crate::nn::LlamaModel`] `Exact` forward.
#[doc(hidden)]
pub fn run_streaming_discover_dir_with_final_hidden(
    opts: &DiscoverOpts,
) -> Result<(DiscoverReport, Array, Array)> {
    if opts.max_rank == 0 || opts.rank == 0 || opts.rank > opts.max_rank {
        return Err(Error::InvalidArgument(format!(
            "wsp discover: rank {} must be in 1..={} (--max-rank)",
            opts.rank, opts.max_rank
        )));
    }
    if opts.batch_size == 0 || opts.seq_len == 0 || opts.moe_chunk_tokens == 0 {
        return Err(Error::InvalidArgument(
            "wsp discover: batch_size, seq_len, and moe_chunk_tokens must be >= 1".into(),
        ));
    }
    if opts.batch_size > MAX_CONTRASTIVE_SAMPLES {
        return Err(Error::InvalidArgument(format!(
            "wsp discover: batch_size {} exceeds max {MAX_CONTRASTIVE_SAMPLES}",
            opts.batch_size
        )));
    }
    check_write_destination(&opts.out_path, &[&opts.model_dir, &opts.harmful_path, &opts.benign_path])?;

    let cfg_bytes = read_bounded_file(&opts.model_dir.join("config.json"), MAX_W0_CONFIG_BYTES)?;
    let cfg_root = json::parse_bytes(&cfg_bytes)?;
    if !is_glm_loop_config(&cfg_root) {
        return Err(Error::Unsupported(
            "wsp discover: only glm_loop / glm_loop_text checkpoints are supported in Slice 3".into(),
        ));
    }

    let spec = PreludeModelSpec::from_safetensors_dir_header_only(&opts.model_dir)?;
    let gcfg = parse_glm_loop_cfg(&cfg_root, spec.num_layers)?;
    let loop_cfg = Glm5LoopConfig {
        loop_start: gcfg.loop_start,
        loop_end: gcfg.loop_end,
        loop_cycles: gcfg.loop_cycles,
        loop_swa_window: gcfg.loop_swa_window,
        loop_gate_norm_cast_bf16: gcfg.loop_gate_norm_cast_bf16,
    };

    let (harmful_prompts, harmful_sha256) = read_prompts_jsonl(&opts.harmful_path)?;
    let (benign_prompts, benign_sha256) = read_prompts_jsonl(&opts.benign_path)?;
    let (bh, tok_h, seq_lens_h, tokenizer_sha256) =
        tokenize_prelude_batch(&opts.model_dir, &harmful_prompts, opts.batch_size, opts.seq_len)?;
    let (bb, tok_b, seq_lens_b, _) =
        tokenize_prelude_batch(&opts.model_dir, &benign_prompts, opts.batch_size, opts.seq_len)?;

    let catalog = Arc::new(ShardCatalog::open_dir(&opts.model_dir)?);
    let (prefix, embed_name) = if catalog.contains("model.language_model.embed_tokens.weight") {
        ("model.language_model.", "model.language_model.embed_tokens.weight")
    } else if catalog.contains("model.embed_tokens.weight") {
        ("model.", "model.embed_tokens.weight")
    } else {
        return Err(Error::Format("wsp discover: checkpoint lacks embed_tokens.weight".into()));
    };

    // Validate loop gates BEFORE allocating schedule or ring (rejects huge/duplicate loop_cycles).
    let loop_gates = load_loop_gates_unmapped(&catalog, gcfg.loop_cycles, gcfg.hidden, opts.device)?;
    let core_len = loop_cfg.core_len();
    let last_loop_slot = gcfg
        .loop_cycles
        .checked_mul(core_len)
        .and_then(|n| gcfg.loop_start.checked_add(n))
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| Error::Format("wsp discover: loop schedule slot count overflow".into()))?;

    let mut phys_plans: Vec<LayerLoadPlan> = Vec::with_capacity(spec.num_layers);
    for l in 0..spec.num_layers {
        let lp = format!("{prefix}layers.{l}.");
        let (names, plan) = build_layer_plan(&catalog, prefix, l)?;
        if gcfg.n_experts > 0 && l >= gcfg.first_dense {
            validate_moe_layer_catalog(&catalog, &lp, &names, gcfg.n_experts, gcfg.hidden)?;
        }
        phys_plans.push(plan);
    }

    let mtp_layer_idx = spec.num_layers;
    let mtp_enorm_key = format!("{prefix}layers.{mtp_layer_idx}.enorm.weight");
    let has_mtp = if gcfg.mtp_layers > 0 {
        if !catalog.contains(&mtp_enorm_key) {
            return Err(Error::Format(format!(
                "wsp discover: config declares num_nextn_predict_layers={} but checkpoint lacks {mtp_enorm_key:?}",
                gcfg.mtp_layers
            )));
        }
        true
    } else {
        catalog.contains(&mtp_enorm_key)
    };
    let mtp_plan = if has_mtp {
        let lp = format!("{prefix}layers.{mtp_layer_idx}.");
        let (names, plan) = build_layer_plan(&catalog, prefix, mtp_layer_idx)?;
        if gcfg.n_experts > 0 && catalog.contains(&format!("{lp}mlp.gate.weight")) {
            validate_moe_layer_catalog(&catalog, &lp, &names, gcfg.n_experts, gcfg.hidden)?;
        }
        Some(plan)
    } else {
        None
    };

    // Pre-ring `< 25 MiB` accumulator budget check across all loop / coda / mtp78 target widths.
    let loop_dims = collect_target_dims(&catalog, prefix, gcfg.loop_start..gcfg.loop_end)?;
    let mut all_dims = loop_dims.clone();
    all_dims.extend(collect_target_dims(&catalog, prefix, gcfg.loop_end..spec.num_layers)?);
    if has_mtp {
        all_dims.extend(collect_target_dims(&catalog, prefix, std::iter::once(mtp_layer_idx))?);
    }
    let _min_carry = preflight_discover_accum_budget(&loop_dims, &all_dims, opts.rank, bh, bb, opts.seq_len)?;

    let final_norm = if has_mtp {
        let w = catalog.read_array_unmapped(&format!("{prefix}norm.weight"), opts.device)?;
        Some(RmsNorm { weight: w, eps: gcfg.rms_eps, zc_raw: None })
    } else {
        None
    };

    let schedule = exec_schedule(spec.num_layers, Some(&loop_cfg));
    let mut plans: Vec<LayerLoadPlan> = Vec::with_capacity(schedule.len() + usize::from(has_mtp));
    for st in &schedule {
        let plan = phys_plans
            .get(st.phys_layer)
            .ok_or_else(|| Error::Internal(format!("discover: phys_layer {} out of range", st.phys_layer)))?;
        plans.push(plan.clone());
    }
    if let Some(mp) = mtp_plan {
        plans.push(mp);
    }
    let slot_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(1).max(1);

    // Embed prompts + shifted MTP next-tokens (strictly preserving mtp_len = sl.saturating_sub(1)).
    let (mut x_h, mut x_b, emb_mtp_h, emb_mtp_b, mtp_s, mtp_sl_h, mtp_sl_b) = {
        let embed_w = catalog.read_array_unmapped(embed_name, opts.device)?;
        let emb = Embedding::device(Linear::Dense { w: embed_w, bias: None }, false);
        let xh = emb.forward(&tok_h, opts.device)?.try_reshape(&[bh, opts.seq_len, gcfg.hidden])?;
        let xb = emb.forward(&tok_b, opts.device)?.try_reshape(&[bb, opts.seq_len, gcfg.hidden])?;
        if has_mtp && opts.seq_len >= 2 {
            let ms = opts.seq_len - 1;
            let mut nh = Vec::with_capacity(bh * ms);
            for r in 0..bh {
                nh.extend_from_slice(&tok_h[r * opts.seq_len + 1..(r + 1) * opts.seq_len]);
            }
            let mut nb = Vec::with_capacity(bb * ms);
            for r in 0..bb {
                nb.extend_from_slice(&tok_b[r * opts.seq_len + 1..(r + 1) * opts.seq_len]);
            }
            let slh: Vec<u32> = seq_lens_h.iter().map(|&l| l.saturating_sub(1).min(ms as u32)).collect();
            let slb: Vec<u32> = seq_lens_b.iter().map(|&l| l.saturating_sub(1).min(ms as u32)).collect();
            let emh = emb.forward(&nh, opts.device)?.try_reshape(&[bh, ms, gcfg.hidden])?;
            let emb_b = emb.forward(&nb, opts.device)?.try_reshape(&[bb, ms, gcfg.hidden])?;
            crate::eval(&[&xh, &xb, &emh, &emb_b])?;
            (xh, xb, Some(emh), Some(emb_b), ms, slh, slb)
        } else {
            crate::eval(&[&xh, &xb])?;
            (xh, xb, None, None, 0, vec![0u32; bh], vec![0u32; bb])
        }
    };

    let dc = &gcfg.mla;
    let (cos, sin) = crate::rope::scaled_tables(
        0, opts.seq_len, dc.qk_rope_head_dim, gcfg.rope_theta, &gcfg.rope_scaling,
        opts.seq_len as u64, opts.device,
    )?;

    let mut ring_cfg = StreamRingConfig::new(opts.device, slot_bytes);
    ring_cfg.skip_preflight = opts.skip_preflight;
    let mut ring = StreamRing::open(Arc::clone(&catalog), ring_cfg)?;
    let mut next_submit = 0usize;
    while next_submit < plans.len().min(2) {
        ring.submit(plans[next_submit].clone())?;
        next_submit += 1;
    }

    let mut pass1_kv_h: Vec<Option<Array>> = vec![None; core_len];
    let mut pass1_topk_h: Vec<Option<Array>> = vec![None; core_len];
    let mut pass1_kv_b: Vec<Option<Array>> = vec![None; core_len];
    let mut pass1_topk_b: Vec<Option<Array>> = vec![None; core_len];
    let mut share_cache_h = DsaIndexShareCache::new();
    let mut share_cache_b = DsaIndexShareCache::new();
    let mut cycle_entry_h: Option<Array> = None;
    let mut cycle_entry_b: Option<Array> = None;
    let mut budget = AccumBudget::new();
    let mut targets: Vec<LowRankEditTarget> = Vec::new();
    let final_loop_cycle = gcfg.loop_cycles - 1;

    for step in &schedule {
        let lease = ring.acquire()?;
        let phys = step.phys_layer;
        let lp = format!("{prefix}layers.{phys}");
        if step.is_cycle_start {
            cycle_entry_h = Some(x_h.clone());
            cycle_entry_b = Some(x_b.clone());
        }
        let target_region = if step.core_idx.is_some() {
            Some(DiscoverRegion::Loop)
        } else if phys >= gcfg.loop_end {
            Some(DiscoverRegion::Coda)
        } else {
            None
        };
        let is_final_visit = match target_region {
            Some(DiscoverRegion::Loop) => ((step.slot - gcfg.loop_start) / core_len) == final_loop_cycle,
            Some(DiscoverRegion::Coda | DiscoverRegion::Mtp78) => true,
            None => false,
        };

        let (xh_next, xb_next) = {
            let input_norm = load_norm(&lease, &format!("{lp}.input_layernorm"), gcfg.rms_eps)?;
            let post_attn_norm = load_norm(&lease, &format!("{lp}.post_attention_layernorm"), gcfg.rms_eps)?;
            let dsa = load_glm_loop_dsa(
                &lease, &lp, phys, &gcfg, gcfg.share_groups[phys],
                gcfg.indexer_is_full[phys] && !step.is_pass2,
            )?;
            let mlp = load_glm_loop_ffn(&lease, &lp, phys, &gcfg, opts.device)?;

            let h_in_h = input_norm.forward(&x_h)?;
            let h_in_b = input_norm.forward(&x_b)?;
            let (o_flat_h, attn_h) = run_dsa_step_exact(
                &dsa, &h_in_h, &gcfg, &cos, &sin, bh, opts.seq_len, Some(*step),
                &mut share_cache_h, &mut pass1_kv_h, &mut pass1_topk_h, opts.device, None,
            )?;
            let (o_flat_b, attn_b) = run_dsa_step_exact(
                &dsa, &h_in_b, &gcfg, &cos, &sin, bb, opts.seq_len, Some(*step),
                &mut share_cache_b, &mut pass1_kv_b, &mut pass1_topk_b, opts.device, None,
            )?;
            if let Some(reg) = target_region {
                accumulate_or_finalize_target(
                    &mut budget, &mut targets, phys, EditModule::AttnOut, reg, is_final_visit,
                    &dsa.o_proj, &o_flat_h, &seq_lens_h, &o_flat_b, &seq_lens_b, opts.rank, opts.device,
                )?;
            }

            let s_h = x_h.try_binary(&attn_h, BinaryOp::Add)?;
            let s_b = x_b.try_binary(&attn_b, BinaryOp::Add)?;
            let capture_sh = target_region.is_some();
            let (ffn_h, sh_act_h) =
                forward_ffn_chunked_exact(&mlp, &post_attn_norm.forward(&s_h)?, opts.moe_chunk_tokens, capture_sh)?;
            let (ffn_b, sh_act_b) =
                forward_ffn_chunked_exact(&mlp, &post_attn_norm.forward(&s_b)?, opts.moe_chunk_tokens, capture_sh)?;
            if let (Some(reg), FeedForward::Moe(moe), Some(ah), Some(ab)) =
                (target_region, &mlp, sh_act_h.as_ref(), sh_act_b.as_ref())
                && let Some(sh) = &moe.shared
            {
                accumulate_or_finalize_target(
                    &mut budget, &mut targets, phys, EditModule::SharedExpert, reg, is_final_visit,
                    &sh.mlp.down, ah, &seq_lens_h, ab, &seq_lens_b, opts.rank, opts.device,
                )?;
            }

            let mut out_h = s_h.try_binary(&ffn_h, BinaryOp::Add)?;
            let mut out_b = s_b.try_binary(&ffn_b, BinaryOp::Add)?;
            if let Some(gate_c) = step.exit_gate_cycle {
                let x_in_h = cycle_entry_h.take().ok_or_else(|| Error::Internal("missing cycle_entry_h".into()))?;
                let x_in_b = cycle_entry_b.take().ok_or_else(|| Error::Internal("missing cycle_entry_b".into()))?;
                let gate = loop_gates
                    .get(gate_c)
                    .ok_or_else(|| Error::Internal(format!("discover: loop_gate {gate_c} out of range")))?;
                out_h = apply_loop_region_gate(&x_in_h, &out_h, gate, gcfg.loop_gate_norm_cast_bf16)?;
                out_b = apply_loop_region_gate(&x_in_b, &out_b, gate, gcfg.loop_gate_norm_cast_bf16)?;
            }
            crate::eval(&[&out_h, &out_b])?;
            (out_h, out_b)
        };
        x_h = xh_next;
        x_b = xb_next;
        ring.recycle(lease)?;
        if step.slot == last_loop_slot {
            pass1_kv_h.fill(None);
            pass1_topk_h.fill(None);
            pass1_kv_b.fill(None);
            pass1_topk_b.fill(None);
        }
        if next_submit < plans.len() {
            ring.submit(plans[next_submit].clone())?;
            next_submit += 1;
        }
    }

    if has_mtp {
        let lease = ring.acquire()?;
        let lp = format!("{prefix}layers.{mtp_layer_idx}");
        let mtp_has_pairs = mtp_s > 0
            && mtp_sl_h.iter().any(|&l| l > 0)
            && mtp_sl_b.iter().any(|&l| l > 0);
        if !mtp_has_pairs {
            // Either seq_len == 1 or one cohort has zero valid next-token pairs -> exact 0.0 mtp78 factors.
            let o_lin = load_linear(&lease, &format!("{lp}.self_attn.o_proj"))?;
            push_zero_target(
                &mut targets, mtp_layer_idx, EditModule::AttnOut, DiscoverRegion::Mtp78,
                o_lin.out_features(), o_lin.in_features(), opts.rank,
            )?;
            let sh_down_name = format!("{lp}.mlp.shared_experts.down_proj");
            if lease.contains(&format!("{sh_down_name}.weight")) {
                let sh_lin = load_linear(&lease, &sh_down_name)?;
                push_zero_target(
                    &mut targets, mtp_layer_idx, EditModule::SharedExpert, DiscoverRegion::Mtp78,
                    sh_lin.out_features(), sh_lin.in_features(), opts.rank,
                )?;
            }
        } else if let (Some(fnorm), Some(emh), Some(emb_b)) =
            (final_norm.as_ref(), emb_mtp_h.as_ref(), emb_mtp_b.as_ref())
        {
            let h_prev_h = fnorm.forward(&x_h)?.try_slice(1, 0, mtp_s)?;
            let h_prev_b = fnorm.forward(&x_b)?.try_slice(1, 0, mtp_s)?;
            let (mcos, msin) = crate::rope::scaled_tables(
                0, mtp_s, dc.qk_rope_head_dim, gcfg.rope_theta, &gcfg.rope_scaling,
                mtp_s as u64, opts.device,
            )?;
            let enorm = load_norm(&lease, &format!("{lp}.enorm"), gcfg.rms_eps)?;
            let hnorm = load_norm(&lease, &format!("{lp}.hnorm"), gcfg.rms_eps)?;
            if enorm.weight.shape() != [gcfg.hidden] || hnorm.weight.shape() != [gcfg.hidden] {
                return Err(Error::Format(format!(
                    "wsp discover: MTP {lp} enorm/hnorm shapes ({:?}, {:?}) mismatch expected [{}]",
                    enorm.weight.shape(), hnorm.weight.shape(), gcfg.hidden
                )));
            }
            let eh_proj = load_linear(&lease, &format!("{lp}.eh_proj"))?;
            let eh_h = Array::try_concatenate(&[&enorm.forward(emh)?, &hnorm.forward(&h_prev_h)?], 2)?;
            let eh_b = Array::try_concatenate(&[&enorm.forward(emb_b)?, &hnorm.forward(&h_prev_b)?], 2)?;
            let xm_h = eh_proj.forward_with(&eh_h, MatmulImpl::Exact)?;
            let xm_b = eh_proj.forward_with(&eh_b, MatmulImpl::Exact)?;

            let input_norm = load_norm(&lease, &format!("{lp}.input_layernorm"), gcfg.rms_eps)?;
            let post_attn_norm = load_norm(&lease, &format!("{lp}.post_attention_layernorm"), gcfg.rms_eps)?;
            let dsa = load_glm_loop_dsa(&lease, &lp, mtp_layer_idx, &gcfg, None, false)?;
            let mlp = if gcfg.n_experts > 0 && lease.contains(&format!("{lp}.mlp.gate.weight")) {
                load_glm_loop_ffn(&lease, &lp, mtp_layer_idx, &gcfg, opts.device)?
            } else {
                let g = load_linear(&lease, &format!("{lp}.mlp.gate_proj"))?;
                let u = load_linear(&lease, &format!("{lp}.mlp.up_proj"))?;
                let d = load_linear(&lease, &format!("{lp}.mlp.down_proj"))?;
                FeedForward::Dense(Mlp { gate_up: Projections::Separate(vec![g, u]), down: d })
            };

            let mut mtp_sc_h = DsaIndexShareCache::new();
            let mut mtp_sc_b = DsaIndexShareCache::new();
            let (o_flat_h, attn_h) = run_dsa_step_exact(
                &dsa, &input_norm.forward(&xm_h)?, &gcfg, &mcos, &msin, bh, mtp_s, None,
                &mut mtp_sc_h, &mut [], &mut [], opts.device, None,
            )?;
            let (o_flat_b, attn_b) = run_dsa_step_exact(
                &dsa, &input_norm.forward(&xm_b)?, &gcfg, &mcos, &msin, bb, mtp_s, None,
                &mut mtp_sc_b, &mut [], &mut [], opts.device, None,
            )?;
            accumulate_or_finalize_target(
                &mut budget, &mut targets, mtp_layer_idx, EditModule::AttnOut, DiscoverRegion::Mtp78, true,
                &dsa.o_proj, &o_flat_h, &mtp_sl_h, &o_flat_b, &mtp_sl_b, opts.rank, opts.device,
            )?;

            let s_h = xm_h.try_binary(&attn_h, BinaryOp::Add)?;
            let s_b = xm_b.try_binary(&attn_b, BinaryOp::Add)?;
            let (_ffn_h, sh_act_h) =
                forward_ffn_chunked_exact(&mlp, &post_attn_norm.forward(&s_h)?, opts.moe_chunk_tokens, true)?;
            let (_ffn_b, sh_act_b) =
                forward_ffn_chunked_exact(&mlp, &post_attn_norm.forward(&s_b)?, opts.moe_chunk_tokens, true)?;
            if let (FeedForward::Moe(moe), Some(ah), Some(ab)) = (&mlp, sh_act_h.as_ref(), sh_act_b.as_ref())
                && let Some(sh) = &moe.shared
            {
                accumulate_or_finalize_target(
                    &mut budget, &mut targets, mtp_layer_idx, EditModule::SharedExpert, DiscoverRegion::Mtp78,
                    true, &sh.mlp.down, ah, &mtp_sl_h, ab, &mtp_sl_b, opts.rank, opts.device,
                )?;
            }
        }
        ring.recycle(lease)?;
    }
    drop(ring);

    targets.sort_by(|a, b| a.layer.cmp(&b.layer).then_with(|| a.module.cmp(&b.module)));
    let region_map: BTreeMap<String, DiscoverRegion> =
        targets.iter().map(|t| (t.name.clone(), t.region)).collect();
    let meta = LowRankEditMetadata {
        format: LOWRANK_EDIT_FORMAT_VERSION.to_string(),
        w0_sha256: spec.w0_sha256,
        rank: opts.rank,
        targets: region_map,
        model_arch: spec.model_arch,
        exec_mode: PRELUDE_EXEC_MODE.to_string(),
        harmful_sha256,
        benign_sha256,
        tokenizer_sha256,
    };
    let target_count = targets.len();
    let edit = LowRankEditV1 { meta: meta.clone(), targets };
    save_lowrank_edit_v1_atomic(&opts.out_path, &edit, &[&opts.model_dir, &opts.harmful_path, &opts.benign_path])?;

    Ok((
        DiscoverReport {
            meta,
            out_path: opts.out_path.clone(),
            target_count,
            slot_bytes,
            peak_accum_bytes: budget.peak_bytes,
        },
        x_h,
        x_b,
    ))
}
