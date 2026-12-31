//! Inkling 2 (`inkling2` / `inkling2_loop`) Hugging Face mixed-precision safetensors loader
//! (`docs/FP_CONTRACT_INKLING2.md` §8):
//! - `BF16` attention/embedding/norm/controller/router weights (`mlp.gate.weight` widened to `F32`)
//! - `F32` AttnRes / cross-pass queries and router biases
//! - `NVFP4` MoE layers repacked per-layer into `GgufFormat::NVFP4` via `GgufWeight::from_nvfp4_planes`
//! - `MXFP8` MoE layers dequantized per-layer to `BF16` `Experts::Dense`
//! - Skips `model.visual.*` and `mtp.safetensors` (confined inside canonical model dir) with stderr note

mod quant;

pub(crate) use quant::{
    HfQuantSpec, Inkling2HfLoadOptions, check_nvfp4_f32_scale, check_residency_against_limit,
    hf_expert_src_row, mxfp8_value, nvfp4_block_scale_bits, parse_hf_quant_config,
    validate_mxfp8_scale_shape,
};

use super::{
    Inkling2AttnKind, Inkling2Config, Inkling2Controller, Inkling2Extra, Inkling2Layer,
    Inkling2LoopConfig, Inkling2LoopLayer, Inkling2Moe, REL_SINK_ATTN_MAX_D, ShortConvWeight,
};
use crate::json::Json;
use crate::moe::{MAX_EXPERTS, MoeConfig, V3RoutingConfig};
use crate::nn::{
    Config, Embedding, LayerAttnLayout, Linear, LlamaModel, Projections, RmsNorm, Weights, cfg_err,
};
use crate::{Array, Device, Dtype, Error, Result};
use quant::{estimate_resident_bytes, load_hf_experts};
use std::collections::HashSet;
use std::path::Path;

const MAX_LOOP_CACHE_SLOTS: usize = 512;

/// Parse Inkling 2 / Inkling 2 Loop hyper-parameters from HF `config.json`.
/// Returns `(Config, Inkling2Config, context_length)`.
pub(crate) fn parse_inkling2_hf_config(root: &Json) -> Result<(Config, Inkling2Config, usize)> {
    let t = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
    let get_u = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
    let need_u = |k: &str| get_u(k).ok_or_else(|| cfg_err(format!("inkling2: missing integer {k}")));
    let get_f = |k: &str| t.get(k).filter(|v| !v.is_null()).and_then(Json::as_f64);
    let need_f32 = |k: &str| -> Result<f32> {
        get_f(k)
            .map(|v| v as f32)
            .ok_or_else(|| cfg_err(format!("inkling2: missing float {k}")))
    };

    if t.get("q_bias").and_then(Json::as_bool) == Some(true)
        || t.get("o_bias").and_then(Json::as_bool) == Some(true)
    {
        return Err(Error::Unsupported("inkling2 hf: q_bias/o_bias = true unsupported".into()));
    }
    if t.get("use_value_norm_no_gamma").and_then(Json::as_bool) == Some(false) {
        return Err(Error::Unsupported("inkling2 hf: use_value_norm_no_gamma = false unsupported".into()));
    }
    if t.get("attn_res_normalize_values").and_then(Json::as_bool) == Some(false) {
        return Err(Error::Unsupported("inkling2 hf: attn_res_normalize_values = false unsupported".into()));
    }
    if get_u("n_shared_experts").unwrap_or(0) > 0 {
        return Err(Error::Unsupported("inkling2 hf: n_shared_experts > 0 unsupported".into()));
    }

    let hidden_size = need_u("hidden_size")?;
    let num_layers = need_u("num_hidden_layers")?;
    let vocab_size = need_u("vocab_size")?;
    let vocab_size_unpadded = get_u("unpadded_vocab_size")
        .or_else(|| get_u("vocab_size_unpadded"))
        .unwrap_or(vocab_size);
    if vocab_size_unpadded == 0 || vocab_size_unpadded > vocab_size {
        return Err(cfg_err(format!(
            "inkling2: unpadded_vocab_size ({vocab_size_unpadded}) must be in 1..=vocab_size ({vocab_size})"
        )));
    }
    let num_heads = need_u("num_attention_heads")?;
    let num_kv_heads = need_u("num_key_value_heads")?;
    let head_dim = need_u("head_dim")?;
    if let Some(shd) = get_u("swa_head_dim")
        && shd != head_dim
    {
        return Err(Error::Unsupported(format!("inkling2 hf: swa_head_dim ({shd}) != head_dim ({head_dim})")));
    }
    if let Some(sh) = get_u("swa_num_attention_heads")
        && sh != num_heads
    {
        return Err(Error::Unsupported(format!("inkling2 hf: swa_num_attention_heads ({sh}) != {num_heads}")));
    }
    if let Some(skv) = get_u("swa_num_key_value_heads")
        && skv != num_kv_heads
    {
        return Err(Error::Unsupported(format!("inkling2 hf: swa_num_key_value_heads ({skv}) != {num_kv_heads}")));
    }
    let context_length = get_u("model_max_length")
        .or_else(|| get_u("max_position_embeddings"))
        .unwrap_or(1_048_576);
    let relative_length = need_u("d_rel")?;
    let relative_extent = need_u("rel_extent")?;
    let sliding_window = need_u("sliding_window_size")?;
    let shortconv_l_cache = need_u("sconv_kernel_size")?;
    let attn_res_block_size = need_u("n_layers_per_attn_res_block")?;
    let log_scale_floor_u = need_u("log_scaling_n_floor")?;
    let log_scale_floor =
        u32::try_from(log_scale_floor_u).map_err(|_| cfg_err("inkling2: log_scaling_n_floor exceeds u32"))?;

    let is_swa = if let Some(arr) = t.get("local_layer_ids").and_then(Json::as_array) {
        let mut pat = vec![false; num_layers];
        for v in arr {
            let id = v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x < num_layers)
                .ok_or_else(|| cfg_err("inkling2: invalid local_layer_ids entry"))?;
            pat[id] = true;
        }
        pat
    } else if let Some(arr) = t.get("sliding_window_pattern").and_then(Json::as_array) {
        arr.iter()
            .map(|v| v.as_bool().ok_or_else(|| cfg_err("inkling2: sliding_window_pattern entry not bool")))
            .collect::<Result<Vec<_>>>()?
    } else {
        return Err(cfg_err("inkling2: missing local_layer_ids"));
    };

    if num_layers == 0
        || is_swa.len() != num_layers
        || hidden_size == 0
        || head_dim == 0
        || head_dim > REL_SINK_ATTN_MAX_D
        || relative_length == 0
        || relative_extent == 0
        || sliding_window == 0
        || attn_res_block_size == 0
        || log_scale_floor == 0
        || !(2..=64).contains(&shortconv_l_cache)
        || i32::try_from(relative_extent).is_err()
        || i32::try_from(sliding_window).is_err()
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
    {
        return Err(cfg_err("inkling2: invalid dimensions, vocabulary, or layer pattern"));
    }

    let rms_norm_eps = get_f("rms_norm_eps").unwrap_or(1e-6) as f32;
    let qk_clip = need_f32("qk_l2_clip_threshold")?;
    let relative_clip = need_f32("rel_l2_clip_threshold")?;
    let situ_beta = need_f32("mlp_gate_softcap")?;
    let situ_linear_beta = need_f32("mlp_up_softcap")?;
    let route_scale = get_f("route_scale").unwrap_or(1.0) as f32;
    for (nm, val) in [
        ("rms_norm_eps", rms_norm_eps),
        ("qk_l2_clip_threshold", qk_clip),
        ("rel_l2_clip_threshold", relative_clip),
        ("mlp_gate_softcap", situ_beta),
        ("mlp_up_softcap", situ_linear_beta),
        ("route_scale", route_scale),
    ] {
        if !val.is_finite() || val <= 0.0 {
            return Err(cfg_err(format!("inkling2: {nm} ({val}) must be finite and positive")));
        }
    }
    let log_scale_alpha = need_f32("log_scaling_alpha")?;
    if !log_scale_alpha.is_finite() || log_scale_alpha < 0.0 {
        return Err(cfg_err(format!("inkling2: invalid log_scaling_alpha ({log_scale_alpha})")));
    }
    let final_logit_softcapping = get_f("final_logit_softcapping").unwrap_or(0.0) as f32;
    if !final_logit_softcapping.is_finite() || final_logit_softcapping < 0.0 {
        return Err(cfg_err(format!(
            "inkling2: final_logit_softcapping ({final_logit_softcapping}) must be finite and >= 0"
        )));
    }

    let num_experts = need_u("n_routed_experts")?;
    let num_experts_per_tok = need_u("num_experts_per_tok")?;
    let moe_intermediate_size = need_u("intermediate_size")?;
    if num_experts == 0
        || num_experts > MAX_EXPERTS
        || num_experts_per_tok == 0
        || num_experts_per_tok > num_experts
        || moe_intermediate_size == 0
    {
        return Err(cfg_err("inkling2: invalid MoE expert parameters"));
    }

    let q_dim = num_heads.checked_mul(head_dim).ok_or_else(|| cfg_err("inkling2: q_dim overflow"))?;
    let kv_dim = num_kv_heads.checked_mul(head_dim).ok_or_else(|| cfg_err("inkling2: kv_dim overflow"))?;
    let _rel_dim = num_heads.checked_mul(relative_length).ok_or_else(|| cfg_err("inkling2: rel_dim overflow"))?;
    let _two_im = moe_intermediate_size.checked_mul(2).ok_or_else(|| cfg_err("inkling2: 2*im overflow"))?;
    let two_d = hidden_size.checked_mul(2).ok_or_else(|| cfg_err("inkling2: 2*hidden_size overflow"))?;
    let _k_conv_hkv = shortconv_l_cache.checked_mul(num_kv_heads).ok_or_else(|| cfg_err("inkling2: k_conv*hkv overflow"))?;
    let _ = q_dim;
    let n_channels = kv_dim
        .checked_mul(2)
        .and_then(|a| a.checked_add(two_d))
        .ok_or_else(|| cfg_err("inkling2: sconv channel overflow"))?;
    if n_channels
        .checked_mul(shortconv_l_cache - 1)
        .is_none_or(|st| u32::try_from(st).is_err())
    {
        return Err(cfg_err("inkling2: convolution state is too large"));
    }

    let loop_cfg = if let Some(lc) = t.get("loop_config").filter(|v| !v.is_null()) {
        if lc.get("is_varloop").and_then(Json::as_bool) == Some(true) {
            return Err(Error::Unsupported("inkling2 hf: loop_config.is_varloop = true unsupported".into()));
        }
        let lc_u = |k: &str| {
            lc.get(k)
                .and_then(Json::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| cfg_err(format!("inkling2: missing loop_config.{k}")))
        };
        let (core_start, core_end, num_passes, gate_rank) = (
            lc_u("core_start")?,
            lc_u("core_end")?,
            lc_u("num_passes")?,
            lc_u("gate_rank")?,
        );
        if num_passes < 2
            || gate_rank == 0
            || core_start == 0
            || core_start >= core_end
            || core_end > num_layers
            || !core_start.is_multiple_of(attn_res_block_size)
            || !core_end.is_multiple_of(attn_res_block_size)
        {
            return Err(cfg_err(format!(
                "inkling2: invalid loop core [{core_start}, {core_end}) with block size {attn_res_block_size}, {num_passes} passes or gate rank {gate_rank}"
            )));
        }
        let n_slot = (num_passes - 1)
            .checked_mul(core_end - core_start)
            .and_then(|x| num_layers.checked_add(x))
            .ok_or_else(|| cfg_err("inkling2: cache_slots overflow"))?;
        if n_slot > MAX_LOOP_CACHE_SLOTS {
            return Err(Error::Unsupported(format!(
                "inkling2: {n_slot} cache slots exceed maximum {MAX_LOOP_CACHE_SLOTS}"
            )));
        }
        Some(Inkling2LoopConfig { core_start, core_end, num_passes, gate_rank })
    } else {
        None
    };

    let tie = t
        .get("tie_word_embeddings")
        .or_else(|| root.get("tie_word_embeddings"))
        .and_then(Json::as_bool);
    let config = Config {
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size: moe_intermediate_size,
        vocab_size,
        rms_norm_eps,
        rope_theta: 0.0,
        rope_scaling: crate::rope::Scaling::None,
        tie_word_embeddings: tie,
        quantization: None,
        moe: Some(MoeConfig {
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_intermediate_size: None,
            norm_topk_prob: false,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig::default(),
        }),
        hybrid: None,
        language_model_prefix: true,
        layer_attn: Some(vec![
            LayerAttnLayout {
                head_dim,
                num_kv_heads,
                has_k_proj: true,
                has_v_proj: true,
                has_attn_gate: true,
                intermediate_size: None,
            };
            num_layers
        ]),
        attn_temp_scale: None,
        sliding_window: None,
    };
    let ic = Inkling2Config {
        vocab_size_unpadded,
        is_swa,
        sliding_window,
        relative_length,
        relative_extent,
        qk_clip,
        relative_clip,
        log_scale_floor,
        log_scale_alpha,
        shortconv_l_cache,
        attn_res_block_size,
        situ_beta,
        situ_linear_beta,
        route_scale,
        final_logit_softcapping,
        loop_cfg,
    };
    Ok((config, ic, context_length))
}

/// Pin optional `mtp.safetensors` inside canonical `dir` and emit a stderr skip note if present.
pub(crate) fn check_mtp_confinement(dir: &Path) -> Result<()> {
    let mtp = dir.join("mtp.safetensors");
    if std::fs::symlink_metadata(&mtp).is_ok() {
        let dir_canon = std::fs::canonicalize(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        let mtp_canon = std::fs::canonicalize(&mtp).map_err(|_| {
            Error::Format("weight_map file name \"mtp.safetensors\" contains forbidden path traversal".into())
        })?;
        if !mtp_canon.starts_with(&dir_canon) {
            return Err(Error::Format(
                "weight_map file name \"mtp.safetensors\" contains forbidden path traversal".into(),
            ));
        }
        eprintln!("inkling2 hf: note: skipping mtp.safetensors (MTP drafter not loaded in this build)");
    }
    Ok(())
}

/// Load a Hugging Face Inkling 2 / Inkling 2 Loop checkpoint from `dir` and `w`.
pub(crate) fn load(dir: &Path, root: &Json, w: &Weights, device: Device) -> Result<LlamaModel> {
    load_with_options(dir, root, w, device, &Inkling2HfLoadOptions::default())
}

/// Parameterized entry point allowing selective per-layer `down_exps` `BF16` upcast.
pub(crate) fn load_with_options(
    dir: &Path,
    root: &Json,
    w: &Weights,
    device: Device,
    opts: &Inkling2HfLoadOptions,
) -> Result<LlamaModel> {
    let (config, ic, _) = parse_inkling2_hf_config(root)?;
    check_mtp_confinement(dir)?;
    let quant_map = parse_hf_quant_config(dir)?;

    let visual_count = w.names().filter(|n| n.starts_with("model.visual.")).count();
    if visual_count > 0 {
        eprintln!("inkling2 hf: note: skipping {visual_count} model.visual.* vision tower tensors");
    }
    let has_quant = quant_map.values().any(|&s| matches!(s, HfQuantSpec::Nvfp4 | HfQuantSpec::Mxfp8))
        || w.names().any(|n| {
            !n.starts_with("model.visual.")
                && !n.starts_with("mtp.")
                && w.file_entry(n).is_some_and(|e| matches!(e.dtype.as_str(), "U8" | "F8_E4M3"))
        });
    let has_skipped = visual_count > 0 || w.names().any(|n| n.starts_with("mtp."));
    let detach_floats = has_quant || has_skipped;

    let embed_name = crate::nn::shortest_tensor_name(w.names().filter(|n| {
        !n.starts_with("model.visual.") && !n.starts_with("mtp.") && n.ends_with("embed.weight")
    }))
        .ok_or_else(|| Error::Format("inkling2 hf: missing embed.weight tensor".into()))?
        .to_string();
    let prefix = embed_name.trim_end_matches("embed.weight").to_string();

    if device == Device::Gpu {
        let est = estimate_resident_bytes(w, &config, &prefix, &quant_map, opts);
        let facts = crate::preflight::probe();
        check_residency_against_limit(est, facts.effective_wired_limit())?;
    }

    let mut seen: HashSet<String> = HashSet::with_capacity(w.names().count());
    let moe_cfg = config.moe.as_ref().ok_or_else(|| Error::Internal("missing MoE config".into()))?;
    let (d, h, hkv, hd) = (config.hidden_size, config.num_heads, config.num_kv_heads, config.head_dim);
    let q_dim = h.checked_mul(hd).ok_or_else(|| cfg_err("inkling2: q_dim overflow"))?;
    let kv_dim = hkv.checked_mul(hd).ok_or_else(|| cfg_err("inkling2: kv_dim overflow"))?;
    let rel_dim = h.checked_mul(ic.relative_length).ok_or_else(|| cfg_err("inkling2: rel_dim overflow"))?;
    let k_conv = ic.shortconv_l_cache;
    let k_conv_hkv = k_conv.checked_mul(hkv).ok_or_else(|| cfg_err("inkling2: k_conv*hkv overflow"))?;
    let (n_exp, im) = (moe_cfg.num_experts, moe_cfg.moe_intermediate_size);
    let two_im = im.checked_mul(2).ok_or_else(|| cfg_err("inkling2: 2*im overflow"))?;
    let two_d = d.checked_mul(2).ok_or_else(|| cfg_err("inkling2: 2*d overflow"))?;

    let embed_raw = load_float_array(w, &mut seen, &embed_name, &[config.vocab_size, d])?;
    let act = embed_raw.dtype();
    let embed_arr = detach_array(embed_raw, detach_floats)?;
    let tok_norm = load_norm(w, &mut seen, &format!("{prefix}embed_norm.weight"), d, config.rms_norm_eps, detach_floats)?;
    let output_norm = load_norm(w, &mut seen, &format!("{prefix}norm.weight"), d, config.rms_norm_eps, detach_floats)?;
    let output_res_query = load_query(w, &mut seen, &format!("{prefix}attn_res.output_query"), 1, d, detach_floats)?;
    let unembed_name = format!("{prefix}unembed.weight");
    let lm_head = if w.contains(&unembed_name) {
        Some(load_linear(w, &mut seen, &unembed_name, config.vocab_size, d, act, false, detach_floats)?)
    } else {
        None
    };

    let mut phys_layers = Vec::with_capacity(config.num_layers);
    for i in 0..config.num_layers {
        let lp = format!("{prefix}layers.{i}");
        let is_swa = ic.is_swa[i];
        let e_layer = if is_swa { ic.sliding_window } else { ic.relative_extent };

        let wq = load_linear(w, &mut seen, &format!("{lp}.attn.wq_du.weight"), q_dim, d, act, false, detach_floats)?;
        let wk = load_linear(w, &mut seen, &format!("{lp}.attn.wk_dv.weight"), kv_dim, d, act, false, detach_floats)?;
        let wv = load_linear(w, &mut seen, &format!("{lp}.attn.wv_dv.weight"), kv_dim, d, act, false, detach_floats)?;
        let wo = load_linear(w, &mut seen, &format!("{lp}.attn.wo_ud.weight"), d, q_dim, act, false, detach_floats)?;
        let wgate = load_linear(w, &mut seen, &format!("{lp}.attn.gate_attn.weight"), q_dim, d, act, false, detach_floats)?;
        let wrel = load_linear(w, &mut seen, &format!("{lp}.attn.wr_du.weight"), rel_dim, d, act, false, detach_floats)?;
        let wsink = load_linear(w, &mut seen, &format!("{lp}.attn.attn_sink_proj.weight"), h, d, act, false, detach_floats)?;

        let q_clip = detach_array(load_float_array(w, &mut seen, &format!("{lp}.attn.q_l2_clip.scale"), &[h, hd])?.try_astype(Dtype::F32)?, detach_floats)?;
        let rel_clip = detach_array(load_float_array(w, &mut seen, &format!("{lp}.attn.rel_l2_clip.scale"), &[h, ic.relative_length])?.try_astype(Dtype::F32)?, detach_floats)?;
        let rel_raw = load_float_array(w, &mut seen, &format!("{lp}.attn.rel_logits_proj.proj"), &[ic.relative_length, e_layer])?
            .try_astype(Dtype::F32)?
            .try_transpose(&[1, 0])?;
        let zero_row = Array::scalar(0.0, device)?.try_broadcast_to(&[1, ic.relative_length])?;
        let rel_bias_padded = Array::try_concatenate(&[&rel_raw, &zero_row], 0)?.try_contiguous()?;

        let (kind, k_conv_w, v_conv_w) = if is_swa {
            let norm = load_norm(w, &mut seen, &format!("{lp}.attn_norm.weight"), d, config.rms_norm_eps, detach_floats)?;
            let kc = load_sconv_direct(w, &mut seen, &format!("{lp}.attn.k_sconv.weight"), kv_dim, k_conv, detach_floats)?;
            let vc = load_sconv_direct(w, &mut seen, &format!("{lp}.attn.v_sconv.weight"), kv_dim, k_conv, detach_floats)?;
            (Inkling2AttnKind::Swa { norm }, kc, vc)
        } else {
            let q_norm = load_norm(w, &mut seen, &format!("{lp}.q_input_norm.weight"), d, config.rms_norm_eps, detach_floats)?;
            let k_norm = load_norm(w, &mut seen, &format!("{lp}.k_input_norm.weight"), d, config.rms_norm_eps, detach_floats)?;
            let v_norm = load_norm(w, &mut seen, &format!("{lp}.v_input_norm.weight"), d, config.rms_norm_eps, detach_floats)?;
            let k_conv_proj = load_linear(w, &mut seen, &format!("{lp}.attn.k_sconv.weight_proj"), k_conv_hkv, d, act, false, detach_floats)?;
            let v_conv_proj = load_linear(w, &mut seen, &format!("{lp}.attn.v_sconv.weight_proj"), k_conv_hkv, d, act, false, detach_floats)?;
            let kc = load_sconv_static_rev(w, &mut seen, &format!("{lp}.attn.k_sconv.static_w"), kv_dim, k_conv, device)?;
            let vc = load_sconv_static_rev(w, &mut seen, &format!("{lp}.attn.v_sconv.static_w"), kv_dim, k_conv, device)?;
            (Inkling2AttnKind::Global { q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj }, kc, vc)
        };
        let attn_post_conv = load_sconv_direct(w, &mut seen, &format!("{lp}.attn_sconv.weight"), d, k_conv, detach_floats)?;
        let ffn_post_conv = load_sconv_direct(w, &mut seen, &format!("{lp}.mlp_sconv.weight"), d, k_conv, detach_floats)?;

        let attn_res_query = if i > 0 {
            let q_cnt = if is_swa { 1 } else { 3 };
            Some(load_query(w, &mut seen, &format!("{prefix}attn_res.attn_queries.{}", i - 1), q_cnt, d, detach_floats)?)
        } else {
            None
        };
        let ffn_res_query = load_query(w, &mut seen, &format!("{prefix}attn_res.mlp_queries.{i}"), 1, d, detach_floats)?;
        let ffn_norm = load_norm(w, &mut seen, &format!("{lp}.mlp_norm.weight"), d, config.rms_norm_eps, detach_floats)?;
        let router = load_linear(w, &mut seen, &format!("{lp}.mlp.gate.weight"), n_exp, d, act, true, detach_floats)?;
        let bias_name = format!("{lp}.mlp.gate.bias");
        let exp_probs_b = if w.contains(&bias_name) {
            Some(detach_array(load_float_array(w, &mut seen, &bias_name, &[n_exp])?.try_astype(Dtype::F32)?, detach_floats)?)
        } else {
            None
        };

        let gate_up = load_hf_experts(w, &mut seen, &format!("{lp}.mlp.experts.w13_weight"), n_exp, two_im, d, true, false, &quant_map, act, detach_floats, device)?;
        let upcast_down = opts.upcast_down_layers.contains(&i);
        let down = load_hf_experts(w, &mut seen, &format!("{lp}.mlp.experts.w2_weight"), n_exp, d, im, false, upcast_down, &quant_map, act, detach_floats, device)?;

        phys_layers.push(Inkling2Layer {
            kind,
            q_rel_sink_gate: Projections::new(vec![wq, wrel, wsink, wgate])?,
            k_proj: wk,
            v_proj: wv,
            o_proj: wo,
            q_clip,
            rel_clip,
            rel_bias_padded,
            k_conv: k_conv_w,
            v_conv: v_conv_w,
            attn_post_conv,
            ffn_post_conv,
            attn_res_query,
            ffn_res_query,
            ffn_norm,
            moe: Inkling2Moe {
                router,
                exp_probs_b,
                gate_up,
                down,
                top_k: moe_cfg.num_experts_per_tok,
                intermediate_size: im,
                situ_beta: ic.situ_beta,
                situ_linear_beta: ic.situ_linear_beta,
                route_scale: ic.route_scale,
            },
        });
    }

    let mut loop_layers = Vec::new();
    if let Some(lc) = &ic.loop_cfg {
        let core_len = lc.core_end - lc.core_start;
        let q_main = load_float_array(w, &mut seen, &format!("{prefix}middle_cycle_cross_pass_queries"), &[2 * core_len, d])?.try_astype(Dtype::F32)?;
        let q_kv = load_float_array(w, &mut seen, &format!("{prefix}middle_cycle_cross_pass_kv_queries"), &[2 * core_len, d])?.try_astype(Dtype::F32)?;
        loop_layers.reserve(core_len);
        for idx in 0..core_len {
            let ip = lc.core_start + idx;
            let row_q = q_main.try_slice(0, 2 * idx, 2 * idx + 1)?;
            let row_k = q_kv.try_slice(0, 2 * idx, 2 * idx + 1)?;
            let row_v = q_kv.try_slice(0, 2 * idx + 1, 2 * idx + 2)?;
            let row_f = q_main.try_slice(0, 2 * idx + 1, 2 * idx + 2)?;
            let msg_query = Array::try_concatenate(&[&row_q, &row_k, &row_v, &row_f], 0)?.try_contiguous()?;
            let mut ctrls_vec = Vec::with_capacity(4);
            for hnm in ["attn", "k", "v", "mlp"] {
                let cp = format!("{prefix}layers.{ip}.controllers.{hnm}");
                let down = load_linear(w, &mut seen, &format!("{cp}.down_weight"), lc.gate_rank, two_d, act, false, detach_floats)?;
                let gain = load_linear(w, &mut seen, &format!("{cp}.gain_weight"), d, lc.gate_rank, act, false, detach_floats)?;
                let forget = load_linear(w, &mut seen, &format!("{cp}.forget_weight"), d, lc.gate_rank, act, false, detach_floats)?;
                ctrls_vec.push(Inkling2Controller { down, gain_forget: Projections::new(vec![gain, forget])? });
            }
            let [cq, ck, cv, cf] = ctrls_vec.try_into().map_err(|_| Error::Internal("4 loop controllers".into()))?;
            loop_layers.push(Inkling2LoopLayer { msg_query, ctrls: [cq, ck, cv, cf] });
        }
    }

    let mut all_names: Vec<&str> = w.names().collect();
    all_names.sort_unstable();
    for name in all_names {
        if !seen.contains(name) && !name.starts_with("model.visual.") && !name.starts_with("mtp.") {
            let dtype = w.file_entry(name).map_or("unknown", |t| t.dtype.as_str());
            return Err(Error::Unsupported(format!("inkling2 hf: unexpected tensor \"{name}\" ({dtype:?})")));
        }
    }

    let unit_d = Array::from_slice(&vec![1.0f32; d], &[d], device)?;
    let unit_hd = Array::from_slice(&vec![1.0f32; hd], &[hd], device)?;
    let model = LlamaModel {
        config,
        embed: Embedding::device(Linear::Dense { w: embed_arr, bias: None }, false),
        layers: Vec::new(),
        norm: output_norm,
        lm_head,
        device,
        adapter: None,
        attn_impl: crate::AttnImpl::Exact,
        matmul_impl: crate::MatmulImpl::Exact,
        exec_mode: crate::ExecMode::Exact,
        install_in_progress: false,
        steer: None,
        decoder_prefix: prefix,
        lm_head_prefix: String::from("model.llm.unembed"),
        qwen4: None,
        llama4: None,
        inkling2: Some(Box::new(Inkling2Extra {
            config: ic,
            tok_norm,
            unit_d,
            unit_hd,
            output_res_query,
            layers: phys_layers,
            loop_layers,
        })),
        muse: None,
        gemma4: None,
        deepseek2: None,
        glm5: None,
        gpt_oss: None,
        nanbeige: None,
        nemotron_h: None,
        nemochonk: None,
        deepseek41: None,
        media: None,
        sampling_arch: None,
        source_dir: None,
        max_position_embeddings: None,
        pooling_type: None,
        w0_identity: None,
        wsp_mutated: false,
        wsp_patch_digest: None,
        wsp_edit_epoch: 0,
        f32_residual: false,
        checkpoint_every: 0,
        checkpoint_mask: None,
        sac_enabled: false,
        sac_family: None,
    };
    let mut held = crate::lora::base_arrays(&model);
    if let Some(ik) = &model.inkling2 {
        held.push(ik.unit_d.clone());
        held.push(ik.unit_hd.clone());
    }
    let refs: Vec<&Array> = held.iter().collect();
    crate::eval(&refs)?;
    Ok(model)
}

/// Mirror `gguf/inkling2.rs:217-228`: copy file-mapped float views into owned pooled storage so
/// dropping `Weights` releases the raw mapped Metal windows (containing NVFP4/MXFP8/visual bytes).
pub(super) fn detach_array(a: Array, detach: bool) -> Result<Array> {
    if !detach {
        return Ok(a);
    }
    let mut root = a.clone();
    while let Some((crate::array::Prim::View, mut ins)) = root.pending() {
        let Some(src) = ins.pop() else { break };
        root = src;
    }
    if root.storage().is_some() { a.try_copy() } else { Ok(a) }
}

pub(super) fn load_float_array(w: &Weights, seen: &mut HashSet<String>, name: &str, want: &[usize]) -> Result<Array> {
    let a = w.get(name)?;
    if !a.dtype().is_float() {
        return Err(Error::Format(format!("inkling2 hf: {name:?} expected float dtype, got {:?}", a.dtype())));
    }
    if a.shape() != want {
        return Err(Error::Format(format!("inkling2 hf: {name:?} has shape {:?}, expected {want:?}", a.shape())));
    }
    seen.insert(name.to_string());
    Ok(a)
}

fn load_norm(w: &Weights, seen: &mut HashSet<String>, name: &str, d: usize, eps: f32, detach: bool) -> Result<RmsNorm> {
    let weight = detach_array(load_float_array(w, seen, name, &[d])?.try_astype(Dtype::F32)?, detach)?;
    Ok(RmsNorm { weight, eps, zc_raw: None })
}

fn load_query(w: &Weights, seen: &mut HashSet<String>, name: &str, q_cnt: usize, d: usize, detach: bool) -> Result<Array> {
    let a = w.get(name)?;
    if !a.dtype().is_float() {
        return Err(Error::Format(format!("inkling2 hf: query {name:?} expected float, got {:?}", a.dtype())));
    }
    let ok = (q_cnt == 1 && (a.shape() == [d] || a.shape() == [1, d])) || a.shape() == [q_cnt, d];
    if !ok {
        return Err(Error::Format(format!("inkling2 hf: query {name:?} has shape {:?}, expected [{q_cnt}, {d}]", a.shape())));
    }
    seen.insert(name.to_string());
    detach_array(a.try_astype(Dtype::F32)?.try_reshape(&[q_cnt, d])?.try_contiguous()?, detach)
}

#[allow(clippy::too_many_arguments)]
fn load_linear(w: &Weights, seen: &mut HashSet<String>, name: &str, out_f: usize, in_f: usize, act: Dtype, keep_f32: bool, detach: bool) -> Result<Linear> {
    let mut a = load_float_array(w, seen, name, &[out_f, in_f])?;
    if keep_f32 {
        a = a.try_astype(Dtype::F32)?;
    } else if a.dtype() != act {
        a = a.try_astype(act)?;
    }
    Ok(Linear::Dense { w: detach_array(a, detach)?, bias: None })
}

fn load_sconv_direct(w: &Weights, seen: &mut HashSet<String>, name: &str, ch: usize, k_conv: usize, detach: bool) -> Result<ShortConvWeight> {
    let a = w.get(name)?;
    if !a.dtype().is_float() {
        return Err(Error::Format(format!("inkling2 hf: shortconv {name:?} expected float, got {:?}", a.dtype())));
    }
    let flat = if a.shape() == [ch, 1, k_conv] {
        a.try_reshape(&[ch, k_conv])?
    } else if a.shape() == [ch, k_conv] {
        a
    } else {
        return Err(Error::Format(format!(
            "inkling2 hf: shortconv {name:?} has shape {:?}, expected [{ch}, 1, {k_conv}] or [{ch}, {k_conv}]",
            a.shape()
        )));
    };
    seen.insert(name.to_string());
    let mut sw = ShortConvWeight::from_weight(&flat.try_astype(Dtype::F32)?)?;
    for tap in &mut sw.taps {
        *tap = detach_array(tap.clone(), detach)?;
    }
    sw.w_kc = detach_array(sw.w_kc, detach)?;
    Ok(sw)
}

/// Global-layer `static_w` has HF shape `[K, C]` in newest-to-oldest order: transpose and reverse K.
fn load_sconv_static_rev(w: &Weights, seen: &mut HashSet<String>, name: &str, ch: usize, k_conv: usize, device: Device) -> Result<ShortConvWeight> {
    let src = load_float_array(w, seen, name, &[k_conv, ch])?.try_astype(Dtype::F32)?.to_vec()?;
    let mut out = vec![0.0f32; ch * k_conv];
    for c in 0..ch {
        for k in 0..k_conv {
            out[c * k_conv + k] = src[(k_conv - 1 - k) * ch + c];
        }
    }
    ShortConvWeight::from_weight(&Array::from_slice(&out, &[ch, k_conv], device)?)
}
