//! Streaming `hf-to-gguf` converter for GLM-5.4 (`glm_loop` / `GlmLoopForConditionalGeneration`):
//! - Parses `config.json` (unwrapping `text_config`), validates [`Glm5LoopConfig`] & `indexer_types`
//! - Skips `model.visual.*` vision tower tensors in text-only Slice 2
//! - Accepts all 6 loop gate aliases (`{ "", "model.language_model.", "model." } x { "loop_region_gate_1_{c}", "loop_damp_gates.{c}" }`)
//! - Streams unstacked routed experts (float or `MXFP8` `F8_E4M3` + `U8`/`F8_E8M0`) expert-by-expert
//!   with [`SafeTensors::release_tensor_bytes`] so peak RSS stays `O(1 expert)`.

mod io;

use super::{
    ConvertOptions, HfArch, PlannedTensor, ferr, metadata, read_json, read_json_opt,
    sampling_metadata, shard_paths, tensor_type, unsup,
};
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::glm5::loop_core::{Glm5LoopConfig, parse_loop_gate_alias};
use crate::json::Json;
use crate::safetensors::SafeTensors;
use crate::{Device, Error, Result};
use io::{ExpertRef, GlmLoopSource, TensorRef, write_source};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Whether `root` (`config.json`) describes a GLM-5.4 `glm_loop` checkpoint.
pub(super) fn is_glm_loop(root: &Json) -> bool {
    let mt = |j: &Json| {
        matches!(j.get("model_type").and_then(Json::as_str), Some("glm_loop" | "glm_loop_text"))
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

pub(super) fn is_glm_loop_dir(dir: &Path) -> Result<bool> {
    let Some(cfg) = read_json_opt(&dir.join("config.json"))? else {
        return Ok(false);
    };
    Ok(is_glm_loop(&cfg))
}

struct GlmLoopHparams {
    num_layers: usize,
    mtp_layers: usize,
    hidden: usize,
    heads: usize,
    vocab: usize,
    inter: usize,
    moe_inter: usize,
    n_experts: usize,
    top_k: usize,
    n_shared: usize,
    n_group: usize,
    topk_group: usize,
    routed_scale: f32,
    norm_topk: bool,
    first_dense: usize,
    rms_eps: f32,
    ctx: usize,
    q_lora: Option<usize>,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_dim: usize,
    rope_theta: f32,
    yarn: Option<(f32, usize, f32, f32, f32)>,
    idx_heads: usize,
    idx_head_dim: usize,
    idx_rope_dim: usize,
    idx_topk: usize,
    idx_kpool: usize,
    idx_k_norm_eps: f32,
    idx_share_mtp: bool,
    indexer_types: Option<Vec<String>>,
    hc_mult: usize,
    loop_cfg: Glm5LoopConfig,
}

fn parse_hparams(root: &Json) -> Result<GlmLoopHparams> {
    let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
    let get_u = |k: &str| cfg.get(k).filter(|v| !v.is_null()).and_then(Json::as_u64).map(|v| v as usize);
    let need_u = |k: &str| get_u(k).ok_or_else(|| ferr(format!("config.json lacks {k}")));
    let get_f = |k: &str| cfg.get(k).filter(|v| !v.is_null()).and_then(Json::as_f64);

    let num_layers = need_u("num_hidden_layers")?;
    let mtp_layers = get_u("num_nextn_predict_layers").unwrap_or(0);
    let hidden = need_u("hidden_size")?;
    let heads = need_u("num_attention_heads")?;
    let vocab = need_u("vocab_size")?;
    let inter = get_u("intermediate_size").unwrap_or(hidden);
    let n_experts = get_u("n_routed_experts").unwrap_or(0);
    let moe_inter = get_u("moe_intermediate_size").unwrap_or(inter);
    let top_k = get_u("num_experts_per_tok").unwrap_or(1);
    let n_shared = get_u("n_shared_experts").unwrap_or(0);
    let n_group = get_u("n_group").unwrap_or(1);
    let topk_group = get_u("topk_group").unwrap_or(1);
    let routed_scale = get_f("routed_scaling_factor").unwrap_or(1.0) as f32;
    let norm_topk = cfg.get("norm_topk_prob").and_then(Json::as_bool).unwrap_or(true);
    let first_dense = get_u("first_k_dense_replace").unwrap_or(0);
    let rms_eps = get_f("rms_norm_eps").unwrap_or(1e-5) as f32;
    let ctx = get_u("max_position_embeddings").unwrap_or(1_048_576);
    let q_lora = get_u("q_lora_rank").filter(|&r| r > 0);
    let kv_lora = need_u("kv_lora_rank")?;
    let qk_nope = need_u("qk_nope_head_dim")?;
    let qk_rope = need_u("qk_rope_head_dim")?;
    let v_dim = need_u("v_head_dim")?;

    let rp = cfg
        .get("rope_parameters")
        .or_else(|| cfg.get("rope_scaling"))
        .filter(|v| !v.is_null());
    let rope_theta = get_f("rope_theta")
        .or_else(|| rp.and_then(|r| r.get("rope_theta")).and_then(Json::as_f64))
        .unwrap_or(8_000_000.0) as f32;
    let yarn = if let Some(r) = rp {
        match r.get("rope_type").or_else(|| r.get("type")).and_then(Json::as_str) {
            None | Some("default") => None,
            Some("yarn") => {
                let rf = |k: &str| r.get(k).and_then(Json::as_f64);
                let factor = rf("factor").ok_or_else(|| ferr("rope_parameters lacks factor"))? as f32;
                let orig = rf("original_max_position_embeddings").unwrap_or(ctx as f64) as usize;
                let bf = rf("beta_fast").unwrap_or(32.0) as f32;
                let bs = rf("beta_slow").unwrap_or(1.0) as f32;
                let mscale = rf("mscale_all_dim").unwrap_or(0.0) as f32;
                Some((factor, orig, bf, bs, 0.1 * mscale))
            }
            Some(other) => {
                return Err(unsup(format!("glm_loop: unsupported rope_parameters.rope_type {other:?}")));
            }
        }
    } else {
        None
    };

    let idx_heads = get_u("index_n_heads").or_else(|| get_u("index_head_count")).unwrap_or(0);
    let idx_head_dim = get_u("index_head_dim").unwrap_or(128);
    let idx_rope_dim = get_u("index_rope_dim").unwrap_or(64.min(idx_head_dim));
    let idx_topk = get_u("index_topk").unwrap_or(2048);
    let idx_kpool = get_u("index_kpool").unwrap_or(1);
    if idx_kpool != 1 {
        return Err(unsup(format!("glm_loop: index_kpool must be 1, got {idx_kpool}")));
    }
    let idx_k_norm_eps = get_f("index_k_norm_eps").unwrap_or(1e-6) as f32;
    let idx_share_mtp = cfg
        .get("index_share_for_mtp_iteration")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let indexer_types = if let Some(arr) = cfg.get("indexer_types").and_then(Json::as_array) {
        let mut ss = Vec::with_capacity(arr.len());
        let mut seen_full = false;
        for (i, v) in arr.iter().enumerate() {
            let s = v.as_str().ok_or_else(|| ferr("indexer_types entry not a string"))?;
            match s {
                "full" => seen_full = true,
                "shared" if !seen_full => {
                    return Err(Error::InvalidArgument(format!(
                        "glm_loop.attention.indexer_types[{i}]: \"shared\" layer before any \"full\" producer"
                    )));
                }
                "shared" | "none" | "" | "dense" => {}
                other => return Err(ferr(format!("unknown indexer_type {other:?}"))),
            }
            ss.push(s.to_string());
        }
        if ss.len() != num_layers {
            return Err(ferr(format!("indexer_types length {} != num_hidden_layers {num_layers}", ss.len())));
        }
        Some(ss)
    } else {
        None
    };

    let hc_mult = get_u("hc_mult").unwrap_or(1);
    let loop_cycles = get_u("loop_cycles").or_else(|| get_u("num_loop_cycles")).unwrap_or(2);
    let loop_start = get_u("loop_start")
        .or_else(|| get_u("loop_region_start"))
        .unwrap_or(if num_layers == 78 { 26 } else { 0 });
    let loop_end = get_u("loop_end")
        .or_else(|| get_u("loop_region_end"))
        .unwrap_or(if num_layers == 78 { 54 } else { 0 });
    let loop_swa_window = get_u("loop_swa_window")
        .or_else(|| get_u("sliding_window"))
        .unwrap_or(128);
    let loop_gate_norm_cast_bf16 = cfg
        .get("loop_gate_norm_cast_bf16")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let loop_cfg = Glm5LoopConfig {
        loop_start,
        loop_end,
        loop_cycles,
        loop_swa_window,
        loop_gate_norm_cast_bf16,
    };
    loop_cfg.validate(num_layers, hc_mult, None)?;

    Ok(GlmLoopHparams {
        num_layers,
        mtp_layers,
        hidden,
        heads,
        vocab,
        inter,
        moe_inter,
        n_experts,
        top_k,
        n_shared,
        n_group,
        topk_group,
        routed_scale,
        norm_topk,
        first_dense,
        rms_eps,
        ctx,
        q_lora,
        kv_lora,
        qk_nope,
        qk_rope,
        v_dim,
        rope_theta,
        yarn,
        idx_heads,
        idx_head_dim,
        idx_rope_dim,
        idx_topk,
        idx_kpool,
        idx_k_norm_eps,
        idx_share_mtp,
        indexer_types,
        hc_mult,
        loop_cfg,
    })
}

fn strip_lm_prefix(name: &str) -> &str {
    name.strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name)
}

fn map_layer_direct(part: &str, is_mtp: bool) -> Option<&'static str> {
    Some(match part {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.q_a_proj.weight" => "attn_q_a.weight",
        "self_attn.q_a_layernorm.weight" => "attn_q_a_norm.weight",
        "self_attn.q_b_proj.weight" => "attn_q_b.weight",
        "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight",
        "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight",
        "self_attn.kv_b_proj.weight" => "attn_kv_b.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.indexer.wq_b.weight"
        | "self_attn.indexer.q_proj.weight"
        | "indexer.wq_b.weight"
        | "indexer.q_proj.weight" => "indexer_q.weight",
        "self_attn.indexer.wk.weight"
        | "self_attn.indexer.k_proj.weight"
        | "indexer.wk.weight"
        | "indexer.k_proj.weight" => "indexer_k.weight",
        "self_attn.indexer.k_norm.weight" | "indexer.k_norm.weight" => "indexer_k_norm.weight",
        "self_attn.indexer.k_norm.bias" | "indexer.k_norm.bias" => "indexer_k_norm.bias",
        "self_attn.indexer.weights_proj.weight"
        | "self_attn.indexer.head_weights.weight"
        | "indexer.weights_proj.weight"
        | "indexer.head_weights.weight" => "indexer_weights.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.gate.e_score_correction_bias" => "exp_probs_b.bias",
        "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight",
        "enorm.weight" if is_mtp => "nextn.enorm.weight",
        "hnorm.weight" if is_mtp => "nextn.hnorm.weight",
        "eh_proj.weight" if is_mtp => "nextn.eh_proj.weight",
        "shared_head.norm.weight" if is_mtp => "nextn.shared_head.norm.weight",
        "shared_head.head.weight" if is_mtp => "nextn.shared_head.weight",
        _ => return None,
    })
}

fn parse_unstacked_expert(part: &str) -> Option<(usize, &'static str, bool)> {
    let rest = part.strip_prefix("mlp.experts.")?;
    let (e_str, tail) = rest.split_once('.')?;
    let e = e_str.parse::<usize>().ok().filter(|&e| e_str == e.to_string())?;
    let (proj, is_scale) = match tail {
        "gate_proj.weight" => ("ffn_gate_exps.weight", false),
        "gate_proj.weight_scale_inv" => ("ffn_gate_exps.weight", true),
        "up_proj.weight" => ("ffn_up_exps.weight", false),
        "up_proj.weight_scale_inv" => ("ffn_up_exps.weight", true),
        "down_proj.weight" => ("ffn_down_exps.weight", false),
        "down_proj.weight_scale_inv" => ("ffn_down_exps.weight", true),
        _ => return None,
    };
    Some((e, proj, is_scale))
}

fn plan_tensors(
    shards: &[SafeTensors],
    hp: &GlmLoopHparams,
    opts: &ConvertOptions,
) -> Result<(Vec<PlannedTensor>, Vec<GlmLoopSource>)> {
    let total_blocks = hp.num_layers + hp.mtp_layers;
    let mut planned = Vec::new();
    let mut sources = Vec::new();
    let mut seen_gguf: HashSet<String> = HashSet::new();
    type ExpertPair = (Option<TensorRef>, Option<TensorRef>);
    let mut gate_by_cycle: BTreeMap<usize, ExpertPair> = BTreeMap::new();
    let mut experts_by_slot: BTreeMap<(usize, &'static str), BTreeMap<usize, ExpertPair>> =
        BTreeMap::new();
    let mut visual_skipped = 0usize;

    let mut push = |hf_name: String, name: String, dims: Vec<usize>, src_dtype: String, ty: GgmlType, src: GlmLoopSource| -> Result<()> {
        if !seen_gguf.insert(name.clone()) {
            return Err(ferr(format!("duplicate GGUF tensor {name:?} from {hf_name:?}")));
        }
        planned.push(PlannedTensor { hf_name, name, dims, src_dtype, ty });
        sources.push(src);
        Ok(())
    };

    for (si, st) in shards.iter().enumerate() {
        let mut infos = st.tensors().to_vec();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for t in infos {
            if t.name.starts_with("model.visual.") || t.name.starts_with("visual.") {
                visual_skipped += 1;
                continue;
            }
            if t.name.ends_with(".rotary_emb.inv_freq") {
                continue;
            }
            let tr = TensorRef { shard: si, hf_name: t.name.clone(), dtype: t.dtype.clone(), shape: t.shape.clone() };
            if let Some((c, is_w)) = parse_loop_gate_alias(&t.name) {
                let ent = gate_by_cycle.entry(c).or_insert((None, None));
                let slot = if is_w { &mut ent.0 } else { &mut ent.1 };
                if slot.is_some() {
                    return Err(ferr(format!("duplicate loop gate tensor for cycle {c}: {:?}", t.name)));
                }
                *slot = Some(tr);
                continue;
            }
            let norm = strip_lm_prefix(&t.name);
            let top = match norm {
                "embed_tokens.weight" => Some("token_embd.weight"),
                "norm.weight" => Some("output_norm.weight"),
                "lm_head.weight" => Some("output.weight"),
                _ => None,
            };
            if let Some(gg) = top {
                if !matches!(t.dtype.as_str(), "BF16" | "F16" | "F32") {
                    return Err(unsup(format!("tensor {:?} has unsupported dtype {}", t.name, t.dtype)));
                }
                let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
                let ty = tensor_type(gg, dims.len(), opts.outtype);
                push(t.name, gg.into(), dims, t.dtype, ty, GlmLoopSource::Direct(tr))?;
                continue;
            }
            let Some(rest) = norm.strip_prefix("layers.") else {
                return Err(unsup(format!("tensor {:?} has no GGUF counterpart for glm_loop", t.name)));
            };
            let Some((l_str, part)) = rest.split_once('.') else {
                return Err(unsup(format!("tensor {:?} has no GGUF counterpart for glm_loop", t.name)));
            };
            let Some(i) = l_str.parse::<usize>().ok().filter(|&i| i < total_blocks && l_str == i.to_string()) else {
                return Err(unsup(format!("tensor {:?} layer out of range ({total_blocks})", t.name)));
            };
            if let Some((e, proj, is_scale)) = parse_unstacked_expert(part) {
                if e >= hp.n_experts {
                    return Err(ferr(format!("tensor {:?} expert {e} >= n_routed_experts {}", t.name, hp.n_experts)));
                }
                let ent = experts_by_slot.entry((i, proj)).or_default().entry(e).or_insert((None, None));
                let slot = if is_scale { &mut ent.1 } else { &mut ent.0 };
                if slot.is_some() {
                    return Err(ferr(format!("duplicate expert tensor {:?}", t.name)));
                }
                *slot = Some(tr);
                continue;
            }
            let Some(gg_part) = map_layer_direct(part, i >= hp.num_layers) else {
                return Err(unsup(format!("tensor {:?} has no GGUF counterpart for glm_loop", t.name)));
            };
            if !matches!(t.dtype.as_str(), "BF16" | "F16" | "F32") {
                return Err(unsup(format!("tensor {:?} has unsupported dtype {}", t.name, t.dtype)));
            }
            let gg = format!("blk.{i}.{gg_part}");
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            let ty = tensor_type(&gg, dims.len(), opts.outtype);
            push(t.name, gg, dims, t.dtype, ty, GlmLoopSource::Direct(tr))?;
        }
    }
    if visual_skipped > 0 {
        eprintln!("hf-to-gguf: note: skipping {visual_skipped} model.visual.* vision tower tensors");
    }

    // Validate and emit loop_region_gate_1_{c}.{weight,bias}.
    for (&c, (w_opt, b_opt)) in &gate_by_cycle {
        if w_opt.is_none() || b_opt.is_none() {
            return Err(Error::Format(format!("GlmLoop: missing gate weight or bias for cycle {c}")));
        }
    }
    hp.loop_cfg.validate(hp.num_layers, hp.hc_mult, Some(gate_by_cycle.len()))?;
    for c in 0..hp.loop_cfg.loop_cycles {
        let Some((Some(wr), Some(br))) = gate_by_cycle.get(&c) else {
            return Err(Error::Format(format!("GlmLoop: missing gate weight or bias for cycle {c}")));
        };
        if wr.shape != [1, hp.hidden] {
            return Err(Error::InvalidArgument(format!(
                "GlmLoop: gate {} shape {:?}, expected [1, {}]",
                wr.hf_name, wr.shape, hp.hidden
            )));
        }
        if br.shape != [1] {
            return Err(Error::InvalidArgument(format!(
                "GlmLoop: gate {} shape {:?}, expected [1]",
                br.hf_name, br.shape
            )));
        }
        let w_ty = match wr.dtype.as_str() {
            "BF16" => GgmlType::BF16,
            "F16" => GgmlType::F16,
            "F32" => GgmlType::F32,
            other => return Err(unsup(format!("loop gate {:?} unsupported dtype {other}", wr.hf_name))),
        };
        let b_ty = match br.dtype.as_str() {
            "BF16" => GgmlType::BF16,
            "F16" => GgmlType::F16,
            "F32" => GgmlType::F32,
            other => return Err(unsup(format!("loop gate bias {:?} unsupported dtype {other}", br.hf_name))),
        };
        push(
            wr.hf_name.clone(),
            format!("loop_region_gate_1_{c}.weight"),
            vec![hp.hidden, 1],
            wr.dtype.clone(),
            w_ty,
            GlmLoopSource::Direct(wr.clone()),
        )?;
        push(
            br.hf_name.clone(),
            format!("loop_region_gate_1_{c}.bias"),
            vec![1],
            br.dtype.clone(),
            b_ty,
            GlmLoopSource::Direct(br.clone()),
        )?;
    }

    // Assemble unstacked routed experts per (layer, projection) into stacked 3-D GGUF tensors.
    for ((layer, proj), map) in experts_by_slot {
        if map.len() != hp.n_experts {
            return Err(ferr(format!(
                "blk.{layer}.{proj}: expected {} experts, found {}",
                hp.n_experts,
                map.len()
            )));
        }
        let (out_f, in_f) = if proj == "ffn_down_exps.weight" {
            (hp.hidden, hp.moe_inter)
        } else {
            (hp.moe_inter, hp.hidden)
        };
        let mut experts = Vec::with_capacity(hp.n_experts);
        let mut src_dt = String::new();
        for e in 0..hp.n_experts {
            let (w_opt, s_opt) = map
                .get(&e)
                .ok_or_else(|| ferr(format!("blk.{layer}.{proj}: missing expert {e}")))?;
            let w_ref = w_opt
                .as_ref()
                .ok_or_else(|| ferr(format!("blk.{layer}.{proj}: missing weight for expert {e}")))?
                .clone();
            if w_ref.shape != [out_f, in_f] {
                return Err(ferr(format!(
                    "tensor {:?}: shape {:?}, expected [{out_f}, {in_f}]",
                    w_ref.hf_name, w_ref.shape
                )));
            }
            if src_dt.is_empty() {
                src_dt = w_ref.dtype.clone();
            }
            let scale = if w_ref.dtype == "F8_E4M3" {
                let s_ref = s_opt
                    .as_ref()
                    .ok_or_else(|| ferr(format!("MXFP8 tensor {:?} missing weight_scale_inv", w_ref.hf_name)))?
                    .clone();
                if !matches!(s_ref.dtype.as_str(), "U8" | "F8_E8M0") || !in_f.is_multiple_of(32) {
                    return Err(ferr(format!(
                        "MXFP8 scale {:?} has invalid dtype {} or in_f {in_f}",
                        s_ref.hf_name, s_ref.dtype
                    )));
                }
                let k_blk = in_f / 32;
                let row_div = if s_ref.shape == [out_f, k_blk] {
                    1
                } else if out_f.is_multiple_of(32) && s_ref.shape == [out_f / 32, k_blk] {
                    32
                } else {
                    return Err(ferr(format!(
                        "MXFP8 scale {:?} has shape {:?}, expected [{out_f}, {k_blk}] or [{}, {k_blk}]",
                        s_ref.hf_name,
                        s_ref.shape,
                        out_f / 32
                    )));
                };
                Some((s_ref, row_div))
            } else {
                if !matches!(w_ref.dtype.as_str(), "BF16" | "F16" | "F32") {
                    return Err(unsup(format!("expert {:?} unsupported dtype {}", w_ref.hf_name, w_ref.dtype)));
                }
                if let Some(s_ref) = s_opt {
                    return Err(ferr(format!(
                        "float expert {:?} ({}) has unexpected scale tensor {:?}",
                        w_ref.hf_name, w_ref.dtype, s_ref.hf_name
                    )));
                }
                None
            };
            experts.push(ExpertRef { weight: w_ref, scale });
        }
        let gg = format!("blk.{layer}.{proj}");
        let hf_label = format!("model.layers.{layer}.{proj}");
        push(
            hf_label,
            gg,
            vec![in_f, out_f, hp.n_experts],
            src_dt,
            opts.outtype,
            GlmLoopSource::UnstackedExperts { experts, out_f, in_f },
        )?;
    }

    // Verify every planned indexer producer (main or MTP) has BOTH `indexer_k_norm.weight` and
    // `indexer_k_norm.bias` (biased LayerNorm) before streaming so conversion never writes an
    // unloadable GGUF.
    for t in &planned {
        if let Some(prefix) = t.name.strip_suffix(".indexer_q.weight") {
            let need_w = format!("{prefix}.indexer_k_norm.weight");
            let need_b = format!("{prefix}.indexer_k_norm.bias");
            let has_w = planned.iter().any(|p| p.name == need_w);
            let has_b = planned.iter().any(|p| p.name == need_b);
            if !has_w || !has_b {
                return Err(ferr(format!(
                    "glm_loop: {prefix}.indexer_k_norm requires both weight and bias (biased LayerNorm)"
                )));
            }
        }
    }

    Ok((planned, sources))
}

fn build_metadata(
    dir: &Path,
    raw_cfg: &Json,
    hp: &GlmLoopHparams,
    opts: &ConvertOptions,
    planned: &[PlannedTensor],
) -> Result<Vec<(String, Value)>> {
    let a = HfArch::GlmLoop.gguf_name();
    let k = |s: &str| format!("{a}.{s}");
    let u = |x: usize| Value::U32(x as u32);
    let total: u64 = planned.iter().map(|t| t.dims.iter().product::<usize>() as u64).sum();
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(a.into())),
        ("general.type".into(), Value::String("model".into())),
    ];
    md.extend(sampling_metadata(dir)?);
    md.extend(metadata::name_metadata(dir, raw_cfg, opts.name.as_deref(), total)?);
    md.push((k("block_count"), u(hp.num_layers + hp.mtp_layers)));
    if hp.mtp_layers > 0 {
        md.push((k("nextn_predict_layers"), u(hp.mtp_layers)));
    }
    md.push((k("context_length"), u(hp.ctx)));
    md.push((k("embedding_length"), u(hp.hidden)));
    md.push((k("feed_forward_length"), u(hp.inter)));
    md.push((k("attention.head_count"), u(hp.heads)));
    md.push((k("attention.head_count_kv"), u(1)));
    md.push((k("attention.key_length"), u(hp.kv_lora + hp.qk_rope)));
    md.push((k("attention.value_length"), u(hp.kv_lora)));
    md.push((k("attention.kv_lora_rank"), u(hp.kv_lora)));
    if let Some(q) = hp.q_lora {
        md.push((k("attention.q_lora_rank"), u(q)));
    }
    md.push((k("attention.key_length_mla"), u(hp.qk_nope + hp.qk_rope)));
    md.push((k("attention.value_length_mla"), u(hp.v_dim)));
    md.push((k("rope.dimension_count"), u(hp.qk_rope)));
    md.push((k("rope.freq_base"), Value::F32(hp.rope_theta)));
    md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(hp.rms_eps)));
    md.push((k("vocab_size"), u(hp.vocab)));
    md.push((k("hc_mult"), u(hp.hc_mult)));
    md.push((k("loop_start"), u(hp.loop_cfg.loop_start)));
    md.push((k("loop_end"), u(hp.loop_cfg.loop_end)));
    md.push((k("loop_cycles"), u(hp.loop_cfg.loop_cycles)));
    md.push((k("loop_swa_window"), u(hp.loop_cfg.loop_swa_window)));
    md.push((k("loop_gate_norm_cast_bf16"), Value::Bool(hp.loop_cfg.loop_gate_norm_cast_bf16)));
    if let Some((factor, orig, bf, bs, log_mul)) = hp.yarn {
        md.push((k("rope.scaling.type"), Value::String("yarn".into())));
        md.push((k("rope.scaling.factor"), Value::F32(factor)));
        md.push((k("rope.scaling.original_context_length"), u(orig)));
        md.push((k("rope.scaling.yarn_beta_fast"), Value::F32(bf)));
        md.push((k("rope.scaling.yarn_beta_slow"), Value::F32(bs)));
        md.push((k("rope.scaling.yarn_log_multiplier"), Value::F32(log_mul)));
    }
    if hp.idx_heads > 0 {
        md.push((k("attention.index_head_count"), u(hp.idx_heads)));
        md.push((k("attention.index_head_dim"), u(hp.idx_head_dim)));
        md.push((k("attention.index_rope_dim"), u(hp.idx_rope_dim)));
        md.push((k("attention.index_rope_traditional"), Value::Bool(true)));
        md.push((k("attention.index_rope_at_tail"), Value::Bool(false)));
        md.push((k("attention.index_k_norm_eps"), Value::F32(hp.idx_k_norm_eps)));
        md.push((k("attention.index_topk"), u(hp.idx_topk)));
        md.push((k("attention.index_kpool"), u(hp.idx_kpool)));
        md.push((k("attention.index_hadamard"), Value::Bool(true)));
        md.push((k("attention.index_score_scale"), Value::F32(reference::ops::rsqrt(hp.idx_head_dim as f32))));
        md.push((k("attention.index_weights_scale"), Value::F32(reference::ops::rsqrt(hp.idx_heads as f32))));
        md.push((k("attention.index_share_for_mtp_iteration"), Value::Bool(hp.idx_share_mtp)));
    }
    if let Some(types) = &hp.indexer_types {
        md.push((k("attention.indexer_types"), Value::Array(ArrayValue::String(types.clone()))));
    }
    if hp.n_experts > 0 {
        md.push((k("expert_count"), u(hp.n_experts)));
        md.push((k("expert_used_count"), u(hp.top_k)));
        md.push((k("expert_feed_forward_length"), u(hp.moe_inter)));
        md.push((k("expert_gating_func"), Value::U32(2)));
        md.push((k("expert_weights_scale"), Value::F32(hp.routed_scale)));
        md.push((k("expert_weights_norm"), Value::Bool(hp.norm_topk)));
        md.push((k("expert_group_count"), u(hp.n_group)));
        md.push((k("expert_group_used_count"), u(hp.topk_group)));
        md.push((k("leading_dense_block_count"), u(hp.first_dense)));
        if hp.n_shared > 0 {
            md.push((k("expert_shared_count"), u(hp.n_shared)));
        }
    }
    md.push(("general.file_type".into(), Value::U32(match opts.outtype {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        _ => 32,
    })));
    md.push(("general.quantization_version".into(), Value::U32(2)));
    if dir.join("tokenizer.json").is_file() {
        let pre = opts.pre_tokenizer.as_deref();
        md.extend(super::tokenizer::tokenizer_metadata(dir, HfArch::GlmLoop, hp.vocab, raw_cfg, pre)?);
    }
    Ok(md)
}

/// Stream a GLM-5.4 (`glm_loop`) HF safetensors directory to GGUF (`--outtype bf16|f16|f32`).
pub(super) fn convert_dir(dir: &Path, output: &Path, opts: &ConvertOptions) -> Result<Vec<PlannedTensor>> {
    if !matches!(opts.outtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        return Err(Error::InvalidArgument(format!("outtype {} (F32, F16 or BF16)", opts.outtype.name())));
    }
    let out = crate::gguf_write::ReplacingFile::create(output)?;
    let paths = shard_paths(dir)?;
    if super::input_files(dir)?.iter().any(|p| std::fs::canonicalize(p).is_ok_and(|c| c == out.target())) {
        return Err(Error::InvalidArgument(format!("output {} is one of the input files", output.display())));
    }
    let raw_cfg = read_json(&dir.join("config.json"))?;
    let hp = parse_hparams(&raw_cfg)?;
    let shards: Vec<SafeTensors> = paths
        .iter()
        .map(|p| SafeTensors::open(p, Device::Cpu))
        .collect::<Result<_>>()?;
    let (planned, sources) = plan_tensors(&shards, &hp, opts)?;
    let md = build_metadata(dir, &raw_cfg, &hp, opts, &planned)?;
    let specs: Vec<TensorSpec> = planned
        .iter()
        .map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() })
        .collect();
    out.finish(|file| {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &md, specs)?;
        for (i, (pt, src)) in planned.iter().zip(&sources).enumerate() {
            crate::gguf_write::check_interrupt()?;
            if let Some(h) = &opts.on_tensor {
                (h.0)(i);
                crate::gguf_write::check_interrupt()?;
            }
            write_source(&mut w, &shards, pt, src)?;
        }
        w.finish()?;
        Ok(())
    })?;
    Ok(planned)
}
