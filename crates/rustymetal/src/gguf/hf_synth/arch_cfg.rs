//! Architecture-specific HF `config.json`, RoPE scaling, quant metadata, and
//! `generation_config.json` builders for reverse GGUF -> HF/MLX synthesis.

use super::{
    MISTRAL4_YARN_ORIGINAL, TargetQuantMeta, YARN_DEFAULT_CONTEXT, has_tensor, header_bool,
    header_f64, header_str, json_f64, json_i64, md_err,
};
use crate::gguf::{Arch, Header, Value};
use crate::json::Json;
use crate::{Error, Result};
use std::collections::BTreeSet;

const GATING_SOFTMAX: usize = 1;
const GATING_SIGMOID: usize = 2;

pub(super) fn synthesize_rope_scaling_json(
    header: &Header,
    raw_arch: &str,
    arch: Arch,
    ctx: Option<u64>,
) -> Result<Option<Json>> {
    let k = |s: &str| format!("{raw_arch}.{s}");
    let kind = header_str(header, &k("rope.scaling.type"))?;
    let factor = header_f64(header, &k("rope.scaling.factor"))?;
    let scale_linear = header_f64(header, &k("rope.scale_linear"))?;
    if matches!(arch, Arch::Gemma4 | Arch::Lfm2 | Arch::Lfm2Moe) {
        let kind_ok = match kind {
            None | Some("none") => true,
            Some("linear") => factor.is_none_or(|f| f == 1.0),
            Some(_) => false,
        };
        if !kind_ok || scale_linear.is_some_and(|s| s != 1.0) {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: unsupported RoPE scaling on {raw_arch:?} (plain RoPE only)"
            )));
        }
        return Ok(None);
    }
    match kind {
        None | Some("none") => {
            if let Some(sl) = scale_linear
                && sl != 1.0
            {
                if sl <= 0.0 {
                    return Err(md_err(format!("{} must be > 0", k("rope.scale_linear"))));
                }
                return Ok(Some(Json::Object(vec![
                    ("factor".into(), json_f64("rope.scale_linear", sl)?),
                    ("rope_type".into(), Json::String("linear".into())),
                ])));
            }
            Ok(None)
        }
        Some("linear") => {
            let f = factor.or(scale_linear).unwrap_or(1.0);
            if f <= 0.0 {
                return Err(md_err(format!("{} must be > 0", k("rope.scaling.factor"))));
            }
            if f == 1.0 {
                return Ok(None);
            }
            Ok(Some(Json::Object(vec![
                ("factor".into(), json_f64("rope.scaling.factor", f)?),
                ("rope_type".into(), Json::String("linear".into())),
            ])))
        }
        Some("yarn") => {
            if let Some(sl) = scale_linear
                && sl != 1.0
            {
                return Err(Error::Unsupported(format!(
                    "gguf hf-synth: unsupported combined YaRN and {} = {sl}",
                    k("rope.scale_linear")
                )));
            }
            if let Some(f) = factor
                && f <= 0.0
            {
                return Err(md_err(format!("{} must be > 0, got {f}", k("rope.scaling.factor"))));
            }
            let Some(f) = factor.filter(|&v| v > 1.0) else {
                return Ok(None);
            };
            let orig_meta =
                header.get_usize(&k("rope.scaling.original_context_length"))?.map(|x| x as u64);
            let orig = orig_meta
                .filter(|&n| n > 0)
                .or_else(|| (raw_arch == "mistral4").then_some(MISTRAL4_YARN_ORIGINAL))
                .or(ctx.filter(|&n| n > 0))
                .unwrap_or(YARN_DEFAULT_CONTEXT);
            let beta_fast = header_f64(header, &k("rope.scaling.yarn_beta_fast"))?
                .filter(|&b| b > 0.0)
                .unwrap_or(32.0);
            let beta_slow = header_f64(header, &k("rope.scaling.yarn_beta_slow"))?
                .filter(|&b| b > 0.0)
                .unwrap_or(1.0);
            let attn_factor = if arch == Arch::DeepSeek2 {
                1.0
            } else {
                let log_mul = header_f64(header, &k("rope.scaling.yarn_log_multiplier"))?
                    .filter(|&v| v > 0.0);
                let base_af = match log_mul {
                    Some(m) => {
                        reference::rope::yarn_mscale(f, 1.0) / reference::rope::yarn_mscale(f, m)
                    }
                    None => reference::rope::yarn_mscale(f, 1.0),
                };
                let extra = header_f64(header, &k("rope.scaling.attn_factor"))?
                    .filter(|&v| v > 0.0)
                    .unwrap_or(1.0);
                base_af * extra
            };
            Ok(Some(Json::Object(vec![
                ("attention_factor".into(), json_f64("attention_factor", attn_factor)?),
                ("beta_fast".into(), json_f64("beta_fast", beta_fast)?),
                ("beta_slow".into(), json_f64("beta_slow", beta_slow)?),
                ("factor".into(), json_f64("factor", f)?),
                ("original_max_position_embeddings".into(), Json::from_u64(orig)),
                ("rope_type".into(), Json::String("yarn".into())),
                ("truncate".into(), Json::Bool(true)),
            ])))
        }
        Some(other) => Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported rope.scaling.type {other:?}"
        ))),
    }
}

pub(super) fn push_quant_config_entries(
    entries: &mut Vec<(String, Json)>,
    quant: &TargetQuantMeta,
    header: &Header,
    arch: Arch,
    num_layers: usize,
) -> Result<()> {
    let default_unquant = |extra: &[String]| -> Result<BTreeSet<String>> {
        let mut set: BTreeSet<String> = BTreeSet::new();
        set.insert("lm_head".into());
        set.insert("model.embed_tokens".into());
        for i in 0..num_layers {
            if has_tensor(header, &format!("blk.{i}.ffn_gate_inp.weight")) {
                let gate = match arch {
                    Arch::Lfm2Moe => format!("model.layers.{i}.feed_forward.gate"),
                    Arch::Gemma4 => format!("model.layers.{i}.router.proj"),
                    _ => format!("model.layers.{i}.mlp.gate"),
                };
                set.insert(gate);
            }
        }
        for m in extra {
            if matches!(m.as_str(), "bits" | "group_size" | "mode") {
                return Err(Error::InvalidArgument(format!(
                    "gguf hf-synth: unquantized_modules cannot contain reserved MLX quantization key {m:?}"
                )));
            }
            if !m.is_empty() {
                set.insert(m.clone());
            }
        }
        Ok(set)
    };
    match quant {
        TargetQuantMeta::Dense | TargetQuantMeta::ModelOptNvfp4 { .. } => {}
        TargetQuantMeta::MlxAffine { group_size, bits, unquantized_modules } => {
            if !matches!(*group_size, 32 | 64 | 128) || !matches!(*bits, 2 | 3 | 4 | 6 | 8) {
                return Err(Error::InvalidArgument(format!(
                    "gguf hf-synth: invalid MlxAffine params (group_size={group_size}, bits={bits})"
                )));
            }
            let unquant = default_unquant(unquantized_modules)?;
            let mut q = vec![
                ("bits".into(), Json::from_u64(u64::from(*bits))),
                ("group_size".into(), Json::from_u64(*group_size as u64)),
                ("mode".into(), Json::String("affine".into())),
            ];
            for m in unquant {
                q.push((m, Json::Bool(false)));
            }
            entries.push(("quantization".into(), Json::Object(q)));
        }
        TargetQuantMeta::MlxFp4 { mode, unquantized_modules } => {
            let unquant = default_unquant(unquantized_modules)?;
            let mut q = vec![
                ("bits".into(), Json::from_u64(4)),
                ("group_size".into(), Json::from_u64(mode.group_size() as u64)),
                ("mode".into(), Json::String(mode.as_str().into())),
            ];
            for m in unquant {
                q.push((m, Json::Bool(false)));
            }
            entries.push(("quantization".into(), Json::Object(q)));
        }
        TargetQuantMeta::CudaHf { quant_method, group_size, bits, symmetric, ignore } => {
            if *group_size == 0 || *bits == 0 {
                return Err(Error::InvalidArgument(format!(
                    "gguf hf-synth: invalid CudaHf params (group_size={group_size}, bits={bits})"
                )));
            }
            let mut ign: Vec<String> = ignore.clone();
            ign.sort();
            ign.dedup();
            let q = vec![
                ("bits".into(), Json::from_u64(u64::from(*bits))),
                ("group_size".into(), Json::from_u64(*group_size as u64)),
                ("ignore".into(), Json::Array(ign.into_iter().map(Json::String).collect())),
                ("quant_method".into(), Json::String(quant_method.as_str().into())),
                ("symmetric".into(), Json::Bool(*symmetric)),
            ];
            entries.push(("quantization_config".into(), Json::Object(q)));
        }
    }
    Ok(())
}

/// Synthesize sibling `hf_quant_config.json` (only for [`TargetQuantMeta::ModelOptNvfp4`]).
pub fn synthesize_hf_quant_config(quant: &TargetQuantMeta) -> Result<Option<String>> {
    let TargetQuantMeta::ModelOptNvfp4 { exclude_modules } = quant else {
        return Ok(None);
    };
    let mut excl = exclude_modules.clone();
    excl.sort();
    excl.dedup();
    let doc = Json::Object(vec![
        (
            "producer".into(),
            Json::Object(vec![
                ("name".into(), Json::String("rustymetal".into())),
                ("version".into(), Json::String("0.6".into())),
            ]),
        ),
        (
            "quantization".into(),
            Json::Object(vec![
                (
                    "exclude_modules".into(),
                    Json::Array(excl.into_iter().map(Json::String).collect()),
                ),
                ("group_size".into(), Json::from_u64(16)),
                ("quant_algo".into(), Json::String("NVFP4".into())),
            ]),
        ),
    ]);
    Ok(Some(doc.to_canonical_sorted_string()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_gemma4_config_entries(
    entries: &mut Vec<(String, Json)>,
    header: &Header,
    raw_arch: &str,
    num_layers: usize,
    head_dim_global: usize,
    rope_theta: f64,
    vocab_size: usize,
    kv_list: &[usize],
    ffn_list: &[usize],
) -> Result<()> {
    let k = |s: &str| format!("{raw_arch}.{s}");
    let sw = header
        .get_usize(&k("attention.sliding_window"))?
        .ok_or_else(|| md_err(format!("missing {}", k("attention.sliding_window"))))?;
    let head_dim_swa = header.get_usize(&k("attention.key_length_swa"))?.unwrap_or(head_dim_global);
    if head_dim_swa == 0 {
        return Err(md_err("attention.key_length_swa must be positive"));
    }
    if let Some(vswa) = header.get_usize(&k("attention.value_length_swa"))?
        && vswa != head_dim_swa
    {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported Gemma 4 value_length_swa {vswa} != key_length_swa {head_dim_swa}"
        )));
    }
    if let Some(rd_swa) = header.get_usize(&k("rope.dimension_count_swa"))?
        && rd_swa != head_dim_swa
    {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported Gemma 4 partial SWA RoPE ({rd_swa} of {head_dim_swa} dimensions)"
        )));
    }
    let is_swa: Vec<bool> = match header.get(&k("attention.sliding_window_pattern")) {
        Some(Value::Array(a)) => a
            .as_bools()
            .ok_or_else(|| md_err(format!("{} must be a bool array", k("attention.sliding_window_pattern"))))?
            .get(..num_layers)
            .ok_or_else(|| md_err(format!("{} shorter than {num_layers}", k("attention.sliding_window_pattern"))))?
            .to_vec(),
        Some(v) => {
            let p = v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| md_err(format!("invalid {}", k("attention.sliding_window_pattern"))))?;
            reference::muse::swa_pattern_from_period(num_layers, p)
        }
        None => reference::muse::swa_pattern_from_period(num_layers, 6),
    };
    let layer_types: Vec<Json> = is_swa
        .iter()
        .map(|&s| Json::String(if s { "sliding_attention" } else { "full_attention" }.into()))
        .collect();
    let rope_swa = header_f64(header, &k("rope.freq_base_swa"))?.unwrap_or(10_000.0);
    let shared_kv = header.get_usize(&k("attention.shared_kv_layers"))?.unwrap_or(0);
    if shared_kv >= num_layers {
        return Err(md_err(format!(
            "Gemma 4 topology: attention.shared_kv_layers ({shared_kv}) must be < block_count ({num_layers})"
        )));
    }
    let first_kv_shared = num_layers - shared_kv;
    let base_inter = ffn_list.first().copied().unwrap_or(0);
    let use_double_wide_mlp = if ffn_list.is_empty() || ffn_list.iter().all(|&w| w == base_inter) {
        false
    } else {
        let inter2 = base_inter.checked_mul(2).ok_or_else(|| {
            md_err(format!("Gemma 4 double-wide intermediate_size {base_inter} * 2 overflows"))
        })?;
        if shared_kv == 0
            || !ffn_list[..first_kv_shared].iter().all(|&w| w == base_inter)
            || !ffn_list[first_kv_shared..].iter().all(|&w| w == inter2)
        {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: Gemma 4 gemma4.feed_forward_length per-layer widths are not supported (expected uniform scalar or 2*{base_inter} on layers >= {first_kv_shared})"
            )));
        }
        true
    };
    let softcap = header_f64(header, &k("final_logit_softcapping"))?.unwrap_or(0.0);
    let k_eq_v = (0..first_kv_shared)
        .any(|i| !is_swa[i] && !has_tensor(header, &format!("blk.{i}.attn_v.weight")));

    entries.retain(|(name, _)| name != "head_dim");
    entries.push(("head_dim".into(), Json::from_u64(head_dim_swa as u64)));
    entries.push(("global_head_dim".into(), Json::from_u64(head_dim_global as u64)));
    entries.push(("sliding_window".into(), Json::from_u64(sw as u64)));
    entries.push(("layer_types".into(), Json::Array(layer_types)));
    entries.push(("num_kv_shared_layers".into(), Json::from_u64(shared_kv as u64)));
    if use_double_wide_mlp {
        entries.push(("use_double_wide_mlp".into(), Json::Bool(true)));
    }
    entries.push(("final_logit_softcapping".into(), json_f64("final_logit_softcapping", softcap)?));
    entries.push(("attention_k_eq_v".into(), Json::Bool(k_eq_v)));
    entries.push((
        "rope_parameters".into(),
        Json::Object(vec![
            (
                "full_attention".into(),
                Json::Object(vec![
                    ("partial_rotary_factor".into(), json_f64("partial_rotary_factor", 1.0)?),
                    ("rope_theta".into(), json_f64("rope_theta", rope_theta)?),
                    ("rope_type".into(), Json::String("default".into())),
                ]),
            ),
            (
                "sliding_attention".into(),
                Json::Object(vec![
                    ("rope_theta".into(), json_f64("rope_theta_swa", rope_swa)?),
                    ("rope_type".into(), Json::String("default".into())),
                ]),
            ),
        ]),
    ));
    if let Some(&global_kv) = is_swa
        .iter()
        .zip(kv_list.iter())
        .take(first_kv_shared)
        .find(|&(&s, &h)| !s && h > 0)
        .map(|(_, h)| h)
        && kv_list.first().copied().unwrap_or(global_kv) != global_kv
    {
        entries.push(("num_global_key_value_heads".into(), Json::from_u64(global_kv as u64)));
    }
    let d_ple = header.get_usize(&k("embedding_length_per_layer_input"))?.unwrap_or(0);
    if d_ple > 0 {
        let vocab_ple = header
            .get_usize(&k("vocab_size_per_layer_input"))?
            .or_else(|| {
                header
                    .tensors
                    .iter()
                    .find(|t| t.name == "per_layer_token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
            })
            .unwrap_or(vocab_size);
        entries.push(("hidden_size_per_layer_input".into(), Json::from_u64(d_ple as u64)));
        entries.push(("vocab_size_per_layer_input".into(), Json::from_u64(vocab_ple as u64)));
    }
    Ok(())
}

pub(super) fn push_deepseek2_config_entries(
    entries: &mut Vec<(String, Json)>,
    header: &Header,
    raw_arch: &str,
    head_dim: usize,
) -> Result<()> {
    let k = |s: &str| format!("{raw_arch}.{s}");
    let kv_lora_rank = header
        .get_usize(&k("attention.kv_lora_rank"))?
        .filter(|&v| v > 0)
        .ok_or_else(|| md_err(format!("missing {}", k("attention.kv_lora_rank"))))?;
    let qk_rope_head_dim = header
        .get_usize(&k("rope.dimension_count"))?
        .filter(|&v| v > 0)
        .ok_or_else(|| md_err(format!("missing {}", k("rope.dimension_count"))))?;
    let key_len = header
        .get_usize(&k("attention.key_length_mla"))?
        .or(header.get_usize(&k("attention.key_length"))?)
        .unwrap_or(head_dim);
    if key_len <= qk_rope_head_dim {
        return Err(md_err(format!(
            "deepseek2 key_length ({key_len}) <= rope.dimension_count ({qk_rope_head_dim})"
        )));
    }
    let qk_nope_head_dim = key_len - qk_rope_head_dim;
    let v_head_dim = header
        .get_usize(&k("attention.value_length_mla"))?
        .or(header.get_usize(&k("attention.value_length"))?)
        .unwrap_or(qk_nope_head_dim);

    entries.push(("kv_lora_rank".into(), Json::from_u64(kv_lora_rank as u64)));
    if let Some(q_rank) = header.get_usize(&k("attention.q_lora_rank"))?.filter(|&v| v > 0) {
        entries.push(("q_lora_rank".into(), Json::from_u64(q_rank as u64)));
    }
    entries.push(("qk_nope_head_dim".into(), Json::from_u64(qk_nope_head_dim as u64)));
    entries.push(("qk_rope_head_dim".into(), Json::from_u64(qk_rope_head_dim as u64)));
    entries.push(("v_head_dim".into(), Json::from_u64(v_head_dim as u64)));
    entries.push(("rope_interleave".into(), Json::Bool(true)));
    Ok(())
}

pub(super) fn push_moe_config_entries(
    entries: &mut Vec<(String, Json)>,
    header: &Header,
    raw_arch: &str,
    arch: Arch,
    num_layers: usize,
    ff: Option<usize>,
) -> Result<()> {
    let k = |s: &str| format!("{raw_arch}.{s}");
    let num_experts = header
        .get_usize(&k("expert_count"))?
        .filter(|&e| e > 0)
        .ok_or_else(|| md_err(format!("missing {}", k("expert_count"))))?;
    let used = header
        .get_usize(&k("expert_used_count"))?
        .filter(|&u| u > 0 && u <= num_experts)
        .ok_or_else(|| md_err(format!("invalid or missing {}", k("expert_used_count"))))?;
    let moe_inter = match header.get_usize(&k("expert_feed_forward_length"))? {
        Some(w) if w > 0 => w,
        None if arch == Arch::Llama => {
            ff.filter(|&w| w > 0).ok_or_else(|| md_err(format!("missing {}", k("feed_forward_length"))))?
        }
        None => ff
            .map(|f| f / used)
            .filter(|&w| w > 0)
            .ok_or_else(|| md_err(format!("missing {}", k("expert_feed_forward_length"))))?,
        Some(_) => return Err(md_err(format!("{} must be positive", k("expert_feed_forward_length")))),
    };
    let norm_topk = match header_bool(header, &k("expert_weights_norm"))? {
        Some(b) => b,
        None => matches!(arch, Arch::Llama | Arch::Qwen3Moe | Arch::Lfm2Moe),
    };
    let sparse_step = header.get_usize(&k("interleave_moe_layer_step"))?.unwrap_or(1).max(1);
    let mlp_only: Vec<Json> = (0..num_layers)
        .filter(|i| !has_tensor(header, &format!("blk.{i}.ffn_gate_inp.weight")))
        .map(|i| Json::from_u64(i as u64))
        .collect();

    let tensor_shared = (0..num_layers)
        .find_map(|i| {
            header
                .tensors
                .iter()
                .find(|t| t.name == format!("blk.{i}.ffn_gate_shexp.weight"))
                .and_then(|t| t.shape().first().copied())
        })
        .filter(|&w| w > 0);
    let meta_shared = header.get_usize(&k("expert_shared_feed_forward_length"))?.filter(|&w| w > 0);
    if let (Some(ms), Some(ts)) = (meta_shared, tensor_shared)
        && ms != ts
    {
        return Err(md_err(format!(
            "{} is {ms}, but ffn_gate_shexp has {ts} rows",
            k("expert_shared_feed_forward_length")
        )));
    }

    entries.push(("num_experts".into(), Json::from_u64(num_experts as u64)));
    entries.push(("num_experts_per_tok".into(), Json::from_u64(used as u64)));
    entries.push(("moe_intermediate_size".into(), Json::from_u64(moe_inter as u64)));
    entries.push(("norm_topk_prob".into(), Json::Bool(norm_topk)));
    entries.push(("decoder_sparse_step".into(), Json::from_u64(sparse_step as u64)));
    entries.push(("mlp_only_layers".into(), Json::Array(mlp_only)));
    if let Some(sh) = tensor_shared {
        entries.push(("shared_expert_intermediate_size".into(), Json::from_u64(sh as u64)));
    }
    if arch == Arch::Llama {
        entries.push(("num_local_experts".into(), Json::from_u64(num_experts as u64)));
    }
    if arch == Arch::Gemma4 {
        entries.push(("enable_moe_block".into(), Json::Bool(true)));
        entries.push(("top_k_experts".into(), Json::from_u64(used as u64)));
    }
    if arch == Arch::Lfm2Moe {
        if header.get_usize(&k("expert_gating_func"))? != Some(GATING_SIGMOID) {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: {raw_arch}: only sigmoid expert gating (expert_gating_func = {GATING_SIGMOID}) is supported"
            )));
        }
        entries.push(("scoring_func".into(), Json::String("sigmoid".into())));
        let scale = match header_f64(header, &k("expert_weights_scale"))? {
            Some(s) if s < 0.0 => {
                return Err(md_err(format!("{} must be >= 0, got {s}", k("expert_weights_scale"))));
            }
            Some(s) if s > 0.0 => s,
            _ => 1.0,
        };
        entries.push(("routed_scaling_factor".into(), json_f64("routed_scaling_factor", scale)?));
    }
    if arch == Arch::DeepSeek2 {
        entries.push(("n_routed_experts".into(), Json::from_u64(num_experts as u64)));
        let scoring = match header.get_usize(&k("expert_gating_func"))? {
            None | Some(GATING_SOFTMAX) => "softmax",
            Some(GATING_SIGMOID) => "sigmoid",
            Some(other) => {
                return Err(Error::Unsupported(format!(
                    "gguf hf-synth: unsupported {raw_arch}.expert_gating_func {other} (expected softmax={GATING_SOFTMAX} or sigmoid={GATING_SIGMOID})"
                )));
            }
        };
        entries.push(("scoring_func".into(), Json::String(scoring.into())));
        let scale = header_f64(header, &k("expert_weights_scale"))?
            .filter(|&s| s > 0.0)
            .unwrap_or(1.0);
        entries.push(("routed_scaling_factor".into(), json_f64("routed_scaling_factor", scale)?));
        let n_group = header.get_usize(&k("expert_group_count"))?.unwrap_or(1).max(1);
        let topk_group = header.get_usize(&k("expert_group_used_count"))?.unwrap_or(1).max(1);
        entries.push(("n_group".into(), Json::from_u64(n_group as u64)));
        entries.push(("topk_group".into(), Json::from_u64(topk_group as u64)));
    } else if matches!(arch, Arch::Llama | Arch::Qwen2Moe | Arch::Qwen3Moe)
        && let Some(other) = header.get_usize(&k("expert_gating_func"))?
        && other != GATING_SOFTMAX
    {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: unsupported {raw_arch}.expert_gating_func {other} (expected softmax={GATING_SOFTMAX})"
        )));
    }
    Ok(())
}

/// Synthesize canonical sorted `generation_config.json` from a GGUF [`Header`].
pub fn synthesize_generation_config(header: &Header) -> Result<String> {
    let vocab_len = header
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map(|a| a.len());
    let in_vocab = |id: Option<usize>| id.filter(|&i| vocab_len.is_none_or(|n| i < n));

    let mut entries: Vec<(String, Json)> = Vec::new();
    if let Some(bos) = in_vocab(header.get_usize("tokenizer.ggml.bos_token_id")?) {
        entries.push(("bos_token_id".into(), Json::from_u64(bos as u64)));
    }
    let eos = in_vocab(header.get_usize("tokenizer.ggml.eos_token_id")?);
    let eot = in_vocab(header.get_usize("tokenizer.ggml.eot_token_id")?);
    match (eos, eot) {
        (Some(e), Some(t)) if e != t => {
            entries.push((
                "eos_token_id".into(),
                Json::Array(vec![Json::from_u64(e as u64), Json::from_u64(t as u64)]),
            ));
        }
        (Some(e), _) => entries.push(("eos_token_id".into(), Json::from_u64(e as u64))),
        (None, Some(t)) => entries.push(("eos_token_id".into(), Json::from_u64(t as u64))),
        (None, None) => {}
    }
    if let Some(pad) = in_vocab(header.get_usize("tokenizer.ggml.padding_token_id")?) {
        entries.push(("pad_token_id".into(), Json::from_u64(pad as u64)));
    }
    if let Some(seq) = header_str(header, "general.sampling.sequence")? {
        entries.push(("sequence".into(), Json::String(seq.into())));
    }
    let int_fields: [(&str, &str); 3] = [
        ("general.sampling.top_k", "top_k"),
        ("general.sampling.penalty_last_n", "penalty_last_n"),
        ("general.sampling.mirostat", "mirostat"),
    ];
    for (gg_key, hf_key) in int_fields {
        if let Some(v) = header.get(gg_key) {
            let n = match *v {
                Value::I8(x) => Some(i64::from(x)),
                Value::I16(x) => Some(i64::from(x)),
                Value::I32(x) => Some(i64::from(x)),
                Value::I64(x) => Some(x),
                Value::U8(x) => Some(i64::from(x)),
                Value::U16(x) => Some(i64::from(x)),
                Value::U32(x) => Some(i64::from(x)),
                Value::U64(x) => i64::try_from(x).ok(),
                _ => None,
            }
            .ok_or_else(|| md_err(format!("{gg_key} must be an integer, got {}", v.type_name())))?;
            entries.push((hf_key.into(), json_i64(n)?));
        }
    }
    let flt_fields: [(&str, &str); 8] = [
        ("general.sampling.top_p", "top_p"),
        ("general.sampling.min_p", "min_p"),
        ("general.sampling.xtc_probability", "xtc_probability"),
        ("general.sampling.xtc_threshold", "xtc_threshold"),
        ("general.sampling.temp", "temperature"),
        ("general.sampling.penalty_repeat", "repetition_penalty"),
        ("general.sampling.mirostat_tau", "mirostat_tau"),
        ("general.sampling.mirostat_eta", "mirostat_eta"),
    ];
    for (gg_key, hf_key) in flt_fields {
        if let Some(val) = header_f64(header, gg_key)? {
            entries.push((hf_key.into(), json_f64(hf_key, val)?));
        }
    }
    Ok(Json::Object(entries).to_canonical_sorted_string())
}
