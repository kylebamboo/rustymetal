//! Gemma 4 (`model_type = "gemma4"` / `"gemma4_text"`, e.g. `gemma-4-31B-it` dense and
//! `gemma-4-26B-A4B-it` parallel Dense + 128E MoE) Hugging Face multi-shard BF16 safetensors
//! loader (`docs/FP_CONTRACT_GEMMA4.md` §2.4). Every tensor is read through `Weights::open_dir`
//! mapped windows and kept in its stored dtype (zero-copy dense weights).

use super::{
    Gemma4Config, Gemma4Extra, Gemma4LayerExtra, Gemma4LayerPle, Gemma4MoeBranch, Gemma4Ple,
    resolve_gemma4_layer_topology,
};
use crate::gguf::GgmlType;
use crate::json::Json;
use crate::moe::{Experts, MAX_EXPERTS, MoeConfig, V3RoutingConfig};
use crate::nn::{
    Attention, Block, Config, Embedding, FeedForward, LayerAttnLayout, Linear, LlamaModel, Mixer,
    Mlp, Projections, RmsNorm, Weights, cfg_err,
};
use crate::{Array, Device, Dtype, Error, Result};

fn as_bool(t: &Json, k: &str) -> Result<Option<bool>> {
    match t.get(k).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(Json::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(cfg_err(format!("{k} {} is not a boolean", v.to_json()))),
    }
}

fn is_skipped_multimodal_tensor(name: &str) -> bool {
    const PREFIXES: [&str; 5] = [
        "audio_tower.",
        "embed_audio.",
        "vision_tower.",
        "embed_vision.",
        "multi_modal_projector.",
    ];
    let rel = name.strip_prefix("model.").unwrap_or(name);
    PREFIXES.iter().any(|p| name.starts_with(p) || rel.starts_with(p))
}

fn is_ple_safetensor_candidate(name: &str) -> bool {
    name.contains("per_layer_input")
        || name.contains("embed_tokens_per_layer")
        || name.contains("per_layer_model_projection")
        || name.contains("per_layer_projection")
}

fn validate_ple_safetensors(w: &Weights, p: &str, num_layers: usize, d_ple: usize) -> Result<()> {
    if d_ple == 0 {
        for n in w.names() {
            if !is_skipped_multimodal_tensor(n) && is_ple_safetensor_candidate(n) {
                return Err(Error::Format(format!(
                    "Gemma 4 PLE tensor {n:?} present without hidden_size_per_layer_input > 0"
                )));
            }
        }
        return Ok(());
    }
    let mut allowed = std::collections::HashSet::with_capacity(3 + 3 * num_layers);
    for stem in ["embed_tokens_per_layer.weight", "per_layer_model_projection.weight", "per_layer_projection_norm.weight"] {
        let req = format!("{p}{stem}");
        if !w.contains(&req) {
            return Err(Error::Format(format!(
                "Gemma 4 hidden_size_per_layer_input = {d_ple} but tensor {req:?} is missing"
            )));
        }
        allowed.insert(req);
    }
    for i in 0..num_layers {
        for stem in ["per_layer_input_gate.weight", "per_layer_projection.weight", "post_per_layer_input_norm.weight"] {
            let req = format!("{p}layers.{i}.{stem}");
            if !w.contains(&req) {
                return Err(Error::Format(format!(
                    "Gemma 4 hidden_size_per_layer_input = {d_ple} but tensor {req:?} is missing"
                )));
            }
            allowed.insert(req);
        }
    }
    for n in w.names() {
        if !is_skipped_multimodal_tensor(n) && is_ple_safetensor_candidate(n) && !allowed.contains(n) {
            if n.ends_with(".scales") {
                let base = n.trim_end_matches(".scales");
                return Err(Error::Unsupported(format!(
                    "{base}: quantised tensors are not supported by the Gemma 4 safetensors loader (dense float only)"
                )));
            }
            return Err(Error::Unsupported(format!("Gemma 4 unexpected PLE tensor {n:?}")));
        }
    }
    Ok(())
}

/// Resolve the two per-layer-type RoPE entries (`docs/FP_CONTRACT_GEMMA4.md` §2.4):
/// `(rope_type, rope_theta, partial_rotary_factor, factor)`.
fn rope_entry(rp: Option<&Json>, kind: &str) -> Result<(String, f64, f64, f64)> {
    let default = if kind == "sliding_attention" {
        (String::from("default"), 10_000.0_f64, 1.0_f64, 1.0_f64)
    } else {
        (String::from("proportional"), 1_000_000.0_f64, 0.25_f64, 1.0_f64)
    };
    let entry = rp.and_then(|r| r.get(kind)).filter(|v| !v.is_null()).or_else(|| {
        rp.filter(|r| r.get("rope_type").is_some() || r.get("type").is_some() || r.get("rope_theta").is_some())
    });
    let Some(e) = entry else { return Ok(default) };
    if e.as_object().is_none() {
        return Err(cfg_err(format!("rope_parameters.{kind} is not an object")));
    }
    let ty = match e.get("rope_type").filter(|v| !v.is_null()).or_else(|| e.get("type").filter(|v| !v.is_null())) {
        None => String::from("default"),
        Some(v) => v.as_str().ok_or_else(|| cfg_err(format!("rope_parameters.{kind}.rope_type is not a string")))?.to_string(),
    };
    let num = |k: &str, dflt: f64| -> Result<f64> {
        match e.get(k).filter(|v| !v.is_null()) {
            None => Ok(dflt),
            Some(v) => v.as_f64().ok_or_else(|| cfg_err(format!("rope_parameters.{kind}.{k} is not a number"))),
        }
    };
    let theta = num("rope_theta", default.1)?;
    let partial = num("partial_rotary_factor", 1.0)?;
    let factor = num("factor", 1.0)?;
    Ok((ty, theta, partial, factor))
}

/// Parse `config.json` + the safetensors weights of `w` as a Gemma 4 model.
pub(crate) fn load(root: &Json, w: &Weights, device: Device) -> Result<LlamaModel> {
    let t = crate::rope::text_config(root)?;
    let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
    let need = |k: &str| int(k).ok_or_else(|| cfg_err(format!("missing integer {k}")));
    let hidden_size = need("hidden_size")?;
    let num_layers = need("num_hidden_layers")?;
    let num_heads = need("num_attention_heads")?;
    if num_heads == 0 {
        return Err(cfg_err("num_attention_heads is 0"));
    }
    if num_layers == 0 {
        return Err(cfg_err("num_hidden_layers is 0"));
    }
    let num_kv_heads = int("num_key_value_heads").unwrap_or(num_heads);
    let head_dim_swa = int("head_dim").unwrap_or(hidden_size / num_heads.max(1));
    let head_dim_global = int("global_head_dim").or_else(|| root.get("global_head_dim").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok())).unwrap_or(512);
    if head_dim_swa == 0
        || head_dim_swa > 512
        || head_dim_global > 512
        || !head_dim_swa.is_multiple_of(2)
        || !head_dim_global.is_multiple_of(2)
    {
        return Err(cfg_err(format!(
            "Gemma 4 head_dim {head_dim_swa} and global_head_dim {head_dim_global} must be positive, even, and <= 512"
        )));
    }
    let intermediate_size = need("intermediate_size")?;
    let vocab_size = need("vocab_size")?;
    let rms_norm_eps = t.get("rms_norm_eps").and_then(Json::as_f64).unwrap_or(1e-6) as f32;
    let sliding_window = int("sliding_window").unwrap_or(512);
    let tie = t.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings")).and_then(Json::as_bool);
    let final_logit_softcapping = match t
        .get("final_logit_softcapping")
        .filter(|v| !v.is_null())
        .or_else(|| root.get("final_logit_softcapping").filter(|v| !v.is_null()))
    {
        None => 0.0,
        Some(v) => match v.as_f64() {
            Some(c) if c.is_finite() && c >= 0.0 => c as f32,
            Some(c) => return Err(cfg_err(format!("final_logit_softcapping ({c}) must be finite and >= 0"))),
            None => return Err(cfg_err("final_logit_softcapping is not a number")),
        },
    };
    // activation: HF `hidden_activation`, older conversions `hidden_act`
    for k in ["hidden_activation", "hidden_act"] {
        match t.get(k).filter(|v| !v.is_null()) {
            None => {}
            Some(v) => match v.as_str() {
                Some("gelu_pytorch_tanh") => {}
                Some(other) => return Err(Error::Unsupported(format!("config.json: {k} {other:?} (only \"gelu_pytorch_tanh\" is supported for Gemma 4)"))),
                None => return Err(cfg_err(format!("{k} {} is not a string", v.to_json()))),
            },
        }
    }
    let opt_int = |k: &str| -> Result<Option<usize>> {
        match t.get(k).filter(|v| !v.is_null()) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| Error::Format(format!("config.json: {k} must be a non-negative integer or null"))),
        }
    };
    let d_ple = opt_int("hidden_size_per_layer_input")?.unwrap_or(0);
    let vocab_ple = match opt_int("vocab_size_per_layer_input")? {
        Some(v) => v,
        None => if d_ple > 0 { vocab_size } else { 0 },
    };
    let num_kv_shared_layers = opt_int("num_kv_shared_layers")?.unwrap_or(0);
    let use_double_wide_mlp = as_bool(&t, "use_double_wide_mlp")?.unwrap_or(false);
    if as_bool(&t, "attention_bias")? == Some(true) {
        return Err(Error::Unsupported("Gemma 4 attention_bias = true is not supported".into()));
    }
    match t.get("use_bidirectional_attention").filter(|v| !v.is_null()) {
        None => {}
        Some(Json::String(s)) if s == "vision" => {}
        Some(Json::String(s)) if s == "all" => {
            return Err(Error::Unsupported("Gemma 4 use_bidirectional_attention = \"all\" is not supported".into()))
        }
        Some(v) => return Err(cfg_err(format!("use_bidirectional_attention {} is not supported", v.to_json()))),
    }
    let attention_k_eq_v = as_bool(&t, "attention_k_eq_v")?.unwrap_or(false);
    let num_global_kv = opt_int("num_global_key_value_heads")?.filter(|&n| n > 0);

    // Layer types: HF default is 5:1 sliding:full; the last layer is always full_attention.
    let mut layer_types: Vec<String> = match t.get("layer_types").filter(|v| !v.is_null()) {
        None => (0..num_layers)
            .map(|i| if (i + 1) % 6 == 0 { String::from("full_attention") } else { String::from("sliding_attention") })
            .collect(),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| cfg_err("layer_types is not an array"))?;
            if arr.len() != num_layers {
                return Err(cfg_err(format!("layer_types has {} entries, need {num_layers}", arr.len())));
            }
            arr.iter()
                .map(|x| x.as_str().map(str::to_string).ok_or_else(|| cfg_err("layer_types entry is not a string")))
                .collect::<Result<Vec<_>>>()?
        }
    };
    for lt in &layer_types {
        if lt != "sliding_attention" && lt != "full_attention" {
            return Err(Error::Unsupported(format!("Gemma 4 layer_types entry {lt:?} is not supported")));
        }
    }
    if let Some(last) = layer_types.last_mut()
        && last != "full_attention"
    {
        *last = String::from("full_attention");
    }
    let is_swa: Vec<bool> = layer_types.iter().map(|lt| lt == "sliding_attention").collect();
    if is_swa.iter().any(|&s| s) && sliding_window == 0 {
        return Err(cfg_err("sliding_window must be >= 1 when sliding_attention layers are active"));
    }

    // Per-layer geometry (HF `per_layer_config`: head_dim and, with `attention_k_eq_v`,
    // num_key_value_heads are overridden on full_attention layers).
    let mut hkv_per_layer = Vec::with_capacity(num_layers);
    for (i, &swa) in is_swa.iter().enumerate() {
        let hkv = if swa || !attention_k_eq_v {
            num_kv_heads
        } else {
            num_global_kv.unwrap_or(num_kv_heads)
        };
        if hkv == 0 || !num_heads.is_multiple_of(hkv) {
            return Err(cfg_err(format!(
                "layer {i} num_key_value_heads {hkv} must be positive and divide num_attention_heads {num_heads}"
            )));
        }
        hkv_per_layer.push(hkv);
    }

    // RoPE: per layer type. SWA uses plain base^-2j/d RoPE; full_attention is proportional
    // (partial rotary factor) with the unrotated tail's inverse frequencies zeroed, encoded as
    // `rope_freqs_global` (divisor factor, +inf = zero inverse frequency) for `llama4::scaled_tables_with_freqs`.
    let rp = t.get("rope_parameters").filter(|v| !v.is_null());
    if let Some(r) = rp
        && r.as_object().is_none()
    {
        return Err(cfg_err("rope_parameters is not an object"));
    }
    let any_swa = is_swa.iter().any(|&s| s);
    let any_global = is_swa.iter().any(|&s| !s);
    let (sw_ty, rope_freq_base_swa, _, _) = rope_entry(rp, "sliding_attention")?;
    let (gl_ty, rope_freq_base_global, partial, factor) = rope_entry(rp, "full_attention")?;
    if any_swa {
        if sw_ty != "default" {
            return Err(Error::Unsupported(format!(
                "Gemma 4 sliding_attention rope_type {sw_ty:?} is not supported (only \"default\")"
            )));
        }
        if !(rope_freq_base_swa.is_finite() && rope_freq_base_swa > 0.0) {
            return Err(cfg_err(format!("sliding_attention rope_theta {rope_freq_base_swa} must be finite and > 0")));
        }
    }
    let mut rope_freqs_global: Option<Vec<f32>> = None;
    if any_global {
        if !(rope_freq_base_global.is_finite() && rope_freq_base_global > 1.0) {
            return Err(cfg_err(format!("full_attention rope_theta {rope_freq_base_global} must be finite and > 1")));
        }
        match gl_ty.as_str() {
            "default" => {}
            "proportional" => {
                if !(partial.is_finite() && (0.0..=1.0).contains(&partial)) {
                    return Err(cfg_err(format!("partial_rotary_factor {partial} must be in [0, 1]")));
                }
                if !(factor.is_finite() && factor > 0.0) {
                    return Err(cfg_err(format!("proportional RoPE factor {factor} must be finite and > 0")));
                }
                let half = head_dim_global / 2;
                let rope_angles = (partial * (head_dim_global as f64) / 2.0).floor() as usize;
                if rope_angles > half {
                    return Err(cfg_err(format!("partial_rotary_factor {partial} gives {rope_angles} angles over {half}")));
                }
                if !(rope_angles == half && factor == 1.0) {
                    let mut freqs = vec![factor as f32; rope_angles];
                    freqs.extend(std::iter::repeat_n(f32::INFINITY, half - rope_angles));
                    rope_freqs_global = Some(freqs);
                }
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "Gemma 4 full_attention rope_type {other:?} is not supported (only \"default\" and \"proportional\")"
                )));
            }
        }
    }

    // MoE config (parallel Dense + MoE branch on every layer when enabled).
    let enable_moe = as_bool(&t, "enable_moe_block")?.unwrap_or(false);
    let (num_experts, top_k, moe_int) = (int("num_experts").unwrap_or(0), int("top_k_experts").unwrap_or(0), int("moe_intermediate_size").unwrap_or(0));
    let moe_cfg = if enable_moe {
        if num_experts == 0 || num_experts > MAX_EXPERTS {
            return Err(cfg_err(format!("enable_moe_block needs num_experts in 1..={MAX_EXPERTS}, got {num_experts}")));
        }
        if top_k == 0 || top_k > num_experts {
            return Err(cfg_err(format!("top_k_experts {top_k} must be in 1..={num_experts}")));
        }
        if moe_int == 0 {
            return Err(cfg_err("moe_intermediate_size must be > 0"));
        }
        Some(MoeConfig {
            num_experts,
            num_experts_per_tok: top_k,
            moe_intermediate_size: moe_int,
            shared_intermediate_size: None,
            norm_topk_prob: false,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig::default(),
        })
    } else {
        None
    };

    // Decoder prefix from the (shortest) `<prefix>embed_tokens.weight`.
    let embed_name = w
        .names()
        .filter(|n| !is_skipped_multimodal_tensor(n) && n.ends_with("embed_tokens.weight"))
        .min_by_key(|n| n.len())
        .ok_or_else(|| Error::Format("no embed_tokens.weight tensor".into()))?
        .to_string();
    let p = embed_name.trim_end_matches("embed_tokens.weight").to_string();

    let has_moe = moe_cfg.is_some();
    let g4 = Gemma4Config {
        sliding_window,
        is_swa: is_swa.clone(),
        head_dim_global,
        head_dim_swa,
        num_kv_heads_per_layer: hkv_per_layer.clone(),
        rope_freq_base_global,
        rope_freq_base_swa,
        final_logit_softcapping,
        num_experts: if has_moe { num_experts } else { 0 },
        num_experts_per_tok: if has_moe { top_k } else { 0 },
        expert_intermediate_size: if has_moe { moe_int } else { 0 },
        hidden_size_per_layer_input: d_ple,
        vocab_size_per_layer_input: vocab_ple,
        num_kv_shared_layers,
        use_double_wide_mlp,
    };
    let topology = resolve_gemma4_layer_topology(&g4, num_layers, intermediate_size, &[])?;
    validate_ple_safetensors(w, &p, num_layers, d_ple)?;

    let lin = |name: &str, out_dim: usize, in_dim: usize| -> Result<Linear> {
        if w.contains(&format!("{name}.scales")) {
            return Err(Error::Unsupported(format!(
                "{name}: quantised tensors are not supported by the Gemma 4 safetensors loader (dense float only)"
            )));
        }
        let l = Linear::load(w, name, None)?;
        if l.out_features() != out_dim || l.in_features() != in_dim {
            return Err(Error::Format(format!(
                "{name}.weight: expected shape [{out_dim}, {in_dim}], got [{}, {}]",
                l.out_features(),
                l.in_features()
            )));
        }
        if !matches!(&l, Linear::Dense { w: a, .. } if a.dtype().is_float()) {
            return Err(Error::Format(format!("{name}.weight: expected a dense float weight")));
        }
        Ok(l)
    };
    let f32_linear = |name: &str, out_dim: usize, in_dim: usize| -> Result<Linear> {
        match lin(name, out_dim, in_dim)? {
            Linear::Dense { w: a, bias } => Ok(Linear::Dense { w: a.try_astype(Dtype::F32)?, bias }),
            _ => Err(Error::Internal(format!("{name}: expected a dense linear"))),
        }
    };
    let norm = |name: &str, dim: usize| -> Result<RmsNorm> {
        let a = w.get(&format!("{name}.weight"))?;
        if a.shape() != [dim] || !a.dtype().is_float() {
            return Err(Error::Format(format!(
                "{name}.weight: expected 1-D float [{dim}], got {:?} {:?}",
                a.shape(),
                a.dtype()
            )));
        }
        Ok(RmsNorm { weight: a, eps: rms_norm_eps, zc_raw: None })
    };
    let f32_1d = |name: &str, dim: usize| -> Result<Array> {
        let a = w.get(name)?;
        if a.shape() != [dim] || !a.dtype().is_float() {
            return Err(Error::Format(format!("{name}: expected 1-D float [{dim}], got {:?} {:?}", a.shape(), a.dtype())));
        }
        a.try_astype(Dtype::F32)
    };

    let embed_lin = lin(&format!("{p}embed_tokens"), vocab_size, hidden_size)?;
    let final_norm = norm(&format!("{p}norm"), hidden_size)?;
    let root_prefix = if p == "model." { Some("") } else { p.strip_suffix(".model.").map(|r| &p[..r.len() + 1]) };
    let head = root_prefix
        .map(|r| format!("{r}lm_head"))
        .into_iter()
        .chain([String::from("lm_head")])
        .find(|h| w.contains(&format!("{h}.weight")));
    let (lm_head, lm_head_prefix) = match (tie, head) {
        (Some(true), _) | (None, None) => (None, String::from("lm_head")),
        (_, Some(h)) => (Some(lin(&h, vocab_size, hidden_size)?), h),
        (Some(false), None) => return Err(Error::Format("tie_word_embeddings is false but there is no lm_head.weight".into())),
    };

    let ple_model = if d_ple > 0 {
        let total_ple = num_layers * d_ple;
        let tbl_name = format!("{p}embed_tokens_per_layer.weight");
        let table = if let Some((info, path, img)) = w.file_location(&tbl_name) {
            let ggml_ty = match info.dtype.as_str() {
                "BF16" => GgmlType::BF16,
                "F16" => GgmlType::F16,
                "F32" => GgmlType::F32,
                other => {
                    return Err(Error::Unsupported(format!(
                        "{tbl_name}: Gemma 4 PLE table must be BF16, F16 or F32, got {other}"
                    )));
                }
            };
            if info.shape != [vocab_ple, total_ple] {
                return Err(Error::Format(format!(
                    "{tbl_name}: expected shape [{vocab_ple}, {total_ple}], got {:?}",
                    info.shape
                )));
            }
            crate::ple::PleTable::from_file_image(
                path,
                img,
                info.begin,
                vocab_ple,
                total_ple,
                ggml_ty,
                None,
                crate::filemap::prefetch_weight_files(),
            )?
        } else {
            let a = w.get(&tbl_name)?;
            if !matches!(a.dtype(), Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                return Err(Error::Unsupported(format!(
                    "{tbl_name}: Gemma 4 PLE table must be BF16, F16 or F32, got {:?}",
                    a.dtype()
                )));
            }
            if a.shape() != [vocab_ple, total_ple] {
                return Err(Error::Format(format!(
                    "{tbl_name}: expected shape [{vocab_ple}, {total_ple}], got {:?}",
                    a.shape()
                )));
            }
            crate::ple::PleTable::from_f32(a.try_astype(Dtype::F32)?.to_vec()?, vocab_ple, total_ple)?
        };
        let model_projection = lin(&format!("{p}per_layer_model_projection"), total_ple, hidden_size)?;
        let projection_norm = norm(&format!("{p}per_layer_projection_norm"), d_ple)?;
        let (s_p, s_ctx, s_comb) = Gemma4Ple::scales(d_ple, hidden_size);
        Some(Gemma4Ple { dim: d_ple, table, model_projection, projection_norm, s_p, s_ctx, s_comb })
    } else {
        None
    };

    let first_kv_shared = topology.cache_layers;
    let mut blocks = Vec::with_capacity(num_layers);
    let mut extra_layers = Vec::with_capacity(num_layers);
    let mut la_layouts = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let l = format!("{p}layers.{i}");
        let swa = is_swa[i];
        let hd = if swa { head_dim_swa } else { head_dim_global };
        let hkv = hkv_per_layer[i];
        let is_shared = i >= first_kv_shared;
        let q = lin(&format!("{l}.self_attn.q_proj"), num_heads * hd, hidden_size)?;
        let (qkv, k_norm, has_v_proj) = if is_shared {
            (Projections::new(vec![q])?, None, false)
        } else {
            let has_v = !(attention_k_eq_v && !swa);
            let v_name = format!("{l}.self_attn.v_proj.weight");
            let v_present = w.contains(&v_name);
            if v_present != has_v {
                return Err(Error::Format(format!(
                    "{v_name}: {} (layer {i} is {} with attention_k_eq_v = {attention_k_eq_v})",
                    if v_present { "unexpected tensor" } else { "missing tensor" },
                    layer_types[i]
                )));
            }
            let k = lin(&format!("{l}.self_attn.k_proj"), hkv * hd, hidden_size)?;
            let mut qkv_parts = vec![q, k];
            if has_v {
                qkv_parts.push(lin(&format!("{l}.self_attn.v_proj"), hkv * hd, hidden_size)?);
            }
            (Projections::new(qkv_parts)?, Some(norm(&format!("{l}.self_attn.k_norm"), hd)?), has_v)
        };
        let o = lin(&format!("{l}.self_attn.o_proj"), hidden_size, num_heads * hd)?;
        let q_norm = Some(norm(&format!("{l}.self_attn.q_norm"), hd)?);
        let input_norm = norm(&format!("{l}.input_layernorm"), hidden_size)?;
        let post_attn_norm = norm(&format!("{l}.post_attention_layernorm"), hidden_size)?;
        let pre_ffw_norm = norm(&format!("{l}.pre_feedforward_layernorm"), hidden_size)?;
        let post_ffw_norm = norm(&format!("{l}.post_feedforward_layernorm"), hidden_size)?;
        let inter_i = topology.mlp_intermediate[i];
        let fg = lin(&format!("{l}.mlp.gate_proj"), inter_i, hidden_size)?;
        let fu = lin(&format!("{l}.mlp.up_proj"), inter_i, hidden_size)?;
        let fd = lin(&format!("{l}.mlp.down_proj"), hidden_size, inter_i)?;
        let layer_ple = if d_ple > 0 {
            Some(Gemma4LayerPle {
                input_gate: lin(&format!("{l}.per_layer_input_gate"), d_ple, hidden_size)?,
                projection: lin(&format!("{l}.per_layer_projection"), hidden_size, d_ple)?,
                post_norm: norm(&format!("{l}.post_per_layer_input_norm"), hidden_size)?,
            })
        } else {
            None
        };

        // HF persistent buffer `layer_scalar` [1]; also accept a `layer_output_scale.weight` alias.
        let mut layer_output_scale = None;
        for n in [format!("{l}.layer_scalar"), format!("{l}.layer_output_scale.weight")] {
            if w.contains(&n) {
                let a = w.get(&n)?;
                if a.shape() != [1] || !a.dtype().is_float() {
                    return Err(Error::Format(format!("{n}: expected 1-D float [1], got {:?} {:?}", a.shape(), a.dtype())));
                }
                layer_output_scale = Some(a.try_astype(Dtype::F32)?);
                break;
            }
        }

        let router_name = format!("{l}.router.proj.weight");
        let has_router = w.contains(&router_name);
        let has_experts = w.contains(&format!("{l}.experts.gate_up_proj")) || w.contains(&format!("{l}.experts.gate_up_proj.weight"));
        if has_router != has_experts {
            return Err(Error::Format(format!(
                "{l}: router.proj.weight and experts.gate_up_proj must both be present (router {}, experts {})",
                if has_router { "present" } else { "missing" },
                if has_experts { "present" } else { "missing" }
            )));
        }
        let moe = match (&moe_cfg, has_router) {
            (Some(mc), true) => {
                let e = mc.num_experts;
                let router = f32_linear(&format!("{l}.router.proj"), e, hidden_size)?;
                let router_scale = f32_1d(&format!("{l}.router.scale"), hidden_size)?;
                let scale_name = format!("{l}.router.per_expert_scale");
                let scale_raw = w.get(&scale_name)?;
                if scale_raw.shape() != [e] || !scale_raw.dtype().is_float() {
                    return Err(Error::Format(format!("{scale_name}: expected 1-D float [{e}], got {:?} {:?}", scale_raw.shape(), scale_raw.dtype())));
                }
                let down_exps_scale_src_dtype = scale_raw.dtype();
                let down_exps_scale = Some(scale_raw.try_astype(Dtype::F32)?);
                let (gate_exps, up_exps, down_exps) = Experts::load_hf_fused_v5(w, &format!("{l}.experts"), mc)?;
                let pre_ffw_norm_2 = norm(&format!("{l}.pre_feedforward_layernorm_2"), hidden_size)?;
                let post_ffw_norm_1 = norm(&format!("{l}.post_feedforward_layernorm_1"), hidden_size)?;
                let post_ffw_norm_2 = norm(&format!("{l}.post_feedforward_layernorm_2"), hidden_size)?;
                Some(Gemma4MoeBranch {
                    router,
                    router_scale,
                    gate_exps,
                    up_exps,
                    down_exps,
                    down_exps_scale,
                    down_exps_scale_src_dtype,
                    pre_ffw_norm_2,
                    post_ffw_norm_1,
                    post_ffw_norm_2,
                })
            }
            (Some(_), false) => {
                return Err(Error::Format(format!("{l}: missing {router_name} (config.json enable_moe_block is true)")));
            }
            (None, true) => {
                return Err(Error::Format(format!("{l}: router/experts tensors present but config.json does not enable enable_moe_block")));
            }
            (None, false) => None,
        };

        blocks.push(Block {
            input_norm,
            mixer: Mixer::Attention(Attention { qkv, o, q_norm, k_norm, output_gate: false }),
            post_attn_norm: pre_ffw_norm,
            mlp: FeedForward::Dense(Mlp { gate_up: Projections::new(vec![fg, fu])?, down: fd }),
        });
        extra_layers.push(Gemma4LayerExtra {
            head_dim: hd,
            num_kv_heads: hkv,
            has_v_proj,
            mlp_intermediate: inter_i,
            post_attn_norm,
            post_ffn_norm: post_ffw_norm,
            layer_output_scale,
            moe,
            ple: layer_ple,
        });
        la_layouts.push(LayerAttnLayout {
            head_dim: hd,
            num_kv_heads: hkv,
            has_k_proj: !is_shared,
            has_v_proj,
            has_attn_gate: false,
            intermediate_size: (inter_i != intermediate_size).then_some(inter_i),
        });
    }

    let scales_to_eval: Vec<&Array> = extra_layers
        .iter()
        .filter_map(|gl| gl.moe.as_ref().and_then(|m| m.down_exps_scale.as_ref()))
        .collect();
    if !scales_to_eval.is_empty() {
        crate::eval(&scales_to_eval)?;
    }

    let config = Config {
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim: head_dim_global,
        intermediate_size,
        vocab_size,
        rms_norm_eps,
        rope_theta: rope_freq_base_global,
        rope_scaling: crate::rope::Scaling::None,
        tie_word_embeddings: tie,
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: p.contains("language_model"),
        layer_attn: Some(la_layouts),
        attn_temp_scale: None,
        sliding_window: None,
    };
    Ok(LlamaModel {
        config,
        embed: Embedding::device(embed_lin, false),
        layers: blocks,
        norm: final_norm,
        lm_head,
        device,
        adapter: None,
        attn_impl: crate::AttnImpl::Exact,
        matmul_impl: crate::MatmulImpl::Exact,
        exec_mode: crate::ExecMode::Exact,
        install_in_progress: false,
        checkpoint_every: 0,
        checkpoint_mask: None,
        steer: None,
        decoder_prefix: p,
        lm_head_prefix,
        qwen4: None,
        llama4: None,
        inkling2: None,
        muse: None,
        gemma4: Some(Box::new(Gemma4Extra {
            config: g4,
            topology,
            ple: ple_model,
            rope_freqs_global,
            layers: extra_layers,
        })),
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
    })
}
