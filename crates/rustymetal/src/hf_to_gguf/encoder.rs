//! Encoder planning for [`super::convert_hf_dir`].

use super::encoder_st::discover_st_and_plan_dense;
use super::encoder_tensors::{check_encoder_completeness, plan_root_tensors};
use super::hybrid_moe::check_rope_config;
use super::tokenizer::tokenizer_metadata;
use super::{
    Conversion, ConvertOptions, HfArch, ferr, metadata, sampling_metadata, shard_paths, unsup,
};
use crate::bert::Pooling;
use crate::gguf::{GgmlType, Value};
use crate::json::Json;
use crate::safetensors::SafeTensors;
use crate::{Device, Result};
use std::path::Path;

/// Parsed encoder configuration and SentenceTransformers pooling/normalisation state.
pub(super) struct EncParams {
    pub arch: HfArch,
    pub layers: usize,
    pub ctx: usize,
    pub hidden: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub pad_token_id: u32,
    pub type_vocab_size: usize,
    pub eps: f32,
    pub default_pooling: Pooling,
    pub normalize_by_default: bool,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub rope_theta_swa: f64,
    pub sliding_window: usize,
    pub rel_buckets: usize,
    pub is_gated_act: bool,
}

/// Detect a supported encoder architecture from `config.json` (`architectures[0]` first, falling
/// back to `model_type` when `architectures` is omitted). Unsupported encoder families
/// (`modernbert`, `neobert`), cross-encoder rerankers, and causal
/// `gemma3_text` fail closed with `Error::Unsupported`; non-encoder configs return `Ok(None)`.
pub(super) fn detect_encoder_arch(cfg: &Json) -> Result<Option<HfArch>> {
    let has_ce_marker = cfg
        .get("sbert_ce_default_activation_function")
        .is_some_and(|v| !v.is_null());
    let model_type = cfg.get("model_type").filter(|v| !v.is_null());
    let mt = model_type.and_then(Json::as_str);
    let jina_model_type = matches!(mt, Some("jina_bert" | "jina-bert-v2"));
    let jina_bert_config = mt == Some("bert")
        && (cfg.get("position_embedding_type").and_then(Json::as_str) == Some("alibi")
            || cfg.get("feed_forward_type").and_then(Json::as_str) == Some("geglu"));
    let check_absolute_encoder = || -> Result<()> {
        if let Some(m @ ("modernbert" | "neobert" | "jina_bert" | "jina-bert-v2")) = mt {
            return Err(unsup(format!("encoder model_type {m:?} has no GGUF target")));
        }
        if cfg
            .get("position_embedding_type")
            .and_then(Json::as_str)
            .is_some_and(|p| p != "absolute")
        {
            return Err(unsup("non-absolute encoder position_embedding_type"));
        }
        if cfg.get("feed_forward_type").is_some_and(|v| !v.is_null()) {
            return Err(unsup("encoder feed_forward_type is not supported"));
        }
        Ok(())
    };

    if let Some(archs_val) = cfg.get("architectures").filter(|v| !v.is_null()) {
        let arr = archs_val
            .as_array()
            .ok_or_else(|| ferr("config.json architectures is not an array"))?;
        if let Some(first) = arr.first() {
            let a = first
                .as_str()
                .ok_or_else(|| ferr("config.json architectures[0] is not a string"))?;
            if a.ends_with("ForSequenceClassification") || has_ce_marker {
                return Err(unsup(format!("reranker / sequence-classification architecture {a:?}")));
            }
            if mt == Some("eurobert") && !matches!(a, "EuroBertModel" | "EuroBertForMaskedLM") {
                return Err(unsup(format!("encoder architecture {a:?} has no GGUF target")));
            }
            return match a {
                "EuroBertModel" | "EuroBertForMaskedLM" if model_type.is_none() || mt == Some("eurobert") => {
                    Ok(Some(HfArch::EuroBert))
                }
                "JinaBertModel" | "JinaBertForMaskedLM"
                    if model_type.is_none() || mt == Some("bert") || jina_model_type =>
                {
                    Ok(Some(HfArch::JinaBertV2))
                }
                "BertModel" if jina_model_type || jina_bert_config => Ok(Some(HfArch::JinaBertV2)),
                "BertModel" => {
                    check_absolute_encoder()?;
                    Ok(Some(HfArch::Bert))
                }
                "RobertaModel" | "XLMRobertaModel" | "CamembertModel" => {
                    check_absolute_encoder()?;
                    Ok(Some(HfArch::Roberta))
                }
                "NomicBertModel" => Ok(Some(HfArch::NomicBert)),
                "T5EncoderModel" => Ok(Some(HfArch::T5Encoder)),
                "Gemma3TextModel" | "Gemma3BidirectionalModel" => {
                    if cfg.get("is_causal").and_then(Json::as_bool) == Some(true)
                        || cfg.get("use_bidirectional_attention").and_then(Json::as_bool) == Some(false)
                    {
                        return Err(unsup(format!("causal {a} is not a gemma-embedding encoder")));
                    }
                    Ok(Some(HfArch::GemmaEmbedding))
                }
                "ModernBertModel"
                | "ModernBertForMaskedLM"
                | "NeoBERT"
                | "NeoBERTLMHead"
                | "NeoBertModel"
                | "EuroBertModel"
                | "EuroBertForMaskedLM"
                | "JinaBertModel"
                | "JinaBertForMaskedLM" => {
                    Err(unsup(format!("encoder architecture {a:?} has no GGUF target")))
                }
                _ => Ok(None),
            };
        }
    }

    if has_ce_marker {
        return Err(unsup("cross-encoder reranker checkpoints"));
    }
    match mt {
        Some("eurobert") => Ok(Some(HfArch::EuroBert)),
        _ if jina_model_type || jina_bert_config => Ok(Some(HfArch::JinaBertV2)),
        Some("bert") => {
            check_absolute_encoder()?;
            Ok(Some(HfArch::Bert))
        }
        Some("roberta" | "xlm-roberta" | "camembert") => {
            check_absolute_encoder()?;
            Ok(Some(HfArch::Roberta))
        }
        Some("nomic_bert" | "nomic-bert") => Ok(Some(HfArch::NomicBert)),
        Some("t5") => Ok(Some(HfArch::T5Encoder)),
        Some("gemma3_text") => {
            if cfg.get("use_bidirectional_attention").and_then(Json::as_bool) == Some(true)
                || cfg.get("is_causal").and_then(Json::as_bool) == Some(false)
            {
                Ok(Some(HfArch::GemmaEmbedding))
            } else {
                Err(unsup("gemma3_text without use_bidirectional_attention = true is causal"))
            }
        }
        Some(m @ ("modernbert" | "neobert")) => {
            Err(unsup(format!("encoder model_type {m:?} has no GGUF target")))
        }
        _ => Ok(None),
    }
}

fn opt_usize(cfg: &Json, key: &str) -> Result<Option<usize>> {
    match cfg.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .map(Some)
            .ok_or_else(|| ferr(format!("config.json {key} is not a non-negative integer"))),
    }
}

fn opt_f64(cfg: &Json, key: &str) -> Result<Option<f64>> {
    match cfg.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| ferr(format!("config.json {key} is not a finite number"))),
    }
}

fn opt_bool(cfg: &Json, key: &str) -> Result<Option<bool>> {
    match cfg.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| ferr(format!("config.json {key} is not a boolean"))),
    }
}

fn need_pos(v: Option<usize>, name: &str) -> Result<usize> {
    v.filter(|&x| x > 0).ok_or_else(|| ferr(format!("config.json lacks positive {name}")))
}

fn parse_pad(cfg: &Json, default_pad: u32) -> Result<u32> {
    Ok(opt_usize(cfg, "pad_token_id")?
        .map(|v| u32::try_from(v).map_err(|_| ferr("pad_token_id overflows u32")))
        .transpose()?
        .unwrap_or(default_pad))
}

fn parse_encoder_hparams(cfg: &Json, arch: HfArch) -> Result<EncParams> {
    for k in ["quantization_config", "quantization", "text_config", "vision_config", "audio_config"] {
        if cfg.get(k).is_some_and(|v| !v.is_null()) {
            return Err(unsup("multimodal or quantised checkpoints"));
        }
    }
    match arch {
        HfArch::Bert | HfArch::Roberta | HfArch::NomicBert | HfArch::EuroBert | HfArch::JinaBertV2 => {
            parse_bert_hparams(cfg, arch)
        }
        HfArch::T5Encoder => parse_t5_hparams(cfg),
        HfArch::GemmaEmbedding => parse_gemma_hparams(cfg),
        _ => Err(unsup("non-encoder architecture")),
    }
}

fn parse_bert_hparams(cfg: &Json, arch: HfArch) -> Result<EncParams> {
    if arch == HfArch::NomicBert && opt_bool(cfg, "prenorm")? == Some(true) {
        return Err(unsup("nomic_bert prenorm = true is not supported"));
    }
    if opt_bool(cfg, "parallel_block")? == Some(true) {
        return Err(unsup("parallel_block = true is not supported"));
    }
    if opt_bool(cfg, "causal")? == Some(true)
        || opt_bool(cfg, "is_decoder")? == Some(true)
        || opt_bool(cfg, "is_causal")? == Some(true)
    {
        return Err(unsup("causal / decoder BERT is not supported"));
    }
    if cfg.get("rotary_emb_scale_base").is_some_and(|v| !v.is_null()) {
        return Err(unsup("XPos rotary_emb_scale_base is not supported"));
    }
    if arch == HfArch::JinaBertV2 {
        if let Some(pos) = cfg.get("position_embedding_type").filter(|v| !v.is_null()) {
            match pos.as_str() {
                Some("alibi") => {}
                Some("absolute") => {
                    return Err(unsup(r#"jina-bert-v2 requires position_embedding_type "alibi" (got "absolute")"#));
                }
                _ => return Err(unsup("non-absolute encoder position_embedding_type")),
            }
        }
        if let Some(ffn) = cfg.get("feed_forward_type").filter(|v| !v.is_null()) {
            let f = ffn.as_str().ok_or_else(|| ferr("config.json feed_forward_type must be a string"))?;
            if f != "geglu" {
                return Err(unsup(format!("encoder feed_forward_type {f:?} is not supported")));
            }
        }
    }
    if arch == HfArch::EuroBert {
        if let Some(v) = cfg.get("hidden_act").filter(|v| !v.is_null()) {
            let act = v.as_str().ok_or_else(|| ferr("config.json hidden_act must be a string"))?;
            if !matches!(act, "silu" | "swiglu" | "gated-silu") {
                return Err(unsup(format!("eurobert hidden_act {act:?}")));
            }
        }
    } else if arch != HfArch::NomicBert {
        if let Some(act) = cfg.get("hidden_activation").or_else(|| cfg.get("hidden_act")).filter(|v| !v.is_null()) {
            let s = act.as_str().ok_or_else(|| ferr("config.json hidden_act must be a string"))?;
            if !matches!(s, "gelu" | "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast") {
                return Err(unsup(format!("encoder hidden_act {s:?}")));
            }
        }
    } else {
        let act = cfg
            .get("activation_function")
            .or_else(|| cfg.get("hidden_act"))
            .filter(|v| !v.is_null())
            .map(|v| v.as_str().ok_or_else(|| ferr("config.json activation_function must be a string")))
            .transpose()?
            .unwrap_or("swiglu");
        if !matches!(act, "swiglu" | "silu" | "gated-silu") {
            return Err(unsup(format!("nomic_bert activation_function {act:?}")));
        }
    }

    let hidden = need_pos(opt_usize(cfg, "hidden_size")?.or(opt_usize(cfg, "n_embd")?), "hidden_size / n_embd")?;
    let layers = need_pos(opt_usize(cfg, "num_hidden_layers")?.or(opt_usize(cfg, "n_layer")?), "num_hidden_layers / n_layer")?;
    let heads = need_pos(opt_usize(cfg, "num_attention_heads")?.or(opt_usize(cfg, "n_head")?), "num_attention_heads / n_head")?;
    if !hidden.is_multiple_of(heads) {
        return Err(ferr("hidden_size is not divisible by num_attention_heads"));
    }
    let head_dim = need_pos(Some(opt_usize(cfg, "head_dim")?.unwrap_or(hidden / heads)), "head_dim")?;
    let kv_heads = need_pos(Some(opt_usize(cfg, "num_key_value_heads")?.unwrap_or(heads)), "num_key_value_heads")?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(ferr("num_key_value_heads must divide num_attention_heads"));
    }
    let ff = opt_usize(cfg, "intermediate_size")?.or(opt_usize(cfg, "n_inner")?);
    let ff = need_pos(ff.or_else(|| hidden.checked_mul(4)), "intermediate_size")?;
    let vocab_size = need_pos(opt_usize(cfg, "vocab_size")?, "vocab_size")?;
    let ctx = need_pos(Some(opt_usize(cfg, "max_position_embeddings")?.or(opt_usize(cfg, "n_positions")?).unwrap_or(512)), "max_position_embeddings")?;
    let type_vocab_size = match arch {
        HfArch::EuroBert => 0,
        HfArch::Roberta => opt_usize(cfg, "type_vocab_size")?.unwrap_or(1),
        _ => opt_usize(cfg, "type_vocab_size")?.unwrap_or(2),
    };
    let pad_token_id = parse_pad(cfg, if arch == HfArch::Roberta { 1 } else { 0 })?;
    let default_eps = match arch {
        HfArch::EuroBert => 1e-6,
        HfArch::Roberta => 1e-5,
        _ => 1e-12,
    };
    let eps = if matches!(arch, HfArch::EuroBert | HfArch::JinaBertV2) {
        // Match BertConfig's first-key precedence, including an explicit null.
        let key = ["norm_eps", "rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon"]
            .into_iter()
            .find(|key| cfg.get(key).is_some())
            .unwrap_or("layer_norm_eps");
        opt_f64(cfg, key)?
    } else {
        opt_f64(cfg, "norm_eps")?
            .or(opt_f64(cfg, "rms_norm_eps")?)
            .or(opt_f64(cfg, "layer_norm_eps")?)
            .or(opt_f64(cfg, "layer_norm_epsilon")?)
    }
    .unwrap_or(default_eps) as f32;

    let (rotary_dim, rope_theta) = if arch == HfArch::EuroBert {
        check_rope_config(cfg, arch)?;
        if !head_dim.is_multiple_of(2) {
            return Err(ferr("odd head_dim"));
        }
        (head_dim, opt_f64(cfg, "rope_theta")?.unwrap_or(250_000.0))
    } else if arch == HfArch::NomicBert {
        if opt_bool(cfg, "rotary_emb_interleaved")? == Some(true) {
            return Err(unsup("nomic_bert rotary_emb_interleaved = true"));
        }
        if cfg.get("rotary_scaling_factor").is_some_and(|v| !v.is_null()) {
            return Err(unsup("nomic_bert rotary_scaling_factor (RoPE scaling is not converted)"));
        }
        check_rope_config(cfg, arch)?;
        let frac = opt_f64(cfg, "rotary_emb_fraction")?.unwrap_or(1.0);
        if frac <= 0.0 || frac > 1.0 {
            return Err(unsup(format!("nomic_bert rotary_emb_fraction {frac}")));
        }
        let rd = crate::rope::rotary_dim(head_dim, frac)?;
        let theta = opt_f64(cfg, "rotary_emb_base")?.or(opt_f64(cfg, "rope_theta")?).unwrap_or(10_000.0);
        (rd, theta)
    } else {
        (0, 10_000.0)
    };
    let normalize_by_default = matches!(arch, HfArch::NomicBert | HfArch::EuroBert | HfArch::JinaBertV2);
    let default_pooling = match cfg.get("emb_pooler").or_else(|| cfg.get("classifier_pooling")).and_then(Json::as_str) {
        Some("mean") => Pooling::Mean,
        Some("cls") => Pooling::Cls,
        _ if normalize_by_default => Pooling::Mean,
        _ => Pooling::Cls,
    };
    Ok(EncParams {
        arch, layers, ctx, hidden, ff, heads, kv_heads, head_dim, vocab_size, pad_token_id,
        type_vocab_size, eps, default_pooling, normalize_by_default,
        rotary_dim, rope_theta, rope_theta_swa: 10_000.0, sliding_window: 0, rel_buckets: 0, is_gated_act: false,
    })
}

fn parse_t5_hparams(cfg: &Json) -> Result<EncParams> {
    let hidden = need_pos(opt_usize(cfg, "d_model")?, "d_model")?;
    let head_dim = need_pos(Some(opt_usize(cfg, "d_kv")?.unwrap_or(64)), "d_kv")?;
    let ff = need_pos(opt_usize(cfg, "d_ff")?, "d_ff")?;
    let layers = need_pos(opt_usize(cfg, "num_layers")?.or(opt_usize(cfg, "num_hidden_layers")?), "num_layers")?;
    let heads = need_pos(opt_usize(cfg, "num_heads")?.or(opt_usize(cfg, "num_attention_heads")?), "num_heads")?;
    let vocab_size = need_pos(opt_usize(cfg, "vocab_size")?, "vocab_size")?;
    let ctx = need_pos(Some(opt_usize(cfg, "n_positions")?.or(opt_usize(cfg, "max_position_embeddings")?).unwrap_or(512)), "n_positions")?;
    let pad_token_id = parse_pad(cfg, 0)?;
    let eps = opt_f64(cfg, "layer_norm_epsilon")?.unwrap_or(1e-6) as f32;
    let rel_buckets = need_pos(Some(opt_usize(cfg, "relative_attention_num_buckets")?.unwrap_or(32)), "relative_attention_num_buckets")?;
    let max_dist = opt_usize(cfg, "relative_attention_max_distance")?.unwrap_or(128);
    if max_dist != 128 {
        return Err(unsup(format!("t5 relative_attention_max_distance {max_dist} != 128")));
    }
    let proj_gated = match cfg.get("feed_forward_proj").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_str().ok_or_else(|| ferr("feed_forward_proj must be a string"))? {
            "relu" => Some(false),
            "gated-gelu" | "gated-gelu_new" | "gated-gelu_pytorch_tanh" => Some(true),
            other => return Err(unsup(format!("t5 feed_forward_proj {other:?}"))),
        },
    };
    let explicit_gated = opt_bool(cfg, "is_gated_act")?;
    if let (Some(a), Some(b)) = (explicit_gated, proj_gated)
        && a != b
    {
        return Err(ferr("t5 is_gated_act contradicts feed_forward_proj"));
    }
    let is_gated_act = explicit_gated.or(proj_gated).unwrap_or(false);
    Ok(EncParams {
        arch: HfArch::T5Encoder, layers, ctx, hidden, ff, heads, kv_heads: heads, head_dim,
        vocab_size, pad_token_id, type_vocab_size: 0, eps, default_pooling: Pooling::Mean,
        normalize_by_default: false, rotary_dim: 0, rope_theta: 10_000.0, rope_theta_swa: 10_000.0,
        sliding_window: 0, rel_buckets, is_gated_act,
    })
}

fn parse_gemma_hparams(cfg: &Json) -> Result<EncParams> {
    check_rope_config(cfg, HfArch::GemmaEmbedding)?;
    let hidden = need_pos(opt_usize(cfg, "hidden_size")?, "hidden_size")?;
    let layers = need_pos(opt_usize(cfg, "num_hidden_layers")?, "num_hidden_layers")?;
    let heads = need_pos(opt_usize(cfg, "num_attention_heads")?, "num_attention_heads")?;
    let kv_heads = need_pos(Some(opt_usize(cfg, "num_key_value_heads")?.unwrap_or(heads)), "num_key_value_heads")?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(ferr("num_key_value_heads must divide num_attention_heads"));
    }
    let head_dim = need_pos(Some(opt_usize(cfg, "head_dim")?.unwrap_or(hidden / heads)), "head_dim")?;
    if !head_dim.is_multiple_of(2) {
        return Err(ferr("odd head_dim"));
    }
    let ff = need_pos(opt_usize(cfg, "intermediate_size")?, "intermediate_size")?;
    let vocab_size = need_pos(opt_usize(cfg, "vocab_size")?, "vocab_size")?;
    let ctx = need_pos(Some(opt_usize(cfg, "max_position_embeddings")?.unwrap_or(2048)), "max_position_embeddings")?;
    let pad_token_id = parse_pad(cfg, 0)?;
    let eps = opt_f64(cfg, "rms_norm_eps")?.unwrap_or(1e-6) as f32;
    let sliding_window = opt_usize(cfg, "sliding_window")?.unwrap_or(512);
    let pattern = opt_usize(cfg, "sliding_window_pattern")?.unwrap_or(6);
    if pattern != 6 {
        return Err(unsup(format!("gemma3_text sliding_window_pattern {pattern} != 6")));
    }
    if let Some(q_scalar) = opt_f64(cfg, "query_pre_attn_scalar")?
        && (q_scalar as f32).to_bits() != (head_dim as f32).to_bits()
    {
        return Err(unsup(format!("gemma3_text query_pre_attn_scalar {q_scalar} != head_dim {head_dim}")));
    }
    let rope_theta = opt_f64(cfg, "rope_theta")?.unwrap_or(1_000_000.0);
    let rope_theta_swa = opt_f64(cfg, "rope_local_base_freq")?.unwrap_or(10_000.0);
    Ok(EncParams {
        arch: HfArch::GemmaEmbedding, layers, ctx, hidden, ff, heads, kv_heads, head_dim,
        vocab_size, pad_token_id, type_vocab_size: 0, eps, default_pooling: Pooling::Mean,
        normalize_by_default: true, rotary_dim: head_dim, rope_theta, rope_theta_swa,
        sliding_window, rel_buckets: 0, is_gated_act: false,
    })
}

fn pooling_code(p: Pooling) -> u32 {
    match p {
        Pooling::None => 0,
        Pooling::Mean => 1,
        Pooling::Cls => 2,
        Pooling::Last => 3,
    }
}

/// Plan the conversion of an encoder directory `dir` (no tensor data is read yet).
pub(super) fn plan(
    dir: &Path,
    opts: &ConvertOptions,
    arch: HfArch,
    cfg: &Json,
) -> Result<Conversion> {
    let mut hp = parse_encoder_hparams(cfg, arch)?;
    let mut shards = Vec::new();
    for p in shard_paths(dir)? {
        shards.push(SafeTensors::open(&p, Device::Cpu)?);
    }
    let (mut tensors, mut sources) = plan_root_tensors(&shards, &hp, opts.outtype)?;
    discover_st_and_plan_dense(dir, &mut hp, opts.outtype, &mut shards, &mut tensors, &mut sources)?;
    check_encoder_completeness(&tensors, &hp)?;

    let a = arch.gguf_name();
    let k = |s: &str| format!("{a}.{s}");
    let u = |x: usize| Value::U32(x as u32);
    let total: u64 = tensors.iter().map(|t| t.dims.iter().product::<usize>() as u64).sum();
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(a.into())),
        ("general.type".into(), Value::String("model".into())),
    ];
    md.extend(sampling_metadata(dir)?);
    md.extend(metadata::name_metadata(dir, cfg, opts.name.as_deref(), total)?);

    md.push((k("block_count"), u(hp.layers)));
    md.push((k("context_length"), u(hp.ctx)));
    md.push((k("embedding_length"), u(hp.hidden)));
    md.push((k("feed_forward_length"), u(hp.ff)));
    md.push((k("attention.head_count"), u(hp.heads)));
    match arch {
        HfArch::Bert | HfArch::Roberta | HfArch::NomicBert | HfArch::EuroBert | HfArch::JinaBertV2 => {
            md.push((k("attention.head_count_kv"), u(hp.kv_heads)));
            md.push((k("attention.key_length"), u(hp.head_dim)));
            let eps_key = if arch == HfArch::EuroBert {
                "attention.layer_norm_rms_epsilon"
            } else {
                "attention.layer_norm_epsilon"
            };
            md.push((k(eps_key), Value::F32(hp.eps)));
            md.push((k("attention.causal"), Value::Bool(false)));
            md.push((k("pooling_type"), Value::U32(pooling_code(hp.default_pooling))));
            md.push((k("normalize_by_default"), Value::Bool(hp.normalize_by_default)));
            md.push((k("vocab_size"), u(hp.vocab_size)));
            if matches!(arch, HfArch::NomicBert | HfArch::EuroBert) {
                md.push((k("rope.dimension_count"), u(hp.rotary_dim)));
                md.push((k("rope.freq_base"), Value::F32(hp.rope_theta as f32)));
                md.push((k("rope.scaling.type"), Value::String("none".into())));
            }
        }
        HfArch::T5Encoder => {
            md.push((k("attention.key_length"), u(hp.head_dim)));
            md.push((k("attention.relative_buckets_count"), u(hp.rel_buckets)));
            md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(hp.eps)));
            md.push((k("pooling_type"), Value::U32(pooling_code(hp.default_pooling))));
            md.push((k("normalize_by_default"), Value::Bool(hp.normalize_by_default)));
            md.push((k("vocab_size"), u(hp.vocab_size)));
        }
        HfArch::GemmaEmbedding => {
            md.push((k("attention.head_count_kv"), u(hp.kv_heads)));
            md.push((k("attention.key_length"), u(hp.head_dim)));
            md.push((k("attention.value_length"), u(hp.head_dim)));
            md.push((k("attention.sliding_window"), u(hp.sliding_window)));
            md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(hp.eps)));
            md.push((k("rope.freq_base"), Value::F32(hp.rope_theta as f32)));
            md.push((k("rope.freq_base_swa"), Value::F32(hp.rope_theta_swa as f32)));
            md.push((k("pooling_type"), Value::U32(pooling_code(hp.default_pooling))));
            md.push((k("normalize_by_default"), Value::Bool(hp.normalize_by_default)));
            md.push((k("vocab_size"), u(hp.vocab_size)));
        }
        _ => {}
    }

    let ftype = match opts.outtype {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        _ => 32,
    };
    md.push(("general.file_type".into(), Value::U32(ftype)));
    md.push(("general.quantization_version".into(), Value::U32(2)));
    let emit_token_type_count = matches!(arch, HfArch::Bert | HfArch::Roberta | HfArch::NomicBert)
        || (arch == HfArch::JinaBertV2 && tensors.iter().any(|t| t.name == "token_types.weight"));
    if emit_token_type_count && hp.type_vocab_size > 0 {
        md.push(("tokenizer.ggml.token_type_count".into(), u(hp.type_vocab_size)));
    }
    let mut tok_md = tokenizer_metadata(dir, arch, hp.vocab_size, cfg, opts.pre_tokenizer.as_deref())?;
    if let Some((_, slot)) = tok_md.iter_mut().find(|(k, _)| k == "tokenizer.ggml.padding_token_id") {
        if matches!(arch, HfArch::EuroBert | HfArch::JinaBertV2)
            || cfg.get("pad_token_id").is_some_and(|v| !v.is_null())
        {
            *slot = Value::U32(hp.pad_token_id);
        }
    } else {
        tok_md.push(("tokenizer.ggml.padding_token_id".into(), Value::U32(hp.pad_token_id)));
    }
    md.extend(tok_md);

    Ok(Conversion::from_parts(arch, md, tensors, shards, sources))
}
