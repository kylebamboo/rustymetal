//! Streaming `hf_to_gguf` converter for NemoChonk (`nemochonk` / `nemotron_shortcut`, Mistral 5
//! Nano 95B & Flash 422B): zero `mmap`, zero `unsafe`, `<= 1.5 GiB` slab streaming via chunked
//! [`GgufWriter`] + offset-sorted `FileExt::read_exact_at`.

mod io;
mod plan;

use super::{
    ConvertOptions, HfArch, PlannedTensor, ferr, metadata, read_json, read_json_opt,
    sampling_metadata, shard_paths, unsup,
};
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::json::Json;
use crate::nemochonk::{DEFAULT_RELU_CLAMP, NemoChonkFfnKind, WIDE_RESIDUAL_MAX_FORGET, WIDE_RESIDUAL_STREAMS};
use crate::{Error, Result};
use io::{HOUSEHOLDER_R, NcSource, visit_source};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Refuse unsupported container layouts (`FITQ`, `consolidated-*.safetensors`) before planning.
pub(super) fn check_unsupported_containers(dir: &Path) -> Result<()> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let mut has_consolidated = false;
    let mut has_model_st = false;
    for ent in entries.flatten() {
        let name = ent.file_name();
        let Some(s) = name.to_str() else { continue };
        let lower = s.to_ascii_lowercase();
        if lower.ends_with(".fitq") || lower.contains(".fitq.") {
            return Err(Error::Unsupported(
                "HF conversion: FITQ container format is not supported; use standard HF Safetensors or llama.cpp PR #35028 GGUF".into(),
            ));
        }
        if s.starts_with("consolidated") && s.ends_with(".safetensors") {
            has_consolidated = true;
        }
        if s.starts_with("model") && s.ends_with(".safetensors") {
            has_model_st = true;
        }
    }
    if let Some(cfg) = read_json_opt(&dir.join("config.json"))? {
        let qm = cfg
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(Json::as_str)
            .or_else(|| cfg.get("format").and_then(Json::as_str));
        if qm.is_some_and(|m| m.eq_ignore_ascii_case("fitq")) {
            return Err(Error::Unsupported(
                "HF conversion: FITQ container format is not supported; use standard HF Safetensors or llama.cpp PR #35028 GGUF".into(),
            ));
        }
    }
    if has_consolidated && !has_model_st {
        return Err(Error::Unsupported(
            "HF conversion: consolidated-*.safetensors checkpoints are not supported; use standard HF Safetensors or llama.cpp PR #35028 GGUF".into(),
        ));
    }
    Ok(())
}

/// Whether `root` (`config.json`) describes a NemoChonk / `nemotron_shortcut` model.
pub(super) fn is_nemochonk(root: &Json) -> bool {
    let mt = |j: &Json| {
        matches!(
            j.get("model_type").and_then(Json::as_str),
            Some("nemochonk" | "nemotron_shortcut")
        )
    };
    let arch = root
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str);
    mt(root)
        || root.get("text_config").is_some_and(mt)
        || matches!(
            arch,
            Some(
                "NemoChonkForCausalLM"
                    | "NemoChonkForConditionalGeneration"
                    | "NemotronShortcutForCausalLM"
                    | "NemotronShortcutForConditionalGeneration"
            )
        )
}

pub(crate) fn is_nemochonk_dir(dir: &Path) -> Result<bool> {
    let Some(cfg) = read_json_opt(&dir.join("config.json"))? else {
        return Ok(false);
    };
    Ok(is_nemochonk(&cfg))
}

pub(super) struct BlockInfo {
    pub(super) is_gdp: bool,
    pub(super) ffn: Option<NemoChonkFfnKind>,
}

pub(super) struct NcHparams {
    pub(super) hidden: usize,
    pub(super) vocab: usize,
    pub(super) ctx: usize,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) eps: f32,
    pub(super) dsa_eps: f32,
    pub(super) dsa_heads: usize,
    pub(super) dsa_dim: usize,
    pub(super) dsa_topk: usize,
    pub(super) gdp_heads: usize,
    pub(super) gdp_dk: usize,
    pub(super) gdp_dv: usize,
    pub(super) gdp_conv: usize,
    pub(super) gdp_decay_min: Option<f32>,
    pub(super) num_experts: usize,
    pub(super) top_k: usize,
    pub(super) shared_experts: usize,
    pub(super) latent_size: usize,
    pub(super) routed_scale: f32,
    pub(super) norm_topk: bool,
    pub(super) router_bias_space: String,
    pub(super) max_forget: f32,
    pub(super) blocks: Vec<BlockInfo>,
    pub(super) layer_to_block: Vec<usize>,
}

fn parse_pattern(pattern: &str, ff_dense: usize, ff_exp: usize) -> Result<(Vec<BlockInfo>, Vec<usize>)> {
    let bytes = pattern.as_bytes();
    let mut i = 0usize;
    let mut blocks = Vec::new();
    let mut layer_to_block = Vec::with_capacity(bytes.len());
    while i < bytes.len() {
        let is_gdp = match bytes[i] {
            b'M' => true,
            b'*' => false,
            other => return Err(ferr(format!("invalid NemoChonk hybrid_layer_pattern char {:?}", other as char))),
        };
        let bid = blocks.len();
        layer_to_block.push(bid);
        i += 1;
        let ffn = if i < bytes.len() && matches!(bytes[i], b'-' | b'E') {
            let f = if bytes[i] == b'-' {
                NemoChonkFfnKind::Dense(ff_dense)
            } else {
                NemoChonkFfnKind::Moe(ff_exp)
            };
            layer_to_block.push(bid);
            i += 1;
            Some(f)
        } else {
            None
        };
        blocks.push(BlockInfo { is_gdp, ffn });
    }
    if blocks.is_empty() {
        return Err(ferr("empty NemoChonk hybrid_layer_pattern"));
    }
    Ok((blocks, layer_to_block))
}

pub(crate) fn hf_layer_to_block(pattern: &str) -> Result<(usize, Vec<usize>)> {
    let (blocks, layers) = parse_pattern(pattern, 0, 0)?;
    Ok((blocks.len(), layers))
}

fn parse_hparams(root: &Json) -> Result<(NcHparams, Json)> {
    let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
    let get_u = |obj: &Json, keys: &[&str]| -> Option<usize> {
        keys.iter().find_map(|k| obj.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()))
    };
    let need_u = |obj: &Json, keys: &[&str]| -> Result<usize> {
        get_u(obj, keys).ok_or_else(|| ferr(format!("config.json lacks {}", keys[0])))
    };
    let get_f = |obj: &Json, keys: &[&str]| -> Option<f64> {
        keys.iter().find_map(|k| obj.get(k).and_then(Json::as_f64))
    };

    let hidden = need_u(cfg, &["hidden_size", "dim"])?;
    let vocab = need_u(cfg, &["vocab_size"])?;
    let ctx = get_u(cfg, &["max_position_embeddings"]).unwrap_or(1_048_576);
    let heads = need_u(cfg, &["num_attention_heads", "n_heads"])?;
    let kv_heads = get_u(cfg, &["num_key_value_heads", "n_kv_heads"]).unwrap_or(1);
    let head_dim = get_u(cfg, &["head_dim"]).unwrap_or(hidden / heads.max(1));
    let ff_dense = get_u(cfg, &["intermediate_size", "hidden_dim"]).unwrap_or(0);
    let eps = get_f(cfg, &["rms_norm_eps", "norm_eps"]).unwrap_or(1e-5) as f32;

    if let Some(c) = get_f(cfg, &["squared_relu_tanh_clamp_scale", "activation_clamp_value"]) {
        let cf = c as f32;
        if !cf.is_finite() || cf <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "nemochonk: ClampedReLU2 clamp {cf} must be finite and > 0"
            )));
        }
        if (cf - DEFAULT_RELU_CLAMP).abs() > 1e-6 {
            return Err(unsup(format!(
                "nemochonk: ClampedReLU2 clamp {cf} is not supported (expected {DEFAULT_RELU_CLAMP})"
            )));
        }
    }

    let gdp_obj = cfg.get("gdp").unwrap_or(cfg);
    let gdp_groups = need_u(gdp_obj, &["n_qk_heads", "gdp_num_groups", "num_groups"])?;
    let gdp_heads = get_u(gdp_obj, &["n_v_heads", "gdp_num_heads", "num_heads"]).unwrap_or(gdp_groups);
    if gdp_groups != gdp_heads {
        return Err(Error::Format(format!(
            "nemochonk: gdp num_groups {gdp_groups} must equal num_heads {gdp_heads}"
        )));
    }
    let gdp_dk = get_u(gdp_obj, &["qk_head_dim", "gdp_key_head_dim"]).unwrap_or(128);
    let gdp_dv = get_u(gdp_obj, &["v_head_dim", "gdp_head_dim"]).unwrap_or(64);
    let gdp_conv = get_u(gdp_obj, &["conv_kernel_size", "gdp_conv_kernel"]).unwrap_or(4);
    let gdp_r = get_u(gdp_obj, &["num_householder", "gdp_num_householder"]).unwrap_or(HOUSEHOLDER_R);
    if gdp_r != HOUSEHOLDER_R {
        return Err(unsup(format!("NemoChonk num_householder={gdp_r} (expected {HOUSEHOLDER_R})")));
    }
    let gdp_decay_min = gdp_obj
        .get("decay")
        .and_then(|d| d.get("lower_bound"))
        .and_then(Json::as_f64)
        .or_else(|| get_f(cfg, &["gdp_decay_min"]))
        .map(|v| v as f32);

    let dsa_obj = cfg.get("dsa").unwrap_or(cfg);
    let dsa_heads = get_u(dsa_obj, &["n_heads", "indexer_n_heads"]).unwrap_or(4);
    let dsa_dim = get_u(dsa_obj, &["head_dim", "indexer_head_dim"]).unwrap_or(128);
    let dsa_topk = get_u(dsa_obj, &["topk", "indexer_topk"]).unwrap_or(2048);
    let dsa_eps = get_f(dsa_obj, &["norm_eps", "indexer_norm_eps"]).unwrap_or(1e-6) as f32;

    let moe_obj = cfg.get("moe").unwrap_or(cfg);
    let num_experts = get_u(moe_obj, &["num_experts", "n_routed_experts"]).unwrap_or(0);
    let top_k = get_u(moe_obj, &["num_experts_per_tok"]).unwrap_or(1);
    let shared_experts = get_u(moe_obj, &["num_shared_experts", "n_shared_experts"]).unwrap_or(1);
    let ff_exp = get_u(moe_obj, &["expert_hidden_dim", "moe_intermediate_size"]).unwrap_or(0);
    let latent_size = get_u(moe_obj, &["expert_latent_dim", "moe_latent_size"]).unwrap_or(0);
    let routed_scale = get_f(moe_obj, &["routed_scale", "routed_scaling_factor"]).unwrap_or(1.0) as f32;
    let norm_topk = match moe_obj.get("renorm_strategy").and_then(Json::as_str) {
        Some("NORMALIZED_SIGMOID") => true,
        Some("SIGMOID") => false,
        Some(other) => return Err(unsup(format!("NemoChonk renorm_strategy {other:?}"))),
        None => moe_obj.get("norm_topk_prob").and_then(Json::as_bool).unwrap_or(true),
    };
    let router_bias_space = moe_obj
        .get("router_bias_space")
        .and_then(Json::as_str)
        .unwrap_or("score")
        .to_string();
    if router_bias_space != "score" {
        return Err(Error::Format(format!(
            "nemochonk: router_bias_space {router_bias_space:?} unsupported; only \"score\" is implemented"
        )));
    }
    let max_forget = cfg
        .get("residual")
        .and_then(|r| r.get("wide_residual"))
        .and_then(|w| w.get("retention"))
        .and_then(|r| r.get("max_forget"))
        .and_then(Json::as_f64)
        .map_or(WIDE_RESIDUAL_MAX_FORGET, |v| v as f32);

    let pattern = cfg
        .get("hybrid_layer_pattern")
        .and_then(Json::as_str)
        .ok_or_else(|| ferr("config.json lacks hybrid_layer_pattern"))?;
    let (blocks, layer_to_block) = parse_pattern(pattern, ff_dense, ff_exp)?;

    Ok((
        NcHparams {
            hidden,
            vocab,
            ctx,
            heads,
            kv_heads,
            head_dim,
            eps,
            dsa_eps,
            dsa_heads,
            dsa_dim,
            dsa_topk,
            gdp_heads,
            gdp_dk,
            gdp_dv,
            gdp_conv,
            gdp_decay_min,
            num_experts,
            top_k,
            shared_experts,
            latent_size,
            routed_scale,
            norm_topk,
            router_bias_space,
            max_forget,
            blocks,
            layer_to_block,
        },
        cfg.clone(),
    ))
}

/// Header-only plan and the open shard descriptors used for positioned payload reads.
pub(crate) struct NemoChonkSource {
    pub(crate) metadata: Vec<(String, Value)>,
    pub(crate) planned: Vec<PlannedTensor>,
    files: Vec<File>,
    sources: Vec<NcSource>,
}

impl NemoChonkSource {
    pub(crate) fn open(dir: &Path, opts: &ConvertOptions) -> Result<Self> {
        check_unsupported_containers(dir)?;
        Self::from_paths(dir, opts, &shard_paths(dir)?)
    }

    fn from_paths(dir: &Path, opts: &ConvertOptions, paths: &[PathBuf]) -> Result<Self> {
        if !matches!(opts.outtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            return Err(Error::InvalidArgument(format!("outtype {} (F32, F16 or BF16)", opts.outtype.name())));
        }
        let mut files: Vec<File> = paths.iter()
            .map(|p| crate::filemap::open_file_nonblocking(p).map_err(|e| Error::Io(format!("{}: {e}", p.display()))))
            .collect::<Result<_>>()?;
        let raw_cfg = read_json(&dir.join("config.json"))?;
        let (hp, cfg) = parse_hparams(&raw_cfg)?;
        let (planned, sources) = plan::plan_tensors(paths, &mut files, &hp, opts)?;
        let metadata = build_metadata(dir, &cfg, &hp, opts, &planned)?;
        Ok(Self { metadata, planned, files, sources })
    }

    pub(crate) fn visit_tensor_slabs(
        &self, i: usize, slab_rows: usize, visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let pt = self.planned.get(i).ok_or_else(|| Error::InvalidArgument(format!("no tensor {i}")))?;
        if slab_rows == 0 {
            return Err(Error::InvalidArgument("quantize: empty tensor slab".into()));
        }
        visit_source(&self.files, pt, &self.sources[i], slab_rows, visit)
    }
}

/// Convert a NemoChonk HF Safetensors directory directly to GGUF using header-only `File` I/O,
/// offset-sorted `FileExt::read_exact_at` slab streaming (`<= 1.5 GiB`), 0 `mmap`, and 0 `unsafe`.
pub(super) fn convert_dir(dir: &Path, output: &Path, opts: &ConvertOptions) -> Result<Vec<PlannedTensor>> {
    let out = crate::gguf_write::ReplacingFile::create(output)?;
    let paths = shard_paths(dir)?;
    let inputs = super::input_files(dir)?;
    if paths.iter().chain(&inputs).any(|p| std::fs::canonicalize(p).is_ok_and(|c| c == out.target())) {
        return Err(Error::InvalidArgument(format!("output {} is one of the input files", output.display())));
    }
    let src = NemoChonkSource::from_paths(dir, opts, &paths)?;
    let specs = src.planned.iter()
        .map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() })
        .collect();

    out.finish(|file| {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &src.metadata, specs)?;
        for i in 0..src.planned.len() {
            crate::gguf_write::check_interrupt()?;
            if let Some(h) = &opts.on_tensor {
                (h.0)(i);
                crate::gguf_write::check_interrupt()?;
            }
            w.begin_tensor()?;
            src.visit_tensor_slabs(i, usize::MAX, &mut |slab| w.write_tensor_chunk(slab))?;
            w.end_tensor()?;
        }
        w.finish()?;
        Ok(())
    })?;
    Ok(src.planned)
}

fn build_metadata(
    dir: &Path,
    cfg: &Json,
    hp: &NcHparams,
    opts: &ConvertOptions,
    planned: &[PlannedTensor],
) -> Result<Vec<(String, Value)>> {
    let a = HfArch::NemoChonk.gguf_name();
    let k = |s: &str| format!("{a}.{s}");
    let total: u64 = planned.iter().map(|t| t.dims.iter().product::<usize>() as u64).sum();
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(a.into())),
        ("general.type".into(), Value::String("model".into())),
    ];
    md.extend(sampling_metadata(dir)?);
    md.extend(metadata::name_metadata(dir, cfg, opts.name.as_deref(), total)?);

    let kv_arr: Vec<u32> = hp.blocks.iter().map(|b| if b.is_gdp { 0 } else { hp.kv_heads as u32 }).collect();
    let ff_arr: Vec<u32> = hp
        .blocks
        .iter()
        .map(|b| match b.ffn {
            Some(NemoChonkFfnKind::Dense(d)) => d as u32,
            _ => 0,
        })
        .collect();
    let ff_exp_arr: Vec<u32> = hp
        .blocks
        .iter()
        .map(|b| match b.ffn {
            Some(NemoChonkFfnKind::Moe(e)) => e as u32,
            _ => 0,
        })
        .collect();

    md.push((k("block_count"), Value::U32(hp.blocks.len() as u32)));
    md.push((k("context_length"), Value::U32(hp.ctx as u32)));
    md.push((k("embedding_length"), Value::U32(hp.hidden as u32)));
    md.push((k("vocab_size"), Value::U32(hp.vocab as u32)));
    md.push((k("attention.head_count"), Value::U32(hp.heads as u32)));
    md.push((k("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv_arr))));
    md.push((k("attention.key_length"), Value::U32(hp.head_dim as u32)));
    md.push((k("attention.value_length"), Value::U32(hp.head_dim as u32)));
    md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(hp.eps)));
    md.push((k("attention.layer_norm_epsilon"), Value::F32(hp.dsa_eps)));
    md.push((k("feed_forward_length"), Value::Array(ArrayValue::U32(ff_arr))));
    md.push((k("expert_feed_forward_length"), Value::Array(ArrayValue::U32(ff_exp_arr))));
    md.push((k("expert_count"), Value::U32(hp.num_experts as u32)));
    md.push((k("expert_used_count"), Value::U32(hp.top_k as u32)));
    md.push((k("expert_shared_count"), Value::U32(hp.shared_experts as u32)));
    md.push((k("expert_weights_scale"), Value::F32(hp.routed_scale)));
    md.push((k("expert_weights_norm"), Value::Bool(hp.norm_topk)));
    md.push((k("expert_gating_func"), Value::U32(2)));
    md.push((k("moe_latent_size"), Value::U32(hp.latent_size as u32)));
    md.push((k("router_bias_space"), Value::String(hp.router_bias_space.clone())));
    md.push((k("attention.indexer.head_count"), Value::U32(hp.dsa_heads as u32)));
    md.push((k("attention.indexer.key_length"), Value::U32(hp.dsa_dim as u32)));
    md.push((k("attention.indexer.top_k"), Value::U32(hp.dsa_topk as u32)));
    md.push((k("ssm.conv_kernel"), Value::U32(hp.gdp_conv as u32)));
    md.push((k("ssm.group_count"), Value::U32(hp.gdp_heads as u32)));
    md.push((k("ssm.state_size"), Value::U32(hp.gdp_dk as u32)));
    md.push((k("ssm.time_step_rank"), Value::U32(hp.gdp_heads as u32)));
    md.push((k("ssm.inner_size"), Value::U32((hp.gdp_heads * hp.gdp_dv) as u32)));
    if let Some(dmin) = hp.gdp_decay_min {
        md.push((k("ssm.decay_min"), Value::F32(dmin)));
    }
    md.push((k("hyper_connection.count"), Value::U32(WIDE_RESIDUAL_STREAMS as u32)));
    md.push(("general.file_type".into(), Value::U32(match opts.outtype {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        _ => 32,
    })));
    md.push(("general.quantization_version".into(), Value::U32(2)));
    let pre = opts.pre_tokenizer.as_deref().or(Some("tekken"));
    md.extend(super::tokenizer::tokenizer_metadata(dir, HfArch::NemoChonk, hp.vocab, cfg, pre)?);
    Ok(md)
}
