//! Multimodal tower stripping, `language_model` wrapper normalization, PLE protection, and
//! `config.json` / `model.safetensors.index.json` rewriting (`prune strip-vision` and
//! `hf-to-gguf --text-only`).

use super::safetensors_stream::{
    StreamReader, StreamTensorEntry, copy_atomic_file, write_atomic_bytes, write_safetensors_shard,
};
use crate::gguf_write::InterruptScope;
use crate::hf_to_gguf::TensorHook;
use crate::json::{self, Json};
use crate::{Error, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const CONFIG_FILE: &str = "config.json";
const SINGLE_SHARD: &str = "model.safetensors";
const INDEX_FILE: &str = "model.safetensors.index.json";

/// Exact multimodal tower & projector prefixes removed by `strip-vision` and `--text-only`.
pub const MULTIMODAL_SKIP_PREFIXES: [&str; 14] = [
    "vision_tower.",
    "vision_model.",
    "visual.",
    "audio_tower.",
    "multi_modal_projector.",
    "embed_vision.",
    "embed_audio.",
    "model.vision_tower.",
    "model.vision_model.",
    "model.visual.",
    "model.audio_tower.",
    "model.multi_modal_projector.",
    "model.embed_vision.",
    "model.embed_audio.",
];

/// Non-persistent rotary inverse-frequency suffix dropped during normalization.
pub const ROTARY_INV_FREQ_SUFFIX: &str = ".rotary_emb.inv_freq";

/// Whether `name` matches one of the 14 exact multimodal skip prefixes.
pub fn is_multimodal_skip_prefix(name: &str) -> bool {
    MULTIMODAL_SKIP_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Protected per-layer token embedding (PLE) patterns that must never be stripped:
/// `per_layer_token_embd.weight|.scale`, `blk.*.ple_*`, `embed_tokens_per_layer.weight`,
/// `per_layer_model_projection.weight`, `per_layer_projection.*`, `per_layer_input.*`.
pub fn is_protected(name: &str) -> bool {
    let exact_or_suffix = |pat: &str| {
        name == pat
            || name
                .strip_suffix(pat)
                .is_some_and(|prefix| prefix.ends_with('.'))
    };
    if exact_or_suffix("per_layer_token_embd.weight")
        || exact_or_suffix("per_layer_token_embd.scale")
        || exact_or_suffix("embed_tokens_per_layer.weight")
        || exact_or_suffix("per_layer_model_projection.weight")
    {
        return true;
    }
    let segs: Vec<&str> = name.split('.').collect();
    for (i, &seg) in segs.iter().enumerate() {
        if (seg == "per_layer_projection" || seg == "per_layer_input" || seg.starts_with("per_layer_input_"))
            && i + 1 < segs.len()
        {
            return true;
        }
        if seg == "blk" && i + 2 < segs.len() && !segs[i + 1].is_empty() && segs[i + 2].starts_with("ple_") {
            return true;
        }
    }
    false
}

/// Unwrap multimodal `language_model` wrapper prefixes to canonical causal-LM tensor names:
/// - `model.language_model.X` -> `model.X`
/// - `language_model.model.X` -> `model.X`
/// - `language_model.lm_head.X` -> `lm_head.X`
/// - `language_model.X` -> `X`
pub fn unwrap_language_model(name: &str) -> String {
    if let Some(x) = name.strip_prefix("model.language_model.") {
        format!("model.{x}")
    } else if let Some(x) = name.strip_prefix("language_model.model.") {
        format!("model.{x}")
    } else if let Some(x) = name.strip_prefix("language_model.lm_head.") {
        format!("lm_head.{x}")
    } else if let Some(x) = name.strip_prefix("language_model.") {
        x.to_string()
    } else {
        name.to_string()
    }
}

/// Whether a normalized tensor name still carries a residual multimodal prefix (`vision_`,
/// `visual.`, `audio_`, `multi_modal_`, `mm_projector`, at top level or under `model.`).
pub fn has_residual_multimodal_prefix(norm: &str) -> bool {
    let s = norm.strip_prefix("model.").unwrap_or(norm);
    s.starts_with("vision_")
        || s.starts_with("visual.")
        || s.starts_with("audio_")
        || s.starts_with("multi_modal_")
        || s.starts_with("mm_projector")
}

/// Normalize a checkpoint tensor name to its text-only name (`Ok(None)` when skipped by the exact
/// multimodal skip list or `.rotary_emb.inv_freq`).
///
/// Enforces:
/// 1. Protected-first check (`E1.4` if a protected PLE tensor would be stripped).
/// 2. Exact multimodal prefix & `.rotary_emb.inv_freq` removal.
/// 3. `language_model` wrapper unwrapping.
/// 4. Post-unwrap residual multimodal-prefix refusal (`E1.10`).
pub fn normalize(name: &str) -> Result<Option<String>> {
    let protected = is_protected(name);
    let unwrapped = unwrap_language_model(name);
    let skip_mm = is_multimodal_skip_prefix(name);
    let skip_inv = name.ends_with(ROTARY_INV_FREQ_SUFFIX);
    let residual_mm = is_multimodal_skip_prefix(&unwrapped) || has_residual_multimodal_prefix(&unwrapped);
    if protected {
        if skip_mm || skip_inv || residual_mm {
            return Err(Error::Unsupported(format!(
                "strip-vision: refusing to strip protected tensor {name:?}"
            )));
        }
        return Ok(Some(unwrapped));
    }
    if skip_mm || skip_inv {
        return Ok(None);
    }
    if residual_mm {
        return Err(Error::Unsupported(format!(
            "strip-vision: leftover non-text tensor {unwrapped:?} after normalization; refusing to write"
        )));
    }
    Ok(Some(unwrapped))
}

/// Promote `root.text_config` to a standalone text-only `config.json`, preserving top-level
/// `tie_word_embeddings` (and tokenizer/dtype/quantisation metadata) while mapping conditional-gen
/// wrapper `architectures` to the text causal-LM class.
pub fn promote_text_config(root: &Json) -> Result<Json> {
    let Some(Json::Object(tc_fields)) = root.get("text_config") else {
        return Err(Error::Format("strip-vision: config.json has no text_config".into()));
    };
    let mut kv: Vec<(String, Json)> = tc_fields
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "text_config" | "vision_config" | "audio_config"))
        .cloned()
        .collect();
    let has_non_null = |fields: &[(String, Json)], key: &str| {
        fields.iter().any(|(k, v)| k == key && !v.is_null())
    };
    for inherit in [
        "tie_word_embeddings",
        "_name_or_path",
        "transformers_version",
        "torch_dtype",
        "dtype",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "quantization_config",
        "quantization",
        "model_type",
    ] {
        if !has_non_null(&kv, inherit)
            && let Some(v) = root.get(inherit).filter(|v| !v.is_null())
        {
            kv.retain(|(k, _)| k != inherit);
            kv.push((inherit.into(), v.clone()));
        }
    }
    let keep_own_arch = kv
        .iter()
        .find(|(k, _)| k == "architectures")
        .and_then(|(_, v)| v.as_array())
        .and_then(|a| a.first())
        .and_then(Json::as_str)
        .is_some_and(|a| !a.ends_with("ForConditionalGeneration"));
    if !keep_own_arch {
        let mt = kv
            .iter()
            .find(|(k, _)| k == "model_type")
            .and_then(|(_, v)| v.as_str());
        let derived = mt.and_then(causal_arch_for_model_type).or_else(|| {
            root.get("architectures")
                .and_then(Json::as_array)
                .and_then(|a| a.first())
                .and_then(Json::as_str)
                .map(|a| match a.strip_suffix("ForConditionalGeneration") {
                    Some(stem) => format!("{stem}ForCausalLM"),
                    None => a.to_string(),
                })
        });
        if let Some(arch_name) = derived {
            kv.retain(|(k, _)| k != "architectures");
            kv.insert(0, ("architectures".into(), Json::Array(vec![Json::String(arch_name)])));
        }
    }
    Ok(Json::Object(kv))
}

fn causal_arch_for_model_type(mt: &str) -> Option<String> {
    let arch = match mt {
        "llama" => "LlamaForCausalLM",
        "mistral" => "MistralForCausalLM",
        "mixtral" => "MixtralForCausalLM",
        "phi3" => "Phi3ForCausalLM",
        "qwen2" => "Qwen2ForCausalLM",
        "qwen2_moe" => "Qwen2MoeForCausalLM",
        "qwen3" | "qwen3_vl_text" => "Qwen3ForCausalLM",
        "qwen3_moe" | "qwen3_vl_moe_text" => "Qwen3MoeForCausalLM",
        "qwen3_5" | "qwen3_5_text" => "Qwen3_5ForCausalLM",
        "qwen3_5_moe" | "qwen3_5_moe_text" => "Qwen3_5MoeForCausalLM",
        "mistral4" => "Mistral4ForCausalLM",
        "gemma4" | "gemma4_text" => "Gemma4ForCausalLM",
        "gemma3_text" => "Gemma3ForCausalLM",
        "llama4" => "Llama4ForCausalLM",
        _ => return None,
    };
    Some(arch.to_string())
}

/// Options for [`strip_vision_dir`].
#[derive(Clone, Debug, Default)]
pub struct StripVisionOptions {
    /// Optional per-tensor hook invoked immediately before each output tensor is streamed.
    pub on_tensor: Option<TensorHook>,
}

/// Summary returned by [`strip_vision_dir`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripVisionReport {
    pub stripped_tensors: usize,
    pub kept_tensors: usize,
    pub written_shards: usize,
    pub streamed_bytes: u64,
    pub released_bytes: u64,
}

struct PlannedTensor {
    out_name: String,
    dtype: String,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

struct ShardPlan {
    shard_name: String,
    tensors: Vec<PlannedTensor>,
}

pub(crate) fn create_new_output_dir(output: &Path, subcmd: &str) -> Result<()> {
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    }
    std::fs::create_dir(output).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            Error::InvalidArgument(format!("{subcmd}: output {} already exists", output.display()))
        } else {
            Error::Io(format!("{}: {e}", output.display()))
        }
    })
}

pub(crate) struct NewDirGuard<'a> {
    pub(crate) dir: &'a Path,
    pub(crate) armed: bool,
}

impl Drop for NewDirGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_dir_all(self.dir);
        }
    }
}

fn read_json_file(path: &Path) -> Result<Json> {
    let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok(json::parse_bytes(&bytes)?)
}

pub(crate) fn discover_shards_for(input: &Path, subcmd: &str) -> Result<(Option<Json>, Vec<String>)> {
    let idx_path = input.join(INDEX_FILE);
    if idx_path.is_file() {
        let idx = read_json_file(&idx_path)?;
        let map = idx
            .get("weight_map")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Format(format!("{}: missing weight_map object", idx_path.display())))?;
        let mut names = Vec::with_capacity(map.len());
        for (_, v) in map {
            let f = v.as_str().ok_or_else(|| {
                Error::Format(format!("{}: weight_map value is not a string", idx_path.display()))
            })?;
            if f.is_empty()
                || f.contains('/')
                || f.contains('\\')
                || f.starts_with('.')
                || !f.ends_with(".safetensors")
            {
                return Err(Error::Format(format!(
                    "{}: invalid shard file name {f:?}",
                    idx_path.display()
                )));
            }
            if !input.join(f).is_file() {
                return Err(Error::Format(format!(
                    "{}: shard {f:?} does not exist in {}",
                    idx_path.display(),
                    input.display()
                )));
            }
            names.push(f.to_string());
        }
        names.sort();
        names.dedup();
        if names.is_empty() {
            return Err(Error::Format(format!("{}: weight_map is empty", idx_path.display())));
        }
        return Ok((Some(idx), names));
    }
    if input.join(SINGLE_SHARD).is_file() {
        return Ok((None, vec![SINGLE_SHARD.to_string()]));
    }
    Err(Error::Format(format!(
        "{subcmd}: expected model.safetensors or model.safetensors.index.json in {}",
        input.display()
    )))
}

pub(crate) fn scan_sidecars(
    input: &Path,
    canonical_inputs: &mut Vec<PathBuf>,
) -> Result<Vec<(String, PathBuf)>> {
    let mut sidecars = Vec::new();
    for entry in std::fs::read_dir(input).map_err(|e| Error::Io(format!("{}: {e}", input.display())))? {
        let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", input.display())))?;
        let p = entry.path();
        if let Ok(cp) = std::fs::canonicalize(&p)
            && !canonical_inputs.contains(&cp)
        {
            canonical_inputs.push(cp);
        }
        let Some(fname) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if p.is_file()
            && fname != CONFIG_FILE
            && fname != INDEX_FILE
            && !fname.ends_with(".safetensors")
            && !(fname.starts_with(".rxq-") && fname.ends_with(".partial"))
        {
            sidecars.push((fname, p));
        }
    }
    sidecars.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(sidecars)
}

pub(crate) fn format_pruned_index(orig: &Json, weight_map: &[(String, String)], total_bytes: u64) -> String {
    let mut meta_fields: Vec<(String, Json)> = orig
        .get("metadata")
        .and_then(Json::as_object)
        .map(|m| m.iter().filter(|(k, _)| k != "total_size").cloned().collect())
        .unwrap_or_default();
    meta_fields.push(("total_size".into(), Json::from_u64(total_bytes)));
    let wm_fields: Vec<(String, Json)> = weight_map
        .iter()
        .map(|(k, v)| (k.clone(), Json::String(v.clone())))
        .collect();
    format_json_pretty(&Json::Object(vec![
        ("metadata".into(), Json::Object(meta_fields)),
        ("weight_map".into(), Json::Object(wm_fields)),
    ]))
}

pub(crate) fn format_json_pretty(j: &Json) -> String {
    fn write_pretty(j: &Json, indent: usize, out: &mut String) {
        let pad = |n: usize, s: &mut String| {
            for _ in 0..n {
                s.push(' ');
            }
        };
        match j {
            Json::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    pad(indent + 2, out);
                    write_pretty(item, indent + 2, out);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                pad(indent, out);
                out.push(']');
            }
            Json::Object(fields) if !fields.is_empty() => {
                out.push_str("{\n");
                for (i, (k, v)) in fields.iter().enumerate() {
                    pad(indent + 2, out);
                    json::write_string(k, out);
                    out.push_str(": ");
                    write_pretty(v, indent + 2, out);
                    if i + 1 < fields.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                pad(indent, out);
                out.push('}');
            }
            _ => out.push_str(&j.to_json()),
        }
    }
    let mut out = String::new();
    write_pretty(j, 0, &mut out);
    out
}

/// Strip multimodal towers and unwrap `language_model` prefixes from `input` into a new directory
/// `output`, streaming raw Safetensors bytes without FP conversion or full-shard buffering.
pub fn strip_vision_dir(
    input: &Path,
    output: &Path,
    opts: &StripVisionOptions,
) -> Result<StripVisionReport> {
    let _scope = InterruptScope::enter();
    if input == output
        || (std::fs::canonicalize(input)
            .ok()
            .zip(std::fs::canonicalize(output).ok())
            .is_some_and(|(a, b)| a == b))
    {
        return Err(Error::InvalidArgument(format!(
            "strip-vision: output {} is the input directory",
            output.display()
        )));
    }
    if std::fs::symlink_metadata(output).is_ok() {
        return Err(Error::InvalidArgument(format!(
            "strip-vision: output {} already exists",
            output.display()
        )));
    }
    if !input.is_dir() {
        return Err(Error::Io(format!("{}: not a directory", input.display())));
    }

    let cfg_path = input.join(CONFIG_FILE);
    let promoted_cfg = if cfg_path.is_file() {
        Some(promote_text_config(&read_json_file(&cfg_path)?)?)
    } else {
        None
    };
    let (orig_index, shard_names) = discover_shards_for(input, "strip-vision")?;
    let promoted_cfg = match promoted_cfg {
        Some(c) => c,
        None => promote_text_config(&read_json_file(&cfg_path)?)?,
    };

    let mut stripped_multimodal = 0usize;
    let mut stripped_total = 0usize;
    let mut kept_tensors = 0usize;
    let mut seen_norm: HashSet<String> = HashSet::new();
    let mut shard_plans: Vec<ShardPlan> = Vec::new();
    let mut weight_map_entries: Vec<(String, String)> = Vec::new();

    // Phase 1: open one StreamReader at a time, validate & plan, and drop immediately.
    for shard_name in &shard_names {
        let reader = StreamReader::open(input.join(shard_name))?;
        let mut tensors = Vec::new();
        for t in reader.tensors() {
            let mm_match = is_multimodal_skip_prefix(&t.name);
            let Some(norm_name) = normalize(&t.name)? else {
                if mm_match {
                    stripped_multimodal += 1;
                }
                stripped_total += 1;
                continue;
            };
            if !seen_norm.insert(norm_name.clone()) {
                return Err(Error::Format(format!(
                    "strip-vision: tensor {norm_name:?} collides after wrapper normalization"
                )));
            }
            if orig_index.is_some() {
                weight_map_entries.push((norm_name.clone(), shard_name.clone()));
            }
            kept_tensors += 1;
            tensors.push(PlannedTensor {
                out_name: norm_name,
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                begin: t.begin,
                end: t.end,
            });
        }
        if !tensors.is_empty() {
            shard_plans.push(ShardPlan {
                shard_name: shard_name.clone(),
                tensors,
            });
        }
    }

    if stripped_multimodal == 0 {
        return Err(Error::InvalidArgument(
            "strip-vision: no tensors matched the multimodal skip list".into(),
        ));
    }
    if kept_tensors == 0 {
        return Err(Error::InvalidArgument(
            "strip-vision: no text tensors remained after stripping".into(),
        ));
    }

    let mut canonical_inputs: Vec<PathBuf> = Vec::new();
    let sidecars = scan_sidecars(input, &mut canonical_inputs)?;

    create_new_output_dir(output, "strip-vision")?;
    let mut dir_guard = NewDirGuard { dir: output, armed: true };

    // Commit order: 1) Safetensors shards first (dropping each StreamReader per shard),
    // 2) non-safetensors sidecars, 3) index & config last.
    let mut streamed_bytes = 0u64;
    let mut released_bytes = 0u64;
    let mut tensor_cursor = 0usize;
    for plan in &shard_plans {
        let reader = StreamReader::open(input.join(&plan.shard_name))?;
        let entries: Vec<StreamTensorEntry<'_>> = plan
            .tensors
            .iter()
            .map(|t| StreamTensorEntry {
                out_name: t.out_name.clone(),
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                reader: &reader,
                src_begin: t.begin,
                src_end: t.end,
            })
            .collect();
        streamed_bytes += write_safetensors_shard(
            &output.join(&plan.shard_name),
            reader.metadata(),
            &entries,
            &canonical_inputs,
            opts.on_tensor.as_ref(),
            &mut tensor_cursor,
        )?;
        released_bytes += reader.released_bytes() as u64;
    }
    for (fname, src_path) in &sidecars {
        copy_atomic_file(src_path, &output.join(fname), &canonical_inputs)?;
    }
    if let Some(orig_idx) = &orig_index {
        weight_map_entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut idx_text = format_pruned_index(orig_idx, &weight_map_entries, streamed_bytes);
        idx_text.push('\n');
        write_atomic_bytes(&output.join(INDEX_FILE), idx_text.as_bytes(), &canonical_inputs)?;
    }
    let mut cfg_text = format_json_pretty(&promoted_cfg);
    cfg_text.push('\n');
    write_atomic_bytes(&output.join(CONFIG_FILE), cfg_text.as_bytes(), &canonical_inputs)?;

    dir_guard.armed = false;
    Ok(StripVisionReport {
        stripped_tensors: stripped_total,
        kept_tensors,
        written_shards: shard_plans.len(),
        streamed_bytes,
        released_bytes,
    })
}
