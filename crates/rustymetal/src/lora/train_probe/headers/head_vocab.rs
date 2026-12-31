//! Bounded vocabulary metadata shared by training topology and preference label admission.

use super::{
    gguf_str, gguf_usize, hf_model_arch, hf_text_config, json_usize, read_hf_train_config,
};
use crate::gguf::{ArrayValue, Value as GgufValue, keys::ARCHITECTURE};
use crate::json::Json;
use crate::lora::telemetry::paths::DiscoveryBudget;
use crate::nn::{
    BoundedShardsOutcome, Weights, is_gemma4_hf_config, is_hf_model_type, output_head_prefix,
    shortest_tensor_name,
};
use crate::safetensors::{is_skipped_multimodal_safetensor, parse_header_from_file};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) fn gguf_vocab_len(md: &[(String, GgufValue)], arch: &str) -> usize {
    if let Some(n) = gguf_usize(md, &format!("{arch}.vocab_size")) {
        return n;
    }
    md.iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .and_then(|(_, v)| match v {
            GgufValue::Array(ArrayValue::String(vs)) => Some(vs.len()),
            _ => None,
        })
        .unwrap_or(0)
}

pub(super) fn hf_vocab_size(cfg: &Json, text: &Json) -> usize {
    json_usize(text, "vocab_size")
        .or_else(|| json_usize(cfg, "vocab_size"))
        .unwrap_or(0)
}

/// Effective preference head width from bounded HF config and projection headers (zero mmap).
pub fn inspect_hf_train_head_vocab(path: &Path) -> Result<usize> {
    let cfg = read_hf_train_config(path)?;
    let text = hf_text_config(&cfg);
    let arch = hf_model_arch(&cfg, text);
    let vocab = hf_vocab_size(&cfg, text);
    let inkling = !is_gemma4_hf_config(&cfg)
        && is_hf_model_type(
            &cfg,
            &[
                "inkling2",
                "inkling2_loop",
                "inkling2_text",
                "inkling2_loop_text",
            ],
        );
    let width = if inkling {
        json_usize(text, "unpadded_vocab_size")
            .or_else(|| json_usize(text, "vocab_size_unpadded"))
            .unwrap_or(vocab)
    } else {
        vocab
    };
    let width = validate_head_vocab(&arch, vocab, width)?;
    let tie = text
        .get("tie_word_embeddings")
        .or_else(|| cfg.get("tie_word_embeddings"))
        .and_then(Json::as_bool);
    let rows = hf_projection_rows(path, inkling, tie)?;
    validate_head_vocab(&arch, vocab, width.min(rows))
}

fn hf_projection_rows(path: &Path, inkling: bool, tie: Option<bool>) -> Result<usize> {
    let budget = DiscoveryBudget::DEFAULT;
    let shards = if path.is_dir() {
        match Weights::discover_shards_bounded_with_reader(
            path,
            budget.max_index_bytes,
            budget.max_dir_entries,
            true,
            &mut |dir| std::fs::read_dir(dir).map(|entries| entries.map(|e| e.map(|e| e.path()))),
        ) {
            BoundedShardsOutcome::Complete(paths) if paths.len() <= budget.max_dir_entries => paths,
            BoundedShardsOutcome::Complete(_) => {
                return Err(Error::Format(format!(
                    "{} exceeds the {}-shard pre-load discovery budget",
                    path.display(),
                    budget.max_dir_entries,
                )));
            }
            BoundedShardsOutcome::Incomplete { reason, .. } => return Err(Error::Format(reason)),
        }
    } else {
        vec![path.to_path_buf()]
    };
    let (embed_suffix, head_suffix) = if inkling {
        ("embed.weight", "unembed.weight")
    } else {
        ("embed_tokens.weight", "lm_head.weight")
    };
    let mut shapes = BTreeMap::new();
    for shard in shards {
        let (_, tensors, _) = parse_header_from_file(&shard)?;
        for tensor in tensors {
            let name = tensor.name.as_str();
            if is_skipped_multimodal_safetensor(name)
                || (inkling && (name.starts_with("model.visual.") || name.starts_with("mtp.")))
                || !(name.ends_with(embed_suffix) || name.ends_with(head_suffix))
            {
                continue;
            }
            if shapes.insert(tensor.name, tensor.shape).is_some() {
                return Err(Error::Format(format!(
                    "duplicate projection tensor in {}",
                    shard.display()
                )));
            }
        }
    }

    let embedding = shortest_tensor_name(
        shapes
            .keys()
            .map(String::as_str)
            .filter(|name| name.ends_with(embed_suffix)),
    )
    .ok_or_else(|| Error::Format(format!("no {embed_suffix} tensor")))?;
    let decoder = embedding.trim_end_matches(embed_suffix);
    let head = if inkling {
        let name = format!("{decoder}{head_suffix}");
        shapes.contains_key(&name).then_some(name)
    } else if tie == Some(true) {
        None
    } else {
        let head = output_head_prefix(decoder, |name| shapes.contains_key(name));
        if head.is_none() && tie == Some(false) {
            return Err(Error::Format(
                "tie_word_embeddings is false but there is no lm_head.weight".into(),
            ));
        }
        head.map(|prefix| format!("{prefix}.weight"))
    };
    let name = head.as_deref().unwrap_or(embedding);
    match shapes.get(name).map(Vec::as_slice) {
        Some([rows, _]) => Ok(*rows),
        _ => Err(Error::Format(format!(
            "expected a 2-D projection tensor {name:?}"
        ))),
    }
}

/// Effective preference head width from the same bounded GGUF header used by the tokenizer.
pub fn gguf_train_head_vocab(header: &crate::gguf::Header) -> Result<usize> {
    let md = &header.metadata;
    let arch = gguf_str(md, ARCHITECTURE).unwrap_or("");
    let vocab = gguf_vocab_len(md, arch);
    let width = if matches!(arch, "inkling2" | "inkling2_loop") {
        let key = format!("{arch}.vocab_size_unpadded");
        gguf_usize(md, &key)
            .ok_or_else(|| Error::Format(format!("GGUF metadata: missing or invalid {key}")))?
    } else {
        vocab
    };
    validate_head_vocab(arch, vocab, width)
}

fn validate_head_vocab(arch: &str, vocab: usize, width: usize) -> Result<usize> {
    if width == 0 || width > vocab {
        return Err(Error::Format(format!(
            "invalid head vocabulary size {width} for {arch}"
        )));
    }
    Ok(width)
}
