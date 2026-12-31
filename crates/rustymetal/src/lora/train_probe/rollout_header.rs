//! Shared header-only admission and peak memory sizing for matched training rollouts.

use crate::json::{self, Json};
use crate::lora::checkpoint::RolloutSchedule;
use crate::lora::telemetry::paths::DiscoveryBudget;
use crate::lora::train_probe::headers::{
    gguf_train_head_vocab, inspect_hf_train_head_vocab, inspect_train_header,
};
use crate::lora::{TrainingMemorySpec, estimate_vfdpo_online_bytes};
use crate::nn::{
    BoundedShardsOutcome, Config, TrainingCheckpointSchedule, Weights,
    training_checkpoint::fast_rollout_kv_bytes,
};
use crate::safetensors::hf_files::{CONFIG_FILE, INDEX_FILE};
use crate::{Dtype, Error, Result};
use std::path::Path;

pub struct RolloutHeader {
    pub context: usize,
    pub vocab: usize,
    pub eos: Vec<u32>,
    pub memory: TrainingMemorySpec,
}

/// Visit the files read by rollout admission and model loading, without mapping their payloads.
pub fn visit_model_inputs(path: &Path, mut visit: impl FnMut(&Path) -> Result<()>) -> Result<()> {
    let budget = DiscoveryBudget::DEFAULT;
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        visit(path)?;
        let header =
            crate::gguf::parse_header_from_file_bounded(path, budget.max_gguf_header_bytes)?;
        return match crate::gguf::split_sibling_paths_bounded(
            path,
            &header,
            budget.max_split_shards,
        ) {
            crate::gguf::SplitSiblingsOutcome::Complete(paths) => {
                paths.iter().try_for_each(|path| visit(path))
            }
            crate::gguf::SplitSiblingsOutcome::Incomplete { reason, .. } => {
                Err(Error::Format(reason))
            }
        };
    }
    if !path.is_dir() {
        return visit(path);
    }
    // Check the index before opening it, including when a trainer intends to replace its target.
    for name in [
        INDEX_FILE,
        CONFIG_FILE,
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.json",
        "chat_template.jinja",
        "hf_quant_config.json",
    ] {
        visit(&path.join(name))?;
    }
    let shards = match Weights::discover_shards_bounded_with_reader(
        path,
        budget.max_index_bytes,
        budget.max_dir_entries,
        false,
        &mut |dir| std::fs::read_dir(dir).map(|entries| entries.map(|e| e.map(|e| e.path()))),
    ) {
        BoundedShardsOutcome::Complete(shards) => shards,
        BoundedShardsOutcome::Incomplete { reason, .. } => return Err(Error::Format(reason)),
    };
    // Admission also reads indexed headers or, without an index, all safetensors headers for
    // weight sizing and dtype inference. Include those paths alongside the loader selection.
    let mut files = crate::preflight::weight_shard_paths(path)?;
    files.extend(shards);
    files.sort_unstable();
    files.dedup();
    files.iter().try_for_each(|path| visit(path))
}

pub fn inspect(
    path: &Path,
    unsupported: fn() -> Error,
    read_config: fn(&Path, u64) -> Result<Vec<u8>>,
) -> Result<RolloutHeader> {
    let topo = inspect_train_header(path, false)?;
    if !matches!(topo.model_arch.as_str(), "llama" | "qwen2" | "qwen3") {
        return Err(unsupported());
    }
    let mut memory = topo
        .memory_spec
        .filter(|m| {
            !m.layers.is_empty()
                && m.layers.iter().all(|l| {
                    !l.is_swa
                        && l.dense_intermediate > 0
                        && l.moe_intermediate == 0
                        && l.moe_top_k == 0
                })
        })
        .ok_or_else(unsupported)?;
    let (context, vocab, eos) = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let header = crate::gguf::parse_header_from_file(path)?;
        let arch = &topo.model_arch;
        let rope = header
            .get(&format!("{arch}.rope.scaling.type"))
            .and_then(crate::gguf::Value::as_str);
        let factor = header
            .get(&format!("{arch}.rope.scale_linear"))
            .and_then(crate::gguf::Value::as_f64);
        if !matches!(rope, None | Some("none"))
            || factor.is_some_and(|f| f != 1.0)
            || header
                .tensors
                .iter()
                .any(|t| t.name.ends_with("rope_freqs.weight"))
        {
            return Err(unsupported());
        }
        let eos = header
            .get_usize("tokenizer.ggml.eos_token_id")?
            .and_then(|id| u32::try_from(id).ok());
        (
            header.get_usize(&format!("{arch}.context_length"))?,
            gguf_train_head_vocab(&header)?,
            eos.into_iter().collect(),
        )
    } else {
        let config_path = path.join("config.json");
        let bytes = read_config(&config_path, 16 << 20)?;
        let root = json::parse_bytes(&bytes)?;
        let inner = root.get("text_config").unwrap_or(&root);
        if root.get("vision_config").is_some()
            || root.get("audio_config").is_some()
            || inner.get("rope_scaling").is_some_and(|v| {
                !matches!(v, Json::Null)
                    && !matches!(
                        v.get("rope_type")
                            .or_else(|| v.get("type"))
                            .and_then(Json::as_str),
                        Some("default")
                    )
            })
        {
            return Err(unsupported());
        }
        let config = Config::from_json(inner)?;
        if !matches!(config.rope_scaling, crate::rope::Scaling::None)
            || config.moe.is_some()
            || config.sliding_window.is_some()
        {
            return Err(unsupported());
        }
        let eos = inner
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"));
        let ids = eos
            .into_iter()
            .flat_map(|v| v.as_array().unwrap_or(std::slice::from_ref(v)))
            .filter_map(|v| v.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect();
        let context = inner
            .get("max_position_embeddings")
            .and_then(Json::as_u64)
            .and_then(|n| usize::try_from(n).ok());
        (context, inspect_hf_train_head_vocab(path)?, ids)
    };
    let context = context.filter(|&n| n > 0).ok_or_else(unsupported)?;
    memory.vocab_size = vocab;
    Ok(RolloutHeader {
        context,
        vocab,
        eos,
        memory,
    })
}

pub fn online_bytes(
    rollout: RolloutSchedule,
    max_tokens: u32,
    memory: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    prompt: usize,
    trainable: u64,
    unsupported: fn() -> Error,
) -> Result<u64> {
    let prefix = prompt.saturating_add(max_tokens as usize);
    let fast_bytes = if rollout == RolloutSchedule::Fast {
        let layer = memory.layers.first().ok_or_else(unsupported)?;
        let dtype = if memory.activation_dtype_bytes == 4 {
            Dtype::F32
        } else {
            Dtype::BF16
        };
        fast_rollout_kv_bytes(
            memory.layers.len(),
            layer.num_heads,
            layer.num_kv_heads,
            layer.head_dim,
            dtype,
            prompt,
            prefix,
        )
    } else {
        0
    };
    Ok(estimate_vfdpo_online_bytes(
        memory,
        schedule,
        prefix,
        trainable,
        fast_bytes as u64,
    ))
}

pub(crate) fn single_gguf_checkpoint_digests(len: u64, digest: &[u8; 32]) -> (String, String) {
    let (mut base, mut tokenizer) = gguf_digest_prefix(1);
    bind_gguf_shard(&mut base, len, digest);
    bind_gguf_shard(&mut tokenizer, len, digest);
    (base.finalize_hex(), tokenizer.finalize_hex())
}

fn gguf_digest_prefix(count: u64) -> (crate::sha256::Sha256, crate::sha256::Sha256) {
    let mut base = crate::sha256::Sha256::new();
    base.update_len_prefixed(b"rustymetal.rl-trainer.model.gguf.v1");
    base.update_u64_le(count);
    let mut tokenizer = crate::sha256::Sha256::new();
    tokenizer.update_len_prefixed(b"rustymetal.rl-trainer.tokenizer.gguf.v1");
    (base, tokenizer)
}

fn bind_gguf_shard(hash: &mut crate::sha256::Sha256, len: u64, digest: &[u8; 32]) {
    hash.update_u64_le(len);
    hash.update(digest);
}

pub(crate) fn gguf_checkpoint_digests(path: &Path) -> Result<(String, String)> {
    use crate::sha256::Sha256;
    use std::io::{Seek, SeekFrom};

    let unpacked = crate::gguf::open_split_files_unmapped(path)?;
    let (mut base, mut tokenizer) = gguf_digest_prefix(unpacked.files.len() as u64);
    for (index, (path, mut file)) in unpacked.files.into_iter().enumerate() {
        let io = |err| Error::Io(format!("{}: {err}", path.display()));
        let len = file.metadata().map_err(io)?.len();
        file.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut shard = Sha256::new();
        let read = shard.update_reader(&mut file).map_err(io)?;
        if read != len {
            return Err(Error::Io(format!(
                "{}: file size changed during hashing",
                path.display()
            )));
        }
        let digest = shard.finalize();
        bind_gguf_shard(&mut base, len, &digest);
        if index == 0 {
            bind_gguf_shard(&mut tokenizer, len, &digest);
        }
    }
    Ok((base.finalize_hex(), tokenizer.finalize_hex()))
}
