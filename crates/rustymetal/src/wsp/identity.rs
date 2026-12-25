//! Deterministic, path-independent, zero-mmap header-only [`W0Identity`] for safetensors
//! checkpoints (`docs/FP_CONTRACT_WSP.md` §11.1).

use super::atomic_io::read_bounded_file;
use crate::finetune::export::bad_weight_map_shard_name;
use crate::json::{self, Json};
use crate::nn::{FeedForward, LlamaModel};
use crate::safetensors::parse_header_from_file;
use crate::sha256::Sha256;
use crate::{Error, Result};
use std::path::Path;

/// Domain tag for safetensors `W0Identity` SHA-256 preimage (`approved-spec.md` §1.1).
const W0_ID_DOMAIN: &[u8] = b"rustymetal-w0-id-v1\0";
/// Bounded read cap for `config.json` (`16 MiB`).
pub const MAX_W0_CONFIG_BYTES: u64 = 16 * 1024 * 1024;
/// Bounded read cap for `model.safetensors.index.json` (`64 MiB`).
pub const MAX_W0_INDEX_BYTES: u64 = 64 * 1024 * 1024;

/// Safetensors checkpoint `__metadata__` key stamped on WSP-exported patched shards so exported
/// checkpoints never collide with the unpatched `W0` digest.
pub const WSP_EXPORT_METADATA_KEY: &str = "rustymetal.wsp_patch_sha256";

/// Deterministic header-only identity of a base `W0` safetensors checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W0Identity {
    pub w0_sha256: String,
    pub source_kind: String,
    pub ple_identity: Option<String>,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub is_gemma4: bool,
    pub decoder_prefix: String,
    pub moe_layout: String,
}

fn discover_shards_bounded(dir: &Path) -> Result<Vec<String>> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let raw = read_bounded_file(&index_path, MAX_W0_INDEX_BYTES)?;
        let j = json::parse_bytes(&raw)?;
        let map_obj = j
            .get("weight_map")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Format("index without weight_map".into()))?;
        let mut shards: Vec<String> = Vec::with_capacity(map_obj.len());
        for (_, fval) in map_obj {
            let fname = fval
                .as_str()
                .ok_or_else(|| Error::Format("weight_map value".into()))?;
            if bad_weight_map_shard_name(fname) {
                return Err(Error::Format(format!("weight_map file name {fname:?}")));
            }
            shards.push(fname.to_string());
        }
        shards.sort();
        shards.dedup();
        if !shards.is_empty() && shards.iter().all(|f| dir.join(f).is_file()) {
            return Ok(shards);
        }
    }

    if dir.join("model.safetensors").is_file() {
        return Ok(vec![String::from("model.safetensors")]);
    }

    let mut shards: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            let name = e.file_name().to_str()?.to_string();
            if name.starts_with("model") && name.ends_with(".safetensors") && p.is_file() {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    Ok(shards)
}

fn infer_moe_layout(model: &LlamaModel, tensor_names: &[&str]) -> String {
    let has_moe = model.inkling2.is_some()
        || model
            .layers
            .iter()
            .any(|b| matches!(b.mlp, FeedForward::Moe(_)))
        || model
            .gemma4
            .as_ref()
            .is_some_and(|g4| g4.layers.iter().any(|gl| gl.moe.is_some()))
        || model
            .deepseek2
            .as_ref()
            .is_some_and(|ds| ds.layers.iter().any(|dl| matches!(dl.mlp, FeedForward::Moe(_))))
        || model
            .glm5
            .as_ref()
            .is_some_and(|g5| g5.layers.iter().any(|gl| matches!(gl.mlp, FeedForward::Moe(_))))
        || crate::nn::probes_nh::nh_has_any_moe_layer(model);
    if !has_moe {
        return String::from("none");
    }
    if model.inkling2.is_some() || model.gemma4.is_some() {
        return String::from("fused_v5");
    }
    let has_per_expert = tensor_names.iter().any(|n| {
        n.contains(".experts.")
            && (n.ends_with(".down_proj.weight") || n.ends_with(".w2.weight"))
            && !n.ends_with(".experts.down_proj.weight")
    });
    if has_per_expert {
        String::from("per_expert")
    } else {
        String::from("fused_v5")
    }
}

fn infer_moe_layout_header_only(
    is_gemma4: bool,
    is_inkling2: bool,
    tensor_names: &[&str],
) -> String {
    let has_any_experts = tensor_names.iter().any(|n| n.contains(".experts."));
    if !is_inkling2 && !has_any_experts {
        return String::from("none");
    }
    if is_inkling2 || is_gemma4 {
        return String::from("fused_v5");
    }
    let has_per_expert = tensor_names.iter().any(|n| {
        n.contains(".experts.")
            && (n.ends_with(".down_proj.weight") || n.ends_with(".w2.weight"))
            && !n.ends_with(".experts.down_proj.weight")
    });
    if has_per_expert {
        String::from("per_expert")
    } else {
        String::from("fused_v5")
    }
}

struct HeaderTensorEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    byte_len: u64,
    shard_name: String,
}

struct HeaderShardMeta {
    shard_name: String,
    file_len: u64,
    metadata: Vec<(String, String)>,
}

fn read_dir_headers(dir: &Path) -> Result<(Vec<u8>, Vec<HeaderTensorEntry>, Vec<HeaderShardMeta>)> {
    if !dir.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            dir.display()
        )));
    }
    let cfg_bytes = read_bounded_file(&dir.join("config.json"), MAX_W0_CONFIG_BYTES)?;
    let shards = discover_shards_bounded(dir)?;

    let mut all_tensors: Vec<HeaderTensorEntry> = Vec::new();
    let mut shard_metas: Vec<HeaderShardMeta> = Vec::with_capacity(shards.len());
    for shard_name in &shards {
        let sp = dir.join(shard_name);
        let md = std::fs::metadata(&sp).map_err(|e| Error::Io(format!("{}: {e}", sp.display())))?;
        if !md.is_file() {
            return Err(Error::InvalidArgument(format!(
                "{}: expected a regular shard file",
                sp.display()
            )));
        }
        let file_len = md.len();
        let (_data_start, tensors, mut metadata) = parse_header_from_file(&sp)?;
        for t in tensors {
            all_tensors.push(HeaderTensorEntry {
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
                byte_len: (t.end - t.begin) as u64,
                shard_name: shard_name.clone(),
            });
        }
        metadata.sort();
        shard_metas.push(HeaderShardMeta {
            shard_name: shard_name.clone(),
            file_len,
            metadata,
        });
    }
    all_tensors.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.shard_name.cmp(&b.shard_name)));
    shard_metas.sort_by(|a, b| a.shard_name.cmp(&b.shard_name));
    Ok((cfg_bytes, all_tensors, shard_metas))
}

#[allow(clippy::too_many_arguments)]
fn finalize_w0_identity(
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    is_gemma4: bool,
    decoder_prefix: String,
    moe_layout: String,
    cfg_bytes: &[u8],
    all_tensors: &[HeaderTensorEntry],
    shard_metas: &[HeaderShardMeta],
) -> W0Identity {
    let mut h = Sha256::new();
    h.update(W0_ID_DOMAIN);
    h.update_u64_le(num_layers as u64);
    h.update_u64_le(hidden_size as u64);
    h.update_u64_le(vocab_size as u64);
    h.update(&[u8::from(is_gemma4)]);
    h.update_len_prefixed(decoder_prefix.as_bytes());
    h.update_len_prefixed(cfg_bytes);

    h.update_u64_le(all_tensors.len() as u64);
    for t in all_tensors {
        h.update_len_prefixed(t.name.as_bytes());
        h.update_len_prefixed(t.dtype.as_bytes());
        h.update_u64_le(t.shape.len() as u64);
        for &d in &t.shape {
            h.update_u64_le(d as u64);
        }
        h.update_u64_le(t.byte_len);
        h.update_len_prefixed(t.shard_name.as_bytes());
    }

    h.update_u64_le(shard_metas.len() as u64);
    for s in shard_metas {
        h.update_len_prefixed(s.shard_name.as_bytes());
        h.update_u64_le(s.file_len);
        h.update_u64_le(s.metadata.len() as u64);
        for (k, v) in &s.metadata {
            h.update_len_prefixed(k.as_bytes());
            h.update_len_prefixed(v.as_bytes());
        }
    }

    W0Identity {
        w0_sha256: h.finalize_hex(),
        source_kind: "safetensors".into(),
        ple_identity: None,
        num_layers,
        hidden_size,
        is_gemma4,
        decoder_prefix,
        moe_layout,
    }
}

impl W0Identity {
    /// Compute the deterministic header-only [`W0Identity`] for a safetensors directory `dir` and
    /// its loaded [`LlamaModel`]. Uses zero mmap and allows symlinks on read while enforcing
    /// `is_file()`, `bad_weight_map_shard_name`, and bounded reads (`config.json <= 16 MiB`,
    /// `index.json <= 64 MiB`, shard headers `<= 100 MiB`).
    pub fn from_safetensors_dir(dir: &Path, model: &LlamaModel) -> Result<Self> {
        let (cfg_bytes, all_tensors, shard_metas) = read_dir_headers(dir)?;
        let num_layers = super::detach::wsp_num_layers(model);
        let hidden_size = model.config.hidden_size;
        let vocab_size = model.config.vocab_size;
        let is_gemma4 = model.gemma4.is_some();
        let decoder_prefix = model.decoder_prefix.clone();

        let name_refs: Vec<&str> = all_tensors.iter().map(|t| t.name.as_str()).collect();
        let moe_layout = infer_moe_layout(model, &name_refs);

        Ok(finalize_w0_identity(
            num_layers,
            hidden_size,
            vocab_size,
            is_gemma4,
            decoder_prefix,
            moe_layout,
            &cfg_bytes,
            &all_tensors,
            &shard_metas,
        ))
    }

    /// Compute the exact same deterministic [`W0Identity`] purely from `config.json` and shard
    /// headers without loading or mapping a [`LlamaModel`] (used by zero-`mmap` streaming passes).
    pub fn from_safetensors_dir_header_only(dir: &Path) -> Result<Self> {
        let (cfg_bytes, all_tensors, shard_metas) = read_dir_headers(dir)?;
        Self::from_headers(&cfg_bytes, &all_tensors, &shard_metas)
    }

    pub(super) fn from_catalog(cfg_bytes: &[u8], catalog: &super::ShardCatalog) -> Result<Self> {
        let mut shards = Vec::with_capacity(catalog.shard_count());
        for i in 0..catalog.shard_count() {
            let shard_name = catalog.shard_path(i).and_then(Path::file_name)
                .and_then(|name| name.to_str()).ok_or_else(|| Error::Format("invalid shard name".into()))?;
            let mut metadata = catalog.shard_metadata(i).to_vec();
            metadata.sort();
            shards.push(HeaderShardMeta {
                shard_name: shard_name.into(),
                file_len: catalog.shard_file_len(i).ok_or_else(|| Error::Internal("missing shard length".into()))?,
                metadata,
            });
        }
        let tensors = catalog.names().filter_map(|name| catalog.get(name)).map(|tensor| HeaderTensorEntry {
            name: tensor.info.name.clone(),
            dtype: tensor.info.dtype.clone(),
            shape: tensor.info.shape.clone(),
            byte_len: tensor.byte_len as u64,
            shard_name: shards[tensor.shard_idx].shard_name.clone(),
        }).collect::<Vec<_>>();
        shards.sort_by(|a, b| a.shard_name.cmp(&b.shard_name));
        Self::from_headers(cfg_bytes, &tensors, &shards)
    }

    fn from_headers(cfg_bytes: &[u8], all_tensors: &[HeaderTensorEntry], shard_metas: &[HeaderShardMeta]) -> Result<Self> {
        let root = json::parse_bytes(cfg_bytes)?;
        let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(&root);
        let need_usize = |k: &str| -> Result<usize> {
            cfg.get(k)
                .and_then(Json::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| Error::Format(format!("config.json missing integer {k}")))
        };
        let num_layers = need_usize("num_hidden_layers")?;
        let hidden_size = need_usize("hidden_size")?;
        let vocab_size = need_usize("vocab_size")?;
        let mt_match = |pat: &[&str]| {
            root.get("model_type")
                .and_then(Json::as_str)
                .is_some_and(|m| pat.contains(&m))
                || cfg
                    .get("model_type")
                    .and_then(Json::as_str)
                    .is_some_and(|m| pat.contains(&m))
        };
        let is_gemma4 = mt_match(&["gemma4", "gemma4_text"]);
        let is_inkling2 = mt_match(&["inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text"]);

        let name_refs: Vec<&str> = all_tensors.iter().map(|t| t.name.as_str()).collect();
        let decoder_prefix = name_refs
            .iter()
            .filter(|n| n.ends_with("embed_tokens.weight"))
            .min_by_key(|n| n.len())
            .map(|n| n.trim_end_matches("embed_tokens.weight").to_string())
            .unwrap_or_else(|| String::from("model."));
        let moe_layout = infer_moe_layout_header_only(is_gemma4, is_inkling2, &name_refs);

        Ok(finalize_w0_identity(
            num_layers,
            hidden_size,
            vocab_size,
            is_gemma4,
            decoder_prefix,
            moe_layout,
            cfg_bytes,
            all_tensors,
            shard_metas,
        ))
    }

    pub(crate) fn from_qwen4_gguf(
        gguf: &crate::gguf::Gguf,
        model: &LlamaModel,
        shards: &[(std::path::PathBuf, usize)],
        ple_shards: &[&Path],
    ) -> Result<Self> {
        use std::io::Read;
        let mut h = Sha256::new();
        h.update(b"rustymetal.wsp.w0.gguf.v1\0");
        h.update_u64_le(shards.len() as u64);
        let mut buffer = vec![0; 64 << 10];
        for (path, end) in shards {
            let io = |e| Error::Io(format!("{}: {e}", path.display()));
            let mut f = std::fs::File::open(path).map_err(io)?;
            h.update_u64_le(*end as u64);
            let mut remaining = *end;
            while remaining > 0 {
                let n = remaining.min(buffer.len());
                f.read_exact(&mut buffer[..n]).map_err(io)?;
                h.update(&buffer[..n]);
                remaining -= n;
            }
        }
        let mut tensors: Vec<_> = gguf.tensors().iter().collect();
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        h.update_u64_le(tensors.len() as u64);
        for t in tensors {
            h.update_len_prefixed(t.name.as_bytes());
            h.update_u32_le(t.ty.id());
            h.update_u64_le(t.dims.len() as u64);
            for &d in &t.dims {
                h.update_u64_le(d as u64);
            }
            h.update_u64_le(t.offset as u64);
            h.update_u64_le(t.nbytes as u64);
        }
        let ple_identity = ple_shards.last().map(|path| {
            let shard = crate::gguf::Gguf::open_external_header(path)?;
            crate::ple_store::hash_ple_shard_header(path, shard.header().data_start as u64)
        }).transpose()?;
        Ok(Self {
            source_kind: "gguf".into(),
            ple_identity,
            w0_sha256: h.finalize_hex(),
            num_layers: model.config.num_layers,
            hidden_size: model.config.hidden_size,
            is_gemma4: false,
            decoder_prefix: model.decoder_prefix.clone(),
            moe_layout: infer_moe_layout(model, &[]),
        })
    }

    pub(crate) fn to_json(&self) -> Json {
        let mut fields = vec![
            ("source_kind".into(), Json::String(self.source_kind.clone())),
            ("w0_sha256".into(), Json::String(self.w0_sha256.clone())),
            ("num_layers".into(), Json::from_u64(self.num_layers as u64)),
            ("hidden_size".into(), Json::from_u64(self.hidden_size as u64)),
            ("is_gemma4".into(), Json::Bool(self.is_gemma4)),
            ("decoder_prefix".into(), Json::String(self.decoder_prefix.clone())),
            ("moe_layout".into(), Json::String(self.moe_layout.clone())),
        ];
        if let Some(ple) = &self.ple_identity {
            fields.push(("ple_identity".into(), Json::String(ple.clone())));
        }
        Json::Object(fields)
    }

    pub(crate) fn from_json(v: &Json) -> Result<Self> {
        let obj = v
            .as_object()
            .ok_or_else(|| Error::Format("session.json: w0_identity must be an object".into()))?;
        let get = |k: &str| -> Result<&Json> {
            obj.iter()
                .rfind(|(key, _)| key == k)
                .map(|(_, val)| val)
                .ok_or_else(|| Error::Format(format!("session.json: w0_identity missing field {k}")))
        };
        let w0_sha256 = get("w0_sha256")?
            .as_str()
            .ok_or_else(|| Error::Format("session.json: w0_identity.w0_sha256 must be a string".into()))?
            .to_string();
        if w0_sha256.len() != 64
            || !w0_sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(Error::Format(
                "session.json: w0_identity.w0_sha256 must be 64-char lowercase hex".into(),
            ));
        }
        let req_usize = |k: &str| -> Result<usize> {
            get(k)?
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::Format(format!(
                        "session.json: w0_identity.{k} must be a non-negative integer"
                    ))
                })
        };
        let num_layers = req_usize("num_layers")?;
        let hidden_size = req_usize("hidden_size")?;
        let is_gemma4 = get("is_gemma4")?
            .as_bool()
            .ok_or_else(|| Error::Format("session.json: w0_identity.is_gemma4 must be a boolean".into()))?;
        let decoder_prefix = get("decoder_prefix")?
            .as_str()
            .ok_or_else(|| {
                Error::Format("session.json: w0_identity.decoder_prefix must be a string".into())
            })?
            .to_string();
        let moe_layout = get("moe_layout")?
            .as_str()
            .ok_or_else(|| {
                Error::Format("session.json: w0_identity.moe_layout must be a string".into())
            })?
            .to_string();
        if !matches!(moe_layout.as_str(), "none" | "fused_v5" | "per_expert") {
            return Err(Error::Format(format!(
                "session.json: w0_identity.moe_layout unknown value {moe_layout:?}"
            )));
        }
        let source_kind = match v.get("source_kind") {
            None => "safetensors",
            Some(kind) => kind.as_str().filter(|k| matches!(*k, "safetensors" | "gguf"))
                .ok_or_else(|| Error::Format("session.json: w0_identity.source_kind must be safetensors or gguf".into()))?,
        };
        let ple_identity = match v.get("ple_identity") {
            None | Some(Json::Null) => None,
            Some(digest) => Some(digest.as_str().filter(|s| {
                source_kind == "gguf" && s.len() == 64
                    && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            }).ok_or_else(|| Error::Format("session.json: invalid GGUF ple_identity".into()))?.to_string()),
        };
        Ok(Self {
            source_kind: source_kind.into(),
            ple_identity,
            w0_sha256,
            num_layers,
            hidden_size,
            is_gemma4,
            decoder_prefix,
            moe_layout,
        })
    }
}
