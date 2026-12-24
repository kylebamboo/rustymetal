//! Unified bidirectional encoder router (`EncoderModel`) supporting:
//! - BERT family (`bert`, `roberta`, `xlm-roberta`, `camembert`, `nomic-bert`, `jina-bert-v2`,
//!   `modernbert`, `neobert`, `eurobert`) via [`crate::bert::BertModel`],
//! - EmbeddingGemma (`gemma-embedding` / bidirectional `gemma3_text`),
//! - T5 encoder (`t5` / `t5encoder`).
//!
//! Provides a single auto-detecting loader (`EncoderModel::load`), tokenizer loader
//! (`EncoderModel::load_with_tokenizer`), and uniform embedding/hidden-state APIs for both the
//! `rustymetal embed` CLI and `rustymetal serve` (`/v1/embeddings`).

use crate::bert::{BertModel, Pooling};
use crate::gemma_embed::{
    EncoderWspArch, EncoderWspModel, EncoderWspTargetKind, GemmaEncoderModel, Linear,
};
use crate::gguf::{Gguf, Value};
use crate::json::{self, Json};
use crate::t5::T5EncoderModel;
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Dtype, Error, ExecMode, Result};
use std::path::Path;

/// Architecture-agnostic bidirectional encoder model.
pub enum EncoderModel {
    Bert(BertModel),
    Gemma(GemmaEncoderModel),
    T5(T5EncoderModel),
}

/// Detect whether `path` (a SafeTensors directory or `.gguf` file) is a supported bidirectional
/// encoder checkpoint (as opposed to a causal decoder).
pub fn is_encoder_path(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    if path.is_dir() {
        let cfg = path.join("config.json");
        let Ok(bytes) = std::fs::read(&cfg) else {
            return false;
        };
        let Ok(root) = json::parse_bytes(&bytes) else {
            return false;
        };
        let mt = root.get("model_type").and_then(Json::as_str).unwrap_or("");
        matches!(
            mt,
            "bert"
                | "roberta"
                | "xlm-roberta"
                | "camembert"
                | "nomic_bert"
                | "nomic-bert"
                | "jina_bert"
                | "jina-bert-v2"
                | "modernbert"
                | "neobert"
                | "eurobert"
                | "t5"
        ) || (mt == "gemma3_text"
            && root.get("use_bidirectional_attention").and_then(Json::as_bool) == Some(true))
    } else if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let Ok(g) = Gguf::open_header_only(path, Device::Cpu) else {
            return false;
        };
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        matches!(
            arch,
            "bert"
                | "roberta"
                | "xlm-roberta"
                | "nomic-bert"
                | "jina-bert-v2"
                | "eurobert"
                | "t5encoder"
                | "gemma-embedding"
        )
    } else {
        false
    }
}

impl EncoderModel {
    /// Load any supported encoder from a Hugging Face SafeTensors directory or a `.gguf` file.
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<EncoderModel> {
        let path = path.as_ref();
        if path.is_dir() {
            let cfg_path = path.join("config.json");
            let bytes = std::fs::read(&cfg_path)
                .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
            let root = json::parse_bytes(&bytes)?;
            let mt = root
                .get("model_type")
                .and_then(Json::as_str)
                .ok_or_else(|| Error::Format("encoder config.json: missing string model_type".into()))?;
            match mt {
                "bert"
                | "roberta"
                | "xlm-roberta"
                | "camembert"
                | "nomic_bert"
                | "nomic-bert"
                | "jina_bert"
                | "jina-bert-v2"
                | "modernbert"
                | "neobert"
                | "eurobert" => Ok(EncoderModel::Bert(BertModel::load(path, device)?)),
                "t5" => Ok(EncoderModel::T5(T5EncoderModel::load(path, device)?)),
                "gemma3_text" => Ok(EncoderModel::Gemma(GemmaEncoderModel::load(path, device)?)),
                other => Err(Error::Unsupported(format!(
                    "EncoderModel::load does not support model_type {other:?}"
                ))),
            }
        } else {
            let g = Gguf::open(path, device)?;
            Self::from_gguf(&g)
        }
    }

    /// Load any supported encoder from an opened [`Gguf`] file.
    pub fn from_gguf(g: &Gguf) -> Result<EncoderModel> {
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Format("GGUF encoder: missing general.architecture".into()))?;
        match arch {
            "bert" | "roberta" | "xlm-roberta" | "nomic-bert" | "jina-bert-v2" | "eurobert" => {
                Ok(EncoderModel::Bert(BertModel::from_gguf(g)?))
            }
            "gemma-embedding" => Ok(EncoderModel::Gemma(GemmaEncoderModel::from_gguf(g)?)),
            "t5encoder" | "t5" => Ok(EncoderModel::T5(T5EncoderModel::from_gguf(g)?)),
            other => Err(Error::Unsupported(format!(
                "EncoderModel::from_gguf does not support architecture {other:?}"
            ))),
        }
    }

    /// Load both the encoder model and its paired [`Tokenizer`] from a SafeTensors dir or `.gguf`.
    pub fn load_with_tokenizer(path: impl AsRef<Path>, device: Device) -> Result<(EncoderModel, Tokenizer)> {
        let path = path.as_ref();
        if path.is_dir() {
            let model = Self::load(path, device)?;
            let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
            Ok((model, tok))
        } else {
            let g = Gguf::open(path, device)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let model = Self::from_gguf(&g)?;
            Ok((model, tok))
        }
    }

    pub fn set_exec_mode(&mut self, mode: ExecMode) {
        match self {
            EncoderModel::Bert(m) => m.exec_mode = mode,
            EncoderModel::Gemma(m) => m.exec_mode = mode,
            EncoderModel::T5(m) => m.exec_mode = mode,
        }
    }

    pub fn device(&self) -> Device {
        match self {
            EncoderModel::Bert(m) => m.device,
            EncoderModel::Gemma(m) => m.device,
            EncoderModel::T5(m) => m.device,
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.config.hidden_size,
            EncoderModel::Gemma(m) => m.config.hidden_size,
            EncoderModel::T5(m) => m.config.d_model,
        }
    }

    pub fn embedding_dim(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.embedding_dim(),
            EncoderModel::Gemma(m) => m.embedding_dim(),
            EncoderModel::T5(m) => m.embedding_dim(),
        }
    }

    pub fn max_seq_len(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => {
                m.config.max_position_embeddings.saturating_sub(m.config.pos_id_offset)
            }
            EncoderModel::Gemma(m) => m.config.max_position_embeddings,
            EncoderModel::T5(m) => m.config.max_position_embeddings,
        }
    }

    /// Number of transformer layers.
    pub fn num_layers(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.layers.len(),
            EncoderModel::Gemma(m) => m.layers.len(),
            EncoderModel::T5(m) => m.layers.len(),
        }
    }

    /// Attention heads per layer.
    pub fn num_heads(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.config.num_heads,
            EncoderModel::Gemma(m) => m.config.num_heads,
            EncoderModel::T5(m) => m.config.num_heads,
        }
    }

    /// Whether every forward materialises `F32` `[B, H, T, T]` attention scores (an additive
    /// bias: Jina-v2 ALiBi, T5 relative positions); other models do only for ragged batches.
    pub fn attention_always_unfused(&self) -> bool {
        match self {
            EncoderModel::Bert(m) => m.config.arch == crate::bert::BertArch::JinaBertV2,
            EncoderModel::Gemma(_) => false,
            EncoderModel::T5(_) => true,
        }
    }

    pub fn pad_token_id(&self) -> u32 {
        match self {
            EncoderModel::Bert(m) => m.config.pad_token_id,
            EncoderModel::Gemma(m) => m.config.pad_token_id,
            EncoderModel::T5(m) => m.config.pad_token_id,
        }
    }

    pub fn default_pooling(&self) -> Pooling {
        match self {
            EncoderModel::Bert(m) => m.config.default_pooling,
            EncoderModel::Gemma(m) => m.config.default_pooling,
            EncoderModel::T5(m) => m.config.default_pooling,
        }
    }

    pub fn normalize_by_default(&self) -> bool {
        match self {
            EncoderModel::Bert(m) => m.config.normalize_by_default,
            EncoderModel::Gemma(m) => m.config.normalize_by_default,
            EncoderModel::T5(m) => m.config.normalize_by_default,
        }
    }

    pub fn arch_name(&self) -> &'static str {
        match self {
            EncoderModel::Bert(m) => match m.config.arch {
                crate::bert::BertArch::Bert => "bert",
                crate::bert::BertArch::NomicBert => "nomic-bert",
                crate::bert::BertArch::Roberta => "roberta",
                crate::bert::BertArch::ModernBert => "modernbert",
                crate::bert::BertArch::JinaBertV2 => "jina-bert-v2",
                crate::bert::BertArch::NeoBert => "neobert",
                crate::bert::BertArch::EuroBert => "eurobert",
            },
            EncoderModel::Gemma(_) => "gemma-embedding",
            EncoderModel::T5(_) => "t5-encoder",
        }
    }

    /// Unpooled hidden states `[T, hidden_size]` for a single sequence.
    pub fn forward(&self, tokens: &[u32]) -> Result<Array> {
        match self {
            EncoderModel::Bert(m) => m.forward(tokens),
            EncoderModel::Gemma(m) => m.forward(tokens),
            EncoderModel::T5(m) => m.forward(tokens),
        }
    }

    /// Batched unpooled hidden states `[B, T_max, hidden_size]` with right padding.
    pub fn forward_batch(&self, sequences: &[&[u32]], pad_id: u32) -> Result<(Array, Vec<usize>)> {
        match self {
            EncoderModel::Bert(m) => m.forward_batch(sequences, pad_id),
            EncoderModel::Gemma(m) => m.forward_batch(sequences, pad_id),
            EncoderModel::T5(m) => m.forward_batch(sequences, pad_id),
        }
    }

    /// Pooled (and optionally truncated & L2-normalised) embedding `[D]` (or `[T, D]` for `Pooling::None`).
    pub fn embed(
        &self,
        tokens: &[u32],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<Array> {
        let norm = normalize.unwrap_or_else(|| self.normalize_by_default());
        match self {
            EncoderModel::Bert(m) => m.embed_truncated(tokens, pooling, dim, norm),
            EncoderModel::Gemma(m) => m.embed(tokens, pooling, dim, norm),
            EncoderModel::T5(m) => m.embed(tokens, pooling, dim, norm),
        }
    }

    /// Batched sentence embeddings `[B, D_out]` over variable-length sequences.
    pub fn embed_batch(
        &self,
        sequences: &[&[u32]],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<Array> {
        let norm = normalize.unwrap_or_else(|| self.normalize_by_default());
        let pad_id = self.pad_token_id();
        match self {
            EncoderModel::Bert(m) => m.embed_batch_truncated(sequences, pad_id, pooling, dim, norm),
            EncoderModel::Gemma(m) => m.embed_batch(sequences, pad_id, pooling, dim, norm),
            EncoderModel::T5(m) => m.embed_batch(sequences, pad_id, pooling, dim, norm),
        }
    }

    /// Pooled multimodal embedding `[D_out]` from `tokens` with interior [`crate::embed::MediaSpan`]
    /// rows spliced at word-embedding level (1D sequential RoPE `0..expanded_seq_len`).
    pub fn embed_inputs_embeds(
        &self,
        tokens: &[u32],
        spans: &[crate::embed::MediaSpan<'_>],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<Array> {
        let norm = normalize.unwrap_or_else(|| self.normalize_by_default());
        match self {
            EncoderModel::Bert(m) => m.embed_inputs_embeds(tokens, spans, pooling, dim, norm),
            EncoderModel::Gemma(_) | EncoderModel::T5(_) => Err(Error::Unsupported(format!(
                "multimodal embed_inputs_embeds is not supported on {} encoder models",
                self.arch_name()
            ))),
        }
    }

    /// Batched multimodal sentence embeddings `[B, D_out]` over sequences with interior media spans.
    pub fn embed_batch_inputs_embeds(
        &self,
        items: &[(&[u32], &[crate::embed::MediaSpan<'_>])],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<Array> {
        let norm = normalize.unwrap_or_else(|| self.normalize_by_default());
        let pad_id = self.pad_token_id();
        match self {
            EncoderModel::Bert(m) => m.embed_batch_inputs_embeds(items, pad_id, pooling, dim, norm),
            EncoderModel::Gemma(_) | EncoderModel::T5(_) => Err(Error::Unsupported(format!(
                "multimodal embed_batch_inputs_embeds is not supported on {} encoder models",
                self.arch_name()
            ))),
        }
    }

    /// Cross-encoder relevance probability in `[0, 1]` for one already-encoded pair.
    /// Gemma and T5 have no classification head.
    pub fn relevance_score(&self, tokens: &[u32], token_type_ids: &[u32]) -> Result<f32> {
        match self {
            EncoderModel::Bert(m) => m.relevance_score(tokens, token_type_ids),
            EncoderModel::Gemma(_) => Err(Error::Unsupported("gemma encoder has no cross-encoder head".into())),
            EncoderModel::T5(_) => Err(Error::Unsupported("t5 encoder has no cross-encoder head".into())),
        }
    }
}

impl EncoderWspModel for EncoderModel {
    fn wsp_arch(&self) -> EncoderWspArch {
        match self {
            EncoderModel::Bert(_) => EncoderWspArch::Bert,
            EncoderModel::Gemma(_) => EncoderWspArch::Gemma,
            EncoderModel::T5(_) => EncoderWspArch::T5,
        }
    }
    fn wsp_arch_name(&self) -> &'static str { self.arch_name() }
    fn wsp_num_layers(&self) -> usize { self.num_layers() }
    fn wsp_hidden_size(&self) -> usize { self.hidden_size() }
    fn wsp_num_heads(&self) -> usize { self.num_heads() }
    fn wsp_head_dim(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.config.head_dim,
            EncoderModel::Gemma(m) => m.wsp_head_dim(),
            EncoderModel::T5(m) => m.wsp_head_dim(),
        }
    }

    fn wsp_target_linear(
        &self,
        layer: usize,
        kind: EncoderWspTargetKind,
    ) -> Result<(&Linear, Option<Dtype>)> {
        match self {
            EncoderModel::Bert(_) => Err(Error::Unsupported(format!(
                "wsp-encoder: post-LayerNorm encoder ({}) is refused (residual stream is not linear)",
                self.arch_name()
            ))),
            EncoderModel::Gemma(m) => m.wsp_target_linear(layer, kind),
            EncoderModel::T5(m) => m.wsp_target_linear(layer, kind),
        }
    }

    fn wsp_target_weight_mut(&mut self, layer: usize, kind: EncoderWspTargetKind) -> Option<&mut Array> {
        match self {
            EncoderModel::Bert(_) => None,
            EncoderModel::Gemma(m) => m.wsp_target_weight_mut(layer, kind),
            EncoderModel::T5(m) => m.wsp_target_weight_mut(layer, kind),
        }
    }

    fn wsp_post_norm(&self, layer: usize, kind: EncoderWspTargetKind) -> Result<Option<&Array>> {
        match self {
            EncoderModel::Bert(_) => Err(Error::Unsupported(format!(
                "wsp-encoder: post-LayerNorm encoder ({}) is refused (residual stream is not linear)",
                self.arch_name()
            ))),
            EncoderModel::Gemma(m) => m.wsp_post_norm(layer, kind),
            EncoderModel::T5(m) => m.wsp_post_norm(layer, kind),
        }
    }

    fn wsp_collect_arrays(&self, out: &mut Vec<Array>) {
        match self {
            EncoderModel::Bert(_) => {}
            EncoderModel::Gemma(m) => m.wsp_collect_arrays(out),
            EncoderModel::T5(m) => m.wsp_collect_arrays(out),
        }
    }

    fn wsp_probe_layer_exact(&self, tokens: &[u32], layer: usize) -> Result<(Array, Array, Array, Array)> {
        match self {
            EncoderModel::Bert(_) => Err(Error::Unsupported(format!(
                "wsp-encoder: post-LayerNorm encoder ({}) is refused (residual stream is not linear)",
                self.arch_name()
            ))),
            EncoderModel::Gemma(m) => m.wsp_probe_layer_exact(tokens, layer),
            EncoderModel::T5(m) => m.wsp_probe_layer_exact(tokens, layer),
        }
    }

    fn wsp_gguf_provenance(&self) -> Option<[u8; 32]> {
        match self {
            EncoderModel::Bert(_) => None,
            EncoderModel::Gemma(m) => m.wsp_gguf_provenance(),
            EncoderModel::T5(m) => m.wsp_gguf_provenance(),
        }
    }

    fn wsp_target_gguf_type_id(&self, layer: usize, kind: EncoderWspTargetKind) -> Option<u32> {
        match self {
            EncoderModel::Bert(_) => None,
            EncoderModel::Gemma(m) => m.wsp_target_gguf_type_id(layer, kind),
            EncoderModel::T5(m) => m.wsp_target_gguf_type_id(layer, kind),
        }
    }
}
