//! T5 bidirectional encoder (`model_type = "t5"`, GGUF `t5encoder` / `t5`, e.g. `flan-t5-small`,
//! `gtr-t5-base`, `sentence-t5-base`): T5 RMSNorm, bidirectional relative position bucket bias
//! computed once in layer 0 and shared across all layers, unscaled attention (`scale = 1.0`),
//! ReLU (`DenseReluDense`) and GeGLU (`DenseGatedActDense`) FFNs, and SentenceTransformers
//! pooling + Dense projection head (`docs/FP_CONTRACT_ENCODERS.md`).

use crate::bert::{
    Pooling, bidirectional_attention, discover_sentence_transformers, parse_quantization,
    pool_and_project, pool_and_project_batch,
};
use crate::gguf::{Gguf, SUPPORTED_QUANT, Value};
use crate::json::{self, Json};
use crate::nn::encoder_wsp::{feed_gguf_provenance, push_linear_arrays, push_proj_arrays};
use crate::nn::{
    Embedding, EncoderWspArch, EncoderWspModel, EncoderWspTargetKind, Linear, Projections,
    Quantization, Weights,
};
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, GgufFormat, GgufWeight, MatmulImpl, Result};
use std::collections::HashMap;
use std::path::Path;

/// Hyper-parameters of a [`T5EncoderModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct T5Config {
    pub d_model: usize,
    pub d_kv: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub pad_token_id: u32,
    pub layer_norm_eps: f32,
    pub relative_attention_num_buckets: usize,
    pub relative_attention_max_distance: usize,
    pub is_gated_act: bool,
    pub default_pooling: Pooling,
    pub normalize_by_default: bool,
    pub quantization: Option<Quantization>,
}

pub enum T5Ffn {
    /// Classic T5 v1.0 / GTR-T5 (`feed_forward_proj = "relu"`): `wo(relu(wi(x)))`.
    Relu { wi: Linear, wo: Linear },
    /// T5 v1.1 / Flan-T5 (`feed_forward_proj = "gated-gelu"`): `wo(gelu_tanh(wi_0(x)) * wi_1(x))`.
    GeGlu { wi_0: Linear, wi_1: Linear, wo: Linear },
}

pub struct T5EncoderLayer {
    pub attn_norm: Array,
    pub qkv: Projections,
    pub o: Linear,
    /// Original on-disk dtype of `o.weight` prior to `F16 -> F32` activation-safety promotion.
    pub o_src_dtype: Option<Dtype>,
    pub ffn_norm: Array,
    pub ffn: T5Ffn,
    /// Original on-disk dtype of `wo.weight` prior to `F16 -> F32` activation-safety promotion.
    pub wo_src_dtype: Option<Dtype>,
}

/// T5 bidirectional encoder model.
pub struct T5EncoderModel {
    pub config: T5Config,
    pub word_embeddings: Embedding,
    /// Relative attention bias table `[num_buckets, num_heads]` from layer 0, shared across all layers.
    pub rel_attn_bias: Array,
    pub layers: Vec<T5EncoderLayer>,
    pub final_norm: Array,
    pub dense_head: Vec<Linear>,
    pub encoder_prefix: String,
    pub gguf_provenance: Option<[u8; 32]>,
    pub gguf_target_types: HashMap<(usize, bool), u32>,
    pub device: Device,
    pub matmul_impl: MatmulImpl,
    pub exec_mode: ExecMode,
}

/// Exact T5 bidirectional relative position bucket index (`transformers` `T5Attention._relative_position_bucket`).
pub fn t5_relative_position_bucket(
    relative_position: isize,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let half = num_buckets / 2;
    let (base, n) = if relative_position > 0 {
        (half, relative_position as usize)
    } else {
        (0, (-relative_position) as usize)
    };
    let max_exact = half / 2;
    if n < max_exact {
        base + n
    } else {
        let ratio = (n as f64) / (max_exact as f64);
        let denom = (max_distance as f64) / (max_exact as f64);
        let scaled = (ratio.ln() / denom.ln()) * ((half - max_exact) as f64);
        let idx = max_exact + (scaled as usize);
        base + idx.min(half - 1)
    }
}

/// Build `[1, num_heads, T, T]` `F32` relative attention bias from `bias_table` (`[num_buckets, num_heads]`).
fn build_t5_rel_bias(
    bias_table: &Array,
    t: usize,
    num_buckets: usize,
    max_distance: usize,
    num_heads: usize,
    device: Device,
) -> Result<Array> {
    let mut indices = Vec::with_capacity(t * t);
    for i in 0..t {
        for j in 0..t {
            let rel = (j as isize) - (i as isize);
            indices.push(t5_relative_position_bucket(rel, num_buckets, max_distance) as u32);
        }
    }
    let idx = Array::from_indices(&indices, &[t * t], device)?;
    // [t*t, num_heads] -> [t, t, num_heads] -> [1, num_heads, t, t] in F32
    let gathered = bias_table.try_astype(Dtype::F32)?.try_take_rows(&idx)?;
    gathered
        .try_reshape(&[t, t, num_heads])?
        .try_transpose(&[2, 0, 1])?
        .try_reshape(&[1, num_heads, t, t])
}

impl T5EncoderModel {
    pub fn effective_matmul(&self) -> MatmulImpl {
        if self.exec_mode == ExecMode::Fast {
            MatmulImpl::Fast
        } else {
            self.matmul_impl
        }
    }

    pub fn embedding_dim(&self) -> usize {
        self.dense_head.last().map_or(self.config.d_model, Linear::out_features)
    }

    /// Load a T5 / Flan-T5 / GTR-T5 / Sentence-T5 SafeTensors directory (encoder-only).
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<T5EncoderModel> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let bytes = std::fs::read(&cfg_path)
            .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let root = json::parse_bytes(&bytes)?;
        let int = |k: &str| root.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let d_model = int("d_model").ok_or_else(|| Error::Format("t5 config.json: missing d_model".into()))?;
        let d_kv = int("d_kv").unwrap_or(64);
        let d_ff = int("d_ff").ok_or_else(|| Error::Format("t5 config.json: missing d_ff".into()))?;
        let num_layers = int("num_layers").ok_or_else(|| Error::Format("t5 config.json: missing num_layers".into()))?;
        let num_heads = int("num_heads").ok_or_else(|| Error::Format("t5 config.json: missing num_heads".into()))?;
        let vocab_size = int("vocab_size").ok_or_else(|| Error::Format("t5 config.json: missing vocab_size".into()))?;
        let max_position_embeddings = int("n_positions").unwrap_or(512);
        let pad_token_id = root.get("pad_token_id").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
        let layer_norm_eps = root.get("layer_norm_epsilon").and_then(Json::as_f64).unwrap_or(1e-6) as f32;
        let relative_attention_num_buckets = int("relative_attention_num_buckets").unwrap_or(32);
        let relative_attention_max_distance = int("relative_attention_max_distance").unwrap_or(128);
        let is_gated_act = root
            .get("is_gated_act")
            .and_then(Json::as_bool)
            .unwrap_or_else(|| {
                root.get("feed_forward_proj")
                    .and_then(Json::as_str)
                    .is_some_and(|s| s.starts_with("gated-"))
            });
        let quantization = parse_quantization(&root)?;
        let mut default_pooling = Pooling::Mean;
        let mut normalize_by_default = false;
        let dense_head = discover_sentence_transformers(dir, &mut default_pooling, &mut normalize_by_default, device)?;

        let config = T5Config {
            d_model,
            d_kv,
            d_ff,
            num_layers,
            num_heads,
            vocab_size,
            max_position_embeddings,
            pad_token_id,
            layer_norm_eps,
            relative_attention_num_buckets,
            relative_attention_max_distance,
            is_gated_act,
            default_pooling,
            normalize_by_default,
            quantization,
        };
        let w = Weights::open_dir(dir, device)?;
        let mut model = Self::from_weights_with_src_dtypes(config, &w, &HashMap::new(), device)?;
        if model.dense_head.is_empty() {
            model.dense_head = dense_head;
        }
        Ok(model)
    }

    /// Load a T5 encoder (`general.architecture = "t5encoder"` or `"t5"`) from GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<T5EncoderModel> {
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Format("GGUF t5: missing general.architecture".into()))?;
        if !matches!(arch, "t5encoder" | "t5") {
            return Err(Error::Unsupported(format!(
                "T5EncoderModel::from_gguf expected \"t5encoder\" or \"t5\", got {arch:?}"
            )));
        }
        let usize_k = |s: &str| -> Result<Option<usize>> {
            let key = format!("{arch}.{s}");
            match g.get(&key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| Error::Format(format!("GGUF {key} must be an integer"))),
            }
        };
        let need_k = |s: &str| {
            usize_k(s)?
                .filter(|&x| x > 0)
                .ok_or_else(|| Error::Format(format!("GGUF missing {arch}.{s}")))
        };
        let d_model = need_k("embedding_length")?;
        let num_layers = need_k("block_count")?;
        let num_heads = need_k("attention.head_count")?;
        let d_kv = usize_k("attention.key_length")?.unwrap_or(d_model / num_heads);
        let d_ff = need_k("feed_forward_length")?;
        let max_position_embeddings = usize_k("context_length")?.unwrap_or(512);
        let layer_norm_eps = g
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let relative_attention_num_buckets = usize_k("attention.relative_buckets_count")?.unwrap_or(32);
        let pad_token_id = g
            .get("tokenizer.ggml.padding_token_id")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(0);
        let emb_info = g
            .info("token_embd.weight")
            .ok_or_else(|| Error::Format("GGUF t5: missing token_embd.weight".into()))?;
        let vocab_size = usize_k("vocab_size")?
            .or_else(|| emb_info.dims.get(1).copied())
            .ok_or_else(|| Error::Format("GGUF t5: cannot determine vocab_size".into()))?;
        let is_gated_act = g.info("enc.blk.0.ffn_gate.weight").is_some();

        let act = emb_info.ty.dtype().unwrap_or(Dtype::F32);
        let mut arrays: HashMap<String, Array> = HashMap::new();
        let mut quantised: HashMap<String, GgufWeight> = HashMap::new();
        let mut src_dtypes: HashMap<String, Dtype> = HashMap::new();
        let mut gguf_target_types: HashMap<(usize, bool), u32> = HashMap::new();
        for t in g.tensors() {
            if t.name.starts_with("dec.") || t.name == "output.weight" {
                continue;
            }
            let Some(hf) = gguf_t5_enc_name(&t.name, num_layers, is_gated_act) else {
                continue;
            };
            if let Some(rest) = t.name.strip_prefix("enc.blk.")
                && let Some((ls, part)) = rest.split_once('.')
                && let Ok(li) = ls.parse::<usize>()
            {
                if part == "attn_o.weight" { gguf_target_types.insert((li, false), t.ty.id()); }
                if part == "ffn_down.weight" { gguf_target_types.insert((li, true), t.ty.id()); }
            }
            if let Some(orig_dt) = t.ty.dtype() {
                src_dtypes.insert(hf.clone(), orig_dt);
            }
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}",
                        t.name,
                        t.ty.name()
                    ))
                })?;
                let shape = t.shape();
                quantised.insert(hf, g.gguf_weight(&t.name, fmt, &shape)?);
            } else {
                let arr = g.array(&t.name)?.try_astype(act)?;
                // attn_rel_b is ne = {n_head, n_buckets} in GGUF, which reads as HF's
                // [num_buckets, num_heads]: the layout is fixed, never inferred from the shape
                if hf.ends_with("relative_attention_bias.weight") && arr.shape() != [relative_attention_num_buckets, num_heads] {
                    return Err(Error::Format(format!(
                        "GGUF {:?} has shape {:?}, expected [{relative_attention_num_buckets}, {num_heads}] (ne = {{n_head, n_buckets}})",
                        t.name,
                        arr.shape()
                    )));
                }
                arrays.insert(hf, arr);
            }
        }
        if !quantised.is_empty() && !arrays.is_empty() {
            for a in arrays.values_mut() {
                *a = a.try_copy()?;
            }
            let refs: Vec<&Array> = arrays.values().collect();
            crate::eval(&refs)?;
        }
        let config = T5Config {
            d_model,
            d_kv,
            d_ff,
            num_layers,
            num_heads,
            vocab_size,
            max_position_embeddings,
            pad_token_id,
            layer_norm_eps,
            relative_attention_num_buckets,
            relative_attention_max_distance: 128,
            is_gated_act,
            default_pooling: Pooling::Mean,
            normalize_by_default: true,
            quantization: None,
        };
        let mut model = Self::from_weights_with_src_dtypes(
            config, &Weights::from_parts(arrays, quantised), &src_dtypes, g.device(),
        )?;
        let mut h = crate::sha256::Sha256::new();
        feed_gguf_provenance(g, |b| h.update(b));
        model.gguf_provenance = Some(h.finalize());
        model.gguf_target_types = gguf_target_types;
        Ok(model)
    }

    fn from_weights_with_src_dtypes(
        config: T5Config,
        w: &Weights,
        src_dtypes: &HashMap<String, Dtype>,
        device: Device,
    ) -> Result<T5EncoderModel> {
        let g = config.quantization.as_ref();
        // T5 hidden activations routinely exceed FP16 max (65504); promote F16 weights to F32.
        let promote_f16 = |a: Array| -> Result<Array> {
            if a.dtype() == Dtype::F16 { a.try_astype(Dtype::F32) } else { Ok(a) }
        };
        let lin_with_src = |name: &str| -> Result<(Linear, Option<Dtype>)> {
            let weight_key = format!("{name}.weight");
            match Linear::load(w, name, g)? {
                Linear::Dense { w: wt, bias } => {
                    let src_dt = src_dtypes.get(&weight_key).copied().or(Some(wt.dtype()));
                    Ok((
                        Linear::Dense {
                            w: promote_f16(wt)?,
                            bias: match bias {
                                Some(b) => Some(promote_f16(b)?),
                                None => None,
                            },
                        },
                        src_dt,
                    ))
                }
                other => Ok((other, None)),
            }
        };
        let lin = |name: &str| -> Result<Linear> { Ok(lin_with_src(name)?.0) };
        let get_arr = |name: &str| -> Result<Array> { promote_f16(w.get(name)?) };
        let p = if w.contains("encoder.block.0.layer.0.SelfAttention.q.weight") {
            "encoder."
        } else {
            ""
        };
        let emb_name = if w.contains("encoder.embed_tokens.weight") {
            "encoder.embed_tokens"
        } else if w.contains("shared.weight") {
            "shared"
        } else {
            "embed_tokens"
        };
        let word_embeddings = Embedding::device(lin(emb_name)?, false);
        let rel_attn_bias = get_arr(&format!(
            "{p}block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        ))?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let lp = format!("{p}block.{i}");
            let qkv = Projections::new(vec![
                lin(&format!("{lp}.layer.0.SelfAttention.q"))?,
                lin(&format!("{lp}.layer.0.SelfAttention.k"))?,
                lin(&format!("{lp}.layer.0.SelfAttention.v"))?,
            ])?;
            let (wo, wo_src_dtype) = lin_with_src(&format!("{lp}.layer.1.DenseReluDense.wo"))?;
            let ffn = if config.is_gated_act {
                T5Ffn::GeGlu {
                    wi_0: lin(&format!("{lp}.layer.1.DenseReluDense.wi_0"))?,
                    wi_1: lin(&format!("{lp}.layer.1.DenseReluDense.wi_1"))?,
                    wo,
                }
            } else {
                T5Ffn::Relu { wi: lin(&format!("{lp}.layer.1.DenseReluDense.wi"))?, wo }
            };
            let (o, o_src_dtype) = lin_with_src(&format!("{lp}.layer.0.SelfAttention.o"))?;
            layers.push(T5EncoderLayer {
                attn_norm: get_arr(&format!("{lp}.layer.0.layer_norm.weight"))?,
                qkv,
                o,
                o_src_dtype,
                ffn_norm: get_arr(&format!("{lp}.layer.1.layer_norm.weight"))?,
                ffn,
                wo_src_dtype,
            });
        }
        let final_norm = get_arr(&format!("{p}final_layer_norm.weight"))?;
        let mut dense_head = Vec::new();
        for k in 2..=4 {
            let name = format!("dense_{k}");
            if w.contains(&format!("{name}.weight")) {
                dense_head.push(lin(&name)?);
            }
        }
        Ok(T5EncoderModel {
            config,
            word_embeddings,
            rel_attn_bias,
            layers,
            final_norm,
            dense_head,
            encoder_prefix: p.to_string(),
            gguf_provenance: None,
            gguf_target_types: HashMap::new(),
            device,
            matmul_impl: MatmulImpl::Exact,
            exec_mode: ExecMode::Exact,
        })
    }

    pub fn forward(&self, tokens: &[u32]) -> Result<Array> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument("T5EncoderModel::forward needs at least one token".into()));
        }
        let y = self.encode_hidden(tokens, 1, None)?;
        y.try_reshape(&[tokens.len(), self.config.d_model])
    }

    pub fn forward_batch(&self, sequences: &[&[u32]], pad_id: u32) -> Result<(Array, Vec<usize>)> {
        if sequences.is_empty() || sequences.iter().any(|s| s.is_empty()) {
            return Err(Error::InvalidArgument("T5EncoderModel::forward_batch needs non-empty sequences".into()));
        }
        let b = sequences.len();
        let lengths: Vec<usize> = sequences.iter().map(|s| s.len()).collect();
        let t_max = lengths.iter().copied().max().unwrap_or(0);
        let all_equal = lengths.iter().all(|&l| l == t_max);
        let mut flat = Vec::with_capacity(b * t_max);
        for s in sequences {
            flat.extend_from_slice(s);
            flat.resize(flat.len() + (t_max - s.len()), pad_id);
        }
        let key_mask = if all_equal {
            None
        } else {
            let mut m = Vec::with_capacity(b * t_max);
            for &len in &lengths {
                m.extend(std::iter::repeat_n(0.0_f32, len));
                m.extend(std::iter::repeat_n(f32::NEG_INFINITY, t_max - len));
            }
            Some(Array::from_slice(&m, &[b, 1, 1, t_max], self.device)?)
        };
        let h = self.encode_hidden(&flat, b, key_mask.as_ref())?;
        Ok((h, lengths))
    }

    pub fn embed(
        &self,
        tokens: &[u32],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: bool,
    ) -> Result<Array> {
        let h = self.forward(tokens)?;
        pool_and_project(
            &h,
            tokens.len(),
            self.config.d_model,
            pooling.unwrap_or(self.config.default_pooling),
            &self.dense_head,
            self.effective_matmul(),
            dim,
            normalize,
        )
    }

    pub fn embed_batch(
        &self,
        sequences: &[&[u32]],
        pad_id: u32,
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: bool,
    ) -> Result<Array> {
        let mode = pooling.unwrap_or(self.config.default_pooling);
        let (h, lengths) = self.forward_batch(sequences, pad_id)?;
        pool_and_project_batch(
            &h,
            &lengths,
            self.config.d_model,
            mode,
            &self.dense_head,
            self.effective_matmul(),
            dim,
            normalize,
        )
    }

    fn encode_hidden(&self, tokens: &[u32], b: usize, key_mask: Option<&Array>) -> Result<Array> {
        let c = &self.config;
        let t = tokens.len() / b;
        let dev = self.device;
        let mm = self.effective_matmul();

        let mut x = self.word_embeddings.forward(tokens, dev)?.try_reshape(&[b, t, c.d_model])?;
        let rel_bias = build_t5_rel_bias(
            &self.rel_attn_bias,
            t,
            c.relative_attention_num_buckets,
            c.relative_attention_max_distance,
            c.num_heads,
            dev,
        )?;
        let zero = Array::scalar(0.0_f32, dev)?.try_astype(x.dtype())?;

        for layer in &self.layers {
            let h = x.try_rms_norm(&layer.attn_norm, c.layer_norm_eps)?;
            let qkv = layer.qkv.forward_with(&h, mm)?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("T5EncoderLayer qkv must yield 3 projections".into()));
            };
            let q = yq.try_reshape(&[b, t, c.num_heads, c.d_kv])?.try_transpose(&[0, 2, 1, 3])?;
            let k = yk.try_reshape(&[b, t, c.num_heads, c.d_kv])?.try_transpose(&[0, 2, 1, 3])?;
            let v = yv.try_reshape(&[b, t, c.num_heads, c.d_kv])?.try_transpose(&[0, 2, 1, 3])?;
            // T5 does NOT divide QK^T by sqrt(d_kv): scale = 1.0!
            let attn_out = bidirectional_attention(&q, &k, &v, 1.0, AttnMask::None, Some(&rel_bias), key_mask)?;
            let merged = attn_out
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, t, c.num_heads * c.d_kv])?;
            let proj_o = layer.o.forward_with(&merged, mm)?;
            let u = x.try_binary(&proj_o, BinaryOp::Add)?;

            let fh = u.try_rms_norm(&layer.ffn_norm, c.layer_norm_eps)?;
            let ffn_out = match &layer.ffn {
                T5Ffn::Relu { wi, wo } => {
                    let h_up = wi.forward_with(&fh, mm)?;
                    let act = h_up.try_maximum(&zero)?;
                    wo.forward_with(&act, mm)?
                }
                T5Ffn::GeGlu { wi_0, wi_1, wo } => {
                    let g = wi_0.forward_with(&fh, mm)?;
                    let up = wi_1.forward_with(&fh, mm)?;
                    let act = crate::gemma4::geglu(&g, &up)?;
                    wo.forward_with(&act, mm)?
                }
            };
            x = u.try_binary(&ffn_out, BinaryOp::Add)?;
        }

        x.try_rms_norm(&self.final_norm, c.layer_norm_eps)
    }

    /// Run layers `0..=target_layer` strictly under `ExecMode::Exact` (`MatmulImpl::Exact`),
    /// returning `(attn_o_in, ffn_down_in, residual_after_attn, residual_after_ffn)` at
    /// `target_layer` with `0-ULP` GPU == CPU parity.
    pub(crate) fn probe_layer_exact(
        &self,
        tokens: &[u32],
        target_layer: usize,
    ) -> Result<(Array, Array, Array, Array)> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "T5EncoderModel::probe_layer_exact needs at least one token".into(),
            ));
        }
        if target_layer >= self.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "layer {target_layer} out of range for model with {} layers",
                self.layers.len()
            )));
        }
        let c = &self.config;
        let t = tokens.len();
        let dev = self.device;
        let mm = MatmulImpl::Exact;

        let mut x = self.word_embeddings.forward(tokens, dev)?.try_reshape(&[1, t, c.d_model])?;
        let rel_bias = build_t5_rel_bias(
            &self.rel_attn_bias,
            t,
            c.relative_attention_num_buckets,
            c.relative_attention_max_distance,
            c.num_heads,
            dev,
        )?;
        let zero = Array::scalar(0.0_f32, dev)?.try_astype(x.dtype())?;

        for (i, layer) in self.layers.iter().enumerate().take(target_layer + 1) {
            let h = x.try_rms_norm(&layer.attn_norm, c.layer_norm_eps)?;
            let qkv = layer.qkv.forward_with(&h, mm)?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("T5EncoderLayer qkv must yield 3 projections".into()));
            };
            let q = yq.try_reshape(&[1, t, c.num_heads, c.d_kv])?.try_transpose(&[0, 2, 1, 3])?;
            let k = yk.try_reshape(&[1, t, c.num_heads, c.d_kv])?.try_transpose(&[0, 2, 1, 3])?;
            let v = yv.try_reshape(&[1, t, c.num_heads, c.d_kv])?.try_transpose(&[0, 2, 1, 3])?;
            let attn_out = bidirectional_attention(&q, &k, &v, 1.0, AttnMask::None, Some(&rel_bias), None)?;
            let merged = attn_out
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[1, t, c.num_heads * c.d_kv])?;
            let proj_o = layer.o.forward_with(&merged, mm)?;
            let u = x.try_binary(&proj_o, BinaryOp::Add)?;

            let fh = u.try_rms_norm(&layer.ffn_norm, c.layer_norm_eps)?;
            let (act, ffn_out) = match &layer.ffn {
                T5Ffn::Relu { wi, wo } => {
                    let act = wi.forward_with(&fh, mm)?.try_maximum(&zero)?;
                    let out = wo.forward_with(&act, mm)?;
                    (act, out)
                }
                T5Ffn::GeGlu { wi_0, wi_1, wo } => {
                    let g = wi_0.forward_with(&fh, mm)?;
                    let up = wi_1.forward_with(&fh, mm)?;
                    let act = crate::gemma4::geglu(&g, &up)?;
                    let out = wo.forward_with(&act, mm)?;
                    (act, out)
                }
            };
            let next_x = u.try_binary(&ffn_out, BinaryOp::Add)?;
            if i == target_layer {
                let attn_in = merged.try_reshape(&[t, c.num_heads * c.d_kv])?;
                let ffn_in = act.try_reshape(&[t, c.d_ff])?;
                let res_attn = u.try_reshape(&[t, c.d_model])?;
                let res_ffn = next_x.try_reshape(&[t, c.d_model])?;
                crate::eval(&[&attn_in, &ffn_in, &res_attn, &res_ffn])?;
                return Ok((attn_in, ffn_in, res_attn, res_ffn));
            }
            x = next_x;
        }
        Err(Error::Internal("T5EncoderModel::probe_layer_exact reached unreachable end".into()))
    }
}

impl EncoderWspModel for T5EncoderModel {
    fn wsp_arch(&self) -> EncoderWspArch { EncoderWspArch::T5 }
    fn wsp_arch_name(&self) -> &'static str { "t5-encoder" }
    fn wsp_num_layers(&self) -> usize { self.layers.len() }
    fn wsp_hidden_size(&self) -> usize { self.config.d_model }
    fn wsp_num_heads(&self) -> usize { self.config.num_heads }
    fn wsp_head_dim(&self) -> usize { self.config.d_kv }

    fn wsp_target_linear(&self, layer: usize, kind: EncoderWspTargetKind) -> Result<(&Linear, Option<Dtype>)> {
        let l = self.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!("layer {layer} out of range for model with {} layers", self.layers.len()))
        })?;
        match kind {
            EncoderWspTargetKind::AttnOut => Ok((&l.o, l.o_src_dtype)),
            EncoderWspTargetKind::DenseMlp => {
                let wo = match &l.ffn { T5Ffn::Relu { wo, .. } | T5Ffn::GeGlu { wo, .. } => wo };
                Ok((wo, l.wo_src_dtype))
            }
        }
    }

    fn wsp_target_weight_mut(&mut self, layer: usize, kind: EncoderWspTargetKind) -> Option<&mut Array> {
        let l = self.layers.get_mut(layer)?;
        let lin = match kind {
            EncoderWspTargetKind::AttnOut => &mut l.o,
            EncoderWspTargetKind::DenseMlp => match &mut l.ffn {
                T5Ffn::Relu { wo, .. } | T5Ffn::GeGlu { wo, .. } => wo,
            },
        };
        match lin {
            Linear::Dense { w, .. } => Some(w),
            _ => None,
        }
    }

    fn wsp_post_norm(&self, layer: usize, _kind: EncoderWspTargetKind) -> Result<Option<&Array>> {
        if layer >= self.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                self.layers.len()
            )));
        }
        Ok(None)
    }

    fn wsp_collect_arrays(&self, out: &mut Vec<Array>) {
        push_linear_arrays(self.word_embeddings.linear(), out);
        out.push(self.rel_attn_bias.clone());
        for l in &self.layers {
            out.push(l.attn_norm.clone());
            push_proj_arrays(&l.qkv, out);
            push_linear_arrays(&l.o, out);
            out.push(l.ffn_norm.clone());
            match &l.ffn {
                T5Ffn::Relu { wi, wo } => {
                    push_linear_arrays(wi, out);
                    push_linear_arrays(wo, out);
                }
                T5Ffn::GeGlu { wi_0, wi_1, wo } => {
                    push_linear_arrays(wi_0, out);
                    push_linear_arrays(wi_1, out);
                    push_linear_arrays(wo, out);
                }
            }
        }
        out.push(self.final_norm.clone());
        for lin in &self.dense_head {
            push_linear_arrays(lin, out);
        }
    }

    fn wsp_probe_layer_exact(&self, tokens: &[u32], layer: usize) -> Result<(Array, Array, Array, Array)> { self.probe_layer_exact(tokens, layer) }
    fn wsp_gguf_provenance(&self) -> Option<[u8; 32]> { self.gguf_provenance }
    fn wsp_target_gguf_type_id(&self, layer: usize, kind: EncoderWspTargetKind) -> Option<u32> {
        self.gguf_target_types.get(&(layer, kind == EncoderWspTargetKind::DenseMlp)).copied()
    }
}

fn gguf_t5_enc_name(gguf: &str, layers: usize, is_gated: bool) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" { return None; }
    match base {
        "token_embd" => return Some(format!("encoder.embed_tokens.{suffix}")),
        "enc.output_norm" => return Some(format!("encoder.final_layer_norm.{suffix}")),
        "dense_2" | "dense_3" | "dense_4" => return Some(format!("{base}.{suffix}")),
        _ => {}
    }
    let rest = base.strip_prefix("enc.blk.")?;
    let (l_str, part) = rest.split_once('.')?;
    let i = l_str.parse::<usize>().ok().filter(|&i| i < layers && l_str == i.to_string())?;
    let m = match part {
        "attn_norm" => "layer.0.layer_norm",
        "attn_q" => "layer.0.SelfAttention.q",
        "attn_k" => "layer.0.SelfAttention.k",
        "attn_v" => "layer.0.SelfAttention.v",
        "attn_o" => "layer.0.SelfAttention.o",
        "attn_rel_b" => "layer.0.SelfAttention.relative_attention_bias",
        "ffn_norm" => "layer.1.layer_norm",
        "ffn_gate" if is_gated => "layer.1.DenseReluDense.wi_0",
        "ffn_up" if is_gated => "layer.1.DenseReluDense.wi_1",
        "ffn_up" => "layer.1.DenseReluDense.wi",
        "ffn_down" => "layer.1.DenseReluDense.wo",
        _ => return None,
    };
    Some(format!("encoder.block.{i}.{m}.{suffix}"))
}
