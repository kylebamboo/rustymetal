//! Streaming `ExecMode::Exact` prelude execution (`L0..slot-1`) through the zero-`mmap`
//! `F_NOCACHE` [`crate::wsp::stream_ring::StreamRing`] and in-memory [`LlamaModel`] helper.

use super::atomic_io::{MAX_WSP_JSON_BYTES, check_write_destination, read_bounded_file};
use super::identity::MAX_W0_CONFIG_BYTES;
use super::prelude::{
    PRELUDE_EXEC_MODE, PRELUDE_FORMAT_VERSION, PreludeBundle, PreludeMetadata, PreludeModelSpec,
    save_prelude_atomic,
};
use super::stream_ring::{LayerLoadPlan, RingLease, ShardCatalog, StreamRing, StreamRingConfig};
use crate::json::{self, Json};
use crate::nn::{Config, Embedding, Linear, LlamaModel, Mlp, Projections, RmsNorm};
use crate::sha256::Sha256;
use crate::tokenizer::Tokenizer;
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Options for [`run_streaming_prelude_dir`] (`rustymetal wsp cache-prelude`).
#[derive(Clone, Debug)]
pub struct CachePreludeOpts {
    pub model_dir: PathBuf,
    pub prompts_path: PathBuf,
    pub out_path: PathBuf,
    /// Number of prelude layers to run (`L0..slot-1`). `None` uses `loop_start` or `26`.
    pub slot: Option<usize>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub device: Device,
    pub skip_preflight: bool,
}

/// Summary returned by [`run_streaming_prelude_dir`].
#[derive(Clone, Debug)]
pub struct CachePreludeReport {
    pub meta: PreludeMetadata,
    pub out_path: PathBuf,
    pub streamed_layers: usize,
    pub slot_bytes: usize,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize_hex()
}

/// Read calibration prompts from a JSONL (or plain-line) file via bounded I/O and return
/// `(prompts, prompts_sha256)`.
pub fn read_prompts_jsonl(path: &Path) -> Result<(Vec<String>, String)> {
    let raw = read_bounded_file(path, MAX_WSP_JSON_BYTES)?;
    let sha = sha256_hex(&raw);
    let text = String::from_utf8(raw)
        .map_err(|e| Error::Format(format!("{}: invalid UTF-8: {e}", path.display())))?;
    let mut prompts = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{') || trimmed.starts_with('"') {
            let j = json::parse_bytes(trimmed.as_bytes()).map_err(|e| {
                Error::Format(format!("{}: line {}: {e}", path.display(), idx + 1))
            })?;
            let s = match j {
                Json::String(s) => s,
                Json::Object(_) => j
                    .get("prompt")
                    .or_else(|| j.get("text"))
                    .or_else(|| j.get("input"))
                    .and_then(Json::as_str)
                    .ok_or_else(|| {
                        Error::Format(format!(
                            "{}: line {}: expected string field \"prompt\" or \"text\"",
                            path.display(),
                            idx + 1
                        ))
                    })?
                    .to_string(),
                _ => {
                    return Err(Error::Format(format!(
                        "{}: line {}: expected JSON string or object",
                        path.display(),
                        idx + 1
                    )));
                }
            };
            prompts.push(s);
        } else {
            prompts.push(trimmed.to_string());
        }
    }
    if prompts.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "{}: prompts file contains no prompts",
            path.display()
        )));
    }
    Ok((prompts, sha))
}

/// Tokenize up to `batch_size` prompts into right-padded `[B, S]` `U32` `token_ids` and `[B]`
/// `seq_lens`, returning `(batch_count, token_ids, seq_lens, tokenizer_sha256)`.
pub fn tokenize_prelude_batch(
    model_dir: &Path,
    prompts: &[String],
    batch_size: usize,
    seq_len: usize,
) -> Result<(usize, Vec<u32>, Vec<u32>, String)> {
    if batch_size == 0 || seq_len == 0 {
        return Err(Error::InvalidArgument(
            "wsp prelude: batch_size and seq_len must be >= 1".into(),
        ));
    }
    let tok_path = model_dir.join("tokenizer.json");
    let tok_bytes = read_bounded_file(&tok_path, MAX_WSP_JSON_BYTES)?;
    let tokenizer_sha256 = sha256_hex(&tok_bytes);
    let tok_json = json::parse_bytes(&tok_bytes)?;
    let tok = Tokenizer::from_json(&tok_json)?;

    let cfg_bytes = read_bounded_file(&model_dir.join("config.json"), MAX_W0_CONFIG_BYTES)?;
    let cfg_root = json::parse_bytes(&cfg_bytes)?;
    let cfg_inner = cfg_root.get("text_config").filter(|v| !v.is_null()).unwrap_or(&cfg_root);
    let pad_id = cfg_inner
        .get("pad_token_id")
        .or_else(|| cfg_inner.get("eos_token_id"))
        .and_then(|v| v.as_u64().or_else(|| v.as_array().and_then(|a| a.first()).and_then(Json::as_u64)))
        .and_then(|u| u32::try_from(u).ok())
        .unwrap_or(0);

    let b = prompts.len().min(batch_size);
    let mut token_ids = vec![pad_id; b.checked_mul(seq_len).ok_or_else(|| Error::InvalidArgument("wsp prelude: batch*seq overflow".into()))?];
    let mut seq_lens = Vec::with_capacity(b);
    for (row, prompt) in prompts.iter().take(b).enumerate() {
        let enc = tok.encode(prompt, true)?;
        let take = enc.len().min(seq_len);
        token_ids[row * seq_len..row * seq_len + take].copy_from_slice(&enc[..take]);
        seq_lens.push(u32::try_from(take).map_err(|_| Error::InvalidArgument("wsp prelude: seq_len overflows u32".into()))?);
    }
    Ok((b, token_ids, seq_lens, tokenizer_sha256))
}

/// Supported dense float HF `model_type` values for streaming `wsp cache-prelude`.
const SUPPORTED_DENSE_PRELUDE_ARCHES: &[&str] = &["llama", "qwen2", "qwen3", "mistral"];

fn uniform_swa_window(c: &Config) -> Result<u32> {
    c.sliding_window.map_or(Ok(0), |w| {
        u32::try_from(w).map_err(|_| Error::Unsupported(format!("sliding_window {w} is beyond 2^32")))
    })
}

fn ensure_bf16(x: Array) -> Result<Array> {
    if x.dtype() == Dtype::BF16 {
        Ok(x)
    } else {
        x.try_astype(Dtype::BF16)
    }
}

/// Run `L0..slot-1` on a loaded [`LlamaModel`] strictly under `ExecMode::Exact` (`0-ULP` GPU == CPU),
/// returning 3-D `x0 [B, S, D]` (`BF16`) and optional 4-D `x0_streams [B, S, hc_mult, D]` (`BF16`).
pub fn run_model_prelude_exact(
    model: &LlamaModel,
    tokens: &[u32],
    batch_size: usize,
    slot: usize,
) -> Result<(Array, Option<Array>)> {
    if batch_size == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(batch_size) {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: {} tokens do not form {batch_size} equal rows",
            tokens.len()
        )));
    }
    if let Some(g5) = &model.glm5 {
        let (x0, streams) = crate::glm5::model::forward_prelude_exact(model, g5, tokens, batch_size, slot)?;
        let x0_bf16 = ensure_bf16(x0)?;
        let streams_bf16 = match streams {
            Some(s) => Some(ensure_bf16(s)?),
            None => None,
        };
        if let Some(ref s) = streams_bf16 {
            crate::eval(&[&x0_bf16, s])?;
        } else {
            crate::eval(&[&x0_bf16])?;
        }
        return Ok((x0_bf16, streams_bf16));
    }

    let c = &model.config;
    if c.layer_attn.is_some() {
        return Err(Error::Unsupported(
            "wsp prelude: per-layer heterogeneous layer_attn is unsupported in dense prelude".into(),
        ));
    }
    if slot == 0 || slot > model.layers.len() {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: invalid slot {slot} for {} layers",
            model.layers.len()
        )));
    }
    let t = tokens.len() / batch_size;
    let dev = model.device;
    let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
    let (cos, sin) = crate::rope::scaled_tables(0, t, rotary, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let mask = AttnMask::Causal { offset: 0, window: uniform_swa_window(c)? };

    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[batch_size, t, c.hidden_size])?;
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
    for i in 0..slot {
        let layer = &model.layers[i];
        let h = layer.input_norm.forward(&x)?;
        let a = layer.attn().ok_or_else(|| {
            Error::Unsupported(format!("wsp prelude: non-attention mixer at layer {i}"))
        })?;
        let qkv = a.qkv.forward_with(&h, MatmulImpl::Exact)?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("qkv yields three outputs".into()));
        };
        let (yq, gate) = if a.output_gate {
            let qg = yq.try_reshape(&[batch_size, t, c.num_heads, 2 * c.head_dim])?;
            let g = qg
                .try_slice(-1, c.head_dim, 2 * c.head_dim)?
                .try_reshape(&[batch_size, t, c.num_heads * c.head_dim])?;
            (qg.try_slice(-1, 0, c.head_dim)?, Some(g))
        } else {
            (yq.clone(), None)
        };
        let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[batch_size, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
            match norm {
                Some(nm) => nm.forward(&y),
                None => Ok(y),
            }
        };
        let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
        let q = match &q_temp {
            Some(ts) => q.try_binary(ts, BinaryOp::Mul)?,
            None => q,
        };
        let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
        let v = heads(yv, c.num_kv_heads, &None)?;
        let o = AttnImpl::Exact
            .attend(&q, &k, &v, scale, mask)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_reshape(&[batch_size, t, c.num_heads * c.head_dim])?;
        let o = match &gate {
            Some(g) => o.try_binary(
                &crate::linear::sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?,
                BinaryOp::Mul,
            )?,
            None => o,
        };
        let s = x.try_binary(&a.o.forward_with(&o, MatmulImpl::Exact)?, BinaryOp::Add)?;
        let hn = layer.post_attn_norm.forward(&s)?;
        x = s.try_binary(&layer.mlp.forward_with(&hn, MatmulImpl::Exact)?, BinaryOp::Add)?;
    }
    let x0 = ensure_bf16(x)?;
    crate::eval(&[&x0])?;
    Ok((x0, None))
}

fn load_linear_from_lease(lease: &RingLease, name: &str) -> Result<Linear> {
    let w = lease.array(&format!("{name}.weight"))?;
    let bias = if lease.contains(&format!("{name}.bias")) {
        Some(lease.array(&format!("{name}.bias"))?)
    } else {
        None
    };
    Ok(Linear::Dense { w, bias })
}

fn load_norm_from_lease(lease: &RingLease, name: &str, eps: f32) -> Result<RmsNorm> {
    Ok(RmsNorm { weight: lease.array(&format!("{name}.weight"))?, eps, zc_raw: None })
}

fn load_opt_norm_from_lease(lease: &RingLease, name: &str, eps: f32) -> Result<Option<RmsNorm>> {
    if lease.contains(&format!("{name}.weight")) {
        Ok(Some(load_norm_from_lease(lease, name, eps)?))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_dense_layer_exact(
    lease: &RingLease,
    layer_prefix: &str,
    c: &Config,
    x: &Array,
    cos: &Array,
    sin: &Array,
    q_temp: Option<&Array>,
    b: usize,
    t: usize,
    scale: f32,
    mask: AttnMask,
) -> Result<Array> {
    let input_norm = load_norm_from_lease(lease, &format!("{layer_prefix}.input_layernorm"), c.rms_norm_eps)?;
    let post_attn_norm =
        load_norm_from_lease(lease, &format!("{layer_prefix}.post_attention_layernorm"), c.rms_norm_eps)?;
    let q_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.self_attn.q_proj"))?;
    let k_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.self_attn.k_proj"))?;
    let v_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.self_attn.v_proj"))?;
    let o_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.self_attn.o_proj"))?;
    let q_norm = load_opt_norm_from_lease(lease, &format!("{layer_prefix}.self_attn.q_norm"), c.rms_norm_eps)?;
    let k_norm = load_opt_norm_from_lease(lease, &format!("{layer_prefix}.self_attn.k_norm"), c.rms_norm_eps)?;
    let gate_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.mlp.gate_proj"))?;
    let up_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.mlp.up_proj"))?;
    let down_proj = load_linear_from_lease(lease, &format!("{layer_prefix}.mlp.down_proj"))?;

    let h = input_norm.forward(x)?;
    let yq = q_proj.forward_with(&h, MatmulImpl::Exact)?;
    let yk = k_proj.forward_with(&h, MatmulImpl::Exact)?;
    let yv = v_proj.forward_with(&h, MatmulImpl::Exact)?;

    let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
        let y = y.try_reshape(&[b, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
        match norm {
            Some(nm) => nm.forward(&y),
            None => Ok(y),
        }
    };
    let q = heads(&yq, c.num_heads, &q_norm)?.try_rope(cos, sin, false)?;
    let q = match q_temp {
        Some(ts) => q.try_binary(ts, BinaryOp::Mul)?,
        None => q,
    };
    let k = heads(&yk, c.num_kv_heads, &k_norm)?.try_rope(cos, sin, false)?;
    let v = heads(&yv, c.num_kv_heads, &None)?;
    let o = AttnImpl::Exact
        .attend(&q, &k, &v, scale, mask)?
        .try_transpose(&[0, 2, 1, 3])?
        .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    let s = x.try_binary(&o_proj.forward_with(&o, MatmulImpl::Exact)?, BinaryOp::Add)?;
    let hn = post_attn_norm.forward(&s)?;
    let mlp = Mlp {
        gate_up: Projections::Separate(vec![gate_proj, up_proj]),
        down: down_proj,
    };
    let out = s.try_binary(&mlp.forward_with(&hn, MatmulImpl::Exact)?, BinaryOp::Add)?;
    crate::eval(&[&out])?;
    Ok(out)
}

/// Stream `L0..slot-1` from a safetensors directory strictly under `ExecMode::Exact` using the
/// zero-`mmap`, `F_NOCACHE` 2-slot [`StreamRing`], and atomically write `wsp-prelude-v1`.
pub fn run_streaming_prelude_dir(opts: &CachePreludeOpts) -> Result<CachePreludeReport> {
    check_write_destination(&opts.out_path, &[&opts.model_dir, &opts.prompts_path])?;

    let spec = PreludeModelSpec::from_safetensors_dir_header_only(&opts.model_dir)?;
    let cfg_bytes = read_bounded_file(&opts.model_dir.join("config.json"), MAX_W0_CONFIG_BYTES)?;
    let cfg_root = json::parse_bytes(&cfg_bytes)?;
    let cfg_inner = cfg_root.get("text_config").filter(|v| !v.is_null()).unwrap_or(&cfg_root);

    let default_slot = cfg_inner
        .get("loop_start")
        .or_else(|| cfg_inner.get("loop_region_start"))
        .and_then(Json::as_u64)
        .and_then(|u| usize::try_from(u).ok())
        .unwrap_or(26);
    let slot = opts.slot.unwrap_or(default_slot);
    if slot == 0 || slot > spec.num_layers {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: --slot {slot} out of range 1..={}",
            spec.num_layers
        )));
    }

    let (prompts, prompts_sha256) = read_prompts_jsonl(&opts.prompts_path)?;
    let (b, token_ids_vec, seq_lens_vec, tokenizer_sha256) =
        tokenize_prelude_batch(&opts.model_dir, &prompts, opts.batch_size, opts.seq_len)?;

    let catalog = Arc::new(ShardCatalog::open_dir(&opts.model_dir)?);
    let embed_name = catalog
        .names()
        .filter(|n| n.ends_with("embed_tokens.weight"))
        .min_by_key(|n| n.len())
        .ok_or_else(|| Error::Format("no embed_tokens.weight tensor in checkpoint".into()))?
        .to_string();
    let prefix = embed_name.trim_end_matches("embed_tokens.weight").to_string();

    if super::prelude_glm5::is_glm_loop_config(&cfg_root) {
        return super::prelude_glm5::run_streaming_glm_loop_prelude(
            opts,
            spec,
            &cfg_root,
            slot,
            b,
            &token_ids_vec,
            &seq_lens_vec,
            prompts_sha256,
            tokenizer_sha256,
            catalog,
            &embed_name,
            &prefix,
        );
    }

    if !SUPPORTED_DENSE_PRELUDE_ARCHES.contains(&spec.model_arch.as_str()) {
        return Err(Error::Unsupported(format!(
            "wsp prelude: unsupported dense architecture {:?} for streaming prelude",
            spec.model_arch
        )));
    }
    if spec.hc_mult > 1 {
        return Err(Error::Unsupported(format!(
            "wsp prelude: streamed dense prelude does not support hc_mult={} > 1",
            spec.hc_mult
        )));
    }

    let model_cfg = Config::from_json(&cfg_root)?;
    if model_cfg.quantization.is_some()
        || model_cfg.moe.is_some()
        || model_cfg.hybrid.is_some()
        || model_cfg.layer_attn.is_some()
    {
        return Err(Error::Unsupported(format!(
            "wsp prelude: streaming dir execution for architecture {:?} with quantized/hybrid/MoE/layer_attn config is unsupported in Slice 2",
            spec.model_arch
        )));
    }

    let mut plans: Vec<LayerLoadPlan> = Vec::with_capacity(slot);
    for i in 0..slot {
        let lp = format!("{prefix}layers.{i}.");
        let names: Vec<String> = catalog
            .names()
            .filter(|n| n.starts_with(&lp))
            .map(str::to_string)
            .collect();
        if names.is_empty() {
            return Err(Error::Format(format!(
                "wsp prelude: checkpoint has no tensors for layer {i} (prefix {lp:?})"
            )));
        }
        plans.push(catalog.plan_layer(i, &names)?);
    }
    let slot_bytes = plans.iter().map(|p| p.total_bytes).max().unwrap_or(1).max(1);

    // Embed tokens via unmapped pread (zero mmap) and drop embed weight before allocating ring.
    let mut x = {
        let embed_w = catalog.read_array_unmapped(&embed_name, opts.device)?;
        let emb = Embedding::device(Linear::Dense { w: embed_w, bias: None }, false);
        let h = emb
            .forward(&token_ids_vec, opts.device)?
            .try_reshape(&[b, opts.seq_len, model_cfg.hidden_size])?;
        crate::eval(&[&h])?;
        h
    };

    let (cos, sin) = crate::rope::scaled_tables(
        0,
        opts.seq_len,
        model_cfg.head_dim,
        model_cfg.rope_theta,
        &model_cfg.rope_scaling,
        opts.seq_len as u64,
        opts.device,
    )?;
    let scale = 1.0 / (model_cfg.head_dim as f32).sqrt();
    let mask = AttnMask::Causal { offset: 0, window: uniform_swa_window(&model_cfg)? };
    let q_temp = crate::nn::attn_temp_scale_array(
        model_cfg.attn_temp_scale,
        0,
        opts.seq_len,
        x.dtype(),
        opts.device,
    )?;

    let mut ring_cfg = StreamRingConfig::new(opts.device, slot_bytes);
    ring_cfg.skip_preflight = opts.skip_preflight;
    let mut ring = StreamRing::open(Arc::clone(&catalog), ring_cfg)?;

    let mut next_submit = 0usize;
    while next_submit < plans.len().min(2) {
        ring.submit(plans[next_submit].clone())?;
        next_submit += 1;
    }

    for i in 0..slot {
        let lease = ring.acquire()?;
        let lp = format!("{prefix}layers.{i}");
        let x_next = run_streamed_dense_layer_exact(
            &lease,
            &lp,
            &model_cfg,
            &x,
            &cos,
            &sin,
            q_temp.as_ref(),
            b,
            opts.seq_len,
            scale,
            mask,
        )?;
        x = x_next;
        ring.recycle(lease)?;
        if next_submit < plans.len() {
            ring.submit(plans[next_submit].clone())?;
            next_submit += 1;
        }
    }
    drop(ring);

    let x0 = ensure_bf16(x)?;
    crate::eval(&[&x0])?;
    let token_ids = Array::from_indices(&token_ids_vec, &[b, opts.seq_len], opts.device)?;
    let seq_lens = Array::from_indices(&seq_lens_vec, &[b], opts.device)?;

    let meta = PreludeMetadata {
        format: PRELUDE_FORMAT_VERSION.to_string(),
        w0_sha256: spec.w0_sha256,
        prompts_sha256,
        tokenizer_sha256,
        model_arch: spec.model_arch,
        slot,
        num_layers: spec.num_layers,
        hidden_size: spec.hidden_size,
        batch_size: b,
        seq_len: opts.seq_len,
        loop_swa_window: spec.loop_swa_window,
        exec_mode: PRELUDE_EXEC_MODE.to_string(),
        hc_mult: spec.hc_mult,
    };
    let bundle = PreludeBundle {
        meta: meta.clone(),
        x0,
        token_ids,
        seq_lens,
        x0_streams: None,
    };
    save_prelude_atomic(&opts.out_path, &bundle, &[&opts.model_dir, &opts.prompts_path])?;

    Ok(CachePreludeReport {
        meta,
        out_path: opts.out_path.clone(),
        streamed_layers: slot,
        slot_bytes,
    })
}
