//! Static FP32 3-stream wide residual, block forward pass, and exact KV / DSA / GDP-3 memory
//! accounting (`docs/FP_CONTRACT_NEMOCHONK.md` §2, §6).

use super::config::{NemoChonkConfig, WIDE_RESIDUAL_STREAMS};
use super::dsa::{DSA_SELECT_Q_TILE, DSA_TILE_TK_THRESHOLD, NemoChonkMqaLayer};
use super::gdp::NemoChonkGdpLayer;
use super::moe::{NemoChonkDenseMlp, NemoChonkMoe};
use super::mtp::NemoChonkMtpHead;
use crate::kvcache::{KvCache, KvCacheConfig, KvEstimate, KvUse};
use crate::linear::LinearState;
use crate::nn::{LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Precomputed static FP32 3-stream wide-residual coefficients for one sublayer (`read`, `write`,
/// and diagonal `keep = diag(hc_*_mix)`).
pub struct NemoChonkWideConn {
    /// Precomputed `sigmoid(read_logit)` `[3]`.
    pub read: [f32; WIDE_RESIDUAL_STREAMS],
    /// Precomputed `2 * sigmoid(write_logit)` `[3]`.
    pub write: [f32; WIDE_RESIDUAL_STREAMS],
    /// Precomputed diagonal `1 - max_forget * sigmoid(-retention_logit)` `[3]` (off-diagonals 0).
    pub keep: [f32; WIDE_RESIDUAL_STREAMS],
}

/// 3-term left fold in `F32` (NO FMA): `add(add(mul(w[0], s[0]), mul(w[1], s[1])), mul(w[2], s[2]))`.
pub fn wide_read_fold(streams: &[Array; WIDE_RESIDUAL_STREAMS], w: &[f32; WIDE_RESIDUAL_STREAMS]) -> Result<Array> {
    let dev = streams[0].device();
    let t0 = streams[0].try_binary(&Array::scalar(w[0], dev)?, BinaryOp::Mul)?;
    let t1 = streams[1].try_binary(&Array::scalar(w[1], dev)?, BinaryOp::Mul)?;
    let t2 = streams[2].try_binary(&Array::scalar(w[2], dev)?, BinaryOp::Mul)?;
    t0.try_binary(&t1, BinaryOp::Add)?.try_binary(&t2, BinaryOp::Add)
}

/// Read from the 3-stream wide residual and apply `norm` (`RMSNorm` in `F32`, rounded to `act_dt`).
pub fn wide_read_norm(
    streams: &[Array; WIDE_RESIDUAL_STREAMS],
    w: &[f32; WIDE_RESIDUAL_STREAMS],
    norm: &RmsNorm,
    act_dt: Dtype,
) -> Result<Array> {
    let folded = wide_read_fold(streams, w)?;
    norm.forward(&folded)?.try_astype(act_dt)
}

/// Diagonal write into the 3-stream wide residual in `F32` (NO FMA):
/// `Y[k] = add(mul(keep[k], X[k]), mul(write[k], u_f32))`.
pub fn wide_write_diag(
    streams: &mut [Array; WIDE_RESIDUAL_STREAMS],
    conn: &NemoChonkWideConn,
    u: &Array,
) -> Result<()> {
    let dev = u.device();
    let u32 = u.try_astype(Dtype::F32)?;
    for ((s, &keep_k), &write_k) in streams.iter_mut().zip(&conn.keep).zip(&conn.write) {
        let kept = s.try_binary(&Array::scalar(keep_k, dev)?, BinaryOp::Mul)?;
        let upd = u32.try_binary(&Array::scalar(write_k, dev)?, BinaryOp::Mul)?;
        *s = kept.try_binary(&upd, BinaryOp::Add)?;
    }
    Ok(())
}

/// Token mixer of one NemoChonk trunk block.
pub enum NemoChonkMixer {
    Gdp(Box<NemoChonkGdpLayer>),
    Mqa(Box<NemoChonkMqaLayer>),
}

/// Optional FFN sublayer of one NemoChonk trunk block.
pub enum NemoChonkFfn {
    Dense {
        norm: RmsNorm,
        conn: NemoChonkWideConn,
        mlp: NemoChonkDenseMlp,
    },
    Moe {
        /// Post-mixer FFN read norm (for shared expert).
        norm: RmsNorm,
        /// Pre-mixer Shortcut MoE read weights `[3]` (`hc_moe_read`).
        shortcut_read: [f32; WIDE_RESIDUAL_STREAMS],
        /// Pre-mixer Shortcut MoE norm (`ffn_pre_exp_norm`).
        shortcut_norm: RmsNorm,
        /// FFN connection (`hc_ffn_read`, `hc_ffn_write`, `hc_ffn_mix`).
        conn: NemoChonkWideConn,
        moe: Box<NemoChonkMoe>,
    },
}

/// One trunk block: mixer (`GDP-3` or `Sparse-MQA + DSA`) and optional FFN (`Dense` or `Moe`).
pub struct NemoChonkBlock {
    pub attn_norm: RmsNorm,
    pub attn_conn: NemoChonkWideConn,
    pub mixer: NemoChonkMixer,
    pub ffn: Option<NemoChonkFfn>,
}

impl NemoChonkBlock {
    /// For a Sparse-MQA/DSA block, returns `(h_kv, head_dim, has_trained_indexer)`; `None` for GDP recurrent blocks.
    pub(crate) fn mqa_kv_info(&self) -> Option<(usize, usize, bool)> {
        match &self.mixer {
            NemoChonkMixer::Gdp(_) => None,
            NemoChonkMixer::Mqa(m) => Some((m.num_kv_heads, m.head_dim, m.indexer.top_k > 0)),
        }
    }
}

/// NemoChonk subsystem attached to [`LlamaModel::nemochonk`].
pub struct NemoChonkExtra {
    pub config: NemoChonkConfig,
    /// Final wide-residual readout weights `hc_head_read.weight` `[3]`.
    pub head_read: [f32; WIDE_RESIDUAL_STREAMS],
    pub layers: Vec<NemoChonkBlock>,
    /// Optional inline Multi-Token Prediction (`blk.{layers}`) head.
    pub mtp: Option<Box<NemoChonkMtpHead>>,
}

impl NemoChonkExtra {
    pub(crate) fn moe_block_mask(&self) -> Vec<bool> {
        self.layers.iter().map(|b| matches!(b.ffn, Some(NemoChonkFfn::Moe { .. }))).collect()
    }

    /// Collect all resident trunk weight arrays for memory accounting (inline MTP weights are
    /// walked separately by `crate::mtp::head_arrays`).
    pub fn arrays(&self) -> Vec<Array> {
        let mut out = Vec::new();
        for blk in &self.layers {
            out.push(blk.attn_norm.weight.clone());
            match &blk.mixer {
                NemoChonkMixer::Gdp(g) => g.arrays(&mut out),
                NemoChonkMixer::Mqa(m) => m.arrays(&mut out),
            }
            if let Some(ffn) = &blk.ffn {
                match ffn {
                    NemoChonkFfn::Dense { norm, mlp, .. } => {
                        out.push(norm.weight.clone());
                        mlp.arrays(&mut out);
                    }
                    NemoChonkFfn::Moe { norm, shortcut_norm, moe, .. } => {
                        out.push(norm.weight.clone());
                        out.push(shortcut_norm.weight.clone());
                        moe.arrays(&mut out);
                    }
                }
            }
        }
        out
    }
}

/// Forward pass returning un-normed `[B * T, D]` hidden states (read out from the 3-stream wide
/// residual via `hc_head_read`; [`LlamaModel::norm_hidden_for_logits`] then applies `output_norm`).
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    nc: &NemoChonkExtra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    pad_mask: Option<&Array>,
) -> Result<Array> {
    if model.steer.is_some() {
        return Err(Error::Unsupported(
            "residual steering is not yet supported on NemoChonk models".into(),
        ));
    }
    if let Some(ca) = cache.as_deref() {
        if ca.poisoned {
            return Err(Error::Unsupported(
                "this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into(),
            ));
        }
        if ca.config().window.is_some() || ca.config().quant.is_some() {
            return Err(Error::Unsupported(
                "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let dev = model.device;
    let n = nc.layers.len();
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let cap_steps = cache.as_deref().is_some_and(|kv| kv.capture_spec_steps && t > 1);
    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;

    let emb = if model.media.is_some() || tokens.iter().copied().any(crate::vision::media::is_media) {
        crate::vision::mm_splice::embed(model, tokens, dev)?
    } else {
        model.embed.forward(tokens, dev)?
    }
    .try_reshape(&[b, t, c.hidden_size])?;
    let act_dt = model.activation_dtype();
    let emb_f32 = emb.try_astype(Dtype::F32)?;
    let mut streams: [Array; WIDE_RESIDUAL_STREAMS] = [emb_f32.clone(), emb_f32.clone(), emb_f32];

    let mut new_kv: Vec<Option<(Array, Array)>> = Vec::with_capacity(n);
    let mut new_lin: Vec<Option<LinearState>> = Vec::with_capacity(n);
    let mut new_idx_k: Vec<Option<Array>> = Vec::with_capacity(n);
    let new_idx_pool: Vec<Option<Array>> = vec![None; n];
    let mut spec_lin: Vec<Vec<Option<LinearState>>> = if cap_steps {
        (0..t - 1).map(|_| Vec::with_capacity(n)).collect()
    } else {
        Vec::new()
    };

    for (i, blk) in nc.layers.iter().enumerate() {
        let cur = wide_read_norm(&streams, &blk.attn_conn.read, &blk.attn_norm, act_dt)?;
        // Pre-mixer Shortcut MoE read happens BEFORE the mixer writes to `streams`.
        let rows = b * t;
        let shortcut = match &blk.ffn {
            Some(NemoChonkFfn::Moe { shortcut_read, shortcut_norm, .. }) => {
                Some(wide_read_norm(&streams, shortcut_read, shortcut_norm, act_dt)?.try_reshape(&[rows, c.hidden_size])?)
            }
            _ => None,
        };
        let offloaded_pre = match (&blk.ffn, &shortcut) {
            (Some(NemoChonkFfn::Moe { moe, .. }), Some(sc)) => {
                if let Some(handle) = moe.offloaded_handle()
                    && handle.store.should_overlap_decode(rows)
                {
                    let pre = moe.prepare_routed(sc, act_dt, mm)?;
                    // Flush prior-layer graph & compute exact routed expert indices BEFORE submitting mixer.
                    crate::eval(&[&cur, &streams[0], &streams[1], &streams[2], &pre.idx, &pre.w, &pre.hb])?;
                    Some((handle, pre))
                } else {
                    None
                }
            }
            _ => None,
        };

        let mixer_out = match &blk.mixer {
            NemoChonkMixer::Gdp(gdp) => {
                let prev = cache.as_deref().and_then(|kv| kv.linear_state(i));
                let (y, st, steps) = gdp.forward(&cur, prev, pad_mask, mm, cap_steps)?;
                new_kv.push(None);
                new_lin.push(Some(st));
                new_idx_k.push(None);
                for (dst, sl) in spec_lin.iter_mut().zip(steps) {
                    dst.push(Some(sl));
                }
                y
            }
            NemoChonkMixer::Mqa(mqa) => {
                let (y, kv_opt, idx_k_opt) = mqa.forward(&cur, i, cache.as_deref(), offset, mm, fast)?;
                new_kv.push(kv_opt);
                new_lin.push(None);
                new_idx_k.push(idx_k_opt);
                for dst in &mut spec_lin {
                    dst.push(None);
                }
                y
            }
        };

        // Pre-mixer `pread` overlap: submit mixer command buffer (0 MoE arena handles bound),
        // stage this block's 2-matrix MoE experts on CPU (`Arc::get_mut` safe), then await ticket.
        let overlapped = if let Some((handle, pre)) = offloaded_pre {
            let mut m_roots: Vec<&Array> = vec![&mixer_out];
            if let Some(Some((k, v))) = new_kv.last() {
                m_roots.push(k);
                m_roots.push(v);
            }
            if let Some(Some(st)) = new_lin.last() {
                m_roots.push(&st.conv);
                m_roots.push(&st.s);
            }
            if let Some(Some(ik)) = new_idx_k.last() {
                m_roots.push(ik);
            }
            for step in &spec_lin {
                if let Some(Some(st)) = step.last() {
                    m_roots.push(&st.conv);
                    m_roots.push(&st.s);
                }
            }
            let mixer_ticket = crate::eval::eval_submit(&m_roots)?;
            let staged_res = handle.store.stage_decode_layer_overlap(handle.phys_layer, &pre.idx);
            let wait_res = mixer_ticket.wait();
            let staged = staged_res?;
            wait_res?;
            Some((pre, staged))
        } else {
            None
        };

        wide_write_diag(&mut streams, &blk.attn_conn, &mixer_out)?;

        if let Some(ffn) = &blk.ffn {
            match ffn {
                NemoChonkFfn::Dense { norm, conn, mlp } => {
                    let h = wide_read_norm(&streams, &conn.read, norm, act_dt)?;
                    let y = mlp.forward(&h, mm)?;
                    wide_write_diag(&mut streams, conn, &y)?;
                }
                NemoChonkFfn::Moe { norm, conn, moe, .. } => {
                    let h = wide_read_norm(&streams, &conn.read, norm, act_dt)?;
                    let h2 = h.try_reshape(&[rows, c.hidden_size])?;
                    let _reap_block = crate::moe::reap_bridge::enter_block(i);
                    let y_2d = match overlapped {
                        Some((pre, staged)) => moe.finish_routed(&h2, pre, staged, mm)?,
                        None => {
                            let sc = shortcut
                                .ok_or_else(|| Error::Internal("nemochonk: missing shortcut read".into()))?;
                            moe.forward(&h2, &sc, mm)?
                        }
                    };
                    let y = y_2d.try_reshape(&[b, t, c.hidden_size])?;
                    wide_write_diag(&mut streams, conn, &y)?;
                }
            }
        }
    }

    let head_in = wide_read_fold(&streams, &nc.head_read)?;
    if let Some(kv) = cache {
        kv.commit_qwen4(
            new_kv,
            new_lin,
            new_idx_k,
            new_idx_pool,
            vec![None; n],
            tokens,
            0,
            spec_lin,
            Vec::new(),
        );
        if kv.mtp_capture_enabled() {
            // MTP reads the main model's hidden after the final `output_norm` (`[B, T, D]`).
            kv.set_mtp_hidden(model.norm.forward(&head_in)?);
        }
    }
    head_in.try_reshape(&[b * t, c.hidden_size])
}

/// Byte budget of `T = 4` `KvSpecSteps` intermediate GDP-3 snapshots (`3` steps) when MTP is active.
pub(crate) fn spec_steps_bytes(nc: &NemoChonkConfig, has_mtp: bool, dt: Dtype) -> usize {
    if !has_mtp {
        return 0;
    }
    let n_gdp = nc.gdp_block_count();
    if n_gdp == 0 {
        return 0;
    }
    let bucket = crate::alloc::bucket;
    let g = &nc.gdp;
    let s_bytes = g.num_heads.saturating_mul(g.v_head_dim).saturating_mul(g.k_head_dim).saturating_mul(4);
    let conv_bytes = g.conv_kernel.saturating_sub(1).saturating_mul(g.conv_dim()).saturating_mul(dt.size());
    let per_step = n_gdp.saturating_mul(bucket(s_bytes).saturating_add(bucket(conv_bytes)));
    per_step.saturating_mul(super::mtp::NEMO_MTP_DEFAULT_K)
}

/// Adjust [`KvEstimate`] for NemoChonk's FP32 shared DSA `idx_k` (`kpool = 1`, `0 B` `idx_pool`),
/// tiled `QsaSelect` (`Tq <= 64` when `Tk > 4096`) scratch, and compact `GDP-3` recurrent + 3-row
/// conv state (`27.0 MiB` Nano / `56.25 MiB` Flash).
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    nc: &NemoChonkExtra,
    c: &crate::nn::Config,
    dt: Dtype,
    prompt: usize,
    context: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    adjust_kv_estimate_cfg(est, &nc.config, nc.mtp.is_some(), c, dt, prompt, context, config, usage);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate_cfg(
    est: &mut KvEstimate,
    nc: &NemoChonkConfig,
    has_mtp: bool,
    c: &crate::nn::Config,
    dt: Dtype,
    prompt: usize,
    context: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let bucket = crate::alloc::bucket;
    let rows = config.rows_at(context);
    let call = if usage == KvUse::MultiTurn {
        prompt.max(context.saturating_sub(prompt))
    } else {
        prompt
    };
    let t_call = config.chunk().map_or(call, |ch| ch.min(call)).max(1);
    let first_rows = config.rows_at(config.chunk().map_or(prompt, |ch| ch.min(prompt)).max(1));
    let grew = rows > first_rows;
    let prev_rows = if grew { (rows / 2).max(first_rows) } else { 0 };

    // 1. Optional inline MTP Sparse-MQA K+V store (+1.0 KiB/tok Nano BF16; 0 B GDP state).
    if has_mtp {
        let kv_row_b = c.num_kv_heads.saturating_mul(config.row_bytes(c.head_dim, dt));
        est.bytes_per_token = est.bytes_per_token.saturating_add(2usize.saturating_mul(kv_row_b));
        est.bytes = est
            .bytes
            .saturating_add(2usize.saturating_mul(bucket(rows.saturating_mul(kv_row_b))));
        if grew {
            est.growth_bytes = est
                .growth_bytes
                .saturating_add(2usize.saturating_mul(bucket(prev_rows.saturating_mul(kv_row_b))));
        }
    }

    // 2. FP32 shared DSA `idx_k` (kpool == 1 => qwen4_idx_pool is None, 0 B; +1 layer when MTP loaded).
    let n_attn = nc.attention_block_count() + usize::from(has_mtp);
    let dsa = &nc.dsa;
    if n_attn > 0 {
        let idx_row_b = dsa.head_dim.saturating_mul(4); // 1 shared FP32 head (512 B/layer -> 4 KiB/tok Nano)
        est.bytes_per_token = est.bytes_per_token.saturating_add(n_attn.saturating_mul(idx_row_b));
        let idx_store = bucket(rows.saturating_mul(idx_row_b));
        est.bytes = est.bytes.saturating_add(n_attn.saturating_mul(idx_store));
        if grew {
            let prev_store = bucket(prev_rows.saturating_mul(idx_row_b));
            est.growth_bytes = est.growth_bytes.saturating_add(n_attn.saturating_mul(prev_store));
        }
        // DSA selection scratch when context > top_k (tiled Tq <= 64 when Tk > 4096).
        if context > dsa.top_k {
            let tq_eff = if context > DSA_TILE_TK_THRESHOLD {
                t_call.min(DSA_SELECT_Q_TILE)
            } else {
                t_call
            };
            let idx_scores = 2usize.saturating_mul(bucket(
                dsa.num_heads
                    .saturating_mul(tq_eff)
                    .saturating_mul(context)
                    .saturating_mul(4),
            ));
            let npow2 = context.checked_next_power_of_two().unwrap_or(usize::MAX);
            let bitonic = bucket(tq_eff.saturating_mul(npow2).saturating_mul(8));
            let sel_scratch = idx_scores.saturating_add(bitonic);
            let qsa_scores = bucket(
                c.num_heads
                    .saturating_mul(t_call)
                    .saturating_mul(dsa.top_k.min(context))
                    .saturating_mul(dt.size()),
            );
            let total_dsa = sel_scratch.saturating_add(qsa_scores);
            if total_dsa > est.attention_scratch_bytes {
                est.attention_scratch_bytes = total_dsa;
            }
        }
    }

    // 3. Compact GDP-3 recurrent state `S` (`[H, Dv, Dk]` F32) + 3-row `conv` (`[K-1, conv_dim]`).
    let n_gdp = nc.gdp_block_count();
    if n_gdp > 0 {
        let g = &nc.gdp;
        let s_bytes = g.num_heads.saturating_mul(g.v_head_dim).saturating_mul(g.k_head_dim).saturating_mul(4);
        let conv_bytes = g.conv_kernel.saturating_sub(1).saturating_mul(g.conv_dim()).saturating_mul(dt.size());
        let per_layer_stored = bucket(s_bytes).saturating_add(bucket(conv_bytes));
        let stored = n_gdp.saturating_mul(per_layer_stored);
        let ck = if usage == KvUse::MultiTurn { stored } else { 0 };
        let t_eff = t_call.saturating_mul(g.num_householder);
        let packed = s_bytes.saturating_add(t_eff.saturating_mul(g.inner_size()).saturating_mul(4));
        let tr = if t_call > 1 {
            bucket(packed).saturating_add(bucket(s_bytes))
        } else {
            0
        };
        est.bytes = est.bytes.saturating_add(stored);
        est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(ck);
        est.transient_bytes = est.transient_bytes.saturating_add(tr);
    }

    est.peak_bytes = est
        .bytes
        .saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes)
        .saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCacheConfig;
    use crate::nemochonk::{
        DEFAULT_RELU_CLAMP, NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaConfig,
        NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkMoeConfig,
    };
    use crate::nn::{Config, Embedding, Linear, LlamaModel, RmsNorm};
    use crate::serve::http::HttpRequest;
    use crate::{AttnImpl, Device, ExecMode, MatmulImpl};

    #[test]
    fn nemochonk_internal_guards_and_ollama_max() -> Result<()> {
        let nc = NemoChonkConfig {
            num_streams: 3,
            blocks: vec![
                NemoChonkBlockSpec { is_gdp: true, ffn: Some(NemoChonkFfnKind::Dense(16)) },
                NemoChonkBlockSpec { is_gdp: false, ffn: Some(NemoChonkFfnKind::Moe(16)) },
            ],
            gdp: NemoChonkGdpConfig {
                num_groups: 2, num_heads: 2, k_head_dim: 8, v_head_dim: 8, conv_kernel: 4, num_householder: 3, decay_min: None,
            },
            dsa: NemoChonkDsaConfig { num_heads: 2, head_dim: 8, top_k: 4, norm_eps: 1e-6 },
            moe: NemoChonkMoeConfig {
                num_experts: 4, num_experts_per_tok: 2, latent_size: 8, shared_experts: 1,
                norm_topk_prob: true, routed_scale: 3.16, router_bias_space: "score".into(), relu_clamp: DEFAULT_RELU_CLAMP,
            },
            unemb_logits_in_fp32: true,
        };
        let emb_w = Array::from_slice(&[0.0f32; 16], &[2, 8], Device::Cpu)?;
        let nw = Array::from_slice(&[1.0f32; 8], &[8], Device::Cpu)?;
        let model = LlamaModel {
            config: Config {
                hidden_size: 8, num_layers: 2, num_heads: 2, num_kv_heads: 1, head_dim: 4,
                intermediate_size: 16, vocab_size: 2, rms_norm_eps: 1e-5, rope_theta: 10000.0,
                rope_scaling: crate::rope::Scaling::None, tie_word_embeddings: Some(false),
                quantization: None, moe: None, hybrid: None, language_model_prefix: false,
                layer_attn: None, attn_temp_scale: None, sliding_window: None,
            },
            embed: Embedding::device(Linear::Dense { w: emb_w, bias: None }, false),
            layers: Vec::new(),
            norm: RmsNorm { weight: nw, eps: 1e-5, zc_raw: None },
            lm_head: None,
            device: Device::Cpu,
            adapter: None,
            attn_impl: AttnImpl::Exact,
            matmul_impl: MatmulImpl::Exact,
            exec_mode: ExecMode::Exact,
            install_in_progress: false,
            steer: None,
            decoder_prefix: "model.".into(),
            lm_head_prefix: "lm_head".into(),
            qwen4: None, llama4: None, inkling2: None, muse: None, gemma4: None, deepseek2: None,
            glm5: None, gpt_oss: None, nemotron_h: None,
            nemochonk: Some(Box::new(NemoChonkExtra { config: nc, head_read: [0.33; 3], layers: Vec::new(), mtp: None })),
            deepseek41: None,
            nanbeige: None, f32_residual: false, media: None, sampling_arch: None, source_dir: None, max_position_embeddings: None, pooling_type: None, w0_identity: None, wsp_mutated: false, wsp_patch_digest: None, wsp_edit_epoch: 0, checkpoint_every: 0, checkpoint_mask: None, sac_enabled: false, sac_family: None,
        };

        // Fail-closed Site 3: context_shift_unsupported & shift_context refuse NemoChonk.
        assert!(crate::kvcache::context_shift_unsupported(&model, &KvCacheConfig::default()).is_some());
        let mut cache = model.new_cache();
        assert!(cache.shift_context(&model, 0, 1).is_err());

        // Fail-closed Site 4: requires_atomic_multi_token_forward is true.
        assert!(model.requires_atomic_multi_token_forward());

        // Verify commit_qwen4 with idx_pool = None populates idx_k and leaves qwen4_idx_pool empty (0 B).
        let idx_k = Array::from_slice(&[1.0f32; 8], &[1, 1, 8], Device::Cpu)?;
        cache.commit_qwen4(
            vec![None, None],
            vec![None, None],
            vec![None, Some(idx_k)],
            vec![None, None],
            vec![None, None],
            &[1],
            0,
            Vec::new(),
            Vec::new(),
        );
        assert!(cache.qwen4_idx_k[1].is_some());
        assert!(cache.qwen4_idx_pool.iter().all(Option::is_none));

        // Poisoned KV cache and bypassed window/quant caches fail closed inside forward_hidden.
        let mut poisoned = model.new_cache();
        poisoned.poisoned = true;
        let perr = model.forward(&[1], &mut poisoned, true).unwrap_err();
        assert!(matches!(perr, Error::Unsupported(ref m) if m.contains("inconsistent")), "{perr}");
        let mut win_bypass = KvCache::new(
            model.cache_layers(),
            KvCacheConfig { window: Some(8), ..Default::default() },
        );
        let werr = model.forward(&[1], &mut win_bypass, true).unwrap_err();
        assert!(matches!(werr, Error::Unsupported(ref m) if m.contains("--kv-window")), "{werr}");
        let mut q_bypass = KvCache::new(
            model.cache_layers(),
            KvCacheConfig { quant: Some(crate::kvcache::KvQuant::Q8), ..Default::default() },
        );
        let qerr = model.forward(&[1], &mut q_bypass, true).unwrap_err();
        assert!(matches!(qerr, Error::Unsupported(ref m) if m.contains("--kv-quant")), "{qerr}");

        // Fingerprints distinguish NemoChonk from dense models with identical Config.
        let fp_nc = crate::kvcache::rewind::compute_arch_fingerprint(&model, &KvCacheConfig::default());
        let sf_nc = crate::serve::slot_store::model_fingerprint(&model, &KvCacheConfig::default(), "m")?;
        assert!(sf_nc.contains("arch=nemochonk;"), "{sf_nc}");
        let mut dense_twin = model;
        dense_twin.nemochonk = None;
        let fp_dense = crate::kvcache::rewind::compute_arch_fingerprint(&dense_twin, &KvCacheConfig::default());
        assert_ne!(fp_nc, fp_dense, "NemoChonk rewind fingerprint must not collide with dense");

        // Ollama shim accepts "think": "max" and maps it to reasoning_effort = "max".
        let req = HttpRequest {
            method: "POST".into(),
            path: "/api/chat".into(),
            query: String::new(),
            headers: std::collections::HashMap::new(),
            body: br#"{"model":"nemochonk","think":"max","messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
        };
        let (parsed, _) = crate::serve::ollama::parse_generation_body(&req, None).map_err(|(_, m)| Error::Format(m))?;
        assert_eq!(parsed.get("reasoning_effort").and_then(|v| v.as_str()), Some("max"));
        Ok(())
    }

    #[test]
    fn nemochonk_rewind_donatable_and_zero_leak() -> Result<()> {
        use crate::kvcache::rewind::{TurnRewindRing, capture_turn_checkpoint, kv_quant_tag, restore_checkpoint_into_cache};
        use crate::linear::LinearState;
        use std::sync::Arc;

        {
            let cfg = KvCacheConfig::default();
            let qtag = kv_quant_tag(&cfg);
            let mut c = KvCache::new(2, cfg);
            let k0 = Array::from_slice(&vec![0.25f32; 32 * 8], &[1, 1, 32, 8], Device::Cpu)?;
            let v0 = Array::from_slice(&vec![0.5f32; 32 * 8], &[1, 1, 32, 8], Device::Cpu)?;
            let ik0 = Array::from_slice(&vec![0.75f32; 32 * 8], &[1, 32, 8], Device::Cpu)?;
            let conv0 = Array::from_slice(&[1.0f32; 3 * 16], &[1, 3, 16], Device::Cpu)?;
            let s0 = Array::from_slice(&[2.0f32; 2 * 8 * 8], &[1, 2, 8, 8], Device::Cpu)?;
            let hc0 = Array::from_slice(&[0.1f32; 32], &[1, 1, 32], Device::Cpu)?;
            crate::eval(&[&k0, &v0, &ik0, &conv0, &s0, &hc0])?;
            c.commit_qwen4(
                vec![None, Some((k0, v0))],
                vec![Some(LinearState { conv: conv0, s: s0 }), None],
                vec![None, Some(ik0)],
                vec![None, None],
                vec![None, None],
                &[1, 2, 3, 4],
                0,
                Vec::new(),
                Vec::new(),
            );

            let mut ring = TurnRewindRing::new(4, 512 << 20);
            for rot in 0..6u32 {
                let conv_r = Array::from_slice(&[(rot + 1) as f32; 3 * 16], &[1, 3, 16], Device::Cpu)?;
                let s_r = Array::from_slice(&[(rot + 2) as f32; 2 * 8 * 8], &[1, 2, 8, 8], Device::Cpu)?;
                crate::eval(&[&conv_r, &s_r])?;
                c.linear[0] = Some(LinearState { conv: conv_r, s: s_r });
                c.len = 4 + rot as usize;
                let toks: Vec<u32> = (1..=(4 + rot)).collect();
                let cp = Arc::new(capture_turn_checkpoint(&c, &toks, Some(&hc0), 0xBEEF, qtag)?);
                assert_eq!(cp.mtp_last_hc.as_ref().map(|b| b.shape.as_slice()), Some([1, 1, 32].as_slice()));
                ring.insert(cp, rot == 0);
                let (ks, vs) = c.stores(1).ok_or_else(|| Error::Internal("missing kv".into()))?;
                assert!(ks.donatable(1, 1) && vs.donatable(1, 1));
                let ik = c.qwen4_idx_k[1].as_ref().ok_or_else(|| Error::Internal("missing idx_k".into()))?;
                assert!(ik.donatable(1, 1));
                let lin = c.linear_state(0).ok_or_else(|| Error::Internal("missing gdp".into()))?;
                assert!(lin.conv.donatable(1, 1) && lin.s.donatable(1, 1));
            }
            let anc = ring.pinned_anchor().cloned().ok_or_else(|| Error::Internal("missing anchor".into()))?;
            let restored = restore_checkpoint_into_cache(&mut c, &anc, 0xBEEF, qtag, Device::Cpu)
                .map_err(|r| Error::Internal(r.as_str().into()))?;
            assert_eq!(restored.as_ref().map(Array::shape), Some([1, 1, 32].as_slice()));
            assert_eq!(c.len(), 4);
            let (ks, vs) = c.stores(1).ok_or_else(|| Error::Internal("missing kv".into()))?;
            assert!(ks.donatable(1, 1) && vs.donatable(1, 1));
            let ik = c.qwen4_idx_k[1].as_ref().ok_or_else(|| Error::Internal("missing idx_k".into()))?;
            assert!(ik.donatable(1, 1));
        }
        crate::alloc::clear_cache();
        Ok(())
    }
}
