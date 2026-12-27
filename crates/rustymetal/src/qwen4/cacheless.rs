//! Cacheless Exact Qwen4 blocks shared by probes and activation checkpoint replay.

use super::{Qwen4Extra, attention_qkv, gated_attention_output, hc_combine, mm, sparse_gqa_attention_gathered};
use crate::lora::Module;
use crate::nn::{LlamaModel, Mixer};
use crate::nn::probe_types::MlpActivationTap;
use crate::{Array, AttnImpl, AttnMask, Error, MatmulImpl, Result};

#[derive(Clone)]
pub(crate) struct Qwen4Env {
    b: usize,
    t: usize,
    d: usize,
    rotary: usize,
    end: u64,
    cos: Array,
    sin: Array,
    ple_emb: Option<Array>,
}

pub(crate) struct FfnInput {
    pub(crate) res: Array,
    pub(crate) hidden: Array,
    pub(crate) inject: Array,
    pub(super) attention: Option<AttentionProbeState>,
}

pub(super) struct AttentionProbeState {
    pub gated_input: Array,
    pub output: Array,
    pub res: Array,
    pub inject: Array,
}

impl Qwen4Env {
    pub(crate) fn new(
        model: &LlamaModel, q4: &Qwen4Extra, tokens: &[u32], b: usize, rope_len: Option<u64>, stop_at: usize,
    ) -> Result<(Self, Array)> {
        let (env, res) = Self::new_from_start(model, q4, tokens, b, rope_len, 0, stop_at)?;
        let res = res.ok_or_else(|| Error::Internal("Qwen4Env::new missing initial residual".into()))?;
        Ok((env, res))
    }

    /// Construct a cacheless Qwen4 environment for layers `start_at..=stop_at`.
    /// When `start_at > 0` (e.g. `0..L_start` prefix-cache resume), skips `embed` and skips
    /// Layer-2 `ple_store` NVMe reads whenever `pc.layer < start_at` (`approved-spec.md` §2).
    pub(crate) fn new_from_start(
        model: &LlamaModel, q4: &Qwen4Extra, tokens: &[u32], b: usize, rope_len: Option<u64>,
        start_at: usize, stop_at: usize,
    ) -> Result<(Self, Option<Array>)> {
        super::check_forward_options(model)?;
        if tokens.iter().copied().any(crate::vision::media::is_media) {
            return Err(Error::Unsupported("cacheless Qwen4 does not support media tokens".into()));
        }
        if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
            return Err(Error::InvalidArgument("cacheless Qwen4 requires non-empty tokens divisible by batch size".into()));
        }
        let c = &model.config;
        let t = tokens.len() / b;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = rope_len.unwrap_or(t as u64);
        let (cos, sin) = mm::rope_for(model, None, 0, t, rotary, end, model.device)?;
        let d = c.hidden_size;
        let (res, act_dt) = if start_at == 0 {
            let emb = model.embed.forward(tokens, model.device)?;
            let dt = emb.dtype();
            let r = emb.try_reshape(&[b, t, 1, d])?
                .try_broadcast_to(&[b, t, q4.config.hc_count, d])?.try_contiguous()?;
            (Some(r), dt)
        } else {
            (None, model.activation_dtype())
        };
        let ple_emb = match (&q4.config.ple, &q4.ple_table) {
            (Some(pc), Some(tbl)) if pc.layer >= start_at && pc.layer <= stop_at => {
                let rows = match tbl.submit_step(&[], tokens, b, pc, act_dt)? {
                    Some(ticket) => ticket.finish(model.device)?,
                    None => tbl.gather(&[], tokens, b, pc, act_dt, model.device)?,
                };
                crate::eval(&[&rows])?;
                Some(rows)
            }
            (Some(pc), None) if pc.layer >= start_at && pc.layer <= stop_at => {
                return Err(Error::Format("Qwen4 PLE configured without per_layer_token_embd".into()));
            }
            _ => None,
        };
        Ok((Self { b, t, d, rotary, end, cos, sin, ple_emb }, res))
    }

    pub(crate) fn ffn_input(&self, model: &LlamaModel, q4: &Qwen4Extra, i: usize, res: &Array, capture_attention: bool) -> Result<FfnInput> {
        let c = &model.config;
        let layer = &model.layers[i];
        let ql = &q4.layers[i];
        let exact = MatmulImpl::Exact;
        let ple_res;
        let res = if let Some(ple) = &ql.ple {
            let pe = self.ple_emb.as_ref().ok_or_else(|| Error::Internal("PLE layer without gathered embeddings".into()))?;
            ple_res = ple.forward_with_spec(res, pe, None, exact, false, Some(&q4.unit_d))?.0;
            &ple_res
        } else {
            res
        };
        let (h, inj) = ql.hc_attn.forward_with_opts(res, exact, Some(&q4.unit_d), false)?;
        let inj = inj.ok_or_else(|| Error::Internal("layer hc_attn missing inject".into()))?;
        let ad = model.active_adapter();
        let lora = |m| ad.get(i, m);
        let mut attention = None;
        let y = match &layer.mixer {
            Mixer::Linear(la) => {
                let ads = [Module::InProjQkv, Module::InProjZ, Module::InProjB, Module::InProjA, Module::OutProj].map(lora);
                la.forward_adapted_with(&h, None, &ads, exact)?.0
            }
            Mixer::Attention(a) => {
                let (q, k, v, gate) = attention_qkv(model, i, a, &h, self.b, self.t, &self.cos, &self.sin, exact)?;
                let scale = reference::ops::div(1.0, reference::ops::sqrt(c.head_dim as f32));
                let o = if let Some(idx) = &ql.indexer {
                    let (sel, _, _) = idx.select_keys_with(
                        &h, None, None, None, 0, &self.cos, &self.sin, self.rotary,
                        c.rope_theta, &c.rope_scaling, self.end, exact,
                    )?;
                    sparse_gqa_attention_gathered(&q, &k, &v, self.t, scale, &sel, 0)?
                } else {
                    AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: 0, window: 0 })?
                };
                let o = gated_attention_output(c, &o, gate.as_ref(), self.b, self.t)?;
                let output = crate::lora::linear_adapted(&a.o, &o, lora(Module::O), exact)?;
                if capture_attention {
                    attention = Some(AttentionProbeState {
                        gated_input: o, output: output.clone(), res: res.clone(), inject: inj.clone(),
                    });
                }
                output
            }
        };
        let res = hc_combine(res, &y, &inj)?;
        let (hidden, inject) = ql.hc_ffn.forward_with_opts(&res, exact, Some(&q4.unit_d), false)?;
        let inject = inject.ok_or_else(|| Error::Internal("layer hc_ffn missing inject".into()))?;
        Ok(FfnInput { res, hidden, inject, attention })
    }

    pub(super) fn probe_layer(
        &self, model: &LlamaModel, i: usize, x: &Array,
        capture: bool, stop: bool, positions: Option<&[usize]>,
    ) -> Result<(Option<Array>, Option<MlpActivationTap>)> {
        let q4 = model.qwen4.as_ref().ok_or_else(|| Error::Internal("Qwen4 probe missing decoder".into()))?;
        let f = self.ffn_input(model, q4, i, x, false)?;
        let (y, tap) = crate::lora::feed_forward_probed(model, i, &model.layers[i], &f.hidden, capture, stop, positions)?;
        let out = y.map(|y| hc_combine(&f.res, &y, &f.inject)).transpose()?;
        Ok((out, tap))
    }

    pub(crate) fn chunk(&self, model: &LlamaModel, lo: usize, hi: usize, x: &Array) -> Result<Array> {
        let q4 = model.qwen4.as_ref().ok_or_else(|| Error::Internal("Qwen4 checkpoint missing decoder".into()))?;
        let mut x = x.clone();
        for i in lo..hi {
            let f = self.ffn_input(model, q4, i, &x, false)?;
            let y = crate::lora::feed_forward(model, i, &model.layers[i], &f.hidden)?;
            x = hc_combine(&f.res, &y, &f.inject)?;
        }
        Ok(x)
    }

    pub(crate) fn readout(&self, q4: &Qwen4Extra, x: &Array) -> Result<Array> {
        q4.head_hc.forward_with_opts(x, MatmulImpl::Exact, Some(&q4.unit_d), false)?.0
            .try_reshape(&[self.b * x.shape()[1], self.d])
    }
}
