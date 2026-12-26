//! NemoChonk (`nemochonk` / Mistral 5 Nano & Flash) inline Multi-Token Prediction
//! (`blk.{layers}`) draft head and stateless 1-layer Sparse-MQA + FP32 DSA cache
//! (`docs/FP_CONTRACT_NEMOCHONK.md` §5.1).
//!
//! Plain single-stream residual (zero `hc_*`, zero recurrent GDP state):
//! 1. `e = RMSNorm(tok_embd(tokens), nextn.enorm, eps)`
//! 2. `h = RMSNorm(h_in, nextn.hnorm, eps)` (post-`output_norm` at step 0, post-`shared_head_norm` on chained steps)
//! 3. `x = F32(eh_proj(concat([e, h], axis=-1)))`
//! 4. `cur = RMSNorm(x, attn_norm, eps)`
//! 5. `residual = add_f32(x, mqa_dsa(cur))`
//! 6. `ffn_cur = RMSNorm(residual, ffn_norm, eps)`
//! 7. `routed = ffn_pre_exp_norm.map(|n| RMSNorm(x, n, eps)).unwrap_or(ffn_cur)`
//! 8. `out = add_f32(residual, moe(ffn_cur, routed))`
//! 9. `h_next = RMSNorm(out, nextn.shared_head_norm, eps)`
//! 10. Draft logits: `lm_head(h_next)` with `unemb_logits_in_fp32` (no second `output_norm`).

use super::dsa::NemoChonkMqaLayer;
use super::lin_forward;
use super::moe::NemoChonkMoe;
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
use crate::kvcache::KvCacheConfig;
use crate::mtp::cascade::{self, CascadeKv, CascadeMeta, ProposeArgs};
use crate::mtp::{DraftLogitsMode, DraftSampling, PrunedDraftHead};
use crate::nn::{Linear, LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Default chained MTP draft depth (`K = 3`, `M = K + 1 = 4` fits `t1_gguf_qmv_m4`).
pub const NEMO_MTP_DEFAULT_K: usize = 3;

const UNSUPPORTED_CACHE_ERR: &str =
    "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides";

fn check_cache_config(config: &KvCacheConfig) -> Result<()> {
    if config.window.is_some() || config.quant.is_some() {
        return Err(Error::Unsupported(UNSUPPORTED_CACHE_ERR.into()));
    }
    Ok(())
}

/// Inline `blk.{layers}` NemoChonk Multi-Token Prediction draft head (plain single-stream
/// Sparse-MQA + FP32 DSA + 2-matrix MoE, zero `hc_*`, zero GDP state).
pub struct NemoChonkMtpHead {
    pub enorm: RmsNorm,
    pub hnorm: RmsNorm,
    pub eh_proj: Linear,
    pub attn_norm: RmsNorm,
    pub mqa: Box<NemoChonkMqaLayer>,
    pub ffn_norm: RmsNorm,
    pub ffn_pre_exp_norm: Option<RmsNorm>,
    pub moe: Box<NemoChonkMoe>,
    pub shared_head_norm: RmsNorm,
}

impl NemoChonkMtpHead {
    /// Allocate an empty stateless 1-layer MQA + FP32 DSA cache for this head.
    pub fn new_state(&self, config: KvCacheConfig) -> NemoChonkMtpState {
        NemoChonkMtpState::new(config)
    }

    /// Collect all resident weight arrays of the MTP head for memory accounting.
    pub fn arrays(&self, out: &mut Vec<Array>) {
        crate::mtp::norm_arrays(&self.enorm, out);
        crate::mtp::norm_arrays(&self.hnorm, out);
        crate::mtp::lin_arrays(&self.eh_proj, out);
        crate::mtp::norm_arrays(&self.attn_norm, out);
        self.mqa.arrays(out);
        crate::mtp::norm_arrays(&self.ffn_norm, out);
        if let Some(n) = &self.ffn_pre_exp_norm {
            crate::mtp::norm_arrays(n, out);
        }
        self.moe.arrays(out);
        crate::mtp::norm_arrays(&self.shared_head_norm, out);
    }

    /// Run one MTP forward step on `h_prev: [B, T, D]` and `next_tokens` (`B * T`), returning
    /// `(h_next [B, T, D], Option<draft_logits [B * T, V]>)`.
    pub fn forward_step(
        &self,
        model: &LlamaModel,
        h_prev: &Array,
        next_tokens: &[u32],
        state: Option<&mut NemoChonkMtpState>,
        compute_logits: bool,
    ) -> Result<(Array, Option<Array>)> {
        let mode = if compute_logits { DraftLogitsMode::Full } else { DraftLogitsMode::Skip };
        self.forward_step_with_head(model, h_prev, next_tokens, state, mode)
    }

    pub(crate) fn forward_step_with_head(
        &self,
        model: &LlamaModel,
        h_prev: &Array,
        next_tokens: &[u32],
        state: Option<&mut NemoChonkMtpState>,
        logits_mode: DraftLogitsMode<'_>,
    ) -> Result<(Array, Option<Array>)> {
        model.check_active_adapter()?;
        if let Some(st) = state.as_deref() {
            check_cache_config(&st.config)?;
        }
        let &[b, t, d] = h_prev.shape() else {
            return Err(Error::InvalidArgument(format!(
                "NemoChonkMtpHead expects h_prev [B, T, D], got {:?}",
                h_prev.shape()
            )));
        };
        if b == 0 || t == 0 || d != model.config.hidden_size {
            return Err(Error::InvalidArgument(format!(
                "NemoChonkMtpHead invalid h_prev shape {:?} (expected [>0, >0, {}])",
                h_prev.shape(),
                model.config.hidden_size
            )));
        }
        if next_tokens.len() != b * t {
            return Err(Error::InvalidArgument(format!(
                "NemoChonkMtpHead: next_tokens len {} != B * T ({})",
                next_tokens.len(),
                b * t
            )));
        }

        let dev = model.device;
        let mm = model.effective_matmul();
        let fast = model.exec_mode == crate::ExecMode::Fast;
        let act_dt = model.activation_dtype();
        let offset = state.as_deref().map_or(0, NemoChonkMtpState::len);

        // 1-3. e = rms_norm(emb, enorm), h = rms_norm(h_in, hnorm), x = eh_proj(concat([e, h], -1)).
        let emb = model.embed.forward(next_tokens, dev)?.try_reshape(&[b, t, d])?;
        let e_norm = self.enorm.forward(&emb)?.try_astype(act_dt)?;
        let h_norm = self.hnorm.forward(h_prev)?.try_astype(act_dt)?;
        let eh = Array::try_concatenate(&[&e_norm, &h_norm], 2)?;
        let x = lin_forward(&self.eh_proj, &eh, mm)?.try_astype(Dtype::F32)?;

        // 4-5. Plain single-stream MQA + FP32 DSA residual (no hc_*).
        let cur = self.attn_norm.forward(&x)?.try_astype(act_dt)?;
        let (prev_kv, prev_idx_k, cache_cfg) = match state.as_deref() {
            Some(st) => (
                st.kv.as_ref().map(|(k, v)| (k, v)),
                st.idx_k.as_ref(),
                Some(&st.config),
            ),
            None => (None, None, None),
        };
        let (mqa_out, next_kv, next_idx_k) =
            self.mqa.forward_with_kv(&cur, prev_kv, prev_idx_k, cache_cfg, offset, mm, fast)?;
        let residual = x.try_binary(&mqa_out.try_astype(Dtype::F32)?, BinaryOp::Add)?;

        // 6-8. Post-attn norm, optional ffn_pre_exp_norm on pre-attn `x` (fallback `ffn_cur`), MoE.
        let ffn_cur = self.ffn_norm.forward(&residual)?.try_astype(act_dt)?;
        let routed = match &self.ffn_pre_exp_norm {
            Some(n) => n.forward(&x)?.try_astype(act_dt)?,
            None => ffn_cur.clone(),
        };
        let rows = b * t;
        let ffn_2d = ffn_cur.try_reshape(&[rows, d])?;
        let routed_2d = routed.try_reshape(&[rows, d])?;
        let moe_out = self.moe.forward(&ffn_2d, &routed_2d, mm)?.try_reshape(&[b, t, d])?;
        let out = residual.try_binary(&moe_out.try_astype(Dtype::F32)?, BinaryOp::Add)?;

        // 9. shared_head_norm (also fed to chained step m + 1).
        let h_next = self.shared_head_norm.forward(&out)?;

        // 10. Draft logits directly via model lm_head (no second output_norm).
        let h_2d = h_next.try_reshape(&[rows, d])?;
        let unemb_f32 = model
            .nemochonk
            .as_ref()
            .is_none_or(|nc| nc.config.unemb_logits_in_fp32);
        let head_in = if unemb_f32 || h_2d.dtype() == act_dt {
            h_2d
        } else {
            h_2d.try_astype(act_dt)?
        };
        let logits = match logits_mode {
            DraftLogitsMode::Skip => None,
            DraftLogitsMode::Full => {
                let raw = model.head_linear().forward_with(&head_in, mm)?;
                Some(model.head_post().apply(&raw)?)
            }
            DraftLogitsMode::Pruned(ph) => {
                let raw = ph.forward_with(&head_in, mm)?;
                let mut post = model.head_post();
                post.vocab_slice = None;
                Some(post.apply(&raw)?)
            }
        };

        // Commit KV + DSA cache only after every check and graph op succeeded.
        if let Some(st) = state {
            st.kv = next_kv;
            st.idx_k = next_idx_k;
            st.meta.lens[0] = offset + t;
        }
        Ok((h_next, logits))
    }

    /// Append verified positions to the 1-layer MTP MQA+DSA cache (no logits).
    pub fn populate_state_only(
        &self,
        model: &LlamaModel,
        h_seq: &Array,
        next_tokens: &[u32],
        state: &mut NemoChonkMtpState,
    ) -> Result<()> {
        if next_tokens.is_empty() {
            return Ok(());
        }
        let mut run = |st: &mut NemoChonkMtpState, _m: usize, h: &Array, toks: &[u32], mode: DraftLogitsMode<'_>| {
            self.forward_step_with_head(model, h, toks, Some(st), mode)
        };
        cascade::populate(&mut run, state, h_seq, next_tokens, DraftLogitsMode::Skip)?;
        Ok(())
    }

    pub fn advance_prefill_chunk(
        &self,
        model: &LlamaModel,
        prev_last_h: Option<&Array>,
        chunk_h: &Array,
        chunk_tokens: &[u32],
        state: &mut NemoChonkMtpState,
    ) -> Result<Array> {
        crate::mtp::advance_prefill_with(prev_last_h, chunk_h, chunk_tokens, |h, toks| {
            self.populate_state_only(model, h, toks, state)
        })
    }

    /// Propose up to `max_draft` tokens chained through the single inline MTP block, rewinding
    /// temporary draft rows before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling(
        &self,
        model: &LlamaModel,
        h_last: &Array,
        verified_tok: u32,
        state: &mut NemoChonkMtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
        p_min: f32,
    ) -> Result<Vec<u32>> {
        self.propose_draft_with_sampling_and_head(
            model, h_last, verified_tok, state, stop_ids, max_draft, grammar, sampling, p_min, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling_and_head(
        &self,
        model: &LlamaModel,
        h_last: &Array,
        verified_tok: u32,
        state: &mut NemoChonkMtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
        p_min: f32,
        pruned_head: Option<&PrunedDraftHead>,
    ) -> Result<Vec<u32>> {
        model.check_active_adapter()?;
        check_cache_config(&state.config)?;
        let mut run = |st: &mut NemoChonkMtpState, _m: usize, h: &Array, toks: &[u32], mode: DraftLogitsMode<'_>| {
            self.forward_step_with_head(model, h, toks, Some(st), mode)
        };
        let args = ProposeArgs {
            vocab_size: model.config.vocab_size,
            h_last,
            verified_tok,
            stop_ids,
            max_draft,
            grammar,
            sampling,
            p_min,
            pruned_head,
        };
        cascade::propose(&mut run, state, args)
    }
}

/// Stateless 1-layer Sparse-MQA + FP32 DSA cache for [`NemoChonkMtpHead`] (zero GDP state;
/// `O(1)` rollback via [`Self::truncate`]).
#[derive(Clone)]
pub struct NemoChonkMtpState {
    pub(super) config: KvCacheConfig,
    pub(super) kv: Option<(Array, Array)>,
    pub(super) idx_k: Option<Array>,
    pub(super) meta: CascadeMeta,
}

impl NemoChonkMtpState {
    pub fn new(config: KvCacheConfig) -> Self {
        Self { config, kv: None, idx_k: None, meta: CascadeMeta::new(1) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.meta.lens[0]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        self.kv = None;
        self.idx_k = None;
        self.meta.clear();
    }

    pub fn truncate(&mut self, keep: usize) {
        if keep == 0 {
            self.clear();
        } else if keep < self.meta.lens[0] {
            self.meta.lens[0] = keep;
        }
    }

    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::with_capacity(3);
        if let Some((k, v)) = &self.kv {
            out.push(k);
            out.push(v);
        }
        if let Some(ik) = &self.idx_k {
            out.push(ik);
        }
        out
    }

    pub(crate) fn write_state<W: std::io::Write>(
        &self,
        w: &mut crate::kvcache::persist::StateWriter<W>,
    ) -> Result<()> {
        w.usize(self.meta.lens[0])?;
        w.array(self.kv.as_ref().map(|(k, _)| k), None)?;
        w.array(self.kv.as_ref().map(|(_, v)| v), None)?;
        w.array(self.idx_k.as_ref(), None)
    }

    pub(crate) fn read_state<R: std::io::Read>(
        config: KvCacheConfig,
        r: &mut crate::kvcache::persist::StateReader<R>,
        device: crate::Device,
    ) -> Result<Self> {
        check_cache_config(&config)?;
        let len = r.usize()?;
        let (k, v) = (r.array(device)?, r.array(device)?);
        let kv = match (k, v) {
            (Some(k), Some(v)) => Some((k, v)),
            (None, None) => None,
            _ => return Err(Error::Format("NemoChonk MTP state: K without V".into())),
        };
        let idx_k = r.array(device)?;
        let mut meta = CascadeMeta::new(1);
        meta.lens[0] = len;
        Ok(Self { config, kv, idx_k, meta })
    }
}

impl CascadeKv for NemoChonkMtpState {
    fn meta(&self) -> &CascadeMeta {
        &self.meta
    }

    fn meta_mut(&mut self) -> &mut CascadeMeta {
        &mut self.meta
    }

    fn rewind_kv(&mut self, lens: &[usize]) {
        if let Some(&target) = lens.first() {
            if target == 0 {
                self.kv = None;
                self.idx_k = None;
                self.meta.lens[0] = 0;
            } else if target < self.meta.lens[0] {
                self.meta.lens[0] = target;
            }
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        NemoChonkMtpState::arrays(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::persist::{StateReader, StateWriter};
    use crate::mtp::MtpState;
    use crate::Device;

    #[test]
    fn nemochonk_mtp_state_persist_roundtrip_and_guards() -> Result<()> {
        let mut st = NemoChonkMtpState::new(KvCacheConfig::default());
        let k = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 1, 2, 2], Device::Cpu)?;
        let v = Array::from_slice(&[5.0f32, 6.0, 7.0, 8.0], &[1, 1, 2, 2], Device::Cpu)?;
        let idx_k = Array::from_slice(&[0.5f32, -0.5, 1.5, -1.5], &[1, 2, 2], Device::Cpu)?;
        st.kv = Some((k.clone(), v.clone()));
        st.idx_k = Some(idx_k.clone());
        st.meta.lens[0] = 2;

        let ms = MtpState::NemoChonk(Box::new(st.clone()));
        assert_eq!(ms.section_name(), "mtp_nemochonk");
        assert_eq!(ms.num_blocks(), 1);
        assert_eq!(ms.block_lens(), vec![2]);
        assert!(!ms.needs_rebuild());

        let mut buf = Vec::new();
        {
            let mut sw = StateWriter::new(&mut buf);
            ms.write_state(&mut sw)?;
        }
        let mut sr = StateReader::new(buf.as_slice());
        let rt = MtpState::read_state("mtp_nemochonk", KvCacheConfig::default(), &mut sr, Device::Cpu)?;
        assert_eq!(rt.len(), 2);
        let MtpState::NemoChonk(rt_st) = rt else {
            return Err(Error::Internal("expected MtpState::NemoChonk".into()));
        };
        assert_eq!(rt_st.kv.as_ref().map(|(x, _)| x.to_bits()).transpose()?, Some(k.to_bits()?));
        assert_eq!(rt_st.kv.as_ref().map(|(_, x)| x.to_bits()).transpose()?, Some(v.to_bits()?));
        assert_eq!(rt_st.idx_k.as_ref().map(Array::to_bits).transpose()?, Some(idx_k.to_bits()?));

        // Window/quant overrides refused on read_state.
        let mut sr2 = StateReader::new(buf.as_slice());
        let bad_cfg = KvCacheConfig { window: Some(8), ..Default::default() };
        assert!(MtpState::read_state("mtp_nemochonk", bad_cfg, &mut sr2, Device::Cpu).is_err());
        Ok(())
    }
}
