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
    /// True when attached from an explicit external `--mtp-model` / `"mtp_model"` sidecar
    /// (prevents `--offload moe` from defaulting `effective_mtp_draft_k(None)` to `0`).
    pub from_sidecar: bool,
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
        let emb = model
            .embed
            .forward(&crate::vision::mm_splice::model_tokens(model, next_tokens)?, dev)?
            .try_reshape(&[b, t, d])?;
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

        // 10. Project only the draft readout, leaving the carried h_next unchanged.
        let readout = || {
            let raw = out.try_reshape(&[rows, d])?;
            let normed = h_next.try_reshape(&[rows, d])?;
            let head_in = LlamaModel::draft_readout_input(&raw, &normed, |x| self.shared_head_norm.forward(x))?;
            if model.nemochonk.as_ref().is_none_or(|nc| nc.config.unemb_logits_in_fp32) {
                Ok(head_in)
            } else {
                head_in.try_astype(act_dt)
            }
        };
        let logits = match logits_mode {
            DraftLogitsMode::Skip => None,
            DraftLogitsMode::Full => {
                let raw = model.try_head_linear()?.forward_with(&readout()?, mm)?;
                Some(model.head_post().apply(&raw)?)
            }
            DraftLogitsMode::Pruned(ph) => {
                let raw = ph.forward_with(&readout()?, mm)?;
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
        if len == 0 {
            if kv.is_some() || idx_k.is_some() {
                return Err(Error::Format(
                    "NemoChonk MTP state: len 0 must not carry KV or indexer arrays".into(),
                ));
            }
        } else {
            let Some((k, v)) = kv.as_ref() else {
                return Err(Error::Format(format!(
                    "NemoChonk MTP state: len {len} missing KV arrays"
                )));
            };
            let ks = k.shape();
            if ks.len() != 4 || ks != v.shape() || ks[0] == 0 || ks[1] != 1 || ks[2] < len || ks[3] == 0 {
                return Err(Error::Format(format!(
                    "NemoChonk MTP state: invalid KV shapes {:?} / {:?} for len {len}",
                    ks,
                    v.shape()
                )));
            }
            if k.dtype() != v.dtype() {
                return Err(Error::Format(format!(
                    "NemoChonk MTP state: KV dtype mismatch ({:?} vs {:?})",
                    k.dtype(),
                    v.dtype()
                )));
            }
            let Some(ik) = idx_k.as_ref() else {
                return Err(Error::Format(format!(
                    "NemoChonk MTP state: len {len} missing indexer idx_k array"
                )));
            };
            let is = ik.shape();
            if is.len() != 3 || ik.dtype() != Dtype::F32 || is[0] != ks[0] || is[1] < len || is[2] == 0 {
                return Err(Error::Format(format!(
                    "NemoChonk MTP state: invalid indexer idx_k {:?} ({:?}) for batch {} len {len}",
                    is,
                    ik.dtype(),
                    ks[0]
                )));
            }
        }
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
mod subspace_tests;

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

    #[test]
    fn nemochonk_mtp_state_read_state_invariants() -> Result<()> {
        let decode = |len: usize, kv: Option<(Array, Array)>, idx_k: Option<Array>| -> Result<NemoChonkMtpState> {
            let mut st = NemoChonkMtpState::new(KvCacheConfig::default());
            st.meta.lens[0] = len;
            st.kv = kv;
            st.idx_k = idx_k;
            let mut buf = Vec::new();
            {
                let mut sw = StateWriter::new(&mut buf);
                st.write_state(&mut sw)?;
            }
            let mut sr = StateReader::new(buf.as_slice());
            NemoChonkMtpState::read_state(KvCacheConfig::default(), &mut sr, Device::Cpu)
        };

        let k_ok = Array::from_slice(&[1.0f32; 4], &[1, 1, 2, 2], Device::Cpu)?;
        let v_ok = Array::from_slice(&[2.0f32; 4], &[1, 1, 2, 2], Device::Cpu)?;
        let ik_ok = Array::from_slice(&[0.5f32; 4], &[1, 2, 2], Device::Cpu)?;

        // len == 0 valid empty state; non-empty arrays at len == 0 refused.
        let empty = decode(0, None, None)?;
        assert!(empty.is_empty() && empty.kv.is_none() && empty.idx_k.is_none());
        assert!(matches!(decode(0, Some((k_ok.clone(), v_ok.clone())), None), Err(Error::Format(_))));
        assert!(matches!(decode(0, None, Some(ik_ok.clone())), Err(Error::Format(_))));

        // len > 0 missing kv or idx_k refused.
        assert!(matches!(decode(2, None, Some(ik_ok.clone())), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_ok.clone(), v_ok.clone())), None), Err(Error::Format(_))));

        // Bad KV rank, shape mismatch, dtype mismatch, h_kv != 1, cap < len refused.
        let k_3d = Array::from_slice(&[1.0f32; 4], &[1, 2, 2], Device::Cpu)?;
        let v_diff = Array::from_slice(&[2.0f32; 6], &[1, 1, 3, 2], Device::Cpu)?;
        let v_f16 = v_ok.try_astype(Dtype::F16)?;
        let k_h2 = Array::from_slice(&[1.0f32; 8], &[1, 2, 2, 2], Device::Cpu)?;
        assert!(matches!(decode(2, Some((k_3d.clone(), k_3d)), Some(ik_ok.clone())), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_ok.clone(), v_diff)), Some(ik_ok.clone())), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_ok.clone(), v_f16)), Some(ik_ok.clone())), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_h2.clone(), k_h2)), Some(ik_ok.clone())), Err(Error::Format(_))));
        assert!(matches!(decode(3, Some((k_ok.clone(), v_ok.clone())), Some(ik_ok.clone())), Err(Error::Format(_))));

        // Bad idx_k rank, dtype != F32, batch mismatch, cap < len refused.
        let ik_2d = Array::from_slice(&[0.5f32; 4], &[2, 2], Device::Cpu)?;
        let ik_f16 = ik_ok.try_astype(Dtype::F16)?;
        let ik_b2 = Array::from_slice(&[0.5f32; 8], &[2, 2, 2], Device::Cpu)?;
        let ik_short = Array::from_slice(&[0.5f32; 2], &[1, 1, 2], Device::Cpu)?;
        assert!(matches!(decode(2, Some((k_ok.clone(), v_ok.clone())), Some(ik_2d)), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_ok.clone(), v_ok.clone())), Some(ik_f16)), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_ok.clone(), v_ok.clone())), Some(ik_b2)), Err(Error::Format(_))));
        assert!(matches!(decode(2, Some((k_ok, v_ok)), Some(ik_short)), Err(Error::Format(_))));
        Ok(())
    }

    pub(super) fn tiny_nemochonk_model() -> Result<LlamaModel> {
        use crate::nemochonk::{
            DEFAULT_RELU_CLAMP, NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaConfig,
            NemoChonkExtra, NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkMoeConfig,
        };
        use crate::nn::{Config, Embedding};
        use crate::{AttnImpl, ExecMode, MatmulImpl};

        let nc = NemoChonkConfig {
            num_streams: 3,
            blocks: vec![
                NemoChonkBlockSpec { is_gdp: true, ffn: Some(NemoChonkFfnKind::Dense(16)) },
                NemoChonkBlockSpec { is_gdp: false, ffn: Some(NemoChonkFfnKind::Moe(16)) },
            ],
            gdp: NemoChonkGdpConfig {
                num_groups: 2, num_heads: 2, k_head_dim: 4, v_head_dim: 4,
                conv_kernel: 4, num_householder: 3, decay_min: None,
            },
            dsa: NemoChonkDsaConfig { num_heads: 2, head_dim: 4, top_k: 4, norm_eps: 1e-6 },
            moe: NemoChonkMoeConfig {
                num_experts: 4, num_experts_per_tok: 2, latent_size: 4, shared_experts: 1,
                norm_topk_prob: true, routed_scale: 3.16, router_bias_space: "score".into(),
                relu_clamp: DEFAULT_RELU_CLAMP,
            },
            unemb_logits_in_fp32: true,
        };
        let emb_w = Array::from_slice(&[0.0f32; 16], &[2, 8], Device::Cpu)?;
        let nw = Array::from_slice(&[1.0f32; 8], &[8], Device::Cpu)?;
        Ok(LlamaModel {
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
            nemochonk: Some(Box::new(NemoChonkExtra {
                config: nc, head_read: [0.33; 3], layers: Vec::new(), mtp: None,
            })),
            deepseek41: None,
            nanbeige: None, f32_residual: false, media: None, sampling_arch: None,
            source_dir: None, max_position_embeddings: None, pooling_type: None,
            w0_identity: None, wsp_mutated: false, wsp_patch_digest: None, wsp_edit_epoch: 0,
            checkpoint_every: 0,
            checkpoint_mask: None,
            sac_enabled: false,
            sac_family: None,
        })
    }

    #[test]
    fn nemochonk_mtp_slot_store_encode_decode_roundtrip() -> Result<()> {
        use crate::serve::slot_store::{decode_state, encode_state, model_fingerprint};

        let model = tiny_nemochonk_model()?;
        let kv_cfg = KvCacheConfig::default();
        let fp = model_fingerprint(&model, &kv_cfg, "test-nemochonk-mtp")?;
        let mut cache = model.new_cache_with(kv_cfg)?;
        cache.len = 2;

        let mut st = NemoChonkMtpState::new(kv_cfg);
        let k = Array::from_slice(&[1.0f32; 8], &[1, 1, 2, 4], Device::Cpu)?;
        let v = Array::from_slice(&[2.0f32; 8], &[1, 1, 2, 4], Device::Cpu)?;
        let idx_k = Array::from_slice(&[0.25f32; 8], &[1, 2, 4], Device::Cpu)?;
        let h_last = Array::from_slice(&[0.5f32; 8], &[1, 1, 8], Device::Cpu)?;
        st.kv = Some((k.clone(), v.clone()));
        st.idx_k = Some(idx_k.clone());
        st.meta.lens[0] = 2;
        let ms = MtpState::NemoChonk(Box::new(st));

        // Encode and decode with MTP enabled -> roundtrips section "mtp_nemochonk" bit-exact.
        let (buf, _) = encode_state(Vec::new(), "slot", &fp, &[0, 1], &cache, Some((&ms, Some(&h_last))))?;
        let (saved, _) = decode_state(buf.as_slice(), &fp, &model, kv_cfg, Some(kv_cfg))?;
        assert_eq!(saved.tokens, vec![0, 1]);
        let Some((MtpState::NemoChonk(rt_st), Some(rt_h))) = saved.mtp else {
            return Err(Error::Internal("expected decoded MtpState::NemoChonk with h_last".into()));
        };
        assert_eq!(rt_st.len(), 2);
        assert_eq!(rt_st.kv.as_ref().map(|(x, _)| x.to_bits()).transpose()?, Some(k.to_bits()?));
        assert_eq!(rt_st.kv.as_ref().map(|(_, x)| x.to_bits()).transpose()?, Some(v.to_bits()?));
        assert_eq!(rt_st.idx_k.as_ref().map(Array::to_bits).transpose()?, Some(idx_k.to_bits()?));
        assert_eq!(rt_h.to_bits()?, h_last.to_bits()?);

        // Decode with mtp_cfg = None reads and drops "mtp_nemochonk" cleanly.
        let (dropped, _) = decode_state(buf.as_slice(), &fp, &model, kv_cfg, None)?;
        assert!(dropped.mtp.is_none());

        // Empty NemoChonkMtpState (len == 0) roundtrips cleanly through slot_store.
        let empty_ms = MtpState::NemoChonk(Box::new(NemoChonkMtpState::new(kv_cfg)));
        let (buf_e, _) = encode_state(Vec::new(), "slot", &fp, &[0, 1], &cache, Some((&empty_ms, None)))?;
        let (saved_e, _) = decode_state(buf_e.as_slice(), &fp, &model, kv_cfg, Some(kv_cfg))?;
        let Some((MtpState::NemoChonk(rt_empty), None)) = saved_e.mtp else {
            return Err(Error::Internal("expected empty MtpState::NemoChonk".into()));
        };
        assert!(rt_empty.is_empty());
        Ok(())
    }
}
