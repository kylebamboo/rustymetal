//! DeepSeek V4.1 text-only decoder.
#![forbid(unsafe_code)]

pub(crate) mod config;
pub(crate) mod csa2;
pub(crate) mod csa2_t1;
pub(crate) mod engram;
pub(crate) mod ffn;
pub(crate) mod hc;
mod memory;

use crate::kvcache::deepseek41::DeepSeek41KvState;
use crate::nn::{KvCache, LlamaModel};
use crate::{Array, Error, Result};

use config::Topology;
use csa2::{Attention, AttentionRun, Span};
use engram::{Engram, EngramWeights};
use ffn::Ffn;
use hc::Hc;

pub(crate) struct DeepSeek41 {
    pub topology: Topology,
    pub layers: Vec<Layer>,
    pub engram: Option<Engram>,
}

pub(crate) struct Layer {
    pub attn: Attention,
    pub attn_hc: Hc,
    pub ffn: Ffn,
    pub ffn_hc: Hc,
    pub engram: Option<(usize, EngramWeights)>,
}

impl DeepSeek41 {
    pub(crate) fn forward_hidden(
        &self,
        model: &LlamaModel,
        tokens: &[u32],
        batch: usize,
        cache: Option<&mut KvCache>,
        pad_mask: Option<&Array>,
    ) -> Result<Array> {
        if model.steer.is_some() {
            return Err(Error::Unsupported(
                "residual-stream tapping and steering are not supported on DeepSeek-V4.1 multi-stream hyper-connection models".into(),
            ));
        }
        if cache.as_ref().is_some_and(|c| c.poisoned) {
            return Err(Error::Unsupported(
                "this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into(),
            ));
        }
        if model.media.is_some()
            || cache.as_ref().is_some_and(|c| !c.mm_pos.is_empty())
            || tokens.iter().copied().any(crate::vision::media::is_media)
        {
            return Err(Error::Unsupported(
                "deepseek41: multimodal input unsupported (Slice 1 is text-only)".into(),
            ));
        }
        if let Some(id) = self.topology.image_id.filter(|id| tokens.contains(id)) {
            return Err(Error::Unsupported(format!(
                "deepseek41: image_token_id {id} encountered in text-only mode (multimodal input is not supported)"
            )));
        }
        if pad_mask.is_some() {
            return Err(Error::Unsupported(
                "deepseek41: padded hidden batches are unsupported".into(),
            ));
        }
        if batch > 1 {
            let outputs = tokens
                .chunks_exact(tokens.len() / batch)
                .map(|slot| self.forward_hidden(model, slot, 1, None, None))
                .collect::<Result<Vec<_>>>()?;
            return Array::try_concatenate(&outputs.iter().collect::<Vec<_>>(), 0);
        }
        let offset = cache.as_ref().map_or(0, |c| c.len());
        let end = csa2::checked_end(offset, tokens.len())?;
        let mut state = cache
            .as_ref()
            .and_then(|c| c.deepseek41.clone())
            .unwrap_or_else(|| DeepSeek41KvState::new(self.layers.len()));
        let out = self.run(model, tokens, offset, &mut state)?;
        if let Some(cache) = cache {
            cache.deepseek41 = Some(state);
            cache.len = end;
        }
        Ok(out)
    }

    fn run(&self, model: &LlamaModel, tokens: &[u32], offset: usize, state: &mut DeepSeek41KvState) -> Result<Array> {
        let topo = &self.topology;
        let c = &model.config;
        let t = tokens.len();
        let dev = model.device;
        let moe = c
            .moe
            .as_ref()
            .ok_or_else(|| Error::Internal("deepseek41: missing MoE config".into()))?;
        let mm = model.effective_matmul();
        let span = Span {
            offset,
            tokens: t,
            config: c,
            topology: topo,
            device: dev,
            mm,
        };
        let embed = model.embed.forward(tokens, dev)?;
        let mut streams =
            embed
                .try_reshape(&[1, t, 1, c.hidden_size])?
                .try_broadcast_to(&[1, t, topo.hc, c.hidden_size])?;
        let engram_staged = match &self.engram {
            Some(engram) => Some(engram.plan_all_layers(&state.prev, tokens)?),
            None => None,
        };
        let mut prior = None;
        let mut selected = vec![None; self.layers.len()];
        let mut candidates = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let (Some(engram), Some(staged), Some((module, weights))) =
                (&self.engram, &engram_staged, &layer.engram)
            {
                streams = weights.apply(
                    &streams,
                    &engram.gather_planned(*module, staged, t, &streams)?,
                    c.rms_norm_eps,
                    mm,
                )?;
            }
            let attn_mix = layer.attn_hc.mixes(&streams, topo, c.rms_norm_eps, mm)?;
            let attn_in = match &prior {
                Some(pre) => hc::collapse(&streams, pre, mm)?,
                None => streams.try_slice(2, 0, 1)?.try_reshape(&[1, t, c.hidden_size])?,
            };
            let plan = topo.layers[i];
            let run = AttentionRun {
                span: &span,
                layer: i,
                plan,
            };
            let out = layer
                .attn
                .forward(&attn_in, &run, &mut state.layers, &mut selected, &mut candidates)?;
            streams = attn_mix.apply(&streams, &out, topo, mm)?;
            let ffn_mix = layer.ffn_hc.mixes(&streams, topo, c.rms_norm_eps, mm)?;
            let ffn_in = hc::collapse(&streams, &attn_mix.pre, mm)?;
            streams = ffn_mix.apply(&streams, &layer.ffn.forward(&ffn_in, moe, plan, mm)?, topo, mm)?;
            // Bound the graph and finish all cache arrays before they can be committed.
            let mut roots: Vec<&Array> = state.arrays().collect();
            roots.extend([&streams, &ffn_mix.pre]);
            crate::eval(&roots)?;
            prior = Some(ffn_mix.pre);
        }
        if let (Some(engram), Some(staged)) = (&self.engram, &engram_staged) {
            engram.commit_planned(&mut state.prev, staged)?;
        }
        let pre = prior.ok_or_else(|| Error::Internal("deepseek41: empty decoder".into()))?;
        let result = hc::collapse(&streams, &pre, mm)?.try_reshape(&[t, c.hidden_size])?;
        result.eval()?;
        Ok(result)
    }
}
