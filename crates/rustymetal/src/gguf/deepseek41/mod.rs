//! DeepSeek V4.1 GGUF text decoder loader.

mod config;
mod engram;
mod tensors;

use std::cell::RefCell;
use std::collections::HashSet;

use super::{
    Gguf, Value,
    config::{GgufLoadOptions, ModelConfig, md_err},
    tensor_load::TensorLoader,
};
use crate::deepseek41::{
    DeepSeek41, Layer,
    config::Topology,
    csa2::{Attention, Compressor, Indexer},
    engram::EngramWeights,
    ffn::Ffn,
    hc::Hc,
};
use crate::nn::{LlamaModel};
use crate::offload::{OffloadMode, OffloadOptions};
use crate::{Dtype, Error, Result};

use config::Meta;
use tensors::Tensors;

struct Shapes {
    width: usize,
    heads: usize,
    head_dim: usize,
    q_rank: usize,
    o_rank: usize,
    o_groups: usize,
    shared: usize,
}

impl Shapes {
    fn new(meta: &Meta<'_>, mc: &ModelConfig) -> Result<Self> {
        let c = &mc.config;
        let q_rank = meta.positive("attention.q_lora_rank")?;
        let o_rank = meta.positive("attention.output_lora_rank")?;
        let o_groups = meta.positive("attention.output_group_count")?;
        let shared = meta.positive("expert_shared_count")?;
        if !c.num_heads.is_multiple_of(o_groups)
            || c.num_heads.checked_mul(c.head_dim).is_none()
            || o_rank.checked_mul(o_groups).is_none()
            || c.hidden_size.checked_mul(17).is_none()
        {
            return Err(md_err("deepseek41 invalid attention or hyper-connection geometry"));
        }
        Ok(Self {
            width: c.hidden_size,
            heads: c.num_heads,
            head_dim: c.head_dim,
            q_rank,
            o_rank,
            o_groups,
            shared,
        })
    }

    fn attention(&self, tl: &Tensors<'_>, topo: &Topology, i: usize) -> Result<Attention> {
        let p = |name| format!("blk.{i}.{name}.weight");
        let schedule = topo.layers[i];
        let (d, dh, di) = (self.width, self.head_dim, topo.index_dim);
        let compressor = if schedule.ratio > 0 && schedule.kv == i {
            Some(Compressor {
                value: tl.linear(&p("attn_compressor_kv"), d, dh)?,
                gate: (schedule.ratio > 1)
                    .then(|| tl.linear(&p("attn_compressor_gate"), d, dh))
                    .transpose()?,
                norm: tl.norm(&p("attn_compressor_norm"), dh)?,
                index_k: tl.linear(&p("indexer.attn_k"), dh, di)?,
                index_norm: tl.norm(&p("indexer.k_norm"), di)?,
            })
        } else {
            None
        };
        let indexer = if schedule.ratio > 0 && schedule.index == i {
            Some(Indexer {
                q: tl.linear(&p("indexer.attn_q_b"), self.q_rank, topo.index_heads * di)?,
                projection: tl.linear(&p("indexer.proj"), d, topo.index_heads)?,
            })
        } else {
            None
        };
        Ok(Attention {
            norm: tl.norm(&p("attn_norm"), d)?,
            qa: tl.linear(&p("attn_q_a"), d, self.q_rank)?,
            qa_norm: tl.norm(&p("attn_q_a_norm"), self.q_rank)?,
            qb: tl.linear(&p("attn_q_b"), self.q_rank, self.heads * dh)?,
            kv: tl.linear(&p("attn_kv"), d, dh)?,
            kv_norm: tl.norm(&p("attn_kv_norm"), dh)?,
            sinks: tl.f32(&p("attn_sinks"), &[self.heads])?,
            out_a: tl.groups(
                &p("attn_output_a"),
                self.heads / self.o_groups * dh,
                self.o_rank,
                self.o_groups,
            )?,
            out_b: tl.linear(&p("attn_output_b"), self.o_groups * self.o_rank, d)?,
            compressor,
            indexer,
        })
    }

    fn ffn(&self, tl: &Tensors<'_>, i: usize, moe: &crate::moe::MoeConfig, expert_width: usize) -> Result<Ffn> {
        let p = |name| format!("blk.{i}.{name}.weight");
        let (d, e, m) = (self.width, moe.num_experts, expert_width);
        let s = self
            .shared
            .checked_mul(m)
            .ok_or_else(|| md_err("deepseek41 shared expert size overflow"))?;
        let dormant = format!("blk.{i}.exp_probs_b_vl.bias");
        if tl.loader.gguf.info(&dormant).is_some() {
            let _ = tl.bias(&dormant, i, e)?;
        }
        let router_name = p("ffn_gate_inp");
        let router = if tl.need(&router_name, &[d, e])?.ty == super::GgmlType::F32 {
            crate::nn::Linear::Dense {
                w: tl.loader.f32(&router_name)?,
                bias: None,
            }
        } else {
            tl.linear(&router_name, d, e)?
        };
        Ok(Ffn {
            norm: tl.norm(&p("ffn_norm"), d)?,
            router,
            bias: tl.bias(&format!("blk.{i}.exp_probs_b.bias"), i, e)?,
            gate: tl.experts(&p("ffn_gate_exps"), d, m, e)?,
            up: tl.experts(&p("ffn_up_exps"), d, m, e)?,
            down: tl.experts(&p("ffn_down_exps"), m, d, e)?,
            shared_gate: tl.linear(&p("ffn_gate_shexp"), d, s)?,
            shared_up: tl.linear(&p("ffn_up_shexp"), d, s)?,
            shared_down: tl.linear(&p("ffn_down_shexp"), s, d)?,
        })
    }

    fn hc(&self, tl: &Tensors<'_>, i: usize, tag: &str, hc: usize) -> Result<Hc> {
        let p = |role| format!("blk.{i}.hc_{tag}_{role}.weight");
        let mix = (2 + hc) * hc;
        Ok(Hc {
            projection: crate::nn::Linear::Dense {
                w: tl.f32(&p("fn"), &[hc * self.width, mix])?,
                bias: None,
            },
            base: tl.f32(&p("base"), &[mix])?,
            scale: tl.f32(&p("scale"), &[3])?,
        })
    }
}

fn multimodal(name: &str) -> bool {
    ["v.", "mm.", "vision.", "audio."].iter().any(|p| name.starts_with(p))
        || name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
            .is_some_and(|(_, s)| s.starts_with("vis_"))
}

impl Gguf {
    pub(super) fn load_deepseek41_model(
        &self,
        mc: &ModelConfig,
        opts: GgufLoadOptions,
        offload: &OffloadOptions,
        host_embed: Option<crate::gguf::HostEmbedTable>,
    ) -> Result<LlamaModel> {
        if !matches!(offload.mode, OffloadMode::None | OffloadMode::Auto)
            || offload.moe_cache_mib > 0
            || !offload.pin_moe_layers.is_empty()
            || offload.mem_budget_mib.is_some()
            || !offload.engram_shards().is_empty()
            || !crate::ple_store::resolve_external_overrides(offload, Some(self))?.is_empty()
        {
            return Err(Error::Unsupported(
                "deepseek41: SSD weight offload unsupported (Slice 1)".into(),
            ));
        }
        if self.get("clip.has_vision_encoder").and_then(Value::as_bool) == Some(true) {
            return Err(Error::Unsupported(
                "deepseek41: multimodal input unsupported (Slice 1 is text-only)".into(),
            ));
        }
        if let Some(t) = self.tensors().iter().find(|t| multimodal(&t.name)) {
            return Err(Error::Unsupported(format!(
                "deepseek41: multimodal tensor {:?} unsupported (Slice 1 is text-only)",
                t.name
            )));
        }
        let c = &mc.config;
        let metadata = Meta(self);
        let shapes = Shapes::new(&metadata, mc)?;
        let topology = metadata.topology(mc)?;
        let moe = c
            .moe
            .as_ref()
            .ok_or_else(|| md_err("missing deepseek41 MoE configuration"))?;
        let table = engram::load(self, c.vocab_size, c.num_layers)?;
        let act = if opts.f32_residual {
            Dtype::F32
        } else {
            self.need("token_embd.weight")?.ty.dtype().unwrap_or(Dtype::F32)
        };
        let tl = Tensors {
            loader: TensorLoader {
                gguf: self,
                act,
                eps: c.rms_norm_eps,
                moe_store: None,
            },
            used: RefCell::new(HashSet::new()),
        };
        if host_embed.is_some() { tl.used.borrow_mut().insert("token_embd.weight".into()); }
        let embed = super::embedding::load_embedding(host_embed, opts.f32_residual, || {
            tl.linear("token_embd.weight", c.hidden_size, c.vocab_size)
        })?;
        let head = tl.linear("output.weight", c.hidden_size, c.vocab_size)?;
        let norm = tl.norm("output_norm.weight", c.hidden_size)?;
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let engram = if let Some(table) = &table
                && let Ok(module) = table.layers.binary_search(&i)
            {
                let p = |k| format!("blk.{i}.engram_{k}.weight");
                Some((
                    module,
                    EngramWeights {
                        kv: tl.linear(&p("kv"), table.width, c.hidden_size * (topology.hc + 1))?,
                        gate: tl.f32(&p("gate"), &[c.hidden_size, topology.hc])?,
                    },
                ))
            } else {
                None
            };
            let exp = self
                .uniform_usize_key("deepseek41.expert_feed_forward_length", Some(c.num_layers))?
                .unwrap_or(moe.moe_intermediate_size);
            layers.push(Layer {
                attn: shapes.attention(&tl, &topology, i)?,
                attn_hc: shapes.hc(&tl, i, "attn", topology.hc)?,
                ffn: shapes.ffn(&tl, i, moe, exp)?,
                ffn_hc: shapes.hc(&tl, i, "ffn", topology.hc)?,
                engram,
            });
        }
        let mut used = tl.used.into_inner();
        if table.is_some() {
            used.extend([
                "per_layer_token_embd.weight".into(),
                "per_layer_token_embd.scale".into(),
            ]);
        }
        if let Some(tensor) = self
            .tensors()
            .iter()
            .find(|t| t.name.ends_with(".exp_probs_b_vl.bias") && used.contains(&t.name))
        {
            eprintln!(
                "warning: deepseek41: ignoring dormant image-span bias {:?} (text-only)",
                tensor.name
            );
        }
        for tensor in self.tensors() {
            let name = &tensor.name;
            if used.contains(name)
                || (self.is_nvfp4_scale_of(name)
                    && name
                        .strip_suffix(".input_scale")
                        .or_else(|| name.strip_suffix(".scale"))
                        .is_some_and(|stem| used.contains(&format!("{stem}.weight"))))
            {
                continue;
            }
            let (layer, part) = super::names::layer_part(name);
            if let Some(i) = layer
                && part.starts_with("engram_")
                && table
                    .as_ref()
                    .is_none_or(|table| table.layers.binary_search(&i).is_err())
            {
                return Err(Error::Format(format!(
                    "unexpected engram tensor {name:?} on non-engram layer {i}"
                )));
            }
            return Err(Error::Unsupported(format!("deepseek41: unknown GGUF tensor {name:?}")));
        }
        let extra = DeepSeek41 {
            topology,
            layers,
            engram: table.map(|t| t.engram),
        };
        Ok(LlamaModel {
            config: c.clone(),
            embed,
            layers: Vec::new(),
            norm,
            lm_head: Some(head),
            device: self.device(),
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            install_in_progress: false,
            steer: None,
            decoder_prefix: "model.".into(),
            lm_head_prefix: "lm_head".into(),
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            deepseek41: Some(Box::new(extra)),
            glm5: None,
            gpt_oss: None,
            nanbeige: None,
            nemotron_h: None,
            nemochonk: None,
            media: None,
            sampling_arch: None,
            source_dir: None,
            max_position_embeddings: mc.context_length.map(|v| v as usize),
            pooling_type: mc.pooling_type,
            w0_identity: None,
            wsp_mutated: false,
            wsp_patch_digest: None,
            wsp_edit_epoch: 0,
            f32_residual: opts.f32_residual,
            checkpoint_every: 0,
            checkpoint_mask: None,
            sac_enabled: false,
            sac_family: None,
        })
    }
}

#[cfg(test)]
pub(crate) fn load_engram_for_test(
    gguf: &Gguf,
    vocab: usize,
    blocks: usize,
) -> Result<Option<crate::deepseek41::engram::Engram>> {
    Ok(engram::load(gguf, vocab, blocks)?.map(|loaded| loaded.engram))
}

#[cfg(test)]
mod tests;
