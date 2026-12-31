//! GLM-5.3 / GLM-5.4 (`Glm5Next`, `glm5next`, `glm5-next`, `glm_moe_dsa`, `glm_loop`) GGUF
//! metadata parser and hybrid/looped decoder loader.

mod blocks;
mod config;

use super::Gguf;
use super::config::{GgufLoadOptions, ModelConfig};
use super::tensor_load::TensorLoader;
use crate::glm5::model::{Glm5Extra, Glm5Layer, Glm5LayerKind, Glm5Mixer};
use crate::nn::{LlamaModel};
use crate::{Dtype, Error, Result};

impl Gguf {
    pub(super) fn load_glm5_model(
        &self,
        mc: &ModelConfig,
        opts: GgufLoadOptions,
        moe_store: Option<&std::sync::Arc<crate::moe_store::MoeOffloadStore>>,
        host_embed: Option<crate::gguf::HostEmbedTable>,
    ) -> Result<LlamaModel> {
        let Some(g5_cfg) = mc.glm5.clone() else {
            return Err(Error::Internal("load_glm5_model without Glm5Config".into()));
        };
        let c = &mc.config;
        let allow_loop_gates = g5_cfg.loop_cfg.is_some();
        for t in self.tensors() {
            if !blocks::is_known_glm5_tensor(&t.name, c.num_layers, mc.mtp_layers, allow_loop_gates) {
                return Err(Error::Unsupported(format!("unknown glm5next GGUF tensor {:?}", t.name)));
            }
        }
        let embd_info = self.need("token_embd.weight")?;
        let act = if opts.f32_residual {
            Dtype::F32
        } else {
            embd_info.ty.dtype().unwrap_or(Dtype::F32)
        };
        let dev = self.device();
        let tl = TensorLoader { gguf: self, act, eps: c.rms_norm_eps, moe_store };

        let loop_gates = match &g5_cfg.loop_cfg {
            Some(lc) => self.load_glm5_loop_gates(c.hidden_size, c.num_layers, g5_cfg.hc_mult, lc)?,
            None => Vec::new(),
        };

        let embed = super::embedding::load_embedding(host_embed, opts.f32_residual, || tl.linear("token_embd.weight"))?;
        let norm = tl.norm("output_norm.weight")?;
        let head = if self.info("output.weight").is_some() { Some(tl.linear("output.weight")?) } else { None };

        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = format!("blk.{i}");
            let input_norm = tl.norm(&format!("{p}.attn_norm.weight"))?;
            let post_attn_norm = tl.norm(&format!("{p}.ffn_norm.weight"))?;
            let attn_mhc = self.load_glm5_mhc(&tl, &format!("{p}.attn_mhc"), g5_cfg.hc_mult)?;
            let ffn_mhc = self.load_glm5_mhc(&tl, &format!("{p}.ffn_mhc"), g5_cfg.hc_mult)?;

            let mixer = match g5_cfg.layer_types[i] {
                Glm5LayerKind::Kda => Glm5Mixer::Kda(Box::new(self.load_glm5_kda_block(&tl, &p, &g5_cfg)?)),
                Glm5LayerKind::Dsa => Glm5Mixer::Dsa(Box::new(self.load_glm5_dsa_block(
                    &tl,
                    &p,
                    c.hidden_size,
                    &g5_cfg,
                    g5_cfg.index_share_groups[i],
                )?)),
            };

            let mlp = self.load_glm5_ffn(&tl, &p, c.moe.as_ref().filter(|m| m.is_sparse(i)))?;
            layers.push(Glm5Layer { input_norm, mixer, attn_mhc, post_attn_norm, mlp, ffn_mhc });
        }

        if self.get("general.architecture").and_then(super::Value::as_str) == Some("deepseek2") {
            let explicit_dense = self.explicit_dense_indexer_blocks("deepseek2", c.num_layers)?;
            let mut saw_group_producer = std::collections::HashSet::new();
            let mut active_indexers = 0usize;
            for (i, l) in layers.iter().enumerate() {
                if let Glm5Mixer::Dsa(d) = &l.mixer {
                    match (d.share_group, d.indexer.is_some()) {
                        (Some(gid), true) => {
                            saw_group_producer.insert(gid);
                            active_indexers += 1;
                        }
                        (Some(gid), false) => {
                            if !saw_group_producer.contains(&gid) {
                                return Err(Error::Format(format!(
                                    "promoted deepseek2 DSA blk.{i} (share_group {gid}) is missing producer indexer tensors"
                                )));
                            }
                        }
                        (None, true) => active_indexers += 1,
                        (None, false) if explicit_dense[i] => {}
                        (None, false) => {
                            return Err(Error::Format(format!(
                                "promoted deepseek2 DSA blk.{i} is missing indexer tensors (refusing silent dense MLA fallback)"
                            )));
                        }
                    }
                }
            }
            if active_indexers == 0 {
                return Err(Error::Format(
                    "promoted deepseek2 DSA model has no active indexer blocks (refusing silent dense MLA fallback)".into(),
                ));
            }
        }

        let mtp_layers = if opts.skip_mtp { 0 } else { mc.mtp_layers };
        let mtp = self.load_glm5_mtp(&tl, c, &g5_cfg, act, mtp_layers)?;

        Ok(LlamaModel {
            config: c.clone(),
            embed,
            layers: Vec::new(),
            norm,
            lm_head: head,
            device: dev,
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            install_in_progress: false,
            steer: None,
            decoder_prefix: String::from("model."),
            lm_head_prefix: String::from("lm_head"),
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: Some(Box::new(Glm5Extra { config: g5_cfg, layers, loop_gates, mtp })),
            gpt_oss: None,
            nanbeige: None,
            nemotron_h: None,
            nemochonk: None,
            deepseek41: None,
            media: None,
            sampling_arch: None,
            source_dir: None,
            max_position_embeddings: None,
            pooling_type: None,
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
