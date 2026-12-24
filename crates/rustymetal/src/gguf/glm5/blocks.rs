//! Per-block GGUF tensor loaders for `Glm5Next` / `GlmMoeDsa` / `GlmLoop` (DSA, KDA, mHC, FFN,
//! 6-alias loop region gates, and NextN MTP blocks).

use super::super::Gguf;
use super::super::tensor_load::TensorLoader;
use crate::deepseek2::MlaQueryProj;
use crate::glm5::loop_core::{Glm5LoopConfig, Glm5LoopGate, parse_loop_gate_alias};
use crate::glm5::model::{
    Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5IdxNorm, Glm5KdaBlock, Glm5MhcWeights, KdaQkv,
};
use crate::glm5::{Glm5MtpBlock, Glm5MtpHead, Glm5MtpHnorm};
use crate::moe::{SharedExpert, SparseMoe};
use crate::nn::{Config, FeedForward, Linear, Mlp, Projections, RmsNorm};
use crate::{Dtype, Error, Result};
use std::collections::BTreeMap;

pub(super) fn is_known_glm5_tensor(
    gguf: &str,
    layers: usize,
    mtp_layers: usize,
    allow_loop_gates: bool,
) -> bool {
    if matches!(gguf, "token_embd.weight" | "output_norm.weight" | "output.weight") {
        return true;
    }
    if allow_loop_gates && parse_loop_gate_alias(gguf).is_some() {
        return true;
    }
    let Some((l, rest)) = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    let Ok(i) = l.parse::<usize>() else { return false };
    if l != i.to_string() {
        return false;
    }
    if i >= layers {
        return mtp_layers > 0 && i < layers + mtp_layers;
    }
    matches!(
        rest,
        "attn_norm.weight"
            | "ffn_norm.weight"
            | "attn_mhc_proj.weight"
            | "attn_mhc_pre.bias"
            | "attn_mhc_post.bias"
            | "attn_mhc_res.bias"
            | "ffn_mhc_proj.weight"
            | "ffn_mhc_pre.bias"
            | "ffn_mhc_post.bias"
            | "ffn_mhc_res.bias"
            | "attn_q.weight"
            | "attn_q_a.weight"
            | "attn_q_a_norm.weight"
            | "attn_q_b.weight"
            | "attn_kv_a_mqa.weight"
            | "attn_kv_a_norm.weight"
            | "attn_k_b.weight"
            | "attn_v_b.weight"
            | "attn_kv_b.weight"
            | "attn_output.weight"
            | "indexer_q.weight"
            | "indexer_k.weight"
            | "indexer_k_norm.weight"
            | "indexer_k_norm.bias"
            | "indexer_weights.weight"
            | "kda_qkv.weight"
            | "ssm_in.weight"
            | "kda_conv1d.weight"
            | "ssm_conv1d.weight"
            | "kda_f_a.weight"
            | "kda_f_b.weight"
            | "kda_a_log"
            | "ssm_a"
            | "kda_dt_bias"
            | "ssm_dt.bias"
            | "kda_beta.weight"
            | "ssm_beta.weight"
            | "kda_g_a.weight"
            | "kda_g_b.weight"
            | "kda_norm.weight"
            | "ssm_norm.weight"
            | "kda_out.weight"
            | "ssm_out.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "ffn_gate_inp.weight"
            | "exp_probs_b.bias"
            | "ffn_gate_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
            | "ffn_gate_shexp.weight"
            | "ffn_up_shexp.weight"
            | "ffn_down_shexp.weight"
    )
}

impl Gguf {
    pub(super) fn load_glm5_loop_gates(
        &self,
        hidden_size: usize,
        num_layers: usize,
        hc_mult: usize,
        lc: &Glm5LoopConfig,
    ) -> Result<Vec<Glm5LoopGate>> {
        let mut by_cycle: BTreeMap<usize, (Option<String>, Option<String>)> = BTreeMap::new();
        for t in self.tensors() {
            let Some((c, is_weight)) = parse_loop_gate_alias(&t.name) else {
                continue;
            };
            let entry = by_cycle.entry(c).or_insert((None, None));
            let slot = if is_weight { &mut entry.0 } else { &mut entry.1 };
            if let Some(prev) = slot {
                return Err(Error::Format(format!(
                    "GlmLoop: duplicate gate tensor for cycle {c}: {:?} and {:?}",
                    prev, t.name
                )));
            }
            *slot = Some(t.name.clone());
        }
        // Fail closed on half-present pairs (weight without bias or bias without weight) first.
        for (&c, (w_opt, b_opt)) in &by_cycle {
            if w_opt.is_none() || b_opt.is_none() {
                return Err(Error::Format(format!(
                    "GlmLoop: missing gate weight or bias for cycle {c}"
                )));
            }
        }
        lc.validate(num_layers, hc_mult, Some(by_cycle.len()))?;

        let mut gates = Vec::with_capacity(lc.loop_cycles);
        for c in 0..lc.loop_cycles {
            let Some((Some(wn), Some(bn))) = by_cycle.get(&c) else {
                return Err(Error::Format(format!(
                    "GlmLoop: missing gate weight or bias for cycle {c}"
                )));
            };
            let w_info = self.need(wn)?;
            if w_info.ty.dtype().is_none() {
                return Err(Error::Unsupported(format!(
                    "GlmLoop: gate {wn} must be unquantized float, got {}",
                    w_info.ty.name()
                )));
            }
            let b_info = self.need(bn)?;
            if b_info.ty.dtype().is_none() {
                return Err(Error::Unsupported(format!(
                    "GlmLoop: gate {bn} must be unquantized float, got {}",
                    b_info.ty.name()
                )));
            }
            let weight = TensorLoader::detach(self.array(wn)?)?;
            if weight.shape() != [1, hidden_size] {
                return Err(Error::InvalidArgument(format!(
                    "GlmLoop: gate {wn} shape {:?}, expected [1, {hidden_size}]",
                    weight.shape()
                )));
            }
            let bias = TensorLoader::detach(self.array(bn)?)?;
            if bias.shape() != [1] {
                return Err(Error::InvalidArgument(format!(
                    "GlmLoop: gate {bn} shape {:?}, expected [1]",
                    bias.shape()
                )));
            }
            gates.push(Glm5LoopGate { weight, bias });
        }
        Ok(gates)
    }

    pub(super) fn load_glm5_mhc(
        &self,
        tl: &TensorLoader<'_>,
        prefix: &str,
        hc_mult: usize,
    ) -> Result<Option<Glm5MhcWeights>> {
        if hc_mult <= 1 {
            return Ok(None);
        }
        let pre_n = format!("{prefix}_pre.bias");
        if self.info(&pre_n).is_none() {
            return Ok(None);
        }
        let proj_n = format!("{prefix}_proj.weight");
        let proj = if self.info(&proj_n).is_some() { Some(tl.linear(&proj_n)?) } else { None };
        Ok(Some(Glm5MhcWeights {
            proj,
            b_pre: tl.f32(&pre_n)?,
            b_post: tl.f32(&format!("{prefix}_post.bias"))?,
            b_res: tl.f32(&format!("{prefix}_res.bias"))?,
        }))
    }

    pub(super) fn load_glm5_ffn(
        &self,
        tl: &TensorLoader<'_>,
        p: &str,
        moe_cfg: Option<&crate::moe::MoeConfig>,
    ) -> Result<FeedForward> {
        if let Some(moe_cfg) = moe_cfg {
            let router = tl.linear(&format!("{p}.ffn_gate_inp.weight"))?;
            let gate = tl.experts(&format!("{p}.ffn_gate_exps.weight"))?;
            let up = tl.experts(&format!("{p}.ffn_up_exps.weight"))?;
            let down = tl.experts(&format!("{p}.ffn_down_exps.weight"))?;
            let exp_probs_b = if self.info(&format!("{p}.exp_probs_b.bias")).is_some() {
                Some(tl.f32(&format!("{p}.exp_probs_b.bias"))?)
            } else {
                None
            };
            let shared = if self.info(&format!("{p}.ffn_gate_shexp.weight")).is_some() {
                let sg = tl.linear(&format!("{p}.ffn_gate_shexp.weight"))?;
                let su = tl.linear(&format!("{p}.ffn_up_shexp.weight"))?;
                let sd = tl.linear(&format!("{p}.ffn_down_shexp.weight"))?;
                Some(SharedExpert {
                    mlp: Mlp { gate_up: Projections::new(vec![sg, su])?, down: sd },
                    gate: None,
                })
            } else {
                None
            };
            Ok(FeedForward::Moe(Box::new(SparseMoe {
                router,
                gate,
                up,
                down,
                top_k: moe_cfg.num_experts_per_tok,
                norm_topk_prob: moe_cfg.norm_topk_prob,
                sigmoid_pre_input: moe_cfg.sigmoid_pre_input,
                v3_routing: moe_cfg.v3_routing.clone(),
                exp_probs_b,
                shared,
            })))
        } else {
            let g = tl.linear(&format!("{p}.ffn_gate.weight"))?;
            let u = tl.linear(&format!("{p}.ffn_up.weight"))?;
            let d = tl.linear(&format!("{p}.ffn_down.weight"))?;
            Ok(FeedForward::Dense(Mlp { gate_up: Projections::new(vec![g, u])?, down: d }))
        }
    }

    pub(super) fn load_glm5_kda_block(
        &self,
        tl: &TensorLoader<'_>,
        p: &str,
        g5_cfg: &Glm5Config,
    ) -> Result<Glm5KdaBlock> {
        let load_linear_any = |a: &str, b: &str| -> Result<Linear> {
            if self.info(a).is_some() { tl.linear(a) } else { tl.linear(b) }
        };
        let conv_n = if self.info(&format!("{p}.kda_conv1d.weight")).is_some() {
            format!("{p}.kda_conv1d.weight")
        } else {
            format!("{p}.ssm_conv1d.weight")
        };
        let a_n = if self.info(&format!("{p}.kda_a_log")).is_some() {
            format!("{p}.kda_a_log")
        } else {
            format!("{p}.ssm_a")
        };
        let dt_bias = if self.info(&format!("{p}.kda_dt_bias")).is_some() {
            Some(tl.f32(&format!("{p}.kda_dt_bias"))?)
        } else if self.info(&format!("{p}.ssm_dt.bias")).is_some() {
            Some(tl.f32(&format!("{p}.ssm_dt.bias"))?)
        } else {
            None
        };
        let g_b = if self.info(&format!("{p}.kda_g_b.weight")).is_some() {
            Some(tl.linear(&format!("{p}.kda_g_b.weight"))?)
        } else {
            None
        };
        let norm_n = if self.info(&format!("{p}.kda_norm.weight")).is_some() {
            format!("{p}.kda_norm.weight")
        } else {
            format!("{p}.ssm_norm.weight")
        };
        Ok(Glm5KdaBlock {
            qkv: KdaQkv::Fused(load_linear_any(&format!("{p}.kda_qkv.weight"), &format!("{p}.ssm_in.weight"))?),
            conv_weight: tl.f32(&conv_n)?,
            f_a: tl.linear(&format!("{p}.kda_f_a.weight"))?,
            f_b: tl.linear(&format!("{p}.kda_f_b.weight"))?,
            a_log: tl.f32(&a_n)?,
            a_negated: false,
            dt_bias,
            beta_proj: load_linear_any(&format!("{p}.kda_beta.weight"), &format!("{p}.ssm_beta.weight"))?,
            g_a: tl.linear(&format!("{p}.kda_g_a.weight"))?,
            g_b,
            out_norm: tl.norm(&norm_n)?,
            o_proj: load_linear_any(&format!("{p}.kda_out.weight"), &format!("{p}.ssm_out.weight"))?,
            hk: g5_cfg.kda_num_k_heads,
            hv: g5_cfg.kda_num_v_heads,
            dk: g5_cfg.kda_head_k_dim,
            dv: g5_cfg.kda_head_v_dim,
            conv_kernel: g5_cfg.kda_conv_kernel,
        })
    }

    pub(super) fn load_glm5_dsa_block(
        &self,
        tl: &TensorLoader<'_>,
        p: &str,
        hidden_size: usize,
        g5_cfg: &Glm5Config,
        share_group: Option<usize>,
    ) -> Result<Glm5DsaBlock> {
        let dc = &g5_cfg.mla;
        let q_proj = if dc.q_lora_rank.is_some() {
            MlaQueryProj::LowRank {
                q_a: tl.linear(&format!("{p}.attn_q_a.weight"))?,
                q_a_norm: tl.norm(&format!("{p}.attn_q_a_norm.weight"))?,
                q_b: tl.linear(&format!("{p}.attn_q_b.weight"))?,
            }
        } else {
            MlaQueryProj::Direct(tl.linear(&format!("{p}.attn_q.weight"))?)
        };
        let kv_a = tl.linear(&format!("{p}.attn_kv_a_mqa.weight"))?;
        let kv_a_norm = tl.norm(&format!("{p}.attn_kv_a_norm.weight"))?;
        let (h, d_c, d_nope, d_v) = (dc.num_heads, dc.kv_lora_rank, dc.qk_nope_head_dim, dc.v_head_dim);
        let (w_uk, w_uv) = if self.info(&format!("{p}.attn_k_b.weight")).is_some() {
            let kb = tl.dense_3d(&format!("{p}.attn_k_b.weight"))?;
            let vb = tl.dense_3d(&format!("{p}.attn_v_b.weight"))?;
            if kb.shape() != [h, d_c, d_nope] {
                return Err(Error::InvalidArgument(format!(
                    "{p}.attn_k_b.weight shape {:?}, expected [{h}, {d_c}, {d_nope}]",
                    kb.shape()
                )));
            }
            if vb.shape() != [h, d_v, d_c] {
                return Err(Error::InvalidArgument(format!(
                    "{p}.attn_v_b.weight shape {:?}, expected [{h}, {d_v}, {d_c}]",
                    vb.shape()
                )));
            }
            let uk = kb.try_transpose(&[0, 2, 1])?.try_contiguous()?;
            let uv = vb.try_transpose(&[0, 2, 1])?.try_contiguous()?;
            crate::eval(&[&uk, &uv])?;
            (uk, uv)
        } else {
            let kvb_raw = tl.dense_3d(&format!("{p}.attn_kv_b.weight"))?;
            if kvb_raw.shape() != [h * (d_nope + d_v), d_c] {
                return Err(Error::InvalidArgument(format!(
                    "{p}.attn_kv_b.weight shape {:?}, expected [{}, {d_c}]",
                    kvb_raw.shape(),
                    h * (d_nope + d_v)
                )));
            }
            let kvb = kvb_raw.try_reshape(&[h, d_nope + d_v, d_c])?;
            let uk = kvb.try_slice(1, 0, d_nope)?.try_contiguous()?;
            let uv = kvb.try_slice(1, d_nope, d_nope + d_v)?.try_transpose(&[0, 2, 1])?.try_contiguous()?;
            crate::eval(&[&uk, &uv])?;
            (uk, uv)
        };
        let o_proj = tl.linear(&format!("{p}.attn_output.weight"))?;
        let indexer = if g5_cfg.index_num_heads > 0 && self.info(&format!("{p}.indexer_q.weight")).is_some() {
            let is_promoted_ds2 =
                self.get("general.architecture").and_then(super::super::Value::as_str) == Some("deepseek2");
            let iq = tl.linear(&format!("{p}.indexer_q.weight"))?;
            let q_in = iq.in_features();
            let q_from_q_lora = if let Some(qr) = dc.q_lora_rank
                && q_in == qr
                && qr != hidden_size
            {
                true
            } else if q_in == hidden_size {
                false
            } else {
                let msg = format!(
                    "{p}.indexer_q.weight in_features={q_in} matches neither hidden_size={hidden_size} nor q_lora_rank={:?}",
                    dc.q_lora_rank
                );
                return Err(if is_promoted_ds2 { Error::Format(msg) } else { Error::InvalidArgument(msg) });
            };
            let has_kn_w = self.info(&format!("{p}.indexer_k_norm.weight")).is_some();
            let has_kn_b = self.info(&format!("{p}.indexer_k_norm.bias")).is_some();
            let is_glm_loop = g5_cfg.loop_cfg.is_some()
                || self.get("general.architecture").and_then(super::super::Value::as_str) == Some("glm_loop");
            if is_glm_loop {
                if g5_cfg.index_kpool != 1 {
                    return Err(Error::Unsupported(format!(
                        "glm_loop: index_kpool must be 1, got {}",
                        g5_cfg.index_kpool
                    )));
                }
                if !has_kn_w || !has_kn_b {
                    return Err(Error::Format(format!(
                        "glm_loop: {p}.indexer_k_norm requires both weight and bias (biased LayerNorm)"
                    )));
                }
            }
            if has_kn_b && !has_kn_w {
                return Err(Error::InvalidArgument(format!(
                    "{p}.indexer_k_norm.bias present without {p}.indexer_k_norm.weight"
                )));
            }
            let k_norm = if has_kn_w && has_kn_b {
                Some(Glm5IdxNorm::Layer {
                    weight: tl.f32(&format!("{p}.indexer_k_norm.weight"))?,
                    bias: tl.f32(&format!("{p}.indexer_k_norm.bias"))?,
                    eps: g5_cfg.index_k_norm_eps,
                })
            } else if has_kn_w {
                Some(Glm5IdxNorm::Rms(tl.norm(&format!("{p}.indexer_k_norm.weight"))?))
            } else {
                None
            };
            let k_proj = tl.linear(&format!("{p}.indexer_k.weight"))?;
            let head_weights = tl.linear(&format!("{p}.indexer_weights.weight"))?;
            if k_proj.in_features() != hidden_size || head_weights.in_features() != hidden_size {
                return Err(Error::Format(format!(
                    "{p} indexer projection in_features mismatch: k_in={}, w_in={} vs hidden_size={hidden_size}",
                    k_proj.in_features(),
                    head_weights.in_features(),
                )));
            }
            if g5_cfg.index_num_heads.checked_mul(g5_cfg.index_head_dim) != Some(iq.out_features())
                || k_proj.out_features() != g5_cfg.index_head_dim
                || head_weights.out_features() != g5_cfg.index_num_heads
            {
                return Err(Error::Format(format!(
                    "{p} indexer projection dims mismatch: q_out={}, k_out={}, w_out={} vs index_num_heads={} index_head_dim={}",
                    iq.out_features(),
                    k_proj.out_features(),
                    head_weights.out_features(),
                    g5_cfg.index_num_heads,
                    g5_cfg.index_head_dim,
                )));
            }
            Some(Glm5DsaIndexer {
                q_proj: iq,
                k_proj,
                k_norm,
                head_weights,
                num_heads: g5_cfg.index_num_heads,
                head_dim: g5_cfg.index_head_dim,
                topk: g5_cfg.index_topk,
                kpool: g5_cfg.index_kpool,
                always_select_tail: g5_cfg.index_kpool_always_select_tail,
                q_from_q_lora,
                weights_scale: g5_cfg.index_weights_scale,
                score_scale: g5_cfg.index_score_scale,
                hadamard: g5_cfg.index_hadamard,
                rope_dim: g5_cfg.index_rope_dim,
                rope_traditional: g5_cfg.index_rope_traditional,
                rope_at_tail: g5_cfg.index_rope_at_tail,
            })
        } else {
            None
        };
        Ok(Glm5DsaBlock { q_proj, kv_a, kv_a_norm, w_uk, w_uv, o_proj, indexer, share_group })
    }

    pub(super) fn load_glm5_mtp(
        &self,
        tl: &TensorLoader<'_>,
        c: &Config,
        g5_cfg: &Glm5Config,
        act: Dtype,
        mtp_layers: usize,
    ) -> Result<Option<Box<Glm5MtpHead>>> {
        let mut mtp_blocks = Vec::new();
        for m in 0..mtp_layers {
            let im = c.num_layers + m;
            let eh_name = format!("blk.{im}.nextn.eh_proj.weight");
            if self.info(&eh_name).is_none() {
                break;
            }
            let p = format!("blk.{im}");
            let enorm = tl.norm(&format!("{p}.nextn.enorm.weight"))?;
            let hnorm_arr = tl.f32(&format!("{p}.nextn.hnorm.weight"))?;
            let hnorm = if hnorm_arr.ndim() == 2 {
                Glm5MtpHnorm::MultiStream { weight: hnorm_arr, eps: c.rms_norm_eps }
            } else {
                let w = if hnorm_arr.dtype() != act && hnorm_arr.dtype() != Dtype::F32 {
                    hnorm_arr.try_astype(act)?
                } else {
                    hnorm_arr
                };
                Glm5MtpHnorm::Single(RmsNorm {
                    weight: TensorLoader::detach(w)?,
                    eps: c.rms_norm_eps,
                    zc_raw: None,
                })
            };
            let eh_proj = tl.linear(&eh_name)?;
            let input_norm = tl.norm(&format!("{p}.attn_norm.weight"))?;
            let post_attn_norm = tl.norm(&format!("{p}.ffn_norm.weight"))?;

            let mut dsa = self.load_glm5_dsa_block(tl, &p, c.hidden_size, g5_cfg, None)?;
            dsa.share_group = dsa.indexer.is_some().then_some(0);
            let mtp_moe = self.info(&format!("{p}.ffn_gate_inp.weight")).is_some().then_some(()).and(c.moe.as_ref());
            let mlp = self.load_glm5_ffn(tl, &p, mtp_moe)?;
            let head_norm = if self.info(&format!("{p}.nextn.shared_head_norm.weight")).is_some() {
                Some(tl.norm(&format!("{p}.nextn.shared_head_norm.weight"))?)
            } else if self.info(&format!("{p}.nextn.shared_head.norm.weight")).is_some() {
                Some(tl.norm(&format!("{p}.nextn.shared_head.norm.weight"))?)
            } else {
                None
            };
            let head_proj = if self.info(&format!("{p}.nextn.shared_head.weight")).is_some() {
                Some(tl.linear(&format!("{p}.nextn.shared_head.weight"))?)
            } else {
                None
            };
            mtp_blocks.push(Glm5MtpBlock {
                enorm,
                hnorm,
                eh_proj,
                input_norm,
                dsa,
                post_attn_norm,
                mlp,
                head_norm,
                head_proj,
            });
        }
        Ok((!mtp_blocks.is_empty()).then(|| Box::new(Glm5MtpHead { blocks: mtp_blocks })))
    }
}
