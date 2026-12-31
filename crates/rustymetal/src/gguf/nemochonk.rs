//! NemoChonk (`general.architecture = "nemochonk"`; Mistral 5 Nano 95B & Flash 422B) GGUF loader
//! matching `llama.cpp PR #35028/#35052` (`docs/FP_CONTRACT_NEMOCHONK.md`).
//!
//! Loads optional inline MTP `blk.{layers}` (`nextn_predict_layers in {0, 1}`, REAP-safe MTP
//! expert count) and fails closed on `nextn_predict_layers > 1`, non-(Sparse-MQA+MoE) MTP blocks,
//! `ffn_gate_exps.weight`, non-finite wide-residual / GDP parameters, non-zero `hc_*_mix`
//! off-diagonals, `router_bias_space != "score"`, `num_groups != num_heads`, and invalid schedules.

use super::config::{Arch, GgufLoadOptions, ModelConfig, RopeScaling, md_err};
use super::nemotron_h::TensorReader;
use super::{Gguf, Value};
use crate::bert::LayerNorm;
use crate::nemochonk::{
    DEFAULT_RELU_CLAMP, NemoChonkBlock, NemoChonkConfig, NemoChonkDenseMlp, NemoChonkDsaConfig,
    NemoChonkDsaIndexer, NemoChonkExtra, NemoChonkFfn, NemoChonkFfnKind, NemoChonkGdpConfig,
    NemoChonkGdpLayer, NemoChonkMixer, NemoChonkMoe, NemoChonkMoeConfig, NemoChonkMqaLayer,
    NemoChonkMtpHead, NemoChonkWideConn, WIDE_RESIDUAL_STREAMS,
};
use crate::nn::{Config, LlamaModel, Projections, RmsNorm};
use crate::{Array, Dtype, Error, Result};

const LAYER_TENSORS: [&str; 38] = [
    "hc_attn_read.weight",
    "hc_attn_write.weight",
    "hc_attn_mix.weight",
    "hc_ffn_read.weight",
    "hc_ffn_write.weight",
    "hc_ffn_mix.weight",
    "hc_moe_read.weight",
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_gate.weight",
    "ssm_conv1d.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_a.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "indexer.q_norm.weight",
    "indexer.q_norm.bias",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.attn_q_b.weight",
    "indexer.attn_k.weight",
    "indexer.proj.weight",
    "ffn_norm.weight",
    "ffn_pre_exp_norm.weight",
    "ffn_routed_norm.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_latent_down.weight",
    "ffn_latent_up.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

const EXTRA_LAYER_TENSORS: [&str; 2] = ["ffn_up_shexp.weight", "ffn_down_shexp.weight"];

pub(crate) const MTP_LAYER_TENSORS: [&str; 27] = [
    "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.eh_proj.weight", "nextn.shared_head_norm.weight",
    "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "indexer.q_norm.weight", "indexer.q_norm.bias", "indexer.k_norm.weight", "indexer.k_norm.bias",
    "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight",
    "ffn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight", "ffn_gate_inp.weight",
    "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight",
    "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
];

fn is_known_tensor(name: &str, layers: usize, mtp: usize) -> bool {
    if matches!(
        name,
        "token_embd.weight" | "output_norm.weight" | "output.weight" | "hc_head_read.weight"
    ) {
        return true;
    }
    let Some((l, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    l.parse::<usize>().is_ok_and(|i| {
        l == i.to_string()
            && ((i < layers && (LAYER_TENSORS.contains(&rest) || EXTRA_LAYER_TENSORS.contains(&rest)))
                || (mtp == 1 && i == layers && MTP_LAYER_TENSORS.contains(&rest)))
    })
}

/// Derive REAP-safe MTP expert count from `blk.{il}` tensors + optional `nemochonk.mtp.expert_count`.
pub(crate) fn resolve_mtp_experts(g: &Gguf, il: usize) -> Result<usize> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let up = g.need(&p("ffn_up_exps.weight"))?;
    let Some(&e) = (up.dims.len() == 3).then(|| &up.dims[2]).filter(|&&n| n > 0 && n <= usize::from(u16::MAX)) else {
        return Err(Error::Format(format!("nemochonk: MTP block {il} invalid ffn_up_exps.weight dims {:?}", up.dims)));
    };
    if let Some(md_e) = g.usize_key("nemochonk.mtp.expert_count")?
        && md_e != e
    {
        return Err(Error::Format(format!(
            "nemochonk: MTP block {il} expert count mismatch (nemochonk.mtp.expert_count={md_e}, ffn_up_exps={e})"
        )));
    }
    for (suffix, axis) in [("ffn_down_exps.weight", 2usize), ("ffn_gate_inp.weight", 1), ("exp_probs_b.bias", 0)] {
        let name = p(suffix);
        let info = g.need(&name)?;
        if info.dims.len() != axis + 1 || info.dims[axis] != e {
            return Err(Error::Format(format!(
                "nemochonk: MTP block {il} inconsistent expert count in {name:?} (dims {:?}, expected {e})",
                info.dims
            )));
        }
    }
    Ok(e)
}

fn read_f32_vec(g: &Gguf, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = g.need(name)?;
    if t.shape() != shape || t.ty.dtype().is_none() {
        return Err(Error::Format(format!(
            "{name}: expected float {shape:?}, got {:?} {}",
            t.shape(),
            t.ty.name()
        )));
    }
    let a = g.array(name)?.try_astype(Dtype::F32)?;
    a.to_vec()
}

fn check_finite(vals: &[f32], block: usize, param: &str) -> Result<()> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::Format(format!(
            "nemochonk: block {block} {param} contains non-finite weight"
        )));
    }
    Ok(())
}

fn read_vec3(g: &Gguf, block: usize, tensor: &str, param: &str) -> Result<[f32; WIDE_RESIDUAL_STREAMS]> {
    let v = read_f32_vec(g, tensor, &[WIDE_RESIDUAL_STREAMS])?;
    check_finite(&v, block, param)?;
    Ok([v[0], v[1], v[2]])
}

fn read_diag_mix(g: &Gguf, block: usize, tensor: &str, mix_name: &str) -> Result<[f32; WIDE_RESIDUAL_STREAMS]> {
    let v = read_f32_vec(g, tensor, &[WIDE_RESIDUAL_STREAMS, WIDE_RESIDUAL_STREAMS])?;
    let param = format!("hc_{mix_name}_mix");
    check_finite(&v, block, &param)?;
    for i in 0..WIDE_RESIDUAL_STREAMS {
        for j in 0..WIDE_RESIDUAL_STREAMS {
            if i != j && v[i * WIDE_RESIDUAL_STREAMS + j] != 0.0 {
                return Err(Error::Format(format!(
                    "nemochonk: hc_{mix_name}_mix has non-zero off-diagonal entry at ({i},{j})"
                )));
            }
        }
    }
    Ok([v[0], v[4], v[8]])
}

fn check_gdp_proj_divisible(g: &Gguf, tensor: &str, heads: usize, r: usize) -> Result<()> {
    let t = g.need(tensor)?;
    let out_dim = t.shape().first().copied().unwrap_or(0);
    let denom = r.saturating_mul(heads);
    if denom == 0 || !out_dim.is_multiple_of(denom) {
        return Err(Error::Format(format!(
            "nemochonk: GDP projection {tensor:?} dim {out_dim} is not divisible by {r} * {heads}"
        )));
    }
    Ok(())
}

fn mul_dim(a: usize, b: usize, ctx: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Format(format!("nemochonk: dimension overflow for {ctx}")))
}

fn load_mqa_block(
    g: &Gguf, rd: &TensorReader<'_>, blk_idx: usize, c: &Config, nc: &NemoChonkConfig,
) -> Result<NemoChonkMqaLayer> {
    let p = |s: &str| format!("blk.{blk_idx}.{s}");
    let d = c.hidden_size;
    let dsa = &nc.dsa;
    let q_out = mul_dim(c.num_heads, c.head_dim, "mqa num_heads * head_dim")?;
    let kv_out = mul_dim(c.num_kv_heads, c.head_dim, "mqa num_kv_heads * head_dim")?;
    let idx_q_out = mul_dim(dsa.num_heads, dsa.head_dim, "dsa num_heads * head_dim")?;
    let lin_f32 = |n: &str, o: usize, i: usize| -> Result<crate::nn::Linear> {
        if g.need(n)?.ty.dtype().is_some() {
            Ok(crate::nn::Linear::Dense { w: rd.float(n, &[o, i])?, bias: None })
        } else {
            rd.linear(n, o, i)
        }
    };
    let q = rd.linear(&p("attn_q.weight"), q_out, d)?;
    let kk = rd.linear(&p("attn_k.weight"), kv_out, d)?;
    let v = rd.linear(&p("attn_v.weight"), kv_out, d)?;
    let indexer = NemoChonkDsaIndexer {
        q_input_norm: LayerNorm {
            weight: rd.float(&p("indexer.q_norm.weight"), &[d])?,
            bias: rd.float(&p("indexer.q_norm.bias"), &[d])?,
            eps: dsa.norm_eps,
        },
        k_norm: LayerNorm {
            weight: rd.float(&p("indexer.k_norm.weight"), &[dsa.head_dim])?,
            bias: rd.float(&p("indexer.k_norm.bias"), &[dsa.head_dim])?,
            eps: dsa.norm_eps,
        },
        wq_b: lin_f32(&p("indexer.attn_q_b.weight"), idx_q_out, d)?,
        wk: rd.linear(&p("indexer.attn_k.weight"), dsa.head_dim, d)?,
        weights_proj: lin_f32(&p("indexer.proj.weight"), dsa.num_heads, d)?,
        num_heads: dsa.num_heads,
        head_dim: dsa.head_dim,
        top_k: dsa.top_k,
    };
    Ok(NemoChonkMqaLayer {
        qkv: Projections::new(vec![q, kk, v])?,
        wo: rd.linear(&p("attn_output.weight"), d, q_out)?,
        indexer,
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        head_dim: c.head_dim,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_moe_block(
    g: &Gguf, rd: &TensorReader<'_>, blk_idx: usize, c: &Config, nc: &NemoChonkConfig,
    e: usize, ff_exp: usize, top_k: usize,
) -> Result<NemoChonkMoe> {
    let p = |s: &str| format!("blk.{blk_idx}.{s}");
    let (d, mc_moe) = (c.hidden_size, &nc.moe);
    let l_dim = mc_moe.latent_size;
    let bias_vals = read_f32_vec(g, &p("exp_probs_b.bias"), &[e])?;
    check_finite(&bias_vals, blk_idx, "exp_probs_b")?;
    let sh_ff = g.need(&p("ffn_up_shexp.weight"))?.shape().first().copied()
        .ok_or_else(|| Error::Format(p("ffn_up_shexp.weight")))?;
    Ok(NemoChonkMoe {
        router: rd.linear(&p("ffn_gate_inp.weight"), e, d)?,
        exp_probs_b: rd.float(&p("exp_probs_b.bias"), &[e])?,
        latent_down: rd.linear(&p("ffn_latent_down.weight"), l_dim, d)?,
        latent_up: rd.linear(&p("ffn_latent_up.weight"), d, l_dim)?,
        routed_norm: RmsNorm { weight: rd.float(&p("ffn_routed_norm.weight"), &[l_dim])?, eps: c.rms_norm_eps, zc_raw: None },
        up: rd.experts(&p("ffn_up_exps.weight"), [e, ff_exp, l_dim])?,
        down: rd.experts(&p("ffn_down_exps.weight"), [e, l_dim, ff_exp])?,
        shared_up: rd.linear(&p("ffn_up_shexp.weight"), sh_ff, d)?,
        shared_down: rd.linear(&p("ffn_down_shexp.weight"), d, sh_ff)?,
        top_k,
        norm_topk_prob: mc_moe.norm_topk_prob,
        scale: mc_moe.routed_scale,
        relu_clamp: mc_moe.relu_clamp,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mtp_block_with(
    g: &Gguf, rd: &TensorReader<'_>, il: usize, c: &Config, nc: &NemoChonkConfig,
    ff_exp: usize, mtp_experts: usize, mtp_used: usize, from_sidecar: bool,
) -> Result<NemoChonkMtpHead> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let d = c.hidden_size;
    let rms = |w: Array| RmsNorm { weight: w, eps: c.rms_norm_eps, zc_raw: None };
    let two_d = mul_dim(2, d, "mtp 2 * hidden_size")?;
    let ffn_pre_exp_norm = g.info(&p("ffn_pre_exp_norm.weight")).is_some()
        .then(|| rd.float(&p("ffn_pre_exp_norm.weight"), &[d]).map(rms)).transpose()?;
    Ok(NemoChonkMtpHead {
        enorm: rms(rd.float(&p("nextn.enorm.weight"), &[d])?),
        hnorm: rms(rd.float(&p("nextn.hnorm.weight"), &[d])?),
        eh_proj: rd.linear(&p("nextn.eh_proj.weight"), d, two_d)?,
        attn_norm: rms(rd.float(&p("attn_norm.weight"), &[d])?),
        mqa: Box::new(load_mqa_block(g, rd, il, c, nc)?),
        ffn_norm: rms(rd.float(&p("ffn_norm.weight"), &[d])?),
        ffn_pre_exp_norm,
        moe: Box::new(load_moe_block(g, rd, il, c, nc, mtp_experts, ff_exp, mtp_used)?),
        shared_head_norm: rms(rd.float(&p("nextn.shared_head_norm.weight"), &[d])?),
        from_sidecar,
    })
}

/// Load a validated external NemoChonk MTP sidecar block `blk.{il}` onto `g.device`.
pub(crate) fn load_external_mtp_block(
    g: &Gguf, il: usize, c: &Config, nc: &NemoChonkConfig,
    ff_exp: usize, mtp_experts: usize, mtp_used: usize,
) -> Result<NemoChonkMtpHead> {
    let rd = TensorReader::new(g, None);
    let head = load_mtp_block_with(g, &rd, il, c, nc, ff_exp, mtp_experts, mtp_used, true)?;
    rd.finish()?;
    Ok(head)
}

impl Gguf {
    /// Parse and validate `general.architecture = "nemochonk"` GGUF metadata.
    pub(super) fn nemochonk_config(&self, arch: Arch, name: &str) -> Result<ModelConfig> {
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let mtp_layers = self.usize_key(&k("nextn_predict_layers"))?.unwrap_or(0);
        if mtp_layers > 1 {
            return Err(Error::Format(format!(
                "nemochonk: unsupported nextn_predict_layers {mtp_layers} (expected 0 or 1)"
            )));
        }
        let total_blocks = need("block_count")?;
        let layers = total_blocks
            .checked_sub(mtp_layers)
            .filter(|&l| l > 0)
            .ok_or_else(|| md_err("block_count must exceed nextn_predict_layers"))?;
        let hidden_size = need("embedding_length")?;
        let heads = self
            .per_layer(&k("attention.head_count"), total_blocks)?
            .ok_or_else(|| md_err(format!("missing {}", k("attention.head_count"))))?;
        let kv = self
            .per_layer(&k("attention.head_count_kv"), total_blocks)?
            .ok_or_else(|| md_err(format!("missing {}", k("attention.head_count_kv"))))?;
        let ff = self
            .per_layer(&k("feed_forward_length"), total_blocks)?
            .unwrap_or_else(|| vec![0; total_blocks]);
        let ff_exp = self
            .per_layer(&k("expert_feed_forward_length"), total_blocks)?
            .unwrap_or_else(|| vec![0; total_blocks]);
        let blocks = NemoChonkConfig::build_schedule(&kv[..layers], &ff[..layers], &ff_exp[..layers])?;

        let first_attn = blocks.iter().position(|b| !b.is_gdp);
        let (h0, kv0) = first_attn.map_or_else(
            || {
                if mtp_layers == 1 && kv[layers] > 0 {
                    (heads[layers], kv[layers])
                } else {
                    (heads[0].max(1), 1)
                }
            },
            |i| (heads[i], kv[i]),
        );
        for (i, b) in blocks.iter().enumerate() {
            if !b.is_gdp && (heads[i] == 0 || kv[i] == 0 || heads[i] != h0 || kv[i] != kv0) {
                return Err(Error::Format(format!(
                    "nemochonk: block {i} invalid attention head counts ({} / {}, expected {h0} / {kv0})",
                    heads[i], kv[i]
                )));
            }
        }
        if mtp_layers == 1 {
            let il = layers;
            if kv[il] != 1 || h0 == 0 || kv0 != 1 || heads[il] != h0 || ff[il] != 0 || ff_exp[il] == 0 {
                return Err(Error::Format(format!(
                    "nemochonk: MTP block {il} must be Sparse-MQA + MoE"
                )));
            }
        }
        let head_dim = self
            .usize_key(&k("attention.key_length"))?
            .or_else(|| (h0 > 0).then(|| hidden_size / h0))
            .filter(|&d| d > 0)
            .ok_or_else(|| md_err("cannot tell attention.key_length"))?;
        if self
            .usize_key(&k("attention.value_length"))?
            .is_some_and(|v| v != head_dim)
        {
            return Err(Error::Unsupported("NemoChonk value head size != key head size".into()));
        }

        let eps = self
            .f64_key(&k("attention.layer_norm_rms_epsilon"))?
            .unwrap_or(1e-5) as f32;
        let dsa_eps = self
            .f64_key(&k("attention.layer_norm_epsilon"))?
            .unwrap_or(1e-6) as f32;

        let num_streams = self.usize_key(&k("hyper_connection.count"))?.unwrap_or(WIDE_RESIDUAL_STREAMS);
        let gdp_groups = self.usize_key(&k("ssm.group_count"))?.unwrap_or(0);
        let gdp_heads = self.usize_key(&k("ssm.time_step_rank"))?.unwrap_or(gdp_groups);
        let gdp_inner = self.usize_key(&k("ssm.inner_size"))?.unwrap_or(0);
        let gdp_dk = self.usize_key(&k("ssm.state_size"))?.unwrap_or(128);
        let gdp_conv = self.usize_key(&k("ssm.conv_kernel"))?.unwrap_or(4);
        let gdp_decay_min = self.f64_key(&k("ssm.decay_min"))?.map(|v| v as f32);
        let gdp_dv = if gdp_heads > 0 {
            if !gdp_inner.is_multiple_of(gdp_heads) {
                return Err(md_err(format!(
                    "{} {gdp_inner} is not a multiple of ssm.time_step_rank {gdp_heads}",
                    k("ssm.inner_size")
                )));
            }
            gdp_inner / gdp_heads
        } else {
            0
        };
        let gdp = NemoChonkGdpConfig {
            num_groups: gdp_groups,
            num_heads: gdp_heads,
            k_head_dim: gdp_dk,
            v_head_dim: gdp_dv,
            conv_kernel: gdp_conv,
            num_householder: 3,
            decay_min: gdp_decay_min,
        };

        let dsa = NemoChonkDsaConfig {
            num_heads: self.usize_key(&k("attention.indexer.head_count"))?.unwrap_or(4),
            head_dim: self.usize_key(&k("attention.indexer.key_length"))?.unwrap_or(128),
            top_k: self.usize_key(&k("attention.indexer.top_k"))?.unwrap_or(2048),
            norm_eps: dsa_eps,
        };

        let router_bias_space = match self.get(&k("router_bias_space")) {
            None => String::from("score"),
            Some(v) => v
                .as_str()
                .ok_or_else(|| md_err(format!("{} must be a string", k("router_bias_space"))))?
                .to_string(),
        };
        let num_experts = self.usize_key(&k("expert_count"))?.unwrap_or(0);
        let num_experts_per_tok = self
            .per_layer(&k("expert_used_count"), total_blocks)?
            .and_then(|v| v[..layers].iter().chain(&v[layers..]).copied().find(|&x| x > 0))
            .unwrap_or(0);
        let latent_size = self
            .usize_key(&k("moe_latent_size"))?
            .or(self.usize_key(&k("expert_latent_length"))?)
            .unwrap_or(0);
        let shared_experts = self.usize_key(&k("expert_shared_count"))?.unwrap_or(1);
        let norm_topk_prob = self
            .get(&k("expert_weights_norm"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if let Some(gf) = self.usize_key(&k("expert_gating_func"))?
            && gf != 2
        {
            return Err(Error::Format(format!(
                "nemochonk: unsupported expert_gating_func {gf} (expected 2 / SIGMOID)"
            )));
        }
        let routed_scale = self
            .f64_key(&k("expert_weights_scale"))?
            .map_or(1.0, |x| x as f32);
        let moe = NemoChonkMoeConfig {
            num_experts,
            num_experts_per_tok,
            latent_size,
            shared_experts,
            norm_topk_prob,
            routed_scale,
            router_bias_space,
            relu_clamp: DEFAULT_RELU_CLAMP,
        };

        let nc = NemoChonkConfig {
            num_streams,
            blocks,
            gdp,
            dsa,
            moe,
            unemb_logits_in_fp32: true,
        };
        nc.validate(hidden_size)?;
        if mtp_layers == 1 {
            nc.dsa.validate()?;
            if nc.moe.latent_size == 0 {
                return Err(Error::Format("nemochonk: moe_latent_size must be positive".into()));
            }
            if nc.moe.shared_experts != 1 {
                return Err(Error::Format(format!(
                    "nemochonk: expert_shared_count {} unsupported (expected 1)",
                    nc.moe.shared_experts
                )));
            }
        }

        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => match self.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
                Some(t) => t.len(),
                None => self
                    .info("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
            },
        };
        if vocab_size == 0 {
            return Err(md_err("vocab_size must be positive"));
        }

        let config = Config {
            hidden_size,
            num_layers: layers,
            num_heads: h0,
            num_kv_heads: kv0,
            head_dim,
            intermediate_size: ff
                .iter()
                .copied()
                .find(|&f| f > 0)
                .or_else(|| ff_exp.iter().copied().find(|&f| f > 0))
                .unwrap_or(0),
            vocab_size,
            rms_norm_eps: eps,
            rope_theta: 10000.0,
            rope_scaling: crate::rope::Scaling::None,
            tie_word_embeddings: Some(self.info("output.weight").is_none()),
            quantization: None,
            moe: None,
            hybrid: None,
            language_model_prefix: false,
            layer_attn: None,
            attn_temp_scale: None,
            sliding_window: None,
        };
        Ok(ModelConfig {
            arch,
            config,
            context_length: self.usize_key(&k("context_length"))?.map(|x| x as u64),
            pooling_type: self.pooling_type_key(name)?,
            rope_scaling: RopeScaling::default(),
            mtp_layers,
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: None,
            gpt_oss: None,
            nemotron_h: None,
            nemochonk: Some(nc),
            nanbeige: None,
        })
    }

    /// Load a NemoChonk GGUF model (including optional inline `blk.{layers}` MTP head).
    pub(super) fn load_nemochonk_model(
        &self,
        mc: &ModelConfig,
        opts: GgufLoadOptions,
        moe_store: Option<&std::sync::Arc<crate::moe_store::MoeOffloadStore>>,
        host_embed: Option<crate::gguf::HostEmbedTable>,
    ) -> Result<LlamaModel> {
        let nc = mc
            .nemochonk
            .as_ref()
            .ok_or_else(|| Error::Internal("missing NemoChonkConfig".into()))?
            .clone();
        let c = mc.config.clone();
        let (d, layers) = (c.hidden_size, c.num_layers);

        for t in self.tensors() {
            if self.is_nvfp4_scale_of(&t.name) {
                continue;
            }
            if let Some((l, rest)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'))
                && let Ok(i) = l.parse::<usize>()
                && l == i.to_string()
                && i < layers + mc.mtp_layers
                && rest == "ffn_gate_exps.weight"
            {
                return Err(Error::Format(format!(
                    "nemochonk: block {i} unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"
                )));
            }
            if !is_known_tensor(&t.name, layers, mc.mtp_layers) {
                return Err(Error::Unsupported(format!(
                    "GGUF tensor {:?} has no counterpart in {}",
                    t.name,
                    mc.arch.name()
                )));
            }
        }

        let rd = TensorReader::new(self, moe_store);
        let float = |n: &str, s: &[usize]| rd.float(n, s);
        let linear = |n: &str, o: usize, i: usize| rd.linear(n, o, i);
        let rms = |w: Array| RmsNorm { weight: w, eps: c.rms_norm_eps, zc_raw: None };

        let embed = super::embedding::load_embedding(host_embed, opts.f32_residual, || linear("token_embd.weight", c.vocab_size, d))?;
        let output_norm = rms(float("output_norm.weight", &[d])?);
        let lm_head = if self.info("output.weight").is_some() {
            Some(linear("output.weight", c.vocab_size, d)?)
        } else {
            None
        };
        let head_read = read_vec3(self, 0, "hc_head_read.weight", "hc_head_read")?;

        let mut blocks = Vec::with_capacity(layers);

        for (i, spec) in nc.blocks.iter().enumerate() {
            let p = |s: &str| format!("blk.{i}.{s}");
            let attn_norm = rms(float(&p("attn_norm.weight"), &[d])?);
            let attn_conn = NemoChonkWideConn {
                read: read_vec3(self, i, &p("hc_attn_read.weight"), "hc_attn_read")?,
                write: read_vec3(self, i, &p("hc_attn_write.weight"), "hc_attn_write")?,
                keep: read_diag_mix(self, i, &p("hc_attn_mix.weight"), "attn")?,
            };

            let mixer = if spec.is_gdp {
                let g = &nc.gdp;
                let (hn, dk, dv, r, kk) = (g.num_heads, g.k_head_dim, g.v_head_dim, g.num_householder, g.conv_kernel);
                check_gdp_proj_divisible(self, &p("attn_k.weight"), hn, r)?;
                check_gdp_proj_divisible(self, &p("attn_v.weight"), hn, r)?;
                check_gdp_proj_divisible(self, &p("ssm_beta.weight"), hn, r)?;

                let a_name = if self.info(&p("ssm_a.weight")).is_some() {
                    p("ssm_a.weight")
                } else {
                    p("ssm_a")
                };
                let a_vals = read_f32_vec(self, &a_name, &[hn])?;
                check_finite(&a_vals, i, "A_log")?;
                let dt_vals = read_f32_vec(self, &p("ssm_dt.bias"), &[hn])?;
                check_finite(&dt_vals, i, "dt_bias")?;

                let conv_w = float(&p("ssm_conv1d.weight"), &[g.conv_dim(), kk])?;
                let conv_taps = NemoChonkGdpLayer::split_conv_taps(&conv_w, g.conv_dim(), kk)?;
                let hn_dk = mul_dim(hn, dk, "gdp hn * dk")?;
                let r_hn_dk = mul_dim(r, hn_dk, "gdp r * hn * dk")?;
                let hn_dv = mul_dim(hn, dv, "gdp hn * dv")?;
                let r_hn_dv = mul_dim(r, hn_dv, "gdp r * hn * dv")?;
                let r_hn = mul_dim(r, hn, "gdp r * hn")?;
                NemoChonkMixer::Gdp(Box::new(NemoChonkGdpLayer {
                    cfg: g.clone(),
                    wq: linear(&p("attn_q.weight"), hn_dk, d)?,
                    wk: linear(&p("attn_k.weight"), r_hn_dk, d)?,
                    wv: linear(&p("attn_v.weight"), r_hn_dv, d)?,
                    wg: linear(&p("attn_gate.weight"), hn_dv, d)?,
                    wo: linear(&p("attn_output.weight"), d, hn_dv)?,
                    ssm_alpha: linear(&p("ssm_alpha.weight"), hn, d)?,
                    ssm_beta: linear(&p("ssm_beta.weight"), r_hn, d)?,
                    conv_taps,
                    ssm_a: float(&a_name, &[hn])?,
                    dt_bias: float(&p("ssm_dt.bias"), &[hn])?,
                    ssm_norm: float(&p("ssm_norm.weight"), &[hn_dv])?,
                    eps: c.rms_norm_eps,
                }))
            } else {
                NemoChonkMixer::Mqa(Box::new(load_mqa_block(self, &rd, i, &c, &nc)?))
            };

            let ffn = match spec.ffn {
                None => None,
                Some(NemoChonkFfnKind::Dense(ff)) => {
                    let norm = rms(float(&p("ffn_norm.weight"), &[d])?);
                    let conn = NemoChonkWideConn {
                        read: read_vec3(self, i, &p("hc_ffn_read.weight"), "hc_ffn_read")?,
                        write: read_vec3(self, i, &p("hc_ffn_write.weight"), "hc_ffn_write")?,
                        keep: read_diag_mix(self, i, &p("hc_ffn_mix.weight"), "ffn")?,
                    };
                    Some(NemoChonkFfn::Dense {
                        norm,
                        conn,
                        mlp: NemoChonkDenseMlp {
                            up: linear(&p("ffn_up.weight"), ff, d)?,
                            down: linear(&p("ffn_down.weight"), d, ff)?,
                            relu_clamp: nc.moe.relu_clamp,
                        },
                    })
                }
                Some(NemoChonkFfnKind::Moe(ff_exp)) => {
                    let norm = rms(float(&p("ffn_norm.weight"), &[d])?);
                    let shortcut_read = read_vec3(self, i, &p("hc_moe_read.weight"), "hc_moe_read")?;
                    let shortcut_norm = rms(float(&p("ffn_pre_exp_norm.weight"), &[d])?);
                    let conn = NemoChonkWideConn {
                        read: read_vec3(self, i, &p("hc_ffn_read.weight"), "hc_ffn_read")?,
                        write: read_vec3(self, i, &p("hc_ffn_write.weight"), "hc_ffn_write")?,
                        keep: read_diag_mix(self, i, &p("hc_ffn_mix.weight"), "ffn")?,
                    };
                    let moe = load_moe_block(self, &rd, i, &c, &nc, nc.moe.num_experts, ff_exp, nc.moe.num_experts_per_tok)?;
                    Some(NemoChonkFfn::Moe { norm, shortcut_read, shortcut_norm, conn, moe: Box::new(moe) })
                }
            };

            blocks.push(NemoChonkBlock { attn_norm, attn_conn, mixer, ffn });
        }

        let mtp = if !opts.skip_mtp && mc.mtp_layers == 1 {
            let il = layers;
            let prefix = format!("blk.{il}.");
            if self.tensors().iter().any(|t| t.name.starts_with(&prefix)) {
                let name = mc.arch.name();
                let total_blocks = layers + 1;
                let ff_exp = self
                    .per_layer(&format!("{name}.expert_feed_forward_length"), total_blocks)?
                    .and_then(|v| v.get(il).copied())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| Error::Format(format!("nemochonk: MTP block {il} must be Sparse-MQA + MoE")))?;
                let mtp_experts = resolve_mtp_experts(self, il)?;
                let mtp_used = self
                    .per_layer(&format!("{name}.expert_used_count"), total_blocks)?
                    .and_then(|v| v.get(il).copied())
                    .unwrap_or(nc.moe.num_experts_per_tok);
                if mtp_used == 0 || mtp_used > mtp_experts {
                    return Err(Error::Format(format!(
                        "nemochonk: MTP block {il} expert_used_count {mtp_used} must be in 1..={mtp_experts}"
                    )));
                }
                let mtp_rd = TensorReader::new(self, None);
                let head = load_mtp_block_with(self, &mtp_rd, il, &c, &nc, ff_exp, mtp_experts, mtp_used, false)?;
                mtp_rd.finish()?;
                Some(Box::new(head))
            } else {
                None
            }
        } else {
            None
        };

        rd.finish()?;
        Ok(LlamaModel {
            config: c,
            embed,
            layers: Vec::new(),
            norm: output_norm,
            lm_head,
            device: self.device,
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
            glm5: None,
            gpt_oss: None,
            nemotron_h: None,
            nemochonk: Some(Box::new(NemoChonkExtra { config: nc, head_read, layers: blocks, mtp })),
            deepseek41: None,
            nanbeige: None,
            f32_residual: opts.f32_residual,
            media: None,
            sampling_arch: None,
            source_dir: None,
            max_position_embeddings: None,
            pooling_type: None,
            w0_identity: None,
            wsp_mutated: false,
            wsp_patch_digest: None,
            wsp_edit_epoch: 0,
            checkpoint_every: 0,
            checkpoint_mask: None,
            sac_enabled: false,
            sac_family: None,
        })
    }
}
