//! Header-only precheck and REAP-safe GGUF loader for external NemoChonk `--mtp-model` sidecars.

use super::nemochonk::{MTP_LAYER_TENSORS, load_external_mtp_block, resolve_mtp_experts};
use super::{Gguf, Value};
use crate::nemochonk::mtp_sidecar::{MTP_MODEL_ONLY_NEMOCHONK_ERR, dual_mtp_err};
use crate::nn::LlamaModel;
use crate::{Device, Error, Result};
use std::path::Path;

fn mismatch(field: &str, trunk: impl core::fmt::Display, sidecar: impl core::fmt::Display) -> Error {
    Error::Format(format!("nemochonk: MTP sidecar mismatch ({field}: trunk={trunk}, sidecar={sidecar})"))
}

fn check_dim(field: &str, trunk: usize, sidecar: usize) -> Result<()> {
    if sidecar != trunk { Err(mismatch(field, trunk, sidecar)) } else { Ok(()) }
}

fn check_opt_dim(field: &str, trunk: usize, sidecar: Option<usize>) -> Result<()> {
    sidecar.map_or(Ok(()), |got| check_dim(field, trunk, got))
}

struct TrunkMtpSpec {
    d_model: usize, vocab_size: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize,
    dsa_num_heads: usize, dsa_head_dim: usize, dsa_top_k: usize, latent_size: usize, num_experts_per_tok: usize,
}

struct SidecarMtpLayout { il: usize, ff_exp: usize, mtp_experts: usize, mtp_used: usize }

fn inline_mtp_block_index(g: &Gguf) -> Result<Option<usize>> {
    if let Some(n) = g.tensors().iter().filter_map(|t| {
        let (num, tail) = t.name.strip_prefix("blk.")?.split_once('.')?;
        let i = num.parse::<usize>().ok()?;
        (num == i.to_string() && tail.starts_with("nextn.")).then_some(i)
    }).min() {
        return Ok(Some(n));
    }
    let nextn = g.usize_key("nemochonk.nextn_predict_layers")?.unwrap_or(0);
    if nextn > 0 {
        return Ok(Some(g.usize_key("nemochonk.block_count")?.unwrap_or(0).saturating_sub(nextn)));
    }
    Ok(None)
}

fn block_usize_key(g: &Gguf, key: &str, il: usize) -> Result<Option<usize>> {
    let Some(v) = g.get(key) else { return Ok(None); };
    if let Some(u) = v.as_u64() {
        return usize::try_from(u).map(Some).map_err(|_| Error::Format(format!("{key}: integer overflow")));
    }
    let Some(arr) = v.as_array().and_then(|a| a.to_u64s()) else {
        return Err(Error::Format(format!("{key}: expected integer or integer array")));
    };
    let chosen = arr.get(il).or_else(|| (arr.len() == 1).then(|| &arr[0])).or_else(|| arr.last());
    chosen.map(|&u| usize::try_from(u).map_err(|_| Error::Format(format!("{key}: integer overflow")))).transpose()
}

fn trunk_spec_from_gguf(g: &Gguf) -> Result<TrunkMtpSpec> {
    let mc = g.model_config()?;
    let nc = mc.nemochonk.as_ref().ok_or_else(|| Error::InvalidArgument(MTP_MODEL_ONLY_NEMOCHONK_ERR.into()))?;
    Ok(TrunkMtpSpec {
        d_model: mc.config.hidden_size, vocab_size: mc.config.vocab_size,
        num_heads: mc.config.num_heads, num_kv_heads: mc.config.num_kv_heads, head_dim: mc.config.head_dim,
        dsa_num_heads: nc.dsa.num_heads, dsa_head_dim: nc.dsa.head_dim, dsa_top_k: nc.dsa.top_k,
        latent_size: nc.moe.latent_size, num_experts_per_tok: nc.moe.num_experts_per_tok,
    })
}

fn validate_sidecar_tensors(g: &Gguf) -> Result<usize> {
    let mut block_idx: Option<usize> = None;
    let unknown = |name: &str| Error::Unsupported(format!("GGUF tensor {name:?} has no counterpart in nemochonk MTP sidecar"));
    for t in g.tensors() {
        if g.is_nvfp4_scale_of(&t.name) { continue; }
        let Some((num, rest)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else { return Err(unknown(&t.name)); };
        let Ok(i) = num.parse::<usize>() else { return Err(unknown(&t.name)); };
        if num != i.to_string() { return Err(unknown(&t.name)); }
        if rest == "ffn_gate_exps.weight" {
            return Err(Error::Format(format!("nemochonk: block {i} unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)")));
        }
        if !MTP_LAYER_TENSORS.contains(&rest) { return Err(unknown(&t.name)); }
        if let Some(prev) = block_idx && prev != i {
            return Err(Error::Format(format!("nemochonk: MTP sidecar must contain one block (found blk.{prev} and blk.{i})")));
        }
        block_idx = Some(i);
    }
    let il = block_idx.ok_or_else(|| Error::Format("nemochonk: MTP sidecar has no MTP block tensors".into()))?;
    if g.info(&format!("blk.{il}.nextn.enorm.weight")).is_none() {
        return Err(Error::Format(format!("nemochonk: MTP sidecar missing blk.{il}.nextn.enorm.weight")));
    }
    Ok(il)
}

fn validate_sidecar_gguf(g: &Gguf, trunk: &TrunkMtpSpec) -> Result<SidecarMtpLayout> {
    g.reject_hadamard_folded_weights()?;
    let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("<missing>");
    if arch != "nemochonk" { return Err(mismatch("arch", "nemochonk", arch)); }
    if let Some(n) = g.usize_key("nemochonk.nextn_predict_layers")? && n > 1 {
        return Err(Error::Format(format!("nemochonk: unsupported nextn_predict_layers {n} (expected 0 or 1)")));
    }
    let il = validate_sidecar_tensors(g)?;
    let p = |s: &str| format!("blk.{il}.{s}");
    check_opt_dim("d_model", trunk.d_model, g.usize_key("nemochonk.embedding_length")?)?;
    check_dim("d_model", trunk.d_model, g.need(&p("attn_norm.weight"))?.dims.first().copied().unwrap_or(0))?;
    let eh = g.need(&p("nextn.eh_proj.weight"))?;
    if eh.dims.len() != 2 || eh.dims[1] != trunk.d_model || eh.dims[0] != trunk.d_model.saturating_mul(2) {
        return Err(mismatch("d_model", trunk.d_model, eh.dims.get(1).copied().unwrap_or(0)));
    }
    let sc_vocab = g.usize_key("nemochonk.vocab_size")?
        .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()));
    check_opt_dim("vocab_size", trunk.vocab_size, sc_vocab)?;
    check_opt_dim("num_kv_heads", trunk.num_kv_heads, block_usize_key(g, "nemochonk.attention.head_count_kv", il)?)?;
    check_opt_dim("head_dim", trunk.head_dim, g.usize_key("nemochonk.attention.key_length")?)?;
    check_opt_dim("head_dim", trunk.head_dim, g.usize_key("nemochonk.attention.value_length")?)?;
    check_opt_dim("num_heads", trunk.num_heads, block_usize_key(g, "nemochonk.attention.head_count", il)?)?;
    let k_out = g.need(&p("attn_k.weight"))?.dims.get(1).copied().unwrap_or(0);
    if k_out != trunk.num_kv_heads.saturating_mul(trunk.head_dim) {
        return Err(if trunk.head_dim > 0 && k_out.is_multiple_of(trunk.head_dim) {
            mismatch("num_kv_heads", trunk.num_kv_heads, k_out / trunk.head_dim)
        } else {
            mismatch("head_dim", trunk.head_dim, k_out / trunk.num_kv_heads.max(1))
        });
    }
    let q_out = g.need(&p("attn_q.weight"))?.dims.get(1).copied().unwrap_or(0);
    if q_out != trunk.num_heads.saturating_mul(trunk.head_dim) {
        return Err(if trunk.num_heads > 0 && q_out.is_multiple_of(trunk.num_heads) {
            mismatch("head_dim", trunk.head_dim, q_out / trunk.num_heads)
        } else {
            mismatch("num_heads", trunk.num_heads, q_out / trunk.head_dim.max(1))
        });
    }
    check_opt_dim("dsa_num_heads", trunk.dsa_num_heads, g.usize_key("nemochonk.attention.indexer.head_count")?)?;
    check_dim("dsa_num_heads", trunk.dsa_num_heads, g.need(&p("indexer.proj.weight"))?.dims.get(1).copied().unwrap_or(0))?;
    check_opt_dim("dsa_head_dim", trunk.dsa_head_dim, g.usize_key("nemochonk.attention.indexer.key_length")?)?;
    check_dim("dsa_head_dim", trunk.dsa_head_dim, g.need(&p("indexer.attn_k.weight"))?.dims.get(1).copied().unwrap_or(0))?;
    check_opt_dim("dsa_top_k", trunk.dsa_top_k, g.usize_key("nemochonk.attention.indexer.top_k")?)?;
    if let Some(sp) = g.get("nemochonk.router_bias_space").and_then(Value::as_str) && sp != "score" {
        return Err(Error::Format(format!("nemochonk: router_bias_space {sp:?} unsupported; only \"score\" is implemented")));
    }
    if let Some(gf) = g.usize_key("nemochonk.expert_gating_func")? && gf != 2 {
        return Err(Error::Format(format!("nemochonk: unsupported expert_gating_func {gf} (expected 2 / SIGMOID)")));
    }
    if let Some(sh) = g.usize_key("nemochonk.expert_shared_count")? && sh != 1 {
        return Err(Error::Format(format!("nemochonk: expert_shared_count {sh} unsupported (expected 1)")));
    }
    if block_usize_key(g, "nemochonk.feed_forward_length", il)?.is_some_and(|ff| ff > 0) {
        return Err(Error::Format(format!("nemochonk: MTP block {il} must be Sparse-MQA + MoE")));
    }
    let mtp_experts = resolve_mtp_experts(g, il)?;
    let up = g.need(&p("ffn_up_exps.weight"))?;
    let (latent_dim, ff_exp) = (up.dims[0], up.dims[1]);
    check_dim("moe_latent_size", trunk.latent_size, latent_dim)?;
    if ff_exp == 0 || block_usize_key(g, "nemochonk.expert_feed_forward_length", il)?.is_some_and(|m| m != ff_exp) {
        return Err(Error::Format(format!("nemochonk: MTP block {il} must be Sparse-MQA + MoE")));
    }
    let mtp_used = block_usize_key(g, "nemochonk.expert_used_count", il)?.unwrap_or(trunk.num_experts_per_tok);
    if mtp_used == 0 || mtp_used > mtp_experts {
        return Err(Error::Format(format!("nemochonk: MTP block {il} expert_used_count {mtp_used} must be in 1..={mtp_experts}")));
    }
    Ok(SidecarMtpLayout { il, ff_exp, mtp_experts, mtp_used })
}

pub(crate) fn precheck_gguf(trunk_path: &Path, sidecar_path: &Path) -> Result<()> {
    let is_gguf = trunk_path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if trunk_path.is_dir() || !is_gguf {
        return Err(Error::InvalidArgument(MTP_MODEL_ONLY_NEMOCHONK_ERR.into()));
    }
    let trunk = match Gguf::open_header_only(trunk_path, Device::Cpu) {
        Ok(g) => g,
        Err(Error::Format(_)) => return Err(Error::InvalidArgument(MTP_MODEL_ONLY_NEMOCHONK_ERR.into())),
        Err(e) => return Err(e),
    };
    if trunk.get("general.architecture").and_then(Value::as_str) != Some("nemochonk") {
        return Err(Error::InvalidArgument(MTP_MODEL_ONLY_NEMOCHONK_ERR.into()));
    }
    if let Some(n) = inline_mtp_block_index(&trunk)? {
        return Err(dual_mtp_err(n));
    }
    let trunk_spec = trunk_spec_from_gguf(&trunk)?;
    let sidecar = Gguf::open_header_only(sidecar_path, Device::Cpu)?;
    validate_sidecar_gguf(&sidecar, &trunk_spec)?;
    Ok(())
}

pub(crate) fn attach_gguf(model: &mut LlamaModel, sidecar_path: &Path) -> Result<()> {
    let (trunk_spec, nc_cfg) = {
        let Some(nc) = model.nemochonk.as_deref() else {
            return Err(Error::InvalidArgument(MTP_MODEL_ONLY_NEMOCHONK_ERR.into()));
        };
        if nc.mtp.is_some() {
            return Err(dual_mtp_err(model.config.num_layers));
        }
        (TrunkMtpSpec {
            d_model: model.config.hidden_size, vocab_size: model.config.vocab_size,
            num_heads: model.config.num_heads, num_kv_heads: model.config.num_kv_heads, head_dim: model.config.head_dim,
            dsa_num_heads: nc.config.dsa.num_heads, dsa_head_dim: nc.config.dsa.head_dim, dsa_top_k: nc.config.dsa.top_k,
            latent_size: nc.config.moe.latent_size, num_experts_per_tok: nc.config.moe.num_experts_per_tok,
        }, nc.config.clone())
    };
    let g = Gguf::open(sidecar_path, model.device)?;
    let layout = validate_sidecar_gguf(&g, &trunk_spec)?;
    let head = load_external_mtp_block(&g, layout.il, &model.config, &nc_cfg, layout.ff_exp, layout.mtp_experts, layout.mtp_used)?;
    if let Some(nc) = model.nemochonk.as_deref_mut() {
        nc.mtp = Some(Box::new(head));
    }
    Ok(())
}
