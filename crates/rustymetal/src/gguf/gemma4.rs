//! Gemma 4 (`general.architecture = "gemma4"`) GGUF metadata parser and model loader
//! (`docs/FP_CONTRACT_GEMMA4.md`), supporting both dense (`31B-it`) and parallel Dense + 128E MoE
//! (`26B-A4B-it`) checkpoints.

use super::config::{GgufLoadOptions, ModelConfig, md_err};
use super::{GgmlType, Gguf, SUPPORTED_QUANT};
use crate::gemma4::{
    Gemma4Config, Gemma4Extra, Gemma4LayerExtra, Gemma4LayerPle, Gemma4MoeBranch, Gemma4Ple,
    resolve_gemma4_layer_topology,
};
use crate::moe::Experts;
use crate::nn::{
    Attention, Block, Embedding, FeedForward, LayerAttnLayout, Linear, LlamaModel, Mixer, Mlp,
    Projections, RmsNorm,
};
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};

fn is_gemma4_ple_gguf_tensor(gguf: &str) -> bool {
    matches!(gguf, "per_layer_token_embd.weight" | "per_layer_model_proj.weight" | "per_layer_proj_norm.weight")
        || gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')).is_some_and(|(_, rest)| matches!(rest, "inp_gate.weight" | "proj.weight" | "post_norm.weight"))
}

fn is_allowed_gemma4_ple_ggml_type(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::Q6_K | GgmlType::Q5_K | GgmlType::Q4_K)
}

fn is_known_gemma4_tensor(gguf: &str, layers: usize, mtp_layers: usize) -> bool {
    if matches!(
        gguf,
        "token_embd.weight" | "output_norm.weight" | "output.weight" | "rope_freqs.weight"
            | "per_layer_token_embd.weight" | "per_layer_model_proj.weight" | "per_layer_proj_norm.weight"
    ) {
        return true;
    }
    let Some((l, rest)) = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) else { return false };
    let Ok(i) = l.parse::<usize>() else { return false };
    if l != i.to_string() { return false; }
    if i >= layers { return mtp_layers > 0 && i < layers + mtp_layers; }
    matches!(
        rest,
        "attn_norm.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
            | "attn_q_norm.weight" | "attn_k_norm.weight" | "post_attention_norm.weight" | "rope_freqs.weight"
            | "layer_output_scale.weight" | "inp_gate.weight" | "proj.weight" | "post_norm.weight"
            | "ffn_norm.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" | "post_ffw_norm.weight"
            | "ffn_gate_inp.weight" | "ffn_gate_inp.scale" | "ffn_gate_up_exps.weight" | "ffn_gate_exps.weight"
            | "ffn_up_exps.weight" | "ffn_down_exps.weight" | "ffn_down_exps.scale"
            | "pre_ffw_norm_2.weight" | "post_ffw_norm_1.weight" | "post_ffw_norm_2.weight"
    )
}

impl Gguf {
    pub(super) fn gemma4_ffn_lengths(&self, arch: &str, num_layers: usize) -> Result<Vec<usize>> {
        let key = format!("{arch}.feed_forward_length");
        let list = match self.get(&key) {
            None => return Err(md_err(format!("missing {key}"))),
            Some(v) if v.as_array().is_some() => {
                let raw = v
                    .as_array()
                    .and_then(|a| a.to_u64s())
                    .ok_or_else(|| md_err(format!("{key} must be a non-negative integer array")))?;
                if raw.len() != num_layers {
                    return Err(Error::Format(format!("GGUF metadata: {key} has {} entries, need {num_layers}", raw.len())));
                }
                raw.iter()
                    .map(|&x| usize::try_from(x).map_err(|_| md_err(format!("{key} overflow"))))
                    .collect::<Result<Vec<_>>>()?
            }
            Some(_) => {
                let f = self.usize_key(&key)?.unwrap_or(0);
                vec![f; num_layers]
            }
        };
        for (i, &w) in list.iter().enumerate() {
            if w == 0 {
                return Err(Error::Format(format!(
                    "GGUF metadata: gemma4.feed_forward_length entry {i} must be > 0"
                )));
            }
        }
        Ok(list)
    }

    pub(super) fn gemma4_kv_heads(
        &self,
        arch: &str,
        num_layers: usize,
        num_heads: usize,
        shared_kv_layers: usize,
    ) -> Result<Vec<usize>> {
        let key = format!("{arch}.attention.head_count_kv");
        let list = match self.get(&key) {
            None => vec![num_heads; num_layers],
            Some(v) if v.as_array().is_some() => {
                let raw = v
                    .as_array()
                    .and_then(|a| a.to_u64s())
                    .ok_or_else(|| md_err(format!("{key} must be a non-negative integer array")))?;
                if raw.len() < num_layers {
                    return Err(md_err(format!("{key} has {} entries, need {num_layers}", raw.len())));
                }
                raw[..num_layers]
                    .iter()
                    .map(|&x| usize::try_from(x).map_err(|_| md_err(format!("{key} overflow"))))
                    .collect::<Result<Vec<_>>>()?
            }
            Some(v) => {
                let hkv = v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| md_err(format!("{key} must be a non-negative integer or array")))?;
                vec![hkv; num_layers]
            }
        };
        let first_kv_shared = num_layers - shared_kv_layers;
        for (i, &hkv) in list.iter().enumerate() {
            if i < first_kv_shared {
                if hkv == 0 || !num_heads.is_multiple_of(hkv) {
                    return Err(md_err(format!("attention.head_count_kv entry {hkv} must be positive and divide head_count {num_heads}")));
                }
            } else if hkv > 0 && !num_heads.is_multiple_of(hkv) {
                return Err(md_err(format!("attention.head_count_kv entry {hkv} must divide head_count {num_heads}")));
            }
        }
        Ok(list)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemma4_config(
        &self,
        arch: &str,
        num_layers: usize,
        _num_heads: usize,
        head_dim_global: usize,
        mut num_kv_heads_per_layer: Vec<usize>,
        rope_theta: f64,
        vocab_size: usize,
        ffn_inter: &[usize],
    ) -> Result<Gemma4Config> {
        let k = |s: &str| format!("{arch}.{s}");
        let num_kv_shared_layers = self.usize_key(&k("attention.shared_kv_layers"))?.unwrap_or(0);
        if num_kv_shared_layers >= num_layers {
            return Err(Error::Format(format!(
                "Gemma 4 topology: num_kv_shared_layers ({num_kv_shared_layers}) must be < num_hidden_layers ({num_layers})"
            )));
        }
        let first_kv_shared = num_layers - num_kv_shared_layers;
        let hidden_size_per_layer_input = self.usize_key(&k("embedding_length_per_layer_input"))?.unwrap_or(0);
        let vocab_size_per_layer_input = if hidden_size_per_layer_input > 0 {
            if let Some(v) = self.usize_key(&k("vocab_size_per_layer_input"))? {
                v
            } else if let Some(t) = self.info("per_layer_token_embd.weight") {
                t.dims.get(1).copied().unwrap_or(0)
            } else {
                vocab_size
            }
        } else {
            0
        };
        let sliding_window = self
            .usize_key(&k("attention.sliding_window"))?
            .ok_or_else(|| md_err(format!("missing {}", k("attention.sliding_window"))))?;
        let is_swa = match self.get(&k("attention.sliding_window_pattern")) {
            Some(v) if v.as_array().is_some() => {
                let bs = v
                    .as_array()
                    .and_then(|a| a.as_bools())
                    .ok_or_else(|| md_err(format!("{} must be a boolean array or integer period", k("attention.sliding_window_pattern"))))?;
                if bs.len() < num_layers {
                    return Err(md_err(format!("{} has {} entries, need {num_layers}", k("attention.sliding_window_pattern"), bs.len())));
                }
                bs[..num_layers].to_vec()
            }
            Some(v) => {
                let p = v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| md_err(format!("{} must be a boolean array or non-negative integer", k("attention.sliding_window_pattern"))))?;
                reference::muse::swa_pattern_from_period(num_layers, p)
            }
            None => reference::muse::swa_pattern_from_period(num_layers, 6),
        };
        if is_swa.iter().any(|&s| s) && sliding_window == 0 {
            return Err(md_err(format!("{} must be >= 1 when SWA layers are active", k("attention.sliding_window"))));
        }
        let head_dim_swa = self.usize_key(&k("attention.key_length_swa"))?.unwrap_or(head_dim_global);
        if head_dim_swa == 0 || head_dim_swa > 512 || head_dim_global > 512 || !head_dim_swa.is_multiple_of(2) || !head_dim_global.is_multiple_of(2) {
            return Err(md_err("Gemma 4 key_length and key_length_swa must be positive, even, and <= 512"));
        }
        if let Some(vswa) = self.usize_key(&k("attention.value_length_swa"))?
            && vswa != head_dim_swa
        {
            return Err(Error::Unsupported(format!("Gemma 4 value_length_swa {vswa} != key_length_swa {head_dim_swa}")));
        }
        if let Some(rd) = self.usize_key(&k("rope.dimension_count"))?
            && rd != head_dim_global
        {
            return Err(Error::Unsupported(format!("Gemma 4 partial global RoPE ({rd} of {head_dim_global})")));
        }
        if let Some(rd_swa) = self.usize_key(&k("rope.dimension_count_swa"))?
            && rd_swa != head_dim_swa
        {
            return Err(Error::Unsupported(format!("Gemma 4 partial SWA RoPE ({rd_swa} of {head_dim_swa})")));
        }
        let rope_freq_base_swa = self.f64_key(&k("rope.freq_base_swa"))?.unwrap_or(10_000.0);
        if !(rope_freq_base_swa.is_finite() && rope_freq_base_swa > 0.0 && rope_theta.is_finite() && rope_theta > 0.0) {
            return Err(md_err("Gemma 4 RoPE freq_base and freq_base_swa must be finite and > 0"));
        }
        let final_logit_softcapping = match self.f64_key(&k("final_logit_softcapping"))? {
            None => 0.0,
            Some(c) if c.is_finite() && c >= 0.0 => c as f32,
            Some(c) => return Err(md_err(format!("{} ({c}) must be finite and >= 0", k("final_logit_softcapping")))),
        };
        let num_experts = self.usize_key(&k("expert_count"))?.unwrap_or(0);
        let (num_experts_per_tok, expert_intermediate_size) = if num_experts > 0 {
            let k_used = self
                .usize_key(&k("expert_used_count"))?
                .filter(|&u| u > 0 && u <= num_experts)
                .ok_or_else(|| md_err(format!("invalid or missing {} for {num_experts} experts", k("expert_used_count"))))?;
            let eff = self
                .uniform_usize_key(&k("expert_feed_forward_length"), Some(num_layers))?
                .filter(|&f| f > 0)
                .ok_or_else(|| md_err(format!("missing or zero {}", k("expert_feed_forward_length"))))?;
            (k_used, eff)
        } else {
            (0, 0)
        };
        let base_inter = ffn_inter.first().copied().unwrap_or(0);
        let use_double_wide_mlp = if ffn_inter.is_empty() || ffn_inter.iter().all(|&w| w == base_inter) {
            false
        } else {
            let inter2 = base_inter
                .checked_mul(2)
                .ok_or_else(|| Error::Format(format!("Gemma 4 double-wide intermediate_size {base_inter} * 2 overflows")))?;
            if num_kv_shared_layers == 0
                || !ffn_inter[..first_kv_shared].iter().all(|&w| w == base_inter)
                || !ffn_inter[first_kv_shared..].iter().all(|&w| w == inter2)
            {
                return Err(Error::Unsupported(format!(
                    "Gemma 4 gemma4.feed_forward_length per-layer widths are not supported (expected uniform scalar or 2*{base_inter} on layers >= {first_kv_shared})"
                )));
            }
            true
        };
        let mut cfg = Gemma4Config {
            sliding_window,
            is_swa,
            head_dim_global,
            head_dim_swa,
            num_kv_heads_per_layer: num_kv_heads_per_layer.clone(),
            rope_freq_base_global: rope_theta,
            rope_freq_base_swa,
            final_logit_softcapping,
            num_experts,
            num_experts_per_tok,
            expert_intermediate_size,
            hidden_size_per_layer_input,
            vocab_size_per_layer_input,
            num_kv_shared_layers,
            use_double_wide_mlp,
        };
        let topo = resolve_gemma4_layer_topology(&cfg, num_layers, base_inter, ffn_inter)?;
        for i in first_kv_shared..num_layers {
            if num_kv_heads_per_layer[i] == 0 {
                num_kv_heads_per_layer[i] = num_kv_heads_per_layer[topo.kv_slot[i]];
            }
        }
        cfg.num_kv_heads_per_layer = num_kv_heads_per_layer;
        Ok(cfg)
    }

    pub(super) fn load_gemma4_model(
        &self,
        mc: &ModelConfig,
        opts: GgufLoadOptions,
        moe_store: Option<&std::sync::Arc<crate::moe_store::MoeOffloadStore>>,
    ) -> Result<LlamaModel> {
        let g4 = mc.gemma4.as_ref().ok_or_else(|| Error::Internal("missing Gemma4Config".into()))?.clone();
        let mut c = mc.config.clone();
        let ffn_inter = self.gemma4_ffn_lengths("gemma4", c.num_layers)?;
        let topology = resolve_gemma4_layer_topology(&g4, c.num_layers, c.intermediate_size, &ffn_inter)?;
        let d_ple = g4.hidden_size_per_layer_input;
        for t in self.tensors() {
            if t.name.ends_with(".attn_qkv.weight") {
                return Err(Error::Unsupported(format!(
                    "Gemma 4 fused tensor {:?} is not supported (expected separate attn_q / attn_k / attn_v)",
                    t.name
                )));
            }
            if !is_known_gemma4_tensor(&t.name, c.num_layers, mc.mtp_layers) {
                return Err(Error::Unsupported(format!("GGUF tensor {:?} has no counterpart in Gemma 4", t.name)));
            }
            if d_ple == 0 && is_gemma4_ple_gguf_tensor(&t.name) {
                return Err(Error::Format(format!(
                    "Gemma 4 PLE tensor {:?} present without hidden_size_per_layer_input > 0",
                    t.name
                )));
            }
        }
        if d_ple > 0 {
            let check_ple = |req: &str| -> Result<()> {
                let ti = self.info(req).ok_or_else(|| {
                    Error::Format(format!("Gemma 4 hidden_size_per_layer_input = {d_ple} but tensor {req:?} is missing"))
                })?;
                if !is_allowed_gemma4_ple_ggml_type(ti.ty) {
                    return Err(Error::Unsupported(format!(
                        "{req}: Gemma 4 PLE weights must be F32, F16, BF16, Q8_0, Q6_K, Q5_K or Q4_K, got {}",
                        ti.ty.name()
                    )));
                }
                Ok(())
            };
            for stem in ["per_layer_token_embd.weight", "per_layer_model_proj.weight", "per_layer_proj_norm.weight"] {
                check_ple(stem)?;
            }
            for i in 0..c.num_layers {
                for stem in ["inp_gate.weight", "proj.weight", "post_norm.weight"] {
                    check_ple(&format!("blk.{i}.{stem}"))?;
                }
            }
        }
        let embd_info = self.need("token_embd.weight")?;
        let act = if opts.f32_residual { Dtype::F32 } else { embd_info.ty.dtype().unwrap_or(Dtype::F32) };
        let has_quant = self.tensors().iter().any(|t| t.ty.dtype().is_none());

        let mut detach_list: Vec<Array> = Vec::new();
        let load_linear = |name: &str, out_dim: usize, in_dim: usize, keep_f32: bool, detach: &mut Vec<Array>| -> Result<Linear> {
            let t = self.need(name)?;
            if t.shape() != [out_dim, in_dim] {
                return Err(Error::Format(format!("{name}: expected shape [{out_dim}, {in_dim}], got {:?}", t.shape())));
            }
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                Ok(Linear::Gguf { w: self.gguf_weight(name, fmt, &[out_dim, in_dim])?, bias: None })
            } else {
                let mut a = self.array(name)?;
                if keep_f32 {
                    a = a.try_astype(Dtype::F32)?;
                } else if !opts.f32_residual {
                    a = a.try_astype(act)?;
                }
                // Mixed-quant GGUFs copy float tensors out of an unmapped file image; a mapped
                // tensor is already zero-copy and stays a view of its window.
                if has_quant && !self.is_mapped() {
                    a = a.try_copy()?;
                    detach.push(a.clone());
                }
                Ok(Linear::Dense { w: a, bias: None })
            }
        };
        let load_norm = |name: &str, dim: usize, detach: &mut Vec<Array>| -> Result<RmsNorm> {
            let t = self.need(name)?;
            if t.shape() != [dim] || t.ty.dtype().is_none() {
                return Err(Error::Format(format!("{name}: expected 1-D float [{dim}], got {:?} {}", t.shape(), t.ty.name())));
            }
            let mut w = self.array(name)?;
            if opts.f32_residual || (w.dtype() != act && w.dtype() != Dtype::F32) {
                w = w.try_astype(Dtype::F32)?;
            }
            if has_quant && !self.is_mapped() {
                w = w.try_copy()?;
                detach.push(w.clone());
            }
            Ok(RmsNorm { weight: w, eps: c.rms_norm_eps, zc_raw: None })
        };
        let load_f32_1d = |name: &str, dim: usize, detach: &mut Vec<Array>| -> Result<Array> {
            let t = self.need(name)?;
            if t.shape() != [dim] || t.ty.dtype().is_none() {
                return Err(Error::Format(format!("{name}: expected 1-D float [{dim}], got {:?} {}", t.shape(), t.ty.name())));
            }
            let mut a = self.array(name)?.try_astype(Dtype::F32)?;
            if has_quant && !self.is_mapped() {
                a = a.try_copy()?;
                detach.push(a.clone());
            }
            Ok(a)
        };
        let load_experts_3d = |name: &str, e: usize, out_dim: usize, in_dim: usize, detach: &mut Vec<Array>| -> Result<Experts> {
            let t = self.need(name)?;
            if t.shape() != [e, out_dim, in_dim] {
                return Err(Error::Format(format!("{name}: expected [{e}, {out_dim}, {in_dim}], got {:?}", t.shape())));
            }
            if let Some(h) = moe_store.and_then(|s| crate::moe_store::handle_for_gguf_tensor(s, name)) {
                return Ok(Experts::Offloaded(h));
            }
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                Ok(Experts::Gguf { w: self.gguf_weight(name, fmt, &[e, out_dim, in_dim])? })
            } else {
                let mut a = self.array(name)?;
                if !opts.f32_residual {
                    a = a.try_astype(act)?;
                }
                if has_quant && !self.is_mapped() {
                    a = a.try_copy()?;
                    detach.push(a.clone());
                }
                Ok(Experts::Dense { w: a })
            }
        };
        let load_split_gate_up = |name: &str, e: usize, im: usize, in_dim: usize, detach: &mut Vec<Array>| -> Result<(Experts, Experts)> {
            let t = self.need(name)?;
            if t.shape() != [e, 2 * im, in_dim] {
                return Err(Error::Format(format!("{name}: expected [{e}, {}, {in_dim}], got {:?}", 2 * im, t.shape())));
            }
            if let Some((g, u)) = moe_store.and_then(|s| crate::moe_store::split_gate_up_handles(s, name)) {
                return Ok((Experts::Offloaded(g), Experts::Offloaded(u)));
            }
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                // the file's own words, mapped: gate and up are row ranges of every expert of the one stack, used in place
                // (any other case, a copy or a repacked format, keeps the byte split into two independent weights below)
                if fmt.verbatim()
                    && let Some(stack) = self.mapped_weight(name, t.offset, t.offset + t.nbytes, fmt, &[e, 2 * im, in_dim])?
                {
                    let mut halves = stack.try_split_expert_rows(&[im, im])?.into_iter();
                    let (Some(gw), Some(uw)) = (halves.next(), halves.next()) else {
                        return Err(Error::Internal(format!("{name}: split into fewer than two halves")));
                    };
                    return Ok((Experts::Gguf { w: gw }, Experts::Gguf { w: uw }));
                }
                let total_rows = e.checked_mul(2 * im).filter(|&r| r > 0).ok_or_else(|| Error::Format(format!("{name}: empty rows")))?;
                if !t.nbytes.is_multiple_of(total_rows) {
                    return Err(Error::Format(format!("{name}: {} bytes not divisible by {total_rows} rows", t.nbytes)));
                }
                let row_bytes = t.nbytes / total_rows;
                self.refuse_tensor_scale(name)?;
                let half_bytes = im * row_bytes;
                let exp_bytes = 2 * half_bytes;
                let raw = self.tensor_slice(name, t.offset, t.offset + t.nbytes)?;
                let mut g_raw = Vec::with_capacity(e * half_bytes);
                let mut u_raw = Vec::with_capacity(e * half_bytes);
                for ex in 0..e {
                    let base = ex * exp_bytes;
                    g_raw.extend_from_slice(&raw[base..base + half_bytes]);
                    u_raw.extend_from_slice(&raw[base + half_bytes..base + exp_bytes]);
                }
                let gw = GgufWeight::from_blocks(&g_raw, fmt, &[e, im, in_dim], self.device)?;
                let uw = GgufWeight::from_blocks(&u_raw, fmt, &[e, im, in_dim], self.device)?;
                self.release_tensor_bytes(name, t.offset, t.offset + t.nbytes)?;
                Ok((Experts::Gguf { w: gw }, Experts::Gguf { w: uw }))
            } else {
                let mut a = self.array(name)?;
                if !opts.f32_residual {
                    a = a.try_astype(act)?;
                }
                // A mapped tensor kept at its stored dtype stays in the file window: gate and up
                // are zero-copy strided views of the one `[E, 2I, D]` mapping (`GatherMatmul`
                // forward + VJP accept arbitrary 3-D strides). Unmapped tensors are copied once.
                if a.is_mapped_weight() {
                    let g = a.try_slice(1, 0, im)?;
                    let u = a.try_slice(1, im, 2 * im)?;
                    return Ok((Experts::Dense { w: g }, Experts::Dense { w: u }));
                }
                let g = a.try_slice(1, 0, im)?.try_contiguous()?;
                let u = a.try_slice(1, im, 2 * im)?.try_contiguous()?;
                detach.push(g.clone());
                detach.push(u.clone());
                Ok((Experts::Dense { w: g }, Experts::Dense { w: u }))
            }
        };

        let read_rf = |name: &str| -> Result<Option<Vec<f32>>> {
            let Some(rt) = self.info(name) else { return Ok(None) };
            let want = g4.head_dim_global / 2;
            if rt.ty != GgmlType::F32 || rt.shape() != [want] {
                return Err(Error::Format(format!("{name} must be F32 [{want}], got {:?} {}", rt.shape(), rt.ty.name())));
            }
            Ok(Some(self.array(name)?.to_vec()?))
        };
        let mut rope_freqs_global = read_rf("rope_freqs.weight")?;
        for (i, &is_swa) in g4.is_swa[..c.num_layers].iter().enumerate() {
            if let Some(v) = read_rf(&format!("blk.{i}.rope_freqs.weight"))? {
                if is_swa {
                    return Err(Error::Unsupported(format!("blk.{i}.rope_freqs.weight on SWA layer is not supported")));
                }
                match &rope_freqs_global {
                    None => rope_freqs_global = Some(v),
                    Some(prev) if prev.iter().zip(&v).all(|(a, b)| a.to_bits() == b.to_bits()) => {}
                    Some(_) => return Err(Error::Unsupported(format!("blk.{i}.rope_freqs.weight differs from earlier global RoPE factors"))),
                }
            }
        }

        let embed_lin = load_linear("token_embd.weight", c.vocab_size, c.hidden_size, false, &mut detach_list)?;
        let output_norm = load_norm("output_norm.weight", c.hidden_size, &mut detach_list)?;
        let lm_head = if self.info("output.weight").is_some() {
            Some(load_linear("output.weight", c.vocab_size, c.hidden_size, false, &mut detach_list)?)
        } else {
            None
        };

        let ple_model = if d_ple > 0 {
            let total_ple = c.num_layers * d_ple;
            let tbl_name = "per_layer_token_embd.weight";
            let (ti, img) = self.lookup(tbl_name)?;
            if ti.shape() != [g4.vocab_size_per_layer_input, total_ple] {
                return Err(Error::Format(format!(
                    "{tbl_name}: expected shape [{}, {total_ple}], got {:?}",
                    g4.vocab_size_per_layer_input,
                    ti.shape()
                )));
            }
            let (_, path, _) = self.tensor_file_offset(tbl_name)?;
            let table = crate::ple::PleTable::from_file_image(
                path,
                img,
                ti.offset,
                g4.vocab_size_per_layer_input,
                total_ple,
                ti.ty,
                None,
                crate::filemap::prefetch_weight_files(),
            )?;
            let model_projection = load_linear("per_layer_model_proj.weight", total_ple, c.hidden_size, false, &mut detach_list)?;
            let projection_norm = load_norm("per_layer_proj_norm.weight", d_ple, &mut detach_list)?;
            let (s_p, s_ctx, s_comb) = Gemma4Ple::scales(d_ple, c.hidden_size);
            Some(Gemma4Ple { dim: d_ple, table, model_projection, projection_norm, s_p, s_ctx, s_comb })
        } else {
            None
        };

        let first_kv_shared = topology.cache_layers;
        let mut global_donor_has_v: Option<bool> = None;
        let mut blocks = Vec::with_capacity(c.num_layers);
        let mut extra_layers = Vec::with_capacity(c.num_layers);
        let mut la_layouts = Vec::with_capacity(c.num_layers);

        for i in 0..c.num_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let hd = if g4.is_swa[i] { g4.head_dim_swa } else { g4.head_dim_global };
            let hkv = g4.num_kv_heads_per_layer[i];
            let is_shared = i >= first_kv_shared;
            let attn_norm = load_norm(&p("attn_norm.weight"), c.hidden_size, &mut detach_list)?;
            let q = load_linear(&p("attn_q.weight"), c.num_heads * hd, c.hidden_size, false, &mut detach_list)?;
            let (qkv, k_norm, has_v_proj) = if is_shared {
                (Projections::new(vec![q])?, None, false)
            } else {
                let k = load_linear(&p("attn_k.weight"), hkv * hd, c.hidden_size, false, &mut detach_list)?;
                let v_present = self.info(&p("attn_v.weight")).is_some();
                if g4.is_swa[i] {
                    if !v_present {
                        return Err(Error::Format(format!(
                            "Gemma 4 GGUF: SWA donor layer {i} is missing required blk.{i}.attn_v.weight"
                        )));
                    }
                } else {
                    match global_donor_has_v {
                        None => global_donor_has_v = Some(v_present),
                        Some(prev) if prev == v_present => {}
                        Some(_) => {
                            return Err(Error::Format(format!(
                                "Gemma 4 GGUF: inconsistent blk.{i}.attn_v.weight across global donor layers"
                            )));
                        }
                    }
                }
                let qkv_parts = if v_present {
                    let v = load_linear(&p("attn_v.weight"), hkv * hd, c.hidden_size, false, &mut detach_list)?;
                    vec![q, k, v]
                } else {
                    vec![q, k]
                };
                (Projections::new(qkv_parts)?, Some(load_norm(&p("attn_k_norm.weight"), hd, &mut detach_list)?), v_present)
            };
            let o = load_linear(&p("attn_output.weight"), c.hidden_size, c.num_heads * hd, false, &mut detach_list)?;
            let q_norm = Some(load_norm(&p("attn_q_norm.weight"), hd, &mut detach_list)?);
            let post_attn_norm = load_norm(&p("post_attention_norm.weight"), c.hidden_size, &mut detach_list)?;

            let inter_i = topology.mlp_intermediate[i];
            let ffn_norm = load_norm(&p("ffn_norm.weight"), c.hidden_size, &mut detach_list)?;
            let fg = load_linear(&p("ffn_gate.weight"), inter_i, c.hidden_size, false, &mut detach_list)?;
            let fu = load_linear(&p("ffn_up.weight"), inter_i, c.hidden_size, false, &mut detach_list)?;
            let fd = load_linear(&p("ffn_down.weight"), c.hidden_size, inter_i, false, &mut detach_list)?;
            let post_ffn_norm = load_norm(&p("post_ffw_norm.weight"), c.hidden_size, &mut detach_list)?;
            let layer_ple = if d_ple > 0 {
                Some(Gemma4LayerPle {
                    input_gate: load_linear(&p("inp_gate.weight"), d_ple, c.hidden_size, false, &mut detach_list)?,
                    projection: load_linear(&p("proj.weight"), c.hidden_size, d_ple, false, &mut detach_list)?,
                    post_norm: load_norm(&p("post_norm.weight"), c.hidden_size, &mut detach_list)?,
                })
            } else {
                None
            };

            let layer_output_scale = if self.info(&p("layer_output_scale.weight")).is_some() {
                Some(load_f32_1d(&p("layer_output_scale.weight"), 1, &mut detach_list)?)
            } else {
                None
            };

            let moe = if self.info(&p("ffn_gate_inp.weight")).is_some() {
                let (e, eff) = (g4.num_experts, g4.expert_intermediate_size);
                if e == 0 {
                    return Err(Error::Format(format!("blk.{i}.ffn_gate_inp.weight present without {0}.expert_count", "gemma4")));
                }
                let router = load_linear(&p("ffn_gate_inp.weight"), e, c.hidden_size, true, &mut detach_list)?;
                let router_scale = load_f32_1d(&p("ffn_gate_inp.scale"), c.hidden_size, &mut detach_list)?;
                let (gate_exps, up_exps) = if self.info(&p("ffn_gate_up_exps.weight")).is_some() {
                    load_split_gate_up(&p("ffn_gate_up_exps.weight"), e, eff, c.hidden_size, &mut detach_list)?
                } else {
                    (
                        load_experts_3d(&p("ffn_gate_exps.weight"), e, eff, c.hidden_size, &mut detach_list)?,
                        load_experts_3d(&p("ffn_up_exps.weight"), e, eff, c.hidden_size, &mut detach_list)?,
                    )
                };
                // Gemma 4's own `ffn_down_exps.scale` (per expert) is applied by the model: an NVFP4 weight scale of the same
                // name would be applied twice
                if self.info(&p("ffn_down_exps.weight")).is_some_and(|t| t.ty == super::GgmlType::NVFP4) {
                    return Err(Error::Unsupported("Gemma 4 ffn_down_exps in NVFP4: its .scale tensor is the model's own down-projection scale".into()));
                }
                let down_exps = load_experts_3d(&p("ffn_down_exps.weight"), e, c.hidden_size, eff, &mut detach_list)?;
                let (down_exps_scale, down_exps_scale_src_dtype) = match self.info(&p("ffn_down_exps.scale")) {
                    Some(info) => (
                        Some(load_f32_1d(&p("ffn_down_exps.scale"), e, &mut detach_list)?),
                        match info.ty { super::GgmlType::BF16 => Dtype::BF16, super::GgmlType::F16 => Dtype::F16, _ => Dtype::F32 },
                    ),
                    None => (None, Dtype::F32),
                };
                let pre_ffw_norm_2 = load_norm(&p("pre_ffw_norm_2.weight"), c.hidden_size, &mut detach_list)?;
                let post_ffw_norm_1 = load_norm(&p("post_ffw_norm_1.weight"), c.hidden_size, &mut detach_list)?;
                let post_ffw_norm_2 = load_norm(&p("post_ffw_norm_2.weight"), c.hidden_size, &mut detach_list)?;
                Some(Gemma4MoeBranch {
                    router, router_scale, gate_exps, up_exps, down_exps,
                    down_exps_scale, down_exps_scale_src_dtype,
                    pre_ffw_norm_2, post_ffw_norm_1, post_ffw_norm_2,
                })
            } else {
                None
            };

            blocks.push(Block {
                input_norm: attn_norm,
                mixer: Mixer::Attention(Attention { qkv, o, q_norm, k_norm, output_gate: false }),
                post_attn_norm: ffn_norm,
                mlp: FeedForward::Dense(Mlp { gate_up: Projections::new(vec![fg, fu])?, down: fd }),
            });
            extra_layers.push(Gemma4LayerExtra {
                head_dim: hd,
                num_kv_heads: hkv,
                has_v_proj,
                mlp_intermediate: inter_i,
                post_attn_norm,
                post_ffn_norm,
                layer_output_scale,
                moe,
                ple: layer_ple,
            });
            la_layouts.push(LayerAttnLayout {
                head_dim: hd,
                num_kv_heads: hkv,
                has_k_proj: !is_shared,
                has_v_proj,
                has_attn_gate: false,
                intermediate_size: (inter_i != c.intermediate_size).then_some(inter_i),
            });
        }

        if !detach_list.is_empty() {
            let refs: Vec<&Array> = detach_list.iter().collect();
            crate::eval(&refs)?;
        }
        c.layer_attn = Some(la_layouts);

        Ok(LlamaModel {
            config: c,
            embed: Embedding(embed_lin, opts.f32_residual),
            layers: blocks,
            norm: output_norm,
            lm_head,
            device: self.device,
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            install_in_progress: false,
            steer: None,
            decoder_prefix: String::from("model.language_model."),
            lm_head_prefix: String::from("language_model.lm_head"),
            qwen4: None, llama4: None, inkling2: None, muse: None,
            gemma4: Some(Box::new(Gemma4Extra {
                config: g4, topology, ple: ple_model, rope_freqs_global, layers: extra_layers,
            })),
            deepseek2: None, glm5: None, gpt_oss: None, nanbeige: None,
            nemotron_h: None, nemochonk: None, deepseek41: None, media: None,
            sampling_arch: None, source_dir: None,
            max_position_embeddings: None, pooling_type: None,
            w0_identity: None, wsp_mutated: false, wsp_patch_digest: None, wsp_edit_epoch: 0,
            f32_residual: opts.f32_residual,
            checkpoint_every: 0,
        })
    }
}
