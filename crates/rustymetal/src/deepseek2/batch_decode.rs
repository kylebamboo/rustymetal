//! Ragged `B > 1` decode / MTP verify for DeepSeek2 MLA.
//!
//! Row-local linears, norms, and the MoE block run once on `[1, M_tot, D]`. RoPE, query
//! temperature, and `mla_attend_mode` stay per slot at that slot's offset. The absorbed MLA
//! sequence matches [`super::forward_hidden`]'s exact / decode branch. The Fast `t >= 128`
//! non-absorbed prefill stays on the `B == 1` `forward` path (`forward_batch_tokens_inner`
//! short-circuits before this function). `capture_spec_steps` does not change the graph: MLA
//! has no recurrent snapshot.

use super::DeepSeek2Extra;
use crate::kvcache::KvCache;
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

struct Span {
    lo: usize,
    hi: usize,
    m: usize,
    off: usize,
    cos: Array,
    sin: Array,
    q_temp: Option<Array>,
}

fn concat(parts: &[Array], axis: isize) -> Result<Array> {
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, axis)
}

fn build_spans(
    model: &LlamaModel,
    ds: &DeepSeek2Extra,
    slot_tokens: &[&[u32]],
    caches: &[&mut KvCache],
) -> Result<(Vec<u32>, Vec<Span>)> {
    let b = slot_tokens.len();
    if b == 0 || b != caches.len() {
        return Err(Error::InvalidArgument(format!(
            "deepseek2 batch: slot_tokens ({b}) must be non-empty and match caches ({})",
            caches.len()
        )));
    }
    let c = &model.config;
    let dc = &ds.config;
    let n_layers = ds.layers.len();
    let dev = model.device;
    let mut flat = Vec::new();
    let mut spans = Vec::with_capacity(b);
    let mut cursor = 0usize;
    for (s, (&toks, ca)) in slot_tokens.iter().zip(caches.iter()).enumerate() {
        if toks.is_empty() {
            return Err(Error::InvalidArgument(format!("deepseek2 batch: slot[{s}] has 0 tokens")));
        }
        if ca.num_layers() != n_layers {
            return Err(Error::InvalidArgument(format!(
                "deepseek2 batch: cache[{s}] has {} layers, model has {n_layers}",
                ca.num_layers()
            )));
        }
        if ca.poisoned {
            return Err(Error::Unsupported("deepseek2 batch: KV cache is poisoned".into()));
        }
        let m = toks.len();
        let off = ca.len();
        let off32 = u32::try_from(off).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let end = (off + m) as u64;
        let (cos, sin) = crate::rope::scaled_tables(
            off32, m, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, end, dev,
        )?;
spans.push(Span { lo: cursor, hi: cursor + m, m, off, cos, sin, q_temp: None });
        flat.extend_from_slice(toks);
        cursor += m;
    }
    Ok((flat, spans))
}

fn selected_rows(x: &Array, spans: &[Span], flags: Option<&[bool]>) -> Result<(Array, usize)> {
    let m_tot = spans.last().map_or(0, |s| s.hi);
    let Some(flags) = flags else { return Ok((x.clone(), m_tot)) };
    if flags.len() != spans.len() {
        return Err(Error::InvalidArgument(format!(
            "deepseek2 batch: all_rows len {} != slots {}",
            flags.len(),
            spans.len()
        )));
    }
    if flags.iter().zip(spans).all(|(&all, sl)| all || sl.m == 1) {
        return Ok((x.clone(), m_tot));
    }
    let mut parts = Vec::with_capacity(spans.len());
    let mut n_rows = 0usize;
    for (&all, sl) in flags.iter().zip(spans) {
        if all || sl.m == 1 {
            parts.push(x.try_slice(1, sl.lo, sl.hi)?);
            n_rows += sl.m;
        } else {
            parts.push(x.try_slice(1, sl.hi - 1, sl.hi)?);
            n_rows += 1;
        }
    }
    Ok((concat(&parts, 1)?, n_rows))
}

#[allow(clippy::too_many_arguments)]
fn attend_slot(
    ca: &KvCache,
    layer_idx: usize,
    q_abs: &Array,
    q_pe: &Array,
    c_kv: &Array,
    k_pe: &Array,
    sl: &Span,
    traditional: bool,
    d_c: usize,
    scale: f32,
    fast: bool,
) -> Result<(Array, Array)> {
    let mut q_pe_s = q_pe.try_slice(2, sl.lo, sl.hi)?;
    q_pe_s = q_pe_s.try_rope(&sl.cos, &sl.sin, traditional)?;
    let mut q_lat = Array::try_concatenate(&[&q_abs.try_slice(2, sl.lo, sl.hi)?, &q_pe_s], 3)?;
    if let Some(tm) = &sl.q_temp {
        q_lat = q_lat.try_binary(tm, crate::BinaryOp::Mul)?;
    }
    let mut k_pe_s = k_pe.try_slice(2, sl.lo, sl.hi)?;
    k_pe_s = k_pe_s.try_rope(&sl.cos, &sl.sin, traditional)?;
    let z_new = Array::try_concatenate(&[&c_kv.try_slice(2, sl.lo, sl.hi)?, &k_pe_s], 3)?;
    let (o_lat, store) = ca.mla_attend_mode(layer_idx, &q_lat, &z_new, d_c, scale, fast)?;
    Ok((o_lat, store))
}

/// Batched absorbed MLA forward. Logits are `[N, vocab]` (`N = M_tot`, or one row per slot whose
/// `all_rows_per_slot` entry is false and whose span is longer than one token).
pub(crate) fn forward_batch_tokens_selected(
    model: &LlamaModel,
    ds: &DeepSeek2Extra,
    slot_tokens: &[&[u32]],
    caches: &mut [&mut KvCache],
    _capture_spec_steps: bool,
    all_rows_per_slot: Option<&[bool]>,
) -> Result<Array> {
    if model.steer.is_some() {
        return Err(Error::Unsupported(
            "batched DeepSeek2 decode does not apply residual steering".into(),
        ));
    }
    model.check_active_adapter()?;
    let c = &model.config;
    let dc = &ds.config;
    let dev = model.device;
    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;
    let h = dc.num_heads;
    let (d_nope, d_r, d_c, d_v) = (dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
    let (flat, mut spans) = build_spans(model, ds, slot_tokens, caches)?;
    let m_tot = flat.len();
    let emb = if model.media.is_some() {
        let mut parts = Vec::with_capacity(slot_tokens.len());
        for toks in slot_tokens {
            parts.push(crate::qwen4::mm::embed(model, toks, dev)?.try_reshape(&[1, toks.len(), c.hidden_size])?);
        }
        concat(&parts, 1)?
    } else {
        model.embed.forward(&flat, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?
    };
    // Rebuild q-temp in the activation dtype. The first build only validated spans.
    let dt = emb.dtype();
    for sl in &mut spans {
        sl.q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, sl.off, sl.m, dt, dev)?;
    }
    let mut x = emb;
    let n_layers = ds.layers.len();
    let mut new_mla: Vec<Vec<Option<Array>>> = (0..caches.len()).map(|_| Vec::with_capacity(n_layers)).collect();
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, crate::BinaryOp::Add);
    let down_mm = if dc.exact_moe_down { crate::MatmulImpl::Exact } else { mm };
    let fast_add_norm_ok = fast
        && dev == crate::Device::Gpu
        && m_tot <= crate::array::FAST_NORM_PAIR_MAX_ROWS
        && crate::eval::fast_norm::fast_fusion_caps().1;

    for (i, layer) in ds.layers.iter().enumerate() {
        let h_in = layer.input_norm.forward(&x)?;
        let q_raw = layer
            .q_proj
            .forward_with(&h_in, mm)?
            .try_reshape(&[1, m_tot, h, d_nope + d_r])?
            .try_transpose(&[0, 2, 1, 3])?;
        let q_nope = q_raw.try_slice(3, 0, d_nope)?;
        let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?;
        let q_abs = mm.matmul(&q_nope, &layer.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
        let kv_raw = layer.kv_a.forward_with(&h_in, mm)?;
        let c_kv = layer.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[1, 1, m_tot, d_c])?;
        let k_pe = kv_raw.try_slice(2, d_c, d_c + d_r)?.try_reshape(&[1, 1, m_tot, d_r])?;

        let mut o_parts = Vec::with_capacity(spans.len());
        for (s, sl) in spans.iter().enumerate() {
            let (o_lat, store) = attend_slot(
                caches[s], i, &q_abs, &q_pe, &c_kv, &k_pe, sl, dc.rope_traditional, d_c, dc.attn_scale, fast,
            )?;
            new_mla[s].push(Some(store));
            o_parts.push(o_lat);
        }
        let o_lat = concat(&o_parts, 2)?;
        let o_h = mm.matmul(&o_lat, &layer.w_uv.try_reshape(&[1, h, d_c, d_v])?)?;
        let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, m_tot, h * d_v])?;
        let (x_next, hn) = if fast_add_norm_ok
            && layer.post_attn_norm.weight.shape() == [c.hidden_size]
            && (layer.post_attn_norm.weight.dtype() == x.dtype() || layer.post_attn_norm.weight.dtype() == crate::Dtype::F32)
            && layer.post_attn_norm.weight.device() == dev
        {
            let yo = layer.o_proj.forward_with(&o_flat, mm)?;
            if yo.dtype() == x.dtype() {
                x.try_fast_add_rms_norm(&yo, &layer.post_attn_norm.weight, layer.post_attn_norm.eps)?
            } else {
                let s = add(&x, &yo)?;
                let h = layer.post_attn_norm.forward(&s)?;
                (s, h)
            }
        } else {
            let s = layer.o_proj.forward_add_with(&o_flat, &x, mm)?;
            let h = layer.post_attn_norm.forward(&s)?;
            (s, h)
        };
        x = layer.mlp.forward_down_add_with(&hn, &x_next, mm, down_mm)?;
    }

    let (head_in, n_rows) = selected_rows(&x, &spans, all_rows_per_slot)?;
    let logits = model.logits_from_hidden(&head_in.try_reshape(&[n_rows, c.hidden_size])?)?;
    let capture_h: Vec<bool> = caches.iter().map(|ca| ca.mtp_capture_enabled()).collect();
    let mut hidden = Vec::with_capacity(spans.len());
    for (sl, &on) in spans.iter().zip(&capture_h) {
        if on {
            hidden.push(Some(model.norm.forward(&x.try_slice(1, sl.lo, sl.hi)?)?));
        } else {
            hidden.push(None);
        }
    }
    for (s, ca) in caches.iter_mut().enumerate() {
        ca.commit_mla(std::mem::take(&mut new_mla[s]), spans[s].m)?;
        if let Some(h) = hidden[s].take() {
            ca.set_mtp_hidden(h);
        }
    }
    Ok(logits)
}
