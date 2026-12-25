//! Ragged `B > 1` decode / MTP verify for `Glm5Next`.
//!
//! mHC, norms, KDA projections, MLA linears, the indexer linears, and the MLP run once on
//! `[1, M_tot, …]`. Per slot: RoPE, `kda_recur`, `mla_append`, indexer select, and DSA attention,
//! each at that slot's offset. Those calls are the same helpers as [`super::model::forward_hidden`].

use super::mix::{self, IndexerProjected, KdaFeatures};
use super::model::{Glm5Config, Glm5DsaBlock, Glm5Extra, Glm5KdaBlock, Glm5Mixer};
use super::{DsaIndexShareCache, dsa_sparse_mla, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode};
use crate::kvcache::{KvCache, KvSpecSteps, NewLinear};
use crate::linear::LinearState;
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Error, MatmulImpl, Result};

struct Span {
    lo: usize,
    hi: usize,
    m: usize,
    off: usize,
    end: u64,
    cos: Array,
    sin: Array,
}

fn concat(parts: &[Array], axis: isize) -> Result<Array> {
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, axis)
}

fn build_spans(
    model: &LlamaModel,
    g5: &Glm5Extra,
    slot_tokens: &[&[u32]],
    caches: &[&mut KvCache],
) -> Result<(Vec<u32>, Vec<Span>)> {
    let b = slot_tokens.len();
    if b == 0 || b != caches.len() {
        return Err(Error::InvalidArgument(format!(
            "glm5 batch: slot_tokens ({b}) must be non-empty and match caches ({})",
            caches.len()
        )));
    }
    let c = &model.config;
    let rope_dim = g5.config.mla.qk_rope_head_dim;
    let n_slots = g5.config.cache_slots(g5.layers.len());
    let dev = model.device;
    let mut flat = Vec::new();
    let mut spans = Vec::with_capacity(b);
    let mut cursor = 0usize;
    for (s, (&toks, ca)) in slot_tokens.iter().zip(caches.iter()).enumerate() {
        if toks.is_empty() {
            return Err(Error::InvalidArgument(format!("glm5 batch: slot[{s}] has 0 tokens")));
        }
        if ca.num_layers() != n_slots {
            return Err(Error::InvalidArgument(format!(
                "glm5 batch: cache[{s}] has {} layers, model has {n_slots}",
                ca.num_layers()
            )));
        }
        if ca.poisoned {
            return Err(Error::Unsupported("glm5 batch: KV cache is poisoned".into()));
        }
        let m = toks.len();
        let off = ca.len();
        let off32 = u32::try_from(off).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let end = (off + m) as u64;
        let (cos, sin) = crate::rope::scaled_tables(off32, m, rope_dim, c.rope_theta, &c.rope_scaling, end, dev)?;
        spans.push(Span { lo: cursor, hi: cursor + m, m, off, end, cos, sin });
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
            "glm5 batch: all_rows len {} != slots {}",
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

fn slice_feats(feats: &KdaFeatures, lo: usize, hi: usize) -> Result<KdaFeatures> {
    Ok(KdaFeatures {
        qkv_raw: feats.qkv_raw.try_slice(1, lo, hi)?,
        alpha: feats.alpha.try_slice(1, lo, hi)?,
        beta: feats.beta.try_slice(1, lo, hi)?,
        g: feats.g.try_slice(1, lo, hi)?,
    })
}

fn slice_proj(proj: &IndexerProjected, lo: usize, hi: usize) -> Result<IndexerProjected> {
    Ok(IndexerProjected {
        q_pre: proj.q_pre.try_slice(2, lo, hi)?,
        k_new: proj.k_new.try_slice(1, lo, hi)?,
        hw: proj.hw.try_slice(2, lo, hi)?,
        act_dt: proj.act_dt,
    })
}

struct KdaBatch {
    out: Array,
    states: Vec<LinearState>,
    steps: Vec<Option<Vec<LinearState>>>,
}

#[allow(clippy::too_many_arguments)]
fn kda_out(
    model: &LlamaModel,
    phys_layer: usize,
    kda: &Glm5KdaBlock,
    h_in: &Array,
    spans: &[Span],
    prev: &[Option<LinearState>],
    mm: MatmulImpl,
    fast: bool,
    capture: bool,
) -> Result<KdaBatch> {
    let feats = mix::kda_features(kda, h_in, mm)?;
    let mut gated = Vec::with_capacity(spans.len());
    let mut states = Vec::with_capacity(spans.len());
    let mut steps = Vec::with_capacity(spans.len());
    for (sl, prev_s) in spans.iter().zip(prev) {
        let part = slice_feats(&feats, sl.lo, sl.hi)?;
        let (rows, st, spec) = mix::kda_recur(kda, &part, prev_s.as_ref(), fast, capture && sl.m > 1)?;
        gated.push(rows);
        states.push(st);
        steps.push(spec);
    }
    let out = crate::nn::adapt::adapt_kda_o_proj(model, phys_layer, &kda.o_proj, &concat(&gated, 1)?, mm)?;
    Ok(KdaBatch { out, states, steps })
}

#[derive(Copy, Clone)]
struct DsaPass<'a> {
    model: &'a LlamaModel,
    cfg: &'a Glm5Config,
    dsa: &'a Glm5DsaBlock,
    phys_layer: usize,
    h_in: &'a Array,
    spans: &'a [Span],
    slot: usize,
    core_idx: Option<usize>,
    is_pass1: bool,
    is_pass2: bool,
    swa_window: usize,
    mm: MatmulImpl,
    fast: bool,
}

struct DsaBatch {
    out: Array,
    mla: Vec<Option<Array>>,
    idx_k: Vec<Option<Array>>,
    idx_pool: Vec<Option<Array>>,
    pass1_kv: Vec<Option<Array>>,
    pass1_topk: Vec<Option<Array>>,
}

type Pass1Snapshots<'a> = (&'a [Option<Array>], &'a [Option<Array>]);

fn dsa_out(
    pass: &DsaPass<'_>,
    caches: &mut [&mut KvCache],
    share: &mut [DsaIndexShareCache],
    pass1_in: Option<Pass1Snapshots<'_>>,
) -> Result<DsaBatch> {
    let DsaPass {
        model,
        cfg,
        dsa,
        phys_layer,
        h_in,
        spans,
        slot,
        core_idx,
        is_pass1,
        is_pass2,
        swa_window,
        mm,
        fast,
    } = *pass;
    let dc = &cfg.mla;
    let h = dc.num_heads;
    let (d_nope, d_r, d_c, d_v) = (dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
    let m_tot = spans.last().map_or(0, |s| s.hi);
    let (q_proj_out, q_resid) = dsa.q_proj.forward_with_resid(h_in, mm)?;
    let q_raw = q_proj_out
        .try_reshape(&[1, m_tot, h, d_nope + d_r])?
        .try_transpose(&[0, 2, 1, 3])?;
    let q_nope = q_raw.try_slice(3, 0, d_nope)?;
    let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?;
    let q_abs = mm.matmul(&q_nope, &dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
    let kv_raw = dsa.kv_a.forward_with(h_in, mm)?;
    let c_kv = dsa.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[1, 1, m_tot, d_c])?;
    let k_pe = kv_raw.try_slice(2, d_c, d_c + d_r)?.try_reshape(&[1, 1, m_tot, d_r])?;
    let all_cached = dsa.share_group.is_some_and(|gid| share.iter().all(|sc| sc.get(gid).is_some()));
    let projected = if is_pass2 {
        None
    } else {
        match &dsa.indexer {
            Some(idx) if !all_cached => Some(mix::indexer_project(idx, h_in, q_resid.as_ref(), mm)?),
            _ => None,
        }
    };

    let mut o_parts = Vec::with_capacity(spans.len());
    let mut mla = vec![None; spans.len()];
    let mut idx_k = vec![None; spans.len()];
    let mut idx_pool = vec![None; spans.len()];
    let mut pass1_kv = vec![None; spans.len()];
    let mut pass1_topk = vec![None; spans.len()];
    let c = &model.config;
    let dev = model.device;
    for (s, sl) in spans.iter().enumerate() {
        let mut q_pe_s = q_pe.try_slice(2, sl.lo, sl.hi)?;
        if !cfg.mla_nope {
            q_pe_s = q_pe_s.try_rope(&sl.cos, &sl.sin, dc.rope_traditional)?;
        }
        let q_lat = Array::try_concatenate(&[&q_abs.try_slice(2, sl.lo, sl.hi)?, &q_pe_s], 3)?;
        let mut k_pe_s = k_pe.try_slice(2, sl.lo, sl.hi)?;
        if !cfg.mla_nope {
            k_pe_s = k_pe_s.try_rope(&sl.cos, &sl.sin, dc.rope_traditional)?;
        }
        let z_new = Array::try_concatenate(&[&c_kv.try_slice(2, sl.lo, sl.hi)?, &k_pe_s], 3)?;
        let (active, store) = caches[s].mla_append(slot, &z_new)?;
        mla[s] = Some(store);
        if is_pass2 {
            let j = core_idx.ok_or_else(|| Error::Internal("GlmLoop batch: pass2 missing core_idx".into()))?;
            let (p1_kv_s, p1_ti_s) = super::loop_core::require_pass1_snapshot(
                pass1_in.and_then(|(ks, _)| ks[s].as_ref()),
                pass1_in.and_then(|(_, ts)| ts[s].as_ref()),
                slot,
                j,
            )?;
            let swa_lo = sl.off.saturating_sub(swa_window - 1);
            let kv_p2_active = active.try_slice(2, swa_lo, sl.off + sl.m)?;
            let o_lat_f32 = crate::mla::two_bank::dsa_two_bank_sparse_mla(
                &q_lat,
                p1_kv_s,
                p1_ti_s,
                &kv_p2_active,
                swa_lo,
                swa_window,
                d_c,
                dc.attn_scale,
                sl.off,
            )?;
            o_parts.push(o_lat_f32);
            continue;
        }
        let cached_idx = dsa.share_group.and_then(|gid| share[s].get(gid).cloned());
        let (o_lat, used_topk) = match (cached_idx, &dsa.indexer) {
            (Some(topk), _) => (
                dsa_sparse_mla(&q_lat, &active, &topk, d_c, dc.attn_scale, sl.off, true)?,
                Some(topk),
            ),
            (None, Some(idx)) => {
                if idx.kpool == 1 && caches[s].qwen4_idx_pool[slot].is_some() {
                    return Err(Error::Format(format!(
                        "legacy kpool=1 indexer cache at layer {slot} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                    )));
                }
                let full = projected
                    .as_ref()
                    .ok_or_else(|| Error::Internal("DSA indexer projection missing".into()))?;
                let prev_k = caches[s].qwen4_idx_k[slot].as_ref();
                let part = slice_proj(full, sl.lo, sl.hi)?;
                let (ti, k_all, k_pool) = mix::indexer_select_projected(
                    idx,
                    &part,
                    prev_k,
                    sl.off,
                    c.rope_theta,
                    &c.rope_scaling,
                    sl.end,
                )?;
                idx_k[s] = Some(k_all);
                idx_pool[s] = k_pool;
                if let Some(gid) = dsa.share_group {
                    share[s].insert(gid, ti.clone());
                }
                (
                    dsa_sparse_mla(&q_lat, &active, &ti, d_c, dc.attn_scale, sl.off, true)?,
                    Some(ti),
                )
            }
            (None, None) if dsa.share_group.is_some() => {
                return Err(Error::InvalidArgument(
                    "DSA shared layer executed before its share_group producer populated indices".into(),
                ));
            }
            (None, None) if fast => (
                q_lat.try_fast_mla_attention(&active, d_c, dc.attn_scale, sl.off, true)?,
                None,
            ),
            (None, None) => (
                q_lat.try_mla_attention(&active, d_c, dc.attn_scale, sl.off, true)?,
                None,
            ),
        };
        if is_pass1 {
            let ti = match used_topk {
                Some(t_arr) => t_arr,
                None => super::loop_core::full_prefix_indices(1, sl.m, sl.off + sl.m, dev)?,
            };
            pass1_kv[s] = Some(active);
            pass1_topk[s] = Some(ti);
        }
        o_parts.push(o_lat);
    }
    let o_lat = concat(&o_parts, 2)?;
    let o_h = if is_pass2 {
        crate::mla::two_bank::up_project_f32_to_dt(&o_lat, &dsa.w_uv, q_raw.dtype())?
    } else {
        mm.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?
    };
    let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, m_tot, h * d_v])?;
    let out = crate::nn::adapt::adapt_o_proj(model, phys_layer, &dsa.o_proj, &o_flat, mm)?;
    Ok(DsaBatch { out, mla, idx_k, idx_pool, pass1_kv, pass1_topk })
}

/// Batched hybrid forward. Logits are `[N, vocab]` (`N = M_tot`, or one row per slot whose
/// `all_rows_per_slot` entry is false and whose span is longer than one token).
pub(crate) fn forward_batch_tokens_selected(
    model: &LlamaModel,
    g5: &Glm5Extra,
    slot_tokens: &[&[u32]],
    caches: &mut [&mut KvCache],
    capture_spec_steps: bool,
    all_rows_per_slot: Option<&[bool]>,
) -> Result<Array> {
    if model.steer.is_some() {
        return Err(Error::Unsupported(format!(
            "residual steering is not yet supported on {} models",
            model.hybrid_arch_label()
        )));
    }
    model.check_active_adapter()?;
    if let Some(lc) = &g5.config.loop_cfg {
        lc.validate(g5.layers.len(), g5.config.hc_mult, Some(g5.loop_gates.len()))?;
    }
    let (flat, spans) = build_spans(model, g5, slot_tokens, caches)?;
    let c = &model.config;
    let cfg = &g5.config;
    let dev = model.device;
    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;
    let m_tot = flat.len();
    let b = spans.len();
    let n_slots = cfg.cache_slots(g5.layers.len());
    let hc = cfg.hc_mult.max(1);
    let emb = model.embed.forward(&flat, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
    let mut x_streams = emb
        .try_reshape(&[1, m_tot, 1, c.hidden_size])?
        .try_broadcast_to(&[1, m_tot, hc, c.hidden_size])?
        .try_contiguous()?;

    let mut new_lin: Vec<NewLinear> = vec![vec![None; n_slots]; b];
    let mut new_mla: Vec<Vec<Option<Array>>> = vec![vec![None; n_slots]; b];
    let mut new_idx_k: Vec<Vec<Option<Array>>> = vec![vec![None; n_slots]; b];
    let mut new_idx_pool: Vec<Vec<Option<Array>>> = vec![vec![None; n_slots]; b];
    let mut spec_linear: Vec<Vec<NewLinear>> = spans
        .iter()
        .map(|sl| {
            if capture_spec_steps && sl.m > 1 { vec![vec![None; n_slots]; sl.m] } else { Vec::new() }
        })
        .collect();
    let mut share: Vec<DsaIndexShareCache> =
        (0..b).map(|_| DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration)).collect();

    let core_len = cfg.loop_cfg.as_ref().map_or(0, super::loop_core::Glm5LoopConfig::core_len);
    let swa_window = cfg.loop_cfg.as_ref().map_or(0, |lc| lc.loop_swa_window);
    let mut pass1_kv: Vec<Vec<Option<Array>>> = vec![vec![None; b]; core_len];
    let mut pass1_topk: Vec<Vec<Option<Array>>> = vec![vec![None; b]; core_len];
    let mut cycle_entry: Option<Array> = None;

    for step in super::loop_core::exec_schedule(g5.layers.len(), cfg.loop_cfg.as_ref()) {
        if step.is_cycle_start {
            cycle_entry = Some(x_streams.try_slice(2, 0, 1)?.try_reshape(&[1, m_tot, c.hidden_size])?);
        }
        let slot = step.slot;
        let layer = &g5.layers[step.phys_layer];
        let (attn_in, attn_post) = match &layer.attn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[1, m_tot, c.hidden_size])?, None),
        };
        let h_in = layer.input_norm.forward(&attn_in)?;
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let prev: Vec<Option<LinearState>> = caches.iter().map(|ca| ca.linear_state(slot).cloned()).collect();
                let kda_b = kda_out(model, step.phys_layer, kda, &h_in, &spans, &prev, mm, fast, capture_spec_steps)?;
                let out = kda_b.out;
                for (s, (st, spec)) in kda_b.states.into_iter().zip(kda_b.steps).enumerate() {
                    new_lin[s][slot] = Some(st);
                    if let Some(spec) = spec {
                        for (st_i, sstate) in spec.into_iter().enumerate() {
                            spec_linear[s][st_i][slot] = Some(sstate);
                        }
                    }
                }
                out
            }
            Glm5Mixer::Dsa(dsa) => {
                let pass = DsaPass {
                    model,
                    cfg,
                    dsa,
                    phys_layer: step.phys_layer,
                    h_in: &h_in,
                    spans: &spans,
                    slot,
                    core_idx: step.core_idx,
                    is_pass1: step.is_pass1,
                    is_pass2: step.is_pass2,
                    swa_window,
                    mm,
                    fast,
                };
                let p1_in = if step.is_pass2 {
                    step.core_idx.map(|j| (pass1_kv[j].as_slice(), pass1_topk[j].as_slice()))
                } else {
                    None
                };
                let dsa_b = dsa_out(&pass, caches, &mut share, p1_in)?;
                let out = dsa_b.out;
                for (s, ((m, k), p)) in dsa_b.mla.into_iter().zip(dsa_b.idx_k).zip(dsa_b.idx_pool).enumerate() {
                    new_mla[s][slot] = m;
                    new_idx_k[s][slot] = k;
                    new_idx_pool[s][slot] = p;
                }
                if step.is_pass1
                    && let Some(j) = step.core_idx
                {
                    pass1_kv[j] = dsa_b.pass1_kv;
                    pass1_topk[j] = dsa_b.pass1_topk;
                }
                out
            }
        };
        x_streams = match attn_post {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &attn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&attn_out.try_reshape(&[1, m_tot, 1, c.hidden_size])?, BinaryOp::Add)?,
        };

        let (ffn_in, ffn_post) = match &layer.ffn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[1, m_tot, c.hidden_size])?, None),
        };
        let ffn_out = crate::nn::adapt::adapt_ffn_direct(
            model,
            step.phys_layer,
            &layer.mlp,
            &layer.post_attn_norm.forward(&ffn_in)?,
            mm,
        )?;
        x_streams = match ffn_post {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &ffn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&ffn_out.try_reshape(&[1, m_tot, 1, c.hidden_size])?, BinaryOp::Add)?,
        };

        if let Some(gate_c) = step.exit_gate_cycle {
            let lc = cfg.loop_cfg.as_ref().ok_or_else(|| Error::Internal("GlmLoop batch: gate without loop_cfg".into()))?;
            let x_in = cycle_entry.take().ok_or_else(|| Error::Internal("GlmLoop batch: missing cycle entry snapshot".into()))?;
            let h_cur = x_streams.try_slice(2, 0, 1)?.try_reshape(&[1, m_tot, c.hidden_size])?;
            let x_next = super::loop_core::apply_loop_region_gate(
                &x_in,
                &h_cur,
                &g5.loop_gates[gate_c],
                lc.loop_gate_norm_cast_bf16,
            )?;
            x_streams = x_next.try_reshape(&[1, m_tot, 1, c.hidden_size])?;
        }
    }

    let collapsed = if hc > 1 {
        x_streams.try_mean_axes(&[2], false)?
    } else {
        x_streams.try_reshape(&[1, m_tot, c.hidden_size])?
    };
    let (head_in, n_rows) = selected_rows(&collapsed, &spans, all_rows_per_slot)?;
    let logits = model.logits_from_hidden(&head_in.try_reshape(&[n_rows, c.hidden_size])?)?;
    let multi = g5.mtp.as_deref().is_some_and(super::mtp::Glm5MtpHead::uses_multi_stream_hnorm);
    let capture_h: Vec<bool> = caches.iter().map(|ca| ca.mtp_capture_enabled()).collect();
    let mut hidden = Vec::with_capacity(b);
    for (sl, &on) in spans.iter().zip(&capture_h) {
        if !on {
            hidden.push(None);
        } else if multi {
            hidden.push(Some(x_streams.try_slice(1, sl.lo, sl.hi)?));
        } else {
            hidden.push(Some(model.norm.forward(&collapsed.try_slice(1, sl.lo, sl.hi)?)?));
        }
    }
    for (s, ca) in caches.iter_mut().enumerate() {
        ca.commit_glm5(
            std::mem::take(&mut new_lin[s]),
            std::mem::take(&mut new_mla[s]),
            std::mem::take(&mut new_idx_k[s]),
            std::mem::take(&mut new_idx_pool[s]),
            spans[s].m,
        )?;
        if capture_spec_steps && spans[s].m > 1 {
            ca.spec_steps = Some(KvSpecSteps {
                base_len: spans[s].off,
                linear: std::mem::take(&mut spec_linear[s]),
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: Vec::new(),
            });
        }
        if let Some(h) = hidden[s].take() {
            ca.set_mtp_hidden(h);
        }
    }
    Ok(logits)
}
