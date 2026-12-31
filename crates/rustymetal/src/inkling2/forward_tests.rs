#[path = "forward_t4_tests.rs"]
mod t4_tests;

use super::*;
use crate::Device;
use crate::inkling2::{Inkling2Controller, Inkling2LoopConfig, Inkling2Moe, ShortConvWeight};
use crate::lora::{DropoutCtx, LoraAdapter, LoraConfig, TrainShape, estimate_memory_for};
use crate::moe::{Experts, MoeConfig, V3RoutingConfig};
use crate::nn::{Config, Embedding, LayerAttnLayout, Linear, Projections, RmsNorm};

fn synth_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

fn arr(shape: &[usize], seed: &mut u64, scale: f32, dev: Device) -> Result<Array> {
    *seed += 1;
    let n: usize = shape.iter().product();
    Array::from_slice(&synth_f32(n, *seed, scale), shape, dev)
}

fn norm(d: usize, seed: &mut u64, dev: Device) -> Result<RmsNorm> {
    *seed += 1;
    let vals: Vec<f32> = synth_f32(d, *seed, 0.2).into_iter().map(|v| 1.0 + v).collect();
    Ok(RmsNorm::new(Array::from_slice(&vals, &[d], dev)?, 1e-6))
}

fn lin(out_f: usize, in_f: usize, seed: &mut u64, scale: f32, dev: Device) -> Result<Linear> {
    Ok(Linear::Dense { w: arr(&[out_f, in_f], seed, scale, dev)?, bias: None })
}

fn build_synth_loop_model(dev: Device, n_phys: usize, core_start: usize, core_end: usize) -> Result<LlamaModel> {
    let (d, h, hkv, hd, im) = (16usize, 2usize, 2usize, 8usize, 16usize);
    let (d_rel, rel_ext, swa_w, k_conv, res_blk) = (4usize, 8usize, 4usize, 4usize, 2usize);
    let (n_exp, top_k, vocab, vocab_unpad, rank) = (4usize, 2usize, 32usize, 30usize, 4usize);
    let is_swa: Vec<bool> = (0..n_phys).map(|i| i % 2 == 0).collect();
    let mut seed = 700u64;

    let mut layers = Vec::with_capacity(n_phys);
    for (i, &swa) in is_swa.iter().enumerate() {
        let ext = if swa { swa_w } else { rel_ext };
        let kind = if swa {
            Inkling2AttnKind::Swa { norm: norm(d, &mut seed, dev)? }
        } else {
            Inkling2AttnKind::Global {
                q_norm: norm(d, &mut seed, dev)?,
                k_norm: norm(d, &mut seed, dev)?,
                v_norm: norm(d, &mut seed, dev)?,
                k_conv_proj: lin(k_conv * hkv, d, &mut seed, 0.4, dev)?,
                v_conv_proj: lin(k_conv * hkv, d, &mut seed, 0.4, dev)?,
            }
        };
        let q_rel_sink_gate = Projections::new(vec![
            lin(h * hd, d, &mut seed, 0.35, dev)?,
            lin(h * d_rel, d, &mut seed, 0.35, dev)?,
            lin(h, d, &mut seed, 0.5, dev)?,
            lin(h * hd, d, &mut seed, 0.4, dev)?,
        ])?;
        let rel_bias = arr(&[ext, d_rel], &mut seed, 0.7, dev)?;
        let z_row = Array::from_slice(&vec![0.0f32; d_rel], &[1, d_rel], dev)?;
        let rel_bias_padded = Array::try_concatenate(&[&rel_bias, &z_row], 0)?.try_contiguous()?;
        let attn_res_query = if i == 0 {
            None
        } else {
            Some(arr(&[if swa { 1 } else { 3 }, d], &mut seed, 0.5, dev)?)
        };
        layers.push(Inkling2Layer {
            kind,
            q_rel_sink_gate,
            k_proj: lin(hkv * hd, d, &mut seed, 0.35, dev)?,
            v_proj: lin(hkv * hd, d, &mut seed, 0.35, dev)?,
            o_proj: lin(d, h * hd, &mut seed, 0.35, dev)?,
            q_clip: arr(&[h, hd], &mut seed, 1.1, dev)?,
            rel_clip: arr(&[h, d_rel], &mut seed, 1.1, dev)?,
            rel_bias_padded,
            k_conv: ShortConvWeight::from_weight(&arr(&[hkv * hd, k_conv], &mut seed, 0.3, dev)?)?,
            v_conv: ShortConvWeight::from_weight(&arr(&[hkv * hd, k_conv], &mut seed, 0.3, dev)?)?,
            attn_post_conv: ShortConvWeight::from_weight(&arr(&[d, k_conv], &mut seed, 0.3, dev)?)?,
            ffn_post_conv: ShortConvWeight::from_weight(&arr(&[d, k_conv], &mut seed, 0.3, dev)?)?,
            attn_res_query,
            ffn_res_query: arr(&[1, d], &mut seed, 0.5, dev)?,
            ffn_norm: norm(d, &mut seed, dev)?,
            moe: Inkling2Moe {
                router: lin(n_exp, d, &mut seed, 0.6, dev)?,
                exp_probs_b: Some(arr(&[n_exp], &mut seed, 0.1, dev)?),
                gate_up: Experts::Dense { w: arr(&[n_exp, 2 * im, d], &mut seed, 0.35, dev)? },
                down: Experts::Dense { w: arr(&[n_exp, d, im], &mut seed, 0.35, dev)? },
                top_k,
                intermediate_size: im,
                situ_beta: 4.0,
                situ_linear_beta: 25.0,
                route_scale: 8.0,
            },
        });
    }
    let mut loop_layers = Vec::with_capacity(core_end - core_start);
    for _ in core_start..core_end {
        let msg_query = arr(&[4, d], &mut seed, 0.6, dev)?;
        let mut cs = Vec::with_capacity(4);
        for _ in 0..4 {
            cs.push(Inkling2Controller {
                down: lin(rank, 2 * d, &mut seed, 0.4, dev)?,
                gain_forget: Projections::new(vec![
                    lin(d, rank, &mut seed, 0.7, dev)?,
                    lin(d, rank, &mut seed, 0.4, dev)?,
                ])?,
            });
        }
        let [c0, c1, c2, c3] = cs.try_into().map_err(|_| Error::Internal("4 ctrls".into()))?;
        loop_layers.push(Inkling2LoopLayer { msg_query, ctrls: [c0, c1, c2, c3] });
    }
    let config = Config {
        hidden_size: d,
        num_layers: n_phys,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: im,
        vocab_size: vocab,
        rms_norm_eps: 1e-6,
        rope_theta: 0.0,
        rope_scaling: crate::rope::Scaling::None,
        tie_word_embeddings: Some(false),
        quantization: None,
        moe: Some(MoeConfig {
            num_experts: n_exp,
            num_experts_per_tok: top_k,
            moe_intermediate_size: im,
            shared_intermediate_size: None,
            norm_topk_prob: false,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig::default(),
        }),
        hybrid: None,
        language_model_prefix: false,
        layer_attn: Some(vec![
            LayerAttnLayout {
                head_dim: hd,
                num_kv_heads: hkv,
                has_k_proj: true,
                has_v_proj: true,
                has_attn_gate: true,
                intermediate_size: None,
            };
            n_phys
        ]),
        attn_temp_scale: None,
        sliding_window: None,
    };
    let ic = Inkling2Config {
        vocab_size_unpadded: vocab_unpad,
        is_swa,
        sliding_window: swa_w,
        relative_length: d_rel,
        relative_extent: rel_ext,
        qk_clip: 6.0,
        relative_clip: 3.0,
        log_scale_floor: 3,
        log_scale_alpha: 0.25,
        shortconv_l_cache: k_conv,
        attn_res_block_size: res_blk,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        route_scale: 8.0,
        final_logit_softcapping: 30.0,
        loop_cfg: Some(Inkling2LoopConfig { core_start, core_end, num_passes: 3, gate_rank: rank }),
    };
    let mut m = LlamaModel {
        config,
        embed: Embedding::device(lin(vocab, d, &mut seed, 0.4, dev)?, false),
        layers: Vec::new(),
        norm: norm(d, &mut seed, dev)?,
        lm_head: Some(lin(vocab, d, &mut seed, 0.35, dev)?),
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
        inkling2: Some(Box::new(Inkling2Extra {
            config: ic,
            tok_norm: norm(d, &mut seed, dev)?,
            unit_d: Array::from_slice(&vec![1.0f32; d], &[d], dev)?,
            unit_hd: Array::from_slice(&vec![1.0f32; hd], &[hd], dev)?,
            output_res_query: arr(&[1, d], &mut seed, 0.5, dev)?,
            layers,
            loop_layers,
        })),
        muse: None,
        gemma4: None,
        deepseek2: None,
        glm5: None,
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
        f32_residual: false,
        w0_identity: None,
        wsp_mutated: false,
        wsp_patch_digest: None,
        wsp_edit_epoch: 0,
        checkpoint_every: 0,
        checkpoint_mask: None,
        sac_enabled: false,
        sac_family: None,
    };
    let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 37, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg)?.install_into(&mut m)?;
    // Perturb B slightly away from 0 so every downstream/upstream layer has non-zero gradient flow.
    let mut params = m.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?.params();
    for (idx, p) in params.iter_mut().enumerate() {
        if idx % 2 == 1 {
            *p = arr(p.shape(), &mut seed, 0.08, dev)?;
        }
    }
    m.adapter.as_mut().ok_or_else(|| Error::Internal("missing adapter".into()))?.set_params(params)?;
    Ok(m)
}

#[derive(Clone, Copy)]
enum Mutant {
    ForceDropoutPassZero,
    OmitMsgsBankInputs,
    OmitCoreAttnLeaf,
    OverwriteCoreLeafLastPassOnly,
    WholeRunLayerChunk,
}

fn forward_hidden_mutant(model: &LlamaModel, tokens: &[u32], mutant: Mutant) -> Result<Array> {
    let ink = model.inkling2.as_deref().ok_or_else(|| Error::Internal("no inkling2".into()))?;
    let cfg = &ink.config;
    let lp = cfg.loop_cfg.as_ref().ok_or_else(|| Error::Internal("no loop".into()))?;
    let (b, t, d) = (1usize, tokens.len(), model.config.hidden_size);
    let tau = tau_table(0, t, cfg.log_scale_floor, cfg.log_scale_alpha, model.device)?;
    let mut cur = ink.tok_norm.forward(&model.embed.forward(tokens, model.device)?.try_reshape(&[b, t, d])?)?;
    let dt = cur.dtype();
    let mut blocks: Vec<Array> = Vec::new();
    let n_phys = ink.layers.len();
    let mut state = SlotState {
        cache: None,
        new_kv: vec![None; cfg.cache_slots()],
        new_conv: vec![None; cfg.cache_slots()],
        offset: 0,
        off32: 0,
    };
    for ip in 0..lp.core_start {
        cur = run_layer(model, ink, cfg, ip, ip, &cur, &mut blocks, None, None, &tau, &mut state, true)?;
    }
    let prelude = cur.clone();
    let prelude_blocks = blocks.clone();
    let core_len = lp.core_end - lp.core_start;
    for pass in 0..lp.num_passes {
        let pass32 = u32::try_from(pass).map_err(|_| Error::Unsupported("pass".into()))?;
        let _pg = crate::lora::dropout_pass_guard(pass32);
        let prev_bank = if pass > 0 {
            let bank = blocks[prelude_blocks.len() + 1..].to_vec();
            let bank_out_normed = norm_depth_block(&cur, &ink.unit_d)?;
            let bank_dt = cur.dtype();
            cur = prelude.clone();
            blocks = prelude_blocks.clone();
            Some((bank, bank_out_normed, bank_dt))
        } else {
            None
        };
        for ip in lp.core_start..lp.core_end {
            let il = if pass == 0 { ip } else { n_phys + (pass - 1) * core_len + (ip - lp.core_start) };
            let (msgs_opt, ll_idx) = if let Some((bank, bank_out_normed, bank_dt)) = &prev_bank {
                let idx = ip - lp.core_start;
                let ll = &ink.loop_layers[idx];
                let msgs = depth_mix_normed(bank, bank_out_normed, *bank_dt, &ll.msg_query, model.effective_matmul())?;
                match mutant {
                    Mutant::OmitMsgsBankInputs => {
                        let b_cap = bank.clone();
                        let bo_cap = bank_out_normed.clone();
                        let b_dt = *bank_dt;
                        crate::checkpoint::register_inkling2_chunk(model, "msgs", ip, Vec::new(), &msgs, move |snap, _| {
                            let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                            depth_mix_normed(&b_cap, &bo_cap, b_dt, &ic.loop_layers[idx].msg_query, snap.effective_matmul())
                        })?;
                    }
                    _ => {
                        let mut ins = bank.clone();
                        let nb = ins.len();
                        ins.push(bank_out_normed.clone());
                        let b_dt = *bank_dt;
                        crate::checkpoint::register_inkling2_chunk(model, "msgs", ip, ins, &msgs, move |snap, p| {
                            let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                            depth_mix_normed(&p[..nb], &p[nb], b_dt, &ic.loop_layers[idx].msg_query, snap.effective_matmul())
                        })?;
                    }
                }
                (Some(msgs), Some(idx))
            } else {
                (None, None)
            };

            match mutant {
                Mutant::ForceDropoutPassZero if pass > 0 && !ip.is_multiple_of(cfg.attn_res_block_size) => {
                    // Preserve the real `pass` during primal forward; force `pass = 0` ONLY
                    // inside mutant replay after `DropoutCtx::restore()` so primal-loss bits
                    // remain identical to `ck = 0` while gradients drift from mismatched masks.
                    let layer = &ink.layers[ip];
                    let ll = ll_idx.and_then(|idx| ink.loop_layers.get(idx));
                    let ffn_inp = run_layer_attn(
                        model, ink, cfg, layer, il, ip, b, t, d, dt, Some(&cur), None, None, &blocks, msgs_opt.as_ref(), ll, &tau, None,
                    )?
                    .ffn_inp;
                    let mut ins = vec![cur.clone()];
                    let blo = ins.len();
                    ins.extend(blocks.iter().cloned());
                    let bhi = ins.len();
                    let midx = msgs_opt.as_ref().map(|m| { let i = ins.len(); ins.push(m.clone()); i });
                    if let Some(ad) = model.adapter.as_ref() {
                        ins.extend(ad.inkling2_sublayer_leaves(ip, false));
                    }
                    let tau_c = tau.clone();
                    crate::checkpoint::register_inkling2_chunk(model, "attn", ip, ins, &ffn_inp, move |snap, p| {
                        let _zero_pg = crate::lora::dropout_pass_guard(0);
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        let llc = ll_idx.and_then(|idx| ic.loop_layers.get(idx));
                        Ok(run_layer_attn(
                            snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt,
                            Some(&p[0]), None, None, &p[blo..bhi], midx.map(|i| &p[i]), llc, &tau_c, None,
                        )?.ffn_inp)
                    })?;
                    let (cur_next, _) = run_layer_ffn(
                        model, ink, cfg, layer, il, ip, b, t, d, dt, &ffn_inp, &blocks, msgs_opt.as_ref(), ll, None,
                    )?;
                    let mut fins = vec![ffn_inp];
                    let fblo = fins.len();
                    fins.extend(blocks.iter().cloned());
                    let fbhi = fins.len();
                    let fmidx = msgs_opt.as_ref().map(|m| { let i = fins.len(); fins.push(m.clone()); i });
                    if let Some(ad) = model.adapter.as_ref() {
                        fins.extend(ad.inkling2_sublayer_leaves(ip, true));
                    }
                    crate::checkpoint::register_inkling2_chunk(model, "ffn", ip, fins, &cur_next, move |snap, p| {
                        let _zero_pg = crate::lora::dropout_pass_guard(0);
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        let llc = ll_idx.and_then(|idx| ic.loop_layers.get(idx));
                        Ok(run_layer_ffn(
                            snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt,
                            &p[0], &p[fblo..fbhi], fmidx.map(|i| &p[i]), llc, None,
                        )?.0)
                    })?;
                    cur = cur_next;
                }
                Mutant::OmitCoreAttnLeaf if pass == 0 && ip == lp.core_start + 1 => {
                    let layer = &ink.layers[ip];
                    let ffn_inp = run_layer_attn(
                        model, ink, cfg, layer, il, ip, b, t, d, dt, Some(&cur), None, None, &blocks, msgs_opt.as_ref(), None, &tau, None,
                    )?
                    .ffn_inp;
                    let mut ins = vec![cur.clone()];
                    let blo = ins.len();
                    ins.extend(blocks.iter().cloned());
                    let bhi = ins.len();
                    let tau_c = tau.clone();
                    crate::checkpoint::register_inkling2_chunk(model, "attn", ip, ins, &ffn_inp, move |snap, p| {
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        Ok(run_layer_attn(snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt, Some(&p[0]), None, None, &p[blo..bhi], None, None, &tau_c, None)?.ffn_inp)
                    })?;
                    let (cur_next, _) = run_layer_ffn(model, ink, cfg, layer, il, ip, b, t, d, dt, &ffn_inp, &blocks, msgs_opt.as_ref(), None, None)?;
                    let mut fins = vec![ffn_inp];
                    let fblo = fins.len();
                    fins.extend(blocks.iter().cloned());
                    let fbhi = fins.len();
                    if let Some(ad) = model.adapter.as_ref() {
                        fins.extend(ad.inkling2_sublayer_leaves(ip, true));
                    }
                    crate::checkpoint::register_inkling2_chunk(model, "ffn", ip, fins, &cur_next, move |snap, p| {
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        Ok(run_layer_ffn(snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt, &p[0], &p[fblo..fbhi], None, None, None)?.0)
                    })?;
                    cur = cur_next;
                }
                Mutant::OverwriteCoreLeafLastPassOnly if pass + 1 < lp.num_passes && ip == lp.core_start + 1 => {
                    let layer = &ink.layers[ip];
                    let ll = ll_idx.and_then(|idx| ink.loop_layers.get(idx));
                    let ffn_inp = run_layer_attn(
                        model, ink, cfg, layer, il, ip, b, t, d, dt, Some(&cur), None, None, &blocks, msgs_opt.as_ref(), ll, &tau, None,
                    )?
                    .ffn_inp;
                    let mut ins = vec![cur.clone()];
                    let blo = ins.len();
                    ins.extend(blocks.iter().cloned());
                    let bhi = ins.len();
                    let midx = msgs_opt.as_ref().map(|m| { let i = ins.len(); ins.push(m.clone()); i });
                    let tau_c = tau.clone();
                    crate::checkpoint::register_inkling2_chunk(model, "attn", ip, ins, &ffn_inp, move |snap, p| {
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        let llc = ll_idx.and_then(|idx| ic.loop_layers.get(idx));
                        Ok(run_layer_attn(snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt, Some(&p[0]), None, None, &p[blo..bhi], midx.map(|i| &p[i]), llc, &tau_c, None)?.ffn_inp)
                    })?;
                    let (cur_next, _) = run_layer_ffn(model, ink, cfg, layer, il, ip, b, t, d, dt, &ffn_inp, &blocks, msgs_opt.as_ref(), ll, None)?;
                    let mut fins = vec![ffn_inp];
                    let fblo = fins.len();
                    fins.extend(blocks.iter().cloned());
                    let fbhi = fins.len();
                    let fmidx = msgs_opt.as_ref().map(|m| { let i = fins.len(); fins.push(m.clone()); i });
                    crate::checkpoint::register_inkling2_chunk(model, "ffn", ip, fins, &cur_next, move |snap, p| {
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        let llc = ll_idx.and_then(|idx| ic.loop_layers.get(idx));
                        Ok(run_layer_ffn(snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt, &p[0], &p[fblo..fbhi], fmidx.map(|i| &p[i]), llc, None)?.0)
                    })?;
                    cur = cur_next;
                }
                Mutant::WholeRunLayerChunk if !ip.is_multiple_of(cfg.attn_res_block_size) => {
                    let layer = &ink.layers[ip];
                    let ll = ll_idx.and_then(|idx| ink.loop_layers.get(idx));
                    let ffn_inp = run_layer_attn(
                        model, ink, cfg, layer, il, ip, b, t, d, dt, Some(&cur), None, None, &blocks, msgs_opt.as_ref(), ll, &tau, None,
                    )?
                    .ffn_inp;
                    let (cur_next, _) = run_layer_ffn(
                        model, ink, cfg, layer, il, ip, b, t, d, dt, &ffn_inp, &blocks, msgs_opt.as_ref(), ll, None,
                    )?;
                    let mut ins = vec![cur.clone()];
                    let blo = ins.len();
                    ins.extend(blocks.iter().cloned());
                    let bhi = ins.len();
                    let midx = msgs_opt.as_ref().map(|m| { let i = ins.len(); ins.push(m.clone()); i });
                    if let Some(ad) = model.adapter.as_ref() {
                        ins.extend(ad.inkling2_sublayer_leaves(ip, false));
                        ins.extend(ad.inkling2_sublayer_leaves(ip, true));
                    }
                    let tau_c = tau.clone();
                    crate::checkpoint::register_inkling2_chunk(model, "whole_layer", ip, ins, &cur_next, move |snap, p| {
                        let ic = snap.inkling2.as_deref().ok_or_else(|| Error::Internal("lost".into()))?;
                        let llc = ll_idx.and_then(|idx| ic.loop_layers.get(idx));
                        let msg_p = midx.map(|i| &p[i]);
                        let fi = run_layer_attn(
                            snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt, Some(&p[0]), None, None, &p[blo..bhi], msg_p, llc, &tau_c, None,
                        )?
                        .ffn_inp;
                        Ok(run_layer_ffn(snap, ic, &ic.config, &ic.layers[ip], il, ip, b, t, d, dt, &fi, &p[blo..bhi], msg_p, llc, None)?.0)
                    })?;
                    cur = cur_next;
                }
                _ => {
                    cur = run_layer(model, ink, cfg, il, ip, &cur, &mut blocks, msgs_opt.as_ref(), ll_idx, &tau, &mut state, true)?;
                }
            }
        }
    }
    for ip in lp.core_end..n_phys {
        cur = run_layer(model, ink, cfg, ip, ip, &cur, &mut blocks, None, None, &tau, &mut state, true)?;
    }
    let out_normed = norm_depth_block(&cur, &ink.unit_d)?;
    depth_mix_normed(&blocks, &out_normed, dt, &ink.output_res_query, model.effective_matmul())?
        .try_reshape(&[b * t, d])
}

fn grad_bits(grads: &[Array]) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for g in grads {
        out.extend(g.to_bits()?);
    }
    Ok(out)
}

/// T3: Verify non-equivalent mutants produce measurable bit drift against `ck = 0`:
/// (a) forcing `DropoutCtx` `pass = 0` on replay with `dropout > 0`,
/// (b) omitting `bank`/`bank_out_normed`, omitting a leaf, and overwriting instead of `+=` across passes,
/// (c) whole-`run_layer` chunking (two-use `blocks[k]` associativity drift).
#[test]
fn inkling2_grad_checkpoint_t3_non_equivalent_mutants_drift() -> Result<()> {
    let mut m = build_synth_loop_model(Device::Cpu, 8, 2, 6)?;
    let tokens = [1u32, 5, 9, 13, 17, 21];
    let primals = m.adapter.as_ref().ok_or_else(|| Error::Internal("adapter".into()))?.params();

    let eval_loss_and_grads = |model: &LlamaModel, mutant: Option<Mutant>| -> Result<(Vec<u32>, Vec<u32>)> {
        let _dg = model
            .adapter
            .as_ref()
            .ok_or_else(|| Error::Internal("adapter".into()))?
            .dropout_guard(0, 0)?;
        let (loss, gs) = crate::grad::value_and_grad(
            |_| {
                let h = match mutant {
                    None => {
                        let ink = model.inkling2.as_deref().ok_or_else(|| Error::Internal("ink".into()))?;
                        forward_hidden(model, ink, &tokens, 1, None)?
                    }
                    Some(mut_kind) => forward_hidden_mutant(model, &tokens, mut_kind)?,
                };
                let sq = h.try_binary(&h, BinaryOp::Mul)?;
                sq.try_sum(-1)?.try_sum(-1)
            },
            &primals,
        )?;
        Ok((loss.to_bits()?, grad_bits(&gs)?))
    };

    m.checkpoint_every = 0;
    let (l_ck0, g_ck0) = eval_loss_and_grads(&m, None)?;
    m.checkpoint_every = 1;
    let (l_ck1, g_ck1) = eval_loss_and_grads(&m, None)?;
    assert_eq!(l_ck1, l_ck0, "baseline ck=1 loss must match ck=0 at 0-ULP");
    assert_eq!(g_ck1, g_ck0, "baseline ck=1 grads must match ck=0 at 0-ULP");

    for (label, mutant) in [
        ("force_dropout_pass_zero_replay_only", Mutant::ForceDropoutPassZero),
        ("omit_msgs_bank_inputs", Mutant::OmitMsgsBankInputs),
        ("omit_core_attn_leaf", Mutant::OmitCoreAttnLeaf),
        ("overwrite_core_leaf_last_pass_only", Mutant::OverwriteCoreLeafLastPassOnly),
        ("whole_run_layer_chunk", Mutant::WholeRunLayerChunk),
    ] {
        let (l_mut, g_mut) = eval_loss_and_grads(&m, Some(mutant))?;
        assert_eq!(l_mut, l_ck0, "T3 mutant `{label}` must preserve identical primal-loss bits vs ck=0");
        assert_ne!(g_mut, g_ck0, "T3 mutant `{label}` must produce measurable gradient bit drift vs ck=0");
    }
    Ok(())
}
