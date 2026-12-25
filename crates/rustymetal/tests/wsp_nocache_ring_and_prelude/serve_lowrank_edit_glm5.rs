//! Slice 1 (`wsp-serve-lowrank-edit-glm5`) integration tests:
//! - Non-mutating `wsp-lowrank-edit-v1` mount on looped GLM-5.4 + MoE shared expert + MTP:
//!   `(0, 0, 0)` `0-ULP` base parity (single-slot, `B > 1` batch decode, MTP), GPU == CPU `0-ULP`
//!   under `ExecMode::Exact`, explicit `W + gain * P Q^T` match, zero base-weight mutation, and
//!   bad-shape refusal even when all gains are `0.0`.
//! - GLM-5 deferred refusals (`q_proj` unhooked, DoRA, train, `merge_into`) with exact strings.
//! - End-to-end `serve_with_listener` with `ServeConfig::wsp_patch` (`wsp-lowrank-edit-v1`):
//!   `GET /lora-adapters` -> `200 []`, `POST /lora-adapters` & per-request `"lora"` (even `[]`)
//!   -> HTTP `400` with exact pinned strings, additive MTP active, `wsp_patch_digest == None`.

use super::tmp_path::TmpPath;
use reference::rng::Rng;
use rustymetal::deepseek2::{DeepSeek2Config, MlaQueryProj};
use rustymetal::glm5::model::{
    Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5Extra, Glm5IdxNorm, Glm5Layer, Glm5LayerKind,
    Glm5Mixer,
};
use rustymetal::glm5::{Glm5LoopConfig, Glm5LoopGate, Glm5MtpBlock, Glm5MtpHead, Glm5MtpHnorm};
use rustymetal::lora::{LoraAdapter, LoraConfig, Targets, override_lowrank_overlay};
use rustymetal::moe::{Experts, SharedExpert, SparseMoe};
use rustymetal::nn::{
    Config, FeedForward, Linear, LlamaModel, Mlp, Projections, RmsNorm, Weights,
};
use rustymetal::rope::Scaling;
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::{
    DiscoverRegion, EditModule, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata,
    LowRankEditTarget, LowRankEditV1, WspScaleArgs, build_lowrank_overlay_from_edit,
    load_lowrank_edit_overlay, save_lowrank_edit_v1_atomic,
};
use rustymetal::{Array, Device, Error, ExecMode, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;

fn det_arr(seed: u64, shape: &[usize], scale: f32, bias: f32, dev: Device) -> Result<Array> {
    let mut rng = Rng::new(seed);
    let vals: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|_| rng.uniform(-1.0, 1.0) * scale + bias)
        .collect();
    Array::from_slice(&vals, shape, dev)
}

fn tiny_moe_with_shared(seed: u64, d: usize, ff: usize, dev: Device) -> Result<FeedForward> {
    let lin = |s: u64, out_f: usize, in_f: usize| -> Result<Linear> {
        Ok(Linear::Dense { w: det_arr(s, &[out_f, in_f], 0.15, 0.0, dev)?, bias: None })
    };
    let (n_exp, e_ff) = (2usize, 8usize);
    Ok(FeedForward::Moe(Box::new(SparseMoe {
        router: lin(seed, n_exp, d)?,
        gate: Experts::Dense { w: det_arr(seed + 1, &[n_exp, e_ff, d], 0.15, 0.0, dev)? },
        up: Experts::Dense { w: det_arr(seed + 2, &[n_exp, e_ff, d], 0.15, 0.0, dev)? },
        down: Experts::Dense { w: det_arr(seed + 3, &[n_exp, d, e_ff], 0.15, 0.0, dev)? },
        top_k: 1,
        norm_topk_prob: true,
        shared: Some(SharedExpert {
            mlp: Mlp {
                gate_up: Projections::new(vec![lin(seed + 4, ff, d)?, lin(seed + 5, ff, d)?])?,
                down: lin(seed + 6, d, ff)?,
            },
            gate: None,
        }),
        sigmoid_pre_input: false,
        v3_routing: Default::default(),
        exp_probs_b: None,
    })))
}

pub(super) fn build_synth_glm_loop_with_mtp(dev: Device) -> Result<LlamaModel> {
    let (vocab, d, q_rank, h, d_nope, d_r, d_c, d_v, ff) = (32usize, 16, 8, 2, 4, 4, 8, 4, 24);
    let (idx_h, idx_d, idx_rd) = (2usize, 8usize, 4usize);
    let lin = |seed: u64, out_f: usize, in_f: usize| -> Result<Linear> {
        Ok(Linear::Dense { w: det_arr(seed, &[out_f, in_f], 0.18, 0.0, dev)?, bias: None })
    };
    let norm = |seed: u64, dim: usize| -> Result<RmsNorm> {
        Ok(RmsNorm::new(det_arr(seed, &[dim], 0.08, 1.0, dev)?, 1e-5))
    };
    let mk_idx = |seed: u64| -> Result<Glm5DsaIndexer> {
        Ok(Glm5DsaIndexer {
            q_proj: lin(seed, idx_h * idx_d, q_rank)?,
            k_proj: lin(seed + 1, idx_d, d)?,
            k_norm: Some(Glm5IdxNorm::Layer {
                weight: det_arr(seed + 2, &[idx_d], 0.08, 1.0, dev)?,
                bias: det_arr(seed + 3, &[idx_d], 0.05, 0.02, dev)?,
                eps: 1e-6,
            }),
            head_weights: lin(seed + 4, idx_h, d)?,
            num_heads: idx_h,
            head_dim: idx_d,
            topk: 8,
            kpool: 1,
            always_select_tail: false,
            q_from_q_lora: true,
            weights_scale: reference::ops::rsqrt(idx_h as f32),
            score_scale: reference::ops::rsqrt(idx_d as f32),
            hadamard: true,
            rope_dim: idx_rd,
            rope_traditional: true,
            rope_at_tail: false,
        })
    };
    let mk_dsa = |seed: u64, with_idx: bool, sg: Option<usize>| -> Result<Glm5DsaBlock> {
        Ok(Glm5DsaBlock {
            q_proj: MlaQueryProj::LowRank {
                q_a: lin(seed + 1, q_rank, d)?,
                q_a_norm: norm(seed + 2, q_rank)?,
                q_b: lin(seed + 3, h * (d_nope + d_r), q_rank)?,
            },
            kv_a: lin(seed + 4, d_c + d_r, d)?,
            kv_a_norm: norm(seed + 5, d_c)?,
            w_uk: det_arr(seed + 6, &[h, d_nope, d_c], 0.18, 0.0, dev)?,
            w_uv: det_arr(seed + 7, &[h, d_c, d_v], 0.18, 0.0, dev)?,
            o_proj: lin(seed + 8, d, h * d_v)?,
            indexer: if with_idx { Some(mk_idx(seed + 9)?) } else { None },
            share_group: sg,
        })
    };
    let mk_layer = |seed: u64, with_idx: bool, sg: Option<usize>, moe: bool| -> Result<Glm5Layer> {
        let mlp = if moe {
            tiny_moe_with_shared(seed + 21, d, ff, dev)?
        } else {
            FeedForward::Dense(Mlp {
                gate_up: Projections::new(vec![lin(seed + 21, ff, d)?, lin(seed + 22, ff, d)?])?,
                down: lin(seed + 23, d, ff)?,
            })
        };
        Ok(Glm5Layer {
            input_norm: norm(seed, d)?,
            mixer: Glm5Mixer::Dsa(Box::new(mk_dsa(seed, with_idx, sg)?)),
            attn_mhc: None,
            post_attn_norm: norm(seed + 20, d)?,
            mlp,
            ffn_mhc: None,
        })
    };
    let layers = vec![
        mk_layer(100, true, None, false)?,
        mk_layer(200, true, None, false)?,
        mk_layer(300, true, None, false)?,
        mk_layer(400, true, Some(10), true)?,
        mk_layer(500, false, Some(10), false)?,
    ];
    let loop_gates = vec![
        Glm5LoopGate {
            weight: det_arr(600, &[1, d], 0.2, 0.05, dev)?,
            bias: det_arr(601, &[1], 0.1, 0.15, dev)?,
        },
        Glm5LoopGate {
            weight: det_arr(610, &[1, d], 0.2, -0.05, dev)?,
            bias: det_arr(611, &[1], 0.1, -0.1, dev)?,
        },
    ];
    let mtp_blk = Glm5MtpBlock {
        enorm: norm(1600, d)?,
        hnorm: Glm5MtpHnorm::Single(norm(1601, d)?),
        eh_proj: lin(1602, d, 2 * d)?,
        input_norm: norm(1603, d)?,
        dsa: mk_dsa(1604, true, None)?,
        post_attn_norm: norm(1620, d)?,
        mlp: tiny_moe_with_shared(1630, d, ff, dev)?,
        head_norm: None,
        head_proj: None,
    };
    let mla = DeepSeek2Config {
        q_lora_rank: Some(q_rank),
        kv_lora_rank: d_c,
        qk_nope_head_dim: d_nope,
        qk_rope_head_dim: d_r,
        v_head_dim: d_v,
        num_heads: h,
        attn_scale: 1.0f32 / ((d_nope + d_r) as f32).sqrt(),
        rope_traditional: true,
        mistral4: false,
        exact_moe_down: false,
    };
    let g5_cfg = Glm5Config {
        mla,
        layer_types: vec![Glm5LayerKind::Dsa; 5],
        hc_mult: 1,
        mhc_sinkhorn_iters: 1,
        index_num_heads: idx_h,
        index_head_dim: idx_d,
        index_rope_dim: idx_rd,
        index_rope_traditional: true,
        index_rope_at_tail: false,
        index_k_norm_eps: 1e-6,
        index_weights_scale: reference::ops::rsqrt(idx_h as f32),
        index_score_scale: reference::ops::rsqrt(idx_d as f32),
        index_hadamard: true,
        index_topk: 8,
        index_kpool: 1,
        index_kpool_always_select_tail: false,
        index_share_for_mtp_iteration: false,
        index_share_groups: vec![None, None, None, Some(10), Some(10)],
        kda_num_k_heads: 1,
        kda_num_v_heads: 1,
        kda_head_k_dim: 4,
        kda_head_v_dim: 4,
        kda_conv_kernel: 2,
        mla_nope: false,
        loop_cfg: Some(Glm5LoopConfig {
            loop_start: 1,
            loop_end: 3,
            loop_cycles: 2,
            loop_swa_window: 8,
            loop_gate_norm_cast_bf16: false,
        }),
    };
    let cfg = Config {
        vocab_size: vocab,
        hidden_size: d,
        num_layers: 5,
        num_heads: h,
        num_kv_heads: 1,
        head_dim: d_nope + d_r,
        intermediate_size: ff,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: Scaling::None,
        tie_word_embeddings: Some(false),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    let mut map = HashMap::new();
    map.insert("model.embed_tokens.weight".into(), det_arr(1, &[vocab, d], 0.2, 0.0, dev)?);
    map.insert("model.norm.weight".into(), det_arr(2, &[d], 0.08, 1.0, dev)?);
    map.insert("lm_head.weight".into(), det_arr(3, &[vocab, d], 0.2, 0.0, dev)?);
    let mut init_cfg = cfg.clone();
    init_cfg.num_layers = 0;
    let mut m = LlamaModel::from_weights(init_cfg, &Weights::from_arrays(map), dev)?;
    m.config = cfg;
    m.glm5 = Some(Box::new(Glm5Extra {
        config: g5_cfg,
        layers,
        loop_gates,
        mtp: Some(Box::new(Glm5MtpHead { blocks: vec![mtp_blk] })),
    }));
    m.exec_mode = ExecMode::Exact;
    Ok(m)
}

pub(super) fn build_test_edit(w0: &str) -> Result<LowRankEditV1> {
    let r = 2usize;
    let (d, hv, ff) = (16usize, 8usize, 24usize);
    let make = |seed: u64, n: usize| -> Result<Vec<f32>> { det_arr(seed, &[n], 0.25, 0.0, Device::Cpu)?.to_vec() };
    let mut region_map = BTreeMap::new();
    region_map.insert("layer1.self_attn.o_proj".into(), DiscoverRegion::Loop);
    region_map.insert("layer3.mlp.shared_experts.down_proj".into(), DiscoverRegion::Coda);
    region_map.insert("layer5.self_attn.o_proj".into(), DiscoverRegion::Mtp78);
    region_map.insert("layer5.mlp.shared_experts.down_proj".into(), DiscoverRegion::Mtp78);
    Ok(LowRankEditV1 {
        meta: LowRankEditMetadata {
            format: LOWRANK_EDIT_FORMAT_VERSION.into(),
            w0_sha256: w0.into(),
            rank: r,
            targets: region_map,
            model_arch: "glm_loop".into(),
            exec_mode: "exact".into(),
            harmful_sha256: "b".repeat(64),
            benign_sha256: "c".repeat(64),
            tokenizer_sha256: "d".repeat(64),
        },
        targets: vec![
            LowRankEditTarget {
                name: "layer1.self_attn.o_proj".into(),
                layer: 1,
                module: EditModule::AttnOut,
                region: DiscoverRegion::Loop,
                out_features: d,
                in_features: hv,
                rank: r,
                p_f32: make(2101, d * r)?,
                q_f32: make(2102, hv * r)?,
            },
            LowRankEditTarget {
                name: "layer3.mlp.shared_experts.down_proj".into(),
                layer: 3,
                module: EditModule::SharedExpert,
                region: DiscoverRegion::Coda,
                out_features: d,
                in_features: ff,
                rank: r,
                p_f32: make(2103, d * r)?,
                q_f32: make(2104, ff * r)?,
            },
            LowRankEditTarget {
                name: "layer5.self_attn.o_proj".into(),
                layer: 5,
                module: EditModule::AttnOut,
                region: DiscoverRegion::Mtp78,
                out_features: d,
                in_features: hv,
                rank: r,
                p_f32: make(2105, d * r)?,
                q_f32: make(2106, hv * r)?,
            },
            LowRankEditTarget {
                name: "layer5.mlp.shared_experts.down_proj".into(),
                layer: 5,
                module: EditModule::SharedExpert,
                region: DiscoverRegion::Mtp78,
                out_features: d,
                in_features: ff,
                rank: r,
                p_f32: make(2107, d * r)?,
                q_f32: make(2108, ff * r)?,
            },
        ],
    })
}

fn add_pq_explicit(lin: &mut Linear, p: &[f32], q: &[f32], out_f: usize, in_f: usize, r: usize, gain: f32) -> Result<()> {
    let Linear::Dense { w, .. } = lin else {
        return Err(Error::Internal("expected dense linear".into()));
    };
    let dev = w.device();
    let mut vals = w.to_vec()?;
    for row in 0..out_f {
        for col in 0..in_f {
            let mut acc = 0.0f64;
            for k in 0..r {
                acc += f64::from(p[row * r + k]) * f64::from(q[col * r + k]);
            }
            vals[row * in_f + col] += (acc * f64::from(gain)) as f32;
        }
    }
    *w = Array::from_slice(&vals, &[out_f, in_f], dev)?;
    Ok(())
}

fn to_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub(super) fn run_trunk_and_mtp(model: &LlamaModel, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut cache = model.new_cache();
    cache.set_mtp_capture(true);
    let logits = model.forward(tokens, &mut cache, true)?.to_vec()?;
    let hc = cache.take_mtp_hidden().ok_or_else(|| Error::Internal("missing mtp hidden".into()))?;
    let g5 = model.glm5.as_deref().ok_or_else(|| Error::Internal("missing glm5".into()))?;
    let mtp = g5.mtp.as_ref().ok_or_else(|| Error::Internal("missing mtp".into()))?;
    let mut st = mtp.new_state(cache.config().for_draft());
    let last_h = hc.try_slice(1, tokens.len() - 1, tokens.len())?;
    // Propose 2 draft steps so step 1 projects step 0's post-(o_proj + shared_experts.down_proj)
    // hidden state into `st.mla_kv[0]` slot 1, giving continuous float sensitivity for MTP hooks.
    let _draft = mtp.propose_draft_with_sampling(model, &last_h, tokens[0], &mut st, &[], 2, None, None, 0.0)?;
    let kv = st
        .arrays()
        .first()
        .ok_or_else(|| Error::Internal("missing mtp mla_kv".into()))?
        .try_slice(2, 0, 2)?
        .to_vec()?;
    Ok((logits, kv))
}

#[test]
fn glm5_lowrank_overlay_exact_zero_gain_batch_and_mtp() -> Result<()> {
    let _guard = super::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("serve-lowrank-glm5", "exact");
    let edit_path = tmp.join("edit.safetensors");
    let edit = build_test_edit(&"a".repeat(64))?;
    save_lowrank_edit_v1_atomic(&edit_path, &edit, &[])?;

    let cpu_m = build_synth_glm_loop_with_mtp(Device::Cpu)?;
    let gpu_m = build_synth_glm_loop_with_mtp(Device::Gpu)?;
    let tokens = [1u32, 3, 5, 2];
    let s0 = [1u32, 3, 5];
    let s1 = [2u32, 4];

    let (base_trunk, base_mtp) = run_trunk_and_mtp(&cpu_m, &tokens)?;
    let mut c_bs0 = cpu_m.new_cache();
    let mut c_bs1 = cpu_m.new_cache();
    let base_batch = cpu_m
        .forward_batch_tokens_selected(&[&s0[..], &s1[..]], &mut [&mut c_bs0, &mut c_bs1], false, &[false, false])?
        .to_vec()?;

    // 1. (0, 0, 0) scales are 0-ULP bit-identical to base across single-slot, B>1 batch, and MTP.
    let zero_scales = WspScaleArgs { scale: Some(-0.0), ..Default::default() };
    let (z_ov, _sha, z_bits) = load_lowrank_edit_overlay(&cpu_m, None, &edit_path, &zero_scales, false)?;
    assert_eq!(z_bits, [0, 0, 0]);
    let (z_trunk, z_mtp, z_batch) = {
        let _g = override_lowrank_overlay(Some(&z_ov));
        let (t, mtp) = run_trunk_and_mtp(&cpu_m, &tokens)?;
        let mut cb0 = cpu_m.new_cache();
        let mut cb1 = cpu_m.new_cache();
        let b = cpu_m
            .forward_batch_tokens_selected(&[&s0[..], &s1[..]], &mut [&mut cb0, &mut cb1], false, &[false, false])?
            .to_vec()?;
        (t, mtp, b)
    };
    assert_eq!(to_bits(&base_trunk), to_bits(&z_trunk), "(0,0,0) trunk must be 0-ULP vs base");
    assert_eq!(to_bits(&base_mtp), to_bits(&z_mtp), "(0,0,0) MTP must be 0-ULP vs base");
    assert_eq!(to_bits(&base_batch), to_bits(&z_batch), "(0,0,0) batch must be 0-ULP vs base");
    assert!(cpu_m.adapter.is_none());
    assert!(!cpu_m.wsp_mutated());
    assert_eq!(cpu_m.wsp_patch_digest(), None);

    // 2. Bad shape is STILL refused even when scales are (0, 0, 0).
    let mut bad_edit = edit.clone();
    bad_edit.targets[0].in_features = 4;
    bad_edit.targets[0].q_f32.truncate(8);
    assert!(build_lowrank_overlay_from_edit(&cpu_m, &bad_edit, &zero_scales, false).is_err());

    // 3. Non-zero scales: Exact GPU == CPU 0-ULP, B>1 batch == single-slot 0-ULP, explicit W + gain*PQ^T match.
    let scales = WspScaleArgs {
        scale: Some(1.0),
        loop_scale: Some(0.75),
        coda_scale: Some(0.5),
        mtp_scale: Some(1.25),
    };
    let (cpu_ov, _, _) = load_lowrank_edit_overlay(&cpu_m, None, &edit_path, &scales, false)?;
    let (gpu_ov, _, _) = load_lowrank_edit_overlay(&gpu_m, None, &edit_path, &scales, false)?;

    let (cpu_trunk, cpu_mtp) = {
        let _g = override_lowrank_overlay(Some(&cpu_ov));
        run_trunk_and_mtp(&cpu_m, &tokens)?
    };
    let (gpu_trunk, gpu_mtp) = {
        let _g = override_lowrank_overlay(Some(&gpu_ov));
        run_trunk_and_mtp(&gpu_m, &tokens)?
    };
    assert_ne!(to_bits(&base_trunk), to_bits(&cpu_trunk), "non-zero trunk scales must affect logits");
    assert_ne!(to_bits(&base_mtp), to_bits(&cpu_mtp), "non-zero MTP scale must affect MTP logits");
    assert_eq!(to_bits(&cpu_trunk), to_bits(&gpu_trunk), "Exact GPU == CPU trunk must be 0-ULP");
    assert_eq!(to_bits(&cpu_mtp), to_bits(&gpu_mtp), "Exact GPU == CPU MTP must be 0-ULP");

    let (single_0, single_1, batch_out) = {
        let _g = override_lowrank_overlay(Some(&cpu_ov));
        let mut cs0 = cpu_m.new_cache();
        let mut cs1 = cpu_m.new_cache();
        let mut cb0 = cpu_m.new_cache();
        let mut cb1 = cpu_m.new_cache();
        let l0 = cpu_m.forward(&s0, &mut cs0, true)?.to_vec()?;
        let l1 = cpu_m.forward(&s1, &mut cs1, true)?.to_vec()?;
        let b = cpu_m
            .forward_batch_tokens_selected(&[&s0[..], &s1[..]], &mut [&mut cb0, &mut cb1], false, &[false, false])?
            .to_vec()?;
        (l0, l1, b)
    };
    let v = cpu_m.config.vocab_size;
    assert_eq!(to_bits(&single_0), to_bits(&batch_out[..v]), "batch slot 0 must match single 0-ULP");
    assert_eq!(to_bits(&single_1), to_bits(&batch_out[v..2 * v]), "batch slot 1 must match single 0-ULP");

    // Explicit W + region_gain * P Q^T comparison.
    let mut exp_m = build_synth_glm_loop_with_mtp(Device::Cpu)?;
    {
        let g5 = exp_m.glm5.as_mut().unwrap();
        if let Glm5Mixer::Dsa(d) = &mut g5.layers[1].mixer {
            add_pq_explicit(&mut d.o_proj, &edit.targets[0].p_f32, &edit.targets[0].q_f32, 16, 8, 2, 0.75)?;
        }
        if let FeedForward::Moe(moe) = &mut g5.layers[3].mlp
            && let Some(sh) = &mut moe.shared
        {
            add_pq_explicit(&mut sh.mlp.down, &edit.targets[1].p_f32, &edit.targets[1].q_f32, 16, 24, 2, 0.5)?;
        }
        if let Some(mtp) = &mut g5.mtp {
            add_pq_explicit(&mut mtp.blocks[0].dsa.o_proj, &edit.targets[2].p_f32, &edit.targets[2].q_f32, 16, 8, 2, 1.25)?;
            if let FeedForward::Moe(moe) = &mut mtp.blocks[0].mlp
                && let Some(sh) = &mut moe.shared
            {
                add_pq_explicit(&mut sh.mlp.down, &edit.targets[3].p_f32, &edit.targets[3].q_f32, 16, 24, 2, 1.25)?;
            }
        }
    }
    let (exp_trunk, exp_mtp) = run_trunk_and_mtp(&exp_m, &tokens)?;
    let trunk_diff = reference::check::max_abs_diff(&cpu_trunk, &exp_trunk);
    let mtp_diff = reference::check::max_abs_diff(&cpu_mtp, &exp_mtp);
    assert!(trunk_diff < 1e-4, "trunk diff {trunk_diff}");
    assert!(mtp_diff < 1e-4, "mtp diff {mtp_diff}");

    // Base weights untouched after guard drops.
    let (after_trunk, after_mtp) = run_trunk_and_mtp(&cpu_m, &tokens)?;
    assert_eq!(to_bits(&base_trunk), to_bits(&after_trunk));
    assert_eq!(to_bits(&base_mtp), to_bits(&after_mtp));
    assert!(!cpu_m.wsp_mutated());
    assert_eq!(cpu_m.wsp_patch_digest(), None);
    Ok(())
}

#[test]
fn glm5_dora_merge_train_and_unhooked_refusals() -> Result<()> {
    let _guard = super::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = build_synth_glm_loop_with_mtp(Device::Cpu)?;
    let unhooked = LoraAdapter::new(&m, LoraConfig::default()).err().unwrap().to_string();
    assert_eq!(unhooked, "unsupported: LoRA module model.layers.0.self_attn.q_proj is not yet supported on GLM-5 models");

    let dora_cfg = LoraConfig {
        use_dora: true,
        target_modules: Targets::Modules(vec!["o_proj".into()]),
        ..LoraConfig::default()
    };
    let dora_err = LoraAdapter::new(&m, dora_cfg).err().unwrap().to_string();
    assert_eq!(dora_err, "unsupported: DoRA is not yet supported on GLM-5 models");

    let o_cfg = LoraConfig {
        target_modules: Targets::Modules(vec!["o_proj".into()]),
        ..LoraConfig::default()
    };
    let ad = LoraAdapter::new(&m, o_cfg)?;
    let merge_err = ad.merge_into(&mut m, None).err().unwrap().to_string();
    assert_eq!(merge_err, "unsupported: LoRA merge_into does not support GLM-5 models");

    m.adapter = Some(ad);
    let train_err = rustymetal::lora::LoraTrainer::new(&m, 1e-3, 0.0).err().unwrap().to_string();
    assert_eq!(train_err, "unsupported: LoRA / IA3 / DPO training is not yet supported on GLM-5 models (inference overlays only)");
    Ok(())
}

fn http_req(addr: std::net::SocketAddr, req: &str) -> Result<String> {
    let mut s = TcpStream::connect(addr).map_err(|e| Error::Io(e.to_string()))?;
    s.write_all(req.as_bytes()).map_err(|e| Error::Io(e.to_string()))?;
    let mut resp = String::new();
    s.read_to_string(&mut resp).map_err(|e| Error::Io(e.to_string()))?;
    Ok(resp)
}

fn tiny_tokenizer_32() -> Result<Tokenizer> {
    let chars = b"abcdefghijklmnopqrstuvwxyz012345";
    let vocab: Vec<String> = chars
        .iter()
        .enumerate()
        .map(|(i, &b)| format!("\"{}\":{i}", b as char))
        .collect();
    let json = format!(
        r#"{{"version":"1.0","pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false}},"decoder":{{"type":"ByteLevel"}},"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_json(&rustymetal::json::parse(&json)?)
}

#[test]
fn serve_wsp_lowrank_edit_http_mtp_and_lora_refusals() -> Result<()> {
    let _guard = super::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("serve-lowrank-http", "case");
    let edit_path = tmp.join("edit.safetensors");
    save_lowrank_edit_v1_atomic(&edit_path, &build_test_edit(&"c".repeat(64))?, &[])?;

    let model = build_synth_glm_loop_with_mtp(Device::Cpu)?;
    let tok = tiny_tokenizer_32()?;
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let addr = listener.local_addr().map_err(|e| Error::Io(e.to_string()))?;
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        slots: 2,
        ctx_size: 32,
        prefill_chunk: 16,
        mtp_draft_k: Some(1),
        wsp_patch: Some(edit_path),
        wsp_scales: WspScaleArgs {
            scale: Some(0.5),
            loop_scale: Some(0.75),
            coda_scale: Some(0.5),
            mtp_scale: Some(1.0),
        },
        ..Default::default()
    };

    struct JoinOnDrop<H, T> {
        handle: Option<H>,
        thread: Option<std::thread::JoinHandle<T>>,
        shutdown: fn(&H),
    }
    impl<H, T> Drop for JoinOnDrop<H, T> {
        fn drop(&mut self) {
            if let Some(h) = self.handle.take() {
                (self.shutdown)(&h);
            }
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    let srv = std::thread::spawn(move || serve_with_listener(listener, &model, &tok, cfg, Some(tx)));
    let mut srv_guard = JoinOnDrop {
        handle: None,
        thread: Some(srv),
        shutdown: |h: &rustymetal::serve::ShutdownHandle| h.shutdown(),
    };
    srv_guard.handle = Some(rx.recv().map_err(|e| Error::Internal(format!("serve ready: {e}")))?);

    // 1. GET /lora-adapters returns 200 [].
    let get_la = http_req(
        addr,
        "GET /lora-adapters HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )?;
    assert!(get_la.starts_with("HTTP/1.1 200 OK"), "{get_la}");
    assert!(get_la.ends_with("[]"), "{get_la}");

    // 2. Completion runs cleanly with additive low-rank overlay + MTP active.
    let body = r#"{"prompt":"ab","max_tokens":4,"temperature":0.0,"stream":false}"#;
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let resp = http_req(addr, &req)?;
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");

    // 3. Per-request "lora" (even []) returns HTTP 400 with exact pinned string.
    for bad_body in [
        r#"{"prompt":"a","max_tokens":2,"lora":[]}"#,
        r#"{"prompt":"a","max_tokens":2,"lora":[{"id":0,"scale":1.0}]}"#,
    ] {
        let r = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_body.len(),
            bad_body
        );
        let res = http_req(addr, &r)?;
        assert!(res.starts_with("HTTP/1.1 400"), "{res}");
        assert!(
            res.contains("serve: per-request \\\"lora\\\" cannot be combined with a wsp-lowrank-edit-v1 --wsp-patch overlay"),
            "{res}"
        );
    }

    // 4. POST /lora-adapters returns HTTP 400 with exact pinned string.
    let la_body = r#"[{"id":0,"scale":1.0}]"#;
    let la_req = format!(
        "POST /lora-adapters HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        la_body.len(),
        la_body
    );
    let la_res = http_req(addr, &la_req)?;
    assert!(la_res.starts_with("HTTP/1.1 400"), "{la_res}");
    assert!(
        la_res.contains("serve: /lora-adapters cannot be modified while a wsp-lowrank-edit-v1 --wsp-patch overlay is active"),
        "{la_res}"
    );

    if let Some(h) = srv_guard.handle.take() {
        h.shutdown();
    }
    let (_, engine_res) = srv_guard
        .thread
        .take()
        .ok_or_else(|| Error::Internal("missing serve thread".into()))?
        .join()
        .map_err(|_| Error::Internal("serve thread panicked".into()))??;
    engine_res?;
    drop(srv_guard);
    Ok(())
}
