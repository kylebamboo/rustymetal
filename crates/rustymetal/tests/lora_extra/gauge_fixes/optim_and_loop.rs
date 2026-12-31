//! G9 (`AdamW::wd_mults` 0-ULP invariance & trainer wiring) and G10 (Inkling 2 Loop LR scaling &
//! per-pass Philox dropout keys).

use super::{build_dense_model, mk_arr};
use rustymetal::dpo::{DpoConfig, DpoTrainer};
use rustymetal::finetune::{FullTrainConfig, FullTrainer};
use rustymetal::inkling2::{
    Inkling2AttnKind, Inkling2Config, Inkling2Controller, Inkling2Extra, Inkling2Layer,
    Inkling2LoopConfig, Inkling2LoopLayer, Inkling2Moe, ShortConvWeight,
};
use rustymetal::json;
use rustymetal::lora::{
    Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, Module, Targets, completion_mask,
};
use rustymetal::moe::Experts;
use rustymetal::nn::{Config, Linear, LlamaModel, Projections, RmsNorm, Weights};
use rustymetal::optim::AdamW;
use rustymetal::{Array, Device};
use std::collections::HashMap;

/// G9: `AdamW::wd_mults` validation errors, 5-step zero-grad 0-ULP invariance on `wd_mult = 0.0`
/// vs `(1 - lr * wd)^5` decay on `wd_mult = 1.0`, and full/LoRA/DoRA/IA³/DPO trainer wiring.
#[test]
fn g9_adamw_wd_mults_zero_grad_0ulp_invariance_and_trainer_wiring() {
    let p0 = Array::from_slice(&[1.0f32, -2.0], &[2], Device::Cpu).unwrap();
    let p1 = Array::from_slice(&[0.5f32, 1.5], &[2], Device::Cpu).unwrap();
    let g0 = Array::from_slice(&[0.0f32, 0.0], &[2], Device::Cpu).unwrap();
    let mut opt = AdamW::new(&[p0.clone(), p1.clone()], 0.1, 0.1).unwrap();
    assert_eq!(opt.wd_mults(), None);

    let assert_inv_arg = |res: rustymetal::Result<()>, want: &str| match res {
        Err(rustymetal::Error::InvalidArgument(msg)) => assert_eq!(msg, want),
        other => panic!("expected InvalidArgument({want:?}), got {other:?}"),
    };
    assert_inv_arg(
        opt.set_wd_mults(vec![1.0]),
        "AdamW: wd_mults length 1 does not match parameter count 2",
    );
    assert_inv_arg(
        opt.set_wd_mults(vec![1.0, -0.1]),
        "AdamW: wd_mults[1] = -0.1 must be finite and >= 0",
    );
    assert_inv_arg(
        opt.set_wd_mults(vec![f32::NAN, 1.0]),
        "AdamW: wd_mults[0] = NaN must be finite and >= 0",
    );

    let mut opt_nan_wd = AdamW::new(std::slice::from_ref(&p0), 0.1, f32::NAN)
        .unwrap()
        .with_wd_mults(vec![1.0])
        .unwrap();
    assert_inv_arg(
        opt_nan_wd.step(std::slice::from_ref(&p0), std::slice::from_ref(&g0)).map(|_| ()),
        "AdamW: base weight_decay NaN is not finite",
    );
    assert_eq!(opt_nan_wd.steps(), 0);

    let mut opt_ov = AdamW::new(std::slice::from_ref(&p0), 0.1, 1e38)
        .unwrap()
        .with_wd_mults(vec![100.0])
        .unwrap();
    assert_inv_arg(
        opt_ov.step(std::slice::from_ref(&p0), std::slice::from_ref(&g0)).map(|_| ()),
        &format!("AdamW: effective weight_decay (weight_decay={} * wd_mults[0]={}) overflowed f32", 1e38f32, 100.0f32),
    );
    assert_eq!(opt_ov.steps(), 0);

    opt.set_wd_mults(vec![1.0, 0.0]).unwrap();
    assert_eq!(opt.wd_mults(), Some(&[1.0f32, 0.0][..]));
    opt.clear_wd_mults();
    assert_eq!(opt.wd_mults(), None);

    let check_five_zero_grad_steps = |opt_init: &AdamW, params_init: &[Array], label: &str| {
        let mults = opt_init.wd_mults().expect("trainer must install wd_mults");
        assert_eq!(mults.len(), params_init.len(), "{label}: wd_mults len mismatch");
        let mut opt = opt_init.clone();
        opt.lr = 0.1;
        opt.weight_decay = 0.1;
        let zeros: Vec<Array> = params_init
            .iter()
            .map(|p| Array::scalar(0.0, p.device()).unwrap().try_broadcast_to(p.shape()).unwrap().try_contiguous().unwrap())
            .collect();
        let mut cur = params_init.to_vec();
        for _ in 0..5 {
            cur = opt.step(&cur, &zeros).unwrap();
            let refs: Vec<&Array> = cur.iter().chain(opt.state()).collect();
            rustymetal::eval(&refs).unwrap();
        }
        let decay5 = (1.0f64 - 0.1 * 0.1).powi(5) as f32;
        for (k, ((p0, p5), &m)) in params_init.iter().zip(&cur).zip(mults).enumerate() {
            let b0 = p0.to_bits().unwrap();
            let b5 = p5.to_bits().unwrap();
            if m == 0.0 {
                assert_eq!(b0, b5, "{label}: param[{k}] with wd_mult=0.0 drifted under zero-grad AdamW");
            } else {
                assert_eq!(m, 1.0, "{label}: unexpected wd_mult {m} at param[{k}]");
                let v0 = p0.to_vec().unwrap();
                let v5 = p5.to_vec().unwrap();
                assert_eq!(v0.len(), v5.len());
                let max_err = reference::check::max_finite_f32(
                    v0.iter().zip(&v5).map(|(&a, &b)| (b - a * decay5).abs()),
                );
                assert!(max_err < 1e-5, "{label}: param[{k}] decay mismatch: max_err={max_err}");
            }
        }
    };

    for dev in [Device::Gpu, Device::Cpu] {
        let (_, _, m_dense) = build_dense_model(901, 1, true, true, false, dev);
        let ft = FullTrainer::new(
            &m_dense,
            FullTrainConfig { lr: 0.1, weight_decay: 0.1, freeze_embed: false, memory_budget_bytes: Some(u64::MAX) },
        )
        .unwrap();
        for (p, &m) in ft.params().iter().zip(ft.opt.wd_mults().unwrap()) {
            assert_eq!(m, if p.ndim() == 1 { 0.0 } else { 1.0 });
        }
        check_five_zero_grad_steps(&ft.opt, &ft.params(), &format!("FullTrainer dense {dev:?}"));

        // Hybrid Qwen3.5: zc_raw norms -> 1.0; LinDtBias, LinALog, LinNorm -> 0.0.
        let d = 16usize;
        let hyb_cfg = Config::from_json(
            &json::parse(
                r#"{
                    "architectures": ["Qwen3_5ForCausalLM"],
                    "model_type": "qwen3_5_text",
                    "hidden_size": 16,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "intermediate_size": 24,
                    "vocab_size": 32,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "tie_word_embeddings": true,
                    "layer_types": ["linear_attention"],
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 4,
                    "linear_num_value_heads": 2,
                    "linear_value_head_dim": 4,
                    "linear_conv_kernel_dim": 4
                }"#,
            )
            .unwrap(),
        )
        .unwrap();
        let mut ha = HashMap::new();
        ha.insert("model.embed_tokens.weight".into(), mk_arr(1, &[32, d], 0.3, 0.0, dev));
        ha.insert("model.layers.0.input_layernorm.weight".into(), mk_arr(2, &[d], 0.1, 0.0, dev));
        ha.insert("model.layers.0.linear_attn.in_proj_qkv.weight".into(), mk_arr(3, &[24, d], 0.2, 0.0, dev));
        ha.insert("model.layers.0.linear_attn.in_proj_z.weight".into(), mk_arr(4, &[8, d], 0.2, 0.0, dev));
        ha.insert("model.layers.0.linear_attn.in_proj_b.weight".into(), mk_arr(5, &[2, d], 0.2, 0.0, dev));
        ha.insert("model.layers.0.linear_attn.in_proj_a.weight".into(), mk_arr(6, &[2, d], 0.2, 0.0, dev));
        ha.insert("model.layers.0.linear_attn.conv1d.weight".into(), mk_arr(7, &[24, 1, 4], 0.2, 0.0, dev));
        ha.insert("model.layers.0.linear_attn.dt_bias".into(), mk_arr(8, &[2], 0.1, 0.5, dev));
        ha.insert("model.layers.0.linear_attn.A_log".into(), mk_arr(9, &[2], 0.1, 0.2, dev));
        ha.insert("model.layers.0.linear_attn.norm.weight".into(), mk_arr(10, &[4], 0.1, 1.0, dev));
        ha.insert("model.layers.0.linear_attn.out_proj.weight".into(), mk_arr(11, &[d, 8], 0.2, 0.0, dev));
        ha.insert("model.layers.0.post_attention_layernorm.weight".into(), mk_arr(12, &[d], 0.1, 0.0, dev));
        ha.insert("model.layers.0.mlp.gate_proj.weight".into(), mk_arr(13, &[24, d], 0.2, 0.0, dev));
        ha.insert("model.layers.0.mlp.up_proj.weight".into(), mk_arr(14, &[24, d], 0.2, 0.0, dev));
        ha.insert("model.layers.0.mlp.down_proj.weight".into(), mk_arr(15, &[d, 24], 0.2, 0.0, dev));
        ha.insert("model.norm.weight".into(), mk_arr(16, &[d], 0.1, 0.0, dev));
        let m_hyb = LlamaModel::from_weights(hyb_cfg, &Weights::from_arrays(ha), dev).unwrap();
        let ft_hyb = FullTrainer::new(
            &m_hyb,
            FullTrainConfig { lr: 0.1, weight_decay: 0.1, freeze_embed: false, memory_budget_bytes: Some(u64::MAX) },
        )
        .unwrap();
        assert_eq!(
            ft_hyb.opt.wd_mults().unwrap(),
            &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        );
        check_five_zero_grad_steps(&ft_hyb.opt, &ft_hyb.params(), &format!("FullTrainer hybrid {dev:?}"));

        // LoraTrainer & DpoTrainer with DoRA + modules_to_save (norms + untied lm_head).
        let (_, _, mut m_dora) = build_dense_model(902, 1, false, false, false, dev);
        let dcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, ..LoraConfig::default() }
            .with_norms()
            .with_lm_head();
        LoraAdapter::new(&m_dora, dcfg).unwrap().install_into(&mut m_dora).unwrap();
        let lt = LoraTrainer::new(&m_dora, 0.1, 0.1).unwrap();
        let dt = DpoTrainer::new(&m_dora, DpoConfig::dpo(0.1), 0.1, 0.1).unwrap();
        let want_dora_wd = vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(lt.adamw().unwrap().wd_mults(), Some(want_dora_wd.as_slice()));
        assert_eq!(dt.adamw().unwrap().wd_mults(), Some(want_dora_wd.as_slice()));
        let ad_params = m_dora.adapter.as_ref().unwrap().params();
        check_five_zero_grad_steps(lt.adamw().unwrap(), &ad_params, &format!("LoraTrainer DoRA+saved {dev:?}"));
        check_five_zero_grad_steps(dt.adamw().unwrap(), &ad_params, &format!("DpoTrainer DoRA+saved {dev:?}"));

        // LoraTrainer & DpoTrainer with IA3: every ia3_l has wd_mult = 0.0.
        let (_, _, mut m_ia3) = build_dense_model(903, 1, false, false, true, dev);
        LoraAdapter::new_ia3(&m_ia3, Ia3Config::default()).unwrap().install_into(&mut m_ia3).unwrap();
        let lt_ia3 = LoraTrainer::new(&m_ia3, 0.1, 0.1).unwrap();
        let dt_ia3 = DpoTrainer::new(&m_ia3, DpoConfig::dpo(0.1), 0.1, 0.1).unwrap();
        let ia3_params = m_ia3.adapter.as_ref().unwrap().params();
        assert_eq!(lt_ia3.adamw().unwrap().wd_mults(), Some(vec![0.0f32; ia3_params.len()].as_slice()));
        assert_eq!(dt_ia3.adamw().unwrap().wd_mults(), Some(vec![0.0f32; ia3_params.len()].as_slice()));
        check_five_zero_grad_steps(lt_ia3.adamw().unwrap(), &ia3_params, &format!("LoraTrainer IA3 {dev:?}"));
    }
}

fn build_inkling2_loop(dev: Device, num_passes: usize) -> LlamaModel {
    let (v, d, h, hkv, hd, im, e, k) = (16usize, 8usize, 2usize, 2usize, 4usize, 8usize, 2usize, 1usize);
    let mk_lin = |s: u64, o: usize, i: usize| Linear::Dense { w: mk_arr(s, &[o, i], 0.2, 0.0, dev), bias: None };
    let mk_exps = |s: u64, o: usize, i: usize| Experts::Dense { w: mk_arr(s, &[e, o, i], 0.2, 0.0, dev) };
    let mk_norm = |n: usize| RmsNorm::new(Array::from_slice(&vec![1.0; n], &[n], dev).unwrap(), 1e-6);
    let sc_w = |s: u64, ch: usize| ShortConvWeight::from_weight(&mk_arr(s, &[ch, 4], 0.2, 0.0, dev)).unwrap();
    let ctrl = |s: u64| Inkling2Controller {
        down: mk_lin(s, 2, 2 * d),
        gain_forget: Projections::new(vec![mk_lin(s + 1, d, 2), mk_lin(s + 2, d, 2)]).unwrap(),
    };
    let mk_layer = |s: u64| Inkling2Layer {
        kind: Inkling2AttnKind::Swa { norm: mk_norm(d) },
        q_rel_sink_gate: Projections::new(vec![mk_lin(s, d, d), mk_lin(s + 1, 8, d), mk_lin(s + 2, 2, d), mk_lin(s + 3, d, d)]).unwrap(),
        k_proj: mk_lin(s + 4, d, d),
        v_proj: mk_lin(s + 5, d, d),
        o_proj: mk_lin(s + 6, d, d),
        q_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(),
        rel_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(),
        rel_bias_padded: mk_arr(s + 7, &[5, 4], 0.1, 0.0, dev),
        k_conv: sc_w(s + 8, d),
        v_conv: sc_w(s + 9, d),
        attn_post_conv: sc_w(s + 10, d),
        ffn_post_conv: sc_w(s + 11, d),
        attn_res_query: None,
        ffn_res_query: mk_arr(s + 12, &[1, d], 0.1, 0.0, dev),
        ffn_norm: mk_norm(d),
        moe: Inkling2Moe {
            router: mk_lin(s + 13, e, d),
            exp_probs_b: None,
            gate_up: mk_exps(s + 14, 2 * im, d),
            down: mk_exps(s + 15, d, im),
            top_k: k,
            intermediate_size: im,
            situ_beta: 1.0,
            situ_linear_beta: 0.5,
            route_scale: 1.0,
        },
    };
    let shell_cfg = Config::from_json(
        &json::parse(&format!(
            r#"{{"model_type":"llama","hidden_size":{d},"num_hidden_layers":0,"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{im},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        ))
        .unwrap(),
    )
    .unwrap();
    let mut shell_arrs = HashMap::new();
    shell_arrs.insert("model.embed_tokens.weight".into(), mk_arr(1, &[v, d], 0.2, 0.0, dev));
    shell_arrs.insert("model.norm.weight".into(), Array::from_slice(&vec![1.0; d], &[d], dev).unwrap());
    let mut m = LlamaModel::from_weights(shell_cfg, &Weights::from_arrays(shell_arrs), dev).unwrap();
    m.config.num_layers = 3;
    m.inkling2 = Some(Box::new(Inkling2Extra {
        config: Inkling2Config {
            vocab_size_unpadded: v,
            is_swa: vec![true, true, true],
            sliding_window: 4,
            relative_length: 4,
            relative_extent: 4,
            qk_clip: 8.0,
            relative_clip: 8.0,
            log_scale_floor: 4,
            log_scale_alpha: 0.1,
            shortconv_l_cache: 4,
            attn_res_block_size: 1,
            situ_beta: 1.0,
            situ_linear_beta: 0.5,
            route_scale: 1.0,
            final_logit_softcapping: 0.0,
            loop_cfg: Some(Inkling2LoopConfig { core_start: 1, core_end: 2, num_passes, gate_rank: 2 }),
        },
        tok_norm: mk_norm(d),
        unit_d: Array::from_slice(&vec![1.0; d], &[d], dev).unwrap(),
        unit_hd: Array::from_slice(&vec![1.0; hd], &[hd], dev).unwrap(),
        output_res_query: mk_arr(200, &[1, d], 0.1, 0.0, dev),
        layers: vec![mk_layer(20), mk_layer(50), mk_layer(80)],
        loop_layers: vec![Inkling2LoopLayer {
            msg_query: mk_arr(201, &[4, d], 0.1, 0.0, dev),
            ctrls: [ctrl(210), ctrl(220), ctrl(230), ctrl(240)],
        }],
    }));
    m
}

/// G10: Inkling 2 Loop (`num_passes > 1`) core-layer `1.0 / num_passes` LR scaling (composing with
/// LoRA+ in both `LoraTrainer` and `DpoTrainer`) and per-pass Philox dropout key independence.
#[test]
fn g10_inkling2_loop_lr_scaling_and_per_pass_dropout_keys() {
    let mut m_gpu = build_inkling2_loop(Device::Gpu, 3);
    let mut m_cpu = build_inkling2_loop(Device::Cpu, 3);
    let lcfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        use_dora: true,
        dropout: 0.5,
        target_modules: Targets::Modules(vec!["q_proj".into()]),
        seed: 42,
        ..LoraConfig::default()
    };
    let mut ad_gpu = LoraAdapter::new(&m_gpu, lcfg.clone()).unwrap();
    let mut ad_cpu = LoraAdapter::new(&m_cpu, lcfg.clone()).unwrap();
    for ad in [&mut ad_gpu, &mut ad_cpu] {
        let ps: Vec<Array> = ad
            .params()
            .into_iter()
            .enumerate()
            .map(|(k, p)| if k % 3 == 1 { mk_arr(700 + k as u64, p.shape(), 0.4, 0.0, p.device()) } else { p })
            .collect();
        ad.set_params(ps).unwrap();
    }
    ad_gpu.install_into(&mut m_gpu).unwrap();
    ad_cpu.install_into(&mut m_cpu).unwrap();

    let inv3 = reference::ops::div(1.0, 3.0);
    let inv3_x8 = reference::ops::mul(8.0, inv3);
    let want_base = vec![1.0, 1.0, 1.0, inv3, inv3, inv3, 1.0, 1.0, 1.0];
    let want_lp8 = vec![1.0, 8.0, 1.0, inv3, inv3_x8, inv3, 1.0, 8.0, 1.0];

    let mut lt = LoraTrainer::new(&m_gpu, 1e-3, 0.01).unwrap();
    assert_eq!(lt.adamw().unwrap().lr_mults(), Some(want_base.as_slice()));
    lt.set_loraplus_lr_ratio(&m_gpu, 8.0).unwrap();
    assert_eq!(lt.adamw().unwrap().lr_mults(), Some(want_lp8.as_slice()));
    lt.set_loraplus_lr_ratio(&m_gpu, 1.0).unwrap();
    assert_eq!(lt.adamw().unwrap().lr_mults(), Some(want_base.as_slice()), "ratio=1.0 must preserve loop core scaling");

    let mut dt = DpoTrainer::new(&m_gpu, DpoConfig::dpo(0.1), 1e-3, 0.01).unwrap();
    assert_eq!(dt.adamw().unwrap().lr_mults(), Some(want_base.as_slice()));
    dt.set_loraplus_lr_ratio(&m_gpu, 8.0).unwrap();
    assert_eq!(dt.adamw().unwrap().lr_mults(), Some(want_lp8.as_slice()));

    // Dropout keys: pass == 0 matches unlooped key 0-ULP; passes 0, 1, 2 draw distinct masks.
    let ad = m_cpu.adapter.as_ref().unwrap();
    let layer = ad.get(1, Module::Q).unwrap();
    let x = mk_arr(801, &[4, 8], 1.0, 0.5, Device::Cpu);
    let base = mk_arr(802, &[4, 8], 0.1, 0.0, Device::Cpu);
    let unlooped = ad.with_active_dropout(7, 2, || layer.apply(&x, &base)).unwrap().to_bits().unwrap();
    let pass0 = ad.with_active_dropout_pass(7, 2, 0, || layer.apply(&x, &base)).unwrap().to_bits().unwrap();
    let pass1 = ad.with_active_dropout_pass(7, 2, 1, || layer.apply(&x, &base)).unwrap().to_bits().unwrap();
    let pass2 = ad.with_active_dropout_pass(7, 2, 2, || layer.apply(&x, &base)).unwrap().to_bits().unwrap();
    assert_eq!(unlooped, pass0, "G10: pass == 0 dropout key must be 0-ULP identical to unlooped key");
    assert_ne!(pass0, pass1, "G10: pass 0 and pass 1 must draw distinct dropout masks");
    assert_ne!(pass1, pass2, "G10: pass 1 and pass 2 must draw distinct dropout masks");
    assert_ne!(pass0, pass2, "G10: pass 0 and pass 2 must draw distinct dropout masks");

    // End-to-end Inkling 2 Loop training step with dropout is 0-ULP GPU == CPU.
    let mut lt_g = LoraTrainer::new(&m_gpu, 1e-3, 0.01).unwrap();
    let mut lt_c = LoraTrainer::new(&m_cpu, 1e-3, 0.01).unwrap();
    let toks = [1u32, 2, 3, 4, 5, 6];
    let mask = completion_mask(2, toks.len());
    let sg = lt_g.step(&mut m_gpu, &toks, &mask).unwrap();
    let sc = lt_c.step(&mut m_cpu, &toks, &mask).unwrap();
    assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "G10: GPU != CPU loss");
    assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "G10: GPU != CPU grad_norm");
}
