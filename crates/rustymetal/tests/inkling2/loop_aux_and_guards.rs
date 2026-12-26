//! Verification for Safeguards 3 & 5:
//! - Unified `LlamaModel::looped_layer_spans()` & `set_loop_passes()` across Inkling-2, Nanbeige, GLM 5.4.
//! - Frozen-coda `--low-mem` (`checkpoint_every > 0`) finite-difference gradient parity on looped-trunk
//!   `L6..L17` LoRA parameters with `--loop-aux-exit-weight > 0` (verifying pass-`k` fork-add `g_in^(k)`
//!   and zero pass-`> k` leakage through `output_res_query`).
//! - `0-ULP` parity of `--loop-aux-exit-weight 0.0` vs un-flagged baseline & fail-closed preflight.

use super::*;
use rustymetal::glm5::{Glm5Config, Glm5Extra, Glm5LayerKind, Glm5LoopConfig};
use rustymetal::grad::value_and_grad;
use rustymetal::lora::{
    Batch, LoraAdapter, LoraConfig, LoraTrainer, batch_loss_with_aux, completion_mask,
    sample_aux_exit_pass, validate_loop_aux_exit_weight,
};
use rustymetal::nanbeige::NanbeigeLoop;
use rustymetal::nn::{LoopedSpan, inkling2_loop_depth_nlls};

#[test]
fn frozen_coda_low_mem_finite_diff_gradient_parity_and_zero_future_pass_leakage() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "aux-exit-fd-parity");
    let path = tmp.join("loop_24l_f32.gguf");
    // Literal Inkling-2-Mini layer schedule: prelude 0..6, looped core L6..L17 (K=3), coda L18..L23.
    write_synth_inkling_gguf(
        &path,
        &SynthInklingOpts {
            quant_q8: false,
            weight_bf16: false,
            loop_passes: 3,
            dims_override: Some((32, 4, 2, 8)),
            im_override: Some(16),
            n_layers_override: Some(24),
            core_range_override: Some((6, 18)),
            final_softcap: 4.0,
            ..Default::default()
        },
    );

    let tokens = [3u32, 11, 19, 7, 25, 14, 5, 21];
    let mask = completion_mask(2, tokens.len());
    let batch = Batch::single(&tokens, &mask).unwrap();

    let load_trunk_lora = |ck: usize| {
        let mut m = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
        // Stabilize MoE top-2 routing margin so ±eps central FD never crosses a discrete top-k flip.
        let stable_bias = Array::from_slice(&[10.0f32, 10.0, -10.0, -10.0], &[4], Device::Cpu).unwrap();
        for layer in &mut m.inkling2.as_mut().unwrap().layers {
            layer.moe.exp_probs_b = Some(stable_bias.clone());
            layer.moe.route_scale = 1.0;
        }
        let lcfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            seed: 41,
            // Looped trunk ONLY (`L6..L17`): prelude `L0..L5` and coda `L18..L23` stay 100% frozen!
            layers_to_transform: Some((6..18).collect()),
            ..LoraConfig::default()
        };
        let mut ad = LoraAdapter::new(&m, lcfg).unwrap();
        // Seed non-zero `lora_B` so both `lora_A` and `lora_B` have active first-order gradients.
        let mut ps = ad.params();
        for (i, p) in ps.iter_mut().enumerate() {
            if i % 2 == 1 {
                let vals = synth_vals(p.size(), 900 + i as u64, 0.08);
                *p = Array::from_slice(&vals, p.shape(), Device::Cpu).unwrap();
            }
        }
        ad.set_params(ps).unwrap();
        ad.install_into(&mut m).unwrap();
        m.checkpoint_every = ck;
        m
    };

    let aux_w = 0.25_f32;
    for aux_k in [1usize, 2usize] {
        let m_ck0 = load_trunk_lora(0);
        let m_ck1 = load_trunk_lora(1); // `--low-mem` / `--grad-checkpoint`

        let leaves0 = m_ck0.adapter.as_ref().unwrap().params();
        let leaves1 = m_ck1.adapter.as_ref().unwrap().params();
        let names = m_ck1.adapter.as_ref().unwrap().param_names();

        let (loss0, grads0) = value_and_grad(
            |_| Ok(batch_loss_with_aux(&m_ck0, &batch, aux_k, aux_w)?.0),
            &leaves0,
        )
        .unwrap();
        let (loss1, grads1) = value_and_grad(
            |_| Ok(batch_loss_with_aux(&m_ck1, &batch, aux_k, aux_w)?.0),
            &leaves1,
        )
        .unwrap();
        assert_eq!(loss0.to_bits().unwrap(), loss1.to_bits().unwrap(), "k={aux_k}: ck=1 loss != ck=0");
        for ((name, g0), g1) in names.iter().zip(&grads0).zip(&grads1) {
            assert_eq!(
                g0.to_bits().unwrap(),
                g1.to_bits().unwrap(),
                "k={aux_k}: ck=1 grad != ck=0 for {name}"
            );
        }

        // Compare against `w = 0.0` (main-only) and a `k`-pass clamped model (which physically has
        // zero passes > k) to prove exact fork-add `g_in^(k) = g_from_pass_{k+1}^(k) + w * dL_k/dh^(k)`
        // and zero future-pass leakage across EVERY `L6..L17` LoRA parameter under `ck = 1`.
        let (_, grads_main_only) = value_and_grad(
            |_| rustymetal::lora::batch_loss(&m_ck1, &batch),
            &leaves1,
        )
        .unwrap();
        let mut m_clamped = load_trunk_lora(0);
        m_clamped.set_loop_passes(aux_k).unwrap();
        let leaves_clamped = m_clamped.adapter.as_ref().unwrap().params();
        let (_, grads_k_only) = value_and_grad(
            |_| rustymetal::lora::batch_loss(&m_clamped, &batch),
            &leaves_clamped,
        )
        .unwrap();
        for (((name, g_tot), g_m), g_k) in names.iter().zip(&grads1).zip(&grads_main_only).zip(&grads_k_only) {
            let vt = g_tot.to_vec().unwrap();
            let vm = g_m.to_vec().unwrap();
            let vk = g_k.to_vec().unwrap();
            let tensor_scale = reference::check::max_finite_f32(
                vm.iter().zip(&vk).map(|(a, b)| a.abs() + (aux_w * b).abs()),
            )
            .max(1.0);
            let tol = 1e-5 * tensor_scale;
            for j in 0..vt.len() {
                let expected = vm[j] + aux_w * vk[j];
                let diff = (vt[j] - expected).abs();
                assert!(
                    diff <= tol,
                    "k={aux_k} {name}[{j}]: ck=1 fork-add grad {} != main+w*k {} (diff={diff}, tol={tol})",
                    vt[j], expected
                );
            }
        }

        // Central finite-difference gradient parity on looped-trunk `L6..L17` LoRA parameters under `ck=1`.
        // Scale `eps` to parameter gradient magnitude to balance F32 forward rounding noise (~1e-5)
        // against 3-pass recurrent O(eps^2) curvature.
        let mut checked = 0usize;
        let mut fork_diffs = 0usize;
        // Sample representative parameters across L6 (first core), L11 (mid core), and L17 (last core).
        for (p_idx, name) in names.iter().enumerate() {
            if !(name.contains(".layers.6.self_attn.q_proj.")
                || name.contains(".layers.11.self_attn.o_proj.")
                || name.contains(".layers.17.self_attn.k_proj."))
            {
                continue;
            }
            let ana = grads1[p_idx].to_vec().unwrap();
            let main_g = grads_main_only[p_idx].to_vec().unwrap();
            let (elem_idx, _) = ana
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap();
            if (ana[elem_idx] - main_g[elem_idx]).abs() > 1e-6 {
                fork_diffs += 1;
            }

            let eps = if ana[elem_idx].abs() > 2.0 { 2e-4_f32 } else { 1e-3_f32 };

            let eval_at = |delta: f32| -> (f32, f32, f32) {
                let mut m = load_trunk_lora(1);
                let mut ps = m.adapter.as_ref().unwrap().params();
                let mut vals = ps[p_idx].to_vec().unwrap();
                vals[elem_idx] += delta;
                ps[p_idx] = Array::from_slice(&vals, ps[p_idx].shape(), Device::Cpu).unwrap();
                m.adapter.as_mut().unwrap().set_params(ps).unwrap();
                let (tot, main_l, aux_l) = batch_loss_with_aux(&m, &batch, aux_k, aux_w).unwrap();
                (tot.to_vec().unwrap()[0], main_l.to_vec().unwrap()[0], aux_l.to_vec().unwrap()[0])
            };
            let (tp, mp, ap) = eval_at(eps);
            let (tm, mm, am) = eval_at(-eps);
            let fd = (tp - tm) / (2.0 * eps);
            let fd_main = (mp - mm) / (2.0 * eps);
            let fd_aux = (ap - am) / (2.0 * eps);
            let k_g = grads_k_only[p_idx].to_vec().unwrap();
            let err = (ana[elem_idx] - fd).abs();
            let scale = ana[elem_idx].abs().max(fd.abs()).max(1e-3);
            assert!(
                err <= 2e-2 * scale + 5e-4,
                "k={aux_k} {name}[{elem_idx}]: ana={} fd={} (err={err}, scale={scale}) | main: ana={} fd={} | aux: ana={} fd={}",
                ana[elem_idx],
                fd,
                main_g[elem_idx],
                fd_main,
                k_g[elem_idx],
                fd_aux,
            );
            checked += 1;
        }
        assert!(checked >= 6, "expected >= 6 checked L6..L17 LoRA params, got {checked}");
        assert!(fork_diffs > 0, "k={aux_k}: auxiliary exit did not contribute to L6..L17 gradients");
    }

    // Zero future-pass leakage through `output_res_query`:
    // 1. `loss_aux` at `k = 1` matches `inkling2_loop_depth_nlls` depth `k = 1`.
    // 2. Perturbing pass-2/3 cross-pass `loop_layers[0].msg_query` (strictly unused during pass 1)
    //    changes `loss_main` while leaving `loss_aux` at `k = 1` 0-ULP bit-identical!
    let mut m_leak = load_trunk_lora(1);
    let depth_nlls = inkling2_loop_depth_nlls(&m_leak, &tokens, &mask[1..]).unwrap();
    let (_, main_before, aux_before) = batch_loss_with_aux(&m_leak, &batch, 1, aux_w).unwrap();
    let aux_before_val = aux_before.to_vec().unwrap()[0];
    let main_before_bits = main_before.to_bits().unwrap();
    let aux_before_bits = aux_before.to_bits().unwrap();
    assert!(
        (aux_before_val - depth_nlls[0]).abs() <= 1e-6,
        "aux loss k=1 ({aux_before_val}) != depth_probe k=1 ({})",
        depth_nlls[0]
    );

    let mq = &mut m_leak.inkling2.as_mut().unwrap().loop_layers[0].msg_query;
    let bumped: Vec<f32> = mq.to_vec().unwrap().into_iter().map(|v| v + 3.5).collect();
    *mq = Array::from_slice(&bumped, mq.shape(), Device::Cpu).unwrap();

    let (_, main_after, aux_after) = batch_loss_with_aux(&m_leak, &batch, 1, aux_w).unwrap();
    assert_ne!(
        main_before_bits,
        main_after.to_bits().unwrap(),
        "mutating pass-2/3 msg_query must change pass-3 main loss"
    );
    assert_eq!(
        aux_before_bits,
        aux_after.to_bits().unwrap(),
        "pass-2/3 msg_query leaked into k=1 auxiliary exit loss!"
    );
}

#[test]
fn looped_layer_spans_and_set_loop_passes_cross_arch_and_aux_weight_zero_parity() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "spans-and-clamp");
    let path_loop = tmp.join("loop_3x.gguf");
    let path_unloop = tmp.join("unloop.gguf");
    write_synth_inkling_gguf(
        &path_loop,
        &SynthInklingOpts { quant_q8: false, weight_bf16: false, loop_passes: 3, ..Default::default() },
    );
    write_synth_inkling_gguf(
        &path_unloop,
        &SynthInklingOpts { arch: "inkling2", quant_q8: false, weight_bf16: false, ..Default::default() },
    );

    // 1. Unified `looped_layer_spans()` across Inkling-2, Nanbeige, GLM 5.4, and unlooped models.
    let mut m_ink = Gguf::open(&path_loop, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(m_ink.looped_layer_spans(), vec![LoopedSpan { start: 2, end_excl: 4, num_passes: 3 }]);

    let mut m_plain = Gguf::open(&path_unloop, Device::Cpu).unwrap().load_model().unwrap();
    assert!(m_plain.looped_layer_spans().is_empty());
    assert!(m_plain.set_loop_passes(1).is_err());

    // Nanbeige span.
    m_plain.nanbeige = Some(NanbeigeLoop::new(4, 2, false).unwrap());
    assert_eq!(m_plain.looped_layer_spans(), vec![LoopedSpan { start: 0, end_excl: 4, num_passes: 2 }]);
    m_plain.set_loop_passes(1).unwrap();
    assert_eq!(m_plain.nanbeige.unwrap().loops, 1);
    m_plain.nanbeige = None;

    // GLM 5.4 span.
    let g5_cfg = Glm5Config {
        mla: rustymetal::deepseek2::DeepSeek2Config {
            kv_lora_rank: 4, q_lora_rank: None, qk_nope_head_dim: 4, qk_rope_head_dim: 4,
            v_head_dim: 4, num_heads: 2, attn_scale: 0.5, rope_traditional: false,
            exact_moe_down: false, mistral4: false,
        },
        layer_types: vec![Glm5LayerKind::Dsa; 6],
        hc_mult: 1, mhc_sinkhorn_iters: 1, index_num_heads: 0, index_head_dim: 4,
        index_rope_dim: 4, index_rope_traditional: false, index_rope_at_tail: false,
        index_k_norm_eps: 1e-6, index_weights_scale: 1.0, index_score_scale: 1.0,
        index_hadamard: false, index_topk: 4, index_kpool: 1, index_kpool_always_select_tail: false,
        index_share_for_mtp_iteration: false, index_share_groups: vec![None; 6],
        kda_num_k_heads: 0, kda_num_v_heads: 0, kda_head_k_dim: 0, kda_head_v_dim: 0,
        kda_conv_kernel: 0, mla_nope: false,
        loop_cfg: Some(Glm5LoopConfig {
            loop_start: 1, loop_end: 4, loop_cycles: 2, loop_swa_window: 4,
            loop_gate_norm_cast_bf16: true,
        }),
    };
    m_plain.glm5 = Some(Box::new(Glm5Extra { config: g5_cfg, layers: Vec::new(), loop_gates: Vec::new(), mtp: None }));
    assert_eq!(m_plain.looped_layer_spans(), vec![LoopedSpan { start: 1, end_excl: 4, num_passes: 2 }]);
    assert!(m_plain.set_loop_passes(0).is_err());
    assert!(m_plain.set_loop_passes(3).is_err());
    m_plain.set_loop_passes(1).unwrap();
    assert_eq!(m_plain.glm5.as_ref().unwrap().config.loop_cfg.as_ref().unwrap().loop_cycles, 1);

    // 2. `--loop-passes` clamp on 3-pass Inkling-2 matches `inkling2_loop_depth_nlls` depth 2 to 0 ULP.
    let tokens = [3u32, 11, 27, 5, 19, 8];
    let mask = vec![true; tokens.len() - 1];
    let nlls = inkling2_loop_depth_nlls(&m_ink, &tokens, &mask).unwrap();
    assert!(m_ink.set_loop_passes(0).is_err());
    assert!(m_ink.set_loop_passes(4).is_err());
    m_ink.set_loop_passes(2).unwrap();
    let clamped_nlls = inkling2_loop_depth_nlls(&m_ink, &tokens, &mask).unwrap();
    assert_eq!(clamped_nlls.len(), 2);
    assert_eq!(clamped_nlls[1].to_bits(), nlls[1].to_bits(), "clamped 2-pass != depth-probe k=2");

    // 3. `validate_loop_aux_exit_weight` + `sample_aux_exit_pass` + `w=0.0` 0-ULP parity.
    let m_base = Gguf::open(&path_loop, Device::Cpu).unwrap().load_model().unwrap();
    let m_nonloop = Gguf::open(&path_unloop, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(validate_loop_aux_exit_weight(&m_base, 0.0).unwrap(), None);
    assert_eq!(validate_loop_aux_exit_weight(&m_base, 0.05).unwrap(), Some(3));
    assert!(validate_loop_aux_exit_weight(&m_base, -0.01).is_err());
    assert!(validate_loop_aux_exit_weight(&m_base, 0.51).is_err());
    assert!(validate_loop_aux_exit_weight(&m_base, f32::NAN).is_err());
    assert!(validate_loop_aux_exit_weight(&m_nonloop, 0.05).is_err());
    assert!(sample_aux_exit_pass(0, 0, 0, 1).is_err());
    for step in 0..16u32 {
        let k = sample_aux_exit_pass(42, step, 0, 3).unwrap();
        assert!((1..=2).contains(&k));
        assert_eq!(k, sample_aux_exit_pass(42, step, 0, 3).unwrap());
    }

    // `w = 0.0` is 0-ULP identical to un-flagged baseline.
    let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 13, ..LoraConfig::all_linear() };
    let batch = Batch::single(&tokens, &completion_mask(2, tokens.len())).unwrap();
    let mut m0 = Gguf::open(&path_loop, Device::Cpu).unwrap().load_model().unwrap();
    LoraAdapter::new(&m0, lcfg.clone()).unwrap().install_into(&mut m0).unwrap();
    let mut t0 = LoraTrainer::new(&m0, 1e-2, 0.0).unwrap();

    let mut m1 = Gguf::open(&path_loop, Device::Cpu).unwrap().load_model().unwrap();
    LoraAdapter::new(&m1, lcfg).unwrap().install_into(&mut m1).unwrap();
    let mut t1 = LoraTrainer::new(&m1, 1e-2, 0.0).unwrap().with_loop_aux_exit_weight(&m1, 0.0).unwrap();

    let s0 = t0.step_batch(&mut m0, &batch).unwrap();
    let s1 = t1.step_batch(&mut m1, &batch).unwrap();
    assert_eq!(s0.loss.to_bits(), s1.loss.to_bits());
    assert_eq!(s0.loss_main.to_bits(), s1.loss_main.to_bits());
    assert_eq!(s0.loss_aux, None);
    assert_eq!(s1.loss_aux, None);
    assert_eq!(s0.grad_norm.to_bits(), s1.grad_norm.to_bits());
    for (p0, p1) in m0.adapter.as_ref().unwrap().params().iter().zip(m1.adapter.as_ref().unwrap().params()) {
        assert_eq!(p0.to_bits().unwrap(), p1.to_bits().unwrap());
    }
}
