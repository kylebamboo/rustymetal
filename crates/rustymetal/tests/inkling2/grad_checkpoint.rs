use super::*;
use rustymetal::alloc;
use rustymetal::inkling2::wsp_probe::with_probe_guard_for_test;
use rustymetal::inkling2::{WspProbeTarget, probe_inkling2_step};
use rustymetal::lora::{
    Batch, Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, TrainShape, batch_loss,
    completion_mask, estimate_memory_for, loss, override_adapter,
};
use rustymetal::nn::LlamaModel;
use rustymetal::prune::reap_collect::{ReapCollectOptions, collect_reap_model};
use std::sync::Mutex;

static PEAK_SERIAL: Mutex<()> = Mutex::new(());

fn adapter_param_bits(m: &LlamaModel) -> Vec<u32> {
    let mut out = Vec::new();
    for p in m.adapter.as_ref().unwrap().params() {
        out.extend(p.to_bits().unwrap());
    }
    out
}

fn stats_bits(st: &rustymetal::lora::StepStats) -> Vec<u32> {
    vec![st.loss.to_bits(), st.grad_norm.to_bits(), st.targets as u32]
}

struct CkRunSnap {
    step: Vec<u32>,
    acc: Vec<u32>,
    named_grads: Vec<(String, Vec<u32>)>,
}

fn run_ck_steps_and_accum(
    gguf_path: &Path,
    dev: Device,
    ck: usize,
    lcfg: &LoraConfig,
    ia3: bool,
    batch: &Batch,
) -> CkRunSnap {
    let make_model = || {
        let mut m = Gguf::open(gguf_path, dev).unwrap().load_model().unwrap();
        if ia3 {
            let icfg = Ia3Config::for_model(&m.config);
            LoraAdapter::new_ia3(&m, icfg).unwrap().install_into(&mut m).unwrap();
        } else {
            LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
        }
        m.checkpoint_every = ck;
        m
    };

    // 2 x step_batch (advances Philox dropout step slots 0 -> 1).
    let mut m1 = make_model();
    let mut tr1 = LoraTrainer::new(&m1, 1e-2, 0.0).unwrap();
    let s1 = tr1.step_batch(&mut m1, batch).unwrap();
    let s2 = tr1.step_batch(&mut m1, batch).unwrap();
    let mut step_snap = stats_bits(&s1);
    step_snap.extend(stats_bits(&s2));
    step_snap.extend(adapter_param_bits(&m1));

    // accumulate (2 micro-batches -> micro_batch slots 0 -> 1) + apply, capturing every adapter grad.
    let mut m2 = make_model();
    let mut tr2 = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
    tr2.accumulate(&m2, batch).unwrap();
    tr2.accumulate(&m2, batch).unwrap();
    let (grads, loss_acc, n_tok) = tr2.accumulated().unwrap();
    let names = m2.adapter.as_ref().unwrap().param_names();
    assert_eq!(grads.len(), names.len());
    assert_eq!(n_tok, 2 * batch.targets());
    let mut acc_snap = loss_acc.to_bits().unwrap();
    let mut named_grads = Vec::with_capacity(names.len());
    for (name, g) in names.into_iter().zip(&grads) {
        let gb = g.to_bits().unwrap();
        acc_snap.extend_from_slice(&gb);
        named_grads.push((name, gb));
    }
    let st_acc = tr2.apply(&mut m2).unwrap();
    acc_snap.extend(stats_bits(&st_acc));
    acc_snap.extend(adapter_param_bits(&m2));

    CkRunSnap { step: step_snap, acc: acc_snap, named_grads }
}

/// T1: Default 6L `inkling2_loop` (`res_blk=2`, `core=2..4`, `num_passes=3`, 10 slots) —
/// 0-ULP (`to_bits()`) for `ck in {0, 1, 2, 100}`, `GPU == CPU`, `dropout in {0.0, 0.1}`,
/// F32 + BF16 + Q8_0, all-linear (`Q/K/V/O/AttnGate` + MoE `Gate/Up/Down`), DoRA, IA³,
/// `modules_to_save = ["model.norm", "lm_head"]`, and explicit multi-pass LoRA `+=` accumulation lock.
#[test]
fn grad_checkpoint_t1_default_synth_zero_ulp_and_multipass_accum() {
    let tmp = TmpPath::dir("rustymetal_inkling2_ck", "t1");
    let tokens = [2u32, 11, 19, 7, 25, 30, 14, 5, 9, 21];
    let mask = completion_mask(2, tokens.len());
    let batch = Batch::single(&tokens, &mask).unwrap();

    // 1. Dense F32 & BF16 all-linear + dropout in {0.0, 0.1} + ck in {0, 1, 2, 100} + GPU == CPU.
    let gguf_f32 = tmp.join("loop_f32.gguf");
    let gguf_bf16 = tmp.join("loop_bf16.gguf");
    write_synth_inkling_gguf(
        &gguf_f32,
        &SynthInklingOpts { quant_q8: false, weight_bf16: false, loop_passes: 3, ..Default::default() },
    );
    write_synth_inkling_gguf(
        &gguf_bf16,
        &SynthInklingOpts { quant_q8: false, weight_bf16: true, loop_passes: 3, ..Default::default() },
    );

    let mut loop_f32_core_grads_ck0: Option<Vec<(String, Vec<u32>)>> = None;
    for (dt_label, path) in [("f32", &gguf_f32), ("bf16", &gguf_bf16)] {
        for &dropout in &[0.0f64, 0.1] {
            let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout, seed: 71, ..LoraConfig::all_linear() };
            let mut per_dev = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let base = run_ck_steps_and_accum(path, dev, 0, &lcfg, false, &batch);
                for &ck in &[1usize, 2, 100] {
                    let cur = run_ck_steps_and_accum(path, dev, ck, &lcfg, false, &batch);
                    assert_eq!(cur.step, base.step, "T1 {dt_label} {dev:?} dropout={dropout} ck={ck} step_batch != ck=0");
                    assert_eq!(cur.acc, base.acc, "T1 {dt_label} {dev:?} dropout={dropout} ck={ck} accum/apply != ck=0");
                }
                if dt_label == "f32" && dropout == 0.0 && dev == Device::Gpu {
                    loop_f32_core_grads_ck0 = Some(base.named_grads);
                }
                per_dev.push((base.step, base.acc));
            }
            assert_eq!(per_dev[0].0, per_dev[1].0, "T1 {dt_label} dropout={dropout} step_batch GPU != CPU");
            assert_eq!(per_dev[0].1, per_dev[1].1, "T1 {dt_label} dropout={dropout} accum/apply GPU != CPU");
        }
    }

    // 2. DoRA + IA³ + `modules_to_save = ["model.norm", "lm_head"]` (F32 + BF16 + Q8_0 for DoRA/IA3).
    let gguf_q8 = tmp.join("loop_q8.gguf");
    write_synth_inkling_gguf(
        &gguf_q8,
        &SynthInklingOpts { quant_q8: true, weight_bf16: false, loop_passes: 3, ..Default::default() },
    );
    let dora_cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        use_dora: true,
        dropout: 0.1,
        seed: 83,
        ..LoraConfig::all_linear()
    };
    let mts_cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        dropout: 0.1,
        seed: 91,
        modules_to_save: vec!["model.norm".into(), "lm_head".into()],
        ..LoraConfig::all_linear()
    };
    for dev in [Device::Gpu, Device::Cpu] {
        // QDoRA (all-linear incl. AttnGate + MoE Gate/Up/Down).
        let d0 = run_ck_steps_and_accum(&gguf_q8, dev, 0, &dora_cfg, false, &batch);
        let d1 = run_ck_steps_and_accum(&gguf_q8, dev, 1, &dora_cfg, false, &batch);
        assert_eq!(d1.step, d0.step, "T1 DoRA {dev:?} step_batch ck=1 != ck=0");
        assert_eq!(d1.acc, d0.acc, "T1 DoRA {dev:?} accum/apply ck=1 != ck=0");

        // IA³.
        let i0 = run_ck_steps_and_accum(&gguf_q8, dev, 0, &dora_cfg, true, &batch);
        let i1 = run_ck_steps_and_accum(&gguf_q8, dev, 1, &dora_cfg, true, &batch);
        assert_eq!(i1.step, i0.step, "T1 IA3 {dev:?} step_batch ck=1 != ck=0");
        assert_eq!(i1.acc, i0.acc, "T1 IA3 {dev:?} accum/apply ck=1 != ck=0");

        // `modules_to_save = ["model.norm", "lm_head"]` on dense F32 & BF16.
        for (dt_label, path) in [("f32", &gguf_f32), ("bf16", &gguf_bf16)] {
            let m0 = run_ck_steps_and_accum(path, dev, 0, &mts_cfg, false, &batch);
            let m1 = run_ck_steps_and_accum(path, dev, 1, &mts_cfg, false, &batch);
            assert_eq!(m1.step, m0.step, "T1 modules_to_save {dt_label} {dev:?} step_batch ck=1 != ck=0");
            assert_eq!(m1.acc, m0.acc, "T1 modules_to_save {dt_label} {dev:?} accum/apply ck=1 != ck=0");
        }
    }

    // 3. Explicit multi-pass LoRA `+=` accumulation lock:
    //    Verify that shared physical core-layer (`ip in 2..4`) gradients under `num_passes=3`
    //    match `ck=0` bit-for-bit AND strictly differ from a single-pass (`arch="inkling2"`) model
    //    built with identical layer weights (proving passes 0, 1, 2 accumulate rather than overwrite).
    let gguf_single = tmp.join("single_f32.gguf");
    write_synth_inkling_gguf(
        &gguf_single,
        &SynthInklingOpts { arch: "inkling2", quant_q8: false, weight_bf16: false, ..Default::default() },
    );
    let lcfg0 = LoraConfig { r: 2, alpha: 4.0, dropout: 0.0, seed: 71, ..LoraConfig::all_linear() };
    let loop_grads_ck1 = run_ck_steps_and_accum(&gguf_f32, Device::Gpu, 1, &lcfg0, false, &batch).named_grads;
    let single_grads_ck0 = run_ck_steps_and_accum(&gguf_single, Device::Gpu, 0, &lcfg0, false, &batch).named_grads;
    let single_grads_ck1 = run_ck_steps_and_accum(&gguf_single, Device::Gpu, 1, &lcfg0, false, &batch).named_grads;
    assert_eq!(single_grads_ck1, single_grads_ck0, "T1 unlooped inkling2 ck=1 != ck=0");
    let loop_grads_ck0 = loop_f32_core_grads_ck0.unwrap();
    assert_eq!(loop_grads_ck1, loop_grads_ck0, "T1 looped inkling2 ck=1 != ck=0");
    let mut checked_core = 0usize;
    for ((n_lp, g_lp), (n_sg, g_sg)) in loop_grads_ck1.iter().zip(&single_grads_ck0) {
        assert_eq!(n_lp, n_sg);
        if (n_lp.contains("layers.2.") || n_lp.contains("layers.3.")) && n_lp.ends_with(".lora_B.weight") {
            assert_ne!(
                g_lp, g_sg,
                "core leaf {n_lp} gradient under num_passes=3 must accumulate across passes and differ from 1-pass"
            );
            assert!(
                g_lp.iter().any(|&bits| bits != 0 && bits != 0x8000_0000),
                "core leaf {n_lp} gradient must be non-zero"
            );
            checked_core += 1;
        }
    }
    // 2 core layers x 8 all-linear modules (Q/K/V/O/AttnGate + MoE Gate/Up/Down) = 16 lora_B leaves.
    assert_eq!(checked_core, 16, "expected 16 core lora_B leaves checked");
}

/// T2: Non-empty `bank` + multi-block prelude (`10L`, `res_blk=2`, `core=4..8`, `num_passes=3`):
/// prelude `0..4` builds 2 blocks `[b0, b2]`, core `4..8` builds `[b4, b6]` -> `bank = [b6]`
/// (non-empty!), catching `msgs`/`bank` bugs missed by 6L's empty bank.
#[test]
fn grad_checkpoint_t2_nonempty_bank_and_multiblock_prelude_zero_ulp() {
    let tmp = TmpPath::dir("rustymetal_inkling2_ck", "t2");
    let tokens = [3u32, 12, 5, 29, 17, 8, 22, 14];
    let mask = completion_mask(2, tokens.len());
    let batch = Batch::single(&tokens, &mask).unwrap();

    let gguf_f32 = tmp.join("loop10_f32.gguf");
    let gguf_bf16 = tmp.join("loop10_bf16.gguf");
    let base_opts = SynthInklingOpts {
        quant_q8: false,
        loop_passes: 3,
        dims_override: Some((16, 2, 2, 8)),
        im_override: Some(16),
        n_layers_override: Some(10),
        core_range_override: Some((4, 8)),
        ..Default::default()
    };
    write_synth_inkling_gguf(&gguf_f32, &SynthInklingOpts { weight_bf16: false, ..base_opts.clone() });
    write_synth_inkling_gguf(&gguf_bf16, &SynthInklingOpts { weight_bf16: true, ..base_opts });

    for (dt_label, path) in [("f32", &gguf_f32), ("bf16", &gguf_bf16)] {
        for &dropout in &[0.0f64, 0.1] {
            let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout, seed: 109, ..LoraConfig::all_linear() };
            let mut per_dev = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let base = run_ck_steps_and_accum(path, dev, 0, &lcfg, false, &batch);
                for &ck in &[1usize, 2] {
                    let cur = run_ck_steps_and_accum(path, dev, ck, &lcfg, false, &batch);
                    assert_eq!(cur.step, base.step, "T2 {dt_label} {dev:?} dropout={dropout} ck={ck} step_batch != ck=0");
                    assert_eq!(cur.acc, base.acc, "T2 {dt_label} {dev:?} dropout={dropout} ck={ck} accum/apply != ck=0");
                }
                per_dev.push((base.step, base.acc));
            }
            assert_eq!(per_dev[0].0, per_dev[1].0, "T2 {dt_label} dropout={dropout} step_batch GPU != CPU");
            assert_eq!(per_dev[0].1, per_dev[1].1, "T2 {dt_label} dropout={dropout} accum/apply GPU != CPU");
        }
    }
}

/// T4 (integration): Silent 0-ULP fallbacks (shared adapter, untraced inference, `cache.is_some()`
/// decode, `wsp_probe`, `reap_collect` without double-tapping), `Experts::Offloaded` refusal,
/// and `estimate_memory_for` accounting on loaded Inkling 2 Loop.
#[test]
fn grad_checkpoint_t4_fallbacks_offload_and_memory_estimate() {
    let tmp = TmpPath::dir("rustymetal_inkling2_ck", "t4");
    let gguf_f32 = tmp.join("loop_f32.gguf");
    write_synth_inkling_gguf(
        &gguf_f32,
        &SynthInklingOpts { quant_q8: false, weight_bf16: false, loop_passes: 3, ..Default::default() },
    );

    let tokens = [2u32, 11, 19, 7, 25, 30, 14, 5];
    let mask = completion_mask(2, tokens.len());
    let batch = Batch::single(&tokens, &mask).unwrap();
    let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 47, ..LoraConfig::all_linear() };

    let mut m0 = Gguf::open(&gguf_f32, Device::Gpu).unwrap().load_model().unwrap();
    let mut m1 = Gguf::open(&gguf_f32, Device::Gpu).unwrap().load_model().unwrap();
    LoraAdapter::new(&m0, lcfg.clone()).unwrap().install_into(&mut m0).unwrap();
    LoraAdapter::new(&m1, lcfg.clone()).unwrap().install_into(&mut m1).unwrap();
    // Move adapter B away from 0 so every adapter path actually alters logits.
    let mut tr_init = LoraTrainer::new(&m0, 2e-2, 0.0).unwrap();
    tr_init.step_batch(&mut m0, &batch).unwrap();
    let trained = m0.adapter.as_ref().unwrap().params();
    m1.adapter.as_mut().unwrap().set_params(trained).unwrap();
    m0.checkpoint_every = 0;
    m1.checkpoint_every = 1;

    // 1. Untraced inference (`forward`, `lora::loss`, `lora::batch_loss`) & `cache.is_some()` decode.
    let mut c0 = m0.new_cache();
    let mut c1 = m1.new_cache();
    let p0 = bits(&m0.forward(&tokens[..6], &mut c0, false).unwrap().to_vec().unwrap());
    let p1 = bits(&m1.forward(&tokens[..6], &mut c1, false).unwrap().to_vec().unwrap());
    assert_eq!(p1, p0, "T4 cached prefill ck=1 != ck=0");
    let d0 = bits(&m0.forward(&tokens[6..7], &mut c0, false).unwrap().to_vec().unwrap());
    let d1 = bits(&m1.forward(&tokens[6..7], &mut c1, false).unwrap().to_vec().unwrap());
    assert_eq!(d1, d0, "T4 cached decode ck=1 != ck=0");
    assert_eq!(
        loss(&m1, &tokens, &mask).unwrap().to_bits().unwrap(),
        loss(&m0, &tokens, &mask).unwrap().to_bits().unwrap(),
        "T4 untraced lora::loss ck=1 != ck=0"
    );
    assert_eq!(
        batch_loss(&m1, &batch).unwrap().to_bits().unwrap(),
        batch_loss(&m0, &batch).unwrap().to_bits().unwrap(),
        "T4 untraced lora::batch_loss ck=1 != ck=0"
    );

    // 2. Shared adapter (`override_adapter`): `checkpoint::enabled` returns false -> 0-ULP fallback.
    let shared = std::sync::Arc::new(m0.adapter.as_ref().unwrap().clone());
    let shared_primals = shared.params();
    let (sh_loss0, sh_g0) = {
        let _ov = override_adapter(Some(std::sync::Arc::clone(&shared)));
        rustymetal::grad::value_and_grad(|_| batch_loss(&m0, &batch), &shared_primals).unwrap()
    };
    let (sh_loss1, sh_g1) = {
        let _ov = override_adapter(Some(std::sync::Arc::clone(&shared)));
        rustymetal::grad::value_and_grad(|_| batch_loss(&m1, &batch), &shared_primals).unwrap()
    };
    assert_eq!(sh_loss1.to_bits().unwrap(), sh_loss0.to_bits().unwrap(), "T4 shared adapter loss ck=1 != ck=0");
    for (i, (g1, g0)) in sh_g1.iter().zip(&sh_g0).enumerate() {
        assert_eq!(g1.to_bits().unwrap(), g0.to_bits().unwrap(), "T4 shared adapter grad {i} ck=1 != ck=0");
    }

    // 3. `wsp_probe` active: `ck=1 == ck=0` 0-ULP and NOT double-tapped (slot counts & taps match).
    let f64_bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
    for target in [WspProbeTarget::Attention, WspProbeTarget::Moe] {
        let s0 = probe_inkling2_step(&m0, &tokens, &[2, 4], target).unwrap();
        let s1 = probe_inkling2_step(&m1, &tokens, &[2, 4], target).unwrap();
        assert_eq!(s1.logits.to_bits().unwrap(), s0.logits.to_bits().unwrap(), "T4 wsp_probe {target:?} logits");
        assert_eq!(s1.accum.slots.len(), s0.accum.slots.len(), "T4 wsp_probe {target:?} slot count mismatch");
        assert_eq!(s1.accum.slots.len(), 10, "T4 wsp_probe must tap 10 slots once, not double-tap");
        for (sl1, sl0) in s1.accum.slots.iter().zip(&s0.accum.slots) {
            assert_eq!(sl1.slot_il, sl0.slot_il);
            assert_eq!(sl1.phys_layer, sl0.phys_layer);
            assert_eq!(f64_bits(&sl1.contrast_mean), f64_bits(&sl0.contrast_mean), "T4 wsp_probe contrast ck=1 != ck=0");
            assert_eq!(
                sl1.pre_o_mean.as_deref().map(f64_bits),
                sl0.pre_o_mean.as_deref().map(f64_bits),
            );
            assert_eq!(
                sl1.moe_uncond_mean.as_ref().map(|rows| rows.iter().map(|r| f64_bits(r)).collect::<Vec<_>>()),
                sl0.moe_uncond_mean.as_ref().map(|rows| rows.iter().map(|r| f64_bits(r)).collect::<Vec<_>>()),
            );
        }
        // Also exercise `wsp_probe` active under traced GPU `value_and_grad` with `ck=1` eligible.
        // (`batch_loss` feeds `tokens[..T-1]` for next-token prediction, so `seq_len == T - 1`.)
        let p0 = m0.adapter.as_ref().unwrap().params();
        let p1 = m1.adapter.as_ref().unwrap().params();
        let inp_tokens = &tokens[..tokens.len() - 1];
        let (wl0, wg0) = with_probe_guard_for_test(&m0, inp_tokens, &[2, 4], target, || {
            rustymetal::grad::value_and_grad(|_| batch_loss(&m0, &batch), &p0).unwrap()
        })
        .unwrap();
        let (wl1, wg1) = with_probe_guard_for_test(&m1, inp_tokens, &[2, 4], target, || {
            rustymetal::grad::value_and_grad(|_| batch_loss(&m1, &batch), &p1).unwrap()
        })
        .unwrap();
        assert_eq!(wl1.to_bits().unwrap(), wl0.to_bits().unwrap(), "T4 traced wsp_probe {target:?} loss ck=1 != ck=0");
        for (i, (g1, g0)) in wg1.iter().zip(&wg0).enumerate() {
            assert_eq!(g1.to_bits().unwrap(), g0.to_bits().unwrap(), "T4 traced wsp_probe {target:?} grad {i} ck=1 != ck=0");
        }
    }

    // 4. `reap_collect` active: `ck=1 == ck=0` 0-ULP and NOT double-tapped (identical fire counts/wsum).
    //    `collect_reap_model` requires a base model without an attached LoRA adapter.
    let mut m_reap0 = Gguf::open(&gguf_f32, Device::Gpu).unwrap().load_model().unwrap();
    let mut m_reap1 = Gguf::open(&gguf_f32, Device::Gpu).unwrap().load_model().unwrap();
    m_reap0.checkpoint_every = 0;
    m_reap1.checkpoint_every = 1;
    let r0 = collect_reap_model(&m_reap0, &tokens, &ReapCollectOptions::default()).unwrap();
    let r1 = collect_reap_model(&m_reap1, &tokens, &ReapCollectOptions::default()).unwrap();
    assert_eq!(r1.blocks.len(), r0.blocks.len());
    for (i, (b1, b0)) in r1.blocks.iter().zip(&r0.blocks).enumerate() {
        let (b1, b0) = (b1.as_ref().unwrap(), b0.as_ref().unwrap());
        assert_eq!(b1.fire, b0.fire, "T4 reap_collect layer {i} fire count mismatch (double-tap?)");
        assert_eq!(
            b1.wsum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b0.wsum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "T4 reap_collect layer {i} wsum mismatch"
        );
    }

    // 5. `Experts::Offloaded` refusal in checkpoint mode hits exact pinned `Error::Unsupported`.
    let off_opts = OffloadOptions { mode: OffloadMode::Moe, moe_cache_mib: 4, ..OffloadOptions::default() };
    let mut m_off = Gguf::open_with_offload(&gguf_f32, Device::Gpu, &off_opts)
        .unwrap()
        .load_model_with_offload(GgufLoadOptions::default(), &off_opts)
        .unwrap();
    LoraAdapter::new(&m_off, lcfg.clone()).unwrap().install_into(&mut m_off).unwrap();
    m_off.checkpoint_every = 1;
    let mut tr_off = LoraTrainer::new(&m_off, 1e-2, 0.0).unwrap();
    let err = tr_off.step_batch(&mut m_off, &batch).unwrap_err();
    match err {
        Error::Unsupported(msg) => assert_eq!(
            msg,
            "checkpoint: activation checkpointing is not supported with offloaded MoE experts"
        ),
        other => panic!("expected pinned Unsupported error for offloaded MoE experts, got {other:?}"),
    }

    // 6. `estimate_memory_for` on loaded synthetic `inkling2_loop`: monotonic drop & ck>=1 clamp.
    let shape = TrainShape { seq_len: 512, batch: 1, is_dpo: false };
    let est0 = estimate_memory_for(&m0, &lcfg, 0, shape).unwrap();
    let est1 = estimate_memory_for(&m0, &lcfg, 1, shape).unwrap();
    let est2 = estimate_memory_for(&m0, &lcfg, 2, shape).unwrap();
    assert!(
        est1.activation_bytes < est0.activation_bytes,
        "expected ck=1 ({}) < ck=0 ({})",
        est1.activation_bytes,
        est0.activation_bytes
    );
    assert_eq!(
        est2.activation_bytes, est1.activation_bytes,
        "Inkling 2 clamps ck>=1 to sub-layer granularity"
    );
    let est_dpo = estimate_memory_for(&m0, &lcfg, 1, TrainShape { is_dpo: true, ..shape }).unwrap();
    assert_eq!(est_dpo.activation_bytes, 2 * est1.activation_bytes);
}

/// T5 (opt-in `#[ignore]`): Wide synthetic `inkling2_loop` peak GPU allocation is strictly lower
/// with `checkpoint_every = 1` vs `0` while keeping 0-ULP bit-identity.
#[test]
#[ignore]
fn grad_checkpoint_peak_mem() {
    let _serial = PEAK_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("RUSTYMETAL_INKLING2_PEAK_ISOLATED").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .env("RUSTYMETAL_INKLING2_PEAK_ISOLATED", "1")
            .args(["--exact", "grad_checkpoint::grad_checkpoint_peak_mem", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "stdout:\n{stdout}\nstderr:\n{}", String::from_utf8_lossy(&out.stderr));
        return;
    }
    let tmp = TmpPath::dir("rustymetal_inkling2_ck", "t5_peak");
    let gguf_wide = tmp.join("wide_loop_bf16.gguf");
    write_synth_inkling_gguf(
        &gguf_wide,
        &SynthInklingOpts {
            quant_q8: false,
            weight_bf16: true,
            loop_passes: 3,
            dims_override: Some((512, 8, 4, 64)),
            im_override: Some(512),
            ..Default::default()
        },
    );

    let t_len = 256usize;
    let tokens: Vec<u32> = (0..t_len).map(|i| ((i * 7 + 3) % 45) as u32).collect();
    let mask = completion_mask(4, t_len);
    let batch = Batch::single(&tokens, &mask).unwrap();
    let lcfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        seed: 55,
        ..LoraConfig::default()
    };

    let mut peaks = [0isize; 2];
    let mut snaps = Vec::new();
    for (idx, ck) in [0usize, 1].into_iter().enumerate() {
        let mut m = Gguf::open(&gguf_wide, Device::Gpu).unwrap().load_model().unwrap();
        LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
        m.checkpoint_every = ck;
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        // Warm up one step so one-off pipelines/state are excluded.
        tr.step_batch(&mut m, &batch).unwrap();
        let base = alloc::live_bytes();
        alloc::reset_peak();
        let st = tr.step_batch(&mut m, &batch).unwrap();
        peaks[idx] = alloc::peak_bytes() - base;
        let mut snap = stats_bits(&st);
        snap.extend(adapter_param_bits(&m));
        snaps.push(snap);
    }
    eprintln!(
        "inkling2_loop grad_checkpoint_peak_mem: ck=0 peak delta = {:.2} MiB, ck=1 peak delta = {:.2} MiB",
        peaks[0] as f64 / (1024.0 * 1024.0),
        peaks[1] as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(snaps[1], snaps[0], "T5 peak step: ck=1 != ck=0 (0-ULP)");
    assert!(peaks[0] > 0 && peaks[1] > 0, "T5 peaks not observed: {peaks:?}");
    assert!(
        peaks[1] < peaks[0],
        "T5 inkling2_loop peak with ck=1 ({} B) >= ck=0 ({} B)",
        peaks[1],
        peaks[0]
    );
}
