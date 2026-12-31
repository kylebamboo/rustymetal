use super::*;

// ---- deterministic fine-tuning ---------------------------------------------------------------

struct Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
}

fn fine_tune(k: Kind, dev: Device, steps: usize) -> Run {
    let mut m = build(k, dev);
    let before: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 11, ..LoraConfig::default() }.with_mlp()).unwrap());
    // two examples of different lengths, alternating: a prompt then a completion following
    // x[t+1] = (5 x[t] + 3) mod V
    let seq = |start: u32, len: usize| -> Vec<u32> { (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect() };
    let data = [(seq(7, 14), 4), (seq(30, 9), 3)];
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    // the trainer's norm is the norm of exactly the adapter gradients
    let (toks, p) = &data[0];
    let mask0 = lora::completion_mask(*p, toks.len());
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, toks, &mask0), &params).unwrap().1;
    let want_norm = bits(&optim::grad_norm(&g).unwrap());
    let (mut losses, mut norms) = (vec![], vec![]);
    for s in 0..steps {
        let (toks, p) = &data[s % 2];
        let st = tr.step(&mut m, toks, &lora::completion_mask(*p, toks.len())).unwrap();
        if s == 0 {
            assert_eq!(vec![st.grad_norm.to_bits()], want_norm, "{k:?}: the step's norm covers other arrays than the adapter gradients");
        }
        losses.push(st.loss.to_bits());
        norms.push(st.grad_norm.to_bits());
    }
    let after: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    assert_eq!(before, after, "{k:?}: a frozen base weight changed");
    Run { losses, norms, params: m.adapter.as_ref().unwrap().params().iter().map(bits).collect() }
}

#[test]
fn fine_tuning_is_bit_identical_on_gpu_cpu_and_across_runs() {
    let steps = 20;
    for k in [Kind::Mlx4, Kind::GgufQ8] {
        let g = fine_tune(k, Device::Gpu, steps);
        let loss = |r: &Run, i: usize| f32::from_bits(r.losses[i]);
        let norm = |r: &Run, i: usize| f32::from_bits(r.norms[i]);
        // the two examples alternate: compare each example's first and last loss
        assert!(loss(&g, steps - 2) < 0.7 * loss(&g, 0) && loss(&g, steps - 1) < 0.7 * loss(&g, 1), "{k:?}: loss should fall: {:?}", g.losses.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>());
        assert!(norm(&g, 0).is_finite() && norm(&g, 0) > 0.0, "{k:?}: first gradient norm {}", norm(&g, 0));
        let n0 = norm(&g, 0);
        assert!(g.norms.iter().all(|&b| f32::from_bits(b).is_finite()));
        assert!(norm(&g, steps - 1) < 100.0 * n0 && norm(&g, steps - 1) > n0 / 100.0, "{k:?}: norm {n0} -> {}", norm(&g, steps - 1));
        let g2 = fine_tune(k, Device::Gpu, steps);
        assert_eq!((&g.losses, &g.norms, &g.params), (&g2.losses, &g2.norms, &g2.params), "{k:?}: two GPU runs differ");
        let c = fine_tune(k, Device::Cpu, steps);
        assert_eq!(g.losses, c.losses, "{k:?}: loss curves differ GPU vs CPU");
        assert_eq!(g.norms, c.norms, "{k:?}: gradient norms differ GPU vs CPU");
        assert_eq!(g.params, c.params, "{k:?}: adapter weights differ GPU vs CPU");
        println!("{k:?}: loss {:.4} -> {:.4}, grad norm {:.4} -> {:.4} over {steps} steps; GPU == CPU == rerun", loss(&g, 0), loss(&g, steps - 2), n0, norm(&g, steps - 1));
    }
}

/// Fail-closed non-finite loss / `grad_norm` commit guard in `LoraTrainer::update`:
/// bitwise (`to_bits()`) rollback of adapter weights, `modules_to_save` weights, AdamW `m`/`v` +
/// `steps()`, and `dropout_step`; direct `apply()` preserves `pending()` while `step_accum()` clears it.
#[test]
fn lora_trainer_refuses_non_finite_loss_or_grad_norm_with_bitwise_rollback() {
    let toks: Vec<u32> = [3, 11, 27, 42, 7, 19, 55, 12, 8].to_vec();
    let mask = lora::completion_mask(3, toks.len());
    let targets = mask.iter().skip(1).filter(|&&b| b).count();
    let batch = lora::Batch::single(&toks, &mask).unwrap();
    let snapshot = |m: &LlamaModel, tr: &LoraTrainer| {
        let ad_bits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        let saved_bits = bits(&m.layers[0].input_norm.weight);
        let (ms, vs) = tr.adamw().unwrap().moments();
        let m_bits: Vec<Vec<u32>> = ms.iter().map(bits).collect();
        let v_bits: Vec<Vec<u32>> = vs.iter().map(bits).collect();
        (ad_bits, saved_bits, m_bits, v_bits, tr.adamw().unwrap().steps(), tr.dropout_step())
    };
    let assert_refusal = |res: rustymetal::Result<lora::StepStats>, label: &str| match res {
        Err(Error::Internal(msg)) => assert!(
            msg.starts_with("lora_train: non-finite loss or grad_norm (loss="),
            "{label}: unexpected message: {msg}"
        ),
        other => panic!("{label}: expected Error::Internal, got {other:?}"),
    };
    for dev in [Device::Cpu, Device::Gpu] {
        // 1) Non-finite loss + grad_norm after a valid step (non-zero AdamW moments & step=1).
        let mut m = build(Kind::DenseF32, dev);
        let lcfg = LoraConfig {
            r: 4,
            alpha: 8.0,
            seed: 19,
            modules_to_save: vec!["input_layernorm".into()],
            ..LoraConfig::default()
        };
        m.adapter = Some(LoraAdapter::new(&m, lcfg).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.01).unwrap();
        let st0 = tr.step(&mut m, &toks, &mask).unwrap();
        assert!(st0.loss.is_finite() && st0.grad_norm.is_finite());
        assert_eq!((tr.adamw().unwrap().steps(), tr.dropout_step()), (1, 1));
        let before = snapshot(&m, &tr);

        // Poison frozen final norm (untracked by adapter) so forward/backward goes non-finite.
        let n_d = m.norm.weight.size();
        m.norm.weight = Array::from_slice(&vec![f32::NAN; n_d], &[n_d], dev).unwrap();

        assert_refusal(tr.step(&mut m, &toks, &mask), &format!("{dev:?} step"));
        assert_eq!(snapshot(&m, &tr), before, "{dev:?}: step mutated state on non-finite");
        assert_eq!(tr.pending(), (0, 0));

        assert_refusal(tr.step_batch(&mut m, &batch), &format!("{dev:?} step_batch"));
        assert_eq!(snapshot(&m, &tr), before, "{dev:?}: step_batch mutated state on non-finite");
        assert_eq!(tr.pending(), (0, 0));

        tr.accumulate(&m, &batch).unwrap();
        assert_eq!(tr.pending(), (1, targets));
        assert_refusal(tr.apply(&mut m), &format!("{dev:?} apply"));
        assert_eq!(snapshot(&m, &tr), before, "{dev:?}: apply mutated state on non-finite");
        assert_eq!(tr.pending(), (1, targets), "{dev:?}: direct apply must keep pending intact on Err");
        tr.discard();
        assert_eq!(tr.pending(), (0, 0));

        assert_refusal(tr.step_accum(&mut m, &[batch.clone(), batch.clone()]), &format!("{dev:?} step_accum"));
        assert_eq!(snapshot(&m, &tr), before, "{dev:?}: step_accum mutated state on non-finite");
        assert_eq!(tr.pending(), (0, 0), "{dev:?}: step_accum must clear pending on Err");

        // 2) Finite loss + non-finite grad_norm (+inf): B=0 keeps forward loss finite while huge scale overflows grad_norm.
        let mut m2 = build(Kind::DenseF32, dev);
        let big_cfg = LoraConfig { r: 2, alpha: 1e25, seed: 23, ..LoraConfig::default() };
        m2.adapter = Some(LoraAdapter::new(&m2, big_cfg).unwrap());
        let mut tr2 = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
        let before2 = snapshot(&m2, &tr2);
        match tr2.step(&mut m2, &toks, &mask) {
            Err(Error::Internal(msg)) => {
                assert!(msg.starts_with("lora_train: non-finite loss or grad_norm (loss="), "{dev:?}: {msg}");
                assert!(msg.contains("grad_norm=inf)") && !msg.contains("loss=NaN") && !msg.contains("loss=inf"), "{dev:?}: expected finite loss + inf grad_norm, got {msg}");
            }
            other => panic!("{dev:?}: expected Error::Internal for finite loss + inf grad_norm, got {other:?}"),
        }
        assert_eq!(snapshot(&m2, &tr2), before2, "{dev:?}: finite-loss/inf-grad_norm mutated state");
    }
}
