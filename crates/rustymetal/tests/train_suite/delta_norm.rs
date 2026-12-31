use crate::dpo_ref_cache_and_export_boundaries::write_dpo_cli_tokenizer;
use crate::finetune::{DenseKind, TOKENS, build_dense, build_dense_arrays, cfg_json, tmp_dir};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, preference_batch_loss,
    ref_pair_nll_sums,
};
use rustymetal::finetune::save_safetensors;
use rustymetal::grad::value_and_grad;
use rustymetal::lora::{
    DeltaNormClamp, DeltaNormMode, Ia3Config, LoraAdapter, LoraConfig, LoraLayer, LoraTrainer,
    Module, Targets, completion_mask, loss,
};
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, BinaryOp, Device};
use std::process::{Command, Output};

fn model(dora: bool) -> LlamaModel {
    let mut model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        target_modules: Targets::Modules(vec!["q_proj".into()]),
        use_dora: dora,
        ..Default::default()
    };
    LoraAdapter::new(&model, cfg)
        .unwrap()
        .install_into(&mut model)
        .unwrap();
    model
}

fn bits(params: &[Array]) -> Vec<Vec<u32>> {
    params.iter().map(|p| p.to_bits().unwrap()).collect()
}

fn frob(a: &Array) -> f32 {
    a.to_vec()
        .unwrap()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt()
}

fn dense_delta(layer: &LoraLayer) -> f32 {
    layer.scale.abs() * frob(&layer.b.try_matmul(&layer.a).unwrap())
}

fn close(actual: f32, expected: f32) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!(
        (actual - expected).abs() <= 1e-5 * expected.abs(),
        "{actual} vs {expected}"
    );
}

#[test]
fn lora_and_dpo_telemetry_only_match_the_uninstrumented_adamw_update() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mask = completion_mask(3, TOKENS.len());
    let pair =
        PreferencePair::new(3, TOKENS.to_vec(), [&TOKENS[..3], &[6, 8, 7]].concat()).unwrap();
    let batch = PreferenceBatch::single(pair).unwrap();
    for preference in [false, true] {
        let mut model = model(false);
        let params = model.adapter.as_ref().unwrap().params();
        let cfg = DpoConfig::default();
        let mut lora = LoraTrainer::new(&model, 0.01, 0.0).unwrap();
        let mut dpo = DpoTrainer::new(&model, cfg, 0.01, 0.0).unwrap();
        assert_eq!(lora.delta_norm_clamp(), None);
        assert_eq!(dpo.delta_norm_clamp(), None);
        let refs = preference.then(|| ref_pair_nll_sums(&mut model, &batch).unwrap());
        let (expected_loss, grads) = value_and_grad(
            |_| match &refs {
                Some((w, l)) => preference_batch_loss(&model, &batch, &cfg, Some((w, l))),
                None => loss(&model, &TOKENS, &mask),
            },
            &params,
        )
        .unwrap();
        let mut opt = if preference {
            dpo.adamw().unwrap().clone()
        } else {
            lora.adamw().unwrap().clone()
        };
        let expected = opt.step(&params, &grads).unwrap();
        let mut roots: Vec<_> = expected.iter().rev().collect();
        roots.push(&expected_loss);
        roots.extend(opt.state());
        rustymetal::eval(&roots).unwrap();
        let (observed_loss, max, rms, count) = if preference {
            let s = dpo.step_batch(&mut model, &batch).unwrap();
            (
                s.loss,
                s.max_lora_frob,
                s.max_lora_rms_frob,
                s.clamped_lora_modules,
            )
        } else {
            let s = lora.step(&mut model, &TOKENS, &mask).unwrap();
            (
                s.loss,
                s.max_lora_frob,
                s.max_lora_rms_frob,
                s.clamped_lora_modules,
            )
        };
        let adapter = model.adapter.as_ref().unwrap();
        assert_eq!(
            observed_loss.to_bits(),
            expected_loss.to_bits().unwrap()[0],
            "preference={preference}"
        );
        assert_eq!(
            bits(&adapter.params()),
            bits(&expected),
            "preference={preference}"
        );
        let mut dense_max = 0.0_f32;
        for i in 0..model.layers.len() {
            let layer = adapter.get(i, Module::Q).unwrap();
            dense_max = dense_max.max(dense_delta(layer));
        }
        assert!(dense_max > 0.0);
        close(max, dense_max);
        close(
            rms,
            dense_max / (adapter.get(0, Module::Q).unwrap().b.shape()[0] as f32).sqrt(),
        );
        assert_eq!(count, 0);
    }
}

#[test]
fn lora_dora_clamp_preserves_factor_balance_magnitude_and_moments() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut unbounded = model(true);
    let mut clamped = model(true);
    let tau = 0.15;
    let clamp = DeltaNormClamp::new(tau, DeltaNormMode::Abs).unwrap();
    let mask = completion_mask(3, TOKENS.len());
    let mut baseline = LoraTrainer::new(&unbounded, 1.0, 0.0).unwrap();
    let mut trainer = LoraTrainer::new(&clamped, 1.0, 0.0)
        .unwrap()
        .with_delta_norm_clamp(Some(clamp));
    assert_eq!(trainer.delta_norm_clamp(), Some(clamp));
    let expected = baseline.step(&mut unbounded, &TOKENS, &mask).unwrap();
    let clamped_stats = trainer.step(&mut clamped, &TOKENS, &mask).unwrap();
    assert_eq!(clamped_stats.loss.to_bits(), expected.loss.to_bits());
    assert_eq!(
        clamped_stats.max_lora_frob.to_bits(),
        expected.max_lora_frob.to_bits()
    );
    let a = unbounded.adapter.as_ref().unwrap();
    let b = clamped.adapter.as_ref().unwrap();
    assert_eq!(clamped_stats.clamped_lora_modules, clamped.layers.len());
    let base = build_dense_arrays(DenseKind::TiedF32, Device::Cpu);
    for i in 0..clamped.layers.len() {
        let a = a.get(i, Module::Q).unwrap();
        let b = b.get(i, Module::Q).unwrap();
        assert!(dense_delta(a) > tau);
        close(dense_delta(b), tau);
        close(frob(&b.a) / frob(&b.b), frob(&a.a) / frob(&a.b));
        assert_eq!(
            b.magnitude().unwrap().to_bits().unwrap(),
            a.magnitude().unwrap().to_bits().unwrap()
        );
        let norm_before = a.dora_norm().unwrap().to_bits().unwrap();
        let norm_after = b.dora_norm().unwrap().to_bits().unwrap();
        assert_ne!(norm_after, norm_before);
        let base_w = &base[&format!("model.layers.{i}.self_attn.q_proj.weight")];
        let dense_delta =
            b.b.try_matmul(&b.a)
                .unwrap()
                .try_binary(&Array::scalar(b.scale, Device::Cpu).unwrap(), BinaryOp::Mul)
                .unwrap();
        let weight = base_w.try_binary(&dense_delta, BinaryOp::Add).unwrap();
        let expected_norm = weight
            .try_binary(&weight, BinaryOp::Mul)
            .unwrap()
            .try_sum(-1)
            .unwrap()
            .try_sqrt()
            .unwrap()
            .to_bits()
            .unwrap();
        assert_eq!(norm_after, expected_norm);
    }
    let (m, v) = trainer.adamw().unwrap().moments();
    let (expected_m, expected_v) = baseline.adamw().unwrap().moments();
    assert_eq!((bits(m), bits(v)), (bits(expected_m), bits(expected_v)));
    trainer.set_delta_norm_clamp(None);
    assert_eq!(trainer.delta_norm_clamp(), None);
}

#[test]
fn lora_norm_ignores_ia3_and_rejects_overflow_before_commit() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mask = completion_mask(3, TOKENS.len());
    let mut ia3 = build_dense(DenseKind::TiedF32, Device::Cpu);
    LoraAdapter::new_ia3(&ia3, Ia3Config::default())
        .unwrap()
        .install_into(&mut ia3)
        .unwrap();
    let mut trainer = LoraTrainer::new(&ia3, 0.01, 0.0).unwrap();
    let s = trainer.step(&mut ia3, &TOKENS, &mask).unwrap();
    assert_eq!(
        (
            s.max_lora_frob.to_bits(),
            s.max_lora_rms_frob.to_bits(),
            s.clamped_lora_modules
        ),
        (0, 0, 0)
    );

    let mut lora = model(false);
    let adapter = lora.adapter.as_mut().unwrap();
    let mut params = adapter.params();
    // A nonzero B gives both factors finite, nonzero gradients. The large
    // step can then overflow the restored delta norm.
    for b in params.iter_mut().skip(1).step_by(2) {
        let values: Vec<_> = (0..b.size())
            .map(|i| if i % 3 == 0 { 0.125 } else { -0.0625 })
            .collect();
        *b = Array::from_slice(&values, b.shape(), b.device()).unwrap();
    }
    adapter.set_params(params).unwrap();
    let mut trainer = LoraTrainer::new(&lora, 1e20, 0.0).unwrap();
    let before = bits(&lora.adapter.as_ref().unwrap().params());
    let before_state = trainer
        .adamw().unwrap()
        .state()
        .iter()
        .map(|p| p.to_bits().unwrap())
        .collect::<Vec<_>>();
    let err = trainer.step(&mut lora, &TOKENS, &mask).unwrap_err();
    assert!(
        err.to_string().contains("non-finite max_lora_frob"),
        "{err}"
    );
    assert_eq!(bits(&lora.adapter.as_ref().unwrap().params()), before);
    assert_eq!(
        trainer
            .adamw().unwrap()
            .state()
            .iter()
            .map(|p| p.to_bits().unwrap())
            .collect::<Vec<_>>(),
        before_state
    );
    assert_eq!(trainer.adamw().unwrap().steps(), 0);
}

fn cmd(command: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .arg(command)
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn delta_norm_cli_rejects_invalid_flags_before_model_access() {
    let root = tmp_dir("invalid-delta-clamp");
    let out = root.join("out");
    for command in ["lora-train", "dpo-train"] {
        let help = cmd(command, &["--help"]);
        assert!(help.status.success());
        let help = String::from_utf8(help.stdout).unwrap();
        assert!(
            help.contains("--max-lora-frob X") && help.contains("--max-lora-frob-mode abs|rms")
        );
        for (flags, expected) in [
            (
                &["--max-lora-frob", "0"][..],
                "--max-lora-frob must be a finite number > 0",
            ),
            (
                &["--max-lora-frob", "-0.1"],
                "--max-lora-frob must be a finite number > 0",
            ),
            (
                &["--max-lora-frob", "nan"],
                "--max-lora-frob must be a finite number > 0",
            ),
            (
                &["--max-lora-frob", "inf"],
                "--max-lora-frob must be a finite number > 0",
            ),
            (
                &["--max-lora-frob", "bad"],
                "--max-lora-frob must be a finite number > 0",
            ),
            (
                &["--max-lora-frob", "1", "--max-lora-frob-mode", "unknown"],
                r#"--max-lora-frob-mode must be abs or rms, got \"unknown\""#,
            ),
            (
                &["--max-lora-frob-mode", "rms"],
                "--max-lora-frob-mode requires --max-lora-frob",
            ),
            (
                &["--ia3", "--max-lora-frob", "1"],
                "--max-lora-frob cannot be combined with --ia3",
            ),
        ] {
            let args = [
                flags,
                &["--cpu", "--out", out.to_str().unwrap(), "no-such-model"],
            ]
            .concat();
            let result = cmd(command, &args);
            let log = String::from_utf8_lossy(&result.stderr);
            assert!(
                !result.status.success() && log.contains(expected),
                "{command}: {log}"
            );
            assert!(!out.exists());
        }
    }
}

#[test]
fn delta_norm_cli_clamps_and_logs_in_both_trainers() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("delta-clamp");
    let model_path = root.join("model");
    let kind = DenseKind::TiedF32;
    let mut model = build_dense(kind, Device::Cpu);
    save_safetensors(&model, &model_path).unwrap();
    std::fs::write(model_path.join("config.json"), cfg_json(kind)).unwrap();
    write_dpo_cli_tokenizer(&model_path);
    for (command, row, mode_flags, rms) in [
        (
            "lora-train",
            r#"{"prompt":"ab","response":"c","append_eos":false}"#,
            &[][..],
            false,
        ),
        (
            "dpo-train",
            r#"{"prompt":"ab","chosen":"c","rejected":"de"}"#,
            &["--max-lora-frob-mode", "rms"][..],
            true,
        ),
    ] {
        let data = root.join(format!("{command}.jsonl"));
        let out = root.join(command);
        std::fs::write(&data, format!("{row}\n")).unwrap();
        let args = [
            &[
                "--cpu",
                "--raw",
                "--skip-preflight",
                "--steps",
                "1",
                "--rank",
                "2",
                "--lr",
                "0.01",
                "--max-lora-frob",
                "1e-6",
                "--data",
                data.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                model_path.to_str().unwrap(),
            ][..],
            mode_flags,
        ]
        .concat();
        let output = cmd(command, &args);
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{command}: {log}");
        let step = log.lines().find(|line| line.starts_with("step ")).unwrap();
        assert!(
            step.contains("max_frob") && step.contains("rms_frob"),
            "{step}"
        );
        let count: usize = step
            .split("clamped ")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(count > 0, "{step}");
        LoraAdapter::load_into(&out, &mut model).unwrap();
        let layer = model.adapter.as_ref().unwrap().get(0, Module::Q).unwrap();
        let divisor = if rms {
            (layer.b.shape()[0] as f32).sqrt()
        } else {
            1.0
        };
        close(dense_delta(layer) / divisor, 1e-6);
    }
}

#[test]
fn delta_norm_cli_rejects_loaded_ia3_before_training_or_export() {
    let root = tmp_dir("delta-clamp-loaded-ia3");
    let model_path = root.join("model");
    let kind = DenseKind::TiedF32;
    save_safetensors(&build_dense(kind, Device::Cpu), &model_path).unwrap();
    std::fs::write(model_path.join("config.json"), cfg_json(kind)).unwrap();
    write_dpo_cli_tokenizer(&model_path);
    let sft = root.join("sft.jsonl");
    let prefs = root.join("prefs.jsonl");
    std::fs::write(
        &sft,
        "{\"prompt\":\"ab\",\"response\":\"c\",\"append_eos\":false}\n",
    )
    .unwrap();
    std::fs::write(
        &prefs,
        "{\"prompt\":\"ab\",\"chosen\":\"c\",\"rejected\":\"de\"}\n",
    )
    .unwrap();
    let checkpoint = root.join("checkpoint");
    let model = model_path.to_str().unwrap();
    let sft = sft.to_str().unwrap();
    let state = checkpoint.to_str().unwrap();
    let output = cmd(
        "lora-train",
        &[
            "--cpu",
            "--raw",
            "--skip-preflight",
            "--ia3",
            "--steps",
            "2",
            "--max-steps-this-run",
            "1",
            "--save-trainer-state",
            "--data",
            sft,
            "--out",
            state,
            model,
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    for (index, (command, init, data)) in [
        ("lora-train", "--init-adapter", sft),
        ("lora-train", "--resume", sft),
        ("dpo-train", "--init-adapter", prefs.to_str().unwrap()),
    ]
    .into_iter()
    .enumerate()
    {
        let out = root.join(format!("refused-{index}"));
        let cache = root.join("ref-cache.safetensors");
        let mut args = vec![
            "--cpu",
            "--raw",
            "--skip-preflight",
            init,
            state,
            "--max-lora-frob",
            "1",
            "--data",
            data,
            "--out",
            out.to_str().unwrap(),
            model,
        ];
        if command == "dpo-train" {
            args.extend(["--allow-base-ref", "--cache-ref-logprobs", cache.to_str().unwrap()]);
        }
        let output = cmd(command, &args);
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success()
                && log.contains("--max-lora-frob cannot be combined with an IA3 adapter"),
            "{command} {init}: {log}"
        );
        assert!(!log.lines().any(|line| line.starts_with("step ")), "{log}");
        assert!(!out.exists());
        assert!(!cache.exists());
    }
}
