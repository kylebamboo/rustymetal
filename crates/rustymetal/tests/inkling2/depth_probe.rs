use super::*;
use rustymetal::lora::{LoraTrainer, completion_mask, override_adapter};
use rustymetal::nn::{LlamaModel, inkling2_loop_depth_nlls};
use rustymetal::wsp::{ColumnTarget, EditOp, WeightEditSession, detach_mapped_float_wsp_targets};
use std::sync::Arc;

/// Reference exact chunked F32 mean next-token NLL using standard `hidden_states` +
/// `for_each_exact_logits_chunk` (`mask` has length `T - 1`, aligned to `tokens[i + 1]`).
fn standard_exact_nll(model: &LlamaModel, tokens: &[u32], mask: &[bool]) -> f32 {
    let t = tokens.len();
    assert_eq!(mask.len(), t - 1);
    let h = model.hidden_states(tokens).unwrap();
    let mut rows = Vec::new();
    let mut targets = Vec::new();
    for (i, &keep) in mask.iter().enumerate() {
        if keep {
            rows.push(i as u32);
            targets.push(tokens[i + 1]);
        }
    }
    let dev = model.device;
    let h_tgt = if rows.len() == t - 1 {
        h.try_slice(0, 0, t - 1).unwrap()
    } else {
        h.try_take_rows(&Array::from_indices(&rows, &[rows.len()], dev).unwrap())
            .unwrap()
    };
    let mut sum = 0.0_f64;
    model
        .for_each_exact_logits_chunk(&h_tgt, |row_start, chunk| {
            let len = chunk.shape()[0];
            let idx = Array::from_indices(&targets[row_start..row_start + len], &[len], dev).unwrap();
            let nlls = chunk
                .try_astype(Dtype::F32)
                .unwrap()
                .try_log_softmax(-1)
                .unwrap()
                .try_take_along_last(&idx)
                .unwrap()
                .try_neg()
                .unwrap()
                .to_vec()
                .unwrap();
            for v in nlls {
                sum += f64::from(v);
            }
            Ok(())
        })
        .unwrap();
    (sum / (targets.len() as f64)) as f32
}

/// Reference exact NLL at loop depth `k` by setting `loop_cfg.num_passes = k` on a freshly loaded copy.
fn standard_depth_k_nll(path: &Path, dev: Device, k: usize, tokens: &[u32], mask: &[bool]) -> f32 {
    let mut m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.inkling2.as_mut().unwrap().config.loop_cfg.as_mut().unwrap().num_passes = k;
    standard_exact_nll(&m, tokens, mask)
}

#[test]
fn depth_probe_bare_0ulp_parity_all_depths_gpu_eq_cpu_and_chunked() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "depth-probe-bare");
    let path = tmp.join("loop_bf16.gguf");
    write_synth_inkling_gguf(
        &path,
        &SynthInklingOpts {
            quant_q8: false,
            weight_bf16: true,
            loop_passes: 3,
            ..Default::default()
        },
    );

    let m_gpu = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let m_cpu = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();

    let tokens = [3u32, 11, 27, 5, 19, 41, 8, 14];
    let all_mask = vec![true; tokens.len() - 1];
    let partial_mask = vec![false, false, true, false, true, true, true];

    for (label, mask) in [("all_true", &all_mask), ("partial", &partial_mask)] {
        let h_before = bits(&m_gpu.hidden_states(&tokens).unwrap().to_vec().unwrap());
        let nlls_gpu = inkling2_loop_depth_nlls(&m_gpu, &tokens, mask).unwrap();
        let nlls_cpu = inkling2_loop_depth_nlls(&m_cpu, &tokens, mask).unwrap();
        let h_after = bits(&m_gpu.hidden_states(&tokens).unwrap().to_vec().unwrap());

        assert_eq!(h_before, h_after, "{label}: depth_probe altered hidden_states");
        assert_eq!(nlls_gpu.len(), 3, "{label}");
        assert_eq!(nlls_cpu.len(), 3, "{label}");
        for k in 0..3 {
            assert!(nlls_gpu[k].is_finite() && nlls_gpu[k] > 0.0, "{label} k={}: {}", k + 1, nlls_gpu[k]);
            assert_eq!(
                nlls_gpu[k].to_bits(),
                nlls_cpu[k].to_bits(),
                "{label}: GPU != CPU at depth k={}",
                k + 1
            );
            let expected_k = standard_depth_k_nll(&path, Device::Gpu, k + 1, &tokens, mask);
            assert_eq!(
                nlls_gpu[k].to_bits(),
                expected_k.to_bits(),
                "{label}: 0-ULP mismatch at depth k={}: probe={} vs std={expected_k}",
                k + 1,
                nlls_gpu[k]
            );
        }
        assert_ne!(nlls_gpu[0].to_bits(), nlls_gpu[1].to_bits(), "{label}: k=1 == k=2");
        assert_ne!(nlls_gpu[1].to_bits(), nlls_gpu[2].to_bits(), "{label}: k=2 == k=3");

        // Explicit k = K parity against live model standard forward_hidden + for_each_exact_logits_chunk.
        let std_k = standard_exact_nll(&m_gpu, &tokens, mask);
        assert_eq!(nlls_gpu[2].to_bits(), std_k.to_bits(), "{label}: k=K != standard_exact_nll");
    }

    // Multi-chunk boundary (> MAX_EXACT_LOGIT_CHUNK_ROWS = 128 scored rows).
    let long_tokens: Vec<u32> = (0..136u32).map(|i| (i * 7 + 3) % 45).collect();
    let long_mask: Vec<bool> = (0..long_tokens.len() - 1).map(|i| i != 0 && i != 4 && i != 130).collect();
    assert!(long_mask.iter().filter(|&&b| b).count() > LlamaModel::MAX_EXACT_LOGIT_CHUNK_ROWS);
    let long_probe = inkling2_loop_depth_nlls(&m_gpu, &long_tokens, &long_mask).unwrap();
    let long_std = standard_exact_nll(&m_gpu, &long_tokens, &long_mask);
    assert_eq!(long_probe.len(), 3);
    assert_eq!(
        long_probe[2].to_bits(),
        long_std.to_bits(),
        "chunked (>128 rows) k=K parity mismatch"
    );
}

#[test]
fn depth_probe_wsp_coda_patch_and_active_adapter_0ulp_parity_and_dropout_forced_off() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "depth-probe-wsp-lora");
    let path = tmp.join("loop_24l_bf16.gguf");
    // Literal Inkling-2-Mini layer schedule: prelude 0..6, looped core L6..L17 (K=3), coda L18..L23.
    write_synth_inkling_gguf(
        &path,
        &SynthInklingOpts {
            quant_q8: false,
            weight_bf16: true,
            loop_passes: 3,
            dims_override: Some((32, 4, 2, 8)),
            im_override: Some(16),
            n_layers_override: Some(24),
            core_range_override: Some((6, 18)),
            ..Default::default()
        },
    );

    let tokens = [4u32, 9, 17, 23, 6, 31, 12];
    let mask = vec![false, true, true, false, true, true];

    let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let bare_nlls = inkling2_loop_depth_nlls(&m, &tokens, &mask).unwrap();

    // 1. Apply in-place WSP edits across coda layers L18..L23 (`o_proj` column scale + projection).
    detach_mapped_float_wsp_targets(&mut m).unwrap();
    let mut sess = WeightEditSession::new(&m).unwrap();
    sess.apply(
        &mut m,
        &EditOp::ScaleColumns {
            layer: 18,
            target: ColumnTarget::AttnOut,
            cols: vec![0, 1, 2, 3],
            scale: 1.45,
        },
    )
    .unwrap();
    let dir: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin()).collect();
    sess.apply(
        &mut m,
        &EditOp::ProjectColumns {
            layer: 23,
            target: ColumnTarget::AttnOut,
            cols: vec![4, 5, 6, 7],
            dir_f32: dir,
            alpha: 0.75,
            norm_preserving: false,
        },
    )
    .unwrap();
    assert!(m.wsp_mutated());

    let wsp_nlls = inkling2_loop_depth_nlls(&m, &tokens, &mask).unwrap();
    assert_ne!(wsp_nlls[2].to_bits(), bare_nlls[2].to_bits(), "WSP coda edit had no effect");
    assert_eq!(
        wsp_nlls[2].to_bits(),
        standard_exact_nll(&m, &tokens, &mask).to_bits(),
        "WSP coda patch k=K != standard_exact_nll"
    );

    // 2. Attach a trained non-zero LoRA adapter with `dropout = 0.5` on `m.adapter`.
    let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.5, seed: 42, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
    let train_mask = completion_mask(2, tokens.len());
    let mut trainer = LoraTrainer::new(&m, 2e-2, 0.0).unwrap();
    trainer.step(&mut m, &tokens, &train_mask).unwrap();

    let h_before = bits(&m.hidden_states(&tokens).unwrap().to_vec().unwrap());
    let wsp_lora_nlls = inkling2_loop_depth_nlls(&m, &tokens, &mask).unwrap();
    let h_after = bits(&m.hidden_states(&tokens).unwrap().to_vec().unwrap());
    assert_eq!(h_before, h_after, "depth_probe mutated model or adapter state");
    assert_ne!(
        wsp_lora_nlls[2].to_bits(),
        wsp_nlls[2].to_bits(),
        "active LoRA adapter had no effect"
    );
    assert_eq!(
        wsp_lora_nlls[2].to_bits(),
        standard_exact_nll(&m, &tokens, &mask).to_bits(),
        "WSP + model.adapter k=K != standard_exact_nll"
    );

    // Verify k = 1, 2, 3 all match `standard_exact_nll` with WSP + model.adapter active!
    let orig_passes = m.inkling2.as_ref().unwrap().config.loop_cfg.as_ref().unwrap().num_passes;
    for k in 1..=orig_passes {
        m.inkling2.as_mut().unwrap().config.loop_cfg.as_mut().unwrap().num_passes = k;
        let expected_k = standard_exact_nll(&m, &tokens, &mask);
        assert_eq!(
            wsp_lora_nlls[k - 1].to_bits(),
            expected_k.to_bits(),
            "WSP + LoRA mismatch at depth k={k}"
        );
    }
    m.inkling2.as_mut().unwrap().config.loop_cfg.as_mut().unwrap().num_passes = orig_passes;

    // 3. Dropout forced off even when caller holds active training dropout, AND outer dropout restored!
    let ad_ref = m.adapter.as_ref().unwrap();
    let drop_hidden_direct = ad_ref
        .with_active_dropout(7, 0, || m.hidden_states(&tokens))
        .unwrap();
    assert_ne!(
        bits(&drop_hidden_direct.to_vec().unwrap()),
        h_before,
        "non-vacuity: active dropout=0.5 must perturb hidden_states"
    );
    let (nlls_during_dropout, drop_hidden_after) = ad_ref
        .with_active_dropout(7, 0, || {
            let nlls = inkling2_loop_depth_nlls(&m, &tokens, &mask)?;
            let h_still_drop = m.hidden_states(&tokens)?;
            Ok((nlls, h_still_drop))
        })
        .unwrap();
    for k in 0..orig_passes {
        assert_eq!(
            nlls_during_dropout[k].to_bits(),
            wsp_lora_nlls[k].to_bits(),
            "depth_probe leaked active dropout at depth k={}",
            k + 1
        );
    }
    assert_eq!(
        bits(&drop_hidden_after.to_vec().unwrap()),
        bits(&drop_hidden_direct.to_vec().unwrap()),
        "depth_probe failed to restore outer ACTIVE_DROPOUT after returning"
    );

    // 4. Thread-local `ActiveAdapter` (`override_adapter`) overlay respected identically at 0 ULP.
    let scaled_ad = Arc::new(LoraAdapter::scaled_sum(&[(m.adapter.as_ref().unwrap(), 2.5)]).unwrap());
    let (ov_nlls, ov_std) = {
        let _ov_guard = override_adapter(Some(Arc::clone(&scaled_ad)));
        let nlls = inkling2_loop_depth_nlls(&m, &tokens, &mask).unwrap();
        let std_k = standard_exact_nll(&m, &tokens, &mask);
        (nlls, std_k)
    };
    assert_ne!(
        ov_nlls[2].to_bits(),
        wsp_lora_nlls[2].to_bits(),
        "ActiveAdapter override had no effect"
    );
    assert_eq!(
        ov_nlls[2].to_bits(),
        ov_std.to_bits(),
        "WSP + ActiveAdapter override k=K != standard_exact_nll"
    );
}

#[test]
fn depth_probe_refusals_fail_closed() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "depth-probe-refusals");
    let loop_path = tmp.join("loop.gguf");
    let noloop_path = tmp.join("noloop.gguf");
    write_synth_inkling_gguf(&loop_path, &SynthInklingOpts { quant_q8: false, ..Default::default() });
    write_synth_inkling_gguf(
        &noloop_path,
        &SynthInklingOpts { arch: "inkling2", quant_q8: false, ..Default::default() },
    );

    let m_loop = Gguf::open(&loop_path, Device::Cpu).unwrap().load_model().unwrap();
    let m_noloop = Gguf::open(&noloop_path, Device::Cpu).unwrap().load_model().unwrap();
    let non_ink_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/kimi_linear_tiny/model.gguf");
    let m_other = Gguf::open(&non_ink_path, Device::Cpu).unwrap().load_model().unwrap();

    // Non-Inkling2 and non-looped Inkling2 refuse with Error::Unsupported.
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_other, &[1, 2, 3], &[true, true]),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_noloop, &[1, 2, 3], &[true, true]),
        Err(Error::Unsupported(_))
    ));

    // T < 2 refuses with Error::InvalidArgument.
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[], &[]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[1], &[]),
        Err(Error::InvalidArgument(_))
    ));

    // Mask length != T - 1 refuses with Error::InvalidArgument.
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[1, 2, 3], &[true]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[1, 2, 3], &[true, true, true]),
        Err(Error::InvalidArgument(_))
    ));

    // All-false mask refuses with Error::InvalidArgument.
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[1, 2, 3], &[false, false]),
        Err(Error::InvalidArgument(_))
    ));

    // Padded / OOB token ids (>= vocab_size_unpadded = 50) refuse with Error::InvalidArgument.
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[50, 2, 3], &[true, true]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        inkling2_loop_depth_nlls(&m_loop, &[1, 2, 60], &[true, true]),
        Err(Error::InvalidArgument(_))
    ));

    // Active gradient tracing refuses with Error::Unsupported (eval-only).
    let dummy = Array::from_slice(&[1.0f32], &[1], Device::Cpu).unwrap();
    let grad_res = rustymetal::grad::value_and_grad(
        |_| {
            inkling2_loop_depth_nlls(&m_loop, &[1, 2, 3], &[true, true])?;
            Array::scalar(0.0, Device::Cpu)
        },
        &[dummy],
    );
    assert!(matches!(grad_res, Err(Error::Unsupported(_))));
}
