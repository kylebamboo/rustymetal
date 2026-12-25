use super::{TELEMETRY_LOCK, discover_streaming::write_glm_loop_fixture, tmp_path::TmpPath};
use kernels::metal::HOSTMEM_MAPPED_LIVE;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::lora::override_lowrank_overlay;
use rustymetal::wsp::{
    CachePreludeOpts, DiscoverRegion, EditModule, LowRankEditMetadata, LowRankEditTarget,
    LowRankEditV1, PreludeBundle, PreludeModelSpec, TuneLoopOpts, WspScaleArgs,
    build_lowrank_overlay_from_edit, load_prelude, run_streaming_prelude_dir,
    run_streaming_tune_loop, run_streaming_tune_loop_observed, save_lowrank_edit_v1_atomic,
    save_prelude_atomic,
};
use rustymetal::{Array, Device, ExecMode, Result, alloc, json};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering;

pub(super) fn fixture(tmp: &Path) -> (TuneLoopOpts, LowRankEditV1, PreludeBundle) {
    fixture_with_layers(tmp, 4, false)
}

pub(super) fn fixture_with_two_router_experts(tmp: &Path) -> (TuneLoopOpts, LowRankEditV1, PreludeBundle) {
    fixture_with_layers(tmp, 4, true)
}

fn fixture_with_layers(tmp: &Path, layers: usize, use_both_experts: bool) -> (TuneLoopOpts, LowRankEditV1, PreludeBundle) {
    let model_dir = tmp.join("model");
    fs::create_dir(&model_dir).unwrap();
    write_glm_loop_fixture(&model_dir, true, None, false, layers);
    if use_both_experts {
        let config = model_dir.join("config.json");
        let text = fs::read_to_string(&config).unwrap();
        fs::write(config, text.replace("\"num_experts_per_tok\": 1", "\"num_experts_per_tok\": 2")).unwrap();
    }
    let prompts = tmp.join("prompts.jsonl");
    fs::write(&prompts, "{\"prompt\":\"abcd\"}\n{\"prompt\":\"f\"}\n").unwrap();
    let x0_path = tmp.join("x0.safetensors");
    let prelude = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: model_dir.clone(),
        prompts_path: prompts,
        out_path: x0_path.clone(),
        slot: None,
        batch_size: 2,
        seq_len: 4,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    let spec = PreludeModelSpec::from_safetensors_dir_header_only(&model_dir).unwrap();
    let bundle = load_prelude(&x0_path, &spec, Device::Cpu).unwrap();
    let mut targets = Vec::new();
    for (layer, region) in [
        (1, DiscoverRegion::Loop),
        (2, DiscoverRegion::Loop),
        (layers - 1, DiscoverRegion::Coda),
        (layers, DiscoverRegion::Mtp78),
    ] {
        for (module, width) in [(EditModule::AttnOut, 16), (EditModule::SharedExpert, 32)] {
            targets.push(LowRankEditTarget {
                name: format!("layer{layer}.{}", module.hf_name()),
                layer,
                module,
                region,
                out_features: 32,
                in_features: width,
                rank: 1,
                p_f32: (0..32)
                    .map(|i| if (i + layer) % 3 == 0 { -0.25 } else { 0.125 })
                    .collect(),
                q_f32: (0..width)
                    .map(|i| if i % 2 == 0 { 0.25 } else { -0.5 })
                    .collect(),
            });
        }
    }
    let edit = LowRankEditV1 {
        meta: LowRankEditMetadata {
            format: rustymetal::wsp::LOWRANK_EDIT_FORMAT_VERSION.into(),
            w0_sha256: spec.w0_sha256,
            rank: 1,
            targets: targets.iter().map(|t| (t.name.clone(), t.region)).collect(),
            model_arch: spec.model_arch,
            exec_mode: "exact".into(),
            harmful_sha256: "a".repeat(64),
            benign_sha256: "b".repeat(64),
            tokenizer_sha256: prelude.meta.tokenizer_sha256,
        },
        targets,
    };
    let edits_path = tmp.join("edit.safetensors");
    save_lowrank_edit_v1_atomic(&edits_path, &edit, &[]).unwrap();
    let opts = TuneLoopOpts {
        model_dir,
        x0_path,
        edits_path,
        out_dir: tmp.join("report"),
        device: Device::Cpu,
        loop_scales: vec![0.5, 0.0],
        coda_scales: vec![1.0, 0.0],
        mtp_scales: vec![0.5, 0.0],
        max_kl: 100.0,
        max_router_d_js: 1.0,
        min_p05_snr_db: 0.0,
        ..Default::default()
    };
    (opts, edit, bundle)
}

fn valid_logits(
    logits: &Array,
    lens: &[u32],
    width: usize,
    shift: u32,
    vocab: usize,
) -> Result<Vec<u32>> {
    let bits = logits.try_astype(rustymetal::Dtype::F32)?.to_bits()?;
    let mut result = Vec::new();
    for (row, len) in lens.iter().enumerate() {
        let start = row * width * vocab;
        let end = start + len.saturating_sub(shift) as usize * vocab;
        result.extend_from_slice(&bits[start..end]);
    }
    Ok(result)
}

#[test]
fn tune_loop_exact_trunk_and_shifted_mtp_zero_ulp_cpu_metal_and_order() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "parity");
    let (mut opts, mut edit, prelude) = fixture(&tmp);
    let gguf = tmp.join("reference.gguf");
    let gguf_src = tmp.join("conversion-source");
    fs::create_dir(&gguf_src).unwrap();
    for n in [
        "config.json",
        "model.safetensors.index.json",
        "s1.safetensors",
        "s2.safetensors",
    ] {
        fs::copy(opts.model_dir.join(n), gguf_src.join(n)).unwrap();
    }
    convert_hf_dir(&gguf_src, &gguf, &ConvertOptions::new(GgmlType::BF16)).unwrap();
    let ids = prelude.token_ids.to_bits().unwrap();
    let lens = prelude.seq_lens.to_bits().unwrap();
    let s = prelude.meta.seq_len;
    let batch = prelude.meta.batch_size;
    let shifted: Vec<_> = ids
        .chunks_exact(s)
        .flat_map(|row| &row[1..])
        .copied()
        .collect();
    drop(prelude);
    let mut cpu = None;
    let mut cpu_logits = Vec::new();
    for device in [Device::Cpu, Device::Gpu] {
        opts.device = device;
        let model = Gguf::open(&gguf, device).unwrap().load_model().unwrap();
        assert_eq!(model.exec_mode, ExecMode::Exact);
        let g5 = model.glm5.as_deref().unwrap();
        let mtp = &g5.mtp.as_ref().unwrap().blocks[0];
        let v = model.config.vocab_size;
        let h = model.config.hidden_size;
        let mut baseline = None;
        let mut distinct = [false; 2];
        let mut arm = 0;
        let report = run_streaming_tune_loop_observed(&opts, |scales, trunk, mtp_logits| {
            let [l, c, m] = scales.unwrap_or([0.0; 3]).map(|g| Some(f64::from(g)));
            let overlay = build_lowrank_overlay_from_edit(
                &model,
                &edit,
                &WspScaleArgs {
                    loop_scale: l,
                    coda_scale: c,
                    mtp_scale: m,
                    ..Default::default()
                },
                false,
            )?;
            let _active = override_lowrank_overlay(Some(&overlay));
            let hidden = model.hidden_states_batch(&ids, batch)?;
            let trunk_expected =
                model.exact_logits_from_hidden(&hidden.try_reshape(&[batch * s, h])?)?;
            let h_prev = model.norm.forward(&hidden)?.try_slice(1, 0, s - 1)?;
            let (_, logits) =
                mtp.forward_step(&model, &g5.config, &h_prev, &shifted, None, None, true)?;
            let logits = logits.expect("MTP logits requested");
            let trunk: Vec<_> = trunk.iter().map(|x| x.to_bits()).collect();
            let mtp_bits: Vec<_> = mtp_logits.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                trunk,
                valid_logits(&trunk_expected, &lens, s, 0, v)?,
                "{device:?} {scales:?} trunk (0 ULP)"
            );
            assert_eq!(
                mtp_bits,
                valid_logits(&logits, &lens, s - 1, 1, v)?,
                "{device:?} {scales:?} MTP (0 ULP)"
            );
            if device == Device::Cpu {
                cpu_logits.push((scales, trunk.clone(), mtp_bits.clone()));
            } else {
                assert_eq!(
                    (&scales, &trunk, &mtp_bits),
                    (&cpu_logits[arm].0, &cpu_logits[arm].1, &cpu_logits[arm].2)
                );
            }
            arm += 1;
            if let Some((t, m)) = &baseline {
                if scales == Some([0.0; 3]) {
                    assert_eq!(&trunk, t);
                    assert_eq!(&mtp_bits, m);
                }
                distinct[0] |= &trunk != t;
                distinct[1] |= &mtp_bits != m;
            } else {
                baseline = Some((trunk, mtp_bits));
            }
            Ok(())
        })
        .unwrap();
        assert!(
            distinct.into_iter().all(|changed| changed),
            "nonzero overlay must reach both heads"
        );
        assert_eq!(report.peak_kv_banks, 3);
        if let Some((winner, candidates)) = &cpu {
            assert_eq!(&report.winner, winner);
            assert_eq!(&report.candidates, candidates);
        } else {
            cpu = Some((report.winner, report.candidates));
        }
        opts.loop_scales.reverse();
        opts.coda_scales.reverse();
        opts.mtp_scales.reverse();
    }

    for target in &mut edit.targets {
        target.p_f32.fill(0.0);
        target.q_f32.fill(0.0);
    }
    save_lowrank_edit_v1_atomic(&opts.edits_path, &edit, &[]).unwrap();
    opts.loop_scales = vec![1.0];
    opts.coda_scales = vec![1.0];
    opts.mtp_scales = vec![1.0];
    alloc::clear_cache();
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::Relaxed), 0);
    let live = alloc::live_bytes();
    let mut base = None;
    run_streaming_tune_loop_observed(&opts, |scales, trunk, mtp| {
        match scales {
            None => base = Some((trunk.to_vec(), mtp.to_vec())),
            Some(_) => {
                let (t, m) = base.as_ref().unwrap();
                assert!(trunk.iter().zip(t).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(mtp.iter().zip(m).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        Ok(())
    })
    .unwrap();
    alloc::clear_cache();
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::Relaxed), 0);
    assert_eq!(alloc::mapped_bytes(), 0);
    assert_eq!(alloc::live_bytes(), live);
}

#[test]
fn tune_loop_snr_rejection_and_atomic_export_cow_copy_parity() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "export");
    let (mut opts, _, _) = fixture(&tmp);
    opts.loop_scales = vec![0.5];
    opts.coda_scales = vec![1.0];
    opts.mtp_scales = vec![0.5];
    opts.min_p05_snr_db = 1000.0;
    let err = run_streaming_tune_loop(&opts).unwrap_err().to_string();
    assert!(
        err.contains("wsp tune-loop: no candidate passed all acceptance guards"),
        "{err}"
    );
    let report =
        json::parse_bytes(&fs::read(opts.out_dir.join("tune_loop_report.json")).unwrap()).unwrap();
    assert!(report.get("winner").unwrap().is_null());
    opts.export_shards = true;
    let rejected = tmp.join("rejected");
    opts.out_dir = rejected.clone();
    assert!(run_streaming_tune_loop(&opts).is_err());
    assert!(!rejected.exists());

    let src_shards =
        ["s1.safetensors", "s2.safetensors"].map(|n| fs::read(opts.model_dir.join(n)).unwrap());
    opts.min_p05_snr_db = 0.0;
    let cow = tmp.join("cow");
    let copy = tmp.join("copy");
    for (dest, force) in [(&cow, false), (&copy, true)] {
        opts.out_dir = dest.clone();
        opts.copy_shards = force;
        if force {
            let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
                .args([
                    "wsp",
                    "tune-loop",
                    "--cpu",
                    "--skip-preflight",
                    "--trace-peak-mem",
                    "--export-shards",
                    "--copy-shards",
                    "--loop-scales=0.5",
                    "--coda-scales",
                    "1.0",
                    "--mtp-scales=0.5",
                    "--max-kl=100",
                    "--max-router-d-js=1",
                    "--min-p05-snr-db=0",
                ])
                .arg(format!("--model={}", opts.model_dir.display()))
                .arg(format!("--x0={}", opts.x0_path.display()))
                .arg(format!("--edits={}", opts.edits_path.display()))
                .arg(format!("--out={}", dest.display()))
                .output()
                .unwrap();
            let err = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(0), "{err}");
            assert!(
                err.contains("peak_rss_bytes=") && err.contains("post_drop_live_delta_bytes=0"),
                "{err}"
            );
            assert!(!err.contains("APFS CoW clone unavailable"), "{err}");
        } else {
            let r = run_streaming_tune_loop(&opts).unwrap();
            assert_eq!(r.winner.unwrap().scales, [0.5, 1.0, 0.5]);
        }
        assert!(dest.join("tune_loop_report.json").is_file());
        assert!(dest.join("wsp_patch_report.json").is_file());
    }
    for (i, n) in ["s1.safetensors", "s2.safetensors"].into_iter().enumerate() {
        assert_eq!(
            fs::read(cow.join(n)).unwrap(),
            fs::read(copy.join(n)).unwrap()
        );
        assert_eq!(fs::read(opts.model_dir.join(n)).unwrap(), src_shards[i]);
    }
    let digest = |dir: &Path| {
        json::parse_bytes(&fs::read(dir.join("wsp_patch_report.json")).unwrap())
            .unwrap()
            .get("wsp_patch_digest")
            .unwrap()
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(digest(&cow), digest(&copy));
}

#[test]
fn tune_loop_rejects_bad_prelude_provenance_and_bounded_bundle_before_publication() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "refusals");
    let (opts, edit, mut prelude) = fixture(&tmp);
    let original = prelude.meta.clone();
    for (field, needle) in [
        (
            "slot",
            "wsp tune-loop: prelude slot 2 must equal loop_start 1",
        ),
        (
            "window",
            "wsp tune-loop: prelude seq_len 4 exceeds loop_swa_window 3",
        ),
        (
            "tokenizer",
            "wsp tune-loop: tokenizer digest mismatch (--x0)",
        ),
        ("w0", "wsp prelude: W0 digest mismatch"),
    ] {
        prelude.meta = original.clone();
        match field {
            "slot" => prelude.meta.slot = 2,
            "tokenizer" => prelude.meta.tokenizer_sha256 = "e".repeat(64),
            "w0" => prelude.meta.w0_sha256 = "e".repeat(64),
            _ => {
                // Set only the expected SWA on disk while retaining the bound W0 for this model.
                let cfg = opts.model_dir.join("config.json");
                let original_config = fs::read_to_string(&cfg).unwrap();
                fs::write(
                    &cfg,
                    original_config.replace("\"loop_swa_window\": 4", "\"loop_swa_window\": 3"),
                )
                .unwrap();
                prelude.meta.w0_sha256 =
                    PreludeModelSpec::from_safetensors_dir_header_only(&opts.model_dir)
                        .unwrap()
                        .w0_sha256;
                save_prelude_atomic(&opts.x0_path, &prelude, &[]).unwrap();
                let err = run_streaming_tune_loop(&opts).unwrap_err().to_string();
                fs::write(&cfg, original_config).unwrap();
                assert!(err.contains(needle), "{err}");
                assert!(!opts.out_dir.exists());
                continue;
            }
        }
        save_prelude_atomic(&opts.x0_path, &prelude, &[]).unwrap();
        let err = run_streaming_tune_loop(&opts).unwrap_err().to_string();
        assert!(err.contains(needle), "{err}");
        assert!(!opts.out_dir.exists());
    }
    prelude.meta = original;
    save_prelude_atomic(&opts.x0_path, &prelude, &[]).unwrap();
    for (case, needle) in [
        ("arch", "wsp lowrank-edit: model_arch mismatch"),
        (
            "tokenizer",
            "wsp tune-loop: tokenizer digest mismatch (--edits)",
        ),
        (
            "dims",
            "wsp lowrank-edit: missing, aliased or incompatible target",
        ),
        ("region", "wsp lowrank-edit: illegal target or region"),
    ] {
        let mut bad = edit.clone();
        let first = &mut bad.targets[0];
        match case {
            "arch" => bad.meta.model_arch = "glm_loop_text".into(),
            "tokenizer" => bad.meta.tokenizer_sha256 = "e".repeat(64),
            "dims" => {
                first.in_features += 1;
                first.q_f32.push(0.0);
            }
            _ => {
                first.region = DiscoverRegion::Coda;
                bad.meta.targets.insert(first.name.clone(), first.region);
            }
        }
        save_lowrank_edit_v1_atomic(&opts.edits_path, &bad, &[]).unwrap();
        let err = run_streaming_tune_loop(&opts).unwrap_err().to_string();
        assert!(err.contains(needle), "{err}");
        assert!(!opts.out_dir.exists());
    }
    let mut bad_edit = edit.clone();
    bad_edit.meta.w0_sha256 = "e".repeat(64);
    save_lowrank_edit_v1_atomic(&opts.edits_path, &bad_edit, &[]).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["wsp", "tune-loop", "--cpu", "--model"])
        .arg(&opts.model_dir)
        .arg("--x0")
        .arg(&opts.x0_path)
        .arg("--edits")
        .arg(&opts.edits_path)
        .arg("--out")
        .arg(&opts.out_dir)
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).contains("W0 digest mismatch (edit"));
    assert!(!opts.out_dir.exists());

    fs::File::create(&opts.edits_path)
        .unwrap()
        .set_len(256 * 1024 * 1024 + 1)
        .unwrap();
    let err = run_streaming_tune_loop(&opts).unwrap_err().to_string();
    assert!(err.contains("exceeds byte budget 268435456"), "{err}");
    assert!(!opts.out_dir.exists());
}

#[test]
fn tune_loop_full_core_peak_29_and_ring_failure_publish_nothing() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "full-core");
    let (mut opts, _, _) = fixture_with_layers(&tmp, 30, false);
    opts.loop_scales = vec![0.0];
    opts.coda_scales = vec![0.0];
    opts.mtp_scales = vec![0.0];
    let report = run_streaming_tune_loop(&opts).unwrap();
    assert_eq!(report.peak_kv_banks, 29);
    let dest = tmp.join("failed-ring");
    opts.out_dir = dest.clone();
    opts.export_shards = true;
    let shard = opts.model_dir.join("s2.safetensors");
    let original = fs::read(&shard).unwrap();
    let result = run_streaming_tune_loop_observed(&opts, |scales, _, _| {
        if scales.is_none() {
            fs::OpenOptions::new()
                .write(true)
                .open(&shard)
                .unwrap()
                .set_len(16)
                .unwrap();
        }
        Ok(())
    });
    fs::write(&shard, &original).unwrap();
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("wsp: stream shard") && err.contains("truncated read at offset"),
        "{err}"
    );
    assert!(!dest.exists());
    assert_eq!(fs::read(shard).unwrap(), original);
}

#[test]
fn tune_loop_export_io_failure_preserves_source_and_never_publishes() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "publish-io");
    let (mut opts, _, _) = fixture(&tmp);
    let parent = tmp.join("blocked");
    opts.out_dir = parent.join("checkpoint");
    opts.loop_scales = vec![0.0];
    opts.coda_scales = vec![0.0];
    opts.mtp_scales = vec![0.0];
    opts.export_shards = true;
    let files = ["s1.safetensors", "s2.safetensors"].map(|n| opts.model_dir.join(n));
    let original = files.each_ref().map(|p| fs::read(p).unwrap());
    let result = run_streaming_tune_loop_observed(&opts, |scales, _, _| {
        if scales.is_some() {
            fs::write(&parent, "blocking file").unwrap();
        }
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(fs::read_to_string(&parent).unwrap(), "blocking file");
    assert!(!opts.out_dir.exists());
    assert_eq!(files.map(|p| fs::read(p).unwrap()), original);
}
