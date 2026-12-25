//! Boundary checks for low-rank bundle loading, overlay lifetimes, and atomic edits.

use super::serve_lowrank_edit_glm5::{build_synth_glm_loop_with_mtp, build_test_edit, run_trunk_and_mtp};
use super::{TELEMETRY_LOCK, f32_bytes, tmp_path::TmpPath, write_synthetic_dense_dir};
use rustymetal::lora::{Module, MtpModule, clear_adapter_override, override_lowrank_overlay};
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::{SafeTensors, encode_raw_safetensors};
use rustymetal::wsp::atomic_io::{read_bounded_utf8, write_atomic_file};
use rustymetal::wsp::{
    DiscoverRegion, EditBundle, EditBundleEntry, EditModule, EditRegionScale, ExportDtype,
    ExportEditsOpts, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditV1, MAX_LOW_RANK, PatchEditBundleOpts,
    WSP_LOWRANK_NON_GLM5_ERR, WeightEditSession, WspScaleArgs, build_lowrank_overlay_from_edit,
    detach_mapped_float_wsp_targets, export_edits_to_adapter, format_lowrank_cache_tag,
    load_lowrank_edit_overlay, load_lowrank_edit_v1, parse_edit_bundle_safetensors,
    save_edit_bundle_safetensors, save_edit_bundle_safetensors_with_dtype, save_lowrank_edit_v1_atomic,
    stream_file_sha256_bytes,
};
use rustymetal::{Device, Error, Result};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

const TARGET: &str = "layer0.self_attn.o_proj";
const W0: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const MAX_BF16: f32 = f32::from_bits(0x7f7f_0000);

fn assert_format<T>(result: Result<T>, needle: &str) {
    match result {
        Err(Error::Format(msg)) => assert!(msg.contains(needle), "expected {needle:?}, got {msg}"),
        Err(error) => panic!("expected format error containing {needle:?}, got {error}"),
        Ok(_) => panic!("expected format error containing {needle:?}"),
    }
}

fn assert_invalid<T>(result: Result<T>, needle: &str) {
    match result {
        Err(Error::InvalidArgument(msg)) => assert!(msg.contains(needle), "expected {needle:?}, got {msg}"),
        Err(error) => panic!("expected invalid argument containing {needle:?}, got {error}"),
        Ok(_) => panic!("expected invalid argument containing {needle:?}"),
    }
}

type RawTensor<'a> = (&'a str, &'a str, &'a [usize], &'a [u8]);

fn write_raw(path: &Path, tensors: &[RawTensor<'_>], metadata: &[(&str, &str)]) {
    fs::write(path, encode_raw_safetensors(tensors, metadata).unwrap()).unwrap();
}

#[test]
fn lowrank_loader_rejects_truncated_header_payload_and_corrupt_metadata() -> Result<()> {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-mount-boundary", "truncated");
    let good_path = dir.join("original.safetensors");
    let edit = build_test_edit(W0)?;
    save_lowrank_edit_v1_atomic(&good_path, &edit, &[])?;
    let original = fs::read(&good_path).unwrap();
    let data_start = 8 + u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
    let path = dir.join("damaged.safetensors");
    for (cut, diagnostic) in [
        (0, "8-byte header length"),
        (7, "8-byte header length"),
        (data_start - 1, "header extends past the end"),
        (data_start, "outside the data section"),
        (original.len() - 1, "outside the data section"),
    ] {
        fs::write(&path, &original[..cut]).unwrap();
        assert_format(load_lowrank_edit_v1(&path, Some(W0)), diagnostic);
    }
    let mut damaged = original.clone();
    damaged[8] = b'[';
    fs::write(&path, damaged).unwrap();
    assert_format(load_lowrank_edit_v1(&path, Some(W0)), "header does not start");
    assert_invalid(
        load_lowrank_edit_v1(&good_path, Some(&"e".repeat(64))),
        "W0 digest mismatch",
    );
    assert_eq!(load_lowrank_edit_v1(&good_path, Some(W0))?, edit);
    Ok(())
}

#[test]
fn lowrank_parser_checks_factor_pairs_dtype_rank_and_provenance_fields() -> Result<()> {
    let path = TmpPath::new("wsp-mount-boundary", "raw.safetensors");
    let p = f32_bytes(&[1.0, -0.0]);
    let q = f32_bytes(&[0.5, 0.25, -0.5]);
    let fields = [
        ("rustymetal.format", LOWRANK_EDIT_FORMAT_VERSION),
        ("factor_layout", "dim_by_r"),
        ("w0_sha256", W0),
        ("rank", "1"),
        ("exec_mode", "exact"),
        ("targets", r#"{"layer0.self_attn.o_proj":"loop"}"#),
    ];
    let pair = [
        ("layer0.self_attn.o_proj.P", "F32", &[2, 1][..], p.as_slice()),
        ("layer0.self_attn.o_proj.Q", "F32", &[3, 1][..], q.as_slice()),
    ];
    write_raw(&path, &pair, &fields);
    let edit = load_lowrank_edit_v1(&path, Some(W0))?;
    let [target] = edit.targets.as_slice() else {
        panic!("expected one target")
    };
    assert_eq!(
        (
            target.name.as_str(),
            target.out_features,
            target.in_features,
            target.rank
        ),
        (TARGET, 2, 3, 1)
    );
    assert_eq!(
        target.p_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [1.0_f32.to_bits(), (-0.0_f32).to_bits()]
    );
    assert_eq!(target.q_f32, [0.5, 0.25, -0.5]);
    assert_eq!(target.region, DiscoverRegion::Loop);
    for (index, bad) in [
        (0, "wsp-lowrank-edit-v0"),
        (1, "r_by_dim"),
        (
            2,
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ),
        (3, "0"),
        (3, "18446744073709551616"),
        (4, "fast"),
        (5, r#"{"layer0.self_attn.o_proj":"unknown"}"#),
        (
            5,
            r#"{"layer0.self_attn.o_proj":"loop","layer0.self_attn.o_proj":"coda"}"#,
        ),
    ] {
        let mut invalid = fields;
        invalid[index].1 = bad;
        write_raw(&path, &pair, &invalid);
        assert_format(load_lowrank_edit_v1(&path, None), invalid[index].0);
    }
    write_raw(&path, &pair[..1], &fields);
    assert_format(load_lowrank_edit_v1(&path, None), "tensor count 1");
    let mut bad_pair = pair;
    bad_pair[1].0 = "layer1.self_attn.o_proj.Q";
    write_raw(&path, &bad_pair, &fields);
    assert_format(load_lowrank_edit_v1(&path, None), "missing tensor");

    for (dtype, dims, bytes, diagnostic) in [
        ("F32", &[1, 2][..], p.as_slice(), "mismatch rank 1"),
        ("F32", &[2][..], p.as_slice(), "factors must be 2-D"),
        ("BF16", &[2, 1][..], &p[..4], "factors must be F32"),
        ("F32", &[0, 1][..], &[][..], "mismatch rank 1"),
    ] {
        write_raw(&path, &[(pair[0].0, dtype, dims, bytes), pair[1]], &fields);
        assert_format(load_lowrank_edit_v1(&path, None), diagnostic);
    }
    for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let data = f32_bytes(&[non_finite, 1.0]);
        write_raw(&path, &[(pair[0].0, "F32", &[2, 1], &data), pair[1]], &fields);
        assert_format(load_lowrank_edit_v1(&path, None), "non-finite F32 value");
    }
    Ok(())
}

#[test]
fn lowrank_writer_refuses_invalid_edits_without_replacing_the_last_valid_file() -> Result<()> {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-mount-boundary", "writer");
    let path = dir.join("edit.safetensors");
    let edit = build_test_edit(W0)?;
    save_lowrank_edit_v1_atomic(&path, &edit, &[])?;
    let original = fs::read(&path).unwrap();
    let mut bad = edit.clone();
    bad.meta.rank = 0;
    assert_invalid(save_lowrank_edit_v1_atomic(&path, &bad, &[]), "rank must be >= 1");
    bad.meta.rank = usize::MAX;
    for target in &mut bad.targets {
        target.rank = usize::MAX;
    }
    assert_invalid(
        save_lowrank_edit_v1_atomic(&path, &bad, &[]),
        "P element count overflow",
    );
    let mut bad = edit.clone();
    bad.targets[0].p_f32[0] = f32::NEG_INFINITY;
    assert_format(
        save_lowrank_edit_v1_atomic(&path, &bad, &[]),
        "non-finite F32 factor",
    );
    let mut bad = edit.clone();
    bad.targets.push(edit.targets[0].clone());
    assert_invalid(save_lowrank_edit_v1_atomic(&path, &bad, &[]), "duplicate key");

    let alias = dir.join("hard-link.safetensors");
    fs::hard_link(&path, &alias).unwrap();
    assert_invalid(
        save_lowrank_edit_v1_atomic(&alias, &edit, &[&path]),
        "overwrite active input",
    );
    assert_eq!(fs::read(&alias).unwrap(), original);
    let symlink_path = dir.join("link.safetensors");
    symlink(&path, &symlink_path).unwrap();
    assert_invalid(
        save_lowrank_edit_v1_atomic(&symlink_path, &edit, &[]),
        "symlink or non-regular",
    );
    assert_eq!(fs::read_link(&symlink_path).unwrap(), path);
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(
        fs::read_dir(&*dir).unwrap().count(),
        3,
        "unexpected temporary file"
    );
    Ok(())
}

#[test]
fn mount_rejects_wrong_model_and_invalid_targets_even_with_zero_gain() -> Result<()> {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-mount-boundary", "wrong-arch");
    write_synthetic_dense_dir(&dir);
    let llama = LlamaModel::load(&dir, Device::Cpu)?;
    let mut model = build_synth_glm_loop_with_mtp(Device::Cpu)?;
    let edit = build_test_edit(W0)?;
    let zero = WspScaleArgs {
        scale: Some(0.0),
        ..Default::default()
    };
    assert!(matches!(
        build_lowrank_overlay_from_edit(&llama, &edit, &zero, false),
        Err(Error::Unsupported(msg)) if msg == WSP_LOWRANK_NON_GLM5_ERR
    ));
    let valid = build_lowrank_overlay_from_edit(&model, &edit, &zero, false)?;
    assert!(valid.adapter.get(1, Module::O).is_none());
    assert!(valid.mtp.is_none());

    type Change = fn(&mut LowRankEditV1);
    for (change, diagnostic) in [
        ((|e| e.targets[0].rank = 0) as Change, "zero rank or dimension"),
        (|e| e.targets[0].rank = usize::MAX, "P shape overflow"),
        (
            |e| {
                e.targets[0].q_f32.pop();
            },
            "factor length mismatch",
        ),
        (|e| e.targets[0].q_f32[0] = f32::NAN, "non-finite F32 value"),
        (
            |e| e.targets.insert(1, e.targets[0].clone()),
            "duplicate or aliased target",
        ),
        (
            |e| e.targets.push(e.targets[2].clone()),
            "duplicate or aliased target",
        ),
    ] {
        let mut bad = edit.clone();
        change(&mut bad);
        assert_format(
            build_lowrank_overlay_from_edit(&model, &bad, &zero, false),
            diagnostic,
        );
    }
    let mut bad = edit.clone();
    bad.targets[0].in_features -= 1;
    bad.targets[0]
        .q_f32
        .truncate((edit.targets[0].in_features - 1) * edit.targets[0].rank);
    assert_invalid(
        build_lowrank_overlay_from_edit(&model, &bad, &zero, false),
        "do not fit model",
    );
    bad.targets[0] = edit.targets[0].clone();
    bad.targets[2].layer = usize::MAX;
    assert_invalid(
        build_lowrank_overlay_from_edit(&model, &bad, &zero, false),
        "out of range",
    );
    bad.targets[2] = edit.targets[2].clone();
    bad.targets[2].module = EditModule::DenseMlp;
    assert_invalid(
        build_lowrank_overlay_from_edit(&model, &bad, &zero, false),
        "not supported on GLM-5 MTP block",
    );

    for scale in [f64::NAN, f64::INFINITY, f64::MAX] {
        let bad = WspScaleArgs {
            coda_scale: Some(scale),
            ..zero
        };
        assert_invalid(
            build_lowrank_overlay_from_edit(&model, &edit, &bad, false),
            "must be finite",
        );
    }
    model.glm5.as_mut().unwrap().mtp = None;
    assert_invalid(
        build_lowrank_overlay_from_edit(&model, &edit, &zero, false),
        "requires loaded GLM-5 MTP block",
    );
    let trunk = build_lowrank_overlay_from_edit(&model, &edit, &WspScaleArgs::default(), true)?;
    assert!(trunk.adapter.get(1, Module::O).is_some());
    assert!(trunk.mtp.is_none());
    Ok(())
}

fn evaluated_bits(model: &LlamaModel) -> Result<(Vec<u32>, Vec<u32>)> {
    let (logits, mtp_kv) = run_trunk_and_mtp(model, &[1, 3, 5, 2])?;
    Ok((
        logits.into_iter().map(f32::to_bits).collect(),
        mtp_kv.into_iter().map(f32::to_bits).collect(),
    ))
}

#[test]
fn mtp_only_overlay_leaves_backbone_exact_and_nested_scopes_restore_on_exit() -> Result<()> {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("wsp-mount-boundary", "edit.safetensors");
    let model = build_synth_glm_loop_with_mtp(Device::Cpu)?;
    let edit = build_test_edit(W0)?;
    save_lowrank_edit_v1_atomic(&path, &edit, &[])?;
    let base = evaluated_bits(&model)?;
    let old_epoch = model.wsp_edit_epoch();
    let mtp_only = WspScaleArgs {
        scale: Some(-0.0),
        mtp_scale: Some(0.5),
        ..Default::default()
    };
    let (outer, sha, bits) = load_lowrank_edit_overlay(&model, None, &path, &mtp_only, false)?;
    assert_eq!(sha, stream_file_sha256_bytes(&path)?);
    assert_eq!(bits, [0, 0, 0.5_f32.to_bits()]);
    assert!(outer.adapter.get(1, Module::O).is_none());
    let layer = outer.mtp.as_ref().unwrap().get(0, MtpModule::O).unwrap();
    let t = &edit.targets[2];
    let expected_a: Vec<_> = (0..t.rank)
        .flat_map(|k| (0..t.in_features).map(move |j| t.q_f32[j * t.rank + k].to_bits()))
        .collect();
    assert_eq!(layer.a.to_bits()?, expected_a);
    assert_eq!(
        layer.b.to_bits()?,
        t.p_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(layer.scale.to_bits(), 0.5_f32.to_bits());

    let trunk_only = WspScaleArgs {
        scale: Some(0.5),
        mtp_scale: Some(0.0),
        ..Default::default()
    };
    let (inner, _, _) = load_lowrank_edit_overlay(&model, None, &path, &trunk_only, false)?;
    let mounted = {
        let _outer = override_lowrank_overlay(Some(&outer));
        let mounted = evaluated_bits(&model)?;
        assert_eq!(mounted.0, base.0);
        assert_ne!(
            mounted.1, base.1,
            "MTP-only overlay must change the MTP cache rows"
        );
        {
            let _inner = override_lowrank_overlay(Some(&inner));
            let active = model.active_adapter();
            assert!(active.get(1, Module::O).is_some());
            assert!(active.get_mtp(0, MtpModule::O).is_none());
            assert_ne!(
                evaluated_bits(&model)?.0,
                base.0,
                "trunk-only overlay must change trunk logits"
            );
            let _clear = clear_adapter_override();
            assert_eq!(evaluated_bits(&model)?, base);
        }
        assert_eq!(
            evaluated_bits(&model)?,
            mounted,
            "inner scope must restore the paired MTP override"
        );
        mounted
    };
    assert!(model.active_adapter().is_none());
    assert_eq!(evaluated_bits(&model)?, base);
    let (again, same_sha, same_bits) = load_lowrank_edit_overlay(&model, None, &path, &mtp_only, false)?;
    assert_eq!((same_sha, same_bits), (sha, bits));
    assert_eq!(
        format_lowrank_cache_tag(&same_sha, same_bits),
        format_lowrank_cache_tag(&sha, bits)
    );
    {
        let _again = override_lowrank_overlay(Some(&again));
        assert_eq!(evaluated_bits(&model)?, mounted);
    }
    assert_eq!(evaluated_bits(&model)?, base);
    assert!(!model.wsp_mutated());
    assert_eq!(model.wsp_edit_epoch(), old_epoch);
    assert_eq!(model.wsp_patch_digest(), None);
    Ok(())
}

fn dense_entry() -> EditBundleEntry {
    EditBundleEntry {
        layer: 0,
        module: EditModule::DenseMlp,
        out_features: 8,
        in_features: 16,
        rank: 1,
        p_f64: vec![0.5; 8],
        q_f64: vec![0.5; 16],
    }
}

#[test]
fn bf16_bundle_save_rejects_factors_that_round_to_infinity() -> Result<()> {
    let path = TmpPath::new("wsp-mount-boundary", "bf16.safetensors");
    let mut entry = dense_entry();
    let max_bf16 = f64::from(MAX_BF16);
    entry.p_f64[0] = max_bf16;
    save_edit_bundle_safetensors_with_dtype(
        &path,
        std::slice::from_ref(&entry),
        ExportDtype::Bf16,
        &[],
    )?;
    let parsed = parse_edit_bundle_safetensors(&path)?;
    assert_eq!(parsed.entries[0].p_f64[0].to_bits(), max_bf16.to_bits());
    let original = fs::read(&path).unwrap();

    for factor in [f32::MAX, -f32::MAX] {
        entry.p_f64[0] = f64::from(factor);
        let error = save_edit_bundle_safetensors_with_dtype(
            &path,
            std::slice::from_ref(&entry),
            ExportDtype::Bf16,
            &[],
        )
        .expect_err("bundle save accepted a factor that rounds to BF16 infinity");
        assert!(
            matches!(&error, Error::InvalidArgument(msg)
                if msg == "save_edit_bundle_safetensors: non-finite BF16 value in layer0.mlp.down_proj.P"),
            "{error}"
        );
        assert_eq!(fs::read(&path).unwrap(), original);
    }
    Ok(())
}

#[test]
fn bf16_peft_export_rejects_factors_that_round_to_infinity() -> Result<()> {
    let model = TmpPath::dir("wsp-mount-boundary", "peft-base");
    write_synthetic_dense_dir(&model);
    let tmp = TmpPath::dir("wsp-mount-boundary", "peft-export");
    let input = tmp.join("edit.safetensors");
    let output = tmp.join("adapter");
    let tensors = output.join("adapter_model.safetensors");
    let config = output.join("adapter_config.json");
    let opts = ExportEditsOpts {
        dtype: ExportDtype::Bf16,
        ..Default::default()
    };
    let mut entry = dense_entry();
    entry.p_f64[0] = f64::from(MAX_BF16);
    save_edit_bundle_safetensors(&input, std::slice::from_ref(&entry), &[])?;
    export_edits_to_adapter(&model, &input, &output, &opts)?;
    let raw = SafeTensors::open(&tensors, Device::Cpu)?
        .raw_bytes("base_model.model.model.layers.0.mlp.down_proj.lora_B.weight")?;
    assert_eq!(raw[..2], 0x7f7f_u16.to_le_bytes());
    let original_tensors = fs::read(&tensors).unwrap();
    let original_config = fs::read(&config).unwrap();

    for factor in [f32::MAX, -f32::MAX] {
        entry.p_f64[0] = f64::from(factor);
        save_edit_bundle_safetensors(&input, std::slice::from_ref(&entry), &[])?;
        let error = export_edits_to_adapter(&model, &input, &output, &opts)
            .expect_err("PEFT export accepted a factor that rounds to BF16 infinity");
        assert!(
            matches!(&error, Error::InvalidArgument(msg)
                if msg == "wsp export: non-finite BF16 value in model.layers.0.mlp.down_proj.lora_B"),
            "{error}"
        );
        assert_eq!(fs::read(&tensors).unwrap(), original_tensors);
        assert_eq!(fs::read(&config).unwrap(), original_config);
    }
    Ok(())
}

#[test]
fn generic_bundle_validation_preserves_existing_file_at_rank_shape_and_scale_boundaries() -> Result<()> {
    let path = TmpPath::new("wsp-mount-boundary", "portable.safetensors");
    let entry = dense_entry();
    save_edit_bundle_safetensors(&path, std::slice::from_ref(&entry), &[])?;
    let original = fs::read(&path).unwrap();
    for (bad, diagnostic) in [
        (
            EditBundleEntry {
                rank: 0,
                ..entry.clone()
            },
            "rank 0",
        ),
        (
            EditBundleEntry {
                rank: MAX_LOW_RANK + 1,
                ..entry.clone()
            },
            "must be in",
        ),
        (
            EditBundleEntry {
                out_features: usize::MAX,
                rank: 2,
                ..entry.clone()
            },
            ".P length",
        ),
        (
            EditBundleEntry {
                q_f64: vec![f64::MAX; 16],
                ..entry.clone()
            },
            "non-finite value",
        ),
    ] {
        assert_invalid(save_edit_bundle_safetensors(&path, &[bad], &[]), diagnostic);
    }
    assert_invalid(
        save_edit_bundle_safetensors(&path, &[entry.clone(), entry], &[]),
        "duplicate entry",
    );
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(parse_edit_bundle_safetensors(&path)?.entries.len(), 1);

    let scales = EditRegionScale {
        default_scale: 0.25,
        loop_layers: Some(1..2),
        loop_scale: 0.5,
        coda_scale: 0.75,
        mtp_scale: 1.25,
    };
    for (layer, gain) in [(0, 0.25_f64), (1, 0.5), (2, 0.75), (3, 1.25)] {
        assert_eq!(scales.scale_for_layer(layer, Some(3))?.to_bits(), gain.to_bits());
    }
    assert_invalid(
        EditRegionScale {
            mtp_scale: f64::NAN,
            ..scales
        }
        .validate(),
        "mtp_scale must be finite",
    );
    Ok(())
}

#[test]
fn failed_atomic_patch_cleans_staging_and_retry_changes_only_the_requested_shard() -> Result<()> {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-mount-boundary", "patch");
    let src = tmp.join("src");
    fs::create_dir(&src).unwrap();
    write_synthetic_dense_dir(&src);
    let out = tmp.join("out");
    let shard_1 = "model-00001-of-00002.safetensors";
    let shard_2 = "model-00002-of-00002.safetensors";
    let name = "model.layers.0.mlp.down_proj.weight";
    let before = [
        fs::read(src.join(shard_1)).unwrap(),
        fs::read(src.join(shard_2)).unwrap(),
    ];
    let bundle = EditBundle {
        entries: vec![dense_entry()],
        metadata: vec![],
    };
    let opts = PatchEditBundleOpts {
        copy_shards: true,
        ..Default::default()
    };
    assert_invalid(
        opts.patch_safetensors_dir_with_sidecars(&src, &bundle, &out, |report| {
            assert_eq!(report.dirty_shards.as_slice(), [shard_1]);
            Ok(vec![
                ("audit.json".into(), b"first".to_vec()),
                ("audit.json".into(), b"second".to_vec()),
            ])
        }),
        "duplicate staged sidecar filename",
    );
    assert!(!out.exists());
    assert_eq!(fs::read_dir(&*tmp).unwrap().count(), 1, "failed stage leaked");
    let report = opts.patch_safetensors_dir_with_sidecars(&src, &bundle, &out, |_| {
        Ok(vec![("audit.json".into(), b"{}".to_vec())])
    })?;
    assert_eq!(report.dirty_shards.as_slice(), [shard_1]);
    assert_eq!(report.tensors[0].hf_tensor_name, name);
    assert_eq!(fs::read(out.join("audit.json")).unwrap(), b"{}");
    assert_eq!(fs::read(src.join(shard_1)).unwrap(), before[0]);
    assert_eq!(fs::read(src.join(shard_2)).unwrap(), before[1]);
    assert_eq!(fs::read(out.join(shard_2)).unwrap(), before[1]);

    let original = SafeTensors::open(src.join(shard_1), Device::Cpu)?.raw_bytes(name)?;
    let patched = SafeTensors::open(out.join(shard_1), Device::Cpu)?.raw_bytes(name)?;
    let expected: Vec<_> = original
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|&bytes| {
            let base = reference::fp::bf16_to_f32(u16::from_le_bytes(bytes));
            reference::fp::f32_to_bf16(base + 0.25).to_le_bytes()
        })
        .collect();
    assert_eq!(patched, expected);
    assert_eq!(fs::read_dir(&*tmp).unwrap().count(), 2, "successful stage leaked");
    Ok(())
}

#[test]
fn failed_in_memory_bundle_rolls_back_and_retry_restores_exact_logits() -> Result<()> {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-mount-boundary", "in-memory");
    write_synthetic_dense_dir(&dir);
    let mut model = LlamaModel::load(&dir, Device::Cpu)?;
    detach_mapped_float_wsp_targets(&mut model)?;
    let eval = |model: &LlamaModel| model.forward(&[1, 2, 3], &mut model.new_cache(), true)?.to_bits();
    let base = eval(&model)?;
    let entry = dense_entry();
    let unknown = EditBundleEntry {
        layer: 4,
        ..entry.clone()
    };
    let bad = EditBundle {
        entries: vec![entry.clone(), unknown],
        metadata: vec![],
    };
    let good = EditBundle {
        entries: vec![entry],
        metadata: vec![],
    };
    let scale = EditRegionScale::default();
    let mut session = WeightEditSession::new(&model)?;

    for _ in 0..2 {
        session.snapshot();
        assert!(matches!(
            session.apply_edit_bundle(&mut model, &bad, &scale, true),
            Err(Error::Unsupported(msg)) if msg.contains("MTP layer 4 is outside in-memory 4-layer model")
        ));
        assert_eq!(eval(&model)?, base);
        assert_eq!(session.apply_edit_bundle(&mut model, &good, &scale, false)?, 1);
        assert_ne!(eval(&model)?, base, "valid edit must affect logits");
        assert!(session.rollback(&mut model)?);
        assert_eq!(eval(&model)?, base);
        assert!(!session.rollback(&mut model)?);
    }
    Ok(())
}

#[test]
fn atomic_file_replacement_is_complete_and_bounded_reads_report_invalid_text() -> Result<()> {
    let dir = TmpPath::dir("wsp-mount-boundary", "atomic-file");
    let path = dir.join("nested").join("state.json");
    write_atomic_file(&path, "boundary", "界".as_bytes(), &[])?;
    assert_eq!(read_bounded_utf8(&path, 3)?, "界");
    assert_invalid(
        read_bounded_utf8(&path, 2),
        "exceeds maximum allowed size (2 bytes)",
    );
    assert_invalid(
        write_atomic_file(&path, "boundary", b"other", &[&path]),
        "overwrite active input",
    );
    assert_eq!(read_bounded_utf8(&path, 3)?, "界");

    write_atomic_file(&path, "boundary", b"\xff", &[])?;
    assert_format(read_bounded_utf8(&path, 1), "invalid UTF-8");
    write_atomic_file(&path, "boundary", b"{}", &[])?;
    assert_eq!(read_bounded_utf8(&path, 2)?, "{}");
    assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    Ok(())
}
