//! Persistence refusals against a tiny, real CPU checkpoint.

use crate::{TmpPath, write_dense_qwen3};
use rustymetal::json::{self, Json};
use rustymetal::nn::{Linear, LlamaModel, Mixer};
use rustymetal::wsp::{
    EditBundleEntry, EditModule, EditRegionScale, PatchEditBundleOpts, WeightEditSession,
    apply_wsp_patch_file, parse_edit_bundle_safetensors, patch_safetensors_dir_from_edit_bundle,
    save_edit_bundle_safetensors,
};
use rustymetal::{Array, Device, Dtype, Error, safetensors};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

fn write_bundle(path: &Path) {
    let entry = EditBundleEntry {
        layer: 0,
        module: EditModule::AttnOut,
        out_features: 32,
        in_features: 32,
        rank: 1,
        p_f64: vec![0.125; 32],
        q_f64: vec![0.25; 32],
    };
    save_edit_bundle_safetensors(path, &[entry], &[]).unwrap();
}

fn attention_bits(model: &LlamaModel) -> Vec<Vec<u32>> {
    model
        .layers
        .iter()
        .map(|layer| {
            let Mixer::Attention(a) = &layer.mixer else {
                panic!("expected attention")
            };
            let Linear::Dense { w, .. } = &a.o else {
                panic!("expected dense output projection")
            };
            w.to_bits().unwrap()
        })
        .collect()
}

fn projected_bits(session: &WeightEditSession) -> Vec<u64> {
    let mut candidate = [0.0; 32];
    candidate[0] = 0.25;
    candidate[1] = 1.0;
    session
        .project_candidate(0, rustymetal::wsp::TensorTarget::SharedDown, &candidate)
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect()
}

fn field<'a>(root: &'a mut Json, name: &str) -> &'a mut Json {
    let Json::Object(fields) = root else {
        panic!("expected object at {name}")
    };
    &mut fields.iter_mut().find(|(key, _)| key == name).unwrap().1
}

fn expect_error<T>(result: rustymetal::Result<T>, diagnostic: &str) {
    let err = result.err().expect("malformed input was accepted");
    assert!(
        err.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {err:?}"
    );
}

#[test]
fn malformed_bundle_sidecars_preserve_a_live_patch() {
    let dir = TmpPath::dir("wsp-boundary", "bundle");
    let checkpoint = dir.join("checkpoint");
    write_dense_qwen3(&checkpoint, Dtype::F32, 2, 71);
    let mut model = LlamaModel::load(&checkpoint, Device::Cpu).unwrap();
    let valid = dir.join("valid.safetensors");
    let bad = dir.join("bad.safetensors");
    write_bundle(&valid);
    let base = attention_bits(&model);
    let report = apply_wsp_patch_file(&mut model, &checkpoint, &valid).unwrap();
    assert_eq!(report.ops_applied, 1);
    let digest = report.digest.expect("first patch must record its digest");
    let live = attention_bits(&model);
    assert_ne!(live[0], base[0]);
    assert_eq!(live[1], base[1]);
    let epoch = model.wsp_edit_epoch();

    let bytes = fs::read(&valid).unwrap();
    for malformed in [&bytes[..7], &bytes[..bytes.len() - 1]] {
        fs::write(&bad, malformed).unwrap();
        assert!(apply_wsp_patch_file(&mut model, &checkpoint, &bad).is_err());
        assert_eq!(attention_bits(&model), live);
        assert_eq!(model.wsp_patch_digest(), Some(digest));
        assert_eq!(model.wsp_edit_epoch(), epoch);
    }

    let mut corrupt = bytes;
    corrupt[8] = b'!';
    fs::write(&bad, corrupt).unwrap();
    assert!(apply_wsp_patch_file(&mut model, &checkpoint, &bad).is_err());
    assert_eq!(attention_bits(&model), live);
    assert_eq!(model.wsp_patch_digest(), Some(digest));
    assert_eq!(model.wsp_edit_epoch(), epoch);

    let q = Array::from_slice(&[0.25; 32], &[32, 1], Device::Cpu).unwrap();
    for (value, dims, extra, diagnostic) in [
        (f32::NAN, &[32, 1][..], false, "non-finite"),
        (f32::INFINITY, &[32, 1][..], false, "non-finite"),
        (0.125, &[16, 2][..], false, "do not share rank"),
        (0.125, &[32][..], false, "non-empty 2-D"),
        (0.125, &[32, 1][..], true, "duplicate key"),
    ] {
        let p = Array::from_slice(&[value; 32], dims, Device::Cpu).unwrap();
        let mut tensors = vec![("layer0.o_proj.P", &p), ("layer0.o_proj.Q", &q)];
        if extra {
            tensors.push(("layer00.o_proj.P", &p));
        }
        safetensors::save(&bad, &tensors, &[("factor_layout", "dim_by_r")]).unwrap();
        expect_error(
            apply_wsp_patch_file(&mut model, &checkpoint, &bad),
            diagnostic,
        );
        assert_eq!(attention_bits(&model), live);
        assert!(model.wsp_mutated());
        assert_eq!(model.wsp_patch_digest(), Some(digest));
        assert_eq!(model.wsp_edit_epoch(), epoch);
    }
}

#[test]
fn session_loader_refuses_version_identity_and_basis_corruption() {
    let dir = TmpPath::dir("wsp-boundary", "session");
    let checkpoint = dir.join("checkpoint");
    write_dense_qwen3(&checkpoint, Dtype::F32, 2, 72);
    let mut model = LlamaModel::load(&checkpoint, Device::Cpu).unwrap();
    let mut session = WeightEditSession::new(&model).unwrap();
    let mut axis = [0.0; 32];
    axis[0] = 1.0;
    session.seed_protected_ffn_direction(0, &axis).unwrap();
    let valid = dir.join("session.json");
    let bad = dir.join("bad.json");
    session.save_state(&model, &valid).unwrap();
    let original = fs::read_to_string(&valid).unwrap();
    let good_json = json::parse(&original).unwrap();
    let live = attention_bits(&model);
    let epoch = model.wsp_edit_epoch();
    let projection = projected_bits(&session);

    for (case, diagnostic) in [
        ("version", "schema_version"),
        ("format", "unsupported format"),
        ("digest", "model identity mismatch"),
        ("shape", "protected_ffn_basis"),
        ("nan", "protected_ffn_basis"),
        ("inf", "protected_ffn_basis"),
        ("duplicate", "invalid or duplicate"),
    ] {
        let mut bad_json = good_json.clone();
        match case {
            "version" => *field(&mut bad_json, "schema_version") = Json::from_u64(2),
            "format" => *field(&mut bad_json, "format") = Json::String("unknown".into()),
            "digest" => {
                let id = field(&mut bad_json, "w0_identity");
                *field(id, "w0_sha256") = Json::String("0".repeat(64));
            }
            "duplicate" => {
                let Json::Object(layers) = field(&mut bad_json, "protected_ffn_basis") else {
                    panic!("expected protected basis");
                };
                layers.push(("00".into(), layers[0].1.clone()));
            }
            _ => {
                let Json::Array(vectors) = field(field(&mut bad_json, "protected_ffn_basis"), "0")
                else {
                    panic!("expected basis vectors");
                };
                let Json::Array(values) = &mut vectors[0] else {
                    panic!("expected vector")
                };
                match case {
                    "shape" => {
                        values.pop().unwrap();
                    }
                    "nan" => values[0] = Json::String(format!("{:016x}", f64::NAN.to_bits())),
                    "inf" => values[0] = Json::String(format!("{:016x}", f64::INFINITY.to_bits())),
                    _ => panic!("unknown test case {case}"),
                }
            }
        }
        fs::write(&bad, bad_json.to_json()).unwrap();
        expect_error(WeightEditSession::load_state(&mut model, &bad), diagnostic);
        assert_eq!(attention_bits(&model), live, "{case}");
        assert_eq!(model.wsp_edit_epoch(), epoch, "{case}");
        assert_eq!(model.wsp_patch_digest(), None, "{case}");
        assert!(!model.wsp_mutated(), "{case}");
        assert_eq!(projected_bits(&session), projection, "{case}");
        let after = dir.join("after.json");
        session.save_state(&model, &after).unwrap();
        assert_eq!(fs::read_to_string(after).unwrap(), original, "{case}");
    }

    for bytes in [&original.as_bytes()[..original.len() / 2], b"\xff"] {
        fs::write(&bad, bytes).unwrap();
        assert!(matches!(
            WeightEditSession::load_state(&mut model, &bad),
            Err(Error::Format(_))
        ));
        assert!(matches!(
            apply_wsp_patch_file(&mut model, &checkpoint, &bad),
            Err(Error::Format(_))
        ));
        assert_eq!(attention_bits(&model), live);
        assert_eq!(model.wsp_edit_epoch(), epoch);
    }
    let restored = WeightEditSession::load_state(&mut model, &valid).unwrap();
    assert_eq!(projected_bits(&restored), projection);
}

#[test]
fn checkpoint_bundle_refuses_invalid_shard_names_without_publishing() {
    let dir = TmpPath::dir("wsp-boundary", "shards");
    let checkpoint = dir.join("checkpoint");
    write_dense_qwen3(&checkpoint, Dtype::F32, 1, 73);
    let valid = dir.join("edit.safetensors");
    write_bundle(&valid);
    let bundle = parse_edit_bundle_safetensors(&valid).unwrap();
    let out = dir.join("patched");
    let index = checkpoint.join("model.safetensors.index.json");
    let src = checkpoint.join("model.safetensors");
    let original = fs::read(&src).unwrap();
    fs::write(
        &index,
        r#"{"weight_map":{"model.layers.0.self_attn.o_proj.weight":"../model.safetensors"}}"#,
    )
    .unwrap();
    expect_error(
        patch_safetensors_dir_from_edit_bundle(
            &checkpoint,
            &bundle,
            &out,
            &PatchEditBundleOpts::default(),
        ),
        "invalid safetensors shard filename",
    );
    assert!(!out.exists());
    assert_eq!(fs::read(&src).unwrap(), original);

    fs::remove_file(&index).unwrap();
    let dest = dir.join("existing");
    fs::create_dir(&dest).unwrap();
    fs::write(dest.join("keep"), b"existing contents").unwrap();
    symlink(&dest, &out).unwrap();
    expect_error(
        patch_safetensors_dir_from_edit_bundle(
            &checkpoint,
            &bundle,
            &out,
            &PatchEditBundleOpts::default(),
        ),
        "symlink",
    );
    assert_eq!(fs::read_link(&out).unwrap(), dest);
    assert_eq!(fs::read(dest.join("keep")).unwrap(), b"existing contents");
    assert_eq!(fs::read(src).unwrap(), original);
}

#[test]
fn session_atomic_io_protects_symlink_targets_and_refuses_directories() {
    let dir = TmpPath::dir("wsp-boundary", "atomic");
    let checkpoint = dir.join("checkpoint");
    write_dense_qwen3(&checkpoint, Dtype::F32, 1, 74);
    let mut model = LlamaModel::load(&checkpoint, Device::Cpu).unwrap();
    let session = WeightEditSession::new(&model).unwrap();
    let valid = dir.join("session.json");
    session.save_state(&model, &valid).unwrap();
    let link = dir.join("alias.json");
    symlink(&valid, &link).unwrap();
    let old = fs::read(&valid).unwrap();
    let bits = attention_bits(&model);
    for dst in [&link, &checkpoint] {
        expect_error(
            session.save_state(&model, dst),
            "symlink or non-regular path",
        );
        assert_eq!(fs::read(&valid).unwrap(), old);
    }
    assert_eq!(fs::read_link(&link).unwrap(), valid);
    expect_error(
        WeightEditSession::load_state(&mut model, &checkpoint),
        "expected a regular file",
    );
    assert_eq!(attention_bits(&model), bits);
    assert_eq!(
        WeightEditSession::load_state(&mut model, &link)
            .unwrap()
            .edit_count(),
        0
    );
    assert_eq!(attention_bits(&model), bits);
}

#[test]
fn later_bundle_shape_failure_unwinds_a_valid_prefix_on_the_live_session() {
    let dir = TmpPath::dir("wsp-boundary", "rollback");
    let checkpoint = dir.join("checkpoint");
    write_dense_qwen3(&checkpoint, Dtype::F32, 2, 75);
    let path = dir.join("edit.safetensors");
    write_bundle(&path);
    let mut bundle = parse_edit_bundle_safetensors(&path).unwrap();
    let mut model = LlamaModel::load(&checkpoint, Device::Cpu).unwrap();
    rustymetal::wsp::mutate::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut session = WeightEditSession::new(&model).unwrap();
    let region = EditRegionScale::default();
    assert_eq!(
        session
            .apply_edit_bundle(&mut model, &bundle, &region, false)
            .unwrap(),
        1
    );
    let live = attention_bits(&model);
    let digest = model
        .wsp_patch_digest()
        .expect("live session should have a digest");
    let epoch = model.wsp_edit_epoch();
    let state = dir.join("state.json");
    session.save_state(&model, &state).unwrap();
    let before = fs::read(&state).unwrap();

    let mut wrong = bundle.entries[0].clone();
    wrong.layer = 1;
    wrong.in_features = 31;
    wrong.q_f64.truncate(31);
    bundle.entries.push(wrong);
    expect_error(
        session.apply_edit_bundle(&mut model, &bundle, &region, false),
        "v_f64 len 31",
    );
    assert_eq!(attention_bits(&model), live);
    assert!(model.wsp_mutated());
    assert_eq!(model.wsp_patch_digest(), Some(digest));
    assert_eq!(session.edit_count(), 1);
    assert_eq!(session.open_snapshots(), 0);
    // The valid prefix wrote before rollback. Cache epochs must invalidate that write.
    assert!(model.wsp_edit_epoch() > epoch);
    session.save_state(&model, &state).unwrap();
    assert_eq!(fs::read(&state).unwrap(), before);
}
