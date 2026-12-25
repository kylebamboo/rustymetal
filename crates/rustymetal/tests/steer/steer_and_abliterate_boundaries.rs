use crate::tmp_path::TmpPath;
use crate::{D, Family, TOKENS, build_model};
use rustymetal::abliterate::{
    DirectionBundle, DirectionConfig, ExciseConfig, ExpertSelection, ProjectionMode,
    check_prompt_disjointness, eval_chunked_ppl, excise_and_export, extract_direction,
    has_repetition_loop, probe_moe_routing, project_experts_left, project_weight_left,
    refusal_token_log_mass, select_experts,
};
use rustymetal::gguf::GgmlType;
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::steer::{PositionTarget, ProcrustesMap, ResidualSteer, load_control_vectors};
use rustymetal::{Array, Device, Error, safetensors};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

#[test]
fn procrustes_artifact_rejects_partial_and_invalid_audits() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let path = crate::tmp_path("audit-boundaries");
    let map = ProcrustesMap::identity(2, Device::Cpu).unwrap();
    let r = map.r().unwrap();
    let audit = [
        ("format_version", "1"),
        ("repr", "dense"),
        ("d_in", "2"),
        ("d_out", "2"),
        ("rank", "2"),
        ("rank_cap", "none"),
        ("max_sweeps", "none"),
        ("centered", "false"),
        ("proper_rotation", "false"),
        ("scale_mode", "none"),
        ("scale", "1"),
        ("sweeps", "4"),
        ("converged", "true"),
        ("tol", "0.00000001"),
        ("rank_tol", "0.000001"),
        ("fit_rel_err", "0"),
        ("ortho_err_u", "0"),
        ("ortho_err_v", "0"),
    ];
    safetensors::save(&path, &[("r", r)], &audit).unwrap();
    let loaded = ProcrustesMap::load(&path, Device::Cpu).unwrap();
    assert_eq!(loaded.audit().unwrap().sweeps, 4);
    assert_eq!(loaded.r().unwrap().to_bits().unwrap(), r.to_bits().unwrap());

    for (key, value, cause) in [
        ("tol", None, "metadata missing \"tol\""),
        ("rank_tol", Some("1"), "invalid audit params"),
        ("ortho_err_v", Some("inf"), "invalid audit errs"),
        ("converged", Some("1"), "invalid bool \"converged\""),
        ("d_out", Some("3"), "metadata d_out=3 != tensor 2"),
    ] {
        let mut metadata: Vec<_> = audit
            .iter()
            .copied()
            .filter(|(name, _)| *name != key)
            .collect();
        if let Some(value) = value {
            metadata.push((key, value));
        }
        safetensors::save(&path, &[("r", r)], &metadata).unwrap();
        let err = ProcrustesMap::load(&path, Device::Cpu)
            .err()
            .expect("invalid audit accepted");
        assert!(
            matches!(err, Error::Format(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
}

#[test]
fn procrustes_artifact_checks_payload_extent_geometry_and_values() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let path = crate::tmp_path("map-boundaries");
    let map = ProcrustesMap::identity(2, Device::Cpu).unwrap();
    map.save(&path).unwrap();
    let bytes = fs::read(&path).unwrap();
    for (length, cause) in [
        (8, "header extends past"),
        (bytes.len() - 1, "outside the data section"),
    ] {
        fs::write(&path, &bytes[..length]).unwrap();
        let err = ProcrustesMap::load(&path, Device::Cpu)
            .err()
            .expect("truncated artifact accepted");
        assert!(
            matches!(err, Error::Format(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
    for (weights, shape, cause) in [
        ([1.0, 0.0, 0.0, 1.0], &[4][..], "non-empty 2-D F32"),
        ([1.0, 0.0, 0.0, 2.0], &[2, 2][..], "orthogonality"),
        ([1.0, 0.0, 0.0, f32::NAN], &[2, 2][..], "non-finite"),
    ] {
        let r = Array::from_slice(&weights, shape, Device::Cpu).unwrap();
        safetensors::save(&path, &[("r", &r)], &[]).unwrap();
        let err = ProcrustesMap::load(&path, Device::Cpu)
            .err()
            .expect("invalid R accepted");
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
    let mu_x = Array::from_slice(&[0.0, 0.0], &[2], Device::Cpu).unwrap();
    safetensors::save(&path, &[("r", map.r().unwrap()), ("mu_x", &mu_x)], &[]).unwrap();
    let err = ProcrustesMap::load(&path, Device::Cpu)
        .err()
        .expect("unpaired center accepted");
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("both be Some or both None")),
        "{err}"
    );
}

fn control_vector_gguf(name: &str, values: &[f32]) -> Vec<u8> {
    let mut writer = GgufWriter::new(
        Vec::new(),
        &[],
        vec![TensorSpec {
            name: name.into(),
            ty: GgmlType::F32,
            dims: vec![values.len()],
        }],
    )
    .unwrap();
    let payload: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    writer.write_tensor(&payload).unwrap();
    writer.finish().unwrap()
}

#[test]
fn control_vector_loader_checks_tensor_names_geometry_and_values() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let path = TmpPath::new("steer-cvec", "control.gguf");
    let model = build_model(Family::DenseF32, Device::Cpu);
    let file = path.to_str().unwrap().to_owned();
    let good = control_vector_gguf("direction.2", &[1.0; D]);
    fs::write(&path, &good).unwrap();
    let load = |scale, range| load_control_vectors(&[(file.clone(), scale)], range, &model);
    assert!(load(1.0, Some((2, 2))).unwrap().is_some());
    assert!(load(1.0, Some((1, 1))).unwrap().is_none());
    let err = load(f32::INFINITY, None)
        .err()
        .expect("infinite scale accepted");
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("scale must be finite")),
        "{err}"
    );

    for (name, values, cause) in [
        ("direction.-1", vec![1.0; D], "bad tensor name"),
        ("direction.0", vec![1.0; D], "out of range"),
        ("direction.3", vec![1.0; D], "out of range"),
        ("direction.1", vec![1.0; D - 1], "reshape"),
        ("direction.1", vec![f32::INFINITY; D], "non-finite"),
    ] {
        fs::write(&path, control_vector_gguf(name, &values)).unwrap();
        let err = load(1.0, None).err().expect("invalid vector accepted");
        assert!(err.to_string().contains(cause), "{name}: {err}");
    }

    fs::write(&path, &good[..4]).unwrap();
    let err = load(1.0, None).err().expect("truncated GGUF accepted");
    assert!(
        matches!(err, Error::Format(ref msg) if msg.contains("version: needs 4 bytes")),
        "{err}"
    );
}

#[test]
fn tap_refusals_preserve_cache_and_check_query_bounds_before_inference() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let model = build_model(Family::DenseF32, Device::Cpu);
    let tokens = &TOKENS[..2];
    let mut cache = model.new_cache();
    model
        .forward(&tokens[..1], &mut cache, true)
        .unwrap()
        .eval()
        .unwrap();
    let before = crate::cache_kv_bits(&cache, 0).unwrap();
    let err = model
        .forward_tapped(&tokens[1..], &mut cache, true, 3)
        .err()
        .unwrap();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("tap_layer 3 out of range")),
        "{err}"
    );
    assert_eq!(cache.len(), 1);
    assert_eq!(crate::cache_kv_bits(&cache, 0).unwrap(), before);

    let err = model
        .hidden_states_at_exact(tokens, &[0, usize::MAX])
        .err()
        .unwrap();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("out of range")),
        "{err}"
    );
    for (positions, budget, cause) in [
        (&[][..], 1, "must be non-empty"),
        (&[1, 1][..], 1, "without duplicates"),
        (&[1, 0][..], 1, "strictly increasing"),
        (&[2][..], 1, "out of range for 2 tokens"),
        (&[0][..], 0, "max_layers_per_pass must be >= 1"),
    ] {
        let err = model
            .attention_weights_at(tokens, &[0], positions, budget)
            .err()
            .unwrap();
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
    let err = model
        .mlp_activations_at(tokens, &[3], Some(&[0]), 1)
        .err()
        .unwrap();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("layer 3 out of range")),
        "{err}"
    );
}

#[test]
fn moe_expert_and_layer_masks_check_bounds_and_preserve_unselected_bits() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let model = build_model(Family::Moe, Device::Cpu);
    let first = [vec![TOKENS[0]]];
    let second = [vec![TOKENS[1]]];
    for (layers, cause) in [
        ([0, 0], "duplicate layer 0"),
        ([0, 3], "layer 3 out of range"),
    ] {
        let err = probe_moe_routing(&model, &first, &second, &layers, 1).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
    let err = select_experts(&[], &ExpertSelection::Explicit(vec![0, 2]), 2).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("expert index 2 out of range")),
        "{err}"
    );
    let err = select_experts(&[], &ExpertSelection::Explicit(vec![]), 2).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("at least one expert index")),
        "{err}"
    );
    let mask = select_experts(&[], &ExpertSelection::Explicit(vec![0, 0]), 2).unwrap();
    assert_eq!(mask, [true, false]);

    let w = Array::from_slice(&[3.0, 4.0, -0.0, 9.0], &[2, 2, 1], Device::Cpu).unwrap();
    let dir = Array::from_slice(&[1.0, 0.0], &[2], Device::Cpu).unwrap();
    let err = project_experts_left(&w, &dir, &[true], 1.0, ProjectionMode::Standard)
        .err()
        .unwrap();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("mask length 1")),
        "{err}"
    );
    let projected = project_experts_left(&w, &dir, &mask, 1.0, ProjectionMode::Standard).unwrap();
    assert_eq!(
        projected.to_bits().unwrap(),
        [0.0_f32, 4.0, -0.0, 9.0].map(f32::to_bits)
    );
    assert_eq!(
        w.to_bits().unwrap(),
        [3.0_f32, 4.0, -0.0, 9.0].map(f32::to_bits)
    );
}

#[test]
fn abliteration_rejects_degenerate_directions_and_nonfinite_verify_inputs() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let cfg = DirectionConfig::default();
    for (harmful, harmless, nh, nl, cause) in [
        (&[][..], &[1.0, 0.0][..], 0, 1, "requires n_harmful"),
        (
            &[1.0, 0.0][..],
            &[1.0, 0.0][..],
            1,
            1,
            "zero or non-finite norm",
        ),
        (
            &[f64::INFINITY, 0.0][..],
            &[1.0, 0.0][..],
            1,
            1,
            "harmful activations contain non-finite",
        ),
    ] {
        let err = extract_direction(harmful, harmless, nh, nl, 2, &cfg).unwrap_err();
        assert!(err.contains(cause), "{err}");
    }

    for (values, cause) in [
        ([0.0, 0.0], "unit-normalized"),
        ([1.0, f32::NAN], "direction contains non-finite"),
    ] {
        let dir = Array::from_slice(&values, &[2], Device::Cpu).unwrap();
        let err = ResidualSteer::project_out(0, PositionTarget::All, dir, 1.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
    let weight = Array::from_slice(&[1.0; 4], &[2, 2], Device::Cpu).unwrap();
    let direction = Array::from_slice(&[1.0, 0.0], &[2], Device::Cpu).unwrap();
    let err = project_weight_left(&weight, &direction, f32::NAN, ProjectionMode::Standard)
        .err()
        .unwrap();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("alpha must be finite")),
        "{err}"
    );

    for (logits, ids, cause) in [
        (&[][..], &[0][..], "non-empty logits"),
        (&[0.0][..], &[][..], "non-empty token_ids"),
        (&[0.0, f32::NEG_INFINITY][..], &[0][..], "finite logits"),
    ] {
        let err = refusal_token_log_mass(logits, ids).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains(cause)),
            "{err}"
        );
    }
    let mass = refusal_token_log_mass(&[0.0; 4], &[0, 0, 1, 4]).unwrap();
    assert!((mass + std::f64::consts::LN_2).abs() <= 1e-14, "{mass}");
    assert_eq!(
        refusal_token_log_mass(&[0.0; 4], &[4]).unwrap(),
        f64::NEG_INFINITY
    );

    let err = check_prompt_disjointness(
        "selection",
        &["sample prompt".into()],
        "verification",
        &[" sample prompt\n".into()],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("1 prompt(s) overlap")),
        "{err}"
    );
    let model = build_model(Family::DenseF32, Device::Cpu);
    let err = eval_chunked_ppl(&model, &[TOKENS[0]], 2).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("at least 2 tokens")),
        "{err}"
    );
}

#[test]
fn repetition_window_larger_than_addressable_span_cannot_match() {
    let tokens = [1, 1];
    assert!(!has_repetition_loop(&tokens, usize::MAX / 2 + 1, 2));
    assert!(!has_repetition_loop(&tokens, usize::MAX, 2));
    assert!(!has_repetition_loop(&tokens, 2, usize::MAX));
    assert!(!has_repetition_loop(&tokens, 1, usize::MAX));
    assert!(has_repetition_loop(&tokens, 1, 2));
}

#[test]
fn steering_save_and_excise_export_refuse_directory_and_file_conflicts() {
    let _guard = crate::GPU_LOCK.read().unwrap();
    let root = TmpPath::dir("steer-save-export", "fixture");
    let directory = root.join("occupied");
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join("marker"), b"keep the directory").unwrap();
    let map = ProcrustesMap::identity(2, Device::Cpu).unwrap();
    assert!(matches!(map.save(&directory), Err(Error::Io(_))));
    assert_eq!(
        fs::read(directory.join("marker")).unwrap(),
        b"keep the directory"
    );

    let source = root.join("source");
    fs::create_dir(&source).unwrap();
    let config = source.join("config.json");
    fs::write(&config, b"{}").unwrap();
    let alias = root.join("source-alias");
    symlink("source/config.json", &alias).unwrap();

    let mut model = build_model(Family::DenseF32, Device::Cpu);
    let tokens = &TOKENS[..2];
    let logits = |model: &rustymetal::nn::LlamaModel| {
        model
            .forward(tokens, &mut model.new_cache(), true)
            .unwrap()
            .to_bits()
            .unwrap()
    };
    let before = logits(&model);
    let bundle = DirectionBundle {
        hidden_size: D,
        layers: vec![],
    };
    let cfg = ExciseConfig::dense_default(3);
    for output in [&config, &alias] {
        let err = excise_and_export(&mut model, &bundle, &cfg, Some(&source), output).unwrap_err();
        assert!(err.to_string().contains("directory"), "{err}");
        assert_eq!(fs::read(&config).unwrap(), b"{}");
        assert_eq!(logits(&model), before);
    }
    assert_eq!(
        fs::read_link(&alias).unwrap(),
        Path::new("source/config.json")
    );
    assert_eq!(fs::read_dir(&*root).unwrap().count(), 3);
}
