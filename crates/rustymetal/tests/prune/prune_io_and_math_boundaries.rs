use crate::tmp_path::TmpPath;
use reference::cholesky::{CholeskyError, NB, PackedTileCholesky};
use reference::ops::sqrt_f64;
use rustymetal::Error;
use rustymetal::prune::reap::{ReapArtifact, ReapBlock, ReapCriterion, ReapModelSpec};
use rustymetal::prune::reap_collect::{ReapNormMode, accumulate_reap_step_t0};
use rustymetal::prune::reap_slice::{ReapSliceOptions, reap_slice_path};
use rustymetal::prune::safetensors_stream::{
    StreamMixedEntry, StreamPayloadSource, StreamReader, write_atomic_bytes,
    write_safetensors_mixed_shard,
};
use rustymetal::prune::strip_vision::{StripVisionOptions, strip_vision_dir};
use rustymetal::prune::width_ridge::{
    WidthRidgeOptions, WidthTarget, resolve_target_width, select_saliency_columns_t0,
    validate_pre_load_options, width_ridge_dry_run_path,
};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

fn raw_safetensors(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

#[test]
fn streaming_reader_checks_header_and_tensor_extents_before_mapping() {
    let _guard = crate::lock();
    let path = TmpPath::new("prune-stream-reader", "model.safetensors");
    let valid = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let payload = 3.0_f32.to_le_bytes();
    fs::write(&path, raw_safetensors(valid, &payload)).unwrap();
    {
        let reader = StreamReader::open(&path).unwrap();
        assert_eq!(reader.tensor_slice("w").unwrap(), payload);
    }
    let malformed = [
        (vec![1; 7], "8-byte header length"),
        (u64::MAX.to_le_bytes().to_vec(), "exceeds"),
        (8_u64.to_le_bytes().to_vec(), "header extends past"),
        (
            raw_safetensors(valid, &payload[..3]),
            "outside the data section",
        ),
        (
            raw_safetensors(
                r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
                &payload,
            ),
            "data_offsets span 4",
        ),
        (
            raw_safetensors(
                r#"{"w":{"dtype":"F32","shape":[9223372036854775808],"data_offsets":[0,4]}}"#,
                &payload,
            ),
            "size overflows",
        ),
        (
            raw_safetensors(
                r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"v":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                &payload,
            ),
            "overlap",
        ),
    ];
    for (bytes, cause) in malformed {
        fs::write(&path, &bytes).unwrap();
        let err = StreamReader::open(&path)
            .err()
            .expect("invalid extent accepted");
        assert!(
            matches!(err, Error::Format(ref msg) if msg.contains(cause)),
            "{err}"
        );
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
}

#[test]
fn streaming_writer_refuses_duplicate_tensors_without_replacing_destination() {
    let _guard = crate::lock();
    let root = TmpPath::dir("prune-stream-writer", "fixture");
    let output = root.join("result.safetensors");
    fs::write(&output, b"previous checkpoint").unwrap();

    let entry = || StreamMixedEntry {
        out_name: "w".into(),
        dtype: "F32".into(),
        shape: vec![1],
        source: StreamPayloadSource::OwnedBytes(&[0; 4]),
    };
    let mut cursor = 7;
    let err =
        write_safetensors_mixed_shard(&output, &[], &[entry(), entry()], &[], None, &mut cursor)
            .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("duplicate")),
        "{err}"
    );
    assert_eq!(cursor, 7);
    assert_eq!(fs::read(&output).unwrap(), b"previous checkpoint");
    assert_eq!(fs::read_dir(&*root).unwrap().count(), 1);
}

#[test]
fn streaming_writer_preserves_source_and_links_on_output_refusal() {
    let _guard = crate::lock();
    let root = TmpPath::dir("prune-stream-output", "fixture");
    let input = root.join("input.safetensors");
    fs::write(&input, b"source").unwrap();
    let alias = root.join("alias");
    symlink("input.safetensors", &alias).unwrap();
    let cycle = root.join("cycle");
    symlink("cycle", &cycle).unwrap();
    let canonical_inputs = [input.canonicalize().unwrap()];
    for (output, cause) in [
        (input.as_path(), "one of the input files"),
        (alias.as_path(), "one of the input files"),
        (cycle.as_path(), "too many levels of symbolic links"),
        (&*root, "is a directory"),
    ] {
        let err = write_atomic_bytes(output, b"replacement", &canonical_inputs).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains(cause)),
            "{err}"
        );
        assert_eq!(fs::read(&input).unwrap(), b"source");
    }
    assert_eq!(
        fs::read_link(&alias).unwrap(),
        Path::new("input.safetensors")
    );
    assert_eq!(fs::read_link(&cycle).unwrap(), Path::new("cycle"));
    assert_eq!(fs::read_dir(&*root).unwrap().count(), 3);
}

#[test]
fn strip_and_width_ridge_reject_bad_shard_indexes_before_export() {
    let _guard = crate::lock();
    let root = TmpPath::dir("prune-shard-index", "fixture");
    let input = root.join("input");
    fs::create_dir(&input).unwrap();
    let config = r#"{"model_type":"qwen3","text_config":{"model_type":"qwen3","vocab_size":8,"num_hidden_layers":1}}"#;
    fs::write(input.join("config.json"), config).unwrap();
    fs::write(input.join("model.safetensors"), b"never read").unwrap();
    fs::create_dir(input.join("directory.safetensors")).unwrap();
    let calib = root.join("calibration.txt");
    fs::write(&calib, b"calibration").unwrap();
    let output = root.join("output");
    let index = input.join("model.safetensors.index.json");
    for (json, cause) in [
        (r#"{"weight_map":"#, None),
        (r#"{"weight_map":{}}"#, Some("weight_map is empty")),
        (
            r#"{"weight_map":{"w":"../model.safetensors"}}"#,
            Some("invalid shard file name"),
        ),
        (
            r#"{"weight_map":{"w":"directory.safetensors"}}"#,
            Some("does not exist"),
        ),
    ] {
        fs::write(&index, json).unwrap();
        let strip_err =
            strip_vision_dir(&input, &output, &StripVisionOptions::default()).unwrap_err();
        let ridge_err = width_ridge_dry_run_path(
            &input,
            &calib,
            &WidthRidgeOptions::new(WidthTarget::KeepDff(256)),
        )
        .unwrap_err();
        for err in [strip_err, ridge_err] {
            assert!(matches!(err, Error::Format(_)), "{err}");
            if let Some(cause) = cause {
                assert!(err.to_string().contains(cause), "{err}");
            }
        }
        assert!(!output.exists());
        assert_eq!(fs::read_to_string(&index).unwrap(), json);
        assert_eq!(
            fs::read(input.join("model.safetensors")).unwrap(),
            b"never read"
        );
    }
}

#[test]
fn reap_slice_refuses_a_truncated_shard_and_leaves_no_checkpoint() {
    let _guard = crate::lock();
    let root = TmpPath::dir("prune-reap-shard", "fixture");
    let input = root.join("input");
    fs::create_dir(&input).unwrap();
    fs::write(
        input.join("config.json"),
        r#"{"model_type":"qwen3_moe","num_hidden_layers":1,"num_experts":3,"num_experts_per_tok":1,"hidden_size":4,"norm_topk_prob":true}"#,
    )
    .unwrap();
    let shard = input.join("model.safetensors");
    let bytes = raw_safetensors(
        r#"{"model.layers.0.mlp.gate.weight":{"dtype":"F32","shape":[3,4],"data_offsets":[0,48]}}"#,
        &[0; 47],
    );
    fs::write(&shard, &bytes).unwrap();
    let artifact = root.join("reap.json");
    fs::write(&artifact, zero_reap().to_json_bytes().unwrap()).unwrap();
    let output = root.join("output");
    let opts = ReapSliceOptions {
        keep_experts: 2,
        criterion: ReapCriterion::ReapMean,
        top_k: None,
        allow_unnormalized_softmax: false,
        on_tensor: None,
    };
    let err = reap_slice_path(&input, &artifact, &output, &opts).unwrap_err();
    assert!(
        matches!(err, Error::Format(ref msg) if msg.contains("outside the data section")),
        "{err}"
    );
    assert!(!output.exists());
    assert_eq!(fs::read(shard).unwrap(), bytes);
}

fn zero_reap() -> ReapArtifact {
    ReapArtifact::from_json_bytes(
        br#"{
            "schema":"rustymetal.reap/1",
            "model":{"arch":"qwen3_moe","block_count":1,"expert_count":3,"expert_used_count":1,"hidden_size":4},
            "total_tokens":1,
            "criterion_meta":{"renormalize_router_weights":true,"gemma4_single_scale":false,
                "inkling2_loop_pass_norm":false,"nemotron_h_latent_norm":false,"token_weight":"none"},
            "blocks":[{"token_passes":1,"fire":[0,0,0],"wsum":[0,0,0]}]
        }"#,
        None,
    )
    .unwrap()
}

#[test]
fn reap_selection_handles_unfired_experts_and_checks_block_shape() {
    let mut artifact = zero_reap();
    let mut spec = ReapModelSpec {
        block_count: 1,
        expert_count: 3,
        expert_used_count: 1,
        block_is_moe: vec![true],
        n_group: 1,
        topk_group: 1,
        supports_grouped_selection: false,
        is_gemma4: false,
        is_inkling2_loop: false,
        is_nemotron_h_latent: false,
    };
    for criterion in [ReapCriterion::ReapMean, ReapCriterion::ReapMass] {
        let plan = artifact.select_experts(&spec, 2, None, criterion).unwrap();
        assert_eq!(plan.keep_per_block, [Some(vec![0, 1])]);
        assert_eq!(plan.eff_top_k, 1);
    }

    let err = artifact
        .select_experts(&spec, 2, Some(3), ReapCriterion::ReapMean)
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref msg) if msg.contains("outside 1..=2")),
        "{err}"
    );

    artifact.blocks[0].as_mut().unwrap().wsum[2] = f64::INFINITY;
    let err = artifact
        .select_experts(&spec, 2, None, ReapCriterion::ReapMean)
        .unwrap_err();
    assert!(
        matches!(err, Error::Format(ref msg) if msg.contains("block 0 expert 2")),
        "{err}"
    );

    artifact.blocks[0].as_mut().unwrap().fire.pop();
    let err = artifact
        .select_experts(&spec, 2, None, ReapCriterion::ReapMass)
        .unwrap_err();
    assert!(
        matches!(err, Error::Format(ref msg) if msg.contains("fire/wsum length mismatch")),
        "{err}"
    );

    spec.block_is_moe[0] = false;
    let err = artifact
        .select_experts(&spec, 2, None, ReapCriterion::ReapMean)
        .unwrap_err();
    assert!(
        matches!(err, Error::Format(ref msg) if msg.contains("model block is dense")),
        "{err}"
    );
}

#[test]
fn reap_collect_rejects_late_bad_routes_without_committing_prefix() {
    let mut block = ReapBlock {
        token_passes: 9,
        fire: vec![2, 7],
        wsum: vec![5.0, 6.0],
    };
    for (routes, outputs, cause) in [
        ([0, 2], [4.0, 1.0], "routed expert index 2"),
        (
            [0, 1],
            [4.0, f32::NAN],
            "expert_output at block 3 (expert 1, token 11)",
        ),
    ] {
        let err = accumulate_reap_step_t0(
            &mut block,
            3,
            10,
            2,
            1,
            1,
            2,
            &routes,
            &[1.0, 1.0],
            &outputs,
            None,
            ReapNormMode::None,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Format(ref msg) if msg.contains(cause)),
            "{err}"
        );
        assert_eq!(block.token_passes, 9);
        assert_eq!(block.fire, [2, 7]);
        assert_eq!(block.wsum, [5.0, 6.0]);
    }
}

#[test]
fn reap_collect_refuses_counter_overflow_without_mutating_block() {
    assert_reap_overflow_leaves_block_unchanged(
        [2, u64::MAX],
        9,
        10,
        "reap-collect: fire counter overflow at block 3 (expert 1)",
    );
}

#[test]
fn reap_collect_refuses_token_passes_overflow_without_mutating_block() {
    assert_reap_overflow_leaves_block_unchanged(
        [2, 7],
        u64::MAX - 1,
        10,
        "reap-collect: token_passes overflow at block 3",
    );
}

#[test]
fn reap_collect_refuses_global_token_offset_overflow_without_mutating_block() {
    assert_reap_overflow_leaves_block_unchanged(
        [2, 7],
        9,
        u64::MAX,
        "reap-collect: global_token_offset overflow at block 3",
    );
}

fn assert_reap_overflow_leaves_block_unchanged(
    fire: [u64; 2],
    token_passes: u64,
    global_token_offset: u64,
    message: &str,
) {
    let wsum = [-0.0_f64, 6.0];
    let mut block = ReapBlock {
        token_passes,
        fire: fire.to_vec(),
        wsum: wsum.to_vec(),
    };
    let err = accumulate_reap_step_t0(
        &mut block,
        3,
        global_token_offset,
        2,
        1,
        1,
        2,
        &[0, 1],
        &[1.0, 1.0],
        &[2.0, 3.0],
        None,
        ReapNormMode::None,
    )
    .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg == message),
        "{err}"
    );
    assert_eq!(block.token_passes, token_passes);
    assert_eq!(block.fire, fire);
    assert!(
        block
            .wsum
            .iter()
            .map(|value| value.to_bits())
            .eq(wsum.map(f64::to_bits))
    );
}

#[test]
fn width_ridge_rejects_invalid_ratios_and_saliency_inputs() {
    for ratio in [
        0.0,
        -0.0,
        1.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let target = WidthTarget::PruneRatio(ratio);
        for err in [
            resolve_target_width(1024, target).unwrap_err(),
            validate_pre_load_options(&WidthRidgeOptions::new(target)).unwrap_err(),
        ] {
            assert!(
                matches!(err, Error::InvalidArgument(ref msg) if msg.contains("finite and in (0, 1)")),
                "{err}"
            );
        }
    }
    assert_eq!(
        resolve_target_width(1024, WidthTarget::PruneRatio(0.75)).unwrap(),
        256
    );
    assert!(resolve_target_width(1024, WidthTarget::PruneRatio(0.750_001)).is_err());
    let select = |energy: &[f64], gain: &[f64], n, keep| {
        select_saliency_columns_t0(
            energy,
            &[1.0, 1.0, 1.0],
            1,
            3,
            n,
            keep,
            7,
            "down.weight",
            Some(gain),
        )
    };
    let (kept, dropped, scores) = select(&[0.0; 3], &[1.0], 1, 2).unwrap();
    assert_eq!((kept, dropped, scores), (vec![0, 1], vec![2], vec![0.0; 3]));
    for (n, keep) in [(0, 2), (1, 0), (1, 4)] {
        let err = select(&[0.0; 3], &[1.0], n, keep).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref msg) if msg.contains("invalid saliency dimensions")),
            "{err}"
        );
    }
    let err = select(&[0.0; 3], &[f64::INFINITY], 1, 2).unwrap_err();
    assert!(err.to_string().contains("post_norm_gain"), "{err}");
    let err = select(&[0.0, f64::NAN, 0.0], &[1.0], 1, 2).unwrap_err();
    assert!(err.to_string().contains("pass1_energy"), "{err}");
}

#[test]
fn ridge_damping_rescues_rank_deficiency_and_refuses_invalid_trace() {
    let rank_one = || {
        let mut gram = PackedTileCholesky::new_zeroed(2);
        let tile = gram.tile_mut(0, 0);
        tile[0] = 4.0;
        tile[NB] = 4.0;
        tile[NB + 1] = 4.0;
        gram
    };
    assert!(matches!(
        rank_one().factorize_t0(1, sqrt_f64),
        Err(CholeskyError::NotPositiveDefinite { index: 1, .. })
    ));
    let mut gram = rank_one();
    assert_eq!(
        gram.apply_relative_damping_t0(0.0625).unwrap().to_bits(),
        0.25_f64.to_bits()
    );
    gram.factorize_t0(1, sqrt_f64).unwrap();
    let mut rhs = [0.25, -0.25];
    gram.solve_row_block_t0(&mut rhs, 1).unwrap();
    assert!((rhs[0] - 1.0).abs() <= 1e-14, "{rhs:?}");
    assert!((rhs[1] + 1.0).abs() <= 1e-14, "{rhs:?}");

    for trace in [0.0, f64::INFINITY, f64::NAN] {
        let mut gram = PackedTileCholesky::new_zeroed(1);
        gram.tile_mut(0, 0)[0] = trace;
        assert!(matches!(
            gram.apply_relative_damping_t0(0.0625),
            Err(CholeskyError::InvalidDamping { .. })
        ));
        assert_eq!(gram.tile(0, 0)[0].to_bits(), trace.to_bits());
    }
}
