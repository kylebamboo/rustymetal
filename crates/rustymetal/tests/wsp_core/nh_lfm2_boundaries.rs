//! Refusal and rollback boundaries for Nemotron-H and the split LFM2 spine.

use crate::nh_mamba2_lfm2_fixtures::{
    LFM2_OFFLOAD_ERR, NH_ROUTED_ERR, attach_w0_identity, exact_logits_bits, push_f32, write_gguf,
    write_lfm2_moe_gguf, write_nh_gguf,
};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{Gguf, GgufLoadOptions, Value};
use rustymetal::nn::LlamaModel;
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::steer::AttentionOInputTap;
use rustymetal::wsp::report::replay_edits_json;
use rustymetal::wsp::{
    ColumnTarget, CovBuildConfig, CovTargetMode, EditOp, ExpertTarget, TensorTarget,
    WeightEditSession, build_cov_cache, mean_attention_o_input_t0, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Error, Result};
use std::fs;
use std::path::Path;

const TOKENS: [u32; 4] = [2, 9, 5, 14];

fn fixtures(root: &Path) -> [(std::path::PathBuf, usize, usize); 2] {
    let nh = root.join("nh.gguf");
    let lfm = root.join("lfm.gguf");
    write_nh_gguf(&nh, "MAF", false, false, 0x74A1, None);
    write_lfm2_moe_gguf(&lfm, 0x74A2);
    // Each triple contains the file, the first invalid logical layer, and its attention layer.
    [(nh, 3, 1), (lfm, 4, 2)]
}

fn load(path: &Path) -> LlamaModel {
    Gguf::open(path, Device::Cpu).unwrap().load_model().unwrap()
}

fn refusal<T>(result: Result<T>, diagnostic: &str) {
    let err = result.err().expect("invalid WSP input was accepted");
    assert!(
        matches!(
            &err,
            Error::InvalidArgument(_) | Error::Format(_) | Error::Unsupported(_)
        ) && err.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {err:?}",
    );
}

#[test]
fn spine_probe_bounds_use_logical_layers_and_strict_token_axes() {
    let root = TmpPath::dir("nh-lfm2-probe-bounds", "models");
    for (path, layer_count, attn) in fixtures(&root) {
        let model = load(&path);
        let mlp = layer_count - 1;
        let bad = format!("layer {layer_count} out of range for model with {layer_count} layers");
        refusal(model.hidden_states_at(&TOKENS, &[0, layer_count]), &bad);
        refusal(model.hidden_states_at_exact(&TOKENS, &[layer_count]), &bad);
        refusal(
            model.attention_weights_at(&TOKENS, &[attn, layer_count], &[0], 1),
            &bad,
        );
        refusal(
            model.attention_o_inputs_at(&TOKENS, &[0, layer_count], None, 1),
            &bad,
        );
        refusal(
            model.mlp_activations_at(&TOKENS, &[mlp, layer_count], None, 1),
            &bad,
        );
        for (positions, diagnostic) in [
            (&[][..], "must be non-empty"),
            (&[1, 1][..], "strictly increasing without duplicates"),
            (&[2, 0][..], "strictly increasing without duplicates"),
            (&[TOKENS.len()][..], "out of range for 4 tokens"),
        ] {
            refusal(
                model.attention_weights_at(&TOKENS, &[attn], positions, 1),
                diagnostic,
            );
            refusal(
                model.attention_o_inputs_at(&TOKENS, &[attn], Some(positions), 1),
                diagnostic,
            );
            refusal(
                model.mlp_activations_at(&TOKENS, &[mlp], Some(positions), 1),
                diagnostic,
            );
        }
        refusal(
            model.attention_weights_at(&TOKENS, &[attn], &[0], 0),
            "max_layers_per_pass must be >= 1",
        );
        refusal(
            model.mlp_activations_at(&[], &[mlp], None, 1),
            "needs at least one token",
        );
        assert!(
            model
                .attention_o_inputs_at(&TOKENS, &[], None, 1)
                .unwrap()
                .is_empty()
        );

        let taps = model
            .attention_weights_at(&TOKENS, &[attn, 0, attn], &[0, 3], 1)
            .unwrap();
        assert!(taps[1].is_none());
        let a = taps[0].as_ref().unwrap();
        let b = taps[2].as_ref().unwrap();
        assert_eq!(
            (a.layer, a.key_offset, a.weights.shape()),
            (attn, 0, &[4, 2, 4][..])
        );
        assert_eq!(a.weights.to_bits().unwrap(), b.weights.to_bits().unwrap());
        let words = a.weights.to_bits().unwrap();
        let (heads, remainder) = words.as_chunks::<8>();
        assert!(remainder.is_empty());
        for first_query in heads {
            assert_eq!(&first_query[..4], &[1.0_f32.to_bits(), 0, 0, 0]);
        }
    }
}

#[test]
fn attention_probe_reduction_checks_tap_shape_and_nonfinite_rows() {
    let root = TmpPath::dir("nh-lfm2-probe-reduction", "models");
    for (path, _, attn) in fixtures(&root) {
        let model = load(&path);
        let tap = model
            .attention_o_inputs_at(&TOKENS, &[attn], Some(&[0, 3]), 1)
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        let w = tap.num_heads * tap.head_dim;
        assert_eq!(tap.o_input.shape(), &[2, w]);
        let data = tap.o_input.to_vec().unwrap();
        let expected: Vec<f64> = (0..w)
            .map(|i| (f64::from(data[i]) + f64::from(data[w + i])) * 0.5)
            .collect();
        assert_eq!(mean_attention_o_input_t0(&tap).unwrap(), expected);
        refusal(
            mean_attention_o_input_t0(&AttentionOInputTap {
                o_input: tap.o_input.try_reshape(&[w * 2]).unwrap(),
                ..tap.clone()
            }),
            "expected 2-D",
        );
        refusal(
            mean_attention_o_input_t0(&AttentionOInputTap {
                num_heads: tap.num_heads + 1,
                ..tap.clone()
            }),
            "incompatible with num_heads",
        );
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = data.clone();
            values[w] = poison;
            refusal(
                mean_attention_o_input_t0(&AttentionOInputTap {
                    o_input: Array::from_slice(&values, &[2, w], Device::Cpu).unwrap(),
                    ..tap.clone()
                }),
                "non-finite activation at token 1",
            );
        }
    }
}

#[test]
fn rejected_spine_edits_preserve_logits_epoch_and_session() {
    let root = TmpPath::dir("nh-lfm2-edit-bounds", "models");
    for (path, layer_count, attn) in fixtures(&root) {
        let mut model = load(&path);
        let mut session = WeightEditSession::new(&model).unwrap();
        let epoch = model.wsp_edit_epoch();
        let before = exact_logits_bits(&model, &TOKENS);
        let target = ColumnTarget::LinearAttnOut;
        let edits = [
            (
                EditOp::ScaleColumns {
                    layer: layer_count,
                    target,
                    cols: vec![0],
                    scale: 0.5,
                },
                "out of range",
            ),
            (
                EditOp::ScaleColumns {
                    layer: 0,
                    target,
                    cols: vec![32],
                    scale: 0.5,
                },
                "column 32 out of range",
            ),
            (
                EditOp::ScaleColumns {
                    layer: 0,
                    target,
                    cols: vec![0, 0],
                    scale: 0.5,
                },
                "duplicate column index 0",
            ),
            (
                EditOp::ScaleColumns {
                    layer: 0,
                    target,
                    cols: vec![0],
                    scale: f32::INFINITY,
                },
                "scale must be finite",
            ),
            (
                EditOp::ScaleAttentionHead {
                    layer: attn,
                    head: 4,
                    scale: 0.5,
                },
                "head 4 out of range",
            ),
            (
                EditOp::AddRank1 {
                    layer: 0,
                    target,
                    cols: vec![0],
                    u_f32: vec![0.25; 31],
                    v_f32: vec![1.0],
                    alpha: 0.5,
                },
                "u_f32 len 31 != rows 32",
            ),
            (
                EditOp::AddRank1 {
                    layer: 0,
                    target,
                    cols: vec![0],
                    u_f32: vec![0.25; 32],
                    v_f32: vec![f32::NAN],
                    alpha: 0.5,
                },
                "must be finite",
            ),
        ];
        session.snapshot();
        for (op, diagnostic) in edits {
            refusal(session.apply(&mut model, &op), diagnostic);
            assert_eq!(session.edit_count(), 0);
            assert_eq!(session.unique_weights_edited(), 0);
            assert_eq!(model.wsp_edit_epoch(), epoch);
            assert_eq!(exact_logits_bits(&model, &TOKENS), before);
        }
        session.set_allow_routed_experts(true);
        let routed = EditOp::ScaleExpertColumns {
            layer: layer_count - 1,
            target: ExpertTarget::MoeDown,
            expert: 4,
            cols: vec![0],
            scale: 0.5,
        };
        let diagnostic = if layer_count == 4 {
            "expert 4 out of range"
        } else {
            NH_ROUTED_ERR
        };
        refusal(session.apply(&mut model, &routed), diagnostic);
        session
            .apply(
                &mut model,
                &EditOp::ScaleColumns {
                    layer: 0,
                    target,
                    cols: vec![0, 31],
                    scale: 0.5,
                },
            )
            .unwrap();
        assert_eq!(session.edit_count(), 1);
        assert_eq!(session.unique_weights_edited(), 64);
        assert_ne!(exact_logits_bits(&model, &TOKENS), before);
        assert!(session.rollback(&mut model).unwrap());
        assert_eq!(exact_logits_bits(&model, &TOKENS), before);
    }
}

#[test]
fn replay_rejects_bad_targets_and_rolls_back_valid_prefix_on_bad_payloads() {
    let root = TmpPath::dir("nh-lfm2-replay-bounds", "models");
    for (path, layer_count, _) in fixtures(&root) {
        let mut model = load(&path);
        let before = exact_logits_bits(&model, &TOKENS);
        let prefix = r#"{"op_kind":"scale_columns","target_kind":"linear_attn_out","layer":0,"cols":[0],"scale_bits":1056964608}"#;
        let document =
            |suffix: &str| format!(r#"{{"schema_version":2,"ops":[{prefix},{suffix}]}}"#);
        let invalid_target = prefix.replace(r#""layer":0"#, &format!(r#""layer":{layer_count}"#));
        let bad_bit_pattern = prefix.replace("1056964608", "4294967296");
        let nan_scale = prefix.replace("1056964608", "2143289344");
        let bad_col = prefix.replace("[0]", "[32]");
        for (suffix, diagnostic) in [
            (invalid_target, "ops[1]: target"),
            (bad_bit_pattern, "scale_bits"),
            (nan_scale, "scale must be finite"),
            (bad_col, "column 32 out of range"),
        ] {
            refusal(
                replay_edits_json(&mut model, None, &document(&suffix)),
                diagnostic,
            );
            assert_eq!(exact_logits_bits(&model, &TOKENS), before);
        }
        refusal(
            replay_edits_json(&mut model, None, r#"{"schema_version":2,"ops":["#),
            "unexpected end of input",
        );
        let good = format!(r#"{{"schema_version":2,"ops":[{prefix}]}}"#);
        assert_eq!(
            replay_edits_json(&mut model, None, &good)
                .unwrap()
                .edit_count(),
            1
        );
        assert_ne!(exact_logits_bits(&model, &TOKENS), before);
    }
}

#[test]
fn cow_export_validates_recurrent_tensor_before_replacing_destination() {
    let root = TmpPath::dir("nh-lfm2-cow-bounds", "models");
    for ((base, _, _), (arch, name)) in fixtures(&root).into_iter().zip([
        ("nemotron_h", "blk.0.ssm_out.weight"),
        ("lfm2moe", "blk.0.shortconv.out_proj.weight"),
    ]) {
        let mut model = load(&base);
        let mut session = WeightEditSession::new(&model).unwrap();
        session
            .apply(
                &mut model,
                &EditOp::ScaleColumns {
                    layer: 0,
                    target: ColumnTarget::LinearAttnOut,
                    cols: vec![31],
                    scale: 0.0,
                },
            )
            .unwrap();
        let sentinel = b"existing destination";
        let destination = root.join("out.gguf");
        fs::write(&destination, sentinel).unwrap();
        let bad = root.join("bad.gguf");
        let fallback = || vec![("general.architecture".into(), Value::String(arch.into()))];
        let before_files = || fs::read_dir(&*root).unwrap().count();

        fs::write(&bad, b"GGUF\x03").unwrap();
        let count = before_files();
        refusal(
            save_patched_gguf_cow(&bad, &destination, &model, &session),
            "version: needs 4 bytes",
        );
        assert_eq!(fs::read(&destination).unwrap(), sentinel);
        for (tensor, shape, diagnostic) in [
            ("blk.0.unrelated.weight", &[32, 32][..], "not found in GGUF"),
            (name, &[16, 64][..], "!= weight shape"),
        ] {
            let mut entries = Vec::new();
            push_f32(&mut entries, tensor, shape, &vec![1.0; 1024]);
            write_gguf(&bad, &fallback(), &entries);
            refusal(
                save_patched_gguf_cow(&bad, &destination, &model, &session),
                diagnostic,
            );
            assert_eq!(fs::read(&destination).unwrap(), sentinel);
            assert_eq!(before_files(), count);
        }
        let base_bytes = fs::read(&base).unwrap();
        refusal(
            save_patched_gguf_cow(&base, &base, &model, &session),
            "refusing in-place overwrite",
        );
        assert_eq!(fs::read(&base).unwrap(), base_bytes);
        assert_eq!(
            save_patched_gguf_cow(&base, &destination, &model, &session)
                .unwrap()
                .tensors_patched,
            1
        );
        assert_eq!(fs::read(&base).unwrap(), base_bytes);
        assert_eq!(
            exact_logits_bits(&load(&destination), &TOKENS),
            exact_logits_bits(&model, &TOKENS)
        );
    }
}

#[test]
fn spine_mgs_and_cov_refuse_degenerate_inputs_without_committing() {
    let root = TmpPath::dir("nh-lfm2-cov-bounds", "models");
    for (path, layer_count, _) in fixtures(&root) {
        let mut model = attach_w0_identity(&root, &format!("layers-{layer_count}"), load(&path));
        let mut session = WeightEditSession::new(&model).unwrap();
        let layer = if layer_count == 3 { 2 } else { 1 };
        let target = TensorTarget::AttnOut;
        let mut axis = [0.0_f64; 32];
        axis[0] = 1.0;
        let mut ortho = [0.0_f64; 32];
        ortho[1] = 1.0;

        refusal(
            session.commit_direction(layer, target, &[0.0; 32]),
            "direction must be finite and non-zero",
        );
        refusal(
            session.commit_direction(layer, target, &[f64::NAN; 32]),
            "direction must be finite and non-zero",
        );
        session.snapshot();
        assert_eq!(
            session.commit_direction(layer, target, &axis).unwrap(),
            axis
        );
        refusal(
            session.commit_direction(layer, target, &axis.map(|x| -x)),
            "collinear with basis",
        );
        refusal(
            session.project_candidate(layer, target, &[1.0; 31]),
            "length",
        );
        assert_eq!(
            session.project_candidate(layer, target, &ortho).unwrap(),
            ortho
        );
        assert!(session.rollback(&mut model).unwrap());
        assert_eq!(
            session.project_candidate(layer, target, &axis).unwrap(),
            axis
        );
        let out = root.join("cov.cache");
        let sentinel = b"existing covariance";
        fs::write(&out, sentinel).unwrap();
        let config = |layers| CovBuildConfig {
            target_mode: CovTargetMode::Dense,
            layers: Some(layers),
            skip_preflight: true,
            ..Default::default()
        };
        for (tokens, layers, diagnostic) in [
            (&[][..], vec![layer], "corpus produced 0 tokens"),
            (&TOKENS[..], vec![], "--layers must be non-empty"),
            (&TOKENS[..], vec![layer_count], "out of range"),
            (&TOKENS[..], vec![0], "no MLP/MoE sublayer"),
        ] {
            refusal(
                build_cov_cache(&model, tokens, None, &out, &[], &config(layers)),
                diagnostic,
            );
            assert_eq!(fs::read(&out).unwrap(), sentinel);
        }
        let report = build_cov_cache(
            &model,
            &TOKENS,
            None,
            &out,
            &[],
            &config(vec![layer, layer]),
        )
        .unwrap();
        assert_eq!(report.header.entries.len(), 1);
        assert_ne!(fs::read(&out).unwrap(), sentinel);
    }
}

#[test]
fn nonfinite_nemotron_cov_and_offloaded_lfm2_experts_refuse_output() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("nh-lfm2-cov-guards", "models");
    let poison = root.join("poison.gguf");
    write_nh_gguf(
        &poison,
        "MAF",
        false,
        false,
        0x74A3,
        Some((5, f32::INFINITY)),
    );
    let model = attach_w0_identity(&root, "poison", load(&poison));
    let out = root.join("bad.cov");
    let config = CovBuildConfig {
        layers: Some(vec![2]),
        skip_preflight: true,
        ..Default::default()
    };
    refusal(
        build_cov_cache(&model, &TOKENS, None, &out, &[], &config),
        "non-finite value",
    );
    assert!(!out.exists());

    let path = root.join("offloaded.gguf");
    write_lfm2_moe_gguf(&path, 0x74A4);
    let model = Gguf::open(&path, Device::Gpu)
        .unwrap()
        .load_model_with_offload(
            GgufLoadOptions::default(),
            &OffloadOptions {
                mode: OffloadMode::Layer,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        model
            .attention_o_inputs_at(&TOKENS, &[2], Some(&[0]), 1)
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .o_input
            .shape(),
        &[1, 32]
    );
    refusal(
        model.mlp_activations_at(&TOKENS, &[1, 3], Some(&[0]), 1),
        LFM2_OFFLOAD_ERR,
    );
}
