//! Encoder WSP transaction and single-file export boundaries.

use crate::host::temp_dir;
use crate::wsp_encoders::{
    write_bert_dir, write_gemma_encoder_fixture, write_t5_gguf_fixture_typed,
};
use rustymetal::encoder::EncoderModel;
use rustymetal::gguf::{GgmlType, Value, parse_header};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{EncoderWspModel, EncoderWspTargetKind, Linear};
use rustymetal::wsp::encoder::encoder_export::save_patched_encoder_gguf_cow_with_hook;
use rustymetal::wsp::{
    ColumnTarget, EditOp, EncoderEditSession, detach_mapped_float_encoder_targets,
    save_patched_encoder_gguf_cow,
};
use rustymetal::{Array, Device, Error};
use std::path::Path;

fn target_weight(model: &EncoderModel, kind: EncoderWspTargetKind) -> &Array {
    let (Linear::Dense { w, .. }, _) = model.wsp_target_linear(0, kind).unwrap() else {
        panic!("fixture target must be dense");
    };
    w
}

fn write_with_metadata(path: &Path, base: &[u8], extra: &[(&str, Value)]) {
    let header = parse_header(base).unwrap();
    let mut metadata = header.metadata;
    metadata.extend(
        extra
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone())),
    );
    let specs = header
        .tensors
        .iter()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
        })
        .collect();
    let mut writer =
        GgufWriter::new(std::fs::File::create(path).unwrap(), &metadata, specs).unwrap();
    for tensor in header.tensors {
        let start = header.data_start + tensor.offset;
        writer
            .write_tensor(&base[start..start + tensor.nbytes])
            .unwrap();
    }
    writer.finish().unwrap();
}

fn scale_columns(target: ColumnTarget, cols: Vec<usize>, scale: f32) -> EditOp {
    EditOp::ScaleColumns {
        layer: 0,
        target,
        cols,
        scale,
    }
}

#[test]
fn encoder_nested_slice_commit_restores_parent_columns_and_exports_surviving_edits() {
    let dir = temp_dir("wsp-enc-nested");
    let gemma = write_gemma_encoder_fixture(&dir, 2, 2);
    let t5 = write_t5_gguf_fixture_typed(&dir, true, GgmlType::F32);
    let single_shard = dir.join("t5-single-shard.gguf");
    write_with_metadata(
        &single_shard,
        &std::fs::read(t5).unwrap(),
        &[("split.count", Value::U16(1)), ("split.no", Value::U16(0))],
    );
    for (label, source, tensor_name) in [
        ("gemma", gemma, "blk.0.attn_output.weight"),
        ("t5", single_shard, "enc.blk.0.attn_o.weight"),
    ] {
        let base = std::fs::read(&source).unwrap();
        let mut model = EncoderModel::load(&source, Device::Cpu).unwrap();
        detach_mapped_float_encoder_targets(&mut model).unwrap();
        let provenance = model.wsp_gguf_provenance();
        assert!(provenance.is_some());
        let attn = EncoderWspTargetKind::AttnOut;
        let ffn = EncoderWspTargetKind::DenseMlp;
        let [rows, width] = target_weight(&model, attn).shape() else {
            panic!("expected a matrix");
        };
        let (rows, width) = (*rows, *width);
        let original = target_weight(&model, attn).to_bits().unwrap();
        let ffn_original = target_weight(&model, ffn).to_bits().unwrap();
        let mut session = EncoderEditSession::new(&model).unwrap();
        let permanent = scale_columns(ColumnTarget::AttnOut, vec![width - 1], 0.5);
        for _ in 0..2 {
            session.apply(&mut model, &permanent).unwrap();
        }
        let log = session.applied_edits().to_vec();
        let tokens = [1, 3, 5, 7];
        let surviving_forward = model.forward(&tokens).unwrap().to_bits().unwrap();

        session.snapshot();
        let outer = scale_columns(ColumnTarget::AttnOut, vec![0, width - 1], 2.0);
        session.apply(&mut model, &outer).unwrap();
        let outer_bits = target_weight(&model, attn).to_bits().unwrap();
        session.snapshot();
        let full_width = EditOp::AddLowRank {
            layer: 0,
            target: ColumnTarget::AttnOut,
            cols: None,
            rank: 1,
            u_f64: vec![0.25; rows],
            v_f64: vec![-0.5; width],
        };
        session.apply(&mut model, &full_width).unwrap();
        assert!(session.rollback(&mut model).unwrap());
        assert_eq!(
            target_weight(&model, attn).to_bits().unwrap(),
            outer_bits,
            "{label}: inner rollback"
        );
        assert_eq!(
            session.applied_ops(),
            &[permanent.clone(), permanent.clone(), outer]
        );
        assert_eq!(session.undo_slice_bytes(), 0);

        session.snapshot();
        session.apply(&mut model, &full_width).unwrap();
        session
            .apply(
                &mut model,
                &scale_columns(ColumnTarget::DenseMlp, vec![0], 0.5),
            )
            .unwrap();
        let inner_bits = target_weight(&model, attn).to_bits().unwrap();
        let ffn_edited = target_weight(&model, ffn).to_bits().unwrap();
        let inner_ops = session.applied_ops().to_vec();
        let inner_log = session.applied_edits().to_vec();
        let unique = session.unique_weights_edited();
        let undo = session.undo_slice_bytes();
        assert_eq!(undo, rows * width * size_of::<f32>());
        assert_ne!(inner_bits, outer_bits);
        assert_ne!(ffn_edited, ffn_original);
        let invalid = scale_columns(ColumnTarget::AttnOut, vec![0, width], 0.5);
        assert!(
            matches!(session.apply(&mut model, &invalid), Err(Error::InvalidArgument(msg)) if msg.contains("out of range"))
        );
        let unsupported = scale_columns(ColumnTarget::LinearAttnOut, vec![0], 0.5);
        assert!(
            matches!(session.apply(&mut model, &unsupported), Err(Error::Unsupported(msg)) if msg.contains("target LinearAttnOut is unsupported"))
        );
        if label == "gemma" {
            let project = EditOp::ProjectColumns {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: vec![width - 1],
                dir_f32: vec![1.0; rows],
                alpha: 0.5,
                norm_preserving: false,
            };
            let rank_one = EditOp::AddRank1 {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0],
                u_f32: vec![0.25; rows],
                v_f32: vec![0.5],
                alpha: 0.5,
            };
            assert!(
                matches!(session.apply(&mut model, &project), Err(Error::Unsupported(msg)) if msg.contains("RMSNorm Jacobian pullback"))
            );
            assert!(
                matches!(session.apply(&mut model, &rank_one), Err(Error::Unsupported(msg)) if msg.contains("AddRank1 on Gemma"))
            );
        }
        assert_eq!(target_weight(&model, attn).to_bits().unwrap(), inner_bits);
        assert_eq!(target_weight(&model, ffn).to_bits().unwrap(), ffn_edited);
        assert_eq!(session.applied_ops(), inner_ops);
        assert_eq!(session.applied_edits(), inner_log);
        assert_eq!(session.unique_weights_edited(), unique);
        assert_eq!(session.undo_slice_bytes(), undo);
        assert_eq!(session.open_snapshots(), 2);
        assert_eq!(model.wsp_gguf_provenance(), provenance);

        assert!(session.commit());
        assert_eq!(session.open_snapshots(), 1);
        assert!(session.rollback(&mut model).unwrap());
        assert!(!session.rollback(&mut model).unwrap());
        assert_eq!(session.applied_ops(), &[permanent.clone(), permanent]);
        assert_eq!(session.applied_edits(), log);
        assert_eq!(session.unique_weights_edited(), rows as u64);
        assert_eq!(session.undo_slice_bytes(), 0);
        assert_eq!(model.wsp_gguf_provenance(), provenance);
        assert_eq!(target_weight(&model, ffn).to_bits().unwrap(), ffn_original);
        assert_eq!(
            model.forward(&tokens).unwrap().to_bits().unwrap(),
            surviving_forward
        );

        let expected: Vec<u32> = original
            .iter()
            .enumerate()
            .map(|(i, &bits)| {
                if i % width == width - 1 {
                    (f32::from_bits(bits) * 0.25).to_bits()
                } else {
                    bits
                }
            })
            .collect();
        assert_eq!(target_weight(&model, attn).to_bits().unwrap(), expected);
        let header = parse_header(&base).unwrap();
        let tensor = header
            .tensors
            .iter()
            .find(|tensor| tensor.name == tensor_name)
            .unwrap();
        assert_eq!(tensor.ty, GgmlType::F32);
        let start = header.data_start + tensor.offset;
        let mut expected_file = base.clone();
        let (words, remainder) = expected_file[start..start + tensor.nbytes].as_chunks_mut::<4>();
        assert!(remainder.is_empty(), "{label}: unaligned F32 tensor span");
        assert_eq!(
            words.len(),
            expected.len(),
            "{label}: F32 tensor element count"
        );
        for (word, bits) in words.iter_mut().zip(expected) {
            *word = bits.to_le_bytes();
        }
        for fallback in [false, true] {
            let output = dir.join(format!("{label}-patched-{fallback}.gguf"));
            let summary = save_patched_encoder_gguf_cow_with_hook(
                &source, &output, &model, &session, fallback, None,
            )
            .unwrap();
            assert_eq!(summary.tensors_patched, 1);
            assert_eq!(
                std::fs::read(output).unwrap(),
                expected_file,
                "{label}: surviving edits only"
            );
            assert_eq!(
                std::fs::read(&source).unwrap(),
                base,
                "{label}: source bytes"
            );
        }
    }
}

#[test]
fn encoder_export_rejects_split_bounds_and_same_layout_wrong_provenance_before_staging() {
    let dir = temp_dir("wsp-enc-export-boundaries");
    let source = write_t5_gguf_fixture_typed(&dir, false, GgmlType::F32);
    let original = std::fs::read(&source).unwrap();
    let mut model = EncoderModel::load(&source, Device::Cpu).unwrap();
    detach_mapped_float_encoder_targets(&mut model).unwrap();
    let mut session = EncoderEditSession::new(&model).unwrap();
    session
        .apply(
            &mut model,
            &scale_columns(ColumnTarget::AttnOut, vec![0], 0.5),
        )
        .unwrap();
    let wrong_base = dir.join("different-metadata.gguf");
    write_with_metadata(
        &wrong_base,
        &original,
        &[("general.name", Value::String("different checkpoint".into()))],
    );

    let out = dir.join("existing-output.gguf");
    std::fs::write(&out, b"existing output").unwrap();
    let mut reached_staging = false;
    let mut hook = || {
        reached_staging = true;
        Ok(())
    };
    let err = save_patched_encoder_gguf_cow_with_hook(
        &wrong_base,
        &out,
        &model,
        &session,
        false,
        Some(&mut hook),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(msg) if msg.contains("header provenance does not match"))
    );
    for (label, count, index, expected) in [
        (
            "zero_count",
            Some(0),
            Value::U64(0),
            Error::Format("GGUF metadata: split.count must be positive".into()),
        ),
        (
            "index_at_count",
            Some(2),
            Value::U64(2),
            Error::Format("GGUF metadata: split.no 2 >= split.count 2".into()),
        ),
        (
            "last_shard",
            Some(2),
            Value::U64(1),
            Error::Unsupported(
                "save_patched_encoder_gguf_cow: multi-shard split GGUF (2 shards) is not supported"
                    .into(),
            ),
        ),
        (
            "max_index",
            Some(1),
            Value::U64(u64::MAX),
            Error::Format(format!(
                "GGUF metadata: split.no {} >= split.count 1",
                u64::MAX
            )),
        ),
        (
            "max_without_count",
            None,
            Value::U64(u64::MAX),
            Error::Unsupported(format!(
                "save_patched_encoder_gguf_cow: multi-shard split GGUF (split.no {}) is not supported",
                u64::MAX
            )),
        ),
        (
            "negative_index",
            Some(1),
            Value::I64(-1),
            Error::Format("GGUF metadata: split.no must be a non-negative integer, got i64".into()),
        ),
    ] {
        let candidate = dir.join(format!("{label}.gguf"));
        let mut metadata = vec![("split.no", index)];
        if let Some(count) = count {
            metadata.push(("split.count", Value::U64(count)));
        }
        write_with_metadata(&candidate, &original, &metadata);
        let before = std::fs::read(&candidate).unwrap();
        let err = save_patched_encoder_gguf_cow_with_hook(
            &candidate,
            &out,
            &model,
            &session,
            false,
            Some(&mut hook),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), expected.to_string(), "{label}");
        assert_eq!(
            std::fs::read(&candidate).unwrap(),
            before,
            "{label}: source bytes"
        );
        assert_eq!(
            std::fs::read(&out).unwrap(),
            b"existing output",
            "{label}: destination bytes"
        );
    }
    assert!(
        !reached_staging,
        "header refusals must occur before staging"
    );
    let alias = dir.join("hard-link.gguf");
    std::fs::hard_link(&source, &alias).unwrap();
    let err = save_patched_encoder_gguf_cow(&source, &alias, &model, &session).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(msg) if msg.contains("refusing in-place overwrite"))
    );
    assert_eq!(std::fs::read(alias).unwrap(), original);
    assert_eq!(std::fs::read(source).unwrap(), original);
}

#[test]
fn encoder_session_apply_rollback_and_export_refuse_bert_before_mutation() {
    let dir = temp_dir("wsp-enc-bert-session");
    let base = write_t5_gguf_fixture_typed(&dir, false, GgmlType::F32);
    let mut t5 = EncoderModel::load(&base, Device::Cpu).unwrap();
    detach_mapped_float_encoder_targets(&mut t5).unwrap();
    let mut session = EncoderEditSession::new(&t5).unwrap();
    session.snapshot();
    let edit = scale_columns(ColumnTarget::AttnOut, vec![0], 0.5);
    session.apply(&mut t5, &edit).unwrap();
    let edited = target_weight(&t5, EncoderWspTargetKind::AttnOut)
        .to_bits()
        .unwrap();

    let bert_dir = dir.join("bert");
    std::fs::create_dir(&bert_dir).unwrap();
    write_bert_dir(&bert_dir, "bert");
    let mut bert = EncoderModel::load(&bert_dir, Device::Cpu).unwrap();
    let tokens = [1, 3, 5, 7];
    let before = bert.forward(&tokens).unwrap().to_bits().unwrap();
    let out = dir.join("bert-out.gguf");
    for error in [
        session.apply(&mut bert, &edit).unwrap_err(),
        session.rollback(&mut bert).unwrap_err(),
        save_patched_encoder_gguf_cow(&base, &out, &bert, &session).unwrap_err(),
    ] {
        assert!(
            matches!(error, Error::Unsupported(msg) if msg.contains("post-LayerNorm encoder (bert)"))
        );
    }
    assert!(!out.exists());
    assert_eq!(bert.forward(&tokens).unwrap().to_bits().unwrap(), before);
    assert_eq!(session.applied_ops(), &[edit]);
    assert_eq!(session.open_snapshots(), 1);
    assert_eq!(
        target_weight(&t5, EncoderWspTargetKind::AttnOut)
            .to_bits()
            .unwrap(),
        edited
    );
    assert!(session.rollback(&mut t5).unwrap());
    assert_eq!(session.edit_count(), 0);
}
