#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Post-land probe, nested session, and export boundaries for the MLA/KDA spine.

use crate::TELEMETRY_LOCK;
use crate::mla_and_kda_fixtures::{
    build_deepseek2_gguf, build_glm5next_gguf, build_kimi_linear_gguf, exact_logits_bits,
    write_stub_safetensors_dir,
};
use crate::tmp_path::TmpPath;
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::gguf::Gguf;
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::report::collect_patched_tensors;
use rustymetal::wsp::{
    ColumnTarget, EditOp, WeightEditSession, detach_mapped_float_wsp_targets, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Error, safetensors};

fn assert_probe_rows(full: &Array, selected: &Array, positions: &[usize]) {
    let mut shape = full.shape().to_vec();
    let row_width: usize = shape[1..].iter().product();
    shape[0] = positions.len();
    assert_eq!(selected.shape(), shape.as_slice());
    let full_bits = full.to_bits().unwrap();
    let selected_bits = selected.to_bits().unwrap();
    for (row, &position) in positions.iter().enumerate() {
        assert_eq!(
            selected_bits[row * row_width..(row + 1) * row_width],
            full_bits[position * row_width..(position + 1) * row_width],
            "probe row {row} must match token position {position}"
        );
    }
}

#[test]
fn spine_probes_preserve_sparse_rows_and_repeated_layer_order() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-spine-probe-boundaries", "work");
    let tokens = [3, 11, 5, 19, 7];
    let positions = [0, 2];
    for (arch, bytes, last_layer) in [
        ("deepseek2", build_deepseek2_gguf(0xD502), 1),
        ("glm5", build_glm5next_gguf(0x6153, "kda_out.weight"), 3),
        ("kimi", build_kimi_linear_gguf(0x4B4C), 1),
    ] {
        let path = work.join(format!("{arch}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        let model = Gguf::open(&path, Device::Cpu)
            .unwrap()
            .load_model()
            .unwrap();
        let layers = [last_layer, 0, last_layer];
        let full_o = model
            .attention_o_inputs_at(&tokens, &[0, last_layer], None, 4)
            .unwrap();
        let selected_o = model
            .attention_o_inputs_at(&tokens, &layers, Some(&positions), 1)
            .unwrap();
        let full_mlp = model
            .mlp_activations_at(&tokens, &[0, last_layer], None, 4)
            .unwrap();
        let selected_mlp = model
            .mlp_activations_at(&tokens, &layers, Some(&positions), 1)
            .unwrap();
        assert_eq!(selected_o.len(), layers.len(), "{arch}: o-input tap count");
        assert_eq!(selected_mlp.len(), layers.len(), "{arch}: MLP tap count");
        for (index, layer) in layers.into_iter().enumerate() {
            let full_index = usize::from(layer == last_layer);
            let full = full_o[full_index].as_ref().unwrap();
            let selected = selected_o[index].as_ref().unwrap();
            assert_eq!(selected.layer, layer, "{arch}: o-input tap order");
            assert_eq!(
                (selected.num_heads, selected.head_dim),
                (full.num_heads, full.head_dim)
            );
            assert_probe_rows(&full.o_input, &selected.o_input, &positions);
            assert_eq!(selected_mlp[index].layer, layer, "{arch}: MLP tap order");
            match (&full_mlp[full_index].kind, &selected_mlp[index].kind) {
                (
                    MlpActivationKind::Dense { act: full },
                    MlpActivationKind::Dense { act: selected },
                ) => {
                    assert_eq!(layer, 0, "{arch}: dense tap layer");
                    assert_probe_rows(full, selected, &positions);
                }
                (
                    MlpActivationKind::Moe {
                        idx,
                        weights,
                        expert_act,
                        shared_act: Some(shared),
                        ..
                    },
                    MlpActivationKind::Moe {
                        idx: selected_idx,
                        weights: selected_weights,
                        expert_act: selected_expert,
                        shared_act: Some(selected_shared),
                        ..
                    },
                ) => {
                    assert_eq!(layer, last_layer, "{arch}: MoE tap layer");
                    assert_probe_rows(idx, selected_idx, &positions);
                    assert_probe_rows(weights, selected_weights, &positions);
                    assert_probe_rows(expert_act, selected_expert, &positions);
                    assert_probe_rows(shared, selected_shared, &positions);
                }
                _ => panic!("{arch}: unexpected MLP tap payload at layer {layer}"),
            }
        }

        if arch == "glm5" {
            let err = model
                .attention_weights_at(&tokens, &layers, &positions, 1)
                .err()
                .unwrap();
            assert!(matches!(err, Error::Unsupported(msg) if msg.contains("sparse DSA indexer")));
            continue;
        }
        let full = model
            .attention_weights_at(&tokens, &[last_layer], &[0, 1, 2], 4)
            .unwrap();
        let selected = model
            .attention_weights_at(&tokens, &layers, &positions, 1)
            .unwrap();
        assert_eq!(selected.len(), layers.len(), "{arch}: attention tap count");
        if arch == "kimi" {
            assert!(
                selected[1].is_none(),
                "Kimi KDA layer must yield no attention weights"
            );
        }
        let full = full[0].as_ref().unwrap().weights.to_bits().unwrap();
        for index in [0, 2] {
            let tap = selected[index].as_ref().unwrap();
            assert_eq!(
                (tap.layer, tap.key_offset),
                (last_layer, 0),
                "{arch}: attention metadata"
            );
            assert_eq!(
                tap.weights.shape(),
                &[4, 2, 3],
                "{arch}: cropped key extent"
            );
            let bits = tap.weights.to_bits().unwrap();
            for head in 0..4 {
                assert_eq!(&bits[head * 6..head * 6 + 3], &[1.0_f32.to_bits(), 0, 0]);
                assert_eq!(
                    &bits[head * 6 + 3..head * 6 + 6],
                    &full[head * 9 + 6..head * 9 + 9]
                );
            }
        }
    }
}

#[test]
fn spine_nested_commit_rollback_exports_only_surviving_columns() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-spine-export-boundaries", "work");
    let untouched_gguf = "blk.0.ffn_down.weight";
    let untouched_st = "model.layers.0.mlp.down_proj.weight";
    for (arch, bytes, target, gguf_name, st_name) in [
        (
            "deepseek2",
            build_deepseek2_gguf(0xD502),
            ColumnTarget::AttnOut,
            "blk.0.attn_output.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ),
        (
            "glm5",
            build_glm5next_gguf(0x6153, "ssm_out.weight"),
            ColumnTarget::LinearAttnOut,
            "blk.0.ssm_out.weight",
            "model.layers.0.linear_attn.o_proj.weight",
        ),
        (
            "kimi",
            build_kimi_linear_gguf(0x4B4C),
            ColumnTarget::LinearAttnOut,
            "blk.0.attn_output.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ),
    ] {
        let path = work.join(format!("{arch}.gguf"));
        std::fs::write(&path, &bytes).unwrap();
        let base = Gguf::open(&path, Device::Cpu).unwrap();
        let mut model = base.load_model().unwrap();
        detach_mapped_float_wsp_targets(&mut model).unwrap();
        let original = base.array(gguf_name).unwrap();
        let untouched = base.array(untouched_gguf).unwrap();
        let untouched_bits = untouched.to_bits().unwrap();
        let width = original.shape()[1];
        let op = |target, cols, scale| EditOp::ScaleColumns {
            layer: 0,
            target,
            cols,
            scale,
        };
        let mut sess = WeightEditSession::new(&model).unwrap();
        sess.apply(&mut model, &op(target, vec![width - 1], 0.5))
            .unwrap();
        sess.apply(&mut model, &op(target, vec![width - 1], 0.5))
            .unwrap();
        let digest = sess.ops_digest();
        let surviving_logits = exact_logits_bits(&model, &[3, 11, 5]);
        sess.snapshot();
        sess.apply(&mut model, &op(target, vec![width - 1], 2.0))
            .unwrap();
        sess.snapshot();
        sess.apply(&mut model, &op(target, vec![0, width - 1], 4.0))
            .unwrap();
        sess.apply(&mut model, &op(ColumnTarget::DenseMlp, vec![0], 0.5))
            .unwrap();
        let epoch = model.wsp_edit_epoch();
        assert!(
            matches!(
                sess.apply(&mut model, &op(target, vec![0, width], 0.5)),
                Err(Error::InvalidArgument(msg)) if msg.contains("out of range")
            ),
            "{arch}: first out-of-range column must refuse the whole op"
        );
        assert_eq!(
            model.wsp_edit_epoch(),
            epoch,
            "{arch}: rejected edit advanced epoch"
        );
        assert_eq!(
            sess.edit_count(),
            5,
            "{arch}: rejected edit changed the log"
        );
        assert!(sess.commit());
        assert_eq!(sess.open_snapshots(), 1);
        assert!(sess.rollback(&mut model).unwrap());
        assert!(!sess.rollback(&mut model).unwrap());
        assert_eq!(sess.edit_count(), 2);
        assert_eq!(sess.unique_weights_edited(), original.shape()[0] as u64);
        assert_eq!(sess.ops_digest(), digest);
        assert_eq!(model.wsp_patch_digest(), Some(digest));
        assert_eq!(
            exact_logits_bits(&model, &[3, 11, 5]),
            surviving_logits,
            "{arch}: rollback logits"
        );

        let expected: Vec<u32> = original
            .to_vec()
            .unwrap()
            .chunks_exact(width)
            .flat_map(|row| {
                row.iter().enumerate().map(|(col, &value)| {
                    if col == width - 1 {
                        (value * 0.25).to_bits()
                    } else {
                        value.to_bits()
                    }
                })
            })
            .collect();
        let out = work.join(format!("{arch}-patched.gguf"));
        assert_eq!(
            save_patched_gguf_cow(&path, &out, &model, &sess)
                .unwrap()
                .tensors_patched,
            1
        );
        let patched = Gguf::open(&out, Device::Cpu).unwrap();
        assert_eq!(
            patched.array(gguf_name).unwrap().to_bits().unwrap(),
            expected,
            "{arch}: GGUF target"
        );
        assert_eq!(
            patched.array(untouched_gguf).unwrap().to_bits().unwrap(),
            untouched_bits,
            "{arch}: rolled-back GGUF tensor"
        );
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "{arch}: base GGUF bytes"
        );

        let src = work.join(format!("{arch}-st-src"));
        let dst = work.join(format!("{arch}-st-out"));
        write_stub_safetensors_dir(&src, &[(st_name, &original), (untouched_st, &untouched)]);
        let src_bytes = std::fs::read(src.join("model.safetensors")).unwrap();
        let patches = collect_patched_tensors(&model, &src, &sess).unwrap();
        assert_eq!(
            patches.len(),
            1,
            "{arch}: repeated edits must produce one patch"
        );
        assert_eq!(patches[0].name, st_name);
        save_patched_safetensors(&src, &dst, &patches, &PatchOpts::default()).unwrap();
        let patched =
            safetensors::SafeTensors::open(dst.join("model.safetensors"), Device::Cpu).unwrap();
        assert_eq!(
            patched.get(st_name).unwrap().to_bits().unwrap(),
            expected,
            "{arch}: SafeTensors target"
        );
        assert_eq!(
            patched.get(untouched_st).unwrap().to_bits().unwrap(),
            untouched_bits,
            "{arch}: rolled-back SafeTensors tensor"
        );
        assert_eq!(
            std::fs::read(src.join("model.safetensors")).unwrap(),
            src_bytes,
            "{arch}: base SafeTensors bytes"
        );
    }
}
