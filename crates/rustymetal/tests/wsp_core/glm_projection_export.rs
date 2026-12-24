use crate::tmp_path::TmpPath;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::wsp::edit_bundle::{
    ExportEditsOpts, ExportFormat, export_edits_to_adapter, parse_edit_bundle_safetensors,
};
use rustymetal::{Array, Device, Error, safetensors};
use std::fs;
use std::path::Path;

const WEIGHT: [f32; 4] = [0.5, 0.25, 0.75, 1.0];
// The layer 0 scale yields a valid delta before the exporter reaches the layer 1 pullback.
const EDITS: &str = r#"{
    "schema_version": 2,
    "ops": [
        {"op_kind":"scale_columns","target_kind":"dense_mlp","layer":0,
         "cols":[0],"scale_bits":1056964608},
        {"op_kind":"project_columns","target_kind":"dense_mlp","layer":1,
         "cols":[1],"dir_f32_bits":[1065353216,0],"alpha_bits":1065353216,
         "norm_preserving":false}
    ]
}"#;

fn assert_refuses_without_writing(base: &Path, edits: &Path, out: &Path, arch: &str) {
    fs::create_dir(out).unwrap();
    let expected = format!(
        "wsp export: ProjectColumns pullback is unsupported on multistream GLM checkpoint (layer 1, arch {arch:?}); export precomputed AddLowRank factors instead"
    );
    let mut outputs = Vec::new();
    for format in [
        ExportFormat::Peft,
        ExportFormat::GgufLora,
        ExportFormat::EditSafetensors,
    ] {
        let path = out.join(format.cli_name());
        let opts = ExportEditsOpts {
            format,
            ..ExportEditsOpts::default()
        };
        let refuse = || {
            let err = export_edits_to_adapter(base, edits, &path, &opts).unwrap_err();
            assert!(
                matches!(err, Error::Unsupported(ref msg) if *msg == expected),
                "{base:?}, {format:?}: {err:?}"
            );
        };
        let entries_before = fs::read_dir(out).unwrap().count();
        refuse();
        assert!(!path.exists(), "{format:?}: emitted an output");
        assert_eq!(
            fs::read_dir(out).unwrap().count(),
            entries_before,
            "{format:?}"
        );
        let files = if format == ExportFormat::Peft {
            fs::create_dir(&path).unwrap();
            vec![
                path.join("adapter_model.safetensors"),
                path.join("adapter_config.json"),
            ]
        } else {
            vec![path.clone()]
        };
        for file in &files {
            fs::write(file, b"previous export").unwrap();
        }
        refuse();
        if format == ExportFormat::Peft {
            assert_eq!(fs::read_dir(&path).unwrap().count(), files.len());
        }
        assert_eq!(fs::read_dir(out).unwrap().count(), entries_before + 1);
        outputs.extend(files);
    }
    for file in outputs {
        assert_eq!(fs::read(&file).unwrap(), b"previous export", "{file:?}");
    }
    assert_eq!(fs::read_to_string(edits).unwrap(), EDITS);
}

fn assert_single_stream_exports(base: &Path, edits: &Path, out: &Path) {
    let opts = ExportEditsOpts {
        format: ExportFormat::EditSafetensors,
        ..ExportEditsOpts::default()
    };
    let summary = export_edits_to_adapter(base, edits, out, &opts).unwrap();
    assert_eq!((summary.tensors_exported, summary.max_rank), (2, 1));
    let bundle = parse_edit_bundle_safetensors(out).unwrap();
    for (layer, expected) in [
        (0, [-0.25_f64, 0.0, -0.375, 0.0]),
        (1, [0.0, -0.25, 0.0, 0.0]),
    ] {
        let entry = bundle.entries.iter().find(|e| e.layer == layer).unwrap();
        assert_eq!(
            (entry.out_features, entry.in_features, entry.rank),
            (2, 2, 1)
        );
        let delta: Vec<u64> = entry
            .p_f64
            .iter()
            .flat_map(|&p| {
                entry.q_f64.iter().map(move |&q| {
                    let value = p * q;
                    // The factorization may encode an unedited element as either sign of zero.
                    if value == 0.0 { 0 } else { value.to_bits() }
                })
            })
            .collect();
        assert_eq!(delta, expected.map(f64::to_bits), "layer {layer}");
    }
}

fn write_hf_base(dir: &Path, config: &str, marker: &str) {
    fs::create_dir(dir).unwrap();
    fs::write(dir.join("config.json"), config).unwrap();
    let weight = Array::from_slice(&WEIGHT, &[2, 2], Device::Cpu).unwrap();
    let marker_tensor = Array::from_slice(&[0.0], &[1], Device::Cpu).unwrap();
    safetensors::save(
        dir.join("model.safetensors"),
        &[
            (
                "model.language_model.layers.0.mlp.down_proj.weight",
                &weight,
            ),
            (
                "model.language_model.layers.1.mlp.down_proj.weight",
                &weight,
            ),
            (marker, &marker_tensor),
        ],
        &[],
    )
    .unwrap();
}

#[test]
fn hf_glm_projection_refuses_conflicting_stream_metadata_and_nested_mhc_tensors() {
    let work = TmpPath::dir("wsp-glm-export", "hf");
    let edits = work.join("edits.json");
    fs::write(&edits, EDITS).unwrap();
    let near_marker = "model.language_model.layers.1.mhc.h_res.weight";
    for (i, (config, marker, arch)) in [
        (
            r#"{"mhc_stream_count":18446744073709551615,"text_config":{"model_type":"glm5","hc_mult":1,"num_hidden_layers":2}}"#,
            near_marker,
            "glm4",
        ),
        (r#"{"model_type":"glm5-next","hc_mult":"1"}"#, near_marker, "glm5-next"),
        (
            r#"{"model_type":"glm5next","hc_mult":1,"num_hidden_layers":2}"#,
            "model.language_model.layers.0.ffn_mhc_res.bias",
            "glm5next",
        ),
        ("{", "model.language_model.layers.0.mhc.h_res", "llama"),
    ].into_iter().enumerate() {
        let base = work.join(format!("base-{i}"));
        write_hf_base(&base, config, marker);
        assert_refuses_without_writing(&base, &edits, &work.join(format!("out-{i}")), arch);
    }

    let base = work.join("single");
    write_hf_base(
        &base,
        r#"{"model_type":"glm5-next","hc_mult":1}"#,
        near_marker,
    );
    assert_single_stream_exports(&base, &edits, &work.join("single.safetensors"));
}

fn write_gguf_base(path: &Path, count: Value, marker: &str) {
    let metadata = [
        (
            "general.architecture".into(),
            Value::String("glm5next".into()),
        ),
        ("glm5next.block_count".into(), Value::U32(2)),
        ("glm5next.hc_mult".into(), Value::U32(1)),
        ("glm5next.mhc.stream_count".into(), count),
    ];
    let specs = vec![
        TensorSpec {
            name: "blk.0.ffn_down.weight".into(),
            ty: GgmlType::F32,
            dims: vec![2, 2],
        },
        TensorSpec {
            name: "blk.1.ffn_down.weight".into(),
            ty: GgmlType::F32,
            dims: vec![2, 2],
        },
        TensorSpec {
            name: marker.into(),
            ty: GgmlType::F32,
            dims: vec![1],
        },
    ];
    let mut writer = GgufWriter::new(fs::File::create(path).unwrap(), &metadata, specs).unwrap();
    let bytes: Vec<u8> = WEIGHT.into_iter().flat_map(f32::to_le_bytes).collect();
    writer.write_tensor(&bytes).unwrap();
    writer.write_tensor(&bytes).unwrap();
    writer.write_tensor(&0.0_f32.to_le_bytes()).unwrap();
    writer.finish().unwrap();
}

#[test]
fn gguf_glm_projection_refuses_conflicting_stream_metadata_and_non_target_mhc_tensors() {
    let work = TmpPath::dir("wsp-glm-export", "gguf");
    let edits = work.join("edits.json");
    fs::write(&edits, EDITS).unwrap();
    let near_marker = "blk.unindexed.mhc.h_res";
    let base = work.join("base.gguf");
    for (i, (count, marker)) in [
        (Value::U64(u64::MAX), near_marker),
        (Value::U32(1), "blk.0.attn_mhc_pre.bias"),
    ]
    .into_iter()
    .enumerate()
    {
        write_gguf_base(&base, count, marker);
        let original = fs::read(&base).unwrap();
        assert_refuses_without_writing(&base, &edits, &work.join(format!("out-{i}")), "glm5next");
        assert_eq!(fs::read(&base).unwrap(), original);
    }

    write_gguf_base(&base, Value::U32(1), near_marker);
    assert_single_stream_exports(&base, &edits, &work.join("single.safetensors"));
}
