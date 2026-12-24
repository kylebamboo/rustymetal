use super::super::headers::open_base_headers;
use super::super::pullback::{PullbackArch, effective_dir_f64_header_only};
use super::super::{ExportEditsOpts, ExportFormat, export_edits_to_adapter};
use super::EditModule;
use crate::gguf::{GgmlType, Gguf, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::tmp_path::TmpPath;
use crate::wsp::edit_bundle::{EditBundleEntry, save_edit_bundle_safetensors};
use crate::{Device, Error, Result};
use std::path::Path;

fn check_multistream_refusal<T: std::fmt::Debug>(result: Result<T>, arch: &str) {
    assert!(matches!(result, Err(Error::Unsupported(ref msg)) if *msg == format!(
        "wsp export: ProjectColumns pullback is unsupported on multistream GLM checkpoint (layer 0, arch {arch:?}); export precomputed AddLowRank factors instead"
    )), "{result:?}");
}

fn check_glm_pullback(
    path: &Path,
    multistream: bool,
    arch: &str,
    pullback_arch: PullbackArch,
) -> Result<()> {
    let headers = open_base_headers(path)?;
    assert_eq!(headers.gguf_arch(), arch);
    assert_eq!(headers.pullback_arch(), pullback_arch);
    assert_eq!(headers.has_multistream_glm(), multistream);
    let direction = [1.0_f64, 0.0];
    let result = effective_dir_f64_header_only(&headers, 0, EditModule::AttnOut, &direction);
    if multistream {
        check_multistream_refusal(result, arch);
    } else {
        assert_eq!(result?.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), direction.map(f64::to_bits));
    }
    Ok(())
}

fn glm_gguf_metadata(arch: &str, counts: &[(&str, u32)]) -> Vec<(String, Value)> {
    let mut metadata = vec![("general.architecture".into(), Value::String(arch.into()))];
    metadata.extend(counts.iter().map(|&(key, count)| (format!("{arch}.{key}"), Value::U32(count))));
    metadata
}

#[test]
fn glm_multistream_hf_headers_refuse_project_columns_pullback() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use PullbackArch::{Unknown, VerifiedLinearResidual};

    let dir = TmpPath::dir("wsp-glm-pullback", "hf");
    let index = dir.join("model.safetensors.index.json");
    let config = dir.join("config.json");
    std::fs::write(
        &index,
        r#"{"weight_map":{"model.layers.0.self_attn.o_proj.weight":"model.safetensors"}}"#,
    )?;
    for (cfg, arch, multistream, pullback) in [
        (r#"{"model_type":"glm5","hc_mult":4}"#, "glm4", true, Unknown),
        (r#"{"model_type":"glm5","hc_mult":1}"#, "glm4", false, VerifiedLinearResidual),
        (r#"{"model_type":"glm5"}"#, "glm4", false, VerifiedLinearResidual),
        (r#"{"text_config":{"model_type":"glm4","num_streams":4}}"#, "glm4", true, Unknown),
        (r#"{"hyper_connection_mult":4,"text_config":{"model_type":"glm4_moe","hyper_connection_mult":1}}"#, "glm4", true, Unknown),
        (r#"{"model_type":"glm5next","hc_mult":4}"#, "glm5next", true, Unknown),
        (r#"{"model_type":"glm5next"}"#, "glm5next", true, Unknown),
        (r#"{"model_type":"glm5-next","mhc_stream_count":1}"#, "glm5-next", false, Unknown),
        (r#"{"mhc.stream_count":4,"text_config":{"model_type":"glm5-next","mhc_stream_count":1}}"#, "glm5-next", true, Unknown),
        (r#"{"model_type":"glm_moe_dsa","hc_mult":4}"#, "glm_moe_dsa", true, Unknown),
        (r#"{"model_type":"glm_moe_dsa"}"#, "glm_moe_dsa", false, Unknown),
        (r#"{"model_type":"glm4_moe_lite","mhc_stream_count":4}"#, "glm4_moe_lite", true, Unknown),
    ] {
        std::fs::write(&config, cfg)?;
        check_glm_pullback(&dir, multistream, arch, pullback)?;
    }

    std::fs::write(&config, r#"{"model_type":"glm5next","hc_mult":1}"#)?;
    std::fs::write(&index, r#"{"weight_map":{"model.layers.0.mhc.h_res":"model.safetensors"}}"#)?;
    check_glm_pullback(&dir, true, "glm5next", Unknown)?;
    Ok(())
}

#[test]
fn glm_multistream_gguf_headers_refuse_project_columns_pullback() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use PullbackArch::{Unknown, VerifiedLinearResidual};

    let path = TmpPath::new("wsp-glm-pullback", "base.gguf");
    let hybrid_cases = ["glm5next", "glm5-next"].into_iter().flat_map(|arch| {
        [
            (arch, &[][..], true, Unknown),
            (arch, &[("hc_mult", 4)][..], true, Unknown),
            (arch, &[("mhc.stream_count", 4)][..], true, Unknown),
            (arch, &[("hc_mult", 1), ("mhc.stream_count", 4)][..], true, Unknown),
            (arch, &[("hc_mult", 1)][..], false, Unknown),
        ]
    });
    for (arch, counts, multistream, pullback) in [
        ("glm5", &[("hc_mult", 4)][..], true, Unknown),
        ("glm5", &[("mhc.stream_count", 4)][..], true, Unknown),
        ("glm5", &[("hc_mult", 1)][..], false, VerifiedLinearResidual),
        ("glm4", &[][..], false, VerifiedLinearResidual),
        ("glm4", &[("num_streams", 4)][..], true, Unknown),
        ("glm4_moe", &[("hc_mult", 1), ("hyper_connection_mult", 4)][..], true, Unknown),
        ("glm4_moe_lite", &[("mhc.stream_count", 4)][..], true, Unknown),
        ("glm_moe_dsa", &[("hc_mult", 4)][..], true, Unknown),
        ("glm_moe_dsa", &[][..], false, Unknown),
    ].into_iter().chain(hybrid_cases) {
        let metadata = glm_gguf_metadata(arch, counts);
        GgufWriter::new(std::fs::File::create(&path)?, &metadata, Vec::new())?.finish()?;
        check_glm_pullback(&path, multistream, arch, pullback)?;
    }
    Ok(())
}

fn write_glm_export_base(
    path: &Path,
    arch: &str,
    counts: &[(&str, u32)],
    marker: Option<&str>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut metadata = glm_gguf_metadata(arch, counts);
    metadata.push((format!("{arch}.block_count"), Value::U32(2)));
    let mut specs = vec![
        TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F32, dims: vec![2, 2] },
    ];
    if let Some(marker) = marker {
        specs.push(TensorSpec { name: marker.into(), ty: GgmlType::F32, dims: vec![1] });
    }
    let mut writer = GgufWriter::new(std::fs::File::create(path)?, &metadata, specs)?;
    let weight: Vec<u8> = [0.5_f32, 0.25, 0.75, 1.0].into_iter().flat_map(f32::to_le_bytes).collect();
    writer.write_tensor(&weight)?;
    if marker.is_some() {
        writer.write_tensor(&0.0_f32.to_le_bytes())?;
    }
    writer.finish()?;
    Ok(())
}

#[test]
fn glm_hybrid_bundle_export_refuses_multistream_projection_and_keeps_precomputed_factors()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = TmpPath::dir("wsp-glm-hybrid", "export");
    let base = dir.join("base.gguf");
    let projection = dir.join("edits.json");
    let precomputed = dir.join("edit.safetensors");
    let projection_out = dir.join("projection.gguf");
    let precomputed_out = dir.join("precomputed.gguf");
    std::fs::write(&projection, r#"{
        "schema_version": 2,
        "ops": [{
            "op_kind": "project_columns", "target_kind": "dense_mlp", "layer": 0,
            "cols": [0], "dir_f32_bits": [1065353216, 0], "alpha_bits": 1065353216,
            "norm_preserving": false
        }]
    }"#)?;
    save_edit_bundle_safetensors(
        &precomputed,
        &[EditBundleEntry {
            layer: 0,
            module: EditModule::DenseMlp,
            out_features: 2,
            in_features: 2,
            rank: 1,
            p_f64: vec![0.25, -0.5],
            q_f64: vec![1.0, 0.0],
        }],
        &[],
    )?;
    let opts = ExportEditsOpts { format: ExportFormat::GgufLora, ..ExportEditsOpts::default() };

    let marker_cases = [
        "blk.0.attn_mhc_proj.weight",
        "blk.0.attn_mhc_pre.bias",
        "blk.0.attn_mhc_post.bias",
        "blk.0.attn_mhc_res.bias",
        "blk.0.ffn_mhc_proj.weight",
        "blk.0.ffn_mhc_pre.bias",
        "blk.0.ffn_mhc_post.bias",
        "blk.0.ffn_mhc_res.bias",
        "blk.0.mhc.b_res",
        "blk.1.mhc.h_res",
    ].into_iter().map(|marker| (&[("hc_mult", 1)][..], Some(marker)));
    for arch in ["glm5next", "glm5-next"] {
        for (counts, marker) in [
            (&[][..], None),
            (&[("hc_mult", 4)][..], None),
            (&[("mhc.stream_count", 4)][..], None),
        ].into_iter().chain(marker_cases.clone()) {
            write_glm_export_base(&base, arch, counts, marker)?;
            check_multistream_refusal(
                export_edits_to_adapter(&base, &projection, &projection_out, &opts),
                arch,
            );
            assert!(!projection_out.exists(), "{arch}, {counts:?}, {marker:?}");

            let summary = export_edits_to_adapter(&base, &precomputed, &precomputed_out, &opts)?;
            assert_eq!((summary.tensors_exported, summary.max_rank), (1, 1));
            let adapter = Gguf::open(&precomputed_out, Device::Cpu)?;
            assert_eq!(adapter.get("general.architecture").and_then(Value::as_str), Some(arch));
            for (name, expected) in [
                ("blk.0.ffn_down.weight.lora_a", [1.0_f32, 0.0]),
                ("blk.0.ffn_down.weight.lora_b", [0.25, -0.5]),
            ] {
                let actual = adapter.array(name)?.to_vec()?;
                assert_eq!(actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected.map(f32::to_bits));
            }
        }
    }
    for arch in ["glm5next", "glm5-next"] {
        write_glm_export_base(&base, arch, &[("hc_mult", 1)], None)?;
        let summary = export_edits_to_adapter(&base, &projection, &projection_out, &opts)?;
        assert_eq!((summary.tensors_exported, summary.max_rank), (1, 1));
    }
    Ok(())
}
