use super::super::headers::open_base_headers;
use super::super::pullback::{PullbackArch, effective_dir_f64_header_only};
use super::EditModule;
use crate::gguf::Value;
use crate::gguf_write::GgufWriter;
use crate::tmp_path::TmpPath;
use crate::{Error, Result};
use std::path::Path;

fn check_glm_pullback(path: &Path, multistream: bool, arch: &str) -> Result<()> {
    let headers = open_base_headers(path)?;
    let direction = [1.0, 0.0];
    let result = effective_dir_f64_header_only(&headers, 0, EditModule::AttnOut, &direction);
    if multistream {
        assert_eq!(headers.pullback_arch(), PullbackArch::Unknown);
        assert!(matches!(result, Err(Error::Unsupported(ref msg)) if *msg == format!(
            "wsp export: ProjectColumns pullback is unsupported on multistream GLM checkpoint (layer 0, arch {arch:?}); export precomputed AddLowRank factors instead"
        )), "{result:?}");
    } else {
        assert_eq!(headers.pullback_arch(), PullbackArch::VerifiedLinearResidual);
        assert_eq!(result?, direction);
    }
    Ok(())
}

#[test]
fn glm_multistream_hf_headers_refuse_project_columns_pullback() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = TmpPath::dir("wsp-glm-pullback", "hf");
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.layers.0.self_attn.o_proj.weight":"model.safetensors"}}"#,
    )?;
    for (cfg, multistream) in [
        (r#"{"model_type":"glm5","hc_mult":4}"#, true),
        (r#"{"model_type":"glm5","hc_mult":1}"#, false),
        (r#"{"model_type":"glm5"}"#, false),
        (r#"{"text_config":{"model_type":"glm4","num_streams":4}}"#, true),
        (r#"{"hyper_connection_mult":4,"text_config":{"model_type":"glm4_moe","hyper_connection_mult":1}}"#, true),
    ] {
        std::fs::write(dir.join("config.json"), cfg)?;
        check_glm_pullback(&dir, multistream, "glm4")?;
    }
    Ok(())
}

#[test]
fn glm_multistream_gguf_headers_refuse_project_columns_pullback() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = TmpPath::new("wsp-glm-pullback", "base.gguf");
    for (arch, counts, multistream) in [
        ("glm5", &[("hc_mult", 4)][..], true),
        ("glm5", &[("hc_mult", 1)][..], false),
        ("glm4", &[][..], false),
        ("glm4", &[("num_streams", 4)][..], true),
        ("glm4_moe", &[("hc_mult", 1), ("hyper_connection_mult", 4)][..], true),
    ] {
        let mut metadata = vec![("general.architecture".into(), Value::String(arch.into()))];
        metadata.extend(counts.iter().map(|&(key, count)| (format!("{arch}.{key}"), Value::U32(count))));
        GgufWriter::new(std::fs::File::create(&path)?, &metadata, Vec::new())?.finish()?;
        check_glm_pullback(&path, multistream, arch)?;
    }
    Ok(())
}
