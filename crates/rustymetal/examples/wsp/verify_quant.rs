//! Streaming `rustymetal wsp verify-quant` subcommand: reads only edited columns from BF16
//! safetensors and touched single blocks from quantised GGUFs, computing T0 `f64` Edit-Delta SNR
//! (`min_snr_delta_db`, `median_snr_delta_db`, `p05_snr_delta_db`) and delta cosine retention.

use super::VerifyQuantArgs;
use rustymetal::gguf::Gguf;
use rustymetal::json::{self, Json};
use rustymetal::wsp::{
    read_gguf_column_streaming, read_safetensors_column_streaming, summarize_column_audits_t0,
    verify_column_edit_snr_t0,
};
use rustymetal::{Device, Error, Result};

fn hf_candidates_for_gguf(gguf_name: &str, layer: usize, expert: Option<usize>) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let e = expert.unwrap_or(0);
    let prefixes = ["", "model.", "model.language_model.", "language_model.model."];
    if gguf_name.ends_with(".ffn_down.weight") {
        for p in prefixes {
            out.push((format!("{p}layers.{layer}.mlp.down_proj.weight"), 0));
        }
    } else if gguf_name.ends_with(".attn_output.weight") {
        for p in prefixes {
            out.push((format!("{p}layers.{layer}.self_attn.o_proj.weight"), 0));
        }
    } else if gguf_name.ends_with(".ffn_down_shexp.weight") {
        for p in prefixes {
            out.push((format!("{p}layers.{layer}.mlp.shared_expert.down_proj.weight"), 0));
        }
    } else if gguf_name.ends_with(".ffn_down_exps.weight") {
        for p in prefixes {
            out.push((format!("{p}layers.{layer}.experts.down_proj"), e));
            out.push((format!("{p}layers.{layer}.experts.down_proj.weight"), e));
            out.push((format!("{p}layers.{layer}.mlp.experts.down_proj"), e));
            out.push((format!("{p}layers.{layer}.mlp.experts.down_proj.weight"), e));
            out.push((format!("{p}layers.{layer}.mlp.experts.{e}.down_proj.weight"), 0));
        }
    }
    out.push((gguf_name.to_string(), e));
    out
}

pub fn run(args: &VerifyQuantArgs) -> Result<()> {
    let edits_raw = std::fs::read(&args.edits)
        .map_err(|e| Error::Io(format!("{}: {e}", args.edits.display())))?;
    let edits_doc = json::parse_bytes(&edits_raw)?;
    let targets = edits_doc
        .get("targets")
        .or_else(|| edits_doc.get("session").and_then(|s| s.get("targets")))
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            Error::Format(format!(
                "{}: missing `targets` array (or `session.targets`)",
                args.edits.display()
            ))
        })?;

    let base_gguf = Gguf::open_header_only(&args.base_gguf, Device::Cpu)?;
    let edited_gguf = Gguf::open_header_only(&args.edited_gguf, Device::Cpu)?;

    let mut audits = Vec::new();
    for target in targets {
        let gguf_name = target
            .get("gguf_tensor_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Format("target entry missing gguf_tensor_name".into()))?;
        if gguf_name.ends_with(".scale") {
            continue;
        }
        let layer = target
            .get("layer")
            .and_then(|v| v.as_u64())
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| Error::Format("target entry missing layer".into()))?;
        let expert = target
            .get("expert")
            .and_then(|v| v.as_u64())
            .and_then(|u| usize::try_from(u).ok());
        let cols_arr = target
            .get("col_indices")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Format("target entry missing col_indices".into()))?;

        let hf_cands = hf_candidates_for_gguf(gguf_name, layer, expert);
        let exp_idx = expert.unwrap_or(0);
        for c_val in cols_arr {
            let col = c_val
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| Error::Format("invalid column index in col_indices".into()))?;
            let w_base = read_safetensors_column_streaming(&args.base_bf16, &hf_cands, col)?;
            let w_new = read_safetensors_column_streaming(&args.edited_bf16, &hf_cands, col)?;
            let q_base =
                read_gguf_column_streaming(&args.base_gguf, &base_gguf, gguf_name, exp_idx, col)?;
            let q_new =
                read_gguf_column_streaming(&args.edited_gguf, &edited_gguf, gguf_name, exp_idx, col)?;
            audits.push(verify_column_edit_snr_t0(&w_base, &w_new, &q_base, &q_new)?);
        }
    }

    let summary = summarize_column_audits_t0(&audits)?;
    let passed = summary.median_snr_delta_db >= 15.0
        && !summary.outlier_flagged
        && summary.median_delta_cosine >= 0.97;

    let report = Json::Object(vec![
        ("column_count".into(), Json::from_u64(summary.column_count as u64)),
        (
            "min_snr_delta_db".into(),
            Json::from_f64(summary.min_snr_delta_db).unwrap_or(Json::Null),
        ),
        (
            "median_snr_delta_db".into(),
            Json::from_f64(summary.median_snr_delta_db).unwrap_or(Json::Null),
        ),
        (
            "p05_snr_delta_db".into(),
            Json::from_f64(summary.p05_snr_delta_db).unwrap_or(Json::Null),
        ),
        (
            "min_delta_cosine".into(),
            Json::from_f64(summary.min_delta_cosine).unwrap_or(Json::Null),
        ),
        (
            "median_delta_cosine".into(),
            Json::from_f64(summary.median_delta_cosine).unwrap_or(Json::Null),
        ),
        ("outlier_flagged".into(), Json::Bool(summary.outlier_flagged)),
        ("passed".into(), Json::Bool(passed)),
    ]);
    println!("{}", report.to_json());
    Ok(())
}
