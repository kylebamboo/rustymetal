//! Streaming `rustymetal wsp verify-quant` subcommand: reads only edited columns from BF16
//! safetensors or float GGUF references and touched single blocks from quantised GGUFs, computing
//! T0 `f64` Edit-Delta SNR (`min_snr_delta_db`, `median_snr_delta_db`, `p05_snr_delta_db`), delta
//! cosine retention, and optional imatrix activation-weighted pooled SNR (`act_edit_snr_db`).

use super::common::is_gguf_path;
use super::{HELP, VerifyQuantArgs, VerifyQuantRef, die_usage, next_val};
use rustymetal::gguf::Gguf;
use rustymetal::imatrix::{Imatrix, ImatrixFormat};
use rustymetal::json::{self, Json};
use rustymetal::wsp::{
    ActEditSnrAccum, DEFAULT_MIN_ACT_SNR_DB, imatrix_column_weight_t0,
    read_float_gguf_column_streaming, read_gguf_column_streaming,
    read_safetensors_column_streaming, summarize_column_audits_t0,
    verify_column_edit_snr_with_power_t0,
};
use rustymetal::{Device, Error, Result};
use std::path::PathBuf;

pub fn parse(args: &[String]) -> VerifyQuantArgs {
    let mut base_bf16: Option<PathBuf> = None;
    let mut base_float_gguf: Option<PathBuf> = None;
    let mut edited_bf16: Option<PathBuf> = None;
    let mut edited_float_gguf: Option<PathBuf> = None;
    let mut edits: Option<PathBuf> = None;
    let mut base_gguf: Option<PathBuf> = None;
    let mut edited_gguf: Option<PathBuf> = None;
    let mut imatrix: Option<PathBuf> = None;
    let mut min_act_snr_db: Option<f64> = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--base-bf16" => base_bf16 = Some(PathBuf::from(next_val(&mut it, "--base-bf16"))),
            "--base-float-gguf" => {
                base_float_gguf = Some(PathBuf::from(next_val(&mut it, "--base-float-gguf")));
            }
            "--edited-bf16" => edited_bf16 = Some(PathBuf::from(next_val(&mut it, "--edited-bf16"))),
            "--edited-float-gguf" => {
                edited_float_gguf = Some(PathBuf::from(next_val(&mut it, "--edited-float-gguf")));
            }
            "--edits" => edits = Some(PathBuf::from(next_val(&mut it, "--edits"))),
            "--base-gguf" => base_gguf = Some(PathBuf::from(next_val(&mut it, "--base-gguf"))),
            "--edited-gguf" => edited_gguf = Some(PathBuf::from(next_val(&mut it, "--edited-gguf"))),
            "--imatrix" => imatrix = Some(PathBuf::from(next_val(&mut it, "--imatrix"))),
            "--min-act-snr-db" => {
                let raw = next_val(&mut it, "--min-act-snr-db");
                let v: f64 = raw.parse().unwrap_or(f64::NAN);
                if !v.is_finite() || v < 0.0 {
                    die_usage(&format!("--min-act-snr-db must be finite >= 0, got {raw:?}"));
                }
                min_act_snr_db = Some(v);
            }
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }

    if min_act_snr_db.is_some() && imatrix.is_none() {
        die_usage("--min-act-snr-db requires --imatrix <path>");
    }
    let base_ref = match (base_bf16, base_float_gguf) {
        (Some(_), Some(_)) => {
            die_usage("--base-bf16 and --base-float-gguf are mutually exclusive")
        }
        (Some(p), None) => {
            if is_gguf_path(&p) {
                die_usage(
                    "--base-bf16 expects a safetensors directory (use --base-float-gguf for a float .gguf reference)",
                );
            }
            VerifyQuantRef::SafetensorsDir(p)
        }
        (None, Some(p)) => VerifyQuantRef::FloatGguf(p),
        (None, None) => {
            die_usage("--base-bf16 is required (or pass --base-float-gguf <file.gguf>)")
        }
    };
    let edited_ref = match (edited_bf16, edited_float_gguf) {
        (Some(_), Some(_)) => {
            die_usage("--edited-bf16 and --edited-float-gguf are mutually exclusive")
        }
        (Some(p), None) => {
            if is_gguf_path(&p) {
                die_usage(
                    "--edited-bf16 expects a safetensors directory (use --edited-float-gguf for a float .gguf reference)",
                );
            }
            VerifyQuantRef::SafetensorsDir(p)
        }
        (None, Some(p)) => VerifyQuantRef::FloatGguf(p),
        (None, None) => {
            die_usage("--edited-bf16 is required (or pass --edited-float-gguf <file.gguf>)")
        }
    };
    let min_act_snr_db = if imatrix.is_some() {
        Some(min_act_snr_db.unwrap_or(DEFAULT_MIN_ACT_SNR_DB))
    } else {
        None
    };
    VerifyQuantArgs {
        base_ref,
        edited_ref,
        edits: edits.unwrap_or_else(|| die_usage("--edits is required")),
        base_gguf: base_gguf.unwrap_or_else(|| die_usage("--base-gguf is required")),
        edited_gguf: edited_gguf.unwrap_or_else(|| die_usage("--edited-gguf is required")),
        imatrix,
        min_act_snr_db,
    }
}

fn hf_candidates_for_gguf(gguf_name: &str, layer: usize, expert: Option<usize>) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let e = expert.unwrap_or(0);
    let prefixes = ["", "model.", "model.llm.", "model.language_model.", "language_model.model."];
    if gguf_name.ends_with(".ffn_down.weight") {
        for p in prefixes {
            out.push((format!("{p}layers.{layer}.mlp.down_proj.weight"), 0));
        }
    } else if gguf_name.ends_with(".attn_output.weight") {
        for p in prefixes {
            out.push((format!("{p}layers.{layer}.self_attn.o_proj.weight"), 0));
            out.push((format!("{p}layers.{layer}.attn.wo_ud.weight"), 0));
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
            out.push((format!("{p}layers.{layer}.mlp.experts.w2_weight"), e));
        }
    }
    out.push((gguf_name.to_string(), e));
    out
}

enum OpenRef<'a> {
    SafetensorsDir(&'a PathBuf),
    FloatGguf(&'a PathBuf, Box<Gguf>),
}

impl<'a> OpenRef<'a> {
    fn open(r: &'a VerifyQuantRef) -> Result<Self> {
        match r {
            VerifyQuantRef::SafetensorsDir(dir) => Ok(Self::SafetensorsDir(dir)),
            VerifyQuantRef::FloatGguf(path) => {
                let gg = Gguf::open_header_only(path, Device::Cpu)?;
                Ok(Self::FloatGguf(path, Box::new(gg)))
            }
        }
    }

    fn read_col(
        &self,
        gguf_name: &str,
        hf_cands: &[(String, usize)],
        expert: usize,
        col: usize,
    ) -> Result<Vec<f64>> {
        match self {
            Self::SafetensorsDir(dir) => read_safetensors_column_streaming(dir, hf_cands, col),
            Self::FloatGguf(path, gg) => {
                read_float_gguf_column_streaming(path, gg, gguf_name, expert, col)
            }
        }
    }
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

    let base_ref = OpenRef::open(&args.base_ref)?;
    let edited_ref = OpenRef::open(&args.edited_ref)?;
    let base_gguf = Gguf::open_header_only(&args.base_gguf, Device::Cpu)?;
    let edited_gguf = Gguf::open_header_only(&args.edited_gguf, Device::Cpu)?;
    let imatrix = args.imatrix.as_deref().map(Imatrix::open).transpose()?;

    // Collect edited columns and sort strictly ascending by `(gguf_name, expert, col)` for
    // deterministic T0 `f64` pooled `act_edit_snr_db` accumulation.
    let mut work_items: Vec<(String, usize, Option<usize>, usize)> = Vec::new();
    for target in targets {
        let gguf_name = target
            .get("gguf_tensor_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Format("target entry missing gguf_tensor_name".into()))?;
        let target_kind = target.get("target_kind").and_then(|v| v.as_str());
        let st_name = target.get("safetensors_tensor_name").and_then(|v| v.as_str());
        if target_kind == Some("linear_attn_out")
            || gguf_name.ends_with(".ssm_out.weight")
            || gguf_name.contains(".ssm_out")
            || st_name.is_some_and(|s| s.ends_with(".linear_attn.out_proj.weight"))
        {
            return Err(Error::Unsupported(format!(
                "verify-quant: LinearAttnOut / ssm_out target ({gguf_name}) is unsupported (on-disk GGUF ssm_out and imatrix are tiled)"
            )));
        }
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
        for c_val in cols_arr {
            let col = c_val
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| Error::Format("invalid column index in col_indices".into()))?;
            work_items.push((gguf_name.to_string(), layer, expert, col));
        }
    }
    work_items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.2.unwrap_or(0).cmp(&b.2.unwrap_or(0)))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut audits = Vec::with_capacity(work_items.len());
    let mut act_accum = ActEditSnrAccum::new();
    for (gguf_name, layer, expert, col) in &work_items {
        let hf_cands = hf_candidates_for_gguf(gguf_name, *layer, *expert);
        let exp_idx = expert.unwrap_or(0);
        let w_base = base_ref.read_col(gguf_name, &hf_cands, exp_idx, *col)?;
        let w_new = edited_ref.read_col(gguf_name, &hf_cands, exp_idx, *col)?;
        let q_base =
            read_gguf_column_streaming(&args.base_gguf, &base_gguf, gguf_name, exp_idx, *col)?;
        let q_new =
            read_gguf_column_streaming(&args.edited_gguf, &edited_gguf, gguf_name, exp_idx, *col)?;
        let pa = verify_column_edit_snr_with_power_t0(&w_base, &w_new, &q_base, &q_new)?;
        audits.push(pa.audit);

        if let Some(ref im) = imatrix {
            let entry = im.entries.get(gguf_name).ok_or_else(|| {
                Error::InvalidArgument(format!("verify-quant: imatrix missing entry {gguf_name}"))
            })?;
            let expected_cols = base_gguf
                .info(gguf_name)
                .and_then(|i| i.dims.first().copied())
                .ok_or_else(|| {
                    Error::Format(format!("tensor {gguf_name:?} missing dims in base GGUF"))
                })?;
            let h = imatrix_column_weight_t0(
                im.format == ImatrixFormat::Gguf,
                &entry.in_sum2,
                &entry.counts,
                gguf_name,
                exp_idx,
                *col,
                expected_cols,
            )?;
            act_accum.push(h, pa.true_delta_sq, pa.delta_err_sq)?;
        }
    }

    let summary = summarize_column_audits_t0(&audits)?;
    let unweighted_passed = summary.median_snr_delta_db >= 15.0
        && summary.p05_snr_delta_db >= 10.0
        && !summary.outlier_flagged
        && summary.median_delta_cosine >= 0.97;

    let (act_snr_json, min_act_json, passed) = if let Some(min_act) = args.min_act_snr_db {
        let act_snr = act_accum.finish_t0()?;
        let act_ok = act_snr >= min_act;
        (
            Json::from_f64(act_snr).unwrap_or(Json::Null),
            Json::from_f64(min_act).unwrap_or(Json::Null),
            unweighted_passed && act_ok,
        )
    } else {
        (Json::Null, Json::Null, unweighted_passed)
    };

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
        ("act_edit_snr_db".into(), act_snr_json),
        ("min_act_snr_db".into(), min_act_json),
        ("passed".into(), Json::Bool(passed)),
    ]);
    println!("{}", report.to_json());
    Ok(())
}
