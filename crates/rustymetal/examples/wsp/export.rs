//! Header-only, zero-GPU `rustymetal wsp export` subcommand:
//! exports `edits.json`, `session_state.json`, or `edit.safetensors` to portable PEFT LoRA
//! (`peft`), `llama.cpp` GGUF LoRA (`gguf-lora`), or `edit.safetensors` (`edit-safetensors`).

use super::die_usage;
use rustymetal::wsp::{
    EditRegionScale, ExportDtype, ExportEditsOpts, ExportFormat, export_edits_to_adapter,
};
use rustymetal::Result;
use std::ops::Range;
use std::path::PathBuf;

pub struct ExportArgs {
    pub edits: PathBuf,
    pub model: PathBuf,
    pub format: ExportFormat,
    pub out: PathBuf,
    pub dtype: ExportDtype,
    pub scale: f64,
    pub loop_scale: Option<f64>,
    pub coda_scale: Option<f64>,
    pub mtp_scale: Option<f64>,
    pub loop_layers: Option<Range<usize>>,
    pub include_mtp: bool,
}

fn parse_finite_f64(flag: &str, raw: &str) -> std::result::Result<f64, String> {
    let v: f64 = raw
        .parse()
        .map_err(|_| format!("{flag} must be a finite float, got {raw:?}"))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite, got {raw:?}"));
    }
    Ok(v)
}

fn parse_dtype(raw: &str) -> std::result::Result<ExportDtype, String> {
    match raw {
        "f32" | "F32" => Ok(ExportDtype::F32),
        "bf16" | "BF16" => Ok(ExportDtype::Bf16),
        other => Err(format!("--dtype must be f32 or bf16, got {other:?}")),
    }
}

fn parse_range(raw: &str) -> std::result::Result<Range<usize>, String> {
    let (a, b) = raw
        .split_once("..")
        .ok_or_else(|| format!("--loop-layers must be START..END (e.g. 26..54), got {raw:?}"))?;
    let start: usize = a
        .parse()
        .map_err(|_| format!("--loop-layers invalid start {a:?}"))?;
    let end: usize = b
        .parse()
        .map_err(|_| format!("--loop-layers invalid end {b:?}"))?;
    if start > end {
        return Err(format!("--loop-layers start ({start}) > end ({end})"));
    }
    Ok(start..end)
}

pub fn parse(args: &[String]) -> ExportArgs {
    let mut edits: Option<PathBuf> = None;
    let mut model: Option<PathBuf> = None;
    let mut format: Option<ExportFormat> = None;
    let mut out: Option<PathBuf> = None;
    let mut dtype = ExportDtype::F32;
    let mut scale = 1.0_f64;
    let mut loop_scale: Option<f64> = None;
    let mut coda_scale: Option<f64> = None;
    let mut mtp_scale: Option<f64> = None;
    let mut loop_layers: Option<Range<usize>> = None;
    let mut include_mtp = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let take = |it: &mut std::slice::Iter<'_, String>, flag: &str| -> String {
            it.next()
                .cloned()
                .unwrap_or_else(|| die_usage(&format!("{flag} requires a value")))
        };
        if let Some(v) = arg.strip_prefix("--edits=") {
            edits = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--model=") {
            model = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--format=") {
            format = Some(ExportFormat::parse_cli(v).unwrap_or_else(|e| die_usage(&e.to_string())));
        } else if let Some(v) = arg.strip_prefix("--out=") {
            out = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--dtype=") {
            dtype = parse_dtype(v).unwrap_or_else(|e| die_usage(&e));
        } else if let Some(v) = arg.strip_prefix("--scale=") {
            scale = parse_finite_f64("--scale", v).unwrap_or_else(|e| die_usage(&e));
        } else if let Some(v) = arg.strip_prefix("--loop-scale=") {
            loop_scale = Some(parse_finite_f64("--loop-scale", v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--coda-scale=") {
            coda_scale = Some(parse_finite_f64("--coda-scale", v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--mtp-scale=") {
            mtp_scale = Some(parse_finite_f64("--mtp-scale", v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--loop-layers=") {
            loop_layers = Some(parse_range(v).unwrap_or_else(|e| die_usage(&e)));
        } else {
            match arg.as_str() {
                "-h" | "--help" => {
                    println!("{}", super::HELP);
                    std::process::exit(0);
                }
                "--edits" => edits = Some(PathBuf::from(take(&mut it, "--edits"))),
                "--model" => model = Some(PathBuf::from(take(&mut it, "--model"))),
                "--format" => {
                    let v = take(&mut it, "--format");
                    format = Some(
                        ExportFormat::parse_cli(&v).unwrap_or_else(|e| die_usage(&e.to_string())),
                    );
                }
                "--out" => out = Some(PathBuf::from(take(&mut it, "--out"))),
                "--dtype" => {
                    let v = take(&mut it, "--dtype");
                    dtype = parse_dtype(&v).unwrap_or_else(|e| die_usage(&e));
                }
                "--scale" => {
                    let v = take(&mut it, "--scale");
                    scale = parse_finite_f64("--scale", &v).unwrap_or_else(|e| die_usage(&e));
                }
                "--loop-scale" => {
                    let v = take(&mut it, "--loop-scale");
                    loop_scale = Some(
                        parse_finite_f64("--loop-scale", &v).unwrap_or_else(|e| die_usage(&e)),
                    );
                }
                "--coda-scale" => {
                    let v = take(&mut it, "--coda-scale");
                    coda_scale = Some(
                        parse_finite_f64("--coda-scale", &v).unwrap_or_else(|e| die_usage(&e)),
                    );
                }
                "--mtp-scale" => {
                    let v = take(&mut it, "--mtp-scale");
                    mtp_scale = Some(
                        parse_finite_f64("--mtp-scale", &v).unwrap_or_else(|e| die_usage(&e)),
                    );
                }
                "--loop-layers" => {
                    let v = take(&mut it, "--loop-layers");
                    loop_layers = Some(parse_range(&v).unwrap_or_else(|e| die_usage(&e)));
                }
                "--include-mtp" => include_mtp = true,
                other => die_usage(&format!("unknown option {other:?}")),
            }
        }
    }

    let (Some(edits), Some(model), Some(format), Some(out)) = (edits, model, format, out) else {
        die_usage("export requires --edits, --model, --format, and --out");
    };

    ExportArgs {
        edits,
        model,
        format,
        out,
        dtype,
        scale,
        loop_scale,
        coda_scale,
        mtp_scale,
        loop_layers,
        include_mtp,
    }
}

pub fn run(args: &ExportArgs) -> Result<()> {
    let opts = ExportEditsOpts {
        format: args.format,
        dtype: args.dtype,
        region_scale: EditRegionScale {
            default_scale: args.scale,
            loop_layers: args.loop_layers.clone(),
            loop_scale: args.loop_scale.unwrap_or(args.scale),
            coda_scale: args.coda_scale.unwrap_or(args.scale),
            mtp_scale: args.mtp_scale.unwrap_or(args.scale),
        },
        include_mtp: args.include_mtp,
    };
    let summary = export_edits_to_adapter(&args.model, &args.edits, &args.out, &opts)?;
    println!(
        "wsp export: format={} dtype={} tensors={} max_rank={} out={}",
        summary.format.cli_name(),
        summary.dtype.cli_name(),
        summary.tensors_exported,
        summary.max_rank,
        summary.out_path.display()
    );
    Ok(())
}
