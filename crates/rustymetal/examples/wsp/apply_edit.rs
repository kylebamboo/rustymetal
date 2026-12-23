//! `rustymetal wsp apply-edit` subcommand (zero GPU initialization, `< 650 MiB` peak RAM).

use rustymetal::json::{self, Json};
use rustymetal::wsp::{
    EditRegionScale, Mxfp8FeedbackOpts, PatchEditBundleOpts, format_patch_report_json,
    parse_edit_bundle_safetensors, patch_safetensors_dir_from_edit_bundle, write_atomic_file,
};
use rustymetal::Result;
use std::ops::Range;
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: rustymetal wsp apply-edit --model <base_dir> --edit <edit.safetensors> --out <out_dir> [--loop-gain <f64>] [--coda-gain <f64>] [--mtp-gain <f64>] [--prelude-gain <f64>] [--loop-layers <START..END>] [--rounds <1..=16>] [--max-scale-bump <u8>] [--no-mtp]";

const HELP: &str = "\
rustymetal wsp apply-edit — streaming APFS CoW patcher for edit.safetensors bundles (zero GPU)

usage:
  rustymetal wsp apply-edit --model <base_dir> --edit <edit.safetensors> --out <out_dir> [options]

options:
  --model <base_dir>         Source Hugging Face safetensors directory (required)
  --edit <edit.safetensors>  Low-rank spine edit bundle file (required)
  --out <out_dir>            Output patched safetensors directory (required; must differ from --model)
  --prelude-gain <f64>       Gain for prelude / default layers (default: 1.0)
  --loop-gain <f64>          Gain for looped double-pass layers (default: 1.0)
  --coda-gain <f64>          Gain for post-loop single-pass coda layers (default: 1.0)
  --mtp-gain <f64>           Gain for MTP block layers >= num_hidden_layers (default: 1.0)
  --loop-layers <START..END> Explicit looped layer range (e.g. 26..54; auto-detected from config.json if omitted)
  --rounds <N>               Frozen-scale feedback rounds for MXFP8/FP8 (1..=16, default: 4)
  --max-scale-bump <N>       Maximum UE8M0 +1 scale bumps per block (default: 1)
  --no-mtp                   Skip MTP layers (layer >= num_hidden_layers) present in bundle
  -h, --help                 Print this help and exit";

#[derive(Clone, Debug, PartialEq)]
pub struct ApplyEditArgs {
    pub model: PathBuf,
    pub edit: PathBuf,
    pub out: PathBuf,
    pub prelude_gain: f64,
    pub loop_gain: f64,
    pub coda_gain: f64,
    pub mtp_gain: f64,
    pub loop_layers: Option<Range<usize>>,
    pub rounds: usize,
    pub max_scale_bump: u8,
    pub include_mtp: bool,
}

fn die_usage(msg: &str) -> ! {
    eprintln!("error: {msg}\n\n{USAGE}");
    std::process::exit(2);
}

fn parse_finite_f64(flag: &str, raw: &str) -> std::result::Result<f64, String> {
    let v: f64 = raw.parse().map_err(|_| format!("{flag} must be a finite float, got {raw:?}"))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite, got {raw:?}"));
    }
    Ok(v)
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

pub fn parse_args(args: &[String]) -> std::result::Result<Option<ApplyEditArgs>, String> {
    let mut model: Option<PathBuf> = None;
    let mut edit: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut prelude_gain = 1.0_f64;
    let mut loop_gain = 1.0_f64;
    let mut coda_gain = 1.0_f64;
    let mut mtp_gain = 1.0_f64;
    let mut loop_layers: Option<Range<usize>> = None;
    let mut rounds = 4usize;
    let mut max_scale_bump = 1u8;
    let mut include_mtp = true;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(None);
        }
        let take = |it: &mut std::slice::Iter<'_, String>, flag: &str| -> std::result::Result<String, String> {
            it.next().cloned().ok_or_else(|| format!("{flag} requires a value"))
        };
        if let Some(v) = arg.strip_prefix("--model=") {
            model = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--edit=") {
            edit = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--out=") {
            out = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--prelude-gain=") {
            prelude_gain = parse_finite_f64("--prelude-gain", v)?;
        } else if let Some(v) = arg.strip_prefix("--loop-gain=") {
            loop_gain = parse_finite_f64("--loop-gain", v)?;
        } else if let Some(v) = arg.strip_prefix("--coda-gain=") {
            coda_gain = parse_finite_f64("--coda-gain", v)?;
        } else if let Some(v) = arg.strip_prefix("--mtp-gain=") {
            mtp_gain = parse_finite_f64("--mtp-gain", v)?;
        } else if let Some(v) = arg.strip_prefix("--loop-layers=") {
            loop_layers = Some(parse_range(v)?);
        } else if let Some(v) = arg.strip_prefix("--rounds=") {
            rounds = v.parse().map_err(|_| format!("--rounds must be 1..=16, got {v:?}"))?;
        } else if let Some(v) = arg.strip_prefix("--max-scale-bump=") {
            max_scale_bump = v.parse().map_err(|_| format!("--max-scale-bump must be u8, got {v:?}"))?;
        } else {
            match arg.as_str() {
                "--model" => model = Some(PathBuf::from(take(&mut it, "--model")?)),
                "--edit" => edit = Some(PathBuf::from(take(&mut it, "--edit")?)),
                "--out" => out = Some(PathBuf::from(take(&mut it, "--out")?)),
                "--prelude-gain" => prelude_gain = parse_finite_f64("--prelude-gain", &take(&mut it, "--prelude-gain")?)?,
                "--loop-gain" => loop_gain = parse_finite_f64("--loop-gain", &take(&mut it, "--loop-gain")?)?,
                "--coda-gain" => coda_gain = parse_finite_f64("--coda-gain", &take(&mut it, "--coda-gain")?)?,
                "--mtp-gain" => mtp_gain = parse_finite_f64("--mtp-gain", &take(&mut it, "--mtp-gain")?)?,
                "--loop-layers" => loop_layers = Some(parse_range(&take(&mut it, "--loop-layers")?)?),
                "--rounds" => {
                    let raw = take(&mut it, "--rounds")?;
                    rounds = raw.parse().map_err(|_| format!("--rounds must be 1..=16, got {raw:?}"))?;
                }
                "--max-scale-bump" => {
                    let raw = take(&mut it, "--max-scale-bump")?;
                    max_scale_bump = raw.parse().map_err(|_| format!("--max-scale-bump must be u8, got {raw:?}"))?;
                }
                "--no-mtp" => include_mtp = false,
                other => return Err(format!("unknown option {other:?}")),
            }
        }
    }

    if rounds == 0 || rounds > 16 {
        return Err(format!("--rounds must be in 1..=16, got {rounds}"));
    }
    let (Some(model), Some(edit), Some(out)) = (model, edit, out) else {
        return Err("apply-edit requires --model, --edit, and --out".into());
    };
    Ok(Some(ApplyEditArgs {
        model,
        edit,
        out,
        prelude_gain,
        loop_gain,
        coda_gain,
        mtp_gain,
        loop_layers,
        rounds,
        max_scale_bump,
        include_mtp,
    }))
}

fn detect_loop_layers_from_config(model_dir: &Path) -> Option<Range<usize>> {
    let raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let j = json::parse(&raw).ok()?;
    let root = j.get("text_config").unwrap_or(&j);
    let start = root.get("loop_start_layer").and_then(Json::as_u64)?;
    let end = root.get("loop_end_layer").and_then(Json::as_u64)?;
    let (s, e) = (usize::try_from(start).ok()?, usize::try_from(end).ok()?);
    (s <= e).then_some(s..e)
}

pub fn run(args: &ApplyEditArgs) -> Result<()> {
    let bundle = parse_edit_bundle_safetensors(&args.edit)?;
    let loop_layers = args
        .loop_layers
        .clone()
        .or_else(|| detect_loop_layers_from_config(&args.model));
    let opts = PatchEditBundleOpts {
        region_scale: EditRegionScale {
            default_scale: args.prelude_gain,
            loop_layers,
            loop_scale: args.loop_gain,
            coda_scale: args.coda_gain,
            mtp_scale: args.mtp_gain,
        },
        mxfp8_opts: Mxfp8FeedbackOpts {
            rounds: args.rounds,
            max_scale_bump: args.max_scale_bump,
        },
        include_mtp: args.include_mtp,
    };
    let report = patch_safetensors_dir_from_edit_bundle(&args.model, &bundle, &args.out, &opts)?;
    let report_path = args.out.join("wsp_patch_report.json");
    let report_json = format_patch_report_json(&args.model, &args.edit, &args.out, &report);
    write_atomic_file(&report_path, "patch-report", report_json.as_bytes(), &[])?;

    let total_raised: usize = report.tensors.iter().map(|t| t.audit.blocks_bumped).sum();
    let total_blocks: usize = report.tensors.iter().map(|t| t.audit.total_blocks).sum();
    let mut min_gain = f64::INFINITY;
    let mut max_gain = f64::NEG_INFINITY;
    for t in &report.tensors {
        if t.audit.target_gain_min < min_gain {
            min_gain = t.audit.target_gain_min;
        }
        if t.audit.target_gain_max > max_gain {
            max_gain = t.audit.target_gain_max;
        }
    }
    if report.tensors.is_empty() {
        min_gain = 1.0;
        max_gain = 1.0;
    }
    println!(
        "wsp apply-edit: patched {} tensors across {} shards ({} untouched shards cloned), gain=[{:.4}, {:.4}], raised_blocks={}/{}, report={}",
        report.tensors.len(),
        report.shards_patched,
        report.shards_cloned,
        min_gain,
        max_gain,
        total_raised,
        total_blocks,
        report_path.display()
    );
    Ok(())
}

pub fn run_cli(raw_args: &[String]) -> Result<()> {
    match parse_args(raw_args) {
        Ok(None) => {
            println!("{HELP}");
            Ok(())
        }
        Ok(Some(parsed)) => run(&parsed),
        Err(msg) => die_usage(&msg),
    }
}
