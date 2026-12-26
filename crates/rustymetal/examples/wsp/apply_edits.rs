//! Unified `rustymetal wsp apply-edits` subcommand:
//! - Auto-detects `--model` (HF safetensors directory vs `.gguf`) and `--edits`
//!   (`edits.json` v2/v3, `session_state.json` v1, or `edit.safetensors`).
//! - For `edit.safetensors` onto an HF safetensors directory: runs strictly zero-GPU streaming
//!   APFS CoW shard patching (`< 650 MiB` peak RAM), writing `wsp_patch_report.json`
//!   (`wsp_patch_digest` + per-tensor `Mxfp8FeedbackAudit`) and `patch_manifest.json` under
//!   `--dirty-shards-only`.
//! - For `edits.json` / `session_state.json`: replays ordered `ops[]` deterministically onto
//!   dense/mixed-float checkpoints (`save_patched_safetensors_with_metadata` or
//!   `save_patched_gguf_cow`).

use super::common::{is_gguf_path, load_wsp_model};
use super::die_usage;
use rustymetal::finetune::export::{
    MIXED_HF_SAVE_CHECKPOINT_ERR, check_patched_export_dirs, is_quantized_or_mixed_hf_dir,
};
use rustymetal::finetune::{PatchOpts, save_patched_safetensors_with_metadata};
use rustymetal::json::{self, Json};
use rustymetal::wsp::report::{collect_patched_tensors, parse_edits_json_v2};
use rustymetal::wsp::{
    EditRegionScale, MAX_WSP_JSON_BYTES, Mxfp8FeedbackOpts, ParsedSessionState,
    PatchEditBundleOpts, SESSION_JSON_FORMAT, WeightEditSession,
    detach_mapped_float_wsp_targets, format_patch_manifest_json, format_patch_report_json,
    parse_edit_bundle_safetensors, read_bounded_utf8, save_patched_gguf_cow,
};
use rustymetal::{Device, Error, Result};
use std::ops::Range;
use std::path::{Path, PathBuf};

pub struct ApplyEditsArgs {
    pub model: PathBuf,
    pub edits: PathBuf,
    pub out: PathBuf,
    pub scale: f64,
    pub loop_scale: Option<f64>,
    pub coda_scale: Option<f64>,
    pub mtp_scale: Option<f64>,
    pub loop_layers: Option<Range<usize>>,
    pub feedback_rounds: usize,
    pub max_scale_bump: u8,
    pub include_mtp: bool,
    pub copy_shards: bool,
    pub dirty_shards_only: bool,
    pub allow_routed_experts: bool,
    pub low_mem: bool,
    pub device: Device,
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

fn is_safetensors_path(p: &Path) -> bool {
    p.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

fn is_session_json(root: &Json) -> bool {
    root.get("format").and_then(Json::as_str) == Some(SESSION_JSON_FORMAT)
        || (root.get("w0_identity").is_some()
            && root.get("schema_version").and_then(Json::as_u64).is_some())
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

pub fn parse(args: &[String]) -> ApplyEditsArgs {
    let mut model: Option<PathBuf> = None;
    let mut edits: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut scale = 1.0_f64;
    let mut scale_set = false;
    let mut loop_scale: Option<f64> = None;
    let mut coda_scale: Option<f64> = None;
    let mut mtp_scale: Option<f64> = None;
    let mut loop_layers: Option<Range<usize>> = None;
    let mut feedback_rounds = 4usize;
    let mut feedback_rounds_set = false;
    let mut max_scale_bump = 1u8;
    let mut max_scale_bump_set = false;
    let mut include_mtp = true;
    let mut copy_shards = false;
    let mut dirty_shards_only = false;
    let mut allow_routed_experts = false;
    let mut low_mem = false;
    let mut device = Device::Gpu;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let take = |it: &mut std::slice::Iter<'_, String>, flag: &str| -> String {
            it.next()
                .cloned()
                .unwrap_or_else(|| die_usage(&format!("{flag} requires a value")))
        };
        if let Some(v) = arg.strip_prefix("--model=") {
            model = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--edits=") {
            edits = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--out=") {
            out = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--scale=") {
            scale = parse_finite_f64("--scale", v).unwrap_or_else(|e| die_usage(&e));
            scale_set = true;
        } else if let Some(v) = arg.strip_prefix("--loop-scale=") {
            loop_scale = Some(parse_finite_f64("--loop-scale", v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--coda-scale=") {
            coda_scale = Some(parse_finite_f64("--coda-scale", v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--mtp-scale=") {
            mtp_scale = Some(parse_finite_f64("--mtp-scale", v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--loop-layers=") {
            loop_layers = Some(parse_range(v).unwrap_or_else(|e| die_usage(&e)));
        } else if let Some(v) = arg.strip_prefix("--feedback-rounds=") {
            feedback_rounds = v
                .parse()
                .unwrap_or_else(|_| die_usage(&format!("--feedback-rounds must be 1..=16, got {v:?}")));
            feedback_rounds_set = true;
        } else if let Some(v) = arg.strip_prefix("--max-scale-bump=") {
            max_scale_bump = v
                .parse()
                .unwrap_or_else(|_| die_usage(&format!("--max-scale-bump must be u8, got {v:?}")));
            max_scale_bump_set = true;
        } else {
            match arg.as_str() {
                "-h" | "--help" => {
                    println!("{}", super::HELP);
                    std::process::exit(0);
                }
                "--model" => model = Some(PathBuf::from(take(&mut it, "--model"))),
                "--edits" => edits = Some(PathBuf::from(take(&mut it, "--edits"))),
                "--out" => out = Some(PathBuf::from(take(&mut it, "--out"))),
                "--scale" => {
                    let v = take(&mut it, "--scale");
                    scale = parse_finite_f64("--scale", &v).unwrap_or_else(|e| die_usage(&e));
                    scale_set = true;
                }
                "--loop-scale" => {
                    let v = take(&mut it, "--loop-scale");
                    loop_scale = Some(parse_finite_f64("--loop-scale", &v).unwrap_or_else(|e| die_usage(&e)));
                }
                "--coda-scale" => {
                    let v = take(&mut it, "--coda-scale");
                    coda_scale = Some(parse_finite_f64("--coda-scale", &v).unwrap_or_else(|e| die_usage(&e)));
                }
                "--mtp-scale" => {
                    let v = take(&mut it, "--mtp-scale");
                    mtp_scale = Some(parse_finite_f64("--mtp-scale", &v).unwrap_or_else(|e| die_usage(&e)));
                }
                "--loop-layers" => {
                    let v = take(&mut it, "--loop-layers");
                    loop_layers = Some(parse_range(&v).unwrap_or_else(|e| die_usage(&e)));
                }
                "--feedback-rounds" => {
                    let v = take(&mut it, "--feedback-rounds");
                    feedback_rounds = v.parse().unwrap_or_else(|_| {
                        die_usage(&format!("--feedback-rounds must be 1..=16, got {v:?}"))
                    });
                    feedback_rounds_set = true;
                }
                "--max-scale-bump" => {
                    let v = take(&mut it, "--max-scale-bump");
                    max_scale_bump = v.parse().unwrap_or_else(|_| {
                        die_usage(&format!("--max-scale-bump must be u8, got {v:?}"))
                    });
                    max_scale_bump_set = true;
                }
                "--no-mtp" => include_mtp = false,
                "--copy-shards" => copy_shards = true,
                "--dirty-shards-only" => dirty_shards_only = true,
                "--allow-routed-experts" => allow_routed_experts = true,
                "--low-mem" => low_mem = true,
                "--cpu" => device = Device::Cpu,
                other => die_usage(&format!("unknown option {other:?}")),
            }
        }
    }

    if feedback_rounds == 0 || feedback_rounds > 16 {
        die_usage(&format!("--feedback-rounds must be in 1..=16, got {feedback_rounds}"));
    }
    let (Some(model), Some(edits), Some(out)) = (model, edits, out) else {
        die_usage("apply-edits requires --model, --edits, and --out");
    };
    if dirty_shards_only && is_gguf_path(&model) {
        die_usage("--dirty-shards-only requires a safetensors directory --model (not .gguf)");
    }
    if !is_safetensors_path(&edits) {
        if dirty_shards_only {
            die_usage("--dirty-shards-only requires a .safetensors --edits bundle");
        }
        if scale_set
            || loop_scale.is_some()
            || coda_scale.is_some()
            || mtp_scale.is_some()
            || loop_layers.is_some()
        {
            die_usage(
                "--scale/--loop-scale/--coda-scale/--mtp-scale/--loop-layers require a .safetensors --edits bundle",
            );
        }
        if !include_mtp {
            die_usage("--no-mtp requires a .safetensors --edits bundle");
        }
        if feedback_rounds_set || max_scale_bump_set {
            die_usage("--feedback-rounds/--max-scale-bump require a .safetensors --edits bundle");
        }
    }
    // Preserve fail-closed mixed-HF refusal for JSON replay; `.safetensors` edit bundles support
    // quantized/mixed HF dirs (MXFP8, FP8+F32Scale, BF16 spine) natively with zero GPU init.
    if !is_safetensors_path(&edits) && !is_gguf_path(&model) && is_quantized_or_mixed_hf_dir(&model) {
        die_usage(MIXED_HF_SAVE_CHECKPOINT_ERR);
    }

    ApplyEditsArgs {
        model,
        edits,
        out,
        scale,
        loop_scale,
        coda_scale,
        mtp_scale,
        loop_layers,
        feedback_rounds,
        max_scale_bump,
        include_mtp,
        copy_shards,
        dirty_shards_only,
        allow_routed_experts,
        low_mem,
        device,
    }
}

fn build_region_scale(args: &ApplyEditsArgs) -> EditRegionScale {
    let loop_layers = args
        .loop_layers
        .clone()
        .or_else(|| (!is_gguf_path(&args.model)).then(|| detect_loop_layers_from_config(&args.model)).flatten());
    EditRegionScale {
        default_scale: args.scale,
        loop_layers,
        loop_scale: args.loop_scale.unwrap_or(args.scale),
        coda_scale: args.coda_scale.unwrap_or(args.scale),
        mtp_scale: args.mtp_scale.unwrap_or(args.scale),
    }
}

fn run_edit_bundle_safetensors_dir(args: &ApplyEditsArgs) -> Result<()> {
    let bundle = parse_edit_bundle_safetensors(&args.edits)?;
    let opts = PatchEditBundleOpts {
        region_scale: build_region_scale(args),
        mxfp8_opts: Mxfp8FeedbackOpts {
            rounds: args.feedback_rounds,
            max_scale_bump: args.max_scale_bump,
        },
        include_mtp: args.include_mtp,
        copy_shards: args.copy_shards,
        dirty_shards_only: args.dirty_shards_only,
        allow_routed_experts: args.allow_routed_experts,
    };
    let _report = opts.patch_safetensors_dir_with_sidecars(
        &args.model,
        &bundle,
        &args.out,
        |report| {
            let mut sidecars = vec![(
                "wsp_patch_report.json".to_string(),
                format_patch_report_json(&args.model, &args.edits, &args.out, report).into_bytes(),
            )];
            if args.dirty_shards_only {
                sidecars.push((
                    "patch_manifest.json".to_string(),
                    format_patch_manifest_json(&args.model, &args.edits, report).into_bytes(),
                ));
            }
            Ok(sidecars)
        },
    )?;
    println!("{}", args.out.display());
    Ok(())
}

pub fn run(args: &ApplyEditsArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    if !is_gguf_path(&args.model) && !offload.is_default() {
        return Err(Error::InvalidArgument("wsp: --ple and --offload require a GGUF model".into()));
    }
    if is_safetensors_path(&args.edits) {
        if !is_gguf_path(&args.model) {
            return run_edit_bundle_safetensors_dir(args);
        }
        if args.low_mem {
            rustymetal::alloc::set_max_cached_bytes(256 << 20);
        }
        let bundle = parse_edit_bundle_safetensors(&args.edits)?;
        let region_scale = build_region_scale(args);
        let (mut model, _) = load_wsp_model(&args.model, args.device, false, offload)?;
        detach_mapped_float_wsp_targets(&mut model)?;
        let mut session = WeightEditSession::new(&model)?;
        session.set_allow_routed_experts(args.allow_routed_experts);
        let _ = session.apply_edit_bundle(&mut model, &bundle, &region_scale, args.include_mtp)?;
        if args.low_mem {
            rustymetal::alloc::clear_cache();
        }
        let _ = save_patched_gguf_cow(&args.model, &args.out, &model, &session)?;
        println!("{}", args.out.display());
        return Ok(());
    }

    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    let edits_text = read_bounded_utf8(&args.edits, MAX_WSP_JSON_BYTES)?;
    let root = json::parse(&edits_text)?;
    let is_session = is_session_json(&root);
    if is_session {
        if is_gguf_path(&args.model) {
            return Err(Error::Unsupported(
                "apply-edits: session_state.json replay onto .gguf requires edits.json or edit.safetensors".into(),
            ));
        }
        let _ = ParsedSessionState::from_file(&args.edits)?;
    } else {
        let _ = parse_edits_json_v2(&edits_text)?;
    }

    if is_gguf_path(&args.model) {
        let (mut model, _) = load_wsp_model(&args.model, args.device, false, offload)?;
        let session = WeightEditSession::replay_edits_json_with_routed_experts(
            &mut model,
            None,
            &edits_text,
            args.allow_routed_experts,
        )?;
        if args.low_mem {
            rustymetal::alloc::clear_cache();
        }
        let _ = save_patched_gguf_cow(&args.model, &args.out, &model, &session)?;
        println!("{}", args.out.display());
        return Ok(());
    }

    if !args.model.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            args.model.display()
        )));
    }
    let _ = check_patched_export_dirs(&args.model, &args.out)?;
    let (mut model, _) = load_wsp_model(&args.model, args.device, false, offload)?;
    let session = if is_session {
        WeightEditSession::load_state_with_routed_experts(
            &mut model,
            &args.edits,
            args.allow_routed_experts,
        )?
    } else {
        WeightEditSession::replay_edits_json_with_routed_experts(
            &mut model,
            Some(&args.model),
            &edits_text,
            args.allow_routed_experts,
        )?
    };
    if args.low_mem {
        rustymetal::alloc::clear_cache();
    }
    let patches = collect_patched_tensors(&model, &args.model, &session)?;
    let digest_hex = rustymetal::sha256::format_hex(&session.ops_digest());
    let extra: Vec<(&str, &str)> = if session.edit_count() > 0 {
        vec![(rustymetal::wsp::WSP_EXPORT_METADATA_KEY, digest_hex.as_str())]
    } else {
        Vec::new()
    };
    save_patched_safetensors_with_metadata(
        &args.model,
        &args.out,
        &patches,
        &PatchOpts { copy_shards: args.copy_shards },
        &extra,
    )?;
    println!("{}", args.out.display());
    Ok(())
}
