//! `rustymetal wsp probe-depth` CLI subcommand: cacheless Exact-tier mid-layer logit-lens &
//! T0 `f64` Information Gain Deficit (`IGD`) audit (`docs/FP_CONTRACT_WSP.md` §12.4).

use super::build_cov::parse_layers_spec;
use super::common::load_wsp_model;
use super::{HELP, die_usage, load_spans_or_die, next_val};
use rustymetal::wsp::miner::LabeledContrastiveSpan;
use rustymetal::wsp::{
    DEFAULT_IGD_WARN_THRESHOLD, apply_wsp_patch_file_with_routed_experts, check_write_destination,
    check_wsp_patch_model_path, probe_depth_t0, write_atomic_file,
};
use rustymetal::{Device, Error, Result};
use std::path::PathBuf;

pub struct ProbeDepthArgs {
    pub model: PathBuf,
    pub spans: PathBuf,
    pub records: Vec<LabeledContrastiveSpan>,
    pub layers: Option<Vec<usize>>,
    pub wsp_patch: Option<PathBuf>,
    pub allow_routed_experts: bool,
    pub igd_warn: f64,
    pub out: Option<PathBuf>,
    pub device: Device,
}

pub fn parse(args: &[String]) -> ProbeDepthArgs {
    let mut model: Option<PathBuf> = None;
    let mut spans: Option<PathBuf> = None;
    let mut layers: Option<Vec<usize>> = None;
    let mut wsp_patch: Option<PathBuf> = None;
    let mut allow_routed_experts = false;
    let mut igd_warn: f64 = DEFAULT_IGD_WARN_THRESHOLD;
    let mut out: Option<PathBuf> = None;
    let mut device = Device::Gpu;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut it, "--model"))),
            "--spans" => spans = Some(PathBuf::from(next_val(&mut it, "--spans"))),
            "--layers" => {
                let raw = next_val(&mut it, "--layers");
                match parse_layers_spec(raw, "--layers") {
                    Ok(ls) => layers = Some(ls),
                    Err(e) => die_usage(&e.to_string()),
                }
            }
            "--wsp-patch" => wsp_patch = Some(PathBuf::from(next_val(&mut it, "--wsp-patch"))),
            "--allow-routed-experts" => allow_routed_experts = true,
            "--igd-warn" => {
                let raw = next_val(&mut it, "--igd-warn");
                let f: f64 = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--igd-warn must be finite, got {raw:?}"))
                });
                if !f.is_finite() {
                    die_usage(&format!("--igd-warn must be finite, got {raw:?}"));
                }
                igd_warn = f;
            }
            "--out" => out = Some(PathBuf::from(next_val(&mut it, "--out"))),
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }

    let (Some(model), Some(spans)) = (model, spans) else {
        die_usage("probe-depth requires --model and --spans");
    };
    if allow_routed_experts && wsp_patch.is_none() {
        die_usage("--allow-routed-experts requires --wsp-patch");
    }
    if wsp_patch.is_some()
        && !super::common::is_gguf_path(&model)
        && let Err(e) = check_wsp_patch_model_path(&model)
    {
        die_usage(&e.to_string());
    }
    let records = load_spans_or_die("--spans", &spans);
    for rec in &records {
        if rec.neg_span.0 == 0 {
            die_usage("wsp-probe: span starts at 0; next-token logprob needs a predecessor");
        }
    }
    if let Some(out_p) = out.as_deref() {
        let mut inputs = vec![spans.as_path()];
        if let Some(wp) = wsp_patch.as_deref() {
            inputs.push(wp);
        }
        if let Err(e) = check_write_destination(out_p, &inputs) {
            die_usage(&e.to_string());
        }
    }
    ProbeDepthArgs { model, spans, records, layers, wsp_patch, allow_routed_experts, igd_warn, out, device }
}

pub fn run(args: &ProbeDepthArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    super::common::check_gguf_wsp_patch(&args.model, args.wsp_patch.as_deref(), offload);
    let (mut model, _) = load_wsp_model(&args.model, args.device, false, offload)?;
    if let Some(wp) = args.wsp_patch.as_deref() {
        let _ = apply_wsp_patch_file_with_routed_experts(
            &mut model,
            &args.model,
            wp,
            args.allow_routed_experts,
        )?;
    }
    let rep = probe_depth_t0(&model, &args.records, args.layers.as_deref(), args.igd_warn)?;
    let json_text = rep.to_json();
    if let Some(out_p) = args.out.as_deref() {
        let mut inputs = vec![args.model.as_path(), args.spans.as_path()];
        inputs.extend(offload.ple_shards());
        if let Some(wp) = args.wsp_patch.as_deref() {
            inputs.push(wp);
        }
        write_atomic_file(out_p, "probe", json_text.as_bytes(), &inputs)?;
        println!("{}", out_p.display());
    } else {
        println!("{json_text}");
    }
    let _ = Error::InvalidArgument;
    Ok(())
}
