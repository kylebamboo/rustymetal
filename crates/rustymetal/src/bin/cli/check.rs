//! `rustymetal check`: context-free, zero-`mmap` header diagnostics, SM capability matrix,
//! WDDM/Linux/Metal VRAM budgeting, and inline MTP squeeze advice (`M8 bin/cli/check.rs`).
//!
//! Performs zero Layers 2–6 config, environment, `models-config`, daemon, or `tune_profile.json`
//! reads. Usage errors emit exactly one LF-terminated line on stderr with empty stdout and exit 2.

use rustymetal::ExecMode;
use rustymetal::kvcache::{KvQuant, parse_kv_quant};
use rustymetal::preflight::check::{
    CheckReport, CheckRequest, DeviceRequest, inspect_and_diagnose, render_json, render_text,
};
use std::path::PathBuf;

pub const DEFAULT_CTX_SIZE: usize = 32768;

pub const HELP: &str = "\
rustymetal check — Header-only model diagnostics, SM capability & VRAM budget check

usage:
  rustymetal check <path> [options]
  rustymetal check -m <PATH> [options]

options:
  -m, --model <PATH>       Model path (.gguf, .safetensors, or safetensors/Sushi directory)
  --device <TARGET>        Target backend: auto (default), metal, sm_90, sm_100, sm_120
  -c, --ctx-size <N>       Context tokens for KV sizing (alias: --ctx; default: 32768, integer >= 2)
  --kv-quant <MODE>        KV cache quantisation: none (default), auto, q8, q4, tq4, tq-k8v4, tq-k4v2, tq-k3v2
  --json                   Emit schema-v1 JSON report on stdout (empty stderr)
  -h, --help               Print this help and exit

exit codes:
  0  AUTO_TUNED or SUBOPTIMAL_FALLBACK
  1  BLOCKED (header/scale/arch/KV/floor/VRAM/device blocker)
  2  CLI usage error

Header-only (0 mmap, 0 MTLDevice/CUcontext init); reads zero config/env/profile files.";

/// Parsed `rustymetal check` CLI invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckCommand {
    Help,
    Run(CheckCliArgs),
}

/// Validated arguments for running [`inspect_and_diagnose`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckCliArgs {
    pub path: PathBuf,
    pub device: DeviceRequest,
    pub ctx_size: usize,
    pub kv_quant: Option<KvQuant>,
    pub json: bool,
}

impl CheckCliArgs {
    pub fn to_request(&self) -> CheckRequest {
        CheckRequest {
            path: self.path.clone(),
            device: self.device,
            ctx_tokens: Some(self.ctx_size),
            kv_quant: self.kv_quant,
            slots: 1,
            exec_mode: ExecMode::Fast,
            prefill_chunk: 512,
        }
    }
}

/// Parse `rustymetal check` arguments left-to-right with zero filesystem or device I/O.
///
/// Returns `Err(single_line_message)` (without trailing LF) for exit-2 usage errors.
pub fn parse_args(args: &[String]) -> Result<CheckCommand, String> {
    let mut model: Option<String> = None;
    let mut device: Option<DeviceRequest> = None;
    let mut ctx_size: Option<usize> = None;
    let mut kv_quant: Option<Option<KvQuant>> = None;
    let mut json = false;
    let mut help = false;
    let mut after_double_dash = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        i += 1;

        if after_double_dash {
            if model.is_some() {
                return Err("check: duplicate model path (pass <path> or -m/--model PATH once)".into());
            }
            model = Some(arg.clone());
            continue;
        }
        if arg == "--" {
            after_double_dash = true;
            continue;
        }
        if !arg.starts_with('-') || arg == "-" {
            if model.is_some() {
                return Err("check: duplicate model path (pass <path> or -m/--model PATH once)".into());
            }
            model = Some(arg.clone());
            continue;
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg.as_str(), None),
        };

        match flag {
            "-h" | "--help" => {
                if inline_val.is_some() {
                    return Err("check: --help does not take a value".into());
                }
                if help {
                    return Err("check: duplicate option --help".into());
                }
                help = true;
            }
            "--json" => {
                if inline_val.is_some() {
                    return Err("check: --json does not take a value".into());
                }
                if json {
                    return Err("check: duplicate option --json".into());
                }
                json = true;
            }
            "-m" | "--model" => {
                if model.is_some() {
                    return Err("check: duplicate model path (pass <path> or -m/--model PATH once)".into());
                }
                let val = take_value("--model", inline_val, args, &mut i)?;
                model = Some(val.to_string());
            }
            "--device" => {
                if device.is_some() {
                    return Err("check: duplicate option --device".into());
                }
                let val = take_value("--device", inline_val, args, &mut i)?;
                let parsed = DeviceRequest::parse(val).ok_or_else(|| {
                    format!(
                        "check: invalid --device {val:?} (expected auto|metal|sm_90|sm_100|sm_120)"
                    )
                })?;
                device = Some(parsed);
            }
            "-c" | "--ctx-size" | "--ctx" => {
                if ctx_size.is_some() {
                    return Err("check: duplicate option --ctx-size".into());
                }
                let val = take_value("--ctx-size", inline_val, args, &mut i)?;
                let n = val
                    .parse::<usize>()
                    .ok()
                    .filter(|&v| v >= 2)
                    .ok_or_else(|| "check: --ctx-size must be an integer >= 2".to_string())?;
                ctx_size = Some(n);
            }
            "--kv-quant" => {
                if kv_quant.is_some() {
                    return Err("check: duplicate option --kv-quant".into());
                }
                let val = take_value("--kv-quant", inline_val, args, &mut i)?;
                if val == "q8_0" {
                    return Err(
                        "check: invalid --kv-quant \"q8_0\" (use q8 for KV cache quantisation)"
                            .into(),
                    );
                }
                let parsed = parse_kv_quant(val).map_err(|_| {
                    format!(
                        "check: invalid --kv-quant {val:?} (expected auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2)"
                    )
                })?;
                kv_quant = Some(parsed);
            }
            _ => {
                return Err(format!("check: unknown option {flag:?}"));
            }
        }
    }

    if help {
        return Ok(CheckCommand::Help);
    }
    let Some(path) = model else {
        return Err("check: expected a model path (pass <path> or -m/--model PATH)".into());
    };
    Ok(CheckCommand::Run(CheckCliArgs {
        path: PathBuf::from(path),
        device: device.unwrap_or(DeviceRequest::Auto),
        ctx_size: ctx_size.unwrap_or(DEFAULT_CTX_SIZE),
        kv_quant: kv_quant.unwrap_or(None),
        json,
    }))
}

fn is_negative_integer_token(s: &str) -> bool {
    s.len() >= 2 && s.starts_with('-') && s.as_bytes()[1..].iter().all(u8::is_ascii_digit)
}

fn is_flag_like_operand(canonical_flag: &'static str, token: &str) -> bool {
    if token == "--" {
        return true;
    }
    if canonical_flag == "--ctx-size" && is_negative_integer_token(token) {
        return false;
    }
    token.starts_with('-') && token.len() > 1
}

fn take_value<'a>(
    canonical_flag: &'static str,
    inline_val: Option<&'a str>,
    args: &'a [String],
    idx: &mut usize,
) -> Result<&'a str, String> {
    if let Some(v) = inline_val {
        if v.is_empty() || is_flag_like_operand(canonical_flag, v) {
            return Err(format!("check: missing value for {canonical_flag}"));
        }
        return Ok(v);
    }
    let Some(next) = args.get(*idx) else {
        return Err(format!("check: missing value for {canonical_flag}"));
    };
    if next.is_empty() || is_flag_like_operand(canonical_flag, next.as_str()) {
        return Err(format!("check: missing value for {canonical_flag}"));
    }
    *idx += 1;
    Ok(next.as_str())
}

/// Format `(stdout, stderr, exit_code)` for a parsed [`CheckCommand`] and produced [`CheckReport`].
pub fn format_report_output(report: &CheckReport, as_json: bool) -> (String, String, i32) {
    let code = report.status.exit_code();
    if as_json {
        (format!("{}\n", render_json(report)), String::new(), code)
    } else {
        let (out, err) = render_text(report);
        (out, err, code)
    }
}

/// Execute `rustymetal check <args...>` in-process and return `(stdout, stderr, exit_code)`.
pub fn execute_with(
    args: &[String],
    run_inspect: impl FnOnce(&CheckRequest) -> CheckReport,
) -> (String, String, i32) {
    match parse_args(args) {
        Ok(CheckCommand::Help) => (format!("{HELP}\n"), String::new(), 0),
        Ok(CheckCommand::Run(parsed)) => {
            let req = parsed.to_request();
            let report = run_inspect(&req);
            format_report_output(&report, parsed.json)
        }
        Err(msg) => (String::new(), format!("{msg}\n"), 2),
    }
}

pub fn run_cli(args: Vec<String>) {
    let (stdout, stderr, code) = execute_with(&args, inspect_and_diagnose);
    if !stdout.is_empty() {
        print!("{stdout}");
    }
    if !stderr.is_empty() {
        eprint!("{stderr}");
    }
    if code != 0 {
        std::process::exit(code);
    }
}

#[cfg(test)]
#[path = "check_tests.rs"]
mod tests;
