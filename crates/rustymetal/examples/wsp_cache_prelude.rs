//! `rustymetal wsp cache-prelude` CLI subcommand (`M8 bin -> M6 wsp`).

use rustymetal::Device;
use rustymetal::json::Json;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::wsp::{CachePreludeOpts, run_streaming_prelude_dir};
use std::path::PathBuf;

const USAGE: &str = "usage: rustymetal wsp cache-prelude --model <dir> --prompts <cal.jsonl> --out <x0> [--slot 26] [--batch-size 64] [--seq-len 128] [--cpu] [--skip-preflight] [--trace-peak-mem]";

const HELP: &str = "\
rustymetal wsp cache-prelude — Stream L0..slot-1 under ExecMode::Exact (F_NOCACHE, zero mmap) and write wsp-prelude-v1

usage:
  rustymetal wsp cache-prelude --model <dir> --prompts <cal.jsonl> --out <x0> [--slot 26] [--batch-size 64] [--seq-len 128] [--cpu] [--skip-preflight] [--trace-peak-mem]

options:
  --model <dir>       Safetensors model directory (required)
  --prompts <file>    JSONL or line-delimited calibration prompts file (required)
  --out <file>        Output wsp-prelude-v1 safetensors path (required; atomic write)
  --slot <N>          Number of prelude layers to run (default: loop_start or 26)
  --batch-size <B>    Maximum prompt batch size B >= 1 (default: 64)
  --seq-len <S>       Sequence length S >= 1 (default: 128)
  --cpu               Run on CPU reference stream (0-ULP identical to GPU)
  --skip-preflight    Override Metal wired-limit preflight refusal
  --trace-peak-mem    Sample PeakMemTracer and print summary to stderr
  -h, --help          Print this help and exit";

fn die_usage(msg: &str) -> ! {
    eprintln!("wsp cache-prelude: {msg}\n{USAGE}");
    std::process::exit(2);
}

fn parse_pos_usize(flag: &str, raw: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(v) if v >= 1 => v,
        _ => die_usage(&format!("{flag} must be an integer >= 1, got {raw:?}")),
    }
}

pub fn run_cli(args: Vec<String>) {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut slot: Option<usize> = None;
    let mut batch_size: usize = 64;
    let mut seq_len: usize = 128;
    let mut device = Device::Gpu;
    let mut skip_preflight = false;
    let mut trace_peak_mem = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |flag: &str, idx: &mut usize| -> String {
            *idx += 1;
            match args.get(*idx) {
                Some(v) => v.clone(),
                None => die_usage(&format!("missing value for {flag}")),
            }
        };
        match arg {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "--model" => model_dir = Some(PathBuf::from(next_val("--model", &mut i))),
            "--prompts" => prompts_path = Some(PathBuf::from(next_val("--prompts", &mut i))),
            "--out" => out_path = Some(PathBuf::from(next_val("--out", &mut i))),
            "--slot" => {
                let v = next_val("--slot", &mut i);
                slot = Some(parse_pos_usize("--slot", &v));
            }
            "--batch-size" => {
                let v = next_val("--batch-size", &mut i);
                batch_size = parse_pos_usize("--batch-size", &v);
            }
            "--seq-len" => {
                let v = next_val("--seq-len", &mut i);
                seq_len = parse_pos_usize("--seq-len", &v);
            }
            "--cpu" => device = Device::Cpu,
            "--skip-preflight" => skip_preflight = true,
            "--trace-peak-mem" => trace_peak_mem = true,
            other => {
                if let Some(v) = other.strip_prefix("--model=") {
                    model_dir = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--prompts=") {
                    prompts_path = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--out=") {
                    out_path = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--slot=") {
                    slot = Some(parse_pos_usize("--slot", v));
                } else if let Some(v) = other.strip_prefix("--batch-size=") {
                    batch_size = parse_pos_usize("--batch-size", v);
                } else if let Some(v) = other.strip_prefix("--seq-len=") {
                    seq_len = parse_pos_usize("--seq-len", v);
                } else {
                    die_usage(&format!("unknown option {other:?}"));
                }
            }
        }
        i += 1;
    }

    let Some(model_dir) = model_dir else {
        die_usage("missing required --model <dir>");
    };
    let Some(prompts_path) = prompts_path else {
        die_usage("missing required --prompts <cal.jsonl>");
    };
    let Some(out_path) = out_path else {
        die_usage("missing required --out <x0>");
    };

    let tracer = trace_peak_mem.then(PeakMemTracer::start);
    let opts = CachePreludeOpts {
        model_dir,
        prompts_path,
        out_path,
        slot,
        batch_size,
        seq_len,
        device,
        skip_preflight,
    };

    match run_streaming_prelude_dir(&opts) {
        Ok(rep) => {
            if let Some(t) = tracer {
                t.sample_now();
                let summary = t.finish();
                eprintln!("{}", summary.summary_line());
            }
            let summary_json = Json::Object(vec![
                ("format".into(), Json::String(rep.meta.format)),
                ("out".into(), Json::String(rep.out_path.display().to_string())),
                ("slot".into(), Json::from_u64(rep.meta.slot as u64)),
                (
                    "shape".into(),
                    Json::Array(vec![
                        Json::from_u64(rep.meta.batch_size as u64),
                        Json::from_u64(rep.meta.seq_len as u64),
                        Json::from_u64(rep.meta.hidden_size as u64),
                    ]),
                ),
                ("w0_sha256".into(), Json::String(rep.meta.w0_sha256)),
                ("exec_mode".into(), Json::String(rep.meta.exec_mode)),
                ("slot_bytes".into(), Json::from_u64(rep.slot_bytes as u64)),
            ]);
            println!("{}", summary_json.to_json());
        }
        Err(e) => {
            if let Some(t) = tracer {
                let _ = t.finish();
            }
            eprintln!("wsp cache-prelude: {e}");
            std::process::exit(1);
        }
    }
}

#[allow(dead_code)]
fn main() {
    run_cli(std::env::args().skip(1).collect());
}
