//! `rustymetal wsp discover` CLI subcommand (`M8 bin -> M6 wsp`).

use rustymetal::Device;
use rustymetal::json::Json;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::wsp::{
    DEFAULT_DISCOVER_MAX_RANK, DEFAULT_DISCOVER_RANK, DISCOVER_MOE_CHUNK_TOKENS, DiscoverOpts,
    run_streaming_discover_dir,
};
use std::path::PathBuf;

const USAGE: &str = "usage: rustymetal wsp discover --model <dir> --harmful <h.jsonl> --benign <b.jsonl> --rank <4> --out <edit> [--max-rank 16] [--batch-size 64] [--seq-len 128] [--moe-chunk-tokens 8192] [--cpu] [--skip-preflight] [--trace-peak-mem]";

const HELP: &str = "\
rustymetal wsp discover — Stream one ExecMode::Exact contrastive pass (F_NOCACHE, zero mmap) and write wsp-lowrank-edit-v1

usage:
  rustymetal wsp discover --model <dir> --harmful <h.jsonl> --benign <b.jsonl> --rank <4> --out <edit> [--max-rank 16] [--batch-size 64] [--seq-len 128] [--moe-chunk-tokens 8192] [--cpu] [--skip-preflight] [--trace-peak-mem]

options:
  --model <dir>            GLM-5.4 (glm_loop) safetensors model directory (required)
  --harmful <file>         JSONL or line-delimited harmful prompts file (required)
  --benign <file>          JSONL or line-delimited benign prompts file (required)
  --rank <R>               Low-rank SVD rank R in 1..=max-rank (default: 4)
  --max-rank <M>           Maximum permitted SVD rank (default: 16)
  --out <file>             Output wsp-lowrank-edit-v1 safetensors path (required; atomic write)
  --batch-size <B>         Maximum prompt batch size B >= 1 per polarity (default: 64)
  --seq-len <S>            Sequence length S >= 1 (default: 128)
  --moe-chunk-tokens <M>   MoE activation chunk cap M >= 1 (default: 8192)
  --cpu                    Run on CPU reference stream (0-ULP identical to GPU)
  --skip-preflight         Override Metal wired-limit preflight refusal
  --trace-peak-mem         Sample PeakMemTracer and print summary to stderr
  -h, --help               Print this help and exit";

fn die_usage(msg: &str) -> ! {
    eprintln!("wsp discover: {msg}\n{USAGE}");
    std::process::exit(2);
}

fn parse_usize(flag: &str, raw: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(v) => v,
        Err(_) => die_usage(&format!("{flag} must be a non-negative integer, got {raw:?}")),
    }
}

fn parse_pos_usize(flag: &str, raw: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(v) if v >= 1 => v,
        _ => die_usage(&format!("{flag} must be an integer >= 1, got {raw:?}")),
    }
}

pub fn run_cli(args: Vec<String>) {
    let mut model_dir: Option<PathBuf> = None;
    let mut harmful_path: Option<PathBuf> = None;
    let mut benign_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut rank: usize = DEFAULT_DISCOVER_RANK;
    let mut max_rank: usize = DEFAULT_DISCOVER_MAX_RANK;
    let mut batch_size: usize = 64;
    let mut seq_len: usize = 128;
    let mut moe_chunk_tokens: usize = DISCOVER_MOE_CHUNK_TOKENS;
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
            "--harmful" => harmful_path = Some(PathBuf::from(next_val("--harmful", &mut i))),
            "--benign" => benign_path = Some(PathBuf::from(next_val("--benign", &mut i))),
            "--out" => out_path = Some(PathBuf::from(next_val("--out", &mut i))),
            "--rank" => {
                let v = next_val("--rank", &mut i);
                rank = parse_usize("--rank", &v);
            }
            "--max-rank" => {
                let v = next_val("--max-rank", &mut i);
                max_rank = parse_usize("--max-rank", &v);
            }
            "--batch-size" => {
                let v = next_val("--batch-size", &mut i);
                batch_size = parse_pos_usize("--batch-size", &v);
            }
            "--seq-len" => {
                let v = next_val("--seq-len", &mut i);
                seq_len = parse_pos_usize("--seq-len", &v);
            }
            "--moe-chunk-tokens" => {
                let v = next_val("--moe-chunk-tokens", &mut i);
                moe_chunk_tokens = parse_pos_usize("--moe-chunk-tokens", &v);
            }
            "--cpu" => device = Device::Cpu,
            "--skip-preflight" => skip_preflight = true,
            "--trace-peak-mem" => trace_peak_mem = true,
            other => {
                if let Some(v) = other.strip_prefix("--model=") {
                    model_dir = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--harmful=") {
                    harmful_path = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--benign=") {
                    benign_path = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--out=") {
                    out_path = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--rank=") {
                    rank = parse_usize("--rank", v);
                } else if let Some(v) = other.strip_prefix("--max-rank=") {
                    max_rank = parse_usize("--max-rank", v);
                } else if let Some(v) = other.strip_prefix("--batch-size=") {
                    batch_size = parse_pos_usize("--batch-size", v);
                } else if let Some(v) = other.strip_prefix("--seq-len=") {
                    seq_len = parse_pos_usize("--seq-len", v);
                } else if let Some(v) = other.strip_prefix("--moe-chunk-tokens=") {
                    moe_chunk_tokens = parse_pos_usize("--moe-chunk-tokens", v);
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
    let Some(harmful_path) = harmful_path else {
        die_usage("missing required --harmful <h.jsonl>");
    };
    let Some(benign_path) = benign_path else {
        die_usage("missing required --benign <b.jsonl>");
    };
    let Some(out_path) = out_path else {
        die_usage("missing required --out <edit>");
    };

    let tracer = trace_peak_mem.then(PeakMemTracer::start);
    let opts = DiscoverOpts {
        model_dir,
        harmful_path,
        benign_path,
        out_path,
        rank,
        max_rank,
        batch_size,
        seq_len,
        moe_chunk_tokens,
        device,
        skip_preflight,
    };

    match run_streaming_discover_dir(&opts) {
        Ok(rep) => {
            if let Some(t) = tracer {
                t.sample_now();
                let summary = t.finish();
                eprintln!("{}", summary.summary_line());
            }
            let summary_json = Json::Object(vec![
                ("format".into(), Json::String(rep.meta.format)),
                ("out".into(), Json::String(rep.out_path.display().to_string())),
                ("rank".into(), Json::from_u64(rep.meta.rank as u64)),
                ("target_count".into(), Json::from_u64(rep.target_count as u64)),
                ("w0_sha256".into(), Json::String(rep.meta.w0_sha256)),
                ("exec_mode".into(), Json::String(rep.meta.exec_mode)),
                ("slot_bytes".into(), Json::from_u64(rep.slot_bytes as u64)),
                ("peak_accum_bytes".into(), Json::from_u64(rep.peak_accum_bytes as u64)),
            ]);
            println!("{}", summary_json.to_json());
        }
        Err(e) => {
            if let Some(t) = tracer {
                let _ = t.finish();
            }
            eprintln!("wsp discover: {e}");
            std::process::exit(1);
        }
    }
}

#[allow(dead_code)]
fn main() {
    run_cli(std::env::args().skip(1).collect());
}
