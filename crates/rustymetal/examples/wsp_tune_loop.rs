use rustymetal::Device;
use rustymetal::wsp::{TuneLoopOpts, run_streaming_tune_loop};

const HELP: &str = "\
rustymetal wsp tune-loop --model <dir> --x0 <x0> --edits <edit> --out <out_dir> [options]

  --model <dir>                GLM-5 loop safetensors checkpoint
  --x0 <x0>                    Cached Exact prelude
  --edits <edit>                Low-rank discover bundle
  --out <out_dir>               Report or exported checkpoint directory
  --loop-scales <csv>           Default 0.25,0.5,0.75,1.0
  --coda-scales <csv>           Default 0.5,1.0
  --mtp-scales <csv>            Default 0.0,0.5,1.0
  --max-kl <f>                  Maximum KL (nats), default 0.08
  --max-router-d-js <f>         Maximum router JS divergence (nats), default 0.015
  --min-p05-snr-db <f>          Minimum Edit-Delta p05 SNR (dB), default 10.0
  --export-shards               Publish winner checkpoint and reports together
  --copy-shards                 Stream copy instead of cloning (--export-shards required)
  --cpu                        Use the CPU backend
  --skip-preflight             Override memory preflight
  --trace-peak-mem              Trace peak memory
  -h, --help                   Show this help
";

fn scales(flag: &str, raw: &str) -> Result<Vec<f32>, String> {
    let mut values = raw
        .split(',')
        .map(|part| {
            let wide = part.trim().parse::<f64>().ok()?;
            let narrow = wide as f32;
            (wide.is_finite() && narrow.is_finite()).then_some(if narrow == 0.0 {
                0.0
            } else {
                narrow
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("wsp tune-loop: {flag} must be a non-empty comma-separated list of finite floats, got {raw:?}"))?;
    values.sort_by(f32::total_cmp);
    values.dedup();
    Ok(values)
}

fn threshold(flag: &str, raw: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 0.0)
        .ok_or_else(|| format!("wsp tune-loop: {flag} must be finite and >= 0, got {raw:?}"))
}

fn parse(args: Vec<String>) -> Result<Option<TuneLoopOpts>, String> {
    let mut opts = TuneLoopOpts::default();
    let mut args = args.into_iter().peekable();
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(f, v)| (f, Some(v)));
        if inline.is_none() {
            match flag {
                "--help" | "-h" => return Ok(None),
                "--export-shards" => {
                    opts.export_shards = true;
                    continue;
                }
                "--copy-shards" => {
                    opts.copy_shards = true;
                    continue;
                }
                "--cpu" => {
                    opts.device = Device::Cpu;
                    continue;
                }
                "--skip-preflight" => {
                    opts.skip_preflight = true;
                    continue;
                }
                "--trace-peak-mem" => {
                    opts.trace_peak_mem = true;
                    continue;
                }
                _ => {}
            }
        }
        let value = |args: &mut std::iter::Peekable<std::vec::IntoIter<String>>| {
            inline
                .map(str::to_owned)
                .or_else(|| args.next_if(|s| !s.starts_with("--")))
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("wsp tune-loop: missing value for {flag}"))
        };
        match flag {
            "--model" => opts.model_dir = value(&mut args)?.into(),
            "--x0" => opts.x0_path = value(&mut args)?.into(),
            "--edits" => opts.edits_path = value(&mut args)?.into(),
            "--out" => opts.out_dir = value(&mut args)?.into(),
            "--loop-scales" => opts.loop_scales = scales(flag, &value(&mut args)?)?,
            "--coda-scales" => opts.coda_scales = scales(flag, &value(&mut args)?)?,
            "--mtp-scales" => opts.mtp_scales = scales(flag, &value(&mut args)?)?,
            "--max-kl" => opts.max_kl = threshold(flag, &value(&mut args)?)?,
            "--max-router-d-js" => opts.max_router_d_js = threshold(flag, &value(&mut args)?)?,
            "--min-p05-snr-db" => opts.min_p05_snr_db = threshold(flag, &value(&mut args)?)?,
            _ => return Err(format!("wsp tune-loop: unknown option {arg:?}")),
        }
    }
    for (path, flag, example) in [
        (&opts.model_dir, "--model", "<dir>"),
        (&opts.x0_path, "--x0", "<x0>"),
        (&opts.edits_path, "--edits", "<edit>"),
        (&opts.out_dir, "--out", "<out_dir>"),
    ] {
        if path.as_os_str().is_empty() {
            return Err(format!("wsp tune-loop: missing required {flag} {example}"));
        }
    }
    if opts.copy_shards && !opts.export_shards {
        return Err("wsp tune-loop: --copy-shards requires --export-shards".into());
    }
    if opts
        .model_dir
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
    {
        return Err("wsp tune-loop: --model expects a safetensors directory (not .gguf)".into());
    }
    Ok(Some(opts))
}

pub fn run_cli(args: Vec<String>) {
    match parse(args) {
        Ok(None) => print!("{HELP}"),
        Ok(Some(opts)) => {
            if let Err(e) = run_streaming_tune_loop(&opts) {
                match e {
                    rustymetal::Error::InvalidArgument(m)
                    | rustymetal::Error::Format(m)
                    | rustymetal::Error::Io(m)
                    | rustymetal::Error::Unsupported(m) => eprintln!("{m}"),
                    other => eprintln!("{other}"),
                }
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}

#[cfg(not(test))]
#[allow(dead_code)]
fn main() {
    run_cli(std::env::args().skip(1).collect());
}
