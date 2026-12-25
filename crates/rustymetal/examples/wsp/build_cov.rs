//! `rustymetal wsp build-cov` CLI subcommand: streams corpus activations into a deterministic
//! `RMXWCOV\0` v1 `.cov` covariance cache (`docs/FP_CONTRACT_WSP.md` §12.1).

use super::common::load_wsp_model;
use super::{HELP, die_usage, next_val};
use rustymetal::wsp::{
    COV_MICROBATCH_TOKENS, CovBuildConfig, CovTargetMode, build_cov_cache, check_write_destination,
};
use rustymetal::{Device, Error, Result};
use std::path::PathBuf;

pub struct BuildCovArgs {
    pub model: PathBuf,
    pub corpus: PathBuf,
    pub save_cov: PathBuf,
    pub target_mode: CovTargetMode,
    pub layers: Option<Vec<usize>>,
    pub layer_chunk: Option<usize>,
    pub ctx: usize,
    pub max_tokens: Option<usize>,
    pub device: Device,
}

/// Parse a comma-separated layer spec (`"0,2,4..8"` or `"1-3"`).
pub fn parse_layers_spec(spec: &str, flag: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once("..") {
            let start: usize = a.trim().parse().map_err(|_| {
                Error::InvalidArgument(format!("{flag}: invalid range start in {p:?}"))
            })?;
            let end: usize = b.trim().parse().map_err(|_| {
                Error::InvalidArgument(format!("{flag}: invalid range end in {p:?}"))
            })?;
            if start >= end {
                return Err(Error::InvalidArgument(format!(
                    "{flag}: empty or inverted range {p:?}"
                )));
            }
            out.extend(start..end);
        } else if let Some((a, b)) = p.split_once('-') {
            let start: usize = a.trim().parse().map_err(|_| {
                Error::InvalidArgument(format!("{flag}: invalid range start in {p:?}"))
            })?;
            let end: usize = b.trim().parse().map_err(|_| {
                Error::InvalidArgument(format!("{flag}: invalid range end in {p:?}"))
            })?;
            if start > end {
                return Err(Error::InvalidArgument(format!(
                    "{flag}: inverted range {p:?}"
                )));
            }
            out.extend(start..=end);
        } else {
            let l: usize = p.parse().map_err(|_| {
                Error::InvalidArgument(format!("{flag}: invalid layer index {p:?}"))
            })?;
            out.push(l);
        }
    }
    if out.is_empty() {
        return Err(Error::InvalidArgument(format!("{flag}: no layers specified")));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

pub fn parse(args: &[String]) -> BuildCovArgs {
    let mut model: Option<PathBuf> = None;
    let mut corpus: Option<PathBuf> = None;
    let mut save_cov: Option<PathBuf> = None;
    let mut target_mode = CovTargetMode::Auto;
    let mut layers: Option<Vec<usize>> = None;
    let mut layer_chunk: Option<usize> = None;
    let mut ctx: usize = COV_MICROBATCH_TOKENS;
    let mut max_tokens: Option<usize> = None;
    let mut device = Device::Gpu;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut it, "--model"))),
            "--corpus" => corpus = Some(PathBuf::from(next_val(&mut it, "--corpus"))),
            "--save-cov" => save_cov = Some(PathBuf::from(next_val(&mut it, "--save-cov"))),
            "--target" => {
                let raw = next_val(&mut it, "--target");
                target_mode = match raw {
                    "dense" => CovTargetMode::Dense,
                    "moe" => CovTargetMode::Moe,
                    "auto" => CovTargetMode::Auto,
                    other => die_usage(&format!("--target must be dense|moe|auto, got {other:?}")),
                };
            }
            "--layers" => {
                let raw = next_val(&mut it, "--layers");
                match parse_layers_spec(raw, "--layers") {
                    Ok(ls) => layers = Some(ls),
                    Err(e) => die_usage(&e.to_string()),
                }
            }
            "--layer-chunk" => {
                let raw = next_val(&mut it, "--layer-chunk");
                let n: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--layer-chunk must be >= 1, got {raw:?}"))
                });
                if n == 0 {
                    die_usage("--layer-chunk must be >= 1, got 0");
                }
                layer_chunk = Some(n);
            }
            "--ctx" => {
                let raw = next_val(&mut it, "--ctx");
                let n: usize = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--ctx must be >= 1, got {raw:?}")));
                if n == 0 {
                    die_usage("--ctx must be >= 1, got 0");
                }
                ctx = n;
            }
            "--max-tokens" => {
                let raw = next_val(&mut it, "--max-tokens");
                let n: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--max-tokens must be >= 1, got {raw:?}"))
                });
                if n == 0 {
                    die_usage("--max-tokens must be >= 1, got 0");
                }
                max_tokens = Some(n);
            }
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }

    let (Some(model), Some(corpus), Some(save_cov)) = (model, corpus, save_cov) else {
        die_usage("build-cov requires --model, --corpus, and --save-cov");
    };
    if let Err(e) = check_write_destination(&save_cov, &[corpus.as_path()]) {
        die_usage(&e.to_string());
    }
    BuildCovArgs {
        model,
        corpus,
        save_cov,
        target_mode,
        layers,
        layer_chunk,
        ctx,
        max_tokens,
        device,
    }
}

pub fn run(args: &BuildCovArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    let (model, tok_opt) = load_wsp_model(&args.model, args.device, true, offload)?;
    let tok = tok_opt.ok_or_else(|| Error::InvalidArgument("tokenizer unavailable".into()))?;
    let corpus_text = std::fs::read_to_string(&args.corpus)
        .map_err(|e| Error::Io(format!("{}: {e}", args.corpus.display())))?;
    let tokens = tok.encode(&corpus_text, false)?;
    let cfg = CovBuildConfig {
        target_mode: args.target_mode,
        layers: args.layers.clone(),
        layer_chunk: args.layer_chunk,
        ctx: args.ctx,
        max_tokens: args.max_tokens,
        strip_budget_override: None,
        skip_preflight: false,
    };
    let mut inputs = offload.ple_shards();
    inputs.push(args.corpus.as_path());
    let rep = build_cov_cache(
        &model,
        &tokens,
        Some(&args.model),
        &args.save_cov,
        &inputs,
        &cfg,
    )?;
    println!(
        "{} (entries={}, tokens={}, layer_chunk={}, strip_rows={}, corpus_sha256={})",
        args.save_cov.display(),
        rep.header.entries.len(),
        rep.header.token_count,
        rep.effective_layer_chunk,
        rep.strip_rows,
        rep.header.corpus_sha256
    );
    Ok(())
}
