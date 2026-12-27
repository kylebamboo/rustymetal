//! Quantise a dense, hybrid or MoE model on the CPU, from a GGUF file or a Hugging Face
//! safetensors directory, to any type `--help` lists: the K-quant mixes (`q2_k*`, `q3_k_s/m/l`,
//! `q4_k_s/m`, `q5_k_s/m`), the `*_pure` single types, `iq1_s/m`, `iq2_xxs/xs/s/m`, `iq3_xxs`, `iq3_s`, `iq4_nl`, `iq4_xs`, `q6_k`, `q8_0`, the
//! legacy `q4_0/q4_1/q5_0/q5_1`, `mxfp4_moe`, `nvfp4`, `tq1_0`, `tq2_0`, or a plain `f16|bf16|f32` conversion.
//!
//! cargo run --release -p rustymetal --example quantize -- --type TYPE --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral] [--threads N] [--tensor-type NAME=TYPE]
//!
//! - A GGUF input's 2-D weights must be F32, F16 or BF16 (e.g. from the reference quantiser's `F16`, or
//!   the reference converter's `--outtype f16`); norms and other 1-D tensors are copied
//!   unchanged. The encoder is pinned in docs/FP_CONTRACT.md ("GGUF quantisation (encoder)") and
//!   the type rules are in docs/QUANTIZE.md.
//! - A directory input (Llama, Qwen2/Qwen3 dense or MoE, Qwen3.5 hybrid or hybrid-MoE;
//!   F16/BF16/F32 safetensors, tokenizer.json) is
//!   converted as the reference converter does (`rustymetal::hf_to_gguf`). `--type f16|bf16|f32`
//!   only converts (`--outtype`); a quantised type quantises the lossless conversion (F16 or
//!   BF16 if every matrix is, else F32) one tensor at a time as it is read from the shards
//!   (`gguf_quantize::HfSource`): no intermediate GGUF is written, and the output is the same
//!   bytes as converting to a GGUF file first and quantising that.
//! - `--name NAME` sets `general.name` of a directory input. Otherwise it comes from the model
//!   card, `_name_or_path` in config.json, or the directory's name *as given* (Python's
//!   `Path.name`, as the converter does): `--input .` contributes no name, so pass `--name` or
//!   the directory's real path (docs/QUANTIZE_SAFETENSORS.md, "general.name and friends").
//! - `--imatrix` takes the reference imatrix tool's output (GGUF or the legacy `.dat`) and quantises as
//!   the reference quantiser's `--imatrix` does.
//!
//! The output depends only on the input, `--type`, the imatrix and the per-tensor type overrides.

use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::gguf_quantize::{HfSource, QuantImatrix, QuantType, QuantizeOptions, parse_ggml_type, quantize, quantize_gguf};
use rustymetal::gguf_write::{PleExportMode, export_gguf_ple_split};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir, lossless_outtype};
use std::path::PathBuf;
use std::time::Instant;

fn fail(e: impl std::fmt::Display) -> ! {
    eprintln!("quantize: {e}");
    std::process::exit(1)
}

/// [`fail`] for a conversion / quantisation error; stopped by Ctrl-C / SIGTERM (the partial
/// output already removed), die by that signal instead, so a shell loop or make stops too.
fn fail_run(e: rustymetal::Error) -> ! {
    if e == rustymetal::Error::Interrupted {
        eprintln!("quantize: {e}");
        rustymetal::gguf_write::reraise_interrupt_signal();
    }
    fail(e)
}

#[allow(dead_code)]
fn main() {
    run_cli(std::env::args().skip(1).collect());
}

const HELP: &str = "\
rustymetal quantize — Hugging Face safetensors -> GGUF conversion & reference-identical GGUF quantiser

usage:
  rustymetal quantize --type <TYPE> --input <model.gguf|hf-dir> --output <out.gguf> [OPTIONS]

options:
  --type TYPE              q4_k_m (q4_k) | q4_k_s | q4_k_pure | q5_k_m (q5_k) | q5_k_s | q5_k_pure | q3_k_l | q3_k_m (q3_k) | q3_k_s | q3_k_pure | q2_k (q2_k_m) | q2_k_s | q2_k_pure | iq1_m | iq1_m_pure | iq1_s | iq1_s_pure | iq2_m | iq2_m_pure | iq2_s | iq2_s_pure | iq2_xs | iq2_xs_pure | iq2_xxs | iq2_xxs_pure | iq3_s | iq3_s_pure | iq3_xxs | iq3_xxs_pure | iq4_nl | iq4_nl_pure | iq4_xs | iq4_xs_pure | q6_k | q8_0 | q5_1 | q5_0 | q4_1 | q4_0 | mxfp4_moe | nvfp4 | tq1_0 | tq2_0 | bf16 | f16 | f32 (required)
  --input PATH             Dense/hybrid/MoE (.gguf or HF safetensors directory) input model (required)
  --output FILE.gguf       Output .gguf path (required; refuses in-place overwrite)
  --imatrix FILE           Optional rustymetal / reference imatrix (.gguf or legacy .dat) importance matrix (quant types only)
  --name NAME              general.name metadata override for HF directory inputs
  --pre PRE                Fallback GGUF pre-tokenizer label (llama-bpe | qwen2 | qwen35 | deepseek-r1-qwen | pixtral) when custom HF regex fingerprint is unknown
  --threads N              Encoder thread count >= 1 (default: all cores; output bytes are thread-count invariant)
  --tensor-type NAME=TYPE  Per-tensor override (NAME a regex searched in tensor names, e.g. attn_v=q8_0; repeatable)
  --tensor-type-file FILE  NAME=TYPE overrides separated by whitespace
  --leave-output-tensor    Copy output.weight unchanged
  --output-tensor-type T   Type of output.weight (token_embd.weight when tied);  --token-embedding-type T: type of token_embd.weight
  --no-ple                 Omit PLE / Engram lookup tables (retain metadata, tokenizer, and layer projections)
  --ple-only               Export standalone external PLE / Engram lookup shard only (omit layer weights & tokenizer)
  -h, --help               Print this help and exit

example:
  rustymetal quantize --type q4_k_m --input ./merged-model --output ./merged-q4_k_m.gguf";

pub fn run_cli(raw_args: Vec<String>) {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!(
            "usage: quantize --type q8_0|q6_k|q5_k_m|q5_k|q5_k_s|q5_k_pure|q4_k_m|q4_k|q4_k_pure|q3_k_m|q3_k|q3_k_s|q3_k_pure|q2_k|q2_k_m|q2_k_s|q2_k_pure|iq1_m|iq1_m_pure|iq1_s|iq1_s_pure|iq2_m|iq2_m_pure|iq2_s|iq2_s_pure|iq2_xs|iq2_xs_pure|iq2_xxs|iq2_xxs_pure|iq3_s|iq3_s_pure|iq3_xxs|iq3_xxs_pure|iq4_nl|iq4_nl_pure|iq4_xs|iq4_xs_pure|q5_1|q5_0|q4_1|q4_0|q4_k_s|q3_k_l|mxfp4_moe|nvfp4|tq1_0|tq2_0|f16|bf16|f32 --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral] [--threads N] [--tensor-type NAME=TYPE]... [--tensor-type-file FILE] [--leave-output-tensor] [--output-tensor-type T] [--token-embedding-type T] [--no-ple | --ple-only]\n\
             --name NAME: general.name for a directory input. Without it the name comes from the model card, \
             config.json `_name_or_path`, or the directory name as given (as the reference converter does: \
             `--input .` gives none; pass --name or the directory's real path)"
        );
        std::process::exit(2)
    };
    let (mut ty, mut input, mut output, mut name, mut pre) = (None, None, None, None, None);
    let (mut no_ple, mut ple_only) = (false, false);
    let mut opts = QuantizeOptions::default();
    let mut imatrix_path = None;
    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        let (flag, inline) = a.split_once('=').map_or((a.as_str(), None), |(f, v)| (f, Some(v)));
        let mut val = || match inline {
            Some("") => usage(),
            Some(v) => v.to_owned(),
            None => args.next().unwrap_or_else(|| usage()),
        };
        match flag {
            "--type" => ty = Some(val().to_ascii_lowercase()),
            "--input" => input = Some(PathBuf::from(val())),
            "--output" => output = Some(PathBuf::from(val())),
            "--name" => name = Some(val()),
            "--pre" => pre = Some(val()),
            "--no-ple" if inline.is_none() => no_ple = true,
            "--ple-only" if inline.is_none() => ple_only = true,
            "--threads" => opts.threads = val().parse().ok().filter(|&n| n > 0).unwrap_or_else(|| usage()),
            "--tensor-type" => opts.overrides.push_tensor_type(&val()).unwrap_or_else(|e| fail(e)),
            "--tensor-type-file" => {
                let f = val();
                let text = std::fs::read_to_string(&f).unwrap_or_else(|e| fail(format!("{f}: {e}")));
                for a in text.split_whitespace() {
                    opts.overrides.push_tensor_type(a).unwrap_or_else(|e| fail(e));
                }
            }
            "--leave-output-tensor" if inline.is_none() => opts.overrides.leave_output_tensor = true,
            "--output-tensor-type" => opts.overrides.output_tensor_type = Some(parse_ggml_type(&val()).unwrap_or_else(|e| fail(e))),
            "--token-embedding-type" => opts.overrides.token_embedding_type = Some(parse_ggml_type(&val()).unwrap_or_else(|e| fail(e))),
            "--imatrix" => imatrix_path = Some(val()),
            _ => usage(),
        }
    }
    if no_ple && ple_only {
        eprintln!("error: --no-ple cannot be combined with --ple-only");
        usage();
    }
    opts.ple_export = match (no_ple, ple_only) {
        (true, false) => PleExportMode::NoPle,
        (false, true) => PleExportMode::PleOnly,
        _ => PleExportMode::All,
    };
    let (Some(ty), Some(input), Some(output)) = (ty, input, output) else { usage() };
    let quant_type = QuantType::parse(&ty);
    if let Some(qt) = quant_type
        && let Err(rustymetal::Error::InvalidArgument(message)) =
            opts.overrides.validate_imatrix(qt, imatrix_path.is_some())
    {
        eprintln!("{message}");
        std::process::exit(2);
    }
    if let Some(path) = imatrix_path {
        let im = QuantImatrix::open(&path).unwrap_or_else(|e| fail(e));
        println!("imatrix {path}: {} entries, {} chunks, datasets {:?}", im.imatrix.quant_weights().len(), im.imatrix.chunk_count, im.imatrix.datasets);
        opts.imatrix = Some(im);
    }
    // a directory, a path ending in '/', a missing directory or a file we may not write is
    // refused before any model is read
    rustymetal::gguf_write::check_output(&output).unwrap_or_else(|e| fail(e));
    // Ctrl-C (once) stops between tensors and removes the partial output; twice ends at once
    rustymetal::gguf_write::install_interrupt_handler();
    let t0 = Instant::now();
    let outtype = match ty.as_str() {
        "f16" => Some(GgmlType::F16),
        "bf16" => Some(GgmlType::BF16),
        "f32" => Some(GgmlType::F32),
        _ => None,
    };
    if input.is_dir() {
        if let Some(outtype) = outtype {
            if opts.imatrix.is_some() {
                fail("--imatrix needs a quantised --type");
            }
            let plan = convert_hf_dir(&input, &output, &ConvertOptions { outtype, text_only: false, name, pre_tokenizer: pre, on_tensor: None, ple_export: opts.ple_export }).unwrap_or_else(|e| fail_run(e));
            println!("converted {} tensors from {} ({}) in {:.1} s", plan.len(), input.display(), outtype.name(), t0.elapsed().as_secs_f64());
            return;
        }
        let qt = quant_type.unwrap_or_else(|| usage());
        let outtype = lossless_outtype(&input).unwrap_or_else(|e| fail(e));
        let src = HfSource::open(&input, &ConvertOptions { outtype, text_only: false, name, pre_tokenizer: pre, on_tensor: None, ple_export: opts.ple_export }).unwrap_or_else(|e| fail(e));
        println!("converting {} ({}) while quantising", input.display(), outtype.name());
        report(quantize(&src, &output, qt, &opts).unwrap_or_else(|e| fail_run(e)), t0);
        return;
    }
    if outtype.is_some() {
        if opts.ple_export != PleExportMode::All {
            if opts.imatrix.is_some() {
                fail("--imatrix needs a quantised --type");
            }
            let g = Gguf::open(&input, rustymetal::Device::Cpu).unwrap_or_else(|e| fail(e));
            let n = export_gguf_ple_split(&g, &output, opts.ple_export).unwrap_or_else(|e| fail_run(e));
            println!("exported {n} tensors from {} in {:.1} s", input.display(), t0.elapsed().as_secs_f64());
            return;
        }
        fail("--type f16/bf16/f32 converts a Hugging Face directory; a GGUF input needs a quantised type");
    }
    let qt = quant_type.unwrap_or_else(|| usage());
    report(quantize_gguf(&input, &output, qt, &opts).unwrap_or_else(|e| fail_run(e)), t0);
}

fn report(report: Vec<rustymetal::gguf_quantize::TensorReport>, t0: Instant) {
    let companions: std::collections::BTreeSet<_> = report.iter()
        .filter(|r| r.to == GgmlType::NVFP4 && r.from != r.to)
        .filter_map(|r| r.name.strip_suffix(".weight"))
        .collect();
    let (mut n_in, mut n_out, mut copied) = (0usize, 0usize, 0usize);
    for r in &report {
        n_out += r.nbytes;
        if r.name.strip_suffix(".scale").is_some_and(|base| companions.contains(base)) {
            continue;
        }
        copied += usize::from(r.from == r.to);
        n_in += r.dims.iter().product::<usize>() / r.from.block_size() * r.from.type_size();
        if r.from != r.to {
            println!("{:<36} {:>16} {:>5} -> {:<5}{}", r.name, format!("{:?}", r.dims), r.from.name(), r.to.name(), if r.imatrix { " (imatrix)" } else { "" });
        }
    }
    println!(
        "{} tensors ({} copied unchanged), {:.1} MiB -> {:.1} MiB in {:.1} s",
        report.len(),
        copied,
        n_in as f64 / (1 << 20) as f64,
        n_out as f64 / (1 << 20) as f64,
        t0.elapsed().as_secs_f64()
    );
}
