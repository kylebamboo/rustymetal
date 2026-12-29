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
  --pre PRE                Fallback GGUF pre-tokenizer label (llama-bpe | qwen2 | qwen35 | deepseek-r1-qwen | pixtral) when custom HF regex fingerprint is unknown (excludes --ple-only)
  --threads N              Encoder thread count >= 1 (default: all cores; output bytes are thread-count invariant)
  --tensor-type NAME=TYPE  Per-tensor override (NAME a regex searched in tensor names, e.g. attn_v=q8_0; repeatable)
  --tensor-type-file FILE  NAME=TYPE overrides separated by whitespace
  --leave-output-tensor    Copy output.weight unchanged (excludes --ple-only)
  --output-tensor-type T   Type of output.weight (token_embd.weight when tied; excludes --ple-only)
  --token-embedding-type T Type of token_embd.weight
  --no-ple                 Omit PLE / Engram lookup tables (retain metadata, tokenizer, and layer projections)
  --ple-only               Export standalone external PLE / Engram lookup shard only (omit layer weights & tokenizer)
  -h, --help               Print this help and exit

With a float --type, GGUF PLE splits preserve the selected source tensors and their dtypes.

example:
  rustymetal quantize --type q4_k_m --input ./merged-model --output ./merged-q4_k_m.gguf";

fn usage() -> ! {
    eprintln!(
            "usage: quantize --type q8_0|q6_k|q5_k_m|q5_k|q5_k_s|q5_k_pure|q4_k_m|q4_k|q4_k_pure|q3_k_m|q3_k|q3_k_s|q3_k_pure|q2_k|q2_k_m|q2_k_s|q2_k_pure|iq1_m|iq1_m_pure|iq1_s|iq1_s_pure|iq2_m|iq2_m_pure|iq2_s|iq2_s_pure|iq2_xs|iq2_xs_pure|iq2_xxs|iq2_xxs_pure|iq3_s|iq3_s_pure|iq3_xxs|iq3_xxs_pure|iq4_nl|iq4_nl_pure|iq4_xs|iq4_xs_pure|q5_1|q5_0|q4_1|q4_0|q4_k_s|q3_k_l|mxfp4_moe|nvfp4|tq1_0|tq2_0|f16|bf16|f32 --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral] [--threads N] [--tensor-type NAME=TYPE]... [--tensor-type-file FILE] [--leave-output-tensor] [--output-tensor-type T] [--token-embedding-type T] [--no-ple | --ple-only]\n\
             --name NAME: general.name for a directory input. Without it the name comes from the model card, \
             config.json `_name_or_path`, or the directory name as given (as the reference converter does: \
             `--input .` gives none; pass --name or the directory's real path)"
    );
    std::process::exit(2)
}

#[derive(Debug, PartialEq, Eq)]
enum ArgError {
    Usage,
    ConflictingPleFlags,
    Inapplicable { flag: &'static str, mode: &'static str },
    PleOnlyInapplicable(&'static str),
    FloatImatrix,
    GgufFloatWithoutSplit,
}

impl ArgError {
    fn exit(self) -> ! {
        match self {
            Self::Usage => usage(),
            Self::ConflictingPleFlags => {
                eprintln!("error: --no-ple cannot be combined with --ple-only");
                usage()
            }
            Self::Inapplicable { flag, mode } => {
                eprintln!("quantize: {flag} is not supported for {mode}");
                std::process::exit(2)
            }
            Self::PleOnlyInapplicable(flag) => {
                eprintln!("quantize: {flag} is not supported with --ple-only");
                std::process::exit(2);
            }
            Self::FloatImatrix => fail("--imatrix needs a quantised --type"),
            Self::GgufFloatWithoutSplit => {
                fail("--type f16/bf16/f32 converts a Hugging Face directory; a GGUF input needs a quantised type")
            }
        }
    }
}

enum ModeOption {
    Name(String),
    Pre(String),
    Threads(String),
    TensorType(String),
    TensorTypeFile(String),
    LeaveOutputTensor,
    OutputTensorType(String),
    TokenEmbeddingType(String),
}

impl ModeOption {
    fn flag(&self) -> &'static str {
        match self {
            Self::Name(_) => "--name",
            Self::Pre(_) => "--pre",
            Self::Threads(_) => "--threads",
            Self::TensorType(_) => "--tensor-type",
            Self::TensorTypeFile(_) => "--tensor-type-file",
            Self::LeaveOutputTensor => "--leave-output-tensor",
            Self::OutputTensorType(_) => "--output-tensor-type",
            Self::TokenEmbeddingType(_) => "--token-embedding-type",
        }
    }
}

struct CliArgs {
    ty: String,
    input: PathBuf,
    output: PathBuf,
    ple_export: PleExportMode,
    imatrix_path: Option<String>,
    options: Vec<ModeOption>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    FloatHf(GgmlType),
    GgufPleSplit,
    QuantizeHf(QuantType),
    QuantizeGguf(QuantType),
}

impl CliArgs {
    fn validate_mode(&self, input_is_dir: bool) -> Result<Mode, ArgError> {
        let outtype = match self.ty.as_str() {
            "f16" => Some(GgmlType::F16),
            "bf16" => Some(GgmlType::BF16),
            "f32" => Some(GgmlType::F32),
            _ => None,
        };
        let mode = match (input_is_dir, outtype, self.ple_export) {
            (true, Some(outtype), _) => Mode::FloatHf(outtype),
            (false, Some(_), PleExportMode::All) => return Err(ArgError::GgufFloatWithoutSplit),
            (false, Some(_), _) => Mode::GgufPleSplit,
            (true, None, _) => Mode::QuantizeHf(QuantType::parse(&self.ty).ok_or(ArgError::Usage)?),
            (false, None, _) => Mode::QuantizeGguf(QuantType::parse(&self.ty).ok_or(ArgError::Usage)?),
        };
        let ple_only = self.ple_export == PleExportMode::PleOnly;
        for option in &self.options {
            let hf_only = matches!(option, ModeOption::Name(_) | ModeOption::Pre(_));
            let mode = match mode {
                Mode::FloatHf(_) if !hf_only => "float HF conversion",
                Mode::GgufPleSplit => "GGUF PLE split",
                Mode::QuantizeGguf(_) if hf_only => "GGUF input",
                Mode::FloatHf(_) | Mode::QuantizeHf(_) if ple_only && matches!(option, ModeOption::Pre(_)) => {
                    return Err(ArgError::PleOnlyInapplicable(option.flag()));
                }
                Mode::QuantizeHf(_) | Mode::QuantizeGguf(_)
                    if ple_only && matches!(option, ModeOption::LeaveOutputTensor | ModeOption::OutputTensorType(_)) =>
                {
                    return Err(ArgError::PleOnlyInapplicable(option.flag()));
                }
                _ => continue,
            };
            return Err(ArgError::Inapplicable { flag: option.flag(), mode });
        }
        if matches!(mode, Mode::FloatHf(_) | Mode::GgufPleSplit) && self.imatrix_path.is_some() {
            return Err(ArgError::FloatImatrix);
        }
        Ok(mode)
    }
}

fn parse_args(raw_args: Vec<String>) -> Result<CliArgs, ArgError> {
    let (mut ty, mut input, mut output) = (None, None, None);
    let (mut no_ple, mut ple_only) = (false, false);
    let mut imatrix_path = None;
    let mut options = Vec::new();
    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        let (flag, inline) = a.split_once('=').map_or((a.as_str(), None), |(f, v)| (f, Some(v)));
        let mut val = || match inline {
            Some("") => Err(ArgError::Usage),
            Some(v) => Ok(v.to_owned()),
            None => args.next().ok_or(ArgError::Usage),
        };
        match flag {
            "--type" => ty = Some(val()?.to_ascii_lowercase()),
            "--input" => input = Some(PathBuf::from(val()?)),
            "--output" => output = Some(PathBuf::from(val()?)),
            "--name" => options.push(ModeOption::Name(val()?)),
            "--pre" => options.push(ModeOption::Pre(val()?)),
            "--no-ple" if inline.is_none() => no_ple = true,
            "--ple-only" if inline.is_none() => ple_only = true,
            "--threads" => options.push(ModeOption::Threads(val()?)),
            "--tensor-type" => options.push(ModeOption::TensorType(val()?)),
            "--tensor-type-file" => options.push(ModeOption::TensorTypeFile(val()?)),
            "--leave-output-tensor" if inline.is_none() => options.push(ModeOption::LeaveOutputTensor),
            "--output-tensor-type" => options.push(ModeOption::OutputTensorType(val()?)),
            "--token-embedding-type" => options.push(ModeOption::TokenEmbeddingType(val()?)),
            "--imatrix" => imatrix_path = Some(val()?),
            _ => return Err(ArgError::Usage),
        }
    }
    if no_ple && ple_only {
        return Err(ArgError::ConflictingPleFlags);
    }
    let ple_export = match (no_ple, ple_only) {
        (true, false) => PleExportMode::NoPle,
        (false, true) => PleExportMode::PleOnly,
        _ => PleExportMode::All,
    };
    let (Some(ty), Some(input), Some(output)) = (ty, input, output) else {
        return Err(ArgError::Usage);
    };
    Ok(CliArgs { ty, input, output, ple_export, imatrix_path, options })
}

fn apply_options(
    options: Vec<ModeOption>,
    ple_export: PleExportMode,
) -> (QuantizeOptions, Option<String>, Option<String>) {
    let mut opts = QuantizeOptions { ple_export, ..QuantizeOptions::default() };
    let (mut name, mut pre) = (None, None);
    // Apply inline and file overrides in encounter order. The first matching rule wins.
    for option in options {
        match option {
            ModeOption::Name(value) => name = Some(value),
            ModeOption::Pre(value) => pre = Some(value),
            ModeOption::Threads(value) => {
                opts.threads = value.parse().ok().filter(|&n| n > 0).unwrap_or_else(|| usage());
            }
            ModeOption::TensorType(value) => {
                opts.overrides.push_tensor_type(&value).unwrap_or_else(|e| fail(e));
            }
            ModeOption::TensorTypeFile(path) => {
                let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
                for rule in text.split_whitespace() {
                    opts.overrides.push_tensor_type(rule).unwrap_or_else(|e| fail(e));
                }
            }
            ModeOption::LeaveOutputTensor => opts.overrides.leave_output_tensor = true,
            ModeOption::OutputTensorType(value) => {
                opts.overrides.output_tensor_type = Some(parse_ggml_type(&value).unwrap_or_else(|e| fail(e)));
            }
            ModeOption::TokenEmbeddingType(value) => {
                opts.overrides.token_embedding_type = Some(parse_ggml_type(&value).unwrap_or_else(|e| fail(e)));
            }
        }
    }
    (opts, name, pre)
}

pub fn run_cli(raw_args: Vec<String>) {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let args = parse_args(raw_args).unwrap_or_else(|e| e.exit());
    let mode = match std::fs::metadata(&args.input) {
        Ok(meta) => args.validate_mode(meta.is_dir()).unwrap_or_else(|e| e.exit()),
        Err(io_err) => match args.validate_mode(false) {
            Ok(mode) => mode,
            Err(_) if args.validate_mode(true).is_ok() => fail(format!("{}: {io_err}", args.input.display())),
            Err(e) => e.exit(),
        },
    };
    let CliArgs { input, output, ple_export, imatrix_path, options, .. } = args;
    let (mut opts, name, pre) = apply_options(options, ple_export);
    if let Mode::QuantizeHf(qt) | Mode::QuantizeGguf(qt) = mode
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
    match mode {
        Mode::FloatHf(outtype) => {
            let plan = convert_hf_dir(&input, &output, &ConvertOptions { outtype, text_only: false, name, pre_tokenizer: pre, on_tensor: None, ple_export }).unwrap_or_else(|e| fail_run(e));
            println!("converted {} tensors from {} ({}) in {:.1} s", plan.len(), input.display(), outtype.name(), t0.elapsed().as_secs_f64());
        }
        Mode::QuantizeHf(qt) => {
            let outtype = lossless_outtype(&input).unwrap_or_else(|e| fail(e));
            let src = HfSource::open(&input, &ConvertOptions { outtype, text_only: false, name, pre_tokenizer: pre, on_tensor: None, ple_export }).unwrap_or_else(|e| fail(e));
            println!("converting {} ({}) while quantising", input.display(), outtype.name());
            report(quantize(&src, &output, qt, &opts).unwrap_or_else(|e| fail_run(e)), t0);
        }
        Mode::GgufPleSplit => {
            let g = Gguf::open(&input, rustymetal::Device::Cpu).unwrap_or_else(|e| fail(e));
            let n = export_gguf_ple_split(&g, &output, ple_export).unwrap_or_else(|e| fail_run(e));
            println!("exported {n} tensors from {} in {:.1} s", input.display(), t0.elapsed().as_secs_f64());
        }
        Mode::QuantizeGguf(qt) => {
            report(quantize_gguf(&input, &output, qt, &opts).unwrap_or_else(|e| fail_run(e)), t0);
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(input_is_dir: bool, ty: &str, flags: &[&str]) -> Result<Mode, ArgError> {
        let args = ["--type", ty, "--input", "dummy", "--output", "unused.gguf"];
        parse_args(args.into_iter().chain(flags.iter().copied()).map(str::to_owned).collect())?
            .validate_mode(input_is_dir)
    }

    #[test]
    fn parse_args_rejects_inapplicable_options() {
        let modes = [
            (true, "f16", None, Mode::FloatHf(GgmlType::F16), Some("float HF conversion"), None),
            (false, "bf16", Some("--no-ple"), Mode::GgufPleSplit, Some("GGUF PLE split"), Some("GGUF PLE split")),
            (false, "f32", Some("--ple-only"), Mode::GgufPleSplit, Some("GGUF PLE split"), Some("GGUF PLE split")),
            (false, "q8_0", None, Mode::QuantizeGguf(QuantType::Q8_0), None, Some("GGUF input")),
            (true, "q8_0", None, Mode::QuantizeHf(QuantType::Q8_0), None, None),
        ];
        let options = [
            ("--threads", Some("4"), false),
            ("--tensor-type", Some("attn_v=q8_0"), false),
            ("--tensor-type-file", Some("missing-overrides.txt"), false),
            ("--leave-output-tensor", None, false),
            ("--output-tensor-type", Some("f16"), false),
            ("--token-embedding-type", Some("bf16"), false),
            ("--name", Some("demo"), true),
            ("--pre", Some("llama-bpe"), true),
        ];
        for (input_is_dir, ty, ple_flag, mode, quant_refusal, hf_refusal) in modes {
            let base: Vec<_> = ple_flag.into_iter().collect();
            assert_eq!(validate(input_is_dir, ty, &base), Ok(mode));
            for (flag, value, hf_only) in options {
                let refusal = if hf_only { hf_refusal } else { quant_refusal };
                let expected = refusal.map_or(Ok(mode), |mode| Err(ArgError::Inapplicable { flag, mode }));
                let mut flags = base.clone();
                flags.push(flag);
                flags.extend(value);
                assert_eq!(validate(input_is_dir, ty, &flags), expected, "{mode:?} {flags:?}");
                if let Some(value) = value {
                    let equals = format!("{flag}={value}");
                    let flags = [base.as_slice(), &[equals.as_str()]].concat();
                    assert_eq!(validate(input_is_dir, ty, &flags), expected, "{mode:?} {flags:?}");
                }
            }
        }
    }

    #[test]
    fn parse_args_reports_first_inapplicable_option() {
        for (flags, flag) in [
            (["--name", "demo", "--threads=4", "--leave-output-tensor"], "--threads"),
            (["--name", "demo", "--leave-output-tensor", "--threads=4"], "--leave-output-tensor"),
        ] {
            assert_eq!(
                validate(true, "f32", &flags),
                Err(ArgError::Inapplicable { flag, mode: "float HF conversion" }),
            );
        }
    }

    #[test]
    fn parse_args_rejects_ple_only_no_ops() {
        for ty in ["bf16", "q8_0"] {
            for flags in [
                &["--ple-only", "--pre=llama-bpe"][..],
                &["--pre", "llama-bpe", "--ple-only"],
            ] {
                assert_eq!(validate(true, ty, flags), Err(ArgError::PleOnlyInapplicable("--pre")));
            }
            assert!(validate(true, ty, &["--ple-only", "--name=demo"]).is_ok());
        }
        for input_is_dir in [false, true] {
            for (flags, flag) in [
                (&["--ple-only", "--output-tensor-type=f16"][..], "--output-tensor-type"),
                (&["--output-tensor-type", "f16", "--ple-only"], "--output-tensor-type"),
                (&["--ple-only", "--leave-output-tensor"], "--leave-output-tensor"),
            ] {
                assert_eq!(validate(input_is_dir, "q8_0", flags), Err(ArgError::PleOnlyInapplicable(flag)));
            }
        }
        assert_eq!(
            validate(false, "q8_0", &["--output-tensor-type=bf16", "--name=demo", "--ple-only"]),
            Err(ArgError::PleOnlyInapplicable("--output-tensor-type")),
        );
        assert_eq!(
            validate(false, "q8_0", &["--name=demo", "--output-tensor-type=bf16", "--ple-only"]),
            Err(ArgError::Inapplicable { flag: "--name", mode: "GGUF input" }),
        );
    }

    #[test]
    fn parse_args_preserves_ple_flag_syntax() {
        for flag in ["--no-ple", "--ple-only"] {
            assert_eq!(validate(true, "bf16", &[flag]), Ok(Mode::FloatHf(GgmlType::BF16)));
            assert_eq!(
                validate(false, "q8_0", &[flag, "--imatrix=missing.dat"]),
                Ok(Mode::QuantizeGguf(QuantType::Q8_0)),
            );
            assert_eq!(
                validate(true, "q8_0", &[flag, "--imatrix=missing.dat"]),
                Ok(Mode::QuantizeHf(QuantType::Q8_0)),
            );
        }
        assert_eq!(
            validate(true, "q8_0", &["--ple-only", "--no-ple"]),
            Err(ArgError::ConflictingPleFlags),
        );
        assert_eq!(
            validate(true, "q8_0", &["--leave-output-tensor=true"]),
            Err(ArgError::Usage),
        );
    }
}
