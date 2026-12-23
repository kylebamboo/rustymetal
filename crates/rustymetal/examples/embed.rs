//! Embedding CLI (`rustymetal embed`) for bidirectional encoders and causal models.
//!
//! Dispatches to [`EncoderModel`] (BERT, RoBERTa / XLM-RoBERTa, `nomic-bert`, ModernBERT,
//! Jina-BERT v2, NeoBERT, EuroBERT, EmbeddingGemma, T5 encoder) when `is_encoder_path` matches,
//! otherwise loads a causal [`LlamaModel`] with zero KV cache and zero `lm_head` evaluation.

use rustymetal::bert::Pooling;
use rustymetal::embed::{EmbedOptions, EmbedPooling, embed_tokens};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, ExecMode, Result};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "\
rustymetal embed — bidirectional encoder & causal zero-KV embeddings (SafeTensors dir or .gguf)

usage:
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --text <TEXT> [--text <TEXT> ...]
  rustymetal embed [OPTIONS] <model-dir-or.gguf> --batch-file <FILE>

options:
  -t, --text TEXT               Input text to embed (repeatable for batched encoding)
  -f, --batch-file FILE         Read one input text per non-empty line from FILE
  --embeddings, --embedding     Embeddings mode (default for embed; accepted for CLI parity)
  --pooling MODE                Pooling mode: auto|mean|cls|last|none (default: auto from config)
  --dimensions N                Optional Matryoshka truncation width (1..=embedding_dim)
  --normalize / --no-normalize  L2-normalise output vectors (default: model config / true)
  --no-special                  Skip adding model special tokens ([CLS]/[SEP]/<s>/</s>)
  -mm, --mmproj PATH            Multimodal projector GGUF (repeatable for vision + audio)
  --image-min-tokens N          Minimum merged vision tokens per image (default: projector default)
  --image-max-tokens N          Maximum merged vision tokens per image (cap 8192)
  --allow-mmproj-mismatch       Override non-structural --mmproj task/name-tag mismatch warning
  --json                        Emit JSON array of embeddings to stdout
  --exact, --t2                 Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU)
  --cpu                         Run on pure-Rust CPU reference stream (implies --exact)
  -h, --help                    Print this help and exit";

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let mut model_path: Option<String> = None;
    let mut texts: Vec<String> = Vec::new();
    let mut batch_file: Option<String> = None;
    let mut pooling: Option<Pooling> = None;
    let mut dimensions: Option<usize> = None;
    let mut normalize: Option<bool> = None;
    let mut add_special = true;
    let mut mmproj: Vec<PathBuf> = Vec::new();
    let mut img_min: Option<usize> = None;
    let mut img_max: Option<usize> = None;
    let mut allow_mmproj_mismatch = false;
    let mut as_json = false;
    let mut exact = false;
    let mut cpu = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-t" | "--text" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--text needs a value".into()))?;
                texts.push(s.clone());
            }
            "-f" | "--batch-file" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--batch-file needs a path".into()))?;
                batch_file = Some(s.clone());
            }
            "--embeddings" | "--embedding" => {}
            "--allow-mmproj-mismatch" => allow_mmproj_mismatch = true,
            "-mm" | "--mmproj" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--mmproj needs a path".into()))?;
                mmproj.push(PathBuf::from(s));
            }
            "--image-min-tokens" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--image-min-tokens needs an integer".into()))?;
                let n: usize = s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-min-tokens {s:?}")))?;
                img_min = Some(n);
            }
            "--image-max-tokens" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--image-max-tokens needs an integer".into()))?;
                let n: usize = s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-max-tokens {s:?}")))?;
                img_max = Some(n);
            }
            "--pooling" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--pooling needs a value".into()))?;
                if !s.eq_ignore_ascii_case("auto") {
                    pooling = Some(Pooling::parse(s)?);
                }
            }
            "--dimensions" | "--dim" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--dimensions needs an integer".into()))?;
                let d: usize = s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --dimensions {s:?}")))?;
                dimensions = Some(d);
            }
            "--normalize" => normalize = Some(true),
            "--no-normalize" => normalize = Some(false),
            "--no-special" => add_special = false,
            "--json" => as_json = true,
            "--exact" | "--t2" => exact = true,
            "--cpu" => {
                cpu = true;
                exact = true;
            }
            arg if !arg.starts_with('-') && model_path.is_none() => {
                model_path = Some(arg.to_string());
            }
            other => {
                return Err(Error::InvalidArgument(format!("unknown argument {other:?}\n\n{HELP}")));
            }
        }
        i += 1;
    }

    let Some(path_str) = model_path else {
        return Err(Error::InvalidArgument(format!("missing <model-dir-or.gguf>\n\n{HELP}")));
    };
    if !mmproj.is_empty() {
        rustymetal::mmproj::validate_image_token_limits(img_min, img_max)?;
    } else if img_min.is_some() || img_max.is_some() {
        return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
    }
    if let Some(bf) = batch_file {
        let content = std::fs::read_to_string(&bf)
            .map_err(|e| Error::Io(format!("{bf}: {e}")))?;
        for line in content.lines() {
            if !line.is_empty() {
                texts.push(line.to_string());
            }
        }
    }
    if texts.is_empty() {
        return Err(Error::InvalidArgument("provide at least one --text or --batch-file".into()));
    }

    let path = Path::new(&path_str);
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let exec_mode = if exact { ExecMode::Exact } else { ExecMode::Fast };
    let t0 = Instant::now();

    let (arch_label, load_ms, embed_ms, rows, dim) = if is_encoder_path(path) {
        let (mut model, tok) = EncoderModel::load_with_tokenizer(path, device)?;
        model.set_exec_mode(exec_mode);
        if !mmproj.is_empty() {
            let meta = rustymetal::mmproj::read_model_metadata(path, model.hidden_size());
            let _ = rustymetal::mmproj::classify_and_validate(&mmproj, &meta, allow_mmproj_mismatch)?;
        }
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let encoded = encode_texts(&tok, &texts, add_special)?;
        let t1 = Instant::now();
        let (rows, dim) = if encoded.len() == 1 {
            let arr = model.embed(&encoded[0], pooling, dimensions, normalize)?;
            let shape = arr.shape().to_vec();
            let vals = arr.to_vec()?;
            if shape.len() == 1 {
                (vec![vals], shape[0])
            } else {
                let d = shape[1];
                (vals.chunks_exact(d).map(|c| c.to_vec()).collect(), d)
            }
        } else {
            let refs: Vec<&[u32]> = encoded.iter().map(Vec::as_slice).collect();
            let arr = model.embed_batch(&refs, pooling, dimensions, normalize)?;
            let d = arr.shape()[1];
            let vals = arr.to_vec()?;
            (vals.chunks_exact(d).map(|c| c.to_vec()).collect(), d)
        };
        let embed_ms = t1.elapsed().as_secs_f64() * 1e3;
        (model.arch_name().to_string(), load_ms, embed_ms, rows, dim)
    } else {
        let (tok, mut model) = load_causal(path, device)?;
        model.exec_mode = exec_mode;
        if !mmproj.is_empty() {
            let meta = rustymetal::mmproj::read_model_metadata(path, model.config.hidden_size);
            let _ = rustymetal::mmproj::classify_and_validate(&mmproj, &meta, allow_mmproj_mismatch)?;
        }
        let causal_pool = resolve_causal_pooling(pooling, model.pooling_type)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let encoded = encode_texts(&tok, &texts, add_special)?;
        let opts = EmbedOptions {
            pooling: causal_pool,
            dimensions,
            normalize: normalize.unwrap_or(true),
        };
        let t1 = Instant::now();
        let mut rows = Vec::with_capacity(encoded.len());
        for ids in &encoded {
            rows.push(embed_tokens(&model, ids, opts)?);
        }
        let embed_ms = t1.elapsed().as_secs_f64() * 1e3;
        let dim = rows.first().map_or(model.config.hidden_size, Vec::len);
        ("causal".to_string(), load_ms, embed_ms, rows, dim)
    };

    eprintln!(
        "rustymetal embed: arch={arch_label} device={device:?} mode={exec_mode:?} inputs={} dim={dim} load={load_ms:.1}ms embed={embed_ms:.1}ms",
        rows.len(),
    );
    emit_output(&rows, dim, as_json);
    Ok(())
}

fn load_causal(path: &Path, device: Device) -> Result<(Tokenizer, LlamaModel)> {
    let is_gguf = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let m = g.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual: false, skip_mtp: true })?;
        Ok((tok, m))
    } else {
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
        let m = LlamaModel::load(path, device)?;
        Ok((tok, m))
    }
}

fn resolve_causal_pooling(cli: Option<Pooling>, gguf_pt: Option<u32>) -> Result<EmbedPooling> {
    match cli {
        Some(Pooling::Last) => Ok(EmbedPooling::Last),
        Some(Pooling::Mean) => Ok(EmbedPooling::Mean),
        Some(other) => Err(Error::InvalidArgument(format!(
            "unsupported pooling {other:?} for causal model (expected \"last\" or \"mean\")"
        ))),
        None => match gguf_pt {
            Some(1) => Ok(EmbedPooling::Mean),
            Some(3) | None => Ok(EmbedPooling::Last),
            Some(other) => Err(Error::Unsupported(format!(
                "causal model pooling_type = {other} is not supported (expected 1=mean or 3=last)"
            ))),
        },
    }
}

fn encode_texts(tok: &Tokenizer, texts: &[String], add_special: bool) -> Result<Vec<Vec<u32>>> {
    let mut encoded = Vec::with_capacity(texts.len());
    for text in texts {
        let ids = tok.encode(text, add_special)?;
        if ids.is_empty() {
            return Err(Error::InvalidArgument(format!("input {text:?} encoded to 0 tokens")));
        }
        encoded.push(ids);
    }
    Ok(encoded)
}

fn emit_output(rows: &[Vec<f32>], dim: usize, as_json: bool) {
    if as_json {
        let mut out = String::from("[");
        for (ri, row) in rows.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            out.push('[');
            for (ci, &v) in row.iter().enumerate() {
                if ci > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{v}");
            }
            out.push(']');
        }
        out.push(']');
        println!("{out}");
    } else {
        for (ri, row) in rows.iter().enumerate() {
            let norm: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let preview: Vec<String> = row.iter().take(6).map(|v| format!("{v:.6}")).collect();
            println!(
                "[{ri}] dim={dim} l2={norm:.6} head=[{}{}]",
                preview.join(", "),
                if row.len() > 6 { ", ..." } else { "" }
            );
        }
    }
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}
