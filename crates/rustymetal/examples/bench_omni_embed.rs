//! Scoped multimodal & text embedding benchmark harness (`bench_omni_embed`).
//!
//! Apache-2.0 synthetic 32-item deterministic fixture (`8` text / `8` image / `8` audio / `8` video;
//! zero non-commercial assets vendored). For `jina-embeddings-v5.1-omni-*` checkpoints note that
//! upstream weights are licensed CC BY-NC 4.0.
//!
//! Track 1 (Slice 1) benchmarks pure text embedding throughput (`p128`, `p512`, `p2048` at `B=1`
//! and `B=16`) on both bidirectional `EncoderModel` (`EuroBert`) and causal `LlamaModel`
//! (`Qwen3-0.6B`, zero KV cache, zero `lm_head`), logging `"bench_kind": "embedding_omni"` records
//! to `benchmarks/embeddings-history.jsonl` (strictly out of generative canaries).

use rustymetal::bert::Pooling;
use rustymetal::embed::{EmbedOptions, EmbedPooling, embed_tokens};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, ExecMode, Result};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "\
bench_omni_embed — scoped multimodal/text embedding benchmark (Track 1 text ready in Slice 1)

usage:
  cargo run --release --example bench_omni_embed -- [OPTIONS] <model-dir-or.gguf>

options:
  -mm, --mmproj PATH            Multimodal projector GGUF (repeatable; validated via mmproj)
  --allow-mmproj-mismatch       Override non-structural --mmproj task/name-tag mismatch
  --task TASK                   Task prefix mode: retrieval|text-matching (default: retrieval)
  --pooling MODE                Pooling override: auto|mean|cls|last (default: auto)
  --dimensions N                Optional Matryoshka truncation width
  --iters N                     Measured iterations per regime (default: 5)
  --warmup N                    Warmup iterations per regime (default: 2)
  --log PATH                    Append JSONL record (default: benchmarks/embeddings-history.jsonl)
  --no-log                      Do not append JSONL output
  --exact, --t2                 Tier T2 bit-exact mode (0-ULP GPU == CPU)
  --cpu                         CPU reference stream (implies --exact)
  --dump-fixture                Print the 32-item deterministic Apache-2.0 fixture summary and exit
  -h, --help                    Print this help and exit";

/// One deterministic Apache-2.0 fixture item (`8` text, `8` image, `8` audio, `8` video = 32).
#[derive(Clone, Debug)]
struct FixtureItem {
    id: &'static str,
    modality: &'static str,
    role: &'static str,
    text: &'static str,
}

const FIXTURE_32: [FixtureItem; 32] = [
    // 8 multilingual/technical text items
    FixtureItem { id: "txt-0", modality: "text", role: "query", text: "Apple Silicon unified memory bandwidth for transformer prefill" },
    FixtureItem { id: "txt-1", modality: "text", role: "doc", text: "Metal compute shaders stream quantized matmuls directly from unified memory without host copies." },
    FixtureItem { id: "txt-2", modality: "text", role: "query", text: "How does bidirectional rotary position embedding differ from causal attention?" },
    FixtureItem { id: "txt-3", modality: "text", role: "doc", text: "EuroBERT applies 1D sequential NeoX RoPE across all tokens with full bidirectional attention." },
    FixtureItem { id: "txt-4", modality: "text", role: "query", text: "Log-mel spectrogram parameters for 16 kHz Whisper front-end" },
    FixtureItem { id: "txt-5", modality: "text", role: "doc", text: "A 400-sample periodic Hann window with hop 160 produces 128 Slaney mel bins per 10 ms frame." },
    FixtureItem { id: "txt-6", modality: "text", role: "query", text: "Deterministische Gleitkomma-Verifikation auf GPU und CPU" },
    FixtureItem { id: "txt-7", modality: "text", role: "doc", text: "La normalisation L2 intervient apres la troncature Matryoshka en virgule flottante 32 bits." },
    // 8 synthetic image/VisDoc descriptors (pixels synthesized deterministically in Slice 2)
    FixtureItem { id: "img-0", modality: "image", role: "doc", text: "Synthetic checkerboard 256-token visual document page 0" },
    FixtureItem { id: "img-1", modality: "image", role: "doc", text: "Synthetic horizontal gradient chart with axis grid 1" },
    FixtureItem { id: "img-2", modality: "image", role: "doc", text: "Synthetic diagonal stripe texture block 2" },
    FixtureItem { id: "img-3", modality: "image", role: "doc", text: "Synthetic two-column invoice layout mask 3" },
    FixtureItem { id: "img-4", modality: "image", role: "doc", text: "Synthetic bar plot silhouette 4" },
    FixtureItem { id: "img-5", modality: "image", role: "doc", text: "Synthetic scatter grid pattern 5" },
    FixtureItem { id: "img-6", modality: "image", role: "doc", text: "Synthetic high-contrast monochrome table 6" },
    FixtureItem { id: "img-7", modality: "image", role: "doc", text: "Synthetic color wheel quadrant tile 7" },
    // 8 synthetic audio descriptors (16 kHz synthetic tones/chirps in Slice 3)
    FixtureItem { id: "aud-0", modality: "audio", role: "doc", text: "Synthetic 440 Hz pure tone 16 kHz mono" },
    FixtureItem { id: "aud-1", modality: "audio", role: "doc", text: "Synthetic 880 Hz harmonic chord 16 kHz mono" },
    FixtureItem { id: "aud-2", modality: "audio", role: "doc", text: "Synthetic linear frequency sweep 200 to 2000 Hz" },
    FixtureItem { id: "aud-3", modality: "audio", role: "doc", text: "Synthetic impulse train at 100 ms intervals" },
    FixtureItem { id: "aud-4", modality: "audio", role: "doc", text: "Synthetic square wave 300 Hz band-limited" },
    FixtureItem { id: "aud-5", modality: "audio", role: "doc", text: "Synthetic dual-tone multi-frequency cadence" },
    FixtureItem { id: "aud-6", modality: "audio", role: "doc", text: "Synthetic amplitude-modulated 1 kHz carrier" },
    FixtureItem { id: "aud-7", modality: "audio", role: "doc", text: "Synthetic quiet floor calibration burst" },
    // 8 synthetic video descriptors (ordered frame sequences in Slice 2)
    FixtureItem { id: "vid-0", modality: "video", role: "doc", text: "Synthetic 8-frame translating bright square" },
    FixtureItem { id: "vid-1", modality: "video", role: "doc", text: "Synthetic 8-frame rotating luminance ramp" },
    FixtureItem { id: "vid-2", modality: "video", role: "doc", text: "Synthetic 8-frame expanding concentric rings" },
    FixtureItem { id: "vid-3", modality: "video", role: "doc", text: "Synthetic 8-frame scrolling horizontal bars" },
    FixtureItem { id: "vid-4", modality: "video", role: "doc", text: "Synthetic 16-frame checkerboard phase shift" },
    FixtureItem { id: "vid-5", modality: "video", role: "doc", text: "Synthetic 16-frame bouncing color quadrant" },
    FixtureItem { id: "vid-6", modality: "video", role: "doc", text: "Synthetic 16-frame pulsing grid contrast" },
    FixtureItem { id: "vid-7", modality: "video", role: "doc", text: "Synthetic 16-frame diagonal wipe sequence" },
];

/// Apply canonical `v5.1-omni` task prompt prefix (`"Query: "` / `"Document: "`, including
/// `"Document: "` before audio/video under `text-matching` per addendum §4).
fn apply_task_prefix(task: &str, item: &FixtureItem) -> String {
    match task {
        "text-matching" => {
            if matches!(item.modality, "audio" | "video") {
                format!("Document: {}", item.text)
            } else {
                format!("Query: {}", item.text)
            }
        }
        _ => {
            if item.role == "query" {
                format!("Query: {}", item.text)
            } else {
                format!("Document: {}", item.text)
            }
        }
    }
}

enum LoadedTarget {
    Encoder(Box<EncoderModel>),
    Causal(Box<LlamaModel>),
}

impl LoadedTarget {
    fn hidden_size(&self) -> usize {
        match self {
            LoadedTarget::Encoder(m) => m.hidden_size(),
            LoadedTarget::Causal(m) => m.config.hidden_size,
        }
    }

    fn arch_name(&self) -> &str {
        match self {
            LoadedTarget::Encoder(m) => m.arch_name(),
            LoadedTarget::Causal(_) => "causal",
        }
    }

    fn embed_batch_ids(
        &self,
        seqs: &[&[u32]],
        pooling: Option<Pooling>,
        dim: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        match self {
            LoadedTarget::Encoder(m) => {
                let arr = if seqs.len() == 1 {
                    m.embed(seqs[0], pooling, dim, Some(true))?
                } else {
                    m.embed_batch(seqs, pooling, dim, Some(true))?
                };
                let vals = arr.to_vec()?;
                let d = if arr.ndim() == 1 { arr.shape()[0] } else { arr.shape()[1] };
                Ok(vals.chunks_exact(d).map(|c| c.to_vec()).collect())
            }
            LoadedTarget::Causal(m) => {
                let ep = match pooling {
                    Some(Pooling::Mean) => EmbedPooling::Mean,
                    Some(Pooling::Last) => EmbedPooling::Last,
                    Some(other) => {
                        return Err(Error::InvalidArgument(format!(
                            "causal model does not support pooling {other:?}"
                        )));
                    }
                    None => match m.pooling_type {
                        Some(1) => EmbedPooling::Mean,
                        _ => EmbedPooling::Last,
                    },
                };
                let opts = EmbedOptions { pooling: ep, dimensions: dim, normalize: true };
                let mut out = Vec::with_capacity(seqs.len());
                for &s in seqs {
                    out.push(embed_tokens(m, s, opts)?);
                }
                Ok(out)
            }
        }
    }
}

fn repeat_to_len(seed: &[u32], target_len: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let take = (target_len - out.len()).min(seed.len());
        out.extend_from_slice(&seed[..take]);
    }
    out
}

fn bench_regime(
    target: &LoadedTarget,
    seqs: &[Vec<u32>],
    pooling: Option<Pooling>,
    dim: Option<usize>,
    warmup: usize,
    iters: usize,
) -> Result<(f64, f64, f64)> {
    let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
    let total_toks: usize = seqs.iter().map(Vec::len).sum();
    for _ in 0..warmup {
        let _ = target.embed_batch_ids(&refs, pooling, dim)?;
    }
    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = target.embed_batch_ids(&refs, pooling, dim)?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times_ms.sort_by(f64::total_cmp);
    let med_ms = times_ms[times_ms.len() / 2];
    let sec = (med_ms / 1e3).max(1e-9);
    let tok_s = total_toks as f64 / sec;
    let docs_s = seqs.len() as f64 / sec;
    Ok((med_ms / seqs.len() as f64, tok_s, docs_s))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut mmproj: Vec<PathBuf> = Vec::new();
    let mut allow_mismatch = false;
    let mut task = "retrieval".to_string();
    let mut pooling: Option<Pooling> = None;
    let mut dimensions: Option<usize> = None;
    let mut iters: usize = 5;
    let mut warmup: usize = 2;
    let mut log_path: Option<PathBuf> = Some(PathBuf::from("benchmarks/embeddings-history.jsonl"));
    let mut exact = false;
    let mut cpu = false;
    let mut dump_fixture = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--dump-fixture" => dump_fixture = true,
            "--allow-mmproj-mismatch" => allow_mismatch = true,
            "--no-log" => log_path = None,
            "--exact" | "--t2" => exact = true,
            "--cpu" => {
                cpu = true;
                exact = true;
            }
            "-mm" | "--mmproj" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--mmproj needs a path".into()))?;
                mmproj.push(PathBuf::from(v));
            }
            "--task" => {
                i += 1;
                task = args.get(i).ok_or_else(|| Error::InvalidArgument("--task needs a value".into()))?.clone();
            }
            "--pooling" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--pooling needs a value".into()))?;
                pooling = if v.eq_ignore_ascii_case("auto") { None } else { Some(Pooling::parse(v)?) };
            }
            "--dimensions" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--dimensions needs an integer".into()))?;
                dimensions = Some(v.parse().map_err(|_| Error::InvalidArgument(format!("invalid --dimensions {v:?}")))?);
            }
            "--iters" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--iters needs an integer".into()))?;
                iters = v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error::InvalidArgument("--iters must be >= 1".into()))?;
            }
            "--warmup" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--warmup needs an integer".into()))?;
                warmup = v.parse().map_err(|_| Error::InvalidArgument("--warmup must be >= 0".into()))?;
            }
            "--log" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--log needs a path".into()))?;
                log_path = Some(PathBuf::from(v));
            }
            arg if !arg.starts_with('-') && model_path.is_none() => {
                model_path = Some(PathBuf::from(arg));
            }
            other => {
                return Err(Error::InvalidArgument(format!("unknown argument {other:?}\n\n{HELP}")));
            }
        }
        i += 1;
    }

    if dump_fixture {
        for item in &FIXTURE_32 {
            println!("{} [{}] {}", item.id, item.modality, apply_task_prefix(&task, item));
        }
        return Ok(());
    }

    let Some(path) = model_path else {
        return Err(Error::InvalidArgument(format!("missing <model-dir-or.gguf>\n\n{HELP}")));
    };
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let exec_mode = if exact { ExecMode::Exact } else { ExecMode::Fast };

    let (target, tok) = load_target(&path, device, exec_mode)?;
    if !mmproj.is_empty() {
        let meta = rustymetal::mmproj::read_model_metadata(&path, target.hidden_size());
        let _ = rustymetal::mmproj::classify_and_validate(&mmproj, &meta, allow_mismatch)?;
    }

    let text_items: Vec<String> = FIXTURE_32
        .iter()
        .filter(|it| it.modality == "text")
        .map(|it| apply_task_prefix(&task, it))
        .collect();
    let seed_toks = tok.encode(&text_items.join(" "), true)?;
    if seed_toks.is_empty() {
        return Err(Error::InvalidArgument("fixture encoded to 0 tokens".into()));
    }

    let mut records = Vec::new();
    let model_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    println!("bench_omni_embed: model={model_name} arch={} device={device:?} mode={exec_mode:?} task={task}", target.arch_name());
    for seq_len in [128usize, 512, 2048] {
        let one = repeat_to_len(&seed_toks, seq_len);
        let (ms_b1, tok_s_b1, docs_s_b1) = bench_regime(&target, std::slice::from_ref(&one), pooling, dimensions, warmup, iters)?;
        let batch16 = vec![one; 16];
        let (ms_b16, tok_s_b16, docs_s_b16) = bench_regime(&target, &batch16, pooling, dimensions, warmup, iters)?;
        println!(
            "  p{seq_len:4} | B=1: {ms_b1:7.2} ms/doc ({tok_s_b1:8.1} tok/s) | B=16: {ms_b16:7.2} ms/doc ({tok_s_b16:8.1} tok/s, {docs_s_b16:6.1} docs/s)"
        );
        records.push(format!(
            "{{\"bench_kind\":\"embedding_omni\",\"track\":1,\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"seq_len\":{seq_len},\"b1_ms_per_doc\":{ms_b1:.3},\"b1_tok_s\":{tok_s_b1:.2},\"b1_docs_s\":{docs_s_b1:.2},\"b16_ms_per_doc\":{ms_b16:.3},\"b16_tok_s\":{tok_s_b16:.2},\"b16_docs_s\":{docs_s_b16:.2}}}",
            target.arch_name(),
            format!("{exec_mode:?}")
        ));
    }

    if let Some(lp) = log_path {
        if let Some(parent) = lp.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| Error::Io(format!("mkdir {}: {e}", parent.display())))?;
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&lp)
            .map_err(|e| Error::Io(format!("open {}: {e}", lp.display())))?;
        for line in &records {
            writeln!(f, "{line}").map_err(|e| Error::Io(format!("write {}: {e}", lp.display())))?;
        }
        eprintln!("appended {} embedding_omni record(s) to {}", records.len(), lp.display());
    }
    Ok(())
}

fn load_target(path: &Path, device: Device, exec: ExecMode) -> Result<(LoadedTarget, Tokenizer)> {
    if is_encoder_path(path) {
        let (mut m, tok) = EncoderModel::load_with_tokenizer(path, device)?;
        m.set_exec_mode(exec);
        return Ok((LoadedTarget::Encoder(Box::new(m)), tok));
    }
    let is_gguf = path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let (tok, mut m) = if is_gguf {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let m = g.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual: false, skip_mtp: true })?;
        (tok, m)
    } else {
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
        let m = LlamaModel::load(path, device)?;
        (tok, m)
    };
    m.exec_mode = exec;
    Ok((LoadedTarget::Causal(Box::new(m)), tok))
}
