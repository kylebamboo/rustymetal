//! Scoped multimodal & text embedding benchmark harness (`bench_omni_embed`).
//!
//! Apache-2.0 synthetic 32-item deterministic fixture (`8` text / `8` image / `8` audio / `8` video;
//! zero non-commercial assets vendored). For `jina-embeddings-v5.1-omni-*` checkpoints note that
//! upstream weights are licensed CC BY-NC 4.0.
//!
//! - Track 1: pure text embedding throughput (`p128`, `p512`, `p2048` at `B=1` and `B=16`).
//! - Track 2: vision (`8` synthetic images) & video (`8`- and `16`-frame sequences) throughput.
//! - Track 3: `Exact` `0-ULP` multi-frame `concat_frame_embeds` parity across every frame slice
//!   plus optional `--reference-embeddings <json>` cosine/max-abs comparison.
//! - Track 4: leak-free synthetic image & video retrieval smoke (`Recall@1`, diagonal cosine margin,
//!   media-omission/shuffle control, and optional `--f16-baseline <json>` comparison).
//!
//! Logs `"bench_kind": "embedding_omni"` records to `benchmarks/embeddings-history.jsonl`
//! (strictly out of generative canaries).

use rustymetal::bert::Pooling;
use rustymetal::embed::{
    EmbedOptions, EmbedPooling, MediaSpan, check_causal_embed_inputs_supported,
    concat_frame_embeds, embed_inputs_embeds, embed_tokens, expand_vision_placeholders,
};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::image::RgbImage;
use rustymetal::mmproj::Modality;
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision::media::MediaStore;
use rustymetal::{Array, Device, Error, ExecMode, Result};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "\
bench_omni_embed — scoped multimodal/text embedding benchmark (Tracks 1–4 text + vision/video)
usage: cargo run --release --example bench_omni_embed -- [OPTIONS] <model-dir-or.gguf>
options:
  -mm, --mmproj PATH          Multimodal projector GGUF (repeatable; vision activates Tracks 2–4)
  --image-min-tokens N        Minimum merged vision tokens per image (requires --mmproj)
  --image-max-tokens N        Maximum merged vision tokens per image (cap 8192, requires --mmproj)
  --allow-mmproj-mismatch     Override non-structural --mmproj task/name-tag mismatch
  --track 1|2|3|4|all         Benchmark track (default: all when vision attached, else 1)
  --task retrieval|text-matching  Task prefix mode (default: retrieval)
  --pooling auto|mean|cls|last    Pooling override (default: auto)
  --dimensions N              Optional Matryoshka truncation width
  --reference-embeddings PATH Optional JSON map {id: [f32, ...]} for Track 3 comparison
  --f16-baseline PATH         Optional JSON map {id: [f32, ...]} for Track 4 F16 baseline comparison
  --iters N / --warmup N      Measured / warmup iterations per regime (default: 5 / 2)
  --log PATH / --no-log       Append JSONL record (default: benchmarks/embeddings-history.jsonl)
  --exact, --t2 / --cpu       Tier T2 bit-exact mode (0-ULP GPU == CPU) / CPU reference
  --dump-fixture / -h, --help Print the 32-item Apache-2.0 fixture summary or this help";

type FixtureRow = (&'static str, &'static str, &'static str, &'static str);

const FIXTURE_32: [FixtureRow; 32] = [
    ("txt-0", "text", "query", "Apple Silicon unified memory bandwidth for transformer prefill"),
    ("txt-1", "text", "doc", "Metal compute shaders stream quantized matmuls directly from unified memory without host copies."),
    ("txt-2", "text", "query", "How does bidirectional rotary position embedding differ from causal attention?"),
    ("txt-3", "text", "doc", "EuroBERT applies 1D sequential NeoX RoPE across all tokens with full bidirectional attention."),
    ("txt-4", "text", "query", "Log-mel spectrogram parameters for 16 kHz Whisper front-end"),
    ("txt-5", "text", "doc", "A 400-sample periodic Hann window with hop 160 produces 128 Slaney mel bins per 10 ms frame."),
    ("txt-6", "text", "query", "Deterministische Gleitkomma-Verifikation auf GPU und CPU"),
    ("txt-7", "text", "doc", "La normalisation L2 intervient apres la troncature Matryoshka en virgule flottante 32 bits."),
    ("img-0", "image", "doc", "Synthetic checkerboard 256-token visual document page 0"),
    ("img-1", "image", "doc", "Synthetic horizontal gradient chart with axis grid 1"),
    ("img-2", "image", "doc", "Synthetic diagonal stripe texture block 2"),
    ("img-3", "image", "doc", "Synthetic two-column invoice layout mask 3"),
    ("img-4", "image", "doc", "Synthetic bar plot silhouette 4"),
    ("img-5", "image", "doc", "Synthetic scatter grid pattern 5"),
    ("img-6", "image", "doc", "Synthetic high-contrast monochrome table 6"),
    ("img-7", "image", "doc", "Synthetic color wheel quadrant tile 7"),
    ("aud-0", "audio", "doc", "Synthetic 440 Hz pure tone 16 kHz mono"),
    ("aud-1", "audio", "doc", "Synthetic 880 Hz harmonic chord 16 kHz mono"),
    ("aud-2", "audio", "doc", "Synthetic linear frequency sweep 200 to 2000 Hz"),
    ("aud-3", "audio", "doc", "Synthetic impulse train at 100 ms intervals"),
    ("aud-4", "audio", "doc", "Synthetic square wave 300 Hz band-limited"),
    ("aud-5", "audio", "doc", "Synthetic dual-tone multi-frequency cadence"),
    ("aud-6", "audio", "doc", "Synthetic amplitude-modulated 1 kHz carrier"),
    ("aud-7", "audio", "doc", "Synthetic quiet floor calibration burst"),
    ("vid-0", "video", "doc", "Synthetic 8-frame translating bright square"),
    ("vid-1", "video", "doc", "Synthetic 8-frame rotating luminance ramp"),
    ("vid-2", "video", "doc", "Synthetic 8-frame expanding concentric rings"),
    ("vid-3", "video", "doc", "Synthetic 8-frame scrolling horizontal bars"),
    ("vid-4", "video", "doc", "Synthetic 16-frame checkerboard phase shift"),
    ("vid-5", "video", "doc", "Synthetic 16-frame bouncing color quadrant"),
    ("vid-6", "video", "doc", "Synthetic 16-frame pulsing grid contrast"),
    ("vid-7", "video", "doc", "Synthetic 16-frame diagonal wipe sequence"),
];

/// Canonical `v5.1-omni` task prompt prefix (`"Query: "` / `"Document: "`).
fn apply_task_prefix(task: &str, (_, modality, role, text): &FixtureRow) -> String {
    match task {
        "text-matching" => if matches!(*modality, "audio" | "video") { format!("Document: {text}") } else { format!("Query: {text}") },
        _ => if *role == "query" { format!("Query: {text}") } else { format!("Document: {text}") },
    }
}

/// Pure Apache-2.0 deterministic RGB8 image generator for synthetic Tracks 2–4 fixtures.
fn synth_fixture_image(idx: usize, frame: usize, w: u32, h: u32) -> RgbImage {
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    let f = frame as u32;
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = match idx % 8 {
                0 => { let c = if ((x / 8 + y / 8 + f) & 1) == 0 { 235 } else { 20 }; (c, c, c) }
                1 => (((x * 255 / w.max(1) + f * 17) & 255) as u8, ((y * 255 / h.max(1)) & 255) as u8, 128),
                2 => { let v = (((x + y + f * 7) % 32) * 8).min(255) as u8; (v, 255 - v, ((x * 5) & 255) as u8) }
                3 => {
                    let col = if (x > w / 10 && x < w * 9 / 20) || (x > w * 11 / 20 && x < w * 9 / 10) { 240 } else { 30 };
                    (col, col, ((col as u32 + f * 9) & 255) as u8)
                }
                4 => {
                    let bar = ((x / 12 + f) * 29) % h.max(1);
                    if y >= h.saturating_sub(bar) { (40, 160, 220) } else { (245, 245, 245) }
                }
                5 => {
                    if (x.wrapping_mul(17) ^ y.wrapping_mul(31) ^ f.wrapping_mul(13)).is_multiple_of(29) { (220, 40, 60) } else { (250, 250, 250) }
                }
                6 => if x.is_multiple_of(16) || y.is_multiple_of(12) { (15, 15, 15) } else { (245, 245, 245) },
                _ => (if x < w / 2 { 220 } else { 40 }, if y < h / 2 { 200 } else { 50 }, (((x ^ y) + f * 19) & 255) as u8),
            };
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage { width: w, height: h, pixels }
}

enum LoadedTarget {
    Encoder(Box<EncoderModel>, Option<std::sync::Arc<MediaStore>>),
    Causal(Box<LlamaModel>),
}

impl LoadedTarget {
    fn hidden_size(&self) -> usize { match self { Self::Encoder(m, _) => m.hidden_size(), Self::Causal(m) => m.config.hidden_size } }
    fn max_seq_len(&self) -> usize { match self { Self::Encoder(m, _) => m.max_seq_len(), Self::Causal(m) => m.max_position_embeddings.unwrap_or(usize::MAX) } }
    fn arch_name(&self) -> &str { match self { Self::Encoder(m, _) => m.arch_name(), Self::Causal(_) => "causal" } }
    fn media(&self) -> Option<&std::sync::Arc<MediaStore>> { match self { Self::Encoder(_, s) => s.as_ref(), Self::Causal(m) => m.media.as_ref() } }

    fn attach_vision(&mut self, tok: &Tokenizer, path: &Path, exec: ExecMode, limits: (Option<usize>, Option<usize>)) -> Result<()> {
        match self {
            Self::Encoder(m, slot) => {
                if !matches!(m.as_ref(), EncoderModel::Bert(_)) {
                    return Err(Error::Unsupported(format!("--mmproj vision input is not supported on {} encoder models", m.arch_name())));
                }
                *slot = Some(rustymetal::vision::load_store_for_encoder(path, m.device(), exec, limits, m.hidden_size(), tok)?);
            }
            Self::Causal(m) => {
                check_causal_embed_inputs_supported(m)?;
                let _ = rustymetal::vision::attach(m, tok, path, exec, limits)?;
            }
        }
        Ok(())
    }

    fn embed_batch_ids(&self, seqs: &[&[u32]], pooling: Option<Pooling>, dim: Option<usize>) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Encoder(m, _) => {
                let arr = if seqs.len() == 1 { m.embed(seqs[0], pooling, dim, Some(true))? } else { m.embed_batch(seqs, pooling, dim, Some(true))? };
                let vals = arr.to_vec()?;
                let d = if arr.ndim() == 1 { arr.shape()[0] } else { arr.shape()[1] };
                Ok(vals.chunks_exact(d).map(|c| c.to_vec()).collect())
            }
            Self::Causal(m) => {
                let opts = causal_opts(m, pooling, dim)?;
                seqs.iter().map(|&s| embed_tokens(m, s, opts)).collect()
            }
        }
    }

    fn embed_with_span(&self, tokens: &[u32], start: usize, end: usize, embeds: &Array, pooling: Option<Pooling>, dim: Option<usize>) -> Result<Vec<f32>> {
        let span = [MediaSpan { modality: Modality::Vision, start, end, embeds }];
        match self {
            Self::Encoder(m, _) => m.embed_inputs_embeds(tokens, &span, pooling, dim, Some(true))?.to_vec(),
            Self::Causal(m) => embed_inputs_embeds(m, tokens, &span, causal_opts(m, pooling, dim)?),
        }
    }
}

fn causal_opts(m: &LlamaModel, pooling: Option<Pooling>, dim: Option<usize>) -> Result<EmbedOptions> {
    let ep = match pooling {
        Some(Pooling::Mean) => EmbedPooling::Mean,
        Some(Pooling::Last) => EmbedPooling::Last,
        Some(other) => return Err(Error::InvalidArgument(format!("causal model does not support pooling {other:?}"))),
        None => match m.pooling_type { Some(1) => EmbedPooling::Mean, _ => EmbedPooling::Last },
    };
    Ok(EmbedOptions { pooling: ep, dimensions: dim, normalize: true })
}

fn repeat_to_len(seed: &[u32], target_len: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let take = (target_len - out.len()).min(seed.len());
        out.extend_from_slice(&seed[..take]);
    }
    out
}

struct Track4Set { cands: Vec<Vec<f32>>, r1: f64, hits: usize, margin: f64, shuf: f64, omit: f32 }

fn bench_regime(
    target: &LoadedTarget, seqs: &[Vec<u32>], pooling: Option<Pooling>, dim: Option<usize>, warmup: usize, iters: usize,
) -> Result<(f64, f64, f64)> {
    let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
    let total_toks: usize = seqs.iter().map(Vec::len).sum();
    for _ in 0..warmup { let _ = target.embed_batch_ids(&refs, pooling, dim)?; }
    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = target.embed_batch_ids(&refs, pooling, dim)?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times_ms.sort_by(f64::total_cmp);
    let med_ms = times_ms[times_ms.len() / 2];
    let sec = (med_ms / 1e3).max(1e-9);
    Ok((med_ms / seqs.len() as f64, total_toks as f64 / sec, seqs.len() as f64 / sec))
}

fn encode_frames_and_embed(
    target: &LoadedTarget, tok: &Tokenizer, prefix: &str, frames: &[RgbImage], pooling: Option<Pooling>, dim: Option<usize>,
) -> Result<(Vec<f32>, usize, Array, Vec<usize>)> {
    let store = target.media().ok_or_else(|| Error::InvalidArgument("vision projector not attached".into()))?;
    let cfg = store.config().ok_or_else(|| Error::InvalidArgument("vision projector not attached".into()))?;
    let raw = tok.encode(&format!("{prefix}{}", cfg.kind.prompt_marker()), true)?;
    let (mut frame_arrs, mut frame_counts, mut total_media) = (Vec::with_capacity(frames.len()), Vec::with_capacity(frames.len()), 0usize);
    for f in frames {
        let emb = store.encode_image(f)?;
        let n = emb.n_tokens();
        total_media += n;
        frame_counts.push(n);
        frame_arrs.push(emb.embeds);
    }
    let (tokens, spans) = expand_vision_placeholders(&raw, store.marker_ids(), &[total_media], target.max_seq_len())?;
    let refs: Vec<&Array> = frame_arrs.iter().collect();
    let combined = concat_frame_embeds(&refs)?;
    let vec = target.embed_with_span(&tokens, spans[0].0, spans[0].1, &combined, pooling, dim)?;
    Ok((vec, tokens.len(), combined, frame_counts))
}

fn load_embedding_json_map(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let root = rustymetal::json::parse(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    let obj = root.as_object().ok_or_else(|| Error::Format(format!("{}: expected JSON object {{id: [f32, ...]}}", path.display())))?;
    let mut out = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let arr = v.as_array().ok_or_else(|| Error::Format(format!("{}: entry {k:?} must be a number array", path.display())))?;
        let mut vec = Vec::with_capacity(arr.len());
        for (idx, elem) in arr.iter().enumerate() {
            let x = elem.as_f64().ok_or_else(|| Error::Format(format!("{}: {k}[{idx}] must be a finite number", path.display())))? as f32;
            if !x.is_finite() {
                return Err(Error::Format(format!("{}: {k}[{idx}] is non-finite", path.display())));
            }
            vec.push(x);
        }
        out.insert(k.clone(), vec);
    }
    Ok(out)
}

fn check_finite_and_width(label: &str, vecs: &[Vec<f32>]) -> Result<usize> {
    let Some(first) = vecs.first() else { return Err(Error::Internal(format!("{label}: empty embedding set"))); };
    let width = first.len();
    if width == 0 { return Err(Error::Internal(format!("{label}: zero-width embedding"))); }
    for (i, v) in vecs.iter().enumerate() {
        if v.len() != width {
            return Err(Error::Internal(format!("{label}[{i}] width {} != {width}", v.len())));
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Internal(format!("{label}[{i}] contains non-finite value")));
        }
    }
    Ok(width)
}

fn cosine_and_max_abs(a: &[f32], b: &[f32], label: &str) -> Result<(f64, f32)> {
    if a.len() != b.len() || a.is_empty() {
        return Err(Error::InvalidArgument(format!("{label}: vector width {} != reference width {}", a.len(), b.len())));
    }
    let (mut dot, mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::Internal(format!("{label}: non-finite value in comparison")));
        }
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
        max_abs = max_abs.max((x - y).abs());
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    Ok((dot / denom, max_abs))
}

fn eval_retrieval_metrics(queries: &[Vec<f32>], candidates: &[Vec<f32>]) -> (f64, usize, f64, f64) {
    let n = queries.len();
    let mut hits = 0usize;
    let mut shuffled_hits = 0usize;
    let (mut diag_sum, mut off_sum, mut off_cnt) = (0.0f64, 0.0f64, 0usize);
    for (qi, qv) in queries.iter().enumerate() {
        let mut best_i = usize::MAX;
        let mut best_s = f64::NEG_INFINITY;
        for (di, dv) in candidates.iter().enumerate() {
            let s: f64 = qv.iter().zip(dv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            if di == qi { diag_sum += s; } else { off_sum += s; off_cnt += 1; }
            if s > best_s { best_s = s; best_i = di; }
        }
        if best_i == qi { hits += 1; }
        if best_i == (qi + 1) % n { shuffled_hits += 1; }
    }
    let margin = (diag_sum / n.max(1) as f64) - (off_sum / off_cnt.max(1) as f64);
    (hits as f64 / n.max(1) as f64, hits, margin, shuffled_hits as f64 / n.max(1) as f64)
}

fn compare_map_subset(
    label: &str,
    produced: &[(&str, &Vec<f32>)],
    ref_map: &HashMap<String, Vec<f32>>,
) -> Result<(usize, f64, f32)> {
    let mut matched = 0usize;
    let mut min_cos = 1.0f64;
    let mut max_abs = 0.0f32;
    for &(id, vec) in produced {
        if let Some(rv) = ref_map.get(id) {
            let (cos, ma) = cosine_and_max_abs(vec, rv, &format!("{label}:{id}"))?;
            min_cos = min_cos.min(cos);
            max_abs = max_abs.max(ma);
            matched += 1;
        }
    }
    if matched == 0 {
        return Err(Error::InvalidArgument(format!("{label}: no matching fixture IDs found in reference JSON")));
    }
    Ok((matched, min_cos, max_abs))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut mmproj: Vec<PathBuf> = Vec::new();
    let mut img_min: Option<usize> = None;
    let mut img_max: Option<usize> = None;
    let mut allow_mismatch = false;
    let mut track: Option<String> = None;
    let mut task = "retrieval".to_string();
    let mut pooling: Option<Pooling> = None;
    let mut dimensions: Option<usize> = None;
    let mut ref_embs_path: Option<PathBuf> = None;
    let mut f16_base_path: Option<PathBuf> = None;
    let mut iters: usize = 5;
    let mut warmup: usize = 2;
    let mut log_path: Option<PathBuf> = Some(PathBuf::from("benchmarks/embeddings-history.jsonl"));
    let mut exact = false;
    let mut cpu = false;
    let mut dump_fixture = false;

    let next_arg = |i: &mut usize, flag: &str| -> Result<&str> {
        *i += 1;
        args.get(*i).map(String::as_str).ok_or_else(|| Error::InvalidArgument(format!("{flag} needs a value")))
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => { println!("{HELP}"); return Ok(()); }
            "--dump-fixture" => dump_fixture = true,
            "--allow-mmproj-mismatch" => allow_mismatch = true,
            "--no-log" => log_path = None,
            "--exact" | "--t2" => exact = true,
            "--cpu" => { cpu = true; exact = true; }
            "-mm" | "--mmproj" => mmproj.push(PathBuf::from(next_arg(&mut i, "--mmproj")?)),
            "--image-min-tokens" => {
                let v = next_arg(&mut i, "--image-min-tokens")?;
                img_min = Some(v.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-min-tokens {v:?}")))?);
            }
            "--image-max-tokens" => {
                let v = next_arg(&mut i, "--image-max-tokens")?;
                img_max = Some(v.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-max-tokens {v:?}")))?);
            }
            "--track" => track = Some(next_arg(&mut i, "--track")?.to_string()),
            "--task" => task = next_arg(&mut i, "--task")?.to_string(),
            "--pooling" => {
                let v = next_arg(&mut i, "--pooling")?;
                pooling = if v.eq_ignore_ascii_case("auto") { None } else { Some(Pooling::parse(v)?) };
            }
            "--dimensions" => {
                let v = next_arg(&mut i, "--dimensions")?;
                dimensions = Some(v.parse().map_err(|_| Error::InvalidArgument(format!("invalid --dimensions {v:?}")))?);
            }
            "--reference-embeddings" => ref_embs_path = Some(PathBuf::from(next_arg(&mut i, "--reference-embeddings")?)),
            "--f16-baseline" => f16_base_path = Some(PathBuf::from(next_arg(&mut i, "--f16-baseline")?)),
            "--iters" => {
                let v = next_arg(&mut i, "--iters")?;
                iters = v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error::InvalidArgument("--iters must be >= 1".into()))?;
            }
            "--warmup" => {
                let v = next_arg(&mut i, "--warmup")?;
                warmup = v.parse().map_err(|_| Error::InvalidArgument("--warmup must be >= 0".into()))?;
            }
            "--log" => log_path = Some(PathBuf::from(next_arg(&mut i, "--log")?)),
            arg if !arg.starts_with('-') && model_path.is_none() => model_path = Some(PathBuf::from(arg)),
            other => return Err(Error::InvalidArgument(format!("unknown argument {other:?}\n\n{HELP}"))),
        }
        i += 1;
    }

    if dump_fixture {
        for item in &FIXTURE_32 { println!("{} [{}] {}", item.0, item.1, apply_task_prefix(&task, item)); }
        return Ok(());
    }
    if let Some(t) = track.as_deref()
        && !matches!(t, "1" | "2" | "3" | "4" | "all")
    {
        return Err(Error::InvalidArgument(format!("invalid --track {t:?} (expected 1|2|3|4|all)")));
    }
    if mmproj.is_empty() && (img_min.is_some() || img_max.is_some()) {
        return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
    }
    let Some(path) = model_path else {
        return Err(Error::InvalidArgument(format!("missing <model-dir-or.gguf>\n\n{HELP}")));
    };
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let exec_mode = if exact { ExecMode::Exact } else { ExecMode::Fast };

    let (mut target, tok) = load_target(&path, device, exec_mode)?;
    if !mmproj.is_empty() {
        rustymetal::mmproj::validate_image_token_limits(img_min, img_max)?;
        let meta = rustymetal::mmproj::read_model_metadata(&path, target.hidden_size());
        let classified = rustymetal::mmproj::classify_and_validate(&mmproj, &meta, allow_mismatch)?;
        if let Some(vis) = classified.vision {
            target.attach_vision(&tok, &vis.path, exec_mode, (img_min, img_max))?;
        }
    }

    let has_vision = target.media().is_some();
    if let Some(t) = track.as_deref()
        && matches!(t, "2" | "3" | "4")
        && !has_vision
    {
        return Err(Error::InvalidArgument(format!("--track {t} requires a vision --mmproj")));
    }
    let track_sel = track.as_deref().unwrap_or(if has_vision { "all" } else { "1" });
    let run_t = |n: &str| track_sel == "all" || track_sel == n;
    let mut records = Vec::new();
    let model_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    println!(
        "bench_omni_embed: model={model_name} arch={} device={device:?} mode={exec_mode:?} task={task} track={track_sel}",
        target.arch_name()
    );

    if run_t("1") {
        let text_items: Vec<String> = FIXTURE_32.iter().filter(|it| it.1 == "text").map(|it| apply_task_prefix(&task, it)).collect();
        let seed_toks = tok.encode(&text_items.join(" "), true)?;
        if seed_toks.is_empty() { return Err(Error::InvalidArgument("fixture encoded to 0 tokens".into())); }
        for seq_len in [128usize, 512, 2048] {
            let one = repeat_to_len(&seed_toks, seq_len);
            let (ms_b1, tok_s_b1, docs_s_b1) = bench_regime(&target, std::slice::from_ref(&one), pooling, dimensions, warmup, iters)?;
            let batch16 = vec![one; 16];
            let (ms_b16, tok_s_b16, docs_s_b16) = bench_regime(&target, &batch16, pooling, dimensions, warmup, iters)?;
            println!("  [T1] p{seq_len:4} | B=1: {ms_b1:7.2} ms/doc ({tok_s_b1:8.1} tok/s) | B=16: {ms_b16:7.2} ms/doc ({tok_s_b16:8.1} tok/s, {docs_s_b16:6.1} docs/s)");
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":1,\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"seq_len\":{seq_len},\"b1_ms_per_doc\":{ms_b1:.3},\"b1_tok_s\":{tok_s_b1:.2},\"b1_docs_s\":{docs_s_b1:.2},\"b16_ms_per_doc\":{ms_b16:.3},\"b16_tok_s\":{tok_s_b16:.2},\"b16_docs_s\":{docs_s_b16:.2}}}",
                target.arch_name(), format!("{exec_mode:?}")
            ));
        }
    }

    if has_vision {
        let img_items: Vec<&FixtureRow> = FIXTURE_32.iter().filter(|it| it.1 == "image").collect();
        let vid_items: Vec<&FixtureRow> = FIXTURE_32.iter().filter(|it| it.1 == "video").collect();
        let synth_imgs: Vec<RgbImage> = (0..img_items.len()).map(|idx| synth_fixture_image(idx, 0, 224, 224)).collect();

        if run_t("2") {
            let bench_media = |frames: &[RgbImage]| -> Result<(f64, usize)> {
                for _ in 0..warmup { let _ = encode_frames_and_embed(&target, &tok, "Document: ", frames, pooling, dimensions)?; }
                let (mut times, mut toks) = (Vec::with_capacity(iters), 0usize);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    toks = encode_frames_and_embed(&target, &tok, "Document: ", frames, pooling, dimensions)?.1;
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(f64::total_cmp);
                Ok((times[times.len() / 2], toks))
            };
            let (med, img_toks) = bench_media(std::slice::from_ref(&synth_imgs[0]))?;
            println!("  [T2] image (224x224, {img_toks} toks): {med:7.2} ms/img ({:.1} imgs/s)", 1e3 / med.max(1e-6));
            records.push(format!("{{\"bench_kind\":\"embedding_omni\",\"track\":2,\"modality\":\"image\",\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"tokens\":{img_toks},\"ms_per_item\":{med:.3}}}", target.arch_name(), format!("{exec_mode:?}")));
            for n_frames in [8usize, 16] {
                let frames: Vec<RgbImage> = (0..n_frames).map(|f| synth_fixture_image(0, f, 112, 112)).collect();
                let (med, v_toks) = bench_media(&frames)?;
                println!("  [T2] video ({n_frames}f 112x112, {v_toks} toks): {med:7.2} ms/vid ({:.1} frames/s)", n_frames as f64 * 1e3 / med.max(1e-6));
                records.push(format!("{{\"bench_kind\":\"embedding_omni\",\"track\":2,\"modality\":\"video\",\"frames\":{n_frames},\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"tokens\":{v_toks},\"ms_per_item\":{med:.3}}}", target.arch_name(), format!("{exec_mode:?}")));
            }
        }

        if run_t("3") {
            let store = target.media().ok_or_else(|| Error::InvalidArgument("vision projector not attached".into()))?;
            let vid_frames = [synth_imgs[0].clone(), synth_imgs[1].clone(), synth_imgs[2].clone()];
            let mut single_vecs = Vec::with_capacity(vid_frames.len());
            let mut single_toks = Vec::with_capacity(vid_frames.len());
            for f in &vid_frames {
                let emb = store.encode_image(f)?;
                single_toks.push(emb.n_tokens());
                single_vecs.push(emb.embeds.to_vec()?);
            }
            let (v_img, _, _, _) = encode_frames_and_embed(&target, &tok, "Document: ", std::slice::from_ref(&vid_frames[0]), pooling, dimensions)?;
            let (v_vid, _, combined, frame_counts) = encode_frames_and_embed(&target, &tok, "Document: ", &vid_frames, pooling, dimensions)?;
            let _ = check_finite_and_width("track3", &[v_img.clone(), v_vid.clone()])?;
            let expected_rows: usize = single_toks.iter().sum();
            let shape = combined.shape();
            if frame_counts != single_toks || shape.len() != 2 || shape[0] != expected_rows {
                return Err(Error::Internal(format!("Track 3 video concat shape {:?} / counts {:?} != expected [{expected_rows}, H] / {:?}", shape, frame_counts, single_toks)));
            }
            let mut total_diff_bits = 0usize;
            let mut max_abs = 0.0f32;
            let mut row_off = 0usize;
            for (fi, (&cnt, single_vals)) in single_toks.iter().zip(&single_vecs).enumerate() {
                let slice_vals = combined.try_slice(0, row_off, row_off + cnt)?.to_vec()?;
                row_off += cnt;
                if slice_vals.len() != single_vals.len() {
                    return Err(Error::Internal(format!("Track 3 frame {fi} length mismatch")));
                }
                for (&a, &b) in slice_vals.iter().zip(single_vals) {
                    if a.to_bits() != b.to_bits() { total_diff_bits += 1; }
                    max_abs = max_abs.max((a - b).abs());
                }
            }
            if exec_mode == ExecMode::Exact && total_diff_bits != 0 {
                return Err(Error::Internal(format!("Track 3 Exact multi-frame parity failed: {total_diff_bits} differing bit(s), max_abs={max_abs:e}")));
            }
            let raw_bytes: Vec<u8> = v_img.iter().flat_map(|x| x.to_le_bytes()).collect();
            let digest = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(&raw_bytes));
            let mut ref_suffix = String::new();
            if let Some(rp) = ref_embs_path.as_deref() {
                let ref_map = load_embedding_json_map(rp)?;
                let (matched, min_cos, ref_ma) = compare_map_subset("track3_ref", &[("img-0", &v_img), ("vid-0", &v_vid)], &ref_map)?;
                ref_suffix = format!(",\"ref_matched\":{matched},\"ref_min_cosine\":{min_cos:.6},\"ref_max_abs\":{ref_ma:.6}");
                println!("  [T3] reference comparison ({matched} items): min_cosine={min_cos:.6} max_abs={ref_ma:.3e}");
            }
            println!("  [T3] video 3-frame concat parity: diff_bits={total_diff_bits} max_abs={max_abs:.3e} img0_sha256={digest}");
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":3,\"modality\":\"video\",\"frames\":3,\"model\":{model_name:?},\"mode\":{:?},\"all_frames_diff_bits\":{total_diff_bits},\"max_abs\":{max_abs:.6},\"img0_sha256\":{digest:?}{ref_suffix}}}",
                format!("{exec_mode:?}")
            ));
        }

        if run_t("4") {
            let doc_only_ids = tok.encode("Document: ", true)?;
            let doc_only = target.embed_batch_ids(&[doc_only_ids.as_slice()], pooling, dimensions)?.swap_remove(0);
            let eval_set = |tag: &str, items: &[&FixtureRow], frame_sets: &[Vec<RgbImage>]| -> Result<Track4Set> {
                let (mut cands, mut queries) = (Vec::with_capacity(items.len()), Vec::with_capacity(items.len()));
                for (it, frames) in items.iter().zip(frame_sets) {
                    cands.push(encode_frames_and_embed(&target, &tok, "Document: ", frames, pooling, dimensions)?.0);
                    let q_ids = tok.encode(&format!("Query: {}", it.3), true)?;
                    queries.push(target.embed_batch_ids(&[q_ids.as_slice()], pooling, dimensions)?.swap_remove(0));
                }
                let _ = check_finite_and_width(&format!("{tag}_cand"), &cands)?;
                let _ = check_finite_and_width(&format!("{tag}_query"), &queries)?;
                let (_, omit) = cosine_and_max_abs(&cands[0], &doc_only, &format!("{tag}_omit"))?;
                let (r1, hits, margin, shuf) = eval_retrieval_metrics(&queries, &cands);
                Ok(Track4Set { cands, r1, hits, margin, shuf, omit })
            };
            let img_sets: Vec<Vec<RgbImage>> = synth_imgs.iter().map(|im| vec![im.clone()]).collect();
            let im = eval_set("t4_img", &img_items, &img_sets)?;
            let vid_n = 4usize.min(vid_items.len());
            let vid_sets: Vec<Vec<RgbImage>> = (0..vid_n).map(|idx| (0..4).map(|f| synth_fixture_image(idx, f, 112, 112)).collect()).collect();
            let vd = eval_set("t4_vid", &vid_items[..vid_n], &vid_sets)?;

            let mut f16_suffix = String::new();
            if let Some(fp) = f16_base_path.as_deref() {
                let base_map = load_embedding_json_map(fp)?;
                let mut pairs: Vec<(&str, &Vec<f32>)> = img_items.iter().zip(&im.cands).map(|(it, v)| (it.0, v)).collect();
                pairs.extend(vid_items.iter().take(vid_n).zip(&vd.cands).map(|(it, v)| (it.0, v)));
                let (m, mc, ma) = compare_map_subset("track4_f16", &pairs, &base_map)?;
                f16_suffix = format!(",\"f16_matched\":{m},\"f16_min_cosine\":{mc:.6},\"f16_max_abs\":{ma:.6}");
                println!("  [T4] F16 baseline ({m} items): min_cosine={mc:.6} max_abs={ma:.3e}");
            }
            println!(
                "  [T4] leak-free image R@1={:.3} ({}/{}) margin={:+.4} shuf={:.3} omit={:.3e} | video R@1={:.3} ({}/{vid_n}) margin={:+.4} shuf={:.3} omit={:.3e}",
                im.r1, im.hits, img_items.len(), im.margin, im.shuf, im.omit, vd.r1, vd.hits, vd.margin, vd.shuf, vd.omit
            );
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":4,\"modality\":\"vision_video\",\"model\":{model_name:?},\"mode\":{:?},\"img_recall_at_1\":{:.4},\"img_diag_margin\":{:.6},\"img_shuffled_recall_at_1\":{:.4},\"img_omission_delta\":{:.6},\"vid_recall_at_1\":{:.4},\"vid_diag_margin\":{:.6},\"vid_shuffled_recall_at_1\":{:.4},\"vid_omission_delta\":{:.6}{f16_suffix}}}",
                format!("{exec_mode:?}"), im.r1, im.margin, im.shuf, im.omit, vd.r1, vd.margin, vd.shuf, vd.omit
            ));
        }
    }

    if let Some(lp) = log_path {
        if let Some(parent) = lp.parent() && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| Error::Io(format!("mkdir {}: {e}", parent.display())))?;
        }
        let mut f = OpenOptions::new().create(true).append(true).open(&lp).map_err(|e| Error::Io(format!("open {}: {e}", lp.display())))?;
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
        return Ok((LoadedTarget::Encoder(Box::new(m), None), tok));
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
        Ok::<_, Error>((tok, m))?
    };
    m.exec_mode = exec;
    Ok((LoadedTarget::Causal(Box::new(m)), tok))
}
