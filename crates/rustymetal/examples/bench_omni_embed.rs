//! Scoped multimodal & text embedding benchmark harness (`bench_omni_embed`).
//!
//! Apache-2.0 synthetic 32-item deterministic fixture (`8` text / `8` image / `8` audio / `8` video;
//! zero non-commercial assets vendored). For `jina-embeddings-v5.1-omni-*` checkpoints note that
//! upstream weights are licensed CC BY-NC 4.0.
//!
//! - Track 1: pure text embedding throughput (`p128`, `p512`, `p2048` at `B=1` and `B=16`).
//! - Track 2: vision (`8` synthetic images) & video (`8`- and `16`-frame sequences) throughput.
//! - Track 3: `Exact` `0-ULP` per-frame video vs single-image parity & F32 digest.
//! - Track 4: synthetic vision-text retrieval smoke (`Recall@1` & diagonal cosine margin).
//!
//! Logs `"bench_kind": "embedding_omni"` records to `benchmarks/embeddings-history.jsonl`
//! (strictly out of generative canaries).

use rustymetal::bert::Pooling;
use rustymetal::embed::{
    EmbedOptions, EmbedPooling, MediaSpan, concat_frame_embeds, embed_inputs_embeds, embed_tokens,
    expand_vision_placeholders,
};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::image::RgbImage;
use rustymetal::mmproj::Modality;
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision::VisionModel;
use rustymetal::vision::media::MediaStore;
use rustymetal::{Array, Device, Error, ExecMode, Result};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "\
bench_omni_embed — scoped multimodal/text embedding benchmark (Tracks 1–4 text + vision/video)

usage:
  cargo run --release --example bench_omni_embed -- [OPTIONS] <model-dir-or.gguf>

options:
  -mm, --mmproj PATH            Multimodal projector GGUF (repeatable; vision activates Tracks 2–4)
  --image-min-tokens N          Minimum merged vision tokens per image
  --image-max-tokens N          Maximum merged vision tokens per image (cap 8192)
  --allow-mmproj-mismatch       Override non-structural --mmproj task/name-tag mismatch
  --track TRACK                 Benchmark track: 1|2|3|4|all (default: all when vision attached, else 1)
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

#[derive(Clone, Debug)]
struct FixtureItem {
    id: &'static str,
    modality: &'static str,
    role: &'static str,
    text: &'static str,
}

const FIXTURE_32: [FixtureItem; 32] = [
    FixtureItem { id: "txt-0", modality: "text", role: "query", text: "Apple Silicon unified memory bandwidth for transformer prefill" },
    FixtureItem { id: "txt-1", modality: "text", role: "doc", text: "Metal compute shaders stream quantized matmuls directly from unified memory without host copies." },
    FixtureItem { id: "txt-2", modality: "text", role: "query", text: "How does bidirectional rotary position embedding differ from causal attention?" },
    FixtureItem { id: "txt-3", modality: "text", role: "doc", text: "EuroBERT applies 1D sequential NeoX RoPE across all tokens with full bidirectional attention." },
    FixtureItem { id: "txt-4", modality: "text", role: "query", text: "Log-mel spectrogram parameters for 16 kHz Whisper front-end" },
    FixtureItem { id: "txt-5", modality: "text", role: "doc", text: "A 400-sample periodic Hann window with hop 160 produces 128 Slaney mel bins per 10 ms frame." },
    FixtureItem { id: "txt-6", modality: "text", role: "query", text: "Deterministische Gleitkomma-Verifikation auf GPU und CPU" },
    FixtureItem { id: "txt-7", modality: "text", role: "doc", text: "La normalisation L2 intervient apres la troncature Matryoshka en virgule flottante 32 bits." },
    FixtureItem { id: "img-0", modality: "image", role: "doc", text: "Synthetic checkerboard 256-token visual document page 0" },
    FixtureItem { id: "img-1", modality: "image", role: "doc", text: "Synthetic horizontal gradient chart with axis grid 1" },
    FixtureItem { id: "img-2", modality: "image", role: "doc", text: "Synthetic diagonal stripe texture block 2" },
    FixtureItem { id: "img-3", modality: "image", role: "doc", text: "Synthetic two-column invoice layout mask 3" },
    FixtureItem { id: "img-4", modality: "image", role: "doc", text: "Synthetic bar plot silhouette 4" },
    FixtureItem { id: "img-5", modality: "image", role: "doc", text: "Synthetic scatter grid pattern 5" },
    FixtureItem { id: "img-6", modality: "image", role: "doc", text: "Synthetic high-contrast monochrome table 6" },
    FixtureItem { id: "img-7", modality: "image", role: "doc", text: "Synthetic color wheel quadrant tile 7" },
    FixtureItem { id: "aud-0", modality: "audio", role: "doc", text: "Synthetic 440 Hz pure tone 16 kHz mono" },
    FixtureItem { id: "aud-1", modality: "audio", role: "doc", text: "Synthetic 880 Hz harmonic chord 16 kHz mono" },
    FixtureItem { id: "aud-2", modality: "audio", role: "doc", text: "Synthetic linear frequency sweep 200 to 2000 Hz" },
    FixtureItem { id: "aud-3", modality: "audio", role: "doc", text: "Synthetic impulse train at 100 ms intervals" },
    FixtureItem { id: "aud-4", modality: "audio", role: "doc", text: "Synthetic square wave 300 Hz band-limited" },
    FixtureItem { id: "aud-5", modality: "audio", role: "doc", text: "Synthetic dual-tone multi-frequency cadence" },
    FixtureItem { id: "aud-6", modality: "audio", role: "doc", text: "Synthetic amplitude-modulated 1 kHz carrier" },
    FixtureItem { id: "aud-7", modality: "audio", role: "doc", text: "Synthetic quiet floor calibration burst" },
    FixtureItem { id: "vid-0", modality: "video", role: "doc", text: "Synthetic 8-frame translating bright square" },
    FixtureItem { id: "vid-1", modality: "video", role: "doc", text: "Synthetic 8-frame rotating luminance ramp" },
    FixtureItem { id: "vid-2", modality: "video", role: "doc", text: "Synthetic 8-frame expanding concentric rings" },
    FixtureItem { id: "vid-3", modality: "video", role: "doc", text: "Synthetic 8-frame scrolling horizontal bars" },
    FixtureItem { id: "vid-4", modality: "video", role: "doc", text: "Synthetic 16-frame checkerboard phase shift" },
    FixtureItem { id: "vid-5", modality: "video", role: "doc", text: "Synthetic 16-frame bouncing color quadrant" },
    FixtureItem { id: "vid-6", modality: "video", role: "doc", text: "Synthetic 16-frame pulsing grid contrast" },
    FixtureItem { id: "vid-7", modality: "video", role: "doc", text: "Synthetic 16-frame diagonal wipe sequence" },
];

/// Canonical `v5.1-omni` task prompt prefix (`"Query: "` / `"Document: "`, including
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

/// Pure Apache-2.0 deterministic RGB8 image generator for synthetic Tracks 2–4 fixtures.
fn synth_fixture_image(idx: usize, frame: usize, w: u32, h: u32) -> RgbImage {
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    let f = frame as u32;
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = match idx % 8 {
                0 => {
                    let c = if ((x / 8 + y / 8 + f) & 1) == 0 { 235 } else { 20 };
                    (c, c, c)
                }
                1 => (((x * 255 / w.max(1) + f * 17) & 255) as u8, ((y * 255 / h.max(1)) & 255) as u8, 128),
                2 => {
                    let v = (((x + y + f * 7) % 32) * 8).min(255) as u8;
                    (v, 255 - v, ((x * 5) & 255) as u8)
                }
                3 => {
                    let col = if (x > w / 10 && x < w * 9 / 20) || (x > w * 11 / 20 && x < w * 9 / 10) { 240 } else { 30 };
                    (col, col, ((col as u32 + f * 9) & 255) as u8)
                }
                4 => {
                    let bar = ((x / 12 + f) * 29) % h.max(1);
                    let on = y >= h.saturating_sub(bar);
                    if on { (40, 160, 220) } else { (245, 245, 245) }
                }
                5 => {
                    let hit = (x.wrapping_mul(17) ^ y.wrapping_mul(31) ^ f.wrapping_mul(13)).is_multiple_of(29);
                    if hit { (220, 40, 60) } else { (250, 250, 250) }
                }
                6 => {
                    let line = x.is_multiple_of(16) || y.is_multiple_of(12);
                    if line { (15, 15, 15) } else { (245, 245, 245) }
                }
                _ => (
                    if x < w / 2 { 220 } else { 40 },
                    if y < h / 2 { 200 } else { 50 },
                    (((x ^ y) + f * 19) & 255) as u8,
                ),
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
    fn hidden_size(&self) -> usize {
        match self {
            LoadedTarget::Encoder(m, _) => m.hidden_size(),
            LoadedTarget::Causal(m) => m.config.hidden_size,
        }
    }

    fn max_seq_len(&self) -> usize {
        match self {
            LoadedTarget::Encoder(m, _) => m.max_seq_len(),
            LoadedTarget::Causal(m) => m.max_position_embeddings.unwrap_or(usize::MAX),
        }
    }

    fn arch_name(&self) -> &str {
        match self {
            LoadedTarget::Encoder(m, _) => m.arch_name(),
            LoadedTarget::Causal(_) => "causal",
        }
    }

    fn media(&self) -> Option<&std::sync::Arc<MediaStore>> {
        match self {
            LoadedTarget::Encoder(_, s) => s.as_ref(),
            LoadedTarget::Causal(m) => m.media.as_ref(),
        }
    }

    fn attach_vision(
        &mut self,
        tok: &Tokenizer,
        path: &Path,
        exec: ExecMode,
        limits: (Option<usize>, Option<usize>),
    ) -> Result<()> {
        match self {
            LoadedTarget::Encoder(m, slot) => {
                *slot = Some(rustymetal::vision::load_store_for_encoder(
                    path, m.device(), exec, limits, m.hidden_size(), tok,
                )?);
            }
            LoadedTarget::Causal(m) => {
                let _ = rustymetal::vision::attach(m, tok, path, exec, limits)?;
            }
        }
        Ok(())
    }

    fn embed_batch_ids(&self, seqs: &[&[u32]], pooling: Option<Pooling>, dim: Option<usize>) -> Result<Vec<Vec<f32>>> {
        match self {
            LoadedTarget::Encoder(m, _) => {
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
                let opts = causal_opts(m, pooling, dim)?;
                let mut out = Vec::with_capacity(seqs.len());
                for &s in seqs {
                    out.push(embed_tokens(m, s, opts)?);
                }
                Ok(out)
            }
        }
    }

    fn embed_with_span(
        &self,
        tokens: &[u32],
        start: usize,
        end: usize,
        embeds: &Array,
        pooling: Option<Pooling>,
        dim: Option<usize>,
    ) -> Result<Vec<f32>> {
        let span = [MediaSpan { modality: Modality::Vision, start, end, embeds }];
        match self {
            LoadedTarget::Encoder(m, _) => m.embed_inputs_embeds(tokens, &span, pooling, dim, Some(true))?.to_vec(),
            LoadedTarget::Causal(m) => embed_inputs_embeds(m, tokens, &span, causal_opts(m, pooling, dim)?),
        }
    }
}

fn causal_opts(m: &LlamaModel, pooling: Option<Pooling>, dim: Option<usize>) -> Result<EmbedOptions> {
    let ep = match pooling {
        Some(Pooling::Mean) => EmbedPooling::Mean,
        Some(Pooling::Last) => EmbedPooling::Last,
        Some(other) => return Err(Error::InvalidArgument(format!("causal model does not support pooling {other:?}"))),
        None => match m.pooling_type {
            Some(1) => EmbedPooling::Mean,
            _ => EmbedPooling::Last,
        },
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
    Ok((med_ms / seqs.len() as f64, total_toks as f64 / sec, seqs.len() as f64 / sec))
}

fn encode_frames_and_embed(
    target: &LoadedTarget,
    vm: &VisionModel,
    tok: &Tokenizer,
    prefix: &str,
    frames: &[RgbImage],
    pooling: Option<Pooling>,
    dim: Option<usize>,
) -> Result<(Vec<f32>, usize, Vec<Array>)> {
    let store = target.media().ok_or_else(|| Error::InvalidArgument("vision projector not attached".into()))?;
    let marker = vm.config.kind.prompt_marker();
    let prompt = format!("{prefix}{marker}");
    let raw = tok.encode(&prompt, true)?;
    let mut frame_arrs = Vec::with_capacity(frames.len());
    let mut total_media = 0usize;
    for f in frames {
        let emb = vm.encode(f)?;
        total_media += emb.n_tokens();
        frame_arrs.push(emb.embeds);
    }
    let (tokens, spans) = expand_vision_placeholders(&raw, store.marker_ids(), &[total_media], target.max_seq_len())?;
    let refs: Vec<&Array> = frame_arrs.iter().collect();
    let combined = concat_frame_embeds(&refs)?;
    let vec = target.embed_with_span(&tokens, spans[0].0, spans[0].1, &combined, pooling, dim)?;
    Ok((vec, tokens.len(), frame_arrs))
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
            "--image-min-tokens" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--image-min-tokens needs an integer".into()))?;
                img_min = Some(v.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-min-tokens {v:?}")))?);
            }
            "--image-max-tokens" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::InvalidArgument("--image-max-tokens needs an integer".into()))?;
                img_max = Some(v.parse().map_err(|_| Error::InvalidArgument(format!("invalid --image-max-tokens {v:?}")))?);
            }
            "--track" => {
                i += 1;
                track = Some(args.get(i).ok_or_else(|| Error::InvalidArgument("--track needs 1|2|3|4|all".into()))?.clone());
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
            arg if !arg.starts_with('-') && model_path.is_none() => model_path = Some(PathBuf::from(arg)),
            other => return Err(Error::InvalidArgument(format!("unknown argument {other:?}\n\n{HELP}"))),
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

    let (mut target, tok) = load_target(&path, device, exec_mode)?;
    let mut vision_vm: Option<VisionModel> = None;
    if !mmproj.is_empty() {
        rustymetal::mmproj::validate_image_token_limits(img_min, img_max)?;
        let meta = rustymetal::mmproj::read_model_metadata(&path, target.hidden_size());
        let classified = rustymetal::mmproj::classify_and_validate(&mmproj, &meta, allow_mismatch)?;
        if let Some(vis) = classified.vision {
            target.attach_vision(&tok, &vis.path, exec_mode, (img_min, img_max))?;
            let mut vm = VisionModel::load(&vis.path, device)?;
            vm.set_exec_mode(exec_mode);
            vm.set_token_limits(img_min, img_max)?;
            vision_vm = Some(vm);
        }
    }

    let track_sel = track.as_deref().unwrap_or(if vision_vm.is_some() { "all" } else { "1" });
    let run_t = |n: &str| track_sel == "all" || track_sel == n;
    let mut records = Vec::new();
    let model_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    println!(
        "bench_omni_embed: model={model_name} arch={} device={device:?} mode={exec_mode:?} task={task} track={track_sel}",
        target.arch_name()
    );

    if run_t("1") {
        let text_items: Vec<String> = FIXTURE_32.iter().filter(|it| it.modality == "text").map(|it| apply_task_prefix(&task, it)).collect();
        let seed_toks = tok.encode(&text_items.join(" "), true)?;
        if seed_toks.is_empty() {
            return Err(Error::InvalidArgument("fixture encoded to 0 tokens".into()));
        }
        for seq_len in [128usize, 512, 2048] {
            let one = repeat_to_len(&seed_toks, seq_len);
            let (ms_b1, tok_s_b1, docs_s_b1) = bench_regime(&target, std::slice::from_ref(&one), pooling, dimensions, warmup, iters)?;
            let batch16 = vec![one; 16];
            let (ms_b16, tok_s_b16, docs_s_b16) = bench_regime(&target, &batch16, pooling, dimensions, warmup, iters)?;
            println!(
                "  [T1] p{seq_len:4} | B=1: {ms_b1:7.2} ms/doc ({tok_s_b1:8.1} tok/s) | B=16: {ms_b16:7.2} ms/doc ({tok_s_b16:8.1} tok/s, {docs_s_b16:6.1} docs/s)"
            );
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":1,\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"seq_len\":{seq_len},\"b1_ms_per_doc\":{ms_b1:.3},\"b1_tok_s\":{tok_s_b1:.2},\"b1_docs_s\":{docs_s_b1:.2},\"b16_ms_per_doc\":{ms_b16:.3},\"b16_tok_s\":{tok_s_b16:.2},\"b16_docs_s\":{docs_s_b16:.2}}}",
                target.arch_name(),
                format!("{exec_mode:?}")
            ));
        }
    }

    if let Some(vm) = vision_vm.as_ref() {
        let img_items: Vec<&FixtureItem> = FIXTURE_32.iter().filter(|it| it.modality == "image").collect();
        let vid_items: Vec<&FixtureItem> = FIXTURE_32.iter().filter(|it| it.modality == "video").collect();
        let synth_imgs: Vec<RgbImage> = (0..img_items.len()).map(|idx| synth_fixture_image(idx, 0, 224, 224)).collect();

        if run_t("2") {
            for _ in 0..warmup {
                let _ = encode_frames_and_embed(&target, vm, &tok, &apply_task_prefix(&task, img_items[0]), std::slice::from_ref(&synth_imgs[0]), pooling, dimensions)?;
            }
            let mut img_ms = Vec::with_capacity(iters);
            let mut img_toks = 0usize;
            for _ in 0..iters {
                let t0 = Instant::now();
                let (_, toks, _) = encode_frames_and_embed(&target, vm, &tok, &apply_task_prefix(&task, img_items[0]), std::slice::from_ref(&synth_imgs[0]), pooling, dimensions)?;
                img_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                img_toks = toks;
            }
            img_ms.sort_by(f64::total_cmp);
            let med = img_ms[img_ms.len() / 2];
            println!("  [T2] image (224x224, {img_toks} toks): {med:7.2} ms/img ({:.1} imgs/s)", 1e3 / med.max(1e-6));
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":2,\"modality\":\"image\",\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"tokens\":{img_toks},\"ms_per_item\":{med:.3}}}",
                target.arch_name(), format!("{exec_mode:?}")
            ));
            for n_frames in [8usize, 16] {
                let frames: Vec<RgbImage> = (0..n_frames).map(|f| synth_fixture_image(0, f, 112, 112)).collect();
                let v_item = if n_frames == 8 { vid_items[0] } else { vid_items[4] };
                let pfx = apply_task_prefix(&task, v_item);
                for _ in 0..warmup {
                    let _ = encode_frames_and_embed(&target, vm, &tok, &pfx, &frames, pooling, dimensions)?;
                }
                let mut v_ms = Vec::with_capacity(iters);
                let mut v_toks = 0usize;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    let (_, toks, _) = encode_frames_and_embed(&target, vm, &tok, &pfx, &frames, pooling, dimensions)?;
                    v_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    v_toks = toks;
                }
                v_ms.sort_by(f64::total_cmp);
                let med = v_ms[v_ms.len() / 2];
                println!("  [T2] video ({n_frames}f 112x112, {v_toks} toks): {med:7.2} ms/vid ({:.1} frames/s)", n_frames as f64 * 1e3 / med.max(1e-6));
                records.push(format!(
                    "{{\"bench_kind\":\"embedding_omni\",\"track\":2,\"modality\":\"video\",\"frames\":{n_frames},\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"tokens\":{v_toks},\"ms_per_item\":{med:.3}}}",
                    target.arch_name(), format!("{exec_mode:?}")
                ));
            }
        }

        if run_t("3") {
            let pfx = apply_task_prefix(&task, img_items[0]);
            let (v_img, _, single_arrs) = encode_frames_and_embed(&target, vm, &tok, &pfx, std::slice::from_ref(&synth_imgs[0]), pooling, dimensions)?;
            let vid2 = [synth_imgs[0].clone(), synth_imgs[1].clone()];
            let (_, _, vid_arrs) = encode_frames_and_embed(&target, vm, &tok, &pfx, &vid2, pooling, dimensions)?;
            let b_single: Vec<u32> = single_arrs[0].to_vec()?.iter().map(|x| x.to_bits()).collect();
            let b_frame0: Vec<u32> = vid_arrs[0].to_vec()?.iter().map(|x| x.to_bits()).collect();
            let diff_bits = b_single.iter().zip(&b_frame0).filter(|(a, b)| a != b).count();
            let raw_bytes: Vec<u8> = v_img.iter().flat_map(|x| x.to_le_bytes()).collect();
            let digest = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(&raw_bytes));
            println!("  [T3] vision parity: frame0_vs_single_diff_bits={diff_bits} img0_sha256={digest}");
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":3,\"modality\":\"vision\",\"model\":{model_name:?},\"mode\":{:?},\"frame0_diff_bits\":{diff_bits},\"img0_sha256\":{digest:?}}}",
                format!("{exec_mode:?}")
            ));
        }

        if run_t("4") {
            let mut img_vecs = Vec::with_capacity(img_items.len());
            let mut txt_vecs = Vec::with_capacity(img_items.len());
            for (idx, it) in img_items.iter().enumerate() {
                let (iv, _, _) = encode_frames_and_embed(&target, vm, &tok, &apply_task_prefix(&task, it), std::slice::from_ref(&synth_imgs[idx]), pooling, dimensions)?;
                let q_ids = tok.encode(&format!("Query: {}", it.text), true)?;
                let tv = target.embed_batch_ids(&[q_ids.as_slice()], pooling, dimensions)?.swap_remove(0);
                img_vecs.push(iv);
                txt_vecs.push(tv);
            }
            let mut hits = 0usize;
            for (qi, qv) in txt_vecs.iter().enumerate() {
                let best = img_vecs
                    .iter()
                    .enumerate()
                    .map(|(di, dv)| (di, qv.iter().zip(dv).map(|(a, b)| a * b).sum::<f32>()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(usize::MAX, |(di, _)| di);
                if best == qi {
                    hits += 1;
                }
            }
            let recall1 = hits as f64 / img_items.len() as f64;
            println!("  [T4] synthetic vision-text smoke Recall@1={recall1:.3} ({hits}/{})", img_items.len());
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":4,\"modality\":\"vision\",\"model\":{model_name:?},\"mode\":{:?},\"recall_at_1\":{recall1:.4}}}",
                format!("{exec_mode:?}")
            ));
        }
    }

    if let Some(lp) = log_path {
        if let Some(parent) = lp.parent()
            && !parent.as_os_str().is_empty()
        {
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
