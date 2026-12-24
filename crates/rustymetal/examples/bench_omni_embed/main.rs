//! Scoped multimodal & text embedding benchmark harness (`bench_omni_embed`).
//!
//! Apache-2.0 synthetic 32-item deterministic fixture (`8` text / `8` image / `8` audio / `8` video;
//! zero non-commercial assets vendored). For `jina-embeddings-v5.1-omni-*` checkpoints note that
//! upstream weights are licensed CC BY-NC 4.0.
//!
//! - Track 1: pure text embedding throughput (`p128`, `p512`, `p2048` at `B=1` and `B=16`).
//! - Track 2: vision (`8` synthetic images) & video (`8`- and `16`-frame sequences) throughput.
//! - Track 3: `Exact` `0-ULP` multi-frame `concat_frame_embeds` parity across every frame slice
//!   (`track3-vid-0`) plus optional `--reference-embeddings <json>` cosine/max-abs comparison.
//! - Track 4: leak-free synthetic image & video retrieval smoke (`Recall@1`, diagonal cosine margin,
//!   media-omission/shuffle control across all candidates, and `--f16-baseline <json>` recall delta).

mod fixtures;

use fixtures::{
    FIXTURE_32, FixtureRow, Track4Set, apply_task_prefix, check_finite_and_width,
    compare_map_subset, cosine_and_max_abs, eval_f16_baseline, eval_retrieval_metrics,
    load_embedding_json_map, synth_fixture_audio, synth_fixture_image, synth_video_frame,
};
use rustymetal::bert::Pooling;
use rustymetal::embed::{
    EmbedOptions, EmbedPooling, MediaSpan, check_causal_embed_inputs_supported,
    concat_frame_embeds, embed_inputs_embeds, embed_tokens, expand_media_placeholders,
    expand_vision_placeholders,
};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::image::RgbImage;
use rustymetal::mmproj::Modality;
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision::media::MediaStore;
use rustymetal::{Array, Device, Error, ExecMode, Result};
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
  --reference-embeddings PATH Optional JSON map {track3-img-0|track3-vid-0: [f32, ...]} for Track 3
  --f16-baseline PATH         Optional complete F16 baseline JSON for Track 4 per-modality Recall@1 delta
  --iters N / --warmup N      Measured / warmup iterations per regime (default: 5 / 2)
  --log PATH / --no-log       Append JSONL record (default: benchmarks/embeddings-history.jsonl)
  --exact, --t2 / --cpu       Tier T2 bit-exact mode (0-ULP GPU == CPU) / CPU reference
  --dump-fixture / -h, --help Print the 32-item Apache-2.0 fixture summary or this help";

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

    fn attach_audio(&mut self, tok: &Tokenizer, path: &Path, exec: ExecMode) -> Result<()> {
        match self {
            Self::Encoder(m, slot) => {
                if !matches!(m.as_ref(), EncoderModel::Bert(_)) {
                    return Err(Error::Unsupported(format!("--mmproj audio input is not supported on {} encoder models", m.arch_name())));
                }
                *slot = Some(rustymetal::audio::load_store_for_encoder(slot.as_ref(), path, m.device(), exec, m.hidden_size(), tok)?);
            }
            Self::Causal(m) => {
                check_causal_embed_inputs_supported(m)?;
                let _ = rustymetal::audio::attach(m, tok, path, exec)?;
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

    fn embed_with_span(&self, tokens: &[u32], span: MediaSpan<'_>, pooling: Option<Pooling>, dim: Option<usize>) -> Result<Vec<f32>> {
        let spans = [span];
        match self {
            Self::Encoder(m, _) => m.embed_inputs_embeds(tokens, &spans, pooling, dim, Some(true))?.to_vec(),
            Self::Causal(m) => embed_inputs_embeds(m, tokens, &spans, causal_opts(m, pooling, dim)?),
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
    let vec = target.embed_with_span(&tokens, MediaSpan { modality: Modality::Vision, start: spans[0].0, end: spans[0].1, embeds: &combined }, pooling, dim)?;
    Ok((vec, tokens.len(), combined, frame_counts))
}

fn encode_audio_and_embed(
    target: &LoadedTarget, tok: &Tokenizer, prefix: &str, pcm: &[f32], pooling: Option<Pooling>, dim: Option<usize>,
) -> Result<(Vec<f32>, usize, Array)> {
    let store = target.media().ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let marker = store.audio_prompt_marker().ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let markers = store.audio_marker_ids().ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let raw = tok.encode(&format!("{prefix}{marker}"), true)?;
    let embeds = store.encode_audio_pcm(pcm)?;
    let n_aud = embeds.shape().first().copied().unwrap_or(0);
    let (tokens, spans) = expand_media_placeholders(&raw, None, Some(markers), &[(Modality::Audio, n_aud)], target.max_seq_len())?;
    let (_, start, end) = spans[0];
    let vec = target.embed_with_span(&tokens, MediaSpan { modality: Modality::Audio, start, end, embeds: &embeds }, pooling, dim)?;
    Ok((vec, tokens.len(), embeds))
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
    if let Some(t) = track.as_deref() && !matches!(t, "1" | "2" | "3" | "4" | "all") {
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
        if let Some(aud) = classified.audio {
            target.attach_audio(&tok, &aud.path, exec_mode)?;
        }
    }

    let has_vision = target.media().is_some_and(|s| s.has_vision());
    let has_audio = target.media().is_some_and(|s| s.has_audio());
    let has_any_media = has_vision || has_audio;
    if let Some(t) = track.as_deref() && matches!(t, "2" | "3" | "4") && !has_any_media {
        return Err(Error::InvalidArgument(format!("--track {t} requires a vision or audio --mmproj")));
    }
    let track_sel = track.as_deref().unwrap_or(if has_any_media { "all" } else { "1" });
    let run_t = |n: &str| track_sel == "all" || track_sel == n;
    let mut records = Vec::new();
    let model_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    println!("bench_omni_embed: model={model_name} arch={} device={device:?} mode={exec_mode:?} task={task} track={track_sel}", target.arch_name());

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
            let (mut single_vecs, mut single_toks) = (Vec::with_capacity(vid_frames.len()), Vec::with_capacity(vid_frames.len()));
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
            let (mut total_diff_bits, mut max_abs, mut row_off) = (0usize, 0.0f32, 0usize);
            for (fi, (&cnt, single_vals)) in single_toks.iter().zip(&single_vecs).enumerate() {
                let slice_vals = combined.try_slice(0, row_off, row_off + cnt)?.to_vec()?;
                row_off += cnt;
                if slice_vals.len() != single_vals.len() { return Err(Error::Internal(format!("Track 3 frame {fi} length mismatch"))); }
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
                let (matched, min_cos, ref_ma) = compare_map_subset("track3_ref", &[("track3-img-0", &v_img), ("track3-vid-0", &v_vid)], &ref_map)?;
                ref_suffix = format!(",\"ref_matched\":{matched},\"ref_min_cosine\":{min_cos:.6},\"ref_max_abs\":{ref_ma:.6}");
                println!("  [T3] reference comparison ({matched} items): min_cosine={min_cos:.6} max_abs={ref_ma:.3e}");
            }
            println!("  [T3] video 3-frame concat parity (track3-vid-0): diff_bits={total_diff_bits} max_abs={max_abs:.3e} img0_sha256={digest}");
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":3,\"fixture_id\":\"track3-vid-0\",\"modality\":\"video\",\"frames\":3,\"model\":{model_name:?},\"mode\":{:?},\"all_frames_diff_bits\":{total_diff_bits},\"max_abs\":{max_abs:.6},\"img0_sha256\":{digest:?}{ref_suffix}}}",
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
                let (c_dim, q_dim) = (check_finite_and_width(&format!("{tag}_cand"), &cands)?, check_finite_and_width(&format!("{tag}_query"), &queries)?);
                if q_dim != c_dim { return Err(Error::Internal(format!("{tag}: query dim {q_dim} != candidate dim {c_dim}"))); }
                let (mut min_omit, mut max_omit) = (f32::INFINITY, 0.0f32);
                for (ci, c) in cands.iter().enumerate() {
                    let (_, d) = cosine_and_max_abs(c, &doc_only, &format!("{tag}_omit[{ci}]"))?;
                    min_omit = min_omit.min(d);
                    max_omit = max_omit.max(d);
                }
                let (r1, hits, margin, shuf) = eval_retrieval_metrics(&queries, &cands)?;
                Ok(Track4Set { cands, r1, hits, margin, shuf, min_omit, max_omit })
            };
            let img_sets: Vec<Vec<RgbImage>> = synth_imgs.iter().map(|im| vec![im.clone()]).collect();
            let im = eval_set("t4_img", &img_items, &img_sets)?;
            let vid_n = 4usize.min(vid_items.len());
            let vid_sets: Vec<Vec<RgbImage>> = (0..vid_n).map(|idx| (0..4).map(|f| synth_video_frame(idx, f, 112, 112)).collect()).collect();
            let vd = eval_set("t4_vid", &vid_items[..vid_n], &vid_sets)?;

            let mut f16_suffix = String::new();
            if let Some(fp) = f16_base_path.as_deref() {
                let img_ids: Vec<&str> = img_items.iter().map(|it| it.0).collect();
                let vid_ids: Vec<&str> = vid_items.iter().take(vid_n).map(|it| it.0).collect();
                let b = eval_f16_baseline(fp, &img_ids, &vid_ids, &im, &vd)?;
                let (id, vdlt) = (im.r1 - b.img_r1, vd.r1 - b.vid_r1);
                let vs = b.vec_stats.map(|(mc, ma)| format!(",\"f16_min_cosine\":{mc:.6},\"f16_max_abs\":{ma:.6}")).unwrap_or_default();
                f16_suffix = format!(",\"f16_img_recall_at_1\":{:.4},\"img_recall_delta\":{id:.4},\"f16_vid_recall_at_1\":{:.4},\"vid_recall_delta\":{vdlt:.4}{vs}", b.img_r1, b.vid_r1);
                println!("  [T4] F16 baseline: img_R@1={:.3} (delta={id:+.3}) | vid_R@1={:.3} (delta={vdlt:+.3})", b.img_r1, b.vid_r1);
            }
            println!(
                "  [T4] leak-free image R@1={:.3} ({}/{}) margin={:+.4} shuf={:.3} omit=[{:.3e},{:.3e}] | video R@1={:.3} ({}/{vid_n}) margin={:+.4} shuf={:.3} omit=[{:.3e},{:.3e}]",
                im.r1, im.hits, img_items.len(), im.margin, im.shuf, im.min_omit, im.max_omit, vd.r1, vd.hits, vd.margin, vd.shuf, vd.min_omit, vd.max_omit
            );
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":4,\"modality\":\"vision_video\",\"model\":{model_name:?},\"mode\":{:?},\"img_recall_at_1\":{:.4},\"img_diag_margin\":{:.6},\"img_shuffled_recall_at_1\":{:.4},\"img_min_omission_delta\":{:.6},\"img_max_omission_delta\":{:.6},\"vid_recall_at_1\":{:.4},\"vid_diag_margin\":{:.6},\"vid_shuffled_recall_at_1\":{:.4},\"vid_min_omission_delta\":{:.6},\"vid_max_omission_delta\":{:.6}{f16_suffix}}}",
                format!("{exec_mode:?}"), im.r1, im.margin, im.shuf, im.min_omit, im.max_omit, vd.r1, vd.margin, vd.shuf, vd.min_omit, vd.max_omit
            ));
        }
    }

    if has_audio {
        let aud_items: Vec<&FixtureRow> = FIXTURE_32.iter().filter(|it| it.1 == "audio").collect();
        if run_t("2") {
            for secs in [10usize, 30] {
                let pcm = synth_fixture_audio(0, secs);
                for _ in 0..warmup { let _ = encode_audio_and_embed(&target, &tok, "Document: ", &pcm, pooling, dimensions)?; }
                let (mut times, mut a_toks) = (Vec::with_capacity(iters), 0usize);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    a_toks = encode_audio_and_embed(&target, &tok, "Document: ", &pcm, pooling, dimensions)?.1;
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(f64::total_cmp);
                let med = times[times.len() / 2];
                let rtfx = (secs as f64) / (med / 1e3).max(1e-9);
                println!("  [T2] audio ({secs}s 16kHz, {a_toks} toks): {med:7.2} ms/clip (RTFx={rtfx:.1}x)");
                records.push(format!(
                    "{{\"bench_kind\":\"embedding_omni\",\"track\":2,\"modality\":\"audio\",\"duration_s\":{secs},\"model\":{model_name:?},\"arch\":{:?},\"mode\":{:?},\"tokens\":{a_toks},\"ms_per_item\":{med:.3},\"rtfx\":{rtfx:.2}}}",
                    target.arch_name(), format!("{exec_mode:?}")
                ));
            }
        }
        if run_t("3") {
            let pcm_1s = synth_fixture_audio(0, 1);
            let wav_bytes = rustymetal::audio::encode_pcm16_wav_16k(&pcm_1s);
            let dec_pcm = rustymetal::audio::decode_wav_mono_16k(&wav_bytes)?;
            let (v_a, _, ea) = encode_audio_and_embed(&target, &tok, "Document: ", &dec_pcm, pooling, dimensions)?;
            let (v_b, _, eb) = encode_audio_and_embed(&target, &tok, "Document: ", &dec_pcm, pooling, dimensions)?;
            let _ = check_finite_and_width("track3_audio", &[v_a.clone(), v_b.clone()])?;
            let (sa, sb) = (ea.to_vec()?, eb.to_vec()?);
            let diff_bits = sa.iter().zip(&sb).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            if exec_mode == ExecMode::Exact && diff_bits != 0 {
                return Err(Error::Internal(format!("Track 3 Exact audio parity failed: {diff_bits} differing bits")));
            }
            let raw_bytes: Vec<u8> = v_a.iter().flat_map(|x| x.to_le_bytes()).collect();
            let digest = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(&raw_bytes));
            let mut ref_suffix = String::new();
            if let Some(rp) = ref_embs_path.as_deref() {
                let ref_map = load_embedding_json_map(rp)?;
                if ref_map.contains_key("track3-aud-0") {
                    let (matched, min_cos, ref_ma) = compare_map_subset("track3_aud_ref", &[("track3-aud-0", &v_a)], &ref_map)?;
                    ref_suffix = format!(",\"ref_matched\":{matched},\"ref_min_cosine\":{min_cos:.6},\"ref_max_abs\":{ref_ma:.6}");
                }
            }
            println!("  [T3] audio 1s WAV parity (track3-aud-0): diff_bits={diff_bits} aud0_sha256={digest}");
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":3,\"fixture_id\":\"track3-aud-0\",\"modality\":\"audio\",\"model\":{model_name:?},\"mode\":{:?},\"diff_bits\":{diff_bits},\"aud0_sha256\":{digest:?}{ref_suffix}}}",
                format!("{exec_mode:?}")
            ));
        }
        if run_t("4") {
            let doc_only_ids = tok.encode("Document: ", true)?;
            let doc_only = target.embed_batch_ids(&[doc_only_ids.as_slice()], pooling, dimensions)?.swap_remove(0);
            let (mut cands, mut queries) = (Vec::with_capacity(aud_items.len()), Vec::with_capacity(aud_items.len()));
            for (idx, it) in aud_items.iter().enumerate() {
                let pcm = synth_fixture_audio(idx, 1);
                cands.push(encode_audio_and_embed(&target, &tok, "Document: ", &pcm, pooling, dimensions)?.0);
                let q_ids = tok.encode(&format!("Query: {}", it.3), true)?;
                queries.push(target.embed_batch_ids(&[q_ids.as_slice()], pooling, dimensions)?.swap_remove(0));
            }
            let _ = check_finite_and_width("t4_aud_cand", &cands)?;
            let (mut min_omit, mut max_omit) = (f32::INFINITY, 0.0f32);
            for (ci, c) in cands.iter().enumerate() {
                let (_, d) = cosine_and_max_abs(c, &doc_only, &format!("t4_aud_omit[{ci}]"))?;
                min_omit = min_omit.min(d);
                max_omit = max_omit.max(d);
            }
            let (r1, hits, margin, shuf) = eval_retrieval_metrics(&queries, &cands)?;
            println!("  [T4] leak-free audio R@1={r1:.3} ({hits}/{}) margin={margin:+.4} shuf={shuf:.3} omit=[{min_omit:.3e},{max_omit:.3e}]", aud_items.len());
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":4,\"modality\":\"audio\",\"model\":{model_name:?},\"mode\":{:?},\"aud_recall_at_1\":{r1:.4},\"aud_diag_margin\":{margin:.6},\"aud_shuffled_recall_at_1\":{shuf:.4},\"aud_min_omission_delta\":{min_omit:.6},\"aud_max_omission_delta\":{max_omit:.6}}}",
                format!("{exec_mode:?}")
            ));
        }
    }

    if let Some(lp) = log_path {
        if let Some(parent) = lp.parent() && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| Error::Io(format!("mkdir {}: {e}", parent.display())))?;
        }
        let mut f = OpenOptions::new().create(true).append(true).open(&lp).map_err(|e| Error::Io(format!("open {}: {e}", lp.display())))?;
        for line in &records { writeln!(f, "{line}").map_err(|e| Error::Io(format!("write {}: {e}", lp.display())))?; }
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
