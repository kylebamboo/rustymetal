//! Audio benchmark Tracks 2–4 (`10s`/`30s` WAV `wav_rtfx`, precomputed Mel vs full WAV DSP
//! Track 3 parity, and `aud-0..aud-7` Track 4 retrieval + `--f16-baseline` delta).

use crate::LoadedTarget;
use crate::fixtures::{
    FIXTURE_32, FixtureRow, check_finite_and_width, cosine_and_max_abs, eval_f16_audio_baseline,
    eval_retrieval_metrics, synth_fixture_audio,
};
use rustymetal::bert::Pooling;
use rustymetal::embed::{MediaSpan, expand_media_placeholders};
use rustymetal::mmproj::Modality;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Error, ExecMode, Result};
use std::path::Path;
use std::time::Instant;

pub(crate) struct AudioTrackArgs<'a> {
    pub(crate) target: &'a LoadedTarget,
    pub(crate) tok: &'a Tokenizer,
    pub(crate) model_name: &'a str,
    pub(crate) exec_mode: ExecMode,
    pub(crate) pooling: Option<Pooling>,
    pub(crate) dimensions: Option<usize>,
    pub(crate) warmup: usize,
    pub(crate) iters: usize,
    pub(crate) track_sel: &'a str,
    pub(crate) f16_base_path: Option<&'a Path>,
}

fn encode_audio_embeds_and_embed(
    target: &LoadedTarget,
    tok: &Tokenizer,
    prefix: &str,
    embeds: Array,
    pooling: Option<Pooling>,
    dim: Option<usize>,
) -> Result<(Vec<f32>, usize, Array)> {
    let store = target
        .media()
        .ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let marker = store
        .audio_prompt_marker()
        .ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let markers = store
        .audio_marker_ids()
        .ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let raw = tok.encode(&format!("{prefix}{marker}"), true)?;
    let n_aud = embeds.shape().first().copied().unwrap_or(0);
    let (tokens, spans) = expand_media_placeholders(
        &raw,
        None,
        Some(markers),
        &[(Modality::Audio, n_aud)],
        target.max_seq_len(),
    )?;
    let (_, start, end) = spans[0];
    let vec = target.embed_with_span(
        &tokens,
        MediaSpan { modality: Modality::Audio, start, end, embeds: &embeds },
        pooling,
        dim,
    )?;
    Ok((vec, tokens.len(), embeds))
}

fn encode_wav_and_embed(
    target: &LoadedTarget,
    tok: &Tokenizer,
    prefix: &str,
    wav_bytes: &[u8],
    pooling: Option<Pooling>,
    dim: Option<usize>,
) -> Result<(Vec<f32>, usize, Array)> {
    let store = target
        .media()
        .ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let pcm = rustymetal::audio::decode_wav_mono_16k(wav_bytes)?;
    let embeds = store.encode_audio_pcm(&pcm)?;
    encode_audio_embeds_and_embed(target, tok, prefix, embeds, pooling, dim)
}

fn encode_mel_and_embed(
    target: &LoadedTarget,
    tok: &Tokenizer,
    prefix: &str,
    mel_data: &[f32],
    t_mel: usize,
    pooling: Option<Pooling>,
    dim: Option<usize>,
) -> Result<(Vec<f32>, usize, Array)> {
    let store = target
        .media()
        .ok_or_else(|| Error::InvalidArgument("audio projector not attached".into()))?;
    let embeds = store.encode_audio_mel(mel_data, t_mel)?;
    encode_audio_embeds_and_embed(target, tok, prefix, embeds, pooling, dim)
}

fn compare_exact_vecs(label: &str, a: &[f32], b: &[f32], exec_mode: ExecMode) -> Result<(usize, f32)> {
    if a.len() != b.len() {
        return Err(Error::Internal(format!("{label}: vector length mismatch {} != {}", a.len(), b.len())));
    }
    let (mut diff_bits, mut max_abs) = (0usize, 0.0f32);
    for (&x, &y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            diff_bits += 1;
        }
        max_abs = max_abs.max((x - y).abs());
    }
    if exec_mode == ExecMode::Exact && diff_bits != 0 {
        return Err(Error::Internal(format!(
            "{label} Exact parity failed: {diff_bits} differing bit(s), max_abs={max_abs:e}"
        )));
    }
    Ok((diff_bits, max_abs))
}

pub(crate) fn run_audio_tracks(
    args: &AudioTrackArgs<'_>,
    records: &mut Vec<String>,
    track3_produced: &mut Vec<(&'static str, Vec<f32>)>,
) -> Result<()> {
    let run_t = |n: &str| args.track_sel == "all" || args.track_sel == n;
    let aud_items: Vec<&FixtureRow> = FIXTURE_32.iter().filter(|it| it.1 == "audio").collect();

    if run_t("2") {
        for secs in [10usize, 30] {
            let pcm = synth_fixture_audio(0, secs);
            let wav_bytes = rustymetal::audio::encode_pcm16_wav_16k(&pcm);
            for _ in 0..args.warmup {
                let _ = encode_wav_and_embed(
                    args.target, args.tok, "Document: ", &wav_bytes, args.pooling, args.dimensions,
                )?;
            }
            let (mut times, mut a_toks) = (Vec::with_capacity(args.iters), 0usize);
            for _ in 0..args.iters {
                let t0 = Instant::now();
                a_toks = encode_wav_and_embed(
                    args.target, args.tok, "Document: ", &wav_bytes, args.pooling, args.dimensions,
                )?.1;
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            let med = times[times.len() / 2];
            let wav_rtfx = (secs as f64) / (med / 1e3).max(1e-9);
            println!("  [T2] audio ({secs}s 16kHz WAV, {a_toks} toks): {med:7.2} ms/clip (wav_rtfx={wav_rtfx:.1}x)");
            records.push(format!(
                "{{\"bench_kind\":\"embedding_omni\",\"track\":2,\"modality\":\"audio\",\"duration_s\":{secs},\"model\":{:?},\"arch\":{:?},\"mode\":{:?},\"tokens\":{a_toks},\"ms_per_item\":{med:.3},\"wav_rtfx\":{wav_rtfx:.2}}}",
                args.model_name, args.target.arch_name(), format!("{:?}", args.exec_mode)
            ));
        }
    }

    if run_t("3") {
        let pcm_1s = synth_fixture_audio(0, 1);
        let pre_mel = rustymetal::audio::mel::log_mel_16k(&pcm_1s)?;
        let wav_bytes = rustymetal::audio::encode_pcm16_wav_16k(&pcm_1s);

        // (a) Precomputed row-major [T, 128] Mel path (`AudioModel::encode_mel`)
        let (v_mel_a, _, e_mel_a) = encode_mel_and_embed(
            args.target, args.tok, "Document: ", &pre_mel.data, pre_mel.n_frames, args.pooling, args.dimensions,
        )?;
        let (v_mel_b, _, e_mel_b) = encode_mel_and_embed(
            args.target, args.tok, "Document: ", &pre_mel.data, pre_mel.n_frames, args.pooling, args.dimensions,
        )?;
        let _ = check_finite_and_width("track3_aud_mel", &[v_mel_a.clone(), v_mel_b.clone()])?;
        let (mel_diff_bits, mel_max_abs) = compare_exact_vecs("Track 3 track3-aud-mel-0", &e_mel_a.to_vec()?, &e_mel_b.to_vec()?, args.exec_mode)?;
        let _ = compare_exact_vecs("Track 3 track3-aud-mel-0 emb", &v_mel_a, &v_mel_b, args.exec_mode)?;
        let mel_digest = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(
            &v_mel_a.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        ));
        track3_produced.push(("track3-aud-mel-0", v_mel_a));
        println!("  [T3] audio precomputed Mel parity (track3-aud-mel-0): diff_bits={mel_diff_bits} max_abs={mel_max_abs:.3e} sha256={mel_digest}");
        records.push(format!(
            "{{\"bench_kind\":\"embedding_omni\",\"track\":3,\"fixture_id\":\"track3-aud-mel-0\",\"modality\":\"audio_mel\",\"model\":{:?},\"mode\":{:?},\"diff_bits\":{mel_diff_bits},\"max_abs\":{mel_max_abs:.6},\"sha256\":{mel_digest:?}}}",
            args.model_name, format!("{:?}", args.exec_mode)
        ));

        // (b) Full WAV DSP path (`decode_wav_mono_16k` -> host T0 Mel -> encoder -> host)
        let (v_wav_a, _, e_wav_a) = encode_wav_and_embed(
            args.target, args.tok, "Document: ", &wav_bytes, args.pooling, args.dimensions,
        )?;
        let (v_wav_b, _, e_wav_b) = encode_wav_and_embed(
            args.target, args.tok, "Document: ", &wav_bytes, args.pooling, args.dimensions,
        )?;
        let _ = check_finite_and_width("track3_aud_wav", &[v_wav_a.clone(), v_wav_b.clone()])?;
        let (wav_diff_bits, wav_max_abs) = compare_exact_vecs("Track 3 track3-aud-wav-0", &e_wav_a.to_vec()?, &e_wav_b.to_vec()?, args.exec_mode)?;
        let _ = compare_exact_vecs("Track 3 track3-aud-wav-0 emb", &v_wav_a, &v_wav_b, args.exec_mode)?;
        let wav_digest = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(
            &v_wav_a.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        ));
        track3_produced.push(("track3-aud-wav-0", v_wav_a));
        println!("  [T3] audio 1s WAV DSP parity (track3-aud-wav-0): diff_bits={wav_diff_bits} max_abs={wav_max_abs:.3e} sha256={wav_digest}");
        records.push(format!(
            "{{\"bench_kind\":\"embedding_omni\",\"track\":3,\"fixture_id\":\"track3-aud-wav-0\",\"modality\":\"audio_wav\",\"model\":{:?},\"mode\":{:?},\"diff_bits\":{wav_diff_bits},\"max_abs\":{wav_max_abs:.6},\"sha256\":{wav_digest:?}}}",
            args.model_name, format!("{:?}", args.exec_mode)
        ));
    }

    if run_t("4") {
        let doc_only_ids = args.tok.encode("Document: ", true)?;
        let doc_only = args
            .target
            .embed_batch_ids(&[doc_only_ids.as_slice()], args.pooling, args.dimensions)?
            .swap_remove(0);
        let (mut cands, mut queries) = (Vec::with_capacity(aud_items.len()), Vec::with_capacity(aud_items.len()));
        for (idx, it) in aud_items.iter().enumerate() {
            let pcm = synth_fixture_audio(idx, 1);
            let wav_bytes = rustymetal::audio::encode_pcm16_wav_16k(&pcm);
            cands.push(
                encode_wav_and_embed(
                    args.target, args.tok, "Document: ", &wav_bytes, args.pooling, args.dimensions,
                )?.0,
            );
            let q_ids = args.tok.encode(&format!("Query: {}", it.3), true)?;
            queries.push(
                args.target
                    .embed_batch_ids(&[q_ids.as_slice()], args.pooling, args.dimensions)?
                    .swap_remove(0),
            );
        }
        let _ = check_finite_and_width("t4_aud_cand", &cands)?;
        let (mut min_omit, mut max_omit) = (f32::INFINITY, 0.0f32);
        for (ci, c) in cands.iter().enumerate() {
            let (_, d) = cosine_and_max_abs(c, &doc_only, &format!("t4_aud_omit[{ci}]"))?;
            min_omit = min_omit.min(d);
            max_omit = max_omit.max(d);
        }
        let (r1, hits, margin, shuf) = eval_retrieval_metrics(&queries, &cands)?;
        let mut f16_suffix = String::new();
        if let Some(fp) = args.f16_base_path {
            let aud_ids: Vec<&str> = aud_items.iter().map(|it| it.0).collect();
            let b = eval_f16_audio_baseline(fp, &aud_ids, &cands)?;
            let adlt = r1 - b.aud_r1;
            let vs = b
                .vec_stats
                .map(|(mc, ma)| format!(",\"f16_aud_min_cosine\":{mc:.6},\"f16_aud_max_abs\":{ma:.6}"))
                .unwrap_or_default();
            f16_suffix = format!(
                ",\"f16_aud_recall_at_1\":{:.4},\"aud_recall_delta\":{adlt:.4}{vs}",
                b.aud_r1
            );
            println!("  [T4] F16 audio baseline: aud_R@1={:.3} (delta={adlt:+.3})", b.aud_r1);
        }
        println!(
            "  [T4] leak-free audio R@1={r1:.3} ({hits}/{}) margin={margin:+.4} shuf={shuf:.3} omit=[{min_omit:.3e},{max_omit:.3e}]",
            aud_items.len()
        );
        records.push(format!(
            "{{\"bench_kind\":\"embedding_omni\",\"track\":4,\"modality\":\"audio\",\"model\":{:?},\"mode\":{:?},\"aud_recall_at_1\":{r1:.4},\"aud_diag_margin\":{margin:.6},\"aud_shuffled_recall_at_1\":{shuf:.4},\"aud_min_omission_delta\":{min_omit:.6},\"aud_max_omission_delta\":{max_omit:.6}{f16_suffix}}}",
            args.model_name, format!("{:?}", args.exec_mode)
        ));
    }

    Ok(())
}
