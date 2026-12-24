//! Deterministic Apache-2.0 synthetic fixtures and retrieval/baseline metrics for `bench_omni_embed`.

use rustymetal::image::RgbImage;
use rustymetal::{Error, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub type FixtureRow = (&'static str, &'static str, &'static str, &'static str);

pub const FIXTURE_32: [FixtureRow; 32] = [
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
    ("vid-0", "video", "doc", "Synthetic 4-frame translating bright square"),
    ("vid-1", "video", "doc", "Synthetic 4-frame rotating luminance ramp"),
    ("vid-2", "video", "doc", "Synthetic 4-frame expanding concentric rings"),
    ("vid-3", "video", "doc", "Synthetic 4-frame scrolling horizontal bars"),
    ("vid-4", "video", "doc", "Synthetic 16-frame checkerboard phase shift"),
    ("vid-5", "video", "doc", "Synthetic 16-frame bouncing color quadrant"),
    ("vid-6", "video", "doc", "Synthetic 16-frame pulsing grid contrast"),
    ("vid-7", "video", "doc", "Synthetic 16-frame diagonal wipe sequence"),
];

pub struct Track4Set {
    pub cands: Vec<Vec<f32>>,
    pub r1: f64,
    pub hits: usize,
    pub margin: f64,
    pub shuf: f64,
    pub min_omit: f32,
    pub max_omit: f32,
}

/// Canonical `v5.1-omni` task prompt prefix (`"Query: "` / `"Document: "`).
pub fn apply_task_prefix(task: &str, (_, modality, role, text): &FixtureRow) -> String {
    match task {
        "text-matching" => {
            if matches!(*modality, "audio" | "video") { format!("Document: {text}") } else { format!("Query: {text}") }
        }
        _ => if *role == "query" { format!("Query: {text}") } else { format!("Document: {text}") },
    }
}

/// Pure Apache-2.0 deterministic RGB8 image generator for synthetic Tracks 2–4 image fixtures.
pub fn synth_fixture_image(idx: usize, frame: usize, w: u32, h: u32) -> RgbImage {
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

/// Pure Apache-2.0 deterministic 16 kHz mono PCM generator matching `aud-0..aud-7` descriptions
/// (zero libm: uses `reference::rope::{sin_cos_f64, PI}`).
pub fn synth_fixture_audio(idx: usize, duration_secs: usize) -> Vec<f32> {
    let sr = 16_000usize;
    let n = duration_secs.saturating_mul(sr).clamp(160, rustymetal::audio::MAX_SAMPLES);
    let two_pi = 2.0 * reference::rope::PI;
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / (sr as f64);
        let v = match idx % 8 {
            0 => 0.5 * reference::rope::sin_cos_f64(two_pi * 440.0 * t).0,
            1 => {
                let s1 = reference::rope::sin_cos_f64(two_pi * 880.0 * t).0;
                let s2 = reference::rope::sin_cos_f64(two_pi * 1320.0 * t).0;
                0.35 * (s1 + 0.7 * s2)
            }
            2 => {
                let dur = (n as f64) / (sr as f64);
                let phase = two_pi * (200.0 * t + 0.5 * (1800.0 / dur) * t * t);
                0.45 * reference::rope::sin_cos_f64(phase).0
            }
            3 => if i.is_multiple_of(1600) { 0.9 } else { 0.0 },
            4 => {
                let s1 = reference::rope::sin_cos_f64(two_pi * 300.0 * t).0;
                let s3 = reference::rope::sin_cos_f64(two_pi * 900.0 * t).0 / 3.0;
                let s5 = reference::rope::sin_cos_f64(two_pi * 1500.0 * t).0 / 5.0;
                0.5 * (s1 + s3 + s5)
            }
            5 => {
                if (i / 4000).is_multiple_of(2) {
                    let a = reference::rope::sin_cos_f64(two_pi * 697.0 * t).0;
                    let b = reference::rope::sin_cos_f64(two_pi * 1209.0 * t).0;
                    0.35 * (a + b)
                } else { 0.0 }
            }
            6 => {
                let env = 0.5 + 0.5 * reference::rope::sin_cos_f64(two_pi * 5.0 * t).0;
                0.5 * env * reference::rope::sin_cos_f64(two_pi * 1000.0 * t).0
            }
            _ => {
                if i < 4000 { 0.01 * reference::rope::sin_cos_f64(two_pi * 600.0 * t).0 } else { 0.0 }
            }
        };
        pcm.push(reference::fp::flush(v as f32));
    }
    pcm
}

/// Deterministic RGB8 video frame generator matching `vid-0..vid-3` descriptions.
pub fn synth_video_frame(idx: usize, frame: usize, w: u32, h: u32) -> RgbImage {
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    let (f, cx, cy) = (frame as u32, w / 2, h / 2);
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = match idx % 4 {
                0 => {
                    let side = w.min(h) / 5;
                    let sx = (f * w.saturating_sub(side)) / 4;
                    let sy = h.saturating_sub(side) / 2;
                    let on = x >= sx && x < sx + side && y >= sy && y < sy + side;
                    if on { (245, 245, 245) } else { (20, 20, 25) }
                }
                1 => {
                    let v = match f % 4 {
                        0 => x * 255 / w.max(1),
                        1 => y * 255 / h.max(1),
                        2 => (w - 1 - x) * 255 / w.max(1),
                        _ => (h - 1 - y) * 255 / h.max(1),
                    } as u8;
                    (v, v, 180)
                }
                2 => {
                    let (dx, dy) = (x.abs_diff(cx), y.abs_diff(cy));
                    let ring = (dx * dx + dy * dy).isqrt();
                    let on = ring.saturating_sub(f * 6) % 14 < 7;
                    if on { (230, 190, 50) } else { (25, 35, 65) }
                }
                _ => {
                    let on = ((y + f * 10) / 12).is_multiple_of(2);
                    if on { (50, 210, 170) } else { (30, 30, 35) }
                }
            };
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage { width: w, height: h, pixels }
}

pub fn parse_vec_map_obj(obj: &[(String, rustymetal::json::Json)], ctx: &str) -> Result<HashMap<String, Vec<f32>>> {
    let mut out = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let arr = v.as_array().ok_or_else(|| Error::Format(format!("{ctx}: entry {k:?} must be a number array")))?;
        let mut vec = Vec::with_capacity(arr.len());
        for (idx, elem) in arr.iter().enumerate() {
            let x = elem.as_f64().ok_or_else(|| Error::Format(format!("{ctx}: {k}[{idx}] must be finite")))? as f32;
            if !x.is_finite() { return Err(Error::Format(format!("{ctx}: {k}[{idx}] is non-finite"))); }
            vec.push(x);
        }
        out.insert(k.clone(), vec);
    }
    Ok(out)
}

pub fn load_embedding_json_map(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let root = rustymetal::json::parse(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    let obj = root.as_object().ok_or_else(|| Error::Format(format!("{}: expected JSON object", path.display())))?;
    parse_vec_map_obj(obj, &path.display().to_string())
}

pub fn check_finite_and_width(label: &str, vecs: &[Vec<f32>]) -> Result<usize> {
    let Some(first) = vecs.first() else { return Err(Error::Internal(format!("{label}: empty embedding set"))); };
    let width = first.len();
    if width == 0 { return Err(Error::Internal(format!("{label}: zero-width embedding"))); }
    for (i, v) in vecs.iter().enumerate() {
        if v.len() != width { return Err(Error::Internal(format!("{label}[{i}] width {} != {width}", v.len()))); }
        if v.iter().any(|x| !x.is_finite()) { return Err(Error::Internal(format!("{label}[{i}] contains non-finite value"))); }
    }
    Ok(width)
}

pub fn cosine_and_max_abs(a: &[f32], b: &[f32], label: &str) -> Result<(f64, f32)> {
    if a.len() != b.len() || a.is_empty() {
        return Err(Error::InvalidArgument(format!("{label}: vector width {} != reference width {}", a.len(), b.len())));
    }
    let (mut dot, mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() { return Err(Error::Internal(format!("{label}: non-finite value"))); }
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
        max_abs = max_abs.max((x - y).abs());
    }
    Ok((dot / (na.sqrt() * nb.sqrt()).max(1e-12), max_abs))
}

pub fn eval_retrieval_metrics(queries: &[Vec<f32>], candidates: &[Vec<f32>]) -> Result<(f64, usize, f64, f64)> {
    let q_dim = check_finite_and_width("retrieval_queries", queries)?;
    let c_dim = check_finite_and_width("retrieval_candidates", candidates)?;
    if q_dim != c_dim || queries.len() != candidates.len() {
        return Err(Error::Internal(format!("retrieval shape mismatch: queries={}x{q_dim} vs candidates={}x{c_dim}", queries.len(), candidates.len())));
    }
    let (n, mut hits, mut shuf_hits) = (queries.len(), 0usize, 0usize);
    let (mut diag_sum, mut off_sum, mut off_cnt) = (0.0f64, 0.0f64, 0usize);
    for (qi, qv) in queries.iter().enumerate() {
        let (mut best_i, mut best_s) = (usize::MAX, f64::NEG_INFINITY);
        for (di, dv) in candidates.iter().enumerate() {
            let s: f64 = qv.iter().zip(dv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            if di == qi { diag_sum += s; } else { off_sum += s; off_cnt += 1; }
            if s > best_s { best_s = s; best_i = di; }
        }
        if best_i == qi { hits += 1; }
        if best_i == (qi + 1) % n { shuf_hits += 1; }
    }
    let margin = (diag_sum / n.max(1) as f64) - (off_sum / off_cnt.max(1) as f64);
    Ok((hits as f64 / n.max(1) as f64, hits, margin, shuf_hits as f64 / n.max(1) as f64))
}

pub struct Track3RefCoverage {
    pub matched: usize,
    pub missing: Vec<String>,
    pub min_cos: f64,
    pub max_abs: f32,
}

/// Evaluate `--reference-embeddings` across all active Track 3 fixture IDs, surfacing any missing
/// keys explicitly instead of silently omitting them (fails closed if 0 active keys match).
pub fn eval_track3_ref_coverage(
    label: &str,
    produced: &[(&str, &Vec<f32>)],
    ref_map: &HashMap<String, Vec<f32>>,
) -> Result<Track3RefCoverage> {
    let (mut matched, mut min_cos, mut max_abs) = (0usize, 1.0f64, 0.0f32);
    let mut missing = Vec::new();
    for &(id, vec) in produced {
        if let Some(rv) = ref_map.get(id) {
            let (cos, ma) = cosine_and_max_abs(vec, rv, &format!("{label}:{id}"))?;
            min_cos = min_cos.min(cos);
            max_abs = max_abs.max(ma);
            matched += 1;
        } else {
            missing.push(id.to_string());
        }
    }
    if matched == 0 {
        return Err(Error::InvalidArgument(format!("{label}: no matching fixture IDs found in reference JSON")));
    }
    Ok(Track3RefCoverage { matched, missing, min_cos, max_abs })
}

pub fn compare_map_subset(label: &str, produced: &[(&str, &Vec<f32>)], ref_map: &HashMap<String, Vec<f32>>) -> Result<(usize, f64, f32)> {
    let cov = eval_track3_ref_coverage(label, produced, ref_map)?;
    Ok((cov.matched, cov.min_cos, cov.max_abs))
}

pub struct F16AudioBaselineResult {
    pub aud_r1: f64,
    pub vec_stats: Option<(f64, f32)>,
}

/// Validate a complete Track 4 F16 audio baseline (either `{queries, candidates}` vectors covering
/// every scored `aud-*` ID, or a report `{fixture_ids, audio_recall_at_1}`). Refuses partial baselines.
pub fn eval_f16_audio_baseline(
    path: &Path,
    aud_ids: &[&str],
    aud_cands: &[Vec<f32>],
) -> Result<F16AudioBaselineResult> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let root = rustymetal::json::parse(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    if root.as_object().is_none() {
        return Err(Error::InvalidArgument("track4_f16_aud: baseline JSON must be an object".into()));
    }
    if let (Some(qs), Some(cs)) = (root.get("queries").and_then(|v| v.as_object()), root.get("candidates").and_then(|v| v.as_object())) {
        let qm = parse_vec_map_obj(qs, "f16_aud_queries")?;
        let cm = parse_vec_map_obj(cs, "f16_aud_candidates")?;
        let (mut qv, mut cv) = (Vec::with_capacity(aud_ids.len()), Vec::with_capacity(aud_ids.len()));
        for &id in aud_ids {
            qv.push(qm.get(id).ok_or_else(|| Error::InvalidArgument(format!("track4_f16_aud: missing audio query {id:?}")))?.clone());
            cv.push(cm.get(id).ok_or_else(|| Error::InvalidArgument(format!("track4_f16_aud: missing audio candidate {id:?}")))?.clone());
        }
        let (aud_r1, _, _, _) = eval_retrieval_metrics(&qv, &cv)?;
        let pairs: Vec<(&str, &Vec<f32>)> = aud_ids.iter().copied().zip(aud_cands).collect();
        let (_, min_cos, max_abs) = compare_map_subset("track4_f16_aud", &pairs, &cm)?;
        return Ok(F16AudioBaselineResult { aud_r1, vec_stats: Some((min_cos, max_abs)) });
    }
    if let (Some(aud_r1), Some(ids_arr)) = (
        root.get("audio_recall_at_1").and_then(|v| v.as_f64()),
        root.get("fixture_ids").and_then(|v| v.as_array()),
    ) {
        if !aud_r1.is_finite() || !(0.0..=1.0).contains(&aud_r1) {
            return Err(Error::InvalidArgument("track4_f16_aud: audio_recall_at_1 must be in 0..=1".into()));
        }
        let present: HashSet<&str> = ids_arr.iter().filter_map(|v| v.as_str()).collect();
        for &id in aud_ids {
            if !present.contains(id) {
                return Err(Error::InvalidArgument(format!("track4_f16_aud: baseline report missing fixture_id {id:?}")));
            }
        }
        return Ok(F16AudioBaselineResult { aud_r1, vec_stats: None });
    }
    Err(Error::InvalidArgument(
        "track4_f16_aud: baseline JSON must contain complete {queries, candidates} or {fixture_ids, audio_recall_at_1}".into(),
    ))
}

pub struct F16BaselineResult {
    pub img_r1: f64,
    pub vid_r1: f64,
    pub vec_stats: Option<(f64, f32)>,
}

type QueryCandPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Validate a complete Track 4 F16 baseline (either full `{queries, candidates}` vectors for every
/// scored image & video ID, or a baseline report `{fixture_ids, image_recall_at_1, video_recall_at_1}`).
/// Refuses partial or single-vector baselines fail-closed.
pub fn eval_f16_baseline(
    path: &Path,
    img_ids: &[&str],
    vid_ids: &[&str],
    im: &Track4Set,
    vd: &Track4Set,
) -> Result<F16BaselineResult> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let root = rustymetal::json::parse(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    if root.as_object().is_none() {
        return Err(Error::InvalidArgument("track4_f16: baseline JSON must be an object".into()));
    }
    if let (Some(qs), Some(cs)) = (root.get("queries").and_then(|v| v.as_object()), root.get("candidates").and_then(|v| v.as_object())) {
        let qm = parse_vec_map_obj(qs, "f16_queries")?;
        let cm = parse_vec_map_obj(cs, "f16_candidates")?;
        let collect_pair = |ids: &[&str], tag: &str| -> Result<QueryCandPair> {
            let (mut qv, mut cv) = (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len()));
            for &id in ids {
                qv.push(qm.get(id).ok_or_else(|| Error::InvalidArgument(format!("track4_f16: missing {tag} query {id:?}")))?.clone());
                cv.push(cm.get(id).ok_or_else(|| Error::InvalidArgument(format!("track4_f16: missing {tag} candidate {id:?}")))?.clone());
            }
            Ok((qv, cv))
        };
        let (iq, ic) = collect_pair(img_ids, "image")?;
        let (vq, vc) = collect_pair(vid_ids, "video")?;
        let (img_r1, _, _, _) = eval_retrieval_metrics(&iq, &ic)?;
        let (vid_r1, _, _, _) = eval_retrieval_metrics(&vq, &vc)?;
        let mut pairs: Vec<(&str, &Vec<f32>)> = img_ids.iter().copied().zip(&im.cands).collect();
        pairs.extend(vid_ids.iter().copied().zip(&vd.cands));
        let (_, min_cos, max_abs) = compare_map_subset("track4_f16", &pairs, &cm)?;
        return Ok(F16BaselineResult { img_r1, vid_r1, vec_stats: Some((min_cos, max_abs)) });
    }
    if let (Some(img_r1), Some(vid_r1), Some(ids_arr)) = (
        root.get("image_recall_at_1").and_then(|v| v.as_f64()),
        root.get("video_recall_at_1").and_then(|v| v.as_f64()),
        root.get("fixture_ids").and_then(|v| v.as_array()),
    ) {
        if !img_r1.is_finite() || !(0.0..=1.0).contains(&img_r1) || !vid_r1.is_finite() || !(0.0..=1.0).contains(&vid_r1) {
            return Err(Error::InvalidArgument("track4_f16: baseline recall values must be in 0..=1".into()));
        }
        let present: HashSet<&str> = ids_arr.iter().filter_map(|v| v.as_str()).collect();
        for &id in img_ids.iter().chain(vid_ids.iter()) {
            if !present.contains(id) {
                return Err(Error::InvalidArgument(format!("track4_f16: baseline report missing fixture_id {id:?}")));
            }
        }
        return Ok(F16BaselineResult { img_r1, vid_r1, vec_stats: None });
    }
    Err(Error::InvalidArgument(
        "track4_f16: baseline JSON must contain complete {queries, candidates} or {fixture_ids, image_recall_at_1, video_recall_at_1}".into(),
    ))
}
