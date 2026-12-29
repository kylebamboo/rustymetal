//! 128K snapshot-before-decode capture, `--reuse-summaries` / `--rebuild-summaries` replay,
//! 4-phase timing breakdown, offline router ablations, and per-position KL/oracle diagnostics.

use crate::metrics::{KlStats, TailDistribution, json_float, row_kl_nll_f64};
use rustymetal::json::json_quote;
use rustymetal::kvcache::{
    DyadicAblation, DyadicDiagConfig, DyadicGqaPool, DyadicRouterSource, DyadicScoreNorm,
    KvCacheConfig,
};
use rustymetal::nn::LlamaModel;
use rustymetal::{Dtype, Error, Result};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const REF_MAGIC: &[u8; 8] = b"RMXREFL1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryMode {
    Reuse,
    Rebuild,
}

#[derive(Clone, Debug)]
pub struct SnapshotOpts {
    pub save_dir: Option<PathBuf>,
    pub load_dir: Option<PathBuf>,
    pub summary_mode: SummaryMode,
    pub ablation: Option<DyadicAblation>,
    pub ablation_raw: Option<String>,
    pub diag_positions: Vec<usize>,
    pub diag_out: Option<PathBuf>,
    pub dump_kl: Option<PathBuf>,
}

impl Default for SnapshotOpts {
    fn default() -> Self {
        Self {
            save_dir: None,
            load_dir: None,
            summary_mode: SummaryMode::Reuse,
            ablation: None,
            ablation_raw: None,
            diag_positions: Vec::new(),
            diag_out: None,
            dump_kl: None,
        }
    }
}

pub fn parse_ablation(raw: &str) -> std::result::Result<DyadicAblation, String> {
    let mut parts: Vec<&str> = raw.split(':').collect();
    let drop_forest = if parts.last() == Some(&"noforest") {
        parts.pop();
        true
    } else {
        false
    };
    let parse_gqa = |s: &str| match s {
        "kv" => Ok(DyadicGqaPool::KvHead),
        "g4" => Ok(DyadicGqaPool::Group4),
        "q1" => Ok(DyadicGqaPool::PerQuery),
        _ => Err(format!("--ablation {raw:?}: expected gqa kv|g4|q1, got {s:?}")),
    };
    let parse_norm = |s: &str| match s {
        "lse" => Ok(DyadicScoreNorm::LseMax { add_log_len: false }),
        "lse-log" => Ok(DyadicScoreNorm::LseMax { add_log_len: true }),
        "mean" => Ok(DyadicScoreNorm::RawMean),
        "max" => Ok(DyadicScoreNorm::RawMax),
        "cmax" => Ok(DyadicScoreNorm::CenteredMax),
        _ => Err(format!("--ablation {raw:?}: expected norm lse|lse-log|mean|max|cmax, got {s:?}")),
    };
    match parts.as_slice() {
        ["simhash"] => Ok(DyadicAblation {
            source: DyadicRouterSource::SimHash,
            gqa: DyadicGqaPool::KvHead,
            norm: DyadicScoreNorm::RawMax,
            drop_forest,
        }),
        ["simhash-nolru"] => Ok(DyadicAblation {
            source: DyadicRouterSource::SimHashNoLru,
            gqa: DyadicGqaPool::KvHead,
            norm: DyadicScoreNorm::RawMax,
            drop_forest,
        }),
        ["simhash-nolru", g] => Ok(DyadicAblation {
            source: DyadicRouterSource::SimHashNoLru,
            gqa: parse_gqa(g)?,
            norm: DyadicScoreNorm::RawMax,
            drop_forest,
        }),
        ["blk64", g, n] => Ok(DyadicAblation {
            source: DyadicRouterSource::BlkMean64,
            gqa: parse_gqa(g)?,
            norm: parse_norm(n)?,
            drop_forest,
        }),
        ["sub16", g, n] => Ok(DyadicAblation {
            source: DyadicRouterSource::SubMean16,
            gqa: parse_gqa(g)?,
            norm: parse_norm(n)?,
            drop_forest,
        }),
        _ => Err(format!(
            "--ablation {raw:?}: expected simhash|simhash-nolru[:kv|g4|q1]|<blk64|sub16>:<kv|g4|q1>:<lse|lse-log|mean|max|cmax>[:noforest]"
        )),
    }
}

pub fn parse_positions(raw: &str) -> std::result::Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for s in raw.split(',').filter(|s| !s.is_empty()) {
        let p = s
            .parse::<usize>()
            .map_err(|_| format!("--diagnose-pos: expected comma-separated integers, got {raw:?}"))?;
        out.push(p);
    }
    if out.is_empty() {
        return Err("--diagnose-pos: expected at least one position".into());
    }
    Ok(out)
}

fn hash_ids(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        h ^= u64::from(id);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct RefLogits {
    start_pos: usize,
    n_rows: usize,
    vocab: usize,
    ids_hash: u64,
    // Stored as raw f32 bit patterns (`Dtype::F32` layout) so `row_kl_nll_f64` reads directly.
    rows_f32_bits: Vec<u32>,
}

fn write_ref_logits(path: &Path, rl: &RefLogits) -> Result<u64> {
    let f = File::create(path).map_err(|e| Error::Io(format!("create {}: {e}", path.display())))?;
    let mut w = BufWriter::new(f);
    let mut write_all = |b: &[u8]| w.write_all(b).map_err(|e| Error::Io(format!("write {}: {e}", path.display())));
    write_all(REF_MAGIC)?;
    write_all(&(rl.start_pos as u64).to_le_bytes())?;
    write_all(&(rl.n_rows as u64).to_le_bytes())?;
    write_all(&(rl.vocab as u64).to_le_bytes())?;
    write_all(&rl.ids_hash.to_le_bytes())?;
    let mut buf = Vec::with_capacity(rl.vocab * 4);
    for row in rl.rows_f32_bits.chunks_exact(rl.vocab) {
        buf.clear();
        for &bits in row {
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        write_all(&buf)?;
    }
    w.flush().map_err(|e| Error::Io(format!("flush {}: {e}", path.display())))?;
    Ok(40 + (rl.rows_f32_bits.len() * 4) as u64)
}

fn read_ref_logits(path: &Path) -> Result<RefLogits> {
    let f = File::open(path).map_err(|e| Error::Io(format!("open {}: {e}", path.display())))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
    if &magic != REF_MAGIC {
        return Err(Error::Format(format!("invalid ref logits magic in {}", path.display())));
    }
    let mut hdr = [0u8; 32];
    r.read_exact(&mut hdr)
        .map_err(|e| Error::Io(format!("read header {}: {e}", path.display())))?;
    let start_pos = u64::from_le_bytes(hdr[0..8].try_into().unwrap_or([0; 8])) as usize;
    let n_rows = u64::from_le_bytes(hdr[8..16].try_into().unwrap_or([0; 8])) as usize;
    let vocab = u64::from_le_bytes(hdr[16..24].try_into().unwrap_or([0; 8])) as usize;
    let ids_hash = u64::from_le_bytes(hdr[24..32].try_into().unwrap_or([0; 8]));
    let total = n_rows
        .checked_mul(vocab)
        .ok_or_else(|| Error::Format("ref logits dimensions overflow".into()))?;
    let mut raw = vec![0u8; total * 4];
    r.read_exact(&mut raw)
        .map_err(|e| Error::Io(format!("read payload {}: {e}", path.display())))?;
    let rows_f32_bits: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    Ok(RefLogits { start_pos, n_rows, vocab, ids_hash, rows_f32_bits })
}

#[allow(clippy::too_many_arguments)]
pub fn run_save_snapshot(
    m: &mut LlamaModel,
    ids: &[u32],
    chunk: usize,
    decode_after: usize,
    mode: KvCacheConfig,
    full: KvCacheConfig,
    dir: &Path,
    json: bool,
) -> Result<()> {
    if decode_after == 0 || decode_after >= ids.len() {
        return Err(Error::InvalidArgument(format!(
            "--save-snapshot requires 0 < --decode-after ({decode_after}) < tokens ({})",
            ids.len()
        )));
    }
    fs::create_dir_all(dir).map_err(|e| Error::Io(format!("mkdir {}: {e}", dir.display())))?;
    let t_total = Instant::now();
    let scored_total = ids.len().saturating_sub(1);
    let n_rows = scored_total.saturating_sub(decode_after);

    // Phase 1: Prefill two-plane mode cache to `decode_after`, save KV + dyadic summaries, then drop it.
    let t_mode_prefill = Instant::now();
    let mut cb = m.new_cache_with(mode)?;
    for part in ids[..decode_after].chunks(chunk) {
        let y = m.forward(part, &mut cb, true)?;
        y.eval()?;
    }
    let mode_prefill_s = t_mode_prefill.elapsed().as_secs_f64();
    let kv_path = dir.join("kv_snapshot.rmxkv");
    let t_save_kv = Instant::now();
    let kv_bytes = cb.save_snapshot_file(&kv_path)?;
    let save_kv_s = t_save_kv.elapsed().as_secs_f64();
    let t_sync = Instant::now();
    let synced_blocks = cb.sync_dyadic_summaries()?;
    let sync_s = t_sync.elapsed().as_secs_f64();
    let sum_path = dir.join("dyadic_summaries.bin");
    let sum_bytes = if synced_blocks > 0 {
        cb.save_dyadic_summaries_file(&sum_path)?
    } else {
        0
    };
    drop(cb);

    // Phase 2: Prefill unquantized BF16 reference cache to `decode_after`, decode `n_rows` steps, save F32 logits.
    let t_ref_prefill = Instant::now();
    let mut ca = m.new_cache_with(full)?;
    for part in ids[..decode_after].chunks(chunk) {
        let y = m.forward(part, &mut ca, true)?;
        y.eval()?;
    }
    let ref_prefill_s = t_ref_prefill.elapsed().as_secs_f64();
    let t_ref_decode = Instant::now();
    let mut vocab = 0usize;
    let mut rows_f32_bits: Vec<u32> = Vec::new();
    for p in decode_after..scored_total {
        let y = m.forward(&ids[p..p + 1], &mut ca, false)?;
        let dt = y.dtype();
        let bits = y.to_bits()?;
        if vocab == 0 {
            vocab = bits.len();
            rows_f32_bits.reserve(n_rows * vocab);
        }
        for &b in &bits {
            rows_f32_bits.push(dt.load(b).to_bits());
        }
    }
    let ref_decode_s = t_ref_decode.elapsed().as_secs_f64();
    drop(ca);

    let ref_path = dir.join("ref_logits.bin");
    let rl = RefLogits {
        start_pos: decode_after,
        n_rows,
        vocab,
        ids_hash: hash_ids(ids),
        rows_f32_bits,
    };
    let ref_bytes = write_ref_logits(&ref_path, &rl)?;
    let meta = format!(
        concat!(
            r#"{{"tokens":{},"decode_after":{},"decode_rows":{},"vocab":{},"ids_hash":"{:016x}","#,
            r#""kv_bytes":{},"summary_bytes":{},"synced_blocks":{},"ref_logits_bytes":{},"#,
            r#""mode_prefill_s":{:.3},"save_kv_s":{:.3},"sync_s":{:.3},"ref_prefill_s":{:.3},"ref_decode_s":{:.3},"total_s":{:.3}}}"#,
            "\n"
        ),
        ids.len(),
        decode_after,
        n_rows,
        vocab,
        rl.ids_hash,
        kv_bytes,
        sum_bytes,
        synced_blocks,
        ref_bytes,
        mode_prefill_s,
        save_kv_s,
        sync_s,
        ref_prefill_s,
        ref_decode_s,
        t_total.elapsed().as_secs_f64(),
    );
    fs::write(dir.join("meta.json"), &meta)
        .map_err(|e| Error::Io(format!("write meta.json: {e}")))?;
    if json {
        print!("{meta}");
    } else {
        println!(
            "saved snapshot to {} (pos={decode_after}, rows={n_rows}, vocab={vocab}): kv={:.2} MiB ({save_kv_s:.2}s), summaries={:.2} MiB (sync={sync_s:.2}s), ref_logits={:.2} MiB; prefill mode={mode_prefill_s:.1}s ref={ref_prefill_s:.1}s decode={ref_decode_s:.1}s",
            dir.display(),
            kv_bytes as f64 / (1024.0 * 1024.0),
            sum_bytes as f64 / (1024.0 * 1024.0),
            ref_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_load_snapshot(
    m: &mut LlamaModel,
    ids: &[u32],
    mode: KvCacheConfig,
    opts: &SnapshotOpts,
    json: bool,
) -> Result<()> {
    let dir = opts
        .load_dir
        .as_deref()
        .ok_or_else(|| Error::InvalidArgument("--load-snapshot path missing".into()))?;
    let kv_path = dir.join("kv_snapshot.rmxkv");
    let sum_path = dir.join("dyadic_summaries.bin");
    let ref_path = dir.join("ref_logits.bin");

    // Phase 1: Restore KV snapshot + FP32 reference logits.
    let t_restore = Instant::now();
    let rl = read_ref_logits(&ref_path)?;
    if rl.ids_hash != hash_ids(ids) {
        return Err(Error::InvalidArgument(format!(
            "snapshot token sequence mismatch (expected hash {:016x}, got {:016x})",
            rl.ids_hash,
            hash_ids(ids)
        )));
    }
    let mut cb = m.new_cache_with(mode)?;
    cb.load_snapshot_file(&kv_path, m.device)?;
    let t_restore_io = t_restore.elapsed();

    if cb.len() != rl.start_pos {
        return Err(Error::InvalidArgument(format!(
            "snapshot KV len {} != ref_logits start_pos {}",
            cb.len(),
            rl.start_pos
        )));
    }
    cb.set_dyadic_ablation(opts.ablation);
    if !opts.diag_positions.is_empty() {
        let out_path = opts
            .diag_out
            .clone()
            .unwrap_or_else(|| dir.join("oracle_diag.jsonl"));
        if out_path.exists() {
            let _ = fs::remove_file(&out_path);
        }
        cb.set_dyadic_diag(Some(DyadicDiagConfig {
            positions: opts.diag_positions.clone(),
            out_path,
        }));
    }

    // Phase 2: Summary action (--reuse-summaries vs --rebuild-summaries; skipped if noforest float router).
    let t_sum = Instant::now();
    let skip_dyadic_forest = opts.ablation.is_some_and(|a| {
        a.drop_forest && matches!(a.source, DyadicRouterSource::BlkMean64 | DyadicRouterSource::SubMean16)
    });
    let summary_action = if mode.dyadic_sparse.is_none() || skip_dyadic_forest {
        "skipped"
    } else {
        match opts.summary_mode {
            SummaryMode::Reuse => {
                let _ = cb.load_dyadic_summaries_file(&sum_path)?;
                "reuse"
            }
            SummaryMode::Rebuild => {
                let _ = cb.sync_dyadic_summaries()?;
                "rebuild"
            }
        }
    };
    let t_summary_action = t_sum.elapsed();

    // Phase 3 & 4: Step 1 decode vs Steps 2..N decode (skip unscored final token).
    let mut stats = KlStats::default();
    let mut kls = Vec::with_capacity(rl.n_rows);
    let mut nll_a = 0.0f64;
    let mut nll_b = 0.0f64;
    let mut t_step1 = Duration::ZERO;
    let mut t_rest = Duration::ZERO;
    let mut t_seal_step = Duration::ZERO;
    let mut dump_file = match &opts.dump_kl {
        Some(p) => Some(BufWriter::new(
            File::create(p).map_err(|e| Error::Io(format!("create {}: {e}", p.display())))?,
        )),
        None => None,
    };

    for i in 0..rl.n_rows {
        let p = rl.start_pos + i;
        let is_seal = p >= 16 && (p - 16 + 1).is_multiple_of(64);
        let t0 = Instant::now();
        let yb = m.forward(&ids[p..p + 1], &mut cb, false)?;
        let dt_b = yb.dtype();
        let lb_raw = yb.to_bits()?;
        let step_dt = t0.elapsed();
        if i == 0 {
            t_step1 = step_dt;
        } else {
            t_rest += step_dt;
        }
        if is_seal {
            t_seal_step += step_dt;
        }
        let lb_f32: Vec<u32> = if dt_b == Dtype::F32 {
            lb_raw
        } else {
            lb_raw.iter().map(|&b| dt_b.load(b).to_bits()).collect()
        };
        let ra = &rl.rows_f32_bits[i * rl.vocab..(i + 1) * rl.vocab];
        let next = ids[p + 1] as usize;
        let r = row_kl_nll_f64(ra, &lb_f32, Dtype::F32, next);
        stats.add(r.kl, r.agrees);
        kls.push(r.kl);
        nll_a += r.nll_a;
        nll_b += r.nll_b;
        if let Some(w) = &mut dump_file {
            writeln!(
                w,
                r#"{{"pos":{p},"kl":{:.6},"agrees":{},"argmax_a":{},"argmax_b":{},"nll_a":{:.5},"nll_b":{:.5},"step_ms":{:.2},"seal":{is_seal}}}"#,
                r.kl,
                r.agrees,
                r.argmax_a,
                r.argmax_b,
                r.nll_a,
                r.nll_b,
                step_dt.as_secs_f64() * 1e3,
            )
            .map_err(|e| Error::Io(format!("write dump_kl: {e}")))?;
        }
    }
    if let Some(mut w) = dump_file {
        w.flush().map_err(|e| Error::Io(format!("flush dump_kl: {e}")))?;
    }

    let dist = TailDistribution::new(&stats, &kls, rl.start_pos);
    let rest_steps = rl.n_rows.saturating_sub(1);
    let steady_tps = if rest_steps == 0 || t_rest.is_zero() {
        f64::NAN
    } else {
        rest_steps as f64 / t_rest.as_secs_f64()
    };
    let ppl_a = if stats.count == 0 { f64::NAN } else { (nll_a / stats.count as f64).exp() };
    let ppl_b = if stats.count == 0 { f64::NAN } else { (nll_b / stats.count as f64).exp() };
    if json {
        let ab = opts
            .ablation_raw
            .as_deref()
            .map_or_else(|| "null".into(), json_quote);
        println!(
            concat!(
                r#"{{"snapshot":{}, "mode":{}, "ablation":{}, "summary_action":"{}", "#,
                r#""t_restore_io_s":{:.4}, "t_summary_action_s":{:.4}, "t_step1_decode_s":{:.4}, "#,
                r#""t_steps_2_to_end_s":{:.4}, "t_seal_step_s":{:.4}, "steady_tok_per_sec":{}, "#,
                r#""decode_tail":{}, "perplexity_full":{}, "perplexity_mode":{}}}"#
            ),
            json_quote(&dir.display().to_string()),
            json_quote(&format!("{mode:?}")),
            ab,
            summary_action,
            t_restore_io.as_secs_f64(),
            t_summary_action.as_secs_f64(),
            t_step1.as_secs_f64(),
            t_rest.as_secs_f64(),
            t_seal_step.as_secs_f64(),
            json_float(steady_tps),
            dist.json(),
            json_float(ppl_a),
            json_float(ppl_b),
        );
    } else {
        println!(
            "snapshot replay {} (summary={summary_action}, ablation={:?}): restore={:.3}s summary={:.3}s step1={:.3}s rest({rest_steps})={:.3}s (steady {:.2} tok/s, seal={:.3}s)",
            dir.display(),
            opts.ablation_raw,
            t_restore_io.as_secs_f64(),
            t_summary_action.as_secs_f64(),
            t_step1.as_secs_f64(),
            t_rest.as_secs_f64(),
            steady_tps,
            t_seal_step.as_secs_f64(),
        );
        dist.print("snapshot decode tail");
    }
    Ok(())
}
