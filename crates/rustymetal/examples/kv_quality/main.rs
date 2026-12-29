//! Quality gate of a KV cache mode against the full bf16 cache (docs/inference.md "Long
//! context"): every opt-in mode is a different model, so its distance is measured, not assumed.
//!
//! 1. Teacher-forced over a text file (the first `tokens` tokens, fed in chunks of 512): per
//!    position, KL(p_full || p_mode) of the next-token distributions, argmax agreement, and the
//!    perplexity of the text under each cache.
//! 2. Free-running greedy decoding of `--new` tokens (default 100) from a few chat prompts: the
//!    length of the identical prefix and the position-wise agreement.
//!
//! cargo run --release -p rustymetal --example kv_quality -- <model-dir|file.gguf> <text-file> [tokens]
//!     [--quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--window N --sinks S] [--new N]
//!     [--decision-tokens] [--json] [--arm <quant>[:sparse=<k>[:off|diag|phase-smooth]]]
//!
//! Host-side statistics are f64 diagnostics, not part of any contract.

mod metrics;
mod snapshot;
mod sweep;

use metrics::{
    ArmSpec, KlStats, TAIL_START, TailDistribution, decision_mask, json_float, parse_arm_spec, percentile,
    row_probs_at, score_chunk_parallel, score_exact_chunk_parallel,
};
use rustymetal::json::json_quote;
use rustymetal::kvcache::{DyadicDeltaMode, KvCacheConfig, KvQuant};
use rustymetal::nn::{KvCache, LlamaModel};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, Dtype, ExecMode, Result};
use std::path::Path;
use std::time::{Duration, Instant};

const PROMPTS: [&str; 5] = [
    "Explain how a hash map works, step by step.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "What are the main causes of the French Revolution?",
    "Describe the water cycle to a ten-year-old.",
    "List five tips for writing clear technical documentation, with a sentence on each.",
];

const USAGE: &str = "usage: kv_quality <model-dir|file.gguf> <text-file> [tokens] [--quant|--kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--[no-]kv-tq4-protect-boundaries] [--fast|--exact|--t2] [--attn exact|flash|auto] [--kv-sparse-top-k N] [--window N --sinks S] [--group N] [--new N] [--decision-tokens] [--json]\n\
    --decode-after <pos>  Teacher-force one token at a time after prefill\n\
    --tail-start <pos>    Start the single-comparison tail report at this input position (zero-based)\n\
                         Tail quantiles and max_kl_pos use the same next-token scoring positions\n\
    --loop-passes <n>     Set a loaded looped model's inference depth\n\
    --kv-sparse-delta <off|diag|phase-smooth>  Summary correction (default off)\n\
    --kv-sparse-router <sub16|sub16-g4|simhash>  Block router (default sub16)\n\
    --kv-sparse-tau-mass <f32>  Positive floor-mass scale (phase-smooth only; default 0.01)\n\
    --compare-exact  Compare decision-token KL and perplexity with T2\n\
    --arm <quant>[:sparse=<k>[:off|diag|phase-smooth]]  Repeatable Fast sweep arm vs single unquantized baseline\n\
    --save-snapshot <dir>  Capture pre-decode KV + dyadic summaries + FP32 reference logits at --decode-after\n\
    --load-snapshot <dir>  Replay decode tail from a saved snapshot (skipping prefill & BF16 ref)\n\
    --reuse-summaries | --rebuild-summaries  Reuse saved dyadic summaries (default) or rebuild from KV\n\
    --ablation <spec>      Offline router ablation (simhash|simhash-nolru|<blk64|sub16>:<kv|g4|q1>:<lse|lse-log|mean|max|cmax>[:noforest])\n\
    --diagnose-pos <p,..>  Dump exact TQ4 oracle block mass & ranks at decode position(s)\n\
    --diagnose-out <path>  Output JSONL path for --diagnose-pos (default <snapshot>/oracle_diag.jsonl)\n\
    --dump-kl <path>       Write per-position decode-tail KL JSONL in snapshot replay";

struct Args<'a> {
    dir: &'a str,
    text: &'a str,
    n_tok: usize,
    mode: KvCacheConfig,
    tq4_protect_explicit: bool,
    new: usize,
    decision_tokens: bool,
    json: bool,
    fast: bool,
    attn: Option<AttnImpl>,
    decode_after: Option<usize>,
    tail_start: usize,
    loop_passes: Option<usize>,
    compare_exact: bool,
    arms: Vec<ArmSpec>,
    snap: snapshot::SnapshotOpts,
}

fn parse_count<T: std::str::FromStr>(name: &str, value: &str) -> std::result::Result<T, String> {
    value.parse().map_err(|_| format!("{name}: expected a nonnegative integer, got {value:?}"))
}

fn parse_args<'a>(args: impl IntoIterator<Item = &'a str>) -> std::result::Result<Option<Args<'a>>, String> {
    let mut mode = KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut new = 100usize;
    let (mut decision_tokens, mut json, mut fast) = (false, false, false);
    let mut attn: Option<AttnImpl> = None;
    let (mut decode_after, mut delta, mut router, mut tau_mass) = (None, None, None, None);
    let mut compare_exact = false;
    let mut tail_start = None;
    let mut loop_passes = None;
    let mut raw_arms: Vec<&str> = Vec::new();
    let mut snap = snapshot::SnapshotOpts::default();
    let mut has_single_kv = false;
    let mut pos = vec![];
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a {
            "--" => {
                pos.extend(it);
                break;
            }
            "-h" | "--help" => return Ok(None),
            flag if rustymetal::offload::cli::parse_kv_flag(flag, &mut mode, &mut tq4_protect_explicit) => {}
            "--decision-tokens" => decision_tokens = true,
            "--json" => json = true,
            "--fast" => fast = true,
            "--exact" | "--t2" => fast = false,
            "--compare-exact" => compare_exact = true,
            "--reuse-summaries" => snap.summary_mode = snapshot::SummaryMode::Reuse,
            "--rebuild-summaries" => snap.summary_mode = snapshot::SummaryMode::Rebuild,
            _ if a.starts_with('-') => {
                let (flag, inline) = a.split_once('=').map_or((a, None), |(f, v)| (f, Some(v)));
                let mut val = || {
                    inline
                        .or_else(|| it.next().filter(|s| !s.starts_with('-')))
                        .ok_or_else(|| format!("{flag}: missing value"))
                };
                match flag {
                    "--quant" | "--kv-quant" => {
                        has_single_kv = true;
                        mode.quant = rustymetal::kvcache::parse_kv_quant(val()?)
                            .map_err(|e| format!("{flag}: {e}"))?;
                    }
                    "--attn" => {
                        let v = val()?;
                        attn = if v == "auto" {
                            None
                        } else {
                            Some(v.parse().map_err(|e| format!("{flag}: {e}"))?)
                        };
                    }
                    "--kv-sparse-top-k" => {
                        has_single_kv = true;
                        mode.dyadic_sparse = Some(rustymetal::offload::cli::parse_kv_sparse_top_k(
                            inline.or_else(|| it.next()).unwrap_or_default(),
                        )?);
                    }
                    "--decode-after" => decode_after = Some(parse_count(flag, val()?)?),
                    "--tail-start" => tail_start = Some(parse_count(flag, val()?)?),
                    "--loop-passes" => loop_passes = Some(parse_count(flag, val()?)?),
                    "--kv-sparse-delta" => {
                        delta = Some(match val()? {
                            "off" => DyadicDeltaMode::Off,
                            "diag" => DyadicDeltaMode::DiagClamped,
                            "phase-smooth" => DyadicDeltaMode::PhaseSmooth,
                            _ => return Err("--kv-sparse-delta: expected off, diag, or phase-smooth".into()),
                        });
                    }
                    "--kv-sparse-router" => {
                        router = Some(
                            rustymetal::offload::cli::parse_kv_sparse_router(val()?)
                                .map_err(str::to_string)?,
                        );
                    }
                    "--kv-sparse-tau-mass" => {
                        let v = val()?
                            .parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .ok_or("--kv-sparse-tau-mass: expected a finite positive f32")?;
                        tau_mass = Some(v);
                    }
                    "--window" => mode.window = Some(parse_count(flag, val()?)?),
                    "--sinks" => mode.sinks = parse_count(flag, val()?)?,
                    "--new" => new = parse_count(flag, val()?)?,
                    "--group" => {
                        has_single_kv = true;
                        let g = parse_count(flag, val()?)?;
                        let bits = mode.quant.and_then(|q| q.affine_params()).map_or(8, |(b, _)| b);
                        mode.quant = Some(KvQuant::affine(bits, g));
                    }
                    "--arm" => raw_arms.push(val()?),
                    "--save-snapshot" => snap.save_dir = Some(std::path::PathBuf::from(val()?)),
                    "--load-snapshot" => snap.load_dir = Some(std::path::PathBuf::from(val()?)),
                    "--ablation" => {
                        let raw = val()?;
                        snap.ablation = Some(snapshot::parse_ablation(raw)?);
                        snap.ablation_raw = Some(raw.to_string());
                    }
                    "--diagnose-pos" => snap.diag_positions = snapshot::parse_positions(val()?)?,
                    "--diagnose-out" => snap.diag_out = Some(std::path::PathBuf::from(val()?)),
                    "--dump-kl" => snap.dump_kl = Some(std::path::PathBuf::from(val()?)),
                    _ => return Err(format!("unknown flag {a}")),
                }
            }
            _ => pos.push(a),
        }
    }
    let mut arms = Vec::with_capacity(raw_arms.len());
    if !raw_arms.is_empty() {
        if !fast {
            return Err("kv_quality: --arm requires --fast".into());
        }
        if compare_exact {
            return Err("kv_quality: --arm cannot be combined with --compare-exact".into());
        }
        if has_single_kv || delta.is_some() || router.is_some() {
            return Err("kv_quality: --arm cannot be combined with --quant/--kv-quant/--group/--kv-sparse-top-k/--kv-sparse-delta".into());
        }
        if mode.sinks > 0 && mode.window.is_none() {
            return Err("--kv-sinks requires --kv-window".into());
        }
        for raw in raw_arms {
            arms.push(parse_arm_spec(raw, tau_mass)?);
        }
        if tau_mass.is_some()
            && !arms.iter().any(|a| a.sparse.is_some_and(|s| s.delta_mode() == DyadicDeltaMode::PhaseSmooth))
        {
            return Err("kv_quality: --kv-sparse-tau-mass requires an --arm with phase-smooth".into());
        }
    } else {
        rustymetal::offload::cli::validate_kv_cli_flags(&mode, tq4_protect_explicit, false)?;
        if mode.dyadic_sparse.is_some() && !fast {
            return Err("kv_quality: --kv-sparse-top-k requires --fast".into());
        }
        if delta.is_some() || router.is_some() || tau_mass.is_some() {
            let mut sparse = mode
                .dyadic_sparse
                .ok_or("kv_quality: sparse ablation flags require --kv-sparse-top-k")?;
            if let Some(delta) = delta {
                sparse = sparse.with_delta_mode(delta);
            }
            if let Some(router) = router {
                sparse = sparse.with_router_mode(router);
            }
            if let Some(tau) = tau_mass {
                if sparse.delta_mode() != DyadicDeltaMode::PhaseSmooth {
                    return Err("kv_quality: --kv-sparse-tau-mass requires --kv-sparse-delta phase-smooth".into());
                }
                sparse = sparse
                    .try_with_tau_mass(tau)
                    .map_err(|_| "--kv-sparse-tau-mass: expected a finite positive f32")?;
            }
            mode.dyadic_sparse = Some(sparse);
        }
    }
    let (dir, text, n_tok) = match pos.as_slice() {
        [dir, text] => (*dir, *text, 4096),
        [dir, text, tokens] => (*dir, *text, parse_count::<usize>("tokens", tokens)?),
        _ if pos.len() > 3 => return Err("too many positional arguments".into()),
        _ => return Err("expected <model-dir|file.gguf> and <text-file>".into()),
    };
    if snap.save_dir.is_some() && snap.load_dir.is_some() {
        return Err("kv_quality: --save-snapshot and --load-snapshot are mutually exclusive".into());
    }
    if (snap.save_dir.is_some() || snap.load_dir.is_some()) && (!arms.is_empty() || compare_exact) {
        return Err("kv_quality: snapshot mode cannot be combined with --arm or --compare-exact".into());
    }
    if snap.save_dir.is_some() && decode_after.is_none() {
        return Err("kv_quality: --save-snapshot requires --decode-after <pos>".into());
    }
    if !arms.is_empty() && tail_start.is_some() {
        return Err("--tail-start is only available for a single comparison".into());
    }
    Ok(Some(Args {
        dir, text, n_tok, mode, tq4_protect_explicit, new, decision_tokens, json, fast, attn,
        decode_after, tail_start: tail_start.unwrap_or(TAIL_START), loop_passes, compare_exact, arms, snap,
    }))
}

fn teacher_batches(ids: &[u32], chunk: usize, decode_after: Option<usize>) -> impl Iterator<Item = &[u32]> {
    let (prefill, decode) = ids.split_at(decode_after.unwrap_or(ids.len()).min(ids.len()));
    prefill.chunks(chunk).chain(decode.chunks(1))
}

/// Chunked `Exact` unquantized baseline runner: always advances `exact_a` in `chunks(chunk)`
/// (strictly causal) and serves row slices to `--decode-after` single-token iterations, cutting
/// sequential T2 forward calls in half.
struct ExactARunner {
    cache: KvCache,
    chunk: usize,
    buf_start: usize,
    buf_end: usize,
    buf_bits: Vec<u32>,
    vocab: usize,
}

impl ExactARunner {
    fn new(m: &mut LlamaModel, full: KvCacheConfig, attn: Option<AttnImpl>, chunk: usize) -> Result<Self> {
        let saved = (m.exec_mode, m.attn_impl);
        m.exec_mode = ExecMode::Exact;
        m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, ExecMode::Exact, m, &full);
        let cache = m.new_cache_with(full);
        (m.exec_mode, m.attn_impl) = saved;
        Ok(Self { cache: cache?, chunk, buf_start: 0, buf_end: 0, buf_bits: Vec::new(), vocab: 0 })
    }

    #[allow(clippy::too_many_arguments)]
    fn slice_for<'a>(
        &'a mut self,
        m: &mut LlamaModel,
        ids: &[u32],
        attn: Option<AttnImpl>,
        full: &KvCacheConfig,
        expected_dt: Dtype,
        offset: usize,
        len: usize,
    ) -> Result<&'a [u32]> {
        while self.buf_end < offset + len {
            let next_end = (self.buf_end + self.chunk).min(ids.len());
            let saved = (m.exec_mode, m.attn_impl);
            m.exec_mode = ExecMode::Exact;
            m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, ExecMode::Exact, m, full);
            let out = m.forward(&ids[self.buf_end..next_end], &mut self.cache, false);
            (m.exec_mode, m.attn_impl) = saved;
            let out = out?;
            assert_eq!(out.dtype(), expected_dt, "exact baseline logits dtype");
            let bits = out.to_bits()?;
            self.buf_start = self.buf_end;
            self.buf_end = next_end;
            self.vocab = bits.len() / (self.buf_end - self.buf_start);
            self.buf_bits = bits;
        }
        let rel = offset - self.buf_start;
        Ok(&self.buf_bits[rel * self.vocab..(rel + len) * self.vocab])
    }
}

fn maybe_warn_slow_compare_exact(compare_exact: bool, decode_after: Option<usize>, total_tokens: usize) {
    if compare_exact
        && let Some(pos) = decode_after
        && total_tokens.saturating_sub(pos) > 512
    {
        let steps = total_tokens.saturating_sub(pos);
        let rec_256 = total_tokens.saturating_sub(256);
        let rec_512 = total_tokens.saturating_sub(512);
        eprintln!(
            "kv_quality: warning: --compare-exact with --decode-after {pos} runs {steps} sequential t=1 Exact steps; \
             consider --decode-after {rec_256} (or --decode-after {rec_512}) for faster validation"
        );
    }
}

fn safe_tok_per_sec(timed_tokens: usize, elapsed: Duration) -> f64 {
    if timed_tokens == 0 || elapsed.is_zero() {
        f64::NAN
    } else {
        timed_tokens as f64 / elapsed.as_secs_f64()
    }
}

fn safe_ppl(nll: f64, n: usize) -> f64 {
    if n == 0 { f64::NAN } else { (nll / n as f64).exp() }
}

fn safe_delta_kl(decision: &KlStats, exact_decision: &KlStats) -> f64 {
    if decision.count == 0 || exact_decision.count == 0 {
        f64::NAN
    } else {
        (decision.sum / decision.count as f64 - exact_decision.sum / exact_decision.count as f64).abs()
    }
}

fn fmt_opt_f64(v: f64, fmt_sci: bool) -> String {
    if !v.is_finite() {
        "N/A".into()
    } else if fmt_sci {
        format!("{v:.6e}")
    } else {
        format!("{v:.2}")
    }
}

fn load_model_and_tokenizer(dir: &Path) -> Result<(Tokenizer, LlamaModel)> {
    if dir.extension().is_some_and(|e| e == "gguf") {
        let g = rustymetal::gguf::Gguf::open(dir, Device::Gpu)?;
        g.check_arch()?;
        Ok((Tokenizer::from_gguf(&g)?, g.load_model()?))
    } else {
        Ok((Tokenizer::from_file(dir.join("tokenizer.json"))?, LlamaModel::load(dir, Device::Gpu)?))
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Args {
        dir, text, n_tok, mut mode, tq4_protect_explicit, new, decision_tokens, json, fast, attn,
        decode_after, tail_start, loop_passes, compare_exact, arms, snap,
    } = match parse_args(args.iter().map(String::as_str)) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return Ok(());
        }
        Err(msg) => {
            eprintln!("{msg}\n{USAGE}");
            std::process::exit(2);
        }
    };
    let chunk = 512;
    mode.prefill_chunk = Some(chunk);
    let full = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
    let dir = Path::new(dir);
    let (tok, mut m) = load_model_and_tokenizer(dir)?;
    if let Some(passes) = loop_passes {
        m.set_loop_passes(passes)?;
    }
    m.exec_mode = if fast { ExecMode::Fast } else { ExecMode::Exact };

    let body = std::fs::read_to_string(text).map_err(|e| rustymetal::Error::Io(format!("{text}: {e}")))?;
    let ids = tok.encode(&body, false)?;
    let ids = &ids[..ids.len().min(n_tok)];

    if !arms.is_empty() {
        return sweep::run_arm_sweep(
            &mut m, &tok, dir, ids, chunk, mode, full, tq4_protect_explicit, new, attn,
            decode_after, json, &arms,
        );
    }

    maybe_warn_slow_compare_exact(compare_exact, decode_after, ids.len());

    let mode = rustymetal::offload::cli::resolve_kv_at_load(
        "kv-quality", &m, mode, Some(dir), ids.len().saturating_add(new), 1, tq4_protect_explicit,
    )?;
    m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, m.exec_mode, &m, &mode);
    if let Some(save_dir) = snap.save_dir.as_deref() {
        let pos = decode_after.unwrap_or(0);
        return snapshot::run_save_snapshot(&mut m, ids, chunk, pos, mode, full, save_dir, json);
    }
    if snap.load_dir.is_some() {
        return snapshot::run_load_snapshot(&mut m, ids, mode, &snap, json);
    }
    let decisions = if decision_tokens || compare_exact { Some(decision_mask(&tok, ids)?) } else { None };
    if !json {
        println!(
            "mode {mode:?} vs full (exec_mode={:?}, attn={:?}); text {} tokens",
            m.exec_mode, m.attn_impl, ids.len()
        );
    }

    // 1. teacher-forced
    let (mut ca, mut cb) = (m.new_cache_with(full)?, m.new_cache_with(mode)?);
    let exec_mode = m.exec_mode;
    let mode_attn = m.attn_impl;
    let mut exact = if compare_exact {
        let ea = ExactARunner::new(&mut m, full, attn, chunk)?;
        m.exec_mode = ExecMode::Exact;
        let exact_mode = KvCacheConfig { dyadic_sparse: None, ..mode };
        m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, ExecMode::Exact, &m, &exact_mode);
        let eb = m.new_cache_with(exact_mode)?;
        m.exec_mode = exec_mode;
        m.attn_impl = mode_attn;
        Some((ea, eb, exact_mode))
    } else {
        None
    };

    let (mut exact_decision, mut exact_nll) = (KlStats::default(), 0.0);
    let (mut overall, mut tail) = (KlStats::default(), KlStats::default());
    let (mut chunked_tail, mut decode_tail) = (KlStats::default(), KlStats::default());
    let mut tail_kls = Vec::new();
    let mut early = KlStats::default();
    let (mut decision, mut bulk) = (KlStats::default(), KlStats::default());
    let mut decision_kls: Vec<f64> = Vec::new();
    let (mut nll_a, mut nll_b) = (0.0, 0.0);
    let mut worst: Vec<(f64, usize)> = vec![];
    let (mut offset, mut timed_tokens, mut elapsed) = (0, 0, Duration::ZERO);
    let scored_total = ids.len().saturating_sub(1);
    let kvq_debug = std::env::var_os("KVQ_DEBUG").is_some();

    let mut dt: Option<Dtype> = None;
    for part in teacher_batches(ids, chunk, decode_after) {
        let ya = m.forward(part, &mut ca, false)?;
        let chunk_dt = *dt.get_or_insert_with(|| ya.dtype());
        assert_eq!(ya.dtype(), chunk_dt, "logits dtype");
        let la = ya.to_bits()?;
        let start = Instant::now();
        let yb = m.forward(part, &mut cb, false)?;
        assert_eq!(yb.dtype(), chunk_dt, "mode logits dtype");
        let lb = yb.to_bits()?;
        if decode_after.is_none_or(|pos| offset >= pos) {
            elapsed += start.elapsed();
            timed_tokens += part.len();
        }
        let v = la.len() / part.len();
        let scored = part.len().min(scored_total.saturating_sub(offset));
        let nexts = &ids[offset + 1..offset + 1 + scored];
        let rows = score_chunk_parallel(&la[..scored * v], &lb[..scored * v], chunk_dt, v, nexts);
        for (i, r) in rows.into_iter().enumerate() {
            let p = offset + i;
            overall.add(r.kl, r.agrees);
            if !json {
                worst.push((r.kl, p));
            }
            if kvq_debug && r.kl > 2.0 {
                let (ra, rb) = (&la[i * v..(i + 1) * v], &lb[i * v..(i + 1) * v]);
                let (pa_ta, pa_tb) = row_probs_at(ra, chunk_dt, r.argmax_a, r.argmax_b);
                let (pb_ta, pb_tb) = row_probs_at(rb, chunk_dt, r.argmax_a, r.argmax_b);
                let ctx = tok.decode(&ids[p.saturating_sub(12)..=p], false).unwrap_or_default();
                eprintln!(
                    "p {p} KL {:.2}: {ctx:?} -> full {:?} {:.3} (mode {:.3}), mode {:?} {:.3} (full {:.3})",
                    r.kl,
                    tok.decode(&[r.argmax_a as u32], false).unwrap_or_default(),
                    pa_ta, pb_ta,
                    tok.decode(&[r.argmax_b as u32], false).unwrap_or_default(),
                    pb_tb, pa_tb,
                );
            }
            if p < 4096 {
                early.add(r.kl, r.agrees);
            }
            if p >= tail_start {
                tail.add(r.kl, r.agrees);
                tail_kls.push(r.kl);
                if decode_after.is_some_and(|pos| p >= pos) {
                    decode_tail.add(r.kl, r.agrees);
                } else {
                    chunked_tail.add(r.kl, r.agrees);
                }
                if let Some(mask) = &decisions {
                    if mask[p + 1] {
                        decision.add(r.kl, r.agrees);
                        decision_kls.push(r.kl);
                    } else {
                        bulk.add(r.kl, r.agrees);
                    }
                }
            }
            nll_a += r.nll_a;
            nll_b += r.nll_b;
        }
        if let Some((ea, eb, exact_mode)) = &mut exact {
            m.exec_mode = ExecMode::Exact;
            m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, ExecMode::Exact, &m, exact_mode);
            let eb_arr = m.forward(part, eb, false);
            m.exec_mode = exec_mode;
            m.attn_impl = mode_attn;
            let eb_arr = eb_arr?;
            assert_eq!(eb_arr.dtype(), chunk_dt, "exact logits dtype");
            let eb_bits = eb_arr.to_bits()?;
            let ea_slice = ea.slice_for(&mut m, ids, attn, &full, chunk_dt, offset, part.len())?;
            if scored > 0 {
                let need_kl: Vec<bool> = (0..scored)
                    .map(|i| {
                        let p = offset + i;
                        p >= tail_start && decisions.as_ref().is_some_and(|mask| mask[p + 1])
                    })
                    .collect();
                let ex_rows = score_exact_chunk_parallel(
                    &ea_slice[..scored * v], &eb_bits[..scored * v], chunk_dt, v, nexts, &need_kl,
                );
                for (ex_nll, ex_kl) in ex_rows {
                    exact_nll += ex_nll;
                    if let Some(kl) = ex_kl {
                        exact_decision.add(kl, false);
                    }
                }
            }
        }
        offset += part.len();
    }

    let n = overall.count;
    let (ppl_full, ppl_mode) = (safe_ppl(nll_a, n), safe_ppl(nll_b, n));
    let tok_per_sec = safe_tok_per_sec(timed_tokens, elapsed);
    let tier = if fast { "fast" } else { "exact" };
    let delta_kl = safe_delta_kl(&decision, &exact_decision);
    let delta_ppl = if n == 0 { f64::NAN } else { (ppl_mode - safe_ppl(exact_nll, n)).abs() };
    let decision_p95_kl = percentile(&decision_kls, 0.95);
    let (chunked_kls, decode_kls) = tail_kls.split_at(chunked_tail.count);
    let tail_distribution = TailDistribution::new(&tail, &tail_kls, tail_start);
    let chunked_distribution = TailDistribution::new(&chunked_tail, chunked_kls, tail_start);
    let decode_distribution = TailDistribution::new(&decode_tail, decode_kls, tail_start + chunked_kls.len());
    if !json {
        println!("{tier} teacher-forced throughput {} tok/s", fmt_opt_f64(tok_per_sec, false));
        if compare_exact {
            println!(
                "|Δ Decision-Token KL| {}, |Δ PPL| {} vs. T2",
                fmt_opt_f64(delta_kl, true),
                fmt_opt_f64(delta_ppl, true),
            );
        }
        println!(
            "teacher-forced over {n} positions: KL mean {:.3e} nats (positions >= {tail_start}: {:.3e}), max {:.3e}; argmax agreement {:.2}%; perplexity full {:.4}, mode {:.4}",
            overall.mean(),
            tail.mean(),
            overall.max,
            if n == 0 { f64::NAN } else { 100.0 * overall.agree as f64 / n as f64 },
            ppl_full,
            ppl_mode,
        );
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        let above = |t: f64| worst.iter().filter(|w| w.0 > t).count();
        println!(
            "  KL > 0.1: {} positions, > 1: {}; worst (KL, position): {:?}",
            above(0.1),
            above(1.0),
            worst.iter().take(6).map(|&(k, p)| (format!("{k:.2}"), p)).collect::<Vec<_>>()
        );
        tail_distribution.print(&format!("tail (positions >= {tail_start})"));
        chunked_distribution.print("chunked tail");
        decode_distribution.print("token-by-token decode tail");
        if decision_tokens {
            decision.print(&format!("decision tokens (positions >= {tail_start})"));
            bulk.print(&format!("bulk syntax tokens (positions >= {tail_start})"));
        }
    }

    // 2. free-running greedy
    let (mut same_prefix, mut match_pos, mut total) = (0usize, 0usize, 0usize);
    for p in PROMPTS {
        let text = format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n");
        let pids = tok.encode(&text, false)?;
        let params = rustymetal::random::SamplingParams { temperature: 0.0, ..Default::default() };
        let key = rustymetal::random::Key::new(0);
        let a = m.generate_sampled_in(&mut m.new_cache_with(full)?, &pids, new, &[], &params, key, |_| {})?;
        let b = m.generate_sampled_in(&mut m.new_cache_with(mode)?, &pids, new, &[], &params, key, |_| {})?;
        let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        if !json {
            println!("  greedy {new}: identical prefix {prefix}, position-wise {same}/{}: {p:?}", a.len().min(b.len()));
        }
        same_prefix += prefix;
        match_pos += same;
        total += a.len().min(b.len());
    }
    let prefix = same_prefix as f64 / PROMPTS.len() as f64;
    let greedy_agree = 100.0 * match_pos as f64 / total.max(1) as f64;
    if json {
        let comparison = if compare_exact {
            format!(r#", "delta_decision_token_kl":{}, "delta_ppl":{}"#, json_float(delta_kl), json_float(delta_ppl))
        } else {
            String::new()
        };
        let groups = if decision_tokens {
            format!(
                r#", "decision_tokens":{}, "decision_p95_kl":{}, "bulk_syntax_tokens":{}"#,
                decision.json(), json_float(decision_p95_kl), bulk.json(),
            )
        } else {
            String::new()
        };
        let decode_after_pos = decode_after.map_or_else(|| "null".into(), |pos| pos.to_string());
        println!(
            concat!(
                r#"{{"mode":{}, "exec_mode":"{}", "tok/s":{}, "text_tokens":{}, "teacher_forced":{}, "first_4k":{}, "#,
                r#""tail_start_pos":{}, "decode_after_pos":{}, "tail":{}, "chunked_tail":{}, "decode_tail":{}{}{}, "#,
                r#""perplexity_full":{}, "perplexity_mode":{}, "greedy":{{"prompts":{}, "new_tokens":{}, "#,
                r#""mean_identical_prefix":{}, "argmax_agree_pct":{}}}}}"#,
            ),
            json_quote(&format!("{mode:?}")), tier, json_float(tok_per_sec), ids.len(), overall.json(), early.json(),
            tail_start, decode_after_pos, tail_distribution.json(), chunked_distribution.json(), decode_distribution.json(),
            groups, comparison,
            json_float(ppl_full), json_float(ppl_mode), PROMPTS.len(), new, prefix, greedy_agree,
        );
    } else {
        println!(
            "greedy over {} prompts: identical prefix {:.1} tokens on average, position-wise agreement {:.1}%",
            PROMPTS.len(), prefix, greedy_agree,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
