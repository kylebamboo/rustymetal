//! Quality gate of a KV cache mode against the full bf16 cache (docs/inference.md "Long
//! context"): every opt-in mode is a different model, so its distance is measured, not assumed.
//!
//! 1. Teacher-forced over a text file (the first `tokens` tokens, fed in chunks of 512): per
//!    position, KL(p_full || p_mode) of the next-token distributions, argmax agreement, and the
//!    perplexity of the text under each cache.
//! 2. Free-running greedy decoding of `--new` tokens (default 100) from a few chat prompts: the
//!    length of the identical prefix and the position-wise agreement.
//!
//! cargo run --release -p rustymetal --example kv_quality -- <model-dir> <text-file> [tokens]
//!     [--quant q8|q4] [--window N --sinks S] [--new N] [--decision-tokens] [--json]
//!
//! `--decision-tokens` groups rows at `pos >= 1024` by the observed next token (`pos + 1`).
//! Comparison operators, numeric starts, and identifier starts (including `true`, `false`,
//! `not`, and `return`) are decision tokens. All remaining rows are bulk syntax.
//!
//! Host-side statistics are f64 diagnostics, not part of any contract.

use rustymetal::json::json_quote;
use rustymetal::kvcache::{DyadicDeltaMode, KvCacheConfig, KvQuant};
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Dtype, ExecMode, Result};
use std::time::{Duration, Instant};

const TAIL_START: usize = 1024;

#[derive(Default)]
struct KlStats {
    count: usize,
    sum: f64,
    max: f64,
    agree: usize,
}

impl KlStats {
    fn add(&mut self, kl: f64, agrees: bool) {
        self.count += 1;
        self.sum += kl;
        self.max = self.max.max(kl);
        self.agree += usize::from(agrees);
    }

    fn json(&self) -> String {
        let n = self.count as f64;
        format!(
            r#"{{"count":{},"mean_kl":{},"max_kl":{},"argmax_agree_pct":{}}}"#,
            self.count,
            json_float(self.sum / n),
            json_float(if self.count == 0 { f64::NAN } else { self.max }),
            json_float(100.0 * self.agree as f64 / n),
        )
    }

    fn print(&self, label: &str) {
        let n = self.count as f64;
        if self.count == 0 {
            println!("  {label}: 0 positions; metrics unavailable");
        } else {
            println!(
                "  {label}: {} positions; mean_kl {:.3e}, max_kl {:.3e}, argmax_agree_pct {:.2}%",
                self.count, self.sum / n, self.max, 100.0 * self.agree as f64 / n,
            );
        }
    }
}

fn json_float(value: f64) -> String {
    if value.is_finite() { value.to_string() } else { "null".into() }
}

fn is_decision_token(before: &str, piece: &str, after: &str) -> bool {
    let trimmed = piece.trim_start();
    let Some(first) = trimmed.chars().next() else { return false };
    let prev = if trimmed.len() == piece.len() { before.chars().next_back() } else { None };
    let word_char = |ch: char| ch.is_alphanumeric() || ch == '_';
    if word_char(first) {
        return !prev.is_some_and(word_char);
    }

    // Read the whole comparison even when the tokenizer splits its punctuation across pieces.
    let op_char = |ch: char| matches!(ch, '>' | '<' | '=' | '!');
    if !op_char(first) || prev.is_some_and(op_char) {
        return false;
    }
    let mut op = trimmed.chars().chain(after.chars()).take_while(|&ch| op_char(ch));
    matches!(
        (op.next(), op.next(), op.next()),
        (Some('>' | '<'), None | Some('='), None) | (Some('=' | '!'), Some('='), None)
    )
}

fn decision_mask(tok: &Tokenizer, ids: &[u32]) -> Result<Vec<bool>> {
    // Assemble the decoded pieces with their boundaries intact. This lets us distinguish a
    // token starting an identifier from a subword immediately following another word piece.
    let mut text = String::new();
    let mut ends = vec![0];
    let mut bytes = Vec::new();
    let mut lstrip = tok.lstrip_leading_space();
    for &id in ids {
        bytes.clear();
        tok.append_token_bytes(id, true, &mut lstrip, &mut bytes)?;
        text.push_str(&String::from_utf8_lossy(&bytes));
        ends.push(text.len());
    }
    Ok(ends.windows(2)
        .map(|w| is_decision_token(&text[..w[0]], &text[w[0]..w[1]], &text[w[1]..]))
        .collect())
}

fn log_softmax(row: &[u32], dt: Dtype) -> Vec<f64> {
    let x: Vec<f64> = row.iter().map(|&b| dt.load(b) as f64).collect();
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + x.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - lse).collect()
}

fn argmax(row: &[u32], dt: Dtype) -> usize {
    let mut best = 0;
    for (i, &b) in row.iter().enumerate() {
        if dt.load(b) > dt.load(row[best]) {
            best = i;
        }
    }
    best
}

const USAGE: &str = "usage: kv_quality <model-dir> <text-file> [tokens] [--quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--[no-]kv-tq4-protect-boundaries] [--fast|--exact] [--kv-sparse-top-k N] [--window N --sinks S] [--new N] [--decision-tokens] [--json]\n\
    --decode-after <pos>  Teacher-force one token at a time after prefill\n\
    --kv-sparse-delta <off|diag|phase-smooth>  Summary correction (default diag)\n\
    --kv-sparse-tau-mass <f32>  Positive floor-mass scale (phase-smooth only; default 0.01)\n\
    --compare-exact  Compare decision-token KL and perplexity with T2";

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
    decode_after: Option<usize>,
    compare_exact: bool,
}

fn parse_count<T: std::str::FromStr>(name: &str, value: &str) -> std::result::Result<T, String> {
    value.parse().map_err(|_| format!("{name}: expected a nonnegative integer, got {value:?}"))
}

fn parse_args<'a>(args: impl IntoIterator<Item = &'a str>) -> std::result::Result<Option<Args<'a>>, String> {
    let mut mode = KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut new = 100usize;
    let (mut decision_tokens, mut json, mut fast) = (false, false, false);
    let (mut decode_after, mut delta, mut tau_mass) = (None, None, None);
    let mut compare_exact = false;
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
            "--exact" => fast = false,
            "--compare-exact" => compare_exact = true,
            _ if a.starts_with('-') => {
                let (flag, inline) = a.split_once('=').map_or((a, None), |(f, v)| (f, Some(v)));
                let mut val = || {
                    inline.or_else(|| it.next().filter(|s| !s.starts_with('-')))
                        .ok_or_else(|| format!("{flag}: missing value"))
                };
                match flag {
                    "--quant" | "--kv-quant" => {
                        mode.quant = rustymetal::kvcache::parse_kv_quant(val()?)
                            .map_err(|e| format!("{flag}: {e}"))?;
                    }
                    "--kv-sparse-top-k" => {
                        mode.dyadic_sparse = Some(rustymetal::offload::cli::parse_kv_sparse_top_k(
                            inline.or_else(|| it.next()).unwrap_or_default(),
                        )?);
                    }
                    "--decode-after" => decode_after = Some(parse_count(flag, val()?)?),
                    "--kv-sparse-delta" => {
                        delta = Some(match val()? {
                            "off" => DyadicDeltaMode::Off,
                            "diag" => DyadicDeltaMode::DiagClamped,
                            "phase-smooth" => DyadicDeltaMode::PhaseSmooth,
                            _ => return Err("--kv-sparse-delta: expected off, diag, or phase-smooth".into()),
                        });
                    }
                    "--kv-sparse-tau-mass" => {
                        tau_mass = Some(val()?.parse::<f32>().map_err(|_| "--kv-sparse-tau-mass: expected a finite positive f32")?);
                    }
                    "--window" => mode.window = Some(parse_count(flag, val()?)?),
                    "--sinks" => mode.sinks = parse_count(flag, val()?)?,
                    "--new" => new = parse_count(flag, val()?)?,
                    "--group" => {
                        let g = parse_count(flag, val()?)?;
                        let bits = mode.quant.and_then(|q| q.affine_params()).map_or(8, |(b, _)| b);
                        mode.quant = Some(KvQuant::affine(bits, g));
                    }
                    _ => return Err(format!("unknown flag {a}")),
                }
            }
            _ => pos.push(a),
        }
    }
    rustymetal::offload::cli::validate_kv_cli_flags(&mode, tq4_protect_explicit, false)?;
    if mode.dyadic_sparse.is_some() && !fast {
        return Err("kv_quality: --kv-sparse-top-k requires --fast".into());
    }
    if delta.is_some() || tau_mass.is_some() {
        let mut sparse = mode.dyadic_sparse.ok_or("kv_quality: sparse ablation flags require --kv-sparse-top-k")?;
        if let Some(delta) = delta {
            sparse = sparse.with_delta_mode(delta);
        }
        if let Some(tau) = tau_mass {
            if sparse.delta_mode() != DyadicDeltaMode::PhaseSmooth {
                return Err("kv_quality: --kv-sparse-tau-mass requires --kv-sparse-delta phase-smooth".into());
            }
            sparse = sparse.try_with_tau_mass(tau)
                .map_err(|_| "--kv-sparse-tau-mass: expected a finite positive f32")?;
        }
        mode.dyadic_sparse = Some(sparse);
    }
    let (dir, text, n_tok) = match pos.as_slice() {
        [dir, text] => (*dir, *text, 4096),
        [dir, text, tokens] => (*dir, *text, parse_count::<usize>("tokens", tokens)?),
        _ if pos.len() > 3 => return Err("too many positional arguments".into()),
        _ => return Err("expected <model-dir> and <text-file>".into()),
    };
    Ok(Some(Args { dir, text, n_tok, mode, tq4_protect_explicit, new, decision_tokens, json, fast, decode_after, compare_exact }))
}

fn teacher_batches(ids: &[u32], chunk: usize, decode_after: Option<usize>) -> impl Iterator<Item = &[u32]> {
    let (prefill, decode) = ids.split_at(decode_after.unwrap_or(ids.len()).min(ids.len()));
    prefill.chunks(chunk).chain(decode.chunks(1))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Args { dir, text, n_tok, mut mode, tq4_protect_explicit, new, decision_tokens, json, fast, decode_after, compare_exact } =
        match parse_args(args.iter().map(String::as_str)) {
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
    let dir = std::path::Path::new(dir);
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let mut m = LlamaModel::load(dir, Device::Gpu)?;
    if fast {
        m.exec_mode = ExecMode::Fast;
    }

    // the logits' dtype: the activations', i.e. the embedding's (not the final norm weight's,
    // which is f32 on Qwen3.5); checked against the first logits below
    let dt = match m.embed.linear() {
        rustymetal::nn::Linear::Dense { w, .. } => w.dtype(),
        rustymetal::nn::Linear::Quantized { scales, .. } => scales.dtype(),
        rustymetal::nn::Linear::Gguf { .. } => Dtype::F32,
    };
    let body = std::fs::read_to_string(text).map_err(|e| rustymetal::Error::Io(format!("{text}: {e}")))?;
    let ids = tok.encode(&body, false)?;
    let ids = &ids[..ids.len().min(n_tok)];
    let mode = rustymetal::offload::cli::resolve_kv_at_load(
        "kv-quality", &m, mode, Some(dir), ids.len().saturating_add(new), 1, tq4_protect_explicit,
    )?;
    let decisions = if decision_tokens || compare_exact { Some(decision_mask(&tok, ids)?) } else { None };
    if !json {
        println!("mode {mode:?} vs full; text {} tokens", ids.len());
    }

    // 1. teacher-forced
    let (mut ca, mut cb) = (m.new_cache_with(full)?, m.new_cache_with(mode)?);
    let exec_mode = m.exec_mode;
    let exact = if compare_exact {
        m.exec_mode = ExecMode::Exact;
        let exact_mode = KvCacheConfig { dyadic_sparse: None, ..mode };
        let caches = (m.new_cache_with(full)?, m.new_cache_with(exact_mode)?);
        m.exec_mode = exec_mode;
        Some(caches)
    } else {
        None
    };
    let mut exact = exact;
    let (mut exact_decision, mut exact_nll) = (KlStats::default(), 0.0);
    let (mut overall, mut tail) = (KlStats::default(), KlStats::default());
    let (mut decision, mut bulk) = (KlStats::default(), KlStats::default());
    let (mut nll_a, mut nll_b) = (0.0, 0.0);
    let mut worst: Vec<(f64, usize)> = vec![];
    let (mut offset, mut timed_tokens, mut elapsed) = (0, 0, Duration::ZERO);
    for part in teacher_batches(ids, chunk, decode_after) {
        let ya = m.forward(part, &mut ca, false)?;
        assert_eq!(ya.dtype(), dt, "logits dtype");
        let la = ya.to_bits()?;
        let start = Instant::now();
        let lb = m.forward(part, &mut cb, false)?.to_bits()?;
        if decode_after.is_none_or(|pos| offset >= pos) {
            elapsed += start.elapsed();
            timed_tokens += part.len();
        }
        let exact_bits = if let Some((ea, eb)) = &mut exact {
            m.exec_mode = ExecMode::Exact;
            let bits = (m.forward(part, ea, false)?.to_bits()?, m.forward(part, eb, false)?.to_bits()?);
            m.exec_mode = exec_mode;
            Some(bits)
        } else {
            None
        };
        let v = la.len() / part.len();
        for i in 0..part.len() {
            let p = offset + i;
            if p + 1 >= ids.len() {
                break;
            }
            let (ra, rb) = (&la[i * v..(i + 1) * v], &lb[i * v..(i + 1) * v]);
            let (a, b) = (log_softmax(ra, dt), log_softmax(rb, dt));
            let kl: f64 = a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum();
            let agrees = argmax(ra, dt) == argmax(rb, dt);
            overall.add(kl, agrees);
            if !json {
                worst.push((kl, p));
            }
            if kl > 2.0 && std::env::var_os("KVQ_DEBUG").is_some() {
                let top = |x: &[f64]| x.iter().enumerate().fold((0, f64::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
                let (ta, tb) = (top(&a), top(&b));
                let ctx = tok.decode(&ids[p.saturating_sub(12)..=p], false).unwrap_or_default();
                eprintln!("p {p} KL {kl:.2}: {ctx:?} -> full {:?} {:.3} (mode {:.3}), mode {:?} {:.3} (full {:.3})", tok.decode(&[ta.0 as u32], false).unwrap_or_default(), ta.1.exp(), b[ta.0].exp(), tok.decode(&[tb.0 as u32], false).unwrap_or_default(), tb.1.exp(), a[tb.0].exp());
            }
            if p >= TAIL_START {
                tail.add(kl, agrees);
                if let Some(mask) = &decisions {
                    let group = if mask[p + 1] { &mut decision } else { &mut bulk };
                    group.add(kl, agrees);
                }
            }
            let next = ids[p + 1] as usize;
            nll_a -= a[next];
            nll_b -= b[next];
            if let Some((a, b)) = &exact_bits {
                let range = i * v..(i + 1) * v;
                let b = log_softmax(&b[range.clone()], dt);
                exact_nll -= b[next];
                if p >= TAIL_START && decisions.as_ref().is_some_and(|mask| mask[p + 1]) {
                    let a = log_softmax(&a[range], dt);
                    exact_decision.add(a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum(), false);
                }
            }
        }
        offset += part.len();
    }
    let n = overall.count;
    let (ppl_full, ppl_mode) = ((nll_a / n as f64).exp(), (nll_b / n as f64).exp());
    let tok_per_sec = timed_tokens as f64 / elapsed.as_secs_f64();
    let tier = if fast { "fast" } else { "exact" };
    let delta_kl = (decision.sum / decision.count as f64 - exact_decision.sum / exact_decision.count as f64).abs();
    let delta_ppl = (ppl_mode - (exact_nll / n as f64).exp()).abs();
    if !json {
        println!("{tier} teacher-forced throughput {tok_per_sec:.2} tok/s");
        if compare_exact {
            println!("|Δ Decision-Token KL| {delta_kl:.6e}, |Δ PPL| {delta_ppl:.6e} vs. T2");
        }
        println!(
        "teacher-forced over {n} positions: KL mean {:.3e} nats (positions >= 1024: {:.3e}), max {:.3e}; argmax agreement {:.2}%; perplexity full {:.4}, mode {:.4}",
            overall.sum / n as f64,
            tail.sum / tail.count.max(1) as f64,
            overall.max,
            100.0 * overall.agree as f64 / n as f64,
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
        if decision_tokens {
            decision.print("decision tokens (positions >= 1024)");
            bulk.print("bulk syntax tokens (positions >= 1024)");
        }
    }

    // 2. free-running greedy
    let prompts = [
        "Explain how a hash map works, step by step.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "What are the main causes of the French Revolution?",
        "Describe the water cycle to a ten-year-old.",
        "List five tips for writing clear technical documentation, with a sentence on each.",
    ];
    let (mut same_prefix, mut match_pos, mut total) = (0usize, 0usize, 0usize);
    for p in prompts {
        let text = format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n");
        let ids = tok.encode(&text, false)?;
        let params = rustymetal::random::SamplingParams { temperature: 0.0, ..Default::default() };
        let key = rustymetal::random::Key::new(0);
        let a = m.generate_sampled_in(&mut m.new_cache_with(full)?, &ids, new, &[], &params, key, |_| {})?;
        let b = m.generate_sampled_in(&mut m.new_cache_with(mode)?, &ids, new, &[], &params, key, |_| {})?;
        let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        if !json {
            println!("  greedy {new}: identical prefix {prefix}, position-wise {same}/{}: {p:?}", a.len().min(b.len()));
        }
        same_prefix += prefix;
        match_pos += same;
        total += a.len().min(b.len());
    }
    let prefix = same_prefix as f64 / prompts.len() as f64;
    let greedy_agree = 100.0 * match_pos as f64 / total.max(1) as f64;
    if json {
        let comparison = if compare_exact {
            format!(r#", "delta_decision_token_kl":{}, "delta_ppl":{}"#, json_float(delta_kl), json_float(delta_ppl))
        } else {
            String::new()
        };
        let groups = if decision_tokens {
            format!(r#", "decision_tokens":{}, "bulk_syntax_tokens":{}"#, decision.json(), bulk.json())
        } else {
            String::new()
        };
        println!(
            concat!(
                r#"{{"mode":{}, "exec_mode":"{}", "tok/s":{}, "text_tokens":{}, "teacher_forced":{}, "tail_start_pos":{}, "tail":{}{}{}, "#,
                r#""perplexity_full":{}, "perplexity_mode":{}, "greedy":{{"prompts":{}, "new_tokens":{}, "#,
                r#""mean_identical_prefix":{}, "argmax_agree_pct":{}}}}}"#,
            ),
            json_quote(&format!("{mode:?}")), tier, json_float(tok_per_sec), ids.len(), overall.json(), TAIL_START, tail.json(), groups, comparison,
            json_float(ppl_full), json_float(ppl_mode), prompts.len(), new, prefix, greedy_agree,
        );
    } else {
        println!(
            "greedy over {} prompts: identical prefix {:.1} tokens on average, position-wise agreement {:.1}%",
            prompts.len(), prefix, greedy_agree,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_ablation_selects_delta_and_single_token_batches() -> std::result::Result<(), String> {
        let base = ["model", "text", "--fast", "--quant=tq4", "--kv-sparse-top-k=32"];
        for (mode, expected) in [
            ("off", DyadicDeltaMode::Off), ("diag", DyadicDeltaMode::DiagClamped),
            ("phase-smooth", DyadicDeltaMode::PhaseSmooth),
        ] {
            let tau = (expected == DyadicDeltaMode::PhaseSmooth).then_some("--kv-sparse-tau-mass=0.02");
            let args = parse_args(base.into_iter().chain([
                "--decode-after=3", "--kv-sparse-delta", mode, "--compare-exact",
            ]).chain(tau))?.ok_or("expected parsed arguments")?;
            let sparse = args.mode.dyadic_sparse.ok_or("expected sparse config")?;
            assert_eq!(sparse.delta_mode(), expected);
            assert_eq!(sparse.tau_mass().to_bits(), if tau.is_some() { 0.02_f32 } else { 0.01_f32 }.to_bits());
            assert!(args.compare_exact && args.fast);
            assert_eq!(teacher_batches(&[0, 1, 2, 3, 4], 2, args.decode_after).map(<[u32]>::len).collect::<Vec<_>>(), [2, 1, 1, 1]);
        }
        let args = parse_args(base)?.ok_or("expected defaults")?;
        assert_eq!(args.mode.dyadic_sparse.ok_or("expected sparse defaults")?.tau_mass().to_bits(), 0.01_f32.to_bits());
        assert!(parse_args(["model", "text", "--fast", "--exact"])?.is_some_and(|a| !a.fast));
        for flag in ["--decode-after <pos>", "--kv-sparse-delta <off|diag|phase-smooth>", "--kv-sparse-tau-mass <f32>", "--compare-exact"] {
            assert!(USAGE.contains(flag));
        }
        Ok(())
    }

    #[test]
    fn sparse_ablation_refuses_invalid_settings() {
        let base = ["model", "text", "--fast", "--quant=tq4", "--kv-sparse-top-k=32"];
        for (flags, error) in [
            (&["--decode-after"][..], "--decode-after: missing value"),
            (&["--decode-after=bad"][..], "--decode-after: expected a nonnegative integer, got \"bad\""),
            (&["--kv-sparse-delta=bad"][..], "--kv-sparse-delta: expected off, diag, or phase-smooth"),
            (&["--kv-sparse-delta=phase-smooth", "--kv-sparse-tau-mass=NaN"][..], "--kv-sparse-tau-mass: expected a finite positive f32"),
            (&["--kv-sparse-delta=phase-smooth", "--kv-sparse-tau-mass=0"][..], "--kv-sparse-tau-mass: expected a finite positive f32"),
        ] {
            assert_eq!(parse_args(base.into_iter().chain(flags.iter().copied())).err().as_deref(), Some(error));
        }
        for delta in [None, Some("--kv-sparse-delta=diag"), Some("--kv-sparse-delta=off")] {
            let args = base.into_iter().chain(delta).chain(["--kv-sparse-tau-mass=0.05"]);
            assert_eq!(
                parse_args(args).err().as_deref(),
                Some("kv_quality: --kv-sparse-tau-mass requires --kv-sparse-delta phase-smooth")
            );
        }
        let missing_top_k = parse_args(["model", "text", "--fast", "--kv-sparse-delta=off"]).err();
        assert_eq!(missing_top_k.as_deref(), Some("kv_quality: sparse ablation flags require --kv-sparse-top-k"));
    }

    #[test]
    fn sparse_kv_quality_requires_fast_and_accepts_both_value_forms() -> std::result::Result<(), String> {
        let base = ["model", "text", "--fast", "--quant=tq-k4v2"];
        for flags in [&["--kv-sparse-top-k=8"][..], &["--kv-sparse-top-k", "8"][..]] {
            let args = parse_args(base.into_iter().chain(flags.iter().copied()))?
                .ok_or("expected parsed arguments")?;
            assert!(args.fast);
            assert_eq!(args.mode.dyadic_sparse.map(|s| s.top_k), Some(8));
        }
        for (flags, expected) in [
            (&["--quant=tq-k4v2", "--kv-sparse-top-k=8"][..], "kv_quality: --kv-sparse-top-k requires --fast"),
            (&["--fast", "--quant=tq-k4v2", "--kv-sparse-top-k=0"], "--kv-sparse-top-k must be >= 1"),
            (&["--fast", "--quant=q8", "--kv-sparse-top-k=8"], "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2"),
        ] {
            assert_eq!(parse_args(["model", "text"].into_iter().chain(flags.iter().copied())).err().as_deref(), Some(expected));
        }
        Ok(())
    }

    #[test]
    fn parse_args_accepts_reporting_and_value_flags() -> std::result::Result<(), String> {
        for (flags, quant) in [(["--quant=tq4"], KvQuant::Tq4), (["--kv-quant=tq-k4v2"], KvQuant::TqK4V2)] {
            let args = parse_args(["model", "text", "--decision-tokens", "--json"].into_iter().chain(flags))?
                .ok_or("expected parsed arguments")?;
            assert!(args.decision_tokens && args.json);
            assert_eq!((args.n_tok, args.new, args.mode.quant), (4096, 100, Some(quant)));
        }
        for flags in [
            &["--quant", "q4", "--group", "32", "--window", "384", "--sinks", "16", "--new", "50"][..],
            &["--quant=q4", "--group=32", "--window=384", "--sinks=16", "--new=50"],
        ] {
            let args = parse_args(flags.iter().copied().chain(["model", "text", "1200"]))?
                .ok_or("expected parsed arguments")?;
            assert_eq!((args.n_tok, args.new, args.mode.window, args.mode.sinks), (1200, 50, Some(384), 16));
            assert_eq!(args.mode.quant, Some(KvQuant::affine(4, 32)));
        }
        Ok(())
    }

    #[test]
    fn parse_args_refuses_bad_flags_and_positionals() {
        for (extra, expected) in [
            (&["--decision-token"][..], "unknown flag --decision-token"),
            (&["--json=true"][..], "unknown flag --json=true"),
            (&["--new"][..], "--new: missing value"),
            (&["--window=bad"][..], "--window: expected a nonnegative integer, got \"bad\""),
            (&["4000", "extra"][..], "too many positional arguments"),
            (&["bogus"][..], "tokens: expected a nonnegative integer, got \"bogus\""),
        ] {
            assert_eq!(parse_args(["model", "text"].into_iter().chain(extra.iter().copied())).err().as_deref(), Some(expected));
        }
        let bad_quant = parse_args(["model", "text", "--quant=bogus"]).err();
        assert!(bad_quant.is_some_and(|msg| msg.starts_with("--quant: ") && msg.contains("KV storage \"bogus\"")));
    }

    #[test]
    fn parse_args_help_respects_end_of_options() -> std::result::Result<(), String> {
        for help in ["-h", "--help"] {
            assert!(parse_args([help])?.is_none());
            let args = parse_args(["--", help, "-text"])?.ok_or("expected parsed arguments")?;
            assert_eq!((args.dir, args.text), (help, "-text"));
        }
        Ok(())
    }

    #[test]
    fn decision_tokens_classify_comparisons_and_lexical_starts() {
        for piece in [">", ">=", "<", "<=", "==", "!=", "true", "false", " not", "\nreturn", " 12", " _state"] {
            assert!(is_decision_token(" ", piece, "\n"), "{piece:?}");
        }
        assert!(is_decision_token("x", "=", "=1"));
        assert!(is_decision_token("x", ">", "=1"));
        assert!(is_decision_token("x", " value", ")"));
        assert!(is_decision_token("(", "β", ")"));
        for (before, piece, after) in [
            ("", " ", "return"), ("", "", "return"), ("", "{", " return"),
            ("x", "=", "1"), ("x", ">", ">1"), ("<", "=", "1"),
            ("re", "turn", "("), ("value_", "42", ";"),
        ] {
            assert!(!is_decision_token(before, piece, after), "{before:?}, {piece:?}, {after:?}");
        }
    }

    #[test]
    fn kl_summary_json_reports_exact_metrics_and_empty_groups() {
        let mut stats = KlStats::default();
        assert_eq!(stats.json(), r#"{"count":0,"mean_kl":null,"max_kl":null,"argmax_agree_pct":null}"#);
        stats.add(0.25, true);
        stats.add(0.75, false);
        assert_eq!(stats.json(), r#"{"count":2,"mean_kl":0.5,"max_kl":0.75,"argmax_agree_pct":50}"#);
        assert_eq!(json_float(f64::INFINITY), "null");
    }
}
