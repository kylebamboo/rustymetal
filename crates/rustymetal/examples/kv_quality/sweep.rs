//! Dynamic zero-hardcoding multi-arm `--arm` sweep against a single unquantized baseline pass.

use super::metrics::{
    ArmSpec, KlStats, LazyStoredLogits, TAIL_START, decision_mask, json_float, percentile,
    row_nll_f64, score_chunk_against_stored,
};
use super::{PROMPTS, fmt_opt_f64, safe_ppl, safe_tok_per_sec, teacher_batches};
use rustymetal::json::json_quote;
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, ExecMode, Result};
use std::path::Path;
use std::time::{Duration, Instant};

pub(super) fn flash_arm_skip_reason(attn: AttnImpl, resolved: &KvCacheConfig) -> Option<String> {
    if attn == AttnImpl::Flash && !resolved.quant.is_some_and(KvQuant::is_sealed) {
        rustymetal::kvcache::check_flash_kv(resolved.window.is_some(), resolved.quant)
            .err()
            .map(|e| e.to_string())
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_arm_sweep(
    m: &mut LlamaModel,
    tok: &Tokenizer,
    dir: &Path,
    ids: &[u32],
    chunk: usize,
    base_mode: KvCacheConfig,
    full: KvCacheConfig,
    tq4_protect_explicit: bool,
    new: usize,
    attn_arg: Option<AttnImpl>,
    decode_after: Option<usize>,
    json: bool,
    arms: &[ArmSpec],
) -> Result<()> {
    let decisions = decision_mask(tok, ids)?;
    let scored_total = ids.len().saturating_sub(1);
    let vocab = m.config.vocab_size;

    // 1. Run unquantized baseline strictly ONCE, capturing logits dtype from chunk 0.
    m.exec_mode = ExecMode::Fast;
    m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn_arg, ExecMode::Fast, m, &full);
    let base_attn = m.attn_impl;
    let mut base_logits = LazyStoredLogits::new(scored_total.saturating_mul(vocab));
    let mut ca = m.new_cache_with(full)?;
    let mut offset = 0usize;
    let mut nll_a_total = 0.0f64;
    for part in ids.chunks(chunk) {
        let ya = m.forward(part, &mut ca, false)?;
        let ya_dt = ya.dtype();
        let la = ya.to_bits()?;
        let v = la.len() / part.len();
        let scored = part.len().min(scored_total.saturating_sub(offset));
        base_logits.push_chunk(ya_dt, &la[..scored * v]);
        for i in 0..scored {
            let next = ids[offset + i + 1] as usize;
            nll_a_total += row_nll_f64(&la[i * v..(i + 1) * v], ya_dt, next);
        }
        offset += part.len();
    }
    drop(ca);
    let ppl_full = safe_ppl(nll_a_total, scored_total);

    // Baseline greedy outputs computed strictly ONCE.
    let params = rustymetal::random::SamplingParams { temperature: 0.0, ..Default::default() };
    let key = rustymetal::random::Key::new(0);
    let mut prompt_ids: Vec<Vec<u32>> = Vec::with_capacity(PROMPTS.len());
    let mut base_greedy: Vec<Vec<u32>> = Vec::with_capacity(PROMPTS.len());
    for p in PROMPTS {
        let text = format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n");
        let pids = tok.encode(&text, false)?;
        let out = if new > 0 {
            m.generate_sampled_in(&mut m.new_cache_with(full)?, &pids, new, &[], &params, key, |_| {})?
        } else {
            Vec::new()
        };
        prompt_ids.push(pids);
        base_greedy.push(out);
    }

    let mut arm_jsons: Vec<String> = Vec::with_capacity(arms.len());
    for arm in arms {
        let arm_cfg = KvCacheConfig { quant: arm.quant, dyadic_sparse: arm.sparse, ..base_mode };
        if let Err(reason) = rustymetal::offload::cli::validate_kv_cli_flags(&arm_cfg, tq4_protect_explicit, false) {
            if !json {
                println!("arm {}: SKIPPED ({reason})", arm.raw);
            }
            arm_jsons.push(format!(r#"{{"arm":{},"status":"skipped","skipped":{}}}"#, json_quote(&arm.raw), json_quote(reason)));
            continue;
        }
        let resolved = match rustymetal::offload::cli::resolve_kv_at_load(
            "kv-quality", m, arm_cfg, Some(dir), ids.len().saturating_add(new), 1, tq4_protect_explicit,
        ) {
            Ok(c) => c,
            Err(e) => {
                let reason = e.to_string();
                if !json {
                    println!("arm {}: SKIPPED ({reason})", arm.raw);
                }
                arm_jsons.push(format!(r#"{{"arm":{},"status":"skipped","skipped":{}}}"#, json_quote(&arm.raw), json_quote(&reason)));
                continue;
            }
        };
        m.exec_mode = ExecMode::Fast;
        m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn_arg, ExecMode::Fast, m, &resolved);
        if let Some(reason) = flash_arm_skip_reason(m.attn_impl, &resolved) {
            if !json {
                println!("arm {}: SKIPPED ({reason})", arm.raw);
            }
            arm_jsons.push(format!(r#"{{"arm":{},"status":"skipped","skipped":{}}}"#, json_quote(&arm.raw), json_quote(&reason)));
            continue;
        }
        let mut cb = match m.new_cache_with(resolved) {
            Ok(c) => c,
            Err(e) => {
                let reason = e.to_string();
                if !json {
                    println!("arm {}: SKIPPED ({reason})", arm.raw);
                }
                arm_jsons.push(format!(r#"{{"arm":{},"status":"skipped","skipped":{}}}"#, json_quote(&arm.raw), json_quote(&reason)));
                continue;
            }
        };
        let (mut overall, mut tail) = (KlStats::default(), KlStats::default());
        let (mut decision, mut bulk) = (KlStats::default(), KlStats::default());
        let mut decision_kls: Vec<f64> = Vec::new();
        let mut nll_b = 0.0f64;
        let (mut off, mut timed_tokens, mut elapsed) = (0usize, 0usize, Duration::ZERO);
        for part in teacher_batches(ids, chunk, decode_after) {
            let start = Instant::now();
            let yb = m.forward(part, &mut cb, false)?;
            if let Some(base_dt) = base_logits.dtype() {
                assert_eq!(yb.dtype(), base_dt, "arm logits dtype");
            }
            let lb = yb.to_bits()?;
            if decode_after.is_none_or(|pos| off >= pos) {
                elapsed += start.elapsed();
                timed_tokens += part.len();
            }
            let v = lb.len() / part.len();
            let scored = part.len().min(scored_total.saturating_sub(off));
            if scored > 0 {
                let nexts = &ids[off + 1..off + 1 + scored];
                let (Some(store), Some(base_dt)) = (base_logits.storage(), base_logits.dtype()) else {
                    return Err(rustymetal::Error::Internal("baseline logits not initialized".into()));
                };
                let rows = score_chunk_against_stored(store, off, &lb[..scored * v], base_dt, v, nexts);
                for (i, r) in rows.into_iter().enumerate() {
                    let p = off + i;
                    overall.add(r.kl, r.agrees);
                    nll_b += r.nll_b;
                    if p >= TAIL_START {
                        tail.add(r.kl, r.agrees);
                        if decisions[p + 1] {
                            decision.add(r.kl, r.agrees);
                            decision_kls.push(r.kl);
                        } else {
                            bulk.add(r.kl, r.agrees);
                        }
                    }
                }
            }
            off += part.len();
        }
        drop(cb);
        let ppl_mode = safe_ppl(nll_b, overall.count);
        let tok_per_sec = safe_tok_per_sec(timed_tokens, elapsed);
        let decision_p95_kl = percentile(&decision_kls, 0.95);
        let (mut same_prefix, mut match_pos, mut total_g) = (0usize, 0usize, 0usize);
        for (pids, a) in prompt_ids.iter().zip(&base_greedy) {
            if new == 0 {
                break;
            }
            let b = m.generate_sampled_in(&mut m.new_cache_with(resolved)?, pids, new, &[], &params, key, |_| {})?;
            same_prefix += a.iter().zip(&b).take_while(|(x, y)| x == y).count();
            match_pos += a.iter().zip(&b).filter(|(x, y)| x == y).count();
            total_g += a.len().min(b.len());
        }
        let prefix = same_prefix as f64 / PROMPTS.len() as f64;
        let greedy_agree = 100.0 * match_pos as f64 / total_g.max(1) as f64;
        if !json {
            println!(
                "arm {}: tok/s {} | KL mean {:.3e}, decision mean {:.3e}, decision p95 {} | ppl {:.4} vs {:.4} | greedy prefix {:.1}, agree {:.1}%",
                arm.raw,
                fmt_opt_f64(tok_per_sec, false),
                overall.mean(),
                decision.mean(),
                fmt_opt_f64(decision_p95_kl, true),
                ppl_mode,
                ppl_full,
                prefix,
                greedy_agree,
            );
        }
        arm_jsons.push(format!(
            concat!(
                r#"{{"arm":{},"status":"ok","mode":{},"tok/s":{},"teacher_forced":{},"tail":{},"#,
                r#""decision_tokens":{},"decision_p95_kl":{},"bulk_syntax_tokens":{},"#,
                r#""perplexity_mode":{},"greedy":{{"prompts":{},"new_tokens":{},"#,
                r#""mean_identical_prefix":{},"argmax_agree_pct":{}}}}}"#,
            ),
            json_quote(&arm.raw),
            json_quote(&format!("{resolved:?}")),
            json_float(tok_per_sec),
            overall.json(),
            tail.json(),
            decision.json(),
            json_float(decision_p95_kl),
            bulk.json(),
            json_float(ppl_mode),
            PROMPTS.len(),
            new,
            prefix,
            greedy_agree,
        ));
    }
    if json {
        println!(
            r#"{{"exec_mode":"fast","attn":"{:?}","text_tokens":{},"tail_start_pos":{},"perplexity_full":{},"arms":[{}]}}"#,
            base_attn,
            ids.len(),
            TAIL_START,
            json_float(ppl_full),
            arm_jsons.join(","),
        );
    }
    Ok(())
}
