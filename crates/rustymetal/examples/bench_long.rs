//! Long-context benchmark of one KV cache mode: prefill a synthetic prompt of `context` tokens
//! in chunks, then decode `steps` tokens; reports prefill time, the median decode step, the GPU
//! time per token in attention (a profiled step), KV bytes and peak live bytes.
//!
//! cargo run --release -p rustymetal --example bench_long -- <model-dir|file.gguf> <context> [steps]
//!     [--window N] [--sinks S] [--quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries]
//!     [--kv-dtype f32|bf16|f16|default] [--chunk N] [--attn exact|flash|auto] [--yarn F] [--exact|--t2] [--allow-slow-exact]
//!
//! `--yarn F`: YaRN RoPE scaling by F over 32768 native positions (Qwen3's documented long-context
//! setting; a GGUF carries none), applied after loading.
//!
//! The prompt is synthetic token ids: the speed of a step does not depend on the token values.

use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::LlamaModel;
use rustymetal::{Device, Result, alloc};
use std::time::Instant;

const USAGE: &str = "usage: rustymetal bench-long <model-dir|file.gguf> <context> [steps=32] [--exact|--t2] [--allow-slow-exact] [--window N] [--sinks S] [--quant|--kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--kv-dtype f32|bf16|f16|default] [--chunk N=2048] [--attn exact|flash|auto] [--matmul exact|split-k] [--yarn F] [--f32-residual] [-h|--help]";

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let die = |msg: &str| -> ! {
        if !msg.is_empty() {
            eprintln!("{msg}");
        }
        eprintln!("{USAGE}");
        std::process::exit(2)
    };
    let mut kv = KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut pos = vec![];
    let mut attn_impl: Option<rustymetal::AttnImpl> = None;
    let mut matmul_impl = rustymetal::MatmulImpl::Exact;
    let mut yarn: Option<f64> = None;
    let (mut f32_residual, mut exact_t2, mut allow_slow_exact) = (false, false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with('-') {
            pos.push(a.clone());
            continue;
        }
        match a.as_str() {
            "--f32-residual" => { f32_residual = true; continue; }
            "--exact" | "--t2" => { exact_t2 = true; continue; }
            "--allow-slow-exact" => { allow_slow_exact = true; continue; }
            flag if rustymetal::offload::cli::parse_kv_flag(flag, &mut kv, &mut tq4_protect_explicit) => {
                continue;
            }
            _ => {}
        }
        let (flag, inline) = a.split_once('=').map_or((a.as_str(), None), |(name, value)| (name, Some(value)));
        let mut val = || -> String {
            inline
                .map(str::to_owned)
                .or_else(|| it.next().cloned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| die(&format!("bench-long: {flag} needs a value")))
        };
        match flag {
            "--window" => {
                let v = val();
                kv.window = Some(v.parse::<usize>().ok().filter(|&n| n >= 1)
                    .unwrap_or_else(|| die(&format!("bench-long: --window expects a positive integer, got {v:?}"))));
            }
            "--sinks" => {
                let v = val();
                kv.sinks = v.parse::<usize>()
                    .unwrap_or_else(|_| die(&format!("bench-long: --sinks expects a nonnegative integer, got {v:?}")));
            }
            "--chunk" => {
                let v = val();
                kv.prefill_chunk = Some(v.parse::<usize>().ok().filter(|&n| n >= 1)
                    .unwrap_or_else(|| die(&format!("bench-long: --chunk expects a positive integer, got {v:?}"))));
            }
            "--attn" => {
                let v = val();
                attn_impl = if v == "auto" {
                    None
                } else {
                    Some(v.parse().unwrap_or_else(|e| die(&format!("bench-long: --attn: {e}"))))
                };
            }
            "--matmul" => {
                let v = val();
                matmul_impl = v.parse().unwrap_or_else(|e| die(&format!("bench-long: --matmul: {e}")));
            }
            "--yarn" => {
                let v = val();
                let f = v.parse::<f64>().ok().filter(|&x| x.is_finite() && x > 0.0)
                    .unwrap_or_else(|| die(&format!("bench-long: --yarn expects a positive float, got {v:?}")));
                yarn = Some(f);
            }
            "--kv-sparse-top-k" => {
                let v = inline.map(str::to_owned).or_else(|| it.next().cloned()).unwrap_or_default();
                kv.dyadic_sparse = Some(rustymetal::offload::cli::parse_kv_sparse_top_k(&v)
                    .unwrap_or_else(|msg| { eprintln!("{msg}"); std::process::exit(2) }));
            }
            "--quant" | "--kv-quant" => {
                let v = val();
                kv.quant = rustymetal::kvcache::parse_kv_quant(&v).unwrap_or_else(|e| {
                    eprintln!("{a}: {e}");
                    std::process::exit(2)
                });
            }
            "--kv-dtype" => {
                let v = val();
                kv.store_dtype = rustymetal::kvcache::parse_kv_dtype(&v)
                    .unwrap_or_else(|e| die(&format!("bench-long: --kv-dtype: {e}")));
            }
            _ => die(&format!("bench-long: unknown flag {a}")),
        }
    }
    if let Err(msg) = rustymetal::offload::cli::validate_kv_cli_flags(&kv, tq4_protect_explicit, exact_t2) {
        eprintln!("{msg}");
        std::process::exit(2);
    }
    if pos.len() > 3 {
        die("bench-long: too many positional arguments");
    }
    let (Some(dir), Some(ctx)) = (pos.first(), pos.get(1).and_then(|s| s.parse::<usize>().ok()).filter(|&n| n >= 1)) else {
        die("bench-long: expected <model-dir|file.gguf> <context> (>= 1)")
    };
    let steps: usize = match pos.get(2) {
        None => 32,
        Some(s) => s.parse::<usize>().ok().filter(|&n| n >= 1)
            .unwrap_or_else(|| die(&format!("bench-long: steps must be a positive integer, got {s:?}")))
            .max(3),
    };
    if let Err(msg) = rustymetal::offload::cli::check_exact_prompt_len("bench-long", ctx, exact_t2, allow_slow_exact) {
        die(&msg);
    }
    if kv.prefill_chunk.is_none() {
        kv.prefill_chunk = Some(2048);
    }
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir).extension().is_some_and(|e| e == "gguf") {
        rustymetal::gguf::Gguf::open(dir, Device::Gpu)?.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual, ..Default::default() })?
    } else {
        if f32_residual {
            return Err(rustymetal::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        LlamaModel::load(dir, Device::Gpu)?
    };
    m.matmul_impl = matmul_impl;
    m.exec_mode = if exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    let attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn_impl, m.exec_mode, &m, &kv);
    m.attn_impl = attn_impl;
    if let Some(f) = yarn {
        let cfg = format!(r#"{{"rope_scaling": {{"rope_type": "yarn", "factor": {f}, "original_max_position_embeddings": 32768}}}}"#);
        let json = rustymetal::json::parse(&cfg).map_err(|e| rustymetal::Error::InvalidArgument(format!("--yarn: {e:?}")))?;
        m.config.rope_scaling = rustymetal::rope::scaling_from_config(&json)?;
    }
    kv = rustymetal::offload::cli::resolve_kv_at_load("bench-long", &m, kv, Some(std::path::Path::new(dir)), ctx.saturating_add(steps), 1, tq4_protect_explicit)?;
    eprintln!(
        "bench-long: exec_mode={:?} attn={attn_impl:?} kv={}",
        m.exec_mode,
        rustymetal::offload::cli::kv_mode_label(&kv)
    );
    let weights = m.weight_bytes();
    let est = m.kv_estimate(ctx, ctx + steps, &kv, rustymetal::kvcache::KvUse::PromptThenDecode);
    rustymetal::kvcache::check_memory(weights, &est)?;
    let mut cache = m.new_cache_with(kv)?;
    let prompt = rustymetal::offload::cli::synthetic_prompt_tokens(ctx, m.config.vocab_size);
    alloc::reset_peak();
    // BENCH_PROFILE=1: GPU time per kernel class during the prefill (slower, same bits)
    let profile_prefill = std::env::var_os("BENCH_PROFILE").is_some();
    alloc::set_kernel_profile(profile_prefill);
    let t = Instant::now();
    // BENCH_PER_CHUNK=1: one forward call per chunk (the same rows as the chunked call), each
    // chunk's wall time and (with BENCH_PROFILE) its GPU time in attention and in the rest
    let mut tok = if std::env::var_os("BENCH_PER_CHUNK").is_some() {
        let c = kv.prefill_chunk.unwrap_or(ctx).max(1);
        let mut last = 0;
        let mut total: Vec<(String, usize, f64)> = vec![];
        for (i, chunk) in prompt.chunks(c).enumerate() {
            let t0 = Instant::now();
            last = m.forward(chunk, &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
            let wall = t0.elapsed().as_secs_f64();
            let tab = if profile_prefill { alloc::kernel_profile() } else { vec![] };
            for (k, n, secs) in &tab {
                match total.iter_mut().find(|e| &e.0 == k) {
                    Some(e) => {
                        e.1 += n;
                        e.2 += secs;
                    }
                    None => total.push((k.clone(), *n, *secs)),
                }
            }
            let attn: f64 = tab.iter().filter(|(k, _, _)| rustymetal::eval::profile::is_attention_kernel(k)).map(|e| e.2).sum::<f64>() + 0.0_f64;
            let all: f64 = tab.iter().map(|e| e.2).sum::<f64>() + 0.0_f64;
            let top: Vec<String> = tab.iter().take(4).map(|(k, _, s)| format!("{k} {s:.2}")).collect();
            println!("  chunk {i:>3} (keys {:>6}): wall {wall:.2} s; gpu attention {attn:.2} s, other {:.2} s [{}]", i * c + chunk.len(), (all - attn) + 0.0_f64, top.join(", "));
        }
        total.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (k, n, secs) in total.iter().take(8) {
            println!("  prefill {k}: {n} nodes, {secs:.2} s");
        }
        last
    } else {
        m.forward(&prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?[0]
    };
    let prefill = t.elapsed().as_secs_f64();
    let prefill_peak = (alloc::peak_bytes().max(0) as usize).saturating_sub(weights);
    if profile_prefill {
        alloc::set_kernel_profile(false);
        for (k, n, secs) in alloc::kernel_profile().iter().take(8) {
            println!("  prefill {k}: {n} nodes, {secs:.2} s");
        }
    }
    let mut ts = Vec::with_capacity(steps - 1);
    for _ in 1..steps {
        let t = Instant::now();
        tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
        ts.push(t.elapsed().as_secs_f64());
    }

    // Per-node command buffers perturb decode. Pair attention with wall time from
    // the same step and keep the unprofiled median for throughput.
    let _ = alloc::kernel_profile();
    alloc::set_kernel_profile(true);
    let start = Instant::now();
    let profiled = m.forward(&[tok], &mut cache, true).and_then(|y| y.try_argmax(-1)?.to_bits());
    let profiled_seconds = start.elapsed().as_secs_f64();
    alloc::set_kernel_profile(false);
    profiled?;
    let dec_prof = alloc::kernel_profile();
    if profile_prefill {
        for (k, n, secs) in dec_prof.iter().take(12) {
            println!("  decode {k}: {n} nodes, {:.2} ms", secs * 1e3);
        }
    }
    let attn: f64 = dec_prof.iter().filter(|(k, _, _)| rustymetal::eval::profile::is_attention_kernel(k)).map(|(_, _, s)| s).sum::<f64>() + 0.0_f64;
    ts.sort_by(f64::total_cmp);
    let med = ts[ts.len() / 2];
    let gb = |b: f64| b / 1e9;
    println!(
        "ctx {ctx} exec_mode={:?} {} {attn_impl:?}: prefill {:.1} s ({:.0} tok/s, peak +{:.2} GB) | decode {:.1} tok/s ({:.2} ms median) | profiled decode {:.2} ms | attention {:.2} ms/token | KV {:.2} GB ({} rows/layer, {} B/token; estimate {:.2} GB stored, {:.2} GB peak) | peak live {:.2} GB",
        m.exec_mode,
        mode(&kv),
        prefill,
        ctx as f64 / prefill,
        gb(prefill_peak as f64),
        1.0 / med,
        med * 1e3,
        profiled_seconds * 1e3,
        attn * 1e3,
        gb(cache.bytes() as f64),
        cache.capacity(),
        est.bytes_per_token,
        gb(est.bytes as f64),
        gb(est.peak_bytes as f64),
        gb(alloc::peak_bytes() as f64)
    );
    Ok(())
}

fn mode(kv: &KvCacheConfig) -> String {
    let mut s = match kv.window {
        Some(w) => format!("window {w} + {} sinks", kv.sinks),
        None => "full".into(),
    };
    s.push(' ');
    s.push_str(&rustymetal::kvcache::kv_quant_name(kv.quant));
    if let Some(sparse) = kv.dyadic_sparse {
        s.push_str(&format!("+sparse(k={})", sparse.top_k));
    }
    if let Some(dt) = kv.store_dtype {
        s += &format!(" kv {}", dt.name());
    }
    s + &format!(" chunk {}", kv.prefill_chunk.unwrap_or(0))
}
