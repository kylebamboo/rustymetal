//! One model, many measurements in one process (the rustymetal side of `scripts/bench_matrix.py`, which
//! starts it, parses the `RESULT` lines and writes the JSON; see docs/PERFORMANCE_MATRIX.md):
//! load time, a GPU clock warm-up, prefill tok/s at several prompt lengths and decode tok/s at
//! several context depths, each repeated, one `RESULT` line per repetition.
//!
//! cargo run --release -p rustymetal --example bench_matrix -- <file.gguf> [--prefill 512,4096]
//!     [--decode 64,8192,32768] [--steps 256] [--reps 3] [--attn exact|flash|auto] [--kv-dtype f16|bf16|f32|auto]
//!     [--chunk 2048] [--reserve] [--profile] [--phase-metrics]
//!
//! `--kv-dtype auto` resolves to the model's activation dtype when that is 16-bit (f16 or bf16),
//! else f16; the load line reports the resolved dtype as `kv_dtype=`.
//! `--attn auto` resolves to `flash` when the model's decode path supports flash attention
//! (`LlamaModel::low_mem_flash`: standard GQA up to head_dim 512) and `exact` otherwise (Qwen4 QSA,
//! Llama 4, Gemma 4, Inkling2); the load line reports the resolved implementation as `attn=`.
//! Without `--attn` the example defaults to `auto`; an explicit `flash` on a model that refuses it
//! (Qwen4) fails closed.
//! `--reserve` reserves each decode repetition's final length (prompt + first step + `--steps`) on its cache before the
//! prompt, as `generate` and `serve` do: the first step then never grows the cache.
//!
//! `--profile` adds, after each prefill length and after the last repetition of each decode depth, one
//! profiled pass (per-kernel-class GPU time in per-node command buffers) printed as `PROFILE` lines.
//!
//! Each decode repetition times its first step on its own (`first_step_ms`, with the live-byte peak of that step as
//! `first_step_peak_gb`) and then `--steps` steady steps: a prompt that fills the KV cache makes the first step grow it
//! (reallocate and copy), a one-off stall that is not the steady decode speed. `gpu_ms` / `build_ms` on a `tg` line
//! are the GPU time and the host graph-build time per steady step.
//! `--phase-metrics` reports live-byte peaks for each prefill and decode repetition and p50/p95
//! synchronous steady decode-step latency. These are model timings, measured without HTTP transport.
//!
//! The prompts are synthetic token ids (the speed of a step does not depend on their values for
//! a dense model; `scripts/bench_matrix.py` documents the MoE caveat). A decode figure is the
//! total time of `steps` greedy single-token steps (forward plus argmax, evaluated) divided into
//! the step count, the quantity `llama-bench` reports as `tg`. Before the first timed run the
//! GPU is kept busy for about a second: a cold GPU clock reads about half speed on the sparse
//! dispatches of a decode step. Each prefill length runs once untimed first (`kind=ppwarm`, ignored
//! by the script): its shader pipelines compile on first use.

use rustymetal::kvcache::{KvCacheConfig, KvUse};
use rustymetal::{AttnImpl, Device, Dtype, Result, alloc};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: bench_matrix <file.gguf|model-dir> [--prefill 512,4096] [--decode 64,8192,32768] [--steps 256] [--reps 3] [--attn exact|flash|auto] [--kv-dtype f16|bf16|f32|auto] [--kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--chunk 2048] [--loop-passes N] [--reserve] [--profile] [--phase-metrics] [-h|--help]";

/// The store dtype `--kv-dtype auto` resolves to: a 16-bit activation dtype itself (`f16` or
/// `bf16`), else `f16` (the dtype every f32-activation benchmark ran with).
pub fn auto_kv_dtype(act: Dtype) -> Dtype {
    if matches!(act, Dtype::F16 | Dtype::BF16) {
        act
    } else {
        Dtype::F16
    }
}

/// The attention `--attn` resolves to: the requested implementation, or for `auto` (`None`)
/// `flash` when the model's decode path supports it (`LlamaModel::low_mem_flash`), else `exact`.
/// Qwen4's sparse attention (QSA) needs `exact`; an explicit `flash` still fails closed there.
pub fn resolve_attn(requested: Option<AttnImpl>, low_mem_flash: bool) -> AttnImpl {
    requested.unwrap_or(if low_mem_flash { AttnImpl::Flash } else { AttnImpl::Exact })
}

/// `exact` / `flash` as written on the `RESULT kind=load` line.
pub fn attn_name(attn: AttnImpl) -> &'static str {
    match attn {
        AttnImpl::Exact => "exact",
        AttnImpl::Flash => "flash",
    }
}

/// The `RESULT kind=load` line: load time, the resolved KV store dtype (`default` if none) and
/// the resolved attention implementation.
pub fn load_result(secs: f64, store_dtype: Option<Dtype>, attn: AttnImpl) -> String {
    format!(
        "RESULT kind=load secs={secs:.2} kv_dtype={} attn={}",
        store_dtype.map(|d| d.name()).unwrap_or("default"),
        attn_name(attn)
    )
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').filter(|p| !p.is_empty()).map(|p| p.parse().unwrap_or_else(|_| usage())).collect()
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2)
}

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    rustymetal::offload::cli::synthetic_prompt_tokens(n, vocab)
}

/// Nearest-rank percentiles of steady decode-step times in milliseconds.
fn decode_latency_percentiles(samples: &mut [Duration]) -> Option<(f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_unstable();
    let percentile = |p| samples[samples.len().saturating_mul(p).div_ceil(100) - 1].as_secs_f64() * 1e3;
    Some((percentile(50), percentile(95)))
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let (mut prefill, mut decode, mut steps, mut reps) = (vec![512, 4096], vec![64, 8192, 32768], 256usize, 3usize);
    let (mut attn, mut chunk) = (None, 2048usize);
    let mut kv = KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut kv_auto = false;
    let mut path = None;
    let mut reserve = false;
    let mut profile = false;
    let mut phase_metrics = false;
    let mut loop_passes = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with('-') {
            path = Some(a.clone());
            continue;
        }
        match a.as_str() {
            "--profile" => { profile = true; continue; }
            "--reserve" => { reserve = true; continue; }
            "--phase-metrics" => { phase_metrics = true; continue; }
            flag if rustymetal::offload::cli::parse_kv_flag(flag, &mut kv, &mut tq4_protect_explicit) => {
                continue;
            }
            _ => {}
        }
        let (flag, inline) = a.split_once('=').map_or((a.as_str(), None), |(f, v)| (f, Some(v)));
        let mut val = || -> String {
            inline
                .map(str::to_owned)
                .or_else(|| it.next().cloned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| usage())
        };
        match flag {
            "--prefill" => prefill = list(&val()),
            "--decode" => decode = list(&val()),
            "--steps" => steps = val().parse().unwrap_or_else(|_| usage()),
            "--reps" => reps = val().parse().unwrap_or_else(|_| usage()),
            "--loop-passes" => loop_passes = Some(val().parse().unwrap_or_else(|_| usage())),
            "--chunk" => chunk = val().parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or_else(|| usage()),
            "--attn" => {
                let v = val();
                attn = if v == "auto" { None } else { Some(v.parse().unwrap_or_else(|_| usage())) };
            }
            "--kv-dtype" => {
                let v = val();
                kv_auto = v == "auto";
                if !kv_auto {
                    kv.store_dtype = rustymetal::kvcache::parse_kv_dtype(&v).unwrap_or_else(|_| usage());
                }
            }
            "--quant" | "--kv-quant" => {
                let v = val();
                kv.quant = rustymetal::kvcache::parse_kv_quant(&v).unwrap_or_else(|e| {
                    eprintln!("{a}: {e}");
                    std::process::exit(2)
                });
            }
            "--kv-sparse-top-k" => {
                let v = inline.map(str::to_owned).or_else(|| it.next().cloned()).unwrap_or_default();
                kv.dyadic_sparse = Some(rustymetal::offload::cli::parse_kv_sparse_top_k(&v).unwrap_or_else(|msg| {
                    eprintln!("{msg}");
                    std::process::exit(2)
                }));
            }
            _ => usage(),
        }
    }
    if let Err(msg) = rustymetal::offload::cli::validate_kv_cli_flags(&kv, tq4_protect_explicit, false) {
        eprintln!("{msg}");
        std::process::exit(2);
    }
    let Some(path) = path else { usage() };
    kv.prefill_chunk = Some(chunk);
    let t = Instant::now();
    let mut m = if std::path::Path::new(&path).is_dir() {
        rustymetal::nn::LlamaModel::load(std::path::Path::new(&path), Device::Gpu)?
    } else {
        let g = rustymetal::gguf::Gguf::open(&path, Device::Gpu)?;
        g.check_arch()?;
        g.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual: false, skip_mtp: true })?
    };
    if let Some(passes) = loop_passes {
        m.set_loop_passes(passes)?;
    }
    m.exec_mode = rustymetal::ExecMode::Fast;
    if kv_auto {
        kv.store_dtype = Some(auto_kv_dtype(m.activation_dtype()));
    }
    let longest = prefill.iter().chain(&decode).copied().max().unwrap_or(0);
    kv = rustymetal::offload::cli::resolve_kv_at_load(
        "bench-matrix", &m, kv, Some(std::path::Path::new(&path)),
        longest.saturating_add(steps), 1, tq4_protect_explicit,
    )?;
    let attn = rustymetal::serve::profile::resolve_attn_for_model(attn, m.exec_mode, &m, &kv);
    m.attn_impl = attn;
    println!("{}", load_result(t.elapsed().as_secs_f64(), kv.store_dtype, attn));
    if phase_metrics {
        println!(
            "RESULT kind=kv_config kv_quant={} kv_store_dtype={} sealed={} prefill_chunk={chunk} loop_passes={} dyadic_top_k={}",
            rustymetal::kvcache::kv_quant_name(kv.quant),
            kv.store_dt(m.activation_dtype()).name(),
            kv.quant.is_some_and(|q| q.is_sealed()),
            m.nanbeige.map(|schedule| schedule.loops).unwrap_or(0),
            kv.dyadic_sparse.map_or(0, |settings| settings.top_k),
        );
    }
    let weights = m.weight_bytes();
    let vocab = m.config.vocab_size.max(1);
    let est = m.kv_estimate(longest, longest + steps, &kv, KvUse::PromptThenDecode);
    rustymetal::kvcache::check_memory(weights, &est)?;

    // warm-up: about a second of decode dispatches on a short context
    let mut cache = m.new_cache_with(kv)?;
    let mut tok = m.forward(&prompt(64, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(1) {
        tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    }
    drop(cache);
    alloc::reset_peak();

    for &n in &prefill {
        // an untimed prefill of this length first: its shader pipelines compile on first use (the
        // first 512-token run of a 35B MoE took 129 tok/s against 1150 for the others), and a
        // reported repetition must not pay for that
        let mut cache = m.new_cache_with(kv)?;
        let t = Instant::now();
        m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?;
        println!("RESULT kind=ppwarm ctx={n} rep=0 tps={:.2}", n as f64 / t.elapsed().as_secs_f64());
        drop(cache);
        for rep in 0..reps {
            let mut cache = m.new_cache_with(kv)?;
            if phase_metrics {
                alloc::reset_peak();
            }
            let t = Instant::now();
            m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?;
            let tps = n as f64 / t.elapsed().as_secs_f64();
            let peak = if phase_metrics { format!(" prefill_peak_live_bytes={}", alloc::peak_bytes()) } else { String::new() };
            println!("RESULT kind=pp ctx={n} rep={rep} tps={tps:.2}{peak}");
        }
        if profile {
            let mut cache = m.new_cache_with(kv)?;
            profiled(&format!("pp ctx={n}"), || Ok(m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0]))?;
        }
    }
    for &n in &decode {
        for rep in 0..reps {
            let mut cache = m.new_cache_with(kv)?;
            if reserve {
                m.reserve_kv(&mut cache, n + 1 + steps);
            }
            let t = Instant::now();
            let mut tok = m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
            let pp = t.elapsed().as_secs_f64();
            // the first decode step is timed on its own: a prompt that fills the KV cache makes it grow, and the
            // growth (allocate, copy) is a one-off stall that is not the steady decode speed; the steady figure
            // below excludes it, `first_step_ms` and `peak_gb` (live bytes at the end of that step) report it
            alloc::reset_peak();
            let t1 = Instant::now();
            tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
            let first_ms = t1.elapsed().as_secs_f64() * 1e3;
            let first_peak_gb = alloc::peak_bytes() as f64 / 1e9;
            let mut samples = phase_metrics.then(Vec::new);
            let g0 = alloc::gpu_seconds();
            let t = Instant::now();
            let mut build = 0.0f64;
            for _ in 0..steps {
                let tb = Instant::now();
                let next = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?;
                build += tb.elapsed().as_secs_f64();
                tok = next.to_bits()?[0];
                if let Some(samples) = &mut samples {
                    samples.push(tb.elapsed());
                }
            }
            let tg = steps as f64 / t.elapsed().as_secs_f64();
            let gpu_ms = (alloc::gpu_seconds() - g0) * 1e3 / steps as f64;
            let mut phase = String::new();
            if let Some(samples) = &mut samples {
                phase = format!(" decode_peak_live_bytes={}", alloc::peak_bytes());
                if let Some((p50, p95)) = decode_latency_percentiles(samples) {
                    phase.push_str(&format!(" decode_step_p50_ms={p50:.3} decode_step_p95_ms={p95:.3}"));
                }
            }
            println!("RESULT kind=tg ctx={n} rep={rep} tps={tg:.2} pp_tps={:.2} gpu_ms={gpu_ms:.2} build_ms={:.2} first_step_ms={first_ms:.1} first_step_peak_gb={first_peak_gb:.2}{phase}", n as f64 / pp, build * 1e3 / steps as f64);
            if profile && rep + 1 == reps {
                profiled(&format!("tg ctx={n}"), || Ok(m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0]))?;
            }
        }
    }
    println!("RESULT kind=peak live_gb={:.2} weights_gb={:.2}", alloc::peak_bytes() as f64 / 1e9, weights as f64 / 1e9);
    Ok(())
}

#[cfg(test)]
#[test]
fn steady_decode_latency_uses_nearest_rank() {
    let mut samples: Vec<_> = (1..=20).rev().map(Duration::from_millis).collect();
    assert_eq!(decode_latency_percentiles(&mut samples), Some((10.0, 19.0)));
    assert_eq!(decode_latency_percentiles(&mut []), None);
}

/// Run `f` once with kernel profiling on and print the class table as `PROFILE` lines.
fn profiled(label: &str, f: impl FnOnce() -> Result<u32>) -> Result<()> {
    alloc::set_kernel_profile(true);
    let _ = alloc::kernel_profile();
    let r = f();
    alloc::set_kernel_profile(false);
    let tab = alloc::kernel_profile();
    r?;
    let total: f64 = tab.iter().map(|e| e.2).sum();
    println!("PROFILE {label} total_ms={:.2}", total * 1e3);
    for (name, n, t) in tab.iter().take(14) {
        println!("PROFILE {label} {name:<24} {n:>5} nodes {:>8.3} ms {:>5.1}%", t * 1e3, 100.0 * t / total);
    }
    Ok(())
}
