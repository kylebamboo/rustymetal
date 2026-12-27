//! Prefill throughput of a model directory at several prompt lengths: wall time, GPU time
//! (`alloc::gpu_seconds`), a hash of the last row's logits bits (must not change when a kernel
//! is only rescheduled), and optionally a per-kernel-class GPU profile.
//!
//! cargo run --release -p rustymetal --example bench_prefill -- <model-dir|file.gguf> [lengths,comma,separated] [reps] [--profile] [--trace] [--timeline] [--chunk N] [--kv-dtype f16|bf16|f32|default] [--kv-quant ...] [--kv-sparse-top-k N]

use rustymetal::kvcache::{KvCacheConfig, KvUse};
use rustymetal::nn::LlamaModel;
use rustymetal::{Device, Result, alloc};
use std::time::Instant;

const USAGE: &str = "usage: rustymetal bench-prefill [OPTIONS] <model-dir|file.gguf> [lengths=512,2048,8192] [reps=3]\n  options: [--profile] [--trace] [--timeline] [--chunk N] [--kv-dtype f16|bf16|f32|default] [--kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--pool-gib N] [--exact|--t2] [--allow-slow-exact] [--attn exact|flash|auto] [--matmul exact|split-k] [--f32-residual] [-h|--help]";

fn fnv(bits: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bits {
        for byte in b.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

struct PrefillArgs {
    dir: String,
    lengths: Vec<u32>,
    reps: usize,
    timeline: bool,
    trace: bool,
    profile: bool,
    f32_residual: bool,
    exact_t2: bool,
    attn: Option<rustymetal::AttnImpl>,
    matmul: rustymetal::MatmulImpl,
    kv: KvCacheConfig,
    tq4_protect_explicit: bool,
    pool_bytes: Option<usize>,
}

fn parse_args(args: &[String]) -> std::result::Result<Option<PrefillArgs>, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(None);
    }
    let (mut timeline, mut trace, mut profile) = (false, false, false);
    let (mut f32_residual, mut exact_t2, mut allow_slow_exact) = (false, false, false);
    let mut attn: Option<rustymetal::AttnImpl> = None;
    let mut matmul = rustymetal::MatmulImpl::Exact;
    let mut kv = KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut pool_bytes: Option<usize> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with('-') {
            pos.push(a.clone());
            continue;
        }
        match a.as_str() {
            "--timeline" => { timeline = true; continue; }
            "--trace" => { trace = true; profile = true; continue; }
            "--profile" => { profile = true; continue; }
            "--f32-residual" => { f32_residual = true; continue; }
            "--exact" | "--t2" => { exact_t2 = true; continue; }
            "--allow-slow-exact" => { allow_slow_exact = true; continue; }
            flag if rustymetal::offload::cli::parse_kv_flag(flag, &mut kv, &mut tq4_protect_explicit) => {
                continue;
            }
            _ => {}
        }
        let (flag, inline) = a.split_once('=').map_or((a.as_str(), None), |(f, v)| (f, Some(v)));
        let mut take_val = || -> std::result::Result<String, String> {
            inline
                .map(str::to_owned)
                .or_else(|| it.next().cloned())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("bench-prefill: {flag} needs a value"))
        };
        match flag {
            "--chunk" => {
                let v = take_val()?;
                let n = v.parse::<usize>().ok().filter(|&n| n >= 1)
                    .ok_or_else(|| format!("bench-prefill: --chunk expects a positive integer, got {v:?}"))?;
                kv.prefill_chunk = Some(n);
            }
            "--kv-dtype" => {
                let v = take_val()?;
                kv.store_dtype = rustymetal::kvcache::parse_kv_dtype(&v)
                    .map_err(|e| format!("bench-prefill: --kv-dtype: {e}"))?;
            }
            "--quant" | "--kv-quant" => {
                let v = take_val()?;
                kv.quant = rustymetal::kvcache::parse_kv_quant(&v)
                    .map_err(|e| format!("bench-prefill: {flag}: {e}"))?;
            }
            "--kv-sparse-top-k" => {
                let v = inline.map(str::to_owned).or_else(|| it.next().cloned()).unwrap_or_default();
                kv.dyadic_sparse = Some(
                    rustymetal::offload::cli::parse_kv_sparse_top_k(&v).map_err(str::to_owned)?,
                );
            }
            "--pool-gib" => {
                let v = take_val()?;
                let bytes = v.parse::<usize>().ok().and_then(|gib| gib.checked_mul(1 << 30))
                    .ok_or_else(|| format!("bench-prefill: --pool-gib takes a GiB count that fits in usize, got {v:?}"))?;
                pool_bytes = Some(bytes);
            }
            "--attn" => {
                let v = take_val()?;
                attn = if v == "auto" {
                    None
                } else {
                    Some(v.parse().map_err(|e| format!("bench-prefill: --attn: {e}"))?)
                };
            }
            "--matmul" => {
                let v = take_val()?;
                matmul = v.parse().map_err(|e| format!("bench-prefill: --matmul: {e}"))?;
            }
            _ => return Err(format!("bench-prefill: unknown flag {a}")),
        }
    }
    rustymetal::offload::cli::validate_kv_cli_flags(&kv, tq4_protect_explicit, exact_t2)
        .map_err(str::to_owned)?;
    let Some(dir) = pos.first().cloned() else {
        return Err("bench-prefill: missing <model-dir|file.gguf>".into());
    };
    if pos.len() > 3 {
        return Err("bench-prefill: too many positional arguments".into());
    }
    let lengths: Vec<u32> = match pos.get(1) {
        None => vec![512, 2048, 8192],
        Some(s) => {
            let mut out = Vec::new();
            for part in s.split(',') {
                let n = part.parse::<u32>().ok().filter(|&n| n >= 1)
                    .ok_or_else(|| format!("bench-prefill: invalid prompt length {part:?}"))?;
                out.push(n);
            }
            out
        }
    };
    let reps: usize = match pos.get(2) {
        None => 3,
        Some(s) => s.parse::<usize>().ok().filter(|&n| n >= 1)
            .ok_or_else(|| format!("bench-prefill: reps must be a positive integer, got {s:?}"))?,
    };
    let max_len = lengths.iter().copied().max().unwrap_or(0) as usize;
    rustymetal::offload::cli::check_exact_prompt_len("bench-prefill", max_len, exact_t2, allow_slow_exact)?;
    Ok(Some(PrefillArgs {
        dir, lengths, reps, timeline, trace, profile, f32_residual, exact_t2,
        attn, matmul, kv, tq4_protect_explicit, pool_bytes,
    }))
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let parsed = match parse_args(&args) {
        Ok(Some(p)) => p,
        Ok(None) => {
            println!("{USAGE}");
            return Ok(());
        }
        Err(msg) => {
            eprintln!("{msg}\n{USAGE}");
            std::process::exit(2);
        }
    };
    let PrefillArgs {
        dir, lengths, reps, timeline, trace, profile, f32_residual, exact_t2,
        attn, matmul, kv, tq4_protect_explicit, pool_bytes,
    } = parsed;
    if let Some(bytes) = pool_bytes {
        rustymetal::alloc::set_max_cached_bytes(bytes);
    }
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(&dir).extension().is_some_and(|e| e == "gguf") {
        rustymetal::gguf::Gguf::open(&dir, Device::Gpu)?.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual, ..Default::default() })?
    } else {
        if f32_residual {
            return Err(rustymetal::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        LlamaModel::load(&dir, Device::Gpu)?
    };
    m.matmul_impl = matmul;
    m.exec_mode = if exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, m.exec_mode, &m, &kv);
    let max_len = lengths.iter().copied().max().unwrap_or(8) as usize;
    let kv = rustymetal::offload::cli::resolve_kv_at_load(
        "bench-prefill", &m, kv, Some(std::path::Path::new(&dir)), max_len, 1, tq4_protect_explicit,
    )?;
    let est = m.kv_estimate(max_len, max_len, &kv, KvUse::PromptThenDecode);
    rustymetal::kvcache::check_memory(m.weight_bytes(), &est)?;
    eprintln!(
        "bench-prefill: exec_mode={:?} attn={:?} kv={}",
        m.exec_mode, m.attn_impl, rustymetal::offload::cli::kv_mode_label(&kv)
    );
    let new_cache = |m: &LlamaModel| m.new_cache_with(kv);
    // warm-up: compile pipelines
    let mut cache = new_cache(&m)?;
    let warm = rustymetal::offload::cli::synthetic_prompt_tokens(8, m.config.vocab_size);
    m.forward(&warm, &mut cache, true)?.to_bits()?;
    for &len in &lengths {
        let prompt = rustymetal::offload::cli::synthetic_prompt_tokens(len as usize, m.config.vocab_size);
        alloc::reset_peak();
        let mut walls = vec![];
        let mut gpus = vec![];
        let mut hash = 0;
        for _ in 0..reps {
            let mut cache = new_cache(&m)?;
            let g0 = alloc::gpu_seconds();
            let t = Instant::now();
            let logits = m.forward(&prompt, &mut cache, true)?;
            let built = t.elapsed().as_secs_f64();
            let bits = logits.to_bits()?;
            if std::env::var_os("BENCH_VERBOSE").is_some() {
                eprintln!("  graph build {:.1} ms, eval {:.1} ms, cached {} MiB", built * 1e3, (t.elapsed().as_secs_f64() - built) * 1e3, alloc::cached_bytes() >> 20);
            }
            walls.push(t.elapsed().as_secs_f64());
            gpus.push(alloc::gpu_seconds() - g0);
            hash = fnv(&bits);
        }
        walls.sort_by(f64::total_cmp);
        gpus.sort_by(f64::total_cmp);
        let (w, g) = (walls[walls.len() / 2], gpus[gpus.len() / 2]);
        println!(
            "prefill {len:>5}: wall median {:.3} s ({:.1} tok/s), best {:.3} s; gpu median {:.1} ms, best {:.1} ms; peak {:.2} GB owned (activations, KV); logits hash {hash:016x}",
            w,
            f64::from(len) / w,
            walls[0],
            g * 1e3,
            gpus[0] * 1e3,
            alloc::peak_owned_bytes() as f64 / 1e9
        );
        if timeline {
            // one more forward with the host/GPU timeline on: where the wall time is not GPU time
            let mut cache = new_cache(&m)?;
            alloc::set_timeline(true);
            let _ = alloc::timeline();
            alloc::timeline_mark("start");
            m.forward(&prompt, &mut cache, true)?.to_bits()?;
            alloc::timeline_mark("read");
            alloc::set_timeline(false);
            let (marks, bufs) = alloc::timeline();
            let at = |tag: &str| marks.iter().find(|x| x.0 == tag).map(|x| x.1);
            if let (Some(t0), Some(t1), Some(first), Some(last)) = (at("start"), at("read"), bufs.first(), bufs.last()) {
                let gpu: f64 = bufs.iter().map(|b| b.times.gpu_end - b.times.gpu_start).sum();
                let (mut starved, mut latency) = (0.0, 0.0);
                for w in bufs.windows(2) {
                    let gap = (w[1].times.gpu_start - w[0].times.gpu_end).max(0.0);
                    let late = (w[1].committed - w[0].times.gpu_end).clamp(0.0, gap);
                    starved += late;
                    latency += gap - late;
                }
                let ms = |x: f64| x * 1e3;
                println!("  timeline: wall {:.1} ms = encode until the first commit {:.1} + GPU executing {:.1} + between buffers (host late {:.1}, in time {:.1}) + tail {:.1}; {} command buffers",
                    ms(t1 - t0), ms(first.committed - t0), ms(gpu), ms(starved), ms(latency), ms(t1 - last.times.gpu_end), bufs.len());
                let mut gaps: Vec<(usize, f64, f64, usize)> = bufs
                    .windows(2)
                    .enumerate()
                    .map(|(i, w)| (i + 1, (w[1].times.gpu_start - w[0].times.gpu_end).max(0.0), w[1].committed - w[0].times.gpu_end, w[1].dispatches))
                    .collect();
                gaps.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (i, gap, late, d) in gaps.iter().take(8) {
                    println!("    gap before cb{i:<3} ({d} dispatches): {:.2} ms idle, committed {:+.2} ms after the previous one ended", ms(*gap), ms(*late));
                }
                for (i, b) in bufs.iter().enumerate().take(100) {
                    println!(
                        "    cb{i:<3} {:>4} disp  commit {:>8.1}  sched {:>8.1}..{:>8.1}  gpu {:>8.1}..{:>8.1} ({:>7.1})  wait {:>8.1}..{:>8.1} ms",
                        b.dispatches,
                        ms(b.committed - t0),
                        ms(b.times.kernel_start - t0),
                        ms(b.times.kernel_end - t0),
                        ms(b.times.gpu_start - t0),
                        ms(b.times.gpu_end - t0),
                        ms(b.times.gpu_end - b.times.gpu_start),
                        ms(b.wait_start - t0),
                        ms(b.wait_end - t0)
                    );
                }
                for (tag, t) in &marks {
                    println!("    mark {tag:<12} {:>9.1} ms", ms(*t - t0));
                }
            }
        }
        if profile {
            alloc::set_kernel_profile(true);
            alloc::set_kernel_trace(trace);
            let _ = alloc::kernel_profile();
            let mut cache = new_cache(&m)?;
            let d0 = alloc::dispatches();
            m.forward(&prompt, &mut cache, true)?.to_bits()?;
            alloc::set_kernel_profile(false);
            if trace {
                let mut agg: Vec<(String, usize, f64)> = Vec::new();
                for (detail, t) in alloc::kernel_trace() {
                    match agg.iter_mut().find(|e| e.0 == detail) {
                        Some(e) => {
                            e.1 += 1;
                            e.2 += t;
                        }
                        None => agg.push((detail, 1, t)),
                    }
                }
                agg.sort_by(|a, b| b.2.total_cmp(&a.2));
                alloc::set_kernel_trace(false);
                for (detail, n, t) in agg.iter().take(40) {
                    println!("    trace {n:>4}x {:>9.2} ms  {detail}", t * 1e3);
                }
            }
            let tab = alloc::kernel_profile();
            let total: f64 = tab.iter().map(|e| e.2).sum();
            println!("  profile ({} dispatches, {:.1} ms GPU in per-node command buffers):", alloc::dispatches() - d0, total * 1e3);
            for (label, n, t) in tab {
                println!("    {label:<22} {n:>5} nodes {:>10.2} ms {:>5.1}%", t * 1e3, 100.0 * t / total);
            }
        }
    }
    Ok(())
}
