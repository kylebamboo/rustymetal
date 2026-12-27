//! Decode throughput of a model directory or .gguf file: a prefill of `context` tokens (default
//! 20), then single-token steps (forward + argmax, evaluated), reporting the median step, its
//! split into graph building and evaluation, GPU time (`alloc::gpu_seconds`), dispatches per
//! step, and a hash of one more step's logits bits (must not change when work is only
//! rescheduled). `--profile` adds a per-kernel-class GPU breakdown of one step; `--trace` also
//! lists that step's dispatches in order (node or fused region, GPU time each). `--timeline`
//! records the host/GPU timeline of 20 more steps (`alloc::set_timeline`) and splits the
//! median step's wall time into host phases, GPU execution and the idle gaps between them.
//!
//! `BD_CHUNK=2048` prefills in chunks of that many tokens (a 32k context takes about 35 s instead of 2 min).
//! The step token is fixed, so an MoE model keeps hitting the same experts: use `bench_matrix` for tok/s.
//!
//! `--attn flash` runs the opt-in flash attention (a different numerical definition: its
//! logits hash differs from the default's).
//!
//! cargo run --release -p rustymetal --example bench_decode -- <model-dir|file.gguf> [steps] [context] [--profile] [--attn flash]

use rustymetal::nn::LlamaModel;
use rustymetal::{Device, Result, alloc};
use std::time::{Duration, Instant};

fn fnv(bits: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bits {
        for byte in b.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

const USAGE: &str = "usage: rustymetal bench-decode [--model PATH | <model-dir|file.gguf>] [--steps N | steps=50] [--context N | context=20] [--chunk N] [--tq=N] [--profile] [--trace] [--timeline] [--mem-trace] [--exact|--t2] [--allow-slow-exact] [--cpu] [--prefetch] [--no-mmap] [--attn exact|flash|auto] [--matmul exact|split-k] [--kv-dtype=bf16|f16|f32|default] [--kv-quant=auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--f32-residual]";

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let usage = || -> ! {
        eprintln!("{USAGE}\n{}", rustymetal::offload::cli::HELP_FLAGS);
        std::process::exit(2)
    };
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}\n{}", rustymetal::offload::cli::HELP_FLAGS);
        return Ok(());
    }
    let (mut trace, mut timeline, mut profile, mut mem_trace) = (false, false, false, false);
    let (mut f32_residual, mut exact_t2, mut allow_slow_exact, mut cpu, mut prefetch, mut no_mmap) = (false, false, false, false, false, false);
    let mut attn: Option<rustymetal::AttnImpl> = None;
    let mut matmul = rustymetal::MatmulImpl::Exact;
    let mut kv_cfg = rustymetal::kvcache::KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut chunk_flag: Option<usize> = None;
    let mut tq: usize = 1;
    let mut model_flag: Option<String> = None;
    let mut steps_flag: Option<usize> = None;
    let mut context_flag: Option<u32> = None;
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let mut pos: Vec<String> = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if !a.starts_with('-') {
            pos.push(a);
            continue;
        }
        match a.as_str() {
            "--trace" => {
                trace = true;
                profile = true;
                continue;
            }
            "--timeline" => {
                timeline = true;
                continue;
            }
            "--profile" => {
                profile = true;
                continue;
            }
            "--mem-trace" => {
                mem_trace = true;
                continue;
            }
            "--f32-residual" => {
                f32_residual = true;
                continue;
            }
            "--exact" | "--t2" => {
                exact_t2 = true;
                continue;
            }
            "--allow-slow-exact" => {
                allow_slow_exact = true;
                continue;
            }
            "--cpu" => {
                cpu = true;
                continue;
            }
            "--prefetch" => {
                prefetch = true;
                continue;
            }
            "--no-mmap" => {
                no_mmap = true;
                continue;
            }
            flag if rustymetal::offload::cli::parse_kv_flag(flag, &mut kv_cfg, &mut tq4_protect_explicit) => {
                continue;
            }
            _ => {}
        }
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (a, None),
        };
        let Some(val) = inline.or_else(|| it.next()) else {
            eprintln!("{name} needs a value");
            usage()
        };
        let bad = |what: &str| -> ! {
            eprintln!("{name}: expected {what}, got {val:?}");
            usage()
        };
        match name.as_str() {
            "-m" | "--model" => {
                if val.is_empty() {
                    bad("a path");
                }
                model_flag = Some(val);
            }
            "--steps" => steps_flag = Some(val.parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or_else(|| bad("a positive integer"))),
            "--context" => context_flag = Some(val.parse::<u32>().ok().filter(|&n| n >= 1).unwrap_or_else(|| bad("a positive integer"))),
            "--chunk" => chunk_flag = Some(val.parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or_else(|| bad("a positive integer"))),
            "--attn" => {
                attn = if val == "auto" {
                    None
                } else {
                    Some(val.parse().unwrap_or_else(|_| bad("exact, flash, or auto")))
                };
            }
            "--matmul" => matmul = val.parse().unwrap_or_else(|_| bad("exact or split-k")),
            "--kv-dtype" => {
                kv_cfg.store_dtype = rustymetal::kvcache::parse_kv_dtype(&val).unwrap_or_else(|e| {
                    eprintln!("{name}: {e}");
                    std::process::exit(2)
                });
            }
            "--kv-sparse-top-k" => {
                kv_cfg.dyadic_sparse = Some(rustymetal::offload::cli::parse_kv_sparse_top_k(&val)
                    .unwrap_or_else(|msg| { eprintln!("{msg}"); std::process::exit(2) }));
            }
            "--kv-quant" => {
                kv_cfg.quant = rustymetal::kvcache::parse_kv_quant(&val).unwrap_or_else(|e| {
                    eprintln!("{name}: {e}");
                    std::process::exit(2)
                });
            }
            "--tq" => tq = val.parse::<usize>().map_err(|_| rustymetal::Error::InvalidArgument(format!("invalid --tq={val}")))?.max(1),
            _ if rustymetal::offload::cli::is_offload_flag(name.as_str()) => {
                rustymetal::offload::cli::parse_offload_flag(name.as_str(), &val, &mut offload)
                    .unwrap_or_else(|what| bad(what));
            }
            _ => {
                eprintln!("unknown flag {name}");
                std::process::exit(2);
            }
        }
    }
    if let Err(msg) = rustymetal::offload::cli::validate_cli_combinations(&offload, no_mmap, cpu) {
        eprintln!("{msg}");
        usage();
    }
    if let Err(msg) = rustymetal::offload::cli::validate_kv_cli_flags(&kv_cfg, tq4_protect_explicit, cpu || exact_t2) {
        eprintln!("{msg}");
        usage();
    }
    rustymetal::set_prefetch_weight_files(prefetch);
    rustymetal::set_map_weight_files(!no_mmap);
    let mut pos_it = pos.into_iter();
    let Some(dir) = model_flag.or_else(|| pos_it.next()) else {
        usage();
    };
    let steps: usize = steps_flag
        .or_else(|| pos_it.next().and_then(|s| s.parse().ok()))
        .unwrap_or(50)
        .max(1);
    let context: u32 = context_flag
        .or_else(|| pos_it.next().and_then(|s| s.parse().ok()))
        .unwrap_or(20)
        .max(1);
    if let Err(msg) = rustymetal::offload::cli::check_exact_prompt_len("bench-decode", context as usize, cpu || exact_t2, allow_slow_exact) {
        eprintln!("{msg}");
        std::process::exit(2);
    }
    let prefill_chunk = match chunk_flag {
        Some(n) => Some(n),
        None => match std::env::var("BD_CHUNK") {
            Ok(v) => Some(
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| rustymetal::Error::InvalidArgument(format!("BD_CHUNK must be a positive token count, got {v:?}")))?,
            ),
            Err(_) => None,
        },
    };
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let mem_tracer = mem_trace.then(rustymetal::preflight::PeakMemTracer::start);
    let (h_start, m_start, _) = rustymetal::plan_cache_stats();
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir.as_str()).extension().is_some_and(|e| e == "gguf") {
        let g = rustymetal::gguf::Gguf::open_with_offload(dir.as_str(), device, &offload)?;
        if let Some(ref tr) = mem_tracer {
            tr.sample_now();
        }
        let loaded = g.load_model_with_offload(
            rustymetal::gguf::GgufLoadOptions { f32_residual, ..Default::default() },
            &offload,
        )?;
        if let Some(ref tr) = mem_tracer {
            tr.sample_now();
        }
        loaded
    } else {
        if f32_residual {
            return Err(rustymetal::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        if !offload.is_default() {
            return Err(rustymetal::Error::Unsupported("offload flags apply to .gguf files only".into()));
        }
        let loaded = LlamaModel::load(dir.as_str(), device)?;
        if let Some(ref tr) = mem_tracer {
            tr.sample_now();
        }
        loaded
    };
    m.matmul_impl = matmul;
    m.exec_mode = if cpu || exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    m.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, m.exec_mode, &m, &kv_cfg);
    kv_cfg.prefill_chunk = prefill_chunk;
    let total_tokens = (context as usize).saturating_add(steps.saturating_mul(tq));
    let kv_cfg = rustymetal::offload::cli::resolve_kv_at_load("bench-decode", &m, kv_cfg, Some(std::path::Path::new(&dir)), total_tokens, 1, tq4_protect_explicit)?;
    let est = m.kv_estimate(context as usize, total_tokens, &kv_cfg, rustymetal::kvcache::KvUse::PromptThenDecode);
    rustymetal::kvcache::check_memory(m.weight_bytes(), &est)?;
    let kv_label = rustymetal::offload::cli::kv_mode_label(&kv_cfg);
    println!("bench-decode: exec_mode={:?} attn={:?} kv={kv_label}", m.exec_mode, m.attn_impl);
    let mut cache = m.new_cache_with(kv_cfg)?;
    let prompt = rustymetal::offload::cli::synthetic_prompt_tokens(context as usize, m.config.vocab_size);
    let t = Instant::now();
    m.forward(&prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
    if let Some(ref tr) = mem_tracer {
        tr.sample_now();
    }
    println!("prefill {} tokens: {:.2?}", prompt.len(), t.elapsed());
    let mut ts: Vec<Duration> = vec![];
    let (mut builds, mut gpus, mut disp, mut bars) = (vec![], vec![], vec![], vec![]);
    let step_toks = rustymetal::offload::cli::synthetic_prompt_tokens(tq, m.config.vocab_size);
    for _ in 0..steps {
        let (g0, d0, b0) = (alloc::gpu_seconds(), alloc::dispatches(), alloc::barriers());
        let t = Instant::now();
        let y = m.forward(&step_toks, &mut cache, true)?.try_argmax(-1)?;
        builds.push(t.elapsed().as_secs_f64());
        y.to_bits()?;
        ts.push(t.elapsed());
        gpus.push(alloc::gpu_seconds() - g0);
        disp.push((alloc::dispatches() - d0) as f64);
        bars.push((alloc::barriers() - b0) as f64);
    }
    ts.sort();
    let med = ts[ts.len() / 2];
    if tq == 1 {
        println!("decode: median {med:.2?}/token ({:.1} tok/s), best {:.2?}", 1.0 / med.as_secs_f64(), ts[0]);
    } else {
        println!(
            "decode (tq={tq}): median {med:.2?}/step ({:.1} steps/s, {:.1} tok/s), best {:.2?}",
            1.0 / med.as_secs_f64(),
            tq as f64 / med.as_secs_f64(),
            ts[0]
        );
    }
    println!(
        "  mode: exec_mode={:?} attn={:?} kv={kv_label} | per step: graph build {:.2} ms, gpu {:.2} ms, {} dispatches, {} barriers (medians)",
        m.exec_mode,
        m.attn_impl,
        median(&mut builds) * 1e3,
        median(&mut gpus) * 1e3,
        median(&mut disp),
        median(&mut bars)
    );
    let final_tok = rustymetal::offload::cli::synthetic_prompt_tokens(1, m.config.vocab_size);
    let logits = m.forward(&final_tok, &mut cache, true)?;
    println!("  logits hash {:016x}", fnv(&logits.to_bits()?));
    if let Some(tr) = mem_tracer {
        let (h_end, m_end, entries) = rustymetal::plan_cache_stats();
        let rep = tr.finish();
        println!(
            "  mem-trace: {} | plan cache: {} hits, {} misses, {entries} entries",
            rep.summary_line(),
            h_end.saturating_sub(h_start),
            m_end.saturating_sub(m_start)
        );
    }
    if timeline {
        print_timeline(&m, &mut cache, &step_toks)?;
    }
    if profile {
        alloc::set_kernel_trace(trace);
        alloc::set_kernel_profile(true);
        let _ = alloc::kernel_profile();
        m.forward(&step_toks, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
        alloc::set_kernel_profile(false);
        let tab = alloc::kernel_profile();
        if trace {
            for (i, (detail, t)) in alloc::kernel_trace().iter().enumerate() {
                println!("    #{i:<5} {:>8.1} us  {detail}", t * 1e6);
            }
            alloc::set_kernel_trace(false);
        }
        let total: f64 = tab.iter().map(|e| e.2).sum();
        println!("  profile ({:.2} ms GPU in per-node command buffers):", total * 1e3);
        for (label, n, t) in tab {
            println!("    {label:<22} {n:>5} nodes {:>8.3} ms {:>5.1}%", t * 1e3, 100.0 * t / total);
        }
    }
    Ok(())
}

/// Host phases before the first commit: (mark ending the phase, label). Eval's marks
/// (`eval::timeline`); `fuse_plan` and `codegen` appear only on a plan-cache miss.
const HOST_PHASES: [(&str, &str); 8] = [
    ("eval", "graph build (forward + argmax, host)"),
    ("ordered", "eval: topological + level order"),
    ("liveness", "eval: liveness + structural key"),
    ("plan_lookup", "eval: plan cache lookup"),
    ("fuse_plan", "eval: miss: fuse::plan"),
    ("codegen", "eval: miss: codegen + layouts"),
    ("plan_ready", "eval: miss: pipelines"),
    ("planned", "eval: instantiate regions"),
];

/// One step's wall time split by the timeline: (label, ms), summing to the wall time.
fn step_split(marks: &[(&str, f64)], bufs: &[alloc::CbRecord]) -> Option<Vec<(&'static str, f64)>> {
    let at = |tag: &str| marks.iter().find(|m| m.0 == tag).map(|m| m.1);
    let (first, last) = (bufs.first()?, bufs.last()?);
    let ms = |x: f64| x * 1e3;
    let mut split = vec![];
    let mut prev = at("step")?;
    for (tag, label) in HOST_PHASES {
        let t = at(tag).unwrap_or(prev); // an absent mark: an empty phase
        split.push((label, ms(t - prev)));
        prev = t;
    }
    let gpu: f64 = bufs.iter().map(|b| b.times.gpu_end - b.times.gpu_start).sum();
    // idle GPU between consecutive command buffers: starved by the host (the next one was
    // committed after the previous one ended) or submission latency (committed in time)
    let (mut starved, mut latency) = (0.0, 0.0);
    for w in bufs.windows(2) {
        let gap = (w[1].times.gpu_start - w[0].times.gpu_end).max(0.0);
        let late = (w[1].committed - w[0].times.gpu_end).clamp(0.0, gap);
        starved += late;
        latency += gap - late;
    }
    let (flushed, read) = (at("flushed")?, at("read")?);
    split.extend([
        ("eval: encode until the first commit", ms(first.committed - prev)),
        ("first commit -> GPU start", ms(first.times.gpu_start - first.committed)),
        ("GPU executing (sum of GPUStart..GPUEnd)", ms(gpu)),
        ("between buffers: host late (GPU starved)", ms(starved)),
        ("between buffers: committed in time (latency)", ms(latency)),
        ("last GPU end -> host wait returns", ms(last.wait_end - last.times.gpu_end)),
        ("wait return -> eval done (Ready, pool)", ms(flushed - last.wait_end)),
        ("eval done -> to_bits returns (readback)", ms(read - flushed)),
    ]);
    Some(split)
}

/// The floor of one command buffer on this device: an empty one committed and waited for,
/// back to back and after the GPU idled 4 ms (medians of 100).
fn print_empty_floor() -> Result<()> {
    let q = &rustymetal::context()?.queue;
    for idle in [0u64, 4] {
        let (mut wall, mut start, mut wake) = (vec![], vec![], vec![]);
        for _ in 0..100 {
            std::thread::sleep(Duration::from_millis(idle));
            let cb = q.command_buffer()?;
            cb.compute_encoder()?.end_encoding();
            let t0 = alloc::host_time();
            cb.commit();
            cb.wait_until_completed();
            let (t1, ts) = (alloc::host_time(), cb.timestamps());
            wall.push(t1 - t0);
            start.push(ts.gpu_start - t0);
            wake.push(t1 - ts.gpu_end);
        }
        println!(
            "  empty command buffer after {idle} ms idle: commit + wait {:.1} us (commit -> GPU start {:.1}, GPU end -> wake {:.1})",
            median(&mut wall) * 1e6,
            median(&mut start) * 1e6,
            median(&mut wake) * 1e6
        );
    }
    Ok(())
}

/// Record 20 steps' timelines and print the median step's split (`--timeline`).
fn print_timeline(m: &LlamaModel, cache: &mut rustymetal::nn::KvCache, step_toks: &[u32]) -> Result<()> {
    print_empty_floor()?;
    let mut steps = vec![];
    let (h0, m0, _) = rustymetal::plan_cache_stats();
    for _ in 0..21 {
        alloc::set_timeline(true);
        let _ = alloc::timeline();
        alloc::timeline_mark("step");
        let y = m.forward(step_toks, cache, true)?.try_argmax(-1)?;
        y.to_bits()?;
        alloc::timeline_mark("read");
        alloc::set_timeline(false);
        let (marks, bufs) = alloc::timeline();
        let wall = marks.last().map_or(0.0, |l| l.1) - marks.first().map_or(0.0, |f| f.1);
        steps.push((wall, marks, bufs));
    }
    let (h1, m1, entries) = rustymetal::plan_cache_stats();
    println!("  plan cache over 21 steps: {} hits, {} misses, {entries} entries", h1 - h0, m1 - m0);
    if let Some(e) = rustymetal::fusion_last_error()? {
        println!("  last fused-kernel build error: {e}");
    }
    steps.remove(0); // warm-up
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (wall, marks, bufs) = &steps[steps.len() / 2];
    println!("  timeline of the median of {} steps: wall {:.3} ms, {} command buffers", steps.len(), wall * 1e3, bufs.len());
    if let Some(split) = step_split(marks, bufs) {
        let total: f64 = split.iter().map(|s| s.1).sum();
        // each phase's median and range over all the steps, beside the median step's value
        let all: Vec<Vec<(&str, f64)>> = steps.iter().filter_map(|(_, m, b)| step_split(m, b)).collect();
        println!("    {:<48} {:>8} {:>8} {:>8} {:>8}", "phase (ms)", "this", "median", "min", "max");
        for (k, (label, t)) in split.iter().enumerate() {
            let mut v: Vec<f64> = all.iter().map(|s| s[k].1).collect();
            v.sort_by(f64::total_cmp);
            println!("    {label:<48} {t:>8.3} {:>8.3} {:>8.3} {:>8.3}", v[v.len() / 2], v[0], v[v.len() - 1]);
        }
        println!("    {:<48} {:>8.3} (wall {:.3})", "sum", total, wall * 1e3);
    }
    let t0 = marks.first().map_or(0.0, |f| f.1);
    let us = |x: f64| (x - t0) * 1e6;
    for (tag, t) in marks {
        println!("    mark {tag:<10} {:>9.1} us", us(*t));
    }
    for (i, b) in bufs.iter().enumerate() {
        println!(
            "    cb{i:<3} {:>4} disp  commit {:>8.1}  sched {:>8.1}..{:>8.1}  gpu {:>8.1}..{:>8.1} ({:>7.1})  wait {:>8.1}..{:>8.1} us",
            b.dispatches,
            us(b.committed),
            us(b.times.kernel_start),
            us(b.times.kernel_end),
            us(b.times.gpu_start),
            us(b.times.gpu_end),
            (b.times.gpu_end - b.times.gpu_start) * 1e6,
            us(b.wait_start),
            us(b.wait_end)
        );
    }
    Ok(())
}
