//! One MLA decode/verify attention call (`T_q = 1..`, default 1) on synthetic data, Exact (T2) against Fast (T1),
//! at several key counts: GPU time per call (`alloc::gpu_seconds`) and the latent bytes read per
//! second, taking the latent once (`tk * dk` f16 elements; the Exact kernels read it twice). Each call reads a
//! different latent out of a rotating set (>= 256 MB), so it streams from DRAM like a decode step.
//!
//! cargo run --release -p rustymetal --example bench_mla -- [heads dk dv] [keys,comma,separated] [reps] [--tq=1]
//!   GLM-4.7-Flash: 20 576 512     Mistral Small 4: 32 320 256     (defaults: GLM, 64,2048,8192,32768)
//! BENCH_MLA_FAST_ONLY=1 skips the (slow) Exact kernel. Each call prints the median and the minimum GPU time.

use rustymetal::{Device, Dtype, Result, alloc};

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

const USAGE: &str = "usage: bench_mla [heads=20 dk=576 dv=512] [keys=64,2048,8192,32768] [reps=30] [--tq=1] [-h|--help]";

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let mut tq = 1usize;
    let mut pos: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if let Some(v) = args[i].strip_prefix("--tq=") {
            tq = v.parse().unwrap_or(0);
        } else if args[i] == "--tq" {
            i += 1;
            tq = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }
    let num = |i: usize, d: usize| pos.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (h, dk, dv) = (num(0, 20), num(1, 576), num(2, 512));
    let keys: Vec<usize> = pos.get(3).map_or(vec![64, 2048, 8192, 32768], |s| s.split(',').filter_map(|p| p.parse().ok()).collect());
    let reps = num(4, 30);
    if keys.is_empty() || keys.contains(&0) || reps == 0 || h == 0 || dk == 0 || dv == 0 || dv > dk || tq == 0 || keys.iter().any(|&tk| tk < tq) {
        eprintln!("usage: bench_mla [heads dk dv] [keys,comma,separated] [reps] [--tq=1]: all counts must be >= 1, dv <= dk, and keys >= tq");
        std::process::exit(2);
    }
    let rng = |n: usize, seed: u32| -> Vec<f32> { (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 9) as f32 / (1u32 << 23) as f32 - 0.5).collect() };
    let q = Array32::q(&rng(h * tq * dk, 1), h, tq, dk)?;
    // warm the GPU clock for about a second
    let warm_tk = 2048usize.max(tq);
    let kv0 = Array32::kv(&rng(warm_tk * dk, 2), warm_tk, dk)?;
    let t = std::time::Instant::now();
    while t.elapsed().as_secs_f64() < 1.0 {
        q.try_fast_mla_attention(&kv0, dv, 0.07, warm_tk - tq, true)?.eval()?;
    }
    println!("heads {h} tq {tq} dk {dk} dv {dv}, f32 q, f16 latent, {reps} calls each (median GPU us, latent GB/s)");
    for &tk in &keys {
        // enough distinct latents (>= 256 MB) that every call streams from DRAM, as a decode step does
        // (it reads one layer's cache out of 47, never the one it just read)
        let copies = (256usize << 20).div_ceil(tk * dk * 2).clamp(1, 4096);
        let kvs = (0..copies).map(|c| Array32::kv(&rng(tk * dk, 3 + c as u32), tk, dk)).collect::<Result<Vec<_>>>()?;
        let mut row = format!("tk {tk:>6}:");
        for fast in [false, true] {
            if !fast && std::env::var_os("BENCH_MLA_FAST_ONLY").is_some() {
                continue;
            }
            let mut us = vec![];
            for rep in 0..reps {
                let kv = &kvs[rep % copies];
                let g0 = alloc::gpu_seconds();
                if fast { q.try_fast_mla_attention(kv, dv, 0.07, tk - tq, true)? } else { q.try_mla_attention(kv, dv, 0.07, tk - tq, true)? }.eval()?;
                us.push((alloc::gpu_seconds() - g0) * 1e6);
            }
            us.sort_by(f64::total_cmp);
            let m = us[us.len() / 2];
            row += &format!("  {} {m:8.1} us (min {:7.1}) {:6.1} GB/s", if fast { "fast" } else { "exact" }, us[0], (tk * dk * 2) as f64 / (m * 1e-6) / 1e9);
        }
        println!("{row}");
    }
    Ok(())
}

struct Array32;
impl Array32 {
    fn q(d: &[f32], h: usize, tq: usize, dk: usize) -> Result<rustymetal::Array> {
        rustymetal::Array::from_slice(d, &[1, h, tq, dk], Device::Gpu)
    }
    fn kv(d: &[f32], tk: usize, dk: usize) -> Result<rustymetal::Array> {
        rustymetal::Array::from_slice(d, &[1, 1, tk, dk], Device::Gpu)?.try_astype(Dtype::F16)?.try_contiguous()
    }
}
