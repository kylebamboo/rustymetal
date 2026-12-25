#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Prefill GEMM (`ExecMode::Fast` fused GGUF `simdgroup_matrix` kernel) GPU time per call and
//! TFLOP/s for the weight shapes of a model. One eval per timed call, min and median over reps.
//! `cargo run --release -p rustymetal --example bench_gguf_mm -- [M=512] [reps=50] [shape filter] [f32|f16|bf16] [auto|mm32|mm64|mm64x32|act]`
//! `auto` (default) uses Fast routing and includes dense fixtures. `mm32`, `mm64`, and
//! `mm64x32` force a GGUF GEMM tile. `act` treats even-N weights as stacked gate and up projections for fused SwiGLU.
use kernels::metal::{Buffer, MTLSize, autorelease_pool};
use kernels::{Context, MatmulParams};
use reference::check::assert_max_diff_le;
use reference::rng::Rng;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, alloc::gpu_seconds};

/// (label, format, N, K): Qwen4 and Qwen3-8B prefill GEMMs.
const SHAPES: &[(&str, GgufFormat, usize, usize)] = &[
    ("gdn qkv+gate", GgufFormat::Q8_0, 12288, 2048),
    ("gdn out / attn o", GgufFormat::Q8_0, 2048, 4096),
    ("attn q", GgufFormat::Q8_0, 8192, 2048),
    ("shexp gate/up", GgufFormat::Q8_0, 512, 2048),
    ("shexp down", GgufFormat::Q8_0, 2048, 512),
    ("hc inject", GgufFormat::Q8_0, 260, 8192),
    ("hc up", GgufFormat::Q8_0, 8192, 256),
    ("moe-sized Q6_K", GgufFormat::Q6K, 512, 2048),
    ("mid N512 K4096", GgufFormat::Q8_0, 512, 4096),
    ("mid N1024 K4096", GgufFormat::Q8_0, 1024, 4096),
    ("mid N1920 K4096", GgufFormat::Q8_0, 1920, 4096),
    ("mid N1920 K8192", GgufFormat::Q8_0, 1920, 8192),
    ("qwen3-8b gate+up Q4_K", GgufFormat::Q4K, 24576, 4096),
    ("qwen3-8b down Q4_K", GgufFormat::Q4K, 4096, 12288),
    ("qwen3-8b o Q4_K", GgufFormat::Q4K, 4096, 4096),
    ("qwen3-8b gate+up Q8_0", GgufFormat::Q8_0, 24576, 4096),
    ("qwen3-8b gate+up Q5_0", GgufFormat::Q5_0, 24576, 4096),
    ("qwen3-8b gate+up Q4_0", GgufFormat::Q4_0, 24576, 4096),
    ("qwen3-8b o Q4_0", GgufFormat::Q4_0, 4096, 4096),
    ("qwen3-8b o Q8_0", GgufFormat::Q8_0, 4096, 4096),
    ("qwen3-8b o Q6_K", GgufFormat::Q6K, 4096, 4096),
    ("qwen3-8b down Q8_0", GgufFormat::Q8_0, 4096, 12288),
    ("qwen3-8b down Q6_K", GgufFormat::Q6K, 4096, 12288),
    ("qwen3-8b gate+up Q6_K", GgufFormat::Q6K, 24576, 4096),
    ("qwen3-8b down Q4_0", GgufFormat::Q4_0, 4096, 12288),
];

/// (label, N, K): dense F32 weights of the same model (`x @ w`, `w [K, N]`).
const DENSE: &[(&str, usize, usize)] = &[("dense shexp gate", 1, 2048), ("dense router", 256, 2048), ("dense small", 128, 2048), ("dense mid N448 K2048", 448, 2048), ("dense mid N1024 K2048", 1024, 2048), ("dense big", 4096, 4096)];

fn raw_blocks(fmt: GgufFormat, n: usize, k: usize, r: &mut Rng) -> Vec<u8> {
    let fields: &[usize] = match fmt {
        GgufFormat::Q6K => &[208],
        GgufFormat::Q4K | GgufFormat::Q5K => &[0, 2],
        _ => &[0],
    };
    let nb = n * k / fmt.block_elems();
    let mut raw = Vec::with_capacity(nb * fmt.block_bytes());
    for _ in 0..nb {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
        for &o in fields {
            let d: u16 = 0x2000 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&d.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn copy_buffer(ctx: &Context, array: &Array) -> Buffer {
    // Preserve raw words, including Q6_K's F16 carrier and all packed metadata.
    let bits = array.to_bits().unwrap();
    if array.dtype().size() == 2 {
        let words: Vec<u16> = bits.into_iter().map(|word| word as u16).collect();
        ctx.buffer(&words).unwrap()
    } else {
        ctx.buffer(&bits).unwrap()
    }
}

fn forced_times(mode: &str, (bm, bn): (usize, usize), label: &str, x: &Array, w: &GgufWeight, reps: usize) -> Vec<f64> {
    let ctx = rustymetal::context().unwrap();
    let (m, n, k) = (x.shape()[1], w.rows(), w.cols());
    let (fmt, dt) = (w.format(), x.dtype());
    let pipeline = ctx.pipeline(&format!("t1_gguf_{mode}_{}_{}", fmt.name(), dt.name())).unwrap();
    let (qs, meta) = w.planes();
    let x_buf = copy_buffer(ctx, x);
    let qs_buf = copy_buffer(ctx, qs);
    let meta_buf = if fmt.interleaved() { None } else { Some(copy_buffer(ctx, meta)) };
    let out = ctx.empty::<u8>(m * n * dt.size()).unwrap();
    let grid = MTLSize::new(n.div_ceil(bn), m.div_ceil(bm), 1);
    let group = MTLSize::x(MatmulParams::T1_GGUF_MM64_THREADS);

    // T1GgufParams in eval/fast_quant.rs: m, n, k, batch, then a_bs, a_rs, a_cs, a_off.
    // The input copy has packed [1, M, K] layout and starts at offset zero.
    let mut params = [0u8; 48];
    params[0..4].copy_from_slice(&u32::try_from(m).unwrap().to_ne_bytes());
    params[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    params[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
    params[12..16].copy_from_slice(&1u32.to_ne_bytes());
    params[16..24].copy_from_slice(&((m * k) as i64).to_ne_bytes());
    params[24..32].copy_from_slice(&(k as i64).to_ne_bytes());
    params[32..40].copy_from_slice(&1i64.to_ne_bytes());

    let run = || {
        autorelease_pool(|| {
            let cb = ctx.queue.command_buffer().unwrap();
            let enc = cb.compute_encoder().unwrap();
            enc.set_pipeline(&pipeline);
            enc.set_buffer(0, &x_buf, 0);
            enc.set_buffer(1, &qs_buf, 0);
            enc.set_buffer(2, meta_buf.as_ref().unwrap_or(&qs_buf), 0);
            enc.set_buffer(3, &out, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, group);
            enc.end_encoding();
            cb.commit_and_wait().unwrap();
            cb.gpu_time() * 1e6
        })
    };
    run();
    let got: Vec<f32> = if dt.size() == 2 {
        out.to_vec::<u16>(0, m * n).unwrap().into_iter().map(|bits| dt.load(u32::from(bits))).collect()
    } else {
        out.to_vec::<f32>(0, m * n).unwrap()
    };
    let want = x.try_fast_gguf_matmul(w).unwrap().to_vec().unwrap();
    assert_max_diff_le(&got, &want, 0.05, &format!("{label} {mode} {dt:?} M={m} vs try_fast_gguf_matmul"));

    (0..reps).map(|_| run()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let m: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(50);
    let filter = args.get(2).cloned().unwrap_or_default();
    let dt = match args.get(3).map(String::as_str) {
        Some("f16") => Dtype::F16,
        Some("bf16") => Dtype::BF16,
        _ => Dtype::F32,
    };
    let mode = args.get(4).map_or("auto", String::as_str);
    let forced_tile = match mode {
        "auto" | "act" => None,
        "mm32" => Some((MatmulParams::SMALL_TILE_M, MatmulParams::T1_MM64_BN)),
        "mm64" => Some((MatmulParams::TILE_M, MatmulParams::T1_MM64_BN)),
        "mm64x32" => Some((MatmulParams::TILE_M, 32usize)),
        _ => {
            eprintln!("bench_gguf_mm: unknown kernel mode {mode:?} (expected auto|mm32|mm64|mm64x32|act)");
            std::process::exit(2);
        }
    };
    if mode != "auto" {
        println!("bench_gguf_mm: kernel mode {mode}");
    }
    let mut r = Rng::new(1);
    let max_k = SHAPES
        .iter()
        .map(|s| s.3)
        .chain(DENSE.iter().map(|s| s.2))
        .max()
        .unwrap_or(8192)
        .max(2048);
    let xv: Vec<f32> = (0..m * max_k).map(|_| r.uniform(-1.0, 1.0)).collect();
    // warm the GPU clock
    let warm = Array::from_slice(&xv[..m * 2048], &[m, 2048], Device::Gpu).unwrap();
    let ww = GgufWeight::from_blocks(&raw_blocks(GgufFormat::Q8_0, 4096, 2048, &mut r), GgufFormat::Q8_0, &[4096, 2048], Device::Gpu).unwrap();
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 1.0 {
        warm.try_fast_gguf_matmul(&ww).unwrap().eval().unwrap();
    }
    for &(label, fmt, n, k) in SHAPES.iter().filter(|s| s.0.contains(&filter)) {
        if mode == "act" && !n.is_multiple_of(2) {
            continue;
        }
        let w = GgufWeight::from_blocks(&raw_blocks(fmt, n, k, &mut r), fmt, &[n, k], Device::Gpu).unwrap();
        let x = Array::from_slice(&xv[..m * k], &[1, m, k], Device::Gpu).unwrap().astype(dt);
        x.eval().unwrap();
        let mut t: Vec<f64> = if let Some(tile) = forced_tile {
            forced_times(mode, tile, label, &x, &w, reps)
        } else {
            let run = || {
                if mode == "act" {
                    x.try_fast_gguf_act(&w, false).unwrap()
                } else {
                    x.try_fast_gguf_matmul(&w).unwrap()
                }
            };
            run().eval().unwrap();
            (0..reps)
                .map(|_| {
                    let y = run();
                    let g0 = gpu_seconds();
                    y.eval().unwrap();
                    (gpu_seconds() - g0) * 1e6
                })
                .collect()
        };
        t.sort_by(f64::total_cmp);
        let flop = 2.0 * (m * n * k) as f64;
        println!("{label:18} {} {dt:?} M={m} N={n:>5} K={k:>5}: min {:7.1} us ({:5.2} TFLOP/s)  median {:7.1} us", fmt.name(), t[0], flop / t[0] / 1e6, t[reps / 2]);
    }
    if mode != "auto" {
        return;
    }
    for &(label, n, k) in DENSE.iter().filter(|s| s.0.contains(&filter)) {
        let wv: Vec<f32> = (0..k * n).map(|_| r.uniform(-0.05, 0.05)).collect();
        let w = Array::from_slice(&wv, &[k, n], Device::Gpu).unwrap();
        let x = Array::from_slice(&xv[..m * k], &[m, k], Device::Gpu).unwrap().astype(dt);
        let run = || x.try_fast_matmul(&w.astype(dt)).unwrap();
        w.eval().unwrap();
        run().eval().unwrap();
        let mut t: Vec<f64> = (0..reps)
            .map(|_| {
                let y = run();
                let g0 = gpu_seconds();
                y.eval().unwrap();
                (gpu_seconds() - g0) * 1e6
            })
            .collect();
        t.sort_by(f64::total_cmp);
        let flop = 2.0 * (m * n * k) as f64;
        println!("{label:18} dense {dt:?} M={m} N={n:>5} K={k:>5}: min {:7.1} us ({:5.2} TFLOP/s)  median {:7.1} us", t[0], flop / t[0] / 1e6, t[reps / 2]);
    }
}
