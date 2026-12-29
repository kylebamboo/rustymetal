#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Rough matmul throughput of the T2 tiled kernel (baseline for Phase 6 tuning).
//! Pass `--roofline` for calibrated Metal command-buffer timings of the named
//! tiled FMA and simdgroup MMA kernels. Ratios use measured reference GEMMs and
//! idealized operand traffic. They are estimates, not hardware counters.
use kernels::metal::{Buffer, CompileOptions, ComputeEncoder, MTLSize, autorelease_pool};
use kernels::{Context, MatmulParams as Mm};
use reference::{linalg::dot_chain, rng::Rng};
use rustymetal::{Array, Device, Dtype};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn legacy() {
    for &(n, dt) in &[(1024usize, Dtype::F32), (2048, Dtype::F32), (2048, Dtype::BF16), (4096, Dtype::BF16)] {
        let x: Vec<f32> = (0..n * n).map(|i| ((i * 7919) % 2001) as f32 * 1e-3 - 1.0).collect();
        let a = Array::from_slice(&x, &[n, n], Device::Gpu).unwrap().astype(dt);
        let b = Array::from_slice(&x, &[n, n], Device::Gpu).unwrap().astype(dt);
        a.eval().unwrap();
        b.eval().unwrap();
        a.matmul(&b).eval().unwrap(); // warm-up (pipeline compile)
        let reps = 5;
        let t = Instant::now();
        for _ in 0..reps {
            a.matmul(&b).eval().unwrap();
        }
        let s = t.elapsed().as_secs_f64() / reps as f64;
        println!("{n}x{n}x{n} {dt:?}: {:.2} ms, {:.0} GFLOP/s", s * 1e3, 2.0 * (n as f64).powi(3) / s / 1e9);
    }
}

fn main() -> Result<()> {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => legacy(),
        [flag] if flag == "--roofline" => roofline()?,
        [flag] if flag == "--help" || flag == "-h" => {
            println!("usage: bench_matmul [--roofline]");
        }
        _ => return Err("usage: bench_matmul [--roofline]".into()),
    }
    Ok(())
}

struct Timing {
    gpu: f64,
    wall: f64,
}

/// Median of five synchronized samples, after one untimed warmup.
fn measure(ctx: &Context, encode: impl Fn(&ComputeEncoder)) -> Result<Timing> {
    let run = || -> Result<Timing> {
        autorelease_pool(|| {
            let wall = Instant::now();
            let cb = ctx.queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            encode(&enc);
            enc.end_encoding();
            cb.commit_and_wait()?;
            let gpu = cb.gpu_time();
            if !gpu.is_finite() || gpu <= 0.0 {
                return Err("Metal returned an invalid GPU duration".into());
            }
            Ok(Timing { gpu, wall: wall.elapsed().as_secs_f64() })
        })
    };

    run()?;
    let mut gpu = [0.0; 5];
    let mut wall = [0.0; 5];
    for (g, w) in gpu.iter_mut().zip(&mut wall) {
        let time = run()?;
        *g = time.gpu;
        *w = time.wall;
    }
    gpu.sort_by(f64::total_cmp);
    wall.sort_by(f64::total_cmp);
    Ok(Timing { gpu: gpu[2], wall: wall[2] })
}

fn stream_bandwidth(ctx: &Context) -> Result<f64> {
    const SOURCE: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void roofline_stream(device const float4* a [[buffer(0)]],
                                    device const float4* b [[buffer(1)]],
                                    device float4* out [[buffer(2)]],
                                    uint i [[thread_position_in_grid]]) {
            out[i] = a[i] + b[i];
        }
    "#;
    // Three 128 MiB buffers; two reads and a write per float, without in-place reuse.
    const ROW_BYTES: usize = 128 << 20;
    const ELEMS: usize = ROW_BYTES / size_of::<f32>();
    let library = ctx.library_from(SOURCE, &CompileOptions::fast_t1()?)?;
    let pipe = ctx.device.new_compute_pipeline(&library.function("roofline_stream")?)?;
    let mut rng = Rng::new(65);
    let mut input: Vec<_> = (0..ELEMS).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let (last_a, a) = (input[ELEMS - 1], ctx.buffer(&input)?);
    for value in &mut input {
        *value = rng.uniform(-1.0, 1.0);
    }
    let (last_b, b) = (input[ELEMS - 1], ctx.buffer(&input)?);
    let out = ctx.empty::<f32>(ELEMS)?;
    let time = measure(ctx, |enc| {
        enc.set_pipeline(&pipe);
        enc.set_buffer(0, &a, 0);
        enc.set_buffer(1, &b, 0);
        enc.set_buffer(2, &out, 0);
        enc.dispatch_threads(MTLSize::x(ELEMS / 4), MTLSize::x(256));
    })?;
    let got = out.to_vec::<f32>(ELEMS - 1, 1)?[0];
    if (got - (last_a + last_b)).abs() > 1e-6 || !got.is_finite() {
        return Err("stream probe output disagreed with scalar addition".into());
    }
    let bytes = (3 * ROW_BYTES) as f64;
    let gbps = bytes / time.gpu / 1e9;
    println!(
        "stream roofline_stream working_set_mib=384 gpu_ms={:.3} wall_ms={:.3} logical_gb_per_s={gbps:.1}",
        time.gpu * 1e3, time.wall * 1e3
    );
    Ok(gbps)
}

/// Dyadic operands keep even the longest dot in this probe exactly representable in f32.
fn operand(i: usize, seed: usize) -> f32 {
    let x = i.wrapping_add(seed).wrapping_mul(0x045d_9f3b);
    (((x ^ (x >> 16)) & 63) as i32 - 31) as f32 / 32.0
}

fn input(ctx: &Context, dt: Dtype, len: usize, seed: usize) -> Result<Buffer> {
    Ok(if dt == Dtype::F32 {
        ctx.buffer(&(0..len).map(|i| operand(i, seed)).collect::<Vec<_>>())?
    } else {
        ctx.buffer(&(0..len).map(|i| dt.store(operand(i, seed)) as u16).collect::<Vec<_>>())?
    })
}

fn gemm(ctx: &Context, (m, n, k): (usize, usize, usize), dt: Dtype, mma: bool, name: &str) -> Result<Timing> {
    let p = Mm { m: m as u32, n: n as u32, k: k as u32, batch: 1, a_rs: k as i64, a_cs: 1, b_rs: n as i64, b_cs: 1, ..Default::default() };
    let (params, group) = if mma {
        // T1DenseParams in eval/fast_matmul.rs. Here both operands have batch size one.
        let mut params = Vec::with_capacity(Mm::MSL_SIZE);
        for dim in [p.m, p.n, p.k, p.batch] {
            params.extend_from_slice(&dim.to_ne_bytes());
        }
        for stride in [p.a_bs, p.a_rs, p.a_cs, p.a_off, p.b_bs, p.b_rs, p.b_cs, p.b_off] {
            params.extend_from_slice(&stride.to_ne_bytes());
        }
        (params, MTLSize::x(Mm::T1_MM64_THREADS))
    } else {
        (p.to_bytes(), MTLSize::new(Mm::THREADS_X, Mm::THREADS_Y, 1))
    };
    let tiles = MTLSize::new(n.div_ceil(Mm::TILE_N), m.div_ceil(Mm::TILE_M), 1);
    let pipe = ctx.pipeline(name)?;
    let a = input(ctx, dt, m * k, 123)?;
    let b = input(ctx, dt, k * n, 456)?;
    let out = ctx.empty::<u8>(m * n * dt.size())?;
    let time = measure(ctx, |enc| {
        enc.set_pipeline(&pipe);
        enc.set_buffer(0, &a, 0);
        enc.set_buffer(1, &b, 0);
        enc.set_buffer(2, &out, 0);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups(tiles, group);
    })?;
    let offset = m * n - 1;
    let bits = if dt == Dtype::F32 {
        out.to_vec::<u32>(offset, 1)?[0]
    } else {
        u32::from(out.to_vec::<u16>(offset, 1)?[0])
    };
    let expected = dt.store(dot_chain(k, |i| operand((m - 1) * k + i, 123), |i| operand(i * n + n - 1, 456)));
    if bits != expected {
        return Err(format!("{name} {m}x{n}x{k}: last element {bits:#x}, expected {expected:#x}").into());
    }
    Ok(time)
}

fn roofline() -> Result<()> {
    const REF: usize = 4096;
    let ctx = Context::new()?;
    println!("GPU {}", ctx.device.name());
    let bw = stream_bandwidth(&ctx)?;
    println!("Ratios compare with measured reference GEMMs and streaming bandwidth; operand traffic counts one read of each input and one output write.");
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for mma in [false, true] {
            if mma && !ctx.caps.simdgroup_f16_f32 {
                continue;
            }
            let (backend, name) = if mma {
                ("simdgroup-mma", format!("t1_dense_mm64_{}", dt.name()))
            } else {
                ("scalar-fma", format!("matmul_{}", dt.name()))
            };
            let multiply = if !mma || (dt == Dtype::BF16 && !ctx.caps.simdgroup_bf16) { Dtype::F32 } else { dt };
            let reference = gemm(&ctx, (REF, REF, REF), dt, mma, &name)?;
            let ref_gflops = 2.0 * (REF as f64).powi(3) / reference.gpu / 1e9;
            println!(
                "reference {backend} {name} storage={} operands={} acc=f32 shape={REF}x{REF}x{REF} gpu_ms={:.3} wall_ms={:.3} gflops={ref_gflops:.1}",
                dt.name(), multiply.name(), reference.gpu * 1e3, reference.wall * 1e3
            );
            for (m, n, k) in [(103, 19, 99), (1024, 1024, 1024), (2048, 2048, 2048)] {
                let timing = gemm(&ctx, (m, n, k), dt, mma, &name)?;
                let gflops = 2.0 * (m * n * k) as f64 / timing.gpu / 1e9;
                let gbps = ((m * k + k * n + m * n) * dt.size()) as f64 / timing.gpu / 1e9;
                println!(
                    "gemm {backend} {name} storage={} operands={} acc=f32 shape={m}x{n}x{k} gpu_ms={:.3} wall_ms={:.3} gflops={gflops:.1} est_compute_pct={:.1} est_bw_pct={:.1}",
                    dt.name(), multiply.name(), timing.gpu * 1e3, timing.wall * 1e3,
                    100.0 * gflops / ref_gflops, 100.0 * gbps / bw
                );
            }
        }
    }
    Ok(())
}
