#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Decode matvec GPU time per node, Exact chain matvec against the Fast `t1_dense_mv_*` kernels, at the
//! GLM-4.7-Flash absorbed-MLA and q_b shapes (f32 weights, as the model holds them, and f16): `W_uk` [20, 192, 512] (N-contiguous, batch 20), `W_uv`
//! [20, 512, 256] and, for reference (it keeps the exact matvec), the q_b Linear, the MoE router `x [1, 768] @ W[5120, 768].T`,
//! plus multi-row `M in {2, 4, 5, 8}` K-contiguous `W.t()` shapes (`t1_dense_mv_kc_{m4,m8}` and the narrow-N Split-K crossover).
//! Each timing evaluates 24 independent nodes with distinct weights (about 100-200 MB, streaming from DRAM) and divides.
//! Prints the largest difference between the two outputs.
//!
//! cargo run --release -p rustymetal --example bench_dense_mv
use reference::rng::Rng;
use rustymetal::{Array, Device, Dtype, alloc::gpu_seconds};

const COPIES: usize = 24;
const REPS: usize = 10;

fn rand(r: &mut Rng, shape: &[usize], scale: f32, dt: Dtype) -> Array {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
    let a = Array::from_slice(&v, shape, Device::Gpu).unwrap().astype(dt);
    a.eval().unwrap();
    a
}

fn time(ws: &[Array], x: &Array, fast: bool, trans: bool) -> (f64, Vec<f32>) {
    let mut best = f64::INFINITY;
    let mut first = vec![];
    for rep in 0..=REPS {
        let ys: Vec<Array> = ws
            .iter()
            .map(|w| {
                let w = if trans { w.t() } else { w.clone() };
                if fast { x.try_fast_matmul(&w).unwrap() } else { x.matmul(&w) }
            })
            .collect();
        let g0 = gpu_seconds();
        let refs: Vec<&Array> = ys.iter().collect();
        rustymetal::eval(&refs).unwrap();
        let t = gpu_seconds() - g0;
        if rep == 0 {
            first = ys[0].astype(Dtype::F32).to_vec().unwrap();
        } else {
            best = best.min(t);
        }
    }
    (best / ws.len() as f64 * 1e6, first)
}

fn main() {
    let mut r = Rng::new(11);
    let cases: &[(&str, Vec<usize>, Vec<usize>, bool)] = &[
        ("W_uk  nc  [20,1,192] @ [20,192,512]", vec![20, 1, 192], vec![20, 192, 512], false),
        ("W_uv  nc  [20,1,512] @ [20,512,256]", vec![20, 1, 512], vec![20, 512, 256], false),
        ("q_b   (N>640: exact path) [1,768] @ [5120,768].T", vec![1, 768], vec![5120, 768], true),
        ("narrow kc [1,8192] @ [1,8192].T", vec![1, 8192], vec![1, 8192], true),
        ("narrow kc [1,65536] @ [1,65536].T", vec![1, 65536], vec![1, 65536], true),
        ("narrow kc [1,8192] @ [4,8192].T", vec![1, 8192], vec![4, 8192], true),
        ("narrow kc [1,65536] @ [4,65536].T", vec![1, 65536], vec![4, 65536], true),
        ("narrow kc [1,8192] @ [8,8192].T", vec![1, 8192], vec![8, 8192], true),
        ("narrow kc [1,65536] @ [8,65536].T", vec![1, 65536], vec![8, 65536], true),
        ("router kc [1,2048] @ [64,2048].T", vec![1, 2048], vec![64, 2048], true),
        ("router kc [1,4096] @ [64,4096].T", vec![1, 4096], vec![64, 4096], true),
        ("router kc [1,2048] @ [128,2048].T", vec![1, 2048], vec![128, 2048], true),
        ("router kc [1,4096] @ [128,4096].T", vec![1, 4096], vec![128, 4096], true),
        ("router kc [1,2048] @ [256,2048].T", vec![1, 2048], vec![256, 2048], true),
        ("router kc [1,4096] @ [256,4096].T", vec![1, 4096], vec![256, 4096], true),
        // Multi-row K-contiguous `t1_dense_mv_kc_{m4,m8}` (`M in {2, 4, 5, 8}`) and narrow-N Split-K crossover.
        ("mr kc [2,2048] @ [256,2048].T", vec![2, 2048], vec![256, 2048], true),
        ("mr kc [4,2048] @ [256,2048].T", vec![4, 2048], vec![256, 2048], true),
        ("mr kc [5,2048] @ [256,2048].T", vec![5, 2048], vec![256, 2048], true),
        ("mr kc [8,2048] @ [256,2048].T", vec![8, 2048], vec![256, 2048], true),
        ("mr kc [2,2048] @ [1024,2048].T", vec![2, 2048], vec![1024, 2048], true),
        ("mr kc [4,2048] @ [1024,2048].T", vec![4, 2048], vec![1024, 2048], true),
        ("mr kc [5,2048] @ [1024,2048].T", vec![5, 2048], vec![1024, 2048], true),
        ("mr kc [8,2048] @ [1024,2048].T", vec![8, 2048], vec![1024, 2048], true),
        ("mr kc [2,4096] @ [4096,4096].T", vec![2, 4096], vec![4096, 4096], true),
        ("mr kc [4,4096] @ [4096,4096].T", vec![4, 4096], vec![4096, 4096], true),
        ("mr kc [5,4096] @ [4096,4096].T", vec![5, 4096], vec![4096, 4096], true),
        ("mr kc [8,4096] @ [4096,4096].T", vec![8, 4096], vec![4096, 4096], true),
        ("mr kc narrow [2,65536] @ [8,65536].T", vec![2, 65536], vec![8, 65536], true),
        ("mr kc narrow (split-K) [4,65536] @ [8,65536].T", vec![4, 65536], vec![8, 65536], true),
    ];
    for (name, xs, ws, trans, dt) in cases.iter().flat_map(|c| [Dtype::F32, Dtype::F16].map(|d| (c.0, &c.1, &c.2, c.3, d))) {
        let x = rand(&mut r, xs, 1.0, dt);
        let copies = ((256usize << 20) / (ws.iter().product::<usize>() * dt.size())).clamp(COPIES, 4096);
        let weights: Vec<Array> = (0..copies).map(|_| rand(&mut r, ws, 0.05, dt)).collect();
        let (te, ye) = time(&weights, &x, false, trans);
        let (tf, yf) = time(&weights, &x, true, trans);
        let gb = (ws.iter().product::<usize>() * dt.size()) as f64 / 1e9;
        let d = ye.iter().zip(&yf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{name} {dt:?}: exact {te:7.1} us, fast {tf:7.1} us ({:5.0} GB/s), max diff {d:.2e}", gb / (tf * 1e-6));
    }

    // Mixed F32 activation x native 16-bit W_uk/W_uv (`t1_dense_mv_nc64_f32_w{16,bf16}`):
    // verifies half-DRAM-read speedup and strict 0-ULP parity vs F32-widened `t1_dense_mv_nc64_f32`.
    let mixed_cases: &[(&str, Vec<usize>, Vec<usize>)] = &[
        ("W_uk  nc64 [20,1,192] @ [20,192,512]", vec![20, 1, 192], vec![20, 192, 512]),
        ("W_uv  nc64 [20,1,512] @ [20,512,256]", vec![20, 1, 512], vec![20, 512, 256]),
    ];
    for &(name, ref xs, ref ws) in mixed_cases {
        for w_dt in [Dtype::F16, Dtype::BF16] {
            let x = rand(&mut r, xs, 1.0, Dtype::F32);
            let copies = ((256usize << 20) / (ws.iter().product::<usize>() * w_dt.size())).clamp(COPIES, 4096);
            let weights: Vec<Array> = (0..copies).map(|_| rand(&mut r, ws, 0.05, w_dt)).collect();
            let w0_f32 = weights[0].astype(Dtype::F32);
            let y_wide_bits = x.try_fast_matmul(&w0_f32).unwrap().to_bits().unwrap();
            let y_mix_bits = x.try_fast_matmul(&weights[0]).unwrap().to_bits().unwrap();
            assert_eq!(y_mix_bits, y_wide_bits, "{name} F32x{w_dt:?}: 0-ULP mismatch vs F32-widened");
            let (tf, yf) = time(&weights, &x, true, false);
            let ye = x.matmul(&w0_f32).to_vec().unwrap();
            let gb = (ws.iter().product::<usize>() * w_dt.size()) as f64 / 1e9;
            let d = ye.iter().zip(&yf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("{name} F32x{w_dt:?}: fast {tf:7.1} us ({:5.0} GB/s), 0-ULP vs F32-widened, max diff vs exact {d:.2e}", gb / (tf * 1e-6));
        }
    }
}
