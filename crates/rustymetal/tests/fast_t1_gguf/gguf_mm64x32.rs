//! Direct dispatch coverage for the bench-only 64x32x64 dense GGUF GEMM.

use kernels::metal::{Buffer, MTLSize, autorelease_pool};
use kernels::{Context, MatmulParams};
use reference::rng::Rng;
use rustymetal::gguf::GgmlType;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};

fn packed_buffer(ctx: &Context, x: &Array) -> Buffer {
    let bits = x.to_bits().unwrap();
    if x.dtype().size() == 2 {
        let words: Vec<u16> = bits.into_iter().map(|bits| bits as u16).collect();
        ctx.buffer(&words).unwrap()
    } else {
        ctx.buffer(&bits).unwrap()
    }
}

fn dispatch_repeat(x: &Array, w: &GgufWeight) -> Vec<f32> {
    let ctx = rustymetal::context().unwrap();
    let [batch, m, k] = *x.shape() else {
        panic!("expected [B, M, K]")
    };
    let n = w.rows();
    let dt = x.dtype();
    let fmt = w.format();
    let name = format!("t1_gguf_mm64x32_{}_{}", fmt.name(), dt.name());
    let pipeline = ctx.pipeline(&name).unwrap();
    let (qs, meta) = w.planes();
    let a = packed_buffer(ctx, x);
    let qs = packed_buffer(ctx, qs);
    let meta = (!fmt.interleaved()).then(|| packed_buffer(ctx, meta));

    // T1GgufParams ABI: dimensions followed by signed element strides and offset.
    let mut params = [0u8; 48];
    let (dims, strides) = params.split_at_mut(16);
    for (bytes, dim) in dims.as_chunks_mut::<4>().0.iter_mut().zip([m, n, k, batch]) {
        *bytes = u32::try_from(dim).unwrap().to_ne_bytes();
    }
    for (bytes, stride) in strides
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip([m * k, k, 1, 0])
    {
        *bytes = i64::try_from(stride).unwrap().to_ne_bytes();
    }

    // Launch an out-of-range group on each axis to exercise the uniform tile guards.
    let grid = MTLSize::new(n.div_ceil(32) + 1, m.div_ceil(64) + 1, batch + 1);
    let group = MTLSize::x(MatmulParams::T1_GGUF_MM64_THREADS);
    let len = batch * m * n;
    let run = |fill| {
        let out = ctx.buffer(&vec![fill; len * dt.size()]).unwrap();
        autorelease_pool(|| {
            let cb = ctx.queue.command_buffer().unwrap();
            let enc = cb.compute_encoder().unwrap();
            enc.set_pipeline(&pipeline);
            enc.set_buffer(0, &a, 0);
            enc.set_buffer(1, &qs, 0);
            enc.set_buffer(2, meta.as_ref().unwrap_or(&qs), 0);
            enc.set_buffer(3, &out, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, group);
            enc.end_encoding();
            cb.commit_and_wait().unwrap();
        });
        if dt.size() == 2 {
            out.to_vec::<u16>(0, len)
                .unwrap()
                .into_iter()
                .map(u32::from)
                .collect::<Vec<_>>()
        } else {
            out.to_vec::<u32>(0, len).unwrap()
        }
    };
    // Use distinct initial bits so an unwritten output fails the repeat check.
    let bits = run(0xffu8);
    assert_eq!(
        bits,
        run(0x55),
        "{name} B={batch} M={m} N={n} K={k} 0-ULP repeat"
    );
    bits.into_iter().map(|bits| dt.load(bits)).collect()
}

#[test]
fn t1_gguf_mm64x32_matches_exact_with_batched_tails_and_zero_ulp_repeat() {
    let (batch, m) = (2, 65);
    let mut rng = Rng::new(0x6432_0064);
    for (fmt, ty, k) in [
        (GgufFormat::Q4_0, GgmlType::Q4_0, 256),
        (GgufFormat::Q4K, GgmlType::Q4_K, 256),
        (GgufFormat::Q6K, GgmlType::Q6_K, 256),
        (GgufFormat::Q8_0, GgmlType::Q8_0, 256),
        // The final BK=64 tile has only 32 valid K elements.
        (GgufFormat::Q8_0, GgmlType::Q8_0, 96),
    ] {
        let x_values: Vec<_> = (0..batch * m * k).map(|_| rng.uniform(-0.6, 0.6)).collect();
        let x = Array::from_slice(&x_values, &[batch, m, k], Device::Gpu).unwrap();
        for n in [33, 48, 64, 65] {
            let weights: Vec<_> = (0..n * k).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let raw = rustymetal::gguf_quantize::encode(ty, &weights, k, 1, None).unwrap();
            let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 1.5e-2, 5e-3),
                (Dtype::F16, 1.5e-2, 5e-3),
                (Dtype::BF16, 3.5e-2, 2.5e-2),
            ] {
                let x = x.try_astype(dt).unwrap();
                let got = dispatch_repeat(&x, &w);
                let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
                assert_eq!(got.len(), want.len());
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        g.is_finite()
                            && w.is_finite()
                            && (g - w).abs() <= abs_tol + rel_tol * w.abs(),
                        "{fmt:?} {dt:?} N={n} K={k} [{i}]: got={g} want={w} (abs={abs_tol} rel={rel_tol})"
                    );
                }
            }
        }
    }
}

#[test]
fn t1_gguf_mm64x32_propagates_nan_and_signed_inf_in_vector_and_scalar_stores() {
    let (m, k) = (65, 256);
    let mut values = vec![0.25f32; m * k];
    values[0] = f32::NAN;
    values[32 * k + 64] = f32::INFINITY;
    values[64 * k + k - 1] = f32::NEG_INFINITY;
    let x = Array::from_slice(&values, &[1, m, k], Device::Gpu).unwrap();
    let mut positive_block = [1u8; 34];
    positive_block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // Q8_0 d=1, all q=1.
    for n in [64, 65] {
        let raw = positive_block.repeat(n * k / 32);
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = x.try_astype(dt).unwrap();
            let got = dispatch_repeat(&x, &w);
            let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                match i / n {
                    0 => assert!(
                        g.is_nan() && w.is_nan(),
                        "{dt:?} N={n} [{i}]: got={g} want={w}"
                    ),
                    row => {
                        let expected: f32 = match row {
                            32 => f32::INFINITY,
                            64 => f32::NEG_INFINITY,
                            _ => 64.0,
                        };
                        assert_eq!(
                            g.to_bits(),
                            expected.to_bits(),
                            "{dt:?} N={n} [{i}]: got={g}"
                        );
                        assert_eq!(
                            w.to_bits(),
                            expected.to_bits(),
                            "{dt:?} N={n} [{i}]: Exact={w}"
                        );
                    }
                }
            }
        }
    }
}
