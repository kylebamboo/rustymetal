//! Tier T1 fused GGUF `simdgroup_matrix` GEMM tests (`ExecMode::Fast`).
//! Verifies all 12 fused GGUF formats across `F32`/`F16`/`BF16` and edge shapes against the
//! T2 `Exact` reference, plus autodiff refusal and T2 `0-ULP` preservation.

use rustymetal::gguf::GgmlType;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};

pub(super) fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}");
        let diff = (g - w).abs();
        let scale = w.abs().max(1.0);
        let rel = diff / scale;
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(rel);
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
    let _ = (max_abs, max_rel);
}

fn raw_blocks_for(fmt: GgufFormat, ty: GgmlType, w_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    if let Ok(raw) = rustymetal::gguf_quantize::encode(ty, w_f32, k, 1, None) {
        return raw;
    }
    // Synthetic valid GGUF blocks with safe f16 scales (0x3400 = 0.25, 0x3000 = 0.125) for formats
    // without a CPU encoder, verified bit-by-bit against the T2 GGUF kernel.
    let n_blocks = n * (k / fmt.block_elems());
    let bsz = fmt.block_bytes();
    let mut out = vec![0u8; n_blocks * bsz];
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        // Set leading f16 d (and dmin/m where present) to small finite values.
        // IQ2/IQ3 lattice grids have integer magnitudes up to 43..62, so use d = 2^-7 (0x2000)
        // to keep dequantized weights in realistic [-1.5, 1.5] range.
        if matches!(
            fmt,
            GgufFormat::IQ2XXS | GgufFormat::IQ2XS | GgufFormat::IQ2S | GgufFormat::IQ3XXS | GgufFormat::IQ3S
        ) {
            blk[0] = 0x00;
            blk[1] = 0x20; // 0.0078125
        } else {
            blk[0] = 0x00;
            blk[1] = 0x30; // 0.125
        }
        if bsz >= 4 {
            blk[2] = 0x00;
            blk[3] = 0x2c; // 0.0625
        }
        for (j, byte) in blk.iter_mut().enumerate().skip(4) {
            *byte = ((bi * 37 + j * 13 + 7) & 0xff) as u8;
        }
        // For Q3_K / Q6_K where d is at the end of the block, also set the trailing 2 bytes to 0.0625
        if matches!(fmt, GgufFormat::Q3K | GgufFormat::Q6K) {
            blk[bsz - 2] = 0x00;
            blk[bsz - 1] = 0x2c;
        }
    }
    out
}

#[test]
fn t1_fused_gguf_all_12_formats_match_t2_exact() {
    let formats = [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q4_1, GgmlType::Q4_1),
        (GgufFormat::Q5_0, GgmlType::Q5_0),
        (GgufFormat::Q5_1, GgmlType::Q5_1),
        (GgufFormat::Q2K, GgmlType::Q2_K),
        (GgufFormat::Q3K, GgmlType::Q3_K),
        (GgufFormat::Q5K, GgmlType::Q5_K),
        (GgufFormat::IQ4NL, GgmlType::IQ4_NL),
        (GgufFormat::IQ4XS, GgmlType::IQ4_XS),
        (GgufFormat::IQ2XXS, GgmlType::IQ2_XXS),
        (GgufFormat::IQ2XS, GgmlType::IQ2_XS),
        (GgufFormat::IQ2S, GgmlType::IQ2_S),
        (GgufFormat::IQ3XXS, GgmlType::IQ3_XXS),
        (GgufFormat::IQ3S, GgmlType::IQ3_S),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q1_0, GgmlType::Q1_0),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
        (GgufFormat::PTQ1_0, GgmlType::PTQ1_0),
    ];

    let (n, k) = (71usize, 256usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.137).sin() * 0.8).collect();
    let ms = [1usize, 7, 8, 17, 32, 65, 129];
    for (fmt, ty) in formats {
        let raw = raw_blocks_for(fmt, ty, &w_f32, n, k);
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();

        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 1e-2, 5e-3),
            (Dtype::F16, 1e-2, 5e-3),
            (Dtype::BF16, 3e-2, 2.5e-2),
        ] {
            // Test all edge M values for Q8_0/Q4K/Q6K, and representative M={8, 65} for the rest
            let m_list: &[usize] = if matches!(fmt, GgufFormat::Q8_0 | GgufFormat::Q4K | GgufFormat::Q6K) {
                &ms
            } else if matches!(
                fmt,
                GgufFormat::IQ2XXS
                    | GgufFormat::IQ2XS
                    | GgufFormat::IQ2S
                    | GgufFormat::IQ3XXS
                    | GgufFormat::IQ3S
            ) {
                &[1, 4, 8, 65]
            } else {
                &[8, 65]
            };
            for &m in m_list {
                let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071 + 0.3).cos() * 0.5).collect();
                let x = Array::from_slice(&x_vals, &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x
                    .try_fast_gguf_matmul(&wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                let exact = x
                    .try_gguf_matmul(&wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                check_close(&fast, &exact, abs_tol, rel_tol, &format!("{fmt:?} {dt:?} M={m} N={n} K={k}"));
            }
        }
    }
    // Exercise multi-superblock (K=512) load_sb/seg_sb transitions for IQ2/IQ3 formats.
    let (n2, k2) = (37usize, 512usize);
    let w2_f32: Vec<f32> = (0..n2 * k2).map(|i| ((i as f32) * 0.173).cos() * 0.8).collect();
    for (fmt, ty) in [
        (GgufFormat::IQ2XXS, GgmlType::IQ2_XXS),
        (GgufFormat::IQ2XS, GgmlType::IQ2_XS),
        (GgufFormat::IQ2S, GgmlType::IQ2_S),
        (GgufFormat::IQ3XXS, GgmlType::IQ3_XXS),
        (GgufFormat::IQ3S, GgmlType::IQ3_S),
    ] {
        let raw = raw_blocks_for(fmt, ty, &w2_f32, n2, k2);
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n2, k2], Device::Gpu).unwrap();
        for m in [1usize, 17] {
            let x_vals: Vec<f32> = (0..m * k2).map(|i| ((i as f32) * 0.053).sin() * 0.5).collect();
            let x = Array::from_slice(&x_vals, &[m, k2], Device::Gpu).unwrap();
            let fast = x.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
            let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, 1.5e-2, 5e-3, &format!("{fmt:?} F32 M={m} N={n2} K={k2}"));
        }
    }
}

#[test]
fn t1_fused_gguf_batched_autodiff_refusal_and_t2_exact_lock() {
    let (n, k) = (64usize, 512usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.113).sin() * 0.6).collect();
    let raw = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &w_f32, k, 1, None).unwrap();
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();
    let wc = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Cpu).unwrap();

    // Batched 3D input [2, 17, 512]
    let x_vals: Vec<f32> = (0..2 * 17 * k).map(|i| ((i as f32) * 0.043).cos() * 0.5).collect();
    let xg = Array::from_slice(&x_vals, &[2, 17, k], Device::Gpu).unwrap();
    let xc = Array::from_slice(&x_vals, &[2, 17, k], Device::Cpu).unwrap();

    let fast = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
    let exact_gpu = xg.try_gguf_matmul(&wg).unwrap();
    let exact_cpu = xc.try_gguf_matmul(&wc).unwrap();
    assert_eq!(exact_gpu.to_bits().unwrap(), exact_cpu.to_bits().unwrap(), "T2 GGUF must remain 0-ULP GPU==CPU");
    check_close(&fast, &exact_cpu.to_vec().unwrap(), 1e-2, 5e-3, "Q4K F32 batched [2, 17, 512]");

    // Autodiff refusal on FastGgufMatmul
    let err = rustymetal::grad::value_and_grad(
        |xs| xs[0].try_fast_gguf_matmul(&wg)?.try_sum(-1)?.try_sum(-1)?.try_sum(-1),
        &[xg],
    );
    assert!(err.is_err(), "FastGgufMatmul must reject autodiff");
}

/// Random blocks of an interleaved format (Q4_0, Q4_K, Q5_K, Q6_K) with moderate finite f16 scale fields.
fn random_il(fmt: GgufFormat, r: &mut reference::rng::Rng, n_blocks: usize) -> Vec<u8> {
    let (bytes, d_offs): (usize, &[usize]) = match fmt {
        GgufFormat::Q6K => (210, &[208]),
        GgufFormat::Q4_0 => (18, &[0]),
        _ => (fmt.block_bytes(), &[0, 2]),
    };
    let mut raw = Vec::with_capacity(n_blocks * bytes);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..bytes).map(|_| r.next_u32() as u8).collect();
        for &o in d_offs {
            let h = 0x2000u16 | (r.next_u32() & 0x3ff) as u16; // about 2^-9 .. 2^-8
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

/// The single-token Q4_K / Q5_K / Q6_K / Q4_0 decode kernels (`t1_gguf_q4k_qmv`, `t1_gguf_q4k_act`, and the q5k / q6k / q40 twins; one per schedule the
/// dispatcher picks by shape) against the exact tier, for every activation dtype, odd row counts,
/// batched rows and a misaligned activation view (which takes the generic kernel).
#[test]
fn t1_interleaved_decode_kernels_match_t2_exact_on_every_schedule() {
    for fmt in [GgufFormat::Q4K, GgufFormat::Q5K, GgufFormat::Q6K, GgufFormat::Q4_0] {
        il_decode_kernels(fmt);
    }
}

#[allow(clippy::unwrap_used)] // test helper
fn il_decode_kernels(fmt: GgufFormat) {
    let mut r = reference::rng::Rng::new(0x51c4);
    let unit = if fmt == GgufFormat::Q4_0 { 32 } else { 256 }; // block elements (Q4_0: odd block counts too)
    // (n, k): narrow (2x2), mid (4x2 for Q4_K, 6x2 for Q5_K/Q6_K/Q4_0), deep-K (6x1 at k >= 16384),
    // and wide (6x2 for Q4_K, 3x4 for Q5_K/Q6_K/Q4_0 at n >= 65536); odd n leaves partial threadgroups
    let shapes: &[(usize, usize)] = if unit == 32 {
        &[(5, 96), (1, 32), (4101, 224), (4100, 16384), (65537, 64), (37, 352)]
    } else {
        &[(5, 256), (1, 512), (4101, 768), (4100, 16384), (65537, 256)]
    };
    for &(n, k) in shapes {
        let raw = random_il(fmt, &mut r, n * k / unit);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..3 * k + 1).map(|_| r.uniform(-1.0, 1.0)).collect();
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        // per output: sum |w||x| over k (activations rounded to dt are within 1 ulp of these), the scale of its rounding error
        let mag = |x: &[f32], row: usize| (0..k).map(|c| (wd[row * k + c] * x[c]).abs()).sum::<f32>().max(1e-3);
        for (dt, tol) in [(Dtype::F32, 2e-5f32), (Dtype::F16, 2e-3), (Dtype::BF16, 1.6e-2)] {
            for batch in [1usize, 3] {
                let x = Array::from_slice(&xv[..batch * k], &[batch, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let want = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let got = x.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let scale = mag(&xv[(i / n) * k..(i / n + 1) * k], i % n);
                    assert!((g - w).abs() <= tol * scale, "{fmt:?} qmv n {n} k {k} {dt:?} batch {batch} [{i}]: {g} vs {w} (scale {scale})");
                }
            }
            // an activation row starting at an odd element: not 16-byte vectors, generic kernel
            let big = Array::from_slice(&xv[..k + 1], &[1, k + 1], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let xo = big.try_slice(-1, 1, k + 1).unwrap();
            let want = xo.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let got = xo.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            assert!(got.iter().zip(&want).enumerate().all(|(i, (g, w))| (g - w).abs() <= tol * mag(&xv[1..=k], i)), "{fmt:?} qmv misaligned x n {n} k {k} {dt:?}");
        }
        // a row slice starting at an odd row: the slice's word offset is not a multiple of 4 words for a 212-byte
        // Q6_K row, so the kernels' vector loads must tolerate 4-byte alignment
        if n >= 3 {
            let sl = w.try_slice_rows(1, n - 1).unwrap();
            let x = Array::from_slice(&xv[..k], &[1, 1, k], Device::Gpu).unwrap();
            let want = x.try_gguf_matmul(&sl).unwrap().to_vec().unwrap();
            let got = x.try_fast_gguf_matmul(&sl).unwrap().to_vec().unwrap();
            assert_eq!(got.len(), n - 2);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 2e-5 * mag(&xv[..k], i + 1), "{fmt:?} sliced qmv n {n} k {k} [{i}]: {g} vs {w}");
            }
        }
    }
    // fused gate/up: rows of the weight are [gate; up], SwiGLU and GeGLU
    for (n, k) in if unit == 32 { [(7usize, 96usize), (130, 1024)] } else { [(7, 256), (130, 1024)] } {
        let raw = random_il(fmt, &mut r, 2 * n * k / unit);
        let w = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..2 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        // the largest sum |w||x| over the gate and up rows: the scale of the matvec rounding error
        let mag = reference::check::max_finite_f32(
            wd.chunks(k).map(|row| row.iter().zip(&xv).map(|(a, b)| (a * b).abs()).sum::<f32>()),
        )
        .max(1e-3);
        // the fused kernel on an odd-row slice of [gate; up] (shape [2 * (n - 1), k], gate = rows 1..n)
        let sl = w.try_slice_rows(1, 2 * n - 1).unwrap();
        let x = Array::from_slice(&xv[..k], &[1, k], Device::Gpu).unwrap();
        let gu = x.try_gguf_matmul(&sl).unwrap();
        let m = n - 1;
        let want = Array::try_swiglu(&gu.try_slice(-1, 0, m).unwrap(), &gu.try_slice(-1, m, 2 * m).unwrap()).unwrap().to_vec().unwrap();
        let got = x.try_fast_gguf_act(&sl, false).unwrap().to_vec().unwrap();
        let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(1e-3);
        reference::check::assert_max_diff_le(&got, &want, 1e-4 * scale, &format!("{fmt:?} sliced act n {n} k {k}"));
        for dt in [Dtype::F32, Dtype::BF16] {
            for (rows, geglu) in [(1usize, false), (1, true), (2, false)] {
                let x = Array::from_slice(&xv[..rows * k], &[rows, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let gu = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap();
                let (g, u) = (gu.try_slice(-1, 0, n).unwrap(), gu.try_slice(-1, n, 2 * n).unwrap());
                let want = if geglu { rustymetal::gemma4::geglu(&g, &u).unwrap() } else { Array::try_swiglu(&g, &u).unwrap() }.to_vec().unwrap();
                let got = x.try_fast_gguf_act(&w, geglu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let scale = reference::check::max_finite_f32(want.iter().map(|v| v.abs())).max(mag * mag * 1e-3).max(1e-3);
                let tol = if dt == Dtype::F32 { 1e-4 } else { 3e-2 };
                reference::check::assert_max_diff_le(
                    &got,
                    &want,
                    tol * scale,
                    &format!("{fmt:?} act n {n} k {k} {dt:?} rows {rows} geglu {geglu}"),
                );
            }
        }
    }
}

/// A massive activation at an element whose Q4_0 weight is exactly zero (`q = 8`): the decode kernel must not
/// let `8 * x` and `sum(x)` cancel (the regrouped `sum(q * x) - 8 * sum(x)` of a first version did: Muse 1.5
/// Q4_0 decode drifted to a mean KL of 7.7e-4 against the exact tier on tokens with such activations).
#[test]
#[allow(clippy::unwrap_used)]
fn t1_q4_0_decode_does_not_cancel_on_a_massive_activation() {
    let mut r = reference::rng::Rng::new(0x3a55);
    let (n, k) = (64usize, 2048usize);
    let mut raw = random_il(GgufFormat::Q4_0, &mut r, n * k / 32);
    for row in 0..n {
        raw[row * (k / 32) * 18 + 2] = (raw[row * (k / 32) * 18 + 2] & 0xf0) | 8; // element 0 of the row: q = 8, weight 0
    }
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();
    let mut xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
    xv[0] = 2.0e4;
    let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
    let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap();
    let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
    let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
    for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
        let scale = (0..k).map(|c| (wd[i * k + c] * xv[c]).abs()).sum::<f32>();
        assert!((g - w_).abs() <= 2e-6 * scale, "row {i}: {g} vs {w_} (scale {scale})");
    }
}

/// Compute the per-row regrouped cancellation magnitude `Σ_g M_g` for Q4_K (`docs/fp-contract/fast_q4k.md`):
/// `M_g = |d| * (|sc0| * |dot_lo| + |sc1| * |dot_hi|) + |dmin| * (|m0| * |x_sum_lo| + |m1| * |x_sum_hi|)`
/// summed over all super-blocks `sb = 0..K/256` and 16-element lane halves `j = 0..7` (`c = j >> 1`, `h = j & 1`).
fn q4k_row_mg_sum(row_raw: &[u8], x: &[f32]) -> f32 {
    let nsb = x.len() / 256;
    let mut sum_mg = 0.0f64;
    for sb in 0..nsb {
        let blk = &row_raw[sb * 144..(sb + 1) * 144];
        let d = f64::from(reference::fp::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])).abs());
        let dmin = f64::from(reference::fp::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])).abs());
        let sc = &blk[4..16];
        let qs = &blk[16..144];
        let get_sm = |idx: usize| -> (f64, f64) {
            if idx < 4 {
                (f64::from(sc[idx] & 63), f64::from(sc[idx + 4] & 63))
            } else {
                let s = (sc[idx + 4] & 0x0f) | ((sc[idx - 4] & 0xc0) >> 2);
                let m = (sc[idx + 4] >> 4) | ((sc[idx] & 0xc0) >> 2);
                (f64::from(s), f64::from(m))
            }
        };
        for j in 0..8usize {
            let c = j >> 1;
            let h = j & 1;
            let (sc0, mn0) = get_sm(2 * c);
            let (sc1, mn1) = get_sm(2 * c + 1);
            let (mut dot_lo, mut dot_hi, mut x_sum_lo, mut x_sum_hi) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for b in 0..16usize {
                let byte = qs[c * 32 + h * 16 + b];
                let x_lo = f64::from(x[sb * 256 + c * 64 + h * 16 + b]);
                let x_hi = f64::from(x[sb * 256 + c * 64 + 32 + h * 16 + b]);
                dot_lo += f64::from(byte & 0x0f) * x_lo;
                dot_hi += f64::from(byte >> 4) * x_hi;
                x_sum_lo += x_lo;
                x_sum_hi += x_hi;
            }
            sum_mg += d * (sc0 * dot_lo.abs() + sc1 * dot_hi.abs())
                + dmin * (mn0 * x_sum_lo.abs() + mn1 * x_sum_hi.abs());
        }
    }
    sum_mg as f32
}

/// Massive activation over an exact-zero weight in `Q4_K`, `Q5_K`, and `Q6_K`: `Q5_K` and `Q6_K`
/// keep strict per-element non-cancellation (`2e-6 * scale`), while `Q4_K` (localized per-`sb`
/// regrouped 8-lanes/SB QMV, `docs/fp-contract/fast_q4k.md`) satisfies `|Δ_row| <= 8 * 2^-23 * ΣM_g`.
#[test]
#[allow(clippy::unwrap_used)]
fn t1_k_quants_decode_do_not_cancel_on_a_massive_activation() {
    let mut r = reference::rng::Rng::new(0x3a57);
    let (n, k) = (64usize, 2048usize);
    let nsb = k / 256;
    for fmt in [GgufFormat::Q4K, GgufFormat::Q5K, GgufFormat::Q6K] {
        let mut raw = random_il(fmt, &mut r, n * nsb);
        let bsz = fmt.block_bytes();
        for row in 0..n {
            let blk = &mut raw[row * nsb * bsz..row * nsb * bsz + bsz];
            match fmt {
                GgufFormat::Q4K => {
                    // dmin = 8 * d (exponent +3 in f16), sc = 48, m = 48, q[0] = 8 => w[0] = d * 48 * 8 - 8*d * 48 = 0.0
                    let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    let dmin_bits = d_bits + (3 << 10);
                    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
                    blk[4] = (blk[4] & 0xc0) | 48;
                    blk[8] = (blk[8] & 0xc0) | 48;
                    blk[16] = (blk[16] & 0xf0) | 8;
                }
                GgufFormat::Q5K => {
                    // dmin = 16 * d (exponent +4 in f16), sc = 48, m = 48, q[0] = 16 => w[0] = d * 48 * 16 - 16*d * 48 = 0.0
                    let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    let dmin_bits = d_bits + (4 << 10);
                    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
                    blk[4] = (blk[4] & 0xc0) | 48;
                    blk[8] = (blk[8] & 0xc0) | 48;
                    blk[16] |= 1;
                    blk[48] &= 0xf0;
                }
                GgufFormat::Q6K => {
                    // q[0] = 32 (lo = 0, hi = 2) with non-zero scale => w[0] = d * sc * (32 - 32) = 0.0
                    blk[0] &= 0xf0;
                    blk[128] = (blk[128] & 0xfc) | 2;
                    blk[192] = 64;
                }
                _ => unreachable!(),
            }
        }
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        for row in 0..n {
            assert_eq!(wd[row * k], 0.0, "{fmt:?} row {row}: element 0 must be exact zero");
        }
        let mut xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
        xv[0] = 6.0e4;
        let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap();
        let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
        let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
        let row_bytes = nsb * bsz;
        for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
            let lim = if fmt == GgufFormat::Q4K {
                8.0 * 2.0f32.powi(-23) * q4k_row_mg_sum(&raw[i * row_bytes..(i + 1) * row_bytes], &xv)
            } else {
                2e-6 * (0..k).map(|c| (wd[i * k + c] * xv[c]).abs()).sum::<f32>()
            };
            assert!(
                (g - w_).abs() <= lim,
                "{fmt:?} qmv row {i}: {g} vs {w_} diff={} (lim={lim})",
                (g - w_).abs(),
            );
        }
        // Fused gate/up SwiGLU (`t1_gguf_q{4,5,6}k_act`): rows 0..n/2 = gate, n/2..n = up
        let x2 = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let half = n / 2;
        let gu = x2.try_gguf_matmul(&w).unwrap();
        let gu_v = gu.to_vec().unwrap();
        let want_act = Array::try_swiglu(&gu.try_slice(-1, 0, half).unwrap(), &gu.try_slice(-1, half, n).unwrap())
            .unwrap()
            .to_vec()
            .unwrap();
        let got_act = x2.try_fast_gguf_act(&w, false).unwrap().to_vec().unwrap();
        let act_scale = reference::check::max_finite_f32(want_act.iter().map(|v| v.abs())).max(1e-3);
        for (i, (g, w_)) in got_act.iter().zip(&want_act).enumerate() {
            let lim = if fmt == GgufFormat::Q4K {
                let mg_g = q4k_row_mg_sum(&raw[i * row_bytes..(i + 1) * row_bytes], &xv);
                let mg_u = q4k_row_mg_sum(&raw[(half + i) * row_bytes..(half + i + 1) * row_bytes], &xv);
                let eg = 8.0 * 2.0f32.powi(-23) * mg_g;
                let eu = 8.0 * 2.0f32.powi(-23) * mg_u;
                let gv = gu_v[i];
                let silu_g = gv / (1.0 + (-gv).exp());
                1.15 * gu_v[half + i].abs() * eg + silu_g.abs() * eu + 1e-5 * act_scale
            } else {
                1e-5 * act_scale
            };
            assert!(
                (g - w_).abs() <= lim,
                "{fmt:?} act row {i}: {g} vs {w_} diff={} (lim={lim}, scale={act_scale})",
                (g - w_).abs(),
            );
        }
    }
}

/// The decode kernels of the formats that decode to f32 weights directly (no regrouped `sum(q * x) - c * sum(x)`
/// algebra) stay exact on a massive activation at an element whose weight is zero.
#[test]
#[allow(clippy::unwrap_used)]
fn t1_new_formats_decode_does_not_cancel_on_a_massive_activation() {
    let mut r = reference::rng::Rng::new(0x3a56);
    let (n, k) = (64usize, 2048usize);
    for (fmt, ty) in [(GgufFormat::NVFP4, GgmlType::NVFP4), (GgufFormat::Q2_0, GgmlType::Q2_0), (GgufFormat::PTQ1_0, GgmlType::PTQ1_0), (GgufFormat::Q1_0, GgmlType::Q1_0)] {
        let mut wf: Vec<f32> = (0..n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        (0..n).for_each(|row| wf[row * k] = 0.0);
        let raw = rustymetal::gguf_quantize::encode(ty, &wf, k, 1, None).unwrap();
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let mut xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
        xv[0] = 2.0e4;
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap();
        let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
        let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
        for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
            let scale = (0..k).map(|c| (wd[i * k + c] * xv[c]).abs()).sum::<f32>();
            assert!((g - w_).abs() <= 2e-6 * scale, "{fmt:?} row {i}: {g} vs {w_} (scale {scale})");
        }
    }
}

/// Regrouped 8-lanes/SB Q4_K (`docs/fp-contract/fast_q4k.md`): DC-offset activations (`x_k = 1000 + δ`)
/// satisfy `|Δ_row| <= 8 * 2^-23 * ΣM_g` in F32 (and standard F16/BF16 bounds), and `to_bits()`
/// is 0-ULP invariant across `(NR, NSG)` schedules (`(2,2)`, `(4,2)`, `(6,2)`, `(6,1)`), `batch = 1` vs `3`,
/// odd-row `try_slice_rows`, fused `qmv_add` vs unfused, and dense vs MoE (`t1_gguf_q4k_*` == `t1_moe_gguf_q4k_*`).
#[test]
#[allow(clippy::unwrap_used)]
fn t1_q4k_dc_offset_and_zero_ulp_schedule_batch_slice_dense_moe_invariance() {
    let mut r = reference::rng::Rng::new(0x4b0c_0123);
    let (n, k) = (64usize, 1024usize);
    let nsb = k / 256;
    let row_bytes = nsb * 144;
    let raw = random_il(GgufFormat::Q4K, &mut r, n * nsb);
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();

    // (1) DC-offset activations (`x_k = 1000.0 + delta`): verify `|Δ_row| <= 8 * 2^-23 * ΣM_g` in F32.
    let xv_dc: Vec<f32> = (0..k).map(|_| 1000.0 + r.uniform(-1.0, 1.0)).collect();
    let x_dc = Array::from_slice(&xv_dc, &[1, 1, k], Device::Gpu).unwrap();
    let want_dc = x_dc.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
    let got_dc = x_dc.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
    for (i, (g, w_)) in got_dc.iter().zip(&want_dc).enumerate() {
        let lim = 8.0 * 2.0f32.powi(-23) * q4k_row_mg_sum(&raw[i * row_bytes..(i + 1) * row_bytes], &xv_dc);
        assert!((g - w_).abs() <= lim, "DC-offset row {i}: {g} vs {w_} diff={} lim={lim}", (g - w_).abs());
    }

    // (2) 0-ULP `to_bits()` schedule invariance across `(2,2)` (n=64), `(4,2)` (n=4096), `(6,2)` (n=6144 & n=65536),
    // and `(6,1)` (n=4096, k=16384 vs n=64, k=16384), plus fused `qmv_add` vs unfused `qmv + res`.
    let tile_raw = |src: &[u8], target_n: usize, r_bytes: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(target_n * r_bytes);
        while out.len() < target_n * r_bytes {
            let take = (target_n * r_bytes - out.len()).min(src.len());
            out.extend_from_slice(&src[..take]);
        }
        out
    };
    let w_4k = GgufWeight::from_blocks(&tile_raw(&raw, 4096, row_bytes), GgufFormat::Q4K, &[4096, k], Device::Gpu).unwrap();
    let w_6k = GgufWeight::from_blocks(&tile_raw(&raw, 6144, row_bytes), GgufFormat::Q4K, &[6144, k], Device::Gpu).unwrap();
    let w_wide = GgufWeight::from_blocks(&tile_raw(&raw, 65536, row_bytes), GgufFormat::Q4K, &[65536, k], Device::Gpu).unwrap();
    let k16 = 16384usize;
    let raw_16k = random_il(GgufFormat::Q4K, &mut r, n * (k16 / 256));
    let w_16k_n64 = GgufWeight::from_blocks(&raw_16k, GgufFormat::Q4K, &[n, k16], Device::Gpu).unwrap();
    let w_16k_n4096 = GgufWeight::from_blocks(&tile_raw(&raw_16k, 4096, (k16 / 256) * 144), GgufFormat::Q4K, &[4096, k16], Device::Gpu).unwrap();
    let xv_16k: Vec<f32> = (0..k16).map(|_| r.uniform(-1.0, 1.0)).collect();
    let xv3: Vec<f32> = (0..3 * k).map(|_| r.uniform(-1.5, 1.5)).collect();
    let rv_6k: Vec<f32> = (0..6144).map(|_| r.uniform(-1.0, 1.0)).collect();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let x1 = Array::from_slice(&xv3[..k], &[1, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let b22 = x1.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
        let b42 = x1.try_fast_gguf_matmul(&w_4k).unwrap().to_bits().unwrap();
        let b62 = x1.try_fast_gguf_matmul(&w_6k).unwrap().to_bits().unwrap();
        let bwide = x1.try_fast_gguf_matmul(&w_wide).unwrap().to_bits().unwrap();
        assert_eq!(b22, b42[..n], "{dt:?}: schedule (2,2) vs (4,2) must be 0-ULP identical");
        assert_eq!(b22, b62[..n], "{dt:?}: schedule (2,2) vs (6,2) [n=6144] must be 0-ULP identical");
        assert_eq!(b22, bwide[..n], "{dt:?}: schedule (2,2) vs (6,2) [n=65536] must be 0-ULP identical");
        for (label, ww, wn) in [("(2,2)", &w, n), ("(4,2)", &w_4k, 4096), ("(6,2)", &w_6k, 6144)] {
            let res = Array::from_slice(&rv_6k[..wn], &[1, 1, wn], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let fused = x1.try_fast_gguf_matmul_add(ww, &res).unwrap().to_bits().unwrap();
            let unfused = x1.try_fast_gguf_matmul(ww).unwrap().try_binary(&res, rustymetal::BinaryOp::Add).unwrap().to_bits().unwrap();
            assert_eq!(fused, unfused, "{dt:?}: qmv_add schedule {label} must be 0-ULP identical to unfused");
        }
        let x16 = Array::from_slice(&xv_16k, &[1, 1, k16], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let b16_22 = x16.try_fast_gguf_matmul(&w_16k_n64).unwrap().to_bits().unwrap();
        let b16_61 = x16.try_fast_gguf_matmul(&w_16k_n4096).unwrap().to_bits().unwrap();
        assert_eq!(b16_22, b16_61[..n], "{dt:?}: schedule (2,2) vs (6,1) must be 0-ULP identical");
        let res16 = Array::from_slice(&rv_6k[..4096], &[1, 1, 4096], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let fused16 = x16.try_fast_gguf_matmul_add(&w_16k_n4096, &res16).unwrap().to_bits().unwrap();
        let unfused16 = x16.try_fast_gguf_matmul(&w_16k_n4096).unwrap().try_binary(&res16, rustymetal::BinaryOp::Add).unwrap().to_bits().unwrap();
        assert_eq!(fused16, unfused16, "{dt:?}: qmv_add schedule (6,1) must be 0-ULP identical to unfused");

        // (3) 0-ULP batch=1 vs batch=3 invariance (non-contiguous batch stride keeps p.m=1, p.batch=3
        // on `t1_gguf_q4k_qmv`, and `[3, k]` exercises batch=3 on `t1_gguf_q4k_act`).
        let mut xv_pad = vec![0.0f32; 3 * 2 * k];
        for bi in 0..3 {
            xv_pad[bi * 2 * k..bi * 2 * k + k].copy_from_slice(&xv3[bi * k..(bi + 1) * k]);
        }
        let x3 = Array::from_slice(&xv_pad, &[3, 2, k], Device::Gpu)
            .unwrap()
            .try_astype(dt)
            .unwrap()
            .try_slice(1, 0, 1)
            .unwrap();
        let b_batch = x3.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
        let x3_act = Array::from_slice(&xv3, &[3, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let b_act_batch = x3_act.try_fast_gguf_act(&w, false).unwrap().to_bits().unwrap();
        let half = n / 2;
        for bi in 0..3 {
            let x_single = Array::from_slice(&xv3[bi * k..(bi + 1) * k], &[1, 1, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let b_single = x_single.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
            assert_eq!(b_single, b_batch[bi * n..(bi + 1) * n], "{dt:?}: qmv batch=1 vs batch=3 [{bi}]");
            let x_single_act = Array::from_slice(&xv3[bi * k..(bi + 1) * k], &[1, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let b_act_single = x_single_act.try_fast_gguf_act(&w, false).unwrap().to_bits().unwrap();
            assert_eq!(b_act_single, b_act_batch[bi * half..(bi + 1) * half], "{dt:?}: act batch=1 vs batch=3 [{bi}]");
        }

        // (4) 0-ULP odd-row `try_slice_rows` invariance (qmv)
        let sl = w.try_slice_rows(3, n - 5).unwrap();
        let b_sl = x1.try_fast_gguf_matmul(&sl).unwrap().to_bits().unwrap();
        assert_eq!(b_sl, b22[3..n - 5], "{dt:?}: try_slice_rows qmv must be 0-ULP identical");

        // (5) 0-ULP dense vs MoE invariance (`t1_gguf_q4k_{qmv,act}` == `t1_moe_gguf_q4k_{qmv,act}`)
        let mut moe_raw = random_il(GgufFormat::Q4K, &mut r, 3 * n * nsb);
        moe_raw[n * row_bytes..2 * n * row_bytes].copy_from_slice(&raw);
        let w_moe = GgufWeight::from_blocks(&moe_raw, GgufFormat::Q4K, &[3, n, k], Device::Gpu).unwrap();
        let idx = Array::from_indices(&[1u32], &[1, 1], Device::Gpu).unwrap();
        let b_moe = x1.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap().to_bits().unwrap();
        assert_eq!(b22, b_moe, "{dt:?}: dense qmv vs MoE qmv must be 0-ULP identical");

        // Dense act vs MoE act (SwiGLU & GeGLU) on matching `[gate; up]` rows
        let x2d = Array::from_slice(&xv3[..k], &[1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let mut g_moe_raw = random_il(GgufFormat::Q4K, &mut r, 3 * half * nsb);
        let mut u_moe_raw = random_il(GgufFormat::Q4K, &mut r, 3 * half * nsb);
        g_moe_raw[half * row_bytes..2 * half * row_bytes].copy_from_slice(&raw[..half * row_bytes]);
        u_moe_raw[half * row_bytes..2 * half * row_bytes].copy_from_slice(&raw[half * row_bytes..]);
        let g_moe = GgufWeight::from_blocks(&g_moe_raw, GgufFormat::Q4K, &[3, half, k], Device::Gpu).unwrap();
        let u_moe = GgufWeight::from_blocks(&u_moe_raw, GgufFormat::Q4K, &[3, half, k], Device::Gpu).unwrap();
        let dense_swiglu = x2d.try_fast_gguf_act(&w, false).unwrap().to_bits().unwrap();
        let moe_swiglu = x1.try_fast_gather_gguf_swiglu(&idx, &g_moe, &u_moe).unwrap().to_bits().unwrap();
        assert_eq!(dense_swiglu, moe_swiglu, "{dt:?}: dense SwiGLU act vs MoE SwiGLU act must be 0-ULP identical");
        let dense_geglu = x2d.try_fast_gguf_act(&w, true).unwrap().to_bits().unwrap();
        let moe_geglu = x1
            .try_gather_gguf_geglu(&idx, &g_moe, &u_moe, rustymetal::MatmulImpl::Fast)
            .unwrap()
            .to_bits()
            .unwrap();
        assert_eq!(dense_geglu, moe_geglu, "{dt:?}: dense GeGLU act vs MoE GeGLU act must be 0-ULP identical");
    }
}

/// Regression test for the high-magnitude high-nibble overflow cliff (`docs/fp-contract/fast_q4k.md`):
/// unpacking high nibbles as `q & 0xf0f0f0f0u` + `(sc.y * 0.0625f)` would multiply `q_hi = 15` by 16
/// (`240`) inside `dot_hi`, overflowing to `+Inf` on same-sign `x = 1e36` and `NaN` on mixed-sign
/// `±3.7e35` in F32/BF16 while T2 Exact stays finite. The pinned `(q >> 4u) & 0x0f0f0f0fu` + `sc.y * dot_hi`
/// keeps both dense (`t1_gguf_q4k_qmv`) and MoE (`t1_moe_gguf_q4k_qmv`) finite and within
/// `|Δ_row| <= 8 * 2^-23 * ΣM_g` against T2 Exact.
#[test]
#[allow(clippy::unwrap_used)]
fn t1_q4k_high_magnitude_overflow_cliff_matches_t2_exact() {
    let (n, k) = (8usize, 256usize);
    let mut blk = [0u8; 144];
    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
    blk[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0.0
    blk[4..8].copy_from_slice(&[1, 1, 1, 1]); // sc[0..4] = 1
    blk[8..12].copy_from_slice(&[0, 0, 0, 0]); // mn[0..4] = 0
    blk[12..16].copy_from_slice(&[1, 1, 1, 1]); // sc[4..8] = 1, mn[4..8] = 0
    blk[16..144].fill(0xf0); // q_lo = 0, q_hi = 15
    let mut raw = Vec::with_capacity(n * 144);
    for _ in 0..n {
        raw.extend_from_slice(&blk);
    }
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();
    let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
    for c in 0..4 {
        for b in 0..32 {
            assert_eq!(wd[c * 64 + b], 0.0, "low nibble must dequantize to 0.0");
            assert_eq!(wd[c * 64 + 32 + b], 15.0, "high nibble must dequantize to 15.0");
        }
    }

    // Build MoE weight `[2, n, k]` with expert 1 identical to `w` to verify `moe_q4k_t1.metal` too.
    let mut moe_raw = vec![0u8; 2 * raw.len()];
    moe_raw[raw.len()..].copy_from_slice(&raw);
    let w_moe = GgufWeight::from_blocks(&moe_raw, GgufFormat::Q4K, &[2, n, k], Device::Gpu).unwrap();
    let idx = Array::from_indices(&[1u32], &[1, 1], Device::Gpu).unwrap();

    // Case 1: same-sign `x = 1e36` across 16 high-nibble elements of chunk 0 half 0 (`16 * 15 * 1e36 = 2.40e38`).
    let mut xv_same = vec![0.0f32; k];
    xv_same[32..48].fill(1.0e36);

    // Case 2: cross-lane mixed-sign cancellation `±3.7e35` (chunk 0 half 0 = +3.7e35, half 1 = -3.7e35).
    // Under buggy `0xf0f0f0f0u`, lane 0 overflows to `+Inf` and lane 1 to `-Inf`, so `simd_sum` produces `NaN`.
    let mut xv_cancel_cross = vec![0.0f32; k];
    xv_cancel_cross[32..48].fill(3.7e35);
    xv_cancel_cross[48..64].fill(-3.7e35);

    // Case 3: intra-lane asymmetric mixed-sign `±3.7e35` / `-3.6e35` (nonzero net dot; still triggers
    // intra-lane `+Inf + (-Inf) = NaN` inside `dot_hi` under `0xf0f0f0f0u`).
    let mut xv_asym = vec![0.0f32; k];
    xv_asym[32..40].fill(3.7e35);
    xv_asym[40..44].fill(-3.7e35);
    xv_asym[44..48].fill(-3.6e35);

    for (case_name, xv) in [
        ("same_sign_1e36", &xv_same),
        ("mixed_sign_cross_lane_3.7e35", &xv_cancel_cross),
        ("mixed_sign_asym_3.7e35", &xv_asym),
    ] {
        for dt in [Dtype::F32, Dtype::BF16] {
            let x = Array::from_slice(xv, &[1, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let x_eff = x.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let want = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let got_dense_arr = x.try_fast_gguf_matmul(&w).unwrap();
            let got_moe_arr = x.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap();
            assert_eq!(
                got_dense_arr.to_bits().unwrap(),
                got_moe_arr.to_bits().unwrap(),
                "{case_name} {dt:?}: dense and MoE must be 0-ULP identical"
            );
            let got = got_dense_arr.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let mg = q4k_row_mg_sum(&blk, &x_eff);
            let lim = 8.0 * 2.0f32.powi(-23) * mg;
            for (row, (&g, &w_)) in got.iter().zip(&want).enumerate() {
                assert!(w_.is_finite(), "{case_name} {dt:?} row {row}: T2 Exact want must be finite, got {w_}");
                assert!(g.is_finite(), "{case_name} {dt:?} row {row}: T1 Fast got must be finite (no Inf/NaN), got {g}");
                assert!(
                    (g - w_).abs() <= lim,
                    "{case_name} {dt:?} row {row}: got={g:e} want={w_:e} diff={:e} lim={lim:e} (mg={mg:e})",
                    (g - w_).abs(),
                );
            }
        }
    }

    // Case 4: intra-lane exact symmetric cancellation `±3.7e35` within a single lane's `dot_hi`
    // (`+3.7e35` on 8 elems, `-3.7e35` on 8 elems). Under buggy `0xf0f0f0f0u`, `dot_hi` evaluates
    // `(+Inf + +Inf) + (-Inf + -Inf) = NaN`; with pinned `(q >> 4u) & 0x0f0f0f0fu`, pairwise reduction
    // cancels to exact `0.0` (while T2's sequential sum has <= 1 ULP of `sum |w_k * x_k|`).
    let mut xv_cancel_intra = vec![0.0f32; k];
    xv_cancel_intra[32..40].fill(3.7e35);
    xv_cancel_intra[40..48].fill(-3.7e35);
    for dt in [Dtype::F32, Dtype::BF16] {
        let x = Array::from_slice(&xv_cancel_intra, &[1, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let x_eff = x.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let want = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let got_dense_arr = x.try_fast_gguf_matmul(&w).unwrap();
        let got_moe_arr = x.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap();
        assert_eq!(
            got_dense_arr.to_bits().unwrap(),
            got_moe_arr.to_bits().unwrap(),
            "mixed_sign_intra_lane_3.7e35 {dt:?}: dense and MoE must be 0-ULP identical"
        );
        let got = got_dense_arr.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let sum_abs_wx: f32 = (0..k).map(|c| (wd[c] * x_eff[c]).abs()).sum();
        let lim = 8.0 * 2.0f32.powi(-23) * sum_abs_wx;
        for (row, (&g, &w_)) in got.iter().zip(&want).enumerate() {
            assert!(w_.is_finite(), "mixed_sign_intra_lane_3.7e35 {dt:?} row {row}: T2 want must be finite, got {w_}");
            assert!(g == 0.0, "mixed_sign_intra_lane_3.7e35 {dt:?} row {row}: expected exact 0.0, got {g:e}");
            assert!(
                (g - w_).abs() <= lim,
                "mixed_sign_intra_lane_3.7e35 {dt:?} row {row}: got={g:e} want={w_:e} diff={:e} lim={lim:e}",
                (g - w_).abs(),
            );
        }
    }
}
