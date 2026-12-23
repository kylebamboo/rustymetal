#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tier T1 MoE `pp512` (`t1_moe_store_tile` SRAM `row_id` + `vec4`, `moe_bucket_sram` for `E <= 512`)
//! and Q4_0 decode (`t1_moe_gguf_q40_qmv_nr4_sg2`, `t1_q40_row_dot` `fma`, large-N `q40_schedule` `(3, 4)`
//! + `qmv_add`) parity, bounds, fallback, and 0-ULP invariance tests.

use kernels::metal::MTLSize;
use kernels::{Context, GatherParams, THREADGROUP};
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::{Array, BinaryOp, Device, Dtype, Error, GgufFormat, GgufWeight};
use std::sync::Mutex;

static PROFILE_LOCK: Mutex<()> = Mutex::new(());

fn random_q40(r: &mut reference::rng::Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 18);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..18).map(|_| r.next_u32() as u8).collect();
        let e = 1 + r.next_u32() % 14;
        let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
        b[0..2].copy_from_slice(&h.to_le_bytes());
        raw.extend(b);
    }
    raw
}

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
            continue;
        }
        let lim = abs_tol.max(rel_tol * b.abs());
        assert!((a - b).abs() <= lim, "{label}[{i}]: {a} vs {b} (diff {}, lim {lim})", (a - b).abs());
    }
}

/// Direct bit-for-bit comparison of `moe_bucket_sram` vs device-memory `moe_bucket` across
/// `E in {1, 8, 128, 256, 512}`, `BM in {32, 64}`, `R in {0, 1, 31, 65, 512, 4096}`, non-zero
/// `idx_off`, empty experts, skewed routing, and `idx >= E` OOB bucket, plus end-to-end `E = 512`
/// vs `E = 513` forward/backward parity and verbatim `too many tiles` refusal.
#[test]
fn moe_bucket_sram_bit_identical_to_device_moe_bucket_and_e513_fallback() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = Context::new().unwrap();
    let pso_dev = ctx.pipeline("moe_bucket").unwrap();
    let pso_sram = ctx.pipeline("moe_bucket_sram").unwrap();
    let mut rng = reference::rng::Rng::new(0x512b_0c4e);

    for &(e, rows, bm, idx_off, inject_oob) in &[
        (1usize, 0usize, 32u32, 0u32, false),
        (8, 1, 32, 0, true),
        (8, 31, 32, 3, true),
        (128, 65, 32, 5, true),
        (256, 512, 32, 0, true),
        (512, 512, 32, 7, true),
        (512, 4096, 64, 0, true),
    ] {
        let max_items = rows.div_ceil(bm as usize) + e + 1;
        let nsg = THREADGROUP / 32;
        let base_words = 1 + 3 * max_items + rows + (e + 1) * (1 + nsg);
        let total_words = base_words + 12;
        let mut idx_v = vec![0u32; idx_off as usize + rows.max(1)];
        for (i, slot) in idx_v[idx_off as usize..idx_off as usize + rows].iter_mut().enumerate() {
            // Mix skewed popular experts, sparse experts, and occasional OOB (>= E)
            *slot = if inject_oob && i % 29 == 7 {
                (e + (i % 3)) as u32
            } else if i % 5 == 0 {
                (i % 3.min(e)) as u32
            } else {
                (rng.next_u32() as usize % e) as u32
            };
        }
        let idx_buf = ctx.buffer(&idx_v).unwrap();
        let sc_dev = ctx.buffer(&vec![0xdead_beefu32; total_words]).unwrap();
        let sc_sram = ctx.buffer(&vec![0xdead_beefu32; total_words]).unwrap();
        let gp = GatherParams {
            t: rows as u32,
            kk: 1,
            n: 64,
            k: 64,
            e: e as u32,
            idx_off,
            max_items: max_items as u32,
            ..Default::default()
        };
        let pbytes = gp.to_bytes();
        let gx_vals = [11u32, 22, 33, 44];
        let mut gx_bytes = [0u8; 16];
        for (j, v) in gx_vals.iter().enumerate() {
            gx_bytes[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }

        for (pso, sc) in [(&pso_dev, &sc_dev), (&pso_sram, &sc_sram)] {
            ctx.run(|enc| {
                enc.set_pipeline(pso);
                enc.set_buffer(0, &idx_buf, 0);
                enc.set_buffer(1, sc, 0);
                enc.set_bytes(2, &pbytes);
                enc.set_value(3, bm);
                enc.set_bytes(4, &gx_bytes);
                enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
                Ok(())
            })
            .unwrap();
        }
        let d = sc_dev.to_vec::<u32>(0, total_words).unwrap();
        let s = sc_sram.to_vec::<u32>(0, total_words).unwrap();
        let n_items = d[0] as usize;
        assert_eq!(s[0], d[0], "E={e} R={rows} BM={bm}: item count");
        assert_eq!(
            s[1..1 + 3 * n_items],
            d[1..1 + 3 * n_items],
            "E={e} R={rows} BM={bm}: items"
        );
        let order_off = 1 + 3 * max_items;
        assert_eq!(
            s[order_off..order_off + rows],
            d[order_off..order_off + rows],
            "E={e} R={rows} BM={bm}: order"
        );
        let cnt_off = order_off + rows;
        assert_eq!(
            s[cnt_off..cnt_off + e + 1],
            d[cnt_off..cnt_off + e + 1],
            "E={e} R={rows} BM={bm}: cnt (required by gather_matmul_dw)"
        );
        let ind_off = cnt_off + (e + 1) * (1 + nsg);
        assert_eq!(s[ind_off..ind_off + 12], d[ind_off..ind_off + 12], "E={e} R={rows} BM={bm}: indirect args");
    }

    // End-to-end E = 512 (SRAM) and E = 513 (device fallback): T2 GatherMatmul + GatherMatmulDw VJP
    // GPU == CPU 0-ULP, plus FastGatherMatmul & FastGatherGgufMatmul(Q4_0) parity.
    for e in [512usize, 513usize] {
        let (t, slots, n, k) = (32usize, 2usize, 32usize, 32usize); // rows = 64 -> bucketed (rows > 48)
        let xv: Vec<f32> = (0..t * slots * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let wv: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.4, 0.4)).collect();
        let gv: Vec<f32> = (0..t * slots * n).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let idx_v: Vec<u32> = (0..t * slots).map(|i| ((i * 19 + 3) % e) as u32).collect();

        let xg = Array::from_slice(&xv, &[t, slots, k], Device::Gpu).unwrap();
        let wg = Array::from_slice(&wv, &[e, n, k], Device::Gpu).unwrap();
        let ig = Array::from_indices(&idx_v, &[t, slots], Device::Gpu).unwrap();
        let gg = Array::from_slice(&gv, &[t, slots, n], Device::Gpu).unwrap();

        let xc = Array::from_slice(&xv, &[t, slots, k], Device::Cpu).unwrap();
        let wc = Array::from_slice(&wv, &[e, n, k], Device::Cpu).unwrap();
        let ic = Array::from_indices(&idx_v, &[t, slots], Device::Cpu).unwrap();
        let gc = Array::from_slice(&gv, &[t, slots, n], Device::Cpu).unwrap();

        let ig2 = ig.clone();
        let (yg, dgs) = rustymetal::grad::vjp(
            move |p| Ok(vec![p[0].try_gather_matmul(&ig2, &p[1])?]),
            &[xg.clone(), wg.clone()],
            &[gg],
        )
        .unwrap();
        let ic2 = ic.clone();
        let (yc, dcs) = rustymetal::grad::vjp(
            move |p| Ok(vec![p[0].try_gather_matmul(&ic2, &p[1])?]),
            &[xc, wc],
            &[gc],
        )
        .unwrap();
        assert_eq!(yg[0].to_bits().unwrap(), yc[0].to_bits().unwrap(), "E={e} gather_matmul GPU==CPU 0-ULP");
        assert_eq!(dgs[0].to_bits().unwrap(), dcs[0].to_bits().unwrap(), "E={e} gather_matmul dX GPU==CPU 0-ULP");
        assert_eq!(dgs[1].to_bits().unwrap(), dcs[1].to_bits().unwrap(), "E={e} gather_matmul_dw dW GPU==CPU 0-ULP");

        // Fast dense + Fast Q4_0 bucketed parity across E=512 (SRAM) and E=513 (device fallback)
        let fast_d = xg.try_fast_gather_matmul(&ig, &wg).unwrap().to_vec().unwrap();
        let exact_d = yg[0].to_vec().unwrap();
        check_close(&fast_d, &exact_d, 1e-2, 5e-3, &format!("E={e} fast dense"));

        let q40_raw = random_q40(&mut rng, e * n * (k / 32));
        let q40g = GgufWeight::from_blocks(&q40_raw, GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
        let fast_q = xg.try_fast_gather_gguf_matmul(&ig, &q40g).unwrap().to_vec().unwrap();
        let exact_q = xg.try_gather_gguf_matmul(&ig, &q40g).unwrap().to_vec().unwrap();
        check_close(&fast_q, &exact_q, 1e-2, 5e-3, &format!("E={e} fast Q4_0"));
    }

    // Verbatim `too many tiles` refusal (`max_items = rows.div_ceil(bm) + e + 1 > 65535`).
    let e_big = 65_540usize;
    let x_tiny = Array::from_slice(&[0.0f32; 64 * 32], &[64, 1, 32], Device::Gpu).unwrap();
    let idx_tiny = Array::from_indices(&[0u32; 64], &[64, 1], Device::Gpu).unwrap();
    let w_tiny = Array::from_slice(&[0.0f32; 32], &[1, 1, 32], Device::Gpu)
        .unwrap()
        .try_broadcast_to(&[e_big, 1, 32])
        .unwrap();
    let err = x_tiny.try_gather_matmul(&idx_tiny, &w_tiny).unwrap().to_vec().unwrap_err();
    assert!(
        matches!(&err, Error::Unsupported(m) if m == "gather_matmul over 64 rows and 65540 experts: too many tiles"),
        "expected verbatim too-many-tiles refusal, got {err:?}"
    );
}

/// `t1_moe_store_tile` SRAM `row_id[BM]` + coalesced `vec4` (`N % 4 == 0`) and scalar fallback
/// (`N % 4 != 0`) across `t1_moe_gguf_mm{32,64}` and `t1_moe_dense_mm{32,64}`, partial `N`-tiles,
/// partial `len`, all dtypes (`F32`/`F16`/`BF16` + mixed `f16_f32`/`bf16_f32`), repeat determinism,
/// and `e >= P.e` canonical quiet NaN.
#[test]
fn t1_moe_store_tile_vec4_and_scalar_tail_parity_and_qnan() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x5708_0004);
    let (e, k) = (2usize, 64usize);

    // Exercise both vec4 aligned (N=64, N=100 partial 32-col strip!) and scalar (N=3, N=71),
    // and both mm32 (rows=42 <= E*256) and mm64 (rows=520 > E*256).
    for &(n, rows) in &[(100usize, 42usize), (71, 42), (3, 42), (68, 520), (37, 520)] {
        let (t, slots) = (rows / 2, 2usize);
        let xv: Vec<f32> = (0..rows * k).map(|_| rng.uniform(-0.6, 0.6)).collect();
        let wv: Vec<f32> = (0..e * n * k).map(|_| rng.uniform(-0.4, 0.4)).collect();
        let q40_raw = random_q40(&mut rng, e * n * (k / 32));
        let mut idx_v: Vec<u32> = (0..rows).map(|i| if i % 5 == 0 { 0 } else { 1 }).collect();
        idx_v[3] = e as u32; // OOB expert -> canonical qNaN
        let idx = Array::from_indices(&idx_v, &[t, slots], Device::Gpu).unwrap();
        let q40 = GgufWeight::from_blocks(&q40_raw, GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();

        for (dt, abs_tol, rel_tol, qnan_bits) in [
            (Dtype::F32, 1e-2f32, 5e-3f32, 0x7fc0_0000u32),
            (Dtype::F16, 1e-2, 5e-3, 0x7e00),
            (Dtype::BF16, 3e-2, 2.5e-2, 0x7fc0),
        ] {
            let x = Array::from_slice(&xv, &[t, slots, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let w = Array::from_slice(&wv, &[e, n, k], Device::Gpu).unwrap().try_astype(dt).unwrap();

            // GGUF Q4_0 MoE GEMM
            let fq1 = x.try_fast_gather_gguf_matmul(&idx, &q40).unwrap();
            let fq2 = x.try_fast_gather_gguf_matmul(&idx, &q40).unwrap();
            let bq = fq1.to_bits().unwrap();
            assert_eq!(bq, fq2.to_bits().unwrap(), "Q4_0 N={n} R={rows} {dt:?} determinism");
            assert!(bq[3 * n..4 * n].iter().all(|&b| b == qnan_bits), "Q4_0 N={n} R={rows} {dt:?} OOB qNaN");
            let eq = x.try_gather_gguf_matmul(&idx, &q40).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fq1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), &eq, abs_tol, rel_tol, &format!("Q4_0 N={n} R={rows} {dt:?}"));

            // Dense MoE GEMM
            let fd1 = x.try_fast_gather_matmul(&idx, &w).unwrap();
            let fd2 = x.try_fast_gather_matmul(&idx, &w).unwrap();
            let bd = fd1.to_bits().unwrap();
            assert_eq!(bd, fd2.to_bits().unwrap(), "dense N={n} R={rows} {dt:?} determinism");
            assert!(bd[3 * n..4 * n].iter().all(|&b| b == qnan_bits), "dense N={n} R={rows} {dt:?} OOB qNaN");
            let ed = x.try_gather_matmul(&idx, &w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fd1.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), &ed, abs_tol, rel_tol, &format!("dense N={n} R={rows} {dt:?}"));

            // Mixed-output dense MoE GEMM (f16_f32 / bf16_f32)
            if dt != Dtype::F32 {
                let fm = x.try_fast_gather_matmul_f32(&idx, &w).unwrap();
                let bm = fm.to_bits().unwrap();
                assert!(bm[3 * n..4 * n].iter().all(|&b| b == 0x7fc0_0000), "dense_f32 N={n} R={rows} {dt:?} OOB qNaN");
                let em = x.try_gather_matmul_f32(&idx, &w).unwrap().to_vec().unwrap();
                check_close(&fm.to_vec().unwrap(), &em, abs_tol, rel_tol, &format!("dense_f32 N={n} R={rows} {dt:?}"));
            }
        }
    }
}

/// `t1_moe_gguf_q40_qmv_nr4_sg2` (`N >= 2048, K <= 1024`) 0-ULP invariance vs `nr2_sg2` (`N < 2048`),
/// odd-N tail (`N = 2051`), Gemma 4 `down_exps` shape (`N = 2816, K = 704`), expert bias (`aux = 1`),
/// `e >= P.e` canonical quiet NaN, `use_moe_q40_il` silent fallbacks, and exhaustive all-256-byte
/// `fma` hi-nibble unpack verification.
#[test]
fn t1_moe_q40_qmv_nr4_sg2_zero_ulp_vs_nr2_bias_qnan_and_fallbacks() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = PROFILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x4042_2816);

    // Exhaustive all-256-byte Q4_0 nibble verification with independent per-byte GPU outputs:
    // 256 rows of K = 32 (one 18-byte Q4_0 block per row, scale d = 1.0 = 0x3c00).
    // In `reference::gguf::pack16_q4`, `q[0]` byte 0 packs `(qs[0] & 0x0f) | ((qs[1] & 0x0f) << 4)`
    // (elements 0 and 1). Setting `qs[0] = (b & 0x0f) | 0x80`, `qs[1] = (b >> 4) | 0x80`, and
    // `qs[2..16] = 0x88` places exact byte `b` (`0x00..=0xff`) in `q[0]` byte 0 while every other
    // nibble in the block is `8` (`q - 8 == 0.0`).
    {
        let mut raw = Vec::with_capacity(256 * 18);
        for b in 0u8..=255 {
            raw.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
            raw.push((b & 0x0f) | 0x80); // elem 0 = lo nibble, elem 16 = 8 (zero)
            raw.push((b >> 4) | 0x80); // elem 1 = hi nibble, elem 17 = 8 (zero)
            raw.extend_from_slice(&[0x88u8; 14]); // elems 2..16, 18..32 = 8 (zero)
        }
        // Confirm every repacked row `b` actually presents byte `b` in `q[0]` byte 0.
        let repacked = reference::gguf::repack(GgufFormat::Q4_0, &raw, 256, 32).unwrap();
        for b in 0..256usize {
            assert_eq!(repacked.qs[b * 5 + 1] & 0xff, b as u32, "repacked row {b} q[0] byte 0");
        }
        let w_dense = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[256, 32], Device::Gpu).unwrap();
        let w_moe = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[1, 256, 32], Device::Gpu).unwrap();
        let idx = Array::from_indices(&[0u32], &[1, 1], Device::Gpu).unwrap();

        // (a) Isolated high-nibble activation: x[1] = 1.0, all others 0.0.
        // Row `b` isolates `fma(float(b & 0xf0), 0.0625f, -8.0f) == float((b >> 4) - 8)` across
        // every low-nibble interference pattern `0..16`, with exact `+0.0f` (`0x0000_0000`) at `h = 8`.
        let mut xv_hi = [0.0f32; 32];
        xv_hi[1] = 1.0;
        let x1_hi = Array::from_slice(&xv_hi, &[1, 32], Device::Gpu).unwrap();
        let x3_hi = Array::from_slice(&xv_hi, &[1, 1, 32], Device::Gpu).unwrap();
        let want_hi = x1_hi.try_gguf_matmul(&w_dense).unwrap().to_bits().unwrap();
        let got_dense_hi = x1_hi.try_fast_gguf_matmul(&w_dense).unwrap().to_bits().unwrap();
        let got_moe_hi = x3_hi.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap().to_bits().unwrap();
        assert_eq!(want_hi.len(), 256);
        assert_eq!(got_dense_hi.len(), 256);
        assert_eq!(got_moe_hi.len(), 256);
        let mut inverted_hi = Vec::with_capacity(256);
        for b in 0..256usize {
            let h = (b >> 4) as i32;
            let expected_bits = ((h - 8) as f32).to_bits();
            let inverted_bits = ((7 - h) as f32).to_bits();
            inverted_hi.push(inverted_bits);
            assert_eq!(want_hi[b], expected_bits, "T2 exact hi-nibble row 0x{b:02x}");
            assert_eq!(got_dense_hi[b], expected_bits, "dense t1_q40_row_dot hi-nibble 0-ULP row 0x{b:02x}");
            assert_eq!(got_moe_hi[b], expected_bits, "MoE t1_q40_row_dot hi-nibble 0-ULP row 0x{b:02x}");
            assert_ne!(got_dense_hi[b], inverted_bits, "inverted 7-h mutant must diverge on row 0x{b:02x}");
            assert_ne!(got_moe_hi[b], inverted_bits, "inverted 7-h mutant must diverge on row 0x{b:02x}");
        }
        assert_ne!(got_dense_hi, inverted_hi, "non-equivalent 7-h permutation must differ on dense");
        assert_ne!(got_moe_hi, inverted_hi, "non-equivalent 7-h permutation must differ on MoE");

        // (b) Injective combined `(lo, hi)` activation: `x[0] = 0.0625, x[1] = 1.0`, mapping all
        // 256 bytes to 256 strictly distinct exact f32 bit patterns in both kernels.
        let mut xv_both = [0.0f32; 32];
        xv_both[0] = 0.0625;
        xv_both[1] = 1.0;
        let x1_both = Array::from_slice(&xv_both, &[1, 32], Device::Gpu).unwrap();
        let x3_both = Array::from_slice(&xv_both, &[1, 1, 32], Device::Gpu).unwrap();
        let want_both = x1_both.try_gguf_matmul(&w_dense).unwrap().to_bits().unwrap();
        let got_dense_both = x1_both.try_fast_gguf_matmul(&w_dense).unwrap().to_bits().unwrap();
        let got_moe_both = x3_both.try_fast_gather_gguf_matmul(&idx, &w_moe).unwrap().to_bits().unwrap();
        for b in 0..256usize {
            let expected = (((b >> 4) as i32 - 8) as f32 + ((b & 0x0f) as i32 - 8) as f32 * 0.0625).to_bits();
            assert_eq!(want_both[b], expected, "T2 exact lo+hi row 0x{b:02x}");
            assert_eq!(got_dense_both[b], expected, "dense t1_q40_row_dot lo+hi 0-ULP row 0x{b:02x}");
            assert_eq!(got_moe_both[b], expected, "MoE t1_q40_row_dot lo+hi 0-ULP row 0x{b:02x}");
        }
        let mut unique = got_dense_both.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 256, "all 256 byte patterns must map to 256 distinct bit outputs");
    }

    // 0-ULP schedule invariance: nr2_sg2 (N=37) vs nr4_sg2 (N=2051 odd tail, K=704 <= 1024; and N=2816, K=704)
    for &(n_large, k) in &[(2051usize, 96usize), (2816, 704)] {
        let (e, n_small) = (3usize, 37usize);
        let row_bytes = (k / 32) * 18;
        let raw_small = random_q40(&mut rng, e * n_small * (k / 32));
        let mut raw_large = random_q40(&mut rng, e * n_large * (k / 32));
        for exp in 0..e {
            let src = &raw_small[exp * n_small * row_bytes..(exp + 1) * n_small * row_bytes];
            let dst = &mut raw_large[exp * n_large * row_bytes..exp * n_large * row_bytes + n_small * row_bytes];
            dst.copy_from_slice(src);
        }
        let w_small = GgufWeight::from_blocks(&raw_small, GgufFormat::Q4_0, &[e, n_small, k], Device::Gpu).unwrap();
        let w_large = GgufWeight::from_blocks(&raw_large, GgufFormat::Q4_0, &[e, n_large, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..2 * k).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let ok_idx = Array::from_indices(&[2u32, 0], &[1, 2], Device::Gpu).unwrap();
        let bad_idx = Array::from_indices(&[1u32, e as u32], &[1, 2], Device::Gpu).unwrap();
        let bv_small: Vec<f32> = (0..e * n_small).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let mut bv_large = vec![0.0f32; e * n_large];
        for exp in 0..e {
            bv_large[exp * n_large..exp * n_large + n_small]
                .copy_from_slice(&bv_small[exp * n_small..(exp + 1) * n_small]);
        }
        let bias_small = Array::from_slice(&bv_small, &[e, n_small], Device::Gpu).unwrap();
        let bias_large = Array::from_slice(&bv_large, &[e, n_large], Device::Gpu).unwrap();

        for (dt, qnan_bits) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
            let x = Array::from_slice(&xv, &[1, 2, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let y_s = x.try_fast_gather_gguf_matmul(&ok_idx, &w_small).unwrap().to_bits().unwrap();
            set_kernel_profile(true);
            let _ = kernel_profile();
            let y_l = x.try_fast_gather_gguf_matmul(&ok_idx, &w_large).unwrap().to_bits().unwrap();
            let prof = kernel_profile();
            set_kernel_profile(false);
            assert_eq!(
                prof.iter().filter(|(l, _, _)| l == "t1_moe_gguf_q40_qmv").map(|(_, c, _)| *c).sum::<usize>(),
                1,
                "expected t1_moe_gguf_q40_qmv ({n_large},{k}) {dt:?}"
            );
            let yb_s = x.try_fast_gather_gguf_matmul_bias(&ok_idx, &w_small, &bias_small).unwrap().to_bits().unwrap();
            let yb_l = x.try_fast_gather_gguf_matmul_bias(&ok_idx, &w_large, &bias_large).unwrap().to_bits().unwrap();
            for slot in 0..2 {
                assert_eq!(
                    y_s[slot * n_small..(slot + 1) * n_small],
                    y_l[slot * n_large..slot * n_large + n_small],
                    "({n_large},{k}) {dt:?} slot {slot}: nr4_sg2 vs nr2_sg2 must be 0-ULP identical"
                );
                assert_eq!(
                    yb_s[slot * n_small..(slot + 1) * n_small],
                    yb_l[slot * n_large..slot * n_large + n_small],
                    "({n_large},{k}) {dt:?} slot {slot}: bias nr4_sg2 vs nr2_sg2 must be 0-ULP identical"
                );
            }
            let y_bad = x.try_fast_gather_gguf_matmul(&bad_idx, &w_large).unwrap().to_bits().unwrap();
            assert!(y_bad[..n_large].iter().all(|&b| b != qnan_bits), "{dt:?} row 0 finite");
            assert!(y_bad[n_large..].iter().all(|&b| b == qnan_bits), "{dt:?} nr4_sg2 OOB canonical qNaN");
        }
    }

    // Silent fallback when `x_off % 4 != 0` (ineligible for `use_moe_q40_il`)
    let (e, n, k) = (3usize, 64usize, 64usize);
    let w = GgufWeight::from_blocks(&random_q40(&mut rng, e * n * (k / 32)), GgufFormat::Q4_0, &[e, n, k], Device::Gpu).unwrap();
    let xp: Vec<f32> = (0..2 * (k + 1)).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let x_unaligned = Array::from_slice(&xp, &[1, 2, k + 1], Device::Gpu).unwrap().try_slice(2, 1, k + 1).unwrap();
    let idx = Array::from_indices(&[0u32, 2], &[1, 2], Device::Gpu).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let got = x_unaligned.try_fast_gather_gguf_matmul(&idx, &w).unwrap().to_vec().unwrap();
    let prof = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(
        prof.iter().filter(|(l, _, _)| l == "t1_moe_gguf_q40_qmv").map(|(_, c, _)| *c).sum::<usize>(),
        0,
        "unaligned x must silently fall back off t1_moe_gguf_q40_qmv"
    );
    let want = x_unaligned.try_gather_gguf_matmul(&idx, &w).unwrap().to_vec().unwrap();
    check_close(&got, &want, 1e-4, 1e-4, "unaligned Q4_0 MoE fallback");
}

/// Dense `t1_gguf_q40` large-N schedule `(3, 4)` (`N >= 65536`, including odd tail `N = 65539`
/// and odd block count `K = 96`) 0-ULP invariance vs `(2, 2)` for both `qmv` and `qmv_add`,
/// fused == unfused `qmv_add` 0-ULP parity, direct `(4, 4)` vs `(2, 2)` 0-ULP check, and
/// massive-activation non-cancellation guard.
#[test]
fn t1_gguf_q40_large_n_schedule_zero_ulp_vs_nr2_sg2_and_qmv_add() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = reference::rng::Rng::new(0x6553_6040);
    let (n_small, n_large, k) = (37usize, 65_539usize, 96usize); // odd N tail & odd 3-block K
    let row_bytes = (k / 32) * 18;
    let raw_small = random_q40(&mut rng, n_small * (k / 32));
    let mut raw_large = random_q40(&mut rng, n_large * (k / 32));
    raw_large[..n_small * row_bytes].copy_from_slice(&raw_small);

    let w_small = GgufWeight::from_blocks(&raw_small, GgufFormat::Q4_0, &[n_small, k], Device::Gpu).unwrap();
    let w_large = GgufWeight::from_blocks(&raw_large, GgufFormat::Q4_0, &[n_large, k], Device::Gpu).unwrap();

    // Include a massive activation outlier (`1000.0 + delta`) to verify `(q - 8) * x` non-cancellation.
    let mut xv: Vec<f32> = (0..k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    xv[7] = 1000.0;
    xv[41] = -1000.0;
    let rv_small: Vec<f32> = (0..n_small).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let mut rv_large = vec![0.25f32; n_large];
    rv_large[..n_small].copy_from_slice(&rv_small);

    for (dt, tol) in [(Dtype::F32, 1e-4f32), (Dtype::F16, 2e-2), (Dtype::BF16, 2e-2)] {
        let x = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let res_s = Array::from_slice(&rv_small, &[1, n_small], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let res_l = Array::from_slice(&rv_large, &[1, n_large], Device::Gpu).unwrap().try_astype(dt).unwrap();

        let y_s = x.try_fast_gguf_matmul(&w_small).unwrap();
        let y_l = x.try_fast_gguf_matmul(&w_large).unwrap();
        let b_s = y_s.to_bits().unwrap();
        let b_l = y_l.to_bits().unwrap();
        assert_eq!(b_s, b_l[..n_small], "{dt:?}: large-N (3,4) qmv must be 0-ULP identical to (2,2)");

        // Fused `qmv_add` (`t1_gguf_q40_qmv_add_nr3_sg4`) vs `(2, 2)` and vs unfused `fast_matmul + res`
        let ya_s = x.try_fast_gguf_matmul_add(&w_small, &res_s).unwrap().to_bits().unwrap();
        let ya_l = x.try_fast_gguf_matmul_add(&w_large, &res_l).unwrap().to_bits().unwrap();
        let unfused_l = y_l.try_binary(&res_l, BinaryOp::Add).unwrap().to_bits().unwrap();
        assert_eq!(ya_s, ya_l[..n_small], "{dt:?}: large-N (3,4) qmv_add must be 0-ULP identical to (2,2)");
        assert_eq!(ya_l, unfused_l, "{dt:?}: large-N (3,4) fused qmv_add must be 0-ULP identical to unfused");

        // Non-cancellation parity vs T2 Exact on prefix with +-1000.0 activation outliers
        let exact_s = x.try_gguf_matmul(&w_small).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let got_s = y_s.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let scale = reference::check::max_finite_f32(exact_s.iter().map(|v| v.abs())).max(1.0);
        reference::check::assert_max_diff_le(&got_s, &exact_s, tol * scale, &format!("massive-act {dt:?} (scale {scale})"));
    }

    // Direct 0-ULP verification of `(4, 4)` variant vs `(2, 2)` on odd tail N = 37, K = 96.
    let ctx = Context::new().unwrap();
    let planes = reference::gguf::repack(GgufFormat::Q4_0, &raw_small, n_small, k).unwrap();
    let q_buf = ctx.buffer(&planes.qs).unwrap();
    let x_buf = ctx.buffer(&xv).unwrap();
    let o_22 = ctx.empty::<f32>(n_small).unwrap();
    let o_44 = ctx.empty::<f32>(n_small).unwrap();
    let mut pbytes = [0u8; 48];
    pbytes[0..4].copy_from_slice(&1u32.to_ne_bytes());
    pbytes[4..8].copy_from_slice(&(n_small as u32).to_ne_bytes());
    pbytes[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
    pbytes[12..16].copy_from_slice(&1u32.to_ne_bytes());
    pbytes[32..40].copy_from_slice(&1i64.to_ne_bytes());
    for (kname, nr, nsg, out) in [
        ("t1_gguf_q40_qmv_nr2_sg2_f32", 2usize, 2usize, &o_22),
        ("t1_gguf_q40_qmv_nr4_sg4_f32", 4, 4, &o_44),
    ] {
        let pso = ctx.pipeline(kname).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &x_buf, 0);
            enc.set_buffer(1, &q_buf, 0);
            enc.set_buffer(2, &q_buf, 0);
            enc.set_buffer(3, out, 0);
            enc.set_bytes(4, &pbytes);
            enc.dispatch_threadgroups(MTLSize::new(n_small.div_ceil(nr * nsg), 1, 1), MTLSize::x(32 * nsg));
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(
        o_22.to_vec::<u32>(0, n_small).unwrap(),
        o_44.to_vec::<u32>(0, n_small).unwrap(),
        "t1_gguf_q40_qmv_nr4_sg4_f32 must be 0-ULP identical to nr2_sg2"
    );
}
