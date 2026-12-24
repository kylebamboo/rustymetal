//! T1 (Fast) MLA decode attention (`tq == 1` split-K) against the T2 exact kernel on synthetic
//! data: key counts 1, 63, 64, 2k, 8k and 32k, odd head counts, a non-vectorizable rope width, batches, non-causal and offset-limited causal masks, and
//! `f32` / `f16` / `bf16` operands. The Fast tier reorders reductions, so the comparison is a tolerance
//! (the exact tier is the reference), and every output must be finite.

use reference::rng::Rng;
use rustymetal::{Array, Device, Dtype, Result};

struct Case {
    b: usize,
    h: usize,
    tk: usize,
    dk: usize,
    dv: usize,
    offset: usize,
    causal: bool,
    q_dt: Dtype,
    kv_dt: Dtype,
    tol: f32,
    /// Half-width of the uniform query values.
    amp: f32,
    /// Half-width of the uniform latent values (the tolerance scales with it above 0.35).
    kv_amp: f32,
}

const KV: f32 = 0.35;

fn run(c: &Case, seed: u64) -> Result<()> {
    let mut r = Rng::new(seed);
    let qv: Vec<f32> = (0..c.b * c.h * c.dk).map(|_| r.uniform(-c.amp, c.amp)).collect();
    let kv: Vec<f32> = (0..c.b * c.tk * c.dk).map(|_| r.uniform(-c.kv_amp, c.kv_amp)).collect();
    let scale = 1.0 / (c.dk as f32).sqrt();
    let q = Array::from_slice(&qv, &[c.b, c.h, 1, c.dk], Device::Gpu)?.try_astype(c.q_dt)?;
    let z = Array::from_slice(&kv, &[c.b, 1, c.tk, c.dk], Device::Gpu)?.try_astype(c.kv_dt)?;
    let fast = q.try_fast_mla_attention(&z, c.dv, scale, c.offset, c.causal)?.try_astype(Dtype::F32)?.to_vec()?;
    let exact = q.try_mla_attention(&z, c.dv, scale, c.offset, c.causal)?.try_astype(Dtype::F32)?.to_vec()?;
    assert_eq!(fast.len(), c.b * c.h * c.dv);
    reference::check::assert_max_diff_le(
        &fast,
        &exact,
        c.tol * (c.kv_amp / KV).max(1.0),
        &format!(
            "fast vs exact b={} h={} tk={} dk={} dv={} offset={} causal={} {:?}/{:?}",
            c.b, c.h, c.tk, c.dk, c.dv, c.offset, c.causal, c.q_dt, c.kv_dt
        ),
    );
    Ok(())
}

#[test]
fn fast_mla_decode_matches_exact_across_key_counts() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (i, &tk) in [1usize, 63, 64, 2048, 8192, 32768].iter().enumerate() {
        // GLM-4.7-Flash and Mistral Small 4 head / latent widths (f32 q, f16 latent)
        for &(h, dk, dv) in &[(20usize, 576usize, 512usize), (32, 320, 256)] {
            run(&Case { b: 1, h, tk, dk, dv, offset: tk - 1, causal: true, q_dt: Dtype::F32, kv_dt: Dtype::F16, tol: 1e-3, amp: 0.35, kv_amp: KV }, 100 + i as u64)?;
        }
    }
    Ok(())
}

#[test]
fn fast_mla_decode_matches_exact_across_shapes_and_dtypes() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases = [
        // an odd head count, batch 2
        Case { b: 2, h: 6, tk: 300, dk: 576, dv: 512, offset: 299, causal: true, q_dt: Dtype::F32, kv_dt: Dtype::F32, tol: 1e-4, amp: 0.35, kv_amp: KV },
        // a single head, non-causal
        Case { b: 1, h: 1, tk: 130, dk: 576, dv: 512, offset: 0, causal: false, q_dt: Dtype::F32, kv_dt: Dtype::BF16, tol: 1e-3, amp: 0.35, kv_amp: KV },
        // causal with fewer visible keys than the cache holds
        Case { b: 1, h: 5, tk: 1000, dk: 576, dv: 512, offset: 417, causal: true, q_dt: Dtype::F16, kv_dt: Dtype::F16, tol: 2e-3, amp: 0.35, kv_amp: KV },
        // rope tail of 32 (not the 16 vec4 fast shape) and a narrow value width
        Case { b: 1, h: 7, tk: 211, dk: 96, dv: 64, offset: 210, causal: true, q_dt: Dtype::F32, kv_dt: Dtype::F32, tol: 1e-4, amp: 0.35, kv_amp: KV },
        Case { b: 1, h: 4, tk: 97, dk: 192, dv: 128, offset: 96, causal: true, q_dt: Dtype::BF16, kv_dt: Dtype::BF16, tol: 2e-2, amp: 0.35, kv_amp: KV },
        // many splits, non-causal (8k keys: 128 splits of 64 keys)
        Case { b: 1, h: 20, tk: 8192, dk: 576, dv: 512, offset: 0, causal: false, q_dt: Dtype::F32, kv_dt: Dtype::F16, tol: 1e-3, amp: 0.35, kv_amp: KV },
        // few visible keys (offset 50) of 6400 cached: about 100 splits of which almost all are empty
        Case { b: 1, h: 20, tk: 6400, dk: 576, dv: 512, offset: 50, causal: true, q_dt: Dtype::F32, kv_dt: Dtype::F16, tol: 1e-3, amp: 0.35, kv_amp: KV },
        // latent width that is not a multiple of 4 takes the scalar kernel
        Case { b: 1, h: 4, tk: 97, dk: 70, dv: 64, offset: 96, causal: true, q_dt: Dtype::F32, kv_dt: Dtype::F32, tol: 1e-4, amp: 0.35, kv_amp: KV },
    ];
    for (i, c) in cases.iter().enumerate() {
        run(c, 200 + i as u64)?;
    }
    Ok(())
}

/// The `simdgroup_matrix` decode kernel (`dk`, `dv` multiples of 64, f16 / bf16 latent): odd head counts (the last
/// 8-head group is partial), key counts that are not multiples of the 8-key tile or the 32-key block, a single key,
/// a batch, narrow and wide slices, and queries large enough that the running maximum moves between blocks.
/// Rerun one test of this binary in a child process with the matrix kernel's key threshold at 1 (the threshold is read
/// once per process), and fail if the child ran no test.
fn respawn(name: &str) -> Result<()> {
    let exe = std::env::current_exe().map_err(|e| rustymetal::Error::Unsupported(e.to_string()))?;
    let exact_name = format!("mla_decode_splitk::{name}");
    let out = std::process::Command::new(exe)
        .args(["--exact", &exact_name, "--nocapture"])
        .env("RUSTYMETAL_MLA_MM_MIN_KEYS", "1")
        .output()
        .map_err(|e| rustymetal::Error::Unsupported(e.to_string()))?;
    let (so, se) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{so}{se}");
    assert!(so.contains("1 passed"), "the child ran no test:\n{so}{se}");
    Ok(())
}

#[test]
fn fast_mla_decode_matrix_kernel_matches_exact_across_shapes() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use Dtype::{BF16, F16, F32};
    // The kernel is only chosen from 4096 visible keys on: rerun this test with the threshold at 1 so the short
    // shapes below run it too (the threshold is read once per process).
    if std::env::var_os("RUSTYMETAL_MLA_MM_MIN_KEYS").is_none() {
        return respawn("fast_mla_decode_matrix_kernel_matches_exact_across_shapes");
    }
    let c = |b, h, tk, dk, dv, offset, causal, q_dt, kv_dt, tol, amp| Case { b, h, tk, dk, dv, offset, causal, q_dt, kv_dt, tol, amp, kv_amp: KV };
    let cases = [
        c(1, 20, 1, 576, 512, 0, true, F32, F16, 1e-5, 0.35),
        c(1, 1, 7, 576, 512, 6, true, F32, F16, 1e-4, 0.35),
        c(1, 9, 33, 576, 512, 32, true, F16, F16, 3e-4, 0.35),
        c(1, 17, 65, 576, 512, 64, true, F32, BF16, 1e-4, 0.35),
        c(2, 20, 100, 576, 512, 99, true, BF16, BF16, 4e-3, 0.35),
        c(1, 20, 2051, 576, 512, 0, false, F32, F16, 5e-5, 0.35),
        c(1, 20, 4099, 576, 512, 2500, true, F16, F16, 2e-4, 0.35),
        c(1, 5, 300, 64, 64, 299, true, F32, F16, 1e-4, 0.35),
        c(1, 9, 65, 128, 64, 64, true, F32, F16, 1e-4, 0.35),
        c(1, 12, 1000, 576, 448, 999, true, F32, F16, 5e-5, 0.35),
        c(3, 32, 777, 320, 256, 700, true, F32, F16, 5e-5, 0.35),
        // large queries: scores spread over several units and the running maximum changes between blocks
        c(1, 20, 4096, 576, 512, 4095, true, F32, F16, 1e-4, 2.0),
        c(1, 32, 3000, 320, 256, 2999, true, F32, F16, 1e-4, 2.0),
        c(1, 20, 4096, 576, 512, 4095, true, F32, F16, 1e-4, 10.0),
        c(1, 20, 4096, 576, 512, 4095, true, F32, F16, 1e-4, 30.0),
        // 40000 keys: 125 of the 128 allowed splits hold keys and three trailing splits are empty
        c(1, 20, 40000, 576, 512, 39999, true, F32, F16, 1e-4, 0.35),
        // padded head rows (17 -> 24, 20 -> 24) must not touch the neighbouring batch element's rows
        c(3, 17, 700, 576, 512, 699, true, F32, F16, 1e-4, 2.0),
        c(3, 20, 4100, 576, 512, 4099, true, BF16, BF16, 4e-3, 2.0),
        // one simdgroup (dk = 64), causal, several splits
        c(2, 9, 4100, 64, 64, 4099, true, F32, F16, 1e-4, 2.0),
        // the scratch cap forces head groups over a batch: 4200 keys, 17 splits, 36 MB in one go
        c(8, 128, 4200, 576, 512, 4199, true, F32, F16, 1e-4, 0.35),
        c(8, 128, 4200, 576, 512, 4199, true, BF16, BF16, 4e-3, 0.35),
    ];
    for (i, case) in cases.iter().enumerate() {
        run(case, 300 + i as u64)?;
    }
    Ok(())
}

/// Latents far from the 0.35 of the other tests. bf16 reaches 3e38 but half stops at 65504 (and flushes below 6e-8),
/// so a bf16 latent narrowed to half before the matrix products turns into inf / NaN, and 0 * inf then poisons even
/// the masked keys; f16 values near its limit must survive the products as well. The queries are scaled down so the
/// scores stay moderate and the softmax does not collapse onto one key.
#[test]
fn fast_mla_decode_matrix_kernel_handles_large_and_tiny_latents() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use Dtype::{BF16, F16, F32};
    if std::env::var_os("RUSTYMETAL_MLA_MM_MIN_KEYS").is_none() {
        return respawn("fast_mla_decode_matrix_kernel_handles_large_and_tiny_latents");
    }
    let big = |b, h, tk, offset, q_dt, kv_dt, tol, amp, kv_amp| Case { b, h, tk, dk: 576, dv: 512, offset, causal: true, q_dt, kv_dt, tol, amp, kv_amp };
    let cases = [
        // bf16 beyond the half range (the masked keys, past offset 600, hold such values too)
        big(1, 20, 900, 600, F32, BF16, 1e-4, 1.0e-5, 3.0e5),
        big(2, 9, 4200, 4199, BF16, BF16, 4e-3, 1.0e-5, 3.0e5),
        // bf16 below the half range: all values about 1e-9, scores vanish, output is the mean of tiny values
        big(1, 20, 900, 899, F32, BF16, 1e-4, 1.0, 1.0e-9),
        // f16 within a factor 1.1 of its limit
        big(1, 20, 900, 899, F32, F16, 1e-4, 1.0e-5, 6.0e4),
        big(1, 20, 4200, 4199, F16, F16, 2e-3, 1.0e-5, 6.0e4),
    ];
    for (i, case) in cases.iter().enumerate() {
        run(case, 500 + i as u64)?;
    }
    Ok(())
}

#[test]
fn fast_mla_decode_splitk_propagates_nan_and_preserves_causal_control() -> Result<()> {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const CANONICAL_F32_QNAN: u32 = 0x7fc0_0000;
    let (b, h, tk, dv) = (1usize, 1usize, 128usize, 64usize);

    // Cover both vectorized (`dk = 64`, multiple of 4) and scalar (`dk = 70`) Split-K loop bodies.
    for (ci, dk) in [64usize, 70usize].into_iter().enumerate() {
        let mut r = Rng::new(700 + ci as u64);
        let qv: Vec<f32> = (0..b * h * dk).map(|_| r.uniform(-0.35, 0.35)).collect();
        let kv_base: Vec<f32> = (0..b * tk * dk).map(|_| r.uniform(-0.35, 0.35)).collect();
        let scale = 1.0 / (dk as f32).sqrt();
        let q = Array::from_slice(&qv, &[b, h, 1, dk], Device::Gpu)?;

        // 1. Poison split 0 (`kv_lat[0, 0, 0, 0] = NaN`) and split 1 (`kv_lat[0, 0, 64, 0] = NaN`):
        //    every output element must be canonical F32 qNaN (matching T2 exact).
        for poison_k in [0usize, 64usize] {
            let mut kv = kv_base.clone();
            kv[poison_k * dk] = f32::NAN;
            let z = Array::from_slice(&kv, &[b, 1, tk, dk], Device::Gpu)?;
            let fast_bits = q.try_fast_mla_attention(&z, dv, scale, tk - 1, true)?.to_bits()?;
            let exact_bits = q.try_mla_attention(&z, dv, scale, tk - 1, true)?.to_bits()?;
            assert_eq!(fast_bits.len(), dv, "dk={dk} poison_k={poison_k}: unexpected output length");
            assert_eq!(exact_bits.len(), dv);
            for (i, (&fb, &eb)) in fast_bits.iter().zip(&exact_bits).enumerate() {
                assert_eq!(
                    fb, CANONICAL_F32_QNAN,
                    "dk={dk} poison_k={poison_k} out[{i}]: got {fb:#010x}, expected canonical qNaN {CANONICAL_F32_QNAN:#010x}"
                );
                assert_eq!(eb, CANONICAL_F32_QNAN, "dk={dk} poison_k={poison_k} exact[{i}] not canonical qNaN");
            }
        }

        // 2. Finite control: NaN strictly beyond causal bound (`offset = 63`, `NaN` at `k = 64`)
        //    must not poison the output and must match T2 within the F32/F32 split-K bound.
        let mut kv_ctrl = kv_base;
        kv_ctrl[64 * dk] = f32::NAN;
        let z_ctrl = Array::from_slice(&kv_ctrl, &[b, 1, tk, dk], Device::Gpu)?;
        let fast = q.try_fast_mla_attention(&z_ctrl, dv, scale, 63, true)?.to_vec()?;
        let exact = q.try_mla_attention(&z_ctrl, dv, scale, 63, true)?.to_vec()?;
        assert_eq!(fast.len(), dv);
        reference::check::assert_max_diff_le(
            &fast,
            &exact,
            1e-4,
            &format!("dk={dk} causal control fast vs exact"),
        );
    }

    // 3. RoPE-tail NaN (`col = dv`, enters only `d`/`dot_v` and never `o4`/`o_sg`, followed by finite keys)
    //    on both vec4 `full_dv && rope16` (`dk = 576, dv = 512`) and scalar (`dk = 70, dv = 64`), using a
    //    negative minimal-payload NaN (`0xff80_0001`) to exercise `nan_max > 0x7f800000u`.
    for (ci, (dk, dv_case)) in [(576usize, 512usize), (70usize, 64usize)].into_iter().enumerate() {
        let mut r = Rng::new(720 + ci as u64);
        let qv: Vec<f32> = (0..b * h * dk).map(|_| r.uniform(-0.35, 0.35)).collect();
        let mut kv: Vec<f32> = (0..b * tk * dk).map(|_| r.uniform(-0.35, 0.35)).collect();
        kv[dv_case] = f32::from_bits(0xff80_0001);
        let scale = 1.0 / (dk as f32).sqrt();
        let q = Array::from_slice(&qv, &[b, h, 1, dk], Device::Gpu)?;
        let z = Array::from_slice(&kv, &[b, 1, tk, dk], Device::Gpu)?;
        let fast_bits = q.try_fast_mla_attention(&z, dv_case, scale, tk - 1, true)?.to_bits()?;
        let exact_bits = q.try_mla_attention(&z, dv_case, scale, tk - 1, true)?.to_bits()?;
        assert_eq!(fast_bits.len(), dv_case);
        assert_eq!(fast_bits, exact_bits, "dk={dk} dv={dv_case}: RoPE-tail NaN fast != exact");
        assert!(
            fast_bits.iter().all(|&bits| bits == CANONICAL_F32_QNAN),
            "dk={dk} dv={dv_case}: expected canonical F32 qNaN {CANONICAL_F32_QNAN:#010x}"
        );
    }

    // 4. Also verify canonical dtype qNaN bits for F16 (`0x7e00`) and BF16 (`0x7fc0`) via `t1_store_exact<QT>`
    //    across both vec4 (`dk = 64`) and scalar (`dk = 70`) loop bodies.
    for dk in [64usize, 70usize] {
        for (dt, canon_nan) in [(Dtype::F16, 0x7e00u32), (Dtype::BF16, 0x7fc0u32)] {
            let mut r = Rng::new(750 + dk as u64 + canon_nan as u64);
            let qv: Vec<f32> = (0..b * h * dk).map(|_| r.uniform(-0.35, 0.35)).collect();
            let mut kv: Vec<f32> = (0..b * tk * dk).map(|_| r.uniform(-0.35, 0.35)).collect();
            kv[0] = f32::NAN;
            let scale = 1.0 / (dk as f32).sqrt();
            let q = Array::from_slice(&qv, &[b, h, 1, dk], Device::Gpu)?.try_astype(dt)?;
            let z = Array::from_slice(&kv, &[b, 1, tk, dk], Device::Gpu)?.try_astype(dt)?;
            let fast_bits = q.try_fast_mla_attention(&z, dv, scale, tk - 1, true)?.to_bits()?;
            let exact_bits = q.try_mla_attention(&z, dv, scale, tk - 1, true)?.to_bits()?;
            assert_eq!(fast_bits.len(), dv);
            assert_eq!(fast_bits, exact_bits, "dk={dk} {dt:?}: fast split-K NaN bits != T2 exact");
            assert!(
                fast_bits.iter().all(|&bits| bits == canon_nan),
                "dk={dk} {dt:?}: expected canonical qNaN {canon_nan:#06x}, got {:?}",
                &fast_bits[..fast_bits.len().min(4)]
            );
        }
    }
    Ok(())
}
