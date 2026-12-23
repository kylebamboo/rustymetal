//! `Array::try_fast_matmul` with one activation row per batch entry (`M == 1`): the Fast decode matvec
//! (`t1_dense_mv_nc_*` for N-contiguous weights, `t1_dense_mv_kc_*` for narrow K-contiguous ones, f16 / bf16 / f32: the absorbed MLA `W_uk` / `W_uv` shapes) against the exact
//! matvec within an accumulation-order tolerance, including strided activation views (a slice of the
//! query), f16 / bf16 operands with f16 / bf16 / f32 outputs, and shapes that fall back to the exact path.

use reference::rng::Rng;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::{Array, Device, Dtype, Result};

fn rand(r: &mut Rng, shape: &[usize], dt: Dtype, scale: f32) -> Result<Array> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
    Array::from_slice(&v, shape, Device::Gpu)?.try_astype(dt)?.try_contiguous()
}

fn prof_count(prof: &[(String, usize, f64)], prefix: &str) -> usize {
    prof.iter().filter(|(k, _, _)| k.starts_with(prefix)).map(|(_, c, _)| *c).sum()
}

fn check(name: &str, x: &Array, w: &Array, tol: f32, want_kernel: Option<&str>) -> Result<()> {
    set_kernel_profile(true);
    let _ = kernel_profile();
    let fast_arr = x.try_fast_matmul(w)?;
    fast_arr.eval()?;
    let prof = kernel_profile();
    set_kernel_profile(false);
    let want_nc = usize::from(want_kernel == Some("t1_dense_mv_nc"));
    let want_kc = usize::from(want_kernel == Some("t1_dense_mv_kc"));
    assert_eq!(prof_count(&prof, "t1_dense_mv_nc"), want_nc, "{name}: t1_dense_mv_nc dispatch count ({prof:?})");
    assert_eq!(prof_count(&prof, "t1_dense_mv_kc"), want_kc, "{name}: t1_dense_mv_kc dispatch count ({prof:?})");

    let fast = fast_arr.try_astype(Dtype::F32)?.to_vec()?;
    let exact = x.try_matmul(w)?.try_astype(Dtype::F32)?.to_vec()?;
    assert!(!fast.is_empty(), "{name}: empty output");
    reference::check::assert_max_diff_le(&fast, &exact, tol, name);
    Ok(())
}

#[test]
fn fast_decode_matvec_matches_exact_matvec() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(31);
    for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
        let tol = match dt {
            Dtype::F16 => 4e-3,
            Dtype::BF16 => 5e-2,
            _ => 1e-4,
        };
        // GLM-4.7-Flash absorbed shapes, batch = 20 heads
        check("w_uk", &rand(&mut r, &[1, 20, 1, 192], dt, 1.0)?, &rand(&mut r, &[1, 20, 192, 512], dt, 0.05)?, tol, Some("t1_dense_mv_nc"))?;
        check("w_uv", &rand(&mut r, &[1, 20, 1, 512], dt, 1.0)?, &rand(&mut r, &[1, 20, 512, 256], dt, 0.05)?, tol, Some("t1_dense_mv_nc"))?;
        // one batch entry, K not a multiple of the unroll, N = 4 (one vector), N not a multiple of 128
        check("k=37", &rand(&mut r, &[1, 37], dt, 1.0)?, &rand(&mut r, &[37, 52], dt, 0.1)?, tol, Some("t1_dense_mv_nc"))?;
        check("n=4", &rand(&mut r, &[3, 1, 100], dt, 1.0)?, &rand(&mut r, &[3, 100, 4], dt, 0.1)?, tol, Some("t1_dense_mv_nc"))?;
        check("n=300", &rand(&mut r, &[2, 1, 64], dt, 1.0)?, &rand(&mut r, &[2, 64, 300], dt, 0.1)?, tol, Some("t1_dense_mv_nc"))?;
        // activation row is a slice of a wider query (batch stride 256, row length 192), as in the model
        let q = rand(&mut r, &[1, 20, 1, 256], dt, 1.0)?;
        check("sliced q", &q.try_slice(3, 0, 192)?, &rand(&mut r, &[1, 20, 192, 512], dt, 0.05)?, tol, Some("t1_dense_mv_nc"))?;
        // a weight view with an odd offset takes the exact path (vector loads would be misaligned)
        let big = rand(&mut r, &[1, 20, 192 * 512 + 1], dt, 0.05)?;
        let w_odd = big.try_slice(2, 1, 1 + 192 * 512)?.try_reshape(&[1, 20, 192, 512])?;
        check("odd offset", &rand(&mut r, &[1, 20, 1, 192], dt, 1.0)?, &w_odd, tol, None)?;
        // K-contiguous weights (a checkpoint [N, K] Linear viewed transposed): the MoE router shapes use the
        // kc kernel; N over 640 or K not a multiple of 8 keep the exact matvec
        for &(n, k, want) in &[
            (64usize, 2048usize, Some("t1_dense_mv_kc")),
            (128, 2048, Some("t1_dense_mv_kc")),
            (5, 72, Some("t1_dense_mv_kc")),
            (1, 8, Some("t1_dense_mv_kc")),
            (700, 256, None),
            (64, 100, None),
        ] {
            let w = rand(&mut r, &[n, k], dt, 0.05)?;
            check(&format!("router {n}x{k}"), &rand(&mut r, &[1, k], dt, 1.0)?, &w.try_transpose(&[1, 0])?, tol, want)?;
        }
        // batched K-contiguous weights [B, N, K] viewed transposed, and an activation row that is a slice
        // (batch stride 80, offset 8) of a wider tensor: the alignment gates on a_bs, a_off, b_bs, b_off, b_cs
        let wb = rand(&mut r, &[3, 24, 64], dt, 0.1)?;
        check("batched kc", &rand(&mut r, &[3, 1, 64], dt, 1.0)?, &wb.try_transpose(&[0, 2, 1])?, tol, Some("t1_dense_mv_kc"))?;
        let xw = rand(&mut r, &[3, 1, 80], dt, 1.0)?;
        check("batched kc sliced a", &xw.try_slice(2, 8, 72)?, &wb.try_transpose(&[0, 2, 1])?, tol, Some("t1_dense_mv_kc"))?;
        let xo = rand(&mut r, &[3, 1, 71], dt, 1.0)?; // odd offset 7: takes the exact path
        check("batched kc odd a", &xo.try_slice(2, 7, 71)?, &wb.try_transpose(&[0, 2, 1])?, tol, None)?;
        let wp = rand(&mut r, &[2, 24, 72], dt, 0.1)?; // padded rows (b_cs 72, k 64)
        check("kc padded rows", &rand(&mut r, &[2, 1, 64], dt, 1.0)?, &wp.try_slice(2, 0, 64)?.try_transpose(&[0, 2, 1])?, tol, Some("t1_dense_mv_kc"))?;
        // N not a multiple of 4 takes the exact path
        check("n=10", &rand(&mut r, &[2, 1, 64], dt, 1.0)?, &rand(&mut r, &[2, 64, 10], dt, 0.1)?, tol, None)?;
    }
    // f32 output of f16 operands
    let x = rand(&mut r, &[1, 20, 1, 192], Dtype::F16, 1.0)?;
    let w = rand(&mut r, &[1, 20, 192, 512], Dtype::F16, 0.05)?;
    set_kernel_profile(true);
    let _ = kernel_profile();
    let fast_arr = x.try_fast_matmul_f32(&w)?;
    fast_arr.eval()?;
    let prof = kernel_profile();
    set_kernel_profile(false);
    assert_eq!(prof_count(&prof, "t1_dense_mv_nc"), 1, "f16 -> f32 should dispatch t1_dense_mv_nc ({prof:?})");
    let fast = fast_arr.to_vec()?;
    let exact = x.try_matmul_f32(&w)?.to_vec()?;
    reference::check::assert_max_diff_le(&fast, &exact, 1e-4, "f16 -> f32");
    Ok(())
}
