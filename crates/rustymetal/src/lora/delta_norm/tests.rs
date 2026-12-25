use super::*;
use crate::Device;

fn dense_norms(a: &Array, b: &Array, scale: f32) -> Result<Array> {
    let dense = b
        .try_matmul(a)?
        .try_binary(&Array::scalar(scale, a.device())?, BinaryOp::Mul)?;
    dense
        .try_binary(&dense, BinaryOp::Mul)?
        .try_sum_axes(&[-2, -1], false)?
        .try_sqrt()
}

fn close(actual: f32, expected: f32) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!(
        (actual - expected).abs() <= 1e-5 * expected.abs(),
        "{actual} vs {expected}"
    );
}

#[test]
fn lora_trace_gram_matches_dense_for_both_scales_and_zero_b() -> Result<()> {
    let a = [
        0.5, -0.125, 0.625, 0.25, 0.75, -0.375, -0.5, 0.25, 0.125, 0.5, 0.625, -0.75,
    ];
    let b = [0.25, 0.125, -0.5, 0.375, 0.75, -0.25, 0.625, -0.75];
    for (ashape, bshape) in [(&[2, 3][..], &[2, 2][..]), (&[2, 2, 3][..], &[2, 2, 2][..])] {
        let a = Array::from_slice(&a[..ashape.iter().product()], ashape, Device::Cpu)?;
        let b = Array::from_slice(&b[..bshape.iter().product()], bshape, Device::Cpu)?;
        let zero_b = Array::from_slice(&vec![0.0; b.size()], bshape, Device::Cpu)?;
        for scale in [5.0 / 2.0, 5.0 / 2.0_f32.sqrt()] {
            let FastNorm { frob, rms, .. } =
                fast_norm(&mut a.clone(), &mut b.clone(), scale, None)?;
            let reference = dense_norms(&a, &b, scale)?.to_vec()?;
            for ((frob, rms), &expected) in frob
                .to_vec()?
                .into_iter()
                .zip(rms.to_vec()?)
                .zip(&reference)
            {
                close(frob, expected);
                close(rms, expected / 2.0_f32.sqrt());
            }
            let FastNorm { frob, rms, .. } =
                fast_norm(&mut a.clone(), &mut zero_b.clone(), scale, None)?;
            assert_eq!(frob.to_bits()?, vec![0; reference.len()]);
            assert_eq!(rms.to_bits()?, vec![0; reference.len()]);
        }
    }
    Ok(())
}

#[test]
fn lora_clamp_scales_each_expert_and_normalizes_wide_outputs() -> Result<()> {
    let device = Device::Cpu;
    let tau = 0.15;
    let mut a = Array::from_slice(&[1.0, 2.0], &[2, 1, 1], device)?;
    let mut b = Array::from_slice(&[2.0, 1.0, 0.01, -0.02], &[2, 2, 1], device)?;

    let factor_values = (a.to_bits()?, b.to_bits()?);
    let FastNorm {
        frob: absolute,
        clamped: count,
        ..
    } = fast_norm(
        &mut a,
        &mut b,
        1.0,
        Some(DeltaNormClamp::new(tau, DeltaNormMode::Abs)?),
    )?;
    assert_eq!(count.to_vec()?, [1.0, 0.0]);
    let post = dense_norms(&a, &b, 1.0)?.to_vec()?;
    close(post[0], tau);
    close(post[1], absolute.to_vec()?[1]);
    assert_eq!(a.to_bits()?[1], factor_values.0[1]);
    assert_eq!(&b.to_bits()?[2..], &factor_values.1[2..]);

    for out in [2, 8] {
        let mut a = Array::from_slice(&[1.0], &[1, 1], device)?;
        let mut b = Array::from_slice(&vec![0.5; out], &[out, 1], device)?;
        let count = fast_norm(
            &mut a,
            &mut b,
            1.0,
            Some(DeltaNormClamp::new(tau, DeltaNormMode::Rms)?),
        )?
        .clamped;
        assert_eq!(count.to_vec()?, [1.0]);
        close(
            dense_norms(&a, &b, 1.0)?.to_vec()?[0],
            tau * (out as f32).sqrt(),
        );
    }
    Ok(())
}
fn resolve_pair(
    a: &mut Array,
    b: &mut Array,
    scale: f32,
    clamp: Option<DeltaNormClamp>,
) -> Result<(f32, f32, usize)> {
    let fast = fast_norm(a, b, scale, clamp)?;
    let fallback = Fallback {
        mask: fast.fallback.clone(),
        scale,
        param_index: 0,
    };
    let flat = |x: &Array| x.try_reshape(&[x.size()]);
    let roots = [
        flat(&fast.frob)?.try_max(0)?,
        flat(&fast.rms)?.try_max(0)?,
        flat(&fast.clamped)?.try_sum(0)?,
        flat(&fast.fallback)?.try_sum(0)?,
    ];
    let summary = DeltaNormSummary {
        roots,
        fallbacks: vec![fallback],
        clamp,
    };
    let mut params = [a.clone(), b.clone()];
    crate::eval(&summary.roots().iter().collect::<Vec<_>>())?;
    let stats = summary.resolve(&mut params)?;
    [*a, *b] = params;
    Ok(stats)
}

#[test]
fn lora_trace_gram_range_and_zero_cap_cases() -> Result<()> {
    let p = |n| 2.0_f32.powi(n);
    let scalar = |x| Array::from_slice(&[x], &[1, 1], Device::Cpu);
    let clamp = DeltaNormClamp::new(1e-32, DeltaNormMode::Abs)?;
    let mut a = scalar(p(64))?;
    let mut b = scalar(0.0)?;
    let (frob, rms, count) = resolve_pair(&mut a, &mut b, 1.0, Some(clamp))?;
    assert_eq!((frob.to_bits(), rms.to_bits(), count), (0, 0, 0));
    assert_eq!(a.to_bits()?, [p(64).to_bits()]);
    assert_eq!(b.to_bits()?, [0]);
    let tau = p(-135);
    let subnormal = DeltaNormClamp::new(tau, DeltaNormMode::Abs)?;
    let mut a = scalar(1.0)?;
    let mut b = scalar(1.0)?;
    let (_, _, count) = resolve_pair(&mut a, &mut b, 1.0, Some(subnormal))?;
    assert_eq!(count, 1);
    close(a.to_vec()?[0] * b.to_vec()?[0], tau);
    for (a, b, scale, expected) in [
        (p(64), p(-63), 1.0, 2.0),
        (p(32), p(32), 1.0, p(64)),
        (p(80), p(80), p(-100), p(60)),
        (p(-80), p(-80), p(100), p(-60)),
    ] {
        let (frob, rms, count) = resolve_pair(&mut scalar(a)?, &mut scalar(b)?, scale, None)?;
        assert_eq!(
            (frob.to_bits(), rms.to_bits(), count),
            (expected.to_bits(), expected.to_bits(), 0)
        );
    }
    for (a, b) in [(f32::INFINITY, 0.0), (f32::NAN, 0.0), (p(100), p(100))] {
        let err = resolve_pair(&mut scalar(a)?, &mut scalar(b)?, 1.0, None).unwrap_err();
        assert!(
            err.to_string().contains("non-finite max_lora_frob"),
            "{err}"
        );
    }
    Ok(())
}

#[test]
fn lora_trace_gram_cancellation_clamps_matrix_and_packed_expert() -> Result<()> {
    let delta = 2.0_f32.powi(-13);
    let tau = delta / 2.0;
    let clamp = DeltaNormClamp::new(tau, DeltaNormMode::Abs)?;
    for (ashape, bshape) in [(&[2, 1][..], &[1, 2][..]), (&[2, 2, 1][..], &[2, 1, 2][..])] {
        let mut a = Array::from_slice(
            &[1.0, 1.0, 1.0, -0.0][..ashape.iter().product()],
            ashape,
            Device::Cpu,
        )?;
        let mut b = Array::from_slice(
            &[1.0, -1.0 + delta, tau / 2.0, 0.0][..bshape.iter().product()],
            bshape,
            Device::Cpu,
        )?;
        let before = (a.to_bits()?, b.to_bits()?);
        let (raw, _, count) = resolve_pair(&mut a, &mut b, 1.0, None)?;
        assert_eq!((raw.to_bits(), count), (delta.to_bits(), 0));
        assert_eq!((a.to_bits()?, b.to_bits()?), before);
        let (frob, rms, count) = resolve_pair(&mut a, &mut b, 1.0, Some(clamp))?;
        assert_eq!(
            (frob.to_bits(), rms.to_bits(), count),
            (delta.to_bits(), delta.to_bits(), 1)
        );
        let (av, bv) = (a.to_vec()?, b.to_vec()?);
        // Dense scalar oracle accumulates stored products in F64 to isolate
        // clamp accuracy from another cancellation in a rounded F32 dot.
        let post = f64::from(av[0]) * f64::from(bv[0]) + f64::from(av[1]) * f64::from(bv[1]);
        assert!(post.abs() <= f64::from(tau), "{post} > {tau}");
        close(post.abs() as f32, tau);
        assert_eq!(&a.to_bits()?[2..], &before.0[2..]);
        assert_eq!(&b.to_bits()?[2..], &before.1[2..]);
    }
    Ok(())
}

#[test]
fn lora_exact_norm_resolves_rank_three_cancellation() -> Result<()> {
    let p = |n| 2.0_f32.powi(n);
    for (av, bv, scale, tau, expected) in [
        ([3.0, 1.0, 5.0], [1.0, -3.0, -3.0 * p(-55)], p(54), 4.0, 7.5),
        ([1.0; 3], [1.0, p(-60), -1.0], 1.0, p(-61), p(-60)),
    ] {
        let mut a = Array::from_slice(&av, &[3, 1], Device::Cpu)?;
        let mut b = Array::from_slice(&bv, &[1, 3], Device::Cpu)?;
        let clamp = DeltaNormClamp::new(tau, DeltaNormMode::Abs)?;
        let (frob, rms, count) = resolve_pair(&mut a, &mut b, scale, Some(clamp))?;
        assert_eq!(
            (frob.to_bits(), rms.to_bits(), count),
            (expected.to_bits(), expected.to_bits(), 1)
        );
        let a = a.to_vec()?;
        let b = b.to_vec()?;
        let products: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(&x, y)| f64::from(x) * f64::from(y))
            .collect();
        // Add the cancelling large terms first so this independent oracle
        // retains the small term in either fixture.
        let (large, small) = if scale == 1.0 { (2, 1) } else { (1, 2) };
        let post = (products[0] + products[large] + products[small]).abs() * f64::from(scale);
        assert!(post <= f64::from(tau), "{post} > {tau}");
        close(post as f32, tau);
    }
    Ok(())
}

#[test]
fn lora_exact_norm_preserves_zero_despite_qr_cancellation() -> Result<()> {
    let x = 2.0_f32.powi(55);
    let mut a = Array::from_slice(&[x; 4], &[2, 2], Device::Cpu)?;
    let mut b = Array::from_slice(&[x, -x, x, -x], &[2, 2], Device::Cpu)?;
    let before = (a.to_bits()?, b.to_bits()?);
    let clamp = DeltaNormClamp::new(0.15, DeltaNormMode::Abs)?;
    for (scale, config) in [(1.0, Some(clamp)), (2.0_f32.powi(70), None)] {
        let (frob, rms, count) = resolve_pair(&mut a, &mut b, scale, config)?;
        assert_eq!((frob.to_bits(), rms.to_bits(), count), (0, 0, 0));
        assert_eq!((a.to_bits()?, b.to_bits()?), before);
    }
    Ok(())
}

#[test]
fn lora_fast_clamp_stays_strictly_within_cap_after_rounding() -> Result<()> {
    let mut a = Array::from_slice(&[1.0], &[1, 1], Device::Cpu)?;
    let mut b = Array::from_slice(&[2.0], &[1, 1], Device::Cpu)?;
    let clamp = DeltaNormClamp::new(0.75, DeltaNormMode::Abs)?;
    let fast = fast_norm(&mut a, &mut b, 1.0, Some(clamp))?;
    assert_eq!(fast.fallback.to_bits()?, [0]);
    assert_eq!(fast.clamped.to_vec()?, [1.0]);
    let post = f64::from(a.to_vec()?[0]) * f64::from(b.to_vec()?[0]);
    assert!(post <= 0.75, "{post} > 0.75");
    close(post as f32, 0.75);
    Ok(())
}

#[test]
fn lora_clamp_refuses_ftz_collapse_before_publishing_factors() -> Result<()> {
    let mut a = Array::from_slice(&[2.0_f32.powi(126)], &[1, 1], Device::Cpu)?;
    let mut b = Array::from_slice(&[2.0_f32.powi(-126)], &[1, 1], Device::Cpu)?;
    let before = (a.to_bits()?, b.to_bits()?);
    let clamp = DeltaNormClamp::new(0.25, DeltaNormMode::Abs)?;
    let fast = fast_norm(&mut a.clone(), &mut b.clone(), 1.0, Some(clamp))?;
    assert_eq!(fast.fallback.to_vec()?, [1.0]);
    let err = resolve_pair(&mut a, &mut b, 1.0, Some(clamp)).unwrap_err();
    assert!(matches!(
        err,
        Error::Internal(message) if message == "could not clamp rounded LoRA factors within max_lora_frob"
    ));
    assert_eq!((a.to_bits()?, b.to_bits()?), before);
    Ok(())
}

#[test]
fn lora_clamp_certifies_coefficients_that_partially_flush() -> Result<()> {
    let mut a = Array::from_slice(&[2.0_f32.powi(125); 2], &[2, 1], Device::Cpu)?;
    let mut b = Array::from_slice(
        &[2.0_f32.powi(-124), -1.5 * f32::MIN_POSITIVE],
        &[1, 2],
        Device::Cpu,
    )?;
    let tau = 0.32;
    let clamp = DeltaNormClamp::new(tau, DeltaNormMode::Abs)?;
    let fast = fast_norm(&mut a.clone(), &mut b.clone(), 1.0, Some(clamp))?;
    assert_eq!(fast.fallback.to_vec()?, [1.0]);
    let (frob, _, count) = resolve_pair(&mut a, &mut b, 1.0, Some(clamp))?;
    assert_eq!((frob.to_bits(), count), (1.25_f32.to_bits(), 1));
    let post: f64 = a
        .to_vec()?
        .into_iter()
        .zip(b.to_vec()?)
        .map(|(x, y)| f64::from(x) * f64::from(y))
        .sum();
    assert!(post <= f64::from(tau), "{post} > {tau}");
    close(post as f32, tau);
    Ok(())
}

#[test]
fn lora_exact_norm_refuses_uncertified_slice_over_product_budget() -> Result<()> {
    let side = 6_000;
    let mut a = Array::from_slice(&vec![1.0; 2 * side], &[2, side], Device::Cpu)?;
    let bv: Vec<_> = (0..side).flat_map(|_| [1.0, -1.0]).collect();
    let mut b = Array::from_slice(&bv, &[side, 2], Device::Cpu)?;
    let before = (a.to_bits()?, b.to_bits()?);
    let (frob, rms, count) = resolve_pair(&mut a, &mut b, 1.0, None)?;
    assert!(frob.is_finite() && rms.is_finite());
    assert_eq!(count, 0);
    assert_eq!((a.to_bits()?, b.to_bits()?), before);
    let clamp = DeltaNormClamp::new(1e-9, DeltaNormMode::Abs)?;
    let err = resolve_pair(&mut a, &mut b, 1.0, Some(clamp)).unwrap_err();
    assert!(matches!(
        err,
        Error::Internal(message) if message == "cannot certify LoRA delta norm within max_lora_frob"
    ));
    assert_eq!((a.to_bits()?, b.to_bits()?), before);
    Ok(())
}

#[test]
fn lora_norm_certifies_f32_overflow_boundary_before_reporting() -> Result<()> {
    let mut a = Array::from_slice(&[f32::MAX, 0.0], &[2, 1], Device::Cpu)?;
    let mut b = Array::from_slice(&[1.0, 1.0], &[1, 2], Device::Cpu)?;
    let (frob, rms, count) = resolve_pair(&mut a, &mut b, 1.0, None)?;
    assert_eq!(
        (frob.to_bits(), rms.to_bits(), count),
        (f32::MAX.to_bits(), f32::MAX.to_bits(), 0)
    );

    // This dot is exactly halfway between the largest finite F32 and 2^128.
    let mut a = Array::from_slice(&[f32::MAX, 2.0_f32.powi(103)], &[2, 1], Device::Cpu)?;
    let before = (a.to_bits()?, b.to_bits()?);
    let err = resolve_pair(&mut a, &mut b, 1.0, None).unwrap_err();
    assert!(matches!(
        err,
        Error::Internal(message) if message == "cannot certify LoRA delta norm within max_lora_frob"
    ));
    assert_eq!((a.to_bits()?, b.to_bits()?), before);
    Ok(())
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "requires a Metal device")]
fn lora_trace_gram_fallback_is_bit_exact_on_cpu_and_gpu() -> Result<()> {
    crate::context()?;
    let run = |device| -> Result<_> {
        let delta = 2.0_f32.powi(-13);
        let mut a = Array::from_slice(&[1.0; 8], &[4, 2, 1], device)?;
        let mut b = Array::from_slice(
            &[0.0, 0.0, delta / 4.0, 0.0, 1.0, -1.0 + delta, 1.0, 0.0],
            &[4, 1, 2],
            device,
        )?;
        let (frob, rms, count) = resolve_pair(
            &mut a,
            &mut b,
            1.0,
            Some(DeltaNormClamp::new(delta / 2.0, DeltaNormMode::Abs)?),
        )?;
        assert_eq!(count, 2);
        Ok((
            frob.to_bits(),
            rms.to_bits(),
            count,
            a.to_bits()?,
            b.to_bits()?,
        ))
    };
    assert_eq!(run(Device::Cpu)?, run(Device::Gpu)?);
    Ok(())
}
