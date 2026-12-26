use super::*;
use crate::eval::fast_csa2::{scratch_size, split_count};
use reference::check::max_abs_diff;

fn input(values: &[f32], shape: &[usize], dt: Dtype) -> Result<Array> {
    Array::from_slice(values, shape, Device::Gpu)?.try_astype(dt)
}

#[test]
fn deepseek41_csa2_fast_decode_and_prefill_match_exact_and_repeat() -> Result<()> {
    let dev = Device::Gpu;
    let (h, raw_start, offset, width) = (9, 7, 146, 132);
    for (t, d) in [(1, 8), (4, 40), (16, 512)] {
        let raw_rows = offset + t - raw_start;
        let picks = [3, u32::MAX, 2, 99, 0];
        let raw_values = (0..raw_rows * d)
            .map(|i| ((i * 23 % 59) as f32 - 29.0) / 64.0)
            .collect::<Vec<_>>();
        let q_values = (0..h * t * d)
            .map(|i| ((i * 37 % 53) as f32 - 26.0) / 64.0)
            .collect::<Vec<_>>();
        let comp_values = (0..4 * d)
            .map(|i| ((i * 11 % 31) as f32 - 15.0) / 32.0)
            .collect::<Vec<_>>();
        for (dt, tol) in [
            (Dtype::F32, if t < 16 { 1e-4 } else { 2e-2 }),
            (Dtype::F16, if t < 16 { 2e-3 } else { 2e-2 }),
            (Dtype::BF16, if t < 16 { 1e-2 } else { 4e-2 }),
        ] {
            let run = || {
                let q = input(&q_values, &[h, t, d], dt)?;
                let raw = input(&raw_values, &[raw_rows, d], dt)?;
                let comp = input(&comp_values, &[4, d], dt)?;
                let ids = Array::from_indices(&picks.repeat(t), &[t, picks.len()], dev)?;
                let sinks = Array::from_slice(&[-20., 0., 20., f32::NEG_INFINITY, 0.5, -3., 1., 2., 4.], &[h], dev)?;
                let fast = attention(
                    &q,
                    &raw,
                    &sinks,
                    Some((&comp, &ids)),
                    Window {
                        offset,
                        raw_start,
                        width,
                    },
                )?
                .try_astype(dt)?;
                let mut exact = Vec::new();
                for i in 0..t {
                    let end = offset + i + 1 - raw_start;
                    let kv = raw.try_slice(0, end - width, end)?;
                    let ids = Array::from_indices(&[3, 2, 0], &[3], dev)?;
                    let rows = Array::try_concatenate(&[&kv, &comp.try_take_rows(&ids)?], 0)?.try_astype(Dtype::F32)?;
                    let q = q.try_slice(1, i, i + 1)?.try_reshape(&[h, d])?.try_astype(Dtype::F32)?;
                    let scale = Array::scalar(div(1., sqrt(d as f32)), dev)?;
                    exact.push(
                        super::super::csa2::attend(&q, &rows, &sinks.try_reshape(&[h, 1])?, &scale)?
                            .try_astype(dt)?
                            .try_reshape(&[h, 1, d])?,
                    );
                }
                Ok::<_, Error>((fast, Array::try_concatenate(&exact.iter().collect::<Vec<_>>(), 1)?))
            };
            let (fast, exact) = run()?;
            let err = max_abs_diff(&fast.to_vec()?, &exact.to_vec()?);
            assert!(err <= tol, "T={t} D={d} {dt:?}: {err} > {tol}");
            assert_eq!(fast.to_bits()?, run()?.0.to_bits()?, "T0 T={t} {dt:?}");
        }
    }
    Ok(())
}

#[test]
fn deepseek41_csa2_sink_mass_empty_and_nonfinite_across_splits() -> Result<()> {
    let dev = Device::Gpu;
    let sinks = Array::from_slice(&[-20., 0., 20., f32::NEG_INFINITY, f32::INFINITY, f32::NAN], &[6], dev)?;
    for count in [0, 1, 129] {
        let q = input(&[0.; 48], &[6, 1, 8], Dtype::F32)?;
        let raw = input(&vec![1.; count * 8], &[count, 8], Dtype::F32)?;
        let result = attention(
            &q,
            &raw,
            &sinks,
            None,
            Window {
                offset: count.saturating_sub(1),
                raw_start: 0,
                width: 129,
            },
        )?;
        if count == 0 {
            assert_eq!(result.to_bits()?, vec![0; 48]);
        } else {
            let bits = result.to_bits()?;
            for (h, s) in [-20.0f64, 0.0, 20.0, f64::NEG_INFINITY].into_iter().enumerate() {
                let expected = (count as f64 / (count as f64 + s.exp())) as f32;
                assert!(max_abs_diff(&result.to_vec()?[h * 8..(h + 1) * 8], &[expected; 8]) <= 1e-4);
            }
            assert_eq!(&bits[32..], &[0x7fc00000; 16]);
        }
    }
    let q = input(&[0.; 48], &[6, 1, 8], Dtype::F32)?;
    let raw = input(&[], &[0, 8], Dtype::F32)?;
    let comp = input(&[100.; 8], &[1, 8], Dtype::F32)?;
    for count in [1, 129] {
        let ids = Array::from_indices(&vec![u32::MAX; count], &[1, count], dev)?;
        let win = Window {
            offset: 0,
            raw_start: 0,
            width: 1,
        };
        assert_eq!(
            attention(&q, &raw, &sinks, Some((&comp, &ids)), win)?.to_bits()?,
            vec![0; 48]
        );
    }
    Ok(())
}

#[test]
fn deepseek41_csa2_wide_values_and_fast_fallback_guards() -> Result<()> {
    assert_eq!(staging_dtype(Dtype::BF16, Dtype::BF16, false), Dtype::F32);
    assert_eq!(staging_dtype(Dtype::BF16, Dtype::BF16, true), Dtype::BF16);
    assert_eq!(staging_dtype(Dtype::F32, Dtype::F16, true), Dtype::F32);
    let dev = Device::Gpu;
    for dt in [Dtype::F32, Dtype::BF16] {
        let q = input(&[0.0; 8], &[1, 1, 8], dt)?;
        let kv = input(&[131072.0; 8], &[1, 8], dt)?;
        let sink = Array::from_slice(&[0.0], &[1], dev)?;
        let win = Window {
            offset: 0,
            raw_start: 0,
            width: 1,
        };
        assert_eq!(attention(&q, &kv, &sink, None, win)?.to_vec()?, [65536.0; 8]);
        let different = kv.try_astype(Dtype::F16)?;
        assert!(!supported(&q, &kv, Some(&different))?);
    }
    for d in [4, 640] {
        let q = input(&vec![0.0; d], &[1, 1, d], Dtype::F32)?;
        let raw = q.try_reshape(&[1, d])?;
        assert!(!supported(&q, &raw, None)?);
    }
    let q = Array::from_slice(&[0.; 8], &[1, 1, 8], Device::Cpu)?;
    assert!(!supported(&q, &q, None)?);
    let win = Window {
        offset: 0,
        raw_start: 0,
        width: 1,
    };
    assert!(
        matches!(attention(&q, &q, &q, None, win), Err(Error::Unsupported(m)) if m == "FastCsa2Attention is GPU-only (ExecMode::Fast)")
    );
    let cpu_prim = Array::op(
        Prim::FastCsa2Attention {
            scale_bits: 1.0f32.to_bits(),
            offset: 0,
            raw_start: 0,
            window: 1,
            has_comp: false,
        },
        Dtype::F32,
        vec![1, 1, 8],
        Device::Cpu,
        vec![q.clone(), q.clone(), q.clone()],
    )?;
    assert!(
        matches!(cpu_prim.eval(), Err(Error::Unsupported(m)) if m == "FastCsa2Attention is GPU-only (ExecMode::Fast)")
    );
    let invalid = Array::from_slice(&[0.; 513], &[1, 1, 513], Device::Cpu)?;
    assert!(
        matches!(attention(&invalid, &q, &q, None, win), Err(Error::InvalidArgument(m)) if m == "csa2_attention: require 1 <= d (513) <= 512")
    );
    for result in [
        scratch_size(usize::MAX, 2, 512, 32, usize::MAX),
        scratch_size(1, 2, 512, 2, 1),
    ] {
        assert_eq!(
            result,
            Err(Error::Unsupported("FastCsa2Attention scratch size overflow".into()))
        );
    }
    let q = input(&[0.0; 8], &[1, 1, 8], Dtype::F32)?;
    let raw = q.try_reshape(&[1, 8])?;
    let sink = Array::from_slice(&[0.0], &[1], dev)?;
    let cotangent = input(&[1.; 8], &[1, 1, 8], Dtype::F32)?;
    let grad = crate::grad::vjp(
        |inputs| Ok(vec![attention(&inputs[0], &raw, &sink, None, win)?]),
        &[q],
        &[cotangent],
    );
    assert!(matches!(grad, Err(Error::Unsupported(m)) if m == "autodiff requires ExecMode::Exact (T2)"));
    Ok(())
}

#[test]
fn deepseek41_csa2_split_count_respects_occupancy_and_scratch_limits() {
    let no_device_limit = usize::MAX;
    assert_eq!(
        [0, 31, 32, 128, 256, 4096].map(|slots| split_count(1, 64, 512, slots, no_device_limit)),
        [1, 1, 2, 8, 16, 32]
    );
    assert_eq!(split_count(0, 64, 512, 4096, no_device_limit), 1);
    assert_eq!(split_count(31, 64, 512, 4096, no_device_limit), 2);
    for t in [32, 512, 2048, 4096] {
        assert_eq!(split_count(t, 64, 512, 4096, no_device_limit), 1, "prefill T={t}");
    }

    let bytes_per_split = 64 * (512 + 3) * size_of::<f32>();
    assert_eq!(split_count(1, 64, 512, 4096, 4 * bytes_per_split), 4);
    assert_eq!(split_count(1, 64, 512, 4096, 4 * bytes_per_split - 1), 3);
    assert_eq!(split_count(1, 64, 512, 4096, 2 * bytes_per_split - 1), 1);
    assert_eq!(split_count(1, 64, 512, 4096, 0), 1);
    assert_eq!(split_count(1, 64, usize::MAX, 4096, no_device_limit), 1);

    // Use a synthetic width to hit 64 MiB independently of the occupancy limit.
    let wide = 32_768 - 3;
    assert_eq!(scratch_size(1, 64, wide, 8, no_device_limit), Ok(64 << 20));
    assert_eq!(split_count(1, 64, wide, 4096, no_device_limit), 8);
}

#[test]
fn deepseek41_fast_csa2_and_mhc_stay_within_sram_and_lane_registers() -> Result<()> {
    let ctx = crate::context()?;
    let mut names = vec!["t1_attn_csa2_f32", "t1_attn_csa2_f16"];
    if ctx.caps.simdgroup_bf16 {
        names.push("t1_attn_csa2_bf16");
    }
    names.extend([
        "t1_attn_csa2_reduce_f32",
        "t1_attn_csa2_reduce_f16",
        "t1_attn_csa2_reduce_bf16",
    ]);
    let lib = ctx.compile_domain_for(names[0])?;
    for name in names {
        let sram = ctx.pipeline(name)?.static_threadgroup_memory_length();
        assert!(sram <= 27_965, "{name} SRAM: {sram}");
        assert!(
            !ctx.device
                .compute_pipeline_spill_flags(&lib.function(name)?)?
                .register_spill,
            "{name}"
        );
    }
    let lib = ctx.compile_domain_for("t1_mhc_dsv4_f32")?;
    for name in [
        "t1_mhc_dsv4_f32",
        "t1_mhc_dsv4_f16",
        "t1_mhc_dsv4_bf16",
        "t1_mhc_sinkhorn_post_f32",
        "t1_mhc_sinkhorn_post_f16",
        "t1_mhc_sinkhorn_post_bf16",
    ] {
        assert!(
            !ctx.device
                .compute_pipeline_spill_flags(&lib.function(name)?)?
                .register_spill,
            "{name}"
        );
    }
    Ok(())
}
