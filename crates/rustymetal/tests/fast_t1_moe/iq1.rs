use super::*;
use rustymetal::Result;

#[path = "../support/iq1.rs"]
mod blocks;

#[test]
fn t1_iq1_bucketed_act_has_zero_lane_register_spills() -> Result<()> {
    let ctx = ::kernels::Context::new()?;
    let lib = ctx.compile_domain_for("t1_moe_gguf_bucket_qmv_act_iq1_s_f32")?;
    for fmt in [GgufFormat::IQ1S, GgufFormat::IQ1M] {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let name = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
            let func = lib.function(&name)?;
            let flags = ctx.device.compute_pipeline_spill_flags(&func)?;
            assert!(!flags.register_spill, "{name}: kernelRegisterSpill must be 0");
        }
    }
    Ok(())
}

#[test]
fn t1_iq1_moe_qmv_and_bucketed_gemm_match_exact_and_repeat() -> Result<()> {
    for (e, rows) in [(4, &[1, 8, 24, 544][..]), (32, &[16, 64][..])] {
        check_moe_iq1(e, rows)?;
    }
    Ok(())
}

fn check_moe_iq1(e: usize, tokens: &[usize]) -> Result<()> {
    let (n, k, slots) = (71, 512, 2);
    let count = e * n * k / 256;
    for fmt in [GgufFormat::IQ1S, GgufFormat::IQ1M] {
        let raw = blocks::iq1_blocks(fmt, count, 0xa51);
        let gate = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu)?;
        let up = GgufWeight::from_blocks(
            &blocks::iq1_blocks(fmt, count, 0xa53),
            fmt,
            &[e, n, k],
            Device::Gpu,
        )?;
        for (dt, abs_tol) in [(Dtype::F32, 1e-2), (Dtype::F16, 2e-2), (Dtype::BF16, 4e-2)] {
            for &t in tokens {
                let vals: Vec<f32> = (0..t * slots * k).map(|i| (i as f32 * 0.053).cos() * 0.5).collect();
                let mut indices: Vec<u32> = (0..t * slots).map(|i| ((i * 7 + 3) % e) as u32).collect();
                indices[1] = e as u32;
                let x = Array::from_slice(&vals, &[t, slots, k], Device::Gpu)?.try_astype(dt)?;
                let idx = Array::from_indices(&indices, &[t, slots], Device::Gpu)?;
                let label = format!("{fmt:?} {dt:?} MoE T={t} E={e}");

                let fast = x.try_fast_gather_gguf_matmul(&idx, &gate)?;
                let exact = x.try_gather_gguf_matmul(&idx, &gate)?;
                assert_eq!(fast.to_bits()?, x.try_fast_gather_gguf_matmul(&idx, &gate)?.to_bits()?);
                check_close(
                    &fast.try_astype(Dtype::F32)?.to_vec()?,
                    &exact.try_astype(Dtype::F32)?.to_vec()?,
                    abs_tol,
                    0.0,
                    &label,
                );

                let fast = x.try_fast_gather_gguf_swiglu(&idx, &gate, &up)?;
                let exact = x.try_gather_gguf_swiglu(&idx, &gate, &up)?;
                check_close(
                    &fast.try_astype(Dtype::F32)?.to_vec()?,
                    &exact.try_astype(Dtype::F32)?.to_vec()?,
                    abs_tol,
                    0.0,
                    &label,
                );
            }
        }
    }
    Ok(())
}
