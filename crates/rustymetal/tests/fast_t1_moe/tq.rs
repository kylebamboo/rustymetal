use super::check_close;
use super::tq_blocks::{FORMATS, blocks};
use reference::rng::Rng;
use rustymetal::moe::{Experts, SparseMoe, V3RoutingConfig};
use rustymetal::nn::Linear;
use rustymetal::{Array, Device, Dtype, GgufWeight, MatmulImpl, Result};

#[test]
fn t1_tq_bucketed_act_has_zero_lane_register_spills() -> Result<()> {
    let ctx = kernels::Context::new()?;
    let lib = ctx.compile_domain_for("t1_moe_gguf_bucket_qmv_act_tq1_0_f32")?;
    for fmt in FORMATS {
        for dtype in ["f32", "f16", "bf16"] {
            let name = format!("t1_moe_gguf_bucket_qmv_act_{}_{dtype}", fmt.name());
            let function = lib.function(&name)?;
            let flags = ctx.device.compute_pipeline_spill_flags(&function)?;
            assert!(
                !flags.register_spill,
                "{name}: kernelRegisterSpill must be 0"
            );
        }
    }
    Ok(())
}

#[test]
fn t1_tq_moe_qmv_bucketed_gemm_and_activation_match_exact_and_repeat() -> Result<()> {
    let (n, k, slots) = (71, 512, 2);
    let mut rng = Rng::new(0x7e11);
    for fmt in FORMATS {
        // Two QMV schedules, then dense expert buckets on the mm16, mm32 and mm64 paths.
        for (e, t, qmv) in [
            (4, 1, true),
            (32, 17, true),
            (4, 17, false),
            (4, 67, false),
            (4, 513, false),
        ] {
            let count = e * n * k / 256;
            let gate =
                GgufWeight::from_blocks(&blocks(fmt, count, 0x7e12), fmt, &[e, n, k], Device::Gpu)?;
            let up =
                GgufWeight::from_blocks(&blocks(fmt, count, 0x7e13), fmt, &[e, n, k], Device::Gpu)?;
            let gate_cpu = gate.on(Device::Cpu);
            let mut indices: Vec<u32> = (0..t * slots).map(|i| (i % e) as u32).collect();
            indices[1] = e as u32;
            let idx = Array::from_indices(&indices, &[t, slots], Device::Gpu)?;
            let idx_cpu = Array::from_indices(&indices, &[t, slots], Device::Cpu)?;
            let vals: Vec<f32> = (0..t * slots * k)
                .map(|_| rng.uniform(-0.375, 0.375))
                .collect();
            for (dt, abs, rel, qnan) in [
                (
                    Dtype::F32,
                    if qmv { 1e-3 } else { 1.5e-2 },
                    if qmv { 1e-4 } else { 5e-3 },
                    0x7fc00000,
                ),
                (Dtype::F16, 2e-2, 5e-3, 0x7e00),
                (Dtype::BF16, 4e-2, 2.5e-2, 0x7fc0),
            ] {
                let x = Array::from_slice(&vals, &[t, slots, k], Device::Gpu)?.try_astype(dt)?;
                let label = format!("{fmt:?} {dt:?} E={e} T={t}");
                let fast = x.try_fast_gather_gguf_matmul(&idx, &gate)?;
                let exact = x.try_gather_gguf_matmul(&idx, &gate)?;
                let bits = fast.to_bits()?;
                assert_eq!(
                    bits,
                    x.try_fast_gather_gguf_matmul(&idx, &gate)?.to_bits()?,
                    "{label} repeat"
                );
                assert_eq!(&bits[n..2 * n], &[qnan; 71], "{label} OOB matmul");
                if t == 1 {
                    let xc =
                        Array::from_slice(&vals, &[t, slots, k], Device::Cpu)?.try_astype(dt)?;
                    let cpu_exact = xc.try_gather_gguf_matmul(&idx_cpu, &gate_cpu)?;
                    assert_eq!(
                        exact.to_bits()?,
                        cpu_exact.to_bits()?,
                        "{label} Exact GPU vs CPU"
                    );
                    assert_eq!(
                        xc.try_fast_gather_gguf_matmul(&idx_cpu, &gate_cpu)?
                            .to_bits()?,
                        cpu_exact.to_bits()?,
                        "{label} CPU fallback"
                    );
                }
                check_close(
                    &fast.try_astype(Dtype::F32)?.to_vec()?,
                    &exact.try_astype(Dtype::F32)?.to_vec()?,
                    abs,
                    rel,
                    &label,
                );

                let fast = x.try_fast_gather_gguf_swiglu(&idx, &gate, &up)?;
                let exact = x.try_gather_gguf_swiglu(&idx, &gate, &up)?;
                let bits = fast.to_bits()?;
                assert_eq!(
                    bits,
                    x.try_fast_gather_gguf_swiglu(&idx, &gate, &up)?.to_bits()?,
                    "{label} repeat SwiGLU"
                );
                assert_eq!(&bits[n..2 * n], &[qnan; 71], "{label} OOB SwiGLU");
                check_close(
                    &fast.try_astype(Dtype::F32)?.to_vec()?,
                    &exact.try_astype(Dtype::F32)?.to_vec()?,
                    abs,
                    rel,
                    &label,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn t1_tq_moe_permuted_prefill_matches_exact_and_repeats() -> Result<()> {
    let (e, d, t) = (4, 256, 19);
    let mut rng = Rng::new(0x7e14);
    let router: Vec<f32> = (0..e * d).map(|_| rng.uniform(-0.25, 0.25)).collect();
    let values: Vec<f32> = (0..t * d).map(|_| rng.uniform(-0.375, 0.375)).collect();
    for fmt in FORMATS {
        for (dt, abs, rel) in [
            (Dtype::F32, 1.5e-2, 5e-3),
            (Dtype::F16, 2e-2, 5e-3),
            (Dtype::BF16, 4e-2, 2.5e-2),
        ] {
            let expert = |seed| -> Result<Experts> {
                let raw = blocks(fmt, e * d, seed);
                Ok(Experts::Gguf {
                    w: GgufWeight::from_blocks(&raw, fmt, &[e, d, d], Device::Gpu)?,
                })
            };
            let moe = SparseMoe {
                router: Linear::Dense {
                    w: Array::from_slice(&router, &[e, d], Device::Gpu)?.try_astype(dt)?,
                    bias: None,
                },
                gate: expert(0x7e15)?,
                up: expert(0x7e16)?,
                down: expert(0x7e17)?,
                top_k: 2,
                norm_topk_prob: true,
                sigmoid_pre_input: false,
                v3_routing: V3RoutingConfig::default(),
                exp_probs_b: None,
                shared: None,
            };
            let x = Array::from_slice(&values, &[1, t, d], Device::Gpu)?.try_astype(dt)?;
            let fast = moe.forward_with(&x, MatmulImpl::Fast)?;
            let exact = moe.forward_with(&x, MatmulImpl::Exact)?;
            let stats = rustymetal::graph_stats(&[&fast]);
            assert!(
                stats
                    .iter()
                    .any(|(name, _)| name.starts_with("FastMoePermGguf")),
                "{fmt:?} {dt:?} {stats:?}"
            );
            assert_eq!(
                fast.to_bits()?,
                moe.forward_with(&x, MatmulImpl::Fast)?.to_bits()?
            );
            check_close(
                &fast.try_astype(Dtype::F32)?.to_vec()?,
                &exact.try_astype(Dtype::F32)?.to_vec()?,
                abs,
                rel,
                &format!("{fmt:?} {dt:?} permuted prefill"),
            );
        }
    }
    Ok(())
}
