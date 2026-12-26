use super::metal_ops::{check_dyadic_mode, check_node_count, pipeline_name, threads};
use super::routing::sketch;
use super::*;
use crate::kvcache::{KvCache, KvCacheConfig, KvPlane, KvQuant};
use crate::{Array, Device, Dtype, ExecMode};
use reference::check::max_abs_diff;
use reference::rng::Rng;

const WIDTHS: [usize; 4] = [64, 128, 256, 512];
const MODES: [KvQuant; 3] = [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2];
const TYPES: [(Dtype, Dtype, f32); 4] = [
    (Dtype::F32, Dtype::F16, 1e-4),
    (Dtype::F32, Dtype::BF16, 1e-4),
    (Dtype::F16, Dtype::F16, 1e-3),
    (Dtype::BF16, Dtype::BF16, 1e-2),
];

fn rope(dim: usize, interleaved: bool) -> Result<DyadicRope> {
    let frequencies = (0..dim / 4).map(|i| 1_000_000_f32.powf(-4.0 * i as f32 / dim as f32)).collect();
    DyadicRope::try_new(dim, frequencies, interleaved)
}

fn sample(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.uniform(-0.35, 0.35)).collect()
}

fn array(data: &[f32], shape: &[usize], dev: Device, dtype: Dtype) -> Result<Array> {
    Array::from_slice(data, shape, dev)?.try_astype(dtype)
}

fn cache(mode: KvQuant, dev: Device, dt: Dtype, shape: &[usize], k: &[f32], v: &[f32]) -> Result<KvCache> {
    let mut cache = KvCache::new(1, KvCacheConfig { quant: Some(mode), ..Default::default() });
    let pair = cache.append_kv_layer(0, &array(k, shape, dev, dt)?, &array(v, shape, dev, dt)?)?;
    cache.commit(vec![Some(pair)], vec![None], shape[2]);
    crate::eval(&cache.arrays())?;
    Ok(cache)
}

fn planes(cache: &KvCache) -> Result<(&KvPlane, &KvPlane)> {
    cache.planes(0).ok_or_else(|| Error::Internal("missing test sealed planes".into()))
}

#[test]
fn dyadic_metal_pipelines_have_zero_register_spill_and_fit_threadgroups() -> Result<()> {
    let ctx = kernels::Context::new()?;
    let lib = ctx.compile_domain_for("t1_tq4_dyadic_d64_f16")?;
    for d in WIDTHS {
        for (q, kv, _) in TYPES {
            let name = pipeline_name(d, q, kv);
            let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
            assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
            let pipeline = ctx.pipeline(&name)?;
            assert!(pipeline.max_total_threads_per_threadgroup() >= threads(d));
            assert!(pipeline.static_threadgroup_memory_length() <= 6_176, "{name} SRAM");
        }
    }
    Ok(())
}

#[test]
fn dyadic_metal_matches_t0_widths_codecs_gqa_and_budgets() -> Result<()> {
    for (di, dim) in WIDTHS.into_iter().enumerate() {
        for (mi, mode) in MODES.into_iter().enumerate() {
            for (ti, (qd, kd, tol)) in TYPES.into_iter().enumerate() {
                let group = [1, 4, 8][(ti + mi + di) % 3];
                let heads = 2;
                let blocks = [1, 2, 3, 5, 7, 9, 16, 17, 21, 31, 33, 64][mi * 4 + ti];
                let top_k = [1, 4, 8, 16][(ti + di) % 4];
                let len = SINK_ROWS + blocks * SEAL_ROWS + 5;
                let scale = if ti % 2 == 0 { 1.0 } else { reference::ops::rsqrt(dim as f32) };
                let shape = [1, heads, len, dim];
                let interleaved = mi % 2 == 1;
                let r = rope(dim, interleaved)?;
                let mut k = sample(heads * len * dim, 7);
                for (i, row) in k.chunks_exact_mut(dim).enumerate() {
                    r.rotate(row, (i % len) as f32);
                }
                let v = sample(k.len(), 91);
                let cpu = cache(mode, Device::Cpu, kd, &shape, &k, &v)?;
                let gpu = cache(mode, Device::Gpu, kd, &shape, &k, &v)?;
                let qshape = [1, heads * group, 1, dim];
                let q = array(&sample(heads * group * dim, 12), &qshape, Device::Gpu, qd)?;
                let cfg = DyadicSparseConfig::new(top_k);
                let mut t0 = DyadicLayerState::try_new(cfg, 0, heads, r)?;
                let mut t1 = DyadicLayerState::try_new(cfg, 0, heads, rope(dim, interleaved)?)?;
                let (kc, vc) = planes(&cpu)?;
                let want = t0.try_decode_scaled(kc, vc, (len - 1) as u32, &q.to_vec()?, scale)?;
                let got = t1.try_decode_metal(planes(&gpu)?, &q, (len - 1) as u32, scale, ExecMode::Fast)?.to_vec()?;
                let error = max_abs_diff(&want, &got);
                assert!(
                    error <= tol,
                    "D={dim}, {mode:?}, {qd:?}/{kd:?}, GQA={group}, k={top_k}, blocks={blocks}: {error}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn dyadic_metal_full_selection_matches_dense_sealed_t1() -> Result<()> {
    for dim in WIDTHS {
        for (dtype, tol) in [(Dtype::F32, 1e-4), (Dtype::F16, 1e-3)] {
            let hd = 2;
            let len = SINK_ROWS + 4 * SEAL_ROWS + 6;
            let kd = if dtype == Dtype::F32 { Dtype::BF16 } else { Dtype::F16 };
            let k = sample(hd * len * dim, 97);
            let v = sample(k.len(), 83);
            let c = cache(KvQuant::TqK3V2, Device::Gpu, kd, &[1, hd, len, dim], &k, &v)?;
            let (kp, vp) = planes(&c)?;
            let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (kp, vp) else { panic!("missing sealed KV") };
            let q = array(&sample(hd * 4 * dim, 11), &[1, hd * 4, 1, dim], Device::Gpu, dtype)?;
            let scale = 0.25;
            let mut state =
                DyadicLayerState::try_new(DyadicSparseConfig::new(8), 0, hd, DyadicRope::try_new(dim, vec![], false)?)?;
            let got = state.try_decode_metal((kp, vp), &q, (len - 1) as u32, scale, ExecMode::Fast)?;
            let want = super::super::sealed::attend(&q, k, v, 0, len - 1, scale, true, None)?;
            let err = max_abs_diff(&got.to_vec()?, &want.to_vec()?);
            assert!(err <= tol, "D={dim}, {dtype:?}: {err}");
        }
    }
    Ok(())
}

#[test]
fn dyadic_metal_subtracts_full_node_and_leaves_single_block_residual() -> Result<()> {
    let d = 64;
    let rows = SINK_ROWS + 3 * SEAL_ROWS;
    let mut k = vec![0.0; rows * d];
    for (i, row) in k.chunks_exact_mut(d).enumerate().skip(SINK_ROWS) {
        let phase = (i - SINK_ROWS) / SEAL_ROWS;
        row.fill(if phase == 1 { -1.0 } else { 1.0 });
    }
    let v = sample(k.len(), 17);
    let (cpu, gpu) = (
        cache(KvQuant::SealedTq4, Device::Cpu, Dtype::BF16, &[1, 1, rows, d], &k, &v)?,
        cache(KvQuant::SealedTq4, Device::Gpu, Dtype::BF16, &[1, 1, rows, d], &k, &v)?,
    );
    let q = array(&[1.0; 64], &[1, 1, 1, d], Device::Gpu, Dtype::F32)?;
    let (k, v) = planes(&cpu)?;
    // Block 2 is an untouched node at k=1 and a fully selected node at k=2.
    for (budget, expected) in [(1, &[0][..]), (2, &[0, 2][..])] {
        let config = DyadicSparseConfig::new(budget);
        let mut t0 = DyadicLayerState::try_new(config, 0, 1, DyadicRope::try_new(d, vec![], false)?)?;
        let mut t1 = DyadicLayerState::try_new(config, 0, 1, DyadicRope::try_new(d, vec![], false)?)?;
        let want = t0.try_decode_scaled(k, v, (rows - 1) as u32, &[1.0; 64], 0.03)?;
        assert_eq!(t0.nodes.iter().map(|n| n.blocks).collect::<Vec<_>>(), [2, 1]);
        let selected = LruRouteState::default().select(&t0.sketches, 0, &[sketch(&t0.rope, &[1.0; 64])], d, budget);
        assert_eq!(selected, expected);
        let got = t1.try_decode_metal(planes(&gpu)?, &q, (rows - 1) as u32, 0.03, ExecMode::Fast)?;
        assert!(max_abs_diff(&got.to_vec()?, &want) <= 1e-4, "top_k={budget}");
    }
    Ok(())
}

#[test]
fn dyadic_metal_canonicalizes_nonfinite_rows() -> Result<()> {
    let d = 64;
    let rows = SINK_ROWS + 2 * SEAL_ROWS + 1;
    for (qd, kd, bits) in
        [(Dtype::F32, Dtype::BF16, 0x7fc00000), (Dtype::F16, Dtype::F16, 0x7e00), (Dtype::BF16, Dtype::BF16, 0x7fc0)]
    {
        for (k_poison, v_poison, q_poison) in
            [(None, None, true), (None, Some(rows - 1), false), (Some(SINK_ROWS), None, false)]
        {
            let mut k = vec![0.0; rows * d];
            let mut v = k.clone();
            let mut q = vec![0.0; d];
            if let Some(row) = k_poison {
                k[row * d + 9] = f32::INFINITY;
            }
            if let Some(row) = v_poison {
                v[row * d + 9] = f32::INFINITY;
            }
            if q_poison {
                q[9] = f32::NAN;
            }
            let cache = cache(KvQuant::SealedTq4, Device::Gpu, kd, &[1, 1, rows, d], &k, &v)?;
            let q = array(&q, &[1, 1, 1, d], Device::Gpu, qd)?;
            let r = DyadicRope::try_new(d, vec![], false)?;
            let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(1), 0, 1, r)?;
            let out = state.try_decode_metal(planes(&cache)?, &q, (rows - 1) as u32, 0.125, ExecMode::Fast)?;
            assert_eq!(out.to_bits()?, vec![bits; d]);
        }
    }
    Ok(())
}

#[test]
fn dyadic_config_and_dispatch_fail_closed() -> Result<()> {
    use crate::kvcache::tq4::sealed::ops::check_sealed_threads;

    let sealed = KvCacheConfig {
        quant: Some(KvQuant::SealedTq4),
        dyadic_sparse: Some(DyadicSparseConfig::new(4)),
        ..Default::default()
    };
    sealed.validate(64)?;
    assert_eq!(sealed.for_draft().dyadic_sparse, None);
    for quant in [None, Some(KvQuant::Q8), Some(KvQuant::Tq4), Some(KvQuant::Auto)] {
        let cfg = KvCacheConfig { quant, ..sealed };
        assert!(matches!(cfg.validate(64), Err(Error::InvalidArgument(msg))
                         if msg == "dyadic sparse attention requires sealed KV quantization"));
    }
    let zero = KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(0)), ..sealed };
    assert!(matches!(zero.validate(64), Err(Error::InvalidArgument(msg)) if msg == "dyadic sparse top_k must be >= 1"));
    assert!(matches!(check_dyadic_mode(false), Err(Error::Unsupported(msg))
                     if msg == "dyadic sparse attention requires Fast execution"));
    assert!(matches!(check_sealed_threads("dyadic", 128, 64), Err(Error::Unsupported(msg))
                     if msg == "dyadic: 128 threads per threadgroup, pipeline max 64"));
    check_node_count((1 << 17) - 1)?;
    assert!(matches!(check_node_count((1 << 18) - 1), Err(Error::Unsupported(msg))
                     if msg == "dyadic Metal decode supports at most 17 summary nodes"));
    assert!(matches!(check_scale(f32::MAX), Err(Error::InvalidArgument(msg))
                     if msg == "dyadic attention scale must be finite, nonnegative, and squareable"));
    let cache = cache(KvQuant::SealedTq4, Device::Cpu, Dtype::BF16, &[1, 1, 1, 64], &[0.0; 64], &[0.0; 64])?;
    let q = array(&[0.0; 64], &[1, 1, 1, 64], Device::Cpu, Dtype::F32)?;
    let mut state =
        DyadicLayerState::try_new(DyadicSparseConfig::new(1), 0, 1, DyadicRope::try_new(64, vec![], false)?)?;
    assert!(matches!(state.try_decode_metal(planes(&cache)?, &q, 0, 0.125, ExecMode::Exact),
                     Err(Error::Unsupported(msg)) if msg == "dyadic sparse attention requires Fast execution"));
    assert!(matches!(state.try_decode_metal(planes(&cache)?, &q, 0, 0.125, ExecMode::Fast),
                     Err(Error::Unsupported(msg)) if msg == "dyadic attention requires GPU sealed KV planes"));
    Ok(())
}
