use super::metal_ops::{ATTEND_THREADS, check_dyadic_mode, check_node_count, pipeline_name, tile_splits};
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
    let lib = ctx.compile_domain_for("t1_tq4_dyadic_attend_d64_f16")?;
    let mut spills = Vec::new();
    for d in WIDTHS {
        for dtype in [Dtype::F16, Dtype::BF16] {
            let name = sub16_ops::sync_name(d, dtype);
            let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
            if flags.register_spill { spills.push(name.clone()); }
            let pipeline = ctx.pipeline(&name)?;
            assert!(pipeline.max_total_threads_per_threadgroup() >= d / 4);
            assert!(pipeline.static_threadgroup_memory_length() <= 3_584, "{name} SRAM");
        }
        for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            for (name, cap) in [
                (route_ops::pipeline_name(d, dtype), 12 * 1024),
                (sub16_ops::score_kv_name(d, dtype), 16 * 1024),
            ] {
                let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
                if flags.register_spill { spills.push(name.clone()); }
                let pipeline = ctx.pipeline(&name)?;
                assert!(pipeline.max_total_threads_per_threadgroup() >= route_ops::THREADS);
                assert!(pipeline.static_threadgroup_memory_length() <= cap, "{name} SRAM");
            }
        }
        for (q, kv, _) in TYPES {
            for (name, cap) in [(pipeline_name(d, q, kv), 3_174), (sub16_ops::res_lse_name(d, q, kv), 4 * 1024)] {
                let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
                if flags.register_spill { spills.push(name.clone()); }
                let pipeline = ctx.pipeline(&name)?;
                assert!(pipeline.max_total_threads_per_threadgroup() >= ATTEND_THREADS);
                assert!(pipeline.static_threadgroup_memory_length() <= cap, "{name} SRAM");
            }
        }
    }
    {
        let name = sub16_ops::POOL_LSE_NAME;
        let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(name)?)?;
        if flags.register_spill { spills.push(name.to_owned()); }
        let pipeline = ctx.pipeline(name)?;
        assert!(pipeline.max_total_threads_per_threadgroup() >= route_ops::THREADS);
        assert!(pipeline.static_threadgroup_memory_length() <= 12 * 1024, "{name} SRAM");
    }
    assert!(spills.is_empty(), "{} must have kernelRegisterSpill=0", spills.join(", "));
    Ok(())
}

#[test]
fn dyadic_metal_matches_t0_widths_codecs_gqa_and_budgets() -> Result<()> {
    for (di, dim) in WIDTHS.into_iter().enumerate() {
        for (mi, mode) in MODES.into_iter().enumerate() {
            for (ti, (qd, kd, tol)) in TYPES.into_iter().enumerate() {
                let group = [1, 2, 3, 4, 8][(ti + 2 * mi + di) % 5];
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
                assert!(tile_splits(dim, top_k.min(blocks)).1 > 1);
                let qshape = [1, heads * group, 1, dim];
                let q = array(&sample(heads * group * dim, 12), &qshape, Device::Gpu, qd)?;
                let cfg = DyadicSparseConfig::new(top_k).with_router_mode(
                    [DyadicRouterMode::Sub16, DyadicRouterMode::Sub16Group4, DyadicRouterMode::SimHash]
                        [(di + mi + ti) % 3],
                );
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
fn dyadic_delta_modes_match_t0_with_one_two_and_four_splits() -> Result<()> {
    let d = 64;
    for (blocks, top_k, splits) in [(0, 1, 1), (7, 1, 2), (7, 3, 4)] {
        let len = SINK_ROWS + SEAL_ROWS * blocks + 5;
        let shape = [1, 1, len, d];
        let rotary = rope(d, false)?;
        let mut k = vec![0.0; len * d];
        for (pos, row) in k.chunks_exact_mut(d).enumerate().skip(SINK_ROWS).take(SEAL_ROWS * blocks) {
            row[0] = 0.5;
            row[16] = -0.25;
            row[63] = 100.0;
            rotary.rotate(row, pos as f32);
        }
        let v = sample(k.len(), 43);
        let cpu = cache(KvQuant::SealedTq4, Device::Cpu, Dtype::F16, &shape, &k, &v)?;
        let gpu = cache(KvQuant::SealedTq4, Device::Gpu, Dtype::F16, &shape, &k, &v)?;
        let mut query = vec![0.0; d];
        query[0] = 1.0;
        query[16] = -0.5;
        query[63] = 1.0;
        let q = array(&query, &[1, 1, 1, d], Device::Gpu, Dtype::F32)?;
        assert_eq!(tile_splits(d, top_k.min(blocks)).1, splits);
        for mode in [DyadicDeltaMode::Off, DyadicDeltaMode::DiagClamped, DyadicDeltaMode::PhaseSmooth] {
            let cfg = DyadicSparseConfig::new(top_k).with_delta_mode(mode).try_with_tau_mass(0.02)?;
            let mut t0 = DyadicLayerState::try_new(cfg, 0, 1, rope(d, false)?)?;
            let mut t1 = DyadicLayerState::try_new(cfg, 0, 1, rope(d, false)?)?;
            let (kc, vc) = planes(&cpu)?;
            let pos = (len - 1) as u32;
            let want = t0.try_decode_scaled(kc, vc, pos, &query, 1.0)?;
            let got = t1.try_decode_metal(planes(&gpu)?, &q, pos, 1.0, ExecMode::Fast)?.to_vec()?;
            reference::check::assert_max_diff_le(&want, &got, 1e-4, "dyadic mode and split parity");
        }
    }
    Ok(())
}

#[test]
fn dyadic_phase_smooth_matches_t0_at_all_widths_with_anchor_mass() -> Result<()> {
    let len = SINK_ROWS + 4 * SEAL_ROWS + 5;
    for d in WIDTHS {
        let rotary = rope(d, false)?;
        let mut k = vec![0.0; len * d];
        for (pos, row) in k.chunks_exact_mut(d).enumerate().skip(SINK_ROWS).take(4 * SEAL_ROWS) {
            row[0] = 0.5;
            row[d / 2] = -0.25;
            rotary.rotate(row, pos as f32);
        }
        let v = sample(k.len(), 94);
        let shape = [1, 1, len, d];
        let cpu = cache(KvQuant::SealedTq4, Device::Cpu, Dtype::F16, &shape, &k, &v)?;
        let gpu = cache(KvQuant::SealedTq4, Device::Gpu, Dtype::F16, &shape, &k, &v)?;
        let mut query = vec![0.0; d];
        query[0] = 1.0;
        query[d / 2] = -0.5;
        let q = array(&query, &[1, 1, 1, d], Device::Gpu, Dtype::F32)?;
        let cfg = DyadicSparseConfig::new(1).with_delta_mode(DyadicDeltaMode::PhaseSmooth);
        let mut t0 = DyadicLayerState::try_new(cfg, 0, 1, rotary)?;
        let mut t1 = DyadicLayerState::try_new(cfg, 0, 1, rope(d, false)?)?;
        let (kc, vc) = planes(&cpu)?;
        let pos = (len - 1) as u32;
        let want = t0.try_decode_scaled(kc, vc, pos, &query, 1.0)?;
        let got = t1.try_decode_metal(planes(&gpu)?, &q, pos, 1.0, ExecMode::Fast)?.to_vec()?;
        reference::check::assert_max_diff_le(&want, &got, 1e-4, &format!("PhaseSmooth D={d}"));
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
fn dyadic_metal_empty_middle_matches_dense_without_a_split() -> Result<()> {
    let (hkv, gqa, len) = (2, 3, SINK_ROWS + 7);
    for dim in WIDTHS {
        let data = sample(hkv * len * dim, 868);
        let c = cache(KvQuant::SealedTq4, Device::Gpu, Dtype::BF16, &[1, hkv, len, dim], &data, &data)?;
        let (kp, vp) = planes(&c)?;
        let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (kp, vp) else { panic!("missing sealed KV") };
        let q = array(&sample(hkv * gqa * dim, 49), &[1, hkv * gqa, 1, dim], Device::Gpu, Dtype::F32)?;
        let mut state = DyadicLayerState::try_new(
            DyadicSparseConfig::new(8), 0, hkv, DyadicRope::try_new(dim, vec![], false)?,
        )?;
        let got = state.try_decode_metal((kp, vp), &q, (len - 1) as u32, 0.125, ExecMode::Fast)?;
        let want = super::super::sealed::attend(&q, k, v, 0, len - 1, 0.125, true, None)?;
        assert_eq!(tile_splits(dim, 0).1, 1);
        assert!(max_abs_diff(&got.to_vec()?, &want.to_vec()?) <= 1e-4);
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
    let blocks = 4;
    let rows = SINK_ROWS + blocks * SEAL_ROWS + 1;
    for (qd, kd, bits) in
        [(Dtype::F32, Dtype::BF16, 0x7fc00000), (Dtype::F16, Dtype::F16, 0x7e00), (Dtype::BF16, Dtype::BF16, 0x7fc0)]
    {
        for (k_poison, v_poison, q_poison) in [
            (None, None, Some(f32::NAN)),
            (None, None, Some(f32::INFINITY)),
            (None, None, Some(f32::NEG_INFINITY)),
            (None, Some(rows - 1), None),
            (None, Some(SINK_ROWS), None),
            (Some(SINK_ROWS), None, None),
        ]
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
            if let Some(poison) = q_poison {
                q[9] = poison;
            }
            let cache = cache(KvQuant::SealedTq4, Device::Gpu, kd, &[1, 1, rows, d], &k, &v)?;
            let q = array(&q, &[1, 1, 1, d], Device::Gpu, qd)?;
            let r = DyadicRope::try_new(d, vec![], false)?;
            let budget = if v_poison == Some(SINK_ROWS) { blocks } else { 2 };
            let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(budget), 0, 1, r)?;
            let out = state.try_decode_metal(planes(&cache)?, &q, (rows - 1) as u32, 0.125, ExecMode::Fast)?;
            assert_eq!(out.to_bits()?, vec![bits; d]);
            let route = state.route_gpu.as_ref().ok_or_else(|| Error::Internal("missing route".into()))?.to_bits()?;
            let selected = &route[route_ops::HEADER..];
            assert_eq!(selected.len(), budget);
            assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(selected.iter().all(|&id| (id as usize) < blocks));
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

fn route_params(blocks: usize) -> crate::kvcache::tq4::sealed::Attention {
    use reference::tq4::CodeWidth::Four;
    crate::kvcache::tq4::sealed::Attention {
        scale: 0, layer: 0, offset: 0, sealed: blocks as u32, fresh_start: 0,
        k_width: Four, v_width: Four, relative: false, gated: false, fast: true, rotary_half_plus_one: 0,
    }
}

#[test]
fn dyadic_metal_route_matches_cpu_across_chunks_and_gqa_tiles() -> Result<()> {
    let hkv = 2;
    let header = route_ops::HEADER;
    for dim in WIDTHS {
        for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            for (gqa, blocks, budget) in [
                (1, 23, 4), (4, 2048, 16), (8, 2061, 32), (20, 4109, 16),
                (1, 0, 1), (4, 133, 133), (4, 137, 129), (1, 133, 128),
            ] {
                let k = budget.min(blocks);
                let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(budget), 0, hkv, rope(dim, true)?)?;
                let mut rng = Rng::new(319);
                for _ in 0..blocks {
                    let words: Vec<_> = (0..hkv * dim / 32).map(|_| rng.next_u64() as u32).collect();
                    state.sketches.append(&words);
                }
                let shape = [1, hkv * gqa, 1, dim];
                let mut history = vec![0; hkv * header];
                if blocks > 4096 {
                    for head in history.chunks_exact_mut(header) {
                        // A malformed length must use the fixed 128-word history on both substrates.
                        head[0] = u32::MAX;
                        for (id, dst) in (blocks - 128..blocks).zip(&mut head[2..]) {
                            *dst = id as u32;
                        }
                    }
                }
                let prior = Array::from_indices(&history, &[hkv, header], Device::Gpu)?;
                let (mut gpu_prior, mut cpu_prior) = (prior.clone(), prior);
                for seed in [777, 888, 999] {
                    let q = array(&sample(hkv * gqa * dim, seed), &shape, Device::Gpu, dtype)?;
                    let got = state.next_route(&q, Some(&gpu_prior), blocks + 4, route_params(blocks))?;
                    assert_eq!(got.is_evaluated(), k > 128 && k < blocks);
                    let expected = route_ops::host_route(&q, &cpu_prior, &state.sketches, &state.rope, k)?;
                    for (got, want) in got.to_bits()?.chunks_exact(header + k)
                        .zip(expected.to_bits()?.chunks_exact(header + k))
                    {
                        assert_eq!(got[0], want[0]);
                        assert_eq!(&got[2..], &want[2..], "D={dim} {dtype:?} GQA={gqa} blocks={blocks} k={k}");
                        assert!((f32::from_bits(got[1]) - f32::from_bits(want[1])).abs() <= 1e-6);
                        assert!(got[header..].windows(2).all(|p| p[0] < p[1]));
                        assert!(got[header..].iter().all(|&id| (id as usize) < blocks));
                    }
                    gpu_prior = got;
                    cpu_prior = expected;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn dyadic_route_rejects_bad_state_and_buffer_sizes() -> Result<()> {
    for size in [usize::MAX, 256] {
        assert!(matches!(route_ops::route_words(8, size, 16, 64), Err(Error::Unsupported(msg))
            if msg == "dyadic routing buffer exceeds Metal allocation limit"));
    }
    let dim = 64;
    let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(2), 0, 1, rope(dim, false)?)?;
    let q = array(&[0.0; 64], &[1, 1, 1, dim], Device::Gpu, Dtype::F32)?;
    let bad = Array::from_indices(&[0; 129], &[1, 129], Device::Gpu)?;
    assert!(matches!(state.next_route(&q, Some(&bad), 0, route_params(0)), Err(Error::Unsupported(msg))
        if msg == "dyadic route state shape or dtype mismatch"));
    let bad = q.try_reshape(&[1, 64])?;
    bad.eval()?;
    assert!(matches!(state.next_route(&q, Some(&bad), 0, route_params(0)), Err(Error::Unsupported(msg))
        if msg == "dyadic route state shape or dtype mismatch"));
    for q_heads in [1, 3] {
        let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(2), 0, 2, rope(dim, false)?)?;
        let query = array(&vec![0.0; q_heads * dim], &[1, q_heads, 1, dim], Device::Gpu, Dtype::F32)?;
        let route = state.next_route(&query, None, 0, route_params(0))?;
        assert!(matches!(route.eval(), Err(Error::Unsupported(msg))
            if msg == "dyadic route state shape or dtype mismatch"));
    }
    Ok(())
}

#[test]
fn dyadic_split_schedule_and_block_moments_limits() -> Result<()> {
    for (dim, tile) in [(64, 4), (128, 4), (256, 2), (512, 1)] {
        assert_eq!(tile_splits(dim, 0), (tile, 1));
        assert_eq!(tile_splits(dim, 7), (tile, 8));
        assert_eq!(tile_splits(dim, 1024), (tile, 256 / tile));
    }
    Ok(())
}

#[test]
fn dyadic_metal_slabbed_sync_matches_scalar_reconstruction() -> Result<()> {
    use super::attention::Rows;
    use super::moments::{DyadicSummaryNode, Moments};

    let (dim, heads, blocks) = (64, 2, 259);
    let len = SINK_ROWS + blocks * SEAL_ROWS;
    let sample = sample(heads * len * dim, 61);
    let cache = cache(KvQuant::TqK3V2, Device::Gpu, Dtype::BF16, &[1, heads, len, dim], &sample, &sample)?;
    let (k, v) = planes(&cache)?;
    let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(16), 0, heads, rope(dim, true)?)?;
    let rows = Rows::new(&state, k, v, len, Device::Gpu)?;
    let mut scalar = Vec::new();
    for block in 0..blocks {
        let mut moments = Vec::new();
        for head in 0..heads {
            let (k, v) = rows.block(head, block, &state.rope, true)?;
            let mut m = Moments::empty(dim);
            for (i, (k, v)) in k.chunks_exact(dim).zip(v.chunks_exact(dim)).enumerate() {
                m.push((DyadicLayerState::block_start(block) + i) as f32, k, v);
            }
            moments.push(m);
        }
        DyadicSummaryNode::push_block(&mut scalar, block, moments);
    }
    state.sync(&rows, blocks, true)?;
    assert_eq!(state.sketches.blocks(), blocks);
    assert_eq!(state.nodes.len(), scalar.len());
    for (a, b) in state.nodes.iter().zip(&scalar) {
        assert_eq!((a.start, a.blocks), (b.start, b.blocks));
        for (a, b) in a.heads.iter().zip(&b.heads) {
            assert_eq!((a.mass, a.position.to_bits()), (b.mass, b.position.to_bits()));
            for (a, b) in [(&a.key, &b.key), (&a.value, &b.value), (&a.key_m2, &b.key_m2)] {
                assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    Ok(())
}
