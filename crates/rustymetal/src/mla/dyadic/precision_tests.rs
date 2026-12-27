use super::*;
use crate::Device;
use kernels::metal::MTLSize;
use reference::check::assert_max_diff_le;

use super::tests::{metadata, values};

const YARN: Scaling = Scaling::Yarn {
    factor: 4.0,
    original_max_position_embeddings: 4096.0,
    beta_fast: 32.0,
    beta_slow: 1.0,
    truncate: true,
    attention_factor: 1.2,
};

fn evaluate(
    dev: Device,
    q: &Array,
    kv: &Array,
    rotary: &Rotary<'_>,
    blocks: usize,
    budget: usize,
) -> Result<Array> {
    let q = Array::from_slice(&q.to_vec()?, q.shape(), dev)?.try_astype(q.dtype())?;
    let kv = Array::from_slice(&kv.to_vec()?, kv.shape(), dev)?.try_astype(kv.dtype())?;
    build(&q, &kv, &super::tests::metadata(&kv, blocks, rotary)?, budget, 0.125)
}

#[test]
fn mla_dyadic_32k_one_node_matches_cpu_at_k32() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: false };
    let blocks = 512usize;
    let rows = SINK + blocks * PAGE + 1;
    let kv = Array::from_slice(&values(rows * WIDTH, 143), &[1, 1, rows, WIDTH], Device::Cpu)?;
    let q = Array::from_slice(&values(8 * WIDTH, 287), &[1, 8, 1, WIDTH], Device::Cpu)?;
    let cpu_meta = metadata(&kv, blocks, &rotary)?;
    assert_eq!(cpu_meta[1].shape(), [1, 1, MOMENT]);
    let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 32)?.to_vec()?;
    let cpu = build(&q, &kv, &cpu_meta, 32, 0.125)?.to_vec()?;
    assert_max_diff_le(&gpu, &cpu, 1e-4, "dyadic MLA 32K, one node, k=32");
    Ok(())
}

fn gpu_residuals(tree: &Array, blocks: usize, ids: &[u32]) -> Result<Vec<f32>> {
    let ctx = crate::context()?;
    tree.eval()?;
    let storage = tree.storage().ok_or_else(|| Error::Internal("missing test tree storage".into()))?;
    let route = ctx.buffer(ids)?;
    let nodes = blocks.count_ones() as usize;
    let output = ctx.empty::<u32>(nodes * MOMENT)?;
    let coeff = ctx.buffer(&[0u32; tree::COEFFS])?;
    let factors = ctx.empty::<f32>(nodes * ROTARY / 2 * 4)?;
    let mut params: Vec<_> = [8, (SINK + blocks * PAGE + 1) as u32, blocks as u32, ids.len() as u32, nodes as u32, 8, 1, 0]
        .into_iter().flat_map(u32::to_ne_bytes).collect();
    params.extend(0u64.to_ne_bytes()); // KV stride is unused by the moments pass.
    params.extend([tree.shape()[1] as u32, super::tree::RECORD as u32].into_iter().flat_map(u32::to_ne_bytes));
    params.extend([0u8; 16]);
    let pso = ctx.pipeline("t1_mla_dyadic_moments")?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        enc.set_buffer(0, storage.buffer(), 0);
        enc.set_buffer(1, &route, 0);
        enc.set_buffer(2, &output, 0);
        enc.set_bytes(3, &params);
        enc.set_buffer(4, &coeff, 0);
        enc.set_buffer(5, &factors, 0);
        enc.dispatch_threadgroups(MTLSize::new(WIDTH / 32, nodes, 1), MTLSize::x(128));
        Ok(())
    })?;
    Ok(output.to_vec::<u32>(0, nodes * MOMENT)?.into_iter().map(f32::from_bits).collect())
}

#[test]
fn mla_dyadic_533_pages_preserves_narrow_outlier_moments_and_empty_node() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: true };
    let blocks = 533usize;
    let rows = SINK + blocks * PAGE + 1;
    let mut latent = vec![0.0; rows * WIDTH];
    for page in 0..blocks {
        for r in 0..PAGE {
            latent[(SINK + page * PAGE + r) * WIDTH] = match (page, r % 2) {
                (529, 0) => -0.1875,
                (529, _) => -0.0625,
                (528 | 530 | 531, 0) => 1000.0,
                (528 | 530 | 531, _) => -800.0,
                _ => 0.03125,
            };
        }
    }
    let kv_cpu = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?;
    let kv_gpu = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Gpu)?;
    let cpu_meta = metadata(&kv_cpu, blocks, &rotary)?;
    let gpu_meta = metadata(&kv_gpu, blocks, &rotary)?;
    let coeff = cpu_meta[2].to_bits()?;
    let forest: Vec<_> = cpu_meta[1].to_bits()?.into_iter().map(f32::from_bits).collect();
    let phase = tree::Phase::new(&coeff);
    let mut query = vec![0.0; WIDTH];
    query[0] = 0.01;
    let ids = route::select(&[route::sketch(&query, &coeff); 8], &cpu_meta[0].to_bits()?, 32);
    assert_eq!(&ids[28..], &[528, 530, 531, 532]);
    let ids_gpu: Vec<_> = ids.iter().map(|&page| page as u32).collect();
    let gpu = gpu_residuals(&gpu_meta[0], blocks, &ids_gpu)?;
    let cpu = attention::residuals(&latent, &forest, &ids, &phase);
    let mut mean = [0.0; WIDTH];
    let mut var = [0.0; WIDTH];
    // The retained page alternates between two exactly representable samples.
    mean[0] = -0.125;
    var[0] = 0.00390625;
    for residual in [&gpu, &cpu] {
        let nodes = residual.as_chunks::<MOMENT>().0;
        assert_eq!(tree::count(&nodes[3]), 0);
        assert_eq!(tree::count(&nodes[2]), PAGE);
        assert_eq!(nodes[2][tree::POS], (SINK + 529 * PAGE) as f32 + 31.5);
        assert_max_diff_le(&nodes[2][..WIDTH], &mean, 1e-5, "retained page mean");
        let actual_var: Vec<_> = nodes[2][WIDTH..2 * WIDTH].iter().map(|m2| m2 / PAGE as f32).collect();
        assert_max_diff_le(&actual_var, &var, 5e-5, "retained page variance");
    }
    let run = |dev, kv: &Array, meta: &[Array]| -> Result<Vec<f32>> {
        let q = Array::from_slice(&query.repeat(8), &[1, 8, 1, WIDTH], dev)?;
        build(&q, kv, meta, 32, 0.125)?.to_vec()
    };
    assert_max_diff_le(&run(Device::Gpu, &kv_gpu, &gpu_meta)?, &run(Device::Cpu, &kv_cpu, &cpu_meta)?, 1e-4,
        "dyadic MLA 533 pages with selected outliers");
    Ok(())
}

#[test]
fn mla_dyadic_wide_node_centroid_keeps_low_page_index_bits() -> Result<()> {
    let blocks = 8192usize;
    let packed = Array::from_indices(
        &vec![0; blocks * tree::RECORD], &[1, blocks, tree::RECORD], Device::Gpu,
    )?;
    // This selected index leaves an odd index sum above 2^24.
    let selected = 6081;
    let residual = gpu_residuals(&packed, blocks, &[selected])?;
    let kept_sum = blocks * (blocks - 1) / 2 - selected as usize;
    let wanted = (SINK as f64 + 31.5 + PAGE as f64 * kept_sum as f64 / (blocks - 1) as f64) as f32;
    assert_eq!(residual[tree::POS].to_bits(), wanted.to_bits());
    Ok(())
}

#[test]
fn mla_dyadic_rotary_matches_cpu_at_128k_with_yarn_split_halves() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &YARN, interleaved: false, nope: false };
    let blocks = 2048;
    let rows = SINK + blocks * PAGE + 3;
    let mut latent = vec![0.0; rows * WIDTH];
    for row in latent.as_chunks_mut::<WIDTH>().0 {
        row[0] = 0.01;
    }
    // Identical page sketches favor the last block. Rotary signal in both the
    // selected page and its neighbor makes the downdate and summary visible.
    let freq = reference::rope::inv_freq(ROTARY, rotary.theta, rotary.scaling, 0)[1];
    for r in rows - 2 * PAGE - 3..rows - 3 {
        let (s, c) = reference::rope::sin_cos_f64(r as f64 * freq);
        latent[r * WIDTH] = 2.0;
        latent[r * WIDTH + CONTENT + 1] = (4.0 * c * YARN.attention_factor()) as f32;
        latent[r * WIDTH + CONTENT + 1 + ROTARY / 2] = (4.0 * s * YARN.attention_factor()) as f32;
    }
    let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?;
    drop(latent);
    let mut query = vec![0.0; WIDTH];
    query[CONTENT + 1] = 20.0;
    let q = Array::from_slice(&query.repeat(8), &[1, 8, 1, WIDTH], Device::Cpu)?;
    let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    let cpu = evaluate(Device::Cpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    assert_max_diff_le(&gpu, &cpu, 1e-4, "dyadic MLA 128K YaRN split-half rotary");
    Ok(())
}

#[test]
fn mla_dyadic_nope_matches_cpu() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &YARN, interleaved: false, nope: true };
    let blocks = 3;
    let rows = SINK + blocks * PAGE + 2;
    let mut rng = reference::rng::Rng::new(41);
    let mut values = |n| (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect::<Vec<_>>();
    let q = Array::from_slice(&values(8 * WIDTH), &[1, 8, 1, WIDTH], Device::Cpu)?;
    let kv = Array::from_slice(&values(rows * WIDTH), &[1, 1, rows, WIDTH], Device::Cpu)?;
    let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    let cpu = evaluate(Device::Cpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    assert_max_diff_le(&gpu, &cpu, 1e-4, "dyadic MLA no-RoPE");
    Ok(())
}

#[test]
fn mla_dyadic_phase_reduction_stays_accurate_at_block_limit() {
    let pos = (MAX_BLOCKS * PAGE + SINK) as f32;
    for freq in [1.0, 0.7498942093324559, 0.0001333521432163324] {
        let cycles = freq / core::f64::consts::TAU;
        let hi = cycles as f32;
        let lo = (cycles - f64::from(hi)) as f32;
        let got = f64::from(tree::phase_angle(pos, (hi, lo)));
        let want = (f64::from(pos) * freq).rem_euclid(core::f64::consts::TAU);
        assert!((got - want).abs() <= 1e-6, "{freq}: {got} vs {want}");
    }
}

#[test]
fn mla_dyadic_nonfinite_exact_and_summary_inputs_produce_canonical_nan() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: false };
    let (blocks, h) = (3, 8);
    let rows = SINK + blocks * PAGE + 1;
    for (dtype, poison) in [
        (Dtype::F32, f32::from_bits(0x7fc01234)),
        (Dtype::F16, f32::INFINITY),
        (Dtype::BF16, f32::NEG_INFINITY),
    ] {
        let mut q = vec![1.0; h * WIDTH];
        q[WIDTH - 1] = poison;
        let mut kv = vec![0.0; 4 * rows * WIDTH];
        kv[19] = poison; // An exact sink value, outside lane zero.
        kv[(rows + SINK) * WIDTH + CONTENT + 13] = poison; // Residual rotary variance.
        kv[(2 * rows + SINK + 2 * PAGE) * WIDTH + 33] = poison; // Selected or residual content value.
        let q = Array::from_slice(&q.repeat(4), &[4, h, 1, WIDTH], Device::Cpu)?.try_astype(dtype)?;
        let kv = Array::from_slice(&kv, &[4, 1, rows, WIDTH], Device::Cpu)?.try_astype(dtype)?;
        for dev in [Device::Cpu, Device::Gpu] {
            let bits = evaluate(dev, &q, &kv, &rotary, blocks, 1)?.to_bits()?;
            let nan = dtype.canonical_nan().ok_or_else(|| Error::Internal("non-float test dtype".into()))?;
            for (head, row) in bits.as_chunks::<CONTENT>().0.iter().enumerate() {
                let expected = if head <= 3 * h { nan } else { 0 };
                assert!(row.iter().all(|&v| v == expected), "{device:?} {dtype:?} head {head}", device = dev);
            }
        }
    }
    Ok(())
}

#[test]
fn mla_dyadic_matrix_long_context_matches_cpu_and_repeats_bit_exactly() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: false, nope: false };
    for (heads, blocks, tail, q_dt, kv_dt, tolerance) in [
        (20, 512, 7, Dtype::F16, Dtype::F16, 1e-3),
        (20, 533, 64, Dtype::BF16, Dtype::BF16, 1e-3),
        (128, 512, 5, Dtype::BF16, Dtype::BF16, 1e-3),
        (128, 533, 3, Dtype::F32, Dtype::F32, 1e-4),
        (128, 533, 15, Dtype::F32, Dtype::F16, 1e-3),
        (20, 512, 7, Dtype::F32, Dtype::BF16, 1e-3),
    ] {
        let rows = SINK + blocks * PAGE + tail;
        let q = values(heads * WIDTH + 1, 126);
        let kv = values((rows + 3) * WIDTH, 727);
        let run = |dev| -> Result<(Array, Array)> {
            let q = Array::from_slice(&q, &[q.len()], dev)?.try_astype(q_dt)?
                .try_slice(0, 1, q.len())?.try_reshape(&[1, heads, 1, WIDTH])?;
            assert_eq!(q.offset(), 1);
            let kv = Array::from_slice(&kv, &[1, 1, rows + 3, WIDTH], dev)?
                .try_astype(kv_dt)?
                .try_slice(2, 0, rows)?;
            let packed = metadata(&kv, blocks, &rotary)?;
            Ok((build(&q, &kv, &packed, 32, 0.125)?, build(&q, &kv, &packed, 32, 0.125)?))
        };
        let (cpu, _) = run(Device::Cpu)?;
        let (gpu, replay) = run(Device::Gpu)?;
        let label = format!("{heads} heads, {blocks} pages, {tail} tail rows, {q_dt:?}/{kv_dt:?}");
        assert_max_diff_le(&gpu.to_vec()?, &cpu.to_vec()?, tolerance, &label);
        assert_eq!(gpu.to_bits()?, replay.to_bits()?, "{label}");
    }
    Ok(())
}

#[test]
fn mla_dyadic_zero_weight_split_ignores_bf16_numerator_overflow_but_propagates_input_poison() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: true };
    let (heads, blocks) = (20, 3);
    let rows = SINK + blocks * PAGE + 1;
    let selected = SINK + 2 * PAGE;
    let coeff = reference::tq4::sign_mask(0, 0, 0, false).map_err(Error::InvalidArgument)?;
    let sign = if coeff & 1 == 0 { -1.0 } else { 1.0 };
    let mut query = vec![0.0; WIDTH];
    query[0] = sign;
    let mut latent = vec![0.0; rows * WIDTH];
    for row in latent[..SINK * WIDTH].as_chunks_mut::<WIDTH>().0 {
        row[0] = 1024.0 * sign;
    }
    for row in latent[selected * WIDTH..(selected + PAGE) * WIDTH].as_chunks_mut::<WIDTH>().0 {
        row[447] = f32::from_bits(0x7f000000); // 2^127, finite in BF16.
    }
    for q_dt in [Dtype::BF16, Dtype::F32] {
        let run = |dev| -> Result<(Vec<f32>, Vec<u32>)> {
            let q = Array::from_slice(&query.repeat(heads), &[1, heads, 1, WIDTH], dev)?.try_astype(q_dt)?;
            let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], dev)?.try_astype(Dtype::BF16)?;
            let packed = metadata(&kv, blocks, &rotary)?;
            if dev == Device::Cpu {
                let coeff = packed[2].to_bits()?;
                assert_eq!(route::select(&[route::sketch(&query, &coeff)], &packed[0].to_bits()?, 1), [2]);
            }
            let finite = build(&q, &kv, &packed, 1, 0.125)?.to_vec()?;
            let mut poisoned = latent.clone();
            // Keep the sealed sketch so the same zero-scaled split sees a non-finite input.
            poisoned[selected * WIDTH + 447] = f32::INFINITY;
            let kv = Array::from_slice(&poisoned, &[1, 1, rows, WIDTH], dev)?.try_astype(Dtype::BF16)?;
            let bits = build(&q, &kv, &packed, 1, 0.125)?.to_bits()?;
            Ok((finite, bits))
        };
        let (cpu, cpu_poison) = run(Device::Cpu)?;
        let (gpu, gpu_poison) = run(Device::Gpu)?;
        assert_max_diff_le(&gpu, &cpu, 1e-3, q_dt.name());
        for (head, row) in gpu.as_chunks::<CONTENT>().0.iter().enumerate() {
            assert_eq!(row[0], 1024.0 * sign, "head {head}");
            assert_eq!(row[447].to_bits(), 0, "head {head}");
        }
        let nan = q_dt.canonical_nan().ok_or_else(|| Error::Internal("non-float test dtype".into()))?;
        assert!(cpu_poison.iter().chain(&gpu_poison).all(|&v| v == nan));
    }
    Ok(())
}

#[test]
fn mla_dyadic_matrix_keeps_independent_qk_stripe_folds() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: true };
    let (heads, blocks) = (8, 3);
    let rows = SINK + blocks * PAGE + 1;
    let v = f32::from_bits(0x7f000000); // 2^127, BF16 0x7f00.
    let mut latent = vec![0.0; rows * WIDTH];
    for (channel, value) in [(0, -v), (64, v), (72, v), (136, -v)] {
        latent[channel] = value;
    }
    let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?.try_astype(Dtype::BF16)?;
    let run = |dev, channels: &[usize]| -> Result<Array> {
        let mut query = vec![0.0; heads * WIDTH];
        for &channel in channels {
            query[channel] = 1.0;
        }
        let q = Array::from_slice(&query, &[1, heads, 1, WIDTH], Device::Cpu)?;
        evaluate(dev, &q, &kv, &rotary, blocks, 1)
    };
    for dev in [Device::Cpu, Device::Gpu] {
        let baseline = run(dev, &[])?.to_bits()?;
        let cancelled = run(dev, &[0, 64, 72, 136])?.to_bits()?;
        assert_eq!(cancelled, baseline, "{dev:?}: cancelled sink score must equal the zero-query score");
        assert!(cancelled.iter().all(|&bits| f32::from_bits(bits).is_finite()));
        assert_ne!(cancelled[64], 0);
        let overflow = run(dev, &[64, 72])?.to_bits()?;
        assert!(overflow[..CONTENT].iter().all(|&bits| Some(bits) == Dtype::F32.canonical_nan()));
        assert_eq!(overflow[CONTENT..], baseline[CONTENT..], "{dev:?}: sibling heads");
    }
    Ok(())
}

#[test]
fn mla_dyadic_scalar_replays_overflowing_simd_groups_in_exact_row_order() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: true };
    let blocks = 2;
    let rows = SINK + blocks * PAGE + 1;
    let q = Array::from_slice(&[0.0; WIDTH], &[1, 1, 1, WIDTH], Device::Cpu)?;
    let mut latent = vec![0.0; rows * WIDTH];
    for (r, row) in latent[..SINK * WIDTH].as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        row[447] = f32::from_bits(0x7e800000 | ((r as u32 & 1) << 31)); // Alternating ±2^126.
    }
    let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?;
    let cpu = evaluate(Device::Cpu, &q, &kv, &rotary, blocks, 1)?.to_bits()?;
    let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 1)?.to_bits()?;
    assert_eq!(cpu, vec![0; CONTENT]);
    assert_eq!(gpu, cpu);
    Ok(())
}

#[test]
fn mla_dyadic_selected_peak_does_not_replace_sinks_tail_anchor() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: true };
    let (heads, blocks) = (20, 3);
    let rows = SINK + blocks * PAGE + 3;
    let mut q = vec![0.0; WIDTH];
    q[0] = 8.0;
    let mut latent = vec![0.0; rows * WIDTH];
    for (i, row) in latent.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let (score, value) = match i {
            ..SINK => (0.125, 0.0),
            i if i < SINK + 2 * PAGE => (0.5, 8.0),
            i if i < rows - 3 => (5.0, 0.0),
            _ => (1.5, 0.0),
        };
        row[0] = score;
        row[447] = value;
    }
    for (dt, tolerance) in [(Dtype::F32, 1e-4), (Dtype::F16, 1e-3), (Dtype::BF16, 1e-3)] {
        let q = Array::from_slice(&q.repeat(heads), &[1, heads, 1, WIDTH], Device::Cpu)?.try_astype(dt)?;
        let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?.try_astype(dt)?;
        let packed = metadata(&kv, blocks, &rotary)?;
        let coeff = packed[2].to_bits()?;
        assert_eq!(route::select(&[route::sketch(&q.to_vec()?[..WIDTH], &coeff)], &packed[0].to_bits()?, 1), [2]);
        let cpu = build(&q, &kv, &packed, 1, 0.125)?.to_vec()?;
        assert!((0.16..0.18).contains(&cpu[447]), "sinks/tail gate probe: {}", cpu[447]);
        let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
        assert_max_diff_le(&gpu, &cpu, tolerance, "split tail anchor with a higher selected-page score");
    }
    Ok(())
}

#[test]
fn mla_dyadic_matrix_tail_poison_canonicalizes_head_without_poisoning_neighbors() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: true };
    let (heads, blocks) = (20, 7);
    let rows = SINK + blocks * PAGE + 64;
    for dt in [Dtype::F16, Dtype::BF16] {
        let mut q = vec![0.0; 2 * heads * WIDTH];
        q[(heads - 1) * WIDTH + WIDTH - 1] = f32::INFINITY;
        let mut kv = vec![0.0; 2 * rows * WIDTH];
        kv[(2 * rows - 1) * WIDTH + 453] = f32::NEG_INFINITY;
        let q = Array::from_slice(&q, &[2, heads, 1, WIDTH], Device::Cpu)?.try_astype(dt)?;
        let kv = Array::from_slice(&kv, &[2, 1, rows, WIDTH], Device::Cpu)?.try_astype(dt)?;
        let nan = dt.canonical_nan().ok_or_else(|| Error::Internal("non-float test dtype".into()))?;
        for dev in [Device::Cpu, Device::Gpu] {
            let bits = evaluate(dev, &q, &kv, &rotary, blocks, 5)?.to_bits()?;
            for (head, out) in bits.as_chunks::<CONTENT>().0.iter().enumerate() {
                let expected = if head >= heads - 1 { nan } else { 0 };
                assert!(out.iter().all(|&bits| bits == expected), "{dev:?} {dt:?} head {head}");
            }
        }
    }
    Ok(())
}

#[test]
fn mla_dyadic_unaligned_native_views_use_scalar_gather_across_batch_stride() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: false };
    let (heads, blocks) = (20, 12);
    let rows = SINK + blocks * PAGE + 9;
    let stride = rows * WIDTH + 1;
    let latent = values(2 * stride + 1, 982);
    let query = values(2 * heads * WIDTH + 1, 123);
    for dt in [Dtype::F16, Dtype::BF16] {
        let run = |dev| -> Result<Array> {
            let q = Array::from_slice(&query, &[query.len()], dev)?
                .try_astype(dt)?
                .try_slice(0, 1, query.len())?
                .try_reshape(&[2, heads, 1, WIDTH])?;
            let kv = Array::from_slice(&latent, &[latent.len()], dev)?.try_astype(dt)?;
            kv.eval()?;
            let storage = kv.storage().ok_or_else(|| Error::Internal("missing test KV storage".into()))?;
            let kv = Array::from_storage_view(
                storage, dt, vec![2, 1, rows, WIDTH],
                vec![stride as isize, stride as isize, WIDTH as isize, 1], 1, dev,
            )?;
            assert_eq!(q.offset(), 1);
            assert_eq!(kv.offset(), 1);
            assert_eq!(kv.strides()[0], stride as isize);
            build(&q, &kv, &metadata(&kv, blocks, &rotary)?, 9, 0.125)
        };
        assert_max_diff_le(&run(Device::Gpu)?.to_vec()?, &run(Device::Cpu)?.to_vec()?, 1e-3, dt.name());
    }
    Ok(())
}

#[test]
fn mla_dyadic_merge_propagates_late_stripe_and_empty_split_poison() -> Result<()> {
    let ctx = crate::context()?;
    let q = ctx.buffer(&[0.0f32; 3 * WIDTH])?;
    let coeff = ctx.buffer(&[0u32; tree::COEFFS])?;
    let residual = ctx.buffer(&[0u32; MOMENT])?;
    let factors = ctx.buffer(&[f32::NAN; ROTARY / 2 * 4])?;
    let mut parts = [0.0; 6 * (CONTENT + 4)];
    for part in parts.as_chunks_mut::<{ CONTENT + 4 }>().0 {
        part[CONTENT + 1] = 1.0;
    }
    parts[CONTENT + 4 + 447] = f32::INFINITY;
    parts[5 * (CONTENT + 4) + CONTENT + 1] = 0.0;
    parts[5 * (CONTENT + 4) + CONTENT + 3] = 1.0;
    let partial = ctx.buffer(&parts)?;
    let out = ctx.empty::<u32>(3 * CONTENT)?;
    let params: Vec<_> = [3, 0, 0, 0, 1, 8, 2, 1.0f32.to_bits(), 0, 0, 0, 0, 0, 0, 0, 0]
        .into_iter().flat_map(u32::to_ne_bytes).collect();
    let pso = ctx.pipeline("t1_mla_dyadic_merge_f32")?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        for (i, buffer) in [&q, &coeff, &residual, &partial, &out].into_iter().enumerate() {
            enc.set_buffer(i, buffer, 0);
        }
        enc.set_bytes(5, &params);
        enc.set_buffer(6, &factors, 0);
        enc.dispatch_threadgroups(MTLSize::x(3), MTLSize::x(128));
        Ok(())
    })?;
    let bits = out.to_vec::<u32>(0, 3 * CONTENT)?;
    for (head, row) in bits.as_chunks::<CONTENT>().0.iter().enumerate() {
        let expected = if head == 1 { 0 } else { 0x7fc00000 };
        assert!(row.iter().all(|&v| v == expected), "head {head}");
    }
    Ok(())
}
