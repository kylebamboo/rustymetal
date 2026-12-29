use super::attention::dirichlet;
use super::moments::Moments;
use super::routing::{LruRouteState, SignSketchTable, sign_words, sketch};
use super::*;
use crate::kvcache::{KvCache, KvCacheConfig, KvPlane, KvQuant};
use crate::{Array, Device, Dtype};
use reference::check::max_abs_diff;
use reference::rng::Rng;
use reference::tq4::SEAL_ROWS;

fn sample_moments(range: std::ops::Range<usize>) -> Moments {
    let mut m = Moments::empty(2);
    for p in range {
        let x = (p % 11) as f32 / 16.0;
        let y = (p % 7) as f32 / 8.0;
        m.push(p as f32, &[x, y], &[-y, 2.0 * x]);
    }
    m
}

fn assert_moments(a: &Moments, b: &Moments, tol: f32) {
    assert_eq!(a.mass, b.mass);
    assert!((a.position - b.position).abs() < tol);
    assert!(max_abs_diff(&a.key, &b.key) < tol);
    assert!(max_abs_diff(&a.value, &b.value) < tol);
    assert!(max_abs_diff(&a.key_m2, &b.key_m2) < tol);
}

#[test]
fn dyadic_welford_merge_matches_two_pass_population() {
    let mut merged = sample_moments(0..23);
    merged.merge(&sample_moments(23..64));
    let (mut k, mut v, mut positions) = ([0.0; 2], [0.0; 2], 0.0);
    let samples: Vec<_> = (0..64).map(|p| ((p % 11) as f32 / 16.0, (p % 7) as f32 / 8.0)).collect();
    for (p, &(x, y)) in samples.iter().enumerate() {
        k[0] += x / 64.0;
        k[1] += y / 64.0;
        v[0] -= y / 64.0;
        v[1] += 2.0 * x / 64.0;
        positions += p as f32 / 64.0;
    }
    let mut m2 = [0.0; 2];
    for (x, y) in samples {
        m2[0] += (x - k[0]).powi(2);
        m2[1] += (y - k[1]).powi(2);
    }
    let want = Moments { mass: 64, position: positions, key: k.to_vec(), value: v.to_vec(), key_m2: m2.to_vec() };
    assert_moments(&merged, &want, 1e-5);
    merged.merge(&Moments::empty(2));
    let mut empty = Moments::empty(2);
    empty.merge(&merged);
    assert_moments(&empty, &merged, 1e-5);
}

#[test]
fn dyadic_welford_inverse_and_roundoff_clamp() {
    let a = sample_moments(0..64);
    let b = sample_moments(64..128);
    let mut combined = a.clone();
    combined.merge(&b);
    assert_moments(&combined.remainder(&b).unwrap(), &a, 1e-4);
    assert_moments(&combined.remainder(&Moments::empty(2)).unwrap(), &combined, 1e-4);
    assert!(combined.remainder(&combined).is_none());
    assert!(a.remainder(&combined).is_none());
    let mut near = combined.clone();
    near.key_m2[0] = 0.0; // cancellation can make the computed residual M2 negative
    assert_eq!(near.remainder(&b).unwrap().key_m2[0].to_bits(), 0);
}

#[test]
fn dyadic_forest_partitions_whole_sealed_blocks_and_mass() {
    let dense = SINK_ROWS + 19;
    for blocks in [0_usize, 1, 2, 3, 7, 15, 16, 33, 127, 2048] {
        let block_moments: Vec<_> = (0..blocks)
            .map(|b| {
                let start = DyadicLayerState::block_start(b);
                sample_moments(start..start + SEAL_ROWS)
            })
            .collect();
        let mut forest = Vec::new();
        for (block, moments) in block_moments.iter().enumerate() {
            DyadicSummaryNode::push_block(&mut forest, block, vec![moments.clone()]);
        }
        assert_eq!(forest.len(), blocks.count_ones() as usize);
        assert!(forest.len() <= blocks.max(1).ilog2() as usize + 1);
        for cadence in [1, 3, 17] {
            let mut cursor = 0;
            let mut selected = 0;
            let mut residual = 0;
            for node in &forest {
                assert_eq!(node.start, cursor);
                assert!(node.blocks.is_power_of_two());
                assert_eq!(node.start % node.blocks, 0);
                assert_eq!(node.heads[0].mass, node.blocks * SEAL_ROWS);
                cursor += node.blocks;
                let mut removed = Moments::empty(2);
                for b in (node.start..cursor).filter(|b| b % cadence == 0) {
                    removed.merge(&block_moments[b]);
                }
                selected += removed.mass;
                residual += node.heads[0].remainder(&removed).map_or(0, |m| m.mass);
            }
            assert_eq!(cursor, blocks);
            assert_eq!(dense + selected + residual, dense + blocks * SEAL_ROWS);
            if cadence == 1 {
                assert_eq!(residual, 0);
            }
        }
    }
}

#[test]
fn dyadic_dirichlet_damping_reduces_rotary_phase_error() {
    let mass = 512;
    for pair in [0, 2, 4, 6, 8, 10] {
        let theta = 1_000_000_f64.powf(-2.0 * f64::from(pair) / 128.0) as f32;
        let center = 173.0;
        let (s, c) = (center * theta).sin_cos();
        let (mut sum_c, mut sum_s) = (0.0_f64, 0.0_f64);
        for j in 0..mass {
            let phase = (f64::from(center) + j as f64 - (mass - 1) as f64 / 2.0) * f64::from(theta);
            let (sin, cos) = phase.sin_cos();
            sum_c += cos / mass as f64;
            sum_s += sin / mass as f64;
        }
        let err = |gain: f32| (f64::from(gain * c) - sum_c).hypot(f64::from(gain * s) - sum_s);
        assert!(5.0 * err(dirichlet(mass, theta)) < err(1.0), "theta={theta}");
    }
    assert_eq!(dirichlet(1, 1.0), 1.0);
    assert_eq!(dirichlet(512, 1e-12), 1.0);
}

#[test]
fn dyadic_symmetric_projection_improves_needle_recall() -> Result<()> {
    let rope = DyadicRope::try_new(64, [vec![1.0; 16], vec![0.001; 16]].concat(), true)?;
    let mut rng = Rng::new(91);
    let route = LruRouteState::default();
    let (mut symmetric, mut asymmetric) = (0, 0);
    for trial in 0..32 {
        let mut table = SignSketchTable::new(1, 64);
        let needle = 1 + trial % 29;
        let mut query = vec![0.0; 64];
        for block in 0..32 {
            let key: Vec<_> = (0..64).map(|_| rng.uniform(-1.0, 1.0)).collect();
            table.append(&sketch(&rope, &key));
            if block == needle {
                query[32..].copy_from_slice(&key[32..]);
            }
        }
        for q in &mut query[..32] {
            *q = rng.uniform(-100.0, 100.0);
        }
        symmetric += usize::from(route.select(&table, 0, &[sketch(&rope, &query)], 64, 1) == [needle]);
        asymmetric += usize::from(route.select(&table, 0, &[sign_words(&query)], 64, 1) == [needle]);
    }
    assert_eq!(symmetric, 32);
    assert!(symmetric > asymmetric, "symmetric={symmetric}, asymmetric={asymmetric}");
    Ok(())
}

#[test]
fn dyadic_routing_gqa_max_ties_and_lru_hysteresis() {
    let mut table = SignSketchTable::new(2, 64);
    table.append(&[0b11, 0, !0, !0]);
    table.append(&[0, 0, 0, 0]);
    table.append(&[!0, !0, !0, !0]);
    let mut route = LruRouteState::default();
    let q = vec![vec![0, 0]];
    assert_eq!(route.select(&table, 0, &q, 64, 1), [1]);
    assert_eq!(route.select(&table, 0, &[vec![0b11, 0], q[0].clone()], 64, 1), [0]);
    assert_eq!(route.select(&table, 1, &q, 64, 2), [0, 1]);
    route.record(&[0], 3);
    assert_eq!(route.select(&table, 0, &q, 64, 1), [0]);
    route.record(&[1], 3);
    route.record(&[2], 3);
    assert_eq!(route.select(&table, 0, &[vec![0b11, 0]], 64, 1), [1]);
    assert!(route.select(&table, 0, &q, 64, 0).is_empty());
}

fn cpu_array(values: &[f32], shape: &[usize]) -> Result<Array> {
    Array::from_slice(values, shape, Device::Cpu)
}

fn append(cache: &mut KvCache, k: &Array, v: &Array) -> Result<()> {
    let layer = cache.append_kv_layer(0, k, v)?;
    cache.commit(vec![Some(layer)], vec![None], k.shape()[2]);
    crate::eval(&cache.arrays())
}

#[test]
fn dyadic_full_selection_matches_sealed_exact_f32() -> Result<()> {
    let (heads, query_heads, dim) = (2, 6, 64);
    let mut rng = Rng::new(33);
    let sample = |rng: &mut Rng, size| (0..size).map(|_| rng.uniform(-0.75, 0.75)).collect::<Vec<_>>();
    for (interleaved, mode) in [(false, KvQuant::SealedTq4), (true, KvQuant::TqK4V2), (false, KvQuant::TqK3V2)] {
        let mut cache = KvCache::new(1, KvCacheConfig { quant: Some(mode), ..Default::default() });
        let frequencies: Vec<_> = (0..16).map(|i| 1_000_000_f32.powf(-(i as f32) / 16.0)).collect();
        let rope = DyadicRope::try_new(dim, frequencies, interleaved)?;
        let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(usize::MAX), 0, heads, rope)?;
        for n in [9, 76, 64, 65, 7] {
            let mut k = sample(&mut rng, heads * n * dim);
            for (i, row) in k.chunks_exact_mut(dim).enumerate() {
                state.rope.rotate(row, (cache.len() + i % n) as f32);
            }
            let v = sample(&mut rng, heads * n * dim);
            let (k, v) = (cpu_array(&k, &[1, heads, n, dim])?, cpu_array(&v, &[1, heads, n, dim])?);
            append(&mut cache, &k.try_astype(Dtype::BF16)?, &v.try_astype(Dtype::BF16)?)?;
            let pos = cache.len() - 1;
            let pre = sample(&mut rng, query_heads * dim);
            let mut post = pre.clone();
            for q in post.chunks_exact_mut(dim) {
                state.rope.rotate(q, pos as f32);
            }
            let q = cpu_array(&post, &[1, query_heads, 1, dim])?;
            let (k @ KvPlane::Sealed(ks), v @ KvPlane::Sealed(vs)) = cache.planes(0).unwrap() else {
                panic!("expected sealed planes");
            };
            let got = state.try_decode(k, v, pos as u32, &pre)?;
            let want = super::super::sealed::attend(&q, ks, vs, 0, pos, 0.125, false, None)?.to_vec()?;
            let error = max_abs_diff(&got, &want);
            assert!(error < 1e-5, "{mode:?}, pos={pos}, diff={error}");
            assert_eq!(got, state.try_decode(k, v, pos as u32, &pre)?);
        }
    }
    Ok(())
}

#[test]
fn dyadic_sparse_decode_preserves_uniform_attention_mass_and_values() -> Result<()> {
    // Zero logits require a simple average across sinks, explicit blocks, tail,
    // and every remaining token represented by a summary.
    let rows = SINK_ROWS + 3 * SEAL_ROWS + 7;
    let keys = vec![0.0; rows * 64];
    let values: Vec<_> = (0..rows)
        .flat_map(|i| {
            let value = (i / SEAL_ROWS) as f32;
            (0..64).map(move |c| if c % 2 == 0 { value } else { -value })
        })
        .collect();
    let mut cache = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() });
    let (k, v) = (cpu_array(&keys, &[1, 1, rows, 64])?, cpu_array(&values, &[1, 1, rows, 64])?);
    append(&mut cache, &k.try_astype(Dtype::BF16)?, &v.try_astype(Dtype::BF16)?)?;
    let (k, v) = cache.planes(0).unwrap();
    let decode = |budget| {
        let rope = DyadicRope::try_new(64, vec![1.0; 32], false)?;
        let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(budget), 0, 1, rope)?;
        state.try_decode(k, v, (rows - 1) as u32, &[0.0; 64])
    };
    let exact = decode(3)?;
    assert!(max_abs_diff(&decode(0)?, &exact) < 1e-5);
    assert!(max_abs_diff(&decode(1)?, &exact) < 1e-5);
    Ok(())
}

#[test]
fn dyadic_metadata_budget_qwen3_8b_128k() -> Result<()> {
    let (heads, dim, blocks, layers) = (8, 128, 2048, 36);
    let rope = DyadicRope::try_new(dim, vec![0.001; dim / 2], false)?;
    let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(32), 0, heads, rope)?;
    let mut moments = Moments::empty(dim);
    moments.mass = SEAL_ROWS;
    let packed = vec![0; heads * dim / 32];
    for block in 0..blocks {
        state.sketches.append(&packed);
        DyadicSummaryNode::push_block(&mut state.nodes, block, vec![moments.clone(); heads]);
    }
    // The forest peaks at 2047 blocks. Count its live slots as well as the 2048-block case.
    let full_bytes = state.memory_bytes();
    state.nodes.clear();
    for block in 0..blocks - 1 {
        DyadicSummaryNode::push_block(&mut state.nodes, block, vec![moments.clone(); heads]);
    }
    for route in &mut state.routes {
        route.record(&(0..32).collect::<Vec<_>>(), blocks);
        route.record(&(32..64).collect::<Vec<_>>(), blocks);
        route.record(&(0..blocks).collect::<Vec<_>>(), blocks);
    }
    assert_eq!(state.sketches.heap_bytes() * layers, 9 * 1024 * 1024);
    let total = full_bytes.max(state.memory_bytes()) * layers;
    assert!(total <= 16 * 1024 * 1024, "allocated {total} B");
    Ok(())
}

#[test]
fn dyadic_config_is_opt_in_and_validates_limits() -> Result<()> {
    assert_eq!(KvCacheConfig::default().dyadic_sparse, None);
    let config = DyadicSparseConfig::new(8);
    assert_eq!(config.delta_max(), 8.0);
    assert_eq!(config.try_with_delta_max(0.5)?.delta_max(), 0.5);
    for bad in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(config.try_with_delta_max(bad), Err(Error::InvalidArgument(msg))
                         if msg == "dyadic delta_max must be finite and nonnegative"));
    }
    assert!(matches!(DyadicRope::try_new(64, vec![f32::NAN], false), Err(Error::InvalidArgument(msg))
                     if msg == "dyadic RoPE frequencies or dimensions are invalid"));
    assert!(matches!(DyadicLayerState::try_new(config, 0, 0, DyadicRope::try_new(64, vec![], false)?),
                     Err(Error::InvalidArgument(msg)) if msg == "dyadic KV requires 1..=65535 heads"));
    let mut state = DyadicLayerState::try_new(config, 0, 1, DyadicRope::try_new(64, vec![1.0], false)?)?;
    let dense = KvPlane::Single(cpu_array(&[0.0; 64], &[1, 1, 1, 64])?);
    assert!(matches!(state.try_decode(&dense, &dense, 0, &[0.0; 64]), Err(Error::Unsupported(msg))
                     if msg == "dyadic attention requires CPU sealed KV planes"));
    Ok(())
}

#[test]
fn dyadic_summary_variance_is_clamped_before_softmax() -> Result<()> {
    let n = SINK_ROWS + SEAL_ROWS;
    let mut k = vec![0.0; n * 64];
    let mut v = vec![0.0; n * 64];
    for j in SINK_ROWS..n {
        k[j * 64] = if j % 2 == 0 { 4.0 } else { -4.0 };
        v[j * 64 + 1] = 1.0;
    }
    let (k, v) = (cpu_array(&k, &[1, 1, n, 64])?, cpu_array(&v, &[1, 1, n, 64])?);
    let mut cache = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::TqK4V2), ..Default::default() });
    append(&mut cache, &k.try_astype(Dtype::BF16)?, &v.try_astype(Dtype::BF16)?)?;
    let (k, v) = cache.planes(0).unwrap();
    let mut q = [0.0; 64];
    q[0] = 16.0;
    for cap in [0.0_f32, 0.5, 8.0] {
        let config = DyadicSparseConfig::new(0)
            .with_delta_mode(DyadicDeltaMode::DiagClamped)
            .try_with_delta_max(cap)?;
        let mut state = DyadicLayerState::try_new(config, 0, 1, DyadicRope::try_new(64, vec![], false)?)?;
        let got = state.try_decode(k, v, (n - 1) as u32, &q)?;
        let w = SEAL_ROWS as f32 * cap.exp();
        let want = w / (SINK_ROWS as f32 + w);
        assert!((got[1] - want).abs() < 1e-5, "cap={cap}, got={}, want={want}", got[1]);
    }
    Ok(())
}

#[test]
fn dyadic_decode_rejects_invalid_and_rewound_prefixes() -> Result<()> {
    let rope = DyadicRope::try_new(64, vec![1.0], false)?;
    assert!(matches!(rope.check_position(u32::MAX), Err(Error::Unsupported(msg))
                     if msg == "dyadic RoPE position exceeds reference phase range"));
    let config = DyadicSparseConfig::new(1);
    let mut state = DyadicLayerState::try_new(config, 0, 1, rope)?;
    let make_cache = |n| -> Result<KvCache> {
        let x = cpu_array(&vec![0.0; n * 64], &[1, 1, n, 64])?.try_astype(Dtype::BF16)?;
        let mut cache = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() });
        append(&mut cache, &x, &x)?;
        Ok(cache)
    };
    let n = SINK_ROWS + SEAL_ROWS;
    let full = make_cache(n)?;
    let (k, v) = full.planes(0).unwrap();
    assert!(matches!(state.try_decode(k, v, n as u32, &[0.0; 64]), Err(Error::InvalidArgument(msg))
                     if msg == "dyadic sealed KV prefix or geometry mismatch"));
    for q in [&[][..], &[0.0; 63], &[f32::NAN; 64]] {
        assert!(matches!(state.try_decode(k, v, (n - 1) as u32, q), Err(Error::InvalidArgument(msg))
                         if msg == "dyadic attention requires finite F32 GQA queries"));
    }
    let before = state.try_decode(k, v, (n - 1) as u32, &[0.0; 64])?;
    let short = make_cache(SINK_ROWS)?;
    let (short_k, short_v) = short.planes(0).unwrap();
    assert!(matches!(state.try_decode(short_k, short_v, (SINK_ROWS - 1) as u32, &[0.0; 64]),
                     Err(Error::InvalidArgument(msg)) if msg == "dyadic sealed prefix moved backwards"));
    assert_eq!(before, state.try_decode(k, v, (n - 1) as u32, &[0.0; 64])?);
    Ok(())
}

#[test]
fn dyadic_nonfinite_key_and_value_refusals() -> Result<()> {
    for (n, channel, message) in [
        (SINK_ROWS, 0, "dyadic attention requires finite scores and values"),
        (SINK_ROWS + SEAL_ROWS, SINK_ROWS * 64, "dyadic sealed rows must be finite"),
    ] {
        let mut x = vec![0.0; n * 64];
        x[channel] = f32::INFINITY;
        let v = cpu_array(&x, &[1, 1, n, 64])?.try_astype(Dtype::BF16)?;
        let k = cpu_array(&vec![0.0; n * 64], &[1, 1, n, 64])?.try_astype(Dtype::BF16)?;
        let mut cache = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() });
        append(&mut cache, &k, &v)?;
        let (k, v) = cache.planes(0).unwrap();
        let rope = DyadicRope::try_new(64, vec![], false)?;
        let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(0), 0, 1, rope)?;
        assert!(matches!(state.try_decode(k, v, (n - 1) as u32, &[0.0; 64]), Err(Error::InvalidArgument(msg))
                         if msg == message));
    }
    Ok(())
}
