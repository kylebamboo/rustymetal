#![allow(clippy::unwrap_used)]

use crate::array::NodeIds;
use crate::kvcache::store::DEFAULT_F32_STORE;
use crate::kvcache::{DyadicSparseConfig, KvCache, KvCacheConfig};
use crate::{Device, Result};
use kernels::metal::MTLSize;
use reference::rng::Rng;

use super::*;

const ROT: Rotary<'static> = Rotary {
    theta: 10000.0,
    scaling: &Scaling::None,
    interleaved: true,
    nope: false,
};

pub(super) fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.uniform(-0.25, 0.25)).collect()
}

pub(super) fn metadata(latent: &Array, blocks: usize, rotary: &Rotary<'_>) -> Result<Vec<Array>> {
    if latent.device() == Device::Gpu {
        return Ok(tree::seal(None, (0, blocks, blocks), latent, 0, rotary)?.into());
    }
    let mut layer = empty_layer(NodeIds::of([latent]), latent.shape()[0]);
    tree::refresh_cpu(&mut layer, latent, blocks, 0, rotary)?;
    Ok(layer.uploaded.unwrap().into())
}

#[test]
fn mla_dyadic_routes_match_metal_across_head_tiles_and_128k() -> Result<()> {
    let ctx = crate::context()?;
    for (h, blocks, dt, poison, budget, all_ties) in [
        (16, 47, Dtype::F32, f32::NAN, 11, false),
        (32, 2048, Dtype::F16, f32::INFINITY, 11, false),
        (64, 103, Dtype::BF16, f32::NEG_INFINITY, 11, false),
        (128, 2048, Dtype::F32, f32::NAN, 11, false),
        (20, 533, Dtype::BF16, f32::NAN, 129, true),
    ] {
        let h_tile = tile(h);
        let mut query = values(h * WIDTH, 35);
        if all_ties {
            query.fill(-0.0);
        }
        for head in query.as_chunks_mut::<WIDTH>().0.iter_mut().take(h_tile) {
            head[13] = poison;
        }
        query[h_tile * WIDTH..(h_tile + 1) * WIDTH].fill(-0.0);
        let q = Array::from_slice(&query, &[h, WIDTH], Device::Cpu)?.try_astype(dt)?;
        let q_host = q.to_vec()?;
        let q = match dt {
            Dtype::F32 => ctx.buffer(&q_host)?,
            _ => {
                let bits: Vec<_> = q.to_bits()?.into_iter().map(|v| v as u16).collect();
                ctx.buffer(&bits)?
            }
        };
        let mut rng = Rng::new(9);
        let mut sketches: Vec<_> = (0..blocks * route::WORDS).map(|_| rng.next_u32()).collect();
        sketches.copy_within(0..route::WORDS, route::WORDS);
        if all_ties {
            // Score 512 for the poisoned tile, score 0 for the signed-zero tiles.
            sketches.fill(0);
        }
        let mut coeff = [0u32; tree::COEFFS];
        for word in &mut coeff[..route::WORDS] {
            *word = rng.next_u32();
        }
        let device_sketches = ctx.buffer(&sketches)?;
        let device_coeff = ctx.buffer(&coeff)?;
        let tile_count = h.div_ceil(h_tile);
        let keys = ctx.empty::<u32>(blocks * tile_count)?;
        let ids = ctx.empty::<u32>(budget * tile_count)?;
        let data: Vec<_> = [h as u32, 0, blocks as u32, budget as u32, 0, h_tile as u32, 0, 0, 0, 0, blocks as u32, 16, 0, 0, 0, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect();
        let pso = ctx.pipeline(&format!("t1_mla_dyadic_route_{}_h{h_tile}", dt.name()))?;
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            for (i, buf) in [&q, &device_sketches, &device_coeff, &keys, &ids]
                .into_iter()
                .enumerate()
            {
                enc.set_buffer(i, buf, 0);
            }
            enc.set_bytes(5, &data);
            enc.dispatch_threadgroups(MTLSize::new(tile_count, 1, 1), MTLSize::x(128));
            Ok(())
        })?;
        let actual = ids.to_vec::<u32>(0, budget * tile_count)?;
        for (i, heads) in q_host.chunks(h_tile * WIDTH).enumerate() {
            let sketches_q: Vec<_> = heads
                .as_chunks::<WIDTH>()
                .0
                .iter()
                .map(|q| route::sketch(q, &coeff))
                .collect();
            if i == 0 {
                assert!(sketches_q.iter().all(|words| *words == [0; route::WORDS]));
            } else if i == 1 {
                assert_eq!(sketches_q[0], [u32::MAX; route::WORDS]);
            }
            let expected = route::select(&sketches_q, &sketches, budget);
            assert_eq!(
                actual[i * budget..(i + 1) * budget],
                expected.into_iter().map(|i| i as u32).collect::<Vec<_>>(),
                "{h} heads, {blocks} blocks, {dt:?}, tile {i}"
            );
        }
    }
    Ok(())
}

#[test]
fn mla_dyadic_route_ties_follow_descending_block_key() {
    let q = [[u32::MAX; route::WORDS]; 8];
    let pages = [u32::MAX; 7 * route::WORDS];
    assert_eq!(route::select(&q, &pages, 3), [4, 5, 6]);
}

#[test]
fn mla_dyadic_attention_matches_cpu_across_splits_and_dtypes() -> Result<()> {
    for (q_dt, kv_dt, tolerance) in [
        (Dtype::F32, Dtype::F32, 1e-4),
        (Dtype::F32, Dtype::F16, 1e-4),
        (Dtype::F32, Dtype::BF16, 1e-4),
        (Dtype::F16, Dtype::F16, 1e-3),
        (Dtype::BF16, Dtype::BF16, 1e-2),
    ] {
        for h in [16, 64] {
            let (b, blocks) = (2, 12);
            let rows = SINK + blocks * PAGE + 17;
            let latent = values(b * (rows + 3) * WIDTH, 74);
            let query = values(b * h * WIDTH, 63);
            let run = |dev| -> Result<Vec<Vec<f32>>> {
                let q = Array::from_slice(&query, &[b, h, 1, WIDTH], dev)?.try_astype(q_dt)?;
                let kv = Array::from_slice(&latent, &[b, 1, rows + 3, WIDTH], dev)?
                    .try_astype(kv_dt)?
                    .try_slice(2, 0, rows)?;
                let metadata = metadata(&kv, blocks, &ROT)?;
                [2, 5, 9].into_iter()
                    .map(|k| build(&q, &kv, &metadata, k, 0.123)?.to_vec())
                    .collect()
            };
            for ((gpu, cpu), budget) in run(Device::Gpu)?.iter().zip(run(Device::Cpu)?).zip([2, 5, 9]) {
                reference::check::assert_max_diff_le(
                    gpu,
                    &cpu,
                    tolerance,
                    &format!("dyadic MLA {q_dt:?}/{kv_dt:?}, tile {}, budget {budget}", tile(h)),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn mla_dyadic_full_selection_matches_dense_and_reset_releases_cache() -> Result<()> {
    const CHILD: &str = "RUSTYMETAL_MLA_DYADIC_LEAK_CHILD";
    if std::env::var_os(CHILD).is_some() {
        check_full_selection_and_release()?;
    } else {
        // Allocation counters are process-wide, so isolate the zero-live-bytes check.
        let executable = std::env::current_exe().map_err(|e| Error::Io(e.to_string()))?;
        let output = std::process::Command::new(executable)
            .args([
                "--exact",
                "mla::dyadic::tests::mla_dyadic_full_selection_matches_dense_and_reset_releases_cache",
            ])
            .env(CHILD, "1")
            .output()
            .map_err(|e| Error::Io(e.to_string()))?;
        assert!(
            output.status.success(),
            "{} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
    Ok(())
}

fn check_full_selection_and_release() -> Result<()> {
    crate::alloc::set_max_cached_bytes(0);
    for (dtype, tolerance) in [(Dtype::F32, 1e-4), (Dtype::F16, 1e-3)] {
        let blocks = 3;
        let rows = SINK + blocks * PAGE + 4;
        let dev = Device::Gpu;
        let query = Array::from_slice(&values(8 * WIDTH, 55), &[1, 8, 1, WIDTH], dev)?.try_astype(dtype)?;
        let latent = Array::from_slice(&values(rows * WIDTH, 54), &[1, 1, rows, WIDTH], dev)?.try_astype(dtype)?;
        let dense = query.try_fast_mla_attention(&latent, CONTENT, 0.125, rows - 1, true)?;
        let full = build(&query, &latent, &metadata(&latent, blocks, &ROT)?, blocks, 0.125)?;
        reference::check::assert_max_diff_le(
            &full.to_vec()?,
            &dense.to_vec()?,
            tolerance,
            "dyadic MLA full selection",
        );
        let mut cache = KvCache::new_mla_cache(
            1,
            KvCacheConfig {
                dyadic_sparse: Some(DyadicSparseConfig::new(1)),
                ..Default::default()
            },
        );
        let (_, store) = cache.mla_append(0, &latent)?;
        cache.commit_mla(vec![Some(store)], rows)?;
        for len in [rows, rows + 1] {
            let (active, next) = cache.mla_append(0, &latent.try_slice(2, 0, 1)?)?;
            let out = cache
                .mla_sparse_step(0, &query, (&active, &next), 0.125, &ROT)?
                .unwrap();
            cache.commit_mla(vec![Some(next)], 1)?;
            out.eval()?;
            assert_eq!(cache.len(), len + 1);
        }
        assert_ne!(cache.bytes(), 0);
        cache.truncate_stateless(0)?;
        assert_eq!(cache.bytes(), 0);
        assert!(cache.mla_sparse.lock().unwrap().is_empty());
    }
    assert_eq!(crate::alloc::owned_bytes(), 0);
    Ok(())
}

#[test]
fn mla_dyadic_residual_mass_and_extreme_summary_score_remain_finite() -> Result<()> {
    let blocks = 7;
    let rows = SINK + blocks * PAGE + 1;
    let mut latent = vec![0.0; rows * WIDTH];
    for r in SINK..rows - 1 {
        latent[r * WIDTH] = 100.0;
    }
    let latent_a = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?;
    let data = metadata(&latent_a, blocks, &ROT)?;
    let forest: Vec<_> = data[1].to_bits()?.into_iter().map(f32::from_bits).collect();
    let coeff = data[2].to_bits()?;
    let phase = tree::Phase::new(&coeff);
    let ids = [1, 3, 6];
    let residual = attention::residuals(&latent, &forest, &ids, &phase);
    let retained: usize = residual.as_chunks::<MOMENT>().0.iter().map(|m| tree::count(m)).sum();
    assert_eq!(SINK + 1 + PAGE * ids.len() + retained, rows);
    let mut q = vec![0.0; WIDTH];
    q[0] = 1.0;
    let got = attention::attend(&q, &latent, blocks, &[], &forest, &phase, 1.0);
    assert!(got.iter().all(|x| x.is_finite()));
    assert!((got[0] - 100.0).abs() <= 1e-4);
    // Force high-scoring pages to remain in the residual by routing on equal sketches.
    let dev = Device::Gpu;
    let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], dev)?;
    let gpu = metadata(&kv, blocks, &ROT)?;
    let q = Array::from_slice(&q.repeat(8), &[1, 8, 1, WIDTH], dev)?;
    let out = build(&q, &kv, &gpu, 1, 1.0)?.to_vec()?;
    assert!(out.iter().all(|x| x.is_finite()));
    assert!((out[0] - 100.0).abs() <= 1e-4);
    Ok(())
}

#[test]
fn mla_append_defaults_f32_latents_to_bf16_and_honors_explicit_f32() -> Result<()> {
    let input = [
        1.001, -2.003,
        f32::from_bits(0x3f80_8000), f32::from_bits(0x3f81_8000), // RNE ties round down and up.
        f32::NAN, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY,
        f32::from_bits(0x0001_0000), f32::from_bits(0x8001_8000), // BF16 subnormal and a tie.
    ];
    for device in [Device::Cpu, Device::Gpu] {
        let latent = Array::from_slice(&input, &[1, 1, 1, input.len()], device)?;
        let f32_cache = KvCache::new_mla_cache(1, KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() });
        let (_, legacy_store) = f32_cache.mla_append(0, &latent)?;
        for (store_dtype, expected) in [(Some(Dtype::F32), Dtype::F32), (None, DEFAULT_F32_STORE)] {
            let mut cache = KvCache::new_mla_cache(1, KvCacheConfig { store_dtype, ..Default::default() });
            let (active, store) = cache.mla_append(0, &latent)?;
            let bits = input.map(|v| expected.store(v));
            assert_eq!(active.dtype(), expected);
            assert_eq!(store.dtype(), expected);
            assert_eq!(active.to_bits()?, bits);
            // Seed the default cache with the F32 prefix produced by the legacy default.
            cache.commit_mla(vec![Some(legacy_store.clone())], 1)?;
            let (active, store) = cache.mla_append(0, &latent)?;
            assert_eq!(store.dtype(), expected);
            assert_eq!(active.to_bits()?, bits.repeat(2));
        }
    }
    Ok(())
}

#[test]
fn mla_dyadic_legacy_f32_prefix_rebuilds_from_bf16_rows() -> Result<()> {
    let cfg = KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(1)), ..Default::default() };
    let rows = SINK + 3 * PAGE;
    let latents = values((rows + 1) * WIDTH, 307);
    let queries = values(8 * WIDTH, 342);
    for dev in [Device::Cpu, Device::Gpu] {
        let latent = Array::from_slice(&latents, &[1, 1, rows + 1, WIDTH], dev)?;
        let q = Array::from_slice(&queries, &[1, 8, 1, WIDTH], dev)?;
        let prefix = latent.try_slice(2, 0, rows)?;
        let token = latent.try_slice(2, rows, rows + 1)?;
        let run = |store_dtype| -> Result<Vec<u32>> {
            let producer = KvCache::new_mla_cache(1, KvCacheConfig { store_dtype, ..cfg });
            let (_, stored) = producer.mla_append(0, &prefix)?;
            let mut cache = KvCache::new_mla_cache(1, cfg);
            cache.commit_mla(vec![Some(stored)], rows)?;
            let (active, updated) = cache.mla_append(0, &token)?;
            assert_eq!(active.dtype(), Dtype::BF16);
            cache.mla_sparse_step(0, &q, (&active, &updated), 0.125, &ROT)?.unwrap().to_bits()
        };
        assert_eq!(run(Some(Dtype::F32))?, run(None)?, "{dev:?}");
    }
    Ok(())
}

#[test]
fn mla_dyadic_seals_prefill_and_decode_across_tree_growth_and_reset() -> Result<()> {
    let mut cache = KvCache::new_mla_cache(
        1,
        KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(2)), ..Default::default() },
    );
    let mut cpu = KvCache::new_mla_cache(1, *cache.config());
    let rows = SINK + 4 * PAGE;
    let data = values(rows * WIDTH, 456);
    let gpu_kv = Array::from_slice(&data, &[1, 1, rows, WIDTH], Device::Gpu)?;
    let cpu_kv = Array::from_slice(&data, &[1, 1, rows, WIDTH], Device::Cpu)?;
    let stored_kv = cpu_kv.try_astype(DEFAULT_F32_STORE)?;
    // The first prefill closes two pages. The next chunk grows the backing and
    // copies the old tree. Decode closes the fourth page, merging two levels.
    let stops = [SINK + 2 * PAGE, rows - 2, rows - 1, rows];
    let mut start = 0;
    let mut retained = None;
    for stop in stops {
        let n = stop - start;
        let (active, next) = cache.mla_append(0, &gpu_kv.try_slice(2, start, stop)?)?;
        let (_, cpu_next) = cpu.mla_append(0, &cpu_kv.try_slice(2, start, stop)?)?;
        let q = Array::from_slice(&values(8 * n * WIDTH, 123), &[1, 8, n, WIDTH], Device::Gpu)?;
        // Prefill uses the non-absorbed path's dependency helper. Decode uses
        // the same state with the absorbed Q, including the page-closing row.
        if n > 1 {
            cache.mla_sparse_prefill(0, &active, &next, &ROT)?.unwrap().eval()?;
        } else {
            cache.mla_sparse_step(0, &q, (&active, &next), 0.125, &ROT)?.unwrap().eval()?;
        }
        cache.commit_mla(vec![Some(next)], n)?;
        cpu.commit_mla(vec![Some(cpu_next)], n)?;

        let blocks = (stop - SINK) / PAGE;
        let packed = {
            let states = cache.mla_sparse.lock().unwrap();
            assert_eq!(states[&0].blocks, blocks);
            states[&0].gpu.as_ref().unwrap()[0].clone()
        };
        assert!(packed.is_evaluated(), "page seal must be part of the forward graph");
        let cpu_meta = metadata(&stored_kv, blocks, &ROT)?;
        let sketches = cpu_meta[0].to_bits()?;
        let bits = packed.to_bits()?;
        for (block, sketch) in sketches.as_chunks::<{ route::WORDS }>().0.iter().enumerate() {
            let off = block * tree::RECORD + 2 * WIDTH;
            assert_eq!(&bits[off..off + route::WORDS], sketch, "prefill/decode page {block}");
        }
        if start == 0 {
            retained = Some(packed);
        }
        start = stop;
    }
    assert_eq!(retained.unwrap().shape()[1], 3);
    assert!(cache.mla_sparse.lock().unwrap()[&0].gpu.as_ref().unwrap()[0].shape()[1] >= 4);

    let q_data = values(8 * WIDTH, 313);
    let q = Array::from_slice(&q_data, &[1, 8, 1, WIDTH], Device::Gpu)?;
    let q_cpu = Array::from_slice(&q_data, &[1, 8, 1, WIDTH], Device::Cpu)?;
    let (active, next) = cache.mla_append(0, &gpu_kv.try_slice(2, 0, 1)?)?;
    let (active_cpu, next_cpu) = cpu.mla_append(0, &cpu_kv.try_slice(2, 0, 1)?)?;
    let sparse = cache.mla_sparse_step(0, &q, (&active, &next), 0.125, &ROT)?.unwrap();
    let expected = cpu.mla_sparse_step(0, &q_cpu, (&active_cpu, &next_cpu), 0.125, &ROT)?.unwrap();
    reference::check::assert_max_diff_le(&sparse.to_vec()?, &expected.to_vec()?, 1e-4, "incrementally sealed GPU tree");

    // Drop the uncommitted append, then restore the shorter logical prefix.
    cache.truncate_stateless(SINK + 2 * PAGE)?;
    assert!(cache.mla_sparse.lock().unwrap().is_empty());
    let (active, next) = cache.mla_append(0, &gpu_kv.try_slice(2, 0, 1)?)?;
    let got = cache.mla_sparse_step(0, &q, (&active, &next), 0.125, &ROT)?.unwrap();
    let dense = q.try_fast_mla_attention(&active, CONTENT, 0.125, cache.len(), true)?;
    assert_eq!(got.to_bits()?, dense.to_bits()?);
    assert_eq!(cache.mla_sparse.lock().unwrap()[&0].blocks, 2);
    Ok(())
}

#[test]
fn mla_dyadic_nonfinal_prefill_chunk_materializes_last_layer_and_releases_latent() -> Result<()> {
    let mut cache = KvCache::new_mla_cache(
        2,
        KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(2)), ..Default::default() },
    );
    let rows = SINK + 2 * PAGE;
    let latent = Array::from_slice(&values(rows * WIDTH, 31), &[1, 1, rows, WIDTH], Device::Gpu)?;
    let mut stores = Vec::new();
    for layer in 0..2 {
        let (active, next) = cache.mla_append(layer, &latent)?;
        // A non-final chunk drops its final hidden output and keeps only the cache graphs.
        assert!(cache.mla_sparse_prefill(layer, &active, &next, &ROT)?.is_some());
        stores.push(Some(next));
    }
    cache.commit_mla(stores, rows)?;
    assert!(!cache.mla_sparse.lock().unwrap()[&1].gpu.as_ref().unwrap()[0].is_evaluated());
    cache.eval_arrays(&[])?;
    assert!(cache.mla_sparse.lock().unwrap()[&1].gpu.as_ref().unwrap()[0].is_evaluated());
    assert!(cache.mla_store(1).unwrap().donatable(1, 1));
    Ok(())
}

#[test]
fn mla_dyadic_prefill_rejects_zero_budget_and_empty_gpu_batch() -> Result<()> {
    let rows = SINK + PAGE;
    let shape = [0, 1, rows, WIDTH];
    let empty = Array::from_slice(&[], &shape, Device::Gpu)?;
    let cache = |k| KvCache::new_mla_cache(
        1, KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(k)), ..Default::default() },
    );
    assert!(matches!(cache(0).mla_sparse_prefill(0, &empty, &empty, &ROT),
        Err(Error::InvalidArgument(msg)) if msg == "dyadic sparse top_k must be >= 1"));
    let valid = cache(1);
    assert!(matches!(valid.mla_sparse_prefill(0, &empty, &empty, &ROT),
        Err(Error::InvalidArgument(msg)) if msg == "invalid dyadic sparse MLA input layout"));
    assert!(valid.mla_sparse_arrays().is_empty());
    Ok(())
}

#[test]
fn mla_dyadic_seal_rejects_invalid_packed_layouts() -> Result<()> {
    let dev = Device::Gpu;
    let rows = SINK + 2 * PAGE;
    let kv = Array::from_slice(&vec![0.0; rows * WIDTH], &[1, 1, rows, WIDTH], dev)?;
    let coeff = Array::from_indices(&[0; tree::COEFFS + 1], &[tree::COEFFS + 1], dev)?;
    let good_coeff = coeff.try_slice(0, 0, tree::COEFFS)?;
    let bad_coeff = coeff.try_slice(0, 1, tree::COEFFS + 1)?;
    let old = Array::from_indices(&vec![0; 2 * tree::RECORD], &[1, 2, tree::RECORD], dev)?;
    let check = |old, coeff, dtype| -> Result<()> {
        let node = Array::op(crate::array::Prim::MlaDyadicSeal { first: 1, blocks: 2 }, dtype,
            vec![1, 2, tree::RECORD], dev, vec![old, kv.clone(), coeff])?;
        assert!(matches!(node.eval(), Err(Error::InvalidArgument(msg)) if msg == "invalid dyadic sparse MLA input layout"));
        Ok(())
    };
    check(old.try_reshape(&[2, tree::RECORD])?, good_coeff.clone(), Dtype::U32)?;
    let float_old = Array::from_slice(&vec![0.0; 2 * tree::RECORD], &[1, 2, tree::RECORD], dev)?;
    check(float_old, good_coeff.clone(), Dtype::U32)?;
    let offset_old = Array::from_indices(&vec![0; 3 * tree::RECORD], &[1, 3, tree::RECORD], dev)?;
    check(offset_old.try_slice(1, 1, 3)?, good_coeff.clone(), Dtype::U32)?;
    let strided_old = old.try_reshape(&[1, tree::RECORD, 2])?.try_transpose(&[0, 2, 1])?;
    check(strided_old, good_coeff.clone(), Dtype::U32)?;
    check(old.clone(), bad_coeff, Dtype::U32)?;
    let float_coeff = Array::from_slice(&[0.0; tree::COEFFS], &[tree::COEFFS], dev)?;
    check(old.clone(), float_coeff, Dtype::U32)?;
    check(old, good_coeff, Dtype::F32)
}

#[test]
fn mla_dyadic_sparse_decode_matches_cpu_through_prefix_rewind_and_regrowth() -> Result<()> {
    let cfg = KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(32)), ..Default::default() };
    let rows = SINK + 533 * PAGE + 1;
    let latent = values(rows * WIDTH, 101);
    let query = values(8 * WIDTH, 313);
    let run = |dev| -> Result<Vec<Vec<f32>>> {
        let mut cache = KvCache::new_mla_cache(1, cfg);
        let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], dev)?;
        let q = Array::from_slice(&query, &[1, 8, 1, WIDTH], dev)?;
        let mut result = Vec::new();
        for blocks in [533, 300, 410] {
            let visible = SINK + blocks * PAGE;
            if visible < cache.len() {
                cache.truncate_stateless(visible)?;
                assert!(cache.mla_sparse.lock().unwrap().is_empty());
            } else {
                let (active, next) = cache.mla_append(0, &kv.try_slice(2, cache.len(), visible)?)?;
                cache.mla_sparse_prefill(0, &active, &next, &ROT)?;
                cache.commit_mla(vec![Some(next)], visible - cache.len())?;
                cache.eval_arrays(&[])?;
            }
            let (active, next) = cache.mla_append(0, &kv.try_slice(2, visible, visible + 1)?)?;
            let out = cache.mla_sparse_step(0, &q, (&active, &next), 0.125, &ROT)?.unwrap();
            assert_eq!(cache.mla_sparse.lock().unwrap()[&0].blocks, blocks);
            assert_eq!(out.pending().unwrap().1.len(), if dev == Device::Gpu { 4 } else { 5 });
            cache.commit_mla(vec![Some(next)], 1)?;
            result.push(out.to_vec()?);
        }
        Ok(result)
    };
    for ((gpu, cpu), blocks) in run(Device::Gpu)?.iter().zip(run(Device::Cpu)?).zip([533, 300, 410]) {
        reference::check::assert_max_diff_le(gpu, &cpu, 1e-4, &format!("dyadic MLA decode at {blocks} pages"));
    }
    Ok(())
}

#[test]
fn mla_dyadic_metal_pipelines_have_no_spills_and_fit_threadgroup_memory() -> Result<()> {
    let ctx = crate::context()?;
    let lib = ctx.compile_domain_for("t1_mla_dyadic_moments")?;
    let mut names = ["t1_mla_dyadic_moments", "t1_mla_dyadic_tree_copy", "t1_mla_dyadic_tree_merge"].map(str::to_owned).to_vec();
    for dt in ["f32", "f16", "bf16"] {
        names.extend([format!("t1_mla_dyadic_route_{dt}_h8"), format!("t1_mla_dyadic_route_{dt}_h16"),
            format!("t1_mla_page_moments_{dt}"), format!("t1_mla_dyadic_merge_{dt}")]);
    }
    for pair in ["f32", "f16", "bf16", "f32_f16", "f32_bf16"] {
        names.push(format!("t1_mla_dyadic_attn_{pair}"));
    }
    names.extend(["t1_mla_dyadic_mm_f16", "t1_mla_dyadic_mm_f32_f16"].map(str::to_owned));
    if ctx.caps.simdgroup_bf16 {
        names.extend(["t1_mla_dyadic_mm_bf16", "t1_mla_dyadic_mm_f32_bf16"].map(str::to_owned));
    }
    assert_eq!(names.len(), if ctx.caps.simdgroup_bf16 { 24 } else { 22 });
    for name in names {
        let func = lib.function(&name)?;
        let flags = ctx.device.compute_pipeline_spill_flags(&func)?;
        assert!(!flags.register_spill && !flags.thread_invariant_register_spill, "{name} spills: {flags:?}");
        let bytes = ctx.device.new_compute_pipeline(&func)?.static_threadgroup_memory_length();
        assert!(bytes <= 16 * 1024, "{name} uses {bytes} bytes of threadgroup memory");
    }
    Ok(())
}
