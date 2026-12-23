#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Leak accounting (own test binary: the counters are process-wide).

use rustymetal::{Array, Device, alloc, live_nodes};

#[test]
fn graphs_buffers_and_host_memory_are_released() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for round in 0..50 {
        for dev in [Device::Gpu, Device::Cpu] {
            {
                let x: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.001).collect();
                let a = Array::from_slice(&x, &[100, 100], dev).unwrap();
                let mut mem = kernels::metal::HostMem::zeroed(400).unwrap();
                mem.as_mut_slice::<f32>()[..100].copy_from_slice(&x[..100]);
                let b = Array::from_host_mem(mem, &[100], dev).unwrap();
                let c = ((&a.t() + &b) * a.clone()).exp().sum(-1);
                let v = c.to_vec().unwrap();
                assert_eq!(v.len(), 100);
                // an unevaluated graph must also free cleanly
                let _dangling = (&c + &c).sum(0);
                // device moves (view nodes) must not leak either
                let _moved = c.on(Device::Cpu).on(Device::Gpu);
            }
        }
        if round == 0 {
            assert!(alloc::cached_bytes() > 0, "pool should be reusing buffers");
        }
    }
    // A deep chain must drop without stack overflow.
    {
        let mut x = Array::from_slice(&[1.0], &[1], Device::Gpu).unwrap();
        for _ in 0..200_000 {
            x = &x + &x;
        }
    }
    // Streamed `PleTable` (`PlePrefetchPool` + `PleRowCache2Q`) and mapped `PleTable` must join
    // workers, unmap files, and release all graph nodes, Metal buffers, and HostMem on drop.
    {
        use rustymetal::Dtype;
        use rustymetal::gguf::GgmlType;
        use rustymetal::offload::OffloadWeightFormat;
        use rustymetal::ple_store::PleTensorDescriptor;
        use rustymetal::qwen4::{PleConfig, PleTable};

        let (rows, cols) = (32usize, 32usize);
        let rb = 34usize; // 1 Q8_0 block of 32 elements
        let mut raw = Vec::with_capacity(rows * rb);
        for r in 0..rows {
            raw.extend_from_slice(&0x3c00u16.to_le_bytes());
            for c in 0..32 {
                raw.push(((r * 7 + c * 3) & 0x7f) as u8);
            }
        }
        let path = std::env::temp_dir().join(format!("rustymetal-leaks-ple-{}.bin", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let cfg = PleConfig {
            layer: 0,
            ngram_size: 2,
            heads_per_ngram: 1,
            head_dim: cols,
            conv_kernel: 1,
            eos_token_id: 0,
            layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9],
            head_offsets: vec![0],
            head_vocab_sizes: vec![rows as u64],
        };
        let desc = PleTensorDescriptor {
            table_id: 0,
            tensor_name: "per_layer_token_embd.weight".into(),
            shard_path: path.clone(),
            data_offset: 0,
            rows,
            cols,
            row_bytes: rb,
            format: OffloadWeightFormat::Gguf(rustymetal::GgufFormat::Q8_0),
            scale: None,
            has_scale_tensor: false,
        };
        let streamed = PleTable::from_streamed_descriptor(desc, 256, Dtype::BF16, u64::MAX).unwrap();
        let mapped = PleTable::from_mapped_file(&path, 0, rows, cols, GgmlType::Q8_0, None).unwrap();
        for step in 0..16u32 {
            let toks = [step % 16, (step * 3 + 1) % 16];
            for dev in [Device::Gpu, Device::Cpu] {
                let s = streamed.gather(&[], &toks, 1, &cfg, Dtype::BF16, dev).unwrap();
                let m = mapped.gather(&[], &toks, 1, &cfg, Dtype::BF16, dev).unwrap();
                assert_eq!(s.to_bits().unwrap(), m.to_bits().unwrap());
            }
        }
        drop((streamed, mapped));
        std::fs::remove_file(&path).ok();
    }
    // Slice 2 `MoeOffloadStore` (Rung 2 decode, chunked S=16, prefill S=32 Opt A & Opt B) must
    // join its prefill worker and release all Unpooled HostMem, Metal buffers, and graph nodes.
    {
        use rustymetal::moe_store::{
            ComponentPoolAllocation, ComponentPoolKey, ComponentRole, ComponentSource,
            ComponentSpec, LookaheadConfig, LookaheadRouterWeights, MoeOffloadStore,
            MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PrefillStagingMode,
            build_logical_schedule, dispatch_arch,
        };
        use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
        use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 32usize);
        let fmt = OffloadWeightFormat::Gguf(rustymetal::GgufFormat::Q8_0);
        let s_gu = ComponentSpec::from_format("gu", fmt, inter, d).unwrap();
        let s_dn = ComponentSpec::from_format("dn", fmt, d, inter).unwrap();
        let raw_gu = vec![0x01u8; s_gu.raw_expert_bytes * e];
        let raw_dn = vec![0x01u8; s_dn.raw_expert_bytes * e];
        let p_gu = std::env::temp_dir().join(format!("rustymetal-leaks-moe-gu-{}.bin", std::process::id()));
        let p_dn = std::env::temp_dir().join(format!("rustymetal-leaks-moe-dn-{}.bin", std::process::id()));
        std::fs::write(&p_gu, &raw_gu).unwrap();
        std::fs::write(&p_dn, &raw_dn).unwrap();
        let f_gu: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&p_gu, 0, 0).unwrap());
        let f_dn: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&p_dn, 0, 0).unwrap());
        for opt_a in [true, false] {
            for dev in [Device::Gpu, Device::Cpu] {
                for rung in [OffloadRung::HybridMoePool, OffloadRung::SequentialLayerDoubleBuffer] {
                    let layers: Vec<PhysicalMoeLayerDesc> = (0..2u16)
                        .map(|phys_layer| PhysicalMoeLayerDesc {
                            phys_layer,
                            topology: MoeTopologyKind::SplitGateUpDown,
                            visit_count_per_forward: 1,
                            num_experts: e,
                            top_k,
                            components: vec![
                                ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: Arc::clone(&f_gu), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None },
                                ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: Arc::clone(&f_gu), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None },
                                ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&f_dn), source_id: 3, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None },
                            ],
                        })
                        .collect();
                    let bank_bytes = layers[0].aligned_bank_bytes().unwrap();
                    let mut pools: BTreeMap<ComponentPoolKey, ComponentPoolAllocation> = BTreeMap::new();
                    for s in [s_gu, s_dn] {
                        pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 6, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
                    }
                    let plan = PartitionedMoePlan {
                        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1],
                        component_pools: if rung == OffloadRung::HybridMoePool { pools } else { BTreeMap::new() },
                        max_layer_arena_bytes: bank_bytes,
                        prefill_mode: if opt_a { PrefillStagingMode::OptATwoGpuBanks { bank_bytes } } else { PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } },
                        total_pool_bytes: 0,
                    };
                    let la_cfg = (rung == OffloadRung::HybridMoePool && opt_a).then(|| {
                        let mut routers = BTreeMap::new();
                        routers.insert(1u16, LookaheadRouterWeights::from_f32(e, d, vec![0.1f32; e * d]));
                        let sched = build_logical_schedule(2, &[0u16, 1].into_iter().collect(), None);
                        let mut cfg = LookaheadConfig::new(sched, routers);
                        cfg.staging_budget_bytes = 8 * 1024 * 1024;
                        cfg
                    });
                    let store = MoeOffloadStore::new_with_lookahead(rung, layers, &plan, dev, la_cfg).unwrap();
                    let h0 = store.handle_for(0, ComponentRole::Down).unwrap();
                    let h1 = store.handle_for(1, ComponentRole::Down).unwrap();
                    if rung == OffloadRung::HybridMoePool {
                        // Decode pools only allocated at construction (4 HostMem planes: qs+meta for gu & dn);
                        // PrefillStagingRing is NOT simultaneously allocated!
                        assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 4);
                    }
                    for s in [1usize, 16, 32, 1] {
                        let hb = Array::from_slice(&vec![0.1f32; s * top_k * d], &[s, top_k, d], dev).unwrap().astype(rustymetal::Dtype::BF16);
                        let idx_v: Vec<u32> = (0..s * top_k).map(|i| (i % e) as u32).collect();
                        let idx = Array::from_indices(&idx_v, &[s, top_k], dev).unwrap();
                        let out0 = dispatch_arch::run_sparse_moe(&h0, &hb, &idx, rustymetal::MatmulImpl::Exact, rustymetal::MatmulImpl::Exact, [None, None, None]).unwrap();
                        let out1 = dispatch_arch::run_sparse_moe(&h1, &out0, &idx, rustymetal::MatmulImpl::Exact, rustymetal::MatmulImpl::Exact, [None, None, None]).unwrap();
                        let _ = out1.to_bits().unwrap();
                        drop((hb, idx, out0, out1));
                        if rung == OffloadRung::HybridMoePool {
                            let want_hm = if s >= 32 { if opt_a { 2 } else { 1 } } else { 4 };
                            assert_eq!(
                                kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                                want_hm,
                                "decode pools & prefill banks must be mutually exclusive (s={s}, opt_a={opt_a}, dev={dev:?})"
                            );
                        }
                    }
                    drop((h0, h1, store));
                }
            }
        }
        drop((f_gu, f_dn));
        std::fs::remove_file(&p_gu).ok();
        std::fs::remove_file(&p_dn).ok();
    }
    assert_eq!(live_nodes(), 0, "graph nodes leaked");
    assert_eq!(alloc::live_buffers(), 0, "array storage leaked");
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0);
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "zero-copy host memory leaked");
    assert_eq!(kernels::metal::HOSTMEM_MAPPED_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "mapped host memory leaked");
}
