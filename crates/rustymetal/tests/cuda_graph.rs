//! CUDA graph replay & transport peak-memory integration killers (`cuda-s5b-graph-replay-and-iouring`).
//!
//! - On macOS / CPU builds: verifies cross-platform `CAPTURE_NO_ALLOC` and `StepControlBlock` wire
//!   contracts at the public crate boundary.
//! - On Linux/Windows `--features cuda`: compiles the real 1-GPU hardware killers
//!   (`steady_63_killer`, `mixed_lora_seals_cow_early_drop_killer`, `peak_memory_killer`) driving
//!   the production [`DecodeGraphExecutor`] + `LlamaModel` decode path and asserting bitwise
//!   `0-ULP` parity, monotonic allocation / `Array::from_*` deltas `== 0`, exact recapture counts,
//!   early-`Drop` owner/VRAM leak freedom, and measured host + device high-water bounds per spec §3.
//!   Explicitly fails closed when Fast/SCB CUDA kernel artifacts are absent (never passing via
//!   accidental eager fallback).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use kernels::metal::cuda::{ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC, ERR_CAPTURE_MODE_THREAD_LOCAL};
use kernels::metal::{CaptureNoAllocGuard, enter_capture_no_alloc};
use kernels::step_control::{MAX_GRAPH_SLOTS, StepControlBlock};
use rustymetal::{Array, Device, Error};

#[test]
fn public_capture_no_alloc_and_step_control_contract() {
    let scb = StepControlBlock::new(2, 0).unwrap();
    assert_eq!(scb.to_bytes().len(), 1152);
    assert_eq!(MAX_GRAPH_SLOTS, 16);
    assert_eq!(
        ERR_CAPTURE_MODE_THREAD_LOCAL,
        "cuda_graph: only CaptureMode::ThreadLocal is supported"
    );
    assert_eq!(
        ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC,
        "cuda_graph: forbidden host/device allocation or sync during stream capture"
    );

    let guard: CaptureNoAllocGuard = enter_capture_no_alloc();
    assert_eq!(
        Array::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap_err(),
        Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into())
    );
    assert_eq!(
        Array::from_indices(&[0u32], &[1], Device::Cpu).unwrap_err(),
        Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into())
    );
    drop(guard);

    let arr = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    assert_eq!(arr.to_vec().unwrap(), [1.0, 2.0]);
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda_1gpu_killers {
    use kernels::metal::HOSTMEM_LIVE;
    use kernels::metal::cuda::Device as CudaDevice;
    use kernels::step_control::{MODALITY_ALL, MODALITY_TEXT, SLOT_ACTIVE, SLOT_MODALITY_SHIFT, StepControlBlock};
    use rustymetal::eval::cuda_graph::{
        CaptureDecision, CaptureKey, DecodeEligibilityInput, DecodeGraphExecutor, GraphBoundaryReason,
        KvMode, require_cuda_fast_graph_kernels,
    };
    use rustymetal::eval::decode_arena::DecodeArenaConfig;
    use rustymetal::gguf::Gguf;
    use rustymetal::kvcache::{KvCache, KvCacheConfig, PagedKvPool};
    use rustymetal::nn::LlamaModel;
    use rustymetal::transport::{
        MIN_RING_BYTES, StagedPinnedRingTransport, StagingTransform, TargetDevice, TensorByteSpan,
        TransportCapabilities, WeightTransport,
    };
    use rustymetal::{Array, Device, ExecMode, alloc};
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    fn load_tiny_fast_cuda_model() -> LlamaModel {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let mut model = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        model.exec_mode = ExecMode::Fast;
        model
    }

    fn arena_cfg_for(model: &LlamaModel, bucket: usize, total_kv_blocks: usize) -> DecodeArenaConfig {
        DecodeArenaConfig {
            bucket,
            hidden_size: model.config.hidden_size.max(1),
            vocab_size: model.config.vocab_size.max(1),
            num_layers: model.config.num_layers.max(1),
            num_kv_heads: model.config.num_kv_heads.max(1),
            head_dim: model.config.head_dim.max(1),
            max_blocks_per_slot: 16,
            total_kv_blocks,
            split_k_max: 4,
            dyadic_cap: 64,
            lora_scratch_bytes: 4096,
        }
    }

    fn argmax_row(bits: &[u32]) -> usize {
        bits.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| f32::from_bits(**a).total_cmp(&f32::from_bits(**b)))
            .map_or(0, |(i, _)| i)
    }

    #[cfg(target_os = "linux")]
    fn process_rss_bytes() -> u64 {
        let Ok(status) = std::fs::read_to_string("/proc/self/status") else { return 0 };
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: u64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                return kb * 1024;
            }
        }
        0
    }

    #[cfg(not(target_os = "linux"))]
    fn process_rss_bytes() -> u64 {
        0
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed CUDA T1/SCB/LoRA kernels"]
    fn steady_63_killer() {
        require_cuda_fast_graph_kernels()
            .expect("steady_63_killer requires CUDA device + landed Fast T1/SCB CUDA pipelines");
        let dev = CudaDevice::system_default().unwrap();
        let model = load_tiny_fast_cuda_model();
        let vocab = model.config.vocab_size;

        // Prime two matched [B=2] KV cache pairs: one for production graph capture/replay and one
        // for the uncaptured eager reference twin.
        let mut cap_caches = [model.new_cache(), model.new_cache()];
        let mut eager_caches = [model.new_cache(), model.new_cache()];
        let prompt0 = [1u32, 2, 3, 4];
        let prompt1 = [1u32, 5, 6, 7];
        {
            let mut refs: Vec<&mut KvCache> = cap_caches.iter_mut().collect();
            let p = model
                .forward_batch_tokens_selected(&[&prompt0, &prompt1], &mut refs, false, &[false, false])
                .unwrap();
            let mut roots = cap_caches[0].arrays();
            roots.extend(cap_caches[1].arrays());
            roots.push(&p);
            rustymetal::eval(&roots).unwrap();
        }
        {
            let mut refs: Vec<&mut KvCache> = eager_caches.iter_mut().collect();
            let p = model
                .forward_batch_tokens_selected(&[&prompt0, &prompt1], &mut refs, false, &[false, false])
                .unwrap();
            let mut roots = eager_caches[0].arrays();
            roots.extend(eager_caches[1].arrays());
            roots.push(&p);
            rustymetal::eval(&roots).unwrap();
        }

        let mut exec = DecodeGraphExecutor::new_forced(1);
        let cfg = arena_cfg_for(&model, 2, 0);
        let key = CaptureKey {
            model_id: 1,
            bucket: 2,
            loop_depth: 0,
            kv_mode: KvMode::Contiguous,
            bank_gen: 0,
            lora_topology_hash: 0,
            kv_epoch: 0,
            paged_cap: 0,
            dyadic_cap: 0,
        };
        let mut tok0 = 8u32;
        let mut tok1 = 9u32;
        let mut alloc_base = 0u64;
        let mut from_base = 0u64;
        let mut vram_base = 0u64;

        for step in 0..63usize {
            let mut scb = StepControlBlock::new(2, 0).unwrap();
            scb.slots[0].token_id = tok0;
            scb.slots[0].position = (4 + step) as u32;
            scb.slots[0].seq_len = (5 + step) as u32;
            scb.slots[1].token_id = tok1;
            scb.slots[1].position = (4 + step) as u32;
            scb.slots[1].seq_len = (5 + step) as u32;
            scb.max_vis_len = (5 + step) as u32;

            let mut kv_arrays: Vec<&Array> = Vec::new();
            for c in &cap_caches {
                kv_arrays.extend(c.arrays());
            }
            let kv_targets = DecodeGraphExecutor::collect_kv_storages(&kv_arrays);

            if step == 1 {
                alloc_base = alloc::total_alloc_calls();
                from_base = Array::total_from_calls();
                vram_base = dev.current_allocated_size();
            }

            let out_storages = exec
                .execute_captured_roots(key, &scb, 0, cfg.clone(), kv_targets, |_arena| {
                    let mut refs: Vec<&mut KvCache> = cap_caches.iter_mut().collect();
                    let t0 = [tok0];
                    let t1 = [tok1];
                    let logits = model.forward_batch_tokens_selected(
                        &[&t0, &t1],
                        &mut refs,
                        false,
                        &[false, false],
                    )?;
                    Ok(vec![logits])
                })
                .unwrap();

            if step >= 1 {
                assert_eq!(
                    alloc::total_alloc_calls() - alloc_base,
                    0,
                    "step {step}: steady graph replay must perform 0 Storage allocations"
                );
                assert_eq!(
                    Array::total_from_calls() - from_base,
                    0,
                    "step {step}: steady graph replay must perform 0 Array::from_* calls"
                );
                assert_eq!(
                    dev.current_allocated_size(),
                    vram_base,
                    "step {step}: steady graph replay must have 0 VRAM delta"
                );
            }

            let cap_bits: Vec<u32> = out_storages[0]
                .read_bytes(0, 2 * vocab * size_of::<u32>())
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            // Run uncaptured eager twin and verify 0-ULP bitwise logits & token parity.
            let eager_bits = {
                let mut refs: Vec<&mut KvCache> = eager_caches.iter_mut().collect();
                let t0 = [tok0];
                let t1 = [tok1];
                let eager_logits = model
                    .forward_batch_tokens_selected(&[&t0, &t1], &mut refs, false, &[false, false])
                    .unwrap();
                let mut roots = eager_caches[0].arrays();
                roots.extend(eager_caches[1].arrays());
                roots.push(&eager_logits);
                rustymetal::eval(&roots).unwrap();
                eager_logits.to_bits().unwrap()
            };

            assert_eq!(cap_bits, eager_bits, "step {step}: 0-ULP logits mismatch vs eager decode");
            let next0 = argmax_row(&cap_bits[..vocab]) as u32;
            let next1 = argmax_row(&cap_bits[vocab..2 * vocab]) as u32;
            assert_eq!(next0, argmax_row(&eager_bits[..vocab]) as u32);
            assert_eq!(next1, argmax_row(&eager_bits[vocab..2 * vocab]) as u32);
            tok0 = next0;
            tok1 = next1;
        }
        assert_eq!(exec.total_launches(), 63);
        assert_eq!(exec.stats().hits, 62);
        assert_eq!(exec.stats().misses, 1);
        assert_eq!(exec.stats().recaptures, 0);
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed CUDA T1/SCB/LoRA kernels"]
    fn mixed_lora_seals_cow_early_drop_killer() {
        require_cuda_fast_graph_kernels().expect(
            "mixed_lora_seals_cow_early_drop_killer requires CUDA device + landed Fast T1/SCB CUDA pipelines",
        );
        let dev = CudaDevice::system_default().unwrap();
        let model = load_tiny_fast_cuda_model();
        let vocab = model.config.vocab_size;

        let base_hostmem = HOSTMEM_LIVE.load(Ordering::Relaxed);
        let base_vram = dev.current_allocated_size();
        {
            let mut pool = PagedKvPool::for_model(&model, 16, 64, &KvCacheConfig::default()).unwrap();
            let mut seq0 = pool.new_seq();
            let mut seq1 = pool.new_seq();
            let mut eager_pool =
                PagedKvPool::for_model(&model, 16, 64, &KvCacheConfig::default()).unwrap();
            let mut eseq0 = eager_pool.new_seq();
            let mut eseq1 = eager_pool.new_seq();

            // Prime to pos=60 on both pools.
            let prefix: Vec<u32> = (1..=60).map(|i| (i % vocab as u32).max(1)).collect();
            let _ = model
                .forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut seq0, &mut seq1],
                    &[&prefix, &prefix],
                    &[false, false],
                )
                .unwrap();
            let _ = model
                .forward_batch_tokens_paged(
                    &mut eager_pool,
                    &mut [&mut eseq0, &mut eseq1],
                    &[&prefix, &prefix],
                    &[false, false],
                )
                .unwrap();

            let mut exec = DecodeGraphExecutor::new_forced(2);
            let cfg = arena_cfg_for(&model, 2, pool.num_blocks());
            let mut kv_arrays: Vec<&Array> = Vec::with_capacity(pool.layers() * 2);
            for l in 0..pool.layers() {
                kv_arrays.push(pool.k_pool(l).unwrap());
                kv_arrays.push(pool.v_pool(l).unwrap());
            }
            let kv_targets = DecodeGraphExecutor::collect_kv_storages(&kv_arrays);
            let key = CaptureKey {
                model_id: 2,
                bucket: 2,
                loop_depth: 0,
                kv_mode: KvMode::Paged,
                bank_gen: 1,
                lora_topology_hash: 1,
                kv_epoch: 0,
                paged_cap: pool.num_blocks(),
                dyadic_cap: 64,
            };

            let mut expected_boundaries = 0u64;
            for pos in 60..=135usize {
                let is_seal = pos == 64 || pos == 128;
                let is_cow = pos == 80;
                // Exercise active count changes (2 -> 1 -> 2) and route gain crossing zero under one bank_gen!
                let active_slots = if (90..96).contains(&pos) { 1 } else { 2 };
                let elig = DecodeEligibilityInput {
                    active_slots,
                    tokens_per_slot: vec![1; active_slots],
                    needs_dyadic_seal: is_seal,
                    needs_cow_prologue: is_cow,
                    kv_address_changed: false,
                    ..Default::default()
                };
                let decision = exec.plan_tick(&elig).unwrap();
                if is_seal {
                    assert_eq!(
                        decision,
                        CaptureDecision::Uncaptured {
                            reason: GraphBoundaryReason::H8DyadicSeal,
                            bump_kv_epoch: false,
                        }
                    );
                    expected_boundaries += 1;
                    continue;
                }
                if is_cow {
                    assert_eq!(
                        decision,
                        CaptureDecision::Uncaptured {
                            reason: GraphBoundaryReason::H10CowPrologue,
                            bump_kv_epoch: false,
                        }
                    );
                    expected_boundaries += 1;
                    continue;
                }

                let mut scb = StepControlBlock::new(2, 0).unwrap();
                scb.active_slots = active_slots as u32;
                scb.head_modality_mask[0] = MODALITY_ALL;
                scb.slots[0].token_id = ((pos % vocab) as u32).max(1);
                scb.slots[0].position = pos as u32;
                scb.slots[0].seq_len = (pos + 1) as u32;
                scb.slots[0].slot_flags = SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT);
                let gain = if pos % 3 == 0 { 0.0 } else { 0.5 };
                scb.slots[0].set_lora_heads(&[(0, gain)]).unwrap();
                if active_slots == 1 {
                    scb.slots[1].slot_flags = 0;
                } else {
                    scb.slots[1].token_id = (((pos + 3) % vocab) as u32).max(1);
                    scb.slots[1].position = pos as u32;
                    scb.slots[1].seq_len = (pos + 1) as u32;
                }
                scb.max_vis_len = (pos + 1) as u32;

                let tok0 = [scb.slots[0].token_id];
                let tok1 = [scb.slots[1].token_id];
                let out = exec
                    .execute_captured_roots(key, &scb, 0, cfg.clone(), kv_targets.clone(), |_arena| {
                        model.forward_batch_tokens_paged(
                            &mut pool,
                            &mut [&mut seq0, &mut seq1],
                            &[&tok0, &tok1],
                            &[false, false],
                        )
                    })
                    .unwrap();
                let eager_out = model
                    .forward_batch_tokens_paged(
                        &mut eager_pool,
                        &mut [&mut eseq0, &mut eseq1],
                        &[&tok0, &tok1],
                        &[false, false],
                    )
                    .unwrap();
                let cap_bits: Vec<u32> = out[0]
                    .read_bytes(0, vocab * size_of::<u32>())
                    .unwrap()
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert_eq!(cap_bits, eager_out[0].to_bits().unwrap(), "pos {pos}: 0-ULP mismatch");
            }
            assert_eq!(exec.stats().boundaries, expected_boundaries);
            assert_eq!(exec.stats().recaptures, 0, "stable seals/CoW/route changes must cause 0 recaptures");
            assert_eq!(exec.stats().misses, 1);
            // Early drop without manual sync drains `last_launch_event` before freeing owners.
            drop(exec);
        }
        alloc::clear_cache();
        assert_eq!(HOSTMEM_LIVE.load(Ordering::Relaxed), base_hostmem);
        assert_eq!(dev.current_allocated_size(), base_vram);
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner"]
    fn peak_memory_killer() {
        let dev = CudaDevice::system_default().expect("CUDA GPU required for peak_memory_killer");
        let mut caps = TransportCapabilities::probe();
        caps.unified_memory = false;
        caps.coherent_host_map = false;

        let ring_bytes = MIN_RING_BYTES;
        let header_bytes: u64 = 4096;
        let weight_bytes: usize = 4 << 20; // 4 MiB verbatim weight payload
        let rss_before = process_rss_bytes();
        let vram_before = dev.current_allocated_size();
        alloc::reset_peak();

        let tr = StagedPinnedRingTransport::new(caps, Some(ring_bytes), true).unwrap();
        let tmp = std::env::temp_dir().join("rustymetal-cuda-peak-mem-killer.bin");
        let mut file_bytes = vec![0u8; header_bytes as usize + weight_bytes];
        for (i, b) in file_bytes[header_bytes as usize..].iter_mut().enumerate() {
            *b = ((i * 31 + 17) & 0xff) as u8;
        }
        std::fs::write(&tmp, &file_bytes).unwrap();
        let shard = tr.open_shard(&tmp, true).unwrap();

        let st = tr
            .load_tensor_async(
                shard.as_ref(),
                TensorByteSpan {
                    shard_id: 0,
                    file_offset: header_bytes,
                    byte_len: weight_bytes,
                    verbatim: true,
                    align_bytes: 4096,
                },
                StagingTransform::Verbatim,
                TargetDevice::Gpu,
            )
            .unwrap()
            .wait()
            .unwrap();
        let rss_peak = process_rss_bytes().saturating_sub(rss_before);
        let vram_peak_hwm = (alloc::device_vram_peak_bytes().max(0) as u64)
            .max(dev.current_allocated_size().saturating_sub(vram_before));

        assert_eq!(st.read_bytes(0, weight_bytes).unwrap(), &file_bytes[header_bytes as usize..]);
        let max_ram = ring_bytes as u64 + header_bytes + (64 << 20);
        let max_vram = ((weight_bytes as f64) * 1.02) as u64;
        assert!(
            rss_peak <= max_ram,
            "host RSS peak delta {rss_peak} exceeded spec §3 bound {max_ram} (ring + header + 64 MiB)"
        );
        assert!(
            vram_peak_hwm <= max_vram,
            "VRAM high-water delta {vram_peak_hwm} exceeded spec §3 bound {max_vram} (1.02 * weights)"
        );
        assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
        drop(st);
        drop(shard);
        drop(tr);
        alloc::clear_cache();
        assert_eq!(dev.current_allocated_size(), vram_before);
        let _ = std::fs::remove_file(&tmp);
    }
}
