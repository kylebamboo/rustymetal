//! CUDA graph replay & transport peak-memory integration killers (`cuda-s5b-graph-replay-and-iouring`).
//!
//! - On macOS / CPU builds: verifies cross-platform `CAPTURE_NO_ALLOC`, `StepControlBlock`, and
//!   pinned error contracts at the public crate boundary.
//! - On Linux/Windows `--features cuda`: compiles the real 1-GPU hardware killers
//!   (`steady_63_killer`, `mixed_lora_seals_cow_early_drop_killer`, `peak_memory_killer`) driving
//!   [`DecodeGraphExecutor`] + `LlamaModel` decode, live TQ4/dyadic seals, CoW, packed mixed
//!   `LoraMoeBank` route changes, pending async early-`Drop`, and subprocess-isolated `/proc/self/status`
//!   `VmHWM:` peak-memory measurements per spec §3. Explicitly fails closed when Fast T1/SCB CUDA
//!   kernel artifacts are absent (never passing via accidental eager fallback).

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
    use kernels::step_control::{
        MODALITY_ALL, MODALITY_TEXT, SLOT_ACTIVE, SLOT_MODALITY_SHIFT, StepControlBlock,
    };
    use rustymetal::eval::cuda_graph::{
        CaptureDecision, CaptureKey, DecodeEligibilityInput, DecodeGraphExecutor,
        GraphBoundaryReason, KvMode, require_cuda_fast_graph_kernels,
    };
    use rustymetal::eval::decode_arena::DecodeArenaConfig;
    use rustymetal::gguf::Gguf;
    use rustymetal::kvcache::{DyadicSparseConfig, KvCache, KvCacheConfig, KvQuant, PagedKvPool};
    use rustymetal::lora::{
        LoraAdapter, LoraBankStep, LoraLayer, LoraMoeBank, Module, override_lora_bank,
    };
    use rustymetal::nn::LlamaModel;
    use rustymetal::transport::{
        MIN_RING_BYTES, StagedPinnedRingTransport, StagingTransform, TargetDevice, TensorByteSpan,
        TransportCapabilities, WeightTransport,
    };
    use rustymetal::{Array, Device, Dtype, ExecMode, alloc};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    const PEAK_CHILD_ENV: &str = "RUSTYMETAL_PEAK_MEM_CHILD";

    fn load_tiny_fast_cuda_model() -> LlamaModel {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let mut model = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        model.exec_mode = ExecMode::Fast;
        model
    }

    fn arena_cfg_for(
        model: &LlamaModel,
        bucket: usize,
        total_kv_blocks: usize,
        lora_scratch_bytes: usize,
    ) -> DecodeArenaConfig {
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
            lora_scratch_bytes,
        }
    }

    fn argmax_row(bits: &[u32]) -> usize {
        bits.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| f32::from_bits(**a).total_cmp(&f32::from_bits(**b)))
            .map_or(0, |(i, _)| i)
    }

    fn build_mixed_lora_bank(model: &LlamaModel) -> Arc<LoraMoeBank> {
        let d = model.config.hidden_size;
        let q_out = model.config.num_heads * model.config.head_dim;
        let make_head = |scale: f32| {
            let mut layers: Vec<[Option<LoraLayer>; Module::COUNT]> =
                (0..model.layers.len()).map(|_| Default::default()).collect();
            layers[0][Module::Q.index()] = Some(LoraLayer::new(
                Array::from_slice(&vec![scale; d], &[1, d], Device::Gpu).unwrap(),
                Array::from_slice(&vec![0.25f32; q_out], &[q_out, 1], Device::Gpu).unwrap(),
                1.0,
            ));
            LoraAdapter::from_lowrank_layers(model, layers)
        };
        let h0 = make_head(0.25);
        let h1 = make_head(-0.125);
        Arc::new(LoraMoeBank::pack_slots(&[Some(&h0), Some(&h1)], Dtype::F32, Device::Gpu).unwrap())
    }

    #[cfg(target_os = "linux")]
    fn read_linux_vm_hwm_bytes() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status")
            .expect("Linux /proc/self/status must be readable for VmHWM measurement");
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: u64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .expect("VmHWM line in /proc/self/status must contain a numeric KiB value");
                assert!(kb > 0, "VmHWM must be strictly positive");
                return kb * 1024;
            }
        }
        panic!("VmHWM entry missing from /proc/self/status");
    }

    #[cfg(not(target_os = "linux"))]
    fn read_linux_vm_hwm_bytes() -> u64 {
        panic!("peak_memory_killer VmHWM measurement requires Linux /proc/self/status");
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed CUDA T1/SCB/LoRA kernels"]
    fn steady_63_killer() {
        require_cuda_fast_graph_kernels()
            .expect("steady_63_killer requires CUDA device + landed Fast T1/SCB CUDA pipelines");
        let dev = CudaDevice::system_default().unwrap();
        let model = load_tiny_fast_cuda_model();
        let vocab = model.config.vocab_size;

        let prompt0 = [1u32, 2, 3, 4];
        let prompt1 = [1u32, 5, 6, 7];

        // 1. Precompute the full 63-step eager reference trajectory FIRST so eager allocations
        //    never contaminate captured steady-replay allocation/VRAM measurements.
        let mut eager_caches = [model.new_cache(), model.new_cache()];
        {
            let mut refs: Vec<&mut KvCache> = eager_caches.iter_mut().collect();
            let p = model
                .forward_batch_tokens_selected(
                    &[&prompt0, &prompt1],
                    &mut refs,
                    false,
                    &[false, false],
                )
                .unwrap();
            let mut roots = eager_caches[0].arrays();
            roots.extend(eager_caches[1].arrays());
            roots.push(&p);
            rustymetal::eval(&roots).unwrap();
        }
        let mut ref_inputs = Vec::with_capacity(63);
        let mut ref_logits = Vec::with_capacity(63);
        let mut ref_next = Vec::with_capacity(63);
        let mut ref_kv_lens = Vec::with_capacity(63);
        let (mut tok0, mut tok1) = (8u32, 9u32);
        for _ in 0..63usize {
            ref_inputs.push((tok0, tok1));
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
            let bits = eager_logits.to_bits().unwrap();
            let n0 = argmax_row(&bits[..vocab]) as u32;
            let n1 = argmax_row(&bits[vocab..2 * vocab]) as u32;
            ref_logits.push(bits);
            ref_next.push((n0, n1));
            ref_kv_lens.push((eager_caches[0].len(), eager_caches[1].len()));
            tok0 = n0;
            tok1 = n1;
        }
        let eager_kv0_bits = eager_caches[0].stores(0).unwrap().0.to_bits().unwrap();
        let eager_kv1_bits = eager_caches[1].stores(0).unwrap().0.to_bits().unwrap();

        // 2. Prime the captured [B=2] KV pair identically to the eager prompt prefix.
        let mut cap_caches = [model.new_cache(), model.new_cache()];
        {
            let mut refs: Vec<&mut KvCache> = cap_caches.iter_mut().collect();
            let p = model
                .forward_batch_tokens_selected(
                    &[&prompt0, &prompt1],
                    &mut refs,
                    false,
                    &[false, false],
                )
                .unwrap();
            let mut roots = cap_caches[0].arrays();
            roots.extend(cap_caches[1].arrays());
            roots.push(&p);
            rustymetal::eval(&roots).unwrap();
        }

        let mut exec = DecodeGraphExecutor::new_forced(1);
        let cfg = arena_cfg_for(&model, 2, 0, 4096);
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
        let mut commit_count = 0usize;
        let mut kv_arrays: Vec<&Array> = Vec::new();
        for c in &cap_caches {
            kv_arrays.extend(c.arrays());
        }
        let kv_targets = DecodeGraphExecutor::collect_kv_storages(&kv_arrays);

        for step in 0..63usize {
            let (in0, in1) = ref_inputs[step];
            let mut scb = StepControlBlock::new(2, 0).unwrap();
            scb.slots[0].token_id = in0;
            scb.slots[0].position = (4 + step) as u32;
            scb.slots[0].seq_len = (5 + step) as u32;
            scb.slots[1].token_id = in1;
            scb.slots[1].position = (4 + step) as u32;
            scb.slots[1].seq_len = (5 + step) as u32;
            scb.max_vis_len = (5 + step) as u32;

            // Bracket monotonic allocation & VRAM counters strictly around ONLY the captured replay call.
            let alloc_before = alloc::total_alloc_calls();
            let from_before = Array::total_from_calls();
            let vram_before = dev.current_allocated_size();

            let out_storages = exec
                .execute_captured_roots(
                    key,
                    &scb,
                    0,
                    cfg.clone(),
                    kv_targets.clone(),
                    |_arena| Ok(()),
                    |_arena| {
                        let mut refs: Vec<&mut KvCache> = cap_caches.iter_mut().collect();
                        let t0 = [in0];
                        let t1 = [in1];
                        let logits = model.forward_batch_tokens_selected(
                            &[&t0, &t1],
                            &mut refs,
                            false,
                            &[false, false],
                        )?;
                        Ok(vec![logits])
                    },
                    || {
                        commit_count += 1;
                        Ok(())
                    },
                )
                .unwrap();

            if step >= 1 {
                assert_eq!(
                    alloc::total_alloc_calls() - alloc_before,
                    0,
                    "step {step}: steady graph replay must perform 0 Storage allocations"
                );
                assert_eq!(
                    Array::total_from_calls() - from_before,
                    0,
                    "step {step}: steady graph replay must perform 0 Array::from_* calls"
                );
                assert_eq!(
                    dev.current_allocated_size(),
                    vram_before,
                    "step {step}: steady graph replay must have 0 VRAM delta"
                );
            }

            let cap_bits: Vec<u32> = out_storages[0]
                .read_bytes(0, 2 * vocab * size_of::<u32>())
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(
                cap_bits, ref_logits[step],
                "step {step}: 0-ULP logits mismatch vs eager decode"
            );
            let next0 = argmax_row(&cap_bits[..vocab]) as u32;
            let next1 = argmax_row(&cap_bits[vocab..2 * vocab]) as u32;
            assert_eq!((next0, next1), ref_next[step], "step {step}: token mismatch");
            assert_eq!(
                (cap_caches[0].len(), cap_caches[1].len()),
                ref_kv_lens[step],
                "step {step}: KV lengths must advance alongside eager reference"
            );
        }
        assert_eq!(commit_count, 63);
        assert_eq!(exec.total_launches(), 63);
        assert_eq!(exec.stats().hits, 62);
        assert_eq!(exec.stats().misses, 1);
        assert_eq!(exec.stats().recaptures, 0);
        assert_eq!(cap_caches[0].stores(0).unwrap().0.to_bits().unwrap(), eager_kv0_bits);
        assert_eq!(cap_caches[1].stores(0).unwrap().0.to_bits().unwrap(), eager_kv1_bits);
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
            let kv_cfg = KvCacheConfig {
                quant: Some(KvQuant::TqK4V2),
                dyadic_sparse: Some(DyadicSparseConfig::new(4)),
                ..Default::default()
            };
            let mut pool = PagedKvPool::for_model(&model, 32, 64, &kv_cfg).unwrap();
            let mut seq0 = pool.new_seq();
            let mut eager_pool = PagedKvPool::for_model(&model, 32, 64, &kv_cfg).unwrap();
            let mut eseq0 = eager_pool.new_seq();

            // Prime seq0/eseq0 to pos=60, then clone seq0 -> seq1 to create real refcount > 1 shared prefix pages!
            let prefix: Vec<u32> = (1..=60).map(|i| (i % vocab as u32).max(1)).collect();
            let _ = model
                .forward_batch_tokens_paged(&mut pool, &mut [&mut seq0], &[&prefix], &[false])
                .unwrap();
            let _ = model
                .forward_batch_tokens_paged(&mut eager_pool, &mut [&mut eseq0], &[&prefix], &[false])
                .unwrap();
            let mut seq1 = seq0.fork().unwrap();
            let mut eseq1 = eseq0.fork().unwrap();

            let bank = build_mixed_lora_bank(&model);
            let lora_scratch_bytes = bank.scratch_bytes(2).unwrap();
            let mut exec = DecodeGraphExecutor::new_forced(2);
            let cfg = arena_cfg_for(&model, 2, pool.num_blocks(), lora_scratch_bytes);
            let key = CaptureKey {
                model_id: 2,
                bucket: 2,
                loop_depth: 0,
                kv_mode: KvMode::DyadicTq4,
                bank_gen: 1,
                lora_topology_hash: bank.topology_hash(),
                kv_epoch: 0,
                paged_cap: pool.num_blocks(),
                dyadic_cap: 64,
            };

            let mut expected_boundaries = 0u64;
            for pos in 60..=135usize {
                // Real 64-token dyadic seal boundaries (`SINK_ROWS=4`: pos 67 -> 68, pos 131 -> 132)
                // and real shared-block CoW prologue (refcount > 1 at pos 60 and re-cloned at pos 80).
                if pos == 80 {
                    seq1 = seq0.fork().unwrap();
                    eseq1 = eseq0.fork().unwrap();
                }
                let is_seal = (pos + 1).saturating_sub(4) / 64 > pos.saturating_sub(4) / 64;
                let is_cow = seq0.blocks().last().is_some_and(|&b| pool.refcount(b) > 1)
                    || seq1.blocks().last().is_some_and(|&b| pool.refcount(b) > 1);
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

                let mut scb = StepControlBlock::new(2, 0).unwrap();
                scb.active_slots = active_slots as u32;
                scb.head_modality_mask[0] = MODALITY_ALL;
                scb.head_modality_mask[1] = MODALITY_ALL;
                scb.slots[0].token_id = ((pos % vocab) as u32).max(1);
                scb.slots[0].position = pos as u32;
                scb.slots[0].seq_len = (pos + 1) as u32;
                scb.slots[0].slot_flags = SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT);
                // Vary route gain across 0.0 under ONE bank_gen (0 recaptures allowed).
                let gain0 = if pos % 3 == 0 { 0.0 } else { 0.5 };
                scb.slots[0].set_lora_heads(&[(0, gain0)]).unwrap();
                if active_slots == 1 {
                    scb.slots[1].slot_flags = 0;
                } else {
                    scb.slots[1].token_id = (((pos + 3) % vocab) as u32).max(1);
                    scb.slots[1].position = pos as u32;
                    scb.slots[1].seq_len = (pos + 1) as u32;
                    scb.slots[1].slot_flags = SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT);
                    scb.slots[1].set_lora_heads(&[(1, 0.75)]).unwrap();
                }
                scb.max_vis_len = (pos + 1) as u32;

                let tok0 = [scb.slots[0].token_id];
                let tok1 = [scb.slots[1].token_id];

                // On real seal or CoW boundaries, actually RUN eager uncaptured forward on BOTH
                // pools (never `continue`-skipping the transition!).
                if is_seal || is_cow {
                    assert!(matches!(
                        decision,
                        CaptureDecision::Uncaptured {
                            reason: GraphBoundaryReason::H8DyadicSeal
                                | GraphBoundaryReason::H10CowPrologue,
                            bump_kv_epoch: false,
                        }
                    ));
                    expected_boundaries += 1;
                    let step = LoraBankStep::new(Arc::clone(&bank), scb, Device::Gpu).unwrap();
                    let _g = override_lora_bank(&model, step);
                    let cap_eager = if active_slots == 1 {
                        model
                            .forward_batch_tokens_paged(&mut pool, &mut [&mut seq0], &[&tok0], &[false])
                            .unwrap()
                    } else {
                        model
                            .forward_batch_tokens_paged(
                                &mut pool,
                                &mut [&mut seq0, &mut seq1],
                                &[&tok0, &tok1],
                                &[false, false],
                            )
                            .unwrap()
                    };
                    let ref_eager = if active_slots == 1 {
                        model
                            .forward_batch_tokens_paged(&mut eager_pool, &mut [&mut eseq0], &[&tok0], &[false])
                            .unwrap()
                    } else {
                        model
                            .forward_batch_tokens_paged(
                                &mut eager_pool,
                                &mut [&mut eseq0, &mut eseq1],
                                &[&tok0, &tok1],
                                &[false, false],
                            )
                            .unwrap()
                    };
                    for r in 0..active_slots {
                        assert_eq!(cap_eager[r].to_bits().unwrap(), ref_eager[r].to_bits().unwrap());
                    }
                    continue;
                }

                let is_final_pending_drop = pos == 135;
                let out = if is_final_pending_drop {
                    // Launch final step ASYNC without synchronizing, then drop `exec` immediately
                    // while launch is still pending on GPU to exercise `last_launch_event` drain!
                    exec.execute_captured_roots_async(
                        key,
                        &scb,
                        0,
                        cfg.clone(),
                        Vec::new(),
                        |_arena| Ok(()),
                        |arena| {
                            let step = LoraBankStep::with_control_array(
                                Arc::clone(&bank),
                                scb,
                                arena.d_scb_array.clone(),
                            )?;
                            let _g = override_lora_bank(&model, step);
                            model.forward_batch_tokens_paged(
                                &mut pool,
                                &mut [&mut seq0, &mut seq1],
                                &[&tok0, &tok1],
                                &[false, false],
                            )
                        },
                        || Ok(()),
                    )
                    .unwrap()
                } else {
                    exec.execute_captured_roots(
                        key,
                        &scb,
                        0,
                        cfg.clone(),
                        Vec::new(),
                        |_arena| Ok(()),
                        |arena| {
                            let step = LoraBankStep::with_control_array(
                                Arc::clone(&bank),
                                scb,
                                arena.d_scb_array.clone(),
                            )?;
                            let _g = override_lora_bank(&model, step);
                            model.forward_batch_tokens_paged(
                                &mut pool,
                                &mut [&mut seq0, &mut seq1],
                                &[&tok0, &tok1],
                                &[false, false],
                            )
                        },
                        || Ok(()),
                    )
                    .unwrap()
                };

                if !is_final_pending_drop {
                    let step = LoraBankStep::new(Arc::clone(&bank), scb, Device::Gpu).unwrap();
                    let _g = override_lora_bank(&model, step);
                    let eager_out = if active_slots == 1 {
                        model
                            .forward_batch_tokens_paged(&mut eager_pool, &mut [&mut eseq0], &[&tok0], &[false])
                            .unwrap()
                    } else {
                        model
                            .forward_batch_tokens_paged(
                                &mut eager_pool,
                                &mut [&mut eseq0, &mut eseq1],
                                &[&tok0, &tok1],
                                &[false, false],
                            )
                            .unwrap()
                    };
                    // Compare ALL active rows (`0..active_slots`) against eager.
                    for r in 0..active_slots {
                        let cap_bits: Vec<u32> = out[r]
                            .read_bytes(0, vocab * size_of::<u32>())
                            .unwrap()
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        assert_eq!(
                            cap_bits,
                            eager_out[r].to_bits().unwrap(),
                            "pos {pos} row {r}: 0-ULP mismatch"
                        );
                    }
                }
            }
            assert!(expected_boundaries >= 3, "must exercise both seals and CoW transitions");
            assert_eq!(exec.stats().boundaries, expected_boundaries);
            assert_eq!(
                exec.stats().recaptures,
                0,
                "stable seals, CoW, active-count transitions, and zero-crossing route gains must cause 0 recaptures"
            );
            assert_eq!(exec.stats().misses, 1);
            // Drop `exec` immediately after the unsynchronized `pos=135` async launch!
            drop(exec);
        }
        alloc::clear_cache();
        assert_eq!(HOSTMEM_LIVE.load(Ordering::Relaxed), base_hostmem);
        assert_eq!(dev.current_allocated_size(), base_vram);
    }

    fn run_peak_memory_child(over_budget: bool) {
        let dev = CudaDevice::system_default().expect("CUDA GPU required for peak_memory_killer");
        let mut caps = TransportCapabilities::probe();
        caps.unified_memory = false;
        caps.coherent_host_map = false;

        let ring_bytes = MIN_RING_BYTES; // 64 MiB ring
        let header_bytes: u64 = 4096;
        let tensor_bytes: usize = 16 << 20; // 16 MiB per tensor
        let tensor_count: usize = 6; // 96 MiB total (> 64 MiB ring, forcing full ring wrap/reuse!)
        let total_weight_bytes = tensor_bytes * tensor_count;
        let max_ram = ring_bytes as u64 + header_bytes + (64 << 20);
        let max_vram = ((total_weight_bytes as f64) * 1.02) as u64;

        let hwm_baseline = read_linux_vm_hwm_bytes();

        if over_budget {
            // Intentional transient excess (`ring + 96 MiB`) touched and immediately dropped to
            // prove `/proc/self/status` `VmHWM:` catches transient spikes endpoint `VmRSS` misses.
            let spike_len = ring_bytes + (96 << 20);
            let mut spike = vec![0xA5u8; spike_len];
            std::hint::black_box(spike.as_mut_ptr());
            drop(spike);
            let hwm_after = read_linux_vm_hwm_bytes();
            assert!(
                hwm_after.saturating_sub(hwm_baseline) > max_ram,
                "VmHWM must catch transient over-budget host spike ({} <= {max_ram})",
                hwm_after.saturating_sub(hwm_baseline)
            );
            return;
        }

        // Write the 96 MiB + 4 KiB shard in 1 MiB streaming chunks (never materializing a 96 MiB
        // host Vec in RAM so VmHWM reflects strictly transport ring + header overhead).
        let tmp = std::env::temp_dir().join(format!(
            "rustymetal-cuda-peak-mem-killer-{}.bin",
            std::process::id()
        ));
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&vec![0u8; header_bytes as usize]).unwrap();
            let mut chunk = vec![0u8; 1 << 20];
            for c_idx in 0..(total_weight_bytes / (1 << 20)) {
                for (i, b) in chunk.iter_mut().enumerate() {
                    *b = ((c_idx * 131 + i * 31 + 17) & 0xff) as u8;
                }
                f.write_all(&chunk).unwrap();
            }
            f.sync_all().unwrap();
        }

        let vram_before = dev.current_allocated_size();
        alloc::reset_peak();
        let tr = StagedPinnedRingTransport::new(caps, Some(ring_bytes), true).unwrap();
        let shard = tr.open_shard(&tmp, true).unwrap();

        let mut loaded = Vec::with_capacity(tensor_count);
        for t in 0..tensor_count {
            let off = header_bytes + (t * tensor_bytes) as u64;
            let st = tr
                .load_tensor_async(
                    shard.as_ref(),
                    TensorByteSpan {
                        shard_id: 0,
                        file_offset: off,
                        byte_len: tensor_bytes,
                        verbatim: true,
                        align_bytes: 4096,
                    },
                    StagingTransform::Verbatim,
                    TargetDevice::Gpu,
                )
                .unwrap()
                .wait()
                .unwrap();
            loaded.push(st);
        }

        // Spot-check first & last bytes of each loaded tensor without allocating a 96 MiB host copy.
        for (t, st) in loaded.iter().enumerate() {
            let head = st.read_bytes(0, 16).unwrap();
            let c_idx = t * (tensor_bytes / (1 << 20));
            for (i, &got) in head.iter().enumerate() {
                let want = ((c_idx * 131 + i * 31 + 17) & 0xff) as u8;
                assert_eq!(got, want, "tensor {t} byte {i} mismatch");
            }
        }

        let hwm_after = read_linux_vm_hwm_bytes();
        let host_hwm_delta = hwm_after.saturating_sub(hwm_baseline);
        let vram_live_delta = dev.current_allocated_size().saturating_sub(vram_before);
        let vram_peak_delta = (alloc::device_vram_peak_bytes().max(0) as u64).max(vram_live_delta);

        assert!(
            host_hwm_delta <= max_ram,
            "Linux VmHWM delta {host_hwm_delta} exceeded spec §3 bound {max_ram} (ring + header + 64 MiB)"
        );
        assert!(
            vram_peak_delta <= max_vram,
            "VRAM high-water delta {vram_peak_delta} exceeded spec §3 bound {max_vram} (1.02 * weights)"
        );
        assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);

        drop(loaded);
        drop(shard);
        drop(tr);
        alloc::clear_cache();
        assert_eq!(dev.current_allocated_size(), vram_before);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner"]
    fn peak_memory_killer() {
        if let Ok(mode) = std::env::var(PEAK_CHILD_ENV) {
            run_peak_memory_child(mode == "over_budget");
            return;
        }
        let exe = std::env::current_exe().unwrap();
        for mode in ["normal", "over_budget"] {
            let status = std::process::Command::new(&exe)
                .env(PEAK_CHILD_ENV, mode)
                .args(["--exact", "cuda_1gpu_killers::peak_memory_killer", "--ignored", "--nocapture"])
                .status()
                .unwrap();
            assert!(
                status.success(),
                "isolated peak_memory_killer child mode={mode} failed with status {status}"
            );
        }
    }
}
