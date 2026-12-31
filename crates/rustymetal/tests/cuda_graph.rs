//! CUDA graph replay & transport peak-memory integration killers (`cuda-s5b-graph-replay-and-iouring`).
//!
//! - On macOS / CPU builds: verifies cross-platform `CAPTURE_NO_ALLOC`, `StepControlBlock`,
//!   static-SCB encoder refusal gate, and pinned error contracts at the public crate boundary.
//! - On Linux/Windows `--features cuda`:
//!   1. `scb_executor_steady_63_and_pending_async_drop_killer`: real SCB-driven `DecodeGraphExecutor`
//!      GPU killer exercising `execute_captured_roots` + `execute_captured_roots_async` over 63
//!      `[B=2, 1]` steps reading `arena.d_scb_array` + staged `arena.act_a` with real
//!      `stage_tables` and `on_step_commit`, asserting `0-ULP` parity vs eager on every step,
//!      `0` monotonic `Storage::alloc` / `Array::from_*` / VRAM deltas on replay, exact stage &
//!      commit counts, and early `Drop` while an async launch is actually pending (`0` leaks).
//!   2. `llama_static_scb_parity_and_mixed_lora_seal_cow_killer`: full-model `LlamaModel` static
//!      SCB parity + mixed-LoRA/seal/CoW gate explicitly gated on
//!      `require_cuda_static_scb_decode_encoder()?` until `cuda-s5a` lands its static encoder.
//!   3. `peak_memory_killer`: isolated child subprocess measuring Linux `/proc/self/status` `VmHWM:`
//!      and same-domain `Storage` + CUDA driver VRAM bounds over a 96 MiB `StagedPinnedRing` load
//!      with `allow_gds = false` (verifying zero GDS bypass and full NVMe/H2D staging).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use kernels::metal::cuda::{ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC, ERR_CAPTURE_MODE_THREAD_LOCAL};
use kernels::metal::{CaptureNoAllocGuard, enter_capture_no_alloc};
use kernels::step_control::{MAX_GRAPH_SLOTS, StepControlBlock};
use rustymetal::eval::cuda_graph::{
    ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE, cuda_static_scb_decode_encoder_available,
    require_cuda_static_scb_decode_encoder,
};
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
    assert!(!cuda_static_scb_decode_encoder_available());
    assert_eq!(
        require_cuda_static_scb_decode_encoder().unwrap_err(),
        Error::Unsupported(ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE.into())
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
    use kernels::metal::cuda::pinned_host_live_bytes;
    use kernels::step_control::{
        MODALITY_ALL, MODALITY_TEXT, SLOT_ACTIVE, SLOT_MODALITY_SHIFT, StepControlBlock,
    };
    use rustymetal::eval::cuda_graph::{
        CaptureKey, DecodeGraphExecutor, KvMode, require_cuda_fast_graph_kernels,
        require_cuda_static_scb_decode_encoder,
    };
    use rustymetal::eval::decode_arena::DecodeArenaConfig;
    use rustymetal::gguf::Gguf;
    use rustymetal::lora::{LoraAdapter, LoraBankStep, LoraLayer, LoraMoeBank, Module};
    use rustymetal::nn::LlamaModel;
    use rustymetal::transport::{
        MIN_RING_BYTES, StagedPinnedRingTransport, StagingTransform, TargetDevice, TensorByteSpan,
        TransportCapabilities, WeightTransport,
    };
    use rustymetal::{Array, Device, Dtype, ExecMode, alloc};
    use std::path::PathBuf;
    use std::sync::Arc;

    const PEAK_CHILD_ENV: &str = "RUSTYMETAL_PEAK_MEM_CHILD";

    fn load_tiny_fast_cuda_model() -> LlamaModel {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let mut model = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        model.exec_mode = ExecMode::Fast;
        model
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

    /// Real SCB-driven `DecodeGraphExecutor` GPU killer exercising 63 `[B=2, 1]` replay steps:
    /// - Reads live device `arena.d_scb_array` (staged per step via 2-slot pinned `h_scb[0..2]` ->
    ///   `cuMemcpyHtoDAsync_v2` -> `copy_done[i]`) AND live staged `arena.act_a` (updated in
    ///   `stage_tables` with zero allocations), plus `LoraBankStep::with_control_array` (`Prim::LoraMoeBankAdd`)
    ///   with zero-crossing route gains and `active_slots` transitions under one `bank_gen`.
    /// - Compares EVERY step (`0..63`, including step-62 async output after isolated `exec.clear()`
    ///   with arenas + `h_act` kept alive and no manual sync) bit-exact (`0-ULP`) vs eager.
    /// - Brackets `alloc::total_alloc_calls()`, `Array::total_from_calls()`, and
    ///   `ctx.device.current_allocated_size()` strictly around ONLY captured replay steps (`== 0`).
    /// - Launches the final step (`62`) via unsynchronized `execute_captured_roots_async`, drops
    ///   ONLY the cached `CudaGraphExec` via `exec.clear()` while the launch is pending, verifies
    ///   step-62 `0-ULP` parity, then drops `exec`/`h_act` and asserts zero pinned-host / VRAM leaks.
    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed CUDA T1/SCB kernels"]
    fn scb_executor_steady_63_and_pending_async_drop_killer() {
        require_cuda_fast_graph_kernels().expect(
            "scb_executor_steady_63_and_pending_async_drop_killer requires CUDA device + landed Fast T1/SCB CUDA pipelines",
        );
        let ctx = rustymetal::context().unwrap();
        let model = load_tiny_fast_cuda_model();
        let d = model.config.hidden_size;
        let q_out = model.config.num_heads * model.config.head_dim;
        let bank = build_mixed_lora_bank(&model);
        let lora_scratch_bytes = bank.scratch_bytes(2).unwrap();

        let base_y_data: Vec<f32> = (0..2 * q_out).map(|i| ((i % 13) as f32 - 6.0) * 0.03125).collect();
        let norm_w_data = vec![1.0f32; q_out];

        let base_y = Array::from_slice(&base_y_data, &[2, q_out], Device::Gpu).unwrap();
        let norm_w = Array::from_slice(&norm_w_data, &[q_out], Device::Gpu).unwrap();
        rustymetal::eval(&[&base_y, &norm_w]).unwrap();

        let build_scb_and_act = |step: usize| -> (StepControlBlock, Vec<f32>) {
            let active_slots = if (30..36).contains(&step) { 1usize } else { 2usize };
            let tok0 = 10 + step as u32;
            let tok1 = if active_slots == 1 { 0 } else { 100 + step as u32 };
            let mut scb = StepControlBlock::new(2, 0).unwrap();
            scb.active_slots = active_slots as u32;
            scb.head_modality_mask[0] = MODALITY_ALL;
            scb.head_modality_mask[1] = MODALITY_ALL;
            scb.slots[0].token_id = tok0;
            scb.slots[0].position = (4 + step) as u32;
            scb.slots[0].seq_len = (5 + step) as u32;
            scb.slots[0].slot_flags = SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT);
            let gain0 = if step % 3 == 0 { 0.0 } else { 0.5 };
            scb.slots[0].set_lora_heads(&[(0, gain0)]).unwrap();
            if active_slots == 1 {
                scb.slots[1].slot_flags = 0;
            } else {
                scb.slots[1].token_id = tok1;
                scb.slots[1].position = (4 + step) as u32;
                scb.slots[1].seq_len = (5 + step) as u32;
                scb.slots[1].slot_flags = SLOT_ACTIVE | (MODALITY_TEXT << SLOT_MODALITY_SHIFT);
                scb.slots[1].set_lora_heads(&[(1, 0.75)]).unwrap();
            }
            scb.max_vis_len = (5 + step) as u32;
            let act: Vec<f32> = (0..2 * d)
                .map(|i| (((i + step * 3) % 17) as f32 - 8.0) * 0.0625)
                .collect();
            (scb, act)
        };

        let build_graph_ops = |scb: StepControlBlock, d_scb_arr: &Array, act_arr: &Array| -> rustymetal::Result<Vec<Array>> {
            let lora_step = LoraBankStep::with_control_array(Arc::clone(&bank), scb, d_scb_arr.clone())?;
            let adapted = lora_step.adapt(0, Module::Q, act_arr, base_y.clone())?;
            let normed = adapted.try_rms_norm(&norm_w, 1e-5)?;
            let out = normed.try_softmax(-1)?;
            Ok(vec![out])
        };

        // 1. Precompute ALL 63 eager reference outputs FIRST so eager allocations never
        //    contaminate steady captured replay measurements.
        let mut ref_outputs: Vec<Vec<u32>> = Vec::with_capacity(63);
        let mut step_inputs: Vec<(StepControlBlock, Vec<u8>)> = Vec::with_capacity(63);
        for step in 0..63usize {
            let (scb, act) = build_scb_and_act(step);
            let wire = scb.to_bytes();
            let words: Vec<u32> = wire
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let eager_scb = Array::from_indices(&words, &[words.len()], Device::Gpu).unwrap();
            let eager_act = Array::from_slice(&act, &[2, d], Device::Gpu).unwrap();
            let outs = build_graph_ops(scb, &eager_scb, &eager_act).unwrap();
            ref_outputs.push(outs[0].to_bits().unwrap());
            let act_bytes: Vec<u8> = act.into_iter().flat_map(f32::to_le_bytes).collect();
            step_inputs.push((scb, act_bytes));
        }
        // Confirm step-to-step outputs actually change (ruling out stale tick-0 replay!).
        assert_ne!(ref_outputs[0], ref_outputs[1], "consecutive steps must produce distinct outputs");
        assert_ne!(ref_outputs[1], ref_outputs[30], "active_slots transition must change outputs");

        alloc::clear_cache();
        let base_pinned = pinned_host_live_bytes();
        let base_vram = ctx.device.current_allocated_size();
        {
            let act_byte_len = 2 * d * size_of::<f32>();
            let mut h_act = ctx.device.alloc_pinned(act_byte_len).unwrap();
            let mut exec = DecodeGraphExecutor::new_forced(1);
            let cfg = DecodeArenaConfig {
                bucket: 2,
                hidden_size: d,
                vocab_size: model.config.vocab_size.max(1),
                num_layers: model.config.num_layers.max(1),
                num_kv_heads: model.config.num_kv_heads.max(1),
                head_dim: model.config.head_dim.max(1),
                max_blocks_per_slot: 4,
                total_kv_blocks: 0,
                split_k_max: 2,
                dyadic_cap: 8,
                lora_scratch_bytes,
            };
            let key = CaptureKey {
                model_id: 1,
                bucket: 2,
                loop_depth: 0,
                kv_mode: KvMode::Contiguous,
                bank_gen: 1,
                lora_topology_hash: bank.topology_hash(),
                kv_epoch: 0,
                paged_cap: 0,
                dyadic_cap: 0,
            };

            let mut stage_count = 0usize;
            let mut commit_count = 0usize;
            let mut logical_pos = [4usize, 4usize];
            let mut final_async_out = None;

            for (step, (scb, act_bytes)) in step_inputs.iter().enumerate() {
                let scb = *scb;
                let is_final_pending_drop = step == 62;

                let alloc_before = alloc::total_alloc_calls();
                let from_before = Array::total_from_calls();
                let vram_before = ctx.device.current_allocated_size();

                let stage_tables = |arena: &mut rustymetal::eval::decode_arena::DecodeArena| {
                    stage_count += 1;
                    h_act.write(0, act_bytes)?;
                    arena.stage_act_a_from_pinned(&h_act, act_byte_len, &ctx.queue)
                };
                let build_roots = |arena: &rustymetal::eval::decode_arena::DecodeArena| {
                    let act_arr = arena.act_a_array()?;
                    build_graph_ops(scb, &arena.d_scb_array, &act_arr)
                };
                let on_step_commit = || {
                    commit_count += 1;
                    logical_pos[0] += 1;
                    if scb.active_slots == 2 {
                        logical_pos[1] += 1;
                    }
                    Ok(())
                };

                let out_storages = if is_final_pending_drop {
                    exec.execute_captured_roots_async(
                        key,
                        &scb,
                        0,
                        cfg.clone(),
                        Vec::new(),
                        stage_tables,
                        build_roots,
                        on_step_commit,
                    )
                    .unwrap()
                } else {
                    exec.execute_captured_roots(
                        key,
                        &scb,
                        0,
                        cfg.clone(),
                        Vec::new(),
                        stage_tables,
                        build_roots,
                        on_step_commit,
                    )
                    .unwrap()
                };

                if step == 0 {
                    assert!(
                        ctx.device.current_allocated_size() > base_vram,
                        "positive control: step 0 arena/graph allocations must increase ctx.device VRAM"
                    );
                    assert!(
                        pinned_host_live_bytes() > base_pinned,
                        "positive control: h_act + arena pinned SCB slots must increase pinned_host_live_bytes"
                    );
                } else {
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
                        ctx.device.current_allocated_size(),
                        vram_before,
                        "step {step}: steady graph replay must have 0 VRAM delta"
                    );
                }

                if is_final_pending_drop {
                    final_async_out = Some(out_storages);
                } else {
                    let cap_bytes = out_storages[0]
                        .read_bytes(0, 2 * q_out * size_of::<u32>())
                        .unwrap();
                    let cap_bits: Vec<u32> = cap_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(u32::from_le_bytes)
                        .collect();
                    assert_eq!(
                        cap_bits, ref_outputs[step],
                        "step {step}: 0-ULP mismatch vs eager reference"
                    );
                }
            }

            assert_eq!(stage_count, 63);
            assert_eq!(commit_count, 63);
            assert_eq!(logical_pos, [4 + 63, 4 + 63 - 6]);
            assert_eq!(exec.total_launches(), 63);
            assert_eq!(exec.stats().misses, 1);
            assert_eq!(exec.stats().hits, 62);
            assert_eq!(exec.stats().recaptures, 0);

            // Tear down ONLY the cached `CudaGraphExec` via `exec.clear()` while the unsynchronized
            // step-62 async launch is pending, keeping `exec`, its `DecodeArena` (pinned SCB slots
            // + `d_scb`), and `h_act` ALIVE so zero `PinnedHostBuf::drop` / `Buffer::drop`
            // `cuCtxSynchronize` runs! Reading `final_async_out[0]` immediately without manual
            // `ctx.queue.synchronize()` proves `CudaGraphExec::drop` drained the pending launch.
            exec.clear();
            assert_eq!(exec.cached_exec_count(), 0);
            assert!(
                pinned_host_live_bytes() > base_pinned,
                "arena pinned SCB slots and h_act must stay alive during isolated CudaGraphExec::drop"
            );
            let final_async_out = final_async_out.expect("step 62 async output must be retained");
            let cap_bytes = final_async_out[0]
                .read_bytes(0, 2 * q_out * size_of::<u32>())
                .unwrap();
            let cap_bits: Vec<u32> = cap_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            assert_eq!(
                cap_bits, ref_outputs[62],
                "step 62: post-exec.clear() async output must match eager 0-ULP without manual sync"
            );
            drop(exec);
            drop(final_async_out);
            drop(h_act);
        }
        alloc::clear_cache();
        assert_eq!(pinned_host_live_bytes(), base_pinned);
        assert_eq!(ctx.device.current_allocated_size(), base_vram);
    }

    /// Full-model `LlamaModel` static-SCB parity & mixed-LoRA / dyadic-seal / CoW gate.
    ///
    /// Explicitly fails closed on `require_cuda_static_scb_decode_encoder()?` until `cuda-s5a`
    /// lands its static SCB-indexed full-model decode encoder (never capturing host-slice
    /// `forward_batch_tokens_*` closures).
    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed cuda-s5a static SCB decode encoder"]
    fn llama_static_scb_parity_and_mixed_lora_seal_cow_killer() {
        require_cuda_fast_graph_kernels()
            .expect("requires CUDA device + landed Fast T1/SCB CUDA pipelines");
        require_cuda_static_scb_decode_encoder()
            .expect("requires landed cuda-s5a static SCB full-model decode encoder");
        panic!(
            "cuda-s5a follow-up required: wire full-model LlamaModel static-SCB parity, mixed-LoRA, dyadic seal, and CoW assertions before enabling this gate"
        );
    }

    fn run_peak_memory_child(over_budget: bool) {
        let ctx = rustymetal::context().expect("CUDA GPU required for peak_memory_killer");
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

        // Same-domain VRAM baseline subtraction for BOTH `Storage` peak and CUDA driver delta.
        let storage_before = alloc::live_bytes().max(0) as u64;
        let driver_before = ctx.device.current_allocated_size();
        alloc::reset_peak();

        // Disable GDS (`allow_gds = false`) so ALL 96 MiB MUST stage through the 64 MiB pinned ring!
        let tr = StagedPinnedRingTransport::new(caps, Some(ring_bytes), false).unwrap();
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

        // Spot-check first 16 bytes of each loaded tensor without allocating a 96 MiB host copy.
        for (t, st) in loaded.iter().enumerate() {
            let head = st.read_bytes(0, 16).unwrap();
            let c_idx = t * (tensor_bytes / (1 << 20));
            for (i, &got) in head.iter().enumerate() {
                let want = ((c_idx * 131 + i * 31 + 17) & 0xff) as u8;
                assert_eq!(got, want, "tensor {t} byte {i} mismatch");
            }
        }

        let counters = tr.metrics();
        assert_eq!(
            counters.gds_bytes_read, 0,
            "StagedPinnedRing peak killer must not bypass slabs via GDS"
        );
        assert!(
            counters.nvme_bytes_read >= total_weight_bytes as u64,
            "expected >= {total_weight_bytes} NVMe bytes staged, got {}",
            counters.nvme_bytes_read
        );
        assert!(
            counters.h2d_bytes_copied >= total_weight_bytes as u64,
            "expected >= {total_weight_bytes} H2D bytes copied, got {}",
            counters.h2d_bytes_copied
        );
        assert_eq!(counters.pinned_ring_inflight_bytes, 0);

        let hwm_after = read_linux_vm_hwm_bytes();
        let host_hwm_delta = hwm_after.saturating_sub(hwm_baseline);
        let storage_peak_delta = (alloc::peak_bytes().max(0) as u64).saturating_sub(storage_before);
        let driver_delta = ctx.device.current_allocated_size().saturating_sub(driver_before);

        assert!(
            host_hwm_delta <= max_ram,
            "Linux VmHWM delta {host_hwm_delta} exceeded spec §3 bound {max_ram} (ring + header + 64 MiB)"
        );
        assert!(
            storage_peak_delta <= max_vram,
            "Storage peak VRAM delta {storage_peak_delta} exceeded spec §3 bound {max_vram} (1.02 * weights)"
        );
        assert!(
            driver_delta >= total_weight_bytes as u64,
            "positive control: CUDA driver VRAM delta {driver_delta} must reflect >= {total_weight_bytes} loaded bytes"
        );
        assert!(
            driver_delta <= max_vram,
            "CUDA driver VRAM delta {driver_delta} exceeded spec §3 bound {max_vram} (1.02 * weights)"
        );

        drop(loaded);
        drop(shard);
        drop(tr);
        alloc::clear_cache();
        assert_eq!(ctx.device.current_allocated_size(), driver_before);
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
