//! CUDA graph replay & transport peak-memory integration killers (`cuda-s5b-graph-replay-and-iouring`).
//!
//! - On macOS / CPU builds: verifies cross-platform `CAPTURE_NO_ALLOC` and `StepControlBlock` wire
//!   contracts at the public crate boundary.
//! - On Linux/Windows `--features cuda`: compiles the 1-GPU hardware killers
//!   (`steady_63_killer`, `mixed_lora_seals_cow_early_drop_killer`, `peak_memory_killer`) which
//!   require real CUDA stream capture and fail explicitly if required Fast/SCB/LoRA CUDA kernels
//!   have not landed yet (never passing via accidental eager fallback).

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

    // Normal allocations work once guard drops.
    let arr = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    assert_eq!(arr.to_vec().unwrap(), [1.0, 2.0]);
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda_1gpu_killers {
    use kernels::metal::cuda::{CaptureMode, Device as CudaDevice};
    use kernels::metal::{HOSTMEM_LIVE, ResourceOptions, enter_capture_no_alloc};
    use rustymetal::transport::{
        MIN_RING_BYTES, StagedPinnedRingTransport, StagingTransform, TargetDevice, TensorByteSpan,
        TransportCapabilities, WeightTransport,
    };
    use rustymetal::{Error, alloc};
    use std::sync::atomic::Ordering;

    /// Require a real CUDA device and real embedded Fast/SCB CUDA pipelines; fail explicitly on
    /// missing T1 Fast/SCB CUDA kernel artifacts instead of silently falling back to eager decode.
    fn require_cuda_fast_scb_pipelines() -> rustymetal::Result<kernels::Context> {
        let ctx = kernels::Context::new()?;
        for required in ["t1_lora_moe_shrink_f32", "t1_lora_moe_expand_add_f32"] {
            if let Err(e) = ctx.pipeline(required) {
                return Err(Error::Unsupported(format!(
                    "cuda_graph 1-GPU killer blocked on missing CUDA T1/SCB kernel `{required}`: {e}"
                )));
            }
        }
        Ok(ctx)
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed CUDA T1/SCB/LoRA kernels"]
    fn steady_63_killer() {
        let ctx = require_cuda_fast_scb_pipelines()
            .expect("steady_63_killer requires CUDA device + T1/SCB CUDA pipelines");
        let queue = ctx.device.new_command_queue().unwrap();
        // Verify real ThreadLocal capture -> instantiate -> 63 replays with 0 alloc & 0 VRAM delta.
        let guard = queue.begin_capture(CaptureMode::ThreadLocal).unwrap();
        let cb = queue.command_buffer().unwrap();
        cb.commit();
        let graph = guard.end_capture().unwrap();
        let exec = graph.instantiate().unwrap();
        drop(graph);

        let vram_before = ctx.device.current_allocated_size();
        let live_before = alloc::live_buffers();
        {
            let _no_alloc = enter_capture_no_alloc();
            for _ in 0..63 {
                exec.launch(&queue).unwrap();
            }
        }
        queue.synchronize().unwrap();
        assert_eq!(ctx.device.current_allocated_size(), vram_before);
        assert_eq!(alloc::live_buffers(), live_before);
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner and landed CUDA T1/SCB/LoRA kernels"]
    fn mixed_lora_seals_cow_early_drop_killer() {
        let ctx = require_cuda_fast_scb_pipelines()
            .expect("mixed_lora_seals_cow_early_drop_killer requires CUDA device + T1/SCB CUDA pipelines");
        let queue = ctx.device.new_command_queue().unwrap();
        let base_hostmem = HOSTMEM_LIVE.load(Ordering::Relaxed);
        let base_vram = ctx.device.current_allocated_size();
        {
            let buf = ctx.device.new_buffer(4096, ResourceOptions::SHARED).unwrap();
            let guard = queue.begin_capture(CaptureMode::ThreadLocal).unwrap();
            let cb = queue.command_buffer().unwrap();
            let enc = cb.compute_encoder().unwrap();
            enc.use_resource(&buf, true);
            enc.end_encoding();
            cb.commit();
            let graph = guard.end_capture().unwrap();
            let exec = graph.instantiate().unwrap();
            drop(buf);
            drop(graph);
            exec.launch(&queue).unwrap();
            // Early drop drains `last_launch_event` before releasing retained owners.
            drop(exec);
        }
        assert_eq!(HOSTMEM_LIVE.load(Ordering::Relaxed), base_hostmem);
        assert_eq!(ctx.device.current_allocated_size(), base_vram);
    }

    #[test]
    #[ignore = "requires 1-GPU Linux CUDA runner"]
    fn peak_memory_killer() {
        let dev = CudaDevice::system_default().expect("CUDA GPU required for peak_memory_killer");
        let mut caps = TransportCapabilities::probe();
        caps.unified_memory = false;
        caps.coherent_host_map = false;
        let tr = StagedPinnedRingTransport::new(caps, Some(MIN_RING_BYTES), true).unwrap();
        let tmp = std::env::temp_dir().join("rustymetal-cuda-peak-mem-killer.bin");
        let payload = vec![0xA5u8; 256 * 1024];
        std::fs::write(&tmp, &payload).unwrap();
        let shard = tr.open_shard(&tmp, true).unwrap();
        let vram_before = dev.current_allocated_size();
        let st = tr
            .load_tensor_async(
                shard.as_ref(),
                TensorByteSpan {
                    shard_id: 0,
                    file_offset: 0,
                    byte_len: payload.len(),
                    verbatim: true,
                    align_bytes: 4096,
                },
                StagingTransform::Verbatim,
                TargetDevice::Gpu,
            )
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(st.read_bytes(0, payload.len()).unwrap(), payload);
        let vram_after = dev.current_allocated_size();
        let max_vram = ((payload.len() as f64) * 1.02) as u64 + (64 << 10);
        assert!(vram_after.saturating_sub(vram_before) <= max_vram);
        assert_eq!(tr.metrics().pinned_ring_inflight_bytes, 0);
        drop(st);
        let _ = std::fs::remove_file(&tmp);
    }
}
