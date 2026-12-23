#![deny(unsafe_code)]
//! End-to-end multi-window mapped `eval` pinning & zero-leak teardown verification
//! (`mapped-window-pin`, Slice 1).
//!
//! Runs in its own isolated test binary so process-wide allocator and `HostMem` counters
//! (`alloc::live_bytes`, `alloc::mapped_bytes`, `HOSTMEM_MAPPED_LIVE`, `HOSTMEM_LIVE`,
//! `rustymetal::live_nodes`) are unperturbed by parallel library unit tests.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use kernels::metal::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE, PAGE_SIZE};
use rustymetal::safetensors::{self, SafeTensors};
use rustymetal::{Array, Device, EvalOptions, Result, alloc, eval_with, live_nodes};
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use tmp_path::TmpPath;

static SERIAL: Mutex<()> = Mutex::new(());

/// Wait (bounded) for Metal's background `newBufferWithBytesNoCopy` deallocator blocks to release
/// `HostMem` file mappings after the last GPU command buffer completes (`tests/safetensors.rs`).
fn settle_hostmem(want_mapped: isize, want_live: isize) -> (isize, isize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let mapped = HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst);
        let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
        if (mapped == want_mapped && live == want_live) || std::time::Instant::now() >= deadline {
            return (mapped, live);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn multi_window_multi_cb_eval_zero_leak_teardown_and_cpu_gpu_bit_exact() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = rustymetal::context()?;

    let p_multi = TmpPath::new("rmx_mapped_window_pin", "multi_win.safetensors");
    let p_shard = TmpPath::new("rmx_mapped_window_pin", "extra_shard.safetensors");
    let n = PAGE_SIZE / 4; // 4096 f32 = [64, 64] = 16 KiB (1 page) per tensor
    let v0: Vec<f32> = (0..n).map(|i| ((i % 71) as f32 - 35.0) * 0.015625).collect();
    let v1: Vec<f32> = (0..n).map(|i| ((i % 67) as f32 - 33.0) * 0.015625).collect();
    let v2: Vec<f32> = (0..n).map(|i| ((i % 61) as f32 - 30.0) * 0.015625).collect();
    let x_vals: Vec<f32> = (0..n).map(|i| ((i % 43) as f32 - 21.0) * 0.03125).collect();
    let own_vals: Vec<f32> = (0..n)
        .map(|i| if i / 64 == i % 64 { 0.9375 } else { ((i % 17) as f32 - 8.0) * 0.001953125 })
        .collect();

    {
        let c0 = Array::from_slice(&v0, &[64, 64], Device::Cpu)?;
        let c1 = Array::from_slice(&v1, &[64, 64], Device::Cpu)?;
        let c2 = Array::from_slice(&v2, &[64, 64], Device::Cpu)?;
        safetensors::save(&p_multi, &[("w0", &c0), ("w1", &c1)], &[])?;
        safetensors::save(&p_shard, &[("w2", &c2)], &[])?;
    }

    alloc::clear_cache();
    let (hm_mapped0, live_hm0) = settle_hostmem(0, HOSTMEM_LIVE.load(Ordering::SeqCst));
    assert_eq!(hm_mapped0, 0, "baseline HOSTMEM_MAPPED_LIVE must be 0");
    assert_eq!(alloc::mapped_bytes(), 0, "baseline mapped_bytes must be 0");
    let live0 = alloc::live_bytes();

    {
        // Windowed single file (2 windows at 2 * PAGE_SIZE cap) + separate mapped shard = 3 mapped windows.
        let st_gpu = SafeTensors::open_with_buffer_limit(&p_multi, Device::Gpu, 2 * PAGE_SIZE)?;
        let st_shard_gpu = SafeTensors::open(&p_shard, Device::Gpu)?;
        assert!(st_gpu.is_mapped() && st_shard_gpu.is_mapped());
        assert!(alloc::mapped_bytes() >= (3 * PAGE_SIZE) as isize);
        assert!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst) >= 3);

        let run_chain = |dev: Device, fuse: bool| -> Result<Vec<u32>> {
            let (w0, w1, w2) = if dev == Device::Gpu {
                (st_gpu.get("w0")?, st_gpu.get("w1")?, st_shard_gpu.get("w2")?)
            } else {
                let st_cpu = SafeTensors::open_with_buffer_limit(&p_multi, Device::Cpu, 2 * PAGE_SIZE)?;
                let st_shard_cpu = SafeTensors::open(&p_shard, Device::Cpu)?;
                (st_cpu.get("w0")?, st_cpu.get("w1")?, st_shard_cpu.get("w2")?)
            };
            let mut x = Array::from_slice(&x_vals, &[64, 64], dev)?;
            let w_own = Array::from_slice(&own_vals, &[64, 64], dev)?;
            // 76 matmuls (> 64 = SUBMIT_DISPATCHES -> multi-CB on GPU) + fused elementwise tail across all 3 windows.
            for _ in 0..20 {
                x = x.try_matmul(&w0)?;
            }
            for _ in 0..36 {
                x = x.try_matmul(&w_own)?;
            }
            for _ in 0..10 {
                x = x.try_matmul(&w1)?;
            }
            for _ in 0..10 {
                x = x.try_matmul(&w2)?;
            }
            let out = &(&(&x + &w0) * &w1) + &w2;
            eval_with(&[&out], EvalOptions { fuse })?;
            out.to_bits()
        };

        let gpu_fused = run_chain(Device::Gpu, true)?;
        let gpu_unfused = run_chain(Device::Gpu, false)?;
        let cpu_ref = run_chain(Device::Cpu, false)?;
        assert_eq!(gpu_fused, cpu_ref, "0-ULP GPU (fused) != CPU across 3 pinned mapped windows");
        assert_eq!(gpu_unfused, cpu_ref, "0-ULP GPU (unfused) != CPU across 3 pinned mapped windows");

        // Also ensure dropping an unevaluated graph referencing mapped windows leaks nothing.
        let _dangling = &(&st_gpu.get("w0")? + &st_gpu.get("w1")?) + &st_shard_gpu.get("w2")?;
    }

    alloc::clear_cache();
    let (hm_mapped_end, hm_live_end) = settle_hostmem(0, live_hm0);
    assert_eq!(alloc::live_bytes(), live0, "live_bytes leaked after multi-window pinned eval");
    assert_eq!(alloc::mapped_bytes(), 0, "mapped_bytes non-zero after dropping mapped files");
    assert_eq!(hm_mapped_end, 0, "HOSTMEM_MAPPED_LIVE non-zero after teardown");
    assert_eq!(hm_live_end, live_hm0, "HOSTMEM_LIVE not restored after teardown");
    assert_eq!(live_nodes(), 0, "graph nodes leaked");
    Ok(())
}

#[test]
fn single_window_isolated_fast_exit_zero_leak_and_cpu_gpu_bit_exact() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = rustymetal::context()?;

    let p_one = TmpPath::new("rmx_mapped_window_pin", "single_win.safetensors");
    let n = PAGE_SIZE / 4; // 4096 f32 = [64, 64]
    let v0: Vec<f32> = (0..n).map(|i| ((i % 73) as f32 - 36.0) * 0.015625).collect();
    let v1: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) * 0.015625).collect();
    let x_vals: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.03125).collect();
    {
        let c0 = Array::from_slice(&v0, &[64, 64], Device::Cpu)?;
        let c1 = Array::from_slice(&v1, &[64, 64], Device::Cpu)?;
        safetensors::save(&p_one, &[("w0", &c0), ("w1", &c1)], &[])?;
    }

    alloc::clear_cache();
    let (hm_mapped0, live_hm0) = settle_hostmem(0, HOSTMEM_LIVE.load(Ordering::SeqCst));
    assert_eq!(hm_mapped0, 0, "baseline HOSTMEM_MAPPED_LIVE must be 0");
    assert_eq!(alloc::mapped_bytes(), 0, "baseline mapped_bytes must be 0");
    let live0 = alloc::live_bytes();

    let (gpu_fused, gpu_unfused) = {
        let st_gpu = SafeTensors::open(&p_one, Device::Gpu)?;
        assert!(st_gpu.is_mapped());
        assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), 1, "expected isolated 1-window mapping");

        let run_gpu = |fuse: bool| -> Result<Vec<u32>> {
            let (w0, w1) = (st_gpu.get("w0")?, st_gpu.get("w1")?);
            let mut x = Array::from_slice(&x_vals, &[64, 64], Device::Gpu)?;
            // 70 matmuls (> 64 = SUBMIT_DISPATCHES -> multi-CB) + elementwise tail on 1 mapped window.
            for i in 0..70 {
                x = x.try_matmul(if i % 2 == 0 { &w0 } else { &w1 })?;
            }
            let out = &(&x + &w0) * &w1;
            assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), 1);
            eval_with(&[&out], EvalOptions { fuse })?;
            out.to_bits()
        };
        (run_gpu(true)?, run_gpu(false)?)
    };

    let cpu_ref = {
        let w0 = Array::from_slice(&v0, &[64, 64], Device::Cpu)?;
        let w1 = Array::from_slice(&v1, &[64, 64], Device::Cpu)?;
        let mut x = Array::from_slice(&x_vals, &[64, 64], Device::Cpu)?;
        for i in 0..70 {
            x = x.try_matmul(if i % 2 == 0 { &w0 } else { &w1 })?;
        }
        let out = &(&x + &w0) * &w1;
        eval_with(&[&out], EvalOptions { fuse: false })?;
        out.to_bits()?
    };
    assert_eq!(gpu_fused, cpu_ref, "0-ULP GPU (fused) != CPU on 1-window fast-exit");
    assert_eq!(gpu_unfused, cpu_ref, "0-ULP GPU (unfused) != CPU on 1-window fast-exit");

    alloc::clear_cache();
    let (hm_mapped_end, hm_live_end) = settle_hostmem(0, live_hm0);
    assert_eq!(alloc::live_bytes(), live0, "live_bytes leaked after 1-window fast-exit eval");
    assert_eq!(alloc::mapped_bytes(), 0, "mapped_bytes non-zero after dropping 1-window file");
    assert_eq!(hm_mapped_end, 0, "HOSTMEM_MAPPED_LIVE non-zero after 1-window teardown");
    assert_eq!(hm_live_end, live_hm0, "HOSTMEM_LIVE not restored after 1-window teardown");
    assert_eq!(live_nodes(), 0, "graph nodes leaked after 1-window teardown");
    Ok(())
}
