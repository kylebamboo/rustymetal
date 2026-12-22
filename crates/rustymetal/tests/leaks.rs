#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Leak accounting (own test binary: the counters are process-wide).

use rustymetal::{Array, Device, alloc, live_nodes};

#[test]
fn graphs_buffers_and_host_memory_are_released() {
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
    assert_eq!(live_nodes(), 0, "graph nodes leaked");
    assert_eq!(alloc::live_buffers(), 0, "array storage leaked");
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0);
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "zero-copy host memory leaked");
    assert_eq!(kernels::metal::HOSTMEM_MAPPED_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "mapped host memory leaked");
}
