use crate::tmp_path::TmpPath;
use kernels::metal::PAGE_SIZE;
#[cfg(target_os = "macos")]
use kernels::metal::{HostMem, ReadOnlyMap};
use rustymetal::kvcache::{KvCacheConfig, KvDims, KvEstimate, KvUse, check_memory, estimate, estimate_reserved};
use rustymetal::preflight::{Facts, GpuProcess, Level, Need, assess, assess_with_host_only, run_with_facts};
use rustymetal::safetensors::{SafeTensors, TensorInfo, encode_raw_safetensors, read_tensor_bytes_unmapped};
use rustymetal::{AttnImpl, Device, Dtype, Error, alloc};
use std::fs;
#[cfg(target_os = "macos")]
use std::fs::File;

#[test]
fn weight_loader_refuses_empty_missing_and_directory_paths() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("filemap-invalid", "fixture");
    let empty = root.join("empty.safetensors");
    fs::write(&empty, []).unwrap();
    assert!(matches!(
        SafeTensors::open_with_buffer_limit(&empty, Device::Cpu, 0),
        Err(Error::Format(message)) if message.contains("empty file") || message.contains("shorter than")
    ));
    for path in [root.join("absent.safetensors"), root.to_path_buf()] {
        assert!(matches!(
            SafeTensors::open_with_buffer_limit(path, Device::Cpu, 0),
            Err(Error::Io(_) | Error::Format(_))
        ));
    }
    #[cfg(unix)]
    {
        let socket = root.join("sock");
        let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        assert!(matches!(
            SafeTensors::open_with_buffer_limit(socket, Device::Cpu, 0),
            Err(Error::Io(_))
        ));
    }
}

#[test]
fn positional_tensor_read_checks_offsets_without_allocating_huge_ranges() {
    let path = TmpPath::new("filemap-offset", "data");
    fs::write(&path, [10, 20, 30, 40]).unwrap();
    let read = |data_start, begin, end| {
        let info = TensorInfo {
            name: "weight".into(),
            dtype: "U8".into(),
            shape: vec![],
            begin,
            end,
        };
        read_tensor_bytes_unmapped(&path, data_start, &info)
    };
    assert_eq!(read(1, 1, 3).unwrap(), [30, 40]);
    assert_eq!(read(1, 3, 3).unwrap(), []);
    assert!(matches!(read(1, 3, 2), Err(Error::Format(message)) if message.contains("invalid data_offsets")));
    assert!(matches!(read(usize::MAX, 1, 1), Err(Error::Format(message)) if message.contains("offset overflow")));
    assert!(matches!(read(1, 3, 4), Err(Error::Io(_))));
}

#[cfg(target_os = "macos")]
#[test]
fn mapped_window_rejects_alignment_and_end_overflow_and_zero_pads_tail() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("filemap-window", "data");
    let mut data = vec![0x55; PAGE_SIZE];
    data.extend([11, 22, 33]);
    fs::write(&path, &data).unwrap();
    let file = File::open(&path).unwrap();
    let tail = HostMem::map_file_range(&file, PAGE_SIZE as u64, 3).unwrap();
    let bytes = tail.as_slice::<u8>();
    assert_eq!(bytes.len(), PAGE_SIZE);
    assert_eq!(bytes.get(..3).unwrap(), [11, 22, 33]);
    assert_eq!(bytes[3..], vec![0; PAGE_SIZE - 3]);
    assert!(bytes.get(PAGE_SIZE..PAGE_SIZE).unwrap().is_empty());
    assert!(bytes.get(PAGE_SIZE..=PAGE_SIZE).is_none());

    assert!(
        matches!(HostMem::map_file_range(&file, 0, 0), Err(Error::InvalidArgument(message)) if message.contains("empty range"))
    );
    assert!(
        matches!(HostMem::map_file_range(&file, 1, 1), Err(Error::InvalidArgument(message)) if message.contains("not a multiple"))
    );
    assert!(
        matches!(HostMem::map_file_range(&file, (2 * PAGE_SIZE) as u64, 1), Err(Error::InvalidArgument(message)) if message.contains("extends past"))
    );
    assert!(matches!(
        HostMem::map_file_range(&file, 0, usize::MAX),
        Err(Error::Allocation { bytes: usize::MAX })
    ));
    let last_aligned = usize::MAX & !(PAGE_SIZE - 1);
    assert!(
        matches!(HostMem::map_file_range(&file, last_aligned as u64, 1), Err(Error::Allocation { bytes }) if bytes == PAGE_SIZE)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn readonly_release_clamps_huge_range_and_keeps_exact_file_bytes() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("filemap-release", "data");
    let mut data = vec![17; PAGE_SIZE];
    data.extend([19, 23, 29]);
    fs::write(&path, &data).unwrap();
    let map = ReadOnlyMap::map_file(&File::open(&path).unwrap()).unwrap();
    assert_eq!(map.as_bytes(), data);
    map.release(PAGE_SIZE, 0);
    map.release(usize::MAX, 1);
    assert_eq!(map.released_bytes(), 0);
    map.release(PAGE_SIZE + 1, usize::MAX);
    assert_eq!(map.released_bytes(), usize::MAX);
    assert_eq!(map.as_bytes(), data);
    assert_eq!(map.as_bytes().get(data.len()..data.len()).unwrap(), []);
    assert!(map.as_bytes().get(data.len()..=data.len()).is_none());
}

#[test]
fn tiny_buffer_limit_copies_tensors_and_keeps_empty_eof_tensor_readable() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("filemap-limit", "weights.safetensors");
    let n = PAGE_SIZE / 4 + 1;
    let bytes: Vec<_> = (0..n).flat_map(|i| (i as f32 - 7.0).to_le_bytes()).collect();
    let weight = [
        ("weight", "F32", &[n][..], bytes.as_slice()),
        ("empty", "F32", &[0][..], &[][..]),
    ];
    fs::write(&path, encode_raw_safetensors(&weight, &[]).unwrap()).unwrap();
    for cap in [0, PAGE_SIZE - 1, PAGE_SIZE] {
        let st = SafeTensors::open_with_buffer_limit(&path, Device::Cpu, cap).unwrap();
        assert!(
            !st.is_shared("weight"),
            "cap {cap} admitted a {} byte shared tensor",
            bytes.len()
        );
        assert_eq!(st.raw_bytes("weight").unwrap(), bytes);
        let array = st.get("weight").unwrap();
        assert_eq!(array.shape(), &[n]);
        let expected: Vec<_> = (0..n).map(|i| (i as f32 - 7.0).to_bits()).collect();
        assert_eq!(array.to_bits().unwrap(), expected);
        assert_eq!(st.raw_bytes("empty").unwrap(), []);
        assert_eq!(st.get("empty").unwrap().shape(), &[0]);
    }
}

#[test]
fn preflight_saturates_impossible_memory_and_enforces_ram_and_wired_limits() {
    let facts = Facts {
        recommended_working_set: 16,
        physical_memory: Some(32),
        wired_limit_mb: Some(u64::MAX),
        ..Facts::default()
    };
    assert_eq!(facts.effective_wired_limit(), Some(16));
    let need = Need {
        base_weight_bytes: u64::MAX - 1,
        pool_bytes: 2,
        ..Need::default()
    };
    assert_eq!(need.total(), u64::MAX);
    let report = assess(&need, &facts);
    assert_eq!(report.level, Level::Refuse);
    assert_eq!(report.reasons.len(), 2);
    assert!(report.reasons[0].contains("exceeds the effective Metal wired limit"));
    assert!(report.reasons[1].contains("exceeds physical RAM"));
    assert!(
        matches!(run_with_facts(&need, &facts, false, true), Err(Error::Unsupported(message)) if message.contains("REFUSED"))
    );
    assert!(run_with_facts(&need, &facts, true, true).is_ok());

    let empty = Need::default();
    let zero_ram = Facts {
        cpu: true,
        physical_memory: Some(0),
        ..facts
    };
    assert_eq!(assess(&empty, &zero_ram).level, Level::Pass);
    let host = assess_with_host_only(&empty, 1, &zero_ram);
    assert_eq!(host.level, Level::Refuse);
    assert_eq!(host.reasons.len(), 1);
    assert!(host.reasons[0].contains("exceeds physical RAM"));
}

#[test]
fn preflight_distinguishes_one_byte_past_exact_limits_at_u64_scale() {
    let limit = u64::MAX - 15;
    let cap = (limit / 5) * 4;
    let facts = Facts {
        wired_limit_bytes: Some(limit),
        ..Facts::default()
    };
    let at = |bytes| {
        assess(
            &Need {
                base_weight_bytes: bytes,
                ..Need::default()
            },
            &facts,
        )
    };
    assert_eq!(at(cap).level, Level::Pass);
    assert_eq!(at(cap + 1).level, Level::Warn);
    assert_eq!(at(limit).level, Level::Warn);
    assert_eq!(at(limit + 1).level, Level::Refuse);

    let facts = Facts {
        gpu_processes: vec![
            GpuProcess {
                rss_bytes: u64::MAX,
                ..GpuProcess::default()
            },
            GpuProcess {
                rss_bytes: 1,
                ..GpuProcess::default()
            },
        ],
        wired_limit_bytes: Some(limit),
        ..Facts::default()
    };
    assert_eq!(facts.gpu_rss_bytes(), u64::MAX);
    let report = assess(&Need::default(), &facts);
    assert_eq!(report.level, Level::Warn);
    assert_eq!(report.reasons.len(), 1);
    assert!(report.reasons[0].contains("plus other GPU processes"));
}

#[test]
fn kv_context_and_head_multiplication_saturates_and_respects_store_dtype() {
    let dims = KvDims {
        layers: 3,
        heads: 8,
        kv_heads: 2,
        head_dim: 64,
        dt: Dtype::F32,
        device: Device::Cpu,
        attn: AttnImpl::Exact,
    };
    let usage = KvUse::PromptThenDecode;
    for (dtype, element_bytes) in [(Dtype::F16, 2), (Dtype::BF16, 2), (Dtype::F32, 4)] {
        let cfg = KvCacheConfig {
            store_dtype: Some(dtype),
            ..KvCacheConfig::default()
        };
        let zero = estimate(&dims, 0, 0, &cfg, usage);
        assert_eq!(zero.rows, 256);
        assert_eq!(zero.bytes_per_token, 3 * 2 * 2 * 64 * element_bytes);
        assert_eq!(zero.bytes, zero.rows * zero.bytes_per_token);
        assert_eq!(zero.growth_bytes, 0);

        let huge = estimate_reserved(&dims, 1, usize::MAX, usize::MAX, &cfg, usage);
        assert_eq!(huge.rows, usize::MAX);
        assert_eq!(huge.bytes, usize::MAX);
        assert_eq!(huge.peak_bytes, usize::MAX);

        let wide = estimate(
            &KvDims {
                heads: usize::MAX,
                kv_heads: usize::MAX,
                ..dims
            },
            1,
            1,
            &cfg,
            usage,
        );
        assert_eq!(wide.bytes_per_token, usize::MAX);
        assert_eq!(wide.peak_bytes, usize::MAX);
    }
    let no_layers = estimate(&KvDims { layers: 0, ..dims }, 0, 0, &KvCacheConfig::default(), usage);
    assert_eq!((no_layers.bytes, no_layers.bytes_per_token), (0, 0));
}

#[test]
fn kv_preflight_refuses_an_unrepresentable_combined_footprint() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dims = KvDims {
        layers: 1,
        heads: 1,
        kv_heads: 1,
        head_dim: 64,
        dt: Dtype::BF16,
        device: Device::Cpu,
        attn: AttnImpl::Exact,
    };
    let kv = estimate(&dims, 1, 1, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert!(kv.peak_bytes > 0);
    let huge_kv = KvEstimate { peak_bytes: usize::MAX, ..kv };
    for (weights, estimate) in [(usize::MAX, &kv), (1, &huge_kv)] {
        assert!(
            matches!(check_memory(weights, estimate), Err(Error::Unsupported(message))
                if message.starts_with("weights ") && message.contains("exceed 90% of the recommended working set")
                && message.ends_with("use a window, KV quantisation or a shorter context")),
            "combined footprint for {weights} weights and {} KV bytes must be refused",
            estimate.peak_bytes
        );
    }
}

#[test]
fn default_pool_cap_rounds_down_and_never_exceeds_four_gib() {
    let cap = alloc::DEFAULT_MAX_CACHED_BYTES;
    for (ram, expected) in [
        (None, 1 << 30),
        (Some(0), 0),
        (Some(15), 0),
        (Some(16), 1),
        (Some(u64::MAX), cap),
    ] {
        assert_eq!(alloc::default_max_cached_bytes(ram), expected);
    }
    assert_eq!(alloc::default_max_cached_bytes(Some(16 * cap as u64 - 1)), cap - 1);
    assert_eq!(alloc::default_max_cached_bytes(Some(16 * cap as u64)), cap);
}

#[cfg(target_os = "macos")]
#[test]
fn allocation_rejects_limits_before_requesting_memory() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(matches!(
        HostMem::zeroed(usize::MAX),
        Err(Error::Allocation { bytes: usize::MAX })
    ));
    let device = kernels::metal::Device::system_default().unwrap();
    let cap = device.max_buffer_length();
    let result = device.new_buffer(cap.checked_add(1).unwrap(), kernels::metal::ResourceOptions::SHARED);
    assert!(
        matches!(result, Err(Error::InvalidArgument(message)) if message.contains("exceeds device max_buffer_length"))
    );
}

#[test]
fn pool_drops_a_returned_buffer_when_the_cap_is_below_one_page() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct CapGuard(usize);
    impl Drop for CapGuard {
        fn drop(&mut self) {
            alloc::set_max_cached_bytes(self.0);
        }
    }

    let _restore = CapGuard(alloc::max_cached_bytes());
    alloc::set_max_cached_bytes(PAGE_SIZE - 1);
    let cached_before = alloc::cached_bytes();
    let array = rustymetal::Array::from_slice(&[1.0], &[1], Device::Cpu).unwrap();
    assert_eq!(array.to_bits().unwrap(), [1.0_f32.to_bits()]);
    drop(array);
    assert_eq!(alloc::cached_bytes(), cached_before);
}
