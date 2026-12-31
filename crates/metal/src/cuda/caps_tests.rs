#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::cuda::ffi::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_TCC_DRIVER,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE,
};
use std::collections::BTreeMap;

#[derive(Default)]
struct FakeCudaSource {
    count: Option<i32>,
    dev_id: Option<i32>,
    name: Option<String>,
    total_mem: Option<u64>,
    driver_ver: Option<i32>,
    attrs: BTreeMap<i32, i32>,
    windows: bool,
    calls: Vec<String>,
}

impl CudaMetadataSource for FakeCudaSource {
    fn device_count(&mut self) -> Option<i32> {
        self.calls.push("cuDeviceGetCount".into());
        self.count
    }

    fn device_get(&mut self, ordinal: i32) -> Option<i32> {
        self.calls.push(format!("cuDeviceGet({ordinal})"));
        self.dev_id
    }

    fn device_name(&mut self, _dev: i32) -> Option<String> {
        self.calls.push("cuDeviceGetName".into());
        self.name.clone()
    }

    fn device_total_mem(&mut self, _dev: i32) -> Option<u64> {
        self.calls.push("cuDeviceTotalMem_v2".into());
        self.total_mem
    }

    fn driver_version(&mut self) -> Option<i32> {
        self.calls.push("cuDriverGetVersion".into());
        self.driver_ver
    }

    fn device_attribute(&mut self, _dev: i32, attr: i32) -> Option<i32> {
        self.calls.push(format!("cuDeviceGetAttribute({attr})"));
        self.attrs.get(&attr).copied()
    }

    fn is_windows(&self) -> bool {
        self.windows
    }
}

#[test]
fn cuda_arch_caps_matrix_rows_and_non_superset() {
    let sm80 = CudaArchCaps::from_cc(8, 0).expect("sm_80");
    assert_eq!(sm80.sm, 80);
    assert_eq!(sm80.specialized_target, None);
    assert_eq!(sm80.mma_family, CudaMmaFamily::WarpMmaSync);
    assert!(!sm80.native_fp4 && !sm80.native_fp8);
    assert_eq!(sm80.cluster_ceiling, 1);
    assert!(!sm80.tma_multicast && !sm80.unified_pipe);
    assert_eq!(sm80.min_driver_version, 12000);
    assert_eq!(sm80.min_ptx_version, (8, 0));
    assert_eq!(sm80.auto_route_code(), "AUTO_CUDA_PORTABLE");

    let sm89 = CudaArchCaps::from_cc(8, 9).expect("sm_89");
    assert_eq!(sm89.sm, 89);
    assert!(!sm89.native_fp4 && sm89.native_fp8);
    assert_eq!(sm89.mma_family, CudaMmaFamily::WarpMmaSync);
    assert_eq!(sm89.cluster_ceiling, 1);
    assert!(!sm89.tma_multicast && !sm89.unified_pipe);
    assert_eq!(sm89.auto_route_code(), "AUTO_CUDA_PORTABLE");

    let sm90 = CudaArchCaps::from_cc(9, 0).expect("sm_90");
    assert_eq!(sm90.sm, 90);
    assert_eq!(sm90.specialized_target, Some("sm_90a"));
    assert_eq!(sm90.mma_family, CudaMmaFamily::Wgmma);
    assert!(sm90.has_wgmma() && !sm90.has_tcgen05());
    assert!(!sm90.native_fp4 && sm90.native_fp8);
    assert_eq!(sm90.cluster_ceiling, 16);
    assert!(sm90.tma_multicast && !sm90.unified_pipe);
    assert_eq!(sm90.min_driver_version, 12000);
    assert_eq!(sm90.min_ptx_version, (8, 0));
    assert_eq!(sm90.auto_route_code(), "AUTO_SM90_WGMMA");

    let sm100 = CudaArchCaps::from_cc(10, 0).expect("sm_100");
    assert_eq!(sm100.sm, 100);
    assert_eq!(sm100.specialized_target, Some("sm_100a"));
    assert_eq!(sm100.mma_family, CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 });
    assert!(!sm100.has_wgmma() && sm100.has_tcgen05());
    assert_eq!(sm100.tmem_kib_per_cta(), 256);
    assert!(sm100.native_fp4 && sm100.native_fp8);
    assert_eq!(sm100.cluster_ceiling, 16);
    assert!(sm100.tma_multicast && sm100.unified_pipe);
    assert_eq!(sm100.min_driver_version, 12080);
    assert_eq!(sm100.min_ptx_version, (8, 7));
    assert_eq!(sm100.auto_route_code(), "AUTO_SM100_TCGEN05");

    // sm_120 is NEVER a superset of sm_90 or sm_100: no wgmma, no tcgen05, no tma_multicast.
    let sm120 = CudaArchCaps::from_cc(12, 0).expect("sm_120");
    assert_eq!(sm120.sm, 120);
    assert_eq!(sm120.specialized_target, Some("sm_120a"));
    assert_eq!(sm120.mma_family, CudaMmaFamily::WarpMmaSync);
    assert!(!sm120.has_wgmma() && !sm120.has_tcgen05());
    assert_eq!(sm120.tmem_kib_per_cta(), 0);
    assert!(sm120.native_fp4 && sm120.native_fp8);
    assert_eq!(sm120.cluster_ceiling, 12);
    assert!(!sm120.tma_multicast && sm120.unified_pipe);
    assert_eq!(sm120.min_driver_version, 12080);
    assert_eq!(sm120.min_ptx_version, (8, 7));
    assert_eq!(sm120.auto_route_code(), "AUTO_SM120_MMA_SYNC");
    assert_eq!(sm120.active_cta_group_size(), 1);
    assert!(!sm120.active_tma_multicast());

    // Unknown/partial/unsupported compute capabilities fail closed.
    for (maj, min) in [(7, 5), (8, -1), (8, 10), (9, 1), (10, 1), (11, 0), (12, 1), (-1, 0)] {
        assert_eq!(CudaArchCaps::from_cc(maj, min), None, "expected None for ({maj}, {min})");
    }
    assert_eq!(CudaArchCaps::from_checked_cc(Some(12), None), None);
    assert_eq!(CudaArchCaps::from_checked_cc(None, Some(0)), None);
    assert_eq!(CudaArchCaps::from_target_name("sm_90"), Some(sm90));
    assert_eq!(CudaArchCaps::from_target_name("sm_100"), Some(sm100));
    assert_eq!(CudaArchCaps::from_target_name("sm_120"), Some(sm120));
    assert_eq!(CudaArchCaps::from_target_name("sm_121"), None);
}

#[test]
fn cuda_arch_caps_matrix_floors_native_image_and_exact_firewall() {
    let sm90 = CudaArchCaps::from_cc(9, 0).unwrap();
    let sm120 = CudaArchCaps::from_cc(12, 0).unwrap();

    // Strict 12000 / 8.0 boundaries for sm_90.
    assert_eq!(
        sm90.check_fast_floor(CudaRouteKind::JitPtx, Some(11990), Some((8, 0)), true),
        CudaFloorStatus::BelowFloor { required_driver: 12000, required_ptx: (8, 0) }
    );
    assert_eq!(
        sm90.check_fast_floor(CudaRouteKind::JitPtx, Some(12000), Some((7, 9)), true),
        CudaFloorStatus::BelowFloor { required_driver: 12000, required_ptx: (8, 0) }
    );
    assert_eq!(
        sm90.check_fast_floor(CudaRouteKind::JitPtx, Some(12000), Some((8, 0)), true),
        CudaFloorStatus::Eligible
    );
    assert_eq!(
        sm90.floor_error_message(),
        "CUDA Fast on sm_90 requires CUDA 12.0+ (driver >=12000) and PTX 8.0+"
    );

    // Strict 12080 / 8.7 boundaries for sm_120 (including 12070 and 8.6).
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::JitPtx, Some(12070), Some((8, 7)), true),
        CudaFloorStatus::BelowFloor { required_driver: 12080, required_ptx: (8, 7) }
    );
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::JitPtx, Some(12080), Some((8, 6)), true),
        CudaFloorStatus::BelowFloor { required_driver: 12080, required_ptx: (8, 7) }
    );
    // Known below-floor driver blocks even if PTX is unknown.
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::JitPtx, Some(12070), None, false),
        CudaFloorStatus::BelowFloor { required_driver: 12080, required_ptx: (8, 7) }
    );
    // Driver 12080 with unknown JIT PTX -> Unverified (never Eligible).
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::JitPtx, Some(12080), None, true),
        CudaFloorStatus::Unverified
    );
    // Driver 12080 + PTX 8.7 without effective target verification -> Unverified.
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::JitPtx, Some(12080), Some((8, 7)), false),
        CudaFloorStatus::Unverified
    );
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::JitPtx, Some(12080), Some((8, 7)), true),
        CudaFloorStatus::Eligible
    );
    assert_eq!(
        sm120.floor_error_message(),
        "CUDA Fast on sm_120 requires CUDA 12.8+ (driver >=12080) and PTX 8.7+"
    );

    // Embedded native image does NOT require PTX or NVRTC, only driver floor + target verification.
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::EmbeddedNativeImage, Some(12080), None, true),
        CudaFloorStatus::Eligible
    );
    assert_eq!(
        sm120.check_fast_floor(CudaRouteKind::EmbeddedNativeImage, Some(12070), None, true),
        CudaFloorStatus::BelowFloor { required_driver: 12080, required_ptx: (8, 7) }
    );

    // T2 Exact firewall: Fast capability floors never apply to Exact mode.
    assert_eq!(
        sm120.evaluate_mode_route(true, CudaRouteKind::JitPtx, Some(11000), Some((7, 0)), false),
        ModeRoutePolicy::ExactFirewall
    );
    assert_eq!(
        sm120.evaluate_mode_route(false, CudaRouteKind::JitPtx, Some(12070), Some((8, 7)), true),
        ModeRoutePolicy::Fast(CudaFloorStatus::BelowFloor {
            required_driver: 12080,
            required_ptx: (8, 7),
        })
    );
}

#[test]
fn cuda_arch_caps_matrix_probe_metadata_ledger_and_fail_closed_attrs() {
    let mut src = FakeCudaSource {
        count: Some(1),
        dev_id: Some(0),
        name: Some("NVIDIA GeForce RTX 5080".into()),
        total_mem: Some(16u64 << 30),
        driver_ver: Some(12080),
        attrs: BTreeMap::from([
            (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 12),
            (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0),
            (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 84),
            (CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32),
            (CU_DEVICE_ATTRIBUTE_TCC_DRIVER, 0),
        ]),
        windows: true,
        calls: Vec::new(),
    };
    let probed = probe_cuda_props_with(&mut src, 0);
    let DeviceProbeProps::Cuda(props) = probed else {
        panic!("expected Cuda probe props");
    };
    assert_eq!(props.arch_caps(), CudaArchCaps::from_cc(12, 0));
    assert_eq!(props.driver_model, CudaDriverModel::WindowsWddm);
    assert_eq!(props.total_mem_bytes, Some(16u64 << 30));
    assert_eq!(props.ptx_version, None);
    // Metadata-only call ledger: zero context retain, zero alloc, zero compiler.
    for call in &src.calls {
        assert!(!call.contains("Ctx") && !call.contains("Alloc") && !call.contains("nvrtc") && !call.contains("MTL"));
    }

    // Missing minor attribute fails closed to None (never coerced to 0 -> sm_120).
    src.attrs.remove(&CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    src.attrs.remove(&CU_DEVICE_ATTRIBUTE_TCC_DRIVER);
    let DeviceProbeProps::Cuda(partial) = probe_cuda_props_with(&mut src, 0) else {
        panic!("expected Cuda probe props");
    };
    assert_eq!(partial.sm_major, Some(12));
    assert_eq!(partial.sm_minor, None);
    assert_eq!(partial.arch_caps(), None);
    assert_eq!(partial.driver_model, CudaDriverModel::Unknown);

    // Absent device returns Unavailable cleanly.
    src.count = Some(0);
    assert_eq!(probe_cuda_props_with(&mut src, 0), DeviceProbeProps::Unavailable);
}

#[test]
fn cuda_arch_caps_matrix_checkpoint_dir_and_win32_dir_abi() {
    use crate::fs_ops::{CheckpointDir, DirEntryKind, validate_single_component};
    use crate::tmp_path::TmpPath;
    use std::io::Read as _;

    for bad in ["", ".", "..", "a/b", "a\\b", "c:foo", "a\0b"] {
        assert!(validate_single_component(bad).is_err(), "expected refusal for {bad:?}");
    }

    let root = TmpPath::dir("rustymetal-ckpt-dir", "confinement");
    std::fs::write(root.join("marker.txt"), b"original-root").unwrap();
    std::fs::create_dir(root.join("loop")).unwrap();
    std::fs::write(root.join("loop/shard.bin"), b"loop-original").unwrap();

    let pinned = CheckpointDir::open(&root).unwrap();
    let pinned_loop = pinned.open_child_dir("loop").unwrap();

    // Rename original root away and replace with a different directory at the same path.
    let moved = TmpPath::dir("rustymetal-ckpt-dir", "moved");
    let _ = std::fs::remove_dir_all(&*moved);
    std::fs::rename(&*root, &*moved).unwrap();
    std::fs::create_dir(&*root).unwrap();
    std::fs::write(root.join("marker.txt"), b"replacement-root").unwrap();
    std::fs::create_dir(root.join("loop")).unwrap();
    std::fs::write(root.join("loop/shard.bin"), b"loop-replacement").unwrap();

    // Pinned handles still read ONLY original-root contents.
    let mut buf = Vec::new();
    pinned.open_regular("marker.txt").unwrap().read_to_end(&mut buf).unwrap();
    assert_eq!(buf, b"original-root");

    let mut loop_buf = Vec::new();
    pinned_loop.open_regular("shard.bin").unwrap().read_to_end(&mut loop_buf).unwrap();
    assert_eq!(loop_buf, b"loop-original");

    let entries = pinned.read_entries(16).unwrap();
    assert!(entries.iter().any(|e| e.name == "marker.txt" && e.kind == DirEntryKind::RegularFile));
    assert!(entries.iter().any(|e| e.name == "loop" && e.kind == DirEntryKind::Directory));
    assert!(pinned.read_entries(1).is_err(), "over-limit enumeration must fail closed");

    // Verify Win32 `ReOpenFile` directory enumeration plan always sets `FILE_FLAG_BACKUP_SEMANTICS`
    // and `FILE_FLAG_OPEN_REPARSE_POINT` (omitting backup semantics rejects directory handles).
    let (reopen_access, reopen_share, reopen_flags) =
        crate::win32_dir_abi::plan_reopen_dir_enum_windows();
    assert_eq!(
        reopen_access,
        crate::win32_dir_abi::FILE_LIST_DIRECTORY | crate::win32_abi::SYNCHRONIZE
    );
    assert_eq!(
        reopen_share,
        crate::win32_abi::FILE_SHARE_READ
            | crate::win32_abi::FILE_SHARE_WRITE
            | crate::win32_abi::FILE_SHARE_DELETE
    );
    assert_ne!(reopen_flags & crate::win32_abi::FILE_FLAG_BACKUP_SEMANTICS, 0);
    assert_ne!(reopen_flags & crate::win32_abi::FILE_FLAG_OPEN_REPARSE_POINT, 0);

    // Verify Win32 FILE_ID_BOTH_DIR_INFO record parser on synthetic 2-record buffer.
    let mut rec_buf = vec![0u8; 320];
    let write_rec = |buf: &mut [u8], off: usize, next: u32, attrs: u32, name: &str| {
        let units: Vec<u16> = name.encode_utf16().collect();
        buf[off..off + 4].copy_from_slice(&next.to_le_bytes());
        buf[off + 56..off + 60].copy_from_slice(&attrs.to_le_bytes());
        buf[off + 60..off + 64].copy_from_slice(&((units.len() * 2) as u32).to_le_bytes());
        for (i, u) in units.iter().enumerate() {
            let p = off + 104 + i * 2;
            buf[p..p + 2].copy_from_slice(&u.to_le_bytes());
        }
    };
    write_rec(&mut rec_buf, 0, 160, 0x20, "layer-0.safetensors");
    write_rec(&mut rec_buf, 160, 0, 0x10, "loop");
    let parsed = crate::win32_dir_abi::parse_file_id_both_dir_buffer(&rec_buf).unwrap();
    assert_eq!(parsed, vec![("layer-0.safetensors".into(), 0x20), ("loop".into(), 0x10)]);
    // Truncated / non-advancing record fails closed.
    assert!(crate::win32_dir_abi::parse_file_id_both_dir_buffer(&rec_buf[..64]).is_err());
    rec_buf[0..4].copy_from_slice(&8u32.to_le_bytes());
    assert!(crate::win32_dir_abi::parse_file_id_both_dir_buffer(&rec_buf).is_err());

    // Context-free host probe must not panic or create an MTLDevice.
    let _ = crate::Device::probe_props(0);
}
