//! Integration & refusal tests for `rustymetal::transport`, conditional host-staging accounting,
//! and preflight transport budgets (CUDA Port P0 — Slice C1).

#[path = "support/tmp_path.rs"]
mod tmp_path;

use kernels::metal::PAGE_SIZE;
use rustymetal::alloc;
use rustymetal::preflight::{
    Facts, Level, Need, assess_with_staging, check_vram_and_staging_budget,
    is_supported_vm_page_size, multiplier_for,
};
use rustymetal::transport::{
    BatchReadOp, DEFAULT_RING_BYTES, DIRECT_IO_BLOCK_ALIGN, LOW_RAM_RING_BYTES, MAX_RING_BYTES,
    MIN_RING_BYTES, MULTI_NODE_RDMA_DEFERRED_MSG, RING_SLOTS, StagedPinnedRingTransport,
    StagingTransform, TargetDevice, TensorByteSpan, TmpfsDirectDmaTransport,
    TransportCapabilities, TransportPolicy, TransportTier, UmaCoherentTransport, WeightTransport,
    create_transport, default_ring_bytes_for, outward_align_window, resolve_tier,
    validate_ring_budget, validate_world_topology,
};
use rustymetal::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tmp_path::TmpPath;

static STAGING_SERIAL: Mutex<()> = Mutex::new(());

fn uma_caps() -> TransportCapabilities {
    TransportCapabilities {
        unified_memory: true,
        coherent_host_map: true,
        os_page_size: PAGE_SIZE,
        max_buffer_length: 1usize << 32,
        device_vram_bytes: 64u64 << 30,
        host_ram_bytes: Some(96u64 << 30),
        rlimit_memlock_bytes: None,
        io_uring_available: false,
        cufile_gds_available: false,
        local_world_size: 1,
    }
}

fn discrete_linux_caps(page_size: usize) -> TransportCapabilities {
    TransportCapabilities {
        unified_memory: false,
        coherent_host_map: false,
        os_page_size: page_size,
        max_buffer_length: 1usize << 32,
        device_vram_bytes: 80u64 << 30,
        host_ram_bytes: Some(256u64 << 30),
        rlimit_memlock_bytes: None,
        io_uring_available: false,
        cufile_gds_available: false,
        local_world_size: 1,
    }
}

#[test]
fn policy_parse_tier_resolution_and_world_topology_refusals() {
    assert_eq!(TransportPolicy::parse_mode("auto").unwrap(), TransportPolicy::Auto);
    assert_eq!(TransportPolicy::parse_mode("uma").unwrap(), TransportPolicy::UmaOnly);
    assert_eq!(TransportPolicy::parse_mode("tmpfs").unwrap(), TransportPolicy::TmpfsPrefer);
    assert_eq!(TransportPolicy::parse_mode("tmpfs-strict").unwrap(), TransportPolicy::TmpfsStrict);
    assert_eq!(
        TransportPolicy::parse_mode("staged").unwrap(),
        TransportPolicy::StagedPinned { ring_bytes: None, allow_gds: false }
    );
    assert!(matches!(TransportPolicy::parse_mode("rdma"), Err(Error::InvalidArgument(_))));

    // Path 1: UMA auto / UmaOnly.
    assert_eq!(resolve_tier(TransportPolicy::Auto, &uma_caps(), false).unwrap(), TransportTier::UmaCoherent);
    assert_eq!(resolve_tier(TransportPolicy::UmaOnly, &uma_caps(), false).unwrap(), TransportTier::UmaCoherent);
    assert!(matches!(
        resolve_tier(TransportPolicy::UmaOnly, &discrete_linux_caps(4096), false),
        Err(Error::Unsupported(_))
    ));

    // Path 2: tmpfs detection & TmpfsStrict refusal on non-tmpfs.
    assert_eq!(
        resolve_tier(TransportPolicy::Auto, &discrete_linux_caps(4096), true).unwrap(),
        TransportTier::TmpfsDirectDma
    );
    assert_eq!(
        resolve_tier(TransportPolicy::TmpfsStrict, &discrete_linux_caps(65_536), true).unwrap(),
        TransportTier::TmpfsDirectDma
    );
    assert!(matches!(
        resolve_tier(TransportPolicy::TmpfsStrict, &discrete_linux_caps(4096), false),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        resolve_tier(TransportPolicy::TmpfsPrefer, &discrete_linux_caps(4096), false).unwrap(),
        TransportTier::StagedPinnedRing { slots: 3, .. }
    ));

    // Multi-GPU / RDMA pinned refusal string.
    for w in 1..=8 {
        assert!(validate_world_topology(w, false).is_ok());
    }
    assert!(matches!(validate_world_topology(0, false), Err(Error::InvalidArgument(_))));
    for (w, rdma) in [(9, false), (16, false), (1, true), (4, true)] {
        assert_eq!(
            validate_world_topology(w, rdma),
            Err(Error::Unsupported(MULTI_NODE_RDMA_DEFERRED_MSG.into()))
        );
    }
    let bad_world = TransportCapabilities { local_world_size: 16, ..discrete_linux_caps(4096) };
    assert_eq!(
        resolve_tier(TransportPolicy::Auto, &bad_world, false),
        Err(Error::Unsupported(MULTI_NODE_RDMA_DEFERRED_MSG.into()))
    );
}

#[test]
fn ring_budget_clamping_and_refusals() {
    let caps = discrete_linux_caps(4096);

    // Below 64 MiB or above 256 MiB rejected with Error::InvalidArgument.
    for bad in [0, 1, 32 << 20, MIN_RING_BYTES - 1, MAX_RING_BYTES + 1, 512 << 20] {
        assert!(
            matches!(validate_ring_budget(bad, &caps), Err(Error::InvalidArgument(_))),
            "expected InvalidArgument for ring budget {bad}"
        );
        assert!(matches!(
            StagedPinnedRingTransport::new(caps.clone(), Some(bad), false),
            Err(Error::InvalidArgument(_))
        ));
    }

    // Valid [64 MiB, 256 MiB] budgets produce 3 * slab_bytes strictly within [64 MiB, 256 MiB].
    for ok in [MIN_RING_BYTES, LOW_RAM_RING_BYTES, DEFAULT_RING_BYTES, MAX_RING_BYTES] {
        let (eff, slab) = validate_ring_budget(ok, &caps).unwrap();
        assert_eq!(eff, RING_SLOTS * slab);
        assert!((MIN_RING_BYTES..=MAX_RING_BYTES).contains(&eff), "eff={eff} out of bounds");
        assert!(slab.is_multiple_of(PAGE_SIZE));
    }

    // Low-RAM host (< 32 GiB) steps default ring down to 96 MiB; tiny RLIMIT_MEMLOCK or RAM fails closed.
    let low_ram = TransportCapabilities { host_ram_bytes: Some(16u64 << 30), ..caps.clone() };
    assert_eq!(default_ring_bytes_for(&low_ram).unwrap().0, LOW_RAM_RING_BYTES);

    let tiny_memlock = TransportCapabilities { rlimit_memlock_bytes: Some(32u64 << 20), ..caps.clone() };
    assert!(matches!(validate_ring_budget(MIN_RING_BYTES, &tiny_memlock), Err(Error::Unsupported(_))));
    assert!(matches!(default_ring_bytes_for(&tiny_memlock), Err(Error::Unsupported(_))));

    let tiny_ram = TransportCapabilities { host_ram_bytes: Some(128u64 << 20), ..caps };
    // 25% of 128 MiB = 32 MiB < 64 MiB minimum -> fail closed.
    assert!(matches!(validate_ring_budget(MIN_RING_BYTES, &tiny_ram), Err(Error::Unsupported(_))));
}

#[test]
fn conditional_host_staging_accounting_and_preflight_gates() {
    let _serial = STAGING_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let base_staging = alloc::host_staging_bytes();

    // UmaCoherent and TmpfsDirectDma charge 0 MiB host staging.
    assert_eq!(TransportTier::UmaCoherent.host_staging_bytes(), 0);
    assert_eq!(TransportTier::TmpfsDirectDma.host_staging_bytes(), 0);

    let uma = UmaCoherentTransport::new(uma_caps()).unwrap();
    assert_eq!(alloc::host_staging_bytes(), base_staging);
    assert_eq!(uma.metrics().pinned_ring_capacity_bytes, 0);

    let tmpfs = TmpfsDirectDmaTransport::new(discrete_linux_caps(4096), false).unwrap();
    assert_eq!(alloc::host_staging_bytes(), base_staging);
    assert_eq!(tmpfs.metrics().pinned_ring_capacity_bytes, 0);

    // StagedPinnedRing charges 3 * slab_bytes while live and drops back to 0 on Drop.
    let staged_tier = resolve_tier(
        TransportPolicy::StagedPinned { ring_bytes: Some(MIN_RING_BYTES), allow_gds: false },
        &discrete_linux_caps(4096),
        false,
    )
    .unwrap();
    let expected_ring = staged_tier.host_staging_bytes() as isize;
    assert!(expected_ring >= MIN_RING_BYTES as isize && expected_ring <= MAX_RING_BYTES as isize);

    let staged = StagedPinnedRingTransport::new(discrete_linux_caps(4096), Some(MIN_RING_BYTES), false).unwrap();
    assert_eq!(alloc::host_staging_bytes(), base_staging + expected_ring);
    assert!(alloc::peak_host_staging_bytes() >= base_staging + expected_ring);
    drop(staged);
    assert_eq!(alloc::host_staging_bytes(), base_staging);
    drop((uma, tmpfs));

    // Preflight assess_for_transport charges staging strictly against host RAM, never Metal wired limit.
    let facts = Facts {
        gpu: "Discrete CUDA".into(),
        recommended_working_set: 16u64 << 30,
        physical_memory: Some(1u64 << 30),
        wired_limit_mb: None,
        wired_limit_bytes: Some(16u64 << 30),
        reclaimable_bytes: Some(1u64 << 30),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    };
    let tight_need = Need {
        base_weight_bytes: (1u64 << 30) - (32u64 << 20),
        trainable_state_bytes: 0,
        activation_bytes: 0,
        pool_bytes: 0,
    };
    // UMA / TmpfsDirectDma charge 0 staging -> fits in 1 GiB RAM (Warn on >85% RAM, NOT Refuse).
    assert_eq!(
        assess_with_staging(&tight_need, 0, TransportTier::UmaCoherent.host_staging_bytes(), &facts).level,
        Level::Warn
    );
    assert_eq!(
        assess_with_staging(&tight_need, 0, TransportTier::TmpfsDirectDma.host_staging_bytes(), &facts).level,
        Level::Warn
    );
    // StagedPinnedRing adds >= 64 MiB host staging -> pushes host total past 1 GiB RAM -> Refuse!
    assert_eq!(
        assess_with_staging(&tight_need, 0, staged_tier.host_staging_bytes(), &facts).level,
        Level::Refuse
    );

    // Single-copy VRAM preflight gate.
    assert!(
        check_vram_and_staging_budget(
            10 << 30,
            1 << 30,
            Some(16 << 30),
            staged_tier.host_staging_bytes(),
            Some(32 << 30),
        )
        .is_ok()
    );
    let vram_err = check_vram_and_staging_budget(
        15 << 30,
        2 << 30,
        Some(16 << 30),
        TransportTier::UmaCoherent.host_staging_bytes(),
        Some(32 << 30),
    )
    .unwrap_err();
    assert!(matches!(vram_err, Error::Unsupported(ref m) if m.starts_with("preflight: REFUSED:")));
    assert!(is_supported_vm_page_size(4096) && is_supported_vm_page_size(16_384) && is_supported_vm_page_size(65_536));
    assert_eq!(multiplier_for(true, Some(4096)), 1);
    assert_eq!(multiplier_for(true, Some(65_536)), 1);
}

#[test]
fn three_paths_produce_bit_identical_verbatim_and_repacked_bytes_and_tmpfs_falls_back() {
    let p = TmpPath::new("rustymetal-transport-parity", "weights.bin");
    let payload: Vec<u8> = (0..(2 * PAGE_SIZE + 513)).map(|i| ((i * 53 + 17) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    // Unaligned span + page-aligned span.
    let unaligned = TensorByteSpan {
        shard_id: 0,
        file_offset: 77,
        byte_len: PAGE_SIZE + 123,
        verbatim: true,
        align_bytes: 4,
    };
    let aligned = TensorByteSpan {
        shard_id: 0,
        file_offset: PAGE_SIZE as u64,
        byte_len: PAGE_SIZE + 100,
        verbatim: true,
        align_bytes: 16,
    };

    let t_uma = create_transport(TransportPolicy::UmaOnly, uma_caps(), false).unwrap();
    let t_tmpfs = create_transport(TransportPolicy::TmpfsStrict, discrete_linux_caps(4096), true).unwrap();
    let t_staged = create_transport(
        TransportPolicy::StagedPinned { ring_bytes: Some(MIN_RING_BYTES), allow_gds: false },
        discrete_linux_caps(4096),
        false,
    )
    .unwrap();

    for span in [unaligned, aligned] {
        let expect = &payload[span.file_offset as usize..span.file_offset as usize + span.byte_len];
        for tr in [&t_uma, &t_tmpfs, &t_staged] {
            let shard = tr.open_shard(&p, false).unwrap();
            let st = tr
                .load_tensor_async(shard.as_ref(), span, StagingTransform::Verbatim, TargetDevice::Gpu)
                .unwrap()
                .wait()
                .unwrap();
            assert_eq!(st.read_bytes(0, span.byte_len).unwrap(), expect);
        }
    }

    // Repack transform parity across all 3 paths (splits raw bytes into qs=raw^0xA5, meta=low 16 bytes).
    let repack_fn = |raw: &[u8], qs: &mut [u8], meta: &mut [u8]| -> rustymetal::Result<()> {
        for (d, &s) in qs.iter_mut().zip(raw.iter()) {
            *d = s ^ 0xA5;
        }
        meta.copy_from_slice(&raw[..meta.len()]);
        Ok(())
    };
    let rspan = TensorByteSpan { shard_id: 0, file_offset: 31, byte_len: 512, verbatim: false, align_bytes: 16 };
    let expected_qs: Vec<u8> = payload[31..543].iter().map(|&b| b ^ 0xA5).collect();
    let expected_meta: Vec<u8> = payload[31..47].to_vec();
    for tr in [&t_uma, &t_tmpfs, &t_staged] {
        let shard = tr.open_shard(&p, false).unwrap();
        let (qs, meta) = tr
            .load_tensor_async(
                shard.as_ref(),
                rspan,
                StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 16, repack_fn: &repack_fn },
                TargetDevice::Gpu,
            )
            .unwrap()
            .wait_planes()
            .unwrap();
        assert_eq!(qs.read_bytes(0, 512).unwrap(), expected_qs);
        assert_eq!(meta.unwrap().read_bytes(0, 16).unwrap(), expected_meta);
    }

    // Tmpfs registration failure: TmpfsStrict fails closed; TmpfsPrefer downgrades cleanly to Path 3.
    let strict_fail = TmpfsDirectDmaTransport::new(discrete_linux_caps(4096), true)
        .unwrap()
        .with_register_probe(|_| Err(Error::Unsupported("cudaErrorNotSupported (injected)".into())));
    let shard = strict_fail.open_shard(&p, false).unwrap();
    assert!(matches!(
        strict_fail.load_tensor_async(shard.as_ref(), unaligned, StagingTransform::Verbatim, TargetDevice::Gpu),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(strict_fail.metrics().tmpfs_registered_bytes, 0);

    let prefer_fallback = TmpfsDirectDmaTransport::new(discrete_linux_caps(4096), false)
        .unwrap()
        .with_register_probe(|_| Err(Error::Unsupported("EPERM RLIMIT_MEMLOCK (injected)".into())));
    let shard2 = prefer_fallback.open_shard(&p, false).unwrap();
    let st_fb = prefer_fallback
        .load_tensor_async(shard2.as_ref(), unaligned, StagingTransform::Verbatim, TargetDevice::Gpu)
        .unwrap()
        .bind_to_compute_stream()
        .unwrap();
    assert_eq!(
        st_fb.read_bytes(0, unaligned.byte_len).unwrap(),
        &payload[unaligned.file_offset as usize..unaligned.file_offset as usize + unaligned.byte_len]
    );
    assert!(matches!(prefer_fallback.tier(), TransportTier::StagedPinnedRing { slots: 3, .. }));
    assert_eq!(prefer_fallback.metrics().tmpfs_registered_bytes, 0);
    assert_eq!(prefer_fallback.metrics().fallback_to_staged_count, 1);

    // Outward 4 KiB alignment, short-read/EOF refusal, and LBA-sorted batch reads preserving caller order.
    assert_eq!(outward_align_window(5000, 1000, 10_000, DIRECT_IO_BLOCK_ALIGN).unwrap(), (4096, 4096, 904));
    assert!(matches!(
        outward_align_window(9500, 1000, 10_000, DIRECT_IO_BLOCK_ALIGN),
        Err(Error::Io(m)) if m.contains("unexpected EOF")
    ));
    let batch_shard = t_staged.open_shard(&p, false).unwrap();
    let ops = [
        BatchReadOp { shard: batch_shard.as_ref(), file_offset: 9000, byte_len: 64 },
        BatchReadOp { shard: batch_shard.as_ref(), file_offset: 120, byte_len: 32 },
        BatchReadOp { shard: batch_shard.as_ref(), file_offset: 4096, byte_len: 128 },
    ];
    let guard = t_staged.read_batch_pinned(&ops).unwrap();
    assert_eq!(guard.slices()[0], &payload[9000..9064]);
    assert_eq!(guard.slices()[1], &payload[120..152]);
    assert_eq!(guard.slices()[2], &payload[4096..4224]);
    drop(guard);
    assert_eq!(t_staged.metrics().pinned_ring_inflight_bytes, 0);

    // EOF refusal on load_tensor_async.
    let oob = TensorByteSpan {
        shard_id: 0,
        file_offset: payload.len() as u64 - 16,
        byte_len: 64,
        verbatim: true,
        align_bytes: 4,
    };
    assert!(matches!(
        t_staged.load_tensor_async(batch_shard.as_ref(), oob, StagingTransform::Verbatim, TargetDevice::Gpu),
        Err(Error::Io(m)) if m.contains("unexpected EOF")
    ));

    // Public FutureTensor::with_pending_drain drop-safety check.
    let drained = Arc::new(AtomicBool::new(false));
    let drained2 = Arc::clone(&drained);
    let st_any = t_uma
        .load_tensor_async(batch_shard.as_ref(), unaligned, StagingTransform::Verbatim, TargetDevice::Gpu)
        .unwrap()
        .wait()
        .unwrap();
    let fut = rustymetal::transport::FutureTensor::with_pending_drain(st_any, None, move || {
        drained2.store(true, Ordering::SeqCst);
        Ok(())
    });
    drop(fut);
    assert!(drained.load(Ordering::SeqCst));
}
