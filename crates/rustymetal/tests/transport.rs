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
    BatchReadOp, DEFAULT_RING_BYTES, DIRECT_IO_BLOCK_ALIGN, DirectReadWindow, LOW_RAM_RING_BYTES,
    MAX_RING_BYTES, MIN_RING_BYTES, MULTI_NODE_RDMA_DEFERRED_MSG, RING_SLOTS,
    StagedPinnedRingTransport, StagingTransform, TargetDevice, TensorByteSpan,
    TmpfsDirectDmaTransport, TransportCapabilities, TransportPolicy, TransportTier,
    UmaCoherentTransport, WeightTransport, create_transport, default_ring_bytes_for,
    outward_align_direct_window, outward_align_window, resolve_tier, validate_ring_budget,
    validate_world_topology,
};
use rustymetal::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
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

fn alloc_test_storage(
    tr: &dyn WeightTransport,
    shard: &dyn rustymetal::transport::WeightShard,
    bytes: usize,
) -> rustymetal::Result<alloc::Storage> {
    let span = TensorByteSpan { shard_id: 0, file_offset: 0, byte_len: bytes, verbatim: false, align_bytes: 4 };
    let arc = tr.load_tensor_async(shard, span, StagingTransform::Verbatim, TargetDevice::Gpu)?.wait()?;
    Arc::try_unwrap(arc).map_err(|_| Error::Internal("expected unique Storage".into()))
}

#[test]
fn tmpfs_reg_guard_error_paths_downgrade_non_blocking_and_range_guards() {
    let p = TmpPath::new("rustymetal-transport-guards", "weights.bin");
    let payload: Vec<u8> = (0..(PAGE_SIZE + 512)).map(|i| ((i * 31 + 9) & 0xff) as u8).collect();
    std::fs::write(&p, &payload).unwrap();

    // 1. TmpfsRegGuard releases tmpfs_registered_bytes back to 0 on EOF and repack_fn error paths
    //    (both load_tensor_async and stream_into_storage_async), and preserves concurrent accounting.
    let tmpfs = Arc::new(TmpfsDirectDmaTransport::new(discrete_linux_caps(4096), false).unwrap());
    let shard = tmpfs.open_shard(&p, false).unwrap();

    let eof_span = TensorByteSpan {
        shard_id: 0,
        file_offset: payload.len() as u64 - 8,
        byte_len: 64,
        verbatim: true,
        align_bytes: 4,
    };
    assert!(matches!(
        tmpfs.load_tensor_async(shard.as_ref(), eof_span, StagingTransform::Verbatim, TargetDevice::Gpu),
        Err(Error::Io(m)) if m.contains("unexpected EOF")
    ));
    assert_eq!(tmpfs.metrics().tmpfs_registered_bytes, 0);

    let ok_span = TensorByteSpan { shard_id: 0, file_offset: 64, byte_len: 512, verbatim: false, align_bytes: 16 };
    let seen_registered_in_repack = Arc::new(AtomicBool::new(false));
    let seen_flag = Arc::clone(&seen_registered_in_repack);
    let tmpfs_cb = Arc::clone(&tmpfs);
    let fail_repack = move |_: &[u8], _: &mut [u8], _: &mut [u8]| -> rustymetal::Result<()> {
        seen_flag.store(tmpfs_cb.metrics().tmpfs_registered_bytes >= 4096, Ordering::SeqCst);
        Err(Error::InvalidArgument("injected repack failure".into()))
    };
    assert!(matches!(
        tmpfs.load_tensor_async(
            shard.as_ref(),
            ok_span,
            StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 0, repack_fn: &fail_repack },
            TargetDevice::Gpu,
        ),
        Err(Error::InvalidArgument(m)) if m.contains("injected repack failure")
    ));
    assert!(seen_registered_in_repack.load(Ordering::SeqCst), "guard must be live during active transfer");
    assert_eq!(tmpfs.metrics().tmpfs_registered_bytes, 0, "guard must reset to 0 after repack_fn error");

    let mut dst = alloc_test_storage(tmpfs.as_ref(), shard.as_ref(), 1024).unwrap();
    assert!(matches!(
        tmpfs.stream_into_storage_async(
            &mut dst,
            0,
            shard.as_ref(),
            64,
            512,
            StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 0, repack_fn: &fail_repack },
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(tmpfs.metrics().tmpfs_registered_bytes, 0);

    // Concurrent &self transfers add/subtract independently without clobbering each other.
    let barrier = Arc::new(Barrier::new(2));
    let both_seen_sum = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        let tmpfs1 = Arc::clone(&tmpfs);
        let shard1 = Arc::clone(&shard);
        let b1 = Arc::clone(&barrier);
        let sum1 = Arc::clone(&both_seen_sum);
        let t1 = s.spawn(move || {
            let tmpfs_inner = Arc::clone(&tmpfs1);
            let repack = move |raw: &[u8], qs: &mut [u8], _: &mut [u8]| -> rustymetal::Result<()> {
                b1.wait();
                if tmpfs_inner.metrics().tmpfs_registered_bytes == 2 * 4096 {
                    sum1.store(true, Ordering::SeqCst);
                }
                b1.wait();
                qs.copy_from_slice(raw);
                Ok(())
            };
            tmpfs1
                .load_tensor_async(
                    shard1.as_ref(),
                    ok_span,
                    StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 0, repack_fn: &repack },
                    TargetDevice::Gpu,
                )
                .unwrap()
                .wait()
                .unwrap();
        });
        let tmpfs2 = Arc::clone(&tmpfs);
        let shard2 = Arc::clone(&shard);
        let b2 = Arc::clone(&barrier);
        let t2 = s.spawn(move || {
            let repack = move |_: &[u8], _: &mut [u8], _: &mut [u8]| -> rustymetal::Result<()> {
                b2.wait();
                b2.wait();
                Err(Error::InvalidArgument("thread 2 err".into()))
            };
            let _ = tmpfs2.load_tensor_async(
                shard2.as_ref(),
                ok_span,
                StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 0, repack_fn: &repack },
                TargetDevice::Gpu,
            );
        });
        t1.join().unwrap();
        t2.join().unwrap();
    });
    assert!(both_seen_sum.load(Ordering::SeqCst), "concurrent TmpfsRegGuards must accumulate via fetch_add");
    assert_eq!(tmpfs.metrics().tmpfs_registered_bytes, 0, "all concurrent TmpfsRegGuards must release to 0");

    // 2. Downgraded TmpfsDirectDmaTransport does NOT hold self.downgraded lock across I/O or repack_fn
    //    (querying tier()/metrics() inside repack_fn succeeds without deadlock), and delegates read_batch_pinned.
    let downgraded = Arc::new(
        TmpfsDirectDmaTransport::new(discrete_linux_caps(4096), false)
            .unwrap()
            .with_register_probe(|_| Err(Error::Unsupported("injected downgrade".into()))),
    );
    let d_shard = downgraded.open_shard(&p, false).unwrap();
    let queried_in_repack = Arc::new(AtomicBool::new(false));
    let q_flag = Arc::clone(&queried_in_repack);
    let dg_cb = Arc::clone(&downgraded);
    let inspect_repack = move |raw: &[u8], qs: &mut [u8], _: &mut [u8]| -> rustymetal::Result<()> {
        let is_staged = matches!(dg_cb.tier(), TransportTier::StagedPinnedRing { slots: 3, .. });
        let cap = dg_cb.metrics().pinned_ring_capacity_bytes;
        q_flag.store(is_staged && cap >= MIN_RING_BYTES, Ordering::SeqCst);
        qs.copy_from_slice(raw);
        Ok(())
    };
    let st_dg = downgraded
        .load_tensor_async(
            d_shard.as_ref(),
            ok_span,
            StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 0, repack_fn: &inspect_repack },
            TargetDevice::Gpu,
        )
        .unwrap()
        .wait()
        .unwrap();
    assert!(queried_in_repack.load(Ordering::SeqCst), "repack_fn must be able to query tier()/metrics()");
    assert_eq!(st_dg.read_bytes(0, 512).unwrap(), &payload[64..576]);

    let mut dg_dst = alloc_test_storage(downgraded.as_ref(), d_shard.as_ref(), 1024).unwrap();
    downgraded
        .stream_into_storage_async(
            &mut dg_dst,
            0,
            d_shard.as_ref(),
            64,
            512,
            StagingTransform::Repack { dst_qs_bytes: 512, dst_meta_bytes: 0, repack_fn: &inspect_repack },
        )
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(dg_dst.read_bytes(0, 512).unwrap(), &payload[64..576]);

    let ops = [
        BatchReadOp { shard: d_shard.as_ref(), file_offset: 256, byte_len: 64 },
        BatchReadOp { shard: d_shard.as_ref(), file_offset: 16, byte_len: 32 },
    ];
    let batch_guard = downgraded.read_batch_pinned(&ops).unwrap();
    assert!(
        downgraded.metrics().pinned_ring_inflight_bytes > 0,
        "downgraded read_batch_pinned must delegate to StagedPinnedRingTransport"
    );
    assert_eq!(batch_guard.slices()[0], &payload[256..320]);
    assert_eq!(batch_guard.slices()[1], &payload[16..48]);
    drop(batch_guard);
    assert_eq!(downgraded.metrics().pinned_ring_inflight_bytes, 0);

    // 3. Upfront shard & destination range checks across all 3 transports (including byte_len == 0 past EOF,
    //    huge byte_len OOM-before-EOF guard, dst OOB, and Storage::read_bytes pre-check).
    let t_uma = create_transport(TransportPolicy::UmaOnly, uma_caps(), false).unwrap();
    let t_tmpfs = create_transport(TransportPolicy::TmpfsStrict, discrete_linux_caps(4096), true).unwrap();
    let t_staged = create_transport(
        TransportPolicy::StagedPinned { ring_bytes: Some(MIN_RING_BYTES), allow_gds: false },
        discrete_linux_caps(4096),
        false,
    )
    .unwrap();
    let past_eof_zero = TensorByteSpan {
        shard_id: 0,
        file_offset: payload.len() as u64 + 1,
        byte_len: 0,
        verbatim: true,
        align_bytes: 4,
    };
    let huge_past_eof = TensorByteSpan {
        shard_id: 0,
        file_offset: 0,
        byte_len: usize::MAX / 2,
        verbatim: true,
        align_bytes: 4,
    };
    let mut small_dst = alloc_test_storage(t_uma.as_ref(), t_uma.open_shard(&p, false).unwrap().as_ref(), 64).unwrap();
    let dst_cap = small_dst.byte_len();
    for tr in [&t_uma, &t_tmpfs, &t_staged] {
        let sh = tr.open_shard(&p, false).unwrap();
        assert!(matches!(
            tr.load_tensor_async(sh.as_ref(), past_eof_zero, StagingTransform::Verbatim, TargetDevice::Gpu),
            Err(Error::Io(m)) if m.contains("unexpected EOF")
        ));
        assert!(matches!(
            tr.load_tensor_async(sh.as_ref(), huge_past_eof, StagingTransform::Verbatim, TargetDevice::Gpu),
            Err(Error::Io(m)) if m.contains("unexpected EOF")
        ));
        assert!(matches!(
            tr.stream_into_storage_async(&mut small_dst, 0, sh.as_ref(), payload.len() as u64 + 1, 0, StagingTransform::Verbatim),
            Err(Error::Io(m)) if m.contains("unexpected EOF")
        ));
        assert!(matches!(
            tr.stream_into_storage_async(&mut small_dst, dst_cap, sh.as_ref(), 0, 16, StagingTransform::Verbatim),
            Err(Error::OutOfBounds { .. })
        ));
        assert!(matches!(
            tr.read_batch_pinned(&[BatchReadOp { shard: sh.as_ref(), file_offset: payload.len() as u64 + 1, byte_len: 0 }]),
            Err(Error::Io(m)) if m.contains("unexpected EOF")
        ));
    }
    assert!(matches!(small_dst.read_bytes(0, usize::MAX / 2), Err(Error::OutOfBounds { .. })));
    assert!(matches!(small_dst.read_bytes(dst_cap, 1), Err(Error::OutOfBounds { .. })));
}

#[test]
fn io_uring_probe_and_outward_align_direct_window_non_4k_eof_regression() {
    let caps = TransportCapabilities::probe();
    assert_eq!(caps.io_uring_available, kernels::metal::sys::scatter::io_uring_available());

    // Non-4K EOF straddle read: direct_read_len MUST remain a 4096-byte multiple (8192),
    // while valid_bytes reflects the exact EOF-clamped readable bytes (4120).
    let win = outward_align_direct_window(20_248, 256, 20_504, DIRECT_IO_BLOCK_ALIGN).unwrap();
    assert_eq!(
        win,
        DirectReadWindow {
            aligned_offset: 16_384,
            direct_read_len: 8_192,
            valid_bytes: 4_120,
            head_pad: 3_864,
        }
    );
    assert_eq!(win.direct_read_len % DIRECT_IO_BLOCK_ALIGN, 0);
    assert!(win.valid_bytes >= win.head_pad + 256);

    // Empty windows match outward_align_window verbatim.
    assert_eq!(
        outward_align_direct_window(123, 0, 20_504, DIRECT_IO_BLOCK_ALIGN).unwrap(),
        DirectReadWindow { aligned_offset: 123, direct_read_len: 0, valid_bytes: 0, head_pad: 0 }
    );
    assert_eq!(
        outward_align_direct_window(20_504, 0, 20_504, DIRECT_IO_BLOCK_ALIGN).unwrap(),
        DirectReadWindow { aligned_offset: 20_504, direct_read_len: 0, valid_bytes: 0, head_pad: 0 }
    );
    assert!(matches!(
        outward_align_direct_window(20_505, 0, 20_504, DIRECT_IO_BLOCK_ALIGN),
        Err(Error::Io(ref m)) if m.contains("unexpected EOF")
    ));

    // Overflow & non-power-of-two refusals.
    assert!(matches!(
        outward_align_direct_window(u64::MAX - 16, 64, u64::MAX, DIRECT_IO_BLOCK_ALIGN),
        Err(Error::Io(_))
    ));
    assert!(matches!(
        outward_align_direct_window(u64::MAX - 10, 10, u64::MAX, DIRECT_IO_BLOCK_ALIGN),
        Err(Error::Io(_))
    ));
    assert!(matches!(
        outward_align_direct_window(0, 64, 4096, 0),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        outward_align_direct_window(0, 64, 4096, 3000),
        Err(Error::InvalidArgument(_))
    ));
}
