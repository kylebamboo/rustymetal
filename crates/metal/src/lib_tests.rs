use super::*;
use core::sync::atomic::Ordering;

/// Tests that create HostMem (and so move the global HOSTMEM_LIVE) take this lock.
static HOSTMEM_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "macos")]
#[test]
fn file_mapping_and_reading() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "map.bin");
    let data: Vec<u8> = (0..PAGE_SIZE + 5).map(|i| (i % 251) as u8).collect();
    std::fs::write(&p, &data).unwrap();
    let mut f = std::fs::File::open(&p).unwrap();
    let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
    let (m, len) = HostMem::map_file(&f).unwrap();
    assert_eq!((len, m.len()), (data.len(), 2 * PAGE_SIZE));
    assert_eq!(&m.as_slice::<u8>()[..len], &data[..]);
    assert!(m.as_slice::<u8>()[len..].iter().all(|&b| b == 0), "padding reads as zero");
    let (r, len2) = HostMem::read_file(&mut f, 3).unwrap();
    assert_eq!(len2, data.len());
    assert_eq!(&r.as_slice::<u8>()[3..3 + len2], &data[..]);
    assert_eq!(&r.as_slice::<u8>()[..3], &[0, 0, 0]);
    // a mapping handed to Metal is unmapped by the deallocator block
    let dev = Device::system_default().unwrap();
    let buf = dev.new_buffer_no_copy(m).unwrap();
    assert_eq!(buf.to_vec::<u8>(PAGE_SIZE, 5).unwrap(), &data[PAGE_SIZE..]);
    drop((buf, r));
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);
    assert!(HostMem::map_file(&std::fs::File::create(&p).unwrap()).is_err(), "empty file");
}

/// A page-aligned file window is that range's own bytes, and only a page-aligned offset
/// inside the file's last page is accepted. Metal can wrap the window (no-copy).
#[cfg(target_os = "macos")]
#[test]
fn map_file_range_is_a_page_aligned_window() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "range.bin");
    let mut data = vec![0u8; 3 * PAGE_SIZE];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i / PAGE_SIZE) as u8 + 1;
    }
    std::fs::write(&p, &data).unwrap();
    let f = std::fs::File::open(&p).unwrap();
    let mid = HostMem::map_file_range(&f, PAGE_SIZE as u64, PAGE_SIZE).unwrap();
    assert_eq!(mid.len(), PAGE_SIZE);
    assert_eq!(mid.as_slice::<u8>(), &data[PAGE_SIZE..2 * PAGE_SIZE]);
    assert!(HostMem::map_file_range(&f, 0, 0).is_err(), "empty range");
    assert!(HostMem::map_file_range(&f, 1, PAGE_SIZE).is_err(), "unaligned offset");
    assert!(HostMem::map_file_range(&f, (3 * PAGE_SIZE) as u64, PAGE_SIZE).is_err(), "past the file");
    let dev = Device::system_default().unwrap();
    let buf = dev.new_buffer_no_copy(mid).unwrap();
    assert_eq!(buf.to_vec::<u8>(0, PAGE_SIZE).unwrap(), data[PAGE_SIZE..2 * PAGE_SIZE]);
    drop(buf);
}

/// Review item: `HostMem::zeroed` came from the global allocator, whose free cache kept
/// freed large blocks dirty (about 0.8 GB of a GGUF load's freed weight buffers stayed in
/// the footprint, owned by no live allocation). It must be anonymous memory that malloc
/// does not own, so freeing it (directly or through Metal's deallocator) unmaps it.
#[cfg(target_os = "macos")]
#[test]
fn zeroed_host_memory_is_not_malloc_owned() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" {
        fn malloc_size(ptr: *const core::ffi::c_void) -> usize;
    }
    for bytes in [1, PAGE_SIZE + 1, 64 << 20] {
        let mut m = HostMem::zeroed(bytes).unwrap();
        assert!(m.as_slice::<u8>().iter().all(|&b| b == 0), "zero-filled");
        let last = m.len() - 1;
        m.as_mut_slice::<u8>()[last] = 7;
        // SAFETY: `malloc_size` accepts any pointer and returns 0 for one malloc does not own.
        let owned = unsafe { malloc_size(m.as_slice::<u8>().as_ptr().cast()) };
        assert_eq!(owned, 0, "{bytes} B: HostMem::zeroed memory is owned by malloc");
        let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
        if bytes > 1 {
            let dev = Device::system_default().unwrap();
            let buf = dev.new_buffer_no_copy(m).unwrap();
            assert_eq!(buf.to_vec::<u8>(buf.len() - 1, 1).unwrap(), [7]);
            drop(buf); // unmapped by the deallocator block
        } else {
            drop(m);
        }
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live - 1, "released");
    }
}

/// Review fix: on a VM page smaller than PAGE_SIZE (4 KiB: Intel Mac, Rosetta) the kernel's
/// anonymous mapping is only page-aligned, and `zeroed` returned Unsupported about 3 times in
/// 4 (breaking `read_file` and GGUF repacking there). That path over-maps and trims instead:
/// forced here at 4x and 1x PAGE_SIZE, it must give aligned, zeroed, writable memory that
/// Metal can wrap and that is released (by the deallocator, and by a plain drop).
#[cfg(unix)]
#[test]
fn over_mapped_host_memory_is_aligned_zeroed_and_releasable() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::system_default().unwrap();
    for (bytes, align) in [(1, 4 * PAGE_SIZE), (3 * PAGE_SIZE + 5, 4 * PAGE_SIZE), (8 << 20, 4 * PAGE_SIZE), (PAGE_SIZE, PAGE_SIZE)] {
        for to_metal in [false, true] {
            let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
            let mut m = HostMem::zeroed_over_mapped(bytes, align).unwrap();
            let start = m.as_slice::<u8>().as_ptr() as usize;
            assert_eq!(start % align, 0, "{bytes} B at {align}: start {start:#x} not aligned");
            assert_eq!(m.len(), bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE);
            assert!(m.as_slice::<u8>().iter().all(|&b| b == 0), "zero-filled");
            let last = m.len() - 1;
            m.as_mut_slice::<u8>()[0] = 3;
            m.as_mut_slice::<u8>()[last] = 7;
            if to_metal {
                let buf = dev.new_buffer_no_copy(m).unwrap();
                assert_eq!(buf.to_vec::<u8>(last, 1).unwrap(), [7]);
                drop(buf);
            } else {
                drop(m);
            }
            assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live, "released");
        }
    }
}

/// Permanent regression guard: dropping an open encoder must not abort the process
/// (Metal asserts in -[_MTLCommandEncoder dealloc] without endEncoding).
#[cfg(target_os = "macos")]
#[test]
fn dropping_an_open_encoder_is_safe_and_end_is_idempotent() {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue().unwrap();
    {
        let cb = q.command_buffer().unwrap();
        let enc = cb.compute_encoder().unwrap();
        drop(enc); // never ended explicitly
    }
    let cb = q.command_buffer().unwrap();
    let enc = cb.compute_encoder().unwrap();
    enc.end_encoding();
    enc.end_encoding(); // no-op
    drop(enc);
    cb.commit_and_wait().unwrap();
}

#[test]
fn hostmem_read_file_preserves_exact_bytes_and_shift_padding() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "readfile.bin");
    let data: Vec<u8> = (0..PAGE_SIZE + 17).map(|i| (i % 251) as u8).collect();
    std::fs::write(&p, &data).unwrap();
    let mut f = std::fs::File::open(&p).unwrap();
    let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
    let (r, len) = HostMem::read_file(&mut f, 5).unwrap();
    assert_eq!(len, data.len());
    assert_eq!(&r.as_slice::<u8>()[..5], &[0, 0, 0, 0, 0]);
    assert_eq!(&r.as_slice::<u8>()[5..5 + len], &data[..]);
    drop(r);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);
}

#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
#[test]
fn linux_cpu_stub_device_buffer_and_no_device_contract() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::system_default().unwrap();
    assert_eq!(dev.name(), "cpu-stub");
    assert_eq!(dev.max_buffer_length(), 1usize << 32);
    assert!(!dev.supports_family(GpuFamily::Apple7));
    assert!(dev.new_binary_archive(None).is_none());
    assert!(PipelineArchive::open(&dev, std::path::PathBuf::from("/tmp/none.metallib")).is_none());

    let mut buf = dev.new_buffer_with_data(&[1u32, 2, 3, 4], ResourceOptions::SHARED).unwrap();
    assert_eq!(buf.gpu_address(), 0);
    assert_eq!(buf.to_vec::<u32>(0, 4).unwrap(), vec![1, 2, 3, 4]);
    buf.write(1, &[99u32]).unwrap();
    assert_eq!(buf.to_vec::<u32>(0, 4).unwrap(), vec![1, 99, 3, 4]);
    assert!(matches!(buf.to_vec::<u32>(0, 5), Err(Error::OutOfBounds { .. })));

    let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
    let hm = HostMem::zeroed(PAGE_SIZE).unwrap();
    let ncb = dev.new_buffer_no_copy(hm).unwrap();
    assert_eq!(ncb.len(), PAGE_SIZE);
    drop(ncb);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);

    // Writable Arc<HostMem> is rejected; read-only HostMem buffers refuse writes.
    let writable = std::sync::Arc::new(HostMem::zeroed(PAGE_SIZE).unwrap());
    assert!(matches!(
        dev.new_buffer_no_copy_shared(writable),
        Err(Error::InvalidArgument(_))
    ));
    let mut ro = HostMem::zeroed(PAGE_SIZE).unwrap();
    ro.protect_read_only().unwrap();
    let mut ro_buf = dev.new_buffer_no_copy_shared(std::sync::Arc::new(ro)).unwrap();
    assert!(matches!(ro_buf.write(0, &[1u8, 2, 3, 4]), Err(Error::Unsupported(_))));
    drop(ro_buf);
    let mut ro2 = HostMem::zeroed(PAGE_SIZE).unwrap();
    ro2.protect_read_only().unwrap();
    let mut ro2_buf = dev.new_buffer_no_copy(ro2).unwrap();
    assert!(matches!(ro2_buf.write(0, &[1u8, 2, 3, 4]), Err(Error::Unsupported(_))));
    drop(ro2_buf);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);

    let q = dev.new_command_queue().unwrap();
    let cb_err = q.command_buffer().unwrap_err();
    assert_eq!(cb_err, Error::NoDevice);
    assert_eq!(cb_err.to_string(), "no Metal device available");

    let lib = dev.new_library_with_source("", &CompileOptions::bit_exact().unwrap()).unwrap();
    let fn_err = lib.function("k").unwrap_err();
    assert_eq!(fn_err, Error::NoDevice);
    assert_eq!(fn_err.to_string(), "no Metal device available");
}

#[cfg(target_os = "macos")]
#[test]
fn shared_hostmem_no_copy_drop_order_and_prot_read_probe() {
    let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::system_default().unwrap();
    let live0 = HOSTMEM_LIVE.load(Ordering::SeqCst);

    // Writable Arc<HostMem> must be rejected before handing to Metal.
    let writable = HostMem::zeroed(PAGE_SIZE).unwrap();
    assert!(!writable.is_read_only());
    let writable_err = dev
        .new_buffer_no_copy_shared(std::sync::Arc::new(writable))
        .unwrap_err();
    assert_eq!(
        writable_err,
        Error::InvalidArgument(
            "new_buffer_no_copy_shared requires HostMem::protect_read_only()".into()
        )
    );
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);

    // Order A: drop Arc holder before Metal Buffer.
    let mut m1 = HostMem::zeroed(PAGE_SIZE).unwrap();
    m1.as_mut_slice::<u8>()[0] = 0x5A;
    m1.as_mut_slice::<u8>()[PAGE_SIZE - 1] = 0xC3;
    m1.protect_read_only().unwrap();
    assert!(m1.is_read_only());
    let arc1 = std::sync::Arc::new(m1);
    let buf1 = dev.new_buffer_no_copy_shared(std::sync::Arc::clone(&arc1)).unwrap();
    assert_eq!(std::sync::Arc::strong_count(&arc1), 2);
    drop(arc1);
    assert_eq!(buf1.to_vec::<u8>(0, 1).unwrap(), [0x5A]);
    assert_eq!(buf1.to_vec::<u8>(PAGE_SIZE - 1, 1).unwrap(), [0xC3]);
    drop(buf1);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);

    // Order B: drop Metal Buffer before Arc holder.
    let mut m2 = HostMem::zeroed(PAGE_SIZE).unwrap();
    m2.as_mut_slice::<u8>()[17] = 0x7E;
    m2.protect_read_only().unwrap();
    let arc2 = std::sync::Arc::new(m2);
    let buf2 = dev.new_buffer_no_copy_shared(std::sync::Arc::clone(&arc2)).unwrap();
    drop(buf2);
    assert_eq!(std::sync::Arc::strong_count(&arc2), 1);
    assert_eq!(arc2.as_slice::<u8>()[17], 0x7E);
    drop(arc2);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);

    // Hardware-enforced PROT_READ HostMem is accepted by Metal newBufferWithBytesNoCopy,
    // readable by GPU compute kernels, and refuses CPU Buffer writes & file preads.
    let mut m3 = HostMem::zeroed(PAGE_SIZE).unwrap();
    m3.as_mut_slice::<u32>()[0] = 0x1234_5678;
    m3.protect_read_only().unwrap();
    let arc3 = std::sync::Arc::new(m3);
    let mut buf3 = dev.new_buffer_no_copy_shared(std::sync::Arc::clone(&arc3)).unwrap();
    assert_eq!(buf3.len(), PAGE_SIZE);

    let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "ro_pread.bin");
    std::fs::write(&p, [0xAAu8; 64]).unwrap();
    let f_ro = std::fs::File::open(&p).unwrap();
    assert_eq!(
        buf3.write(0, &[1u8, 2, 3, 4]),
        Err(Error::Unsupported("cannot write to shared read-only host buffer".into()))
    );
    assert_eq!(
        buf3.read_exact_from_file_at(0, &f_ro, 0, 16),
        Err(Error::Unsupported("cannot write to shared read-only host buffer".into()))
    );

    // Exclusive `new_buffer_no_copy` of a `protect_read_only()` HostMem also refuses CPU writes.
    let mut m_ro_excl = HostMem::zeroed(PAGE_SIZE).unwrap();
    m_ro_excl.protect_read_only().unwrap();
    let mut buf_ro_excl = dev.new_buffer_no_copy(m_ro_excl).unwrap();
    assert_eq!(
        buf_ro_excl.write(0, &[9u8; 4]),
        Err(Error::Unsupported("cannot write to shared read-only host buffer".into()))
    );
    assert_eq!(
        buf_ro_excl.read_exact_from_file_at(0, &f_ro, 0, 16),
        Err(Error::Unsupported("cannot write to shared read-only host buffer".into()))
    );
    drop(buf_ro_excl);

    let lib = dev
        .new_library_with_source(
            "kernel void copy1(device const uint* a [[buffer(0)]], device uint* b [[buffer(1)]], uint tid [[thread_position_in_grid]]) { if (tid == 0) b[0] = a[0] + 1u; }",
            &CompileOptions::bit_exact().unwrap(),
        )
        .unwrap();
    let f = lib.function("copy1").unwrap();
    let ps = dev.new_compute_pipeline(&f).unwrap();
    let out = dev.new_buffer(4, ResourceOptions::SHARED).unwrap();
    let q = dev.new_command_queue().unwrap();
    let cb = q.command_buffer().unwrap();
    let enc = cb.compute_encoder().unwrap();
    enc.set_pipeline(&ps);
    enc.set_buffer(0, &buf3, 0);
    enc.set_buffer(1, &out, 0);
    enc.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
    enc.end_encoding();
    cb.commit_and_wait().unwrap();
    assert_eq!(out.to_vec::<u32>(0, 1).unwrap(), [0x1234_5679]);
    drop(buf3);
    drop(arc3);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);
}

#[test]
fn spill_flags_decode_bit_0_and_bit_4() {
    let none = SpillFlags::from_usage_flags(0);
    assert!(!none.register_spill && !none.thread_invariant_register_spill);
    let rs = SpillFlags::from_usage_flags(1);
    assert!(rs.register_spill && !rs.thread_invariant_register_spill);
    let tis = SpillFlags::from_usage_flags(1 << 4);
    assert!(!tis.register_spill && tis.thread_invariant_register_spill);
    let both = SpillFlags::from_usage_flags(1 | (1 << 4));
    assert!(both.register_spill && both.thread_invariant_register_spill);
}

#[test]
fn spill_flags_ignore_non_spill_bits() {
    for bit in [1u32, 2, 3, 5, 6, 7, 8, 16, 32, 63] {
        let f = SpillFlags::from_usage_flags(1u64 << bit);
        assert!(!f.register_spill, "bit {bit} must not set register_spill");
        assert!(
            !f.thread_invariant_register_spill,
            "bit {bit} must not set thread_invariant_register_spill"
        );
    }
    let all = SpillFlags::from_usage_flags(u64::MAX);
    assert!(all.register_spill && all.thread_invariant_register_spill);
}
