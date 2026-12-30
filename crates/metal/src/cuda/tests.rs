//! Unit tests for the Option C CUDA Driver / NVRTC FFI backend, `[SlotArg; 32]` staging,
//! and PTX/CUBIN disk cache.
//!
//! Pure-Rust ABI layouts, `SlotArg`/`SlotTable` packing, error mapping, NVRTC compile options,
//! and disk-cache tests run on both macOS and Linux with zero CUDA SDK or GPU requirement.

use super::cache::{
    CACHE_HEADER_BYTES, CACHE_MAGIC, CACHE_VERSION, PtxCache, PtxCacheKey, decode_entry,
    encode_entry, sha256,
};
use super::command::{CommandState, drain_or_leak};
use super::slot::{InlineSlot, MAX_INLINE_BYTES, MAX_SLOTS, SlotArg, SlotTable};
use super::compile::{
    CompileOptions, CompiledArtifact, CompiledArtifactKind, NVRTC_ERROR_BUILTIN_OPERATION_FAILURE,
    NVRTC_ERROR_COMPILATION, NVRTC_ERROR_INTERNAL_ERROR, NVRTC_ERROR_INVALID_INPUT,
    NVRTC_ERROR_INVALID_OPTION, NVRTC_ERROR_INVALID_PROGRAM,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID, NVRTC_ERROR_OUT_OF_MEMORY,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE, NVRTC_SUCCESS, NvrtcCompileOptions, NvrtcProgram,
    NvrtcResult, check_nvrtc, nvrtc_error_name,
};
use super::ffi::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_EVENT_BLOCKING_SYNC, CU_EVENT_DEFAULT,
    CU_EVENT_DISABLE_TIMING, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY, CU_STREAM_CAPTURE_MODE_GLOBAL,
    CU_STREAM_CAPTURE_MODE_RELAXED, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CU_STREAM_CAPTURE_STATUS_ACTIVE, CU_STREAM_CAPTURE_STATUS_INVALIDATED,
    CU_STREAM_CAPTURE_STATUS_NONE, CU_STREAM_DEFAULT, CU_STREAM_NON_BLOCKING,
    CUDA_ERROR_DEINITIALIZED, CUDA_ERROR_FILE_NOT_FOUND, CUDA_ERROR_ILLEGAL_ADDRESS,
    CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_INVALID_DEVICE, CUDA_ERROR_INVALID_IMAGE,
    CUDA_ERROR_INVALID_PTX, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_LAUNCH_FAILED,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, CUDA_ERROR_LAUNCH_TIMEOUT, CUDA_ERROR_NO_BINARY_FOR_GPU,
    CUDA_ERROR_NO_DEVICE, CUDA_ERROR_NOT_FOUND, CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_NOT_READY,
    CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_STREAM_CAPTURE_INVALIDATED,
    CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, CUDA_ERROR_UNKNOWN,
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION, CUDA_SUCCESS, CUcontext, CUdevice, CUdeviceptr, CUevent,
    CUfunction, CUgraph, CUgraphExec, CUmodule, CUresult, CUstream, CUuuid, Dim3, cast_fn_ptr,
    check_cuda, cuda_error_name, prepare_ptx_bytes, validate_module_image,
};
use super::{check_range, checked_elem_range};
use crate::tmp_path::TmpPath;
use crate::{CommandBufferStatus, Error, MathMode};
use core::ffi::{c_int, c_void};
use core::mem::offset_of;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::symlink;

// ---------------------------------------------------------------------------------------
// 1. ABI struct layouts, handle sizes, constants, and `dlsym` transmute helper

#[test]
fn abi_struct_layouts_and_handle_sizes_match_cuda_headers() {
    assert_eq!(size_of::<CUdevice>(), 4);
    assert_eq!(align_of::<CUdevice>(), 4);
    assert_eq!(size_of::<CUdeviceptr>(), 8);
    assert_eq!(align_of::<CUdeviceptr>(), 8);
    assert_eq!(size_of::<CUresult>(), 4);
    assert_eq!(size_of::<NvrtcResult>(), 4);

    let ptr_sz = size_of::<*mut c_void>();
    assert_eq!(size_of::<CUcontext>(), ptr_sz);
    assert_eq!(size_of::<CUstream>(), ptr_sz);
    assert_eq!(size_of::<CUevent>(), ptr_sz);
    assert_eq!(size_of::<CUmodule>(), ptr_sz);
    assert_eq!(size_of::<CUfunction>(), ptr_sz);
    assert_eq!(size_of::<CUgraph>(), ptr_sz);
    assert_eq!(size_of::<CUgraphExec>(), ptr_sz);
    assert_eq!(size_of::<NvrtcProgram>(), ptr_sz);

    assert_eq!(size_of::<Dim3>(), 12);
    assert_eq!(align_of::<Dim3>(), 4);
    assert_eq!(offset_of!(Dim3, x), 0);
    assert_eq!(offset_of!(Dim3, y), 4);
    assert_eq!(offset_of!(Dim3, z), 8);
    assert_eq!(Dim3::x(64), Dim3 { x: 64, y: 1, z: 1 });

    assert_eq!(size_of::<CUuuid>(), 16);
    assert_eq!(align_of::<CUuuid>(), 1);
}

#[test]
fn cuda_and_nvrtc_abi_constants_match_sdk_headers() {
    assert_eq!(CUDA_SUCCESS, 0);
    assert_eq!(CUDA_ERROR_INVALID_VALUE, 1);
    assert_eq!(CUDA_ERROR_OUT_OF_MEMORY, 2);
    assert_eq!(CUDA_ERROR_NOT_INITIALIZED, 3);
    assert_eq!(CUDA_ERROR_DEINITIALIZED, 4);
    assert_eq!(CUDA_ERROR_NO_DEVICE, 100);
    assert_eq!(CUDA_ERROR_INVALID_DEVICE, 101);
    assert_eq!(CUDA_ERROR_INVALID_IMAGE, 200);
    assert_eq!(CUDA_ERROR_INVALID_CONTEXT, 201);
    assert_eq!(CUDA_ERROR_NO_BINARY_FOR_GPU, 209);
    assert_eq!(CUDA_ERROR_INVALID_PTX, 218);
    assert_eq!(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, 222);
    assert_eq!(CUDA_ERROR_FILE_NOT_FOUND, 301);
    assert_eq!(CUDA_ERROR_NOT_FOUND, 500);
    assert_eq!(CUDA_ERROR_NOT_READY, 600);
    assert_eq!(CUDA_ERROR_ILLEGAL_ADDRESS, 700);
    assert_eq!(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, 701);
    assert_eq!(CUDA_ERROR_LAUNCH_TIMEOUT, 702);
    assert_eq!(CUDA_ERROR_LAUNCH_FAILED, 719);
    assert_eq!(CUDA_ERROR_NOT_SUPPORTED, 801);
    assert_eq!(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, 900);
    assert_eq!(CUDA_ERROR_STREAM_CAPTURE_INVALIDATED, 901);
    assert_eq!(CUDA_ERROR_UNKNOWN, 999);

    assert_eq!(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1);
    assert_eq!(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, 8);
    assert_eq!(CU_DEVICE_ATTRIBUTE_WARP_SIZE, 10);
    assert_eq!(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 16);
    assert_eq!(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 75);
    assert_eq!(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 76);
    assert_eq!(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 97);

    assert_eq!(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 0);
    assert_eq!(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, 1);
    assert_eq!(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, 3);
    assert_eq!(CU_FUNC_ATTRIBUTE_NUM_REGS, 4);

    assert_eq!(CU_STREAM_DEFAULT, 0);
    assert_eq!(CU_STREAM_NON_BLOCKING, 1);
    assert_eq!(CU_EVENT_DEFAULT, 0);
    assert_eq!(CU_EVENT_BLOCKING_SYNC, 1);
    assert_eq!(CU_EVENT_DISABLE_TIMING, 2);
    assert_eq!(CU_STREAM_CAPTURE_MODE_GLOBAL, 0);
    assert_eq!(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, 1);
    assert_eq!(CU_STREAM_CAPTURE_MODE_RELAXED, 2);
    assert_eq!(CU_STREAM_CAPTURE_STATUS_NONE, 0);
    assert_eq!(CU_STREAM_CAPTURE_STATUS_ACTIVE, 1);
    assert_eq!(CU_STREAM_CAPTURE_STATUS_INVALIDATED, 2);
    assert_eq!(CU_MEMHOSTREGISTER_PORTABLE, 0x01);
    assert_eq!(CU_MEMHOSTREGISTER_DEVICEMAP, 0x02);
    assert_eq!(CU_MEMHOSTREGISTER_READ_ONLY, 0x08);
    assert_eq!(CU_JIT_ERROR_LOG_BUFFER, 5);
    assert_eq!(CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, 6);

    assert_eq!(NVRTC_SUCCESS, 0);
    assert_eq!(NVRTC_ERROR_OUT_OF_MEMORY, 1);
    assert_eq!(NVRTC_ERROR_PROGRAM_CREATION_FAILURE, 2);
    assert_eq!(NVRTC_ERROR_INVALID_INPUT, 3);
    assert_eq!(NVRTC_ERROR_INVALID_PROGRAM, 4);
    assert_eq!(NVRTC_ERROR_INVALID_OPTION, 5);
    assert_eq!(NVRTC_ERROR_COMPILATION, 6);
    assert_eq!(NVRTC_ERROR_INTERNAL_ERROR, 11);
}

extern "C" fn sample_c_abi_add(a: c_int, b: c_int) -> c_int {
    a.wrapping_add(b)
}

#[test]
fn cast_fn_ptr_roundtrips_c_abi_function_pointer() {
    let raw = sample_c_abi_add as extern "C" fn(c_int, c_int) -> c_int as *mut c_void;
    // SAFETY: `raw` is the address of `sample_c_abi_add` whose signature matches `F`.
    let recovered: extern "C" fn(c_int, c_int) -> c_int = unsafe { cast_fn_ptr(raw) };
    assert_eq!(recovered(17, 25), 42);
}

// ---------------------------------------------------------------------------------------
// 2. `[SlotArg; 32]` staging & `cuLaunchKernel` `kernelParams` packing

#[test]
fn slot_table_packs_buffers_values_and_inline_bytes_for_cu_launch_kernel() -> crate::Result<()> {
    let mut table = SlotTable::new();
    assert_eq!(table.bound_len(), 0);
    assert!(table.build_kernel_params()?.is_empty());

    table.set_buffer_addr(0, 0x0000_7f00_1234_5000u64)?;
    table.set_value(1, 42u32)?;
    table.set_bytes(2, &[0xde, 0xad, 0xbe, 0xef, 0x77])?;
    table.set_value(3, -1.5f32)?;
    assert_eq!(table.bound_len(), 4);

    assert_eq!(
        table.slot(0).and_then(SlotArg::as_bytes),
        Some(&0x0000_7f00_1234_5000u64.to_ne_bytes()[..])
    );
    assert_eq!(table.slot(1).and_then(SlotArg::as_bytes), Some(&42u32.to_ne_bytes()[..]));
    assert_eq!(table.slot(2).and_then(SlotArg::as_bytes), Some(&[0xde, 0xad, 0xbe, 0xef, 0x77][..]));
    assert_eq!(table.slot(3).and_then(SlotArg::as_bytes), Some(&(-1.5f32).to_ne_bytes()[..]));
    assert_eq!(table.slot(4), Some(&SlotArg::Empty));

    let ptrs = table.build_kernel_params()?;
    assert_eq!(ptrs.len(), 4);
    for &p in &ptrs {
        assert!(!p.is_null());
        assert_eq!((p as usize) % align_of::<u64>(), 0, "kernel param slot must be 8-byte aligned");
    }
    // SAFETY: `ptrs` points directly into `table`'s live slots populated above.
    unsafe {
        assert_eq!(ptrs[0].cast::<u64>().read(), 0x0000_7f00_1234_5000u64);
        assert_eq!(ptrs[1].cast::<u32>().read(), 42u32);
        assert_eq!(core::slice::from_raw_parts(ptrs[2].cast::<u8>(), 5), &[0xde, 0xad, 0xbe, 0xef, 0x77]);
        assert_eq!(ptrs[3].cast::<f32>().read().to_bits(), (-1.5f32).to_bits());
    }

    // Slot hole fails closed instead of handing a null pointer to `cuLaunchKernel`.
    table.set_value(5, 7u32)?;
    assert!(matches!(table.build_kernel_params(), Err(Error::InvalidArgument(ref m)) if m.contains("slot 4")));

    // Out-of-range slot index and >4096-byte inline payload fail closed.
    assert!(matches!(table.set_buffer_addr(MAX_SLOTS, 0), Err(Error::InvalidArgument(_))));
    let max_ok = vec![0x55u8; MAX_INLINE_BYTES];
    table.set_bytes(MAX_SLOTS - 1, &max_ok)?;
    let too_big = vec![0x55u8; MAX_INLINE_BYTES + 1];
    assert!(matches!(table.set_bytes(0, &too_big), Err(Error::InvalidArgument(_))));

    table.clear();
    assert_eq!(table.bound_len(), 0);
    assert_eq!(table.slot(0), Some(&SlotArg::Empty));
    Ok(())
}

#[test]
fn inline_slot_encapsulation_and_checked_kernel_params_enforce_abi() -> crate::Result<()> {
    // Encapsulated InlineSlot enforces length invariants and empty/boundary cases.
    let empty_inline = InlineSlot::new(&[])?;
    assert!(empty_inline.is_empty());
    assert_eq!(empty_inline.len(), 0);
    assert_eq!(empty_inline.as_bytes(), &[]);
    let sample_inline = InlineSlot::new(&[1u8, 2, 3, 4, 5])?;
    assert!(!sample_inline.is_empty());
    assert_eq!(sample_inline.len(), 5);
    assert_eq!(sample_inline.as_bytes(), &[1, 2, 3, 4, 5]);
    assert!(matches!(
        InlineSlot::new(&vec![0u8; MAX_INLINE_BYTES + 1]),
        Err(Error::InvalidArgument(_))
    ));

    // 0-argument kernel: empty table succeeds with empty Vec (null kernelParams allowed).
    let mut table = SlotTable::new();
    assert!(table.build_kernel_params_checked(&[])?.is_empty());

    // Extra slot bound on a 0-argument kernel fails closed.
    table.set_value(0, 1u32)?;
    assert!(matches!(
        table.build_kernel_params_checked(&[]),
        Err(Error::InvalidArgument(ref m)) if m.contains("extra")
    ));

    // Exact match: [buffer(8), u32(4), inline(5), f32(4)].
    table.clear();
    table.set_buffer_addr(0, 0x1000)?;
    table.set_value(1, 99u32)?;
    table.set_bytes(2, &[1, 2, 3, 4, 5])?;
    table.set_value(3, 2.5f32)?;
    let ptrs = table.build_kernel_params_checked(&[8, 4, 5, 4])?;
    assert_eq!(ptrs.len(), 4);

    // Missing trailing slot fails closed.
    assert!(matches!(
        table.build_kernel_params_checked(&[8, 4, 5, 4, 8]),
        Err(Error::InvalidArgument(ref m)) if m.contains("slot 4")
    ));

    // Extra trailing slot fails closed.
    assert!(matches!(
        table.build_kernel_params_checked(&[8, 4, 5]),
        Err(Error::InvalidArgument(ref m)) if m.contains("extra")
    ));

    // Mismatched width (inline 5 bytes vs expected 8, or buffer 8 bytes vs expected 4) fails closed.
    assert!(matches!(
        table.build_kernel_params_checked(&[8, 4, 8, 4]),
        Err(Error::InvalidArgument(ref m)) if m.contains("slot 2") && m.contains("width mismatch")
    ));
    assert!(matches!(
        table.build_kernel_params_checked(&[4, 4, 5, 4]),
        Err(Error::InvalidArgument(ref m)) if m.contains("slot 0") && m.contains("width mismatch")
    ));

    // Interior hole fails closed.
    let mut hole = SlotTable::new();
    hole.set_buffer_addr(0, 0x2000)?;
    hole.set_value(2, 7u32)?;
    assert!(matches!(
        hole.build_kernel_params_checked(&[8, 4, 4]),
        Err(Error::InvalidArgument(ref m)) if m.contains("slot 1")
    ));

    // Kernel signature exceeding MAX_SLOTS fails closed.
    let too_many = vec![8usize; MAX_SLOTS + 1];
    assert!(matches!(
        hole.build_kernel_params_checked(&too_many),
        Err(Error::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn module_image_and_ptx_validators_reject_empty_and_unterminated_inputs() -> crate::Result<()> {
    // Empty and bare-NUL images fail closed.
    assert!(matches!(validate_module_image(&[]), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(b"\0"), Err(Error::InvalidArgument(_))));

    // Non-ELF / non-fatbin bytes without a trailing NUL fail closed (prevents strlen OOB read).
    assert!(matches!(
        validate_module_image(b".version 8.4\n.target sm_89\n"),
        Err(Error::InvalidArgument(ref m)) if m.contains("NUL-terminated")
    ));

    // Pointer-bearing fatbin wrapper (0x466243b1 LE) is rejected even with trailing NUL or >= 24 bytes.
    let mut wrapper = vec![0u8; 32];
    wrapper[..4].copy_from_slice(&0x4662_43b1u32.to_le_bytes());
    assert!(matches!(validate_module_image(&wrapper[..4]), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&wrapper), Err(Error::InvalidArgument(_))));

    // Fatbin v2 (0xba55ed50 LE): truncated header, headerSize < 16, overflowing/OOB fatSize rejected.
    let make_fatbin = |hdr_sz: u16, fat_sz: u64, total_len: usize| -> Vec<u8> {
        let mut buf = vec![0u8; total_len];
        buf[..4].copy_from_slice(&0xba55_ed50u32.to_le_bytes());
        buf[4..6].copy_from_slice(&1u16.to_le_bytes());
        buf[6..8].copy_from_slice(&hdr_sz.to_le_bytes());
        buf[8..16].copy_from_slice(&fat_sz.to_le_bytes());
        buf
    };
    assert!(matches!(validate_module_image(&0xba55_ed50u32.to_le_bytes()), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_fatbin(12, 0, 32)), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_fatbin(16, 17, 32)), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_fatbin(16, u64::MAX, 32)), Err(Error::InvalidArgument(_))));
    assert_eq!(validate_module_image(&make_fatbin(16, 16, 32)), Ok(()));

    // ELF64: truncated, wrong class/endian, overflowing/OOB phdr or shdr rejected; valid ELF64 accepted.
    let make_elf64 = |class: u8, data: u8, ph: (u64, u16, u16), sh: (u64, u16, u16), len: usize| {
        let mut elf = vec![0u8; len];
        elf[..4].copy_from_slice(b"\x7fELF");
        elf[4] = class;
        elf[5] = data;
        elf[32..40].copy_from_slice(&ph.0.to_le_bytes());
        elf[40..48].copy_from_slice(&sh.0.to_le_bytes());
        elf[54..56].copy_from_slice(&ph.1.to_le_bytes());
        elf[56..58].copy_from_slice(&ph.2.to_le_bytes());
        elf[58..60].copy_from_slice(&sh.1.to_le_bytes());
        elf[60..62].copy_from_slice(&sh.2.to_le_bytes());
        elf
    };
    assert!(matches!(validate_module_image(b"\x7fELF\x02\x01\x01\x00"), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_elf64(1, 1, (0, 0, 0), (0, 0, 0), 64)), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_elf64(2, 2, (0, 0, 0), (0, 0, 0), 64)), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_elf64(2, 1, (64, 56, 1), (0, 0, 0), 100)), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_elf64(2, 1, (u64::MAX, 56, 1), (0, 0, 0), 64)), Err(Error::InvalidArgument(_))));
    assert!(matches!(validate_module_image(&make_elf64(2, 1, (0, 0, 0), (64, 64, 2), 160)), Err(Error::InvalidArgument(_))));
    assert_eq!(validate_module_image(&make_elf64(2, 1, (64, 56, 1), (120, 64, 1), 184)), Ok(()));
    assert_eq!(validate_module_image(b".version 8.4\n\0"), Ok(()));

    // `prepare_ptx_bytes` rejects empty string and interior NUL, and NUL-terminates valid PTX.
    assert!(matches!(prepare_ptx_bytes(""), Err(Error::InvalidArgument(_))));
    assert!(matches!(prepare_ptx_bytes(".version\0 8.4"), Err(Error::InvalidArgument(_))));
    let ptx_bytes = prepare_ptx_bytes(".version 8.4\n")?;
    assert_eq!(ptx_bytes, b".version 8.4\n\0");
    assert_eq!(validate_module_image(&ptx_bytes), Ok(()));
    Ok(())
}

#[test]
fn command_state_closes_encoding_and_preserves_first_error_across_lifecycle() {
    use core::cell::Cell;
    use std::rc::Rc;

    // 1. Happy path: open -> dispatch -> commit closes encoding -> repeat commit is no-op -> wait.
    let ok = Rc::new(CommandState::new());
    assert!(ok.encoding_open() && ok.try_open_encoder().is_ok());
    let mut launches = 0usize;
    ok.guard_dispatch(false, "ended", || { launches += 1; Ok(()) });
    assert_eq!(launches, 1);
    assert!(ok.begin_commit() && !ok.encoding_open());
    assert!(matches!(ok.try_open_encoder(), Err(Error::Internal(_))));
    ok.finish_commit(Ok(()));
    assert_eq!(ok.status(), CommandBufferStatus::Committed);
    assert!(!ok.begin_commit(), "repeated commit must be a strict no-op");
    assert!(ok.finish_wait(Some(Ok(()))) && ok.synced());
    assert_eq!(ok.status(), CommandBufferStatus::Completed);
    assert!(!ok.begin_commit(), "commit after Completed must not flip status");
    assert_eq!(ok.status(), CommandBufferStatus::Completed);
    ok.guard_dispatch(false, "ended", || { launches += 1; Ok(()) });
    assert_eq!(launches, 1);
    assert_eq!(ok.status(), CommandBufferStatus::Error);
    assert_eq!(ok.error_message().as_deref(), Some("CUDA dispatch called after command buffer closed"));

    // 2. First encoder error wins across subsequent errors, commit, and wait.
    let err = Rc::new(CommandState::new());
    err.latch_error("first launch error".into());
    err.latch_error("second launch error".into());
    assert!(err.begin_commit());
    err.finish_commit(Ok(()));
    assert!(err.finish_wait(Some(Ok(()))));
    assert_eq!(err.status(), CommandBufferStatus::Error);
    assert_eq!(err.error_message().as_deref(), Some("first launch error"));

    // 3. Failed commit + uncommitted wait close encoding and never overwrite Error with Completed.
    let commit_fail = CommandState::new();
    assert!(commit_fail.begin_commit());
    commit_fail.finish_commit(Err("cuEventRecord failed".into()));
    assert!(!commit_fail.end_recorded() && !commit_fail.begin_commit() && !commit_fail.finish_wait(None));
    assert_eq!(commit_fail.error_message().as_deref(), Some("cuEventRecord failed"));

    let uncomm = CommandState::new();
    assert!(!uncomm.finish_wait(None) && !uncomm.encoding_open() && !uncomm.begin_commit());
    assert_eq!(uncomm.status(), CommandBufferStatus::Error);

    // 4. Parent drop closes encoding; surviving encoder handle cannot launch or open new encoders.
    struct ParentDropGuard(Rc<CommandState>);
    impl Drop for ParentDropGuard { fn drop(&mut self) { self.0.close_encoding(); } }
    let shared = Rc::new(CommandState::new());
    { let _parent = ParentDropGuard(Rc::clone(&shared)); assert!(shared.encoding_open()); }
    assert!(!shared.encoding_open() && matches!(shared.try_open_encoder(), Err(Error::Internal(_))));
    let mut after_drop = 0usize;
    shared.guard_dispatch(false, "ended", || { after_drop += 1; Ok(()) });
    assert_eq!((after_drop, shared.status()), (0, CommandBufferStatus::Error));

    // 5. `drain_or_leak` drops owners only on confirmed GPU drain and leaks them if unconfirmed.
    struct DropCounter(Rc<Cell<usize>>);
    impl Drop for DropCounter { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
    let drops = Rc::new(Cell::new(0usize));
    let (mut empty_m, mut empty_b): (Vec<DropCounter>, Vec<DropCounter>) = (Vec::new(), Vec::new());
    assert!(drain_or_leak(&mut empty_m, &mut empty_b, || panic!("empty must not sync")));
    let (mut m1, mut b1) = (vec![DropCounter(Rc::clone(&drops))], vec![DropCounter(Rc::clone(&drops))]);
    assert!(drain_or_leak(&mut m1, &mut b1, || true));
    assert_eq!(drops.get(), 2);
    let (mut m2, mut b2) = (vec![DropCounter(Rc::clone(&drops))], vec![DropCounter(Rc::clone(&drops))]);
    assert!(!drain_or_leak(&mut m2, &mut b2, || false));
    assert_eq!(drops.get(), 2, "unconfirmed drain must leak owners instead of dropping them");
}

// ---------------------------------------------------------------------------------------
// 3. CUDA Driver & NVRTC error mapping and `CompileOptions` flag parity

#[test]
fn check_cuda_maps_every_error_class_deterministically() {
    assert_eq!(check_cuda(CUDA_SUCCESS, "cuInit"), Ok(()));
    assert_eq!(cuda_error_name(CUDA_SUCCESS), "CUDA_SUCCESS");
    assert_eq!(cuda_error_name(12345), "CUDA_ERROR_OTHER");

    for code in [
        CUDA_ERROR_NO_DEVICE,
        CUDA_ERROR_INVALID_DEVICE,
        CUDA_ERROR_NOT_INITIALIZED,
        CUDA_ERROR_DEINITIALIZED,
    ] {
        assert_eq!(check_cuda(code, "probe"), Err(Error::NoDevice));
    }

    assert_eq!(check_cuda(CUDA_ERROR_OUT_OF_MEMORY, "alloc"), Err(Error::Allocation { bytes: 0 }));

    assert!(matches!(
        check_cuda(CUDA_ERROR_INVALID_VALUE, "launch"),
        Err(Error::InvalidArgument(ref m)) if m.contains("CUDA_ERROR_INVALID_VALUE") && m.contains("(1)")
    ));
    assert!(matches!(
        check_cuda(CUDA_ERROR_NOT_FOUND, "sym"),
        Err(Error::FunctionNotFound(ref m)) if m.contains("CUDA_ERROR_NOT_FOUND")
    ));
    for code in [CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED] {
        assert!(matches!(check_cuda(code, "cap"), Err(Error::Unsupported(_))));
    }
    for code in [
        CUDA_ERROR_INVALID_IMAGE,
        CUDA_ERROR_NO_BINARY_FOR_GPU,
        CUDA_ERROR_INVALID_PTX,
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
    ] {
        assert!(matches!(check_cuda(code, "mod"), Err(Error::ShaderCompile { .. })));
    }
    for code in [
        CUDA_ERROR_ILLEGAL_ADDRESS,
        CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES,
        CUDA_ERROR_LAUNCH_TIMEOUT,
        CUDA_ERROR_LAUNCH_FAILED,
    ] {
        assert!(matches!(
            check_cuda(code, "run"),
            Err(Error::CommandBuffer { status: CommandBufferStatus::Error, .. })
        ));
    }
    for code in [
        CUDA_ERROR_INVALID_CONTEXT,
        CUDA_ERROR_FILE_NOT_FOUND,
        CUDA_ERROR_NOT_READY,
        CUDA_ERROR_STREAM_CAPTURE_INVALIDATED,
        CUDA_ERROR_UNKNOWN,
        7777,
    ] {
        assert!(matches!(check_cuda(code, "misc"), Err(Error::Internal(_))));
    }
}

#[test]
fn check_nvrtc_maps_errors_and_propagates_compiler_log() {
    assert_eq!(check_nvrtc(NVRTC_SUCCESS, "compile", None), Ok(()));
    assert_eq!(nvrtc_error_name(NVRTC_SUCCESS), "NVRTC_SUCCESS");
    assert_eq!(nvrtc_error_name(999), "NVRTC_ERROR_OTHER");

    assert_eq!(
        check_nvrtc(NVRTC_ERROR_COMPILATION, "compile", Some("line 4: syntax error".into())),
        Err(Error::ShaderCompile { log: "line 4: syntax error".into() })
    );
    assert!(matches!(
        check_nvrtc(NVRTC_ERROR_COMPILATION, "compile", Some("   ".into())),
        Err(Error::ShaderCompile { ref log }) if log.contains("NVRTC_ERROR_COMPILATION")
    ));
    assert_eq!(
        check_nvrtc(NVRTC_ERROR_OUT_OF_MEMORY, "create", None),
        Err(Error::Allocation { bytes: 0 })
    );
    for code in [
        NVRTC_ERROR_INVALID_INPUT,
        NVRTC_ERROR_INVALID_PROGRAM,
        NVRTC_ERROR_INVALID_OPTION,
        NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID,
    ] {
        assert!(matches!(check_nvrtc(code, "opt", None), Err(Error::InvalidArgument(_))));
    }
    for code in [
        NVRTC_ERROR_PROGRAM_CREATION_FAILURE,
        NVRTC_ERROR_BUILTIN_OPERATION_FAILURE,
        NVRTC_ERROR_INTERNAL_ERROR,
    ] {
        assert!(matches!(check_nvrtc(code, "int", None), Err(Error::Internal(_))));
    }
}

#[test]
fn compile_options_and_nvrtc_flags_enforce_t2_exact_and_t1_fast() -> crate::Result<()> {
    let co_exact = CompileOptions::bit_exact()?;
    let mut exact = co_exact.to_nvrtc_options(8, 9);
    assert_eq!(exact.arch_target(), "compute_89");
    assert_eq!(
        exact.to_args(),
        vec![
            "--gpu-architecture=compute_89",
            "--fmad=false",
            "--ftz=true",
            "--prec-div=true",
            "--prec-sqrt=true",
        ]
    );
    // Even if fast_math is flipped while bit_exact is true, T2 exact flags strictly win.
    exact.fast_math = true;
    assert!(!exact.to_args().iter().any(|a| a.contains("fast_math") || a == "--fmad=true"));

    let co_fast = CompileOptions::fast_t1()?;
    let mut fast = co_fast.to_nvrtc_options(9, 0);
    fast.emit_cubin = true;
    fast.extra_flags.push("-DRX_TILE=64".into());
    assert_eq!(fast.arch_target(), "sm_90");
    assert_eq!(fast.artifact_kind(), CompiledArtifactKind::Cubin);
    assert_eq!(
        fast.to_args(),
        vec!["--gpu-architecture=sm_90", "--fmad=true", "--use_fast_math", "-DRX_TILE=64"]
    );

    let co_relaxed = CompileOptions::new()?;
    co_relaxed.set_math_mode(MathMode::Relaxed);
    co_relaxed.set_precise_fp_functions(false);
    assert_eq!(
        co_relaxed.to_nvrtc_options(8, 0).to_args(),
        vec!["--gpu-architecture=compute_80", "--fmad=false"]
    );

    assert_eq!(NvrtcCompileOptions::bit_exact(8, 6).to_args()[1..], [
        "--fmad=false",
        "--ftz=true",
        "--prec-div=true",
        "--prec-sqrt=true",
    ]);
    assert_eq!(NvrtcCompileOptions::fast_t1(8, 6).to_args()[1..], [
        "--fmad=true",
        "--use_fast_math",
    ]);
    Ok(())
}

#[test]
fn bounds_helpers_validate_ranges_and_overflow() {
    assert_eq!(check_range(0, 16, 16), Ok(()));
    assert_eq!(check_range(16, 0, 16), Ok(()));
    assert!(matches!(
        check_range(12, 8, 16),
        Err(Error::OutOfBounds { offset: 12, len: 8, capacity: 16 })
    ));
    assert!(matches!(check_range(usize::MAX, 1, 16), Err(Error::OutOfBounds { .. })));

    assert_eq!(checked_elem_range::<f32>(2, 4, 32), Ok((8, 16)));
    assert!(matches!(checked_elem_range::<f32>(usize::MAX, 1, 32), Err(Error::OutOfBounds { .. })));
    assert!(matches!(checked_elem_range::<u64>(0, usize::MAX, 32), Err(Error::OutOfBounds { .. })));
}

#[cfg(all(
    target_os = "linux",
    feature = "cuda",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn linux_cuda_probes_fail_closed_cleanly_without_gpu() {
    use super::ffi::DynLib;
    use super::{Device, NvrtcCompiler};
    assert!(DynLib::open(c"libnonexistent_rx_cuda_probe.so").is_none());
    let available = Device::is_available();
    match Device::count() {
        Ok(n) => assert_eq!(available, n > 0),
        Err(e) => {
            assert!(!available);
            assert_eq!(e, Error::NoDevice);
            assert_eq!(Device::system_default().err(), Some(Error::NoDevice));
        }
    }
    assert!(matches!(
        Device::new(-1),
        Err(Error::NoDevice) | Err(Error::InvalidArgument(_))
    ));
    let _ = NvrtcCompiler::load();
}

// ---------------------------------------------------------------------------------------
// 4. SHA-256 & PTX/CUBIN content-addressed disk cache tests

fn hex32(d: [u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in d {
        use core::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[test]
fn sha256_matches_nist_fips_180_4_vectors() {
    assert_eq!(
        hex32(sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex32(sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex32(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn cache_key_distinguishes_every_input_and_framing_boundary() {
    let opts = vec!["--fmad=false".to_string(), "--ftz=true".to_string()];
    let base = PtxCacheKey::compute("kernel_a", &opts, "compute_89", (12, 4), CompiledArtifactKind::Ptx);
    assert_eq!(base.digest_hex().len(), 64);
    assert!(base.file_name().ends_with(".ptx.rxcu"));

    let diff_src = PtxCacheKey::compute("kernel_b", &opts, "compute_89", (12, 4), CompiledArtifactKind::Ptx);
    let diff_arch = PtxCacheKey::compute("kernel_a", &opts, "compute_90", (12, 4), CompiledArtifactKind::Ptx);
    let diff_ver = PtxCacheKey::compute("kernel_a", &opts, "compute_89", (12, 6), CompiledArtifactKind::Ptx);
    let diff_kind = PtxCacheKey::compute("kernel_a", &opts, "compute_89", (12, 4), CompiledArtifactKind::Cubin);
    assert!(diff_kind.file_name().ends_with(".cubin.rxcu"));

    for other in [&diff_src, &diff_arch, &diff_ver, &diff_kind] {
        assert_ne!(&base, other);
    }

    let k1 = PtxCacheKey::compute("s", &["a".into(), "bc".into()], "sm_80", (12, 0), CompiledArtifactKind::Cubin);
    let k2 = PtxCacheKey::compute("s", &["ab".into(), "c".into()], "sm_80", (12, 0), CompiledArtifactKind::Cubin);
    assert_ne!(k1, k2);
}

#[test]
fn cache_record_codec_rejects_every_corruption_mode() {
    let payload = b".version 8.4\n.target sm_89\n\0";
    let encoded = encode_entry(CompiledArtifactKind::Ptx, payload);
    assert_eq!(encoded.len(), CACHE_HEADER_BYTES + payload.len());
    assert_eq!(&encoded[..4], &CACHE_MAGIC);
    assert_eq!(u32::from_le_bytes([encoded[4], encoded[5], encoded[6], encoded[7]]), CACHE_VERSION);

    assert_eq!(decode_entry(&encoded), Ok((CompiledArtifactKind::Ptx, payload.to_vec())));
    assert!(matches!(decode_entry(&encoded[..CACHE_HEADER_BYTES - 1]), Err(Error::Format(_))));

    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 0xff;
    assert!(matches!(decode_entry(&bad_magic), Err(Error::Format(_))));

    let mut bad_ver = encoded.clone();
    bad_ver[4..8].copy_from_slice(&(CACHE_VERSION + 1).to_le_bytes());
    assert!(matches!(decode_entry(&bad_ver), Err(Error::Format(_))));

    let mut bad_kind = encoded.clone();
    bad_kind[8] = 9;
    assert!(matches!(decode_entry(&bad_kind), Err(Error::Format(_))));

    let mut bad_rsv = encoded.clone();
    bad_rsv[9] = 1;
    assert!(matches!(decode_entry(&bad_rsv), Err(Error::Format(_))));

    assert!(matches!(decode_entry(&encoded[..encoded.len() - 1]), Err(Error::Format(_))));

    let mut extra = encoded.clone();
    extra.push(0xaa);
    assert!(matches!(decode_entry(&extra), Err(Error::Format(_))));

    let mut flipped = encoded;
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    assert!(matches!(decode_entry(&flipped), Err(Error::Format(_))));
}

#[test]
fn ptx_cache_roundtrip_self_heal_and_symlink_hygiene() -> crate::Result<()> {
    let root = TmpPath::dir("rustymetal-cuda-cache", "roundtrip");
    let cache_dir = root.join("cache");
    let cache = PtxCache::open(&cache_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&cache_dir)
            .map_err(|e| Error::Io(e.to_string()))?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700, "newly created CUDA cache dir must be private 0700");
    }
    assert!(PtxCache::default_dir().is_none_or(|d| !d.as_os_str().is_empty()));

    let key = PtxCacheKey::compute(
        "extern \"C\" __global__ void noop() {}",
        &["--fmad=false".into(), "--ftz=true".into()],
        "compute_89",
        (12, 4),
        CompiledArtifactKind::Ptx,
    );
    assert_eq!(cache.get(&key)?, None);

    assert!(matches!(
        cache.put(&key, CompiledArtifactKind::Cubin, b"elf"),
        Err(Error::InvalidArgument(_))
    ));

    let ptx_bytes = b".version 8.4\n.entry noop() { ret; }\0".to_vec();
    cache.put(&key, CompiledArtifactKind::Ptx, &ptx_bytes)?;
    cache.put(&key, CompiledArtifactKind::Ptx, &ptx_bytes)?;

    assert_eq!(
        cache.get(&key)?,
        Some(CompiledArtifact {
            kind: CompiledArtifactKind::Ptx,
            bytes: ptx_bytes.clone(),
            log: String::new(),
        })
    );

    let entries: Vec<_> = fs::read_dir(&cache_dir)
        .map_err(|e| Error::Io(e.to_string()))?
        .filter_map(core::result::Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec![key.file_name()]);

    let mut compiles = 0usize;
    let from_hit = cache.load_or_compile(&key, || {
        compiles += 1;
        Ok(CompiledArtifact { kind: CompiledArtifactKind::Ptx, bytes: b"fresh".to_vec(), log: String::new() })
    })?;
    assert_eq!(compiles, 0);
    assert_eq!(from_hit.bytes, ptx_bytes);

    fs::write(cache_dir.join(key.file_name()), b"corrupt")
        .map_err(|e| Error::Io(e.to_string()))?;
    assert!(matches!(cache.get(&key), Err(Error::Format(_))));
    let healed = cache.load_or_compile(&key, || {
        compiles += 1;
        Ok(CompiledArtifact { kind: CompiledArtifactKind::Ptx, bytes: b"healed\0".to_vec(), log: String::new() })
    })?;
    assert_eq!(compiles, 1);
    assert_eq!(healed.bytes, b"healed\0");
    assert_eq!(cache.get(&key)?.map(|a| a.bytes), Some(b"healed\0".to_vec()));

    assert!(matches!(PtxCache::open(""), Err(Error::InvalidArgument(_))));

    #[cfg(unix)]
    {
        let sym_dir = root.join("sym-cache");
        symlink(&cache_dir, &sym_dir).map_err(|e| Error::Io(e.to_string()))?;
        assert!(matches!(PtxCache::open(&sym_dir), Err(Error::Io(_))));

        let key2 = PtxCacheKey::compute("other", &[], "sm_90", (12, 4), CompiledArtifactKind::Cubin);
        let target_file = root.join("outside.bin");
        fs::write(&target_file, encode_entry(CompiledArtifactKind::Cubin, b"x"))
            .map_err(|e| Error::Io(e.to_string()))?;
        symlink(&target_file, cache_dir.join(key2.file_name()))
            .map_err(|e| Error::Io(e.to_string()))?;
        assert!(matches!(cache.get(&key2), Err(Error::Io(_))));
    }

    Ok(())
}
