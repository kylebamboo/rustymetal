//! Hand-rolled Objective-C block ABI: one global, capture-free block used as the
//! deallocator of zero-copy buffers. Layout per clang's Block ABI specification.

use crate::objc::NSUInteger;
use crate::{HOSTMEM_LIVE, HostMem};
use core::ffi::c_void;
use core::sync::atomic::Ordering;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

unsafe extern "C" {
    // Provided by libSystem (libclosure). Only its address is used, as the block's isa.
    static _NSConcreteGlobalBlock: [*const c_void; 32];
}

#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
}

#[repr(C)]
pub(crate) struct GlobalBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*const GlobalBlock, *mut c_void, NSUInteger),
    descriptor: *const BlockDescriptor,
}

// SAFETY: (Sync audit) the block is an immutable static whose pointers refer to other
// statics. The runtime never mutates or frees a block flagged BLOCK_IS_GLOBAL (copy and
// release are no-ops on it), so concurrent use from any thread only reads it.
unsafe impl Sync for GlobalBlock {}

const BLOCK_IS_GLOBAL: i32 = 1 << 28;

static DESCRIPTOR: BlockDescriptor = BlockDescriptor { reserved: 0, size: size_of::<GlobalBlock>() };

/// `void (^)(void *pointer, NSUInteger length)` that unmaps an anonymous [`crate::HostMem`].
pub(crate) static HOSTMEM_UNMAP_ANON: GlobalBlock = GlobalBlock {
    isa: (&raw const _NSConcreteGlobalBlock) as *const c_void,
    flags: BLOCK_IS_GLOBAL,
    reserved: 0,
    invoke: hostmem_unmap_anon,
    descriptor: &DESCRIPTOR,
};

/// `void (^)(void *pointer, NSUInteger length)` that unmaps a file-backed [`crate::HostMem`].
pub(crate) static HOSTMEM_UNMAP: GlobalBlock = GlobalBlock {
    isa: (&raw const _NSConcreteGlobalBlock) as *const c_void,
    flags: BLOCK_IS_GLOBAL,
    reserved: 0,
    invoke: hostmem_unmap,
    descriptor: &DESCRIPTOR,
};

/// `void (^)(void *pointer, NSUInteger length)` that drops one retained `Arc<HostMem>` clone
/// registered for `pointer` when a shared no-copy buffer is released by Metal.
pub(crate) static HOSTMEM_RELEASE_SHARED: GlobalBlock = GlobalBlock {
    isa: (&raw const _NSConcreteGlobalBlock) as *const c_void,
    flags: BLOCK_IS_GLOBAL,
    reserved: 0,
    invoke: hostmem_release_shared,
    descriptor: &DESCRIPTOR,
};

fn shared_hostmem_registry() -> &'static Mutex<HashMap<usize, Vec<Arc<HostMem>>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<usize, Vec<Arc<HostMem>>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn register_shared_hostmem(ptr: *mut u8, mem: Arc<HostMem>) {
    let mut map = shared_hostmem_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.entry(ptr as usize).or_default().push(mem);
}

pub(crate) fn unregister_shared_hostmem(ptr: *mut u8) {
    let dropped = {
        let mut map = shared_hostmem_registry().lock().unwrap_or_else(|e| e.into_inner());
        let key = ptr as usize;
        let popped = map.get_mut(&key).and_then(Vec::pop);
        if map.get(&key).is_some_and(Vec::is_empty) {
            map.remove(&key);
        }
        popped
    };
    // Drop outside the registry mutex so `HostMem::drop` (`munmap`) never executes under lock.
    drop(dropped);
}

unsafe extern "C" fn hostmem_unmap(_blk: *const GlobalBlock, ptr: *mut c_void, len: NSUInteger) {
    // Metal passes back exactly the (pointer, length) of a file-backed HostMem mapping, whose
    // ownership was transferred to this block when the buffer was created.
    crate::sys::unmap_file(ptr.cast(), len);
    HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
    crate::HOSTMEM_MAPPED_LIVE.fetch_sub(1, Ordering::Relaxed);
}

unsafe extern "C" fn hostmem_unmap_anon(_blk: *const GlobalBlock, ptr: *mut c_void, len: NSUInteger) {
    // Metal passes back exactly the (pointer, length) of a HostMem::zeroed mapping, whose
    // ownership was transferred to this block when the buffer was created.
    crate::sys::unmap_anon(ptr.cast(), len);
    HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
}

unsafe extern "C" fn hostmem_release_shared(_blk: *const GlobalBlock, ptr: *mut c_void, _len: NSUInteger) {
    // Metal passes back the exact base pointer of a shared `Arc<HostMem>` registered via
    // `register_shared_hostmem`; popping and dropping one `Arc` releases the mapping once the
    // last Metal buffer and host holder are both gone.
    unregister_shared_hostmem(ptr.cast());
}
