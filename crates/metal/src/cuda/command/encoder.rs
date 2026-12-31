//! CUDA `ComputeEncoder` split out of `command.rs` to stay well under source size caps.
//!
//! Routes both ordinary and capture-mode compute dispatches through `StreamGate`, retains every
//! bound `ModuleInner`, `BufferBacking`, and `RegisteredHostMemInner` into `GraphRetained` during
//! capture (latching `non_recyclable` on every captured buffer backing), and rejects poisoned
//! buffers, indirect dispatches, and stale-generation encoders before driver entry.

use super::runtime::{BoundPipeline, CommandMode, RetainedResources, StreamInner};
use crate::cuda::buffer::Buffer;
use crate::cuda::capture_state::ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC;
use crate::cuda::compile::ComputePipeline;
use crate::cuda::ffi::check_cuda;
use crate::cuda::slot::{CommandState, MAX_SLOTS, SlotTable};
use crate::limits::assert_inline_bytes_len;
use crate::{CommandBufferStatus, Error, MTLSize, Pod};
use core::cell::{Cell, RefCell};
use core::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

/// Proof token returned only after [`ComputeEncoder::try_bind_fast_pipeline`] verifies an active
/// encoder, matching context, reflected `cuFuncGetParamInfo` ABI, and launch resource limits.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FastCheckedBind {
    _sealed: (),
}

/// Indexed-slot compute dispatch encoder mapping `[SlotArg; 32]` onto `cuLaunchKernel`.
pub struct ComputeEncoder {
    pub(super) stream: Arc<StreamInner>,
    pub(super) mode: CommandMode,
    pub(super) pipeline: RefCell<Option<BoundPipeline>>,
    pub(super) slots: RefCell<SlotTable>,
    pub(super) dynamic_smem: Cell<usize>,
    pub(super) ended: Cell<bool>,
    pub(super) state: Rc<CommandState>,
    pub(super) retained: Rc<RefCell<RetainedResources>>,
    pub(super) _not_send_sync: PhantomData<*mut ()>,
}

impl core::fmt::Debug for ComputeEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ComputeEncoder").field("ended", &self.ended.get()).finish()
    }
}

impl Drop for ComputeEncoder {
    fn drop(&mut self) {
        self.end_encoding();
    }
}

impl ComputeEncoder {
    fn is_active(&self) -> bool {
        !self.ended.get() && self.state.encoding_open()
    }

    fn latch_error(&self, msg: String) {
        if matches!(self.mode, CommandMode::Capture { .. }) {
            self.stream.latch_capture_failed();
        }
        self.state.latch_error(msg);
    }

    fn retain_buffer_for_mode(&self, buf: &Buffer) -> bool {
        let backing = buf.backing_arc();
        match self.mode {
            CommandMode::Ordinary { .. } => {
                self.retained.borrow_mut().buffers.push(backing);
                true
            }
            CommandMode::Capture { .. } => {
                // Permanently exclude captured buffer addresses from POOL / PREFILL_SCRATCH reuse.
                buf.mark_non_recyclable();
                if let Err(e) = self.stream.retain_capture_buffer(backing) {
                    self.latch_error(e.to_string());
                    return false;
                }
                true
            }
        }
    }

    /// Checked Fast pipeline bind validating active/non-errored encoder state, capture token (if
    /// capturing), context identity, reflected `(offset, size)` parameter layout
    /// (`cuFuncGetParamInfo`), and launch geometry/shared-memory limits BEFORE mutating encoder
    /// state or retaining the module.
    pub fn try_bind_fast_pipeline(
        &self,
        p: &ComputePipeline,
        expected_param_layout: &[(usize, usize)],
        groups: MTLSize,
        threads_per_group: MTLSize,
        dynamic_smem: usize,
    ) -> crate::Result<FastCheckedBind> {
        if !self.is_active() || self.state.status() == CommandBufferStatus::Error {
            return Err(Error::InvalidArgument(
                "CUDA Fast checked bind refused: compute encoder is inactive, ended, or errored"
                    .into(),
            ));
        }
        if let CommandMode::Capture { token } = self.mode {
            self.stream.gate.verify_capture_token(token)?;
        }
        if !Arc::ptr_eq(&self.stream.device, p.device_arc()) {
            return Err(Error::InvalidArgument(
                "CUDA Fast checked bind refused: pipeline belongs to a different CUDA context".into(),
            ));
        }
        let param_sizes = p.param_sizes_arc().ok_or_else(|| {
            Error::Unsupported(
                "CUDA driver lacks cuFuncGetParamInfo; refusing unchecked Fast bind".into(),
            )
        })?;
        let param_layout = p.param_layout_arc().ok_or_else(|| {
            Error::Unsupported(
                "CUDA driver lacks cuFuncGetParamInfo; refusing unchecked Fast bind".into(),
            )
        })?;
        if param_layout.as_ref() != expected_param_layout {
            return Err(Error::InvalidArgument(format!(
                "CUDA Fast parameter layout mismatch: reflected {:?} != expected {:?}",
                param_layout.as_ref(),
                expected_param_layout
            )));
        }
        let props = &self.stream.device.props;
        let to_u32 = |v: usize, label: &str| -> crate::Result<u32> {
            u32::try_from(v)
                .map_err(|_| Error::InvalidArgument(format!("CUDA {label} {v} exceeds u32::MAX")))
        };
        let (gx, gy, gz) = (
            to_u32(groups.width, "grid.x")?,
            to_u32(groups.height, "grid.y")?,
            to_u32(groups.depth, "grid.z")?,
        );
        let (bx, by, bz) = (
            to_u32(threads_per_group.width, "block.x")?,
            to_u32(threads_per_group.height, "block.y")?,
            to_u32(threads_per_group.depth, "block.z")?,
        );
        if gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0 {
            return Err(Error::InvalidArgument("CUDA Fast launch geometry must be non-zero".into()));
        }
        let gl = props.max_grid_dim;
        if gx > gl.x || gy > gl.y || gz > gl.z {
            return Err(Error::Unsupported(format!("CUDA grid ({gx}, {gy}, {gz}) exceeds {gl:?}")));
        }
        let bl = props.max_block_dim;
        let threads =
            (bx as usize).checked_mul(by as usize).and_then(|n| n.checked_mul(bz as usize));
        if bx > bl.x
            || by > bl.y
            || bz > bl.z
            || threads.is_none_or(|n| n > p.max_total_threads_per_threadgroup())
        {
            return Err(Error::Unsupported(format!(
                "CUDA block ({bx}, {by}, {bz}) exceeds pipeline/device limit"
            )));
        }
        // Clamp to `max_shared_mem_per_block` matching `launch_threadgroups_checked` until
        // `cuFuncSetAttribute` opt-in shared memory is wired end-to-end.
        let smem_limit = props.max_shared_mem_per_block.max(0) as usize;
        if p.static_threadgroup_memory_length()
            .checked_add(dynamic_smem)
            .is_none_or(|n| n > smem_limit)
        {
            return Err(Error::Unsupported(format!(
                "CUDA Fast shared memory exceeds device limit ({smem_limit} B)"
            )));
        }
        let module = p.module_arc();
        match self.mode {
            CommandMode::Ordinary { .. } => {
                self.retained.borrow_mut().modules.push(Arc::clone(&module));
            }
            CommandMode::Capture { .. } => {
                self.stream.retain_capture_module(Arc::clone(&module))?;
            }
        }
        self.slots.borrow_mut().clear();
        self.dynamic_smem.set(dynamic_smem);
        *self.pipeline.borrow_mut() = Some(BoundPipeline {
            func: p.raw_func(),
            _module: module,
            param_sizes: Some(param_sizes),
            max_threads: p.max_total_threads_per_threadgroup(),
            static_smem: p.static_threadgroup_memory_length(),
        });
        Ok(FastCheckedBind { _sealed: () })
    }

    pub fn set_pipeline(&self, p: &ComputePipeline) {
        self.dynamic_smem.set(0);
        self.slots.borrow_mut().clear();
        if !self.is_active() {
            return;
        }
        let module = p.module_arc();
        match self.mode {
            CommandMode::Ordinary { .. } => {
                self.retained.borrow_mut().modules.push(Arc::clone(&module));
            }
            CommandMode::Capture { .. } => {
                if let Err(e) = self.stream.retain_capture_module(Arc::clone(&module)) {
                    self.latch_error(e.to_string());
                    return;
                }
            }
        }
        *self.pipeline.borrow_mut() = Some(BoundPipeline {
            func: p.raw_func(),
            _module: module,
            param_sizes: p.param_sizes_arc(),
            max_threads: p.max_total_threads_per_threadgroup(),
            static_smem: p.static_threadgroup_memory_length(),
        });
    }

    pub fn set_buffer(&self, index: usize, buf: &Buffer, offset: usize) {
        assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
        assert!(offset <= buf.len(), "CUDA buffer offset {offset} exceeds buffer len {}", buf.len());
        if !self.is_active() {
            return;
        }
        let base_addr = match buf.checked_gpu_address() {
            Ok(a) => a,
            Err(e) => {
                self.latch_error(e.to_string());
                return;
            }
        };
        let Some(addr) = base_addr.checked_add(offset as u64) else {
            self.latch_error(format!(
                "CUDA buffer address overflow: {base_addr:#x} + {offset}"
            ));
            return;
        };
        if !self.retain_buffer_for_mode(buf) {
            return;
        }
        if let Err(e) = self.slots.borrow_mut().set_buffer_addr(index, addr) {
            self.latch_error(e.to_string());
        }
    }

    /// Retain `buf` on the parent command buffer or active graph capture (`CUdeviceptr` is
    /// already context-resident; in capture mode also latches `non_recyclable`).
    pub fn use_resource(&self, buf: &Buffer, _write: bool) {
        if !self.is_active() {
            return;
        }
        if let Err(e) = buf.checked_gpu_address() {
            self.latch_error(e.to_string());
            return;
        }
        let _ = self.retain_buffer_for_mode(buf);
    }

    pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
        assert_inline_bytes_len(bytes.len());
        assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
        if !self.is_active() {
            return;
        }
        if let Err(e) = self.slots.borrow_mut().set_bytes(index, bytes) {
            self.latch_error(e.to_string());
        }
    }

    pub fn set_value<T: Pod>(&self, index: usize, value: T) {
        assert!(index < MAX_SLOTS, "CUDA slot index {index} >= {MAX_SLOTS}");
        if !self.is_active() {
            return;
        }
        if let Err(e) = self.slots.borrow_mut().set_value(index, value) {
            self.latch_error(e.to_string());
        }
    }

    pub fn set_threadgroup_memory_length(&self, _index: usize, len: usize) {
        if self.is_active() {
            self.dynamic_smem.set(len);
        }
    }

    fn launch_threadgroups_checked(
        &self,
        groups: MTLSize,
        threads_per_group: MTLSize,
    ) -> core::result::Result<(), String> {
        if groups.width == 0
            || groups.height == 0
            || groups.depth == 0
            || threads_per_group.width == 0
            || threads_per_group.height == 0
            || threads_per_group.depth == 0
        {
            return Ok(());
        }
        let pipe_ref = self.pipeline.borrow();
        let Some(bound) = pipe_ref.as_ref() else {
            return Err("CUDA dispatch with no pipeline bound".into());
        };
        let Some(expected_sizes) = bound.param_sizes.as_deref() else {
            return Err(
                "CUDA driver lacks cuFuncGetParamInfo; refusing unchecked kernel launch".into(),
            );
        };
        let to_u32 = |v: usize, label: &str| -> core::result::Result<u32, String> {
            u32::try_from(v).map_err(|_| {
                Error::InvalidArgument(format!("CUDA {label} {v} exceeds u32::MAX")).to_string()
            })
        };
        let gx = to_u32(groups.width, "grid.x")?;
        let gy = to_u32(groups.height, "grid.y")?;
        let gz = to_u32(groups.depth, "grid.z")?;
        let bx = to_u32(threads_per_group.width, "block.x")?;
        let by = to_u32(threads_per_group.height, "block.y")?;
        let bz = to_u32(threads_per_group.depth, "block.z")?;
        let smem = to_u32(self.dynamic_smem.get(), "shared_mem_bytes")?;
        let props = &self.stream.device.props;
        let limit = props.max_grid_dim;
        if gx > limit.x || gy > limit.y || gz > limit.z {
            return Err(format!("CUDA grid ({gx}, {gy}, {gz}) exceeds {limit:?}"));
        }
        let limit = props.max_block_dim;
        let threads =
            (bx as usize).checked_mul(by as usize).and_then(|n| n.checked_mul(bz as usize));
        if bx > limit.x
            || by > limit.y
            || bz > limit.z
            || threads.is_none_or(|n| n > bound.max_threads)
        {
            return Err(format!("CUDA block ({bx}, {by}, {bz}) exceeds the pipeline/device limit"));
        }
        let shared_limit = props.max_shared_mem_per_block.max(0) as usize;
        if bound.static_smem.checked_add(smem as usize).is_none_or(|n| n > shared_limit) {
            return Err(format!(
                "CUDA shared memory exceeds the device limit of {shared_limit} bytes"
            ));
        }

        // Gate driver entry strictly through StreamGate (ordinary permit with generation check,
        // or verified capture token on the capture thread).
        let _ordinary_permit = match self.mode {
            CommandMode::Ordinary { generation } => {
                Some(self.stream.gate.try_acquire_ordinary_checked(generation).map_err(|e| e.to_string())?)
            }
            CommandMode::Capture { token } => {
                self.stream.gate.verify_capture_token(token).map_err(|e| e.to_string())?;
                None
            }
        };

        self.stream.device.make_current().map_err(|e| e.to_string())?;
        let mut slots = self.slots.borrow_mut();
        let mut params_buf = [core::ptr::null_mut(); MAX_SLOTS];
        let param_count = slots
            .build_kernel_params_checked_into(expected_sizes, &mut params_buf)
            .map_err(|e| e.to_string())?;
        let params_ptr =
            if param_count == 0 { core::ptr::null_mut() } else { params_buf.as_mut_ptr() };
        // SAFETY: Context is current; `StreamGate` holds either an ordinary permit or the active
        // capture reservation; `bound.func` and `self.stream.stream` are live; `params` matches
        // `cuFuncGetParamInfo` exact widths and points into `slots`.
        let rc = unsafe {
            (self.stream.device.api.cu_launch_kernel)(
                bound.func,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                smem,
                self.stream.stream,
                params_ptr,
                core::ptr::null_mut(),
            )
        };
        check_cuda(rc, "cuLaunchKernel").map_err(|e| e.to_string())
    }

    pub fn dispatch_threadgroups(&self, groups: MTLSize, threads_per_group: MTLSize) {
        self.state.guard_dispatch(
            self.ended.get(),
            "CUDA dispatch called after end_encoding",
            || self.launch_threadgroups_checked(groups, threads_per_group),
        );
        if matches!(self.mode, CommandMode::Capture { .. })
            && self.state.status() == CommandBufferStatus::Error
        {
            self.stream.latch_capture_failed();
        }
    }

    pub fn dispatch_threadgroups_indirect(
        &self,
        indirect: &Buffer,
        indirect_offset: usize,
        threads_per_group: MTLSize,
    ) {
        assert!(
            indirect_offset.is_multiple_of(4)
                && indirect_offset.checked_add(12).is_some_and(|end| end <= indirect.len()),
            "indirect dispatch offset {indirect_offset} out of bounds or unaligned for buffer len {}",
            indirect.len()
        );
        self.state.guard_dispatch(
            self.ended.get(),
            "CUDA indirect dispatch called after end_encoding",
            || {
                let generation = match self.mode {
                    CommandMode::Capture { .. } => {
                        return Err(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into());
                    }
                    CommandMode::Ordinary { generation } => generation,
                };
                indirect.checked_gpu_address().map_err(|e| e.to_string())?;
                let _permit = self
                    .stream
                    .gate
                    .try_acquire_ordinary_checked(generation)
                    .map_err(|e| e.to_string())?;
                self.stream.device.make_current().map_err(|e| e.to_string())?;
                self.retained.borrow_mut().buffers.push(indirect.backing_arc());
                // SAFETY: `self.stream.stream` is a live non-capturing `CUstream` under `_permit`.
                let rc =
                    unsafe { (self.stream.device.api.cu_stream_synchronize)(self.stream.stream) };
                check_cuda(rc, "cuStreamSynchronize").map_err(|e| e.to_string())?;
                drop(_permit);
                let mut dims = [0u32; 3];
                indirect.read(indirect_offset / 4, &mut dims).map_err(|e| e.to_string())?;
                self.launch_threadgroups_checked(
                    MTLSize::new(dims[0] as usize, dims[1] as usize, dims[2] as usize),
                    threads_per_group,
                )
            },
        );
        if matches!(self.mode, CommandMode::Capture { .. })
            && self.state.status() == CommandBufferStatus::Error
        {
            self.stream.latch_capture_failed();
        }
    }

    /// No-op on a single in-order `CUstream` (dispatches are strictly serialized by CUDA).
    pub fn memory_barrier_buffers(&self) {}

    pub fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        let groups = MTLSize::new(
            threads.width.div_ceil(threads_per_group.width.max(1)),
            threads.height.div_ceil(threads_per_group.height.max(1)),
            threads.depth.div_ceil(threads_per_group.depth.max(1)),
        );
        self.dispatch_threadgroups(groups, threads_per_group);
    }

    pub fn end_encoding(&self) {
        if !self.ended.replace(true) {
            self.slots.borrow_mut().clear();
            *self.pipeline.borrow_mut() = None;
            self.dynamic_smem.set(0);
        }
    }
}
