//! Lazy arrays: ops build a graph; `eval` materialises it on the GPU or CPU stream.
//!
//! Devices are explicit: constructors take a [`Device`], ops run on the device of their
//! inputs (which must agree), and [`Array::on`] moves a value to another stream without
//! copying (unified memory). There is no hidden default-device state.

use crate::alloc::Storage;
use crate::layout::*;
use kernels::metal::{Error, HostMem, Result};
pub use reference::attention::Mask as AttnMask;
pub use reference::dtype::Dtype;
use reference::elementwise::BinaryOp;
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

mod elementwise;
mod index;
pub use layers::{ExecMode, MatmulImpl};
mod layers;
pub(crate) use layers::{FAST_GEMMA4_NORM_MAX_ROWS, FAST_NORM_PAIR_MAX_ROWS};
mod prim;
pub(crate) use prim::{Prim, ReduceOp};
pub(crate) use crate::layout::{row_of, validate_shape};
mod quant;
mod reduce;
mod views;

/// Where a node's primitive runs. Both streams read/write the same unified-memory buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    /// Metal kernels.
    Gpu,
    /// `reference` crate: the spec, executed directly. Bit-identical to `Gpu` by contract.
    Cpu,
}

pub(crate) enum State {
    Pending { prim: Prim, inputs: Vec<Array> },
    Ready(Arc<Storage>),
}

/// Graph node. Everything except `state` is immutable after construction; `state` moves
/// once from `Pending` to `Ready` when the node is evaluated.
pub(crate) struct Node {
    pub(super) dtype: Dtype,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<isize>,
    pub(super) offset: usize,
    pub(super) device: Device,
    state: Mutex<State>,
    /// For `Prim::View` nodes: which view op made it (what autodiff needs to invert it).
    view_kind: Option<ViewKind>,
    pub(crate) train_trace: Option<Arc<train_trace::Tag>>,
}

/// The view op behind a `Prim::View` node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ViewKind {
    Transpose(Vec<usize>),
    Broadcast,
    Reshape,
    Slice { axis: usize, start: usize },
    Device,
    FastBytes,
}

pub(crate) mod train_trace;

impl Node {
    /// State transitions are single assignments, so a poisoned lock (a panic elsewhere
    /// while held) still guards a consistent value: recover it instead of propagating.
    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

static LIVE_NODES: AtomicIsize = AtomicIsize::new(0);
static ARRAY_FROM_CALLS: AtomicU64 = AtomicU64::new(0);

/// Number of graph nodes alive (leak checks).
pub fn live_nodes() -> isize {
    LIVE_NODES.load(Ordering::Relaxed)
}

impl Drop for Node {
    fn drop(&mut self) {
        LIVE_NODES.fetch_sub(1, Ordering::Relaxed);
        // Drop long input chains iteratively to avoid deep recursion.
        let take = |n: &mut Node| match std::mem::replace(
            n.state.get_mut().unwrap_or_else(|e| e.into_inner()),
            State::Pending { prim: Prim::View, inputs: vec![] },
        ) {
            State::Pending { inputs, .. } => inputs,
            State::Ready(_) => vec![],
        };
        let mut stack = take(self);
        while let Some(a) = stack.pop() {
            if let Ok(mut node) = Arc::try_unwrap(a.0) {
                stack.extend(take(&mut node));
            }
        }
    }
}

/// A lazily evaluated n-dimensional array of f32, f16 or bf16. Every op computes in f32
/// ("widen, compute, round"; see docs/FP_CONTRACT.md) and stores in the array's dtype.
#[derive(Clone)]
pub struct Array(pub(crate) Arc<Node>);

/// The identities of some arrays' nodes, in order, for checking later that the same arrays are
/// still in place. Holds a `Weak` per node rather than its bare address: the `Weak` keeps the
/// address from being handed to a new node (an address key would match a replacement allocated
/// where a dropped array was) and does not keep the node's storage alive.
#[derive(Clone)]
pub(crate) struct NodeIds(Vec<Weak<Node>>);

impl NodeIds {
    pub(crate) fn of<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> NodeIds {
        NodeIds(arrays.into_iter().map(|a| Arc::downgrade(&a.0)).collect())
    }
}

impl PartialEq for NodeIds {
    fn eq(&self, other: &NodeIds) -> bool {
        self.0.len() == other.0.len() && self.0.iter().zip(&other.0).all(|(a, b)| Weak::ptr_eq(a, b))
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array({:?}, {:?}, {:?})", self.dtype(), self.shape(), self.device())
    }
}

pub(crate) fn invalid(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

/// Operator sugar (`&a + &b`, `.sum(-1)`, ...) cannot return `Result`; on invalid input it
/// panics with the error from the corresponding `try_*` method, like std's operators do.
pub(crate) fn or_panic<T>(r: Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
thread_local! {
    static LOCAL_ARRAY_FROM_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn record_from_call() {
    ARRAY_FROM_CALLS.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    LOCAL_ARRAY_FROM_CALLS.with(|c| c.set(c.get() + 1));
}

impl Array {
    fn new(dtype: Dtype, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, state: State) -> Result<Array> {
        if shape.len() > kernels::MAX_DIMS {
            return Err(invalid(format!("rank {} exceeds the maximum of {}", shape.len(), kernels::MAX_DIMS)));
        }
        validate_shape(&shape)?;
        // every view op yields strides >= 0 (broadcast: 0); kernels and `extent` rely on it
        if strides.len() != shape.len() || strides.iter().any(|&st| st < 0) {
            return Err(Error::Internal(format!("strides {strides:?} for shape {shape:?}: negative or mismatched")));
        }
        LIVE_NODES.fetch_add(1, Ordering::Relaxed);
        let train_trace = matches!(state, State::Pending { .. }).then(train_trace::current).flatten();
        Ok(Array(Arc::new(Node { dtype, shape, strides, offset, device, state: Mutex::new(state), view_kind: None, train_trace })))
    }

    /// Contiguous pending result of `prim` with `dtype`, on `device`.
    pub(crate) fn op(prim: Prim, dtype: Dtype, shape: Vec<usize>, device: Device, inputs: Vec<Array>) -> Result<Array> {
        // an op allocates its output: reject a size no buffer can hold now, not at eval
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(validate_shape(&shape)?.saturating_mul(dtype.size())))?;
        let strides = row_major_strides(&shape);
        Array::new(dtype, shape, strides, 0, device, State::Pending { prim, inputs })
    }

    /// The single constructor for every view (transpose, broadcast, reshape, slice, `on`).
    /// Central rule: a view with zero elements keeps the source offset, so no view can ever
    /// point past its storage (empty arrays get minimal storage).
    pub(super) fn view(&self, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, kind: ViewKind) -> Result<Array> {
        let offset = if shape.contains(&0) { self.offset() } else { offset };
        let a = Array::new(self.dtype(), shape, strides, offset, device, State::Pending { prim: Prim::View, inputs: vec![self.clone()] })?;
        // fresh node: no other reference exists yet
        let mut a = a;
        if let Some(n) = Arc::get_mut(&mut a.0) {
            n.view_kind = Some(kind);
        }
        Ok(a)
    }

    /// Share the attention input's layout once the newly sealed MLA pages are ready.
    pub(crate) fn with_mla_seal(&self, seal: &Array) -> Result<Array> {
        Array::new(
            self.dtype(), self.shape().to_vec(), self.strides().to_vec(), self.offset(), self.device(),
            State::Pending { prim: Prim::MlaDyadicReady, inputs: vec![self.clone(), seal.clone()] },
        )
    }

    /// Typed byte-offset view into a packed multi-dtype `ExecMode::Fast` output buffer (e.g.
    /// `Prim::FastGemma4PostAttnNorms`'s `F32` `r_in` sub-buffer or `Prim::FastMoeRouteSoftmax`'s
    /// `U32` `idx` sub-buffer).
    pub(crate) fn fast_bytes_view(&self, dtype: Dtype, shape: Vec<usize>, offset: usize) -> Result<Array> {
        let strides = row_major_strides(&shape);
        let mut a = Array::new(dtype, shape, strides, offset, self.device(), State::Pending { prim: Prim::View, inputs: vec![self.clone()] })?;
        if let Some(n) = Arc::get_mut(&mut a.0) {
            n.view_kind = Some(ViewKind::FastBytes);
        }
        Ok(a)
    }

    /// The primitive and inputs of a not-yet-evaluated node (autodiff walks these).
    pub(crate) fn pending(&self) -> Option<(Prim, Vec<Array>)> {
        match &*self.0.state() {
            State::Pending { prim, inputs } => Some((*prim, inputs.clone())),
            State::Ready(_) => None,
        }
    }

    /// Handles to this node (fusion uses it to see holders the graph does not account for).
    pub(crate) fn ref_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub(crate) fn view_kind(&self) -> Option<&ViewKind> {
        self.0.view_kind.as_ref()
    }

    // ---- construction -----------------------------------------------------------------

    /// Copy f32 `data` into a new row-major f32 array of `shape` on `device`.
    pub fn from_slice(data: &[f32], shape: &[usize], device: Device) -> Result<Array> {
        kernels::metal::check_capture_no_alloc()?;
        record_from_call();
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 4)?;
        s.write(0, data)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Copy raw 16-bit element bits into a new row-major f16 or bf16 array.
    pub fn from_bits16(data: &[u16], shape: &[usize], dtype: Dtype, device: Device) -> Result<Array> {
        kernels::metal::check_capture_no_alloc()?;
        record_from_call();
        if dtype.size() != 2 {
            return Err(invalid(format!("from_bits16 needs a 16-bit dtype, got {dtype:?}")));
        }
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 2)?;
        s.write(0, data)?;
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Copy u32 `data` (indices) into a new row-major `U32` array.
    pub fn from_indices(data: &[u32], shape: &[usize], device: Device) -> Result<Array> {
        kernels::metal::check_capture_no_alloc()?;
        record_from_call();
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 4)?;
        s.write(0, data)?;
        Array::new(Dtype::U32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Zero-copy array over page-aligned host memory (row-major f32).
    pub fn from_host_mem(mem: HostMem, shape: &[usize], device: Device) -> Result<Array> {
        kernels::metal::check_capture_no_alloc()?;
        record_from_call();
        if mem.len() / 4 < validate_shape(shape)? {
            return Err(invalid(format!("host memory ({} bytes) too small for {shape:?}", mem.len())));
        }
        let s = Storage::from_host_mem(mem)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Monotonic count of `Array::from_{slice,bits16,indices,host_mem}` invocations.
    pub fn total_from_calls() -> u64 {
        ARRAY_FROM_CALLS.load(Ordering::Relaxed)
    }

    /// Per-thread twin of [`Self::total_from_calls`] for parallel unit tests.
    #[cfg(test)]
    pub(crate) fn local_from_calls() -> u64 {
        LOCAL_ARRAY_FROM_CALLS.with(std::cell::Cell::get)
    }

    /// Row-major array of `dtype` over shared `storage`, starting at element `offset`
    /// (several arrays may share one storage, e.g. every tensor of a mapped file).
    pub(crate) fn from_storage(storage: Arc<Storage>, dtype: Dtype, shape: &[usize], offset: usize, device: Device) -> Result<Array> {
        let n = validate_shape(shape)?;
        let cap = storage.buffer().len() / dtype.size();
        if offset.checked_add(n).is_none_or(|end| end > cap) {
            return Err(Error::Internal(format!("tensor [{offset}, +{n}) beyond storage of {cap} elements")));
        }
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), offset, device, State::Ready(storage))
    }

    /// Pointer identity of this array's evaluated `Storage` (if `State::Ready`), for ring-slot tests.
    #[allow(dead_code)]
    pub(crate) fn ready_storage_id(&self) -> Option<usize> {
        match &*self.0.state() {
            State::Ready(s) => Some(Arc::as_ptr(s) as usize),
            State::Pending { .. } => None,
        }
    }

    /// Construct a row-major `Array` directly over a `MetalUmaTableChannel` [`UnpooledArrayStorage`] slot.
    #[allow(dead_code)]
    pub(crate) fn from_unpooled_ring_storage(
        storage: Arc<UnpooledArrayStorage>,
        dtype: Dtype,
        shape: &[usize],
        device: Device,
    ) -> Result<Array> {
        Array::from_storage(Arc::clone(&storage.0), dtype, shape, 0, device)
    }

    /// Rebuild a view of an evaluated buffer using layout metadata from that buffer.
    pub(crate) fn from_storage_view(
        storage: Arc<Storage>, dtype: Dtype, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device,
    ) -> Result<Array> {
        let cap = storage.buffer().len() / dtype.size();
        let a = Array::new(dtype, shape, strides, offset, device, State::Ready(storage))?;
        if crate::layout::extent(a.shape(), a.strides(), a.offset()) > cap {
            return Err(Error::Internal("tensor view exceeds storage".into()));
        }
        Ok(a)
    }

    /// 0-d array.
    pub fn scalar(x: f32, device: Device) -> Result<Array> {
        Array::from_slice(&[x], &[], device)
    }

    // ---- metadata -----------------------------------------------------------------------

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn strides(&self) -> &[isize] {
        &self.0.strides
    }
    pub fn offset(&self) -> usize {
        self.0.offset
    }
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }
    pub fn size(&self) -> usize {
        numel(&self.0.shape)
    }
    pub fn dtype(&self) -> Dtype {
        self.0.dtype
    }
    pub fn device(&self) -> Device {
        self.0.device
    }
    pub fn is_row_major(&self) -> bool {
        is_row_major(&self.0.shape, &self.0.strides)
    }
    pub fn is_evaluated(&self) -> bool {
        matches!(*self.0.state(), State::Ready(_))
    }

    // ---- device ---------------------------------------------------------------------------

    /// The same values, with subsequent ops on `device` (no copy: unified memory).
    pub fn on(&self, device: Device) -> Array {
        if device == self.device() {
            return self.clone();
        }
        // Same shape/strides as an existing node: cannot fail validation.
        or_panic(self.view(self.shape().to_vec(), self.strides().to_vec(), self.offset(), device, ViewKind::Device))
    }

    // ---- evaluation ---------------------------------------------------------------------------

    pub fn eval(&self) -> Result<()> {
        crate::eval::eval(&[self])
    }

    /// Evaluate and return the raw stored bits in logical row-major order
    /// (f16/bf16 bits zero-extended to u32).
    pub fn to_bits(&self) -> Result<Vec<u32>> {
        self.eval()?;
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        // read only the addressed window: the storage may be a whole mapped weight file
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(self.dtype(), lo, hi)?, lo);
        Ok((0..self.size()).map(|i| data[strided_offset(i, self.shape(), self.strides(), self.offset())]).collect())
    }

    /// Evaluate and copy the values as `f32` (exact widening for `f16`/`bf16`) into `out`,
    /// reading contiguous row-major `f32`/`f16`/`bf16` unified memory directly without
    /// per-element strided index division or intermediate `Vec<u32>` allocations.
    pub fn read_f32_into(&self, out: &mut Vec<f32>) -> Result<()> {
        let mut scratch = Vec::new();
        self.read_f32_with_scratch(out, &mut scratch)
    }

    /// Zero-allocation variant of [`Self::read_f32_into`] that reuses caller-owned `raw_u16`
    /// scratch when widening contiguous `f16`/`bf16` unified memory into `out`.
    pub fn read_f32_with_scratch(&self, out: &mut Vec<f32>, raw_u16: &mut Vec<u16>) -> Result<()> {
        self.eval()?;
        let n = self.size();
        if n == 0 {
            out.clear();
            return Ok(());
        }
        let dt = self.dtype();
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        if self.is_row_major() {
            let off = self.offset();
            match dt {
                Dtype::F32 => {
                    out.resize(n, 0.0);
                    storage.buffer().read(off, &mut out[..n])?;
                    return Ok(());
                }
                Dtype::F16 | Dtype::BF16 => {
                    raw_u16.resize(n, 0);
                    storage.buffer().read(off, &mut raw_u16[..n])?;
                    out.clear();
                    out.reserve(n);
                    out.extend(raw_u16[..n].iter().map(|&b| dt.load(u32::from(b))));
                    return Ok(());
                }
                Dtype::U32 => {}
            }
        }
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(dt, lo, hi)?, lo);
        out.clear();
        out.reserve(n);
        out.extend((0..n).map(|i| dt.load(data[strided_offset(i, self.shape(), self.strides(), self.offset())])));
        Ok(())
    }

    /// Read only the `f32`-widened elements at `indices` (each `< self.size()`) into `out` as
    /// `(index, value)` pairs without copying the rest of the array (O(`indices.len()`)).
    pub fn read_f32_sparse_into(&self, indices: &[u32], out: &mut Vec<(u32, f32)>) -> Result<()> {
        self.eval()?;
        let n = self.size();
        out.clear();
        out.reserve(indices.len());
        if indices.is_empty() {
            return Ok(());
        }
        let dt = self.dtype();
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        let canon_nan = dt != Dtype::F32;
        if self.is_row_major() {
            let off = self.offset();
            match dt {
                Dtype::F32 => {
                    let mut v = [0.0f32; 1];
                    for &id in indices {
                        let i = id as usize;
                        if i >= n {
                            return Err(Error::InvalidArgument(format!("sparse index {i} >= {n}")));
                        }
                        storage.buffer().read(off + i, &mut v)?;
                        out.push((id, v[0]));
                    }
                    return Ok(());
                }
                Dtype::F16 | Dtype::BF16 => {
                    let mut raw = [0u16; 1];
                    for &id in indices {
                        let i = id as usize;
                        if i >= n {
                            return Err(Error::InvalidArgument(format!("sparse index {i} >= {n}")));
                        }
                        storage.buffer().read(off + i, &mut raw)?;
                        let mut val = dt.load(u32::from(raw[0]));
                        if canon_nan && val.is_nan() {
                            val = f32::from_bits(Dtype::F32.store(val));
                        }
                        out.push((id, val));
                    }
                    return Ok(());
                }
                Dtype::U32 => {}
            }
        }
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(dt, lo, hi)?, lo);
        for &id in indices {
            let i = id as usize;
            if i >= n {
                return Err(Error::InvalidArgument(format!("sparse index {i} >= {n}")));
            }
            let mut val = dt.load(data[strided_offset(i, self.shape(), self.strides(), self.offset())]);
            if canon_nan && val.is_nan() {
                val = f32::from_bits(Dtype::F32.store(val));
            }
            out.push((id, val));
        }
        Ok(())
    }

    /// Evaluate and return the values as f32 (exact widening for f16/bf16).
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.size());
        self.read_f32_into(&mut out)?;
        Ok(out)
    }

    pub(crate) fn storage(&self) -> Option<Arc<Storage>> {
        match &*self.0.state() {
            State::Ready(s) => Some(s.clone()),
            State::Pending { .. } => None,
        }
    }

    /// `true` when this array is a view of a mapped weight-file window (zero-copy from the
    /// file: `Storage::is_mapped_file`). Unwraps pending `Prim::View` nodes, so a slice or
    /// strided view of a mapped tensor reports `true`; any other pending op (a copy, cast or
    /// arithmetic) owns its storage and reports `false`.
    pub fn is_mapped_weight(&self) -> bool {
        let mut cur = self.clone();
        while let Some((Prim::View, mut inputs)) = cur.pending() {
            if inputs.len() != 1 {
                return false;
            }
            cur = inputs.remove(0);
        }
        cur.storage().is_some_and(|s| s.is_mapped_file())
    }

    /// `true` when this array views strictly read-only weight backing (`Storage::is_immutable_backing`),
    /// either a mapped file window or a shared read-only host weight image.
    pub(crate) fn is_immutable_weight(&self) -> bool {
        let mut cur = self.clone();
        while let Some((Prim::View, mut inputs)) = cur.pending() {
            if inputs.len() != 1 {
                return false;
            }
            cur = inputs.remove(0);
        }
        cur.storage().is_some_and(|s| s.is_immutable_backing())
    }

    /// True when another `Array` (e.g. a RadixPrefixCache CoW snapshot) shares this node or its
    /// backing `Storage`, so `Prim::WriteSlice` cannot donate in place.
    pub(crate) fn is_shared_storage(&self) -> bool {
        self.is_shared_beyond(1)
    }

    /// True when more than `max_node_refs` handles reference this node or more than one handle
    /// references its backing `Storage` (used where `KvGraphUndo` temporarily holds a second
    /// `Arc<Node>` for an otherwise private cache).
    pub(crate) fn is_shared_beyond(&self, max_node_refs: usize) -> bool {
        if Arc::strong_count(&self.0) > max_node_refs {
            return true;
        }
        match &*self.0.state() {
            State::Ready(s) => Arc::strong_count(s) > 1 || s.is_immutable_backing(),
            State::Pending { .. } => false,
        }
    }

    pub(crate) fn ptr_id(&self) -> *const Node {
        Arc::as_ptr(&self.0)
    }
}

macro_rules! binop_trait {
    ($tr:ident, $m:ident, $op:expr) => {
        /// # Panics
        /// If the shapes do not broadcast, or the inputs differ in device or dtype.
        impl std::ops::$tr<&Array> for &Array {
            type Output = Array;
            fn $m(self, rhs: &Array) -> Array {
                self.binary(rhs, $op)
            }
        }
        /// # Panics
        /// If the shapes do not broadcast, or the inputs differ in device or dtype.
        impl std::ops::$tr<Array> for Array {
            type Output = Array;
            fn $m(self, rhs: Array) -> Array {
                self.binary(&rhs, $op)
            }
        }
    };
}
binop_trait!(Add, add, BinaryOp::Add);
binop_trait!(Sub, sub, BinaryOp::Sub);
binop_trait!(Mul, mul, BinaryOp::Mul);
binop_trait!(Div, div, BinaryOp::Div);

/// Crate-private wrapper around an `Unpooled` `StorageModeShared` [`Storage`] implementing
/// [`crate::ple_ring::RingStorageBacking`] through `array`'s existing `array -> alloc` seam.
#[allow(dead_code)]
pub(crate) struct UnpooledArrayStorage(pub(crate) Arc<Storage>);

#[allow(dead_code)]
impl UnpooledArrayStorage {
    pub(crate) fn alloc_unpooled(bytes: usize) -> Result<Self> {
        Ok(Self(Arc::new(Storage::alloc_unpooled(bytes)?)))
    }

    pub(crate) fn storage_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(crate) fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.0.read_bytes(offset, len)
    }
}

impl crate::ple_ring::RingStorageBacking for UnpooledArrayStorage {
    fn byte_len(&self) -> usize {
        self.0.byte_len()
    }

    fn is_unique(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }

    fn write_bytes(&mut self, offset: usize, src: &[u8]) -> std::result::Result<(), String> {
        let Some(st) = Arc::get_mut(&mut self.0) else {
            return Err(format!(
                "UnpooledArrayStorage aliased during write (strong_count={})",
                Arc::strong_count(&self.0)
            ));
        };
        st.write(offset, src).map_err(|e| e.to_string())
    }
}
