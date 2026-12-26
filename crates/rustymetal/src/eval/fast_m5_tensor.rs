//! Tier T1 Apple M5 (`GpuFamily::Apple10` + `GpuFamily::Metal4`) tensor-ops GEMM dispatch
//! (`Domain::FastM5Tensor`, `ExecMode::Fast`).
//!
//! Dispatches `mpp::tensor_ops::matmul2d` (`64 x 64`, `execution_simdgroups<4>`, 128 threads/TG)
//! for eligible dense prefill GEMMs (`t1_m5_dense_mm64_{nn,nt}_*`) and GGUF prefill GEMMs
//! (`t1_m5_gguf_mm64_{q4_0,q4_k,q5_k,q6_k,q8_0}_*`).
//!
//! Activation precedence:
//!   1. `RUSTYMETAL_NO_M5_TENSOR=1` -> disabled (even on Apple10/M5)
//!   2. `RUSTYMETAL_FORCE_M5_TENSOR=1` -> forced on whenever `ctx.caps.metal4` is true (fail-closed)
//!   3. Default -> enabled opportunistically iff `ctx.caps.metal4_tensor` (`Apple10 && Metal4`)

use super::{NodeEncoder, matmul};
use crate::alloc::Storage;
use crate::array::Array;
use crate::{Dtype, Result};
use kernels::MatmulParams;
use kernels::metal::{Buffer, ComputePipeline, MTLSize};
use reference::gguf::GgufFormat;
use std::cell::Cell;
use std::io::Write;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Once, OnceLock};

const M5_TILE_M: usize = 64;
const M5_TILE_N: usize = 64;
const M5_TG_THREADS: usize = 128;

/// Activation state resolved from environment knobs, thread-local test overrides, and `GpuCaps`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum M5TensorMode {
    Disabled,
    Forced,
    Opportunistic,
}

static ENV_FLAGS: OnceLock<(bool, bool)> = OnceLock::new();
static FALLBACK_LATCH: AtomicBool = AtomicBool::new(false);
static FALLBACK_LOG_ONCE: Once = Once::new();
static M5_TENSOR_DISPATCHES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Optional thread-local override `(no_env, force_env)` for hermetic tests (`M5TensorOverrideGuard`).
    static TL_ENV_OVERRIDE: Cell<Option<(bool, bool)>> = const { Cell::new(None) };
}

fn env_is_one(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

fn process_env_flags() -> (bool, bool) {
    *ENV_FLAGS.get_or_init(|| {
        (
            env_is_one("RUSTYMETAL_NO_M5_TENSOR"),
            env_is_one("RUSTYMETAL_FORCE_M5_TENSOR"),
        )
    })
}

/// Resolve M5 tensor-ops activation mode from `(no_env, force_env, caps)`.
#[inline]
pub(crate) fn resolve_mode(no_env: bool, force_env: bool, caps: kernels::GpuCaps) -> M5TensorMode {
    if no_env {
        M5TensorMode::Disabled
    } else if force_env {
        if caps.metal4 {
            M5TensorMode::Forced
        } else {
            M5TensorMode::Disabled
        }
    } else if caps.metal4_tensor {
        M5TensorMode::Opportunistic
    } else {
        M5TensorMode::Disabled
    }
}

pub(crate) fn active_mode(caps: kernels::GpuCaps) -> M5TensorMode {
    let (no_env, force_env) = TL_ENV_OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(process_env_flags);
    resolve_mode(no_env, force_env, caps)
}

#[inline]
pub(crate) fn is_apple10_m5_default_active(caps: kernels::GpuCaps) -> bool {
    let (no_env, _) = TL_ENV_OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(process_env_flags);
    caps.metal4_tensor && !no_env
}

#[inline]
pub(crate) fn record_m5_dispatch() {
    M5_TENSOR_DISPATCHES.fetch_add(1, Ordering::AcqRel);
}

/// Total number of `t1_m5_*` Metal 4 tensor-ops dispatches executed in this process.
#[doc(hidden)]
pub fn m5_tensor_dispatch_count() -> u64 {
    M5_TENSOR_DISPATCHES.load(Ordering::Acquire)
}

/// Thread-local RAII override for `RUSTYMETAL_NO_M5_TENSOR` / `RUSTYMETAL_FORCE_M5_TENSOR`
/// used by integration tests so parallel test threads do not mutate process environment variables.
/// Guards must be dropped in LIFO (lexical) order on the same thread.
#[doc(hidden)]
pub struct M5TensorOverrideGuard {
    prev: Option<(bool, bool)>,
    _not_send: PhantomData<Rc<()>>,
}

impl M5TensorOverrideGuard {
    /// Override `(no_env, force_env)` on the current thread until dropped.
    pub fn with_flags(no_env: bool, force_env: bool) -> Self {
        let prev = TL_ENV_OVERRIDE.with(|c| c.replace(Some((no_env, force_env))));
        Self { prev, _not_send: PhantomData }
    }

    /// Force Metal 4 tensor-ops on this thread (`no_env = false, force_env = true`).
    pub fn force() -> Self {
        Self::with_flags(false, true)
    }

    /// Disable Metal 4 tensor-ops on this thread (`no_env = true, force_env = true`),
    /// exercising `RUSTYMETAL_NO_M5_TENSOR=1` precedence over `RUSTYMETAL_FORCE_M5_TENSOR=1`.
    pub fn disable() -> Self {
        Self::with_flags(true, true)
    }
}

impl Drop for M5TensorOverrideGuard {
    fn drop(&mut self) {
        TL_ENV_OVERRIDE.with(|c| c.set(self.prev));
    }
}

fn acquire_pipeline_with(
    ctx: &kernels::Context,
    kname: &str,
    mode: M5TensorMode,
    latch: &AtomicBool,
    log_once: &Once,
) -> Result<Option<Arc<ComputePipeline>>> {
    match mode {
        M5TensorMode::Disabled => Ok(None),
        M5TensorMode::Forced => Ok(Some(ctx.pipeline(kname)?)),
        M5TensorMode::Opportunistic => {
            if latch.load(Ordering::Acquire) {
                return Ok(None);
            }
            match ctx.pipeline(kname) {
                Ok(pso) => Ok(Some(pso)),
                Err(e) => {
                    latch.store(true, Ordering::Release);
                    log_once.call_once(|| {
                        let _ = writeln!(
                            std::io::stderr().lock(),
                            "rustymetal: M5 Metal 4 tensor ops unavailable ({e}); falling back to simdgroup_matrix"
                        );
                    });
                    Ok(None)
                }
            }
        }
    }
}

pub(crate) fn acquire_pipeline(
    ctx: &kernels::Context,
    kname: &str,
    mode: M5TensorMode,
) -> Result<Option<Arc<ComputePipeline>>> {
    acquire_pipeline_with(ctx, kname, mode, &FALLBACK_LATCH, &FALLBACK_LOG_ONCE)
}

/// Host guard (Guard 3): a single `64 x 64` tile with `row_stride` must address all elements
/// within signed 32-bit `tensor_inline` offsets (`63 * row_stride + 63 <= i32::MAX`).
#[inline]
pub(crate) fn tile_stride_i32_safe(stride: i64) -> bool {
    stride >= 0
        && 63_u64
            .saturating_mul(stride as u64)
            .saturating_add(63)
            <= i32::MAX as u64
}

/// Host guard (Guard 3) for dense `t1_m5_dense_mm64_{nn,nt}_*` tile-anchored `tensor_inline` views.
#[inline]
pub(crate) fn dense_strides_i32_safe(p: &MatmulParams, trans_b: bool) -> bool {
    if p.m == 0
        || p.n == 0
        || p.k == 0
        || p.m > i32::MAX as u32
        || p.n > i32::MAX as u32
        || p.k > i32::MAX as u32
        || p.a_off < 0
        || p.a_bs < 0
        || p.a_rs <= 0
        || p.b_off < 0
        || p.b_bs < 0
        || p.b_rs < 0
        || p.b_cs < 0
    {
        return false;
    }
    if !tile_stride_i32_safe(p.a_rs) || !tile_stride_i32_safe(i64::from(p.n)) {
        return false;
    }
    let k_span = u64::from(p.k - 1).max(63);
    // `tA` has extents `(K, min(64, M - m0))` and stride `(1, a_rs)`.
    if 63_u64
        .saturating_mul(p.a_rs as u64)
        .saturating_add(k_span)
        > i32::MAX as u64
    {
        return false;
    }
    if trans_b {
        // `tB` (NT) has extents `(K, min(64, N - n0))` and stride `(1, b_cs)`.
        p.b_cs > 0
            && tile_stride_i32_safe(p.b_cs)
            && 63_u64
                .saturating_mul(p.b_cs as u64)
                .saturating_add(k_span)
                <= i32::MAX as u64
    } else {
        // `tB` (NN) has extents `(min(64, N - n0), K)` and stride `(1, b_rs)`.
        p.b_rs > 0
            && tile_stride_i32_safe(p.b_rs)
            && k_span
                .saturating_mul(p.b_rs as u64)
                .saturating_add(63)
                <= i32::MAX as u64
    }
}

/// Host guard (Guard 3) for GGUF `t1_m5_gguf_mm64_*` tile-anchored `tensor_inline` output view.
#[inline]
pub(crate) fn gguf_strides_i32_safe(p: &MatmulParams) -> bool {
    p.m > 0
        && p.n > 0
        && p.k > 0
        && p.m <= i32::MAX as u32
        && p.n <= i32::MAX as u32
        && p.k <= i32::MAX as u32
        && p.a_off >= 0
        && p.a_bs >= 0
        && p.a_rs >= 0
        && p.a_cs >= 0
        && tile_stride_i32_safe(p.a_rs)
        && tile_stride_i32_safe(i64::from(p.n))
}

/// Pure overlap predicate for GPU virtual address byte ranges `[start, start + len)`.
#[inline]
pub(crate) fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Host guard (Guard 4): true if `a` and `b` refer to the same Metal buffer or overlapping
/// GPU virtual address ranges. Used to reject output `C` aliasing any input (`A == B` remains legal).
#[inline]
pub(crate) fn buffers_may_alias(a: &Buffer, b: &Buffer) -> bool {
    if std::ptr::eq(a, b) {
        return true;
    }
    let a_addr = a.gpu_address();
    let b_addr = b.gpu_address();
    if a_addr == 0 || b_addr == 0 {
        return false;
    }
    ranges_overlap(a_addr, a.len() as u64, b_addr, b.len() as u64)
}

/// Test-visible host-guard helper for `tests/fast_m5_tensor.rs` to verify the exact `i32` stride
/// overflow guard (`63 * stride + 63 <= i32::MAX`) and byte-range aliasing guard directly.
/// `dims = [m, n, k]`, `strides = [a_rs, b_rs, b_cs]`, `ranges = [c_range, a_range, b_range]`.
#[doc(hidden)]
pub fn m5_host_guards_check(
    dims: [u32; 3],
    strides: [i64; 3],
    trans_b: bool,
    ranges: [(u64, u64); 3],
) -> bool {
    let [m, n, k] = dims;
    let [a_rs, b_rs, b_cs] = strides;
    let [c_range, a_range, b_range] = ranges;
    let p = MatmulParams {
        m,
        n,
        k,
        batch: 1,
        a_bs: 0,
        a_rs,
        a_cs: 1,
        a_off: 0,
        b_bs: 0,
        b_rs,
        b_cs,
        b_off: 0,
    };
    dense_strides_i32_safe(&p, trans_b)
        && !ranges_overlap(c_range.0, c_range.1, a_range.0, a_range.1)
        && !ranges_overlap(c_range.0, c_range.1, b_range.0, b_range.1)
}

fn dense_params_bytes(p: &MatmulParams) -> [u8; 80] {
    let mut out = [0u8; 80];
    out[0..4].copy_from_slice(&p.m.to_ne_bytes());
    out[4..8].copy_from_slice(&p.n.to_ne_bytes());
    out[8..12].copy_from_slice(&p.k.to_ne_bytes());
    out[12..16].copy_from_slice(&p.batch.to_ne_bytes());
    out[16..24].copy_from_slice(&p.a_bs.to_ne_bytes());
    out[24..32].copy_from_slice(&p.a_rs.to_ne_bytes());
    out[32..40].copy_from_slice(&p.a_cs.to_ne_bytes());
    out[40..48].copy_from_slice(&p.a_off.to_ne_bytes());
    out[48..56].copy_from_slice(&p.b_bs.to_ne_bytes());
    out[56..64].copy_from_slice(&p.b_rs.to_ne_bytes());
    out[64..72].copy_from_slice(&p.b_cs.to_ne_bytes());
    out[72..80].copy_from_slice(&p.b_off.to_ne_bytes());
    out
}

pub(crate) fn gguf_params_bytes(p: &MatmulParams) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..4].copy_from_slice(&p.m.to_ne_bytes());
    out[4..8].copy_from_slice(&p.n.to_ne_bytes());
    out[8..12].copy_from_slice(&p.k.to_ne_bytes());
    out[12..16].copy_from_slice(&p.batch.to_ne_bytes());
    out[16..24].copy_from_slice(&p.a_bs.to_ne_bytes());
    out[24..32].copy_from_slice(&p.a_rs.to_ne_bytes());
    out[32..40].copy_from_slice(&p.a_cs.to_ne_bytes());
    out[40..48].copy_from_slice(&p.a_off.to_ne_bytes());
    out
}

const fn supports_m5_gguf(fmt: GgufFormat) -> bool {
    matches!(
        fmt,
        GgufFormat::Q4_0 | GgufFormat::Q4K | GgufFormat::Q5K | GgufFormat::Q6K | GgufFormat::Q8_0
    )
}

/// Try to encode an eligible dense `Prim::FastMatmul` via Metal 4.0 `mpp::tensor_ops::matmul2d`.
/// Returns `Ok(Some(1))` if dispatched, `Ok(None)` if declined/opportunistically fallen back,
/// or `Err(...)` if `RUSTYMETAL_FORCE_M5_TENSOR=1` is active and pipeline creation fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_dense_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    p: &MatmulParams,
    in_dt: Dtype,
    out_dt: Dtype,
    node: &Array,
    a_storage: &Arc<Storage>,
    b_storage: &Arc<Storage>,
    out: &Storage,
) -> Result<Option<usize>> {
    let mode = active_mode(ctx.caps);
    if mode == M5TensorMode::Disabled {
        return Ok(None);
    }
    let dt_ok = matches!(in_dt, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        && (out_dt == in_dt || out_dt == Dtype::F32);
    if !dt_ok
        || p.m < 32
        || p.n < 32
        || p.k < 32
        || p.batch == 0
        || p.a_cs != 1
        || !node.is_row_major()
        || node.offset() != 0
    {
        return Ok(None);
    }
    let trans_b = if p.b_cs == 1 {
        false
    } else if p.b_rs == 1 {
        true
    } else {
        return Ok(None);
    };
    if !dense_strides_i32_safe(p, trans_b) {
        return Ok(None);
    }
    if buffers_may_alias(out.buffer(), a_storage.buffer())
        || buffers_may_alias(out.buffer(), b_storage.buffer())
    {
        return Ok(None);
    }
    let layout = if trans_b { "nt" } else { "nn" };
    let tag = matmul::dtype_tag(in_dt, out_dt);
    let kname = format!("t1_m5_dense_mm64_{layout}_{tag}");
    let Some(pso) = acquire_pipeline(ctx, &kname, mode)? else {
        return Ok(None);
    };
    enc.set_pipeline(&pso);
    enc.set_buffer(0, a_storage.buffer(), 0);
    enc.set_buffer(1, b_storage.buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &dense_params_bytes(p));
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(M5_TILE_N),
        (p.m as usize).div_ceil(M5_TILE_M),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(M5_TG_THREADS));
    M5_TENSOR_DISPATCHES.fetch_add(1, Ordering::AcqRel);
    Ok(Some(1))
}

/// Try to encode an eligible prefill `Prim::FastGgufMatmul(fmt)` via Metal 4.0 `matmul2d`.
/// Returns `Ok(Some(1))` if dispatched, `Ok(None)` if declined/opportunistically fallen back,
/// or `Err(...)` if `RUSTYMETAL_FORCE_M5_TENSOR=1` is active and pipeline creation fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_gguf_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    p: &MatmulParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<Option<usize>> {
    if super::fast_m5_moe::supports_m5_fp4_gguf(fmt) {
        return super::fast_m5_moe::try_encode_fp4_dense_gpu(ctx, enc, fmt, p, node, inputs, ins, out);
    }
    let mode = active_mode(ctx.caps);
    if mode == M5TensorMode::Disabled {
        return Ok(None);
    }
    if !supports_m5_gguf(fmt)
        || !matches!(node.dtype(), Dtype::F16 | Dtype::BF16 | Dtype::F32)
        || p.m < 32
        || p.n == 0
        || p.k < 32
        || !p.k.is_multiple_of(32)
        || p.batch == 0
        || !node.is_row_major()
        || node.offset() != 0
        || !gguf_strides_i32_safe(p)
    {
        return Ok(None);
    }
    if buffers_may_alias(out.buffer(), ins[0].buffer())
        || buffers_may_alias(out.buffer(), ins[1].buffer())
        || buffers_may_alias(out.buffer(), ins[2].buffer())
    {
        return Ok(None);
    }
    let kname = format!("t1_m5_gguf_mm64_{}_{}", fmt.name(), node.dtype().name());
    let Some(pso) = acquire_pipeline(ctx, &kname, mode)? else {
        return Ok(None);
    };
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gguf_params_bytes(p));
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(M5_TILE_N),
        (p.m as usize).div_ceil(M5_TILE_M),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(M5_TG_THREADS));
    M5_TENSOR_DISPATCHES.fetch_add(1, Ordering::AcqRel);
    Ok(Some(1))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn activation_precedence_no_overrides_force_overrides_caps() {
        let m5_caps = kernels::GpuCaps {
            simdgroup_f16_f32: true,
            simdgroup_bf16: true,
            metal4: true,
            metal4_tensor: true,
        };
        let m3_m4_caps = kernels::GpuCaps {
            simdgroup_f16_f32: true,
            simdgroup_bf16: true,
            metal4: true,
            metal4_tensor: false,
        };
        let old_os_caps = kernels::GpuCaps {
            simdgroup_f16_f32: true,
            simdgroup_bf16: false,
            metal4: false,
            metal4_tensor: false,
        };

        // 1. NO=1 disables everywhere, even when FORCE=1 and Apple10+Metal4.
        assert_eq!(resolve_mode(true, true, m5_caps), M5TensorMode::Disabled);
        assert_eq!(resolve_mode(true, false, m5_caps), M5TensorMode::Disabled);
        assert_eq!(resolve_mode(true, true, m3_m4_caps), M5TensorMode::Disabled);

        // 2. FORCE=1 enables fail-closed Forced mode iff caps.metal4 is true.
        assert_eq!(resolve_mode(false, true, m5_caps), M5TensorMode::Forced);
        assert_eq!(resolve_mode(false, true, m3_m4_caps), M5TensorMode::Forced);
        assert_eq!(resolve_mode(false, true, old_os_caps), M5TensorMode::Disabled);

        // 3. Default enables Opportunistic mode iff caps.metal4_tensor is true.
        assert_eq!(resolve_mode(false, false, m5_caps), M5TensorMode::Opportunistic);
        assert_eq!(resolve_mode(false, false, m3_m4_caps), M5TensorMode::Disabled);
        assert_eq!(resolve_mode(false, false, old_os_caps), M5TensorMode::Disabled);
    }

    #[test]
    fn stride_overflow_and_aliasing_guards_enforce_exact_bounds() {
        let max_safe = ((i32::MAX as u64 - 63) / 63) as i64;
        assert!(tile_stride_i32_safe(0));
        assert!(tile_stride_i32_safe(max_safe));
        assert!(!tile_stride_i32_safe(max_safe + 1));
        assert!(!tile_stride_i32_safe(-1));

        // 16K x 262K NT weight (W.t() with K = 16,384, N = 262,144) passes tile-anchored guard.
        assert!(m5_host_guards_check(
            [16_384, 262_144, 16_384],
            [16_384, 1, 16_384],
            true,
            [(0x4000_0000, 1024), (0x1000_0000, 1024), (0x2000_0000, 1024)],
        ));
        // Over-limit row stride fails closed.
        assert!(!m5_host_guards_check(
            [64, 64, 64],
            [max_safe + 1, 1, 64],
            true,
            [(0x4000_0000, 1024), (0x1000_0000, 1024), (0x2000_0000, 1024)],
        ));
        // Output C aliasing A or B is rejected; read-only A == B self-product is allowed.
        assert!(!m5_host_guards_check(
            [64, 64, 64],
            [64, 1, 64],
            true,
            [(0x1000_0200, 1024), (0x1000_0000, 1024), (0x2000_0000, 1024)],
        ));
        assert!(!m5_host_guards_check(
            [64, 64, 64],
            [64, 1, 64],
            true,
            [(0x2000_0000, 1024), (0x1000_0000, 1024), (0x2000_0100, 1024)],
        ));
        assert!(m5_host_guards_check(
            [64, 64, 64],
            [64, 1, 64],
            true,
            [(0x4000_0000, 1024), (0x1000_0000, 1024), (0x1000_0000, 1024)],
        ));
        // Zero/broadcast row stride declines M5 dense tensor_inline safely.
        assert!(!m5_host_guards_check(
            [64, 64, 64],
            [0, 1, 64],
            true,
            [(0x4000_0000, 1024), (0x1000_0000, 1024), (0x2000_0000, 1024)],
        ));
        assert!(!m5_host_guards_check(
            [64, 64, 64],
            [64, 0, 1],
            false,
            [(0x4000_0000, 1024), (0x1000_0000, 1024), (0x2000_0000, 1024)],
        ));
    }

    #[test]
    fn forced_mode_fails_closed_and_opportunistic_mode_latches_fallback() {
        let ctx = crate::context().unwrap();
        if !ctx.caps.metal4 {
            return;
        }
        let latch = AtomicBool::new(false);
        let log_once = Once::new();

        // Forced mode MUST fail closed (`Err`) on missing/failing pipeline and never trip the latch.
        let err = acquire_pipeline_with(ctx, "t1_m5_nonexistent_probe", M5TensorMode::Forced, &latch, &log_once);
        assert!(err.is_err(), "Forced mode must fail closed, got {err:?}");
        assert!(!latch.load(Ordering::Acquire), "Forced mode must not trip fallback latch");

        // Opportunistic mode catches pipeline error, latches fallback, and skips subsequent calls.
        let res = acquire_pipeline_with(
            ctx,
            "t1_m5_nonexistent_probe",
            M5TensorMode::Opportunistic,
            &latch,
            &log_once,
        )
        .unwrap();
        assert!(res.is_none());
        assert!(latch.load(Ordering::Acquire), "Opportunistic failure must trip latch");
        let after = acquire_pipeline_with(
            ctx,
            "t1_m5_dense_mm64_nn_f16",
            M5TensorMode::Opportunistic,
            &latch,
            &log_once,
        )
        .unwrap();
        assert!(after.is_none(), "tripped opportunistic latch must bypass valid M5 kernels");
    }
}
