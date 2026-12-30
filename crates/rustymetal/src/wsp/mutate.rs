//! Zero-`unsafe`, zero-full-copy in-place column and scalar mutation via `copy_into_b{16,32}`.
//!
//! Stages only touched column slices (~4–8 KiB per column) into a tiny temporary [`Storage`],
//! encodes one `copy_into_b{16,32}` dispatch per slice into a single Metal command buffer, and
//! waits synchronously (`commit_and_wait`) so GPU and CPU views observe the updated bits
//! immediately without wrapping [`Storage`] in a lock or copying full weight tensors.

use crate::alloc::Storage;
use crate::nn::LlamaModel;
use crate::{Array, Dtype, Error, Result};
use kernels::metal::{MTLSize, autorelease_pool};
use kernels::{Layout2, MAX_DIMS, THREADGROUP};
use std::collections::HashSet;
use std::sync::Arc;

pub(crate) use super::detach::{count_model_params, has_any_offloaded_moe};
pub use super::detach::{
    detach_mapped_float_wsp_targets, detach_mapped_float_wsp_targets_for,
    has_any_float_moe_target, has_any_float_wsp_target, maybe_cap_wsp_metal_pool,
    metal_wired_headroom_bytes,
};

/// Stored raw bit pattern of one matrix column (`rows` elements), used for zero-arithmetic
/// bit-exact snapshot/rollback (`-0.0`, subnormals, and NaN payloads preserved verbatim).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RawColumnBits {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

/// Stored raw bit pattern of one contiguous 2-D matrix or 3-D expert slice (`rows * in_features`
/// elements), used for opt-in full-width `--dense-nullspace` `AddLowRank` LIFO rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RawSliceBits {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl RawSliceBits {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            RawSliceBits::U16(v) => v.len().saturating_mul(2),
            RawSliceBits::U32(v) => v.len().saturating_mul(4),
        }
    }

    pub(crate) fn elem_len(&self) -> usize {
        match self {
            RawSliceBits::U16(v) => v.len(),
            RawSliceBits::U32(v) => v.len(),
        }
    }
}

/// Maximum staging buffer size per coalesced 1-D `copy_into_b{16,32}` dispatch (`16 MiB`).
pub const MAX_CONTIGUOUS_STAGE_BYTES: usize = 16 << 20;

/// Maximum uncommitted `RawSliceBits` in-memory undo residency across open snapshot frames (`8 GiB`).
pub const MAX_UNDO_SLICE_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Fail-closed architecture gate for WSP weight editing (`docs/FP_CONTRACT_WSP.md`).
///
/// Allows Dense (`F32`/`F16`/`BF16`), `FeedForward::Moe` (`Experts::Dense`), Gemma 4
/// (31B Dense + 26B-A4B parallel Dense + `Gemma4MoeBranch`), and Inkling 2 / Inkling 2 Loop
/// with at least one float target tensor. Refuses adapters, steering hooks, `--f32-residual`,
/// all-quantized models, and unsupported architectures.
pub fn check_wsp_supported(model: &LlamaModel) -> Result<()> {
    if model.embed.is_host_offloaded() {
        return Err(Error::Unsupported("WSP weight editing is not supported with host-offloaded token embeddings".into()));
    }
    if model.adapter.is_some() {
        return Err(Error::Unsupported(
            "WSP weight editing is not supported while a LoRA/IA3 adapter is attached".into(),
        ));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(
            "WSP weight editing is not supported while a ResidualSteer hook is attached".into(),
        ));
    }
    if model.is_f32_residual() {
        return Err(Error::Unsupported(
            "WSP weight editing is not supported on --f32-residual models".into(),
        ));
    }
    let _arch = (&model.nemotron_h, &model.glm5, &model.nanbeige, &model.qwen4, &model.muse, &model.gpt_oss, &model.llama4, &model.nemochonk, &model.inkling2, &model.deepseek2, &model.deepseek41, &model.gemma4);
    let refused = match model.arch_id() {
        crate::nn::ArchId::Glm5 if !model.arch_caps().surgery.supports_wsp => Some("GLM-5 looped"),
        crate::nn::ArchId::MuseGlimmer => Some("Muse"),
        id @ (crate::nn::ArchId::Nanbeige | crate::nn::ArchId::GptOss
            | crate::nn::ArchId::Llama4 | crate::nn::ArchId::NemoChonk | crate::nn::ArchId::DeepSeek41) => Some(id.canonical_label()),
        crate::nn::ArchId::Standard | crate::nn::ArchId::Qwen35Hybrid | crate::nn::ArchId::MiniCpm5
        | crate::nn::ArchId::Qwen4 | crate::nn::ArchId::Inkling2 | crate::nn::ArchId::Gemma4 | crate::nn::ArchId::DeepSeek2
        | crate::nn::ArchId::Glm5 | crate::nn::ArchId::NemotronH | crate::nn::ArchId::Lfm2 => None,
    };
    if let Some(arch) = refused {
        return Err(Error::Unsupported(format!("WSP weight editing is not supported on {arch} models")));
    }
    if let Some(q4) = &model.qwen4 {
        use crate::moe::Experts;
        use crate::nn::FeedForward;
        for (i, layer) in model.layers.iter().enumerate() {
            if let FeedForward::Moe(moe) = &layer.mlp
                && [&moe.gate, &moe.up, &moe.down].into_iter().any(|e| {
                    !matches!(e, Experts::Dense { w } if w.dtype().is_float())
                })
            {
                return Err(Error::Unsupported(format!(
                    "wsp: Qwen4 routed-expert edit requires dense float experts (bf16/f16/f32); layer {i} is quantised or offloaded"
                )));
            }
        }
        crate::qwen4::check_ple_residency(q4)?;
        if !model.is_dense_float() {
            return Err(Error::Unsupported("WSP requires dense floating-point Qwen4 trunk weights".into()));
        }
    }
    if super::detach::has_sigmoid_pre_input_moe(model) {
        return Err(Error::Unsupported(
            "WSP weight editing is not supported on SparseMoe models with sigmoid_pre_input".into(),
        ));
    }
    let has_g4_ple = model.gemma4.as_ref().is_some_and(|g| g.ple.is_some());
    if !has_any_float_wsp_target(model) && !has_any_offloaded_moe(model) && !has_g4_ple {
        return Err(Error::Unsupported(
            "WSP requires at least one float F32/F16/BF16 target tensor; all-quantized GGUF models are not supported".into(),
        ));
    }
    Ok(())
}

/// Pre-mutation ownership proof: verifies `w` is a materialized, row-major float `Array` with
/// `ref_count() == 1` whose underlying `Arc<Storage>` is not file-mapped and not shared outside
/// `model`. Refuses file-mapped storage universally until [`detach_mapped_float_wsp_targets`]
/// (or [`detach_mapped_float_wsp_targets_for`]) has been called.
pub(crate) fn check_exclusivity(model: &LlamaModel, w: &Array) -> Result<Arc<Storage>> {
    if !w.dtype().is_float() {
        return Err(Error::Unsupported(format!(
            "WSP in-place edit requires a float weight, got {:?}",
            w.dtype()
        )));
    }
    if !w.is_row_major() {
        return Err(Error::Unsupported(
            "WSP in-place edit requires a row-major weight array".into(),
        ));
    }
    if w.ref_count() != 1 {
        return Err(Error::Unsupported(format!(
            "WSP in-place edit refused: target weight Array is shared externally (ref_count = {}, expected 1)",
            w.ref_count()
        )));
    }
    let target_storage = w.storage().ok_or_else(|| {
        Error::Unsupported("WSP in-place edit requires a materialized (State::Ready) weight".into())
    })?;
    if target_storage.is_immutable_backing() {
        return Err(Error::Unsupported(
            "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)".into(),
        ));
    }

    // Count distinct Ready nodes inside `model` that hold a reference to `target_storage`.
    let mut seen_nodes = HashSet::new();
    let mut internal_refs = 0usize;
    let mut stack = crate::lora::base_arrays(model);
    if let Some(ink) = &model.inkling2 {
        stack.push(ink.unit_d.clone());
        stack.push(ink.unit_hd.clone());
    }
    if let Some(g4) = &model.gemma4 {
        if let Some(ple) = &g4.ple {
            stack.extend(ple.projection_norm.zc_raw.iter().cloned());
        }
        for gl in &g4.layers {
            for zc in gl
                .post_attn_norm
                .zc_raw
                .iter()
                .chain(&gl.post_ffn_norm.zc_raw)
            {
                stack.push(zc.clone());
            }
            if let Some(lple) = &gl.ple {
                stack.extend(lple.post_norm.zc_raw.iter().cloned());
            }
            if let Some(moe) = &gl.moe {
                for zc in moe
                    .pre_ffw_norm_2
                    .zc_raw
                    .iter()
                    .chain(&moe.post_ffw_norm_1.zc_raw)
                    .chain(&moe.post_ffw_norm_2.zc_raw)
                {
                    stack.push(zc.clone());
                }
            }
        }
    }
    while let Some(a) = stack.pop() {
        if !seen_nodes.insert(a.ptr_id()) {
            continue;
        }
        if let Some((_, ins)) = a.pending() {
            stack.extend(ins);
        } else if let Some(s) = a.storage()
            && Arc::ptr_eq(&s, &target_storage)
        {
            internal_refs += 1;
        }
    }

    // +1 accounts for our local `target_storage` handle.
    let strong = Arc::strong_count(&target_storage);
    if strong != internal_refs + 1 {
        return Err(Error::Unsupported(format!(
            "WSP in-place edit refused: weight Storage is shared externally (strong_count = {}, model internal_refs = {}); load via LlamaModel::load / from_weights_owned and drop external Weights or clones before editing",
            strong.saturating_sub(1),
            internal_refs
        )));
    }
    Ok(target_storage)
}

/// Read raw stored bits of column `col` (`rows` elements at `w.offset() + expert_base + r * in_features + col`).
pub(crate) fn read_column_raw(
    w: &Array,
    storage: &Storage,
    expert_base: usize,
    rows: usize,
    in_features: usize,
    col: usize,
) -> Result<RawColumnBits> {
    let dt = w.dtype();
    let base = w.offset() + expert_base + col;
    match dt.size() {
        4 => {
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let off = base + r * in_features;
                let v = storage.read_bits_range(dt, off, off + 1)?;
                out.push(v[0]);
            }
            Ok(RawColumnBits::U32(out))
        }
        _ => {
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let off = base + r * in_features;
                let v = storage.read_bits_range(dt, off, off + 1)?;
                out.push(v[0] as u16);
            }
            Ok(RawColumnBits::U16(out))
        }
    }
}

/// Read one contiguous 2-D matrix (or one expert `[D, I_e]` slice of a 3-D tensor) as widened `f32`
/// without copying the rest of a mapped shard or the other `E - 1` experts.
pub(crate) fn read_matrix_f32_slice(
    w: &Array,
    expert_base: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if !w.dtype().is_float() {
        return Err(Error::Unsupported(format!(
            "WSP locator requires a float weight, got {:?}",
            w.dtype()
        )));
    }
    if !w.is_row_major() {
        return Err(Error::Unsupported(
            "WSP locator requires a row-major weight array".into(),
        ));
    }
    let storage = w.storage().ok_or_else(|| {
        Error::Unsupported("WSP locator requires a materialized (State::Ready) weight".into())
    })?;
    let dt = w.dtype();
    let lo = w.offset() + expert_base;
    let hi = lo + rows * cols;
    if dt == Dtype::F32 {
        storage.read_f32_range(lo, hi)
    } else {
        let raw = storage.read_bits_range(dt, lo, hi)?;
        Ok(raw.into_iter().map(|b| dt.load(b)).collect())
    }
}

/// Read one `F32` element's raw `u32` bits from a 1-D scale tensor (`down_exps_scale[idx]`).
pub(crate) fn read_scalar_f32_bits(w: &Array, storage: &Storage, idx: usize) -> Result<u32> {
    let off = w.offset() + idx;
    let v = storage.read_bits_range(Dtype::F32, off, off + 1)?;
    Ok(v[0])
}

/// Read one contiguous 2-D matrix (or one expert `[rows, in_features]` slice of a 3-D tensor)
/// into raw stored bit words (`0-ULP` snapshot for opt-in `--dense-nullspace` `AddLowRank`).
pub(crate) fn read_slice_raw(
    w: &Array,
    storage: &Storage,
    expert_base: usize,
    rows: usize,
    in_features: usize,
) -> Result<RawSliceBits> {
    let dt = w.dtype();
    let total = rows
        .checked_mul(in_features)
        .ok_or_else(|| Error::InvalidArgument("slice read element count overflow".into()))?;
    let lo = w
        .offset()
        .checked_add(expert_base)
        .ok_or_else(|| Error::Unsupported("write_slice_inplace: element offset beyond i64::MAX".into()))?;
    let hi = lo
        .checked_add(total)
        .ok_or_else(|| Error::Unsupported("write_slice_inplace: element offset beyond i64::MAX".into()))?;
    let raw = storage.read_bits_range(dt, lo, hi)?;
    match dt.size() {
        4 => Ok(RawSliceBits::U32(raw)),
        _ => Ok(RawSliceBits::U16(raw.into_iter().map(|b| b as u16).collect())),
    }
}

/// Validate that `(base_off + total)` does not overflow `i64::MAX` for 1-D `copy_into_b{16,32}`.
pub fn check_write_slice_offset(base_off: u64, total: u64) -> Result<()> {
    match base_off.checked_add(total) {
        Some(end) if end <= i64::MAX as u64 => Ok(()),
        _ => Err(Error::Unsupported(
            "write_slice_inplace: element offset beyond i64::MAX".into(),
        )),
    }
}

use std::cell::Cell;

thread_local! {
    static WRITE_SLICE_TEST_CHUNK_ELEMS: Cell<Option<usize>> = const { Cell::new(None) };
    static WRITE_SLICE_TEST_FAIL_CHUNK: Cell<Option<usize>> = const { Cell::new(None) };
    static WRITE_SLICE_TEST_FAIL_AFTER_SUBMIT_CHUNK: Cell<Option<usize>> = const { Cell::new(None) };
    static WRITE_SLICE_TEST_FAIL_RESTORE: Cell<bool> = const { Cell::new(false) };
    static WRITE_COLUMNS_TEST_FAIL_AFTER_SUBMIT: Cell<usize> = const { Cell::new(0) };
    static WRITE_SCALARS_TEST_FAIL_AFTER_SUBMIT: Cell<usize> = const { Cell::new(0) };
}

/// Thread-local fault-injection test hook for `write_slice_inplace` multi-chunk error recovery.
#[doc(hidden)]
pub fn set_write_slice_test_hook_for_test(
    chunk_elems: Option<usize>,
    fail_chunk_idx: Option<usize>,
    fail_restore: bool,
) {
    WRITE_SLICE_TEST_CHUNK_ELEMS.with(|c| c.set(chunk_elems));
    WRITE_SLICE_TEST_FAIL_CHUNK.with(|c| c.set(fail_chunk_idx));
    WRITE_SLICE_TEST_FAIL_AFTER_SUBMIT_CHUNK.with(|c| c.set(None));
    WRITE_SLICE_TEST_FAIL_RESTORE.with(|c| c.set(fail_restore));
}

/// Thread-local fault-injection test hook that injects a post-`commit_and_wait` device error on
/// chunk `fail_after_submit_chunk_idx` (after the chunk's bytes have been written to the buffer).
#[doc(hidden)]
pub fn set_write_slice_post_submit_fail_for_test(
    chunk_elems: Option<usize>,
    fail_after_submit_chunk_idx: Option<usize>,
    fail_restore: bool,
) {
    WRITE_SLICE_TEST_CHUNK_ELEMS.with(|c| c.set(chunk_elems));
    WRITE_SLICE_TEST_FAIL_CHUNK.with(|c| c.set(None));
    WRITE_SLICE_TEST_FAIL_AFTER_SUBMIT_CHUNK.with(|c| c.set(fail_after_submit_chunk_idx));
    WRITE_SLICE_TEST_FAIL_RESTORE.with(|c| c.set(fail_restore));
}

fn take_test_fail(cell: &'static std::thread::LocalKey<Cell<usize>>) -> bool {
    cell.with(|c| {
        let n = c.get();
        if n > 0 { c.set(n - 1); true } else { false }
    })
}

/// Thread-local hook injecting `fail_count` post-submit errors in `write_columns_inplace_checked`.
#[doc(hidden)]
pub fn set_write_columns_post_submit_fail_for_test(fail_count: usize) {
    WRITE_COLUMNS_TEST_FAIL_AFTER_SUBMIT.with(|c| c.set(fail_count));
}

/// Thread-local hook injecting `fail_count` post-submit errors in `write_scalars_f32_inplace_checked`.
#[doc(hidden)]
pub fn set_write_scalars_post_submit_fail_for_test(fail_count: usize) {
    WRITE_SCALARS_TEST_FAIL_AFTER_SUBMIT.with(|c| c.set(fail_count));
}

#[allow(clippy::too_many_arguments)]
fn write_slice_range_inplace(
    w: &Array,
    storage: &Storage,
    base_off: usize,
    bits: &RawSliceBits,
    elem_len: usize,
    is_restore: bool,
) -> std::result::Result<(), (Error, usize)> {
    let dt = w.dtype();
    let ctx = crate::context().map_err(|e| (e, 0))?;
    let kname = if dt.size() == 4 { "copy_into_b32" } else { "copy_into_b16" };
    let pso = ctx.pipeline(kname).map_err(|e| (e, 0))?;
    let default_chunk = (MAX_CONTIGUOUS_STAGE_BYTES / dt.size()).max(1);
    let chunk_elems = WRITE_SLICE_TEST_CHUNK_ELEMS
        .with(Cell::get)
        .map_or(default_chunk, |n| n.max(1));

    let mut pos = 0usize;
    let mut chunk_idx = 0usize;
    while pos < elem_len {
        if is_restore && WRITE_SLICE_TEST_FAIL_RESTORE.with(|c| c.replace(false)) {
            return Err((
                Error::Internal("write_slice_inplace: injected restore failure".into()),
                pos,
            ));
        }
        if !is_restore
            && WRITE_SLICE_TEST_FAIL_CHUNK.with(|c| c.get() == Some(chunk_idx))
        {
            WRITE_SLICE_TEST_FAIL_CHUNK.with(|c| c.set(None));
            return Err((
                Error::Internal(format!(
                    "write_slice_inplace: injected failure on chunk {chunk_idx}"
                )),
                pos,
            ));
        }
        let len = (elem_len - pos).min(chunk_elems);
        let mut staging = Storage::alloc(len * dt.size()).map_err(|e| (e, pos))?;
        match (dt.size(), bits) {
            (4, RawSliceBits::U32(v)) => staging.write(0, &v[pos..pos + len]).map_err(|e| (e, pos))?,
            (2, RawSliceBits::U16(v)) => staging.write(0, &v[pos..pos + len]).map_err(|e| (e, pos))?,
            _ => {
                return Err((
                    Error::Internal("write_slice_inplace: dtype/RawSliceBits width mismatch".into()),
                    pos,
                ));
            }
        }
        let len_u32 = u32::try_from(len).map_err(|_| {
            (Error::Unsupported("write_slice_inplace: chunk len beyond u32::MAX".into()), pos)
        })?;
        let b_off = i64::try_from(base_off + pos).map_err(|_| {
            (Error::Unsupported("write_slice_inplace: element offset beyond i64::MAX".into()), pos)
        })?;
        let submit_end = pos + len;
        let mut committed = false;
        autorelease_pool(|| {
            let cb = ctx.queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, staging.buffer(), 0);
            enc.set_buffer(1, storage.buffer(), 0);
            let mut a_strides = [0i64; MAX_DIMS];
            let mut b_strides = [0i64; MAX_DIMS];
            let mut shape = [1u32; MAX_DIMS];
            a_strides[0] = 1;
            b_strides[0] = 1;
            shape[0] = len_u32;
            let layout = Layout2 {
                a_strides,
                b_strides,
                shape,
                a_off: 0,
                b_off,
                ndim: 1,
                n: len_u32,
            };
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(len), MTLSize::x(THREADGROUP));
            enc.end_encoding();
            committed = true;
            let res = cb.commit_and_wait();
            if !is_restore
                && WRITE_SLICE_TEST_FAIL_AFTER_SUBMIT_CHUNK.with(|c| c.get() == Some(chunk_idx))
            {
                WRITE_SLICE_TEST_FAIL_AFTER_SUBMIT_CHUNK.with(|c| c.set(None));
                res?;
                return Err(Error::Internal(format!(
                    "write_slice_inplace: injected post-submit failure on chunk {chunk_idx}"
                )));
            }
            res
        })
        .map_err(|e| (e, if committed { submit_end } else { pos }))?;
        pos = submit_end;
        chunk_idx += 1;
    }
    Ok(())
}

/// Coalesced chunked 1-D in-place write-back of one contiguous `[rows, in_features]` slice via
/// `copy_into_b{16,32}` (`<= 16 MiB` staging per chunk, `commit_and_wait` per chunk).
///
/// When `restore_on_err` is `Some(orig)` and a mid-chunk error occurs after `written > 0` elements
/// have already been written, attempts to restore `0..written` from `orig`. Returns
/// `Err((write_err, restored_cleanly))` so callers can preserve their staged rollback entry whenever
/// immediate restoration fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_slice_inplace_checked(
    w: &Array,
    storage: &Storage,
    expert_base: usize,
    rows: usize,
    in_features: usize,
    bits: &RawSliceBits,
    restore_on_err: Option<&RawSliceBits>,
) -> std::result::Result<(), (Error, bool)> {
    let total = rows
        .checked_mul(in_features)
        .ok_or_else(|| (Error::InvalidArgument("slice write element count overflow".into()), true))?;
    if total == 0 {
        return Ok(());
    }
    if u32::try_from(total).is_err() {
        return Err((
            Error::Unsupported("write_slice_inplace: slice element count beyond u32::MAX".into()),
            true,
        ));
    }
    if bits.elem_len() != total {
        return Err((
            Error::Internal(format!(
                "write_slice_inplace: bits len {} != rows * in_features ({total})",
                bits.elem_len()
            )),
            true,
        ));
    }
    let base_off = w.offset().checked_add(expert_base).ok_or_else(|| {
        (Error::Unsupported("write_slice_inplace: element offset beyond i64::MAX".into()), true)
    })?;
    check_write_slice_offset(base_off as u64, total as u64).map_err(|e| (e, true))?;

    match write_slice_range_inplace(w, storage, base_off, bits, total, false) {
        Ok(()) => Ok(()),
        Err((err, 0)) => Err((err, true)),
        Err((err, modified_end)) => {
            if let Some(orig) = restore_on_err {
                let restored =
                    write_slice_range_inplace(w, storage, base_off, orig, modified_end, true)
                        .is_ok();
                Err((err, restored))
            } else {
                Err((err, false))
            }
        }
    }
}

/// Coalesced chunked 1-D in-place write-back of one contiguous `[rows, in_features]` slice via
/// `copy_into_b{16,32}` (`<= 16 MiB` staging per chunk, `commit_and_wait` per chunk).
pub(crate) fn write_slice_inplace(
    w: &Array,
    storage: &Storage,
    expert_base: usize,
    rows: usize,
    in_features: usize,
    bits: &RawSliceBits,
) -> Result<()> {
    write_slice_inplace_checked(w, storage, expert_base, rows, in_features, bits, None)
        .map_err(|(e, _)| e)
}

/// Stage `cols` into one tiny temporary [`Storage`] and scatter-write every column in-place into
/// `storage` via `copy_into_b{16,32}` inside a single Metal command buffer (`commit_and_wait`).
/// Write raw column bits in-place, returning `Err((err, submitted))` where `submitted` is `true`
/// iff the Metal command buffer was submitted via `commit_and_wait` (uncertain GPU state).
pub(crate) fn write_columns_inplace_checked(
    w: &Array,
    storage: &Storage,
    expert_base: usize,
    rows: usize,
    in_features: usize,
    cols: &[(usize, RawColumnBits)],
) -> std::result::Result<(), (Error, bool)> {
    if cols.is_empty() || rows == 0 {
        return Ok(());
    }
    let dt = w.dtype();
    let total_elems = cols
        .len()
        .checked_mul(rows)
        .ok_or_else(|| (Error::InvalidArgument("column write element count overflow".into()), false))?;
    let mut staging = Storage::alloc(total_elems * dt.size()).map_err(|e| (e, false))?;
    match dt.size() {
        4 => {
            let mut flat = Vec::with_capacity(total_elems);
            for (_, col_bits) in cols {
                let RawColumnBits::U32(v) = col_bits else {
                    return Err((Error::Internal("expected U32 bits for 32-bit weight".into()), false));
                };
                if v.len() != rows {
                    return Err((
                        Error::Internal(format!("column length {} != rows {rows}", v.len())),
                        false,
                    ));
                }
                flat.extend_from_slice(v);
            }
            staging.write(0, &flat).map_err(|e| (e, false))?;
        }
        _ => {
            let mut flat = Vec::with_capacity(total_elems);
            for (_, col_bits) in cols {
                let RawColumnBits::U16(v) = col_bits else {
                    return Err((Error::Internal("expected U16 bits for 16-bit weight".into()), false));
                };
                if v.len() != rows {
                    return Err((
                        Error::Internal(format!("column length {} != rows {rows}", v.len())),
                        false,
                    ));
                }
                flat.extend_from_slice(v);
            }
            staging.write(0, &flat).map_err(|e| (e, false))?;
        }
    }

    let ctx = crate::context().map_err(|e| (e, false))?;
    let kname = if dt.size() == 4 { "copy_into_b32" } else { "copy_into_b16" };
    let pso = ctx.pipeline(kname).map_err(|e| (e, false))?;
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| (Error::Unsupported("column height beyond u32::MAX".into()), false))?;
    let row_stride = i64::try_from(in_features)
        .map_err(|_| (Error::Unsupported("row stride beyond i64::MAX".into()), false))?;
    let base_off = w.offset() + expert_base;

    autorelease_pool(|| {
        let cb = ctx.queue.command_buffer().map_err(|e| (e, false))?;
        let enc = cb.compute_encoder().map_err(|e| (e, false))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, staging.buffer(), 0);
        enc.set_buffer(1, storage.buffer(), 0);
        for (ci, &(col, _)) in cols.iter().enumerate() {
            let mut a_strides = [0i64; MAX_DIMS];
            let mut b_strides = [0i64; MAX_DIMS];
            let mut shape = [1u32; MAX_DIMS];
            a_strides[0] = 1;
            b_strides[0] = row_stride;
            shape[0] = rows_u32;
            let layout = Layout2 {
                a_strides,
                b_strides,
                shape,
                a_off: (ci * rows) as i64,
                b_off: (base_off + col) as i64,
                ndim: 1,
                n: rows_u32,
            };
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        }
        enc.end_encoding();
        let res = cb.commit_and_wait().map_err(|e| (e, true));
        if take_test_fail(&WRITE_COLUMNS_TEST_FAIL_AFTER_SUBMIT) {
            res?;
            return Err((Error::Internal("write_columns_inplace: injected post-submit failure".into()), true));
        }
        res
    })
}

pub(crate) fn write_columns_inplace(
    w: &Array,
    storage: &Storage,
    expert_base: usize,
    rows: usize,
    in_features: usize,
    cols: &[(usize, RawColumnBits)],
) -> Result<()> {
    write_columns_inplace_checked(w, storage, expert_base, rows, in_features, cols).map_err(|(e, _)| e)
}

/// Write raw `u32` bits of one or more `F32` scalar elements in-place, returning
/// `Err((err, submitted))` where `submitted` is `true` iff `commit_and_wait` was called.
pub(crate) fn write_scalars_f32_inplace_checked(
    w: &Array,
    storage: &Storage,
    entries: &[(usize, u32)],
) -> std::result::Result<(), (Error, bool)> {
    if entries.is_empty() {
        return Ok(());
    }
    if w.dtype() != Dtype::F32 {
        return Err((
            Error::Unsupported(format!(
                "write_scalars_f32_inplace requires F32 tensor, got {:?}",
                w.dtype()
            )),
            false,
        ));
    }
    let mut staging = Storage::alloc(entries.len() * 4).map_err(|e| (e, false))?;
    let flat: Vec<u32> = entries.iter().map(|&(_, b)| b).collect();
    staging.write(0, &flat).map_err(|e| (e, false))?;

    let ctx = crate::context().map_err(|e| (e, false))?;
    let pso = ctx.pipeline("copy_into_b32").map_err(|e| (e, false))?;
    let base_off = w.offset();

    autorelease_pool(|| {
        let cb = ctx.queue.command_buffer().map_err(|e| (e, false))?;
        let enc = cb.compute_encoder().map_err(|e| (e, false))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, staging.buffer(), 0);
        enc.set_buffer(1, storage.buffer(), 0);
        for (ci, &(idx, _)) in entries.iter().enumerate() {
            let mut a_strides = [0i64; MAX_DIMS];
            let mut b_strides = [0i64; MAX_DIMS];
            let shape = [1u32; MAX_DIMS];
            a_strides[0] = 1;
            b_strides[0] = 1;
            let layout = Layout2 {
                a_strides,
                b_strides,
                shape,
                a_off: ci as i64,
                b_off: (base_off + idx) as i64,
                ndim: 1,
                n: 1,
            };
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
        }
        enc.end_encoding();
        let res = cb.commit_and_wait().map_err(|e| (e, true));
        if take_test_fail(&WRITE_SCALARS_TEST_FAIL_AFTER_SUBMIT) {
            res?;
            return Err((Error::Internal("write_scalars_f32_inplace: injected post-submit failure".into()), true));
        }
        res
    })
}

/// Write raw `u32` bits of one or more `F32` scalar elements in-place into a 1-D `F32` tensor
/// (`down_exps_scale`) via `copy_into_b32` in one command buffer (`commit_and_wait`).
pub(crate) fn write_scalars_f32_inplace(
    w: &Array,
    storage: &Storage,
    entries: &[(usize, u32)],
) -> Result<()> {
    write_scalars_f32_inplace_checked(w, storage, entries).map_err(|(e, _)| e)
}
