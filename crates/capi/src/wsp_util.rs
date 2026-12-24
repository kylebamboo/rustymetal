//! Internal FFI types, RAII session guard, and validation helpers for `wsp.rs`.

use super::{FfiError, ModelSlot, read_slice, write_out, write_slice};
use rustymetal::wsp::{ColumnScore, ColumnTarget, EditOp, ExpertTarget, WeightEditSession};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

pub(crate) const BUDGET_EXHAUSTED_MSG: &str = "forward budget exhausted";
pub(crate) const POISONED_MSG: &str =
    "model lock poisoned; rollback or free the WSP session to recover";

pub(crate) struct WspSessionSlot {
    pub(crate) model_slot: Arc<ModelSlot>,
    pub(crate) expected_epoch: u64,
    pub(crate) session: WeightEditSession,
    pub(crate) forward_budget: u64,
    pub(crate) forwards_used: u64,
    pub(crate) closed: bool,
}

/// Unwind-safe RAII guard that resets `ModelSlot::active_wsp_session` to `0` unless disarmed.
pub(crate) struct ActiveSessionGuard {
    model_slot: Option<Arc<ModelSlot>>,
}

impl ActiveSessionGuard {
    pub(crate) fn new(model_slot: Arc<ModelSlot>) -> Self {
        Self { model_slot: Some(model_slot) }
    }

    pub(crate) fn disarm(&mut self) {
        self.model_slot = None;
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        if let Some(slot) = self.model_slot.take() {
            slot.active_wsp_session.store(0, Ordering::SeqCst);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RxWspColumnScore {
    pub layer: u64,
    pub expert: u64,
    pub col: u64,
    pub score: f64,
    pub has_expert: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RxWspHeadScore {
    pub layer: u64,
    pub head: u64,
    pub score: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RxWspEditOpts {
    pub struct_size: u32,
    pub reserved: u32,
    pub norm_preserving: u32,
    pub scalar: f32,
    pub expert: u64,
}

pub const RX_WSP_COLUMN_SCORE_V1_SIZE: usize = 40;
pub const RX_WSP_HEAD_SCORE_V1_SIZE: usize = 24;
pub const RX_WSP_EDIT_OPTS_V1_SIZE: usize = 24;
pub const RX_WSP_OPTS_MAX_SIZE: usize = 64 * 1024;

const _: () = assert!(std::mem::size_of::<RxWspColumnScore>() == RX_WSP_COLUMN_SCORE_V1_SIZE);
const _: () = assert!(std::mem::size_of::<RxWspHeadScore>() == RX_WSP_HEAD_SCORE_V1_SIZE);
const _: () = assert!(std::mem::size_of::<RxWspEditOpts>() == RX_WSP_EDIT_OPTS_V1_SIZE);

pub(crate) fn parse_target(code: i32) -> std::result::Result<ColumnTarget, FfiError> {
    match code {
        0 => Ok(ColumnTarget::AttnOut),
        1 => Ok(ColumnTarget::DenseMlp),
        2 => Ok(ColumnTarget::SharedExpert),
        other => Err(FfiError::InvalidArg(format!(
            "invalid rx_wsp_target_t {other} (expected 0=attn_out, 1=dense_mlp, 2=shared_expert)"
        ))),
    }
}

pub(crate) fn parse_expert_target(code: i32) -> std::result::Result<ExpertTarget, FfiError> {
    match code {
        0 => Ok(ExpertTarget::MoeDown),
        1 => Ok(ExpertTarget::Gemma4MoeDown),
        other => Err(FfiError::InvalidArg(format!(
            "invalid rx_wsp_expert_target_t {other} (expected 0=moe_down, 1=gemma4_moe_down)"
        ))),
    }
}

pub(crate) unsafe fn read_edit_opts(
    ptr: *const RxWspEditOpts,
) -> std::result::Result<RxWspEditOpts, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::InvalidArg("opts pointer is null".into()));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::InvalidArg("opts pointer is unaligned".into()));
    }
    // SAFETY: Non-null and aligned; caller promises at least leading `struct_size`.
    let size = unsafe { ptr.cast::<u32>().read() } as usize;
    let ours = std::mem::size_of::<RxWspEditOpts>();
    if size < RX_WSP_EDIT_OPTS_V1_SIZE {
        return Err(FfiError::InvalidArg(format!(
            "rx_wsp_edit_opts_t.struct_size {size} < {RX_WSP_EDIT_OPTS_V1_SIZE}"
        )));
    }
    if size > RX_WSP_OPTS_MAX_SIZE {
        return Err(FfiError::InvalidArg(format!(
            "rx_wsp_edit_opts_t.struct_size {size} > {RX_WSP_OPTS_MAX_SIZE}"
        )));
    }
    if size > ours {
        // SAFETY: Caller guarantees `size` readable bytes; `read_slice` validates bounds.
        let all = unsafe { read_slice(ptr.cast::<u8>(), size, "opts")? };
        if all[ours..].iter().any(|&b| b != 0) {
            return Err(FfiError::RustyMetal(rustymetal::Error::Unsupported(format!(
                "rx_wsp_edit_opts_t has non-zero fields past byte {ours}"
            ))));
        }
    }
    // SAFETY: Non-null, aligned, at least `ours` readable bytes of plain data.
    let opts = unsafe { ptr.read() };
    if opts.reserved != 0 {
        return Err(FfiError::InvalidArg("rx_wsp_edit_opts_t.reserved must be 0".into()));
    }
    if opts.norm_preserving > 1 {
        return Err(FfiError::InvalidArg(format!(
            "rx_wsp_edit_opts_t.norm_preserving must be 0 or 1, got {}",
            opts.norm_preserving
        )));
    }
    if !opts.scalar.is_finite() {
        return Err(FfiError::InvalidArg(format!(
            "rx_wsp_edit_opts_t.scalar must be finite, got {}",
            opts.scalar
        )));
    }
    Ok(opts)
}

pub(crate) fn check_finite_f32(xs: &[f32], name: &str) -> std::result::Result<(), FfiError> {
    if xs.iter().any(|v| !v.is_finite()) {
        return Err(FfiError::InvalidArg(format!("{name} contains non-finite float")));
    }
    Ok(())
}

pub(crate) fn check_finite_f64(xs: &[f64], name: &str) -> std::result::Result<(), FfiError> {
    if xs.iter().any(|v| !v.is_finite()) {
        return Err(FfiError::InvalidArg(format!("{name} contains non-finite double")));
    }
    Ok(())
}

pub(crate) use super::check_out_ptr;

pub(crate) fn check_out_buf<T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> std::result::Result<(), FfiError> {
    if len == 0 {
        return Ok(());
    }
    check_out_ptr(ptr, name)?;
    if len.checked_mul(std::mem::size_of::<T>()).is_none_or(|b| b > isize::MAX as usize) {
        return Err(FfiError::InvalidArg(format!("{name} byte length overflows isize::MAX")));
    }
    Ok(())
}

pub(crate) fn lock_session(
    entry: &Arc<Mutex<WspSessionSlot>>,
    handle: u64,
) -> std::result::Result<MutexGuard<'_, WspSessionSlot>, FfiError> {
    let slot = entry
        .lock()
        .map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
    if slot.closed {
        return Err(FfiError::InvalidHandle(format!("unknown or freed handle {handle}")));
    }
    Ok(slot)
}

pub(crate) fn consume_budget(
    slot: &mut WspSessionSlot,
    cost: u64,
) -> std::result::Result<(), FfiError> {
    if slot.forwards_used.saturating_add(cost) > slot.forward_budget {
        return Err(FfiError::BudgetExceeded(BUDGET_EXHAUSTED_MSG.into()));
    }
    slot.forwards_used += cost;
    Ok(())
}

pub(crate) fn create_session_for_model(
    model_slot: &ModelSlot,
) -> std::result::Result<(WeightEditSession, u64), FfiError> {
    let mut guard = model_slot
        .lock
        .write()
        .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
    rustymetal::wsp::check_wsp_supported(&guard)?;
    if guard.inkling2.is_some() {
        let _ = rustymetal::wsp::detach_mapped_float_wsp_targets(&mut guard)?;
    }
    let epoch = model_slot.epoch.load(Ordering::SeqCst);
    let session = WeightEditSession::new(&guard)?;
    Ok((session, epoch))
}

pub(crate) fn apply_op_locked(
    slot: &mut WspSessionSlot,
    op: &EditOp,
) -> std::result::Result<(), FfiError> {
    let mut model = slot
        .model_slot
        .lock
        .write()
        .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
    if slot.model_slot.epoch.load(Ordering::SeqCst) != slot.expected_epoch {
        return Err(FfiError::InvalidArg("model epoch changed outside WSP session".into()));
    }
    let before = model.wsp_edit_epoch();
    if let Err(e) = slot.session.apply(&mut model, op) {
        if model.wsp_edit_epoch() != before {
            slot.model_slot.wsp_dirty.store(model.wsp_mutated(), Ordering::SeqCst);
            slot.expected_epoch = slot.model_slot.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        }
        return Err(e.into());
    }
    slot.model_slot.wsp_dirty.store(model.wsp_mutated(), Ordering::SeqCst);
    slot.expected_epoch = slot.model_slot.epoch.fetch_add(1, Ordering::SeqCst) + 1;
    Ok(())
}

pub(crate) fn write_col_scores_out(
    scores: Vec<ColumnScore>,
    out_scores: *mut RxWspColumnScore,
    capacity: usize,
    out_len: *mut usize,
) -> std::result::Result<(), FfiError> {
    let c_scores: Vec<RxWspColumnScore> = scores
        .into_iter()
        .map(|c| RxWspColumnScore {
            layer: c.layer as u64,
            expert: c.expert.unwrap_or(0) as u64,
            col: c.col as u64,
            score: c.score,
            has_expert: u32::from(c.expert.is_some()),
            reserved: 0,
        })
        .collect();
    // SAFETY: `write_out` checks alignment and non-null.
    unsafe { write_out(out_len, c_scores.len(), "out_len")? };
    if out_scores.is_null() && capacity == 0 {
        return Ok(());
    }
    if capacity < c_scores.len() {
        return Err(FfiError::InvalidArg(format!(
            "out_scores capacity {capacity} < {}",
            c_scores.len()
        )));
    }
    // SAFETY: `write_slice` validates `out_scores` non-null, alignment, and bounds.
    unsafe { write_slice(out_scores, &c_scores, "out_scores") }
}
