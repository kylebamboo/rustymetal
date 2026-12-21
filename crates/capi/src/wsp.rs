//! Generation-safe C ABI for Weight-Space Patching (`rx_wsp_session_handle`).
//!
//! Strict lock hierarchy:
//! 1. `wsp_sessions()` registry mutex -> clone `Arc<Mutex<WspSessionSlot>>` and immediately drop
//!    registry lock.
//! 2. `WspSessionSlot` mutex.
//! 3. `ModelSlot::lock` (`read` for forward/probe/locate, `write` for apply/rollback/free).
//!
//! Zero gradient / backward / VJP / optimizer symbols are exported.

use super::{
    FfiError, ModelSlot, Registry, ffi_guard, llama_models, read_slice, write_out, write_slice,
    wsp_sessions,
};
use rustmlx::wsp::{
    ColumnTarget, EditOp, ExpertTarget, WeightEditSession, locate_attention_heads,
    locate_down_proj_columns, locate_moe_expert_columns,
};
use std::ffi::c_char;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

const BUDGET_EXHAUSTED_MSG: &str = "forward budget exhausted";
const POISONED_MSG: &str = "model lock poisoned; rollback or free the WSP session to recover";

pub(crate) struct WspSessionSlot {
    pub(crate) model_slot: Arc<ModelSlot>,
    pub(crate) expected_epoch: u64,
    pub(crate) session: WeightEditSession,
    pub(crate) forward_budget: u64,
    pub(crate) forwards_used: u64,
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

fn parse_target(code: i32) -> std::result::Result<ColumnTarget, FfiError> {
    match code {
        0 => Ok(ColumnTarget::AttnOut),
        1 => Ok(ColumnTarget::DenseMlp),
        2 => Ok(ColumnTarget::SharedExpert),
        other => Err(FfiError::InvalidArg(format!(
            "invalid rx_wsp_target_t {other} (expected 0=attn_out, 1=dense_mlp, 2=shared_expert)"
        ))),
    }
}

fn parse_expert_target(code: i32) -> std::result::Result<ExpertTarget, FfiError> {
    match code {
        0 => Ok(ExpertTarget::MoeDown),
        1 => Ok(ExpertTarget::Gemma4MoeDown),
        other => Err(FfiError::InvalidArg(format!(
            "invalid rx_wsp_expert_target_t {other} (expected 0=moe_down, 1=gemma4_moe_down)"
        ))),
    }
}

unsafe fn read_edit_opts(ptr: *const RxWspEditOpts) -> std::result::Result<RxWspEditOpts, FfiError> {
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
            return Err(FfiError::Rustmlx(rustmlx::Error::Unsupported(format!(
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

fn check_finite_f32(xs: &[f32], name: &str) -> std::result::Result<(), FfiError> {
    if xs.iter().any(|v| !v.is_finite()) {
        return Err(FfiError::InvalidArg(format!("{name} contains non-finite float")));
    }
    Ok(())
}

fn check_finite_f64(xs: &[f64], name: &str) -> std::result::Result<(), FfiError> {
    if xs.iter().any(|v| !v.is_finite()) {
        return Err(FfiError::InvalidArg(format!("{name} contains non-finite double")));
    }
    Ok(())
}

fn consume_budget(slot: &mut WspSessionSlot, cost: u64) -> std::result::Result<(), FfiError> {
    if slot.forwards_used.saturating_add(cost) > slot.forward_budget {
        return Err(FfiError::BudgetExceeded(BUDGET_EXHAUSTED_MSG.into()));
    }
    slot.forwards_used += cost;
    Ok(())
}

fn apply_op_locked(slot: &mut WspSessionSlot, op: &EditOp) -> std::result::Result<(), FfiError> {
    let mut model = slot
        .model_slot
        .lock
        .write()
        .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
    let cur_epoch = slot.model_slot.epoch.load(Ordering::SeqCst);
    if cur_epoch != slot.expected_epoch {
        return Err(FfiError::InvalidArg(
            "model epoch changed outside WSP session".into(),
        ));
    }
    slot.session.apply(&mut model, op)?;
    let next_epoch = slot.model_slot.epoch.fetch_add(1, Ordering::SeqCst) + 1;
    slot.expected_epoch = next_epoch;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_edit_opts_default(
    out: *mut RxWspEditOpts,
    struct_size: usize,
) -> i32 {
    ffi_guard(|| {
        let ours = std::mem::size_of::<RxWspEditOpts>();
        if !(RX_WSP_EDIT_OPTS_V1_SIZE..=RX_WSP_OPTS_MAX_SIZE).contains(&struct_size) {
            return Err(FfiError::InvalidArg(format!(
                "rx_wsp_edit_opts_t struct_size {struct_size} out of range [{RX_WSP_EDIT_OPTS_V1_SIZE}, {RX_WSP_OPTS_MAX_SIZE}]"
            )));
        }
        let size32 = u32::try_from(struct_size)
            .map_err(|_| FfiError::InvalidArg("struct_size overflow".into()))?;
        if struct_size > ours {
            // SAFETY: `write_slice` validates `out` and byte bounds for `struct_size`.
            unsafe { write_slice(out.cast::<u8>(), &vec![0u8; struct_size], "out")? };
        }
        let def = RxWspEditOpts {
            struct_size: size32,
            reserved: 0,
            norm_preserving: 0,
            scalar: 1.0,
            expert: 0,
        };
        // SAFETY: `write_out` checks `out` for non-null and alignment.
        unsafe { write_out(out, def, "out") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_session_new(
    model: u64,
    max_forwards: u64,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() || !out_handle.is_aligned() {
            return Err(FfiError::InvalidArg("out_handle is null or unaligned".into()));
        }
        if max_forwards == 0 {
            return Err(FfiError::InvalidArg("max_forwards must be >= 1".into()));
        }
        let model_slot = llama_models().get_cloned(model)?;
        let session_id = Registry::<Arc<Mutex<WspSessionSlot>>>::next_id();
        if model_slot
            .active_wsp_session
            .compare_exchange(0, session_id, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(FfiError::Rustmlx(rustmlx::Error::Unsupported(
                "model already has an active WSP edit session".into(),
            )));
        }

        let init_res = (|| -> std::result::Result<(WeightEditSession, u64), FfiError> {
            let guard = model_slot
                .lock
                .read()
                .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
            let epoch = model_slot.epoch.load(Ordering::SeqCst);
            let session = WeightEditSession::new(&guard)?;
            Ok((session, epoch))
        })();

        let (session, expected_epoch) = match init_res {
            Ok(pair) => pair,
            Err(e) => {
                model_slot.active_wsp_session.store(0, Ordering::SeqCst);
                return Err(e);
            }
        };

        let entry = Arc::new(Mutex::new(WspSessionSlot {
            model_slot,
            expected_epoch,
            session,
            forward_budget: max_forwards,
            forwards_used: 0,
        }));
        wsp_sessions().insert_with_id(session_id, entry);
        // SAFETY: `out_handle` verified non-null and aligned above.
        unsafe { write_out(out_handle, session_id, "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_session_free(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().remove(handle)?;
        let mut slot = entry.lock().unwrap_or_else(|e| e.into_inner());
        let model_slot = slot.model_slot.clone();
        let was_poisoned = model_slot.lock.is_poisoned();
        let mut model = model_slot.lock.write().unwrap_or_else(|e| e.into_inner());

        let mut rolled_any = false;
        let mut rb_err: Option<FfiError> = None;
        while slot.session.open_snapshots() > 0 {
            match slot.session.rollback(&mut model) {
                Ok(true) => rolled_any = true,
                Ok(false) => break,
                Err(e) => {
                    rb_err = Some(e.into());
                    break;
                }
            }
        }
        if rolled_any || was_poisoned {
            model_slot.epoch.fetch_add(1, Ordering::SeqCst);
        }
        drop(model);
        if was_poisoned && rb_err.is_none() {
            model_slot.lock.clear_poison();
        }
        model_slot.active_wsp_session.store(0, Ordering::SeqCst);
        if let Some(err) = rb_err {
            return Err(err);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_forwards_remaining(handle: u64, out_remaining: *mut u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let rem = slot.forward_budget.saturating_sub(slot.forwards_used);
        // SAFETY: `write_out` validates `out_remaining` for non-null and alignment.
        unsafe { write_out(out_remaining, rem, "out_remaining") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_snapshot(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        slot.session.snapshot();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_commit(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let _ = slot.session.commit();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_rollback(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().unwrap_or_else(|e| e.into_inner());
        let model_slot = slot.model_slot.clone();
        let was_poisoned = model_slot.lock.is_poisoned();
        let mut model = model_slot.lock.write().unwrap_or_else(|e| e.into_inner());
        let rolled = slot.session.rollback(&mut model)?;
        if rolled || was_poisoned {
            let next_epoch = model_slot.epoch.fetch_add(1, Ordering::SeqCst) + 1;
            slot.expected_epoch = next_epoch;
        }
        drop(model);
        if was_poisoned {
            model_slot.lock.clear_poison();
        }
        Ok(())
    })
}

fn write_col_scores_out(
    scores: Vec<rustmlx::wsp::ColumnScore>,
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

fn lock_session(
    entry: &Arc<Mutex<WspSessionSlot>>,
) -> std::result::Result<std::sync::MutexGuard<'_, WspSessionSlot>, FfiError> {
    entry
        .lock()
        .map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_locate_down_proj_columns(
    handle: u64,
    layer: usize,
    target: i32,
    d_res: *const f64,
    d_len: usize,
    mean_act_neg: *const f64,
    mean_act_pos: *const f64,
    act_len: usize,
    top_k: usize,
    out_scores: *mut RxWspColumnScore,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        let tgt = parse_target(target)?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(d_res, d_len, "d_res")? };
        check_finite_f64(d_slice, "d_res")?;
        let (neg_opt, pos_opt) = if mean_act_neg.is_null() && mean_act_pos.is_null() && act_len == 0 {
            (None, None)
        } else {
            // SAFETY: `read_slice` checks non-null, alignment, and byte bounds.
            let neg = unsafe { read_slice(mean_act_neg, act_len, "mean_act_neg")? };
            // SAFETY: `read_slice` checks non-null, alignment, and byte bounds.
            let pos = unsafe { read_slice(mean_act_pos, act_len, "mean_act_pos")? };
            check_finite_f64(neg, "mean_act_neg")?;
            check_finite_f64(pos, "mean_act_pos")?;
            (Some(neg), Some(pos))
        };
        let entry = wsp_sessions().get_cloned(handle)?;
        let slot = lock_session(&entry)?;
        let model = slot.model_slot.lock.read().map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        let scores = locate_down_proj_columns(&model, layer, tgt, d_slice, neg_opt, pos_opt, top_k)?;
        write_col_scores_out(scores, out_scores, capacity, out_len)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_locate_attention_heads(
    handle: u64,
    layer: usize,
    d_res: *const f64,
    d_len: usize,
    neg_head_mass: *const f64,
    pos_head_mass: *const f64,
    num_heads: usize,
    top_k: usize,
    out_scores: *mut RxWspHeadScore,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(d_res, d_len, "d_res")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let neg = unsafe { read_slice(neg_head_mass, num_heads, "neg_head_mass")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let pos = unsafe { read_slice(pos_head_mass, num_heads, "pos_head_mass")? };
        check_finite_f64(d_slice, "d_res")?;
        check_finite_f64(neg, "neg_head_mass")?;
        check_finite_f64(pos, "pos_head_mass")?;
        let entry = wsp_sessions().get_cloned(handle)?;
        let slot = lock_session(&entry)?;
        let model = slot.model_slot.lock.read().map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        let c_scores: Vec<RxWspHeadScore> = locate_attention_heads(&model, layer, d_slice, neg, pos, top_k)?
            .into_iter()
            .map(|h| RxWspHeadScore { layer: h.layer as u64, head: h.head as u64, score: h.score })
            .collect();
        // SAFETY: `write_out` checks alignment and non-null.
        unsafe { write_out(out_len, c_scores.len(), "out_len")? };
        if out_scores.is_null() && capacity == 0 {
            return Ok(());
        }
        if capacity < c_scores.len() {
            return Err(FfiError::InvalidArg(format!("out_scores capacity {capacity} < {}", c_scores.len())));
        }
        // SAFETY: `write_slice` validates `out_scores` non-null, alignment, and bounds.
        unsafe { write_slice(out_scores, &c_scores, "out_scores") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_locate_moe_expert_columns(
    handle: u64,
    layer: usize,
    target: i32,
    d_res: *const f64,
    d_len: usize,
    neg_tokens: *const u32,
    neg_len: usize,
    pos_tokens: *const u32,
    pos_len: usize,
    top_k: usize,
    out_scores: *mut RxWspColumnScore,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        let tgt = parse_expert_target(target)?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(d_res, d_len, "d_res")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let neg_toks = unsafe { read_slice(neg_tokens, neg_len, "neg_tokens")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let pos_toks = unsafe { read_slice(pos_tokens, pos_len, "pos_tokens")? };
        check_finite_f64(d_slice, "d_res")?;
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = lock_session(&entry)?;
        consume_budget(&mut slot, 2)?;
        let model = slot.model_slot.lock.read().map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        let neg_taps = model.mlp_activations_at(neg_toks, &[layer], None, 1)?;
        let pos_taps = model.mlp_activations_at(pos_toks, &[layer], None, 1)?;
        let scores = locate_moe_expert_columns(&model, layer, tgt, d_slice, &neg_taps[0], &pos_taps[0], top_k)?;
        write_col_scores_out(scores, out_scores, capacity, out_len)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_apply_project_columns(
    handle: u64,
    layer: usize,
    target: i32,
    cols: *const usize,
    cols_len: usize,
    dir_f32: *const f32,
    dir_len: usize,
    opts: *const RxWspEditOpts,
) -> i32 {
    ffi_guard(|| {
        let tgt = parse_target(target)?;
        // SAFETY: `read_edit_opts` validates non-null, alignment, `struct_size`, and `reserved == 0`.
        let o = unsafe { read_edit_opts(opts)? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let c_slice = unsafe { read_slice(cols, cols_len, "cols")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(dir_f32, dir_len, "dir_f32")? };
        check_finite_f32(d_slice, "dir_f32")?;

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let op = EditOp::ProjectColumns {
            layer,
            target: tgt,
            cols: c_slice.to_vec(),
            dir_f32: d_slice.to_vec(),
            alpha: o.scalar,
            norm_preserving: o.norm_preserving != 0,
        };
        apply_op_locked(&mut slot, &op)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_apply_scale_columns(
    handle: u64,
    layer: usize,
    target: i32,
    cols: *const usize,
    cols_len: usize,
    scale: f32,
) -> i32 {
    ffi_guard(|| {
        if !scale.is_finite() {
            return Err(FfiError::InvalidArg(format!("scale must be finite, got {scale}")));
        }
        let tgt = parse_target(target)?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let c_slice = unsafe { read_slice(cols, cols_len, "cols")? };

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let op = EditOp::ScaleColumns { layer, target: tgt, cols: c_slice.to_vec(), scale };
        apply_op_locked(&mut slot, &op)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_apply_scale_attention_head(
    handle: u64,
    layer: usize,
    head: usize,
    scale: f32,
) -> i32 {
    ffi_guard(|| {
        if !scale.is_finite() {
            return Err(FfiError::InvalidArg(format!("scale must be finite, got {scale}")));
        }
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let op = EditOp::ScaleAttentionHead { layer, head, scale };
        apply_op_locked(&mut slot, &op)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_apply_project_expert_columns(
    handle: u64,
    layer: usize,
    target: i32,
    cols: *const usize,
    cols_len: usize,
    dir_f32: *const f32,
    dir_len: usize,
    opts: *const RxWspEditOpts,
) -> i32 {
    ffi_guard(|| {
        let tgt = parse_expert_target(target)?;
        // SAFETY: `read_edit_opts` validates non-null, alignment, `struct_size`, and `reserved == 0`.
        let o = unsafe { read_edit_opts(opts)? };
        let expert = usize::try_from(o.expert)
            .map_err(|_| FfiError::InvalidArg("expert index does not fit size_t".into()))?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let c_slice = unsafe { read_slice(cols, cols_len, "cols")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(dir_f32, dir_len, "dir_f32")? };
        check_finite_f32(d_slice, "dir_f32")?;

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let op = EditOp::ProjectExpertColumns {
            layer,
            target: tgt,
            expert,
            cols: c_slice.to_vec(),
            dir_f32: d_slice.to_vec(),
            alpha: o.scalar,
            norm_preserving: o.norm_preserving != 0,
        };
        apply_op_locked(&mut slot, &op)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_apply_scale_expert_columns(
    handle: u64,
    layer: usize,
    target: i32,
    expert: usize,
    cols: *const usize,
    cols_len: usize,
    scale: f32,
) -> i32 {
    ffi_guard(|| {
        if !scale.is_finite() {
            return Err(FfiError::InvalidArg(format!("scale must be finite, got {scale}")));
        }
        let tgt = parse_expert_target(target)?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let c_slice = unsafe { read_slice(cols, cols_len, "cols")? };

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let op = EditOp::ScaleExpertColumns { layer, target: tgt, expert, cols: c_slice.to_vec(), scale };
        apply_op_locked(&mut slot, &op)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_generate_greedy(
    handle: u64,
    prompt: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    stop_tokens: *const u32,
    stop_len: usize,
    out_tokens: *mut u32,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let pr = unsafe { read_slice(prompt, prompt_len, "prompt")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let stop = unsafe { read_slice(stop_tokens, stop_len, "stop_tokens")? };
        if capacity < max_new_tokens {
            return Err(FfiError::InvalidArg(format!(
                "out_tokens capacity {capacity} < max_new_tokens {max_new_tokens}"
            )));
        }

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        consume_budget(&mut slot, 1)?;
        let model = slot
            .model_slot
            .lock
            .read()
            .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        let generated = model.generate_greedy(pr, max_new_tokens, stop, |_| {})?;
        // SAFETY: `write_out` checks alignment and non-null.
        unsafe { write_out(out_len, generated.len(), "out_len")? };
        // SAFETY: `write_slice` validates `out_tokens` non-null, alignment, and bounds.
        unsafe { write_slice(out_tokens, &generated, "out_tokens") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_export_edits_json(
    handle: u64,
    out_buf: *mut c_char,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        let entry = wsp_sessions().get_cloned(handle)?;
        let slot = entry.lock().map_err(|_| FfiError::Internal("WSP session mutex poisoned".into()))?;
        let text = slot.session.edits_json();
        let bytes = text.as_bytes();
        // SAFETY: `write_out` checks alignment and non-null.
        unsafe { write_out(out_len, bytes.len(), "out_len")? };
        if out_buf.is_null() && capacity == 0 {
            return Ok(());
        }
        if capacity < bytes.len() {
            return Err(FfiError::InvalidArg(format!(
                "out_buf capacity {capacity} < edits json length {}",
                bytes.len()
            )));
        }
        // SAFETY: `write_slice` validates `out_buf` non-null, alignment, and bounds.
        unsafe { write_slice(out_buf.cast::<u8>(), bytes, "out_buf")? };
        if capacity > bytes.len() {
            // SAFETY: `out_buf` is non-null with `capacity > bytes.len()`, NUL-terminating in range.
            unsafe { out_buf.add(bytes.len()).write(0) };
        }
        Ok(())
    })
}
