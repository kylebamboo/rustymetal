//! Generation-safe C ABI for Weight-Space Patching (`rx_wsp_session_handle`).
//!
//! Strict lock hierarchy:
//! 1. `wsp_sessions()` registry mutex -> clone `Arc<Mutex<WspSessionSlot>>` and immediately drop
//!    registry lock.
//! 2. `WspSessionSlot` mutex (rejects `slot.closed` with `RX_ERR_INVALID_HANDLE`).
//! 3. `ModelSlot::lock` (`read` for forward/probe/locate, `write` for apply/rollback/free).
//!
//! Zero gradient / backward / VJP / optimizer symbols are exported.

pub use super::wsp_util::{
    RX_WSP_EDIT_OPTS_V1_SIZE, RX_WSP_OPTS_MAX_SIZE, RxWspColumnScore, RxWspEditOpts, RxWspHeadScore,
};
pub(crate) use super::wsp_util::WspSessionSlot;

use super::wsp_util::{
    ActiveSessionGuard, POISONED_MSG, apply_op_locked, check_finite_f32, check_finite_f64,
    check_out_buf, check_out_ptr, consume_budget, create_session_for_model, lock_session,
    parse_expert_target, parse_target, read_edit_opts, write_col_scores_out,
};
use super::{
    FfiError, Registry, ffi_guard, llama_models, read_slice, write_out, write_slice, wsp_sessions,
};
use rustymetal::wsp::{
    EditOp, locate_attention_heads, locate_down_proj_columns, locate_moe_expert_columns,
};
use std::ffi::c_char;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_edit_opts_default(
    out: *mut RxWspEditOpts,
    struct_size: usize,
) -> i32 {
    ffi_guard(|| {
        check_out_ptr(out, "out")?;
        let ours = std::mem::size_of::<RxWspEditOpts>();
        if !(RX_WSP_EDIT_OPTS_V1_SIZE..=RX_WSP_OPTS_MAX_SIZE).contains(&struct_size) {
            return Err(FfiError::InvalidArg(format!(
                "rx_wsp_edit_opts_t struct_size {struct_size} out of range [{RX_WSP_EDIT_OPTS_V1_SIZE}, {RX_WSP_OPTS_MAX_SIZE}]"
            )));
        }
        let size32 = u32::try_from(struct_size)
            .map_err(|_| FfiError::InvalidArg("struct_size overflow".into()))?;
        if struct_size > ours {
            // SAFETY: `out` checked non-null & aligned above; `write_slice` checks byte bounds.
            unsafe { write_slice(out.cast::<u8>(), &vec![0u8; struct_size], "out")? };
        }
        let def = RxWspEditOpts {
            struct_size: size32,
            reserved: 0,
            norm_preserving: 0,
            scalar: 1.0,
            expert: 0,
        };
        // SAFETY: `out` checked non-null and aligned above.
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
        check_out_ptr(out_handle, "out_handle")?;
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
            return Err(FfiError::RustyMetal(rustymetal::Error::Unsupported(
                "model already has an active WSP edit session".into(),
            )));
        }
        let mut active_guard = ActiveSessionGuard::new(model_slot.clone());

        let (session, expected_epoch) = create_session_for_model(&model_slot)?;

        let entry = Arc::new(Mutex::new(WspSessionSlot {
            model_slot,
            expected_epoch,
            session,
            forward_budget: max_forwards,
            forwards_used: 0,
            closed: false,
        }));
        wsp_sessions().insert_with_id(session_id, entry);
        active_guard.disarm();
        // SAFETY: `out_handle` verified non-null and aligned above.
        unsafe { write_out(out_handle, session_id, "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_session_free(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().remove(handle)?;
        let mut slot = entry.lock().unwrap_or_else(|e| e.into_inner());
        slot.closed = true;
        let model_slot = slot.model_slot.clone();
        let _active_guard = ActiveSessionGuard::new(model_slot.clone());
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
        model_slot.wsp_dirty.store(model.wsp_mutated(), Ordering::SeqCst);
        model_slot.epoch.fetch_add(1, Ordering::SeqCst);
        drop(model);
        if was_poisoned && rolled_any && rb_err.is_none() {
            model_slot.lock.clear_poison();
        }
        drop(_active_guard);
        drop(slot);
        if let Some(err) = rb_err {
            return Err(err);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_forwards_remaining(handle: u64, out_remaining: *mut u64) -> i32 {
    ffi_guard(|| {
        check_out_ptr(out_remaining, "out_remaining")?;
        let entry = wsp_sessions().get_cloned(handle)?;
        let slot = lock_session(&entry, handle)?;
        let rem = slot.forward_budget.saturating_sub(slot.forwards_used);
        // SAFETY: `write_out` validates `out_remaining` for non-null and alignment.
        unsafe { write_out(out_remaining, rem, "out_remaining") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_snapshot(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        lock_session(&entry, handle)?.session.snapshot();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_commit(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let _ = lock_session(&entry, handle)?.session.commit();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_rollback(handle: u64) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let sess_poisoned = entry.is_poisoned();
        let mut slot = entry.lock().unwrap_or_else(|e| e.into_inner());
        if slot.closed {
            return Err(FfiError::InvalidHandle(format!("unknown or freed handle {handle}")));
        }
        let model_slot = slot.model_slot.clone();
        let was_poisoned = model_slot.lock.is_poisoned();
        let mut model = model_slot.lock.write().unwrap_or_else(|e| e.into_inner());
        let before = model.wsp_edit_epoch();
        let rolled = match slot.session.rollback(&mut model) {
            Ok(rolled) => rolled,
            Err(e) => {
                if model.wsp_edit_epoch() != before {
                    model_slot.wsp_dirty.store(model.wsp_mutated(), Ordering::SeqCst);
                    let prev = model_slot.epoch.fetch_add(1, Ordering::SeqCst);
                    if slot.expected_epoch == prev {
                        slot.expected_epoch = prev + 1;
                    }
                }
                return Err(e.into());
            }
        };
        if was_poisoned && !rolled {
            return Err(FfiError::Internal(
                "cannot recover poisoned model without an open snapshot".into(),
            ));
        }
        if rolled {
            model_slot.wsp_dirty.store(model.wsp_mutated(), Ordering::SeqCst);
            let next_epoch = model_slot.epoch.fetch_add(1, Ordering::SeqCst) + 1;
            slot.expected_epoch = next_epoch;
        }
        drop(model);
        if was_poisoned && rolled {
            model_slot.lock.clear_poison();
        }
        drop(slot);
        if sess_poisoned {
            entry.clear_poison();
        }
        Ok(())
    })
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
        check_out_ptr(out_len, "out_len")?;
        check_out_buf(out_scores, capacity, "out_scores")?;
        let tgt = parse_target(target)?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(d_res, d_len, "d_res")? };
        check_finite_f64(d_slice, "d_res")?;
        if mean_act_neg.is_null() != mean_act_pos.is_null() {
            return Err(FfiError::InvalidArg(
                "mean_act_neg/pos must both be null or non-null".into(),
            ));
        }
        let (neg_opt, pos_opt) = if mean_act_neg.is_null() && mean_act_pos.is_null() && act_len == 0
        {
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
        let slot = lock_session(&entry, handle)?;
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
        check_out_ptr(out_len, "out_len")?;
        check_out_buf(out_scores, capacity, "out_scores")?;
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
        let slot = lock_session(&entry, handle)?;
        let model = slot.model_slot.lock.read().map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        let c_scores: Vec<RxWspHeadScore> =
            locate_attention_heads(&model, layer, d_slice, neg, pos, top_k)?
                .into_iter()
                .map(|h| RxWspHeadScore {
                    layer: h.layer as u64,
                    head: h.head as u64,
                    score: h.score,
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
        check_out_ptr(out_len, "out_len")?;
        check_out_buf(out_scores, capacity, "out_scores")?;
        let tgt = parse_expert_target(target)?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let d_slice = unsafe { read_slice(d_res, d_len, "d_res")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let neg_toks = unsafe { read_slice(neg_tokens, neg_len, "neg_tokens")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let pos_toks = unsafe { read_slice(pos_tokens, pos_len, "pos_tokens")? };
        check_finite_f64(d_slice, "d_res")?;
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = lock_session(&entry, handle)?;
        consume_budget(&mut slot, 2)?;
        let model = slot.model_slot.lock.read().map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        let neg_taps = model.mlp_activations_at(neg_toks, &[layer], None, 1)?;
        let pos_taps = model.mlp_activations_at(pos_toks, &[layer], None, 1)?;
        let scores =
            locate_moe_expert_columns(&model, layer, tgt, d_slice, &neg_taps[0], &pos_taps[0], top_k)?;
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
        let mut slot = lock_session(&entry, handle)?;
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
        let mut slot = lock_session(&entry, handle)?;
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
        let mut slot = lock_session(&entry, handle)?;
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
        let mut slot = lock_session(&entry, handle)?;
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
        let mut slot = lock_session(&entry, handle)?;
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
        check_out_ptr(out_len, "out_len")?;
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let pr = unsafe { read_slice(prompt, prompt_len, "prompt")? };
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds.
        let stop = unsafe { read_slice(stop_tokens, stop_len, "stop_tokens")? };
        if capacity < max_new_tokens {
            return Err(FfiError::InvalidArg(format!(
                "out_tokens capacity {capacity} < max_new_tokens {max_new_tokens}"
            )));
        }
        check_out_buf(out_tokens, max_new_tokens, "out_tokens")?;

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = lock_session(&entry, handle)?;
        consume_budget(&mut slot, 1)?;
        let model = slot.model_slot.lock.read().map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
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
        check_out_ptr(out_len, "out_len")?;
        check_out_buf(out_buf, capacity, "out_buf")?;
        let entry = wsp_sessions().get_cloned(handle)?;
        let slot = lock_session(&entry, handle)?;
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_seed_protected_direction(
    handle: u64,
    layer: usize,
    target_kind: i32,
    dir_f64: *const f64,
    dir_len: usize,
) -> i32 {
    ffi_guard(|| {
        if dir_f64.is_null() {
            return Err(FfiError::InvalidArg(format!(
                "dir_f64 pointer is null with len {dir_len}"
            )));
        }
        if !dir_f64.is_aligned() {
            return Err(FfiError::InvalidArg("dir_f64 pointer is unaligned".into()));
        }
        // SAFETY: `read_slice` validates non-null, alignment, and byte bounds (`<= isize::MAX`).
        let d_slice = unsafe { read_slice(dir_f64, dir_len, "dir_f64")? };
        check_finite_f64(d_slice, "dir_f64")?;
        if target_kind != 1 {
            return Err(FfiError::InvalidArg(format!(
                "rx_wsp_seed_protected_direction: target must be RX_WSP_TARGET_DENSE_MLP (1), got {target_kind}"
            )));
        }

        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = lock_session(&entry, handle)?;
        if slot.model_slot.lock.is_poisoned() {
            return Err(FfiError::Internal(POISONED_MSG.into()));
        }
        if slot.model_slot.epoch.load(Ordering::SeqCst) != slot.expected_epoch {
            return Err(FfiError::InvalidArg("model epoch changed outside WSP session".into()));
        }
        slot.session.seed_protected_ffn_direction(layer, d_slice)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_wsp_scale_expert_scalar(
    handle: u64,
    layer: usize,
    expert: usize,
    scale: f32,
) -> i32 {
    ffi_guard(|| {
        if !scale.is_finite() {
            return Err(FfiError::InvalidArg(format!("scale must be finite, got {scale}")));
        }
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = lock_session(&entry, handle)?;
        let op = EditOp::ScaleExpertScalar { layer, expert, scale };
        apply_op_locked(&mut slot, &op)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod slice_b_tests {
    use super::*;
    use crate::models::{rx_cache_free, rx_cache_new, rx_model_forward, rx_model_free, rx_model_load_safetensors};
    use crate::{RX_ERR_INTERNAL, RX_ERR_INVALID_ARGUMENT, RX_ERR_INVALID_HANDLE, RX_OK, rx_array_free, rx_last_error};
    use rustymetal::{Array, Device, Dtype, safetensors};
    use std::ffi::{CStr, CString};

    fn last_err() -> String {
        // SAFETY: `rx_last_error()` returns a valid NUL-terminated thread-local string.
        unsafe { CStr::from_ptr(rx_last_error()) }.to_string_lossy().into_owned()
    }

    pub(crate) fn write_g4_1l(dir: &std::path::Path, num_e: usize, scale_bf16: bool, raw_scales: &[u32]) {
        let (d, h, hkv, hd, f, im, v, top_k) = (16usize, 2, 1, 8, 16, 8, 16, num_e.min(2));
        let cfg = format!(
            r#"{{"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"global_head_dim":{hd},"num_global_key_value_heads":{hkv},"attention_k_eq_v":false,"intermediate_size":{f},"moe_intermediate_size":{im},"num_experts":{num_e},"top_k_experts":{top_k},"enable_moe_block":true,"vocab_size":{v},"rms_norm_eps":1e-6,"sliding_window":4,"tie_word_embeddings":false,"hidden_activation":"gelu_pytorch_tanh","final_logit_softcapping":30.0,"layer_types":["sliding_attention"],"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":10000.0}}}}}}}}"#
        );
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let (p, l) = ("model.language_model.", "model.language_model.layers.0");
        let mk = |sh: &[usize], val: f32, dt: Dtype| {
            let a = Array::from_slice(&vec![val; sh.iter().product()], sh, Device::Cpu).unwrap();
            if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }
        };
        let sc: Vec<f32> = raw_scales.iter().map(|&b| f32::from_bits(b)).collect();
        let sc = Array::from_slice(&sc, &[num_e], Device::Cpu).unwrap();
        let sc = if scale_bf16 { sc.try_astype(Dtype::BF16).unwrap() } else { sc };
        let mut ts = vec![
            (format!("{p}embed_tokens.weight"), mk(&[v, d], 0.1, Dtype::BF16)), (format!("{l}.layer_scalar"), mk(&[1], 1.0, Dtype::F32)),
            (format!("{l}.router.proj.weight"), mk(&[num_e, d], 0.2, Dtype::F32)), (format!("{l}.router.scale"), mk(&[d], 1.0, Dtype::F32)),
            (format!("{l}.router.per_expert_scale"), sc), (format!("{l}.experts.gate_up_proj"), mk(&[num_e, 2 * im, d], 0.1, Dtype::BF16)),
            (format!("{l}.experts.down_proj"), mk(&[num_e, d, im], 0.1, Dtype::BF16)), (format!("{p}norm.weight"), mk(&[d], 1.0, Dtype::BF16)),
            ("lm_head.weight".into(), mk(&[v, d], 0.1, Dtype::BF16)),
        ];
        for (n, sh, val) in [
            ("self_attn.q_proj.weight", &[h * hd, d][..], 0.1), ("self_attn.k_proj.weight", &[hkv * hd, d], 0.1),
            ("self_attn.v_proj.weight", &[hkv * hd, d], 0.1), ("self_attn.o_proj.weight", &[d, h * hd], 0.1),
            ("self_attn.q_norm.weight", &[hd], 1.0), ("self_attn.k_norm.weight", &[hd], 1.0),
            ("mlp.gate_proj.weight", &[f, d], 0.1), ("mlp.up_proj.weight", &[f, d], 0.1), ("mlp.down_proj.weight", &[d, f], 0.1),
        ] { ts.push((format!("{l}.{n}"), mk(sh, val, Dtype::BF16))); }
        for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2"] {
            ts.push((format!("{l}.{n}.weight"), mk(&[d], 1.0, Dtype::BF16)));
        }
        let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    }

    #[test]
    fn seed_and_scale_expert_scalar_rust_0_ulp_parity_epoch_and_poison_recovery() {
        let base = std::env::temp_dir().join(format!("rx-capi-sliceb-{}", std::process::id()));
        let (g4_dir, g4_1e_dir) = (base.join("g4_4e"), base.join("g4_1e"));
        let raw_s = [(-0.0_f32).to_bits(), 0x0000_0001_u32, 1.25_f32.to_bits(), (-0.75_f32).to_bits()];
        write_g4_1l(&g4_dir, 4, false, &raw_s);
        write_g4_1l(&g4_1e_dir, 1, true, &[1.0_f32.to_bits()]);
        let (rust_dev, c_dev) = if cfg!(target_os = "macos") { (Device::Gpu, 0) } else { (Device::Cpu, 1) };
        let mut rust_m = rustymetal::nn::LlamaModel::load(&g4_dir, rust_dev).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut rust_m).unwrap();
        let mut rust_s = rustymetal::wsp::WeightEditSession::new(&rust_m).unwrap();
        let c_p = CString::new(g4_dir.to_str().unwrap()).unwrap();
        let (mut m, mut sess, mut cache) = (0u64, 0u64, 0u64);
        // SAFETY: Valid C string and aligned stack output pointers.
        unsafe {
            assert_eq!(rx_model_load_safetensors(c_p.as_ptr(), c_dev, &mut m), RX_OK);
            assert_eq!((rx_cache_new(m, &mut cache), rx_wsp_session_new(m, 3, &mut sess)), (RX_OK, RX_OK));
        }
        let d1: [f64; 16] = std::array::from_fn(|i| (i as f64 + 1.0) * 0.13);
        let d2: [f64; 16] = std::array::from_fn(|i| if i % 2 == 0 { 0.7 } else { -0.3 });
        rust_s.seed_protected_ffn_direction(0, &d1).unwrap();
        rust_s.snapshot();
        rust_s.seed_protected_ffn_direction(0, &d2).unwrap();
        // SAFETY: Valid aligned `f64` arrays of length 16.
        unsafe {
            assert_eq!(rx_wsp_seed_protected_direction(0, 0, 1, d1.as_ptr(), 16), RX_ERR_INVALID_HANDLE);
            assert_eq!(rx_wsp_seed_protected_direction(sess, 0, 1, d1.as_ptr(), 16), RX_OK);
            assert_eq!((rx_wsp_snapshot(sess), rx_wsp_snapshot(sess)), (RX_OK, RX_OK));
            assert_eq!(rx_wsp_seed_protected_direction(sess, 0, 1, d2.as_ptr(), 16), RX_OK);
            assert_eq!(rx_wsp_commit(sess), RX_OK);
            let (toks, mut logits) = ([1u32, 2], 0u64);
            assert_eq!(rx_model_forward(m, cache, toks.as_ptr(), 2, true, &mut logits), RX_OK);
            assert_eq!(rx_array_free(logits), RX_OK);
        }
        let entry = wsp_sessions().get_cloned(sess).ok().unwrap();
        let to_u64 = |b: &[Vec<f64>]| -> Vec<Vec<u64>> { b.iter().map(|v| v.iter().map(|x| x.to_bits()).collect()).collect() };
        assert_eq!(to_u64(entry.lock().unwrap().session.protected_ffn_basis(0)), to_u64(rust_s.protected_ffn_basis(0)));
        let ms = llama_models().get_cloned(m).ok().unwrap();
        ms.epoch.fetch_add(1, Ordering::SeqCst);
        // SAFETY: Valid slice; testing epoch drift check.
        unsafe { assert_eq!(rx_wsp_seed_protected_direction(sess, 0, 1, d1.as_ptr(), 16), RX_ERR_INVALID_ARGUMENT); }
        assert_eq!(last_err(), "model epoch changed outside WSP session");
        ms.epoch.fetch_sub(1, Ordering::SeqCst);
        assert_eq!((rx_wsp_rollback(sess), entry.lock().unwrap().session.protected_ffn_basis(0).len()), (RX_OK, 1));
        rust_s.rollback(&mut rust_m).unwrap();
        rust_s.snapshot();
        assert_eq!(rx_wsp_snapshot(sess), RX_OK);
        for &(e, sc) in &[(1usize, 1.0_f32), (2, 0.5), (0, 0.0)] {
            rust_s.apply(&mut rust_m, &EditOp::ScaleExpertScalar { layer: 0, expert: e, scale: sc }).unwrap();
            assert_eq!(rx_wsp_scale_expert_scalar(sess, 0, e, sc), RX_OK);
        }
        let sc_bits = |lm: &rustymetal::nn::LlamaModel| lm.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap();
        let capi_sc = sc_bits(&ms.lock.read().unwrap());
        assert_eq!((&capi_sc, capi_sc[1]), (&sc_bits(&rust_m), 0x0000_0001));
        let ms_p = ms.clone();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || { let _w = ms_p.lock.write().unwrap(); panic!("poison"); }));
        // SAFETY: Valid slice; testing poison check.
        unsafe { assert_eq!(rx_wsp_seed_protected_direction(sess, 0, 1, d2.as_ptr(), 16), RX_ERR_INTERNAL); }
        assert_eq!((last_err().as_str(), rx_wsp_scale_expert_scalar(sess, 0, 0, 0.5)), (POISONED_MSG, RX_ERR_INTERNAL));
        assert_eq!(rx_wsp_rollback(sess), RX_OK);
        assert!(!ms.lock.is_poisoned() && sc_bits(&ms.lock.read().unwrap()) == raw_s);
        assert_eq!((rx_cache_free(cache), rx_wsp_session_free(sess), rx_model_free(m)), (RX_OK, RX_OK, RX_OK));
        let c_1e = CString::new(g4_1e_dir.to_str().unwrap()).unwrap();
        let (mut m1, mut s1) = (0u64, 0u64);
        // SAFETY: Valid C string and output pointers.
        unsafe { assert_eq!((rx_model_load_safetensors(c_1e.as_ptr(), c_dev, &mut m1), rx_wsp_session_new(m1, 2, &mut s1)), (RX_OK, RX_OK)); }
        assert_eq!(rx_wsp_scale_expert_scalar(0, 0, 0, 0.5), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_wsp_scale_expert_scalar(s1, 0, 0, 0.5), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(last_err(), "invalid argument: uniform scaling across all E experts cancels in Gemma 4 post_ffw_norm_2");
        assert_eq!((rx_wsp_session_free(s1), rx_model_free(m1)), (RX_OK, RX_OK));
        let _ = std::fs::remove_dir_all(&base);
    }
}
