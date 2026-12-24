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
pub extern "C" fn rx_wsp_set_allow_routed_experts(handle: u64, allow: i32) -> i32 {
    ffi_guard(|| {
        let entry = wsp_sessions().get_cloned(handle)?;
        let mut slot = lock_session(&entry, handle)?;
        if slot.model_slot.lock.is_poisoned() {
            return Err(FfiError::Internal(POISONED_MSG.into()));
        }
        if slot.model_slot.epoch.load(Ordering::SeqCst) != slot.expected_epoch {
            return Err(FfiError::InvalidArg("model epoch changed outside WSP session".into()));
        }
        slot.session.set_allow_routed_experts(allow != 0);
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
pub(crate) use crate::tests_wsp_slice_b as slice_b_tests;
