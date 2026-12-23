//! C ABI session persistence (`rx_wsp_session_save_state` / `rx_wsp_session_load_state`).
//!
//! Preserves strict lock hierarchy: `wsp_sessions -> WspSessionSlot -> ModelSlot::lock`, parsing
//! and validating `session.json` before acquiring the model write lock.

use super::wsp_util::{
    ActiveSessionGuard, POISONED_MSG, WspSessionSlot, check_out_ptr, lock_session,
};
use super::{FfiError, Registry, ffi_guard, llama_models, read_cstr, write_out, wsp_sessions};
use rustymetal::wsp::{
    DIRTY_MODEL_LOAD_ERR, MISSING_W0_IDENTITY_ERR, ParsedSessionState, WeightEditSession,
    check_wsp_supported,
};
use std::ffi::c_char;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_session_save_state(session: u64, path: *const c_char) -> i32 {
    ffi_guard(|| {
        // SAFETY: `read_cstr` validates non-null and UTF-8.
        let path_str = unsafe { read_cstr(path, "path")? };
        let entry = wsp_sessions().get_cloned(session)?;
        let slot = lock_session(&entry, session)?;
        if slot.model_slot.lock.is_poisoned() {
            return Err(FfiError::Internal(POISONED_MSG.into()));
        }
        let model = slot
            .model_slot
            .lock
            .read()
            .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        if slot.model_slot.epoch.load(Ordering::SeqCst) != slot.expected_epoch {
            return Err(FfiError::InvalidArg("model epoch changed outside WSP session".into()));
        }
        slot.session.save_state(&model, Path::new(path_str))?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_wsp_session_load_state(
    model: u64,
    max_forwards: u64,
    path: *const c_char,
    out_session: *mut u64,
) -> i32 {
    ffi_guard(|| {
        check_out_ptr(out_session, "out_session")?;
        // SAFETY: `read_cstr` validates non-null and UTF-8.
        let path_str = unsafe { read_cstr(path, "path")? };
        if max_forwards == 0 {
            return Err(FfiError::InvalidArg("max_forwards must be >= 1".into()));
        }
        // Parse and validate JSON before acquiring the model write lock.
        let parsed = ParsedSessionState::from_file(Path::new(path_str))?;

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

        let mut guard = model_slot
            .lock
            .write()
            .map_err(|_| FfiError::Internal(POISONED_MSG.into()))?;
        if guard.wsp_mutated() || model_slot.wsp_dirty.load(Ordering::SeqCst) {
            return Err(FfiError::RustyMetal(rustymetal::Error::InvalidArgument(
                DIRTY_MODEL_LOAD_ERR.into(),
            )));
        }
        let loaded_id = guard
            .w0_identity()
            .ok_or_else(|| rustymetal::Error::Unsupported(MISSING_W0_IDENTITY_ERR.into()))?;
        if loaded_id != &parsed.w0_identity {
            return Err(FfiError::RustyMetal(rustymetal::Error::InvalidArgument(format!(
                "WSP model identity mismatch: state expects W0 digest {}, loaded model has {}",
                parsed.w0_identity.w0_sha256, loaded_id.w0_sha256
            ))));
        }
        check_wsp_supported(&guard)?;
        if guard.inkling2.is_some() {
            let _ = rustymetal::wsp::detach_mapped_float_wsp_targets(&mut guard)?;
        }
        let session = match WeightEditSession::load_parsed_state(&mut guard, parsed) {
            Ok(s) => s,
            Err(e) => {
                if guard.wsp_mutated() {
                    model_slot.wsp_dirty.store(true, Ordering::SeqCst);
                    model_slot.epoch.fetch_add(1, Ordering::SeqCst);
                }
                return Err(e.into());
            }
        };
        let replayed_any = session.edit_count() > 0;
        let expected_epoch = if replayed_any {
            model_slot.wsp_dirty.store(true, Ordering::SeqCst);
            model_slot.epoch.fetch_add(1, Ordering::SeqCst) + 1
        } else {
            model_slot.epoch.load(Ordering::SeqCst)
        };
        drop(guard);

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
        // SAFETY: `out_session` verified non-null and aligned above.
        unsafe { write_out(out_session, session_id, "out_session") }
    })
}
