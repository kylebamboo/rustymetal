#![allow(clippy::unwrap_used, clippy::expect_used)] // unit test code
//! FFI soundness, locking, budget, epoch-invalidation, and out-of-order-free tests for `wsp.rs`.

use crate::generate::{
    RX_EXEC_MODE_FAST, rx_model_lora_detach, rx_model_lora_load, rx_model_set_exec_mode,
};
use crate::models::{
    rx_cache_free, rx_cache_new, rx_model_forward, rx_model_free, rx_model_load_safetensors,
};
use crate::wsp::{
    RX_WSP_EDIT_OPTS_V1_SIZE, RxWspColumnScore, RxWspEditOpts, rx_wsp_apply_project_columns,
    rx_wsp_apply_scale_attention_head, rx_wsp_apply_scale_columns, rx_wsp_commit,
    rx_wsp_edit_opts_default, rx_wsp_export_edits_json, rx_wsp_forwards_remaining,
    rx_wsp_generate_greedy, rx_wsp_locate_attention_heads, rx_wsp_locate_down_proj_columns,
    rx_wsp_rollback, rx_wsp_scale_expert_scalar, rx_wsp_session_free, rx_wsp_session_new,
    rx_wsp_snapshot,
};
use crate::wsp_state::{rx_wsp_session_load_state, rx_wsp_session_save_state};
use crate::{
    FfiError, ModelSlot, RX_ERR_BUDGET_EXCEEDED, RX_ERR_INTERNAL, RX_ERR_INVALID_ARGUMENT,
    RX_ERR_INVALID_HANDLE, RX_ERR_UNSUPPORTED, RX_OK, arrays, kv_caches, llama_models,
    rx_array_free, rx_array_size, rx_array_to_bits, rx_last_error, wsp_sessions,
};
use crate::wsp_util::{ActiveSessionGuard, lock_session};
use rustymetal::wsp::DIRTY_MODEL_LOAD_ERR;
use rustymetal::wsp::mutate::{
    set_write_columns_post_submit_fail_for_test, set_write_scalars_post_submit_fail_for_test,
};
use rustymetal::{Array, Device, Dtype, safetensors};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

fn make_tmp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("rustymetal-capi-wsp-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn write_tiny_qwen3(dir: &Path) {
    let (v, d, h, hkv, hd, f, layers) = (16usize, 16usize, 2usize, 1usize, 8usize, 24usize, 1usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap()));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.3, 0.0);
    add("model.layers.0.self_attn.q_proj.weight".into(), &[h * hd, d], 0.2, 0.0);
    add("model.layers.0.self_attn.k_proj.weight".into(), &[hkv * hd, d], 0.2, 0.0);
    add("model.layers.0.self_attn.v_proj.weight".into(), &[hkv * hd, d], 0.2, 0.0);
    add("model.layers.0.self_attn.o_proj.weight".into(), &[d, h * hd], 0.2, 0.0);
    add("model.layers.0.self_attn.q_norm.weight".into(), &[hd], 0.1, 1.0);
    add("model.layers.0.self_attn.k_norm.weight".into(), &[hd], 0.1, 1.0);
    add("model.layers.0.mlp.gate_proj.weight".into(), &[f, d], 0.2, 0.0);
    add("model.layers.0.mlp.up_proj.weight".into(), &[f, d], 0.2, 0.0);
    add("model.layers.0.mlp.down_proj.weight".into(), &[d, f], 0.2, 0.0);
    add("model.layers.0.input_layernorm.weight".into(), &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight".into(), &[d], 0.1, 1.0);
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn last_err_str() -> String {
    // SAFETY: `rx_last_error()` always returns a valid NUL-terminated UTF-8 pointer.
    unsafe { CStr::from_ptr(rx_last_error()) }.to_string_lossy().into_owned()
}

fn forward_bits(model: u64, toks: &[u32]) -> Vec<u32> {
    let mut cache = 0u64;
    let mut logits = 0u64;
    let mut sz = 0usize;
    // SAFETY: All stack locals and slice pointers passed to C ABI are valid and aligned.
    unsafe {
        assert_eq!(rx_cache_new(model, &mut cache), RX_OK);
        assert_eq!(rx_model_forward(model, cache, toks.as_ptr(), toks.len(), true, &mut logits), RX_OK);
        assert_eq!(rx_array_size(logits, &mut sz), RX_OK);
        let mut bits = vec![0u32; sz];
        assert_eq!(rx_array_to_bits(logits, bits.as_mut_ptr(), bits.len()), RX_OK);
        assert_eq!(rx_array_free(logits), RX_OK);
        assert_eq!(rx_cache_free(cache), RX_OK);
        bits
    }
}

#[cfg(target_os = "macos")]
const TEST_C_DEV: i32 = 0;
#[cfg(not(target_os = "macos"))]
const TEST_C_DEV: i32 = 1;

#[test]
fn wsp_capi_handles_pointers_exclusivity_budget_epoch_and_auto_rollback() {
    let dir = make_tmp_dir("soundness");
    write_tiny_qwen3(&dir);
    let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
    let mut model = 0u64;
    // SAFETY: `c_dir` is a valid NUL-terminated UTF-8 path and `model` is a valid output pointer.
    unsafe {
        assert_eq!(rx_model_load_safetensors(c_dir.as_ptr(), TEST_C_DEV, &mut model), RX_OK);
    }

    // 1. Null / invalid handle / bad max_forwards / bad opts validation.
    let mut sess = 0u64;
    // SAFETY: Intentionally passing invalid handles, null/unaligned/overflow pointers to test FFI validation.
    unsafe {
        assert_eq!(rx_wsp_session_new(model, 0, &mut sess), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_wsp_session_new(model, 5, std::ptr::null_mut()), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_wsp_session_new(0, 5, &mut sess), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_wsp_session_new(999_999_999, 5, &mut sess), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_wsp_session_free(0), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_wsp_session_free(999_999_999), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_wsp_snapshot(0), RX_ERR_INVALID_HANDLE);

        assert_eq!(rx_wsp_session_new(model, 1, &mut sess), RX_OK);
        // Second concurrent session on same model refused.
        let mut sess2 = 0u64;
        assert_eq!(rx_wsp_session_new(model, 5, &mut sess2), RX_ERR_UNSUPPORTED);
        // LoRA load/detach refused while WSP session is active.
        assert_eq!(rx_model_lora_load(model, c_dir.as_ptr()), RX_ERR_UNSUPPORTED);
        let mut det = false;
        assert_eq!(rx_model_lora_detach(model, &mut det), RX_ERR_UNSUPPORTED);

        // Unaligned & overflow pointer checks + bad struct_size/reserved.
        let mut opts = std::mem::zeroed::<RxWspEditOpts>();
        assert_eq!(rx_wsp_edit_opts_default(&mut opts, RX_WSP_EDIT_OPTS_V1_SIZE), RX_OK);
        opts.reserved = 1;
        let cols = [0usize];
        let dir_v = [1.0_f32; 16];
        assert_eq!(
            rx_wsp_apply_project_columns(sess, 0, 1, cols.as_ptr(), 1, dir_v.as_ptr(), 16, &opts),
            RX_ERR_INVALID_ARGUMENT
        );
        opts.reserved = 0;
        opts.struct_size = 4;
        assert_eq!(
            rx_wsp_apply_project_columns(sess, 0, 1, cols.as_ptr(), 1, dir_v.as_ptr(), 16, &opts),
            RX_ERR_INVALID_ARGUMENT
        );
        // Overflow length
        assert_eq!(
            rx_wsp_apply_scale_columns(sess, 0, 1, cols.as_ptr(), usize::MAX, 0.5),
            RX_ERR_INVALID_ARGUMENT
        );
        // Unaligned pointer (address 1)
        let unaligned_cols = std::ptr::without_provenance::<usize>(1);
        assert_eq!(rx_wsp_apply_scale_columns(sess, 0, 1, unaligned_cols, 1, 0.5), RX_ERR_INVALID_ARGUMENT);
        // Non-finite scalar
        assert_eq!(rx_wsp_apply_scale_columns(sess, 0, 1, cols.as_ptr(), 1, f32::NAN), RX_ERR_INVALID_ARGUMENT);
    }

    // 2. Stale KV-cache epoch invalidation + bit-exact rollback + edits JSON two-call size query.
    let prompt = [1u32, 3, 5];
    let base_bits = forward_bits(model, &prompt);
    // SAFETY: All pointers passed to C ABI are valid stack/Vec buffers with matching capacities.
    unsafe {
        let mut stale_cache = 0u64;
        assert_eq!(rx_cache_new(model, &mut stale_cache), RX_OK);
        assert_eq!(rx_wsp_snapshot(sess), RX_OK);
        let cols = [0usize, 2, 5];
        let dir_v = [1.0_f32; 16];
        let mut opts = std::mem::zeroed::<RxWspEditOpts>();
        assert_eq!(rx_wsp_edit_opts_default(&mut opts, RX_WSP_EDIT_OPTS_V1_SIZE), RX_OK);
        assert_eq!(
            rx_wsp_apply_project_columns(sess, 0, 1, cols.as_ptr(), cols.len(), dir_v.as_ptr(), 16, &opts),
            RX_OK
        );
        assert_eq!(rx_wsp_apply_scale_attention_head(sess, 0, 0, 0.5), RX_OK);

        // Stale cache rejected after edit!
        let mut dummy_logits = 0u64;
        assert_eq!(
            rx_model_forward(model, stale_cache, prompt.as_ptr(), prompt.len(), true, &mut dummy_logits),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rx_cache_free(stale_cache), RX_OK);

        let edit_bits = forward_bits(model, &prompt);
        assert_ne!(edit_bits, base_bits);

        // Locate down_proj columns (size query then fill) + locate attention heads.
        let d_f64 = [1.0_f64; 16];
        let mut n_cols = 0usize;
        assert_eq!(
            rx_wsp_locate_down_proj_columns(
                sess, 0, 1, d_f64.as_ptr(), 16, std::ptr::null(), std::ptr::null(), 0, 4,
                std::ptr::null_mut(), 0, &mut n_cols
            ),
            RX_OK
        );
        assert_eq!(n_cols, 4);
        let mut col_scores = vec![std::mem::zeroed::<RxWspColumnScore>(); n_cols];
        assert_eq!(
            rx_wsp_locate_down_proj_columns(
                sess, 0, 1, d_f64.as_ptr(), 16, std::ptr::null(), std::ptr::null(), 0, 4,
                col_scores.as_mut_ptr(), col_scores.len(), &mut n_cols
            ),
            RX_OK
        );
        let neg_m = [0.8_f64, 0.2];
        let pos_m = [0.1_f64, 0.5];
        let mut n_heads = 0usize;
        assert_eq!(
            rx_wsp_locate_attention_heads(
                sess, 0, d_f64.as_ptr(), 16, neg_m.as_ptr(), pos_m.as_ptr(), 2, 2,
                std::ptr::null_mut(), 0, &mut n_heads
            ),
            RX_OK
        );
        assert_eq!(n_heads, 1);

        // Export edits JSON two-call size query.
        let mut jlen = 0usize;
        assert_eq!(rx_wsp_export_edits_json(sess, std::ptr::null_mut(), 0, &mut jlen), RX_OK);
        assert!(jlen > 20);
        let mut jbuf = vec![0u8; jlen + 1];
        assert_eq!(rx_wsp_export_edits_json(sess, jbuf.as_mut_ptr().cast(), jbuf.len(), &mut jlen), RX_OK);
        let jstr = std::str::from_utf8(&jbuf[..jlen]).unwrap();
        assert!(jstr.contains("blk.0.ffn_down.weight"));

        // Hard forward budget = 1: invalid out_tokens pointer must fail BEFORE consuming budget,
        // then first valid generate succeeds and second returns RX_ERR_BUDGET_EXCEEDED (7)!
        let mut rem = 99u64;
        assert_eq!(rx_wsp_forwards_remaining(sess, &mut rem), RX_OK);
        assert_eq!(rem, 1);
        let mut out_len = 0usize;
        assert_eq!(
            rx_wsp_generate_greedy(sess, prompt.as_ptr(), prompt.len(), 4, std::ptr::null(), 0, std::ptr::null_mut(), 4, &mut out_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rx_wsp_forwards_remaining(sess, &mut rem), RX_OK);
        assert_eq!(rem, 1);
        let mut out_toks = [0u32; 4];
        assert_eq!(
            rx_wsp_generate_greedy(sess, prompt.as_ptr(), prompt.len(), 4, std::ptr::null(), 0, out_toks.as_mut_ptr(), 4, &mut out_len),
            RX_OK
        );
        assert_eq!(rx_wsp_forwards_remaining(sess, &mut rem), RX_OK);
        assert_eq!(rem, 0);
        assert_eq!(
            rx_wsp_generate_greedy(sess, prompt.as_ptr(), prompt.len(), 4, std::ptr::null(), 0, out_toks.as_mut_ptr(), 4, &mut out_len),
            RX_ERR_BUDGET_EXCEEDED
        );
        assert_eq!(last_err_str(), "forward budget exhausted");

        // Auto-rollback on `rx_wsp_session_free` leaves model bit-identical to baseline!
        assert_eq!(rx_wsp_session_free(sess), RX_OK);
        // Double-free returns RX_ERR_INVALID_HANDLE.
        assert_eq!(rx_wsp_session_free(sess), RX_ERR_INVALID_HANDLE);
    }
    assert_eq!(forward_bits(model, &prompt), base_bits, "free must auto-rollback uncommitted frame");

    // 3. Out-of-order `rx_model_free` before `rx_wsp_session_free` must be 100% safe (no UAF).
    // SAFETY: Valid handles and stack buffers; tests out-of-order model/session free lifecycle.
    unsafe {
        let mut sess3 = 0u64;
        assert_eq!(rx_wsp_session_new(model, 2, &mut sess3), RX_OK);
        assert_eq!(rx_wsp_snapshot(sess3), RX_OK);
        let cols = [1usize];
        assert_eq!(rx_wsp_apply_scale_columns(sess3, 0, 1, cols.as_ptr(), 1, 0.25), RX_OK);
        assert_eq!(rx_wsp_commit(sess3), RX_OK);
        assert_eq!(rx_wsp_snapshot(sess3), RX_OK);
        assert_eq!(rx_wsp_rollback(sess3), RX_OK);
        assert_eq!(rx_model_free(model), RX_OK);
        assert_eq!(rx_wsp_session_free(sess3), RX_OK);
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = Dtype::F32;
}

#[test]
fn wsp_capi_clean_free_epoch_bump_closed_slot_race_and_unaligned_opts_out() {
    let dir = make_tmp_dir("closed-race");
    write_tiny_qwen3(&dir);
    let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
    let mut model = 0u64;
    // SAFETY: `c_dir` is a valid C string and `model` is an aligned stack output pointer.
    unsafe {
        assert_eq!(rx_model_load_safetensors(c_dir.as_ptr(), TEST_C_DEV, &mut model), RX_OK);
    }

    // 1. Unaligned `out` with `struct_size > V1_SIZE` must NOT write zero-fill bytes before failing.
    let mut sentinel = [0xAAu8; 64];
    // SAFETY: Intentionally passing `sentinel.as_mut_ptr().add(1)` (unaligned for `RxWspEditOpts`).
    unsafe {
        let unaligned_out = sentinel.as_mut_ptr().add(1).cast::<RxWspEditOpts>();
        assert_eq!(
            rx_wsp_edit_opts_default(unaligned_out, RX_WSP_EDIT_OPTS_V1_SIZE + 8),
            RX_ERR_INVALID_ARGUMENT
        );
    }
    assert!(sentinel.iter().all(|&b| b == 0xAA), "unaligned out buffer was modified");

    // 2. Clean `rx_wsp_session_free` (no edits, no snapshots) unconditionally bumps `epoch` AND
    //    marks `slot.closed = true` so an in-flight thread with a cloned `Arc` gets `InvalidHandle`.
    let prompt = [1u32, 3, 5];
    let mut cache = 0u64;
    let mut sess = 0u64;
    // SAFETY: Valid handles and aligned stack output pointers.
    unsafe {
        assert_eq!(rx_cache_new(model, &mut cache), RX_OK);
        assert_eq!(rx_wsp_session_new(model, 4, &mut sess), RX_OK);
    }

    let cloned_entry = wsp_sessions().get_cloned(sess).ok().unwrap();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b_worker = barrier.clone();
    let entry_worker = cloned_entry.clone();
    let waiter = std::thread::spawn(move || {
        // Hold the slot mutex briefly so `rx_wsp_session_free` blocks after `remove`, OR release
        // right before `free` locks it, then re-lock via `lock_session` after `free` finishes.
        b_worker.wait();
        while !entry_worker.lock().unwrap().closed {
            std::thread::yield_now();
        }
        matches!(lock_session(&entry_worker, sess), Err(FfiError::InvalidHandle(_)))
    });
    barrier.wait();
    assert_eq!(rx_wsp_session_free(sess), RX_OK);
    assert!(waiter.join().unwrap(), "cloned slot after free must reject with InvalidHandle");

    // Pre-free cache must now fail stale due to unconditional epoch bump in `rx_wsp_session_free`.
    let mut logits = 0u64;
    // SAFETY: Valid handles and prompt slice; testing stale cache rejection.
    unsafe {
        assert_eq!(
            rx_model_forward(model, cache, prompt.as_ptr(), prompt.len(), true, &mut logits),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rx_cache_free(cache), RX_OK);
        assert_eq!(rx_model_free(model), RX_OK);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wsp_capi_poison_recovery_and_active_session_guard_unwind() {
    let dir = make_tmp_dir("poison-recover");
    write_tiny_qwen3(&dir);
    let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
    let mut model = 0u64;
    // SAFETY: `c_dir` is a valid C string and `model` is an aligned stack output pointer.
    unsafe {
        assert_eq!(rx_model_load_safetensors(c_dir.as_ptr(), TEST_C_DEV, &mut model), RX_OK);
    }
    let model_slot = llama_models().get_cloned(model).ok().unwrap();

    // 1. `ActiveSessionGuard` clears `active_wsp_session` on panic unwind unless disarmed.
    model_slot.active_wsp_session.store(77, Ordering::SeqCst);
    let ms_clone = model_slot.clone();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _g = ActiveSessionGuard::new(ms_clone);
        panic!("simulated init/rollback panic");
    }));
    assert!(unwind.is_err());
    assert_eq!(model_slot.active_wsp_session.load(Ordering::SeqCst), 0);

    // 2. Poison recovery WITH open snapshot recovers BOTH session mutex and model lock + 0-ULP weights.
    let prompt = [1u32, 3, 5];
    let base_bits = forward_bits(model, &prompt);
    let mut sess = 0u64;
    let cols = [0usize, 2];
    // SAFETY: Valid model/session handles and stack slice pointers.
    unsafe {
        assert_eq!(rx_wsp_session_new(model, 4, &mut sess), RX_OK);
        assert_eq!(rx_wsp_snapshot(sess), RX_OK);
        assert_eq!(rx_wsp_apply_scale_columns(sess, 0, 1, cols.as_ptr(), cols.len(), 0.25), RX_OK);
    }
    assert_ne!(forward_bits(model, &prompt), base_bits);

    let entry = wsp_sessions().get_cloned(sess).ok().unwrap();
    let entry_p = entry.clone();
    let ms_p = model_slot.clone();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _s = entry_p.lock().unwrap();
        let _m = ms_p.lock.write().unwrap();
        panic!("simulated mid-apply panic");
    }));
    assert!(entry.is_poisoned() && model_slot.lock.is_poisoned());

    // Rollback unwinds the open snapshot and clears poison on BOTH locks!
    assert_eq!(rx_wsp_rollback(sess), RX_OK);
    assert!(!entry.is_poisoned(), "session mutex poison must be cleared after rollback");
    assert!(!model_slot.lock.is_poisoned(), "model lock poison must be cleared after rollback");
    let mut rem = 0u64;
    // SAFETY: Valid session handle and aligned output pointer.
    unsafe {
        assert_eq!(rx_wsp_forwards_remaining(sess, &mut rem), RX_OK);
    }
    assert_eq!(rem, 4);
    assert_eq!(forward_bits(model, &prompt), base_bits);

    // 3. Poison WITHOUT open snapshot (`!rolled`) MUST preserve poison on rollback AND free,
    //    while `free` still releases `active_wsp_session`.
    let entry_p2 = entry.clone();
    let ms_p2 = model_slot.clone();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _s = entry_p2.lock().unwrap();
        let _m = ms_p2.lock.write().unwrap();
        panic!("simulated panic with no snapshot");
    }));
    assert!(entry.is_poisoned() && model_slot.lock.is_poisoned());
    assert_eq!(rx_wsp_rollback(sess), RX_ERR_INTERNAL);
    assert_eq!(last_err_str(), "cannot recover poisoned model without an open snapshot");
    assert!(entry.is_poisoned() && model_slot.lock.is_poisoned());

    assert_eq!(rx_wsp_session_free(sess), RX_OK);
    assert_eq!(model_slot.active_wsp_session.load(Ordering::SeqCst), 0);
    assert!(model_slot.lock.is_poisoned(), "free without open snapshot must keep model poisoned");

    assert_eq!(rx_model_free(model), RX_OK);
    let _ = std::fs::remove_dir_all(&dir);
}

const STALE_KV_CACHE_ERR: &str =
    "stale KV cache: the model's LoRA adapter or execution mode changed after this cache was created; \
     free it and create a new one with rx_cache_new";

struct PostSubmitFailGuard;
impl PostSubmitFailGuard {
    fn arm_columns(count: usize) -> Self { set_write_columns_post_submit_fail_for_test(count); Self }
    fn arm_scalars(count: usize) -> Self { set_write_scalars_post_submit_fail_for_test(count); Self }
}
impl Drop for PostSubmitFailGuard {
    fn drop(&mut self) {
        set_write_columns_post_submit_fail_for_test(0);
        set_write_scalars_post_submit_fail_for_test(0);
    }
}

fn scale_cols(sess: u64, cols: &[usize], scale: f32) -> i32 {
    // SAFETY: Valid session handle and aligned column slice.
    unsafe { rx_wsp_apply_scale_columns(sess, 0, 1, cols.as_ptr(), cols.len(), scale) }
}

fn load_model_and_slot(dir: &Path) -> (u64, Arc<ModelSlot>) {
    let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
    let mut m = 0u64;
    // SAFETY: `c_dir` is a valid C string and `m` is an aligned stack output pointer.
    unsafe { assert_eq!(rx_model_load_safetensors(c_dir.as_ptr(), TEST_C_DEV, &mut m), RX_OK); }
    let slot = llama_models().get_cloned(m).ok().unwrap();
    (m, slot)
}

fn new_cache(m: u64) -> u64 {
    let mut c = 0u64;
    // SAFETY: Valid model handle and aligned stack output pointer.
    unsafe { assert_eq!(rx_cache_new(m, &mut c), RX_OK); }
    c
}

fn new_session(m: u64, budget: u64) -> u64 {
    let mut s = 0u64;
    // SAFETY: Valid model handle and aligned stack output pointer.
    unsafe { assert_eq!(rx_wsp_session_new(m, budget, &mut s), RX_OK); }
    s
}

fn assert_stale_kv_rejected(model: u64, cache: u64, prompt: &[u32]) {
    let mut logits = 0u64;
    // SAFETY: Valid handles, aligned output pointer, and valid prompt slice.
    let rc = unsafe { rx_model_forward(model, cache, prompt.as_ptr(), prompt.len(), true, &mut logits) };
    assert_eq!((rc, last_err_str().as_str(), logits), (RX_ERR_INVALID_ARGUMENT, STALE_KV_CACHE_ERR, 0));
}

fn assert_model_handles_released(model: u64, slot: &Arc<ModelSlot>) {
    assert_eq!(kv_caches().count_where(|c| c.model == model), 0, "leaked KvCache handle");
    assert_eq!(
        wsp_sessions().count_where(|s| Arc::ptr_eq(&s.lock().unwrap_or_else(|e| e.into_inner()).model_slot, slot)),
        0,
        "leaked WSP session handle"
    );
    assert_eq!(Arc::strong_count(slot), 1, "ModelSlot still retained after rx_model_free");
}

#[test]
fn wsp_capi_dirty_apply_syncs_epoch_and_dirty_flag_with_0_ulp_rollback() {
    let prompt = [1u32, 3, 5];

    // 1. `rx_wsp_apply_scale_columns` post-submit dirty write + 0-ULP clean rollback recovery.
    let dir = make_tmp_dir("dirty-apply-cols");
    write_tiny_qwen3(&dir);
    let (m, slot) = load_model_and_slot(&dir);
    let base_bits = forward_bits(m, &prompt);
    let (pre_cache, sess) = (new_cache(m), new_session(m, 4));
    let entry = wsp_sessions().get_cloned(sess).ok().unwrap();
    assert_eq!(rx_wsp_snapshot(sess), RX_OK);
    let (edit0, ep0) = (slot.lock.read().unwrap().wsp_edit_epoch(), slot.epoch.load(Ordering::SeqCst));
    assert!(!slot.wsp_dirty.load(Ordering::SeqCst));

    let cols = [0usize, 2];
    let rc = { let _g = PostSubmitFailGuard::arm_columns(1); scale_cols(sess, &cols, 0.25) };
    assert_eq!(rc, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("write_columns_inplace: injected post-submit failure"));
    assert_eq!(slot.lock.read().unwrap().wsp_edit_epoch(), edit0 + 1);
    assert!(slot.lock.read().unwrap().wsp_mutated() && slot.wsp_dirty.load(Ordering::SeqCst));
    assert_eq!((slot.epoch.load(Ordering::SeqCst), entry.lock().unwrap().expected_epoch), (ep0 + 1, ep0 + 1));
    assert_stale_kv_rejected(m, pre_cache, &prompt);
    assert_eq!(rx_cache_free(pre_cache), RX_OK);
    assert_ne!(forward_bits(m, &prompt), base_bits);

    assert_eq!(rx_wsp_rollback(sess), RX_OK);
    assert!(!slot.wsp_dirty.load(Ordering::SeqCst) && !slot.lock.read().unwrap().wsp_mutated());
    assert_eq!(forward_bits(m, &prompt), base_bits);
    drop(entry);
    assert_eq!((rx_wsp_session_free(sess), rx_model_free(m)), (RX_OK, RX_OK));
    assert_model_handles_released(m, &slot);
    drop(slot);
    let _ = std::fs::remove_dir_all(&dir);

    // 2. `rx_wsp_scale_expert_scalar` post-submit dirty write + 0-ULP clean rollback recovery.
    let g4_dir = make_tmp_dir("dirty-apply-scalar");
    let raw_s = [(-0.0_f32).to_bits(), 0x0000_0001_u32, 1.25_f32.to_bits(), (-0.75_f32).to_bits()];
    crate::wsp::slice_b_tests::write_g4_1l(&g4_dir, 4, false, &raw_s);
    let (m_g4, g4_slot) = load_model_and_slot(&g4_dir);
    let g4_base = forward_bits(m_g4, &prompt);
    let (pre_g4, s_g4) = (new_cache(m_g4), new_session(m_g4, 4));
    let g4_entry = wsp_sessions().get_cloned(s_g4).ok().unwrap();
    assert_eq!(rx_wsp_snapshot(s_g4), RX_OK);
    let (g4_ed0, g4_ep0) = (g4_slot.lock.read().unwrap().wsp_edit_epoch(), g4_slot.epoch.load(Ordering::SeqCst));
    assert!(!g4_slot.wsp_dirty.load(Ordering::SeqCst));

    let rc = { let _g = PostSubmitFailGuard::arm_scalars(1); rx_wsp_scale_expert_scalar(s_g4, 0, 2, 0.5) };
    assert_eq!(rc, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("write_scalars_f32_inplace: injected post-submit failure"));
    assert_eq!(g4_slot.lock.read().unwrap().wsp_edit_epoch(), g4_ed0 + 1);
    assert!(g4_slot.lock.read().unwrap().wsp_mutated() && g4_slot.wsp_dirty.load(Ordering::SeqCst));
    assert_eq!((g4_slot.epoch.load(Ordering::SeqCst), g4_entry.lock().unwrap().expected_epoch), (g4_ep0 + 1, g4_ep0 + 1));
    assert_stale_kv_rejected(m_g4, pre_g4, &prompt);
    assert_eq!(rx_cache_free(pre_g4), RX_OK);

    assert_eq!(rx_wsp_rollback(s_g4), RX_OK);
    assert!(!g4_slot.wsp_dirty.load(Ordering::SeqCst) && !g4_slot.lock.read().unwrap().wsp_mutated());
    assert_eq!(forward_bits(m_g4, &prompt), g4_base);
    let restored = g4_slot.lock.read().unwrap().gemma4.as_ref().unwrap().layers[0]
        .moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap();
    assert_eq!(restored, raw_s);
    drop(g4_entry);
    assert_eq!((rx_wsp_session_free(s_g4), rx_model_free(m_g4)), (RX_OK, RX_OK));
    assert_model_handles_released(m_g4, &g4_slot);
    drop(g4_slot);
    let _ = std::fs::remove_dir_all(&g4_dir);
}

#[test]
fn wsp_capi_clean_apply_error_preserves_epoch_dirty_flag_and_kv_cache() {
    let dir = make_tmp_dir("clean-apply-err");
    write_tiny_qwen3(&dir);
    let (m, slot) = load_model_and_slot(&dir);
    let (cache, sess) = (new_cache(m), new_session(m, 4));
    let entry = wsp_sessions().get_cloned(sess).ok().unwrap();
    let (ed0, ep0, exp0) = (
        slot.lock.read().unwrap().wsp_edit_epoch(),
        slot.epoch.load(Ordering::SeqCst),
        entry.lock().unwrap().expected_epoch,
    );
    assert!(!slot.wsp_dirty.load(Ordering::SeqCst));

    assert_eq!(scale_cols(sess, &[9999], 0.5), RX_ERR_INVALID_ARGUMENT);
    assert_eq!(slot.lock.read().unwrap().wsp_edit_epoch(), ed0);
    assert!(!slot.wsp_dirty.load(Ordering::SeqCst));
    assert_eq!((slot.epoch.load(Ordering::SeqCst), entry.lock().unwrap().expected_epoch), (ep0, exp0));

    let unique_prompt = [1u32, 2, 3, 4, 5, 6, 7];
    let unique_shape = [unique_prompt.len(), 16usize];
    assert_eq!(arrays().count_where(|a| a.shape() == unique_shape), 0);
    let mut logits = 0u64;
    // SAFETY: Valid handles, prompt slice, and aligned output pointer.
    unsafe {
        assert_eq!(rx_model_forward(m, cache, unique_prompt.as_ptr(), unique_prompt.len(), false, &mut logits), RX_OK);
    }
    assert_eq!(arrays().count_where(|a| a.shape() == unique_shape), 1);
    assert_eq!(rx_array_free(logits), RX_OK);
    assert_eq!(arrays().count_where(|a| a.shape() == unique_shape), 0);

    drop(entry);
    assert_eq!((rx_cache_free(cache), rx_wsp_session_free(sess), rx_model_free(m)), (RX_OK, RX_OK, RX_OK));
    assert_model_handles_released(m, &slot);
    drop(slot);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wsp_capi_dirty_rollback_syncs_epoch_preserves_poison_and_external_drift() {
    let (prompt, cols) = ([1u32, 3, 5], [0usize, 2]);

    // 1. Dirty rollback under poisoned locks preserves poison, retains frame, and bumps epoch.
    let dir1 = make_tmp_dir("dirty-rb-poison");
    write_tiny_qwen3(&dir1);
    let (m1, slot1) = load_model_and_slot(&dir1);
    let base1 = forward_bits(m1, &prompt);
    let s1 = new_session(m1, 4);
    assert_eq!((rx_wsp_snapshot(s1), scale_cols(s1, &cols, 0.25)), (RX_OK, RX_OK));
    let cache1 = new_cache(m1);
    let entry1 = wsp_sessions().get_cloned(s1).ok().unwrap();
    let (e1p, s1p) = (entry1.clone(), slot1.clone());
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let (_s, _m) = (e1p.lock().unwrap(), s1p.lock.write().unwrap());
        panic!("poison before dirty rollback");
    }));
    assert!(entry1.is_poisoned() && slot1.lock.is_poisoned());

    let ed0 = slot1.lock.read().unwrap_or_else(|e| e.into_inner()).wsp_edit_epoch();
    let ep0 = slot1.epoch.load(Ordering::SeqCst);
    assert_eq!({ let _g = PostSubmitFailGuard::arm_columns(1); rx_wsp_rollback(s1) }, RX_ERR_INTERNAL);
    assert_eq!(entry1.lock().unwrap_or_else(|e| e.into_inner()).session.open_snapshots(), 1);
    assert_eq!(slot1.lock.read().unwrap_or_else(|e| e.into_inner()).wsp_edit_epoch(), ed0 + 1);
    assert!(slot1.wsp_dirty.load(Ordering::SeqCst));
    assert_eq!(
        (slot1.epoch.load(Ordering::SeqCst), entry1.lock().unwrap_or_else(|e| e.into_inner()).expected_epoch),
        (ep0 + 1, ep0 + 1)
    );
    assert!(slot1.lock.is_poisoned() && entry1.is_poisoned());
    assert_eq!(rx_wsp_rollback(s1), RX_OK);
    assert!(!slot1.lock.is_poisoned() && !entry1.is_poisoned());
    assert_stale_kv_rejected(m1, cache1, &prompt);
    assert_eq!(forward_bits(m1, &prompt), base1);
    drop(entry1);
    assert_eq!((rx_cache_free(cache1), rx_wsp_session_free(s1), rx_model_free(m1)), (RX_OK, RX_OK, RX_OK));
    assert_model_handles_released(m1, &slot1);
    drop(slot1);
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. Dirty rollback without poison rejects post-edit cache and preserves `rx_model_set_exec_mode` drift.
    let dir2 = make_tmp_dir("dirty-rb-drift");
    write_tiny_qwen3(&dir2);
    let (m2, slot2) = load_model_and_slot(&dir2);
    let s2 = new_session(m2, 4);
    assert_eq!((rx_wsp_snapshot(s2), scale_cols(s2, &cols, 0.25)), (RX_OK, RX_OK));
    let post_edit_cache = new_cache(m2);
    let entry2 = wsp_sessions().get_cloned(s2).ok().unwrap();
    let ep2 = slot2.epoch.load(Ordering::SeqCst);

    assert_eq!({ let _g = PostSubmitFailGuard::arm_columns(1); rx_wsp_rollback(s2) }, RX_ERR_INTERNAL);
    assert_eq!(entry2.lock().unwrap().session.open_snapshots(), 1);
    assert!(slot2.wsp_dirty.load(Ordering::SeqCst));
    assert_eq!((slot2.epoch.load(Ordering::SeqCst), entry2.lock().unwrap().expected_epoch), (ep2 + 1, ep2 + 1));
    assert_stale_kv_rejected(m2, post_edit_cache, &prompt);
    assert_eq!(rx_cache_free(post_edit_cache), RX_OK);

    assert_eq!(rx_model_set_exec_mode(m2, RX_EXEC_MODE_FAST), RX_OK);
    assert_eq!((slot2.epoch.load(Ordering::SeqCst), entry2.lock().unwrap().expected_epoch), (ep2 + 2, ep2 + 1));
    let post_drift_cache = new_cache(m2);
    assert_eq!({ let _g = PostSubmitFailGuard::arm_columns(1); rx_wsp_rollback(s2) }, RX_ERR_INTERNAL);
    assert_eq!(entry2.lock().unwrap().session.open_snapshots(), 1);
    assert!(slot2.wsp_dirty.load(Ordering::SeqCst));
    assert_eq!((slot2.epoch.load(Ordering::SeqCst), entry2.lock().unwrap().expected_epoch), (ep2 + 3, ep2 + 1));
    assert_stale_kv_rejected(m2, post_drift_cache, &prompt);
    assert_eq!(rx_cache_free(post_drift_cache), RX_OK);
    assert_eq!((scale_cols(s2, &cols, 0.5), last_err_str().as_str()), (RX_ERR_INVALID_ARGUMENT, "model epoch changed outside WSP session"));

    drop(entry2);
    assert_eq!((rx_wsp_session_free(s2), rx_model_free(m2)), (RX_OK, RX_OK));
    assert_model_handles_released(m2, &slot2);
    drop(slot2);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn wsp_capi_dirty_session_free_and_load_state_rollback_errors() {
    let (prompt, cols) = ([1u32, 3, 5], [0usize]);
    let dir = make_tmp_dir("dirty-free-and-load");
    write_tiny_qwen3(&dir);
    let state_path = dir.join("session_state.json");
    let c_state = CString::new(state_path.to_str().unwrap()).unwrap();

    // Save a valid 1-edit session state for the `load_state` replay+rollback fault test.
    let (m_save, _) = load_model_and_slot(&dir);
    let s_save = new_session(m_save, 4);
    assert_eq!(scale_cols(s_save, &cols, 0.5), RX_OK);
    // SAFETY: Valid session handle and valid C string.
    unsafe { assert_eq!(rx_wsp_session_save_state(s_save, c_state.as_ptr()), RX_OK); }
    assert_eq!((rx_wsp_session_free(s_save), rx_model_free(m_save)), (RX_OK, RX_OK));

    // 1. Dirty `rx_wsp_session_free` rollback error.
    let (m1, slot1) = load_model_and_slot(&dir);
    let s1 = new_session(m1, 4);
    assert_eq!((rx_wsp_snapshot(s1), scale_cols(s1, &cols, 0.25)), (RX_OK, RX_OK));
    let pre_free_cache = new_cache(m1);
    let ep1 = slot1.epoch.load(Ordering::SeqCst);

    assert_eq!({ let _g = PostSubmitFailGuard::arm_columns(1); rx_wsp_session_free(s1) }, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("write_columns_inplace: injected post-submit failure"));
    assert!(slot1.wsp_dirty.load(Ordering::SeqCst) && slot1.lock.read().unwrap().wsp_mutated());
    assert_eq!((slot1.epoch.load(Ordering::SeqCst), slot1.active_wsp_session.load(Ordering::SeqCst)), (ep1 + 1, 0));
    assert_stale_kv_rejected(m1, pre_free_cache, &prompt);
    assert_eq!(rx_cache_free(pre_free_cache), RX_OK);
    let mut next_s1 = 0u64;
    // SAFETY: Valid handle, C string, and aligned output pointer.
    let rc1 = unsafe { rx_wsp_session_load_state(m1, 4, c_state.as_ptr(), &mut next_s1) };
    assert_eq!((rc1, next_s1, last_err_str()), (RX_ERR_INVALID_ARGUMENT, 0, format!("invalid argument: {DIRTY_MODEL_LOAD_ERR}")));
    assert_eq!(rx_model_free(m1), RX_OK);
    assert_model_handles_released(m1, &slot1);
    drop(slot1);

    // 2. Dirty `rx_wsp_session_load_state` replay + rollback error.
    let (m2, slot2) = load_model_and_slot(&dir);
    let pre_load_cache = new_cache(m2);
    let ep2 = slot2.epoch.load(Ordering::SeqCst);
    let mut loaded_s = 0u64;
    let rc2 = {
        let _g = PostSubmitFailGuard::arm_columns(2);
        // SAFETY: Valid handle, C string, and aligned output pointer.
        unsafe { rx_wsp_session_load_state(m2, 4, c_state.as_ptr(), &mut loaded_s) }
    };
    assert_eq!((rc2, loaded_s), (RX_ERR_INTERNAL, 0));
    assert_eq!(
        last_err_str(),
        "internal error: WSP session replay failed (internal error: write_columns_inplace: injected post-submit failure); \
         rollback also failed (internal error: write_columns_inplace: injected post-submit failure); \
         model weights may be partially mutated"
    );
    assert!(slot2.wsp_dirty.load(Ordering::SeqCst) && slot2.lock.read().unwrap().wsp_mutated());
    assert_eq!((slot2.epoch.load(Ordering::SeqCst), slot2.active_wsp_session.load(Ordering::SeqCst)), (ep2 + 1, 0));
    assert_stale_kv_rejected(m2, pre_load_cache, &prompt);
    assert_eq!(rx_cache_free(pre_load_cache), RX_OK);
    let mut retry_s = 0u64;
    // SAFETY: Valid handle, C string, and aligned output pointer.
    let rc3 = unsafe { rx_wsp_session_load_state(m2, 4, c_state.as_ptr(), &mut retry_s) };
    assert_eq!((rc3, retry_s, last_err_str()), (RX_ERR_INVALID_ARGUMENT, 0, format!("invalid argument: {DIRTY_MODEL_LOAD_ERR}")));
    assert_eq!(rx_model_free(m2), RX_OK);
    assert_model_handles_released(m2, &slot2);
    drop(slot2);
    let _ = std::fs::remove_dir_all(&dir);
}
