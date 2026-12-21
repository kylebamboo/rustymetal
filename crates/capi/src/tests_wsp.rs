#![allow(clippy::unwrap_used, clippy::expect_used)] // unit test code
//! FFI soundness, locking, budget, epoch-invalidation, and out-of-order-free tests for `wsp.rs`.

use crate::generate::{rx_model_lora_detach, rx_model_lora_load};
use crate::models::{
    rx_cache_free, rx_cache_new, rx_model_forward, rx_model_free, rx_model_load_safetensors,
};
use crate::wsp::{
    RX_WSP_EDIT_OPTS_V1_SIZE, RxWspColumnScore, RxWspEditOpts, rx_wsp_apply_project_columns,
    rx_wsp_apply_scale_attention_head, rx_wsp_apply_scale_columns, rx_wsp_commit,
    rx_wsp_edit_opts_default, rx_wsp_export_edits_json, rx_wsp_forwards_remaining,
    rx_wsp_generate_greedy, rx_wsp_locate_attention_heads, rx_wsp_locate_down_proj_columns,
    rx_wsp_rollback, rx_wsp_session_free, rx_wsp_session_new, rx_wsp_snapshot,
};
use crate::{
    RX_ERR_BUDGET_EXCEEDED, RX_ERR_INVALID_ARGUMENT, RX_ERR_INVALID_HANDLE, RX_ERR_UNSUPPORTED,
    RX_OK, rx_array_free, rx_array_size, rx_array_to_bits, rx_last_error,
};
use rustmlx::{Array, Device, Dtype, safetensors};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn make_tmp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("rustmlx-capi-wsp-{tag}-{}-{n}", std::process::id()));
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

#[test]
fn wsp_capi_handles_pointers_exclusivity_budget_epoch_and_auto_rollback() {
    let dir = make_tmp_dir("soundness");
    write_tiny_qwen3(&dir);
    let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
    let mut model = 0u64;
    // SAFETY: `c_dir` is a valid NUL-terminated UTF-8 path and `model` is a valid output pointer.
    unsafe {
        assert_eq!(rx_model_load_safetensors(c_dir.as_ptr(), 0, &mut model), RX_OK);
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
