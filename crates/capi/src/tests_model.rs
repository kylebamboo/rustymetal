#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Model-handle lifecycle through the C ABI on a synthetic one-layer model: size queries, stale KV
//! caches after a LoRA / exec-mode change, a poisoned model lock, and adapter path kinds.

#[path = "../tests/common/mod.rs"]
mod common;
#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

use super::generate::*;
use super::models::*;
use super::*;
use std::ffi::{CStr, CString};

fn last_err_str() -> String {
    // SAFETY: `rx_last_error()` always returns a valid NUL-terminated string.
    unsafe { CStr::from_ptr(rx_last_error()).to_str().unwrap().to_string() }
}

fn load(dir: &std::path::Path) -> (u64, std::path::PathBuf) {
    let model = dir.join("m.gguf");
    let lora = dir.join("l.gguf");
    common::write_phi4_and_lora(&model, &lora, 7);
    let c = CString::new(model.to_str().unwrap()).unwrap();
    let mut h = 0u64;
    // SAFETY: valid C string and output pointer.
    assert_eq!(unsafe { rx_model_load_gguf(c.as_ptr(), 1, &mut h) }, RX_OK);
    (h, lora)
}

fn lora_load(h: u64, p: &std::path::Path) -> i32 {
    let c = CString::new(p.to_str().unwrap()).unwrap();
    // SAFETY: valid C string.
    unsafe { rx_model_lora_load(h, c.as_ptr()) }
}

fn forward(h: u64, cache: u64) -> i32 {
    let mut out = 0u64;
    // SAFETY: valid token array and output pointer.
    let rc = unsafe { rx_model_forward(h, cache, [1u32, 2].as_ptr(), 2, true, &mut out) };
    if rc == RX_OK {
        assert_eq!(rx_array_free(out), RX_OK);
    }
    rc
}

#[test]
fn generate_size_query_resolves_the_model_handle() {
    let tmp = tmp_path::TmpPath::dir("capi-size-query", "d");
    let (h, _) = load(&tmp);
    let mut buf = [0u64; 18];
    let p = buf.as_mut_ptr().cast::<RxSamplerParams>();
    let mut n = 0usize;
    // SAFETY: `buf` is 144 aligned bytes.
    unsafe {
        assert_eq!(rx_sampler_params_default(p, 144), RX_OK);
        (*p).max_new_tokens = 5;
        assert_eq!(rx_model_generate(h, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_OK);
        assert_eq!(n, 5);
        assert_eq!(rx_model_generate(0, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_model_generate(h + 9999, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_ERR_INVALID_HANDLE);
        // an implausible struct_size is refused, never scanned or allocated
        (*p).struct_size = u32::MAX;
        assert_eq!(rx_model_generate(h, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_ERR_INVALID_ARGUMENT);
        assert!(last_err_str().contains("struct_size"), "{}", last_err_str());
        assert_eq!(rx_sampler_params_default(p, usize::MAX), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_sampler_params_default(p, RX_SAMPLER_PARAMS_MAX_SIZE + 1), RX_ERR_INVALID_ARGUMENT);
    }
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn kv_cache_goes_stale_after_lora_or_exec_mode_change() {
    let tmp = tmp_path::TmpPath::dir("capi-stale-cache", "d");
    let (h, lora) = load(&tmp);
    let mut c = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c) }, RX_OK);
    assert_eq!(forward(h, c), RX_OK);
    assert_eq!(rx_model_set_exec_mode(h, RX_EXEC_MODE_EXACT), RX_OK, "no-op mode change");
    assert_eq!(forward(h, c), RX_OK, "an unchanged exec mode keeps the cache valid");
    assert_eq!(lora_load(h, &lora), RX_OK);
    assert_eq!(forward(h, c), RX_ERR_INVALID_ARGUMENT);
    assert!(last_err_str().contains("stale KV cache") && last_err_str().contains("rx_cache_new"), "{}", last_err_str());
    let mut c2 = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c2) }, RX_OK);
    assert_eq!(forward(h, c2), RX_OK);
    assert_eq!(rx_model_set_exec_mode(h, RX_EXEC_MODE_FAST), RX_OK);
    assert_eq!(forward(h, c2), RX_ERR_INVALID_ARGUMENT);
    let mut c3 = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c3) }, RX_OK);
    let mut was = false;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_lora_detach(h, &mut was) }, RX_OK);
    assert!(was);
    assert_eq!(forward(h, c3), RX_ERR_INVALID_ARGUMENT, "detach changes the weights too");
    // a cache belongs to its model
    let (h2, _) = load(&tmp);
    let mut c4 = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h2, &mut c4) }, RX_OK);
    assert_eq!(forward(h, c4), RX_ERR_INVALID_ARGUMENT);
    assert!(last_err_str().contains("not"), "{}", last_err_str());
    for c in [c, c2, c3, c4] {
        assert_eq!(rx_cache_free(c), RX_OK);
    }
    assert_eq!(rx_model_free(h), RX_OK);
    assert_eq!(rx_model_free(h2), RX_OK);
}

fn logits_bits(h: u64) -> Vec<u32> {
    let mut c = 0u64;
    let mut out = 0u64;
    let mut n = 0usize;
    // SAFETY: valid output pointers and token array.
    unsafe {
        assert_eq!(rx_cache_new(h, &mut c), RX_OK);
        assert_eq!(rx_model_forward(h, c, [1u32, 2, 3].as_ptr(), 3, true, &mut out), RX_OK);
        assert_eq!(rx_array_size(out, &mut n), RX_OK);
        let mut bits = vec![0u32; n];
        assert_eq!(rx_array_to_bits(out, bits.as_mut_ptr(), n), RX_OK);
        assert_eq!(rx_array_free(out), RX_OK);
        assert_eq!(rx_cache_free(c), RX_OK);
        bits
    }
}

/// Panic inside a model update; `mid_install` mimics a panic after `install_into` took the old
/// adapter out and began swapping weights (the flag `commit_install` raises).
fn poison(h: u64, mid_install: bool) {
    let r = std::panic::catch_unwind(|| {
        with_model_mut(h, |m| -> std::result::Result<((), bool), FfiError> {
            if mid_install {
                drop(m.adapter.take());
                m.install_in_progress = true;
            }
            panic!("boom")
        })
    });
    assert!(r.is_err());
}

#[test]
fn poisoned_model_with_an_adapter_is_recovered_by_detach() {
    let tmp = tmp_path::TmpPath::dir("capi-poison", "d");
    let (h, lora) = load(&tmp);
    let base = logits_bits(h);
    assert_eq!(lora_load(h, &lora), RX_OK);
    poison(h, false);
    let mut v = 0usize;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v) }, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("model unusable") && last_err_str().contains("rx_model_lora_detach"), "{}", last_err_str());
    assert_eq!(rx_model_set_exec_mode(h, RX_EXEC_MODE_FAST), RX_ERR_INTERNAL);
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_OK);
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v) }, RX_OK);
    assert_eq!(v, 16);
    assert_eq!(logits_bits(h), base, "detach restored the base weights bit for bit");
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn poisoned_model_mid_install_stays_refused_but_an_early_panic_recovers() {
    let tmp = tmp_path::TmpPath::dir("capi-poison-none", "d");
    let (h, lora) = load(&tmp);
    assert_eq!(lora_load(h, &lora), RX_OK);
    // a panic before any weight changed (validation, exec-mode update) with no adapter: recoverable
    assert_eq!(lora_load(h, &lora), RX_OK);
    assert!(with_model(h, |m| Ok(!m.install_in_progress)).ok() == Some(true), "a finished install clears the flag");
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_OK);
    poison(h, false);
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_OK);
    let mut v0 = 0usize;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v0) }, RX_OK, "the early panic left a usable model");
    assert_eq!(lora_load(h, &lora), RX_OK);
    poison(h, true); // the adapter was taken out mid-install: nothing records what was swapped
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("unrecoverable") && last_err_str().contains("rx_model_free"), "{}", last_err_str());
    let mut v = 0usize;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v) }, RX_ERR_INTERNAL, "still poisoned");
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn lora_load_names_the_expected_path_kinds() {
    let tmp = tmp_path::TmpPath::dir("capi-lora-path", "d");
    let (h, lora) = load(&tmp);
    for name in ["adapter_model.safetensors", "adapter_config.json"] {
        let f = tmp.join(name);
        std::fs::write(&f, b"{}").unwrap();
        assert_eq!(lora_load(h, &f), RX_ERR_INVALID_ARGUMENT, "{name}");
        let e = last_err_str();
        assert!(e.contains("PEFT adapter directory") && e.contains("GGUF LoRA file"), "{e}");
    }
    assert_eq!(lora_load(h + 9999, &tmp.join("adapter_model.safetensors")), RX_ERR_INVALID_HANDLE, "the handle is resolved before the path");
    assert_eq!(lora_load(h, &lora), RX_OK, "a GGUF LoRA file still loads");
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn unaligned_out_ptrs_on_model_cache_and_loaders_do_not_leak_or_mutate() {
    let tmp = tmp_path::TmpPath::dir("capi-unaligned-model", "d");
    let (h, _) = load(&tmp);
    let model_path = CString::new(tmp.join("m.gguf").to_str().unwrap()).unwrap();
    let missing_path = CString::new(tmp.join("does-not-exist.gguf").to_str().unwrap()).unwrap();
    let mut handle_sentinel = [0xBBu8; 24];
    let mut len_sentinel = [0xDDu8; 24];
    let mut tok_sentinel = [0xEEu8; 24];

    // Loader entry points must reject unaligned `out_handle` upfront (before opening/loading files).
    // SAFETY: Valid C strings; intentionally unaligned `out_handle` inside stack buffer.
    unsafe {
        let bad_out = handle_sentinel.as_mut_ptr().add(1).cast::<u64>();
        assert_eq!(rx_model_load_gguf(model_path.as_ptr(), 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert!(last_err_str().contains("unaligned"), "{}", last_err_str());
        assert_eq!(rx_model_load_safetensors(missing_path.as_ptr(), 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_bert_load_gguf(missing_path.as_ptr(), 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_bert_load_safetensors(missing_path.as_ptr(), 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_tokenizer_from_file(missing_path.as_ptr(), bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_tokenizer_from_gguf(missing_path.as_ptr(), bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_bert_forward(0, [1u32].as_ptr(), 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_bert_embed(0, [1u32].as_ptr(), 1, 0, 0, false, bad_out), RX_ERR_INVALID_ARGUMENT);
    }

    // `rx_cache_new` must reject unaligned `out_handle` with zero leaked `kv_caches()` entries.
    assert_eq!(kv_caches().count_where(|c| c.model == h), 0);
    // SAFETY: Live model handle `h`; intentionally unaligned `out_handle`.
    unsafe {
        let bad_out = handle_sentinel.as_mut_ptr().add(1).cast::<u64>();
        assert_eq!(rx_cache_new(h, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert!(last_err_str().contains("unaligned"), "{}", last_err_str());
    }
    assert_eq!(kv_caches().count_where(|c| c.model == h), 0, "rx_cache_new leaked KvCache handle");

    // `rx_model_forward` must reject unaligned `out_logits` without mutating cache or leaking logits array.
    let mut c = 0u64;
    // SAFETY: Live model handle and aligned output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c) }, RX_OK);
    let prompt5 = [1u32, 2, 3, 4, 5];
    assert_eq!(arrays().count_where(|a| a.shape() == [5, 16]), 0);
    // SAFETY: Live handles and valid prompt; intentionally unaligned `out_logits`.
    unsafe {
        let bad_out = handle_sentinel.as_mut_ptr().add(1).cast::<u64>();
        assert_eq!(rx_model_forward(h, c, prompt5.as_ptr(), 5, false, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert!(last_err_str().contains("unaligned"), "{}", last_err_str());
    }
    let mut clen = usize::MAX;
    // SAFETY: Valid cache handle and aligned output pointer.
    assert_eq!(unsafe { rx_cache_len(c, &mut clen) }, RX_OK);
    assert_eq!(clen, 0, "rx_model_forward mutated KvCache on unaligned out_logits");
    assert_eq!(arrays().count_where(|a| a.shape() == [5, 16]), 0, "rx_model_forward leaked logits handle");

    // `rx_model_generate_greedy` and `rx_model_generate` reject unaligned `out_len` and `out_tokens` upfront.
    let mut pbuf = [0u64; 18];
    let p = pbuf.as_mut_ptr().cast::<RxSamplerParams>();
    let mut out_len = 0x77usize;
    // SAFETY: Valid aligned params struct; intentionally unaligned `out_len` / `out_tokens`.
    unsafe {
        assert_eq!(rx_sampler_params_default(p, RX_SAMPLER_PARAMS_V1_SIZE), RX_OK);
        (*p).max_new_tokens = 2;
        let bad_len = len_sentinel.as_mut_ptr().add(1).cast::<usize>();
        let bad_toks = tok_sentinel.as_mut_ptr().add(1).cast::<u32>();
        assert_eq!(
            rx_model_generate_greedy(h, [1u32].as_ptr(), 1, 2, std::ptr::null(), 0, std::ptr::null_mut(), 2, bad_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_model_generate_greedy(h, [1u32].as_ptr(), 1, 2, std::ptr::null(), 0, bad_toks, 2, &mut out_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_model_generate(h, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, bad_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_model_generate(h, [1u32].as_ptr(), 1, p, bad_toks, 2, &mut out_len),
            RX_ERR_INVALID_ARGUMENT
        );
    }
    assert_eq!(out_len, 0x77, "generate mutated out_len before rejecting unaligned out_tokens");
    assert!(handle_sentinel.iter().all(|&b| b == 0xBB));
    assert!(len_sentinel.iter().all(|&b| b == 0xDD));
    assert!(tok_sentinel.iter().all(|&b| b == 0xEE));

    assert_eq!(rx_cache_free(c), RX_OK);
    assert_eq!(rx_model_free(h), RX_OK);
}

fn write_synth_inkling2_gguf(path: &std::path::Path, looped: bool) {
    use rustymetal::gguf::{ArrayValue, Value};

    let arch = if looped { "inkling2_loop" } else { "inkling2" };
    let (d, h, hkv, hd) = (16usize, 2usize, 1usize, 8usize);
    let (d_rel, rel_ext, swa_w) = (4usize, 8usize, 4usize);
    let (n_layers, res_blk, k_conv) = (6usize, 2usize, 4usize);
    let (core_start, core_end, loop_passes) = (2usize, 4usize, 3u32);
    let (n_exp, top_k, im) = (2usize, 1usize, 16usize);
    let (v_pad, v_unpad) = (32usize, 24usize);
    let is_swa: Vec<bool> = (0..n_layers).map(|i| i % 2 == 0).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("capi-synth-inkling2".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32; n_layers]))),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32; n_layers]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.key_length_swa"), Value::U32(hd as u32)),
        (k("attention.value_length_swa"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), Value::U32(0)),
        (k("vocab_size"), Value::U32(v_pad as u32)),
        (k("vocab_size_unpadded"), Value::U32(v_unpad as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(8.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(res_blk as u32)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
    ];
    if looped {
        md.extend([
            (k("loop.start"), Value::U32(core_start as u32)),
            (k("loop.end"), Value::U32(core_end as u32)),
            (k("loop.count"), Value::U32(loop_passes)),
            (k("loop.gate_rank"), Value::U32(4)),
        ]);
    }

    let mut st = 1001u64;
    let mut ts = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32| {
        let n: usize = shape.iter().product();
        let vals = if name.ends_with("norm.weight") {
            common::lcg_vec(&mut st, n, 0.2).into_iter().map(|v| 1.0 + v).collect()
        } else {
            common::lcg_vec(&mut st, n, scale)
        };
        ts.push(common::gt_f32(&name, &vals, shape));
    };

    add("token_embd.weight".into(), &[v_pad, d], 0.5);
    add("token_embd_norm.weight".into(), &[d], 1.0);
    add("output_norm.weight".into(), &[d], 1.0);
    add("output_res_query.weight".into(), &[d], 0.6);
    add("output.weight".into(), &[v_pad, d], 0.4);

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(p("attn_q.weight"), &[h * hd, d], 0.4);
        add(p("attn_k.weight"), &[hkv * hd, d], 0.4);
        add(p("attn_v.weight"), &[hkv * hd, d], 0.4);
        add(p("attn_output.weight"), &[d, h * hd], 0.4);
        add(p("attn_gate.weight"), &[h * hd, d], 0.5);
        add(p("attn_rel.weight"), &[h * d_rel, d], 0.5);
        add(p("attn_sink_proj.weight"), &[h, d], 0.7);
        add(p("attn_q_clip.weight"), &[h, hd], 1.2);
        add(p("attn_rel_clip.weight"), &[h, d_rel], 1.2);
        add(p("attn_rel_bias.weight"), &[ext, d_rel], 0.9);
        add(p("attn_k_conv.weight"), &[hkv * hd, k_conv], 0.35);
        add(p("attn_v_conv.weight"), &[hkv * hd, k_conv], 0.35);
        add(p("attn_post_conv.weight"), &[d, k_conv], 0.35);
        add(p("ffn_post_conv.weight"), &[d, k_conv], 0.35);
        if swa {
            add(p("attn_norm.weight"), &[d], 1.0);
        } else {
            add(p("attn_q_inp_norm.weight"), &[d], 1.0);
            add(p("attn_k_inp_norm.weight"), &[d], 1.0);
            add(p("attn_v_inp_norm.weight"), &[d], 1.0);
            add(p("attn_k_conv_proj.weight"), &[k_conv * hkv, d], 0.5);
            add(p("attn_v_conv_proj.weight"), &[k_conv * hkv, d], 0.5);
        }
        if i > 0 {
            if swa {
                add(p("attn_res_query.weight"), &[d], 0.6);
            } else {
                add(p("attn_res_query.weight"), &[3, d], 0.6);
            }
        }
        add(p("ffn_res_query.weight"), &[d], 0.6);
        add(p("ffn_norm.weight"), &[d], 1.0);
        add(p("ffn_gate_inp.weight"), &[n_exp, d], 0.8);
        add(p("exp_probs_b.bias"), &[n_exp], 0.15);
        add(p("ffn_gate_up_exps.weight"), &[n_exp, 2 * im, d], 0.45);
        add(p("ffn_down_exps.weight"), &[n_exp, d, im], 0.45);
    }

    if looped {
        let rank = 4usize;
        for ip in core_start..core_end {
            let p = |s: &str| format!("blk.{ip}.{s}");
            add(p("loop_msg_query.weight"), &[4, d], 0.7);
            for nm in ["q", "k", "v", "ffn"] {
                add(p(&format!("loop_{nm}_ctrl_down.weight")), &[rank, 2 * d], 0.5);
                add(p(&format!("loop_{nm}_ctrl_gain.weight")), &[d, rank], 0.8);
                add(p(&format!("loop_{nm}_ctrl_forget.weight")), &[d, rank], 0.5);
            }
        }
    }

    common::write_gguf(path, &md, &ts);
}

#[test]
fn inkling2_loop_depth_nlls_capi_happy_path_and_refusals() {
    let tmp = tmp_path::TmpPath::dir("capi-ink2-depth-probe", "d");
    let loop_path = tmp.join("ink2_loop.gguf");
    let noloop_path = tmp.join("ink2_noloop.gguf");
    write_synth_inkling2_gguf(&loop_path, true);
    write_synth_inkling2_gguf(&noloop_path, false);

    let (h_phi, _) = load(&tmp);
    let c_loop = CString::new(loop_path.to_str().unwrap()).unwrap();
    let c_noloop = CString::new(noloop_path.to_str().unwrap()).unwrap();
    let mut h_loop = 0u64;
    let mut h_noloop = 0u64;
    // SAFETY: valid C strings and output pointers.
    unsafe {
        assert_eq!(rx_model_load_gguf(c_loop.as_ptr(), 1, &mut h_loop), RX_OK);
        assert_eq!(rx_model_load_gguf(c_noloop.as_ptr(), 1, &mut h_noloop), RX_OK);
    }

    let tokens = [2u32, 7, 13, 4, 19, 11];
    let mut out_nlls = [-1.0f32; 4];
    let mut out_len = 99usize;

    // 1. Happy path: NULL mask scores all T - 1 positions; 0-ULP parity with Rust API.
    // SAFETY: valid model handle, token slice, and output buffers.
    unsafe {
        assert_eq!(
            rx_inkling2_loop_depth_nlls(
                h_loop,
                tokens.as_ptr(),
                tokens.len(),
                std::ptr::null(),
                0,
                out_nlls.as_mut_ptr(),
                out_nlls.len(),
                &mut out_len,
            ),
            RX_OK
        );
    }
    assert_eq!(out_len, 3);
    let rust_all = with_model(h_loop, |m| {
        Ok(rustymetal::nn::inkling2_loop_depth_nlls(m, &tokens, &vec![true; tokens.len() - 1])?)
    })
    .ok()
    .unwrap();
    for k in 0..3 {
        assert_eq!(out_nlls[k].to_bits(), rust_all[k].to_bits(), "NULL mask depth k={}", k + 1);
    }
    assert_ne!(out_nlls[0].to_bits(), out_nlls[2].to_bits());

    // 2. Happy path: partial uint8 mask (non-zero bytes 1, 2, 255 treated as true).
    let mask_u8 = [0u8, 1, 0, 2, 255];
    let mask_bool = [false, true, false, true, true];
    let mut out_part = [-1.0f32; 3];
    let mut out_part_len = 0usize;
    // SAFETY: valid buffers.
    unsafe {
        assert_eq!(
            rx_inkling2_loop_depth_nlls(
                h_loop,
                tokens.as_ptr(),
                tokens.len(),
                mask_u8.as_ptr(),
                mask_u8.len(),
                out_part.as_mut_ptr(),
                out_part.len(),
                &mut out_part_len,
            ),
            RX_OK
        );
    }
    assert_eq!(out_part_len, 3);
    let rust_part = with_model(h_loop, |m| {
        Ok(rustymetal::nn::inkling2_loop_depth_nlls(m, &tokens, &mask_bool)?)
    })
    .ok()
    .unwrap();
    for k in 0..3 {
        assert_eq!(out_part[k].to_bits(), rust_part[k].to_bits(), "partial mask depth k={}", k + 1);
    }

    // 3. Refusal paths: exact status codes, non-empty rx_last_error(), zero output mutation.
    let mut guard_nlls = [42.0f32; 3];
    let mut guard_len = 77usize;
    let mut unaligned_buf = [0xAAu8; 32];
    // SAFETY: intentionally exercising checked FFI refusal paths.
    unsafe {
        // Non-Inkling2 and non-looped Inkling2 -> RX_ERR_UNSUPPORTED.
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_phi, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_UNSUPPORTED
        );
        assert!(last_err_str().contains("Inkling 2 looped"), "{}", last_err_str());
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_noloop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_UNSUPPORTED
        );
        assert!(last_err_str().contains("loop_cfg"), "{}", last_err_str());

        // Invalid model handle -> RX_ERR_INVALID_HANDLE.
        assert_eq!(
            rx_inkling2_loop_depth_nlls(0, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_INVALID_HANDLE
        );

        // Null / unaligned output pointers -> RX_ERR_INVALID_ARGUMENT.
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, std::ptr::null_mut(), 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, std::ptr::null_mut()),
            RX_ERR_INVALID_ARGUMENT
        );
        let bad_f32 = unaligned_buf.as_mut_ptr().add(1).cast::<f32>();
        let bad_usize = unaligned_buf.as_mut_ptr().add(1).cast::<usize>();
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, bad_f32, 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, bad_usize),
            RX_ERR_INVALID_ARGUMENT
        );

        // Null tokens / T < 2 / mask mismatches / zero masked targets / out_cap < num_passes.
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, std::ptr::null(), 4, std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), 1, std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 3, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), mask_u8.as_ptr(), 3, guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        let zeros = [0u8; 5];
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), zeros.as_ptr(), zeros.len(), guard_nlls.as_mut_ptr(), 3, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_inkling2_loop_depth_nlls(h_loop, tokens.as_ptr(), tokens.len(), std::ptr::null(), 0, guard_nlls.as_mut_ptr(), 2, &mut guard_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert!(last_err_str().contains("capacity"), "{}", last_err_str());
    }
    assert_eq!(guard_nlls, [42.0f32; 3], "error path mutated out_nlls");
    assert_eq!(guard_len, 77usize, "error path mutated out_len");
    assert!(unaligned_buf.iter().all(|&b| b == 0xAA));

    assert_eq!(rx_model_free(h_phi), RX_OK);
    assert_eq!(rx_model_free(h_loop), RX_OK);
    assert_eq!(rx_model_free(h_noloop), RX_OK);
}
