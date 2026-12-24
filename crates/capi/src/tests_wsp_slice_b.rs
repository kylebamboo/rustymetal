#![allow(clippy::unwrap_used, clippy::expect_used)] // unit test code
//! Gemma 4 Slice B and routed-expert opt-in C ABI parity / rollback tests for `wsp.rs`.

use crate::models::{
    rx_cache_free, rx_cache_new, rx_model_forward, rx_model_free, rx_model_load_safetensors,
};
use crate::wsp::{
    RX_WSP_EDIT_OPTS_V1_SIZE, RxWspEditOpts, rx_wsp_apply_project_expert_columns, rx_wsp_commit,
    rx_wsp_rollback, rx_wsp_scale_expert_scalar, rx_wsp_seed_protected_direction,
    rx_wsp_session_free, rx_wsp_session_new, rx_wsp_set_allow_routed_experts, rx_wsp_snapshot,
};
use crate::wsp_util::POISONED_MSG;
use crate::{
    RX_ERR_INTERNAL, RX_ERR_INVALID_ARGUMENT, RX_ERR_INVALID_HANDLE, RX_ERR_UNSUPPORTED, RX_OK,
    llama_models, rx_array_free, rx_last_error, wsp_sessions,
};
use rustymetal::wsp::EditOp;
use rustymetal::{Array, Device, Dtype, safetensors};
use std::ffi::{CStr, CString};
use std::sync::atomic::Ordering;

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
        (format!("{p}embed_tokens.weight"), mk(&[v, d], 0.1, Dtype::BF16)),
        (format!("{l}.layer_scalar"), mk(&[1], 1.0, Dtype::F32)),
        (format!("{l}.router.proj.weight"), mk(&[num_e, d], 0.2, Dtype::F32)),
        (format!("{l}.router.scale"), mk(&[d], 1.0, Dtype::F32)),
        (format!("{l}.router.per_expert_scale"), sc),
        (format!("{l}.experts.gate_up_proj"), mk(&[num_e, 2 * im, d], 0.1, Dtype::BF16)),
        (format!("{l}.experts.down_proj"), mk(&[num_e, d, im], 0.1, Dtype::BF16)),
        (format!("{p}norm.weight"), mk(&[d], 1.0, Dtype::BF16)),
        ("lm_head.weight".into(), mk(&[v, d], 0.1, Dtype::BF16)),
    ];
    for (n, sh, val) in [
        ("self_attn.q_proj.weight", &[h * hd, d][..], 0.1),
        ("self_attn.k_proj.weight", &[hkv * hd, d], 0.1),
        ("self_attn.v_proj.weight", &[hkv * hd, d], 0.1),
        ("self_attn.o_proj.weight", &[d, h * hd], 0.1),
        ("self_attn.q_norm.weight", &[hd], 1.0),
        ("self_attn.k_norm.weight", &[hd], 1.0),
        ("mlp.gate_proj.weight", &[f, d], 0.1),
        ("mlp.up_proj.weight", &[f, d], 0.1),
        ("mlp.down_proj.weight", &[d, f], 0.1),
    ] {
        ts.push((format!("{l}.{n}"), mk(sh, val, Dtype::BF16)));
    }
    for n in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "pre_feedforward_layernorm_2",
        "post_feedforward_layernorm_1",
        "post_feedforward_layernorm_2",
    ] {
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

#[test]
fn set_allow_routed_experts_gates_project_expert_columns_and_rollback_parity() {
    let base = std::env::temp_dir().join(format!("rx-capi-routed-{}", std::process::id()));
    let raw_s = [1.0_f32.to_bits(), 1.0_f32.to_bits(), 1.0_f32.to_bits(), 1.0_f32.to_bits()];
    write_g4_1l(&base, 4, false, &raw_s);
    let (rust_dev, c_dev) = if cfg!(target_os = "macos") { (Device::Gpu, 0) } else { (Device::Cpu, 1) };
    let mut rust_m = rustymetal::nn::LlamaModel::load(&base, rust_dev).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut rust_m).unwrap();
    let mut rust_s = rustymetal::wsp::WeightEditSession::new(&rust_m).unwrap();
    rust_s.set_allow_routed_experts(true);

    let c_p = CString::new(base.to_str().unwrap()).unwrap();
    let (mut m, mut sess) = (0u64, 0u64);
    // SAFETY: Valid C string and aligned stack output pointers.
    unsafe {
        assert_eq!(rx_model_load_safetensors(c_p.as_ptr(), c_dev, &mut m), RX_OK);
        assert_eq!(rx_wsp_session_new(m, 4, &mut sess), RX_OK);
    }

    // 1. Invalid handle and epoch drift checks on `rx_wsp_set_allow_routed_experts`.
    assert_eq!(rx_wsp_set_allow_routed_experts(0, 1), RX_ERR_INVALID_HANDLE);
    let ms = llama_models().get_cloned(m).ok().unwrap();
    ms.epoch.fetch_add(1, Ordering::SeqCst);
    assert_eq!(rx_wsp_set_allow_routed_experts(sess, 1), RX_ERR_INVALID_ARGUMENT);
    assert_eq!(last_err(), "model epoch changed outside WSP session");
    ms.epoch.fetch_sub(1, Ordering::SeqCst);

    // 2. Default policy refuses routed expert column edits (`RX_ERR_UNSUPPORTED`).
    let cols = [0usize, 3usize];
    let dir_v: [f32; 16] = std::array::from_fn(|i| (i as f32 + 1.0) * 0.05);
    let mut opts = RxWspEditOpts {
        struct_size: RX_WSP_EDIT_OPTS_V1_SIZE as u32,
        reserved: 0,
        norm_preserving: 1,
        scalar: 0.75,
        expert: 2,
    };
    let down_bits = |lm: &rustymetal::nn::LlamaModel| {
        let rustymetal::moe::Experts::Dense { w } = &lm.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps else {
            panic!("expected Experts::Dense");
        };
        w.to_bits().unwrap()
    };
    let orig_bits = down_bits(&ms.lock.read().unwrap());
    // SAFETY: Valid stack slices and `RxWspEditOpts`.
    unsafe {
        assert_eq!(
            rx_wsp_apply_project_expert_columns(sess, 0, 1, cols.as_ptr(), cols.len(), dir_v.as_ptr(), dir_v.len(), &opts),
            RX_ERR_UNSUPPORTED
        );
    }
    assert!(last_err().contains("frozen by default safe-target policy"));

    // 3. Opt-in allows edit with 0-ULP Rust parity + 0-ULP rollback.
    assert_eq!(rx_wsp_set_allow_routed_experts(sess, 1), RX_OK);
    assert_eq!(rx_wsp_snapshot(sess), RX_OK);
    rust_s.snapshot();
    rust_s.apply(
        &mut rust_m,
        &EditOp::ProjectExpertColumns {
            layer: 0,
            target: rustymetal::wsp::ExpertTarget::Gemma4MoeDown,
            expert: 2,
            cols: cols.to_vec(),
            dir_f32: dir_v.to_vec(),
            alpha: 0.75,
            norm_preserving: true,
        },
    ).unwrap();
    // SAFETY: Valid stack slices and `RxWspEditOpts`.
    unsafe {
        assert_eq!(
            rx_wsp_apply_project_expert_columns(sess, 0, 1, cols.as_ptr(), cols.len(), dir_v.as_ptr(), dir_v.len(), &opts),
            RX_OK
        );
    }
    let edited_bits = down_bits(&ms.lock.read().unwrap());
    assert_ne!(edited_bits, orig_bits);
    assert_eq!(edited_bits, down_bits(&rust_m));

    // 4. Poisoned model lock rejects `rx_wsp_set_allow_routed_experts`, and rollback recovers 0-ULP.
    let ms_p = ms.clone();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _w = ms_p.lock.write().unwrap();
        panic!("poison");
    }));
    assert_eq!(rx_wsp_set_allow_routed_experts(sess, 0), RX_ERR_INTERNAL);
    assert_eq!(last_err(), POISONED_MSG);
    assert_eq!(rx_wsp_rollback(sess), RX_OK);
    assert!(!ms.lock.is_poisoned());
    assert_eq!(down_bits(&ms.lock.read().unwrap()), orig_bits);

    // 5. Disabling opt-in re-enforces default refusal.
    assert_eq!(rx_wsp_set_allow_routed_experts(sess, 0), RX_OK);
    opts.expert = 1;
    // SAFETY: Valid stack slices and `RxWspEditOpts`.
    unsafe {
        assert_eq!(
            rx_wsp_apply_project_expert_columns(sess, 0, 1, cols.as_ptr(), cols.len(), dir_v.as_ptr(), dir_v.len(), &opts),
            RX_ERR_UNSUPPORTED
        );
    }
    assert_eq!((rx_wsp_session_free(sess), rx_model_free(m)), (RX_OK, RX_OK));
    let _ = std::fs::remove_dir_all(&base);
}
