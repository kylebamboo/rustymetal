//! Regression tests for `wsp-prelude-arch-spec-parity`:
//! - `architectures[0]`-only (`GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM`, with
//!   `model_type` and window keys omitted) resolves `model_arch == "glm_loop"` and
//!   `loop_swa_window == 128` in `PreludeModelSpec::from_safetensors_dir_header_only` and
//!   `from_loaded_model`, matching `prelude_glm5` execution dispatch `0-ULP` on GPU & CPU.
//! - Explicit `model_type`, `loop_swa_window`, and `sliding_window` still take precedence,
//!   empty `text_config.model_type` falls through, and non-GLM / index-1 architectures keep
//!   `"llama"` / `0` defaults.

use super::round1_fixes::{GlmFixtureOpts, write_custom_glm_loop_dir};
use super::{TELEMETRY_LOCK, tmp_path, write_synthetic_dense_dir};
use rustymetal::alloc;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::nn::LlamaModel;
use rustymetal::wsp::{
    CachePreludeOpts, PreludeModelSpec, load_prelude, run_model_prelude_exact,
    run_streaming_prelude_dir,
};
use rustymetal::{Device, Error};
use std::path::Path;

fn rewrite_config_arch_only(src_cfg: &str, arch_name: &str) -> String {
    let mut lines: Vec<String> = src_cfg
        .lines()
        .filter(|l| !l.contains("\"model_type\"") && !l.contains("\"loop_swa_window\""))
        .map(str::to_string)
        .collect();
    // Insert `"architectures": ["<arch_name>"],` immediately after the opening `{`.
    lines.insert(1, format!("  \"architectures\": [\"{arch_name}\"],"));
    // Fix any trailing comma before closing `}` after removing `"loop_swa_window"`.
    if lines.len() >= 2 {
        let prev = lines.len() - 2;
        if let Some(stripped) = lines[prev].strip_suffix(',') {
            lines[prev] = stripped.to_string();
        }
    }
    lines.join("\n")
}

fn copy_glm_dir_with_config(src: &Path, dst: &Path, cfg_json: &str) {
    for fname in [
        "tokenizer.json",
        "model.safetensors.index.json",
        "s1.safetensors",
        "s2.safetensors",
    ] {
        std::fs::copy(src.join(fname), dst.join(fname)).unwrap();
    }
    std::fs::write(dst.join("config.json"), cfg_json).unwrap();
}

#[test]
fn architectures_only_glm_loop_spec_and_cache_prelude_roundtrip_0ulp() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    let ref_dir = tmp_path::TmpPath::dir("wsp-arch-parity", "ref-glm-loop");
    write_custom_glm_loop_dir(&ref_dir, &GlmFixtureOpts::default());
    let base_cfg = std::fs::read_to_string(ref_dir.join("config.json")).unwrap();
    let prompts = ref_dir.join("cal.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"abcdef\"}\n{\"prompt\":\"ghijkl\"}\n").unwrap();

    let ref_out = ref_dir.join("ref_x0.safetensors");
    let ref_rep = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: ref_dir.to_path_buf(),
        prompts_path: prompts.clone(),
        out_path: ref_out.clone(),
        slot: Some(2),
        batch_size: 2,
        seq_len: 6,
        device: Device::Gpu,
        skip_preflight: false,
    })
    .unwrap();
    let ref_spec = PreludeModelSpec::from_safetensors_dir_header_only(&ref_dir).unwrap();
    assert_eq!(ref_spec.model_arch, "glm_loop");
    assert_eq!(ref_spec.loop_swa_window, 128);
    assert_eq!(ref_rep.meta.model_arch, "glm_loop");
    assert_eq!(ref_rep.meta.loop_swa_window, 128);
    let ref_bundle = load_prelude(&ref_out, &ref_spec, Device::Gpu).unwrap();
    let ref_bits = ref_bundle.x0.to_bits().unwrap();

    for (tag, arch_name) in [
        ("cond-gen", "GlmLoopForConditionalGeneration"),
        ("causal-lm", "GlmLoopForCausalLM"),
    ] {
        let dir = tmp_path::TmpPath::dir("wsp-arch-parity", tag);
        let cfg = rewrite_config_arch_only(&base_cfg, arch_name);
        assert!(!cfg.contains("model_type"));
        assert!(!cfg.contains("loop_swa_window"));
        assert!(!cfg.contains("sliding_window"));
        copy_glm_dir_with_config(&ref_dir, &dir, &cfg);

        // 1. Header-only spec resolves model_arch == "glm_loop" and loop_swa_window == 128.
        let spec = PreludeModelSpec::from_safetensors_dir_header_only(&dir).unwrap();
        assert_eq!(spec.model_arch, "glm_loop", "{tag}: expected model_arch == glm_loop");
        assert_eq!(spec.loop_swa_window, 128, "{tag}: expected default loop_swa_window == 128");

        // 2. cache-prelude round-trip on GPU and CPU writes & validates matching header + 0-ULP x0.
        let out_gpu = dir.join("x0_gpu.safetensors");
        let out_cpu = dir.join("x0_cpu.safetensors");
        let rep_gpu = run_streaming_prelude_dir(&CachePreludeOpts {
            model_dir: dir.to_path_buf(),
            prompts_path: prompts.clone(),
            out_path: out_gpu.clone(),
            slot: Some(2),
            batch_size: 2,
            seq_len: 6,
            device: Device::Gpu,
            skip_preflight: false,
        })
        .unwrap();
        let rep_cpu = run_streaming_prelude_dir(&CachePreludeOpts {
            model_dir: dir.to_path_buf(),
            prompts_path: prompts.clone(),
            out_path: out_cpu.clone(),
            slot: Some(2),
            batch_size: 2,
            seq_len: 6,
            device: Device::Cpu,
            skip_preflight: false,
        })
        .unwrap();
        assert_eq!(rep_gpu.meta.model_arch, "glm_loop");
        assert_eq!(rep_gpu.meta.loop_swa_window, 128);
        assert_eq!(rep_cpu.meta.model_arch, "glm_loop");
        assert_eq!(rep_cpu.meta.loop_swa_window, 128);

        let b_gpu = load_prelude(&out_gpu, &spec, Device::Gpu).unwrap();
        let b_cpu = load_prelude(&out_cpu, &spec, Device::Cpu).unwrap();
        assert_eq!(b_gpu.x0.to_bits().unwrap(), b_cpu.x0.to_bits().unwrap(), "{tag}: GPU == CPU 0-ULP");
        assert_eq!(
            b_gpu.x0.to_bits().unwrap(),
            ref_bits,
            "{tag}: architectures[0]-only cache-prelude must match explicit model_type 0-ULP"
        );

        // 3. Loaded-model spec agrees with header-only spec and matches run_model_prelude_exact 0-ULP.
        let gguf_src = tmp_path::TmpPath::dir("wsp-arch-parity", &format!("gguf-{tag}"));
        for fname in ["config.json", "model.safetensors.index.json", "s1.safetensors", "s2.safetensors"] {
            std::fs::copy(dir.join(fname), gguf_src.join(fname)).unwrap();
        }
        let gguf_path = gguf_src.join("ref.gguf");
        convert_hf_dir(&gguf_src, &gguf_path, &ConvertOptions::new(GgmlType::BF16)).unwrap();
        let loaded_glm = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
        let loaded_spec = PreludeModelSpec::from_loaded_model(&dir, &loaded_glm).unwrap();
        assert_eq!(loaded_spec.model_arch, "glm_loop", "{tag}: from_loaded_model arch");
        assert_eq!(loaded_spec.loop_swa_window, 128, "{tag}: from_loaded_model window");
        assert_eq!(loaded_spec, spec, "{tag}: from_loaded_model == from_safetensors_dir_header_only");

        let reloaded = load_prelude(&out_gpu, &loaded_spec, Device::Gpu).unwrap();
        let toks = reloaded.token_ids.to_bits().unwrap();
        let (exact_x0, _) = run_model_prelude_exact(&loaded_glm, &toks, 2, 2).unwrap();
        assert_eq!(
            reloaded.x0.to_bits().unwrap(),
            exact_x0.to_bits().unwrap(),
            "{tag}: streamed prelude == loaded model Exact 0-ULP"
        );
    }
}

#[test]
fn explicit_model_type_empty_text_config_and_window_precedence() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    let dir = tmp_path::TmpPath::dir("wsp-arch-parity", "precedence");
    write_synthetic_dense_dir(&dir);

    let base_body = r#""vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
  "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2,
  "head_dim": 4, "rms_norm_eps": 1e-5, "rope_theta": 10000.0"#;

    let cases: [(&str, String, &str, usize); 12] = [
        (
            "empty-text-config-and-root-arch",
            format!(
                r#"{{ "architectures": ["GlmLoopForConditionalGeneration"], "text_config": {{ "model_type": "", {base_body} }} }}"#
            ),
            "glm_loop",
            128,
        ),
        (
            "empty-text-config-falls-back-to-root-model-type",
            format!(
                r#"{{ "model_type": "glm_loop_text", "architectures": ["GlmLoopForConditionalGeneration"], "text_config": {{ "model_type": "", {base_body} }} }}"#
            ),
            "glm_loop_text",
            128,
        ),
        (
            "explicit-model-type-beats-arch",
            format!(
                r#"{{ "model_type": "glm_loop_text", "architectures": ["GlmLoopForCausalLM"], {base_body} }}"#
            ),
            "glm_loop_text",
            128,
        ),
        (
            "explicit-loop-swa-window-64",
            format!(
                r#"{{ "architectures": ["GlmLoopForCausalLM"], "loop_swa_window": 64, {base_body} }}"#
            ),
            "glm_loop",
            64,
        ),
        (
            "explicit-loop-swa-window-0",
            format!(
                r#"{{ "architectures": ["GlmLoopForCausalLM"], "loop_swa_window": 0, {base_body} }}"#
            ),
            "glm_loop",
            0,
        ),
        (
            "null-loop-swa-falls-back-to-sliding-window",
            format!(
                r#"{{ "architectures": ["GlmLoopForCausalLM"], "loop_swa_window": null, "sliding_window": 32, {base_body} }}"#
            ),
            "glm_loop",
            32,
        ),
        (
            "loop-swa-window-beats-sliding-window",
            format!(
                r#"{{ "architectures": ["GlmLoopForCausalLM"], "loop_swa_window": 64, "sliding_window": 32, {base_body} }}"#
            ),
            "glm_loop",
            64,
        ),
        (
            "non-glm-arch-defaults-llama-0",
            format!(r#"{{ "architectures": ["LlamaForCausalLM"], {base_body} }}"#),
            "llama",
            0,
        ),
        (
            "glm-arch-at-index-1-not-recognized",
            format!(
                r#"{{ "architectures": ["LlamaForCausalLM", "GlmLoopForCausalLM"], {base_body} }}"#
            ),
            "llama",
            0,
        ),
        (
            "explicit-mistral-sliding-window-16",
            format!(r#"{{ "model_type": "mistral", "sliding_window": 16, {base_body} }}"#),
            "mistral",
            16,
        ),
        (
            "dense-mistral-null-loop-swa-preserves-zero",
            format!(
                r#"{{ "model_type": "mistral", "loop_swa_window": null, "sliding_window": 32, {base_body} }}"#
            ),
            "mistral",
            0,
        ),
        (
            "dense-empty-text-config-preserves-llama",
            format!(
                r#"{{ "model_type": "mistral", "text_config": {{ "model_type": "", {base_body} }} }}"#
            ),
            "llama",
            0,
        ),
    ];

    for (tag, cfg, want_arch, want_win) in cases {
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let spec = PreludeModelSpec::from_safetensors_dir_header_only(&dir).unwrap();
        assert_eq!(spec.model_arch, want_arch, "{tag}: model_arch mismatch");
        assert_eq!(spec.loop_swa_window, want_win, "{tag}: loop_swa_window mismatch");
    }

    // Dense backward-compat fixture: mistral with loop_swa_window: null & sliding_window: 32
    // preserves loop_swa_window == 0 in BOTH header-only and loaded-model specs, loading a v1
    // cache with loop_swa_window = 0 under the same W0 and matching run_model_prelude_exact 0-ULP.
    let prompts = dir.join("cal.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"abcd\"}\n").unwrap();
    let mistral_null_cfg = format!(
        r#"{{ "model_type": "mistral", "loop_swa_window": null, "sliding_window": 32, "tie_word_embeddings": true, {base_body} }}"#
    );
    std::fs::write(dir.join("config.json"), mistral_null_cfg).unwrap();
    let mistral_out = dir.join("mistral_null_x0.safetensors");
    let mistral_rep = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: dir.to_path_buf(),
        prompts_path: prompts.clone(),
        out_path: mistral_out.clone(),
        slot: Some(2),
        batch_size: 1,
        seq_len: 4,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    assert_eq!(mistral_rep.meta.model_arch, "mistral");
    assert_eq!(mistral_rep.meta.loop_swa_window, 0);
    let mistral_hdr = PreludeModelSpec::from_safetensors_dir_header_only(&dir).unwrap();
    let loaded_mistral = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let mistral_loaded = PreludeModelSpec::from_loaded_model(&dir, &loaded_mistral).unwrap();
    assert_eq!(mistral_hdr.model_arch, "mistral");
    assert_eq!(mistral_hdr.loop_swa_window, 0);
    assert_eq!(mistral_loaded, mistral_hdr);
    let b_hdr = load_prelude(&mistral_out, &mistral_hdr, Device::Cpu).unwrap();
    let b_loaded = load_prelude(&mistral_out, &mistral_loaded, Device::Cpu).unwrap();
    let toks = b_loaded.token_ids.to_bits().unwrap();
    let (ref_x0, _) = run_model_prelude_exact(&loaded_mistral, &toks, 1, 2).unwrap();
    assert_eq!(b_hdr.x0.to_bits().unwrap(), ref_x0.to_bits().unwrap());

    // Verify load_prelude refuses a mismatched llama/0 prelude against a glm_loop/128 spec.
    let llama_cfg = format!(
        r#"{{ "model_type": "llama", "architectures": ["LlamaForCausalLM"], {base_body} }}"#
    );
    std::fs::write(dir.join("config.json"), llama_cfg).unwrap();
    let llama_out = dir.join("llama_x0.safetensors");
    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: dir.to_path_buf(),
        prompts_path: prompts,
        out_path: llama_out.clone(),
        slot: Some(2),
        batch_size: 1,
        seq_len: 4,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    let mut glm_spec = PreludeModelSpec::from_safetensors_dir_header_only(&dir).unwrap();
    glm_spec.model_arch = "glm_loop".into();
    glm_spec.loop_swa_window = 128;
    let err_arch = load_prelude(&llama_out, &glm_spec, Device::Cpu).err().unwrap();
    assert!(
        matches!(err_arch, Error::InvalidArgument(ref m) if m.contains("model_arch: prelude llama, model glm_loop")),
        "expected model_arch mismatch error, got {err_arch}"
    );
    glm_spec.model_arch = "llama".into();
    let err_win = load_prelude(&llama_out, &glm_spec, Device::Cpu).err().unwrap();
    assert!(
        matches!(err_win, Error::InvalidArgument(ref m) if m.contains("loop_swa_window: prelude 0, model 128")),
        "expected loop_swa_window mismatch error, got {err_win}"
    );
}
