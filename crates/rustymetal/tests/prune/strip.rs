#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 1 (`prune-strip-vision`) unit & integration contract suite:
//! - Shared `strip_vision::normalize` skip prefixes, wrapper unwraps, protected-first PLE checks
//!   (`E1.4`), and residual multimodal refusals (`E1.10`).
//! - Typed `Error` variants & verbatim strings for `E1.1–E1.6`, `E1.9`, `E1.10`, corrupt headers,
//!   and canonical SIGBUS input-as-output refusal.
//! - Multi-shard `model.safetensors.index.json` pruning, vision-only shard omission,
//!   `config.json` `text_config` promotion with `tie_word_embeddings` inheritance, PLE &
//!   `vocab_size` (`<image>`/`<audio>` token IDs, `-0.0`/subnormal bits) byte-exact preservation,
//!   and verbatim non-safetensors sidecar copying.
//! - `mistral4` byte-identical golden parity across `convert_hf_dir`, `hf-to-gguf --text-only`,
//!   and `prune strip-vision` -> `hf-to-gguf`, plus 0-ULP logits parity on wrapped `Qwen3`.
//! - Hardened zero-copy streaming proof (`PeakMemTracer` `peak_metal_alloc_bytes == 0`,
//!   `released_bytes >= 0.95 * streamed`, `resident_size` RSS delta `<= 64 MiB`,
//!   `HOSTMEM_LIVE`/`HOSTMEM_MAPPED_LIVE` zero-leak, and `TensorHook` interrupt atomicity).

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use kernels::metal::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE};
use reference::rng::Rng;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::gguf_write::request_interrupt;
use rustymetal::hf_to_gguf::{ConvertOptions, TensorHook, convert_hf_dir};
use rustymetal::json;
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::prune::safetensors_stream::{StreamReader, StreamTensorEntry, write_safetensors_shard};
use rustymetal::prune::strip_vision::{
    MULTIMODAL_SKIP_PREFIXES, StripVisionOptions, has_residual_multimodal_prefix,
    is_multimodal_skip_prefix, is_protected, normalize, promote_text_config, strip_vision_dir,
    unwrap_language_model,
};
use rustymetal::{Device, Error};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;
use tmp_path::TmpPath;

fn write_raw_st(path: &Path, metadata: &[(&str, &str)], entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            json::write_string(k, &mut header);
            header.push(':');
            json::write_string(v, &mut header);
        }
        header.push('}');
    }
    let mut off = 0usize;
    for (name, dtype, shape, bytes) in entries {
        if !first {
            header.push(',');
        }
        first = false;
        let end = off + bytes.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        json::write_string(name, &mut header);
        header.push_str(&format!(":{{\"dtype\":{dtype:?},\"shape\":[{}],\"data_offsets\":[{off},{end}]}}", sh.join(",")));
        off = end;
    }
    header.push('}');
    let mut h = header.into_bytes();
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    for (_, _, _, bytes) in entries {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn strip_vision_normalize_skip_unwrap_protected_and_residual_rules() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(MULTIMODAL_SKIP_PREFIXES.len(), 14);
    for prefix in MULTIMODAL_SKIP_PREFIXES {
        let t = format!("{prefix}layers.0.weight");
        assert!(is_multimodal_skip_prefix(&t), "{t}");
        assert_eq!(normalize(&t).unwrap(), None, "{t}");
    }
    assert_eq!(normalize("model.layers.0.self_attn.rotary_emb.inv_freq").unwrap(), None);
    assert_eq!(normalize("model.language_model.layers.3.self_attn.rotary_emb.inv_freq").unwrap(), None);

    // Exact prefix boundaries only: lookalike names are NOT skipped.
    for keep in [
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.mlp.visual_gate.weight",
        "visionary_head.weight",
    ] {
        assert!(!is_multimodal_skip_prefix(keep), "{keep}");
        assert_eq!(normalize(keep).unwrap().as_deref(), Some(keep), "{keep}");
    }

    // All 4 wrapper unwrap forms.
    assert_eq!(unwrap_language_model("model.language_model.layers.0.self_attn.q_proj.weight"), "model.layers.0.self_attn.q_proj.weight");
    assert_eq!(unwrap_language_model("language_model.model.layers.0.mlp.down_proj.weight"), "model.layers.0.mlp.down_proj.weight");
    assert_eq!(unwrap_language_model("language_model.lm_head.weight"), "lm_head.weight");
    assert_eq!(unwrap_language_model("language_model.norm.weight"), "norm.weight");

    // Protected PLE patterns: preserved & unwrapped normally when not under a skip prefix.
    for (raw, expected) in [
        ("per_layer_token_embd.weight", "per_layer_token_embd.weight"),
        ("per_layer_token_embd.scale", "per_layer_token_embd.scale"),
        ("blk.0.ple_inp_gate.weight", "blk.0.ple_inp_gate.weight"),
        ("blk.15.ple_proj.scale", "blk.15.ple_proj.scale"),
        ("embed_tokens_per_layer.weight", "embed_tokens_per_layer.weight"),
        ("model.language_model.embed_tokens_per_layer.weight", "model.embed_tokens_per_layer.weight"),
        ("model.language_model.per_layer_model_projection.weight", "model.per_layer_model_projection.weight"),
        ("model.language_model.layers.0.per_layer_projection.weight", "model.layers.0.per_layer_projection.weight"),
        ("language_model.model.layers.0.per_layer_input.weight", "model.layers.0.per_layer_input.weight"),
        ("model.language_model.layers.0.per_layer_input_gate.weight", "model.layers.0.per_layer_input_gate.weight"),
    ] {
        assert!(is_protected(raw), "expected protected: {raw}");
        assert_eq!(normalize(raw).unwrap().as_deref(), Some(expected), "{raw}");
    }

    // E1.4: protected-first check fires BEFORE skip prefixes or residual multimodal prefixes.
    for bad_prot in [
        "vision_tower.per_layer_token_embd.weight",
        "vision_model.per_layer_token_embd.scale",
        "visual.blk.0.ple_gate.weight",
        "model.embed_vision.embed_tokens_per_layer.weight",
        "embed_audio.per_layer_model_projection.weight",
        "multi_modal_projector.per_layer_projection.weight",
        "audio_tower.per_layer_input.weight",
        "model.language_model.vision_tower.per_layer_input.weight",
    ] {
        assert_eq!(
            normalize(bad_prot).unwrap_err(),
            Error::Unsupported(format!("strip-vision: refusing to strip protected tensor {bad_prot:?}"))
        );
    }

    // E1.10: post-unwrap residual multimodal prefixes fail closed.
    for (raw, unwrapped) in [
        ("vision_encoder.layers.0.weight", "vision_encoder.layers.0.weight"),
        ("model.vision_resampler.weight", "model.vision_resampler.weight"),
        ("model.language_model.visual.patch.weight", "model.visual.patch.weight"),
        ("audio_projector.linear.weight", "audio_projector.linear.weight"),
        ("model.multi_modal_adapter.weight", "model.multi_modal_adapter.weight"),
        ("mm_projector.0.weight", "mm_projector.0.weight"),
        ("model.mm_projector.2.bias", "model.mm_projector.2.bias"),
    ] {
        assert!(has_residual_multimodal_prefix(unwrapped), "{unwrapped}");
        assert_eq!(
            normalize(raw).unwrap_err(),
            Error::Unsupported(format!(
                "strip-vision: leftover non-text tensor {unwrapped:?} after normalization; refusing to write"
            ))
        );
    }
}

#[test]
fn strip_vision_library_refusals_e1_1_to_e1_6_e1_9_e1_10_and_sigbus() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("prune-strip-refusals", "root");
    let valid_in = root.join("valid-in");
    std::fs::create_dir_all(&valid_in).unwrap();
    std::fs::write(valid_in.join("config.json"), r#"{"text_config":{"model_type":"qwen3","vocab_size":8}}"#).unwrap();
    write_raw_st(
        &valid_in.join("model.safetensors"),
        &[],
        &[
            ("vision_tower.patch.weight", "BF16", &[2, 2], &[1u8; 8]),
            ("model.language_model.embed_tokens.weight", "BF16", &[2, 2], &[2u8; 8]),
        ],
    );

    // E1.1: direct match and symlink alias to input directory.
    let link_in = root.join("link-to-valid-in");
    std::os::unix::fs::symlink(&valid_in, &link_in).unwrap();
    for same in [&valid_in, &link_in] {
        assert_eq!(
            strip_vision_dir(&valid_in, same, &StripVisionOptions::default()).unwrap_err(),
            Error::InvalidArgument(format!("strip-vision: output {} is the input directory", same.display()))
        );
    }

    // E1.2: existing directory and existing file.
    let exist_dir = root.join("exist-dir");
    std::fs::create_dir_all(&exist_dir).unwrap();
    let exist_file = root.join("exist-file");
    std::fs::write(&exist_file, b"keep").unwrap();
    for ex in [&exist_dir, &exist_file] {
        assert_eq!(
            strip_vision_dir(&valid_in, ex, &StripVisionOptions::default()).unwrap_err(),
            Error::InvalidArgument(format!("strip-vision: output {} already exists", ex.display()))
        );
    }
    assert_eq!(std::fs::read(&exist_file).unwrap(), b"keep");

    // E1.3: no tensors matched the multimodal skip list (even when .rotary_emb.inv_freq exists).
    let no_mm = root.join("no-mm");
    std::fs::create_dir_all(&no_mm).unwrap();
    std::fs::write(no_mm.join("config.json"), r#"{"text_config":{"model_type":"qwen3"}}"#).unwrap();
    write_raw_st(
        &no_mm.join("model.safetensors"),
        &[],
        &[
            ("model.embed_tokens.weight", "BF16", &[2, 2], &[0u8; 8]),
            ("model.layers.0.self_attn.rotary_emb.inv_freq", "F32", &[2], &[0u8; 8]),
        ],
    );
    let unused_out = root.join("unused-out");
    assert_eq!(
        strip_vision_dir(&no_mm, &unused_out, &StripVisionOptions::default()).unwrap_err(),
        Error::InvalidArgument("strip-vision: no tensors matched the multimodal skip list".into())
    );
    assert!(!unused_out.exists());

    // E1.5: config.json has no text_config.
    let no_tc = root.join("no-tc");
    std::fs::create_dir_all(&no_tc).unwrap();
    std::fs::write(no_tc.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
    write_raw_st(&no_tc.join("model.safetensors"), &[], &[("vision_tower.w", "BF16", &[2], &[0u8; 4])]);
    assert_eq!(
        strip_vision_dir(&no_tc, &unused_out, &StripVisionOptions::default()).unwrap_err(),
        Error::Format("strip-vision: config.json has no text_config".into())
    );
    assert!(!unused_out.exists());
    assert_eq!(
        promote_text_config(&json::parse(r#"{"model_type":"llama"}"#).unwrap()).unwrap_err(),
        Error::Format("strip-vision: config.json has no text_config".into())
    );

    // E1.6: missing model.safetensors and model.safetensors.index.json (empty dir & config-only dir).
    let empty_dir = root.join("empty-in");
    std::fs::create_dir_all(&empty_dir).unwrap();
    let cfg_only = root.join("cfg-only");
    std::fs::create_dir_all(&cfg_only).unwrap();
    std::fs::write(cfg_only.join("config.json"), r#"{"text_config":{"model_type":"qwen3"}}"#).unwrap();
    for d in [&empty_dir, &cfg_only] {
        assert_eq!(
            strip_vision_dir(d, &unused_out, &StripVisionOptions::default()).unwrap_err(),
            Error::Format(format!("strip-vision: expected model.safetensors or model.safetensors.index.json in {}", d.display()))
        );
    }

    // E1.9: collision after wrapper normalization.
    let col_dir = root.join("collision");
    std::fs::create_dir_all(&col_dir).unwrap();
    std::fs::write(col_dir.join("config.json"), r#"{"text_config":{"model_type":"qwen3"}}"#).unwrap();
    write_raw_st(
        &col_dir.join("model.safetensors"),
        &[],
        &[
            ("vision_tower.w", "BF16", &[2], &[0u8; 4]),
            ("language_model.model.norm.weight", "BF16", &[2], &[0u8; 4]),
            ("model.language_model.norm.weight", "BF16", &[2], &[0u8; 4]),
        ],
    );
    assert_eq!(
        strip_vision_dir(&col_dir, &unused_out, &StripVisionOptions::default()).unwrap_err(),
        Error::Format("strip-vision: tensor \"model.norm.weight\" collides after wrapper normalization".into())
    );
    assert!(!unused_out.exists());

    // SIGBUS guard on safetensors_stream::write_safetensors_shard when output == canonical input.
    let shard_path = valid_in.join("model.safetensors");
    let orig_bytes = std::fs::read(&shard_path).unwrap();
    let reader = StreamReader::open(&shard_path).unwrap();
    let t0 = &reader.tensors()[1];
    let entry = StreamTensorEntry {
        out_name: "model.embed_tokens.weight".into(),
        dtype: t0.dtype.clone(),
        shape: t0.shape.clone(),
        reader: &reader,
        src_begin: t0.begin,
        src_end: t0.end,
    };
    let canon = vec![std::fs::canonicalize(&shard_path).unwrap()];
    let mut cursor = 0usize;
    assert_eq!(
        write_safetensors_shard(&shard_path, &[], &[entry], &canon, None, &mut cursor).unwrap_err(),
        Error::InvalidArgument(format!("output {} is one of the input files", shard_path.display()))
    );
    assert_eq!(std::fs::read(&shard_path).unwrap(), orig_bytes, "SIGBUS guard modified input");

    // Corrupt safetensors header returns Format("{path}: {reason}").
    let corrupt_path = root.join("corrupt.safetensors");
    std::fs::write(&corrupt_path, b"short").unwrap();
    match StreamReader::open(&corrupt_path) {
        Err(Error::Format(m)) => assert!(m.contains(&corrupt_path.display().to_string()) && m.contains("shorter than the 8-byte header length"), "{m}"),
        other => panic!("expected Error::Format, got {:?}", other.err()),
    }
}

#[test]
fn strip_vision_multishard_ple_and_vocab_size_byte_exact_preservation() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("prune-strip-multishard", "root");
    let in_dir = root.join("gemma4-ple-mm");
    let out_dir = root.join("gemma4-ple-text");
    std::fs::create_dir_all(&in_dir).unwrap();

    // Include -0.0 (0x8000), subnormal (0x0001), and BF16/F16 bit patterns to verify zero FP touch.
    let (vocab_size, hidden) = (16usize, 8usize);
    let embed_bytes: Vec<u8> = (0..(vocab_size * hidden))
        .flat_map(|i| match i % 4 {
            0 => 0x8000u16.to_le_bytes(),
            1 => 0x0001u16.to_le_bytes(),
            2 => (0x3f80u16 + (i as u16 % 37)).to_le_bytes(),
            _ => (0xbf00u16 + (i as u16 % 19)).to_le_bytes(),
        })
        .collect();
    let lm_head_bytes: Vec<u8> = embed_bytes.iter().rev().copied().collect();
    let ple_bytes = [0x01u8, 0x80, 0x7f, 0x00, 0x55, 0xaa, 0x12, 0x34];
    let ple_scale = [0x00u8, 0x00, 0x80, 0x3f];

    // Shard 1: purely multimodal towers -> must be omitted completely from output!
    write_raw_st(
        &in_dir.join("model-00001-of-00003.safetensors"),
        &[("format", "pt")],
        &[
            ("vision_tower.patch_conv.weight", "BF16", &[4, 4], &[9u8; 32]),
            ("model.vision_model.ln.weight", "F32", &[4], &[8u8; 16]),
            ("embed_vision.embedding.weight", "BF16", &[4, 4], &[7u8; 32]),
            ("audio_tower.conformer.weight", "BF16", &[4, 4], &[6u8; 32]),
            ("model.embed_audio.proj.weight", "BF16", &[4, 4], &[5u8; 32]),
            ("multi_modal_projector.linear.weight", "BF16", &[4, 4], &[4u8; 32]),
        ],
    );
    // Shard 2: text embed_tokens + PLE weights + visual. + rotary_emb.inv_freq
    write_raw_st(
        &in_dir.join("model-00002-of-00003.safetensors"),
        &[("format", "pt"), ("source", "unit")],
        &[
            ("visual.blocks.0.attn.weight", "BF16", &[2, 2], &[3u8; 8]),
            ("model.language_model.embed_tokens.weight", "BF16", &[vocab_size, hidden], &embed_bytes),
            ("model.language_model.embed_tokens_per_layer.weight", "BF16", &[4], &ple_bytes),
            ("model.language_model.per_layer_model_projection.weight", "BF16", &[4], &ple_bytes),
            ("per_layer_token_embd.weight", "BF16", &[4], &ple_bytes),
            ("per_layer_token_embd.scale", "F32", &[1], &ple_scale),
            ("blk.0.ple_inp_gate.weight", "BF16", &[4], &ple_bytes),
            ("model.language_model.layers.0.self_attn.rotary_emb.inv_freq", "F32", &[2], &[0u8; 8]),
        ],
    );
    // Shard 3: language_model.model.* PLE + norm + language_model.lm_head.weight
    write_raw_st(
        &in_dir.join("model-00003-of-00003.safetensors"),
        &[("format", "pt")],
        &[
            ("language_model.model.layers.0.per_layer_input.weight", "BF16", &[4], &ple_bytes),
            ("language_model.model.layers.0.per_layer_projection.weight", "BF16", &[4], &ple_bytes),
            ("language_model.model.norm.weight", "BF16", &[4], &ple_bytes),
            ("language_model.lm_head.weight", "F16", &[vocab_size, hidden], &lm_head_bytes),
        ],
    );

    let wm_pairs = [
        ("vision_tower.patch_conv.weight", "model-00001-of-00003.safetensors"),
        ("model.vision_model.ln.weight", "model-00001-of-00003.safetensors"),
        ("embed_vision.embedding.weight", "model-00001-of-00003.safetensors"),
        ("audio_tower.conformer.weight", "model-00001-of-00003.safetensors"),
        ("model.embed_audio.proj.weight", "model-00001-of-00003.safetensors"),
        ("multi_modal_projector.linear.weight", "model-00001-of-00003.safetensors"),
        ("visual.blocks.0.attn.weight", "model-00002-of-00003.safetensors"),
        ("model.language_model.embed_tokens.weight", "model-00002-of-00003.safetensors"),
        ("model.language_model.embed_tokens_per_layer.weight", "model-00002-of-00003.safetensors"),
        ("model.language_model.per_layer_model_projection.weight", "model-00002-of-00003.safetensors"),
        ("per_layer_token_embd.weight", "model-00002-of-00003.safetensors"),
        ("per_layer_token_embd.scale", "model-00002-of-00003.safetensors"),
        ("blk.0.ple_inp_gate.weight", "model-00002-of-00003.safetensors"),
        ("model.language_model.layers.0.self_attn.rotary_emb.inv_freq", "model-00002-of-00003.safetensors"),
        ("language_model.model.layers.0.per_layer_input.weight", "model-00003-of-00003.safetensors"),
        ("language_model.model.layers.0.per_layer_projection.weight", "model-00003-of-00003.safetensors"),
        ("language_model.model.norm.weight", "model-00003-of-00003.safetensors"),
        ("language_model.lm_head.weight", "model-00003-of-00003.safetensors"),
    ];
    let wm_json: Vec<String> = wm_pairs.iter().map(|(k, v)| format!("{k:?}:{v:?}")).collect();
    std::fs::write(
        in_dir.join("model.safetensors.index.json"),
        format!(r#"{{"metadata":{{"total_size":999999,"custom_tag":"keep-me"}},"weight_map":{{{}}}}}"#, wm_json.join(",")),
    )
    .unwrap();
    std::fs::write(
        in_dir.join("config.json"),
        r#"{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","tie_word_embeddings":false,"image_token_index":14,"audio_token_index":15,"vision_config":{"hidden_size":1152},"audio_config":{"hidden_size":512},"text_config":{"model_type":"gemma4_text","hidden_size":8,"num_hidden_layers":1,"vocab_size":16}}"#,
    )
    .unwrap();
    let tok_bytes = br#"{"added_tokens":[{"id":14,"content":"<image>"},{"id":15,"content":"<audio>"}]}"#;
    std::fs::write(in_dir.join("tokenizer.json"), tok_bytes).unwrap();
    std::fs::write(in_dir.join("chat_template.jinja"), b"<bos>{{ messages }}").unwrap();

    let report = strip_vision_dir(&in_dir, &out_dir, &StripVisionOptions::default()).unwrap();
    assert_eq!((report.stripped_tensors, report.kept_tensors, report.written_shards), (8, 10, 2));
    assert!(!out_dir.join("model-00001-of-00003.safetensors").exists());
    assert!(out_dir.join("model-00002-of-00003.safetensors").is_file());
    assert!(out_dir.join("model-00003-of-00003.safetensors").is_file());

    // Sidecars copied verbatim (preserving <image>/<audio> IDs); promoted config preserves vocab_size & tie_word_embeddings.
    assert_eq!(std::fs::read(out_dir.join("tokenizer.json")).unwrap(), tok_bytes);
    assert_eq!(std::fs::read(out_dir.join("chat_template.jinja")).unwrap(), b"<bos>{{ messages }}");
    let out_cfg = json::parse_bytes(&std::fs::read(out_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(out_cfg.get("model_type").and_then(json::Json::as_str), Some("gemma4_text"));
    assert_eq!(out_cfg.get("vocab_size").and_then(json::Json::as_u64), Some(16));
    assert_eq!(out_cfg.get("tie_word_embeddings").and_then(json::Json::as_bool), Some(false));
    assert_eq!(out_cfg.get("architectures").and_then(json::Json::as_array).and_then(|a| a.first()).and_then(json::Json::as_str), Some("Gemma4ForCausalLM"));
    assert!(out_cfg.get("text_config").is_none() && out_cfg.get("vision_config").is_none() && out_cfg.get("audio_config").is_none());

    // Pruned index matches exact kept tensors and exact streamed byte total.
    let out_idx = json::parse_bytes(&std::fs::read(out_dir.join("model.safetensors.index.json")).unwrap()).unwrap();
    let expected_bytes = (embed_bytes.len() + lm_head_bytes.len() + 7 * ple_bytes.len() + ple_scale.len()) as u64;
    assert_eq!(report.streamed_bytes, expected_bytes);
    assert_eq!(out_idx.get("metadata").and_then(|m| m.get("total_size")).and_then(json::Json::as_u64), Some(expected_bytes));
    assert_eq!(out_idx.get("metadata").and_then(|m| m.get("custom_tag")).and_then(json::Json::as_str), Some("keep-me"));
    assert_eq!(out_idx.get("weight_map").and_then(json::Json::as_object).unwrap().len(), 10);

    // Byte-exact verification of embed_tokens, lm_head, and every protected PLE tensor.
    let s2 = StreamReader::open(out_dir.join("model-00002-of-00003.safetensors")).unwrap();
    assert_eq!(s2.metadata(), &[("format".to_string(), "pt".to_string()), ("source".to_string(), "unit".to_string())]);
    assert_eq!(s2.info("model.embed_tokens.weight").unwrap().shape, [vocab_size, hidden]);
    assert_eq!(s2.tensor_slice("model.embed_tokens.weight").unwrap(), embed_bytes);
    for ple in ["model.embed_tokens_per_layer.weight", "model.per_layer_model_projection.weight", "per_layer_token_embd.weight", "blk.0.ple_inp_gate.weight"] {
        assert_eq!(s2.tensor_slice(ple).unwrap(), ple_bytes, "{ple}");
    }
    assert_eq!(s2.tensor_slice("per_layer_token_embd.scale").unwrap(), ple_scale);

    let s3 = StreamReader::open(out_dir.join("model-00003-of-00003.safetensors")).unwrap();
    assert_eq!(s3.info("lm_head.weight").unwrap().shape, [vocab_size, hidden]);
    assert_eq!(s3.tensor_slice("lm_head.weight").unwrap(), lm_head_bytes);
    assert_eq!(s3.tensor_slice("model.layers.0.per_layer_input.weight").unwrap(), ple_bytes);
    assert_eq!(s3.tensor_slice("model.layers.0.per_layer_projection.weight").unwrap(), ple_bytes);
    assert_eq!(s3.tensor_slice("model.norm.weight").unwrap(), ple_bytes);
}

#[test]
fn mistral4_golden_parity_and_hf_to_gguf_text_only_end_to_end() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-mistral4-parity", "root");
    let m4_fix = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mistral4_tiny");

    // 1. Baseline mistral4_tiny GGUF bytes (text_only = false).
    let base_gguf = work.join("base.gguf");
    let mut base_opts = ConvertOptions::new(GgmlType::BF16);
    base_opts.name = Some("Mistral4Tiny".into());
    base_opts.pre_tokenizer = Some("pixtral".into());
    convert_hf_dir(&m4_fix, &base_gguf, &base_opts).unwrap();
    let base_bytes = std::fs::read(&base_gguf).unwrap();

    // Wrap mistral4_tiny in a Mistral3ForConditionalGeneration directory with vision_tower.*,
    // multi_modal_projector.*, rotary_emb.inv_freq, model.language_model.*, and language_model.lm_head.*.
    let wrapped_m4 = work.join("mistral3-wrapped");
    std::fs::create_dir_all(&wrapped_m4).unwrap();
    let orig_cfg = json::parse_bytes(&std::fs::read(m4_fix.join("config.json")).unwrap()).unwrap();
    let mut tc_fields: Vec<(String, json::Json)> = orig_cfg
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k != "architectures" && k != "tie_word_embeddings")
        .cloned()
        .collect();
    tc_fields.sort_by(|a, b| a.0.cmp(&b.0));
    let wrapped_cfg = json::Json::Object(vec![
        ("architectures".into(), json::Json::Array(vec![json::Json::String("Mistral3ForConditionalGeneration".into())])),
        ("model_type".into(), json::Json::String("mistral3".into())),
        ("tie_word_embeddings".into(), json::Json::Bool(false)),
        ("vision_config".into(), json::Json::Object(vec![("hidden_size".into(), json::Json::from_u64(1024))])),
        ("text_config".into(), json::Json::Object(tc_fields)),
    ]);
    std::fs::write(wrapped_m4.join("config.json"), wrapped_cfg.to_json()).unwrap();
    std::fs::copy(m4_fix.join("tokenizer.json"), wrapped_m4.join("tokenizer.json")).unwrap();
    std::fs::copy(m4_fix.join("tokenizer_config.json"), wrapped_m4.join("tokenizer_config.json")).unwrap();

    let src_reader = StreamReader::open(m4_fix.join("model.safetensors")).unwrap();
    let mut wrapped_entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = vec![
        ("vision_tower.patch_conv.weight".into(), "BF16".into(), vec![4, 4], vec![0x11; 32]),
        ("model.vision_tower.ln_pre.weight".into(), "BF16".into(), vec![4], vec![0x22; 8]),
        ("multi_modal_projector.linear_1.weight".into(), "BF16".into(), vec![4, 4], vec![0x33; 32]),
        ("model.language_model.layers.0.self_attn.rotary_emb.inv_freq".into(), "F32".into(), vec![4], vec![0; 16]),
    ];
    for t in src_reader.tensors() {
        let wname = if let Some(rest) = t.name.strip_prefix("model.") {
            format!("model.language_model.{rest}")
        } else if t.name == "lm_head.weight" {
            String::from("language_model.lm_head.weight")
        } else {
            t.name.clone()
        };
        wrapped_entries.push((wname, t.dtype.clone(), t.shape.clone(), src_reader.slice(t.begin, t.end).unwrap().to_vec()));
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> =
        wrapped_entries.iter().map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice())).collect();
    write_raw_st(&wrapped_m4.join("model.safetensors"), &[], &refs);

    // Direct CLI `rustymetal hf-to-gguf --text-only` produces byte-identical GGUF!
    let direct_gguf = work.join("direct.gguf");
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let st = Command::new(bin)
        .args(["hf-to-gguf", "--input", wrapped_m4.to_str().unwrap(), "--output", direct_gguf.to_str().unwrap(), "--outtype", "bf16", "--text-only", "--name", "Mistral4Tiny", "--pre", "pixtral"])
        .output()
        .unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    assert_eq!(std::fs::read(&direct_gguf).unwrap(), base_bytes, "direct --text-only != golden");

    // CLI `rustymetal prune strip-vision` -> `rustymetal hf-to-gguf` ALSO produces byte-identical GGUF!
    let stripped_m4 = work.join("mistral4-stripped");
    let st = Command::new(bin)
        .args(["prune", "strip-vision", "--input", wrapped_m4.to_str().unwrap(), "--output", stripped_m4.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let two_step_gguf = work.join("two_step.gguf");
    let st = Command::new(bin)
        .args(["hf-to-gguf", "--input", stripped_m4.to_str().unwrap(), "--output", two_step_gguf.to_str().unwrap(), "--outtype", "bf16", "--name", "Mistral4Tiny", "--pre", "pixtral"])
        .output()
        .unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    assert_eq!(std::fs::read(&two_step_gguf).unwrap(), base_bytes, "two-step != golden");

    // 2. Non-Mistral4 multimodal wrapper (LlavaForConditionalGeneration wrapping 1-layer Qwen3):
    // refused without --text-only, and 0-ULP bit-identical forward logits between stripped HF dir and GGUF!
    let qwen_mm = work.join("llava-qwen3");
    std::fs::create_dir_all(&qwen_mm).unwrap();
    let (v, d, f, hd) = (704usize, 32usize, 64usize, 16usize);
    std::fs::write(
        qwen_mm.join("config.json"),
        format!(r#"{{"architectures":["LlavaForConditionalGeneration"],"model_type":"llava","tie_word_embeddings":false,"vision_config":{{"hidden_size":64}},"text_config":{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0}}}}"#),
    )
    .unwrap();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut tok = json::parse_bytes(&std::fs::read(fixtures.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let json::Json::Object(o) = &mut tok
        && let Some((_, json::Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(json::Json::as_str) != Some("é"));
    }
    std::fs::write(qwen_mm.join("tokenizer.json"), tok.to_json()).unwrap();
    std::fs::write(qwen_mm.join("tokenizer_config.json"), r#"{"eos_token":"<|im_end|>"}"#).unwrap();

    let mut rng = Rng::new(2026);
    let mut mk_bf16 = |shape: &[usize], scale: f32, center: f32| -> Vec<u8> {
        let n: usize = shape.iter().product();
        (0..n)
            .flat_map(|_| reference::fp::f32_to_bf16(center + rng.uniform(-scale, scale)).to_le_bytes())
            .collect()
    };
    let q_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        ("vision_tower.encoder.weight", "BF16", vec![16, 16], vec![0u8; 512]),
        ("multi_modal_projector.w.weight", "BF16", vec![16, 16], vec![0u8; 512]),
        ("model.language_model.embed_tokens.weight", "BF16", vec![v, d], mk_bf16(&[v, d], 0.3, 0.0)),
        ("model.language_model.layers.0.self_attn.q_proj.weight", "BF16", vec![d, d], mk_bf16(&[d, d], 0.2, 0.0)),
        ("model.language_model.layers.0.self_attn.k_proj.weight", "BF16", vec![d, d], mk_bf16(&[d, d], 0.2, 0.0)),
        ("model.language_model.layers.0.self_attn.v_proj.weight", "BF16", vec![d, d], mk_bf16(&[d, d], 0.2, 0.0)),
        ("model.language_model.layers.0.self_attn.o_proj.weight", "BF16", vec![d, d], mk_bf16(&[d, d], 0.2, 0.0)),
        ("model.language_model.layers.0.self_attn.q_norm.weight", "BF16", vec![hd], mk_bf16(&[hd], 0.1, 1.0)),
        ("model.language_model.layers.0.self_attn.k_norm.weight", "BF16", vec![hd], mk_bf16(&[hd], 0.1, 1.0)),
        ("model.language_model.layers.0.input_layernorm.weight", "BF16", vec![d], mk_bf16(&[d], 0.1, 1.0)),
        ("model.language_model.layers.0.post_attention_layernorm.weight", "BF16", vec![d], mk_bf16(&[d], 0.1, 1.0)),
        ("model.language_model.layers.0.mlp.gate_proj.weight", "BF16", vec![f, d], mk_bf16(&[f, d], 0.2, 0.0)),
        ("model.language_model.layers.0.mlp.up_proj.weight", "BF16", vec![f, d], mk_bf16(&[f, d], 0.2, 0.0)),
        ("model.language_model.layers.0.mlp.down_proj.weight", "BF16", vec![d, f], mk_bf16(&[d, f], 0.2, 0.0)),
        ("model.language_model.norm.weight", "BF16", vec![d], mk_bf16(&[d], 0.1, 1.0)),
        ("language_model.lm_head.weight", "BF16", vec![v, d], mk_bf16(&[v, d], 0.2, 0.0)),
    ];
    let q_refs: Vec<(&str, &str, &[usize], &[u8])> = q_tensors.iter().map(|(n, dt, sh, b)| (*n, *dt, sh.as_slice(), b.as_slice())).collect();
    write_raw_st(&qwen_mm.join("model.safetensors"), &[], &q_refs);

    let mut plain_opts = ConvertOptions::new(GgmlType::BF16);
    plain_opts.pre_tokenizer = Some("qwen2".into());
    assert!(convert_hf_dir(&qwen_mm, &work.join("refused.gguf"), &plain_opts).is_err());

    let qwen_gguf = work.join("qwen_text_only.gguf");
    let mut to_opts = plain_opts.clone();
    to_opts.text_only = true;
    convert_hf_dir(&qwen_mm, &qwen_gguf, &to_opts).unwrap();

    let qwen_stripped = work.join("qwen-stripped");
    strip_vision_dir(&qwen_mm, &qwen_stripped, &StripVisionOptions::default()).unwrap();

    let toks = [2u32, 5, 11, 19, 31];
    let m_hf = LlamaModel::load(&qwen_stripped, Device::Cpu).unwrap();
    let bits_hf = m_hf.forward(&toks, &mut m_hf.new_cache(), false).unwrap().to_bits().unwrap();
    let m_gg = Gguf::open(&qwen_gguf, Device::Cpu).unwrap().load_model().unwrap();
    let bits_gg = m_gg.forward(&toks, &mut m_gg.new_cache(), false).unwrap().to_bits().unwrap();
    assert_eq!(bits_hf, bits_gg, "stripped HF dir != hf-to-gguf --text-only (0-ULP)");
    rustymetal::alloc::set_max_cached_bytes(0);
}

#[test]
fn streaming_writer_peak_mem_tracer_page_release_hostmem_and_interrupt_atomicity() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Run in a dedicated clean child process so `MTLDevice::currentAllocatedSize` is not polluted
    // by `OnceLock<kernels::Context>` (`MTLCommandQueue` / `MTLLibrary`) from sibling tests.
    if std::env::var_os("RUSTYMETAL_PRUNE_MEM_ISOLATED").is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .env("RUSTYMETAL_PRUNE_MEM_ISOLATED", "1")
            .args([
                "--exact",
                "strip::streaming_writer_peak_mem_tracer_page_release_hostmem_and_interrupt_atomicity",
                "--nocapture",
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "isolated PeakMemTracer run failed:\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    } else {
        let prev_cap = rustymetal::alloc::max_cached_bytes();
        rustymetal::alloc::set_max_cached_bytes(0);
        assert_eq!(rustymetal::alloc::cached_bytes(), 0);

        let root = TmpPath::dir("prune-stream-mem", "root");
        let in_dir = root.join("large-mm");
        std::fs::create_dir_all(&in_dir).unwrap();
        std::fs::write(
            in_dir.join("config.json"),
            r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"tie_word_embeddings":true,"text_config":{"model_type":"qwen3_5_text","vocab_size":256}}"#,
        )
        .unwrap();

        // Build a 16 MiB shard (16 x 1 MiB kept tensors + 2 MiB vision tower) using raw bytes (zero Metal).
        let one_mib = 1usize << 20;
        let (payload, vis_payload) = (vec![0x5au8; one_mib], vec![0xa5u8; 2 * one_mib]);
        let mut names: Vec<String> = vec!["vision_tower.blocks.0.weight".into()];
        names.extend((0..16).map(|i| format!("model.language_model.layers.{i}.mlp.up_proj.weight")));
        let mut entries: Vec<(&str, &str, &[usize], &[u8])> = vec![(&names[0], "BF16", &[1024, 1024], &vis_payload)];
        entries.extend(names[1..].iter().map(|n| (n.as_str(), "BF16", &[512usize, 1024][..], payload.as_slice())));
        write_raw_st(&in_dir.join("model.safetensors"), &[("format", "pt")], &entries);

        let (live_before, mapped_before) = (HOSTMEM_LIVE.load(SeqCst), HOSTMEM_MAPPED_LIVE.load(SeqCst));
        let rss_before = kernels::metal::sys::resident_size().unwrap_or(0);
        // `MTLCreateSystemDefaultDevice()` inside `PeakMemTracer` reserves ~80 KiB of internal driver
        // metadata on macOS 27.3 before any buffer exists; capture that idle baseline so the delta
        // measures any Metal allocation during `strip_vision_dir` itself (must be 0, alongside
        // `rustymetal::alloc::peak_bytes() == 0`).
        let metal_baseline =
            kernels::metal::Device::system_default().map_or(0, |d| d.current_allocated_size());
        let tracer = PeakMemTracer::start();

        let out_dir = root.join("large-stripped");
        let report = strip_vision_dir(&in_dir, &out_dir, &StripVisionOptions::default()).unwrap();

        let trace = tracer.finish();
        let rss_delta = kernels::metal::sys::resident_size().unwrap_or(0).saturating_sub(rss_before);
        let metal_delta = trace.peak_metal_alloc_bytes.saturating_sub(metal_baseline);

        assert_eq!(metal_delta, 0, "streaming strip-vision allocated Metal memory above idle device baseline {metal_baseline}: {trace:?}");
        assert_eq!(rustymetal::alloc::peak_bytes(), 0, "rustymetal::alloc allocated Storage buffers");
        assert_eq!(rustymetal::alloc::live_bytes(), 0, "rustymetal::alloc leaked live Storage bytes");
        assert_eq!(report.streamed_bytes, (16 * one_mib) as u64);
        assert!(
            (report.released_bytes as f64) >= 0.95 * (report.streamed_bytes as f64),
            "released {} < 0.95 * streamed {}",
            report.released_bytes,
            report.streamed_bytes
        );
        assert!(rss_delta <= 64 * (1 << 20), "RSS delta {rss_delta} bytes exceeded 64 MiB ceiling");
        assert_eq!(HOSTMEM_LIVE.load(SeqCst), live_before, "HOSTMEM_LIVE leaked");
        assert_eq!(HOSTMEM_MAPPED_LIVE.load(SeqCst), mapped_before, "HOSTMEM_MAPPED_LIVE leaked");

        // Interrupt atomicity A: mid-stream request_interrupt() on strip_vision_dir drops .partial
        // and removes the uncommitted output directory; subsequent run succeeds.
        let int_out = root.join("interrupted-dir");
        let hook_opts = StripVisionOptions {
            on_tensor: Some(TensorHook(Arc::new(|idx| {
                if idx == 3 {
                    request_interrupt();
                }
            }))),
        };
        assert_eq!(strip_vision_dir(&in_dir, &int_out, &hook_opts).unwrap_err(), Error::Interrupted);
        assert!(!int_out.exists(), "interrupted strip_vision_dir left partial output dir");
        let root_entries: Vec<String> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert!(!root_entries.iter().any(|n| n.ends_with(".partial")), "leftover .partial: {root_entries:?}");
        let retry_out = root.join("retry-clean");
        strip_vision_dir(&in_dir, &retry_out, &StripVisionOptions::default()).unwrap();
        assert!(retry_out.join("model.safetensors").is_file());

        // Interrupt atomicity B: mid-stream request_interrupt() on write_safetensors_shard over an
        // existing target file preserves the target byte-for-byte and leaves zero .partial files.
        let target_dir = root.join("shard-atomic");
        std::fs::create_dir_all(&target_dir).unwrap();
        let target_shard = target_dir.join("model.safetensors");
        std::fs::write(&target_shard, b"precious-existing-bytes").unwrap();

        let reader = StreamReader::open(in_dir.join("model.safetensors")).unwrap();
        let stream_entries: Vec<StreamTensorEntry<'_>> = reader.tensors()[1..5]
            .iter()
            .map(|t| StreamTensorEntry {
                out_name: unwrap_language_model(&t.name),
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                reader: &reader,
                src_begin: t.begin,
                src_end: t.end,
            })
            .collect();
        let stop_hook = TensorHook(Arc::new(|idx| {
            if idx == 2 {
                request_interrupt();
            }
        }));
        let mut cursor = 0usize;
        let err = write_safetensors_shard(&target_shard, reader.metadata(), &stream_entries, &[], Some(&stop_hook), &mut cursor).unwrap_err();
        assert_eq!(err, Error::Interrupted);
        assert_eq!(std::fs::read(&target_shard).unwrap(), b"precious-existing-bytes");
        let dir_files: Vec<String> = std::fs::read_dir(&target_dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(dir_files, ["model.safetensors"], "leftover .partial file: {dir_files:?}");

        rustymetal::alloc::set_max_cached_bytes(prev_cap);
    }
}
