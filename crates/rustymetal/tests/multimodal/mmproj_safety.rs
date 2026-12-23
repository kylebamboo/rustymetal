#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Safety and validation tests for repeatable `--mmproj` classification, Hadamard refusal,
//! `ModelConfig::pooling_type`, EuroBERT GGUF loading, token bounds, and `slot_store` identity.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::bert::{BertModel, Pooling};
use rustymetal::encoder::{EncoderModel, is_encoder_path};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::mmproj::{
    ModelMetadata, classify_and_validate, fold_mmproj_identities, inspect_header,
    validate_image_token_limits,
};
use rustymetal::{Device, Error};
use std::fs::File;
use std::path::{Path, PathBuf};
use tmp_path::TmpPath;

fn write_header_only_gguf(path: &Path, md: Vec<(String, Value)>) {
    let f = File::create(path).unwrap();
    GgufWriter::new(f, &md, vec![]).unwrap().finish().unwrap();
}

fn s(v: &str) -> Value {
    Value::String(v.into())
}

fn vis_md(ptype: &str, pdim: u32, basename: Option<&str>) -> Vec<(String, Value)> {
    let mut md = vec![
        ("general.architecture".into(), s("clip")),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.vision.projector_type".into(), s(ptype)),
        ("clip.vision.projection_dim".into(), Value::U32(pdim)),
    ];
    if let Some(b) = basename {
        md.push(("general.basename".into(), s(b)));
    }
    md
}

fn aud_md(ptype: &str, pdim: u32, basename: Option<&str>) -> Vec<(String, Value)> {
    let mut md = vec![
        ("general.architecture".into(), s("clip")),
        ("clip.has_audio_encoder".into(), Value::Bool(true)),
        ("clip.audio.projector_type".into(), s(ptype)),
        ("clip.audio.projection_dim".into(), Value::U32(pdim)),
    ];
    if let Some(b) = basename {
        md.push(("general.basename".into(), s(b)));
    }
    md
}

#[test]
fn mmproj_header_validation_and_structural_refusals() {
    let dir = TmpPath::dir("mmproj_safety", "struct");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Non-clip architecture refused verbatim
    let bad_arch = dir.join("bad_arch.gguf");
    write_header_only_gguf(&bad_arch, vec![("general.architecture".into(), s("qwen3"))]);
    let err = inspect_header(&bad_arch).unwrap_err().to_string();
    assert!(
        err.contains(r#"mmproj: general.architecture is "qwen3", expected "clip""#),
        "{err}"
    );

    // 2. Neither vision nor audio encoder declared
    let neither = dir.join("neither.gguf");
    write_header_only_gguf(
        &neither,
        vec![
            ("general.architecture".into(), s("clip")),
            ("clip.has_vision_encoder".into(), Value::Bool(false)),
            ("clip.has_audio_encoder".into(), Value::Bool(false)),
        ],
    );
    let err = inspect_header(&neither).unwrap_err().to_string();
    assert!(
        err.contains("mmproj: neither clip.has_vision_encoder nor clip.has_audio_encoder is true"),
        "{err}"
    );

    // 3. Hadamard-folded weights refused verbatim
    let had = dir.join("hadamard.gguf");
    let mut md = vis_md("qwen3vl_merger", 1024, None);
    md.push(("prism.hadamard.version".into(), Value::U32(1)));
    write_header_only_gguf(&had, md);
    let err = inspect_header(&had).unwrap_err().to_string();
    assert!(
        err.contains("GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented"),
        "{err}"
    );

    // 4. Unsupported vision & audio projector types
    let bad_vis = dir.join("bad_vis.gguf");
    write_header_only_gguf(&bad_vis, vis_md("unknown_vit", 1024, None));
    let err = inspect_header(&bad_vis).unwrap_err().to_string();
    assert!(
        err.contains(r#"mmproj vision projector type "unknown_vit" is not supported (supported: "#),
        "{err}"
    );
    let bad_aud = dir.join("bad_aud.gguf");
    write_header_only_gguf(&bad_aud, aud_md("conformer_v9", 1024, None));
    let err = inspect_header(&bad_aud).unwrap_err().to_string();
    assert!(
        err.contains(r#"mmproj audio projector type "conformer_v9" is not supported (supported: qwen2.5o)"#),
        "{err}"
    );

    // 5. clip.use_silu=true and QuickGELU (clip.use_gelu=false without use_gelu_erf) refused
    let silu_vis = dir.join("silu_vis.gguf");
    let mut md_silu = vis_md("qwen3vl_merger", 1024, None);
    md_silu.push(("clip.use_silu".into(), Value::Bool(true)));
    write_header_only_gguf(&silu_vis, md_silu);
    let err = inspect_header(&silu_vis).unwrap_err().to_string();
    assert!(err.contains("mmproj: clip.use_silu=true is not supported for qwen3vl_merger"), "{err}");

    let qg_vis = dir.join("qg_vis.gguf");
    let mut md_qg = vis_md("qwen3vl_merger", 1024, None);
    md_qg.push(("clip.use_gelu".into(), Value::Bool(false)));
    write_header_only_gguf(&qg_vis, md_qg);
    let err = inspect_header(&qg_vis).unwrap_err().to_string();
    assert!(err.contains("mmproj: QuickGELU (clip.use_gelu=false) is not supported"), "{err}");

    // 6. Token limits validation: min > max, max > 8192 (incl. usize::MAX)
    let err = validate_image_token_limits(Some(512), Some(256)).unwrap_err().to_string();
    assert!(err.contains("--image-min-tokens (512) exceeds --image-max-tokens (256)"), "{err}");
    let err = validate_image_token_limits(None, Some(8193)).unwrap_err().to_string();
    assert!(err.contains("--image-max-tokens (8193) exceeds hard cap (8192)"), "{err}");
    let err = validate_image_token_limits(None, Some(usize::MAX)).unwrap_err().to_string();
    assert!(err.contains("exceeds hard cap (8192)"), "{err}");
    assert!(validate_image_token_limits(Some(256), Some(256)).is_ok());
    assert!(validate_image_token_limits(Some(256), Some(8192)).is_ok());
}

#[test]
fn mmproj_duplicate_width_and_metadata_triple_rules() {
    let dir = TmpPath::dir("mmproj_safety", "triple");
    std::fs::create_dir_all(&dir).unwrap();

    let vis_small_ret = dir.join("vis_small_ret.gguf");
    write_header_only_gguf(
        &vis_small_ret,
        vis_md("qwen3vl_merger", 1024, Some("jina-embeddings-v5.1-omni-small-retrieval-vision")),
    );
    let aud_small_ret = dir.join("aud_small_ret.gguf");
    write_header_only_gguf(
        &aud_small_ret,
        aud_md("qwen2.5o", 1024, Some("jina-embeddings-v5.1-omni-small-retrieval-audio")),
    );
    let vis_small_cls = dir.join("vis_small_cls.gguf");
    write_header_only_gguf(
        &vis_small_cls,
        vis_md("qwen3vl_merger", 1024, Some("jina-embeddings-v5.1-omni-small-classification-vision")),
    );
    let vis_nano_ret = dir.join("vis_nano_ret.gguf");
    write_header_only_gguf(
        &vis_nano_ret,
        vis_md("qwen3vl_merger", 768, Some("jina-embeddings-v5.1-omni-nano-retrieval-vision")),
    );
    let vis_untagged = dir.join("vis_untagged.gguf");
    write_header_only_gguf(&vis_untagged, vis_md("qwen3vl_merger", 1024, None));
    let omni_both = dir.join("omni_both.gguf");
    write_header_only_gguf(
        &omni_both,
        vec![
            ("general.architecture".into(), s("clip")),
            ("general.basename".into(), s("jina-embeddings-v5.1-omni-small-retrieval")),
            ("clip.has_vision_encoder".into(), Value::Bool(true)),
            ("clip.has_audio_encoder".into(), Value::Bool(true)),
            ("clip.vision.projector_type".into(), s("qwen3vl_merger")),
            ("clip.vision.projection_dim".into(), Value::U32(1024)),
            ("clip.audio.projector_type".into(), s("qwen2.5o")),
            ("clip.audio.projection_dim".into(), Value::U32(1024)),
        ],
    );

    let model_small_ret = ModelMetadata {
        basename: Some("jina-embeddings-v5.1-omni-small-retrieval".into()),
        name: None,
        hidden_size: 1024,
    };

    // Valid dual vision + audio triple passes with 0 warnings
    let ok = classify_and_validate(
        &[vis_small_ret.clone(), aud_small_ret.clone()],
        &model_small_ret,
        false,
    )
    .unwrap();
    assert!(ok.vision.is_some() && ok.audio.is_some());
    assert_eq!(ok.modality_count(), 2);
    assert!(ok.warnings.is_empty());

    // Duplicate vision refused (and never overridable)
    let err = classify_and_validate(
        &[vis_small_ret.clone(), vis_small_ret.clone()],
        &model_small_ret,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("--mmproj: duplicate vision projector"), "{err}");

    // Omni + split audio duplicate refused (and never overridable)
    let err = classify_and_validate(
        &[omni_both.clone(), aud_small_ret.clone()],
        &model_small_ret,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("--mmproj: duplicate audio projector"), "{err}");

    // Structural projection_dim mismatch (768 vs 1024) refused even with allow_mismatch=true!
    let err = classify_and_validate(&[vis_nano_ret], &model_small_ret, true)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("--mmproj: vision projection_dim 768 != model hidden_size 1024"),
        "{err}"
    );

    // Task-tag mismatch (retrieval vs classification) refused by default
    let err = classify_and_validate(std::slice::from_ref(&vis_small_cls), &model_small_ret, false)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("--mmproj: metadata mismatch between model")
            && err.contains("(pass --allow-mmproj-mismatch to override)"),
        "{err}"
    );

    // With allow_mismatch=true, emits pinned override warning and succeeds
    let overridden = classify_and_validate(&[vis_small_cls], &model_small_ret, true).unwrap();
    assert_eq!(overridden.warnings.len(), 1);
    assert!(
        overridden.warnings[0].starts_with("warning: --mmproj metadata mismatch overridden: model="),
        "{:?}",
        overridden.warnings
    );

    // Absent task metadata emits pinned preflight warning and continues
    let untagged = classify_and_validate(&[vis_untagged], &model_small_ret, false).unwrap();
    assert_eq!(untagged.warnings.len(), 1);
    assert_eq!(
        untagged.warnings[0],
        "preflight: warning: vision --mmproj lacks task metadata (general.basename/name); skipping task-triple match check"
    );

    // Order-independent mmproj file identity folding into slot_store model_id
    let mut id_a = "base".to_string();
    fold_mmproj_identities(&mut id_a, &[vis_small_ret.clone(), aud_small_ret.clone()]);
    let mut id_b = "base".to_string();
    fold_mmproj_identities(&mut id_b, &[aud_small_ret, vis_small_ret.clone()]);
    let mut id_c = "base".to_string();
    fold_mmproj_identities(&mut id_c, &[vis_small_ret]);
    assert_eq!(id_a, id_b, "sorted mmproj identity folding must be order-independent");
    assert_ne!(id_a, id_c, "attaching a second mmproj must change model_id");
    assert!(id_a.contains("+mmproj:"));
}

#[test]
fn eurobert_gguf_loads_and_model_config_validates_pooling_and_hadamard() {
    let dir = TmpPath::dir("mmproj_safety", "eurobert");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Minimal synthetic EuroBERT GGUF (1 layer, D=16, H=2, Hkv=2, hd=8, I=32, V=32, ctx=16)
    let (v, d, i_dim) = (32usize, 16usize, 32usize);
    let f32_bytes = |n: usize, seed: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|k| (((k as f32) * 0.031 + seed).sin() * 0.25).to_le_bytes())
            .collect()
    };
    let ones_bytes = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| 1.0_f32.to_le_bytes()).collect()
    };
    let euro_path = dir.join("eurobert_tiny.gguf");
    let md = vec![
        ("general.architecture".into(), s("eurobert")),
        ("eurobert.embedding_length".into(), Value::U32(d as u32)),
        ("eurobert.block_count".into(), Value::U32(1)),
        ("eurobert.attention.head_count".into(), Value::U32(2)),
        ("eurobert.attention.head_count_kv".into(), Value::U32(2)),
        ("eurobert.feed_forward_length".into(), Value::U32(i_dim as u32)),
        ("eurobert.context_length".into(), Value::U32(16)),
        ("eurobert.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("eurobert.pooling_type".into(), Value::U32(3)), // Last
    ];
    let specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, v] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
        TensorSpec { name: "blk.0.attn_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
        TensorSpec { name: "blk.0.ffn_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.ffn_gate.weight".into(), ty: GgmlType::F32, dims: vec![d, i_dim] },
        TensorSpec { name: "blk.0.ffn_up.weight".into(), ty: GgmlType::F32, dims: vec![d, i_dim] },
        TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F32, dims: vec![i_dim, d] },
    ];
    let payloads = vec![
        f32_bytes(v * d, 0.1),
        ones_bytes(d),
        ones_bytes(d),
        ones_bytes(d),
        f32_bytes(d * d, 0.2),
        f32_bytes(d * d, 0.3),
        f32_bytes(d * d, 0.4),
        f32_bytes(d * d, 0.5),
        f32_bytes(i_dim * d, 0.6),
        f32_bytes(i_dim * d, 0.7),
        f32_bytes(d * i_dim, 0.8),
    ];
    {
        let f = File::create(&euro_path).unwrap();
        let mut w = GgufWriter::new(f, &md, specs.clone()).unwrap();
        for data in &payloads {
            w.write_tensor(data).unwrap();
        }
        w.finish().unwrap();
    }

    assert!(is_encoder_path(&euro_path), "eurobert GGUF must be recognized as encoder");
    let enc_cpu = EncoderModel::load(&euro_path, Device::Cpu).unwrap();
    let enc_gpu = EncoderModel::load(&euro_path, Device::Gpu).unwrap();
    assert_eq!(enc_cpu.arch_name(), "eurobert");
    assert_eq!(enc_cpu.default_pooling(), Pooling::Last);
    let g = Gguf::open(&euro_path, Device::Cpu).unwrap();
    let bm = BertModel::from_gguf(&g).unwrap();
    assert!(bm.config.pre_norm);
    assert_eq!(bm.config.rotary_dim, 8);
    assert_eq!(bm.config.rope_theta, 250_000.0);
    assert!(!bm.config.rope_interleaved);

    // 0-ULP GPU == CPU on EuroBERT GGUF
    let toks = [1u32, 5, 9, 12];
    let vc = enc_cpu.embed(&toks, None, None, Some(true)).unwrap().to_vec().unwrap();
    let vg = enc_gpu.embed(&toks, None, None, Some(true)).unwrap().to_vec().unwrap();
    assert_eq!(
        vc.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        vg.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "EuroBERT GGUF GPU vs CPU must be 0-ULP bit-exact"
    );

    // Unconditional max_position_embeddings guard on RoPE EuroBERT (no learned pos table!)
    let too_long = vec![1u32; 17];
    let err = enc_cpu.embed(&too_long, None, None, Some(true)).unwrap_err().to_string();
    assert!(err.contains("exceeds max_position_embeddings 16"), "{err}");

    // 2. BertModel::from_gguf refuses prism.hadamard.version
    let had_euro = dir.join("eurobert_hadamard.gguf");
    let mut md_had = md;
    md_had.push(("prism.hadamard.version".into(), Value::U32(1)));
    write_header_only_gguf(&had_euro, md_had);
    let g_had = Gguf::open_header_only(&had_euro, Device::Cpu).unwrap();
    let err = BertModel::from_gguf(&g_had).err().unwrap().to_string();
    assert!(
        err.contains("GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented"),
        "{err}"
    );

    // 3. Causal ModelConfig validates qwen3.pooling_type (0..=3 valid, 4 refused)
    let qwen_ok = dir.join("qwen3_pool3.gguf");
    let q_md = |pt: u32| {
        vec![
            ("general.architecture".into(), s("qwen3")),
            ("qwen3.embedding_length".into(), Value::U32(16)),
            ("qwen3.block_count".into(), Value::U32(1)),
            ("qwen3.attention.head_count".into(), Value::U32(2)),
            ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
            ("qwen3.feed_forward_length".into(), Value::U32(32)),
            ("qwen3.context_length".into(), Value::U32(32768)),
            ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("qwen3.vocab_size".into(), Value::U32(32)),
            ("qwen3.pooling_type".into(), Value::U32(pt)),
        ]
    };
    write_header_only_gguf(&qwen_ok, q_md(3));
    let mc = Gguf::open_header_only(&qwen_ok, Device::Cpu).unwrap().model_config().unwrap();
    assert_eq!(mc.pooling_type, Some(3));
    assert_eq!(mc.context_length, Some(32768));

    let qwen_bad = dir.join("qwen3_pool4.gguf");
    write_header_only_gguf(&qwen_bad, q_md(4));
    let err = Gguf::open_header_only(&qwen_bad, Device::Cpu)
        .unwrap()
        .model_config()
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m == "qwen3.pooling_type = 4"), "{err:?}");
    let _ = PathBuf::from(&qwen_ok);
}
