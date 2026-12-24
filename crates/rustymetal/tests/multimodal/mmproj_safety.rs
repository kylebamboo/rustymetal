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

fn write_qwen_vit_fixture(
    path: &Path,
    (e, heads, ff, patch, side, proj): (usize, usize, usize, usize, usize, usize),
    with_weight1: bool,
    extra_md: Vec<(String, Value)>,
    mm2_in_override: Option<usize>,
) {
    let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let det = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|k| ((k as f32 * 0.173 + s).sin()) * 0.15).collect() };
    ts.push(("v.patch_embd.weight".into(), vec![patch, patch, 3, e], det(patch * patch * 3 * e, 0.1)));
    if with_weight1 {
        ts.push(("v.patch_embd.weight.1".into(), vec![patch, patch, 3, e], det(patch * patch * 3 * e, 0.2)));
    }
    ts.push(("v.patch_embd.bias".into(), vec![e], det(e, 0.3)));
    ts.push(("v.position_embd.weight".into(), vec![e, side * side], det(e * side * side, 0.4)));
    ts.push(("v.blk.0.ln1.weight".into(), vec![e], vec![1.0; e]));
    ts.push(("v.blk.0.ln1.bias".into(), vec![e], det(e, 0.5)));
    ts.push(("v.blk.0.attn_qkv.weight".into(), vec![e, 3 * e], det(e * 3 * e, 0.6)));
    ts.push(("v.blk.0.attn_qkv.bias".into(), vec![3 * e], det(3 * e, 0.7)));
    ts.push(("v.blk.0.attn_out.weight".into(), vec![e, e], det(e * e, 0.8)));
    ts.push(("v.blk.0.attn_out.bias".into(), vec![e], det(e, 0.9)));
    ts.push(("v.blk.0.ln2.weight".into(), vec![e], vec![1.0; e]));
    ts.push(("v.blk.0.ln2.bias".into(), vec![e], det(e, 1.0)));
    ts.push(("v.blk.0.ffn_up.weight".into(), vec![e, ff], det(e * ff, 1.1)));
    ts.push(("v.blk.0.ffn_up.bias".into(), vec![ff], det(ff, 1.2)));
    ts.push(("v.blk.0.ffn_down.weight".into(), vec![ff, e], det(ff * e, 1.3)));
    ts.push(("v.blk.0.ffn_down.bias".into(), vec![e], det(e, 1.4)));
    ts.push(("v.post_ln.weight".into(), vec![e], vec![1.0; e]));
    ts.push(("v.post_ln.bias".into(), vec![e], det(e, 1.5)));
    ts.push(("mm.0.weight".into(), vec![4 * e, 4 * e], det(4 * e * 4 * e, 1.6)));
    ts.push(("mm.0.bias".into(), vec![4 * e], det(4 * e, 1.7)));
    let mm2_in = mm2_in_override.unwrap_or(4 * e);
    ts.push(("mm.2.weight".into(), vec![mm2_in, proj], det(mm2_in * proj, 1.8)));
    ts.push(("mm.2.bias".into(), vec![proj], det(proj, 1.9)));

    let mut md = vec![
        ("general.architecture".into(), s("clip")),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.vision.projector_type".into(), s("qwen3vl_merger")),
        ("clip.vision.patch_size".into(), Value::U32(patch as u32)),
        ("clip.vision.embedding_length".into(), Value::U32(e as u32)),
        ("clip.vision.feed_forward_length".into(), Value::U32(ff as u32)),
        ("clip.vision.block_count".into(), Value::U32(1)),
        ("clip.vision.attention.head_count".into(), Value::U32(heads as u32)),
        ("clip.vision.projection_dim".into(), Value::U32(proj as u32)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-6)),
        ("clip.vision.image_mean".into(), Value::Array(rustymetal::gguf::ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.image_std".into(), Value::Array(rustymetal::gguf::ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.spatial_merge_size".into(), Value::U32(2)),
    ];
    md.extend(extra_md);
    let specs: Vec<TensorSpec> = ts
        .iter()
        .map(|(n, dims, _)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: dims.clone() })
        .collect();
    let f = std::io::BufWriter::new(File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, _, vals) in &ts {
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write_tensor(&bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn vision_qwen35_siglip2_1kernel_gelu_ruling1_d72_and_bounds_hardening() {
    use rustymetal::ExecMode;
    use rustymetal::image::RgbImage;
    use rustymetal::vision::VisionModel;

    let dir = TmpPath::dir("mmproj_safety", "s2_vision");
    std::fs::create_dir_all(&dir).unwrap();
    let img = RgbImage {
        width: 16,
        height: 16,
        pixels: (0..16 * 16 * 3).map(|i| ((i * 29 + 17) % 251) as u8).collect(),
    };
    let bits_of = |vm: &VisionModel| -> Vec<u32> {
        vm.encode(&img).unwrap().embeds.to_vec().unwrap().iter().map(|x| x.to_bits()).collect()
    };

    // 1. 1-kernel Conv2d (v.patch_embd.weight.1 omitted; SigLIP2/Qwen3.5) -> 0-ULP GPU == CPU
    let k1 = dir.join("qwen_1kernel.gguf");
    write_qwen_vit_fixture(&k1, (16, 2, 32, 4, 2, 16), false, vec![], None);
    let vm1_cpu = VisionModel::load(&k1, Device::Cpu).unwrap();
    let vm1_gpu = VisionModel::load(&k1, Device::Gpu).unwrap();
    assert_eq!(bits_of(&vm1_cpu), bits_of(&vm1_gpu), "1-kernel Conv2d must be 0-ULP GPU == CPU");

    // 2. Binding Ruling #1 GELU routing:
    //    - absent clip.use_gelu == clip.use_gelu=true (GeluKind::Tanh, preserving Qwen4 bit-for-bit)
    //    - clip.use_gelu_erf=true -> GeluKind::Erf (0-ULP GPU == CPU, distinct bits from Tanh)
    //    - clip.use_silu=true and clip.use_gelu=false (without use_gelu_erf) refused verbatim
    let k2_absent = dir.join("qwen_gelu_absent.gguf");
    let k2_tanh = dir.join("qwen_gelu_tanh.gguf");
    let k2_erf = dir.join("qwen_gelu_erf.gguf");
    write_qwen_vit_fixture(&k2_absent, (16, 2, 32, 4, 2, 16), true, vec![], None);
    write_qwen_vit_fixture(&k2_tanh, (16, 2, 32, 4, 2, 16), true, vec![("clip.use_gelu".into(), Value::Bool(true))], None);
    write_qwen_vit_fixture(&k2_erf, (16, 2, 32, 4, 2, 16), true, vec![("clip.use_gelu_erf".into(), Value::Bool(true))], None);
    let b_absent = bits_of(&VisionModel::load(&k2_absent, Device::Gpu).unwrap());
    let b_tanh_g = bits_of(&VisionModel::load(&k2_tanh, Device::Gpu).unwrap());
    let b_tanh_c = bits_of(&VisionModel::load(&k2_tanh, Device::Cpu).unwrap());
    let b_erf_g = bits_of(&VisionModel::load(&k2_erf, Device::Gpu).unwrap());
    let b_erf_c = bits_of(&VisionModel::load(&k2_erf, Device::Cpu).unwrap());
    assert_eq!(b_absent, b_tanh_g, "absent clip.use_gelu must match clip.use_gelu=true (Qwen4 Tanh)");
    assert_eq!(b_tanh_g, b_tanh_c);
    assert_eq!(b_erf_g, b_erf_c);
    assert_ne!(b_tanh_g, b_erf_g, "GeluKind::Erf must differ from GeluKind::Tanh");

    let k2_silu = dir.join("qwen_silu.gguf");
    write_qwen_vit_fixture(&k2_silu, (16, 2, 32, 4, 2, 16), true, vec![("clip.use_silu".into(), Value::Bool(true))], None);
    let err = VisionModel::load(&k2_silu, Device::Cpu).err().unwrap().to_string();
    assert!(err.contains("mmproj: clip.use_silu=true is not supported for qwen3vl_merger"), "{err}");

    let k2_qg = dir.join("qwen_quickgelu.gguf");
    write_qwen_vit_fixture(&k2_qg, (16, 2, 32, 4, 2, 16), true, vec![("clip.use_gelu".into(), Value::Bool(false))], None);
    let err = VisionModel::load(&k2_qg, Device::Cpu).err().unwrap().to_string();
    assert!(err.contains("mmproj: QuickGELU (clip.use_gelu=false) is not supported"), "{err}");

    // 3. mm0.out != mm2.in refused fail-closed
    let k_bad_mm = dir.join("qwen_bad_mm.gguf");
    write_qwen_vit_fixture(&k_bad_mm, (16, 2, 32, 4, 2, 16), false, vec![], Some(4 * 16 - 4));
    let err = VisionModel::load(&k_bad_mm, Device::Cpu).err().unwrap().to_string();
    assert!(err.contains("mmproj: merger shapes do not match n_embd / projection_dim"), "{err}");

    // 4. D=64 (SigLIP2 T1 Flash) and D=72 (Qwen3.5 deterministic T2 flash fallback): Exact 0-ULP & Fast GPU
    for (tag, e, heads) in [("d64", 128usize, 2usize), ("d72", 144usize, 2usize)] {
        let p = dir.join(format!("qwen_{tag}.gguf"));
        write_qwen_vit_fixture(&p, (e, heads, e, 4, 2, 16), false, vec![("clip.use_gelu_erf".into(), Value::Bool(true))], None);
        let c = VisionModel::load(&p, Device::Cpu).unwrap();
        let mut g = VisionModel::load(&p, Device::Gpu).unwrap();
        let bc = bits_of(&c);
        let bg = bits_of(&g);
        assert_eq!(bc, bg, "{tag}: Exact GPU == CPU must be 0-ULP");
        g.set_exec_mode(ExecMode::Fast);
        let fast_v = {
            let _lock = crate::PROFILE_LOCK.lock().unwrap();
            g.encode(&img).unwrap().embeds.to_vec().unwrap()
        };
        assert!(fast_v.iter().all(|x| x.is_finite()), "{tag}: Fast output non-finite");
        let exact_v: Vec<f32> = bc.iter().map(|&b| f32::from_bits(b)).collect();
        let max_diff = reference::check::max_abs_diff(&fast_v, &exact_v);
        assert!(max_diff < 1e-2, "{tag}: Fast vs Exact max_diff={max_diff}");
    }

    // 5. vision.rs bounds hardening (patch_size > 128, projection_dim == 0 | > 16384, n_ff == 0 | > 65536, GGUF image_{min,max}_pixels, set_token_limits)
    let base_v = |name: &str, patch: u32, ff: u32, pdim: u32, extra: Vec<(String, Value)>| {
        let p = dir.join(name);
        let mut md = vec![
            ("general.architecture".into(), s("clip")),
            ("clip.has_vision_encoder".into(), Value::Bool(true)),
            ("clip.vision.projector_type".into(), s("qwen3vl_merger")),
            ("clip.vision.patch_size".into(), Value::U32(patch)),
            ("clip.vision.embedding_length".into(), Value::U32(16)),
            ("clip.vision.feed_forward_length".into(), Value::U32(ff)),
            ("clip.vision.block_count".into(), Value::U32(1)),
            ("clip.vision.attention.head_count".into(), Value::U32(2)),
            ("clip.vision.projection_dim".into(), Value::U32(pdim)),
            ("clip.vision.image_mean".into(), Value::Array(rustymetal::gguf::ArrayValue::F32(vec![0.5; 3]))),
            ("clip.vision.image_std".into(), Value::Array(rustymetal::gguf::ArrayValue::F32(vec![0.5; 3]))),
        ];
        md.extend(extra);
        write_header_only_gguf(&p, md);
        p
    };
    for (name, patch, ff, pdim) in [
        ("bad_patch.gguf", 129, 32, 16),
        ("bad_pdim0.gguf", 4, 32, 0),
        ("bad_pdim_hi.gguf", 4, 32, 16385),
        ("bad_nff0.gguf", 4, 0, 16),
        ("bad_nff_hi.gguf", 4, 65537, 16),
    ] {
        let p = base_v(name, patch, ff, pdim, vec![]);
        let err = VisionModel::load(&p, Device::Cpu).err().unwrap().to_string();
        assert!(err.contains("inconsistent vision hyper-parameters"), "{name}: {err}");
    }
    let bad_px_order = base_v(
        "bad_px_order.gguf", 4, 32, 16,
        vec![("clip.vision.image_min_pixels".into(), Value::U32(2048)), ("clip.vision.image_max_pixels".into(), Value::U32(1024))],
    );
    assert!(matches!(VisionModel::load(&bad_px_order, Device::Cpu), Err(Error::Format(_))));
    let bad_px_cap = base_v(
        "bad_px_cap.gguf", 4, 32, 16,
        vec![("clip.vision.image_max_pixels".into(), Value::U64(8193 * 64))],
    );
    assert!(matches!(VisionModel::load(&bad_px_cap, Device::Cpu), Err(Error::Format(_))));

    let ok_px = dir.join("ok_px.gguf");
    write_qwen_vit_fixture(
        &ok_px, (16, 2, 32, 4, 2, 16), false,
        vec![("clip.vision.image_min_pixels".into(), Value::U32(4 * 64)), ("clip.vision.image_max_pixels".into(), Value::U32(16 * 64))],
        None,
    );
    let mut vm_px = VisionModel::load(&ok_px, Device::Cpu).unwrap();
    assert_eq!((vm_px.config.size.min_pixels, vm_px.config.size.max_pixels), (256, 1024));
    // set_token_limits refuses min > existing_max without mutating config.size
    let err = vm_px.set_token_limits(Some(32), None).unwrap_err().to_string();
    assert!(err.contains("--image-min-tokens (32) exceeds --image-max-tokens (16)"), "{err}");
    assert_eq!((vm_px.config.size.min_pixels, vm_px.config.size.max_pixels), (256, 1024));
}

#[test]
fn embed_parse_rejects_remote_file_uris_over_32_frames_audio_bad_format_and_predecode_ctx() {
    use rustymetal::json::parse;
    use rustymetal::serve::embed_parse::{image_bytes_from_data_uri, parse_embed_inputs, parse_encoding_format};
    use rustymetal::serve::engine::VisionFront;
    use rustymetal::tokenizer::Tokenizer;
    use rustymetal::vision::VisionModel;
    use rustymetal::vision::media::{MediaStore, NO_PROJECTOR};
    use std::sync::Arc;

    for (uri, want) in [
        ("http://example.com/a.png", "remote image URLs are not supported"),
        ("HTTPS://example.com/a.png", "remote image URLs are not supported"),
        ("file:///etc/passwd", "file:// image URLs are not supported"),
        ("FILE:///tmp/a.png", "file:// image URLs are not supported"),
        ("/tmp/local.png", "data:image/...;base64,... URI"),
        ("aGk=", "data:image/...;base64,... URI"),
    ] {
        let err = image_bytes_from_data_uri(uri).unwrap_err().to_string();
        assert!(err.contains(want), "{uri}: {err}");
    }
    let bad_fmt = parse(r#"{"encoding_format":"int8"}"#).unwrap();
    let (_, _, msg) = parse_encoding_format(&bad_fmt).unwrap_err();
    assert_eq!(msg, "unsupported \"encoding_format\" \"int8\" (expected \"float\" or \"base64\")");

    let tok_json = r###"{"version":"1.0","added_tokens":[{"id":10,"content":"<|vision_start|>","special":true},{"id":11,"content":"<|image_pad|>","special":true},{"id":12,"content":"<|vision_end|>","special":true}],"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[PAD]":0,"[CLS]":1,"[SEP]":2,"[UNK]":3,"hi":4,"<|vision_start|>":10,"<|image_pad|>":11,"<|vision_end|>":12}}}"###;
    let tok = Tokenizer::from_json(&parse(tok_json).unwrap()).unwrap();
    let dir = TmpPath::dir("mmproj_safety", "embed_parse");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    write_qwen_vit_fixture(&vis_path, (16, 2, 32, 4, 2, 16), false, vec![], None);
    let vm = VisionModel::load(&vis_path, Device::Cpu).unwrap();
    let store = Arc::new(MediaStore::with_encoder(11, 1 << 20, vm).with_marker_ids(Some(10), Some(12)));
    let front = VisionFront { store, marker: "<|vision_start|><|image_pad|><|vision_end|>".into(), pad_id: 11 };

    // Audio part refused verbatim
    let aud_req = parse(r#"{"input":{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}}"#).unwrap();
    let (_, _, msg) = parse_embed_inputs(aud_req.get("input"), &tok, 64, true, Some(&front)).err().unwrap();
    assert_eq!(msg, "audio input is not supported - hint: if this is unexpected, you may need to provide an audio --mmproj");

    // Image without vision projector refused verbatim
    let img_req = parse(r#"{"input":{"image_url":"data:image/png;base64,aGk="}}"#).unwrap();
    let (_, _, msg) = parse_embed_inputs(img_req.get("input"), &tok, 64, true, None).err().unwrap();
    assert_eq!(msg, NO_PROJECTOR);

    // 33 video frames refused verbatim (> 32 cap)
    let frames33 = vec![r#""data:image/png;base64,aGk=""#; 33].join(",");
    let v33 = parse(&format!(r#"{{"input":{{"video_frames":[{frames33}]}}}}"#)).unwrap();
    let (_, _, msg) = parse_embed_inputs(v33.get("input"), &tok, 1024, true, Some(&front)).err().unwrap();
    assert_eq!(msg, "video input has 33 frames (at most 32)");

    // 17 standalone images refused (> 16 cap)
    let imgs17 = vec![r#"{"image_url":"data:image/png;base64,aGk="}"#; 17].join(",");
    let i17 = parse(&format!(r#"{{"input":[{imgs17}]}}"#)).unwrap();
    let (_, _, msg) = parse_embed_inputs(i17.get("input"), &tok, 1024, true, Some(&front)).err().unwrap();
    assert_eq!(msg, "17 images in one request (at most 16)");

    // Pre-decode MediaStore::plan context overflow check: 54-byte BMP header claiming 32x32
    // (16 tokens at 8px align) with ZERO pixel payload -> rejected as context_length_exceeded
    // BEFORE image::decode (which would have failed on truncated pixel bytes)!
    let b64 = encode_bytes_b64(&truncated_32x32_bmp());
    let over_req = parse(&format!(r#"{{"input":{{"image_url":"data:image/bmp;base64,{b64}"}}}}"#)).unwrap();
    let (code, kind, msg) = parse_embed_inputs(over_req.get("input"), &tok, 8, true, Some(&front)).err().unwrap();
    assert_eq!((code, kind), (400, "context_length_exceeded"));
    assert!(msg.contains("multimodal sequence length") && msg.contains("exceeds max_position_embeddings 8"), "{msg}");
}

fn truncated_32x32_bmp() -> Vec<u8> {
    let mut b = vec![0u8; 54];
    b[0..2].copy_from_slice(b"BM");
    b[2..6].copy_from_slice(&(54u32 + 32 * 32 * 3).to_le_bytes());
    b[10..14].copy_from_slice(&54u32.to_le_bytes());
    b[14..18].copy_from_slice(&40u32.to_le_bytes());
    b[18..22].copy_from_slice(&32i32.to_le_bytes());
    b[22..26].copy_from_slice(&32i32.to_le_bytes());
    b[26..28].copy_from_slice(&1u16.to_le_bytes());
    b[28..30].copy_from_slice(&24u16.to_le_bytes());
    b
}

fn encode_bytes_b64(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        for s in [18, 12, 6, 0] {
            out.push(LUT[((n >> s) & 63) as usize] as char);
        }
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

#[test]
fn multimodal_context_bound_hardening_bert_causal_http_and_cli() {
    use crate::audio_encoder::{build_omni_tokenizer, build_tiny_causal, build_tiny_eurobert, http_req, write_tiny_causal_safetensors};
    use rustymetal::{Array, embed::{EmbedOptions, MediaSpan, embed_inputs_embeds, embed_tokens, require_causal_multimodal_max_pos}, mmproj::Modality, serve::{ServeConfig, serve_encoder_with_vision, serve_with_listener}, vision::{VisionModel, media::MediaStore}};
    use std::{net::{TcpListener, TcpStream}, process::Command, sync::{Arc, atomic::{AtomicBool, Ordering}, mpsc}};

    const NEED_POS: &str = "multimodal causal embedding requires positive max_position_embeddings metadata";
    let assert_ia = |res: rustymetal::Result<()>, want: &str| {
        assert!(matches!(res, Err(Error::InvalidArgument(ref m)) if m == want), "got {res:?}, want {want:?}");
    };

    // 1. BERT direct & batched: max_position_embeddings == 0 & pos_id_offset overflow fail closed (CPU & GPU)
    for dev in [Device::Cpu, Device::Gpu] {
        let mut b0 = build_tiny_eurobert(dev, 0);
        assert_ia(b0.encode_inputs_embeds(&[1, 2, 3], &[], None).map(|_| ()), "multimodal sequence length 3 exceeds max_position_embeddings 0");
        assert_ia(b0.embed_inputs_embeds(&[1, 2, 3], &[], Some(Pooling::Last), None, true).map(|_| ()), "multimodal sequence length 3 exceeds max_position_embeddings 0");
        assert_ia(b0.embed_batch_inputs_embeds(&[(&[1, 2], &[]), (&[1, 2, 3], &[])], 0, Some(Pooling::Last), None, true).map(|_| ()), "multimodal sequence length 2 exceeds max_position_embeddings 0");
        for max_pos in [16usize, usize::MAX] {
            b0.config.max_position_embeddings = max_pos;
            b0.config.pos_id_offset = usize::MAX;
            let want = format!("multimodal sequence length 3 exceeds max_position_embeddings {max_pos}");
            assert_ia(b0.encode_inputs_embeds(&[1, 2, 3], &[], None).map(|_| ()), &want);
            assert_ia(b0.embed_batch_inputs_embeds(&[(&[1, 2, 3], &[])], 0, Some(Pooling::Last), None, true).map(|_| ()), &want);
        }
        b0.config.max_position_embeddings = 4;
        b0.config.pos_id_offset = 0;
        let bad_emb = Array::from_slice(&[0.0f32; 16], &[1, 16], dev).unwrap();
        let bad_span = [MediaSpan { modality: Modality::Vision, start: 9, end: 10, embeds: &bad_emb }];
        assert_ia(b0.embed_batch_inputs_embeds(&[(&[1, 2], &bad_span), (&[1, 2, 3, 4, 5], &[])], 0, Some(Pooling::Last), None, true).map(|_| ()), "multimodal sequence length 5 exceeds max_position_embeddings 4");
    }

    // 2. Causal direct: hidden_from_embeds & embed_inputs_embeds fail closed on None & Some(0); embed_tokens keeps None compat
    let opts = EmbedOptions::default();
    for dev in [Device::Cpu, Device::Gpu] {
        let m_none = build_tiny_causal(dev, None);
        let emb = Array::from_slice(&[0.1f32; 3 * 16], &[3, 16], dev).unwrap();
        assert_ia(m_none.hidden_from_embeds(&emb).map(|_| ()), NEED_POS);
        assert_ia(embed_inputs_embeds(&m_none, &[1, 2, 3], &[], opts).map(|_| ()), NEED_POS);
        assert!(embed_tokens(&m_none, &[1, 2, 3], opts).is_ok(), "text-only embed_tokens must keep None fixture compat");
        let m_zero = build_tiny_causal(dev, Some(0));
        assert_ia(m_zero.hidden_from_embeds(&emb).map(|_| ()), "multimodal sequence length 3 exceeds max_position_embeddings 0");
        assert_ia(embed_inputs_embeds(&m_zero, &[1, 2, 3], &[], opts).map(|_| ()), "multimodal sequence length 3 exceeds max_position_embeddings 0");
        assert_ia(embed_tokens(&m_zero, &[1, 2, 3], opts).map(|_| ()), "multimodal sequence length 3 exceeds max_position_embeddings 0");
    }

    // 3. CLI causal media admission: None & Some(0) fail closed strictly BEFORE std::fs::read on media paths
    let bad_uri = format!("data:image/bmp;base64,{}", encode_bytes_b64(&truncated_32x32_bmp()));
    let dir = TmpPath::dir("mmproj_safety", "ctx_hardening");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    write_qwen_vit_fixture(&vis_path, (16, 2, 32, 4, 2, 16), false, vec![], None);
    let store = Arc::new(MediaStore::with_encoder(11, 1 << 20, VisionModel::load(&vis_path, Device::Cpu).unwrap()).with_marker_ids(Some(10), Some(12)));
    assert_ia(require_causal_multimodal_max_pos(None).map(|_| ()), NEED_POS);
    assert_ia(require_causal_multimodal_max_pos(Some(0)).map(|_| ()), NEED_POS);
    let missing_img = dir.join("must_not_be_read.bmp");
    for (tag, mp, want_err) in [("none", None, NEED_POS), ("zero", Some(0), "max_position_embeddings 0 must be a positive integer")] {
        let mdir = dir.join(format!("causal_{tag}"));
        write_tiny_causal_safetensors(&mdir, mp);
        let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(["embed", "--cpu", "--mmproj"]).arg(&vis_path).args(["--allow-mmproj-mismatch", "--image"]).arg(&missing_img).arg(&mdir).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(want_err) && !err.contains("must_not_be_read.bmp"), "{tag}: {err}");
    }

    // 4. Encoder HTTP server with max_position_embeddings == 0 drops .max(1) floor and refuses pre-decode with 400 context_length_exceeded
    let (el, esd) = (TcpListener::bind("127.0.0.1:0").unwrap(), Arc::new(AtomicBool::new(false)));
    let (eaddr, esd2, estore) = (el.local_addr().unwrap(), Arc::clone(&esd), Arc::clone(&store));
    let ecfg = ServeConfig { alias: "enc-zero".into(), default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let eh = std::thread::spawn(move || serve_encoder_with_vision(EncoderModel::Bert(build_tiny_eurobert(Device::Cpu, 0)), build_omni_tokenizer(), ecfg, Some(estore), el, esd2).unwrap());
    assert_eq!(http_req(eaddr, "GET", "/health", "").0, 200);
    for ep in ["/v1/embeddings", "/api/embed"] {
        let (code, body) = http_req(eaddr, "POST", ep, &format!(r#"{{"input":{{"image_url":"{bad_uri}"}}}}"#));
        assert_eq!(code, 400, "{ep}: {body}");
        assert!(body.contains("context_length_exceeded") && body.contains("exceeds max_position_embeddings 0"), "{ep}: {body}");
    }
    esd.store(true, Ordering::Release);
    let _ = TcpStream::connect(eaddr);
    eh.join().unwrap();

    // 5. Causal HTTP server with max_position_embeddings == None keeps text-only 200 and refuses multimodal pre-decode
    let mut c_none = build_tiny_causal(Device::Cpu, None);
    c_none.media = Some(store);
    let (cl, (tx, rx)) = (TcpListener::bind("127.0.0.1:0").unwrap(), mpsc::channel());
    let caddr = cl.local_addr().unwrap();
    let ccfg = ServeConfig { host: "127.0.0.1".into(), port: 0, slots: 0, ctx_size: 64, alias: "c-none".into(), embeddings_only: true, default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let ch = std::thread::spawn(move || { let _ = serve_with_listener(cl, &c_none, &build_omni_tokenizer(), ccfg, Some(tx)).unwrap(); });
    let sh = rx.recv().unwrap();
    assert_eq!(http_req(caddr, "POST", "/v1/embeddings", r#"{"input":"hello"}"#).0, 200);
    let (code, body) = http_req(caddr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"image_url":"{bad_uri}"}}}}"#));
    assert_eq!(code, 400, "{body}");
    assert!(body.contains(NEED_POS), "{body}");
    sh.shutdown();
    ch.join().unwrap();
}
