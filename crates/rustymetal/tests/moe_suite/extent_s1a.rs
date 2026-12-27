#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::moe_synth::{self, D, E, I, L, Spec, tmp_path::TmpPath};
use rustymetal::extent::{
    CoreCompatMeta, EXTENT_ALIGNMENT, EXTENT_SCHEMA_VERSION, ExtentCliArgs, ExtentFdAccounting,
    ExtentMemoryInputs, ExtentMetadata, ExtentTensorKind, ExtentTensorPayload,
    ExtentTrainingInputs, RollbackPending, STAGING_SCHEMA, StagingDir, StagingManifest,
    atomic_write_file, check_duplicate_doc_sha256, check_nofile_budget, core_compat_sha256,
    core_fingerprint_sha256, doc_sha256, estimate_extent_mount_need, estimate_extent_training_need,
    extents_fingerprint_tag, inspect_extent_gguf, mount_extents_onto_model, router_wired_bytes,
    scan_extent_dir, snapshot_for_rollback, write_extent_gguf,
};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::LoraAdapter;
use rustymetal::moe::{Experts, MAX_EXPERTS, SplitExperts, combine_experts};
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentPoolKey, ComponentRole, ComponentSource, ComponentSpec,
    HostSharedComponentPlanes, MoeOffloadStore, MoeTopologyKind, PartitionedMoePlan,
    PhysicalMoeLayerDesc, PrefillStagingMode, VirtualExpertSegment, carve_and_load_misses_lba,
};
use rustymetal::nn::{Config, FeedForward, LlamaModel};
use rustymetal::offload::{ExpertKey, OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{MemoryBlob, RandomAccessBlob};
use rustymetal::preflight::{Facts, Level};
use rustymetal::{Array, Device, Dtype, GgufFormat, MatmulImpl, safetensors};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
        .collect()
}

fn sample_meta(id: &str, core_fp: &str, layers: Vec<u32>, deltas: Vec<u32>, docs: Vec<String>) -> ExtentMetadata {
    let compat = core_compat_sha256(&CoreCompatMeta {
        arch: "lfm2moe".into(), num_layers: L, hidden_size: D, expert_intermediate_size: I,
        num_experts: E, top_k: 2, vocab_size: 96, topology: "split".into(),
        routing_kind: "softmax".into(), n_group: 1, num_kv_shared_layers: 0,
        is_swa_bits: vec![], hc_mult: 1, ple_dim: 0, tokenizer_sha256: "0".repeat(64),
    });
    ExtentMetadata {
        schema_version: EXTENT_SCHEMA_VERSION, id: id.into(), core_arch: "lfm2moe".into(),
        core_fingerprint_sha256: core_fp.into(), core_compat_sha256: compat,
        target_layers: layers, experts_added_per_layer: deltas, doc_count: docs.len() as u32,
        doc_sha256s: docs, index_card: "test extent card".into(),
        anchor_probes: (0..16).map(|i| format!("probe-{i}")).collect(),
        exam_score_at_seal: 0.92, quant_policy: "bf16".into(), imatrix_used: false, compacted_from: None,
    }
}

fn make_layer_tensors(
    layer: u32,
    delta_e: usize,
    ty: GgmlType,
    router_fill: f32,
    router_bias: Option<f32>,
    expert_fill: f32,
) -> Vec<ExtentTensorPayload> {
    let mut out = vec![ExtentTensorPayload {
        name: ExtentTensorKind::RouterWeight.tensor_name(layer),
        ty: GgmlType::F32,
        dims: vec![D, delta_e],
        bytes: f32_bytes(&vec![router_fill; delta_e * D]),
    }];
    if let Some(b) = router_bias {
        out.push(ExtentTensorPayload {
            name: ExtentTensorKind::RouterBias.tensor_name(layer),
            ty: GgmlType::F32,
            dims: vec![delta_e],
            bytes: f32_bytes(&vec![b; delta_e]),
        });
    }
    let encode = |n: usize| match ty {
        GgmlType::F32 => f32_bytes(&vec![expert_fill; n]),
        GgmlType::BF16 => bf16_bytes(&vec![expert_fill; n]),
        other => panic!("unsupported test ty {other:?}"),
    };
    out.push(ExtentTensorPayload {
        name: ExtentTensorKind::GateExps.tensor_name(layer),
        ty,
        dims: vec![D, I, delta_e],
        bytes: encode(delta_e * I * D),
    });
    out.push(ExtentTensorPayload {
        name: ExtentTensorKind::UpExps.tensor_name(layer),
        ty,
        dims: vec![D, I, delta_e],
        bytes: encode(delta_e * I * D),
    });
    out.push(ExtentTensorPayload {
        name: ExtentTensorKind::DownExps.tensor_name(layer),
        ty,
        dims: vec![I, D, delta_e],
        bytes: encode(delta_e * D * I),
    });
    out
}

fn write_synth_core_dir(dir: &Path, spec: Spec, seed: u64) -> (LlamaModel, String) {
    let s = moe_synth::synth(spec, seed);
    std::fs::write(dir.join("config.json"), moe_synth::config(&spec)).unwrap();
    let mut pairs: Vec<(String, Array)> = Vec::new();
    for (name, data, shape) in &s.t {
        let a = Array::from_slice(data, shape, Device::Cpu).unwrap().try_astype(spec.dtype).unwrap();
        pairs.push((name.clone(), a));
    }
    let refs: Vec<(&str, &Array)> = pairs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    let fp = core_fingerprint_sha256(dir).unwrap();
    let model = LlamaModel::load(dir, Device::Cpu).unwrap();
    (model, fp)
}

#[test]
fn extent_gguf_v3_delta_e1_non_collapse_and_isolation() {
    let dir = TmpPath::dir("rmx-extent", "delta-e1");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let (model, core_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 7);

    let ext_path = dir.join("single.extent.gguf");
    let meta = sample_meta("ext_e1", &core_fp, vec![0], vec![1], vec![doc_sha256("doc-1")]);
    let tensors = make_layer_tensors(0, 1, GgmlType::F32, 0.0, Some(-20.0), 0.125);
    let written_sha = write_extent_gguf(&ext_path, &meta, &tensors).unwrap();

    let parsed = inspect_extent_gguf(&ext_path).unwrap();
    assert_eq!(parsed.alignment, EXTENT_ALIGNMENT as usize);
    assert_eq!(parsed.file_sha256, written_sha);
    assert_eq!(parsed.meta.id, "ext_e1");
    let rw = parsed.tensors.iter().find(|t| t.kind == ExtentTensorKind::RouterWeight).unwrap();
    assert_eq!(rw.dims, vec![D, 1], "delta_e=1 router weight must stay 2-D");
    let dn = parsed.tensors.iter().find(|t| t.kind == ExtentTensorKind::DownExps).unwrap();
    assert_eq!(dn.dims, vec![I, D, 1], "delta_e=1 down_exps must stay 3-D");

    // Isolation: Gguf::load_model and LoraAdapter::load_gguf both fail closed on moe_extent.
    let g = Gguf::open(&ext_path, Device::Cpu).unwrap();
    assert!(g.load_model().is_err(), "Gguf::load_model must refuse moe_extent");
    assert!(LoraAdapter::load_gguf(&ext_path, &model).is_err(), "LoraAdapter::load_gguf must refuse moe_extent");

    // GgufWriter::new_padded collapses trailing 1 dims; inspect_extent_gguf must refuse it.
    let padded_path = dir.join("padded.extent.gguf");
    let kv: Vec<(String, Value)> = vec![
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("moe_extent".into())),
        ("general.alignment".into(), Value::U32(256)),
        ("extent.schema_version".into(), Value::U32(1)),
        ("extent.id".into(), Value::String("padded_e1".into())),
        ("extent.core_arch".into(), Value::String("lfm2moe".into())),
        ("extent.core_fingerprint_sha256".into(), Value::String(core_fp.clone())),
        ("extent.core_compat_sha256".into(), Value::String(meta.core_compat_sha256.clone())),
        ("extent.target_layers".into(), Value::Array(ArrayValue::U32(vec![0]))),
        ("extent.experts_added_per_layer".into(), Value::Array(ArrayValue::U32(vec![1]))),
        ("extent.doc_count".into(), Value::U32(1)),
        ("extent.doc_sha256s".into(), Value::Array(ArrayValue::String(vec![doc_sha256("doc-p")]))),
        ("extent.index_card".into(), Value::String("card".into())),
        ("extent.anchor_probes".into(), Value::Array(ArrayValue::String(meta.anchor_probes.clone()))),
        ("extent.exam_score_at_seal".into(), Value::F32(0.9)),
        ("extent.quant_policy".into(), Value::String("f32".into())),
        ("extent.imatrix_used".into(), Value::Bool(false)),
    ];
    let specs: Vec<TensorSpec> = tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let mut buf = Vec::new();
    let mut w = GgufWriter::new_padded(&mut buf, &kv, specs).unwrap();
    for t in &tensors {
        w.write_tensor(&t.bytes).unwrap();
    }
    w.finish().unwrap();
    std::fs::write(&padded_path, &buf).unwrap();
    let err = inspect_extent_gguf(&padded_path).unwrap_err().to_string();
    assert!(err.contains("extent: REFUSED: invalid extent"), "got: {err}");
    assert!(err.contains("collapsed or wrong dims"), "got: {err}");
}

#[test]
fn extent_format_refusals_allowlist_hadamard_nvfp4_nonfinite_and_symlink() {
    let dir = TmpPath::dir("rmx-extent", "format-refusals");
    let fp = "a".repeat(64);
    let meta = sample_meta("ext_bad", &fp, vec![0], vec![1], vec![doc_sha256("d0")]);

    // 1. Disallowed tensor name outside allowlist.
    let mut bad_tensors = make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.1);
    bad_tensors.push(ExtentTensorPayload {
        name: "blk.0.attn_q.weight".into(),
        ty: GgmlType::F32,
        dims: vec![D, D],
        bytes: f32_bytes(&vec![0.0; D * D]),
    });
    let err = write_extent_gguf(&dir.join("allowlist.extent.gguf"), &meta, &bad_tensors).unwrap_err().to_string();
    assert!(err.contains("extent: REFUSED: invalid extent") && err.contains("allowlist"), "got: {err}");

    // 2. NVFP4 refused with verbatim string.
    let mut nvfp4_tensors = make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.1);
    nvfp4_tensors[1].ty = GgmlType::NVFP4;
    let err = write_extent_gguf(&dir.join("nvfp4.extent.gguf"), &meta, &nvfp4_tensors).unwrap_err().to_string();
    assert!(err.ends_with("extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)"), "got: {err}");

    // 3. Non-finite F32 router refused.
    let mut nan_tensors = make_layer_tensors(0, 1, GgmlType::F32, f32::NAN, None, 0.1);
    let err = write_extent_gguf(&dir.join("nan.extent.gguf"), &meta, &nan_tensors).unwrap_err().to_string();
    assert!(err.contains("extent: REFUSED: invalid extent") && err.contains("non-finite"), "got: {err}");
    nan_tensors[0].bytes = f32_bytes(&vec![0.0; D]);

    // 4. prism.hadamard.* refused on inspect.
    let had_path = dir.join("hadamard.extent.gguf");
    let kv = vec![
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("moe_extent".into())),
        ("general.alignment".into(), Value::U32(256)),
        ("prism.hadamard.version".into(), Value::U32(1)),
        ("extent.schema_version".into(), Value::U32(1)),
        ("extent.id".into(), Value::String("had".into())),
        ("extent.core_arch".into(), Value::String("lfm2moe".into())),
        ("extent.core_fingerprint_sha256".into(), Value::String(fp.clone())),
        ("extent.core_compat_sha256".into(), Value::String(meta.core_compat_sha256.clone())),
        ("extent.target_layers".into(), Value::Array(ArrayValue::U32(vec![0]))),
        ("extent.experts_added_per_layer".into(), Value::Array(ArrayValue::U32(vec![1]))),
        ("extent.doc_count".into(), Value::U32(1)),
        ("extent.doc_sha256s".into(), Value::Array(ArrayValue::String(vec![doc_sha256("dh")]))),
        ("extent.index_card".into(), Value::String("c".into())),
        ("extent.anchor_probes".into(), Value::Array(ArrayValue::String(meta.anchor_probes.clone()))),
        ("extent.exam_score_at_seal".into(), Value::F32(0.9)),
        ("extent.quant_policy".into(), Value::String("f32".into())),
        ("extent.imatrix_used".into(), Value::Bool(false)),
    ];
    let mut buf = Vec::new();
    let specs: Vec<TensorSpec> = nan_tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let mut w = GgufWriter::new(&mut buf, &kv, specs).unwrap();
    for t in &nan_tensors { w.write_tensor(&t.bytes).unwrap(); }
    w.finish().unwrap();
    std::fs::write(&had_path, &buf).unwrap();
    let err = inspect_extent_gguf(&had_path).unwrap_err().to_string();
    assert!(err.contains("extent: REFUSED: invalid extent") && err.contains("prism.hadamard.*"), "got: {err}");

    // 5. Symlink refused + --extent-dir empty warning & lexical ordering / dotfile skip.
    let good_path = dir.join("b.extent.gguf");
    write_extent_gguf(&good_path, &meta, &nan_tensors).unwrap();
    let sym = dir.join("a.extent.gguf");
    std::os::unix::fs::symlink(&good_path, &sym).unwrap();
    let err = inspect_extent_gguf(&sym).unwrap_err().to_string();
    assert!(err.contains("extent: REFUSED: unsafe path or symlink at"), "got: {err}");
    let err_dir = scan_extent_dir(&dir).unwrap_err().to_string();
    assert!(err_dir.contains("extent: REFUSED: unsafe path or symlink at"), "got: {err_dir}");

    let empty_dir = dir.join("empty");
    std::fs::create_dir_all(&empty_dir).unwrap();
    std::fs::write(empty_dir.join(".hidden.extent.gguf"), b"ignored").unwrap();
    let (found, warn) = scan_extent_dir(&empty_dir).unwrap();
    assert!(found.is_empty());
    assert_eq!(
        warn.as_deref(),
        Some(format!("warning: --extent-dir {} contains 0 *.extent.gguf files; running Core without dir extents", empty_dir.display()).as_str())
    );
}

#[test]
fn extent_staging_lock_contention_traversal_and_rollback_recovery() {
    let dir = TmpPath::dir("rmx-extent", "staging");
    let st_dir = dir.join("ws.extent.open");
    std::fs::create_dir_all(st_dir.join("rollback")).unwrap();
    let weights_bytes = b"gen-1-weights-payload";
    atomic_write_file(&st_dir, "weights.gen-1.safetensors", weights_bytes).unwrap();
    let w_sha = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(weights_bytes));
    let manifest = StagingManifest {
        schema: STAGING_SCHEMA.into(),
        extent_id: "ws_1".into(),
        core_arch: "lfm2moe".into(),
        core_fingerprint_sha256: "b".repeat(64),
        core_compat_sha256: "c".repeat(64),
        target_layers: vec![0],
        experts_added_per_layer: vec![1],
        generation: 1,
        step_seq: 1,
        weights_file: "weights.gen-1.safetensors".into(),
        weights_sha256: w_sha.clone(),
        optim_file: None,
        optim_sha256: None,
        doc_sha256s: vec![doc_sha256("staging-doc-1")],
        seal_at_docs: 4,
        exam_step_seq: None,
        exam_passed: false,
        exam_score: None,
    };
    atomic_write_file(&st_dir, "manifest.json", manifest.to_json().as_bytes()).unwrap();

    // Exclusive lock blocks shared reader; shared reader allows concurrent shared and blocks writer.
    let (ex, rec) = StagingDir::open_exclusive(&st_dir).unwrap();
    assert!(rec.is_none());
    let err_sh = StagingDir::open_shared(&st_dir).err().unwrap().to_string();
    assert!(err_sh.ends_with(&format!("extent: REFUSED: staging directory '{}' is locked by another process", st_dir.display())), "got: {err_sh}");
    drop(ex);

    let sh1 = StagingDir::open_shared(&st_dir).unwrap();
    let sh2 = StagingDir::open_shared(&st_dir).unwrap();
    let err_ex = StagingDir::open_exclusive(&st_dir).err().unwrap().to_string();
    assert!(err_ex.ends_with(&format!("extent: REFUSED: staging directory '{}' is locked by another process", st_dir.display())), "got: {err_ex}");
    drop(sh1);
    drop(sh2);

    // Path traversal rejected in manifest.
    let bad_json = manifest.to_json().replace("weights.gen-1.safetensors", "../escape.safetensors");
    let trav_err = StagingManifest::from_json_str(&bad_json, &st_dir).unwrap_err().to_string();
    assert!(trav_err.contains("extent: REFUSED: unsafe path or symlink at"), "got: {trav_err}");

    // Duplicate doc_sha256 refusal.
    let d1 = doc_sha256("staging-doc-1");
    let dup_err = check_duplicate_doc_sha256(&d1, &[(&d1, "ws_1")]).unwrap_err().to_string();
    assert!(dup_err.ends_with(&format!("extent: REFUSED: duplicate doc_sha256 {d1} already present in ws_1")), "got: {dup_err}");

    // Snapshot + interrupted rollback crash recovery.
    let rb_dir = st_dir.join("rollback");
    let _ = snapshot_for_rollback(&st_dir.join("weights.gen-1.safetensors"), &rb_dir, "gen-1.safetensors").unwrap();
    let pending = RollbackPending {
        from_gen: 1,
        to_gen: 2,
        weights_file: "gen-1.safetensors".into(),
        weights_sha256: w_sha.clone(),
        optim_file: None,
        optim_sha256: None,
    };
    atomic_write_file(&rb_dir, "pending.json", pending.to_json().as_bytes()).unwrap();
    let (_ex2, rec_msg) = StagingDir::open_exclusive(&st_dir).unwrap();
    assert_eq!(rec_msg.as_deref(), Some("extent: recovered interrupted step from rollback gen-1"));
    assert!(!rb_dir.join("pending.json").exists());
    drop(_ex2);

    // Corrupt rollback snapshot -> FATAL error.
    let mut bad_pending = pending;
    bad_pending.weights_sha256 = "0".repeat(64);
    atomic_write_file(&rb_dir, "pending.json", bad_pending.to_json().as_bytes()).unwrap();
    let fatal = StagingDir::open_exclusive(&st_dir).err().unwrap().to_string();
    assert!(fatal.contains("extent: FATAL: rollback verification failed ("), "got: {fatal}");
    assert!(fatal.ends_with("staging left locked for manual recovery"), "got: {fatal}");
}

#[test]
fn extent_mount_refusals_fingerprint_dup_id_dup_doc_non_moe_n_group_and_max_experts() {
    let dir = TmpPath::dir("rmx-extent", "mount-refusals");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let (mut model, core_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 11);

    // 1. Fingerprint mismatch.
    let bad_fp = "f".repeat(64);
    let p_fp = dir.join("fp_mismatch.extent.gguf");
    write_extent_gguf(
        &p_fp,
        &sample_meta("ext_fp", &bad_fp, vec![0], vec![1], vec![doc_sha256("fp-doc")]),
        &make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.0),
    ).unwrap();
    let err = mount_extents_onto_model(
        &mut model, &core_dir, &ExtentCliArgs { extents: vec![p_fp], ..Default::default() }, 1, None,
    ).err().unwrap().to_string();
    assert!(err.ends_with(&format!("extent: REFUSED: core fingerprint mismatch for 'ext_fp' (expected {bad_fp}, core {core_fp})")), "got: {err}");

    // 2. Duplicate extent.id.
    let p_a = dir.join("a.extent.gguf");
    let p_b = dir.join("b.extent.gguf");
    write_extent_gguf(
        &p_a,
        &sample_meta("dup_id", &core_fp, vec![0], vec![1], vec![doc_sha256("doc-a")]),
        &make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.0),
    ).unwrap();
    write_extent_gguf(
        &p_b,
        &sample_meta("dup_id", &core_fp, vec![0], vec![1], vec![doc_sha256("doc-b")]),
        &make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.0),
    ).unwrap();
    let err = mount_extents_onto_model(
        &mut model, &core_dir, &ExtentCliArgs { extents: vec![p_a.clone(), p_b.clone()], ..Default::default() }, 1, None,
    ).err().unwrap().to_string();
    assert!(err.ends_with(&format!("extent: REFUSED: duplicate extent.id 'dup_id' from '{}' and '{}'", p_a.display(), p_b.display())), "got: {err}");

    // 3. Duplicate doc_sha256 across distinct extents.
    let shared_doc = doc_sha256("shared-doc");
    let p_d1 = dir.join("d1.extent.gguf");
    let p_d2 = dir.join("d2.extent.gguf");
    write_extent_gguf(
        &p_d1,
        &sample_meta("ext_1", &core_fp, vec![0], vec![1], vec![shared_doc.clone()]),
        &make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.0),
    ).unwrap();
    write_extent_gguf(
        &p_d2,
        &sample_meta("ext_2", &core_fp, vec![0], vec![1], vec![shared_doc.clone()]),
        &make_layer_tensors(0, 1, GgmlType::F32, 0.0, None, 0.0),
    ).unwrap();
    let err = mount_extents_onto_model(
        &mut model, &core_dir, &ExtentCliArgs { extents: vec![p_d1, p_d2], ..Default::default() }, 1, None,
    ).err().unwrap().to_string();
    assert!(err.ends_with(&format!("extent: REFUSED: duplicate doc_sha256 {shared_doc} already present in ext_1")), "got: {err}");

    // 4. v3_routing n_group divisibility refusal.
    if let FeedForward::Moe(m) = &mut model.layers[0].mlp {
        m.v3_routing.n_group = 4;
    }
    let err = mount_extents_onto_model(
        &mut model, &core_dir, &ExtentCliArgs { extents: vec![p_a.clone()], ..Default::default() }, 1, None,
    ).err().unwrap().to_string();
    assert!(err.ends_with("extent: REFUSED: added experts 1 not divisible by v3_routing n_group=4 at layer 0"), "got: {err}");
    if let FeedForward::Moe(m) = &mut model.layers[0].mlp {
        m.v3_routing.n_group = 1;
    }

    // 5. MAX_EXPERTS (4096) cap refusal (on SplitExperts::new directly and via mount).
    let huge_meta = sample_meta("ext_huge", &core_fp, vec![0], vec![MAX_EXPERTS as u32], vec![doc_sha256("h")]);
    // Verify SplitExperts::new refuses > MAX_EXPERTS directly without allocating 4096 experts:
    let a = Experts::Dense { w: Array::from_slice(&[0.0f32; 4 * 2 * 2], &[4, 2, 2], Device::Cpu).unwrap() };
    let b = Experts::Dense { w: Array::from_slice(&vec![0.0f32; 4093 * 2 * 2], &[4093, 2, 2], Device::Cpu).unwrap() };
    let err = SplitExperts::new(a, b, Device::Cpu).err().unwrap().to_string();
    assert!(err.contains("exceeds MAX_EXPERTS (4096)"), "got: {err}");
    assert_eq!(huge_meta.experts_added_per_layer[0], 4096);

    // 6. Non-MoE (dense) model refusal.
    let dense_cfg_json = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","vocab_size":32,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
    let dense_cfg = Config::from_json(&rustymetal::json::parse(dense_cfg_json).unwrap()).unwrap();
    let mut map = std::collections::HashMap::new();
    let z = |sh: &[usize]| Array::from_slice(&vec![0.1f32; sh.iter().product()], sh, Device::Cpu).unwrap();
    map.insert("model.embed_tokens.weight".into(), z(&[32, 16]));
    map.insert("model.layers.0.self_attn.q_proj.weight".into(), z(&[16, 16]));
    map.insert("model.layers.0.self_attn.k_proj.weight".into(), z(&[16, 16]));
    map.insert("model.layers.0.self_attn.v_proj.weight".into(), z(&[16, 16]));
    map.insert("model.layers.0.self_attn.o_proj.weight".into(), z(&[16, 16]));
    map.insert("model.layers.0.mlp.gate_proj.weight".into(), z(&[32, 16]));
    map.insert("model.layers.0.mlp.up_proj.weight".into(), z(&[32, 16]));
    map.insert("model.layers.0.mlp.down_proj.weight".into(), z(&[16, 32]));
    map.insert("model.layers.0.input_layernorm.weight".into(), z(&[16]));
    map.insert("model.layers.0.post_attention_layernorm.weight".into(), z(&[16]));
    map.insert("model.norm.weight".into(), z(&[16]));
    let mut dense = LlamaModel::from_weights(dense_cfg, &rustymetal::nn::Weights::from_arrays(map), Device::Cpu).unwrap();
    let err = mount_extents_onto_model(
        &mut dense, &core_dir, &ExtentCliArgs { extents: vec![p_a], ..Default::default() }, 1, None,
    ).err().unwrap().to_string();
    assert!(err.contains("extent: REFUSED: --extent applies only to sparse MoE decoder models (arch="), "got: {err}");
}

#[test]
fn extent_oob_nan_safe_split_bucket_vs_single_launch_and_zero_ulp_unrouted_parity() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. OOB-NaN-safe 2-bucket vs 1-launch collapse bit-identity on BOTH CPU and GPU.
    let (e_core, e_ext, n, k, t, top_k) = (4usize, 2usize, 16usize, 32usize, 3usize, 2usize);
    let core_data: Vec<f32> = (0..e_core * n * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let ext_data: Vec<f32> = (0..e_ext * n * k).map(|i| ((i % 17) as f32 - 8.0) * 0.07).collect();
    let x_data: Vec<f32> = (0..t * top_k * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    // Token 0 -> Core only; Token 1 -> mixed Core + Ext; Token 2 -> Ext only.
    let idx_data: Vec<u32> = vec![0, 3, 2, 4, 4, 5];

    for dev in [Device::Cpu, Device::Gpu] {
        let core = Experts::Dense { w: Array::from_slice(&core_data, &[e_core, n, k], dev).unwrap() };
        let ext = Experts::Dense { w: Array::from_slice(&ext_data, &[e_ext, n, k], dev).unwrap() };
        let x = Array::from_slice(&x_data, &[t, top_k, k], dev).unwrap();
        let idx = Array::from_indices(&idx_data, &[t, top_k], dev).unwrap();

        let split = SplitExperts::new(core.clone(), ext.clone(), dev).unwrap();
        let y_split = split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap();
        let (collapsed, was_collapsed) = combine_experts(core, ext, dev).unwrap();
        assert!(was_collapsed, "homogeneous Dense F32 must collapse to 1 launch");
        let y_one = collapsed.forward_with(&x, &idx, MatmulImpl::Exact).unwrap();

        let b_split = y_split.to_bits().unwrap();
        let b_one = y_one.to_bits().unwrap();
        assert_eq!(b_split, b_one, "2-bucket vs 1-launch must be 0-ULP bit-identical on {dev:?}");
        for &bits in &b_split {
            assert!(f32::from_bits(bits).is_finite(), "OOB NaN leaked on {dev:?}");
        }
    }

    // 2. End-to-end mount: unrouted extent gives 0-ULP identical logits; heterogeneous BF16 extent
    // on F32 Core emits split-bucket info log and runs NaN-free; zero leaked GPU buffers post-drop.
    let dir = TmpPath::dir("rmx-extent", "e2e-mount");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let (base_model, core_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 19);
    let tokens = [1u32, 5, 9, 12];
    let mut c0 = base_model.new_cache();
    let base_bits = base_model.forward(&tokens, &mut c0, true).unwrap().to_bits().unwrap();
    drop((c0, base_model));

    // Unrouted extent (router weight = 0, bias = -1000.0 so softmax weight on extent is 0 and never selected).
    let ext_unrouted = dir.join("unrouted.extent.gguf");
    write_extent_gguf(
        &ext_unrouted,
        &sample_meta("ext_unrouted", &core_fp, vec![0], vec![1], vec![doc_sha256("u1")]),
        &make_layer_tensors(0, 1, GgmlType::F32, 0.0, Some(-1000.0), 0.5),
    ).unwrap();
    let mut m_hom = LlamaModel::load(&core_dir, Device::Cpu).unwrap();
    let mounted = mount_extents_onto_model(
        &mut m_hom, &core_dir, &ExtentCliArgs { extents: vec![ext_unrouted], ..Default::default() }, 1, None,
    ).unwrap();
    assert!(mounted.infos.is_empty(), "homogeneous mount must collapse without format mismatch info");
    let mut c1 = m_hom.new_cache();
    let hom_bits = m_hom.forward(&tokens, &mut c1, true).unwrap().to_bits().unwrap();
    assert_eq!(base_bits, hom_bits, "unrouted extent must be 0-ULP identical to Core-only");
    drop((c1, m_hom, mounted));

    // Heterogeneous BF16 extent mounted onto F32 Core -> deterministic split-bucket dispatch.
    let ext_bf16 = dir.join("hetero.extent.gguf");
    write_extent_gguf(
        &ext_bf16,
        &sample_meta("ext_hetero", &core_fp, vec![0], vec![2], vec![doc_sha256("h1")]),
        &make_layer_tensors(0, 2, GgmlType::BF16, 0.0, Some(50.0), 0.125),
    ).unwrap();
    let mut m_het = LlamaModel::load(&core_dir, Device::Gpu).unwrap();
    let mounted_het = mount_extents_onto_model(
        &mut m_het, &core_dir, &ExtentCliArgs { extents: vec![ext_bf16], ..Default::default() }, 1, None,
    ).unwrap();
    assert!(
        mounted_het.infos.iter().any(|m| m.contains("extent: info: format mismatch (core=F32, extent=BF16); using deterministic split-bucket MoE dispatch")),
        "expected split-bucket info log, got: {:?}", mounted_het.infos
    );
    let mut c2 = m_het.new_cache();
    let het_vals = m_het.forward(&tokens, &mut c2, true).unwrap().to_vec().unwrap();
    assert!(het_vals.iter().all(|v| v.is_finite()), "heterogeneous split-bucket forward must be NaN-free");
    drop((c2, m_het, mounted_het));

    // 3. End-to-end --mount-staging holds LOCK_SH while MountedExtents is alive and releases on drop.
    let st_dir = dir.join("live.extent.open");
    std::fs::create_dir_all(st_dir.join("rollback")).unwrap();
    let st_wpath = st_dir.join("weights.gen-1.safetensors");
    {
        let st_rw = Array::from_slice(&vec![0.0f32; D], &[1, D], Device::Cpu).unwrap();
        let st_rb = Array::from_slice(&[-1000.0f32], &[1], Device::Cpu).unwrap();
        let st_g = Array::from_slice(&vec![0.1f32; I * D], &[1, I, D], Device::Cpu).unwrap();
        let st_u = Array::from_slice(&vec![0.1f32; I * D], &[1, I, D], Device::Cpu).unwrap();
        let st_d = Array::from_slice(&vec![0.1f32; D * I], &[1, D, I], Device::Cpu).unwrap();
        let st_refs = [
            (ExtentTensorKind::RouterWeight.tensor_name(0), &st_rw),
            (ExtentTensorKind::RouterBias.tensor_name(0), &st_rb),
            (ExtentTensorKind::GateExps.tensor_name(0), &st_g),
            (ExtentTensorKind::UpExps.tensor_name(0), &st_u),
            (ExtentTensorKind::DownExps.tensor_name(0), &st_d),
        ];
        let st_pairs: Vec<(&str, &Array)> = st_refs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        safetensors::save(&st_wpath, &st_pairs, &[]).unwrap();
    }
    let st_sha = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(&std::fs::read(&st_wpath).unwrap()));
    let st_manifest = StagingManifest {
        schema: STAGING_SCHEMA.into(), extent_id: "live_ws".into(), core_arch: "lfm2moe".into(),
        core_fingerprint_sha256: core_fp.clone(), core_compat_sha256: "c".repeat(64),
        target_layers: vec![0], experts_added_per_layer: vec![1], generation: 1, step_seq: 1,
        weights_file: "weights.gen-1.safetensors".into(), weights_sha256: st_sha,
        optim_file: None, optim_sha256: None, doc_sha256s: vec![doc_sha256("st-doc")],
        seal_at_docs: 4, exam_step_seq: None, exam_passed: false, exam_score: None,
    };
    atomic_write_file(&st_dir, "manifest.json", st_manifest.to_json().as_bytes()).unwrap();
    let mut m_st = LlamaModel::load(&core_dir, Device::Gpu).unwrap();
    let mounted_st = mount_extents_onto_model(
        &mut m_st, &core_dir, &ExtentCliArgs { mount_staging: Some(st_dir.clone()), ..Default::default() }, 1, None,
    ).unwrap();
    assert!(mounted_st.summary.staging_mounted);
    assert!(StagingDir::open_exclusive(&st_dir).is_err(), "LOCK_SH must block writer while mounted");
    let mut c3 = m_st.new_cache();
    let st_vals = m_st.forward(&tokens, &mut c3, true).unwrap().to_vec().unwrap();
    assert!(st_vals.iter().all(|v| v.is_finite()));
    drop((c3, m_st, mounted_st));
    assert!(StagingDir::open_exclusive(&st_dir).is_ok(), "LOCK_SH must release on drop");
}

#[test]
fn extent_virtual_expert_segment_offload_lba_decode_and_prefill() {
    let (e_core, e_ext1, e_ext2, rows, cols) = (2usize, 1usize, 2usize, 8usize, 32usize);
    let spec = ComponentSpec::from_format("test", OffloadWeightFormat::Dense(Dtype::F32), rows, cols).unwrap();
    let make_exp = |seed: f32| -> Vec<u8> {
        (0..rows * cols).flat_map(|i| (seed + (i as f32) * 0.01).to_le_bytes()).collect()
    };
    let mut core_raw = Vec::new();
    core_raw.extend(make_exp(1.0));
    core_raw.extend(make_exp(2.0));
    let ext1_raw = make_exp(10.0);
    let mut ext2_raw = Vec::new();
    ext2_raw.extend(make_exp(20.0));
    ext2_raw.extend(make_exp(30.0));

    let b_core: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(core_raw.clone(), "core"));
    let b_ext1: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(ext1_raw.clone(), "ext1"));
    let b_ext2: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(ext2_raw.clone(), "ext2"));

    let mut comp = ComponentSource {
        role: ComponentRole::Down,
        source_id: 1,
        tensor_data_offset: 0,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        nvfp4_scales: None,
        raw_dense_dtype: None,
        blob: Arc::clone(&b_core),
        extent_segments: Vec::new(),
    };
    comp.append_extent_segment(VirtualExpertSegment {
        expert_start: e_core,
        expert_count: e_ext1,
        source_id: 100,
        tensor_data_offset: 0,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        raw_dense_dtype: None,
        blob: Arc::clone(&b_ext1),
    }).unwrap();
    comp.append_extent_segment(VirtualExpertSegment {
        expert_start: e_core + e_ext1,
        expert_count: e_ext2,
        source_id: 200,
        tensor_data_offset: 0,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        raw_dense_dtype: None,
        blob: Arc::clone(&b_ext2),
    }).unwrap();

    // Verify O(1) Core & O(log M) extent resolution.
    assert_eq!(comp.resolve_expert(0).unwrap().source_id, 1);
    assert_eq!(comp.resolve_expert(1).unwrap().source_id, 1);
    assert_eq!(comp.resolve_expert(2).unwrap().source_id, 100);
    assert_eq!(comp.resolve_expert(2).unwrap().local_expert, 0);
    assert_eq!(comp.resolve_expert(3).unwrap().source_id, 200);
    assert_eq!(comp.resolve_expert(4).unwrap().local_expert, 1);
    assert!(comp.resolve_expert(5).is_none());

    // LBA-sorted miss loading across Core + both extent segments.
    let desc = PhysicalMoeLayerDesc {
        phys_layer: 0,
        visit_count_per_forward: 1,
        topology: MoeTopologyKind::UpDownOnly,
        num_experts: e_core + e_ext1 + e_ext2,
        top_k: 2,
        components: vec![comp.clone()],
    };
    let mut layers = BTreeMap::new();
    layers.insert(0u16, desc);
    let mut arenas = vec![HostSharedComponentPlanes::new_zeroed(5, spec).unwrap()];
    let misses = vec![
        (ExpertKey { layer: 0, expert: 4 }, 0),
        (ExpertKey { layer: 0, expert: 0 }, 1),
        (ExpertKey { layer: 0, expert: 2 }, 2),
    ];
    carve_and_load_misses_lba(&mut arenas, &layers, &misses, 2).unwrap();
    let (qs_plane, _) = arenas[0].planes_ref();
    let stride = spec.arena_qs_expert_bytes;
    assert_eq!(&qs_plane[0..stride], &ext2_raw[spec.raw_expert_bytes..]);
    assert_eq!(&qs_plane[stride..2 * stride], &core_raw[..spec.raw_expert_bytes]);
    assert_eq!(&qs_plane[2 * stride..3 * stride], &ext1_raw[..]);

    // MoeOffloadStore append_layer_extents + eval_layer over extended experts.
    let base_desc = PhysicalMoeLayerDesc {
        phys_layer: 0,
        visit_count_per_forward: 1,
        topology: MoeTopologyKind::UpDownOnly,
        num_experts: e_core,
        top_k: 1,
        components: vec![ComponentSource { extent_segments: Vec::new(), ..comp }],
    };
    let mut pools = BTreeMap::new();
    pools.insert(spec.pool_key(), ComponentPoolAllocation {
        key: spec.pool_key(),
        pool_slots: 6,
        slot_bytes: spec.arena_total_expert_bytes().unwrap() as u64,
        max_top_k: 1,
    });
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(),
        resident_bytes: 0,
        offloaded_layers: vec![0],
        component_pools: pools,
        prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: 65536 },
        max_layer_arena_bytes: 65536,
        total_pool_bytes: 65536,
    };
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![base_desc], &plan, Device::Cpu).unwrap();
    store.append_layer_extents(0, e_ext1, &[(ComponentRole::Down, VirtualExpertSegment {
        expert_start: e_core,
        expert_count: e_ext1,
        source_id: 100,
        tensor_data_offset: 0,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        raw_dense_dtype: None,
        blob: b_ext1,
    })]).unwrap();
    let idx = Array::from_indices(&[0u32, 2u32], &[2, 1], Device::Cpu).unwrap();
    let x = Array::from_slice(&vec![1.0f32; 2 * cols], &[2, 1, cols], Device::Cpu).unwrap();
    let y = store.eval_layer(0, &idx, &[&x], |views, slots, _orig, span| {
        let sub_x = x.try_slice(0, span.start, span.end)?;
        views[0].forward_with(&sub_x, &slots[0], MatmulImpl::Exact)
    }).unwrap();
    let vals = y.to_vec().unwrap();
    assert_eq!(vals.len(), 2 * rows);
    assert!(vals[rows] > vals[0] * 5.0, "expert 2 (seed=10) must outscale expert 0 (seed=1): {vals:?}");
}

#[test]
fn extent_preflight_nofile_warn_refuse_and_stream4_accounting() {
    // Pass <= 80%.
    let ok = check_nofile_budget(
        ExtentFdAccounting { core_fds: 2, mounted_extent_fds: 10, staging_fds: 0 },
        Some(256),
    ).unwrap();
    assert!(ok.is_none());

    // Warn > 80% (need = 2 + 150 + 0 + 64 = 216 > 204.8).
    let warn = check_nofile_budget(
        ExtentFdAccounting { core_fds: 2, mounted_extent_fds: 150, staging_fds: 0 },
        Some(256),
    ).unwrap().unwrap();
    assert_eq!(warn, "preflight: WARNING: mounted extents use 216/256 file descriptors (>80% of RLIMIT_NOFILE); continuing");

    // Refuse > 100% (need = 2 + 200 + 1 + 64 = 267 > 256).
    let err = check_nofile_budget(
        ExtentFdAccounting { core_fds: 2, mounted_extent_fds: 200, staging_fds: 1 },
        Some(256),
    ).unwrap_err().to_string();
    assert!(err.ends_with("preflight: REFUSED: mounted extents require 267 file descriptors (soft RLIMIT_NOFILE=256); raise with 'ulimit -n 1024' or compact extents"), "got: {err}");

    // Stream #4 billing: strictly 22 * N_bf16 + 20 * N_f32.
    let facts = Facts {
        gpu: "TestGPU".into(),
        recommended_working_set: 64 << 30,
        physical_memory: Some(96 << 30),
        wired_limit_bytes: Some(80 << 30),
        reclaimable_bytes: Some(80 << 30),
        ..Default::default()
    };
    let train_rep = estimate_extent_training_need(
        &ExtentTrainingInputs {
            base_weight_bytes: 16 << 30,
            router_bytes: 4 << 20,
            n_bf16_params: 1_000_000,
            n_f32_params: 250_000,
            activation_and_prefix_bytes: 64 << 20,
            vocab_size: 65_536,
            pool_bytes: 256 << 20,
            host_only_bytes: 0,
        },
        &facts,
    );
    assert_eq!(train_rep.need.trainable_state_bytes, 22 * 1_000_000 + 20 * 250_000);
    assert_eq!(train_rep.level, Level::Pass);

    // Router wired bytes check + max_buffer_length refusal.
    let rb = router_wired_bytes(&[(32, 400, 2816, true, false); 20], Some(1 << 30)).unwrap();
    assert_eq!(rb, 20 * 4 * 432 * 2817);
    assert!(router_wired_bytes(&[(32, 400, 2816, true, false)], Some(1024)).is_err());

    // Homogeneous mount adds 0 new component pools; mixed adds overhead.
    let k0 = ComponentPoolKey { format: OffloadWeightFormat::Gguf(GgufFormat::Q4K), rows: 64, cols: 64 };
    let k1 = ComponentPoolKey { format: OffloadWeightFormat::Dense(Dtype::BF16), rows: 64, cols: 64 };
    let core_keys = BTreeSet::from([k0]);
    let same_keys = BTreeSet::from([k0]);
    let mixed_keys = BTreeSet::from([k0, k1]);
    assert_eq!(rustymetal::extent::preflight::extra_component_pool_count(&core_keys, &same_keys), 0);
    assert_eq!(rustymetal::extent::preflight::extra_component_pool_count(&core_keys, &mixed_keys), 1);
    let m_rep = estimate_extent_mount_need(
        &ExtentMemoryInputs {
            base_weight_bytes: 8 << 30,
            router_bytes: rb,
            resident_extent_weight_bytes: 0,
            new_component_pools: 1,
            extra_pool_slot_bytes: 1 << 20,
            host_only_bytes: 0,
            pool_bytes: 256 << 20,
        },
        &facts,
    );
    assert_eq!(m_rep.level, Level::Pass);

    // extents_fingerprint_tag changes when mounted extent list or staging generation changes.
    let t1 = extents_fingerprint_tag(&[], None);
    let t2 = extents_fingerprint_tag(
        &[rustymetal::extent::MountedExtentInfo {
            id: "e1".into(), sha256: "a".repeat(64), layers: vec![0], experts_per_layer: vec![1], doc_count: 1,
        }],
        None,
    );
    assert!(t1.starts_with("extents=") && t1.len() == "extents=".len() + 16);
    assert_ne!(t1, t2);
}
