use super::arch_caps_parity::write_header_only_gguf;
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{Arch, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::TensorSpec;
use rustymetal::moe_store::{
    ComponentRole, ComponentSource, ComponentSpec, MoeOffloadStore, MoeTopologyKind, PartitionedMoePlan,
    PhysicalMoeLayerDesc, PrefillStagingMode, attach_model_lookahead,
};
use rustymetal::nn::{Config, FeedForward, KvCacheKind, Linear};
use rustymetal::offload::{OffloadOptions, OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::{Array, Device, Dtype, Error};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

fn tensor(name: &str, dims: &[usize], ty: GgmlType) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        dims: dims.to_vec(),
        ty,
    }
}

fn moe_metadata() -> Vec<(String, Value)> {
    [
        ("block_count", 1),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 32),
    ]
    .into_iter()
    .map(|(k, v)| (format!("qwen3moe.{k}"), Value::U32(v)))
    .collect()
}

fn expert_tensors() -> Vec<TensorSpec> {
    vec![
        tensor("blk.0.ffn_gate_exps.weight", &[64, 32, 4], GgmlType::F32),
        tensor("blk.0.ffn_up_exps.weight", &[64, 32, 4], GgmlType::F32),
        tensor("blk.0.ffn_down_exps.weight", &[32, 64, 4], GgmlType::F32),
    ]
}

#[test]
fn moe_scan_reports_unsupported_planes_and_indexes_only_complete_triples() {
    let path = TmpPath::new("rmx_arch_boundaries", "moe.gguf");
    let load = |pin| {
        Gguf::open(&path, Device::Cpu)
            .unwrap()
            .load_model_with_offload(
                GgufLoadOptions::default(),
                &OffloadOptions {
                    pin_moe_layers: vec![pin],
                    ..Default::default()
                },
            )
            .err()
            .expect("incomplete fixture must fail before base weight loading")
    };
    let gate = "blk.0.ffn_gate_exps.weight";
    let up = "blk.0.ffn_up_exps.weight";
    for (name, ty, dims, reject) in [
        (gate, GgmlType::I8, &[64, 32, 4][..], "cannot stream"),
        (
            up,
            GgmlType::F32,
            &[64, 32, 3][..],
            "unknown pinned MoE layer 0 (valid: [])",
        ),
        (
            "blk.0.ffn_gate_up_exps.weight",
            GgmlType::F32,
            &[64, 63, 4][..],
            "unknown pinned MoE layer 0 (valid: [])",
        ),
    ] {
        let mut specs = expert_tensors();
        specs.retain(|t| t.name != name);
        specs.push(tensor(name, dims, ty));
        write_header_only_gguf(&path, "qwen3moe", moe_metadata(), specs);
        let err = load(0);
        if ty == GgmlType::I8 {
            assert!(
                matches!(&err, Error::Unsupported(msg) if msg.contains(reject) && msg.contains(name)),
                "{err:?}"
            );
        } else {
            assert!(
                matches!(&err, Error::InvalidArgument(msg) if msg.contains(reject)),
                "{err:?}"
            );
        }
    }

    write_header_only_gguf(&path, "qwen3moe", moe_metadata(), expert_tensors());
    let err = load(1);
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg.contains("unknown pinned MoE layer 1 (valid: [0])")),
        "{err:?}"
    );
}

fn write_moe_model(path: &Path) {
    let mut specs = expert_tensors();
    for (name, dims) in [
        ("output_norm.weight", &[64][..]),
        ("blk.0.attn_norm.weight", &[64][..]),
        ("blk.0.attn_q.weight", &[64, 64][..]),
        ("blk.0.attn_k.weight", &[64, 32][..]),
        ("blk.0.attn_v.weight", &[64, 32][..]),
        ("blk.0.attn_output.weight", &[64, 64][..]),
        ("blk.0.attn_q_norm.weight", &[16][..]),
        ("blk.0.attn_k_norm.weight", &[16][..]),
        ("blk.0.ffn_norm.weight", &[64][..]),
        ("blk.0.ffn_gate_inp.weight", &[64, 4][..]),
    ] {
        specs.push(tensor(name, dims, GgmlType::F32));
    }
    write_header_only_gguf(path, "qwen3moe", moe_metadata(), specs);
}

#[test]
fn lookahead_rejects_noncontiguous_router_before_attaching_resident_control() {
    let dir = TmpPath::dir("rmx_arch_boundaries", "lookahead");
    let path = dir.join("moe.gguf");
    write_moe_model(&path);
    let mut model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();

    // Three complete packed expert components. Only attachment is exercised, so no decode
    // pools or a disk schedule are needed for this admission fixture.
    let raw = dir.join("experts.bin");
    let component_bytes = 4 * 32 * 64 * size_of::<f32>();
    fs::write(&raw, vec![0u8; 3 * component_bytes]).unwrap();
    let blob: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&raw, 0, u64::MAX).unwrap());
    let components = [
        (ComponentRole::Gate, 32, 64),
        (ComponentRole::Up, 32, 64),
        (ComponentRole::Down, 64, 32),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (role, rows, cols))| {
        let spec = ComponentSpec::from_format("fixture", OffloadWeightFormat::Dense(Dtype::F32), rows, cols).unwrap();
        ComponentSource {
            role,
            spec,
            blob: Arc::clone(&blob),
            source_id: 0,
            tensor_data_offset: (i * component_bytes) as u64,
            expert_file_stride_bytes: spec.raw_expert_bytes,
            expert_inner_offset_bytes: 0,
            nvfp4_scales: None,
            raw_dense_dtype: None,
            extent_segments: Vec::new(),
        }
    })
    .collect();
    let layers = vec![PhysicalMoeLayerDesc {
        phys_layer: 0,
        visit_count_per_forward: 1,
        topology: MoeTopologyKind::SplitGateUpDown,
        num_experts: 4,
        top_k: 2,
        components,
    }];
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(),
        resident_bytes: 0,
        offloaded_layers: vec![0],
        component_pools: BTreeMap::new(),
        max_layer_arena_bytes: 0,
        prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: 0 },
        total_pool_bytes: 0,
    };
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, layers, &plan, Device::Cpu).unwrap();
    assert!(store.is_layer_offloaded(0));

    let noncontiguous = Array::from_slice(&[0.25; 64 * 4], &[64, 4], Device::Cpu)
        .unwrap()
        .transpose(&[1, 0]);
    assert_eq!(noncontiguous.shape(), &[4, 64]);
    assert!(!noncontiguous.is_row_major());
    let FeedForward::Moe(moe) = &mut model.layers[0].mlp else {
        panic!("expected MoE router")
    };
    let original = std::mem::replace(
        &mut moe.router,
        Linear::Dense {
            w: noncontiguous,
            bias: None,
        },
    );

    attach_model_lookahead(&store, &model);
    assert!(store.lookahead_stats().is_none());
    let FeedForward::Moe(moe) = &mut model.layers[0].mlp else {
        panic!("expected MoE router")
    };
    moe.router = original;

    attach_model_lookahead(&store, &model);
    let enabled = std::env::var("RX_MOE_LOOKAHEAD").ok().as_deref() != Some("0");
    assert_eq!(store.lookahead_stats().is_some(), enabled);
    assert!(
        store.directory_snapshot().is_empty(),
        "attachment cannot populate decode pools"
    );
}

fn dsa_metadata(arch: &str) -> Vec<(String, Value)> {
    [
        ("attention.kv_lora_rank", 32),
        ("attention.q_lora_rank", 32),
        ("attention.key_length_mla", 32),
        ("attention.value_length_mla", 16),
        ("rope.dimension_count", 16),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 32),
        ("attention.index_head_count", 4),
        ("attention.index_head_dim", 32),
    ]
    .into_iter()
    .map(|(k, v)| (format!("{arch}.{k}"), Value::U32(v)))
    .collect()
}

fn indexer(block: usize, heads: usize, dim: usize) -> Vec<TensorSpec> {
    [
        ("indexer_q.weight", vec![64, heads * dim]),
        ("indexer_k.weight", vec![64, dim]),
        ("indexer_weights.weight", vec![64, heads]),
    ]
    .into_iter()
    .map(|(name, dims)| tensor(&format!("blk.{block}.{name}"), &dims, GgmlType::F32))
    .collect()
}

#[test]
fn deepseek_dsa_requires_consistent_metadata_and_tensor_geometry() {
    let path = TmpPath::new("rmx_arch_boundaries", "deepseek.gguf");
    let load = |tensors| {
        write_header_only_gguf(&path, "deepseek2", dsa_metadata("deepseek2"), tensors);
        Gguf::open(&path, Device::Cpu).unwrap().model_config()
    };
    let mut spans = indexer(0, 4, 32);
    spans.extend(indexer(1, 2, 32));
    let mut wrong_norm = indexer(0, 4, 32);
    wrong_norm.push(tensor("blk.0.indexer_k_norm.bias", &[16], GgmlType::F32));
    for (tensors, diagnostic) in [
        (spans, "conflicts with earlier block"),
        (wrong_norm, "indexer_k_norm.bias shape"),
        (indexer(0, 2, 32), "index_head_count 4 disagrees"),
        (indexer(0, 4, 16), "index_head_dim 32 disagrees"),
    ] {
        let err = load(tensors).expect_err("inconsistent indexer must be refused");
        assert!(
            matches!(&err, Error::Format(msg) if msg.contains(diagnostic)),
            "{err:?}"
        );
    }

    let config = load(indexer(0, 4, 32)).unwrap();
    assert_eq!(config.arch, Arch::Glm5Next);
    let dsa = config.glm5.unwrap();
    assert_eq!((dsa.index_num_heads, dsa.index_head_dim, dsa.index_kpool), (4, 32, 1));
    assert_eq!(
        rustymetal::nn::ArchId::Glm5.base_caps().kv.cache_kind,
        KvCacheKind::HybridMlaRecurrent
    );
}

#[test]
fn glm5_dsa_indexer_refuses_invalid_rope_topk_and_hadamard_metadata() {
    let path = TmpPath::new("rmx_arch_boundaries", "glm5.gguf");
    let arch = "glm_moe_dsa";
    for (key, value, invalid_argument, diagnostic) in [
        ("attention.index_topk", Value::U32(0), false, "invalid DSA indexer dims"),
        (
            "attention.index_rope_dim",
            Value::U32(33),
            true,
            "invalid DSA indexer rope_dim=33",
        ),
        (
            "attention.index_k_norm_eps",
            Value::F32(0.0),
            false,
            "attention.index_k_norm_eps must be > 0",
        ),
        (
            "attention.index_head_dim",
            Value::U32(48),
            true,
            "for Hadamard transform (must be power of 2)",
        ),
    ] {
        let key = format!("{arch}.{key}");
        let mut metadata = dsa_metadata(arch);
        metadata.retain(|(k, _)| k != &key);
        metadata.push((key, value));
        metadata.push((format!("{arch}.attention.index_hadamard"), Value::Bool(true)));
        write_header_only_gguf(&path, arch, metadata, vec![]);
        let err = Gguf::open(&path, Device::Cpu)
            .unwrap()
            .model_config()
            .expect_err("bad DSA config accepted");
        let matches = match &err {
            Error::InvalidArgument(msg) if invalid_argument => msg.contains(diagnostic),
            Error::Format(msg) if !invalid_argument => msg.contains(diagnostic),
            _ => false,
        };
        assert!(matches, "expected {diagnostic:?}, got {err:?}");
    }
}

#[test]
fn qwen3_next_metadata_cannot_enter_the_supported_hybrid_cache_path() {
    let config = rustymetal::json::parse(
        r#"{"model_type":"qwen3_next","hidden_size":64,"num_hidden_layers":2,
            "num_attention_heads":1,"num_key_value_heads":1,"head_dim":64,
            "intermediate_size":128,"vocab_size":64,
            "rope_theta":10000.0,"partial_rotary_factor":0.5,"rms_norm_eps":0.000001,
            "linear_conv_kernel_dim":4,"linear_key_head_dim":16,"linear_value_head_dim":16,
            "linear_num_key_heads":1,"linear_num_value_heads":1,
            "layer_types":["linear_attention","full_attention"]}"#,
    )
    .unwrap();
    let err = Config::from_json(&config).expect_err("unsupported Qwen3-Next metadata was accepted");
    assert!(
        matches!(&err, Error::Unsupported(msg) if msg.contains("qwen3_next hybrid linear attention is not supported")),
        "{err:?}"
    );
}
