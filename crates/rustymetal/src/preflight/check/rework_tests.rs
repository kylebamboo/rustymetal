#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Targeted rework regression tests for `cuda-check-s1-header-diagnostics-and-sm-caps`:
//! - Gemma 4 donor `K == V` tensor evidence vs `shared_kv_layers` & heterogeneous per-layer KV heads
//! - Legacy TQ4 (`tq-k8v4`, `tq4`) boundary Q8 protection parity vs runtime `kvcache::estimate`
//! - Conservative `--kv-quant auto` on narrow/shared/indexed topologies
//! - Checked affine row sizing overflow guard (`dim = 1 << 61`, `u64::MAX - 63`)
//! - 3-D GGUF NVFP4 scale length refusal & HF ModelOpt NVFP4 / MLX FP4 / VLM `text_config` scales
//! - Real header-derived Qwen4 inline MTP auxiliary residency (without test override)
//! - Explicit Sushi root/loop shard pinned-root replacement between marker detection and config read
//! - Unidentified CUDA route (`route_kind: None`), CPU-safe hook, failing stderr sink, prefix dedup, MLA downgrade

use super::headers::{HeaderTestHooks, derive_loop_pack_root, inspect_model_headers};
use super::hook::{
    ModelLoadHookContext, diagnose_load_failure_with, emit_line_to, emit_on_downgrade_to,
    format_hook_line,
};
use super::kv::{
    CheckKvTopology, KvEvalInput, KvEvalOutcome, KvGroupKind, KvLayerGroup,
    checked_affine_row_bytes, checked_kv_residency_bytes, evaluate_kv,
};
use super::*;
use crate::filemap::weight_file_mappings_created;
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::kvcache::{KvCacheConfig, KvDims, KvQuant, KvUse, estimate as runtime_kv_estimate};
use crate::preflight::autotune::{KvQuantCap, ModelByteInventory};
use crate::safetensors::encode_raw_safetensors;
use crate::tmp_path::TmpPath;
use kernels::metal::host::probe::{
    CudaDriverModel, CudaProbeProps, CudaRouteKind, DeviceProbeProps,
};
use reference::dtype::Dtype;
use reference::kvcache::Quant;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

fn write_gguf(path: &Path, meta: &[(&str, Value)], tensors: &[(&str, GgmlType, &[usize], &[u8])]) {
    let owned_meta: Vec<(String, Value)> =
        meta.iter().map(|(k, v)| ((*k).to_string(), v.clone())).collect();
    let specs: Vec<TensorSpec> = tensors
        .iter()
        .map(|&(name, ty, dims, _)| TensorSpec { name: name.into(), ty, dims: dims.to_vec() })
        .collect();
    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &owned_meta, specs).unwrap();
    for &(_, _, _, data) in tensors {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
    std::fs::write(path, buf).unwrap();
}

fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> u64 {
    let bytes = encode_raw_safetensors(tensors, &[]).unwrap();
    let len = bytes.len() as u64;
    std::fs::write(path, bytes).unwrap();
    len
}

fn wddm_probe_with_total(total_mem_bytes: u64) -> DeviceProbeProps {
    DeviceProbeProps::Cuda(CudaProbeProps {
        sm_major: Some(12),
        sm_minor: Some(0),
        driver_version: Some(12080),
        ptx_version: Some((8, 7)),
        total_mem_bytes: Some(total_mem_bytes),
        driver_model: CudaDriverModel::WindowsWddm,
        route_kind: Some(CudaRouteKind::JitPtx),
        effective_target_verified: true,
        ..Default::default()
    })
}

fn linux_probe_with_total(total_mem_bytes: u64) -> DeviceProbeProps {
    DeviceProbeProps::Cuda(CudaProbeProps {
        sm_major: Some(12),
        sm_minor: Some(0),
        driver_version: Some(12080),
        ptx_version: Some((8, 7)),
        total_mem_bytes: Some(total_mem_bytes),
        driver_model: CudaDriverModel::Linux,
        route_kind: Some(CudaRouteKind::JitPtx),
        effective_target_verified: true,
        ..Default::default()
    })
}

/// Choose a Linux CUDA total VRAM such that `linux_cuda_usable_bytes(total) == target_usable`
/// when `target_usable >= 512 MiB` (clamped at 512 MiB reserve when `total <= 10 GiB`).
fn linux_total_for_usable(target_usable: u64) -> u64 {
    let total = target_usable + (512u64 << 20);
    assert_eq!(linux_cuda_usable_bytes(total), target_usable);
    total
}

#[test]
fn preflight_check_header_safety_gemma4_shared_v_donor_and_hetero_heads() {
    let dir = TmpPath::dir("rework-gemma4", "kv");

    // 1. Gemma 4 fixture matching `gguf/hf_synth/tests_guards.rs:242-295`:
    //    4 layers, shared_kv_layers = 2, head_count_kv = [2, 2, 0, 0], D = 8,
    //    pattern = [true (SWA), false (Global), true, false].
    let g4_meta = vec![
        ("general.architecture", Value::String("gemma4".into())),
        ("gemma4.embedding_length", Value::U32(16)),
        ("gemma4.block_count", Value::U32(4)),
        ("gemma4.attention.head_count", Value::U32(2)),
        ("gemma4.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![2, 2, 0, 0]))),
        ("gemma4.attention.key_length", Value::U32(8)),
        ("gemma4.attention.key_length_swa", Value::U32(8)),
        ("gemma4.attention.sliding_window", Value::U32(64)),
        (
            "gemma4.attention.sliding_window_pattern",
            Value::Array(ArrayValue::Bool(vec![true, false, true, false])),
        ),
        ("gemma4.attention.shared_kv_layers", Value::U32(2)),
    ];

    // Variant A: global donor blk.1 HAS blk.1.attn_v.weight -> independent K/V -> 4 * 16 KiB = 65,536 B @ ctx=256.
    let g4_indep = dir.join("g4-indep-v.gguf");
    write_gguf(
        &g4_indep,
        &g4_meta,
        &[
            ("token_embd.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
            ("blk.0.attn_k.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
            ("blk.0.attn_v.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
            ("blk.1.attn_k.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
            ("blk.1.attn_v.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
        ],
    );
    let insp_indep = inspect_model_headers(&g4_indep, None).unwrap();
    let req_256 = CheckRequest { ctx_tokens: Some(256), ..CheckRequest::for_cli(g4_indep.clone()) };
    let weights_indep = insp_indep.inventory.resident_weight_bytes;
    // Budget strictly between old undercount (49,152) and true total (65,536) + weights + scratch.
    let between_usable = weights_indep + SCRATCH_BYTES + 57_344;
    let total_vram = linux_total_for_usable(between_usable);
    let rep_indep = inspect_and_diagnose_with(&req_256, || linux_probe_with_total(total_vram), None);
    assert_eq!(rep_indep.memory.kv_bytes, Some(65_536));
    assert_eq!(rep_indep.memory.fit, FitStatus::Exceeds);

    // Variant B: global donor blk.1 omits attn_v.weight (has attn_k.weight) -> shared K=V -> 3 * 16 KiB = 49,152 B.
    let g4_keqv = dir.join("g4-keqv.gguf");
    write_gguf(
        &g4_keqv,
        &g4_meta,
        &[
            ("token_embd.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
            ("blk.0.attn_k.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
            ("blk.0.attn_v.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
            ("blk.1.attn_k.weight", GgmlType::F16, &[16, 16], &[0u8; 512]),
        ],
    );
    let req_keqv = CheckRequest { ctx_tokens: Some(256), ..CheckRequest::for_cli(g4_keqv.clone()) };
    let rep_keqv = inspect_and_diagnose_with(&req_keqv, || linux_probe_with_total(total_vram), None);
    assert_eq!(rep_keqv.memory.kv_bytes, Some(49_152));
    assert_eq!(rep_keqv.memory.fit, FitStatus::Fits);

    // Variant C: missing both attn_k and attn_v on global donor -> layout_unknown -> W_KV_ESTIMATE_UNAVAILABLE.
    let g4_missing = dir.join("g4-no-kv-tensors.gguf");
    write_gguf(
        &g4_missing,
        &g4_meta,
        &[("token_embd.weight", GgmlType::F16, &[16, 4], &[0u8; 128])],
    );
    let rep_missing = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(256), ..CheckRequest::for_cli(g4_missing) },
        || linux_probe_with_total(total_vram),
        None,
    );
    assert_eq!(rep_missing.memory.kv_bytes, None);
    assert!(rep_missing.diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE"));

    // 2. Heterogeneous per-layer KV head counts: 2 global layers with [2, 8] heads, D = 64, ctx = 4096.
    //    True total = (2 + 8) * 2 sides * 4096 * 64 * 2 B = 10,485,760 B (old min-head bug gave 4,194,304 B).
    let hetero_p = dir.join("hetero-kv.gguf");
    let hetero_meta = vec![
        ("general.architecture", Value::String("gemma4".into())),
        ("gemma4.embedding_length", Value::U32(512)),
        ("gemma4.block_count", Value::U32(2)),
        ("gemma4.attention.head_count", Value::U32(8)),
        ("gemma4.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![2, 8]))),
        ("gemma4.attention.key_length", Value::U32(64)),
        ("gemma4.attention.value_length", Value::U32(64)),
        ("gemma4.attention.sliding_window", Value::U32(0)),
        ("gemma4.attention.sliding_window_pattern", Value::U32(1)),
        ("gemma4.attention.shared_kv_layers", Value::U32(0)),
    ];
    write_gguf(
        &hetero_p,
        &hetero_meta,
        &[
            ("token_embd.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
            ("blk.0.attn_k.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
            ("blk.0.attn_v.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
            ("blk.1.attn_k.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
            ("blk.1.attn_v.weight", GgmlType::F16, &[16, 4], &[0u8; 128]),
        ],
    );
    let hetero_insp = inspect_model_headers(&hetero_p, None).unwrap();
    let hetero_between = hetero_insp.inventory.resident_weight_bytes + SCRATCH_BYTES + 6_000_000;
    let hetero_total_vram = linux_total_for_usable(hetero_between);
    let hetero_rep = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(4096), ..CheckRequest::for_cli(hetero_p) },
        || linux_probe_with_total(hetero_total_vram),
        None,
    );
    assert_eq!(hetero_rep.memory.kv_bytes, Some(10_485_760));
    assert_eq!(hetero_rep.memory.fit, FitStatus::Exceeds);
}

#[test]
fn preflight_check_header_safety_tq4_boundaries_and_conservative_auto() {
    // 1. Exact integer parity vs runtime `kvcache::estimate` for 1-layer, 2-layer, and 4-layer
    //    legacy `tq-k8v4` and `tq4` with boundary Q8 protection (1 KV head, D=128, BF16, ctx=4096).
    for (layers, want_k8v4) in [(1usize, 1_114_112u64), (2usize, 2_228_224u64), (4usize, 3_899_392u64)] {
        let topo = CheckKvTopology {
            groups: vec![KvLayerGroup {
                count: layers,
                kv_heads: 1,
                k_dim: 128,
                v_dim: 128,
                kind: KvGroupKind::Global,
                shared_k_eq_v: false,
                index_dim: 0,
                index_kpool: None,
            }],
            store_dtype: Dtype::BF16,
            kv_quant_cap: KvQuantCap::LegacyTq4,
            first_attn_group: Some(0),
            last_attn_group: Some(0),
            ..Default::default()
        };
        let dims = KvDims {
            layers,
            heads: 2,
            kv_heads: 1,
            head_dim: 128,
            dt: Dtype::BF16,
            device: crate::Device::Cpu,
            attn: crate::AttnImpl::Exact,
        };
        for quant in [KvQuant::TqK8V4, KvQuant::Tq4] {
            let cfg = KvCacheConfig { quant: Some(quant), ..Default::default() };
            let rt_bytes = runtime_kv_estimate(&dims, 4096, 4096, &cfg, KvUse::MultiTurn).bytes as u64;
            let got = checked_kv_residency_bytes(&topo, 4096, 1, 512, Some(quant)).unwrap();
            assert_eq!(got, rt_bytes, "layers={layers} quant={quant:?}");
            if quant == KvQuant::TqK8V4 {
                assert_eq!(got, want_k8v4, "layers={layers} tq-k8v4 exact bytes");
            }
        }
    }

    // 2. Narrow topology (2 global layers * 2 kv_heads = 4 <= 12) under sealed-capable `--kv-quant auto`:
    //    budget strictly between asymmetric (`TqK4V2`) and symmetric (`SealedTq4`) totals MUST NOT
    //    claim asymmetric fits.
    let narrow_topo = CheckKvTopology {
        groups: vec![KvLayerGroup {
            count: 2,
            kv_heads: 2,
            k_dim: 128,
            v_dim: 128,
            kind: KvGroupKind::Global,
            shared_k_eq_v: false,
            index_dim: 0,
            index_kpool: None,
        }],
        store_dtype: Dtype::BF16,
        kv_quant_cap: KvQuantCap::SealedTq4 { supports_spec_verify: true },
        first_attn_group: Some(0),
        last_attn_group: Some(0),
        ..Default::default()
    };
    assert!(narrow_topo.auto_kv_conservative());
    let ctx = 4096usize;
    let asym_b = checked_kv_residency_bytes(&narrow_topo, ctx, 1, 512, Some(Quant::TqK4V2)).unwrap();
    let sym_b = checked_kv_residency_bytes(&narrow_topo, ctx, 1, 512, Some(Quant::SealedTq4)).unwrap();
    let dense_b = checked_kv_residency_bytes(&narrow_topo, ctx, 1, 512, None).unwrap();
    assert!(asym_b < sym_b && sym_b < dense_b, "asym={asym_b} sym={sym_b} dense={dense_b}");

    let fixed = SCRATCH_BYTES + (64u64 << 20);
    let mid_pool = (asym_b + sym_b) / 2;
    let mid_usable = fixed + mid_pool;
    let inv = ModelByteInventory {
        resident_weight_bytes: 64u64 << 20,
        f16_kv_bytes_per_token: dense_b / ctx as u64,
        ..Default::default()
    };
    let out_mid = evaluate_kv(
        &narrow_topo,
        &inv,
        &KvEvalInput {
            requested: Some(Quant::Auto),
            ctx_tokens: Some(ctx),
            slots: 1,
            prefill_chunk: 512,
            usable_bytes: Some(mid_usable),
            weight_and_scratch_bytes: Some(fixed),
        },
    );
    match out_mid {
        KvEvalOutcome::Computed { resolved_mode, kv_bytes, .. } => {
            assert_ne!(resolved_mode, "tq-k4v2", "narrow topology must skip asymmetric V2b");
            assert!(kv_bytes > mid_pool, "must exceed budget between asym and sym");
        }
        KvEvalOutcome::Unavailable { .. } => {}
        other => panic!("unexpected narrow auto outcome: {other:?}"),
    }

    // With budget >= sym_b (and < dense_b), conservative auto selects symmetric `tq4` (`SealedTq4`).
    let sym_usable = fixed + sym_b;
    let out_sym = evaluate_kv(
        &narrow_topo,
        &inv,
        &KvEvalInput {
            requested: Some(Quant::Auto),
            ctx_tokens: Some(ctx),
            slots: 1,
            prefill_chunk: 512,
            usable_bytes: Some(sym_usable),
            weight_and_scratch_bytes: Some(fixed),
        },
    );
    assert!(matches!(
        out_sym,
        KvEvalOutcome::Computed { ref resolved_mode, kv_bytes, .. } if resolved_mode == "tq4" && kv_bytes == sym_b
    ));

    // 3. Crafted large aligned head_dim overflow guard (debug + release): never panics or wraps.
    for huge_dim in [1usize << 61, (u64::MAX as usize) - 63] {
        assert_eq!(checked_affine_row_bytes(huge_dim, 8, 64, Dtype::BF16), None);
        let huge_topo = CheckKvTopology {
            groups: vec![KvLayerGroup {
                count: 1,
                kv_heads: 1,
                k_dim: huge_dim,
                v_dim: huge_dim,
                kind: KvGroupKind::Global,
                shared_k_eq_v: false,
                index_dim: 0,
                index_kpool: None,
            }],
            store_dtype: Dtype::BF16,
            kv_quant_cap: KvQuantCap::LegacyTq4,
            ..Default::default()
        };
        assert_eq!(checked_kv_residency_bytes(&huge_topo, 256, 1, 512, Some(Quant::Q8)), None);
        let eval = evaluate_kv(
            &huge_topo,
            &ModelByteInventory::default(),
            &KvEvalInput {
                requested: Some(Quant::Q8),
                ctx_tokens: Some(256),
                slots: 1,
                prefill_chunk: 512,
                usable_bytes: None,
                weight_and_scratch_bytes: None,
            },
        );
        assert!(matches!(eval, KvEvalOutcome::Unavailable { .. }), "got {eval:?}");
    }
}

#[test]
fn preflight_check_header_safety_nvfp4_3d_and_hf_quant_scales() {
    let dir = TmpPath::dir("rework-quant", "scales");
    let llama_meta = vec![
        ("general.architecture", Value::String("llama".into())),
        ("llama.block_count", Value::U32(1)),
        ("llama.embedding_length", Value::U32(128)),
        ("llama.attention.head_count", Value::U32(2)),
        ("llama.attention.head_count_kv", Value::U32(2)),
        ("llama.attention.key_length", Value::U32(64)),
        ("llama.attention.value_length", Value::U32(64)),
    ];

    // 1. 3-D GGUF NVFP4: dims = [64, 16, 4] (total_rows = 64, lead = 4) -> scale = [16] MUST be refused.
    let bad_3d = dir.join("nvfp4-3d-bad.gguf");
    write_gguf(
        &bad_3d,
        &llama_meta,
        &[
            ("blk.0.ffn_gate_exps.weight", GgmlType::NVFP4, &[64, 16, 4], &[0u8; 64 * 36]),
            ("blk.0.ffn_gate_exps.scale", GgmlType::F32, &[16], &[0u8; 64]),
        ],
    );
    let rep_bad3d = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitSm120, ..CheckRequest::for_cli(bad_3d) },
        || panic!("explicit must not probe"),
        None,
    );
    assert_eq!(rep_bad3d.status, Severity::Blocked);
    assert_eq!(rep_bad3d.diagnostics[0].code, "E_MODEL_HEADER");
    assert!(
        rep_bad3d.diagnostics[0].message.contains("1, 64, or 4"),
        "expected total_rows=64 in message, got: {}",
        rep_bad3d.diagnostics[0].message
    );

    // Valid 3-D scale length = lead (4) passes cleanly.
    let ok_3d = dir.join("nvfp4-3d-ok.gguf");
    write_gguf(
        &ok_3d,
        &llama_meta,
        &[
            ("blk.0.ffn_gate_exps.weight", GgmlType::NVFP4, &[64, 16, 4], &[0u8; 64 * 36]),
            ("blk.0.ffn_gate_exps.scale", GgmlType::F32, &[4], &[0u8; 16]),
        ],
    );
    assert!(inspect_model_headers(&ok_3d, None).is_ok());

    // 2. HF ModelOpt NVFP4: U8 weight + F8_E4M3 `.weight_scale` + F32 `.weight_scale_2` passes,
    //    classifies as Fp4 (`E_FP4_EMULATED_ON_SM90` on sm_90), does NOT set has_fp8_weights.
    let mo_ok = dir.join("modelopt-nvfp4-ok");
    std::fs::create_dir(&mo_ok).unwrap();
    std::fs::write(
        mo_ok.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#,
    )
    .unwrap();
    write_st(
        &mo_ok.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", "BF16", &[4, 4], &[0u8; 32]),
            ("model.layers.0.self_attn.q_proj.weight", "U8", &[4, 8], &[0u8; 32]),
            ("model.layers.0.self_attn.q_proj.weight_scale", "F8_E4M3", &[4, 1], &[0u8; 4]),
            ("model.layers.0.self_attn.q_proj.weight_scale_2", "F32", &[1], &[0u8; 4]),
        ],
    );
    let mo_sm90 = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitSm90, ..CheckRequest::for_cli(mo_ok.clone()) },
        || panic!("explicit must not probe"),
        None,
    );
    assert_eq!(mo_sm90.status, Severity::SuboptimalFallback);
    assert!(mo_sm90.diagnostics.iter().any(|d| d.code == "E_FP4_EMULATED_ON_SM90"));
    let mo_metal = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitMetal, ..CheckRequest::for_cli(mo_ok) },
        || panic!("explicit must not probe"),
        None,
    );
    assert!(
        mo_metal.diagnostics.iter().all(|d| d.code != "E_FP8_EMULATED_ON_METAL"),
        "F8_E4M3 NVFP4 scale must not trigger FP8 weight emulation advisory"
    );

    // 3. Broken ModelOpt NVFP4 missing `.weight_scale` (only `.weight_scale_2` present) -> E_MISSING_SCALE_TENSOR.
    let mo_bad = dir.join("modelopt-nvfp4-bad");
    std::fs::create_dir(&mo_bad).unwrap();
    std::fs::write(
        mo_bad.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#,
    )
    .unwrap();
    write_st(
        &mo_bad.join("model.safetensors"),
        &[
            ("model.layers.0.self_attn.q_proj.weight", "U8", &[4, 8], &[0u8; 32]),
            ("model.layers.0.self_attn.q_proj.weight_scale_2", "F32", &[1], &[0u8; 4]),
        ],
    );
    let mo_bad_rep = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitSm120, ..CheckRequest::for_cli(mo_bad) },
        || panic!("explicit must not probe"),
        None,
    );
    assert_eq!(mo_bad_rep.diagnostics[0].code, "E_MISSING_SCALE_TENSOR");

    // 4. MLX MXFP4 (`mode: "mxfp4"`) + nested VLM `text_config.quantization_config` FP8.
    let mlx_fp4 = dir.join("mlx-mxfp4");
    std::fs::create_dir(&mlx_fp4).unwrap();
    std::fs::write(
        mlx_fp4.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"quantization":{"bits":4,"group_size":32,"mode":"mxfp4"}}"#,
    )
    .unwrap();
    write_st(
        &mlx_fp4.join("model.safetensors"),
        &[
            ("model.layers.0.self_attn.q_proj.weight", "U8", &[4, 16], &[0u8; 64]),
            ("model.layers.0.self_attn.q_proj.scales", "U8", &[4, 1], &[0u8; 4]),
        ],
    );
    let mlx_rep = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitSm90, ..CheckRequest::for_cli(mlx_fp4) },
        || panic!("explicit must not probe"),
        None,
    );
    assert!(mlx_rep.diagnostics.iter().any(|d| d.code == "E_FP4_EMULATED_ON_SM90"));

    let vlm_fp8 = dir.join("vlm-nested-fp8");
    std::fs::create_dir(&vlm_fp8).unwrap();
    std::fs::write(
        vlm_fp8.join("config.json"),
        r#"{"model_type":"qwen3_vl","text_config":{"model_type":"qwen3_vl_text","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"quantization_config":{"quant_method":"fp8"}}}"#,
    )
    .unwrap();
    write_st(
        &vlm_fp8.join("model.safetensors"),
        &[("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[4, 4], &[0u8; 16])],
    );
    let vlm_rep = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitMetal, ..CheckRequest::for_cli(vlm_fp8) },
        || panic!("explicit must not probe"),
        None,
    );
    assert_eq!(vlm_rep.diagnostics[0].code, "E_MISSING_SCALE_TENSOR");
}

#[test]
fn preflight_check_header_safety_qwen4_real_inline_mtp_aux() {
    let dir = TmpPath::dir("rework-qwen4-aux", "real");
    let path = dir.join("qwen4-mtp.gguf");
    // 2 base blocks + 1 inline MTP block (`blk.2.nextn.*` + QSA indexer `blk.2.indexer.q_proj.weight`).
    // MTP weight = 2 MiB (F16 [1024, 1024]).
    // At ctx = 4096, kv_heads = 2, D = 64, BF16, index_dim = 64, kpool = 4:
    //   K = 1 MiB, V = 1 MiB, idx_k = 1 MiB, idx_pool = 256 KiB -> aux = 3,407,872 B (3.25 MiB).
    //   save = 2 MiB + 3.25 MiB = 5.25 MiB -> save_mib = 5 MiB (strictly > 2 MiB weight-only!).
    let meta = vec![
        ("general.architecture", Value::String("qwen4exp".into())),
        ("qwen4exp.block_count", Value::U32(3)),
        ("qwen4exp.nextn_predict_layers", Value::U32(1)),
        ("qwen4exp.embedding_length", Value::U32(128)),
        ("qwen4exp.attention.head_count", Value::U32(2)),
        ("qwen4exp.attention.head_count_kv", Value::U32(2)),
        ("qwen4exp.attention.key_length", Value::U32(64)),
        ("qwen4exp.attention.value_length", Value::U32(64)),
        ("qwen4exp.attention.indexer.key_length", Value::U32(64)),
        (
            "qwen4exp.attention.compress_ratios",
            Value::Array(ArrayValue::U32(vec![4, 4, 4])),
        ),
    ];
    let mtp_payload = vec![0u8; 2 << 20];
    write_gguf(
        &path,
        &meta,
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.0.attn_q.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &mtp_payload),
            ("blk.2.indexer.q_proj.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
        ],
    );

    let insp = inspect_model_headers(&path, None).unwrap();
    let expected_aux = (1u64 << 20) + (1u64 << 20) + (1u64 << 20) + (256u64 << 10);
    assert_eq!(insp.inline_mtp_aux.checked_bytes(Some(4096), 1), Some(expected_aux));

    // Normal header inspection (NO `inspect_with_probe_and_overrides`!) where base fits and base+mtp spills.
    let kv_b = checked_kv_residency_bytes(&insp.kv_topology, 4096, 1, 512, None).unwrap();
    let base = insp.inventory.resident_weight_bytes - insp.inventory.mtp_weight_bytes();
    let safe_usable = base + kv_b + SCRATCH_BYTES + (1 << 20); // base fits (+1 MiB), base+mtp (2 MiB) spills!
    let total_vram = linux_total_for_usable(safe_usable);
    let rep = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(4096), ..CheckRequest::for_cli(path) },
        || linux_probe_with_total(total_vram),
        None,
    );
    assert_eq!(rep.status, Severity::Blocked);
    let sq = rep
        .diagnostics
        .iter()
        .find(|d| d.code == "E_DRAFTER_VRAM_SQUEEZE")
        .expect("expected E_DRAFTER_VRAM_SQUEEZE on real Qwen4 header");
    assert!(
        sq.message.contains("-5 MiB"),
        "expected nonzero aux (3.25 MiB) + 2 MiB weights -> -5 MiB in message, got: {}",
        sq.message
    );
}

#[test]
fn preflight_check_header_safety_sushi_explicit_root_replacement_and_rel_loop() {
    let maps_before = weight_file_mappings_created();
    assert_eq!(derive_loop_pack_root(Path::new("loop/l0.safetensors")), Some(Path::new(".")));
    assert_eq!(derive_loop_pack_root(Path::new("/a/b/loop/l0.safetensors")), Some(Path::new("/a/b")));
    assert_eq!(derive_loop_pack_root(Path::new("other/l0.safetensors")), None);

    // Test both explicit root shard AND explicit `loop/<shard>` against a root swap to a plain HF
    // directory (no `.sushi-pull.json`, no requested shard) right after marker detection.
    for is_loop_entry in [false, true] {
        let tag = if is_loop_entry { "loop-swap" } else { "root-swap" };
        let orig = TmpPath::dir("rework-sushi-pin", tag);
        let plain_hf = TmpPath::dir("rework-sushi-pin", &format!("{tag}-hf"));
        let moved = TmpPath::dir("rework-sushi-pin", &format!("{tag}-moved"));
        let _ = std::fs::remove_dir_all(&*moved);

        std::fs::create_dir(orig.join("loop")).unwrap();
        let cfg = r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64}"#;
        std::fs::write(orig.join("config.json"), cfg).unwrap();
        let s0 = write_st(&orig.join("layer-0.safetensors"), &[("orig_sushi_root.weight", "BF16", &[2, 2], &[0u8; 8])]);
        let sl = write_st(&orig.join("loop/l0.safetensors"), &[("orig_sushi_loop.weight", "BF16", &[2, 2], &[0u8; 8])]);
        std::fs::write(
            orig.join(".sushi-pull.json"),
            format!(
                r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{s0}}},{{"path":"loop/l0.safetensors","size":{sl}}}]}}"#
            ),
        )
        .unwrap();

        // Replacement is a plain HF directory without `.sushi-pull.json` or `layer-0.safetensors`.
        std::fs::write(plain_hf.join("config.json"), cfg).unwrap();
        write_st(&plain_hf.join("model.safetensors"), &[("evil_plain_hf.weight", "BF16", &[2, 2], &[0u8; 8])]);

        let entry = if is_loop_entry {
            orig.join("loop/l0.safetensors")
        } else {
            orig.join("layer-0.safetensors")
        };
        let mut swap = || {
            std::fs::rename(&*orig, &*moved).unwrap();
            std::fs::rename(&*plain_hf, &*orig).unwrap();
        };
        let mut hooks = HeaderTestHooks { after_marker_detect: Some(&mut swap), ..Default::default() };
        let insp = inspect_model_headers(&entry, Some(&mut hooks)).unwrap();
        assert!(insp.tensor_names.iter().any(|n| n == "orig_sushi_root.weight"));
        assert!(insp.tensor_names.iter().any(|n| n == "orig_sushi_loop.weight"));
        assert!(insp.tensor_names.iter().all(|n| n != "evil_plain_hf.weight"));
    }
    assert_eq!(weight_file_mappings_created(), maps_before);
}

struct BrokenPipeSink;
impl io::Write for BrokenPipeSink {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "simulated broken stderr"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "simulated broken stderr"))
    }
}

#[test]
fn preflight_check_header_safety_cuda_unidentified_route_and_hook_safety() {
    // 1. Unidentified CUDA launch route (`route_kind: None`, even with below-floor driver) MUST stay
    //    on `W_TARGET_UNVERIFIED` (`SUBOPTIMAL_FALLBACK`, exit 0) and never fabricate `JitPtx` floor errors.
    let dir = TmpPath::dir("rework-route-hook", "ok");
    let hf = dir.join("fp8-hf");
    std::fs::create_dir(&hf).unwrap();
    std::fs::write(
        hf.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"quantization_config":{"quant_method":"fp8"}}"#,
    )
    .unwrap();
    write_st(
        &hf.join("model.safetensors"),
        &[
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[4, 4], &[0u8; 16]),
            ("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1], &[0u8; 4]),
        ],
    );
    let rep_unid = inspect_and_diagnose_with(
        &CheckRequest::for_cli(hf.clone()),
        || {
            DeviceProbeProps::Cuda(CudaProbeProps {
                sm_major: Some(12),
                sm_minor: Some(0),
                driver_version: Some(12070),
                ptx_version: None,
                total_mem_bytes: Some(16u64 << 30),
                driver_model: CudaDriverModel::Linux,
                route_kind: None,
                effective_target_verified: false,
                ..Default::default()
            })
        },
        None,
    );
    assert_eq!(rep_unid.status, Severity::SuboptimalFallback);
    assert_eq!(rep_unid.status.exit_code(), 0);
    assert!(rep_unid.diagnostics.iter().any(|d| d.code == "W_TARGET_UNVERIFIED"));
    assert!(rep_unid.diagnostics.iter().all(|d| d.code != "E_CUDA_PTX_FLOOR" && !d.code.starts_with("AUTO_")));

    // 2. `Device::Cpu` hook on a valid FP8 checkpoint returns `None` (zero bogus `"explicit target \"metal\""`
    //    or `E_FP8_EMULATED_ON_METAL`, and 0 GPU probes).
    let probes = AtomicUsize::new(0);
    let cpu_line = diagnose_load_failure_with(
        &ModelLoadHookContext {
            path: &hf,
            device: crate::Device::Cpu,
            exec_mode: ExecMode::Exact,
            ctx_tokens: Some(256),
            kv_quant: None,
            slots: 1,
        },
        || {
            probes.fetch_add(1, Ordering::Relaxed);
            wddm_probe_with_total(16u64 << 30)
        },
    );
    assert_eq!(cpu_line, None, "CPU refusal on valid FP8 checkpoint must not emit GPU advisories");
    assert_eq!(probes.load(Ordering::Relaxed), 0);

    // 3. `format_hook_line` deduplicates `E_DRAFTER_VRAM_SQUEEZE:` prefix.
    let sq_diag = Diagnostic {
        severity: Severity::Blocked,
        code: "E_DRAFTER_VRAM_SQUEEZE",
        message: "E_DRAFTER_VRAM_SQUEEZE: inline MTP (1024 MiB) > safe VRAM (14090 MiB); use --no-mtp (-1024 MiB) or --no-mtp --draft-head <dflash2-path>".into(),
        recommendation: "use --no-mtp (-1024 MiB) or --no-mtp --draft-head <dflash2-path>".into(),
    };
    let formatted = format_hook_line(&sq_diag);
    assert_eq!(
        formatted.matches("E_DRAFTER_VRAM_SQUEEZE:").count(),
        1,
        "duplicated prefix in: {formatted}"
    );

    // 4. Failing stderr sink never panics and preserves caller result.
    let mut broken = BrokenPipeSink;
    emit_line_to(&mut broken, "check[BLOCKED]: E_MODEL_HEADER: test | fix: none");
    emit_on_downgrade_to(
        &mut broken,
        "W_KV_MLA_BYPASS",
        "--kv-quant tq4 bypassed on compressed MLA latent cache\nline2",
        Some("omit --kv-quant on MLA checkpoints or use dense bf16/f16"),
    );

    // 5. Real downgrade formatting into a buffer emits one single escaped line preserving body.
    let mut buf = Vec::new();
    emit_on_downgrade_to(
        &mut buf,
        "W_KV_MLA_BYPASS",
        "--kv-quant tq4 bypassed on compressed MLA latent cache (keeping bf16 c_kv + k_rope)",
        Some("omit --kv-quant on MLA checkpoints or use dense bf16/f16"),
    );
    let out = String::from_utf8(buf).unwrap();
    assert_eq!(out.lines().count(), 1);
    assert!(out.starts_with("check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS: --kv-quant tq4 bypassed on compressed MLA latent cache"));
    assert!(out.contains("| fix: omit --kv-quant on MLA checkpoints or use dense bf16/f16"));
    let _ = PathBuf::new();
}
