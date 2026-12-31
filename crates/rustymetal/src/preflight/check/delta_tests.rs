#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Round-2 delta regression tests for `cuda-check-s1-header-diagnostics-and-sm-caps`:
//! - O(|h.tensors|) Gemma 4 donor inspection & O(n) loop-cycle-independent endpoint discovery
//! - Inline MTP cache aux included in KV/total/fit before deriving `FitStatus` (aux-only crossing & exact equality)
//! - MLA latent MTP capacity doubling (`ctx = 8193` -> 16,384 rows = 18,874,368 B), `glm4_moe_lite` NextN,
//!   and GLM5 per-block trained MTP indexer (`kpool == 1` doubling, no pool, fail-closed `Unavailable`)
//! - Unified guarded `W_KV_MLA_BYPASS` emitter across both `kvcache::resolve_kv_config_with_notice_to`
//!   and `offload::cli::resolve_mla_bypass_with_hook_to` (identical output, re-entry suppression, silent `auto`)

use super::headers::inspect_model_headers;
use super::kv::checked_kv_residency_bytes;
use super::mtp_aux::{InlineMtpAuxSpec, checked_mla_mtp_rows};
use super::*;
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::kvcache::{
    KvCacheConfig, KvQuant, resolve_kv_config, resolve_kv_config_with_notice_to,
};
use crate::offload::cli::resolve_mla_bypass_with_hook_to;
use crate::tmp_path::TmpPath;
use kernels::metal::host::diag_hook;
use kernels::metal::host::probe::{CudaDriverModel, CudaProbeProps, CudaRouteKind, DeviceProbeProps};
use std::path::Path;
use std::time::Instant;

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

fn linux_probe(total_mem_bytes: u64) -> DeviceProbeProps {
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

fn wddm_probe(total_mem_bytes: u64) -> DeviceProbeProps {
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

/// For `target_usable <= 9 GiB`, Linux CUDA reserve is clamped at `512 MiB`.
fn linux_total_for_usable(target_usable: u64) -> u64 {
    let total = target_usable + (512u64 << 20);
    assert_eq!(linux_cuda_usable_bytes(total), target_usable);
    total
}

/// For `target_usable <= 9 GiB`, Windows WDDM reserve is clamped at `1536 MiB`.
fn wddm_total_for_usable(target_usable: u64) -> u64 {
    let total = target_usable + (1536u64 << 20);
    assert_eq!(wddm_usable_bytes(total), target_usable);
    total
}

#[test]
fn preflight_check_header_safety_unbounded_header_loops_and_mixed_endpoints() {
    let dir = TmpPath::dir("delta-dos-loops", "kv");

    // 1. Crafted Gemma 4 GGUF with `block_count = 1_000_000_000`, all-SWA pattern, 0 tensors:
    //    must finish instantaneously (`O(|h.tensors|)`) with zero hang or proportional allocation.
    let g4_huge_swa = dir.join("g4-huge-swa.gguf");
    write_gguf(
        &g4_huge_swa,
        &[
            ("general.architecture", Value::String("gemma4".into())),
            ("gemma4.embedding_length", Value::U32(128)),
            ("gemma4.block_count", Value::U32(1_000_000_000)),
            ("gemma4.attention.head_count", Value::U32(2)),
            ("gemma4.attention.head_count_kv", Value::U32(2)),
            ("gemma4.attention.key_length", Value::U32(64)),
            ("gemma4.attention.key_length_swa", Value::U32(64)),
            ("gemma4.attention.sliding_window", Value::U32(64)),
            ("gemma4.attention.sliding_window_pattern", Value::U32(1_000_000_001)),
            ("gemma4.attention.shared_kv_layers", Value::U32(0)),
        ],
        &[],
    );
    let t0 = Instant::now();
    let insp_swa = inspect_model_headers(&g4_huge_swa, None).unwrap();
    assert!(t0.elapsed().as_secs_f64() < 1.0, "huge Gemma 4 SWA took {:?}", t0.elapsed());
    assert!(insp_swa.kv_topology.layout_unknown.is_none());

    // 2. Crafted Gemma 4 GGUF with `block_count = 1_000_000_000`, periodic global donors, 0 tensors:
    //    fails closed to `W_KV_ESTIMATE_UNAVAILABLE` instantaneously without scanning 10^9 layers.
    let g4_huge_global = dir.join("g4-huge-global.gguf");
    write_gguf(
        &g4_huge_global,
        &[
            ("general.architecture", Value::String("gemma4".into())),
            ("gemma4.embedding_length", Value::U32(128)),
            ("gemma4.block_count", Value::U32(1_000_000_000)),
            ("gemma4.attention.head_count", Value::U32(2)),
            ("gemma4.attention.head_count_kv", Value::U32(2)),
            ("gemma4.attention.key_length", Value::U32(64)),
            ("gemma4.attention.key_length_swa", Value::U32(64)),
            ("gemma4.attention.sliding_window", Value::U32(64)),
            ("gemma4.attention.sliding_window_pattern", Value::U32(6)),
            ("gemma4.attention.shared_kv_layers", Value::U32(0)),
        ],
        &[],
    );
    let t1 = Instant::now();
    let rep_global = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitSm120, ..CheckRequest::for_cli(g4_huge_global) },
        || panic!("explicit must not probe"),
        None,
    );
    assert!(t1.elapsed().as_secs_f64() < 1.0, "huge Gemma 4 global took {:?}", t1.elapsed());
    assert_eq!(rep_global.memory.kv_bytes, None);
    assert!(rep_global.diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE"));

    // 3. Crafted huge `loop_cycles = 1_000_000_000` with mixed attention / non-attention endpoints
    //    (`head_count_kv = [0, 2, 4, 0]`): finishes instantaneously and pins exact first/last groups.
    let huge_loop = dir.join("huge-loop-mixed.gguf");
    write_gguf(
        &huge_loop,
        &[
            ("general.architecture", Value::String("llama".into())),
            ("llama.embedding_length", Value::U32(256)),
            ("llama.block_count", Value::U32(4)),
            ("llama.attention.head_count", Value::U32(4)),
            ("llama.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 2, 4, 0]))),
            ("llama.attention.key_length", Value::U32(64)),
            ("llama.attention.value_length", Value::U32(64)),
            ("llama.loop_start", Value::U32(1)),
            ("llama.loop_end", Value::U32(3)),
            ("llama.loop_cycles", Value::U32(1_000_000_000)),
        ],
        &[("token_embd.weight", GgmlType::F16, &[16, 4], &[0u8; 128])],
    );
    let t2 = Instant::now();
    let insp_loop = inspect_model_headers(&huge_loop, None).unwrap();
    assert!(t2.elapsed().as_secs_f64() < 1.0, "huge loop_cycles took {:?}", t2.elapsed());
    let topo = &insp_loop.kv_topology;
    let first_g = topo.groups[topo.first_attn_group.expect("first attn group")];
    let last_g = topo.groups[topo.last_attn_group.expect("last attn group")];
    assert_eq!(first_g.kv_heads, 2);
    assert_eq!(last_g.kv_heads, 4);
    assert_eq!(first_g.count, 1_000_000_000);
    assert_eq!(last_g.count, 1_000_000_000);

    // 4. Full-stack repeat (`loop_range = None`, `loop_cycles = 3`) bills 3 visits per physical layer.
    let full_stack_loop = dir.join("full-stack-loop.gguf");
    write_gguf(
        &full_stack_loop,
        &[
            ("general.architecture", Value::String("llama".into())),
            ("llama.embedding_length", Value::U32(256)),
            ("llama.block_count", Value::U32(3)),
            ("llama.attention.head_count", Value::U32(4)),
            ("llama.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 2, 0]))),
            ("llama.attention.key_length", Value::U32(64)),
            ("llama.attention.value_length", Value::U32(64)),
            ("llama.loop_cycles", Value::U32(3)),
        ],
        &[("token_embd.weight", GgmlType::F16, &[16, 4], &[0u8; 128])],
    );
    let insp_full = inspect_model_headers(&full_stack_loop, None).unwrap();
    assert_eq!(insp_full.kv_topology.groups.len(), 1);
    assert_eq!(insp_full.kv_topology.groups[0].count, 3);
    assert_eq!(insp_full.kv_topology.first_attn_group, Some(0));
    assert_eq!(insp_full.kv_topology.last_attn_group, Some(0));
}

#[test]
fn preflight_check_header_safety_qwen4_aux_only_crossing_and_exact_fit() {
    let dir = TmpPath::dir("delta-qwen4-aux", "crossing");
    let path = dir.join("qwen4-mtp.gguf");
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
        ("qwen4exp.attention.compress_ratios", Value::Array(ArrayValue::U32(vec![4, 4, 4]))),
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
    let weights = insp.inventory.resident_weight_bytes;
    let trunk_kv = checked_kv_residency_bytes(&insp.kv_topology, 4096, 1, 512, None).unwrap();
    let expected_aux = (1u64 << 20) + (1u64 << 20) + (1u64 << 20) + (256u64 << 10); // 3.25 MiB
    assert_eq!(insp.inline_mtp_aux.checked_bytes(Some(4096), 1), Some(expected_aux));

    // 1. Aux-only crossing: usable = weights + trunk_kv + scratch + 1 MiB (< full total by 2.25 MiB).
    let aux_cross_usable = weights + trunk_kv + SCRATCH_BYTES + (1u64 << 20);
    let linux_vram = linux_total_for_usable(aux_cross_usable);
    let rep_linux = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(4096), ..CheckRequest::for_cli(path.clone()) },
        || linux_probe(linux_vram),
        None,
    );
    assert_eq!(rep_linux.memory.kv_bytes, Some(trunk_kv + expected_aux));
    assert_eq!(rep_linux.memory.total_bytes, Some(weights + trunk_kv + expected_aux + SCRATCH_BYTES));
    assert_eq!(rep_linux.memory.fit, FitStatus::Exceeds);
    assert_eq!(rep_linux.status, Severity::Blocked);
    let sq_l = rep_linux
        .diagnostics
        .iter()
        .find(|d| d.code == "E_DRAFTER_VRAM_SQUEEZE")
        .expect("aux-only crossing must emit E_DRAFTER_VRAM_SQUEEZE on Linux");
    assert_eq!(sq_l.severity, Severity::Blocked);
    assert!(sq_l.message.contains("-5 MiB"), "got: {}", sq_l.message);

    // Same aux-only crossing on Windows WDDM emits BOTH E_VRAM_WDDM_SPILL (BLOCKED) and squeeze (SUBOPTIMAL_FALLBACK).
    let wddm_vram = wddm_total_for_usable(aux_cross_usable);
    let rep_wddm = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(4096), ..CheckRequest::for_cli(path.clone()) },
        || wddm_probe(wddm_vram),
        None,
    );
    assert_eq!(rep_wddm.memory.fit, FitStatus::Exceeds);
    assert!(rep_wddm.diagnostics.iter().any(|d| d.code == "E_VRAM_WDDM_SPILL" && d.severity == Severity::Blocked));
    assert!(rep_wddm.diagnostics.iter().any(|d| d.code == "E_DRAFTER_VRAM_SQUEEZE" && d.severity == Severity::SuboptimalFallback));

    // 2. Exact equality at full active total (`weights + trunk_kv + expected_aux + scratch`): Fits, zero spill/squeeze.
    let exact_usable = weights + trunk_kv + expected_aux + SCRATCH_BYTES;
    let exact_vram = wddm_total_for_usable(exact_usable);
    let rep_exact = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(4096), ..CheckRequest::for_cli(path) },
        || wddm_probe(exact_vram),
        None,
    );
    assert_eq!(rep_exact.memory.fit, FitStatus::Fits);
    assert_eq!(rep_exact.memory.total_bytes, Some(exact_usable));
    assert!(rep_exact.diagnostics.iter().all(|d| d.code != "E_VRAM_WDDM_SPILL" && d.code != "E_DRAFTER_VRAM_SQUEEZE"));
}

#[test]
fn preflight_check_header_safety_mla_mtp_doubling_glm4_lite_and_glm5_indexer() {
    assert_eq!(checked_mla_mtp_rows(0), Some(0));
    assert_eq!(checked_mla_mtp_rows(1), Some(64));
    assert_eq!(checked_mla_mtp_rows(8192), Some(8192));
    assert_eq!(checked_mla_mtp_rows(8193), Some(16_384));

    let dir = TmpPath::dir("delta-mla-mtp", "aux");

    // 1. Real `glm4_moe_lite` NextN GGUF (`D_lat = 512 + 64 = 576`, BF16, 1 MTP block):
    //    at `ctx = 8193`: `16,384 * 576 * 2 = 18,874,368 B` (capacity doubling, NOT 12,288 rows).
    let glm4_lite = dir.join("glm4-moe-lite-nextn.gguf");
    write_gguf(
        &glm4_lite,
        &[
            ("general.architecture", Value::String("glm4_moe_lite".into())),
            ("glm4_moe_lite.block_count", Value::U32(3)),
            ("glm4_moe_lite.nextn_predict_layers", Value::U32(1)),
            ("glm4_moe_lite.embedding_length", Value::U32(128)),
            ("glm4_moe_lite.attention.head_count", Value::U32(2)),
            ("glm4_moe_lite.attention.head_count_kv", Value::U32(2)),
            ("glm4_moe_lite.attention.kv_lora_rank", Value::U32(512)),
            ("glm4_moe_lite.rope.dimension_count", Value::U32(64)),
        ],
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.0.attn_q.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &vec![0u8; 2 << 20]),
        ],
    );
    let insp_g4l = inspect_model_headers(&glm4_lite, None).unwrap();
    assert_eq!(insp_g4l.inline_mtp_aux.checked_bytes(Some(8193), 1), Some(18_874_368));
    let trunk_kv_g4l = checked_kv_residency_bytes(&insp_g4l.kv_topology, 8193, 1, 512, None).unwrap();
    let weights_g4l = insp_g4l.inventory.resident_weight_bytes;
    let usable_g4l = weights_g4l + trunk_kv_g4l + SCRATCH_BYTES + (1u64 << 20);
    let rep_g4l = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(8193), ..CheckRequest::for_cli(glm4_lite) },
        || linux_probe(linux_total_for_usable(usable_g4l)),
        None,
    );
    assert_eq!(rep_g4l.memory.kv_bytes, Some(trunk_kv_g4l + 18_874_368));
    assert_eq!(rep_g4l.memory.fit, FitStatus::Exceeds);
    // 2 MiB weights + 18 MiB aux = 20 MiB saved (`-20 MiB`).
    assert!(rep_g4l.diagnostics.iter().any(|d| d.code == "E_DRAFTER_VRAM_SQUEEZE" && d.message.contains("-20 MiB")));

    // 2. GLM5 with trained MTP indexer (`kpool = 1`, `index_head_dim = 128`, all 3 verified projections):
    //    `latent = 16,384 * 576 * 2 = 18,874,368 B`, `idx_k = 16,384 * 128 * 4 = 8,388,608 B`, no pool.
    let glm5_idx = dir.join("glm5-mtp-idx.gguf");
    let glm5_base_meta = |blocks: u32, nextn: u32, idx_heads: u32, q_lora: Option<u32>| {
        let mut m = vec![
            ("general.architecture", Value::String("glm5next".into())),
            ("glm5next.block_count", Value::U32(blocks)),
            ("glm5next.nextn_predict_layers", Value::U32(nextn)),
            ("glm5next.embedding_length", Value::U32(128)),
            ("glm5next.attention.head_count", Value::U32(2)),
            ("glm5next.attention.head_count_kv", Value::U32(2)),
            ("glm5next.attention.kv_lora_rank", Value::U32(512)),
            ("glm5next.rope.dimension_count", Value::U32(64)),
            ("glm5next.attention.index_head_count", Value::U32(idx_heads)),
            ("glm5next.attention.index_head_dim", Value::U32(128)),
            ("glm5next.attention.index_kpool", Value::U32(1)),
        ];
        if let Some(qr) = q_lora {
            m.push(("glm5next.attention.q_lora_rank", Value::U32(qr)));
        }
        m
    };
    let z_emb = [0u8; 512];
    let z_eh = vec![0u8; 2 << 20];
    let z_iq = vec![0u8; 128 * 512 * 2];
    let z_ik = vec![0u8; 128 * 128 * 2];
    let z_iw = vec![0u8; 128 * 4 * 2];
    write_gguf(
        &glm5_idx,
        &glm5_base_meta(3, 1, 4, None),
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
            ("blk.2.indexer_q.weight", GgmlType::F16, &[128, 512], &z_iq),
            ("blk.2.indexer_k.weight", GgmlType::F16, &[128, 128], &z_ik),
            ("blk.2.indexer_weights.weight", GgmlType::F16, &[128, 4], &z_iw),
        ],
    );
    let insp_g5 = inspect_model_headers(&glm5_idx, None).unwrap();
    assert_eq!(
        insp_g5.inline_mtp_aux.checked_bytes(Some(8193), 1),
        Some(18_874_368 + 8_388_608)
    );

    // 2b. `indexer_q.weight` projecting from `attention.q_lora_rank` (`96 != hidden_size 128`) is valid.
    let glm5_qlora = dir.join("glm5-mtp-idx-qlora.gguf");
    let z_iq_96 = vec![0u8; 96 * 512 * 2];
    write_gguf(
        &glm5_qlora,
        &glm5_base_meta(3, 1, 4, Some(96)),
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
            ("blk.2.indexer_q.weight", GgmlType::F16, &[96, 512], &z_iq_96),
            ("blk.2.indexer_k.weight", GgmlType::F16, &[128, 128], &z_ik),
            ("blk.2.indexer_weights.weight", GgmlType::F16, &[128, 4], &z_iw),
        ],
    );
    assert_eq!(
        inspect_model_headers(&glm5_qlora, None).unwrap().inline_mtp_aux.checked_bytes(Some(8193), 1),
        Some(18_874_368 + 8_388_608)
    );

    // 2c. Missing `blk.2.indexer_weights.weight` alone OR any inconsistent Q/K/head-weight shape -> `Unavailable`.
    type IdxTensorShape<'a> = (&'a str, &'a [usize], usize);
    let bad_idx_cases: &[(&str, &[IdxTensorShape<'_>])] = &[
        (
            "glm5-missing-weights.gguf",
            &[("blk.2.indexer_q.weight", &[128, 512], 128 * 512 * 2), ("blk.2.indexer_k.weight", &[128, 128], 128 * 128 * 2)],
        ),
        (
            "glm5-bad-q-out.gguf",
            &[
                ("blk.2.indexer_q.weight", &[128, 256], 128 * 256 * 2),
                ("blk.2.indexer_k.weight", &[128, 128], 128 * 128 * 2),
                ("blk.2.indexer_weights.weight", &[128, 4], 128 * 4 * 2),
            ],
        ),
        (
            "glm5-bad-k-out.gguf",
            &[
                ("blk.2.indexer_q.weight", &[128, 512], 128 * 512 * 2),
                ("blk.2.indexer_k.weight", &[128, 64], 128 * 64 * 2),
                ("blk.2.indexer_weights.weight", &[128, 4], 128 * 4 * 2),
            ],
        ),
        (
            "glm5-bad-w-out.gguf",
            &[
                ("blk.2.indexer_q.weight", &[128, 512], 128 * 512 * 2),
                ("blk.2.indexer_k.weight", &[128, 128], 128 * 128 * 2),
                ("blk.2.indexer_weights.weight", &[128, 8], 128 * 8 * 2),
            ],
        ),
        (
            "glm5-bad-k-in.gguf",
            &[
                ("blk.2.indexer_q.weight", &[128, 512], 128 * 512 * 2),
                ("blk.2.indexer_k.weight", &[64, 128], 64 * 128 * 2),
                ("blk.2.indexer_weights.weight", &[128, 4], 128 * 4 * 2),
            ],
        ),
        (
            "glm5-bad-w-in.gguf",
            &[
                ("blk.2.indexer_q.weight", &[128, 512], 128 * 512 * 2),
                ("blk.2.indexer_k.weight", &[128, 128], 128 * 128 * 2),
                ("blk.2.indexer_weights.weight", &[64, 4], 64 * 4 * 2),
            ],
        ),
        (
            "glm5-bad-q-in.gguf",
            &[
                ("blk.2.indexer_q.weight", &[96, 512], 96 * 512 * 2),
                ("blk.2.indexer_k.weight", &[128, 128], 128 * 128 * 2),
                ("blk.2.indexer_weights.weight", &[128, 4], 128 * 4 * 2),
            ],
        ),
        (
            "glm5-non2d-q.gguf",
            &[
                ("blk.2.indexer_q.weight", &[512], 512 * 2),
                ("blk.2.indexer_k.weight", &[128, 128], 128 * 128 * 2),
                ("blk.2.indexer_weights.weight", &[128, 4], 128 * 4 * 2),
            ],
        ),
    ];
    let meta_std = glm5_base_meta(3, 1, 4, None);
    for &(fname, extra) in bad_idx_cases {
        let p = dir.join(fname);
        let bufs: Vec<Vec<u8>> = extra.iter().map(|&(_, _, n)| vec![0u8; n]).collect();
        let mut ts: Vec<(&str, GgmlType, &[usize], &[u8])> = vec![
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
        ];
        for ((name, dims, _), buf) in extra.iter().zip(bufs.iter()) {
            ts.push((name, GgmlType::F16, dims, buf));
        }
        write_gguf(&p, &meta_std, &ts);
        let insp = inspect_model_headers(&p, None).unwrap();
        assert_eq!(insp.inline_mtp_aux, InlineMtpAuxSpec::Unavailable, "{fname} must be Unavailable");
    }

    // 3. GLM5 with active MTP indexer (`index_head_count > 0` + `blk.2.indexer_q.weight`) but
    //    missing `blk.2.indexer_k.weight` -> `Unavailable` aux. Must never coerce aux to 0:
    //    (a) verified usable budget == trunk-only lower bound -> `fit == Unknown`, `kv_bytes/total_bytes == None`,
    //        `W_KV_ESTIMATE_UNAVAILABLE`, status `SuboptimalFallback` (NOT `AutoTuned`);
    //    (b) verified WDDM usable budget < trunk-only lower bound -> `fit == Exceeds`,
    //        `E_VRAM_WDDM_SPILL` fires using lower bound, NO `E_DRAFTER_VRAM_SQUEEZE`.
    let glm5_unverified = dir.join("glm5-mtp-unverified.gguf");
    write_gguf(
        &glm5_unverified,
        &meta_std,
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
            ("blk.2.indexer_q.weight", GgmlType::F16, &[128, 512], &z_iq),
            ("blk.2.indexer_weights.weight", GgmlType::F16, &[128, 4], &z_iw),
        ],
    );
    let insp_unv = inspect_model_headers(&glm5_unverified, None).unwrap();
    assert_eq!(insp_unv.inline_mtp_aux, InlineMtpAuxSpec::Unavailable);
    assert_eq!(insp_unv.inline_mtp_aux.checked_bytes(Some(8193), 1), None);

    let trunk_kv_unv = checked_kv_residency_bytes(&insp_unv.kv_topology, 8193, 1, 512, None).unwrap();
    let lower_bound_unv = insp_unv.inventory.resident_weight_bytes + trunk_kv_unv + SCRATCH_BYTES;

    // 3a. Verified usable budget equal to trunk-only lower bound: Unknown (never Fits / AUTO_TUNED).
    let rep_unv_eq = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(8193), ..CheckRequest::for_cli(glm5_unverified.clone()) },
        || linux_probe(linux_total_for_usable(lower_bound_unv)),
        None,
    );
    assert_eq!(rep_unv_eq.memory.kv_bytes, None);
    assert_eq!(rep_unv_eq.memory.total_bytes, None);
    assert_eq!(rep_unv_eq.memory.fit, FitStatus::Unknown);
    assert_eq!(rep_unv_eq.status, Severity::SuboptimalFallback);
    assert!(rep_unv_eq.diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE"));
    assert!(rep_unv_eq.diagnostics.iter().all(|d| d.code != "E_VRAM_WDDM_SPILL" && d.code != "E_DRAFTER_VRAM_SQUEEZE"));

    // 3b. Verified WDDM usable budget below trunk-only lower bound: Exceeds + WDDM spill, no squeeze.
    let rep_unv_wddm = inspect_and_diagnose_with(
        &CheckRequest { ctx_tokens: Some(8193), ..CheckRequest::for_cli(glm5_unverified) },
        || wddm_probe(wddm_total_for_usable(lower_bound_unv - (1u64 << 20))),
        None,
    );
    assert_eq!(rep_unv_wddm.memory.kv_bytes, None);
    assert_eq!(rep_unv_wddm.memory.total_bytes, None);
    assert_eq!(rep_unv_wddm.memory.fit, FitStatus::Exceeds);
    assert_eq!(rep_unv_wddm.status, Severity::Blocked);
    assert!(rep_unv_wddm.diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE"));
    assert!(rep_unv_wddm.diagnostics.iter().any(|d| d.code == "E_VRAM_WDDM_SPILL" && d.severity == Severity::Blocked));
    assert!(rep_unv_wddm.diagnostics.iter().all(|d| d.code != "E_DRAFTER_VRAM_SQUEEZE"));

    // 4. Declared-two / present-one GLM5 fixture: slot 1 (`blk.2`) complete (including `indexer_weights`),
    //    slot 2 (`blk.3`) has Q/K indexer sidecars WITHOUT `blk.3.nextn.eh_proj.weight` (loader stops at slot 1).
    //    Must bill ONLY slot 1 (`18_874_368 + 8_388_608 B`), zero phantom second-slot residency.
    let glm5_two_decl_one_present = dir.join("glm5-mtp-decl2-pres1.gguf");
    write_gguf(
        &glm5_two_decl_one_present,
        &glm5_base_meta(4, 2, 4, None),
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
            ("blk.2.indexer_q.weight", GgmlType::F16, &[128, 512], &z_iq),
            ("blk.2.indexer_k.weight", GgmlType::F16, &[128, 128], &z_ik),
            ("blk.2.indexer_weights.weight", GgmlType::F16, &[128, 4], &z_iw),
            ("blk.3.indexer_q.weight", GgmlType::F16, &[128, 512], &z_iq),
            ("blk.3.indexer_k.weight", GgmlType::F16, &[128, 128], &z_ik),
        ],
    );
    let insp_d2p1 = inspect_model_headers(&glm5_two_decl_one_present, None).unwrap();
    assert_eq!(
        insp_d2p1.inline_mtp_aux.checked_bytes(Some(8193), 1),
        Some(18_874_368 + 8_388_608)
    );

    // 5. GLM5 active slot without `indexer_q.weight` (even with `index_head_count > 0`) and
    //    active slot with `index_head_count = 0` + stray indexer tensors both bill latent-only.
    let glm5_no_q = dir.join("glm5-mtp-no-idxq.gguf");
    write_gguf(
        &glm5_no_q,
        &meta_std,
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
        ],
    );
    let insp_no_q = inspect_model_headers(&glm5_no_q, None).unwrap();
    assert_eq!(insp_no_q.inline_mtp_aux.checked_bytes(Some(8193), 1), Some(18_874_368));

    let glm5_zero_heads = dir.join("glm5-mtp-zero-idx-heads.gguf");
    write_gguf(
        &glm5_zero_heads,
        &glm5_base_meta(3, 1, 0, None),
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &z_emb),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &z_eh),
            ("blk.2.indexer_q.weight", GgmlType::F16, &[128, 512], &z_iq),
            ("blk.2.indexer_k.weight", GgmlType::F16, &[128, 128], &z_ik),
            ("blk.2.indexer_weights.weight", GgmlType::F16, &[128, 4], &z_iw),
        ],
    );
    let insp_zero_h = inspect_model_headers(&glm5_zero_heads, None).unwrap();
    assert_eq!(insp_zero_h.inline_mtp_aux.checked_bytes(Some(8193), 1), Some(18_874_368));

    // 6. `glm4_moe_lite` declared-2 / present-1 (slot 2 missing `eh_proj`) bills 1 latent block only.
    let glm4_d2p1 = dir.join("glm4-moe-lite-decl2-pres1.gguf");
    write_gguf(
        &glm4_d2p1,
        &[
            ("general.architecture", Value::String("glm4_moe_lite".into())),
            ("glm4_moe_lite.block_count", Value::U32(4)),
            ("glm4_moe_lite.nextn_predict_layers", Value::U32(2)),
            ("glm4_moe_lite.embedding_length", Value::U32(128)),
            ("glm4_moe_lite.attention.head_count", Value::U32(2)),
            ("glm4_moe_lite.attention.head_count_kv", Value::U32(2)),
            ("glm4_moe_lite.attention.kv_lora_rank", Value::U32(512)),
            ("glm4_moe_lite.rope.dimension_count", Value::U32(64)),
        ],
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &vec![0u8; 2 << 20]),
        ],
    );
    let insp_g4_d2p1 = inspect_model_headers(&glm4_d2p1, None).unwrap();
    assert_eq!(insp_g4_d2p1.inline_mtp_aux.checked_bytes(Some(8193), 1), Some(18_874_368));

    // 7. Sealed-capable non-MLA checkpoint with `Unavailable` active MTP aux under `--kv-quant auto`:
    //    must NOT coerce `aux == 0` to pick a mode; keeps `kv_quant.resolved == None` & `fit == Unknown`.
    let sealed_unv = dir.join("llama-sealed-mtp-unverified-auto.gguf");
    write_gguf(
        &sealed_unv,
        &[
            ("general.architecture", Value::String("llama".into())),
            ("llama.block_count", Value::U32(3)),
            ("llama.nextn_predict_layers", Value::U32(1)),
            ("llama.embedding_length", Value::U32(256)),
            ("llama.attention.head_count", Value::U32(4)),
            ("llama.attention.head_count_kv", Value::U32(2)),
            ("llama.attention.key_length", Value::U32(64)),
            ("llama.attention.value_length", Value::U32(64)),
        ],
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.0.attn_q.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[1024, 1024], &vec![0u8; 2 << 20]),
        ],
    );
    let mut insp_sealed = inspect_model_headers(&sealed_unv, None).unwrap();
    insp_sealed.inline_mtp_aux = InlineMtpAuxSpec::Unavailable;
    let rep_sealed_auto = assemble_report(
        &CheckRequest {
            ctx_tokens: Some(4096),
            kv_quant: Some(reference::kvcache::Quant::Auto),
            ..CheckRequest::for_cli(sealed_unv)
        },
        &insp_sealed,
        || linux_probe(linux_total_for_usable(2u64 << 30)),
    );
    assert_eq!(rep_sealed_auto.kv_quant.resolved, None);
    assert_eq!(rep_sealed_auto.memory.kv_bytes, None);
    assert_eq!(rep_sealed_auto.memory.total_bytes, None);
    assert_eq!(rep_sealed_auto.memory.fit, FitStatus::Unknown);
    assert_eq!(rep_sealed_auto.status, Severity::SuboptimalFallback);
    assert!(rep_sealed_auto.diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE"));
}

#[test]
fn preflight_check_header_safety_mla_bypass_unified_guarded_emitter() {
    let dir = TmpPath::dir("delta-mla-emitter", "shared");
    let mla_gguf = dir.join("mla-tiny.gguf");
    let mla_meta: &[(&str, Value)] = &[
        ("general.architecture", Value::String("deepseek2".into())),
        ("deepseek2.block_count", Value::U32(1)),
        ("deepseek2.embedding_length", Value::U32(64)),
        ("deepseek2.feed_forward_length", Value::U32(64)),
        ("deepseek2.expert_count", Value::U32(2)),
        ("deepseek2.expert_used_count", Value::U32(1)),
        ("deepseek2.attention.head_count", Value::U32(1)),
        ("deepseek2.attention.head_count_kv", Value::U32(1)),
        ("deepseek2.attention.key_length", Value::U32(64)),
        ("deepseek2.attention.value_length", Value::U32(32)),
        ("deepseek2.attention.kv_lora_rank", Value::U32(16)),
        ("deepseek2.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("deepseek2.rope.dimension_count", Value::U32(32)),
    ];
    let z64_16 = vec![0u8; 64 * 16 * 4];
    let z64 = vec![0u8; 64 * 4];
    let z64_64 = vec![0u8; 64 * 64 * 4];
    let z64_48 = vec![0u8; 64 * 48 * 4];
    let z16 = vec![0u8; 16 * 4];
    let z16_64 = vec![0u8; 16 * 64 * 4];
    let z32_64 = vec![0u8; 32 * 64 * 4];
    write_gguf(
        &mla_gguf,
        mla_meta,
        &[
            ("token_embd.weight", GgmlType::F32, &[64, 16], &z64_16),
            ("output_norm.weight", GgmlType::F32, &[64], &z64),
            ("blk.0.attn_norm.weight", GgmlType::F32, &[64], &z64),
            ("blk.0.attn_q.weight", GgmlType::F32, &[64, 64], &z64_64),
            ("blk.0.attn_kv_a_mqa.weight", GgmlType::F32, &[64, 48], &z64_48),
            ("blk.0.attn_kv_a_norm.weight", GgmlType::F32, &[16], &z16),
            ("blk.0.attn_kv_b.weight", GgmlType::F32, &[16, 64], &z16_64),
            ("blk.0.attn_output.weight", GgmlType::F32, &[32, 64], &z32_64),
            ("blk.0.ffn_norm.weight", GgmlType::F32, &[64], &z64),
            ("blk.0.ffn_gate.weight", GgmlType::F32, &[64, 64], &z64_64),
            ("blk.0.ffn_up.weight", GgmlType::F32, &[64, 64], &z64_64),
            ("blk.0.ffn_down.weight", GgmlType::F32, &[64, 64], &z64_64),
        ],
    );
    let model = crate::gguf::Gguf::open(&mla_gguf, crate::Device::Cpu)
        .unwrap()
        .load_model()
        .unwrap();

    // 1. Raw `resolve_kv_config` notice string remains verbatim unchanged (`preflight: note: ...`).
    let tq4_cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() };
    let (raw_cfg, raw_notice) = resolve_kv_config(&model, tq4_cfg);
    assert_eq!(raw_cfg.quant, None);
    let raw_msg = raw_notice.expect("expected raw MLA bypass notice");
    assert!(raw_msg.starts_with("preflight: note: --kv-quant tq4 bypassed on compressed MLA latent cache"));

    // 2. BOTH `kvcache::resolve_kv_config_with_notice_to` and `offload::cli::resolve_mla_bypass_with_hook_to`
    //    produce byte-identical single-line output.
    let mut buf_kv = Vec::new();
    let mut buf_offload = Vec::new();
    let r_kv = resolve_kv_config_with_notice_to(&model, tq4_cfg, &mut buf_kv);
    let r_off = resolve_mla_bypass_with_hook_to(&model, tq4_cfg, &mut buf_offload);
    assert_eq!(r_kv.quant, None);
    assert_eq!(r_off.quant, None);
    let out_kv = String::from_utf8(buf_kv).unwrap();
    let out_off = String::from_utf8(buf_offload).unwrap();
    assert_eq!(out_kv, out_off, "both entry points must emit identical output");
    assert_eq!(out_kv.lines().count(), 1);
    assert!(out_kv.starts_with("check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS: --kv-quant tq4 bypassed on compressed MLA latent cache"));
    assert!(out_kv.contains("| fix: omit --kv-quant on MLA checkpoints or use dense bf16/f16"));

    // 3. Re-entry suppression: while `HOOK_ACTIVE` guard is held, BOTH entry points emit 0 bytes.
    let guard = diag_hook::enter_guard().expect("guard should be free");
    let mut suppressed_kv = Vec::new();
    let mut suppressed_off = Vec::new();
    assert_eq!(resolve_kv_config_with_notice_to(&model, tq4_cfg, &mut suppressed_kv).quant, None);
    assert_eq!(resolve_mla_bypass_with_hook_to(&model, tq4_cfg, &mut suppressed_off).quant, None);
    assert!(suppressed_kv.is_empty(), "kvcache entry point bypassed HOOK_ACTIVE");
    assert!(suppressed_off.is_empty(), "offload entry point bypassed HOOK_ACTIVE");
    drop(guard);

    // 4. Silence on `--kv-quant auto` through BOTH entry points.
    let auto_cfg = KvCacheConfig { quant: Some(KvQuant::Auto), ..Default::default() };
    let mut auto_kv = Vec::new();
    let mut auto_off = Vec::new();
    let _ = resolve_kv_config_with_notice_to(&model, auto_cfg, &mut auto_kv);
    let _ = resolve_mla_bypass_with_hook_to(&model, auto_cfg, &mut auto_off);
    assert!(auto_kv.is_empty());
    assert!(auto_off.is_empty());
}
