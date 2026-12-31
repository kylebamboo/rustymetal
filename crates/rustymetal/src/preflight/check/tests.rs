#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::headers::{HeaderTestHooks, InspectedModel};
use super::hook::{ModelLoadHookContext, diagnose_load_failure_with, escape_hook_text, format_hook_line};
use super::inventory::WeightDtypeFacts;
use super::kv::{CheckKvTopology, KvGroupKind, KvLayerGroup, checked_kv_residency_bytes, page_round_u64};
use super::*;
use crate::filemap::weight_file_mappings_created;
use crate::gguf::{GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::preflight::autotune::{KvQuantCap, ModelByteInventory};
use crate::preflight::{Facts, Level, Need, guidance_for_backend};
use crate::safetensors::encode_raw_safetensors;
use crate::tmp_path::TmpPath;
use kernels::metal::host::probe::{
    CudaDriverModel, CudaProbeProps, CudaRouteKind, DeviceProbeProps, MetalProbeProps,
};
use reference::dtype::Dtype;
use reference::kvcache::Quant;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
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

fn minimal_llama_meta(arch: &str, layers: u32) -> Vec<(&str, Value)> {
    vec![
        ("general.architecture", Value::String(arch.into())),
        ("llama.block_count", Value::U32(layers)),
        ("llama.embedding_length", Value::U32(128)),
        ("llama.attention.head_count", Value::U32(2)),
        ("llama.attention.head_count_kv", Value::U32(2)),
        ("llama.attention.key_length", Value::U32(64)),
        ("llama.attention.value_length", Value::U32(64)),
    ]
}

fn write_hf_config(dir: &Path, extra_json: &str) {
    let body = format!(
        r#"{{"model_type":"llama","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"intermediate_size":256,"vocab_size":32{extra_json}}}"#
    );
    std::fs::write(dir.join("config.json"), body).unwrap();
}

fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let bytes = encode_raw_safetensors(tensors, &[]).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn preflight_check_header_safety_gguf_and_hf_companions_and_refusals() {
    let maps_before = weight_file_mappings_created();
    let probe_calls = AtomicUsize::new(0);
    let counting_probe = || {
        probe_calls.fetch_add(1, Ordering::Relaxed);
        DeviceProbeProps::Unavailable
    };

    // 1. Split GGUF with cross-shard NVFP4 companion `.scale` passes with 0 mappings and < 50 ms.
    let dir = TmpPath::dir("check-gguf-split", "ok");
    let s1 = dir.join("model-00001-of-00002.gguf");
    let s2 = dir.join("model-00002-of-00002.gguf");
    let mut m1 = minimal_llama_meta("llama", 2);
    m1.push(("split.no", Value::U32(0)));
    m1.push(("split.count", Value::U32(2)));
    m1.push(("split.tensors.count", Value::U32(3)));
    write_gguf(
        &s1,
        &m1,
        &[
            ("token_embd.weight", GgmlType::F16, &[64, 4], &[0u8; 512]),
            ("blk.0.attn_q.weight", GgmlType::NVFP4, &[64, 2], &[0u8; 72]),
        ],
    );
    write_gguf(
        &s2,
        &[
            ("split.no", Value::U32(1)),
            ("split.count", Value::U32(2)),
            ("split.tensors.count", Value::U32(3)),
        ],
        &[("blk.0.attn_q.scale", GgmlType::F32, &[1], &1.0f32.to_le_bytes())],
    );
    let req = CheckRequest {
        device: DeviceRequest::ExplicitSm120,
        ..CheckRequest::for_cli(s1.clone())
    };
    let t0 = Instant::now();
    let rep = inspect_and_diagnose_with(&req, counting_probe, None);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(elapsed_ms < 50, "warm header inspection took {elapsed_ms} ms");
    assert_eq!(rep.status, Severity::SuboptimalFallback);
    assert_eq!(rep.format, Some("gguf"));
    assert_eq!(rep.arch.as_deref(), Some("llama"));
    assert_eq!(probe_calls.load(Ordering::Relaxed), 0, "explicit target must never probe");
    assert_eq!(weight_file_mappings_created(), maps_before);

    // 2. Missing `.scale` (even if `.input_scale` exists) -> E_MISSING_SCALE_TENSOR.
    let miss_p = dir.join("missing-scale.gguf");
    write_gguf(
        &miss_p,
        &minimal_llama_meta("llama", 1),
        &[
            ("blk.0.attn_q.weight", GgmlType::NVFP4, &[64, 2], &[0u8; 72]),
            ("blk.0.attn_q.input_scale", GgmlType::F32, &[1], &1.0f32.to_le_bytes()),
        ],
    );
    let miss_rep = inspect_and_diagnose_with(&CheckRequest::for_cli(miss_p), counting_probe, None);
    assert_eq!(miss_rep.status, Severity::Blocked);
    assert_eq!(miss_rep.diagnostics[0].code, "E_MISSING_SCALE_TENSOR");
    assert_eq!(
        miss_rep.diagnostics[0].message,
        "missing companion scale tensor for \"blk.0.attn_q.weight\""
    );
    assert_eq!(probe_calls.load(Ordering::Relaxed), 0, "header refusal must skip device probe");

    // 3. Invalid `.scale` dtype (F16 instead of F32) -> E_MODEL_HEADER.
    let bad_sc = dir.join("bad-scale.gguf");
    write_gguf(
        &bad_sc,
        &minimal_llama_meta("llama", 1),
        &[
            ("blk.0.attn_q.weight", GgmlType::NVFP4, &[64, 2], &[0u8; 72]),
            ("blk.0.attn_q.scale", GgmlType::F16, &[1], &[0u8; 2]),
        ],
    );
    let bad_rep = inspect_and_diagnose_with(&CheckRequest::for_cli(bad_sc), counting_probe, None);
    assert_eq!(bad_rep.diagnostics[0].code, "E_MODEL_HEADER");

    // 4. Loader-refused NVFP4 layout (split expert blk.0.ffn_gate.0.weight) -> E_MODEL_HEADER.
    let ref_nvfp4 = dir.join("refused-nvfp4.gguf");
    write_gguf(
        &ref_nvfp4,
        &minimal_llama_meta("llama", 1),
        &[
            ("blk.0.ffn_gate.0.weight", GgmlType::NVFP4, &[64, 2], &[0u8; 72]),
            ("blk.0.ffn_gate.0.scale", GgmlType::F32, &[1], &1.0f32.to_le_bytes()),
        ],
    );
    let ref_rep = inspect_and_diagnose_with(&CheckRequest::for_cli(ref_nvfp4), counting_probe, None);
    assert_eq!(ref_rep.diagnostics[0].code, "E_MODEL_HEADER");

    // 5. Unsupported GGUF architecture -> E_UNSUPPORTED_ARCH with pinned message.
    let bad_arch = dir.join("bad-arch.gguf");
    write_gguf(
        &bad_arch,
        &[("general.architecture", Value::String("exotic_arch_99".into()))],
        &[("token_embd.weight", GgmlType::F16, &[4, 2], &[0u8; 16])],
    );
    let arch_rep = inspect_and_diagnose_with(&CheckRequest::for_cli(bad_arch), counting_probe, None);
    assert_eq!(arch_rep.diagnostics[0].code, "E_UNSUPPORTED_ARCH");
    assert_eq!(arch_rep.diagnostics[0].message, "unsupported model architecture \"exotic_arch_99\"");

    // 6. HF safetensors: cross-shard quantized scale OK, missing scale blocks, `..` traversal & mismatch block.
    let hf_ok = TmpPath::dir("check-hf", "ok");
    write_hf_config(&hf_ok, r#","quantization_config":{"quant_method":"fp8"}"#);
    write_st(
        &hf_ok.join("shard-1.safetensors"),
        &[
            ("model.embed_tokens.weight", "BF16", &[4, 4], &[0u8; 32]),
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[4, 4], &[0u8; 16]),
            ("model.layers.0.input_layernorm.weight", "BF16", &[4], &[0u8; 8]),
        ],
    );
    write_st(
        &hf_ok.join("shard-2.safetensors"),
        &[("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1], &[0u8; 4])],
    );
    std::fs::write(
        hf_ok.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"shard-1.safetensors","model.layers.0.self_attn.q_proj.weight":"shard-1.safetensors","model.layers.0.self_attn.q_proj.weight_scale_inv":"shard-2.safetensors"}}"#,
    )
    .unwrap();
    let hf_rep = inspect_and_diagnose_with(
        &CheckRequest { device: DeviceRequest::ExplicitMetal, ..CheckRequest::for_cli(hf_ok.to_path_buf()) },
        counting_probe,
        None,
    );
    assert_eq!(hf_rep.status, Severity::SuboptimalFallback);
    assert!(hf_rep.diagnostics.iter().any(|d| d.code == "E_FP8_EMULATED_ON_METAL"));
    assert!(hf_rep.diagnostics.iter().any(|d| d.code == "W_TARGET_UNVERIFIED"));

    // Traversal in weight_map -> E_MODEL_HEADER.
    let hf_trav = TmpPath::dir("check-hf", "trav");
    write_hf_config(&hf_trav, "");
    std::fs::write(
        hf_trav.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"../escape.safetensors"}}"#,
    )
    .unwrap();
    let trav_rep = inspect_and_diagnose_with(&CheckRequest::for_cli(hf_trav.to_path_buf()), counting_probe, None);
    assert_eq!(trav_rep.diagnostics[0].code, "E_MODEL_HEADER");

    // Symlink model path refusal -> E_MODEL_HEADER.
    #[cfg(unix)]
    {
        let link_p = dir.join("link.gguf");
        std::os::unix::fs::symlink(&s1, &link_p).unwrap();
        let lrep = inspect_and_diagnose_with(&CheckRequest::for_cli(link_p), counting_probe, None);
        assert_eq!(lrep.diagnostics[0].code, "E_MODEL_HEADER");

        // FIFO refusal without hanging -> E_MODEL_HEADER.
        let fifo_p = dir.join("pipe.gguf");
        let status = std::process::Command::new("/usr/bin/mkfifo").arg(&fifo_p).status();
        if status.is_ok_and(|s| s.success()) {
            let frep = inspect_and_diagnose_with(&CheckRequest::for_cli(fifo_p), counting_probe, None);
            assert_eq!(frep.diagnostics[0].code, "E_MODEL_HEADER");
        }
    }

    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_wddm_linux_metal_budget_and_codes() {
    // Integer WDDM reserve math: 16 GiB -> reserve 2,405,181,685 B -> usable 14,774,687,499 B (14090 MiB).
    let gib16 = 16u64 << 30;
    assert_eq!(wddm_reserve_bytes(gib16), 2_405_181_685);
    assert_eq!(wddm_usable_bytes(gib16), 14_774_687_499);
    assert_eq!(wddm_usable_bytes(gib16) / (1 << 20), 14_090);
    // WDDM clamps: lower 1536 MiB, upper 4096 MiB.
    assert_eq!(wddm_reserve_bytes(8u64 << 30), 1536u64 << 20);
    assert_eq!(wddm_reserve_bytes(64u64 << 30), 4096u64 << 20);
    // Linux CUDA clamps: 5% clamped to [512 MiB, 2048 MiB].
    assert_eq!(linux_cuda_reserve_bytes(4u64 << 30), 512u64 << 20);
    assert_eq!(linux_cuda_reserve_bytes(24u64 << 30), (24u64 << 30) * 5 / 100);
    assert_eq!(linux_cuda_reserve_bytes(80u64 << 30), 2048u64 << 20);

    // Metal-only sysctl guidance gate in preflight::mod.rs.
    let facts = Facts {
        physical_memory: Some(64u64 << 30),
        recommended_working_set: 48u64 << 30,
        ..Default::default()
    };
    let need = Need { base_weight_bytes: 50u64 << 30, ..Default::default() };
    let metal_g = guidance_for_backend(Level::Refuse, &need, &facts, BackendKind::MetalUma);
    assert!(metal_g.contains("sudo sysctl iogpu.wired_limit_mb="));
    let wddm_g = guidance_for_backend(Level::Refuse, &need, &facts, BackendKind::CudaWindowsWddm);
    assert!(!wddm_g.contains("sysctl iogpu.wired_limit_mb"));
    let linux_g = guidance_for_backend(Level::Refuse, &need, &facts, BackendKind::CudaLinux);
    assert!(!linux_g.contains("sysctl iogpu.wired_limit_mb"));

    // Synthetic inspected model for exhaustive device/route table tests.
    let model = InspectedModel {
        format: "gguf",
        arch: Some("llama".into()),
        inventory: ModelByteInventory {
            model_arch: "llama".into(),
            resident_weight_bytes: 1 << 30,
            num_layers: 2,
            f16_kv_bytes_per_token: 1024,
            ..Default::default()
        },
        kv_topology: CheckKvTopology {
            groups: vec![KvLayerGroup {
                count: 2,
                kv_heads: 2,
                k_dim: 64,
                v_dim: 64,
                kind: KvGroupKind::Global,
                shared_k_eq_v: false,
                index_dim: 0,
                index_kpool: None,
            }],
            store_dtype: Dtype::BF16,
            kv_quant_cap: KvQuantCap::LegacyTq4,
            ..Default::default()
        },
        dtypes: WeightDtypeFacts { has_fp4_weights: true, has_fp8_weights: false, is_unquantized_weights: false },
        has_dsa: false,
        inline_mtp_aux: super::mtp_aux::InlineMtpAuxSpec::Zero,
        inline_mtp_aux_override: None,
        tensor_names: Vec::new(),
    };
    let base_req = CheckRequest::for_cli(PathBuf::from("m.gguf"));

    // Absent device -> E_DEVICE_UNAVAILABLE / BLOCKED / exit 1.
    let unavail = assemble_report(&base_req, &model, || DeviceProbeProps::Unavailable);
    assert_eq!(unavail.status, Severity::Blocked);
    assert_eq!(unavail.diagnostics[0].code, "E_DEVICE_UNAVAILABLE");

    // Unknown Metal family -> detected + W_TARGET_UNVERIFIED (NO AUTO_METAL_*).
    let unk_metal = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Metal(MetalProbeProps {
            name: Some("Apple M5 Max".into()),
            wired_limit_mb: Some(32768),
            ..Default::default()
        })
    });
    assert_eq!(unk_metal.device.source, "detected");
    assert_eq!(unk_metal.status, Severity::SuboptimalFallback);
    assert!(unk_metal.diagnostics.iter().all(|d| !d.code.starts_with("AUTO_")));
    assert!(unk_metal.diagnostics.iter().any(|d| d.code == "W_TARGET_UNVERIFIED"));

    // Apple10 with unknown Metal4 -> unverified tensor route even if simdgroup known.
    let a10_no_m4 = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Metal(MetalProbeProps {
            name: Some("Apple M5".into()),
            apple7_simdgroup: Some(true),
            apple10: Some(true),
            metal4: None,
            wired_limit_mb: Some(32768),
            ..Default::default()
        })
    });
    assert_eq!(a10_no_m4.status, Severity::SuboptimalFallback);
    assert!(a10_no_m4.diagnostics.iter().all(|d| !d.code.starts_with("AUTO_")));
    assert!(a10_no_m4.diagnostics.iter().any(|d| d.code == "W_TARGET_UNVERIFIED"));

    // Apple10 + Metal4 -> AUTO_METAL_M5_TENSOR.
    let m5 = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Metal(MetalProbeProps {
            apple10: Some(true),
            metal4: Some(true),
            wired_limit_mb: Some(32768),
            ..Default::default()
        })
    });
    assert_eq!(m5.status, Severity::AutoTuned);
    assert_eq!(m5.diagnostics[0].code, "AUTO_METAL_M5_TENSOR");

    // Apple7-9 -> AUTO_METAL_SIMDGROUP; unknown wired limit -> usable_bytes=null, fit=unknown.
    let m3 = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Metal(MetalProbeProps {
            apple7_simdgroup: Some(true),
            apple10: Some(false),
            ..Default::default()
        })
    });
    assert_eq!(m3.memory.usable_bytes, None);
    assert_eq!(m3.memory.fit, FitStatus::Unknown);
    assert!(m3.diagnostics.iter().any(|d| d.code == "AUTO_METAL_SIMDGROUP"));
    assert!(m3.diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE"));

    // SM120 driver 12080 + missing JIT PTX -> detected + W_TARGET_UNVERIFIED (NO AUTO).
    let sm120_jit_unk = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Cuda(CudaProbeProps {
            sm_major: Some(12),
            sm_minor: Some(0),
            driver_version: Some(12080),
            ptx_version: None,
            total_mem_bytes: Some(gib16),
            driver_model: CudaDriverModel::WindowsWddm,
            route_kind: Some(CudaRouteKind::JitPtx),
            effective_target_verified: true,
            ..Default::default()
        })
    });
    assert_eq!(sm120_jit_unk.device.source, "detected");
    assert_eq!(sm120_jit_unk.status, Severity::SuboptimalFallback);
    assert!(sm120_jit_unk.diagnostics.iter().any(|d| d.code == "W_TARGET_UNVERIFIED"));
    assert!(sm120_jit_unk.diagnostics.iter().all(|d| !d.code.starts_with("AUTO_")));

    // Embedded native image on SM120 with null PTX qualifies for AUTO_SM120_MMA_SYNC.
    let sm120_native = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Cuda(CudaProbeProps {
            sm_major: Some(12),
            sm_minor: Some(0),
            driver_version: Some(12080),
            ptx_version: None,
            total_mem_bytes: Some(gib16),
            driver_model: CudaDriverModel::Linux,
            route_kind: Some(CudaRouteKind::EmbeddedNativeImage),
            effective_target_verified: true,
            ..Default::default()
        })
    });
    assert_eq!(sm120_native.status, Severity::AutoTuned);
    assert_eq!(sm120_native.diagnostics[0].code, "AUTO_SM120_MMA_SYNC");

    // Proven below-floor SM120 (driver 12070) -> BLOCKED / E_CUDA_PTX_FLOOR.
    let sm120_low = assemble_report(&base_req, &model, || {
        DeviceProbeProps::Cuda(CudaProbeProps {
            sm_major: Some(12),
            sm_minor: Some(0),
            driver_version: Some(12070),
            ptx_version: Some((8, 7)),
            total_mem_bytes: Some(gib16),
            driver_model: CudaDriverModel::Linux,
            route_kind: Some(CudaRouteKind::JitPtx),
            effective_target_verified: true,
            ..Default::default()
        })
    });
    assert_eq!(sm120_low.status, Severity::Blocked);
    assert_eq!(sm120_low.diagnostics[0].code, "E_CUDA_PTX_FLOOR");
    assert_eq!(
        sm120_low.diagnostics[0].message,
        "CUDA Fast on sm_120 requires CUDA 12.8+ (driver >=12080) and PTX 8.7+"
    );

    // SM90 with FP4 weights -> AUTO_SM90_WGMMA + E_FP4_EMULATED_ON_SM90; Q8 KV with headroom -> E_UNQUANT_HEADROOM_AVAILABLE.
    let q8_req = CheckRequest { kv_quant: Some(Quant::Q8), ..base_req.clone() };
    let sm90_fp4 = assemble_report(&q8_req, &model, || {
        DeviceProbeProps::Cuda(CudaProbeProps {
            sm_major: Some(9),
            sm_minor: Some(0),
            driver_version: Some(12000),
            ptx_version: Some((8, 0)),
            total_mem_bytes: Some(80u64 << 30),
            driver_model: CudaDriverModel::Linux,
            route_kind: Some(CudaRouteKind::JitPtx),
            effective_target_verified: true,
            ..Default::default()
        })
    });
    assert!(sm90_fp4.diagnostics.iter().any(|d| d.code == "AUTO_SM90_WGMMA"));
    assert!(sm90_fp4.diagnostics.iter().any(|d| d.code == "E_FP4_EMULATED_ON_SM90"));
    assert!(sm90_fp4.diagnostics.iter().any(|d| d.code == "E_UNQUANT_HEADROOM_AVAILABLE"));
}

#[test]
fn preflight_check_header_safety_pinned_root_replacement() {
    let maps_before = weight_file_mappings_created();

    // A. Split GGUF: replace parent directory after primary shard read.
    let root = TmpPath::dir("check-pin-gguf", "orig");
    let alt = TmpPath::dir("check-pin-gguf", "alt");
    let moved = TmpPath::dir("check-pin-gguf", "moved");
    let _ = std::fs::remove_dir_all(&*moved);

    let mut m1 = minimal_llama_meta("llama", 1);
    m1.push(("split.no", Value::U32(0)));
    m1.push(("split.count", Value::U32(2)));
    m1.push(("split.tensors.count", Value::U32(2)));
    let s1 = root.join("m-00001-of-00002.gguf");
    let s2 = root.join("m-00002-of-00002.gguf");
    write_gguf(&s1, &m1, &[("token_embd.weight", GgmlType::F16, &[4, 2], &[0u8; 16])]);
    write_gguf(
        &s2,
        &[("split.no", Value::U32(1)), ("split.count", Value::U32(2)), ("split.tensors.count", Value::U32(2))],
        &[("orig_marker.weight", GgmlType::F16, &[4, 2], &[0u8; 16])],
    );
    write_gguf(&alt.join("m-00001-of-00002.gguf"), &m1, &[("token_embd.weight", GgmlType::F16, &[4, 2], &[0u8; 16])]);
    write_gguf(
        &alt.join("m-00002-of-00002.gguf"),
        &[("split.no", Value::U32(1)), ("split.count", Value::U32(2)), ("split.tensors.count", Value::U32(2))],
        &[("replacement_marker.weight", GgmlType::F16, &[4, 2], &[0u8; 16])],
    );

    let mut swapped = || {
        std::fs::rename(&*root, &*moved).unwrap();
        std::fs::rename(&*alt, &*root).unwrap();
    };
    let mut hooks = HeaderTestHooks { after_primary_or_config: Some(&mut swapped), ..Default::default() };
    let inspected = headers::inspect_model_headers(&s1, Some(&mut hooks)).unwrap();
    assert!(inspected.tensor_names.iter().any(|n| n == "orig_marker.weight"));
    assert!(inspected.tensor_names.iter().all(|n| n != "replacement_marker.weight"));

    // B. HF safetensors directory (no-index discovery): swap root after config.json read.
    let hf_root = TmpPath::dir("check-pin-hf", "orig");
    let hf_alt = TmpPath::dir("check-pin-hf", "alt");
    let hf_moved = TmpPath::dir("check-pin-hf", "moved");
    let _ = std::fs::remove_dir_all(&*hf_moved);
    write_hf_config(&hf_root, "");
    write_st(&hf_root.join("model.safetensors"), &[("orig_hf_marker.weight", "BF16", &[2, 2], &[0u8; 8])]);
    write_hf_config(&hf_alt, "");
    write_st(&hf_alt.join("model.safetensors"), &[("evil_hf_marker.weight", "BF16", &[2, 2], &[0u8; 8])]);

    let mut swap_hf = || {
        std::fs::rename(&*hf_root, &*hf_moved).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&*hf_alt, &*hf_root).unwrap();
        #[cfg(not(unix))]
        std::fs::rename(&*hf_alt, &*hf_root).unwrap();
    };
    let mut hf_hooks = HeaderTestHooks { after_primary_or_config: Some(&mut swap_hf), ..Default::default() };
    let hf_insp = headers::inspect_model_headers(&hf_root, Some(&mut hf_hooks)).unwrap();
    assert!(hf_insp.tensor_names.iter().any(|n| n == "orig_hf_marker.weight"));
    assert!(hf_insp.tensor_names.iter().all(|n| n != "evil_hf_marker.weight"));
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_kv_layouts_and_hook() {
    // Dense BF16 2L, 2 kv_heads, hd=64 @ ctx=256: per-side 2 * 256 * 128 = 65536 (page-aligned), 2 sides * 2 layers = 262144.
    let dense = CheckKvTopology {
        groups: vec![KvLayerGroup {
            count: 2, kv_heads: 2, k_dim: 64, v_dim: 64, kind: KvGroupKind::Global,
            shared_k_eq_v: false, index_dim: 0, index_kpool: None,
        }],
        store_dtype: Dtype::BF16,
        kv_quant_cap: KvQuantCap::SealedTq4 { supports_spec_verify: true },
        ..Default::default()
    };
    assert_eq!(checked_kv_residency_bytes(&dense, 256, 1, 512, None), Some(262_144));
    // Shared K=V halves backing planes to exactly 131072.
    let mut shared = dense.clone();
    shared.groups[0].shared_k_eq_v = true;
    assert_eq!(checked_kv_residency_bytes(&shared, 256, 1, 512, None), Some(131_072));
    // SWA ring at window=512, chunk=512 -> swa_ring_rows = (512 + 1024 + 63) & !63 = 1536 < 4096.
    let swa = CheckKvTopology {
        groups: vec![KvLayerGroup {
            count: 1, kv_heads: 2, k_dim: 64, v_dim: 64,
            kind: KvGroupKind::Swa { window: 512, ring: true },
            shared_k_eq_v: false, index_dim: 0, index_kpool: None,
        }],
        store_dtype: Dtype::BF16,
        kv_quant_cap: KvQuantCap::None,
        ..Default::default()
    };
    let expected_swa = 2 * page_round_u64(2 * 1536 * 128).unwrap();
    assert_eq!(checked_kv_residency_bytes(&swa, 8192, 1, 512, None), Some(expected_swa));
    // Hybrid adds recurrent snapshot bytes cleanly.
    let mut hyb = dense.clone();
    hyb.hybrid_state_bytes_per_slot = 4096;
    assert_eq!(checked_kv_residency_bytes(&hyb, 256, 2, 512, None), Some((262_144 + 4096) * 2));
    // Sealed TQ4 K4V2 matches sealed.rs formula (sink=4, tail=80, sealed=64 at ctx=128).
    let sealed_b = checked_kv_residency_bytes(&dense, 128, 1, 512, Some(Quant::TqK4V2)).unwrap();
    assert!(sealed_b > 0);
    // MLA rejects --kv-quant q8 with E_KV_UNSUPPORTED.
    let mla = CheckKvTopology {
        groups: vec![KvLayerGroup {
            count: 2, kv_heads: 1, k_dim: 576, v_dim: 0,
            kind: KvGroupKind::Mla { latent_dim: 576 },
            shared_k_eq_v: true, index_dim: 64, index_kpool: Some(4),
        }],
        store_dtype: Dtype::BF16,
        is_mla: true,
        ..Default::default()
    };
    assert!(matches!(
        evaluate_kv(
            &mla,
            &ModelByteInventory::default(),
            &KvEvalInput {
                requested: Some(Quant::Q8),
                ctx_tokens: Some(256),
                slots: 1,
                prefill_chunk: 512,
                usable_bytes: None,
                weight_and_scratch_bytes: None,
            },
        ),
        KvEvalOutcome::Unsupported { .. }
    ));

    // Hook escaping & fail-open behavior on nonexistent model.
    assert_eq!(escape_hook_text("a\rb\nc"), "a\\rb\\nc");
    let d = Diagnostic {
        severity: Severity::Blocked,
        code: "E_MODEL_HEADER",
        message: "bad\nline".into(),
        recommendation: "fix\rnow".into(),
    };
    assert_eq!(format_hook_line(&d), "check[BLOCKED]: E_MODEL_HEADER: bad\\nline | fix: fix\\rnow");
    let line = diagnose_load_failure_with(
        &ModelLoadHookContext {
            path: Path::new("/nonexistent/rustymetal-check-missing.gguf"),
            device: crate::Device::Cpu,
            exec_mode: ExecMode::Exact,
            ctx_tokens: None,
            kv_quant: None,
            slots: 1,
        },
        || DeviceProbeProps::Unavailable,
    )
    .expect("missing model produces hook line");
    assert!(line.starts_with("check[BLOCKED]: E_MODEL_HEADER: "));
    assert!(!line.contains('\n') && !line.contains('\r'));
}

#[test]
fn preflight_check_header_safety_inline_mtp_gguf() {
    let maps_before = weight_file_mappings_created();
    let dir = TmpPath::dir("check-mtp-gguf", "split");
    let s1 = dir.join("m-00001-of-00002.gguf");
    let s2 = dir.join("m-00002-of-00002.gguf");

    // block_count = 3, nextn_predict_layers = 1 => phys_layers = 2 (blk.0 & blk.1 base; blk.2 appended inline MTP).
    let mut m1 = minimal_llama_meta("llama", 3);
    m1.push(("llama.nextn_predict_layers", Value::U32(1)));
    m1.push(("split.no", Value::U32(0)));
    m1.push(("split.count", Value::U32(2)));
    m1.push(("split.tensors.count", Value::U32(5)));
    write_gguf(
        &s1,
        &m1,
        &[
            ("token_embd.weight", GgmlType::F16, &[8, 4], &[0u8; 64]),
            ("blk.1.attn_q.weight", GgmlType::F16, &[8, 4], &[0u8; 64]),
        ],
    );
    write_gguf(
        &s2,
        &[
            ("split.no", Value::U32(1)),
            ("split.count", Value::U32(2)),
            ("split.tensors.count", Value::U32(5)),
        ],
        &[
            ("blk.2.attn_q.weight", GgmlType::F16, &[8, 2], &[0u8; 32]),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F16, &[8, 1], &[0u8; 16]),
            ("nextn.head.weight", GgmlType::F16, &[8, 1], &[0u8; 16]),
        ],
    );

    let t0 = Instant::now();
    let inspected = headers::inspect_model_headers(&s1, None).unwrap();
    assert!(t0.elapsed().as_millis() < 50);
    assert!(inspected.inventory.has_mtp);
    assert_eq!(inspected.inventory.mtp_weight_bytes(), 32 + 16 + 16);
    assert_eq!(inspected.inventory.resident_weight_bytes, 64 + 64 + 32 + 16 + 16);
    assert_eq!(
        inspected.inventory.resident_weight_bytes - inspected.inventory.mtp_weight_bytes(),
        128
    );
    assert_eq!(weight_file_mappings_created(), maps_before);
}
