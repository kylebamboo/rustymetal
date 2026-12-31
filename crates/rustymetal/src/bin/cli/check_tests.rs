#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::tmp_path::TmpPath;
use kernels::metal::host::probe::{
    CudaDriverModel, CudaProbeProps, CudaRouteKind, DeviceProbeProps, MetalProbeProps,
};
use rustymetal::json::{self, Json};
use rustymetal::preflight::check::inspect_with_probe_and_overrides;
use rustymetal::safetensors::encode_raw_safetensors;

fn make_tiny_mtp_pack(name: &str, arch: &str) -> TmpPath {
    let dir = TmpPath::dir("bin-check-mtp", name);
    let cfg = format!(
        r#"{{"model_type":"{arch}","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"intermediate_size":256,"vocab_size":32}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let s0 = encode_raw_safetensors(
        &[("model.embed_tokens.weight", "BF16", &[4, 4], &[0u8; 32])],
        &[],
    )
    .unwrap();
    let sm = encode_raw_safetensors(
        &[("mtp.0.head.weight", "BF16", &[4, 4], &[0u8; 32])],
        &[],
    )
    .unwrap();
    std::fs::write(dir.join("layer-0.safetensors"), &s0).unwrap();
    std::fs::write(dir.join("mtp-0.safetensors"), &sm).unwrap();
    let manifest = format!(
        r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{}}},{{"path":"mtp-0.safetensors","size":{}}}]}}"#,
        s0.len(),
        sm.len()
    );
    std::fs::write(dir.join(".sushi-pull.json"), manifest).unwrap();
    dir
}

#[test]
fn check_json_inline_mtp_squeeze_backends() {
    let pack = make_tiny_mtp_pack("qwen3", "qwen3");
    let args = vec![
        pack.display().to_string(),
        "--ctx-size".into(),
        "256".into(),
        "--json".into(),
    ];

    let gib16 = 16u64 << 30;
    let wddm_probe = || {
        DeviceProbeProps::Cuda(CudaProbeProps {
            sm_major: Some(12),
            sm_minor: Some(0),
            driver_version: Some(12080),
            ptx_version: Some((8, 7)),
            total_mem_bytes: Some(gib16),
            driver_model: CudaDriverModel::WindowsWddm,
            route_kind: Some(CudaRouteKind::JitPtx),
            effective_target_verified: true,
            ..Default::default()
        })
    };
    let linux_probe = || {
        DeviceProbeProps::Cuda(CudaProbeProps {
            sm_major: Some(12),
            sm_minor: Some(0),
            driver_version: Some(12080),
            ptx_version: Some((8, 7)),
            total_mem_bytes: Some(gib16),
            driver_model: CudaDriverModel::Linux,
            route_kind: Some(CudaRouteKind::JitPtx),
            effective_target_verified: true,
            ..Default::default()
        })
    };
    let metal_probe = || {
        DeviceProbeProps::Metal(MetalProbeProps {
            apple10: Some(true),
            metal4: Some(true),
            wired_limit_mb: Some(14090),
            physical_memory_bytes: Some(gib16),
            ..Default::default()
        })
    };

    // 1. WDDM spill where base fits (13.0 GiB base + 1.0 GiB inline MTP = 14.0 GiB resident; +512 MiB scratch + KV > 14090 MiB usable).
    let (out, err, code) = execute_with(&args, |req| {
        inspect_with_probe_and_overrides(req, wddm_probe, Some((14u64 << 30, 1u64 << 30)), 0)
    });
    assert_eq!(code, 1);
    assert!(err.is_empty());
    assert!(out.ends_with('\n') && out.lines().count() == 1);
    let doc = json::parse(out.trim()).unwrap();
    assert_eq!(doc.get("schema_version").and_then(Json::as_u64), Some(1));
    assert_eq!(doc.get("status").and_then(Json::as_str), Some("BLOCKED"));
    let mem = doc.get("memory").unwrap();
    assert_eq!(mem.get("mtp_weight_bytes").and_then(Json::as_u64), Some(1u64 << 30));
    assert_eq!(mem.get("fit").and_then(Json::as_str), Some("exceeds"));
    let diags = doc.get("diagnostics").and_then(Json::as_array).unwrap();
    assert_eq!(diags[0].get("code").and_then(Json::as_str), Some("E_VRAM_WDDM_SPILL"));
    assert_eq!(diags[0].get("severity").and_then(Json::as_str), Some("BLOCKED"));
    assert_eq!(diags[1].get("code").and_then(Json::as_str), Some("E_DRAFTER_VRAM_SQUEEZE"));
    assert_eq!(diags[1].get("severity").and_then(Json::as_str), Some("SUBOPTIMAL_FALLBACK"));
    assert!(
        diags[1]
            .get("message")
            .and_then(Json::as_str)
            .unwrap()
            .contains("use --no-mtp (-1024 MiB) or --no-mtp --draft-head <dflash2-path>")
    );

    // 2. CUDA Linux: BLOCKED E_DRAFTER_VRAM_SQUEEZE, exit 1, NO WDDM code, nonzero aux changes savings.
    let (out_l, err_l, code_l) = execute_with(&args, |req| {
        inspect_with_probe_and_overrides(
            req,
            linux_probe,
            Some((15u64 << 30, 1u64 << 30)),
            64u64 << 20,
        )
    });
    assert_eq!(code_l, 1);
    assert!(err_l.is_empty());
    let doc_l = json::parse(out_l.trim()).unwrap();
    let diags_l = doc_l.get("diagnostics").and_then(Json::as_array).unwrap();
    assert_eq!(diags_l[0].get("code").and_then(Json::as_str), Some("E_DRAFTER_VRAM_SQUEEZE"));
    assert_eq!(diags_l[0].get("severity").and_then(Json::as_str), Some("BLOCKED"));
    assert!(diags_l.iter().all(|d| d.get("code").and_then(Json::as_str) != Some("E_VRAM_WDDM_SPILL")));
    assert!(
        diags_l[0]
            .get("message")
            .and_then(Json::as_str)
            .unwrap()
            .contains("-1088 MiB")
    );

    // 3. Metal UMA: BLOCKED E_DRAFTER_VRAM_SQUEEZE, exit 1, NO WDDM code.
    let (out_m, err_m, code_m) = execute_with(&args, |req| {
        inspect_with_probe_and_overrides(req, metal_probe, Some((14u64 << 30, 1u64 << 30)), 0)
    });
    assert_eq!(code_m, 1);
    assert!(err_m.is_empty());
    let doc_m = json::parse(out_m.trim()).unwrap();
    let diags_m = doc_m.get("diagnostics").and_then(Json::as_array).unwrap();
    assert_eq!(diags_m[0].get("code").and_then(Json::as_str), Some("E_DRAFTER_VRAM_SQUEEZE"));
    assert_eq!(diags_m[0].get("severity").and_then(Json::as_str), Some("BLOCKED"));

    // 4. Base-only WDDM spill (base 15 GiB > usable) has ONLY WDDM blocker, NO squeeze.
    let (out_b, _, code_b) = execute_with(&args, |req| {
        inspect_with_probe_and_overrides(req, wddm_probe, Some((16u64 << 30, 1u64 << 30)), 0)
    });
    assert_eq!(code_b, 1);
    let doc_b = json::parse(out_b.trim()).unwrap();
    let diags_b = doc_b.get("diagnostics").and_then(Json::as_array).unwrap();
    assert_eq!(diags_b[0].get("code").and_then(Json::as_str), Some("E_VRAM_WDDM_SPILL"));
    assert!(diags_b.iter().all(|d| d.get("code").and_then(Json::as_str) != Some("E_DRAFTER_VRAM_SQUEEZE")));

    // 5. Fits and non-MTP control are both silent on squeeze (`mtp_weight_bytes == 0` for control).
    let (out_fit, _, code_fit) = execute_with(&args, |req| {
        inspect_with_probe_and_overrides(req, wddm_probe, Some((4u64 << 30, 1u64 << 30)), 0)
    });
    assert_eq!(code_fit, 0);
    let doc_fit = json::parse(out_fit.trim()).unwrap();
    assert!(doc_fit
        .get("diagnostics")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .all(|d| d.get("code").and_then(Json::as_str) != Some("E_DRAFTER_VRAM_SQUEEZE")));

    let (out_ctrl, _, code_ctrl) = execute_with(&args, |req| {
        inspect_with_probe_and_overrides(req, wddm_probe, Some((14u64 << 30, 0)), 0)
    });
    assert_eq!(code_ctrl, 1);
    let doc_ctrl = json::parse(out_ctrl.trim()).unwrap();
    assert_eq!(doc_ctrl.get("memory").unwrap().get("mtp_weight_bytes").and_then(Json::as_u64), Some(0));
    assert!(doc_ctrl
        .get("diagnostics")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .all(|d| d.get("code").and_then(Json::as_str) != Some("E_DRAFTER_VRAM_SQUEEZE")));
}
