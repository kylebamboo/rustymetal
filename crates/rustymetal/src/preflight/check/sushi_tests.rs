#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::headers::{HeaderTestHooks, InspectedModel, inspect_model_headers};
use super::inventory::WeightDtypeFacts;
use super::kv::{CheckKvTopology, KvGroupKind, KvLayerGroup};
use super::*;
use crate::filemap::weight_file_mappings_created;
use crate::preflight::autotune::{KvQuantCap, ModelByteInventory, RegionWeightBytes};
use crate::safetensors::encode_raw_safetensors;
use crate::tmp_path::TmpPath;
use kernels::metal::host::probe::{CudaDriverModel, CudaProbeProps, CudaRouteKind, DeviceProbeProps};
use reference::dtype::Dtype;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn write_cfg(dir: &Path, extra: &str) {
    let body = format!(
        r#"{{"model_type":"llama","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"intermediate_size":256,"vocab_size":32{extra}}}"#
    );
    std::fs::write(dir.join("config.json"), body).unwrap();
}

fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> u64 {
    let bytes = encode_raw_safetensors(tensors, &[]).unwrap();
    let len = bytes.len() as u64;
    std::fs::write(path, bytes).unwrap();
    len
}

fn write_manifest(dir: &Path, version: u64, rows: &[(&str, u64)], extra_row_fields: &str) {
    let mut items = Vec::new();
    for &(path, size) in rows {
        items.push(format!(r#"{{"path":"{path}","size":{size}{extra_row_fields}}}"#));
    }
    let body = format!(
        r#"{{"version":{version},"repo":"beamster/test","commit":"abcdef0","files":[{}]}}"#,
        items.join(",")
    );
    std::fs::write(dir.join(".sushi-pull.json"), body).unwrap();
}

#[test]
fn preflight_check_header_safety_sushi_complete_pack() {
    let maps_before = weight_file_mappings_created();
    for version in [1u64, 2u64] {
        let dir = TmpPath::dir("sushi-complete", &format!("v{version}"));
        std::fs::create_dir(dir.join("loop")).unwrap();
        write_cfg(&dir, r#","quantization_config":{"quant_method":"fp8"}"#);

        let s_trunk = write_st(
            &dir.join("trunk.safetensors"),
            &[("model.embed_tokens.weight", "BF16", &[4, 4], &[0u8; 32])],
        );
        let s_layer = write_st(
            &dir.join("layer-0.safetensors"),
            &[("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[4, 4], &[0u8; 16])],
        );
        let s_loop = write_st(
            &dir.join("loop/layer-1.safetensors"),
            &[("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1], &[0u8; 4])],
        );
        let s_ngram = write_st(
            &dir.join("ngram-0.safetensors"),
            &[("ngram.table.weight", "U8", &[8, 8], &[0u8; 64])],
        );
        let s_engram = write_st(
            &dir.join("engram-model-0.safetensors"),
            &[("engram.table.weight", "U8", &[4, 8], &[0u8; 32])],
        );
        let s_mtp = write_st(
            &dir.join("mtp-0.safetensors"),
            &[("mtp.0.proj.weight", "BF16", &[4, 4], &[0u8; 32])],
        );
        write_manifest(
            &dir,
            version,
            &[
                ("config.json", std::fs::metadata(dir.join("config.json")).unwrap().len()),
                ("trunk.safetensors", s_trunk),
                ("layer-0.safetensors", s_layer),
                ("loop/layer-1.safetensors", s_loop),
                ("ngram-0.safetensors", s_ngram),
                ("engram-model-0.safetensors", s_engram),
                ("mtp-0.safetensors", s_mtp),
            ],
            r#","inode":123,"mtime_ns":456"#,
        );
        // Optional HF index is still independently enforced.
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"trunk.safetensors"}}"#,
        )
        .unwrap();

        let t0 = Instant::now();
        for entry in [
            dir.to_path_buf(),
            dir.join("layer-0.safetensors"),
            dir.join("loop/layer-1.safetensors"),
        ] {
            let insp = inspect_model_headers(&entry, None).unwrap();
            assert_eq!(insp.inventory.resident_weight_bytes, 32 + 16 + 4 + 32);
            assert_eq!(insp.inventory.host_only_ple_bytes, 64 + 32);
            assert_eq!(insp.inventory.mtp_weight_bytes(), 32);
            assert!(insp.inventory.has_mtp);
        }
        assert!(t0.elapsed().as_millis() < 50);
    }
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_sushi_manifest_refusals() {
    let maps_before = weight_file_mappings_created();
    let probes = AtomicUsize::new(0);
    let check_refused = |p: &Path| {
        let rep = inspect_and_diagnose_with(
            &CheckRequest::for_cli(p.to_path_buf()),
            || {
                probes.fetch_add(1, Ordering::Relaxed);
                DeviceProbeProps::Unavailable
            },
            None,
        );
        assert_eq!(rep.status, Severity::Blocked, "expected BLOCKED for {}", p.display());
        assert_eq!(rep.diagnostics[0].code, "E_MODEL_HEADER");
        assert_eq!(rep.status.exit_code(), 1);
    };

    // 1. Missing manifest in recognized Sushi pack.
    let d1 = TmpPath::dir("sushi-refuse", "no-manifest");
    write_cfg(&d1, "");
    write_st(&d1.join("layer-0.safetensors"), &[("w", "BF16", &[2, 2], &[0u8; 8])]);
    check_refused(&d1);

    // 2. `.pull-incomplete` marker alongside valid manifest.
    let d2 = TmpPath::dir("sushi-refuse", "incomplete");
    write_cfg(&d2, "");
    let sz = write_st(&d2.join("layer-0.safetensors"), &[("w", "BF16", &[2, 2], &[0u8; 8])]);
    write_manifest(&d2, 2, &[("layer-0.safetensors", sz)], "");
    std::fs::write(d2.join(".pull-incomplete"), b"").unwrap();
    check_refused(&d2);

    // 3. Malformed JSON, unknown version, half seal pair, no declared shards, duplicate path, size mismatch, missing/extra shard.
    let d3 = TmpPath::dir("sushi-refuse", "bad-fields");
    write_cfg(&d3, "");
    let sz3 = write_st(&d3.join("layer-0.safetensors"), &[("w", "BF16", &[2, 2], &[0u8; 8])]);
    for bad in [
        "{not json".to_string(),
        format!(r#"{{"version":3,"files":[{{"path":"layer-0.safetensors","size":{sz3}}}]}}"#),
        format!(r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{sz3},"inode":1}}]}}"#),
        r#"{"version":2,"files":[{"path":"config.json","size":10}]}"#.to_string(),
        format!(r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{sz3}}},{{"path":"layer-0.safetensors","size":{sz3}}}]}}"#),
        format!(r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{}}}]}}"#, sz3 + 1),
        format!(r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{sz3}}},{{"path":"layer-1.safetensors","size":{sz3}}}]}}"#),
    ] {
        std::fs::write(d3.join(".sushi-pull.json"), bad).unwrap();
        check_refused(&d3);
    }

    // Extra discovered shard + nonexistent explicit pack shard.
    write_manifest(&d3, 2, &[("layer-0.safetensors", sz3)], "");
    write_st(&d3.join("extra.safetensors"), &[("x", "BF16", &[2, 2], &[0u8; 8])]);
    check_refused(&d3);
    std::fs::remove_file(d3.join("extra.safetensors")).unwrap();
    check_refused(&d3.join("layer-99.safetensors"));

    assert_eq!(probes.load(Ordering::Relaxed), 0, "header refusals must not call device probe");
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_sushi_loop_refusals() {
    let maps_before = weight_file_mappings_created();
    let d = TmpPath::dir("sushi-loop-refuse", "paths");
    write_cfg(&d, "");
    let sz = write_st(&d.join("layer-0.safetensors"), &[("w", "BF16", &[2, 2], &[0u8; 8])]);

    for bad_path in [
        ".", "..", "loop/../outside.safetensors", "loop\\shard.safetensors",
        "c:shard.safetensors", "/abs.safetensors", "loop/sub/shard.safetensors", "mtp/m.safetensors",
    ] {
        let raw = format!(
            r#"{{"version":2,"files":[{{"path":"layer-0.safetensors","size":{sz}}},{{"path":{bad_path:?},"size":{sz}}}]}}"#
        );
        std::fs::write(d.join(".sushi-pull.json"), raw).unwrap();
        let rep = inspect_and_diagnose_with(&CheckRequest::for_cli(d.to_path_buf()), || DeviceProbeProps::Unavailable, None);
        assert_eq!(rep.diagnostics[0].code, "E_MODEL_HEADER", "expected refusal for {bad_path}");
    }

    // Real nested second-level directory under `loop/` fails even when omitted from manifest.
    std::fs::create_dir_all(d.join("loop/nested")).unwrap();
    write_manifest(&d, 2, &[("layer-0.safetensors", sz)], "");
    let rep = inspect_and_diagnose_with(&CheckRequest::for_cli(d.to_path_buf()), || DeviceProbeProps::Unavailable, None);
    assert_eq!(rep.diagnostics[0].code, "E_MODEL_HEADER");

    // Symlink `loop` entry fails closed.
    #[cfg(unix)]
    {
        let d_sym = TmpPath::dir("sushi-loop-refuse", "sym");
        let target = TmpPath::dir("sushi-loop-refuse", "target");
        write_cfg(&d_sym, "");
        let sz2 = write_st(&d_sym.join("layer-0.safetensors"), &[("w", "BF16", &[2, 2], &[0u8; 8])]);
        std::os::unix::fs::symlink(&*target, d_sym.join("loop")).unwrap();
        write_manifest(&d_sym, 2, &[("layer-0.safetensors", sz2)], "");
        let srep = inspect_and_diagnose_with(&CheckRequest::for_cli(d_sym.to_path_buf()), || DeviceProbeProps::Unavailable, None);
        assert_eq!(srep.diagnostics[0].code, "E_MODEL_HEADER");
    }
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_sushi_loop_pins_both_directories() {
    let maps_before = weight_file_mappings_created();

    // Variant 1: swap root after manifest and before pinning `loop` (same-size shards!).
    let orig = TmpPath::dir("sushi-pin-root", "orig");
    let alt = TmpPath::dir("sushi-pin-root", "alt");
    let moved = TmpPath::dir("sushi-pin-root", "moved");
    let _ = std::fs::remove_dir_all(&*moved);
    for (base, marker) in [(&*orig, "orig_loop_m.weight"), (&*alt, "evil_loop_m.weight")] {
        std::fs::create_dir(base.join("loop")).unwrap();
        write_cfg(base, "");
        let s0 = write_st(&base.join("layer-0.safetensors"), &[("base_w.weight", "BF16", &[2, 2], &[0u8; 8])]);
        let sl = write_st(&base.join("loop/l0.safetensors"), &[(marker, "BF16", &[2, 2], &[0u8; 8])]);
        write_manifest(base, 2, &[("layer-0.safetensors", s0), ("loop/l0.safetensors", sl)], "");
    }
    let mut swap_root = || {
        std::fs::rename(&*orig, &*moved).unwrap();
        std::fs::rename(&*alt, &*orig).unwrap();
    };
    let mut hooks = HeaderTestHooks { after_primary_or_config: Some(&mut swap_root), ..Default::default() };
    let insp = inspect_model_headers(&orig, Some(&mut hooks)).unwrap();
    assert!(insp.tensor_names.iter().any(|n| n == "orig_loop_m.weight"));
    assert!(insp.tensor_names.iter().all(|n| n != "evil_loop_m.weight"));

    // Variant 2: swap `loop` child inside original root AFTER `loop` is pinned and enumerated.
    let d2 = TmpPath::dir("sushi-pin-child", "orig");
    let alt_loop = d2.join("alt_loop_src");
    let moved_loop = d2.join("moved_loop_dst");
    std::fs::create_dir(d2.join("loop")).unwrap();
    std::fs::create_dir(&alt_loop).unwrap();
    write_cfg(&d2, "");
    let s0 = write_st(&d2.join("layer-0.safetensors"), &[("base_w.weight", "BF16", &[2, 2], &[0u8; 8])]);
    let sl = write_st(&d2.join("loop/l0.safetensors"), &[("orig_child.weight", "BF16", &[2, 2], &[0u8; 8])]);
    let _ = write_st(&alt_loop.join("l0.safetensors"), &[("evil_child.weight", "BF16", &[2, 2], &[0u8; 8])]);
    write_manifest(&d2, 2, &[("layer-0.safetensors", s0), ("loop/l0.safetensors", sl)], "");

    let loop_path = d2.join("loop");
    let mut swap_child = || {
        std::fs::rename(&loop_path, &moved_loop).unwrap();
        std::fs::rename(&alt_loop, &loop_path).unwrap();
    };
    let mut hooks2 = HeaderTestHooks { after_loop_pin: Some(&mut swap_child), ..Default::default() };
    let insp2 = inspect_model_headers(&d2, Some(&mut hooks2)).unwrap();
    assert!(insp2.tensor_names.iter().any(|n| n == "orig_child.weight"));
    assert!(insp2.tensor_names.iter().all(|n| n != "evil_child.weight"));
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_sushi_padding_excluded() {
    let maps_before = weight_file_mappings_created();
    let d = TmpPath::dir("sushi-pad", "ok");
    write_cfg(&d, r#","quantization_config":{"quant_method":"fp8"}"#);
    let s0 = write_st(
        &d.join("layer-0.safetensors"),
        &[
            ("model.layers.0.q.weight", "F8_E4M3", &[4, 4], &[0u8; 16]),
            ("model.layers.0.q.weight_scale_inv", "F32", &[1], &[0u8; 4]),
            ("__pad__.layer.0.0", "U8", &[64], &[0u8; 64]),
            // Near-match controls that MUST remain billed:
            ("__pad__.layer.nondec", "U8", &[8], &[0u8; 8]),
            ("__pad__.layer.1", "F16", &[4], &[0u8; 8]),
            ("ordinary_u8.weight", "U8", &[4], &[0u8; 4]),
        ],
    );
    let s1 = write_st(
        &d.join("ngram-0.safetensors"),
        &[
            ("ngram.table.weight", "U8", &[32], &[0u8; 32]),
            ("__pad__.ngram.0", "U8", &[128], &[0u8; 128]),
        ],
    );
    write_manifest(&d, 2, &[("layer-0.safetensors", s0), ("ngram-0.safetensors", s1)], "");
    let insp = inspect_model_headers(&d, None).unwrap();
    // Resident = 16 + 4 + 8 + 8 + 4 = 40 (64 B U8 __pad__ excluded); host-only = 32 (128 B U8 __pad__ excluded).
    assert_eq!(insp.inventory.resident_weight_bytes, 40);
    assert_eq!(insp.inventory.host_only_ple_bytes, 32);
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_sushi_host_only_wddm() {
    let maps_before = weight_file_mappings_created();
    let gib16 = 16u64 << 30;
    let wddm_sm120 = || {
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
    let mk_model = |resident: u64, mtp: u64| InspectedModel {
        format: "safetensors",
        arch: Some("qwen3".into()),
        inventory: ModelByteInventory {
            model_arch: "qwen3".into(),
            resident_weight_bytes: resident,
            host_only_ple_bytes: 40_963_250_586,
            has_mtp: mtp > 0,
            mtp_region: (mtp > 0).then_some(RegionWeightBytes {
                cycles: 1,
                dense_bytes: mtp,
                ..Default::default()
            }),
            ..Default::default()
        },
        // 64 MiB exact KV at ctx=256 (1 layer, 128 kv_heads, hd=1024 -> 2 * 128 * 256 * 1024 * 2? Let's use 1 layer: 2 * 64 * 256 * 1024 * 2 = 64 MiB).
        kv_topology: CheckKvTopology {
            groups: vec![KvLayerGroup {
                count: 1, kv_heads: 64, k_dim: 1024, v_dim: 1024, kind: KvGroupKind::Global,
                shared_k_eq_v: false, index_dim: 0, index_kpool: None,
            }],
            store_dtype: Dtype::BF16,
            kv_quant_cap: KvQuantCap::None,
            ..Default::default()
        },
        dtypes: WeightDtypeFacts::default(),
        has_dsa: false,
        inline_mtp_aux: super::mtp_aux::InlineMtpAuxSpec::Zero,
        inline_mtp_aux_override: None,
        tensor_names: Vec::new(),
    };
    let req = CheckRequest {
        ctx_tokens: Some(256),
        ..CheckRequest::for_cli(PathBuf::from("sushi-pack"))
    };

    // Published 56.82 GiB pack: resident 20,046,759,854 B + 64 MiB KV + 512 MiB scratch = 20,650,739,630 B.
    let big = mk_model(20_046_759_854, 0);
    let rep_big = assemble_report(&req, &big, wddm_sm120);
    assert_eq!(rep_big.memory.kv_bytes, Some(64 << 20));
    assert_eq!(rep_big.memory.total_bytes, Some(20_650_739_630));
    assert_eq!(rep_big.memory.usable_bytes, Some(14_774_687_499));
    assert_eq!(rep_big.memory.fit, FitStatus::Exceeds);
    assert_eq!(rep_big.status, Severity::Blocked);
    assert_eq!(rep_big.diagnostics[0].code, "E_VRAM_WDDM_SPILL");

    // Exact equality (14,170,707,723 B) fits -> NO spill, NO squeeze; +1 byte spills -> WDDM spill + §6 squeeze companion!
    let mtp_sz = 256u64 << 20;
    let eq_rep = assemble_report(&req, &mk_model(14_170_707_723, mtp_sz), wddm_sm120);
    assert_eq!(eq_rep.memory.fit, FitStatus::Fits);
    assert_eq!(eq_rep.memory.total_bytes, Some(14_774_687_499));
    assert!(eq_rep.diagnostics.iter().all(|d| d.code != "E_VRAM_WDDM_SPILL" && d.code != "E_DRAFTER_VRAM_SQUEEZE"));

    let spill_rep = assemble_report(&req, &mk_model(14_170_707_724, mtp_sz), wddm_sm120);
    assert_eq!(spill_rep.memory.fit, FitStatus::Exceeds);
    assert_eq!(spill_rep.status, Severity::Blocked);
    assert_eq!(spill_rep.diagnostics[0].code, "E_VRAM_WDDM_SPILL");
    assert!(spill_rep.diagnostics.iter().any(|d| d.code == "E_DRAFTER_VRAM_SQUEEZE" && d.severity == Severity::SuboptimalFallback));
    let wire = render_json(&spill_rep);
    assert!(wire.contains("\"mtp_weight_bytes\":268435456"));
    assert!(!wire.contains("host_only"), "host-only bucket must not leak onto JSON v1 wire");

    // Explicit sm_120 leaves capacity unverified and fit unknown.
    let exp_req = CheckRequest { device: DeviceRequest::ExplicitSm120, ..req };
    let exp_rep = assemble_report(&exp_req, &big, || panic!("explicit must not probe"));
    assert_eq!(exp_rep.memory.fit, FitStatus::Unknown);
    assert_eq!(exp_rep.memory.usable_bytes, None);
    assert_eq!(weight_file_mappings_created(), maps_before);
}

#[test]
fn preflight_check_header_safety_inline_mtp_safetensors() {
    let maps_before = weight_file_mappings_created();
    let d = TmpPath::dir("sushi-mtp-st", "exact");
    write_cfg(&d, "");
    // Base = 112 B (64 + 48), inline MTP = 48 B (16 in mtp-0 + 16 in mtp.1 + 16 in model.layers.2),
    // resident = 160 B, host-only = 96 B (64 ngram + 32 engram), padding = 64 B excluded.
    let s0 = write_st(
        &d.join("layer-0.safetensors"),
        &[
            ("model.embed_tokens.weight", "BF16", &[8, 4], &[0u8; 64]),
            ("model.layers.0.attn.weight", "BF16", &[6, 4], &[0u8; 48]),
            ("mtp.1.norm.weight", "BF16", &[4, 2], &[0u8; 16]),
            ("model.layers.2.mlp.weight", "BF16", &[4, 2], &[0u8; 16]),
            ("model.layers.0.engram.embed.weight", "U8", &[32], &[0u8; 32]),
            ("__pad__.layer.0", "U8", &[64], &[0u8; 64]),
        ],
    );
    let s_mtp = write_st(
        &d.join("mtp-0.safetensors"),
        &[("mtp.0.head.weight", "BF16", &[4, 2], &[0u8; 16])],
    );
    let s_ng = write_st(
        &d.join("ngram-0.safetensors"),
        &[("ngram.0.weight", "U8", &[64], &[0u8; 64])],
    );
    write_manifest(
        &d,
        2,
        &[("layer-0.safetensors", s0), ("mtp-0.safetensors", s_mtp), ("ngram-0.safetensors", s_ng)],
        "",
    );

    let t0 = Instant::now();
    let insp = inspect_model_headers(&d, None).unwrap();
    assert!(t0.elapsed().as_millis() < 50);
    assert!(insp.inventory.has_mtp);
    assert_eq!(insp.inventory.resident_weight_bytes, 160);
    assert_eq!(insp.inventory.mtp_weight_bytes(), 48);
    assert_eq!(insp.inventory.resident_weight_bytes - insp.inventory.mtp_weight_bytes(), 112);
    assert_eq!(insp.inventory.host_only_ple_bytes, 96);

    let rep = assemble_report(
        &CheckRequest { device: DeviceRequest::ExplicitSm120, ..CheckRequest::for_cli(d.to_path_buf()) },
        &insp,
        || panic!("explicit must not probe"),
    );
    assert_eq!(rep.memory.weight_bytes, Some(160));
    assert_eq!(rep.memory.mtp_weight_bytes, 48);

    // Metadata-only MTP with zero inline tensor bytes -> mtp_weight_bytes == 0.
    let d_meta = TmpPath::dir("sushi-mtp-st", "meta-only");
    write_cfg(&d_meta, r#","num_nextn_predict_layers":1"#);
    write_st(&d_meta.join("model.safetensors"), &[("model.embed_tokens.weight", "BF16", &[4, 4], &[0u8; 32])]);
    let insp_meta = inspect_model_headers(&d_meta, None).unwrap();
    assert!(insp_meta.inventory.has_mtp);
    assert_eq!(insp_meta.inventory.mtp_weight_bytes(), 0);
    assert_eq!(weight_file_mappings_created(), maps_before);
}
