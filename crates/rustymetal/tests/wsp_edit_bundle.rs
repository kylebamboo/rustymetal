#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verification tests for `edit.safetensors` bundle interchange, `EditRegionScale`, safetensors
//! `"F8_E8M0"` + streaming rewrite, offline APFS CoW shard patching (incl. HF `snapshots/<rev>/`
//! symlinks & cross-shard scales), `rustymetal wsp apply-edits` CLI, and transactional
//! `WeightEditSession::apply_edit_bundle` + `evaluate_guards` + 0-ULP `rollback()`.

use reference::dtype::Dtype;
use reference::fp::{bf16_to_f32, f32_to_bf16};
use reference::mxfp8::{decode_e4m3fn, decode_ue8m0, encode_e4m3fn_rne_saturating};
use reference::rng::Rng;
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Mixer};
use rustymetal::safetensors::{
    SafeTensors, encode_raw_safetensors, read_tensor_bytes_unmapped, rewrite_file_streaming,
};
use rustymetal::wsp::{
    EditBundle, EditBundleEntry, EditModule, EditRegionScale, MAX_LOW_RANK, Mxfp8FeedbackOpts,
    PatchEditBundleOpts, WeightEditSession, check_kl_guard_t0, detach_mapped_float_wsp_targets,
    moe_router_drift_t0, parse_edit_bundle_safetensors, patch_safetensors_dir_from_edit_bundle,
    save_edit_bundle_safetensors,
};
use rustymetal::{Array, Device, json, safetensors};
use std::collections::HashMap;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-wsp-eb-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn edit_bundle_safetensors_roundtrip_region_scaling_and_refusals() {
    let tmp = TmpDir::new("roundtrip");
    let bundle_path = tmp.0.join("edit.safetensors");

    let entries = vec![
        EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 4,
            in_features: 6,
            rank: 2,
            p_f64: vec![0.125, -0.25, 0.5, 0.0, -0.125, 0.25, 0.75, -0.5],
            q_f64: vec![1.0, 0.0, 0.5, -0.5, 0.25, 0.75, -1.0, 0.25, 0.0, 1.0, -0.5, 0.5],
        },
        EditBundleEntry {
            layer: 26,
            module: EditModule::SharedExpert,
            out_features: 4,
            in_features: 4,
            rank: 1,
            p_f64: vec![0.5, -0.5, 0.25, -0.25],
            q_f64: vec![1.0, 0.0, 0.0, 1.0],
        },
        EditBundleEntry {
            layer: 78,
            module: EditModule::DenseMlp,
            out_features: 4,
            in_features: 4,
            rank: 1,
            p_f64: vec![0.25, 0.25, -0.25, -0.25],
            q_f64: vec![0.5, 0.5, -0.5, -0.5],
        },
    ];

    save_edit_bundle_safetensors(&bundle_path, &entries, &[("source", "wsp-test")]).unwrap();
    let parsed = parse_edit_bundle_safetensors(&bundle_path).unwrap();
    assert_eq!(
        parsed.metadata,
        vec![
            ("source".to_string(), "wsp-test".to_string()),
            ("factor_layout".to_string(), "dim_by_r".to_string()),
        ]
    );
    assert_eq!(parsed.entries.len(), 3);
    for (got, want) in parsed.entries.iter().zip(&entries) {
        assert_eq!(got.layer, want.layer);
        assert_eq!(got.module, want.module);
        assert_eq!((got.out_features, got.in_features, got.rank), (want.out_features, want.in_features, want.rank));
        assert_eq!(got.p_f64, want.p_f64);
        assert_eq!(got.q_f64, want.q_f64);
    }

    // Region scaling distinguishes prelude, loop, coda, and MTP layers.
    let rs = EditRegionScale {
        default_scale: 1.0,
        loop_layers: Some(26..54),
        loop_scale: 1.25,
        coda_scale: 1.5,
        mtp_scale: 1.75,
    };
    assert_eq!(rs.scale_for_layer(0, Some(78)).unwrap(), 1.0);
    assert_eq!(rs.scale_for_layer(25, Some(78)).unwrap(), 1.0);
    assert_eq!(rs.scale_for_layer(26, Some(78)).unwrap(), 1.25);
    assert_eq!(rs.scale_for_layer(53, Some(78)).unwrap(), 1.25);
    assert_eq!(rs.scale_for_layer(54, Some(78)).unwrap(), 1.5);
    assert_eq!(rs.scale_for_layer(77, Some(78)).unwrap(), 1.5);
    assert_eq!(rs.scale_for_layer(78, Some(78)).unwrap(), 1.75);
    assert!(
        EditRegionScale { loop_scale: f64::NAN, ..rs.clone() }
            .scale_for_layer(26, Some(78))
            .is_err()
    );

    // Fail-closed: unpaired .P, unpaired .Q, rank > MAX_LOW_RANK, unknown module, non-finite.
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() };
    type RawSpec<'a> = (&'a str, &'a str, Vec<usize>, Vec<u8>);
    let bad_cases: Vec<(&str, Vec<RawSpec<'_>>)> = vec![
        (
            "unpaired_p",
            vec![("layer0.self_attn.o_proj.P", "F32", vec![4, 2], f32_bytes(&[1.0; 8]))],
        ),
        (
            "unpaired_q",
            vec![("layer0.self_attn.o_proj.Q", "F32", vec![4, 2], f32_bytes(&[1.0; 8]))],
        ),
        (
            "rank_over_max",
            vec![
                ("layer0.self_attn.o_proj.P", "F32", vec![64, MAX_LOW_RANK + 1], f32_bytes(&vec![0.1; 64 * (MAX_LOW_RANK + 1)])),
                ("layer0.self_attn.o_proj.Q", "F32", vec![64, MAX_LOW_RANK + 1], f32_bytes(&vec![0.1; 64 * (MAX_LOW_RANK + 1)])),
            ],
        ),
        (
            "unknown_module",
            vec![
                ("layer0.self_attn.q_proj.P", "F32", vec![4, 1], f32_bytes(&[1.0; 4])),
                ("layer0.self_attn.q_proj.Q", "F32", vec![4, 1], f32_bytes(&[1.0; 4])),
            ],
        ),
        (
            "non_finite",
            vec![
                ("layer0.mlp.down_proj.P", "F32", vec![2, 1], f32_bytes(&[1.0, f32::NAN])),
                ("layer0.mlp.down_proj.Q", "F32", vec![2, 1], f32_bytes(&[1.0, 1.0])),
            ],
        ),
    ];
    for (tag, spec) in bad_cases {
        let p = tmp.0.join(format!("bad-{tag}.safetensors"));
        let refs: Vec<(&str, &str, &[usize], &[u8])> = spec
            .iter()
            .map(|(n, dt, sh, b)| (*n, *dt, sh.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(&p, encode_raw_safetensors(&refs, &[]).unwrap()).unwrap();
        assert!(
            parse_edit_bundle_safetensors(&p).is_err(),
            "expected fail-closed refusal for {tag}"
        );
    }

    // BF16 & transposed [r, dim] factor parsing succeeds.
    let bf16_p: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|&x| f32_to_bf16(x).to_le_bytes())
        .collect();
    let bf16_q: Vec<u8> = [0.5_f32, -0.5, 1.0, -1.0, 0.25, -0.25, 0.75, -0.75]
        .iter()
        .flat_map(|&x| f32_to_bf16(x).to_le_bytes())
        .collect();
    let trans_path = tmp.0.join("transposed-bf16.safetensors");
    std::fs::write(
        &trans_path,
        encode_raw_safetensors(
            &[
                ("layer3.mlp.down_proj.P", "BF16", &[2, 3], &bf16_p),
                ("layer3.mlp.down_proj.Q", "BF16", &[2, 4], &bf16_q),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    let tp = parse_edit_bundle_safetensors(&trans_path).unwrap();
    assert_eq!(tp.entries.len(), 1);
    assert_eq!((tp.entries[0].out_features, tp.entries[0].in_features, tp.entries[0].rank), (3, 4, 2));
    assert_eq!(tp.entries[0].p_f64, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let (sq_p_vals, sq_q_vals): (Vec<f32>, Vec<f32>) = (
        (0..4 * 64).map(|k| (k as f32) * 0.25).collect(),
        (0..4 * 64).map(|k| -1.0 + (k as f32) * 0.125).collect(),
    );
    let sq_path = tmp.0.join("square-transposed-4x64.safetensors");
    std::fs::write(&sq_path, encode_raw_safetensors(&[
        ("layer1.self_attn.o_proj.P", "F32", &[4, 64], &f32_bytes(&sq_p_vals)),
        ("layer1.self_attn.o_proj.Q", "F32", &[4, 64], &f32_bytes(&sq_q_vals)),
    ], &[]).unwrap()).unwrap();
    let sq = parse_edit_bundle_safetensors(&sq_path).unwrap();
    assert_eq!((sq.entries[0].out_features, sq.entries[0].in_features, sq.entries[0].rank), (64, 64, 4));
    for d in 0..64 {
        for r in 0..4 {
            assert_eq!(sq.entries[0].p_f64[d * 4 + r], f64::from(sq_p_vals[r * 64 + d]));
            assert_eq!(sq.entries[0].q_f64[d * 4 + r], f64::from(sq_q_vals[r * 64 + d]));
        }
    }
    // Unlabelled [2, 16] has both axes in 1..=MAX_LOW_RANK -> refuses fail-closed; explicit layout resolves.
    let tiny_sq_path = tmp.0.join("square-transposed-2x16.safetensors");
    std::fs::write(&tiny_sq_path, encode_raw_safetensors(&[
        ("layer2.self_attn.o_proj.P", "F32", &[2, 16], &f32_bytes(&[0.5; 32])),
        ("layer2.self_attn.o_proj.Q", "F32", &[2, 16], &f32_bytes(&[0.25; 32])),
    ], &[]).unwrap()).unwrap();
    assert!(parse_edit_bundle_safetensors(&tiny_sq_path).is_err());
    let tiny_sq_lbl = tmp.0.join("square-transposed-2x16-labeled.safetensors");
    std::fs::write(&tiny_sq_lbl, encode_raw_safetensors(&[
        ("layer2.self_attn.o_proj.P", "F32", &[2, 16], &f32_bytes(&[0.5; 32])),
        ("layer2.self_attn.o_proj.Q", "F32", &[2, 16], &f32_bytes(&[0.25; 32])),
    ], &[("factor_layout", "r_by_dim")]).unwrap()).unwrap();
    let tsq = parse_edit_bundle_safetensors(&tiny_sq_lbl).unwrap();
    assert_eq!((tsq.entries[0].out_features, tsq.entries[0].in_features, tsq.entries[0].rank), (16, 16, 2));
    // Ambiguous equal-axis [4, 4] refuses without factor_layout; explicit metadata resolves.
    let amb_vals: Vec<f32> = (0..16).map(|k| k as f32).collect();
    let amb_path = tmp.0.join("ambiguous-4x4.safetensors");
    std::fs::write(&amb_path, encode_raw_safetensors(&[
        ("layer0.self_attn.o_proj.P", "F32", &[4, 4], &f32_bytes(&amb_vals)),
        ("layer0.self_attn.o_proj.Q", "F32", &[4, 4], &f32_bytes(&amb_vals)),
    ], &[]).unwrap()).unwrap();
    assert!(parse_edit_bundle_safetensors(&amb_path).is_err());
    let amb_rbyd = tmp.0.join("explicit-4x4-rbyd.safetensors");
    std::fs::write(&amb_rbyd, encode_raw_safetensors(&[
        ("layer0.self_attn.o_proj.P", "F32", &[4, 4], &f32_bytes(&amb_vals)),
        ("layer0.self_attn.o_proj.Q", "F32", &[4, 4], &f32_bytes(&amb_vals)),
    ], &[("factor_layout", "r_by_dim")]).unwrap()).unwrap();
    assert_eq!(parse_edit_bundle_safetensors(&amb_rbyd).unwrap().entries[0].p_f64[1], 4.0);
}

#[test]
fn safetensors_f8_e8m0_and_streaming_rewrite_preserves_raw_dtypes() {
    let tmp = TmpDir::new("st-e8m0");
    let src = tmp.0.join("src.safetensors");
    let dst = tmp.0.join("dst.safetensors");

    let w_fp8 = vec![0x38u8; 64];
    let s_e8m0 = vec![127u8, 128u8];
    let idx_i64: Vec<u8> = [42i64, -7i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let orig_bytes = encode_raw_safetensors(
        &[
            ("blk.weight", "F8_E4M3", &[2, 32], &w_fp8),
            ("blk.weight_scale_inv", "F8_E8M0", &[2, 1], &s_e8m0),
            ("meta.ids", "I64", &[2], &idx_i64),
        ],
        &[("format", "pt"), ("quant", "mxfp8")],
    )
    .unwrap();
    std::fs::write(&src, &orig_bytes).unwrap();

    // Open with SafeTensors to confirm F8_E8M0 is recognized as a valid 1-byte dtype.
    let st = SafeTensors::open(&src, Device::Cpu).unwrap();
    assert_eq!(st.info("blk.weight_scale_inv").unwrap().dtype, "F8_E8M0");
    assert_eq!(st.raw_bytes("blk.weight_scale_inv").unwrap(), s_e8m0);

    // Stream-rewrite only blk.weight; untouched F8_E8M0, I64, and __metadata__ stay bit-identical.
    let mut reps = HashMap::new();
    let new_fp8 = vec![0x3au8; 64];
    reps.insert("blk.weight".to_string(), new_fp8.clone());
    let written = rewrite_file_streaming(&src, &dst, &reps).unwrap();
    assert_eq!(written, std::fs::metadata(&dst).unwrap().len());

    let st2 = SafeTensors::open(&dst, Device::Cpu).unwrap();
    assert_eq!(st2.metadata(), &[("format".to_string(), "pt".to_string()), ("quant".to_string(), "mxfp8".to_string())]);
    assert_eq!(st2.raw_bytes("blk.weight").unwrap(), new_fp8);
    assert_eq!(st2.raw_bytes("blk.weight_scale_inv").unwrap(), s_e8m0);
    assert_eq!(st2.raw_bytes("meta.ids").unwrap(), idx_i64);

    // Unknown key or wrong byte length fails closed.
    let mut bad_reps = HashMap::new();
    bad_reps.insert("blk.weight".to_string(), vec![0u8; 32]);
    assert!(rewrite_file_streaming(&src, &tmp.0.join("bad.safetensors"), &bad_reps).is_err());
}

#[test]
fn offline_cow_patcher_bf16_mxfp8_cross_shard_hf_symlinks_and_cli() {
    let tmp = TmpDir::new("cow-patch");
    let blobs = tmp.0.join("blobs");
    let snap = tmp.0.join("snapshots").join("rev1");
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::create_dir_all(&snap).unwrap();

    // Build synthetic multi-shard checkpoint:
    // - Shard 1: BF16 layer0.self_attn.o_proj + MXFP8 [256, 512] layer26.mlp.shared_experts.down_proj.weight
    // - Shard 2: cross-shard F8_E8M0 scale for layer26 + BF16 MTP layer78.mlp.down_proj.weight
    // - Shard 3: untouched BF16 + I64 tensors
    let mut rng = Rng::new(0xabcd_1234);
    let bf0_orig: Vec<u16> = (0..16 * 32).map(|_| f32_to_bf16(rng.uniform(-1.5, 1.5))).collect();
    let bf0_bytes: Vec<u8> = bf0_orig.iter().flat_map(|w| w.to_le_bytes()).collect();

    let (mx_m, mx_n, mx_r) = (256usize, 512usize, 4usize);
    let mut mx_w = vec![0u8; mx_m * mx_n];
    let mut mx_s = vec![0u8; mx_m * (mx_n / 32)];
    for i in 0..mx_m {
        for b in 0..(mx_n / 32) {
            let e = 123u8 + ((i * 5 + b * 11) % 3) as u8;
            mx_s[i * (mx_n / 32) + b] = e;
            let s = f64::from(decode_ue8m0(e).unwrap());
            for j in 0..32 {
                let v = (rng.uniform(-14.0, 14.0) as f64) * s;
                mx_w[i * mx_n + b * 32 + j] = encode_e4m3fn_rne_saturating((v / s) as f32).unwrap();
            }
        }
    }
    let mtp_orig: Vec<u16> = (0..16 * 16).map(|_| f32_to_bf16(rng.uniform(-1.0, 1.0))).collect();
    let mtp_bytes: Vec<u8> = mtp_orig.iter().flat_map(|w| w.to_le_bytes()).collect();
    let untouched_bf16: Vec<u8> = (0..64u16).flat_map(|k| f32_to_bf16(k as f32 * 0.1).to_le_bytes()).collect();
    let untouched_i64: Vec<u8> = [101i64, 202i64, 303i64].iter().flat_map(|v| v.to_le_bytes()).collect();

    let s1_data = encode_raw_safetensors(
        &[
            ("model.language_model.layers.0.self_attn.o_proj.weight", "BF16", &[16, 32], &bf0_bytes),
            ("model.language_model.layers.26.mlp.shared_experts.down_proj.weight", "F8_E4M3", &[mx_m, mx_n], &mx_w),
        ],
        &[("format", "pt")],
    )
    .unwrap();
    let s2_data = encode_raw_safetensors(
        &[
            ("model.language_model.layers.26.mlp.shared_experts.down_proj.weight_scale_inv", "F8_E8M0", &[mx_m, mx_n / 32], &mx_s),
            ("model.language_model.layers.78.mlp.down_proj.weight", "BF16", &[16, 16], &mtp_bytes),
        ],
        &[("format", "pt")],
    )
    .unwrap();
    let s3_data = encode_raw_safetensors(
        &[
            ("model.language_model.layers.1.mlp.down_proj.weight", "BF16", &[8, 8], &untouched_bf16),
            ("model.language_model.meta.ids", "I64", &[3], &untouched_i64),
        ],
        &[("format", "pt")],
    )
    .unwrap();

    let index_json = r#"{
  "metadata": {"total_size": 1000},
  "weight_map": {
    "model.language_model.layers.0.self_attn.o_proj.weight": "model-00001-of-00003.safetensors",
    "model.language_model.layers.26.mlp.shared_experts.down_proj.weight": "model-00001-of-00003.safetensors",
    "model.language_model.layers.26.mlp.shared_experts.down_proj.weight_scale_inv": "model-00002-of-00003.safetensors",
    "model.language_model.layers.78.mlp.down_proj.weight": "model-00002-of-00003.safetensors",
    "model.language_model.layers.1.mlp.down_proj.weight": "model-00003-of-00003.safetensors",
    "model.language_model.meta.ids": "model-00003-of-00003.safetensors"
  }
}"#;
    let config_json = r#"{"model_type":"glm_loop","text_config":{"num_hidden_layers":78,"loop_start_layer":26,"loop_end_layer":54}}"#;

    // Write read-only blobs (0o444) and relative HF symlinks in snapshots/rev1/ -> ../../blobs/<name>.
    let files_to_link: &[(&str, &str, &[u8])] = &[
        ("model-00001-of-00003.safetensors", "blob_s1", &s1_data),
        ("model-00002-of-00003.safetensors", "blob_s2", &s2_data),
        ("model-00003-of-00003.safetensors", "blob_s3", &s3_data),
        ("model.safetensors.index.json", "blob_idx", index_json.as_bytes()),
        ("config.json", "blob_cfg", config_json.as_bytes()),
    ];
    for &(snap_name, blob_name, content) in files_to_link {
        let bp = blobs.join(blob_name);
        std::fs::write(&bp, content).unwrap();
        std::fs::set_permissions(&bp, std::fs::Permissions::from_mode(0o444)).unwrap();
        symlink(Path::new("../..").join("blobs").join(blob_name), snap.join(snap_name)).unwrap();
    }

    // Build edit.safetensors touching layer0 (prelude), layer26 (loop MXFP8), and layer78 (MTP).
    let p0: Vec<f64> = (0..16 * 2).map(|_| (rng.uniform(-1.0, 1.0) as f64) * 0.05).collect();
    let q0: Vec<f64> = (0..32 * 2).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();
    let p26: Vec<f64> = (0..mx_m * mx_r).map(|_| (rng.uniform(-1.0, 1.0) as f64) * 0.030).collect();
    let q26: Vec<f64> = (0..mx_n * mx_r).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();
    let p78: Vec<f64> = (0..16).map(|_| (rng.uniform(-1.0, 1.0) as f64) * 0.04).collect();
    let q78: Vec<f64> = (0..16).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();
    let edit_path = tmp.0.join("edit.safetensors");
    save_edit_bundle_safetensors(
        &edit_path,
        &[
            EditBundleEntry {
                layer: 0,
                module: EditModule::AttnOut,
                out_features: 16,
                in_features: 32,
                rank: 2,
                p_f64: p0.clone(),
                q_f64: q0.clone(),
            },
            EditBundleEntry {
                layer: 26,
                module: EditModule::SharedExpert,
                out_features: mx_m,
                in_features: mx_n,
                rank: mx_r,
                p_f64: p26.clone(),
                q_f64: q26.clone(),
            },
            EditBundleEntry {
                layer: 78,
                module: EditModule::DenseMlp,
                out_features: 16,
                in_features: 16,
                rank: 1,
                p_f64: p78.clone(),
                q_f64: q78.clone(),
            },
        ],
        &[],
    )
    .unwrap();
    let bundle = parse_edit_bundle_safetensors(&edit_path).unwrap();

    // Refuse src_dir == out_dir (and symlink alias) without mutating source.
    let opts = PatchEditBundleOpts {
        region_scale: EditRegionScale {
            default_scale: 1.0,
            loop_layers: Some(26..54),
            loop_scale: 1.25,
            coda_scale: 1.5,
            mtp_scale: 1.5,
        },
        mxfp8_opts: Mxfp8FeedbackOpts::default(),
        include_mtp: true,
        copy_shards: false,
        dirty_shards_only: false,
        allow_routed_experts: false,
    };
    assert!(patch_safetensors_dir_from_edit_bundle(&snap, &bundle, &snap, &opts).is_err());

    // Run offline streaming CoW patcher.
    let out_dir = tmp.0.join("patched_out");
    let rep = patch_safetensors_dir_from_edit_bundle(&snap, &bundle, &out_dir, &opts).unwrap();
    assert_eq!(rep.shards_patched, 2);
    assert_eq!(rep.shards_cloned, 1);
    assert_eq!(rep.tensors.len(), 3);

    // Untouched shard 3 must be a standalone regular non-symlink file, byte-identical to source blob.
    let out_s3 = out_dir.join("model-00003-of-00003.safetensors");
    let out_s3_md = std::fs::symlink_metadata(&out_s3).unwrap();
    assert!(out_s3_md.file_type().is_file() && !out_s3_md.file_type().is_symlink());
    assert_eq!(std::fs::read(&out_s3).unwrap(), s3_data);

    // Verify BF16 layer0 (gain 1.0) and layer78 MTP (gain 1.5) match exact f64 -> single_rdt 0-ULP!
    let st1 = SafeTensors::open(out_dir.join("model-00001-of-00003.safetensors"), Device::Cpu).unwrap();
    let got_bf0 = st1.raw_bytes("model.language_model.layers.0.self_attn.o_proj.weight").unwrap();
    let p0_f32: Vec<f64> = p0.iter().map(|&x| f64::from(x as f32)).collect();
    let q0_f32: Vec<f64> = q0.iter().map(|&x| f64::from(x as f32)).collect();
    for i in 0..16 {
        for j in 0..32 {
            let delta = p0_f32[i * 2] * q0_f32[j * 2] + p0_f32[i * 2 + 1] * q0_f32[j * 2 + 1];
            let want = f32_to_bf16((f64::from(bf16_to_f32(bf0_orig[i * 32 + j])) + delta) as f32);
            let off = (i * 32 + j) * 2;
            let got = u16::from_le_bytes([got_bf0[off], got_bf0[off + 1]]);
            assert_eq!(got, want, "BF16 layer0 0-ULP mismatch at ({i},{j})");
        }
    }

    let st2 = SafeTensors::open(out_dir.join("model-00002-of-00003.safetensors"), Device::Cpu).unwrap();
    let got_mtp = st2.raw_bytes("model.language_model.layers.78.mlp.down_proj.weight").unwrap();
    let p78_f32: Vec<f64> = p78.iter().map(|&x| f64::from(x as f32) * 1.5).collect();
    let q78_f32: Vec<f64> = q78.iter().map(|&x| f64::from(x as f32)).collect();
    for i in 0..16 {
        for j in 0..16 {
            let delta = p78_f32[i] * q78_f32[j];
            let want = f32_to_bf16((f64::from(bf16_to_f32(mtp_orig[i * 16 + j])) + delta) as f32);
            let off = (i * 16 + j) * 2;
            let got = u16::from_le_bytes([got_mtp[off], got_mtp[off + 1]]);
            assert_eq!(got, want, "BF16 MTP layer78 0-ULP mismatch at ({i},{j})");
        }
    }

    // Verify MXFP8 layer26 reloaded across shards 1 & 2 lands target_gain in [0.985, 1.015].
    let got_mx_w = st1.raw_bytes("model.language_model.layers.26.mlp.shared_experts.down_proj.weight").unwrap();
    let got_mx_s = st2.raw_bytes("model.language_model.layers.26.mlp.shared_experts.down_proj.weight_scale_inv").unwrap();
    assert!(!got_mx_w.iter().any(|&b| b == 0x7f || b == 0xff));
    assert!(!got_mx_s.contains(&0xff));
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let p26_f32: Vec<f64> = p26.iter().map(|&x| f64::from(x as f32) * 1.25).collect();
    let q26_f32: Vec<f64> = q26.iter().map(|&x| f64::from(x as f32)).collect();
    for i in 0..mx_m {
        for b in 0..(mx_n / 32) {
            let s_old = f64::from(decode_ue8m0(mx_s[i * (mx_n / 32) + b]).unwrap());
            let s_new = f64::from(decode_ue8m0(got_mx_s[i * (mx_n / 32) + b]).unwrap());
            for j in 0..32 {
                let col = b * 32 + j;
                let w_old = f64::from(decode_e4m3fn(mx_w[i * mx_n + col])) * s_old;
                let w_new = f64::from(decode_e4m3fn(got_mx_w[i * mx_n + col])) * s_new;
                let mut tgt = 0.0_f64;
                for a in 0..mx_r {
                    tgt += p26_f32[i * mx_r + a] * q26_f32[col * mx_r + a];
                }
                num += (w_new - w_old) * tgt;
                den += tgt * tgt;
            }
        }
    }
    let reloaded_mx_gain = num / den;
    assert!(
        (0.985..=1.015).contains(&reloaded_mx_gain),
        "reloaded cross-shard MXFP8 gain {reloaded_mx_gain} outside [0.985, 1.015]"
    );

    // Source blobs must be completely untouched.
    assert_eq!(std::fs::read(blobs.join("blob_s1")).unwrap(), s1_data);
    assert_eq!(std::fs::read(blobs.join("blob_s2")).unwrap(), s2_data);
    assert_eq!(std::fs::read(blobs.join("blob_s3")).unwrap(), s3_data);

    // End-to-end CLI invocation: `rustymetal wsp apply-edits ...` writes wsp_patch_report.json.
    let cli_out = tmp.0.join("cli_out");
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let status = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            snap.to_str().unwrap(),
            "--edits",
            edit_path.to_str().unwrap(),
            "--out",
            cli_out.to_str().unwrap(),
            "--scale",
            "1.0",
            "--loop-scale",
            "1.25",
            "--coda-scale",
            "1.5",
            "--mtp-scale",
            "1.5",
            "--feedback-rounds",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "CLI failed: stdout={} stderr={}",
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );
    let report_raw = std::fs::read_to_string(cli_out.join("wsp_patch_report.json")).unwrap();
    let report_json = json::parse(&report_raw).unwrap();
    assert_eq!(
        report_json
            .get("wsp_patch_digest")
            .and_then(json::Json::as_str)
            .map(str::len),
        Some(64)
    );
    assert_eq!(report_json.get("shards_patched").and_then(json::Json::as_u64), Some(2));
    assert_eq!(report_json.get("shards_cloned").and_then(json::Json::as_u64), Some(1));
    let tensors_arr = report_json.get("tensors").and_then(json::Json::as_array).unwrap();
    assert_eq!(tensors_arr.len(), 3);
    for t in tensors_arr {
        assert!(t.get("gain_ratio").and_then(json::Json::as_f64).is_some());
        assert!(t.get("subspace_rel_err").and_then(json::Json::as_f64).is_some());
        assert!(t.get("raised_blocks").and_then(json::Json::as_u64).is_some());
        assert!(t.get("orth_noise_rel_rms").and_then(json::Json::as_f64).is_some());
    }

    // CLI bad flag exits 2 (and old singular `apply-edit` is removed).
    let bad_cli = Command::new(bin)
        .args(["wsp", "apply-edits", "--feedback-rounds", "0"])
        .output()
        .unwrap();
    assert_eq!(bad_cli.status.code(), Some(2));
    let old_singular = Command::new(bin)
        .args(["wsp", "apply-edit", "--help"])
        .output()
        .unwrap();
    assert_eq!(old_singular.status.code(), Some(2));

    // Confirm read_tensor_bytes_unmapped helper reads exact range on disk.
    let info = st2.info("model.language_model.layers.78.mlp.down_proj.weight").unwrap();
    let f2 = out_dir.join("model-00002-of-00003.safetensors");
    let hdr_len = u64::from_le_bytes(std::fs::read(&f2).unwrap()[..8].try_into().unwrap()) as usize;
    let direct = read_tensor_bytes_unmapped(&f2, 8 + hdr_len, info).unwrap();
    assert_eq!(direct, got_mtp);

    // Restore blob permissions so TempDir Drop can delete cleanly.
    for &(_, blob_name, _) in files_to_link {
        let _ = std::fs::set_permissions(blobs.join(blob_name), std::fs::Permissions::from_mode(0o644));
    }
}

fn write_synth_moe_model(dir: &Path, seed: u64) {
    let (v, d, h, hkv, hd, n_exp, top_k, ie, is, layers) = (32, 16, 4, 2, 4, 4, 2, 16, 16, 2);
    let cfg = format!(
        r#"{{"model_type":"qwen2_moe","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ie},"moe_intermediate_size":{ie},
        "shared_expert_intermediate_size":{is},"num_experts":{n_exp},"num_experts_per_tok":{top_k},
        "decoder_sparse_step":1,"norm_topk_prob":true,"vocab_size":{v},"rms_norm_eps":1e-06,
        "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.4, 0.0);
    for i in 0..layers {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 0.25, 0.0);
        }
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.2, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.2, 1.0);
        add(format!("{lp}.mlp.gate.weight"), &[n_exp, d], 0.4, 0.0);
        for e in 0..n_exp {
            add(format!("{lp}.mlp.experts.{e}.gate_proj.weight"), &[ie, d], 0.25, 0.0);
            add(format!("{lp}.mlp.experts.{e}.up_proj.weight"), &[ie, d], 0.25, 0.0);
            add(format!("{lp}.mlp.experts.{e}.down_proj.weight"), &[d, ie], 0.25, 0.0);
        }
        add(format!("{lp}.mlp.shared_expert.gate_proj.weight"), &[is, d], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert.up_proj.weight"), &[is, d], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert.down_proj.weight"), &[d, is], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert_gate.weight"), &[1, d], 0.25, 0.0);
    }
    add("model.norm.weight".into(), &[d], 0.2, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn layer_weight_bits(model: &LlamaModel, layer: usize) -> (Vec<u32>, Vec<u32>) {
    let Mixer::Attention(a) = &model.layers[layer].mixer else { panic!("expected attention") };
    let Linear::Dense { w: wo, .. } = &a.o else { panic!("expected dense o_proj") };
    let FeedForward::Moe(m) = &model.layers[layer].mlp else { panic!("expected moe") };
    let Some(se) = &m.shared else { panic!("expected shared expert") };
    let Linear::Dense { w: ws, .. } = &se.mlp.down else { panic!("expected dense shared down") };
    (wo.to_bits().unwrap(), ws.to_bits().unwrap())
}

#[test]
fn transactional_wsp_warm_start_guards_and_zero_ulp_rollback() {
    let tmp = TmpDir::new("warm-start");
    let model_dir = tmp.0.join("moe_model");
    write_synth_moe_model(&model_dir, 0xfeed_face);

    let mut model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut model).unwrap();

    let orig_l0 = layer_weight_bits(&model, 0);
    let orig_l1 = layer_weight_bits(&model, 1);

    let prompt = [1u32, 5, 11, 2, 7];
    let run_logits = |m: &LlamaModel| -> Vec<f32> {
        let mut cache = m.new_cache();
        m.forward(&prompt, &mut cache, false)
            .unwrap()
            .try_astype(Dtype::F32)
            .unwrap()
            .to_vec()
            .unwrap()
    };
    let base_logits = run_logits(&model);
    let base_l0_out = model.hidden_states_at(&prompt, &[0]).unwrap()[0]
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();

    // Build an edit.safetensors bundle targeting layer 0 AttnOut + layer 1 SharedExpert.
    let mut r = Rng::new(0x3141_5926);
    let bundle_path = tmp.0.join("warm.safetensors");
    save_edit_bundle_safetensors(
        &bundle_path,
        &[
            EditBundleEntry {
                layer: 0,
                module: EditModule::AttnOut,
                out_features: 16,
                in_features: 16,
                rank: 2,
                p_f64: (0..32).map(|_| (r.uniform(-1.0, 1.0) as f64) * 0.08).collect(),
                q_f64: (0..32).map(|_| r.uniform(-1.0, 1.0) as f64).collect(),
            },
            EditBundleEntry {
                layer: 1,
                module: EditModule::SharedExpert,
                out_features: 16,
                in_features: 16,
                rank: 2,
                p_f64: (0..32).map(|_| (r.uniform(-1.0, 1.0) as f64) * 0.08).collect(),
                q_f64: (0..32).map(|_| r.uniform(-1.0, 1.0) as f64).collect(),
            },
        ],
        &[],
    )
    .unwrap();
    let bundle: EditBundle = parse_edit_bundle_safetensors(&bundle_path).unwrap();

    let mut session = WeightEditSession::new(&model).unwrap();

    // Verify routed_experts_only refusal leaves weights 0-ULP untouched.
    session.set_routed_experts_only(true);
    assert!(
        session
            .apply_edit_bundle(&mut model, &bundle, &EditRegionScale::default(), false)
            .is_err()
    );
    assert_eq!(layer_weight_bits(&model, 0), orig_l0);
    assert_eq!(layer_weight_bits(&model, 1), orig_l1);
    session.set_routed_experts_only(false);

    // Apply inside an outer snapshot frame, inspect KL + RouterDriftStats, then rollback 0-ULP!
    session.snapshot();
    let region = EditRegionScale {
        default_scale: 1.0,
        loop_layers: Some(1..2),
        loop_scale: 1.25,
        coda_scale: 1.5,
        mtp_scale: 1.5,
    };
    let count = session.apply_edit_bundle(&mut model, &bundle, &region, false).unwrap();
    assert_eq!(count, 2);
    assert_ne!(layer_weight_bits(&model, 0).0, orig_l0.0);
    assert_ne!(layer_weight_bits(&model, 1).1, orig_l1.1);

    // Inspect T0 KL guard & MoE router drift against baseline.
    let edited_logits = run_logits(&model);
    let vocab = 32usize;
    let last_base = &base_logits[(prompt.len() - 1) * vocab..];
    let last_edit = &edited_logits[(prompt.len() - 1) * vocab..];
    let kl_rep = check_kl_guard_t0(last_base, last_edit, 10.0).unwrap();
    assert!(kl_rep.kl.is_finite() && kl_rep.kl > 0.0 && kl_rep.passed);

    // Compute per-token top-2 router weights on layer 1 router before vs after edit.
    let FeedForward::Moe(m1) = &model.layers[1].mlp else { panic!("expected moe") };
    let Linear::Dense { w: router_w, .. } = &m1.router else { panic!("expected dense router") };
    let router_f32 = router_w.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let edit_l0_out = model.hidden_states_at(&prompt, &[0]).unwrap()[0]
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    let topk_router = |hid: &[f32]| -> Vec<Vec<(u16, f32)>> {
        (0..prompt.len())
            .map(|t| {
                let h = &hid[t * 16..(t + 1) * 16];
                let mut scores: Vec<(u16, f32)> = (0..4u16)
                    .map(|e| {
                        let logit: f32 = (0..16).map(|k| router_f32[(e as usize) * 16 + k] * h[k]).sum();
                        (e, logit)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let m = scores[0].1;
                let w0 = (scores[0].1 - m).exp();
                let w1 = (scores[1].1 - m).exp();
                let s = w0 + w1;
                vec![(scores[0].0, w0 / s), (scores[1].0, w1 / s)]
            })
            .collect()
    };
    let r_base = topk_router(&base_l0_out);
    let r_edit = topk_router(&edit_l0_out);
    let drift = moe_router_drift_t0(&r_base, &r_edit).unwrap();
    assert!(drift.mean_tv.is_finite() && drift.mean_d_js_nats.is_finite() && drift.mean_jaccard.is_finite());

    // Rollback outer snapshot frame -> exact 0-ULP weight & logits restoration!
    assert!(session.rollback(&mut model).unwrap());
    assert_eq!(layer_weight_bits(&model, 0), orig_l0);
    assert_eq!(layer_weight_bits(&model, 1), orig_l1);
    let restored_logits = run_logits(&model);
    let base_bits: Vec<u32> = base_logits.iter().map(|x| x.to_bits()).collect();
    let rest_bits: Vec<u32> = restored_logits.iter().map(|x| x.to_bits()).collect();
    assert_eq!(rest_bits, base_bits, "post-rollback logits must match baseline 0-ULP");
}
