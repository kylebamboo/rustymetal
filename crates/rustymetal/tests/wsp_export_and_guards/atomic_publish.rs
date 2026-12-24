//! Atomic single-commit-point directory publication tests for HF `edit.safetensors` bundle
//! patching (`wsp-hf-bundle-atomic-publish`):
//! 1. Failure injection on a split weight/scale pair across two shards failing before commit
//!    (both mid-pair between weight write and scale write, and natural mid-patch error after
//!    split pair write) -> `out_dir` does not exist / exposes neither shard, staging dir cleaned.
//! 2. Late sidecar/report/manifest write error after shard & aux staging -> `out_dir` is never
//!    published and sibling staging directory is cleaned up.
//! 3. Overwrite/target safety guards (source alias, non-empty `out_dir`, symlink `out_dir`,
//!    regular-file `out_dir`, empty `out_dir` happy & race failure) + `0-ULP` checkpoint
//!    bit-identity across library and CLI `apply-edits` (including re-patching an already-patched
//!    checkpoint carrying a stale `wsp_patch_report.json`).

use super::{TmpDir, bf16_bytes, f32_bytes};
use reference::mxfp8::{decode_ue8m0, encode_e4m3fn_rne_saturating};
use reference::rng::Rng;
use rustymetal::safetensors::encode_raw_safetensors;
use rustymetal::wsp::{
    EditBundle, EditBundleEntry, EditModule, EditRegionScale, Mxfp8FeedbackOpts,
    PatchEditBundleOpts, format_patch_manifest_json, format_patch_report_json,
    parse_edit_bundle_safetensors, patch_safetensors_dir_from_edit_bundle,
    save_edit_bundle_safetensors,
};
use rustymetal::{Error, json};
use std::cell::Cell;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;

struct SplitFixture {
    snap: PathBuf,
    blobs: PathBuf,
    edit_path: PathBuf,
    bundle: EditBundle,
    s1_orig: Vec<u8>,
    s2_orig: Vec<u8>,
    s3_orig: Vec<u8>,
}

impl SplitFixture {
    fn create(root: &Path) -> Self {
        let blobs = root.join("blobs");
        let snap = root.join("snapshots").join("rev1");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();

        let mut rng = Rng::new(0x5171_a70c);
        let (mx_m, mx_n, mx_r) = (64usize, 64usize, 2usize);
        let mut mx_w = vec![0u8; mx_m * mx_n];
        let mut mx_s = vec![0u8; mx_m * (mx_n / 32)];
        for i in 0..mx_m {
            for b in 0..(mx_n / 32) {
                let e = 124u8 + ((i * 3 + b * 7) % 3) as u8;
                mx_s[i * (mx_n / 32) + b] = e;
                let s = f64::from(decode_ue8m0(e).unwrap());
                for j in 0..32 {
                    let v = (rng.uniform(-12.0, 12.0) as f64) * s;
                    mx_w[i * mx_n + b * 32 + j] =
                        encode_e4m3fn_rne_saturating((v / s) as f32).unwrap();
                }
            }
        }
        let bf_vals: Vec<f32> = (0..16 * 16).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let bf_bytes = bf16_bytes(&bf_vals);
        let untouched = bf16_bytes(&[0.25_f32; 32]);

        // Split MXFP8 weight (Shard 1) and companion F8_E8M0 scale (Shard 2), plus untouched Shard 3.
        let s1_orig = encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", &[mx_m, mx_n], &mx_w),
                ("model.layers.1.mlp.down_proj.weight", "BF16", &[16, 16], &bf_bytes),
            ],
            &[("format", "pt")],
        )
        .unwrap();
        let s2_orig = encode_raw_safetensors(
            &[(
                "model.layers.0.self_attn.o_proj.weight_scale_inv",
                "F8_E8M0",
                &[mx_m, mx_n / 32],
                &mx_s,
            )],
            &[("format", "pt")],
        )
        .unwrap();
        let s3_orig = encode_raw_safetensors(
            &[("model.layers.2.mlp.down_proj.weight", "BF16", &[8, 4], &untouched)],
            &[("format", "pt")],
        )
        .unwrap();

        let index_json = r#"{
  "metadata": {"total_size": 1000},
  "weight_map": {
    "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00003.safetensors",
    "model.layers.1.mlp.down_proj.weight": "model-00001-of-00003.safetensors",
    "model.layers.0.self_attn.o_proj.weight_scale_inv": "model-00002-of-00003.safetensors",
    "model.layers.2.mlp.down_proj.weight": "model-00003-of-00003.safetensors"
  }
}"#;
        let config_json = r#"{"model_type":"qwen3","num_hidden_layers":3}"#;

        let files: &[(&str, &str, &[u8])] = &[
            ("model-00001-of-00003.safetensors", "blob_s1", &s1_orig),
            ("model-00002-of-00003.safetensors", "blob_s2", &s2_orig),
            ("model-00003-of-00003.safetensors", "blob_s3", &s3_orig),
            ("model.safetensors.index.json", "blob_idx", index_json.as_bytes()),
            ("config.json", "blob_cfg", config_json.as_bytes()),
        ];
        for &(snap_name, blob_name, content) in files {
            let bp = blobs.join(blob_name);
            std::fs::write(&bp, content).unwrap();
            std::fs::set_permissions(&bp, std::fs::Permissions::from_mode(0o444)).unwrap();
            symlink(Path::new("../..").join("blobs").join(blob_name), snap.join(snap_name))
                .unwrap();
        }

        let p0: Vec<f64> = (0..mx_m * mx_r).map(|_| (rng.uniform(-1.0, 1.0) as f64) * 0.04).collect();
        let q0: Vec<f64> = (0..mx_n * mx_r).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();
        let p1: Vec<f64> = (0..16).map(|_| (rng.uniform(-1.0, 1.0) as f64) * 0.05).collect();
        let q1: Vec<f64> = (0..16).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();

        let edit_path = root.join("edit.safetensors");
        save_edit_bundle_safetensors(
            &edit_path,
            &[
                EditBundleEntry {
                    layer: 0,
                    module: EditModule::AttnOut,
                    out_features: mx_m,
                    in_features: mx_n,
                    rank: mx_r,
                    p_f64: p0,
                    q_f64: q0,
                },
                EditBundleEntry {
                    layer: 1,
                    module: EditModule::DenseMlp,
                    out_features: 16,
                    in_features: 16,
                    rank: 1,
                    p_f64: p1,
                    q_f64: q1,
                },
            ],
            &[],
        )
        .unwrap();
        let bundle = parse_edit_bundle_safetensors(&edit_path).unwrap();

        Self { snap, blobs, edit_path, bundle, s1_orig, s2_orig, s3_orig }
    }

    fn assert_blobs_untouched(&self) {
        assert_eq!(std::fs::read(self.blobs.join("blob_s1")).unwrap(), self.s1_orig);
        assert_eq!(std::fs::read(self.blobs.join("blob_s2")).unwrap(), self.s2_orig);
        assert_eq!(std::fs::read(self.blobs.join("blob_s3")).unwrap(), self.s3_orig);
    }

    fn restore_blob_perms(&self) {
        for name in ["blob_s1", "blob_s2", "blob_s3", "blob_idx", "blob_cfg"] {
            let _ = std::fs::set_permissions(
                self.blobs.join(name),
                std::fs::Permissions::from_mode(0o644),
            );
        }
    }
}

fn leftover_stage_entries(dir: &Path) -> Vec<String> {
    if !dir.is_dir() {
        return Vec::new();
    }
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .filter(|n| n.starts_with(".rxwsp-"))
        .collect()
}

#[test]
fn atomic_publish_split_weight_scale_failure_exposes_neither_shard_and_cleans_stage() {
    let tmp = TmpDir::new("atomic-split-fail");
    let fx = SplitFixture::create(&tmp.0);
    let opts = PatchEditBundleOpts::default();

    // 1. Injected failure strictly between Shard 1 weight write and Shard 2 companion scale write.
    let out_mid_pair = tmp.0.join("out_mid_pair");
    let saw_after_weight = Cell::new(false);
    let err = opts
        .patch_safetensors_dir_with_hooks(
            &fx.snap,
            &fx.bundle,
            &out_mid_pair,
            |_| Ok(Vec::new()),
            |ev| {
                if ev == "after_weight_write" {
                    saw_after_weight.set(true);
                    return Err(Error::Io("injected scale-shard write failure".into()));
                }
                Ok(())
            },
        )
        .unwrap_err();
    assert!(saw_after_weight.get(), "hook must trigger after weight shard write");
    assert!(
        matches!(err, Error::Io(ref s) if s.contains("injected scale-shard write failure")),
        "unexpected error: {err:?}"
    );
    assert!(
        std::fs::symlink_metadata(&out_mid_pair).is_err(),
        "out_dir must not exist after mid-pair failure"
    );
    assert!(
        leftover_stage_entries(&tmp.0).is_empty(),
        "staging dir must be cleaned up: {:?}",
        leftover_stage_entries(&tmp.0)
    );
    fx.assert_blobs_untouched();

    // 2. Natural mid-patch failure (zero hooks): split MXFP8 pair (Shard 1 + Shard 2) writes
    //    completely into stage_dir, then tensor 2 (F32 NaN in Shard 2) fails before commit.
    let nat_src = tmp.0.join("nat_split_src");
    std::fs::create_dir_all(&nat_src).unwrap();
    let nat_w = vec![0x38u8; 4 * 32];
    let nat_s = vec![127u8; 4];
    let mut nan_f32 = vec![0.5_f32; 16];
    nan_f32[3] = f32::NAN;
    std::fs::write(
        nat_src.join("model-00001-of-00002.safetensors"),
        encode_raw_safetensors(
            &[("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", &[4, 32], &nat_w)],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        nat_src.join("model-00002-of-00002.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight_scale_inv", "F8_E8M0", &[4, 1], &nat_s),
                ("model.layers.1.mlp.down_proj.weight", "F32", &[4, 4], &f32_bytes(&nan_f32)),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    std::fs::write(nat_src.join("config.json"), r#"{"model_type":"qwen3","num_hidden_layers":2}"#)
        .unwrap();
    std::fs::write(
        nat_src.join("model.safetensors.index.json"),
        r#"{"metadata":{},"weight_map":{"model.layers.0.self_attn.o_proj.weight":"model-00001-of-00002.safetensors","model.layers.0.self_attn.o_proj.weight_scale_inv":"model-00002-of-00002.safetensors","model.layers.1.mlp.down_proj.weight":"model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();
    let nat_bundle = EditBundle {
        entries: vec![
            EditBundleEntry {
                layer: 0,
                module: EditModule::AttnOut,
                out_features: 4,
                in_features: 32,
                rank: 1,
                p_f64: vec![0.05; 4],
                q_f64: vec![1.0; 32],
            },
            EditBundleEntry {
                layer: 1,
                module: EditModule::DenseMlp,
                out_features: 4,
                in_features: 4,
                rank: 1,
                p_f64: vec![0.1; 4],
                q_f64: vec![1.0; 4],
            },
        ],
        metadata: Vec::new(),
    };
    let out_nat = tmp.0.join("out_natural_fail");
    let nat_err = patch_safetensors_dir_from_edit_bundle(&nat_src, &nat_bundle, &out_nat, &opts)
        .unwrap_err();
    assert!(
        matches!(nat_err, Error::Format(ref s) if s.contains("non-finite")),
        "expected non-finite format error, got {nat_err:?}"
    );
    assert!(
        std::fs::symlink_metadata(&out_nat).is_err(),
        "out_dir must not exist after natural post-split-pair failure"
    );
    assert!(leftover_stage_entries(&tmp.0).is_empty());

    // 3. Split FP8 block-scale (F32 scale in Shard 2) failing at after_weight_write.
    let fp8_src = tmp.0.join("fp8_split_src");
    std::fs::create_dir_all(&fp8_src).unwrap();
    std::fs::write(
        fp8_src.join("model-00001-of-00002.safetensors"),
        encode_raw_safetensors(
            &[("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", &[4, 4], &[0x38u8; 16])],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        fp8_src.join("model-00002-of-00002.safetensors"),
        encode_raw_safetensors(
            &[(
                "model.layers.0.self_attn.o_proj.weight_scale_inv",
                "F32",
                &[1, 1],
                &f32_bytes(&[1.0]),
            )],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        fp8_src.join("config.json"),
        r#"{"model_type":"qwen3","num_hidden_layers":1,"quantization_config":{"weight_block_size":[4,4]}}"#,
    )
    .unwrap();
    std::fs::write(
        fp8_src.join("model.safetensors.index.json"),
        r#"{"metadata":{},"weight_map":{"model.layers.0.self_attn.o_proj.weight":"model-00001-of-00002.safetensors","model.layers.0.self_attn.o_proj.weight_scale_inv":"model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();
    let fp8_bundle = EditBundle {
        entries: vec![EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 4,
            in_features: 4,
            rank: 1,
            p_f64: vec![0.1; 4],
            q_f64: vec![1.0; 4],
        }],
        metadata: Vec::new(),
    };
    let out_fp8 = tmp.0.join("out_fp8_split_fail");
    let fp8_err = opts
        .patch_safetensors_dir_with_hooks(
            &fp8_src,
            &fp8_bundle,
            &out_fp8,
            |_| Ok(Vec::new()),
            |ev| {
                if ev == "after_weight_write" {
                    Err(Error::Io("injected fp8 block-scale write failure".into()))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
    assert!(matches!(fp8_err, Error::Io(ref s) if s.contains("fp8 block-scale")));
    assert!(std::fs::symlink_metadata(&out_fp8).is_err());
    assert!(leftover_stage_entries(&tmp.0).is_empty());

    fx.restore_blob_perms();
}

#[test]
fn atomic_publish_late_sidecar_report_manifest_errors_never_publish_out_dir() {
    let tmp = TmpDir::new("atomic-sidecar-fail");
    let fx = SplitFixture::create(&tmp.0);
    let opts = PatchEditBundleOpts {
        dirty_shards_only: true,
        ..PatchEditBundleOpts::default()
    };

    // 1. Late report/manifest generator failure AFTER all shards are patched & synced.
    let out_cb_fail = tmp.0.join("out_sidecar_cb_fail");
    let shards_synced = Cell::new(false);
    let err = opts
        .patch_safetensors_dir_with_hooks(
            &fx.snap,
            &fx.bundle,
            &out_cb_fail,
            |rep| {
                assert_eq!(rep.shards_patched, 2);
                Err(Error::Io("injected late report/manifest error".into()))
            },
            |ev| {
                if ev == "after_shards_synced" {
                    shards_synced.set(true);
                }
                Ok(())
            },
        )
        .unwrap_err();
    assert!(shards_synced.get(), "all shards must be staged and synced before sidecar failure");
    assert!(matches!(err, Error::Io(ref s) if s.contains("injected late report/manifest error")));
    assert!(std::fs::symlink_metadata(&out_cb_fail).is_err());
    assert!(leftover_stage_entries(&tmp.0).is_empty());

    // 2. Second sidecar fails (colliding with a shard, duplicate, or invalid path) AFTER
    //    `wsp_patch_report.json` was already written and synced inside stage_dir.
    for (tag, bad_name) in [
        ("shard_collision", "model-00001-of-00003.safetensors"),
        ("duplicate_sidecar", "wsp_patch_report.json"),
        ("path_traversal", "../escape.json"),
    ] {
        let out_p = tmp.0.join(format!("out_bad_sidecar_{tag}"));
        let err = opts
            .patch_safetensors_dir_with_sidecars(&fx.snap, &fx.bundle, &out_p, |rep| {
                Ok(vec![
                    (
                        "wsp_patch_report.json".to_string(),
                        format_patch_report_json(&fx.snap, &fx.edit_path, &out_p, rep).into_bytes(),
                    ),
                    (bad_name.to_string(), b"{}".to_vec()),
                ])
            })
            .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "{tag}: got {err:?}");
        assert!(std::fs::symlink_metadata(&out_p).is_err(), "{tag}: out_dir must not be published");
        assert!(leftover_stage_entries(&tmp.0).is_empty(), "{tag}: staging dir leaked");
    }

    // 3. Failure immediately before directory rename AFTER both `wsp_patch_report.json` and
    //    `patch_manifest.json` are written, synced, and staging dir is fsync'd.
    let out_pre_rename = tmp.0.join("out_pre_rename_fail");
    let saw_pre_publish = Cell::new(false);
    let err = opts
        .patch_safetensors_dir_with_hooks(
            &fx.snap,
            &fx.bundle,
            &out_pre_rename,
            |rep| {
                Ok(vec![
                    (
                        "wsp_patch_report.json".to_string(),
                        format_patch_report_json(&fx.snap, &fx.edit_path, &out_pre_rename, rep)
                            .into_bytes(),
                    ),
                    (
                        "patch_manifest.json".to_string(),
                        format_patch_manifest_json(&fx.snap, &fx.edit_path, rep).into_bytes(),
                    ),
                ])
            },
            |ev| {
                if ev == "before_dir_publish" {
                    saw_pre_publish.set(true);
                    return Err(Error::Io("injected pre-rename publish failure".into()));
                }
                Ok(())
            },
        )
        .unwrap_err();
    assert!(saw_pre_publish.get());
    assert!(matches!(err, Error::Io(ref s) if s.contains("pre-rename publish failure")));
    assert!(std::fs::symlink_metadata(&out_pre_rename).is_err());
    assert!(leftover_stage_entries(&tmp.0).is_empty());
    fx.assert_blobs_untouched();

    fx.restore_blob_perms();
}

#[test]
fn atomic_publish_overwrite_guards_empty_dir_race_and_zero_ulp_cli_parity() {
    let tmp = TmpDir::new("atomic-guards-parity");
    let fx = SplitFixture::create(&tmp.0);
    let opts = PatchEditBundleOpts {
        region_scale: EditRegionScale::default(),
        mxfp8_opts: Mxfp8FeedbackOpts::default(),
        include_mtp: true,
        copy_shards: false,
        dirty_shards_only: false,
        allow_routed_experts: false,
    };

    // 1. Source alias (direct & symlink) preserves verbatim overwrite refusal string.
    let sym_to_src = tmp.0.join("sym_to_src");
    symlink(&fx.snap, &sym_to_src).unwrap();
    for alias in [&fx.snap, &sym_to_src] {
        let err = patch_safetensors_dir_from_edit_bundle(&fx.snap, &fx.bundle, alias, &opts)
            .unwrap_err();
        let want = format!(
            "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
            alias.display(),
            fx.snap.display()
        );
        assert!(matches!(err, Error::InvalidArgument(ref s) if s == &want), "got {err:?}");
    }

    // 2. Existing non-empty out_dir refused before staging; sentinel file untouched.
    let non_empty = tmp.0.join("existing_non_empty");
    std::fs::create_dir_all(&non_empty).unwrap();
    let sentinel = non_empty.join("sentinel.txt");
    std::fs::write(&sentinel, b"keep-me").unwrap();
    let err = patch_safetensors_dir_from_edit_bundle(&fx.snap, &fx.bundle, &non_empty, &opts)
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s.contains("refusing to overwrite non-empty out_dir")),
        "got {err:?}"
    );
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep-me");
    assert!(leftover_stage_entries(&tmp.0).is_empty());

    // 3. Existing symlink (dangling, dir symlink, and trailing-slash symlink) & regular file refused.
    let dangling_sym = tmp.0.join("dangling_out_sym");
    symlink(tmp.0.join("does_not_exist_target"), &dangling_sym).unwrap();
    let empty_target = tmp.0.join("empty_target");
    std::fs::create_dir_all(&empty_target).unwrap();
    let dir_sym = tmp.0.join("dir_out_sym");
    symlink(&empty_target, &dir_sym).unwrap();
    let dir_sym_slash = PathBuf::from(format!("{}/", dir_sym.display()));
    let reg_file = tmp.0.join("existing_file");
    std::fs::write(&reg_file, b"regular-file").unwrap();

    for bad_out in [&dangling_sym, &dir_sym, &dir_sym_slash, &reg_file] {
        let err = patch_safetensors_dir_from_edit_bundle(&fx.snap, &fx.bundle, bad_out, &opts)
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref s) if s.contains("refusing to overwrite existing symlink or non-directory out_dir")),
            "{}: got {err:?}",
            bad_out.display()
        );
    }
    assert_eq!(std::fs::read(&reg_file).unwrap(), b"regular-file");
    assert!(leftover_stage_entries(&tmp.0).is_empty());

    // 4. Existing empty out_dir: stays empty on pre-commit error, and fails closed if populated
    //    concurrently right before rename!
    let race_dir = tmp.0.join("empty_race_dir");
    std::fs::create_dir_all(&race_dir).unwrap();
    let race_err = opts
        .patch_safetensors_dir_with_hooks(
            &fx.snap,
            &fx.bundle,
            &race_dir,
            |_| Ok(Vec::new()),
            |ev| {
                if ev == "before_dir_publish" {
                    std::fs::write(race_dir.join("concurrent.txt"), b"from-other-writer").unwrap();
                }
                Ok(())
            },
        )
        .unwrap_err();
    assert!(
        matches!(race_err, Error::InvalidArgument(ref s) if s.contains("refusing to overwrite non-empty out_dir")),
        "expected concurrent non-empty refusal, got {race_err:?}"
    );
    assert_eq!(std::fs::read(race_dir.join("concurrent.txt")).unwrap(), b"from-other-writer");
    assert!(!race_dir.join("model-00001-of-00003.safetensors").exists());
    assert!(leftover_stage_entries(&tmp.0).is_empty());

    // 5. Happy path: library (into non-existent dir), library (into existing empty dir), and CLI
    //    `rustymetal wsp apply-edits` produce 0-ULP byte-identical shards & aux files with atomic
    //    sidecar publication and zero leftover temp artifacts!
    let out_lib = tmp.0.join("happy_lib");
    let rep_lib = patch_safetensors_dir_from_edit_bundle(&fx.snap, &fx.bundle, &out_lib, &opts)
        .unwrap();
    assert_eq!((rep_lib.shards_patched, rep_lib.shards_cloned), (2, 1));

    let out_empty = tmp.0.join("happy_existing_empty");
    std::fs::create_dir_all(&out_empty).unwrap();
    let rep_empty =
        patch_safetensors_dir_from_edit_bundle(&fx.snap, &fx.bundle, &out_empty, &opts).unwrap();
    assert_eq!(rep_empty.wsp_patch_digest, rep_lib.wsp_patch_digest);

    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let out_cli = tmp.0.join("happy_cli");
    let cli = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            fx.snap.to_str().unwrap(),
            "--edits",
            fx.edit_path.to_str().unwrap(),
            "--out",
            out_cli.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "CLI apply-edits failed: stdout={} stderr={}",
        String::from_utf8_lossy(&cli.stdout),
        String::from_utf8_lossy(&cli.stderr)
    );

    for fname in [
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
        "model.safetensors.index.json",
        "config.json",
    ] {
        let lib_bytes = std::fs::read(out_lib.join(fname)).unwrap();
        assert_eq!(std::fs::read(out_empty.join(fname)).unwrap(), lib_bytes, "empty-dir 0-ULP {fname}");
        assert_eq!(std::fs::read(out_cli.join(fname)).unwrap(), lib_bytes, "cli 0-ULP {fname}");
    }
    assert_eq!(std::fs::read(out_cli.join("model-00003-of-00003.safetensors")).unwrap(), fx.s3_orig);
    let rep_json =
        json::parse(&std::fs::read_to_string(out_cli.join("wsp_patch_report.json")).unwrap())
            .unwrap();
    assert_eq!(
        rep_json.get("wsp_patch_digest").and_then(json::Json::as_str),
        Some(rep_lib.wsp_patch_digest.as_str())
    );
    assert!(leftover_stage_entries(&tmp.0).is_empty());
    assert!(leftover_stage_entries(&out_cli).is_empty());

    // 6. Re-patching an already-patched directory (carrying a stale `wsp_patch_report.json`)
    //    cleanly replaces the stale report inside the new atomic generation!
    let out_repatch = tmp.0.join("happy_repatched");
    let cli2 = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            out_cli.to_str().unwrap(),
            "--edits",
            fx.edit_path.to_str().unwrap(),
            "--out",
            out_repatch.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cli2.status.success(),
        "re-patch CLI failed: stderr={}",
        String::from_utf8_lossy(&cli2.stderr)
    );
    let rep2 =
        json::parse(&std::fs::read_to_string(out_repatch.join("wsp_patch_report.json")).unwrap())
            .unwrap();
    assert_eq!(
        rep2.get("out_dir").and_then(json::Json::as_str),
        Some(out_repatch.to_string_lossy().as_ref())
    );
    assert!(leftover_stage_entries(&tmp.0).is_empty());
    assert!(leftover_stage_entries(&out_repatch).is_empty());

    // 7. CLI `--dirty-shards-only` publishes both `wsp_patch_report.json` and `patch_manifest.json`
    //    atomically with 0-ULP dirty shards.
    let out_dirty = tmp.0.join("happy_dirty");
    let cli_dirty = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            fx.snap.to_str().unwrap(),
            "--edits",
            fx.edit_path.to_str().unwrap(),
            "--out",
            out_dirty.to_str().unwrap(),
            "--dirty-shards-only",
        ])
        .output()
        .unwrap();
    assert!(
        cli_dirty.status.success(),
        "dirty CLI failed: stderr={}",
        String::from_utf8_lossy(&cli_dirty.stderr)
    );
    assert_eq!(
        std::fs::read(out_dirty.join("model-00001-of-00003.safetensors")).unwrap(),
        std::fs::read(out_lib.join("model-00001-of-00003.safetensors")).unwrap()
    );
    assert_eq!(
        std::fs::read(out_dirty.join("model-00002-of-00003.safetensors")).unwrap(),
        std::fs::read(out_lib.join("model-00002-of-00003.safetensors")).unwrap()
    );
    assert!(!out_dirty.join("model-00003-of-00003.safetensors").exists());
    assert!(out_dirty.join("wsp_patch_report.json").is_file());
    assert!(out_dirty.join("patch_manifest.json").is_file());
    assert!(leftover_stage_entries(&tmp.0).is_empty());
    assert!(leftover_stage_entries(&out_dirty).is_empty());

    fx.assert_blobs_untouched();
    fx.restore_blob_perms();
}

#[test]
fn atomic_publish_stage_dir_sync_failure_propagates_fail_closed_and_cleans_stage() {
    let tmp = TmpDir::new("atomic-stage-sync-fail");
    let fx = SplitFixture::create(&tmp.0);

    // 1. Direct fail-closed check on `sync_stage_dir_fd_with`: every errno (including
    //    EPERM, EACCES, EINVAL, ENOTSUP/Unsupported, and EIO that `sync_parent_dir_with`
    //    would downgrade to a warning) must propagate as path-qualified `Error::Io`.
    let probe_dir = tmp.0.join("probe_stage_dir");
    std::fs::create_dir_all(&probe_dir).unwrap();
    let probe_fd = std::fs::File::open(&probe_dir).unwrap();
    let probe_prefix = format!("{}: ", probe_dir.display());
    for (tag, io_err) in [
        ("eperm", std::io::Error::from_raw_os_error(1)),
        ("eacces", std::io::Error::from_raw_os_error(13)),
        ("einval", std::io::Error::from_raw_os_error(22)),
        ("unsupported", std::io::Error::new(std::io::ErrorKind::Unsupported, "enotsup")),
        ("eio", std::io::Error::from_raw_os_error(5)),
    ] {
        let err = PatchEditBundleOpts::sync_stage_dir_fd_with(&probe_dir, &probe_fd, |_| {
            Err(io_err)
        })
        .unwrap_err();
        assert!(
            matches!(err, Error::Io(ref s) if s.starts_with(&probe_prefix)),
            "{tag}: expected path-qualified Error::Io starting with {probe_prefix:?}, got {err:?}"
        );
    }

    // 2. End-to-end injected stage-dir sync failure after shards, aux, and sidecars are staged:
    //    must fail closed before `before_dir_publish` / `rename`, never publish `out_dir`,
    //    remove all sibling staging residue, and leave source blobs untouched.
    let opts = PatchEditBundleOpts {
        dirty_shards_only: true,
        ..PatchEditBundleOpts::default()
    };
    let out_sync_fail = tmp.0.join("out_stage_sync_fail");
    let saw_sync = Cell::new(false);
    let saw_pre_publish = Cell::new(false);
    let err = opts
        .patch_safetensors_dir_with_hooks(
            &fx.snap,
            &fx.bundle,
            &out_sync_fail,
            |rep| {
                Ok(vec![
                    (
                        "wsp_patch_report.json".to_string(),
                        format_patch_report_json(&fx.snap, &fx.edit_path, &out_sync_fail, rep)
                            .into_bytes(),
                    ),
                    (
                        "patch_manifest.json".to_string(),
                        format_patch_manifest_json(&fx.snap, &fx.edit_path, rep).into_bytes(),
                    ),
                ])
            },
            |ev| {
                if ev == "stage_dir_sync" {
                    saw_sync.set(true);
                    return Err(Error::Io("injected stage_dir fsync EPERM".into()));
                }
                if ev == "before_dir_publish" {
                    saw_pre_publish.set(true);
                }
                Ok(())
            },
        )
        .unwrap_err();
    assert!(saw_sync.get(), "stage_dir_sync hook must run before rename");
    assert!(!saw_pre_publish.get(), "rename phase must not run after stage_dir sync failure");
    assert!(
        matches!(err, Error::Io(ref s) if s.contains(".rxwsp-eb-stage-") && s.contains("injected stage_dir fsync EPERM")),
        "expected path-qualified stage-dir Error::Io, got {err:?}"
    );
    assert!(
        std::fs::symlink_metadata(&out_sync_fail).is_err(),
        "out_dir must not be published when stage_dir sync fails"
    );
    assert!(
        leftover_stage_entries(&tmp.0).is_empty(),
        "staging dir residue must be cleaned up: {:?}",
        leftover_stage_entries(&tmp.0)
    );
    fx.assert_blobs_untouched();
    fx.restore_blob_perms();
}
