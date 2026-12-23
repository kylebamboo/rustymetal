#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice A (`gemma4-cow-safetensors-export`) streaming writer verification suite:
//! - Overwrite, symlink-aliasing, `src_dir/sub/..`, chained CoW, live `MAP_PRIVATE` overwrite, and
//!   mid-write multi-shard `StagedGuard` cleanup tests (`approved-spec.md` §2.1, §2.4, §2.5).
//! - Zero Metal buffer / `HOSTMEM_MAPPED_LIVE` leak invariant across `save_patched_safetensors`
//!   (both mapped and `--no-mmap`).

#[allow(unused_imports)]
pub(crate) use crate::gemma4_safetensors as g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::finetune::{PatchOpts, PatchSource, PatchTensor, save_patched_safetensors};
use rustymetal::safetensors::SafeTensors;
use rustymetal::{Array, Device, Dtype, Error, alloc, json, safetensors, set_map_weight_files};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use tmp_path::TmpPath;

/// Process-local lock so `set_map_weight_files` and global `alloc::live_*` / `HOSTMEM_MAPPED_LIVE`
/// counters cannot race between sibling tests in this binary under parallel `cargo test`.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn write_two_shard_fixture(dir: &Path) {
    g4st::write_checkpoint(dir);
    // Include `total_parameters` in `model.safetensors.index.json` + `processor_config.json`.
    let idx_path = dir.join("model.safetensors.index.json");
    let raw = std::fs::read_to_string(&idx_path).unwrap();
    let updated = raw.replacen(
        r#"{"metadata":{"total_size":"#,
        r#"{"metadata":{"total_parameters":26544,"total_size":"#,
        1,
    );
    assert_ne!(raw, updated);
    std::fs::write(&idx_path, updated).unwrap();
    std::fs::write(dir.join("processor_config.json"), r#"{"image_size":224}"#).unwrap();
}

#[test]
fn overwrite_symlink_dotdot_chained_cow_live_mmap_and_midwrite_cleanup() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-safety", "work");
    let src = work.join("src");
    write_two_shard_fixture(&src);

    let s1_path = src.join("model-00001-of-00002.safetensors");
    let s2_path = src.join("model-00002-of-00002.safetensors");
    let s1_bytes_before = std::fs::read(&s1_path).unwrap();
    let s2_bytes_before = std::fs::read(&s2_path).unwrap();
    let s1_md_before = std::fs::metadata(&s1_path).unwrap();
    let s2_md_before = std::fs::metadata(&s2_path).unwrap();

    // 1. Refuse `out_dir == src_dir`, symlink-to-`src_dir`, and `src_dir/sub/..` (where `sub` does
    //    not exist!) with exact pinned `InvalidArgument` string and zero `src_dir` mutation.
    let link_to_src = work.join("link-to-src");
    std::os::unix::fs::symlink(&src, &link_to_src).unwrap();
    let dotdot_into_src = src.join("nonexistent_sub").join("..");
    for bad_out in [&src, &link_to_src, &dotdot_into_src] {
        let err = save_patched_safetensors(&src, bad_out, &[], &PatchOpts::default()).unwrap_err();
        match err {
            Error::InvalidArgument(msg) => assert_eq!(
                msg,
                format!(
                    "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
                    bad_out.display(),
                    src.display()
                )
            ),
            other => panic!("expected InvalidArgument for {bad_out:?}, got {other:?}"),
        }
    }
    assert!(!src.join("nonexistent_sub").exists(), "src_dir/nonexistent_sub must never be created");
    assert_eq!(std::fs::read(&s1_path).unwrap(), s1_bytes_before);
    assert_eq!(std::fs::read(&s2_path).unwrap(), s2_bytes_before);

    // 2. Patch `lm_head.weight` (in Shard 2) -> Shard 1 symlinked, Shard 2 rewritten, metadata +
    //    `total_parameters` + `total_size` preserved.
    let edit1 = work.join("edit1");
    let new_head = Array::from_slice(
        &vec![0.125_f32; g4st::V * g4st::D],
        &[g4st::V, g4st::D],
        Device::Cpu,
    )
    .unwrap()
    .try_astype(Dtype::BF16)
    .unwrap();
    new_head.eval().unwrap();
    let rep1 = save_patched_safetensors(
        &src,
        &edit1,
        &[PatchTensor {
            name: "lm_head.weight".into(),
            source: PatchSource::Whole(new_head.clone()),
        }],
        &PatchOpts::default(),
    )
    .unwrap();
    assert_eq!((rep1.shards_rewritten, rep1.shards_linked), (1, 1));
    assert!(rep1.bytes_written > 0);
    assert!(edit1.join("processor_config.json").is_file());
    let idx1 =
        json::parse_bytes(&std::fs::read(edit1.join("model.safetensors.index.json")).unwrap())
            .unwrap();
    assert_eq!(
        idx1.get("metadata").unwrap().get("total_parameters").unwrap().as_u64(),
        Some(26544)
    );
    assert_eq!(
        idx1.get("metadata").unwrap().get("total_size").unwrap().as_u64(),
        Some(g4st::raw_weight_bytes() as u64)
    );

    // 3. Chained CoW `src -> edit1 -> edit2`: `edit2`'s untouched Shard 1 symlink points directly
    //    to `canonicalize(src/shard1)` (surviving even if `edit1` is later modified).
    let edit2 = work.join("edit2");
    let new_head2 = Array::from_slice(
        &vec![-0.25_f32; g4st::V * g4st::D],
        &[g4st::V, g4st::D],
        Device::Cpu,
    )
    .unwrap()
    .try_astype(Dtype::BF16)
    .unwrap();
    new_head2.eval().unwrap();
    save_patched_safetensors(
        &edit1,
        &edit2,
        &[PatchTensor { name: "lm_head.weight".into(), source: PatchSource::Whole(new_head2) }],
        &PatchOpts::default(),
    )
    .unwrap();
    let edit2_s1_target = std::fs::read_link(edit2.join("model-00001-of-00002.safetensors")).unwrap();
    assert_eq!(edit2_s1_target, std::fs::canonicalize(&s1_path).unwrap());

    // 4. Open a live `MAP_PRIVATE` `SafeTensors` reader on `edit1`, then overwrite `edit1` touching
    //    Shard 1 (which was previously a symlink to `src`'s Shard 1!). Verify:
    //    - `src` Shard 1 & 2 `(dev, ino)` and raw bytes are 100% untouched;
    //    - the live `MAP_PRIVATE` reader stays `SIGBUS`-free and still reads its original values;
    //    - a fresh reader on `edit1` observes the updated Shard 1 tensor!
    let live_reader_s1 =
        SafeTensors::open(edit1.join("model-00001-of-00002.safetensors"), Device::Cpu).unwrap();
    let live_reader_s2 =
        SafeTensors::open(edit1.join("model-00002-of-00002.safetensors"), Device::Cpu).unwrap();
    assert!(live_reader_s1.is_mapped() && live_reader_s2.is_mapped());
    let embed_name = format!("{}embed_tokens.weight", g4st::PREFIX);
    let orig_embed_bits = live_reader_s1.get(&embed_name).unwrap().to_bits().unwrap();
    let orig_edit1_head_bits = live_reader_s2.get("lm_head.weight").unwrap().to_bits().unwrap();

    let patched_embed = Array::from_slice(
        &vec![0.5_f32; g4st::V * g4st::D],
        &[g4st::V, g4st::D],
        Device::Cpu,
    )
    .unwrap()
    .try_astype(Dtype::BF16)
    .unwrap();
    patched_embed.eval().unwrap();
    save_patched_safetensors(
        &src,
        &edit1,
        &[PatchTensor {
            name: embed_name.clone(),
            source: PatchSource::Whole(patched_embed.clone()),
        }],
        &PatchOpts::default(),
    )
    .unwrap();

    // `src` shards have identical `(dev, ino)` and identical raw bytes!
    let s1_md_after = std::fs::metadata(&s1_path).unwrap();
    let s2_md_after = std::fs::metadata(&s2_path).unwrap();
    assert_eq!((s1_md_after.dev(), s1_md_after.ino()), (s1_md_before.dev(), s1_md_before.ino()));
    assert_eq!((s2_md_after.dev(), s2_md_after.ino()), (s2_md_before.dev(), s2_md_before.ino()));
    assert_eq!(std::fs::read(&s1_path).unwrap(), s1_bytes_before);
    assert_eq!(std::fs::read(&s2_path).unwrap(), s2_bytes_before);

    // Live `MAP_PRIVATE` readers remain SIGBUS-free and read their snapshot seamlessly.
    assert_eq!(live_reader_s1.get(&embed_name).unwrap().to_bits().unwrap(), orig_embed_bits);
    assert_eq!(live_reader_s2.get("lm_head.weight").unwrap().to_bits().unwrap(), orig_edit1_head_bits);

    // Also test single-file CoW symlink overwrite (`DirState::Single` where `out/model.safetensors`
    // is a symlink to `single_src/model.safetensors`).
    let single_src = work.join("single_src");
    let single_out = work.join("single_out");
    std::fs::create_dir_all(&single_src).unwrap();
    safetensors::save(single_src.join("model.safetensors"), &[("w", &new_head)], &[]).unwrap();
    let single_src_bytes = std::fs::read(single_src.join("model.safetensors")).unwrap();
    let single_src_md = std::fs::metadata(single_src.join("model.safetensors")).unwrap();
    save_patched_safetensors(&single_src, &single_out, &[], &PatchOpts::default()).unwrap();
    assert!(
        std::fs::symlink_metadata(single_out.join("model.safetensors"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    save_patched_safetensors(
        &single_src,
        &single_out,
        &[PatchTensor { name: "w".into(), source: PatchSource::Whole(patched_embed.clone()) }],
        &PatchOpts::default(),
    )
    .unwrap();
    assert!(
        std::fs::symlink_metadata(single_out.join("model.safetensors"))
            .unwrap()
            .file_type()
            .is_file(),
        "overwriting single-file CoW symlink must replace the symlink with a regular file"
    );
    let single_src_md_after = std::fs::metadata(single_src.join("model.safetensors")).unwrap();
    assert_eq!(
        (single_src_md_after.dev(), single_src_md_after.ino()),
        (single_src_md.dev(), single_src_md.ino())
    );
    assert_eq!(std::fs::read(single_src.join("model.safetensors")).unwrap(), single_src_bytes);

    // 5a. Mid-write IO error AFTER Shard 1 `.rxst-*.tmp` is written and synced cleans all `.tmp`
    //     files via `StagedGuard`.
    let mid_src = work.join("mid_src");
    write_two_shard_fixture(&mid_src);
    let mid_s2 = mid_src.join("model-00002-of-00002.safetensors");
    std::fs::set_permissions(&mid_s2, std::fs::Permissions::from_mode(0o000)).unwrap();
    let mid_out = work.join("mid_out");
    let mid_res = save_patched_safetensors(
        &mid_src,
        &mid_out,
        &[PatchTensor { name: embed_name, source: PatchSource::Whole(patched_embed) }],
        &PatchOpts { copy_shards: true },
    );
    std::fs::set_permissions(&mid_s2, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(mid_res.is_err(), "unreadable Shard 2 under --copy-shards must fail");
    assert!(
        std::fs::read_dir(&mid_out).unwrap().next().is_none(),
        "StagedGuard must unlink Shard 1 .tmp and Shard 2 .tmp on mid-write failure"
    );

    // 5b. Read-only `out_dir` symlink `EACCES` fails closed with pinned `--copy-shards` hint and
    //     zero `.rxst-*.tmp` files left behind.
    let ro_out = work.join("ro_out");
    std::fs::create_dir_all(&ro_out).unwrap();
    std::fs::set_permissions(&ro_out, std::fs::Permissions::from_mode(0o555)).unwrap();
    let ro_res = save_patched_safetensors(&src, &ro_out, &[], &PatchOpts { copy_shards: false });
    std::fs::set_permissions(&ro_out, std::fs::Permissions::from_mode(0o755)).unwrap();
    let ro_err = ro_res.unwrap_err();
    match ro_err {
        Error::Io(msg) => assert!(
            msg.contains("failed to symlink untouched shard")
                && msg.contains("(pass --copy-shards to copy instead)"),
            "unexpected symlink error string: {msg}"
        ),
        other => panic!("expected Error::Io, got {other:?}"),
    }
    assert!(std::fs::read_dir(&ro_out).unwrap().next().is_none());
}

#[test]
fn save_patched_safetensors_refusal_matrix_and_zero_leak_invariant() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-refusals", "work");
    let src = work.join("src");
    write_two_shard_fixture(&src);

    // 1. Bad `weight_map` shard names (`Format`).
    for bad_name in ["../evil.safetensors", "sub/s.safetensors", "a\\b.safetensors", ".hidden.safetensors"] {
        let bad_src = work.join(format!("bad-idx-{}", bad_name.replace(['/', '\\', '.'], "_")));
        std::fs::create_dir_all(&bad_src).unwrap();
        std::fs::write(bad_src.join("model.safetensors.index.json"), format!(r#"{{"weight_map":{{"a":{bad_name:?}}}}}"#)).unwrap();
        let err = save_patched_safetensors(&bad_src, work.join("unused_out"), &[], &PatchOpts::default()).unwrap_err();
        match err {
            Error::Format(msg) => assert_eq!(msg, format!("weight_map file name {bad_name:?}")),
            other => panic!("expected Format for {bad_name:?}, got {other:?}"),
        }
    }

    // 2. Partial `out_dir` (`Unsupported`).
    let partial_out = work.join("partial_out");
    std::fs::create_dir_all(&partial_out).unwrap();
    let dummy = Array::from_slice(&[1.0_f32, 2.0], &[2], Device::Cpu).unwrap();
    safetensors::save(partial_out.join("model-00001-of-00002.safetensors"), &[("a", &dummy)], &[]).unwrap();
    let err = save_patched_safetensors(&src, &partial_out, &[], &PatchOpts::default()).unwrap_err();
    match err {
        Error::Unsupported(msg) => assert!(
            msg.starts_with(&format!("{}: ", partial_out.display()))
                && msg.ends_with("; save into a new directory, an empty one, one holding a single model.safetensors, or one holding a complete index and exactly its shards"),
            "unexpected partial out_dir error: {msg}"
        ),
        other => panic!("expected Unsupported, got {other:?}"),
    }

    // 3. Tensor not in source index (`InvalidArgument`).
    let missing_idx_err = save_patched_safetensors(
        &src,
        work.join("out_missing_idx"),
        &[PatchTensor { name: "no.such.tensor".into(), source: PatchSource::Whole(dummy.clone()) }],
        &PatchOpts::default(),
    )
    .unwrap_err();
    match missing_idx_err {
        Error::InvalidArgument(msg) => assert_eq!(
            msg,
            format!(
                "save_patched_safetensors: modified tensor {:?} is not present in the source checkpoint index {:?}",
                "no.such.tensor",
                src.join("model.safetensors.index.json")
            )
        ),
        other => panic!("expected InvalidArgument, got {other:?}"),
    }

    // 4. Tensor not in source shard (`InvalidArgument`).
    let single_src = work.join("single_src");
    std::fs::create_dir_all(&single_src).unwrap();
    let mat = Array::from_slice(&[1.0_f32; 8], &[2, 4], Device::Cpu).unwrap();
    mat.eval().unwrap();
    safetensors::save(single_src.join("model.safetensors"), &[("w", &mat)], &[]).unwrap();
    let missing_shard_err = save_patched_safetensors(
        &single_src,
        work.join("out_missing_shard"),
        &[PatchTensor { name: "missing_w".into(), source: PatchSource::Whole(mat.clone()) }],
        &PatchOpts::default(),
    )
    .unwrap_err();
    match missing_shard_err {
        Error::InvalidArgument(msg) => assert_eq!(
            msg,
            format!(
                "save_patched_safetensors: modified tensor {:?} is not present in source shard {:?}",
                "missing_w",
                single_src.join("model.safetensors")
            )
        ),
        other => panic!("expected InvalidArgument, got {other:?}"),
    }

    // 5. Dtype/shape mismatch (`InvalidArgument`).
    let wrong_dt = mat.try_astype(Dtype::BF16).unwrap();
    wrong_dt.eval().unwrap();
    let dt_err = save_patched_safetensors(
        &single_src,
        work.join("out_dt_err"),
        &[PatchTensor { name: "w".into(), source: PatchSource::Whole(wrong_dt) }],
        &PatchOpts::default(),
    )
    .unwrap_err();
    match dt_err {
        Error::InvalidArgument(msg) => assert_eq!(
            msg,
            "save_patched_safetensors: modified tensor \"w\" has BF16 [2, 4] but the source tensor has F32 [2, 4]; patched export requires identical dtype and shape (use the full checkpoint export for dtype conversion)"
        ),
        other => panic!("expected InvalidArgument, got {other:?}"),
    }

    let wrong_shape = Array::from_slice(&[1.0_f32; 8], &[4, 2], Device::Cpu).unwrap();
    wrong_shape.eval().unwrap();
    let shape_err = save_patched_safetensors(
        &single_src,
        work.join("out_shape_err"),
        &[PatchTensor { name: "w".into(), source: PatchSource::Whole(wrong_shape) }],
        &PatchOpts::default(),
    )
    .unwrap_err();
    match shape_err {
        Error::InvalidArgument(msg) => assert_eq!(
            msg,
            "save_patched_safetensors: modified tensor \"w\" has F32 [4, 2] but the source tensor has F32 [2, 4]; patched export requires identical dtype and shape (use the full checkpoint export for dtype conversion)"
        ),
        other => panic!("expected InvalidArgument, got {other:?}"),
    }

    // 6. Non-contiguous, pending lazy, and non-float arrays (`InvalidArgument`).
    let transposed = Array::from_slice(&[1.0_f32; 8], &[4, 2], Device::Cpu).unwrap().t();
    let pending = &mat + &mat;
    let non_float = Array::from_indices(&[1u32; 8], &[2, 4], Device::Cpu).unwrap();
    non_float.eval().unwrap();
    for (label, bad_arr) in [("transposed", transposed), ("pending", pending), ("u32", non_float)] {
        let err = save_patched_safetensors(
            &single_src,
            work.join(format!("out_bad_{label}")),
            &[PatchTensor { name: "w".into(), source: PatchSource::Whole(bad_arr) }],
            &PatchOpts::default(),
        )
        .unwrap_err();
        match err {
            Error::InvalidArgument(msg) => assert!(
                msg.starts_with("save_patched_safetensors: modified tensor \"w\" must be a materialized row-major float array (got "),
                "{label}: unexpected msg {msg:?}"
            ),
            other => panic!("{label}: expected InvalidArgument, got {other:?}"),
        }
    }

    // 7. Zero Metal buffer / live_bytes / `HOSTMEM_MAPPED_LIVE` leak across `save_patched_safetensors`
    //    (both default mmap mode and `--no-mmap`).
    let _ = rustymetal::context().unwrap();
    let patch_head = Array::from_slice(&vec![0.25_f32; g4st::V * g4st::D], &[g4st::V, g4st::D], Device::Cpu)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    patch_head.eval().unwrap();

    for (mi, mmap_on) in [true, false].into_iter().enumerate() {
        struct MapRestore(bool);
        impl Drop for MapRestore {
            fn drop(&mut self) {
                set_map_weight_files(self.0);
            }
        }
        let _restore = MapRestore(rustymetal::map_weight_files());
        set_map_weight_files(mmap_on);

        let pre_bytes = alloc::live_bytes();
        let pre_bufs = alloc::live_buffers();
        let pre_maps = kernels::metal::HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst);

        let out_leak = work.join(format!("out_leak_{mi}"));
        let rep = save_patched_safetensors(
            &src,
            &out_leak,
            &[PatchTensor { name: "lm_head.weight".into(), source: PatchSource::Whole(patch_head.clone()) }],
            &PatchOpts::default(),
        )
        .unwrap();
        assert_eq!((rep.shards_rewritten, rep.shards_linked), (1, 1));

        assert_eq!(alloc::live_bytes(), pre_bytes, "mmap={mmap_on}: live_bytes leaked");
        assert_eq!(alloc::live_buffers(), pre_bufs, "mmap={mmap_on}: live_buffers leaked");
        assert_eq!(
            kernels::metal::HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst),
            pre_maps,
            "mmap={mmap_on}: HOSTMEM_MAPPED_LIVE changed"
        );
    }
}

#[test]
fn metadata_symlink_aliasing_edit1_back_to_base_is_refused_without_eloop() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-meta-eloop", "work");

    // 1. Single-shard `base -> edit1 (shard rewritten, metadata symlinked) -> base`.
    let base1 = work.join("base_single");
    let edit1 = work.join("edit_single");
    std::fs::create_dir_all(&base1).unwrap();
    let cfg_bytes = br#"{"model_type":"qwen3","hidden_size":16}"#;
    let proc_bytes = br#"{"image_size":224}"#;
    std::fs::write(base1.join("config.json"), cfg_bytes).unwrap();
    std::fs::write(base1.join("processor_config.json"), proc_bytes).unwrap();
    let w0 = Array::from_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
    w0.eval().unwrap();
    safetensors::save(base1.join("model.safetensors"), &[("w", &w0)], &[]).unwrap();

    let w1 = Array::from_slice(&[5.0_f32, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu).unwrap();
    w1.eval().unwrap();
    save_patched_safetensors(
        &base1,
        &edit1,
        &[PatchTensor { name: "w".into(), source: PatchSource::Whole(w1.clone()) }],
        &PatchOpts::default(),
    )
    .unwrap();
    assert!(
        std::fs::symlink_metadata(edit1.join("model.safetensors")).unwrap().file_type().is_file(),
        "edit1 shard must be a rewritten regular file"
    );
    assert!(
        std::fs::symlink_metadata(edit1.join("config.json")).unwrap().file_type().is_symlink(),
        "edit1 config.json must be a symlink to base1/config.json"
    );

    let cfg_md_before = std::fs::metadata(base1.join("config.json")).unwrap();
    let proc_md_before = std::fs::metadata(base1.join("processor_config.json")).unwrap();
    for copy_shards in [false, true] {
        let err = save_patched_safetensors(
            &edit1,
            &base1,
            &[PatchTensor { name: "w".into(), source: PatchSource::Whole(w0.clone()) }],
            &PatchOpts { copy_shards },
        )
        .unwrap_err();
        match err {
            Error::InvalidArgument(msg) => assert_eq!(
                msg,
                format!(
                    "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
                    base1.display(),
                    edit1.display()
                )
            ),
            other => panic!("copy_shards={copy_shards}: expected InvalidArgument, got {other:?}"),
        }
    }
    let cfg_md_after = std::fs::metadata(base1.join("config.json")).unwrap();
    let proc_md_after = std::fs::metadata(base1.join("processor_config.json")).unwrap();
    assert!(std::fs::symlink_metadata(base1.join("config.json")).unwrap().file_type().is_file());
    assert_eq!((cfg_md_after.dev(), cfg_md_after.ino()), (cfg_md_before.dev(), cfg_md_before.ino()));
    assert_eq!((proc_md_after.dev(), proc_md_after.ino()), (proc_md_before.dev(), proc_md_before.ino()));
    assert_eq!(std::fs::read(base1.join("config.json")).unwrap(), cfg_bytes);
    assert_eq!(std::fs::read(base1.join("processor_config.json")).unwrap(), proc_bytes);
    assert_eq!(std::fs::read(edit1.join("config.json")).unwrap(), cfg_bytes);

    // 2. Indexed 2-shard `base2 -> edit2 (both shards rewritten, metadata symlinked) -> base2`.
    let base2 = work.join("base_indexed");
    let edit2 = work.join("edit_indexed");
    write_two_shard_fixture(&base2);
    let base2_cfg_before = std::fs::read(base2.join("config.json")).unwrap();
    let base2_cfg_md = std::fs::metadata(base2.join("config.json")).unwrap();
    let embed_name = format!("{}embed_tokens.weight", g4st::PREFIX);
    let patch_v = Array::from_slice(&vec![0.125_f32; g4st::V * g4st::D], &[g4st::V, g4st::D], Device::Cpu)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    patch_v.eval().unwrap();
    save_patched_safetensors(
        &base2,
        &edit2,
        &[
            PatchTensor { name: embed_name.clone(), source: PatchSource::Whole(patch_v.clone()) },
            PatchTensor { name: "lm_head.weight".into(), source: PatchSource::Whole(patch_v.clone()) },
        ],
        &PatchOpts::default(),
    )
    .unwrap();
    assert!(std::fs::symlink_metadata(edit2.join("model-00001-of-00002.safetensors")).unwrap().file_type().is_file());
    assert!(std::fs::symlink_metadata(edit2.join("model-00002-of-00002.safetensors")).unwrap().file_type().is_file());
    assert!(std::fs::symlink_metadata(edit2.join("config.json")).unwrap().file_type().is_symlink());

    let err2 = save_patched_safetensors(
        &edit2,
        &base2,
        &[PatchTensor { name: "lm_head.weight".into(), source: PatchSource::Whole(patch_v) }],
        &PatchOpts::default(),
    )
    .unwrap_err();
    match err2 {
        Error::InvalidArgument(msg) => assert_eq!(
            msg,
            format!(
                "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
                base2.display(),
                edit2.display()
            )
        ),
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
    let base2_cfg_md_after = std::fs::metadata(base2.join("config.json")).unwrap();
    assert_eq!((base2_cfg_md_after.dev(), base2_cfg_md_after.ino()), (base2_cfg_md.dev(), base2_cfg_md.ino()));
    assert_eq!(std::fs::read(base2.join("config.json")).unwrap(), base2_cfg_before);
    assert_eq!(std::fs::read(edit2.join("config.json")).unwrap(), base2_cfg_before);
}

#[test]
fn save_merged_checkpoint_empty_out_preflight_atomicity_and_phi3_or_moe_layouts() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use rustymetal::lora::{LoraAdapter, LoraConfig, save_merged_checkpoint};
    use rustymetal::nn::LlamaModel;

    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-merge-atomicity-layouts", "work");
    let toks = [1u32, 4, 7, 11];
    let mk_arr = |sh: &[usize], seed: usize, dt: Dtype| -> Array {
        let len: usize = sh.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i + seed * 13) % 29) as f32 - 14.0) * 0.025)
            .collect();
        let a = Array::from_slice(&vals, sh, Device::Cpu).unwrap();
        let out = if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() };
        out.eval().unwrap();
        out
    };
    let make_nonzero_adapter = |m: &LlamaModel| -> LoraAdapter {
        let mut ad = LoraAdapter::new(m, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() }).unwrap();
        let mut ps = ad.params();
        for p in &mut ps {
            *p = Array::from_slice(&vec![0.125_f32; p.size()], p.shape(), m.device).unwrap();
        }
        ad.set_params(ps).unwrap();
        ad
    };

    // (2a) Failed `save_merged_checkpoint` into a fresh empty `out_dir` preserves `model.adapter`
    //      and pre-call logit bits across missing tensor, dtype mismatch, and unreadable metadata.
    let phi_src = work.join("phi3_src");
    std::fs::create_dir_all(&phi_src).unwrap();
    let (v, d, h, kv, hd, inter) = (32usize, 32usize, 4usize, 2usize, 8usize, 48usize);
    let qkv_rows = h * hd + 2 * kv * hd;
    let phi_cfg = format!(
        r#"{{"architectures":["Phi3ForCausalLM"],"model_type":"phi3","hidden_size":{d},
        "intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{h},
        "num_key_value_heads":{kv},"vocab_size":{v},"rms_norm_eps":1e-5,"rope_theta":250000.0,
        "max_position_embeddings":4096,"tie_word_embeddings":false,"hidden_act":"silu"}}"#
    );
    std::fs::write(phi_src.join("config.json"), &phi_cfg).unwrap();
    let phi_tensors: Vec<(&str, Array)> = vec![
        ("model.embed_tokens.weight", mk_arr(&[v, d], 1, Dtype::BF16)),
        ("model.layers.0.input_layernorm.weight", mk_arr(&[d], 2, Dtype::BF16)),
        ("model.layers.0.self_attn.qkv_proj.weight", mk_arr(&[qkv_rows, d], 3, Dtype::BF16)),
        ("model.layers.0.self_attn.o_proj.weight", mk_arr(&[d, h * hd], 4, Dtype::BF16)),
        ("model.layers.0.post_attention_layernorm.weight", mk_arr(&[d], 5, Dtype::BF16)),
        ("model.layers.0.mlp.gate_up_proj.weight", mk_arr(&[2 * inter, d], 6, Dtype::BF16)),
        ("model.layers.0.mlp.down_proj.weight", mk_arr(&[d, inter], 7, Dtype::BF16)),
        ("model.norm.weight", mk_arr(&[d], 8, Dtype::BF16)),
        ("lm_head.weight", mk_arr(&[v, d], 9, Dtype::BF16)),
    ];
    let phi_refs: Vec<(&str, &Array)> = phi_tensors.iter().map(|(n, a)| (*n, a)).collect();
    safetensors::save(phi_src.join("model.safetensors"), &phi_refs, &[("format", "pt")]).unwrap();

    let mut m_phi = LlamaModel::load(&phi_src, Device::Cpu).unwrap();
    let ad_phi = make_nonzero_adapter(&m_phi);
    m_phi.adapter = Some(ad_phi.clone());
    let pre_phi_bits = m_phi.forward(&toks, &mut m_phi.new_cache(), false).unwrap().to_bits().unwrap();

    // Case 2a-1: `bad_src` missing `o_proj.weight` with fresh non-existent `out_dir`.
    let bad_missing = work.join("bad_missing_src");
    std::fs::create_dir_all(&bad_missing).unwrap();
    std::fs::write(bad_missing.join("config.json"), &phi_cfg).unwrap();
    let missing_refs: Vec<(&str, &Array)> = phi_tensors
        .iter()
        .filter(|(n, _)| *n != "model.layers.0.self_attn.o_proj.weight")
        .map(|(n, a)| (*n, a))
        .collect();
    safetensors::save(bad_missing.join("model.safetensors"), &missing_refs, &[]).unwrap();
    let fresh_out_1 = work.join("fresh_empty_1");
    let missing_err = save_merged_checkpoint(&mut m_phi, &ad_phi, &bad_missing, &fresh_out_1, None).unwrap_err();
    assert!(
        matches!(missing_err, Error::InvalidArgument(ref m) if m.contains("o_proj.weight") && m.contains("not present in source shard")),
        "expected InvalidArgument for missing o_proj.weight, got {missing_err:?}"
    );
    assert!(m_phi.adapter.is_some(), "missing-tensor preflight must preserve model.adapter");
    assert_eq!(
        m_phi.forward(&toks, &mut m_phi.new_cache(), false).unwrap().to_bits().unwrap(),
        pre_phi_bits,
        "missing-tensor preflight must not mutate model weights"
    );
    assert!(!fresh_out_1.exists());

    // Case 2a-2: `bad_dt_src` has F32 `o_proj.weight` while `m_phi` is BF16, into empty existing `out_dir`.
    let bad_dt_src = work.join("bad_dt_src");
    std::fs::create_dir_all(&bad_dt_src).unwrap();
    std::fs::write(bad_dt_src.join("config.json"), &phi_cfg).unwrap();
    let f32_o = mk_arr(&[d, h * hd], 4, Dtype::F32);
    let bad_dt_refs: Vec<(&str, &Array)> = phi_tensors
        .iter()
        .map(|(n, a)| if *n == "model.layers.0.self_attn.o_proj.weight" { (*n, &f32_o) } else { (*n, a) })
        .collect();
    safetensors::save(bad_dt_src.join("model.safetensors"), &bad_dt_refs, &[]).unwrap();
    let fresh_out_2 = work.join("fresh_empty_2");
    std::fs::create_dir_all(&fresh_out_2).unwrap();
    let dt_err = save_merged_checkpoint(&mut m_phi, &ad_phi, &bad_dt_src, &fresh_out_2, None).unwrap_err();
    assert!(
        matches!(dt_err, Error::InvalidArgument(ref m) if m.contains("o_proj.weight") && m.contains("identical dtype and shape")),
        "expected InvalidArgument for o_proj.weight dtype mismatch, got {dt_err:?}"
    );
    assert!(m_phi.adapter.is_some(), "dtype-mismatch preflight must preserve model.adapter");
    assert_eq!(
        m_phi.forward(&toks, &mut m_phi.new_cache(), false).unwrap().to_bits().unwrap(),
        pre_phi_bits
    );

    // Case 2a-3: unreadable `tokenizer.json` in `src_dir` with fresh non-existent `out_dir`.
    let bad_meta_src = work.join("bad_meta_src");
    std::fs::create_dir_all(&bad_meta_src).unwrap();
    std::fs::write(bad_meta_src.join("config.json"), &phi_cfg).unwrap();
    safetensors::save(bad_meta_src.join("model.safetensors"), &phi_refs, &[]).unwrap();
    let unr_tok = bad_meta_src.join("tokenizer.json");
    std::fs::write(&unr_tok, b"{}").unwrap();
    std::fs::set_permissions(&unr_tok, std::fs::Permissions::from_mode(0o000)).unwrap();
    let fresh_out_3 = work.join("fresh_empty_3");
    let meta_res = save_merged_checkpoint(&mut m_phi, &ad_phi, &bad_meta_src, &fresh_out_3, None);
    std::fs::set_permissions(&unr_tok, std::fs::Permissions::from_mode(0o644)).unwrap();
    let meta_err = meta_res.unwrap_err();
    assert!(
        matches!(meta_err, Error::Io(ref m) if m.contains("tokenizer.json")),
        "expected Io error for unreadable tokenizer.json, got {meta_err:?}"
    );
    assert!(m_phi.adapter.is_some(), "unreadable metadata preflight must preserve model.adapter");
    assert_eq!(
        m_phi.forward(&toks, &mut m_phi.new_cache(), false).unwrap().to_bits().unwrap(),
        pre_phi_bits
    );
    assert!(!fresh_out_3.exists());

    // (2b-1) Phi-3 fused `self_attn.qkv_proj` + `mlp.gate_up_proj` `save_merged_checkpoint(..., None)` 0-ULP round-trip.
    let phi_out = work.join("phi3_merged_out");
    save_merged_checkpoint(&mut m_phi, &ad_phi, &phi_src, &phi_out, None).unwrap();
    assert!(m_phi.adapter.is_none());
    let st_phi_out = SafeTensors::open(phi_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert!(st_phi_out.get("model.layers.0.self_attn.qkv_proj.weight").is_ok());
    assert!(st_phi_out.get("model.layers.0.mlp.gate_up_proj.weight").is_ok());
    let merged_phi_bits = m_phi.forward(&toks, &mut m_phi.new_cache(), false).unwrap().to_bits().unwrap();
    assert_ne!(merged_phi_bits, pre_phi_bits);
    for dev in [Device::Gpu, Device::Cpu] {
        let rel = LlamaModel::load(&phi_out, dev).unwrap();
        assert_eq!(
            rel.forward(&toks, &mut rel.new_cache(), false).unwrap().to_bits().unwrap(),
            merged_phi_bits,
            "Phi-3 reloaded {dev:?} logits != merged in-memory logits"
        );
    }

    // (2b-2) Fused-v5 `qwen3_moe` (`mlp.experts.{gate_up_proj,down_proj}`) & Mixtral (`block_sparse_moe`)
    //        `save_merged_checkpoint(..., None)` 0-ULP round-trip with expert LoRA adapters.
    let v5_src = work.join("qwen_moe_v5_src");
    std::fs::create_dir_all(&v5_src).unwrap();
    std::fs::write(
        v5_src.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
            "num_key_value_heads":{kv},"head_dim":{hd},"intermediate_size":{inter},"moe_intermediate_size":16,
            "num_experts":2,"num_experts_per_tok":1,"vocab_size":{v},"rms_norm_eps":1e-6,
            "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let v5_tensors: Vec<(&str, Array)> = vec![
        ("model.embed_tokens.weight", mk_arr(&[v, d], 1, Dtype::BF16)),
        ("model.layers.0.input_layernorm.weight", mk_arr(&[d], 2, Dtype::BF16)),
        ("model.layers.0.self_attn.q_proj.weight", mk_arr(&[h * hd, d], 3, Dtype::BF16)),
        ("model.layers.0.self_attn.k_proj.weight", mk_arr(&[kv * hd, d], 4, Dtype::BF16)),
        ("model.layers.0.self_attn.v_proj.weight", mk_arr(&[kv * hd, d], 5, Dtype::BF16)),
        ("model.layers.0.self_attn.o_proj.weight", mk_arr(&[d, h * hd], 6, Dtype::BF16)),
        ("model.layers.0.self_attn.q_norm.weight", mk_arr(&[hd], 7, Dtype::BF16)),
        ("model.layers.0.self_attn.k_norm.weight", mk_arr(&[hd], 8, Dtype::BF16)),
        ("model.layers.0.post_attention_layernorm.weight", mk_arr(&[d], 9, Dtype::BF16)),
        ("model.layers.0.mlp.gate.weight", mk_arr(&[2, d], 10, Dtype::BF16)),
        ("model.layers.0.mlp.experts.gate_up_proj", mk_arr(&[2, 32, d], 11, Dtype::BF16)),
        ("model.layers.0.mlp.experts.down_proj", mk_arr(&[2, d, 16], 12, Dtype::BF16)),
        ("model.norm.weight", mk_arr(&[d], 13, Dtype::BF16)),
    ];
    let v5_refs: Vec<(&str, &Array)> = v5_tensors.iter().map(|(n, a)| (*n, a)).collect();
    safetensors::save(v5_src.join("model.safetensors"), &v5_refs, &[]).unwrap();
    let mut m_v5 = LlamaModel::load(&v5_src, Device::Cpu).unwrap();
    let ad_v5 = make_nonzero_adapter(&m_v5);
    let v5_out = work.join("qwen_moe_v5_out");
    save_merged_checkpoint(&mut m_v5, &ad_v5, &v5_src, &v5_out, None).unwrap();
    let rel_v5 = LlamaModel::load(&v5_out, Device::Cpu).unwrap();
    assert_eq!(
        rel_v5.forward(&toks, &mut rel_v5.new_cache(), false).unwrap().to_bits().unwrap(),
        m_v5.forward(&toks, &mut m_v5.new_cache(), false).unwrap().to_bits().unwrap()
    );

    let mix_src = work.join("mixtral_src");
    std::fs::create_dir_all(&mix_src).unwrap();
    std::fs::write(
        mix_src.join("config.json"),
        format!(
            r#"{{"architectures":["MixtralForCausalLM"],"model_type":"mixtral","hidden_size":{d},
            "intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":{h},"num_key_value_heads":{kv},
            "num_local_experts":2,"num_experts_per_tok":1,"vocab_size":{v},"rms_norm_eps":1e-5,
            "rope_theta":1000000.0,"tie_word_embeddings":true,"hidden_act":"silu"}}"#
        ),
    )
    .unwrap();
    let mix_tensors: Vec<(&str, Array)> = vec![
        ("model.embed_tokens.weight", mk_arr(&[v, d], 1, Dtype::BF16)),
        ("model.layers.0.input_layernorm.weight", mk_arr(&[d], 2, Dtype::BF16)),
        ("model.layers.0.self_attn.q_proj.weight", mk_arr(&[h * hd, d], 3, Dtype::BF16)),
        ("model.layers.0.self_attn.k_proj.weight", mk_arr(&[kv * hd, d], 4, Dtype::BF16)),
        ("model.layers.0.self_attn.v_proj.weight", mk_arr(&[kv * hd, d], 5, Dtype::BF16)),
        ("model.layers.0.self_attn.o_proj.weight", mk_arr(&[d, h * hd], 6, Dtype::BF16)),
        ("model.layers.0.post_attention_layernorm.weight", mk_arr(&[d], 7, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.gate.weight", mk_arr(&[2, d], 8, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.experts.0.w1.weight", mk_arr(&[16, d], 9, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.experts.0.w3.weight", mk_arr(&[16, d], 10, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.experts.0.w2.weight", mk_arr(&[d, 16], 11, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.experts.1.w1.weight", mk_arr(&[16, d], 12, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.experts.1.w3.weight", mk_arr(&[16, d], 13, Dtype::BF16)),
        ("model.layers.0.block_sparse_moe.experts.1.w2.weight", mk_arr(&[d, 16], 14, Dtype::BF16)),
        ("model.norm.weight", mk_arr(&[d], 15, Dtype::BF16)),
    ];
    let mix_refs: Vec<(&str, &Array)> = mix_tensors.iter().map(|(n, a)| (*n, a)).collect();
    safetensors::save(mix_src.join("model.safetensors"), &mix_refs, &[]).unwrap();
    let mut m_mix = LlamaModel::load(&mix_src, Device::Cpu).unwrap();
    let ad_mix = make_nonzero_adapter(&m_mix);
    let mix_out = work.join("mixtral_out");
    save_merged_checkpoint(&mut m_mix, &ad_mix, &mix_src, &mix_out, None).unwrap();
    let st_mix_out = SafeTensors::open(mix_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert!(st_mix_out.get("model.layers.0.block_sparse_moe.experts.1.w2.weight").is_ok());
    let rel_mix = LlamaModel::load(&mix_out, Device::Cpu).unwrap();
    assert_eq!(
        rel_mix.forward(&toks, &mut rel_mix.new_cache(), false).unwrap().to_bits().unwrap(),
        m_mix.forward(&toks, &mut m_mix.new_cache(), false).unwrap().to_bits().unwrap()
    );
}
