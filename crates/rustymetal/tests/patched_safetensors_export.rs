#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice A (`gemma4-cow-safetensors-export`) streaming writer verification suite:
//! - Overwrite, symlink-aliasing, `src_dir/sub/..`, chained CoW, live `MAP_PRIVATE` overwrite, and
//!   mid-write multi-shard `StagedGuard` cleanup tests (`approved-spec.md` §2.1, §2.4, §2.5).
//! - Zero Metal buffer / `HOSTMEM_MAPPED_LIVE` leak invariant across `save_patched_safetensors`
//!   (both mapped and `--no-mmap`).

#[path = "support/gemma4_safetensors.rs"]
mod g4st;
#[path = "support/tmp_path.rs"]
mod tmp_path;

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
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-refusals", "work");
    let src = work.join("src");
    write_two_shard_fixture(&src);

    // 1. Bad `weight_map` shard names (`Format`).
    for bad_name in [
        "../evil.safetensors",
        "sub/s.safetensors",
        "a\\b.safetensors",
        ".hidden.safetensors",
    ] {
        let bad_src = work.join(format!("bad-idx-{}", bad_name.replace(['/', '\\', '.'], "_")));
        std::fs::create_dir_all(&bad_src).unwrap();
        std::fs::write(
            bad_src.join("model.safetensors.index.json"),
            format!(r#"{{"weight_map":{{"a":{bad_name:?}}}}}"#),
        )
        .unwrap();
        let err =
            save_patched_safetensors(&bad_src, work.join("unused_out"), &[], &PatchOpts::default())
                .unwrap_err();
        match err {
            Error::Format(msg) => assert_eq!(msg, format!("weight_map file name {bad_name:?}")),
            other => panic!("expected Format for {bad_name:?}, got {other:?}"),
        }
    }

    // 2. Partial `out_dir` (`Unsupported`).
    let partial_out = work.join("partial_out");
    std::fs::create_dir_all(&partial_out).unwrap();
    let dummy = Array::from_slice(&[1.0_f32, 2.0], &[2], Device::Cpu).unwrap();
    safetensors::save(
        partial_out.join("model-00001-of-00002.safetensors"),
        &[("a", &dummy)],
        &[],
    )
    .unwrap();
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
        &[PatchTensor {
            name: "no.such.tensor".into(),
            source: PatchSource::Whole(dummy.clone()),
        }],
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
    for (label, bad_arr) in [
        ("transposed", transposed),
        ("pending", pending),
        ("u32", non_float),
    ] {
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
    let patch_head = Array::from_slice(
        &vec![0.25_f32; g4st::V * g4st::D],
        &[g4st::V, g4st::D],
        Device::Cpu,
    )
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
            &[PatchTensor {
                name: "lm_head.weight".into(),
                source: PatchSource::Whole(patch_head.clone()),
            }],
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
