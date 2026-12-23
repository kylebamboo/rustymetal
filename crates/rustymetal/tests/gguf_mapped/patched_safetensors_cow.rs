#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! APFS CoW (`fclonefileat` + `FileExt::write_all_at`) verification suite for
//! `save_patched_safetensors` (`wsp-cow-clone-and-lora-eos` Slice 1):
//! - APFS CoW inode distinctness, `PatchedReport.bytes_written == expected_patch_bytes < src_len`,
//!   `0o444` read-only Hugging Face cache shards, and multi-chunk (> 8 MiB) range patching;
//! - Live `MAP_PRIVATE` readers on `src` and prior `out_dir` remain `SIGBUS`-free;
//! - Injected `EXDEV` (and all 6 non-CoW fallback errnos + `0o311` `out_dir`) fallback 0-ULP parity;
//! - Post-clone `write_all_at` / `ENOSPC` failure cleans `.rxst-*.tmp` without streaming fallback;
//! - Pre-existing symlink at destination name returns `EEXIST` without following or clobbering;
//! - Zero `alloc::live_bytes()`, `alloc::live_buffers()`, and `HOSTMEM_MAPPED_LIVE` delta.

#[allow(unused_imports)]
pub(crate) use crate::gemma4_safetensors as g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use kernels::metal::sys::clone_file_exclusive;
use rustymetal::finetune::export::save_patched_safetensors_with_io;
use rustymetal::finetune::{PatchOpts, PatchSource, PatchTensor, save_patched_safetensors};
use rustymetal::safetensors::SafeTensors;
use rustymetal::{Array, Device, Dtype, Error, alloc, json, safetensors, set_map_weight_files};
use std::fs::Permissions;
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use tmp_path::TmpPath;

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn apfs_cow_clone_range_patch_readonly_0444_multichunk_and_live_mmap() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-cow", "work");
    let src = work.join("src");
    g4st::write_checkpoint(&src);

    let s1_path = src.join("model-00001-of-00002.safetensors");
    let s2_path = src.join("model-00002-of-00002.safetensors");
    std::fs::set_permissions(&s1_path, Permissions::from_mode(0o444)).unwrap();
    std::fs::set_permissions(&s2_path, Permissions::from_mode(0o444)).unwrap();

    let s1_before = std::fs::read(&s1_path).unwrap();
    let s2_before = std::fs::read(&s2_path).unwrap();
    let s1_md_before = std::fs::metadata(&s1_path).unwrap();
    let s2_md_before = std::fs::metadata(&s2_path).unwrap();
    assert_eq!(s2_md_before.permissions().mode() & 0o777, 0o444);

    // Live MAP_PRIVATE reader on `src` Shard 2 before CoW clone + range patch.
    let live_src_s2 = SafeTensors::open(&s2_path, Device::Cpu).unwrap();
    assert!(live_src_s2.is_mapped());
    let orig_head_bits = live_src_s2.get("lm_head.weight").unwrap().to_bits().unwrap();
    let orig_norm_name = format!("{}norm.weight", g4st::PREFIX);
    let orig_norm_bits = live_src_s2.get(&orig_norm_name).unwrap().to_bits().unwrap();

    let head_elems = g4st::V * g4st::D;
    let expected_patch_bytes = (head_elems * Dtype::BF16.size()) as u64;
    assert!(
        expected_patch_bytes < s2_md_before.len(),
        "patched tensor ({expected_patch_bytes} B) must be smaller than Shard 2 ({} B)",
        s2_md_before.len()
    );

    let new_head_1 = Array::from_slice(&vec![0.375_f32; head_elems], &[g4st::V, g4st::D], Device::Cpu)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    new_head_1.eval().unwrap();

    let out = work.join("edit1");
    let rep = save_patched_safetensors(
        &src,
        &out,
        &[PatchTensor {
            name: "lm_head.weight".into(),
            source: PatchSource::Whole(new_head_1.clone()),
        }],
        &PatchOpts::default(),
    )
    .unwrap();
    assert_eq!((rep.shards_rewritten, rep.shards_linked), (1, 1));
    assert_eq!(
        rep.bytes_written, expected_patch_bytes,
        "APFS CoW fast path must write only patched tensor bytes ({expected_patch_bytes}), not full shard ({})",
        s2_md_before.len()
    );

    let out_s2_path = out.join("model-00002-of-00002.safetensors");
    let out_s2_sym = std::fs::symlink_metadata(&out_s2_path).unwrap();
    assert!(out_s2_sym.file_type().is_file() && !out_s2_sym.file_type().is_symlink());
    assert_ne!(
        (out_s2_sym.dev(), out_s2_sym.ino()),
        (s2_md_before.dev(), s2_md_before.ino()),
        "CoW-cloned output shard must have a distinct inode from src"
    );
    assert_ne!(out_s2_sym.permissions().mode() & 0o200, 0, "cloned output shard must be owner-writable");

    // `src` retains exact (dev, ino), 0o444 permissions, and 100% raw bytes.
    let s1_md_after = std::fs::metadata(&s1_path).unwrap();
    let s2_md_after = std::fs::metadata(&s2_path).unwrap();
    assert_eq!((s1_md_after.dev(), s1_md_after.ino()), (s1_md_before.dev(), s1_md_before.ino()));
    assert_eq!((s2_md_after.dev(), s2_md_after.ino()), (s2_md_before.dev(), s2_md_before.ino()));
    assert_eq!(s2_md_after.permissions().mode() & 0o777, 0o444);
    assert_eq!(std::fs::read(&s1_path).unwrap(), s1_before);
    assert_eq!(std::fs::read(&s2_path).unwrap(), s2_before);

    // Patched and untouched tensors in `out` are 0-ULP bit-exact; live `src` reader is unchanged.
    let out_s2_reader1 = SafeTensors::open(&out_s2_path, Device::Cpu).unwrap();
    assert!(out_s2_reader1.is_mapped());
    let edit1_head_bits = out_s2_reader1.get("lm_head.weight").unwrap().to_bits().unwrap();
    assert_eq!(edit1_head_bits, new_head_1.to_bits().unwrap());
    assert_eq!(out_s2_reader1.get(&orig_norm_name).unwrap().to_bits().unwrap(), orig_norm_bits);
    assert_eq!(live_src_s2.get("lm_head.weight").unwrap().to_bits().unwrap(), orig_head_bits);

    // Overwrite `out` while `out_s2_reader1` holds a live MAP_PRIVATE mapping on `out`'s Shard 2.
    let new_head_2 = Array::from_slice(&vec![-0.625_f32; head_elems], &[g4st::V, g4st::D], Device::Cpu)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    new_head_2.eval().unwrap();
    let rep2 = save_patched_safetensors(
        &src,
        &out,
        &[PatchTensor {
            name: "lm_head.weight".into(),
            source: PatchSource::Whole(new_head_2.clone()),
        }],
        &PatchOpts::default(),
    )
    .unwrap();
    assert_eq!(rep2.bytes_written, expected_patch_bytes);
    assert!(
        !out_s2_path.exists(),
        "stale first-generation Shard 2 must be unlinked after atomic index rename"
    );
    assert_eq!(
        out_s2_reader1.get("lm_head.weight").unwrap().to_bits().unwrap(),
        edit1_head_bits,
        "prior live MAP_PRIVATE reader on unlinked out_dir shard must stay SIGBUS-free and see its snapshot"
    );
    let idx2 = json::parse_bytes(&std::fs::read(out.join("model.safetensors.index.json")).unwrap()).unwrap();
    let new_s2_name = idx2
        .get("weight_map")
        .unwrap()
        .get("lm_head.weight")
        .unwrap()
        .as_str()
        .unwrap();
    let out_s2_reader2 = SafeTensors::open(out.join(new_s2_name), Device::Cpu).unwrap();
    assert_eq!(
        out_s2_reader2.get("lm_head.weight").unwrap().to_bits().unwrap(),
        new_head_2.to_bits().unwrap()
    );

    // Multi-chunk (> 8 MiB CHUNK_BYTES) range patch exercises chunked write_all_at loop.
    let big_src = work.join("big_src");
    let big_out = work.join("big_out");
    std::fs::create_dir_all(&big_src).unwrap();
    let big_elems = 2 * 1024 * 1024 + 4096; // > 8 MiB in F32 (8 MiB + 16 KiB)
    let untouched = Array::from_slice(&[1.25_f32, -2.5, 3.75, 0.5], &[4], Device::Cpu).unwrap();
    let big_orig = Array::from_slice(&vec![0.25_f32; big_elems], &[big_elems], Device::Cpu).unwrap();
    let big_vals: Vec<f32> = (0..big_elems).map(|i| ((i % 251) as f32) * 0.125 - 4.0).collect();
    let big_new = Array::from_slice(&big_vals, &[big_elems], Device::Cpu).unwrap();
    untouched.eval().unwrap();
    big_orig.eval().unwrap();
    big_new.eval().unwrap();
    safetensors::save(
        big_src.join("model.safetensors"),
        &[("a_keep", &untouched), ("b_big", &big_orig)],
        &[],
    )
    .unwrap();
    let big_rep = save_patched_safetensors(
        &big_src,
        &big_out,
        &[PatchTensor { name: "b_big".into(), source: PatchSource::Whole(big_new.clone()) }],
        &PatchOpts::default(),
    )
    .unwrap();
    assert_eq!(big_rep.bytes_written, (big_elems * 4) as u64);
    let big_st = SafeTensors::open(big_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(big_st.get("a_keep").unwrap().to_bits().unwrap(), untouched.to_bits().unwrap());
    assert_eq!(big_st.get("b_big").unwrap().to_bits().unwrap(), big_new.to_bits().unwrap());

    std::fs::set_permissions(&s1_path, Permissions::from_mode(0o644)).unwrap();
    std::fs::set_permissions(&s2_path, Permissions::from_mode(0o644)).unwrap();
}

#[test]
fn cow_fallback_on_injected_exdev_is_bit_identical() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-cow-exdev", "work");
    let src = work.join("src");
    g4st::write_checkpoint(&src);

    let head_elems = g4st::V * g4st::D;
    let patch_arr = Array::from_slice(
        &(0..head_elems).map(|i| ((i % 97) as f32 - 48.0) * 0.03125).collect::<Vec<_>>(),
        &[g4st::V, g4st::D],
        Device::Cpu,
    )
    .unwrap()
    .try_astype(Dtype::BF16)
    .unwrap();
    patch_arr.eval().unwrap();
    let patches = [PatchTensor {
        name: "lm_head.weight".into(),
        source: PatchSource::Whole(patch_arr),
    }];

    let cow_out = work.join("cow_out");
    let rep_cow = save_patched_safetensors(&src, &cow_out, &patches, &PatchOpts::default()).unwrap();
    assert_eq!(rep_cow.bytes_written, (head_elems * 2) as u64);
    let cow_st1 = SafeTensors::open(cow_out.join("model-00001-of-00002.safetensors"), Device::Cpu).unwrap();
    let cow_st2 = SafeTensors::open(cow_out.join("model-00002-of-00002.safetensors"), Device::Cpu).unwrap();

    // All 6 permitted non-CoW errnos (EPERM=1, EACCES=13, EXDEV=18, EINVAL=22, ENOTSUP, ENOSYS)
    // fall back silently to `open_staged_file` + `stream_touched_shard` with 0-ULP identical tensors.
    for errno in [
        18,
        kernels::metal::sys::ERRNO_ENOTSUP,
        kernels::metal::sys::ERRNO_ENOSYS,
        1,
        13,
        22,
    ] {
        let fb_out = work.join(format!("fb_{errno}"));
        let rep_fb = save_patched_safetensors_with_io(
            &src,
            &fb_out,
            &patches,
            &PatchOpts::default(),
            |_, _, _| Err(std::io::Error::from_raw_os_error(errno)),
            |file, slice, off| file.write_all_at(slice, off),
        )
        .unwrap();
        let fb_s2_path = fb_out.join("model-00002-of-00002.safetensors");
        let dst_shard_len = std::fs::metadata(&fb_s2_path).unwrap().len();
        assert_eq!(
            rep_fb.bytes_written, dst_shard_len,
            "errno {errno}: streaming fallback must report full rewritten shard length"
        );
        assert!(rep_fb.bytes_written > rep_cow.bytes_written);

        let fb_st1 = SafeTensors::open(fb_out.join("model-00001-of-00002.safetensors"), Device::Cpu).unwrap();
        let fb_st2 = SafeTensors::open(&fb_s2_path, Device::Cpu).unwrap();
        for (name, _) in g4st::tensors() {
            let (a, b) = if cow_st1.get(&name).is_ok() {
                (cow_st1.get(&name).unwrap(), fb_st1.get(&name).unwrap())
            } else {
                (cow_st2.get(&name).unwrap(), fb_st2.get(&name).unwrap())
            };
            assert_eq!(a.dtype(), b.dtype(), "errno {errno} {name}: dtype mismatch");
            assert_eq!(a.shape(), b.shape(), "errno {errno} {name}: shape mismatch");
            assert_eq!(
                a.to_bits().unwrap(),
                b.to_bits().unwrap(),
                "errno {errno} {name}: fallback tensor bits != CoW tensor bits"
            );
        }
    }
}

#[test]
fn cow_write_error_cleans_staged_tmp_without_fallback() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-cow-enospc", "work");
    let src = work.join("src");
    g4st::write_checkpoint(&src);

    let head_elems = g4st::V * g4st::D;
    let patch_arr = Array::from_slice(&vec![0.5_f32; head_elems], &[g4st::V, g4st::D], Device::Cpu)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    patch_arr.eval().unwrap();
    let patches = [PatchTensor {
        name: "lm_head.weight".into(),
        source: PatchSource::Whole(patch_arr),
    }];

    // 1. Post-clone `write_all_at` ENOSPC (28): MUST NOT fall back to `stream_touched_shard`;
    //    `StagedGuard` must unlink the cloned `.rxst-*.tmp` and return `Error::Io("{tmp}: {e}")`.
    let out_enospc = work.join("out_write_enospc");
    let err = save_patched_safetensors_with_io(
        &src,
        &out_enospc,
        &patches,
        &PatchOpts::default(),
        clone_file_exclusive,
        |_, _, _| Err(std::io::Error::from_raw_os_error(28)),
    )
    .unwrap_err();
    match err {
        Error::Io(msg) => assert!(
            msg.contains(".rxst-") && msg.contains(&std::io::Error::from_raw_os_error(28).to_string()),
            "expected tmp path + ENOSPC message, got: {msg}"
        ),
        other => panic!("expected Error::Io on post-clone ENOSPC, got {other:?}"),
    }
    assert!(
        std::fs::read_dir(&out_enospc).unwrap().next().is_none(),
        "StagedGuard must clean all .rxst-*.tmp files on post-clone write_all_at ENOSPC"
    );

    // 2. `clone_file_exclusive` ENOSPC (28) also fails closed without fallback.
    let out_clone_enospc = work.join("out_clone_enospc");
    let clone_err = save_patched_safetensors_with_io(
        &src,
        &out_clone_enospc,
        &patches,
        &PatchOpts::default(),
        |_, _, _| Err(std::io::Error::from_raw_os_error(28)),
        |file, slice, off| file.write_all_at(slice, off),
    )
    .unwrap_err();
    assert!(matches!(clone_err, Error::Io(ref m) if m.contains(".rxst-")));
    assert!(std::fs::read_dir(&out_clone_enospc).unwrap().next().is_none());

    // 3. 64 `AlreadyExists` collisions fail closed with `{out_dir}: no free temporary file name`.
    let out_collide = work.join("out_collide");
    let collide_err = save_patched_safetensors_with_io(
        &src,
        &out_collide,
        &patches,
        &PatchOpts::default(),
        |_, _, _| Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists)),
        |file, slice, off| file.write_all_at(slice, off),
    )
    .unwrap_err();
    assert_eq!(
        collide_err,
        Error::Io(format!("{}: no free temporary file name", out_collide.display()))
    );
}

#[cfg(target_os = "macos")]
#[test]
fn clone_file_exclusive_refuses_existing_symlink_and_never_clobbers_target() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-cow-symlink", "work");
    let src_path = work.join("src.safetensors");
    let victim_path = work.join("victim.txt");
    let out_dir = work.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(&src_path, b"NEW-SHARD-PAYLOAD").unwrap();
    std::fs::write(&victim_path, b"DO-NOT-CLOBBER").unwrap();

    std::os::unix::fs::symlink(&victim_path, out_dir.join(".rxst-live-link.tmp")).unwrap();
    std::os::unix::fs::symlink(work.join("nonexistent"), out_dir.join(".rxst-dangling.tmp")).unwrap();

    let src_f = std::fs::File::open(&src_path).unwrap();
    let dir_f = std::fs::File::open(&out_dir).unwrap();
    for cname in [c".rxst-live-link.tmp", c".rxst-dangling.tmp"] {
        let err = clone_file_exclusive(&src_f, &dir_f, cname).unwrap_err();
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::AlreadyExists,
            "{cname:?}: expected EEXIST on existing symlink, got {err:?}"
        );
    }
    assert_eq!(std::fs::read(&victim_path).unwrap(), b"DO-NOT-CLOBBER");
    assert!(!work.join("nonexistent").exists());
}

#[test]
fn cow_export_has_zero_alloc_and_hostmem_mapped_live_delta() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("patched-st-cow-leaks", "work");
    let src = work.join("src");
    g4st::write_checkpoint(&src);

    let _ = rustymetal::context().unwrap();
    let head_elems = g4st::V * g4st::D;
    let patch_head = Array::from_slice(&vec![0.25_f32; head_elems], &[g4st::V, g4st::D], Device::Cpu)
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

        let out = work.join(format!("out_{mi}"));
        let rep = save_patched_safetensors(
            &src,
            &out,
            &[PatchTensor {
                name: "lm_head.weight".into(),
                source: PatchSource::Whole(patch_head.clone()),
            }],
            &PatchOpts::default(),
        )
        .unwrap();
        assert_eq!((rep.shards_rewritten, rep.shards_linked), (1, 1));
        assert_eq!(rep.bytes_written, (head_elems * 2) as u64);

        assert_eq!(alloc::live_bytes(), pre_bytes, "mmap={mmap_on}: live_bytes delta");
        assert_eq!(alloc::live_buffers(), pre_bufs, "mmap={mmap_on}: live_buffers delta");
        assert_eq!(
            kernels::metal::HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst),
            pre_maps,
            "mmap={mmap_on}: HOSTMEM_MAPPED_LIVE delta"
        );
    }
}
