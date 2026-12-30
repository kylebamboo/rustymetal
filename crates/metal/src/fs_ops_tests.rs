#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::tmp_path::TmpPath;

#[test]
fn open_nofollow_file_id_stamp_sync_dir_and_positional_io_roundtrip() {
    let dir = TmpPath::dir("rustymetal-sys-fs", "roundtrip");
    let sub = dir.join("priv");
    create_dir_private(&sub, true).unwrap();
    let file_path = sub.join("data.bin");

    let f = OpenNofollowOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&file_path)
        .unwrap();
    write_all_at(&f, b"hello world!", 0).unwrap();
    write_all_at(&f, b"RUST", 6).unwrap();

    let mut buf = [0u8; 12];
    read_exact_at(&f, &mut buf, 0).unwrap();
    assert_eq!(&buf, b"hello RUSTd!");

    // Reading past EOF returns UnexpectedEof.
    let mut oob = [0u8; 4];
    assert_eq!(read_exact_at(&f, &mut oob, 10).unwrap_err().kind(), ErrorKind::UnexpectedEof);

    // FileId and FileStamp match open handle and path.
    let id_fd = file_id(&f).unwrap();
    let id_path = path_file_id_nofollow(&file_path).unwrap();
    let id_follow = path_file_id(&file_path).unwrap();
    assert_eq!(id_fd, id_path);
    assert_eq!(id_fd, id_follow);
    let stamp = file_stamp(&f).unwrap();
    assert_eq!(stamp.id, id_fd);
    assert_eq!(stamp.len, 12);
    assert_eq!(path_file_stamp(&file_path).unwrap(), stamp);

    // sync_dir & sync_dir_file succeed on real directory.
    sync_dir(&sub).unwrap();
    let dir_f = open_dir_nofollow(&sub).unwrap();
    sync_dir_file(&dir_f).unwrap();

    // Symlink refusal check + is_nofollow_err.
    let synthetic = io::Error::new(ErrorKind::InvalidInput, NOFOLLOW_REFUSAL_MSG);
    assert!(is_nofollow_err(&synthetic));
    #[cfg(unix)]
    {
        let link = sub.join("sym.bin");
        std::os::unix::fs::symlink(&file_path, &link).unwrap();
        let err = open_nofollow(&link).expect_err("open_nofollow must reject symlink");
        assert!(is_nofollow_err(&err), "expected is_nofollow_err, got {err:?}");
    }
}

#[test]
fn windows_positional_io_preserves_cursor() {
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::sync::Barrier;

    let dir = TmpPath::dir("rustymetal-sys-fs", "cursor");
    let file_path = dir.join("cursor.bin");
    let mut f = OpenNofollowOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&file_path)
        .unwrap();
    f.write_all(b"0123456789abcdef").unwrap();
    f.seek(SeekFrom::Start(4)).unwrap();
    let mut clone = f.try_clone().unwrap();

    let mut single = [0u8; 4];
    assert_eq!(read_at(&f, &mut single, 10).unwrap(), 4);
    assert_eq!(&single, b"abcd");
    assert_eq!(f.stream_position().unwrap(), 4);
    assert_eq!(clone.stream_position().unwrap(), 4);

    let mut exact = [0u8; 4];
    read_exact_at(&f, &mut exact, 12).unwrap();
    assert_eq!(&exact, b"cdef");
    assert_eq!(f.stream_position().unwrap(), 4);

    assert_eq!(write_at(&f, b"XY", 0).unwrap(), 2);
    assert_eq!(f.stream_position().unwrap(), 4);

    write_all_at(&f, b"ZW", 14).unwrap();
    assert_eq!(f.stream_position().unwrap(), 4);

    // Even on an UnexpectedEof failure, the sequential cursor must stay intact.
    let mut oob = [0u8; 8];
    assert_eq!(read_exact_at(&f, &mut oob, 12).unwrap_err().kind(), ErrorKind::UnexpectedEof);
    assert_eq!(f.stream_position().unwrap(), 4);

    // Overlapping concurrent positional I/O on the same `&File` and a cursor-sharing clone
    // (plus error paths) must never perturb the shared sequential cursor.
    let f_ref = &f;
    let clone_ref = &clone;
    let barrier = Barrier::new(4);
    std::thread::scope(|s| {
        s.spawn(|| {
            barrier.wait();
            for _ in 0..64 {
                let mut b = [0u8; 4];
                read_exact_at(f_ref, &mut b, 8).unwrap();
                assert_eq!(&b, b"89ab");
            }
        });
        s.spawn(|| {
            barrier.wait();
            for _ in 0..64 {
                let mut b = [0u8; 2];
                assert_eq!(read_at(clone_ref, &mut b, 0).unwrap(), 2);
                assert_eq!(&b, b"XY");
            }
        });
        s.spawn(|| {
            barrier.wait();
            for _ in 0..64 {
                write_all_at(clone_ref, b"ZW", 14).unwrap();
                assert_eq!(write_at(f_ref, b"XY", 0).unwrap(), 2);
            }
        });
        s.spawn(|| {
            barrier.wait();
            for _ in 0..64 {
                let mut b = [0u8; 8];
                assert_eq!(
                    read_exact_at(f_ref, &mut b, 12).unwrap_err().kind(),
                    ErrorKind::UnexpectedEof
                );
            }
        });
    });

    assert_eq!(f.stream_position().unwrap(), 4);
    assert_eq!(clone.stream_position().unwrap(), 4);

    let mut seq = [0u8; 4];
    f.read_exact(&mut seq).unwrap();
    assert_eq!(&seq, b"4567");
    assert_eq!(clone.stream_position().unwrap(), 8);

    // Shared Windows LocalAppData resolver prefers absolute LOCALAPPDATA, falls back to
    // absolute USERPROFILE\AppData\Local, and rejects empty or relative values.
    let abs = dir.join("local");
    let prof = dir.join("profile");
    assert_eq!(
        windows_local_app_data_root_from(Some(&abs), Some(&prof)),
        Some(abs.clone())
    );
    assert_eq!(
        windows_local_app_data_root_from(None, Some(&prof)),
        Some(prof.join("AppData").join("Local"))
    );
    assert_eq!(
        windows_local_app_data_root_from(Some(Path::new("rel-local")), Some(&prof)),
        Some(prof.join("AppData").join("Local"))
    );
    assert_eq!(
        windows_local_app_data_root_from(Some(Path::new("rel-local")), Some(Path::new("rel-prof"))),
        None
    );
    assert_eq!(windows_local_app_data_root_from(None, None), None);
}

#[test]
fn windows_positional_io_respects_handle_access_and_sharing() {
    use std::io::{Seek, SeekFrom};

    let dir = TmpPath::dir("rustymetal-sys-fs", "access-sharing");
    let file_path = dir.join("access.bin");
    let initial = b"0123456789abcdef";
    std::fs::write(&file_path, initial).unwrap();

    // 1. Read-only handle must reject positional writes without mutating bytes or cursor.
    let mut ro = open_nofollow(&file_path).unwrap();
    ro.seek(SeekFrom::Start(3)).unwrap();
    let w1 = write_at(&ro, b"XX", 0).expect_err("read-only handle must reject write_at");
    let w2 = write_all_at(&ro, b"YY", 4).expect_err("read-only handle must reject write_all_at");
    #[cfg(windows)]
    {
        assert_eq!(w1.kind(), ErrorKind::PermissionDenied, "got {w1:?}");
        assert_eq!(w2.kind(), ErrorKind::PermissionDenied, "got {w2:?}");
    }
    #[cfg(not(windows))]
    let _ = (w1, w2);
    assert_eq!(ro.stream_position().unwrap(), 3);
    assert_eq!(std::fs::read(&file_path).unwrap(), initial);
    drop(ro);

    // 2. Write-only handle must reject positional reads without mutating bytes or cursor.
    let mut wo = OpenNofollowOptions::new().write(true).open(&file_path).unwrap();
    wo.seek(SeekFrom::Start(5)).unwrap();
    let mut buf = [0u8; 4];
    let r1 = read_at(&wo, &mut buf, 0).expect_err("write-only handle must reject read_at");
    let r2 = read_exact_at(&wo, &mut buf, 0).expect_err("write-only handle must reject read_exact_at");
    #[cfg(windows)]
    {
        assert_eq!(r1.kind(), ErrorKind::PermissionDenied, "got {r1:?}");
        assert_eq!(r2.kind(), ErrorKind::PermissionDenied, "got {r2:?}");
    }
    #[cfg(not(windows))]
    let _ = (r1, r2);
    assert_eq!(wo.stream_position().unwrap(), 5);
    assert_eq!(std::fs::read(&file_path).unwrap(), initial);
    drop(wo);

    // 3. Append-only handle must reject positional reads on all OSes and positional writes on Windows
    //    (where OpenNofollowOptions::append grants FILE_APPEND_DATA without FILE_WRITE_DATA).
    let mut app = OpenNofollowOptions::new().append(true).open(&file_path).unwrap();
    app.seek(SeekFrom::Start(2)).unwrap();
    assert!(read_at(&app, &mut buf, 0).is_err());
    assert!(read_exact_at(&app, &mut buf, 0).is_err());
    #[cfg(windows)]
    {
        let aw1 = write_at(&app, b"ZZ", 0).expect_err("append-only handle must reject write_at");
        let aw2 = write_all_at(&app, b"ZZ", 4).expect_err("append-only handle must reject write_all_at");
        assert_eq!(aw1.kind(), ErrorKind::PermissionDenied, "got {aw1:?}");
        assert_eq!(aw2.kind(), ErrorKind::PermissionDenied, "got {aw2:?}");
    }
    assert_eq!(app.stream_position().unwrap(), 2);
    assert_eq!(std::fs::read(&file_path).unwrap(), initial);
    drop(app);

    // 4. Native Windows sharing refusal (`share_mode(0)`) leaves bytes and cursor untouched.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let mut excl = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&file_path)
            .unwrap();
        excl.seek(SeekFrom::Start(6)).unwrap();
        assert!(read_at(&excl, &mut buf, 0).is_err());
        assert!(read_exact_at(&excl, &mut buf, 0).is_err());
        assert!(write_at(&excl, b"NO", 0).is_err());
        assert!(write_all_at(&excl, b"NO", 0).is_err());
        assert_eq!(excl.stream_position().unwrap(), 6);
        drop(excl);
        assert_eq!(std::fs::read(&file_path).unwrap(), initial);
    }
}
