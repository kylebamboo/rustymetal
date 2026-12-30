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

    let mut single = [0u8; 4];
    assert_eq!(read_at(&f, &mut single, 10).unwrap(), 4);
    assert_eq!(&single, b"abcd");
    assert_eq!(f.stream_position().unwrap(), 4);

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

    let mut seq = [0u8; 4];
    f.read_exact(&mut seq).unwrap();
    assert_eq!(&seq, b"4567");
}
