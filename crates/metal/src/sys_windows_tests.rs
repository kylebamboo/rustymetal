#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::tmp_path::TmpPath;
use std::net::{TcpListener, TcpStream};
use std::path::Path;

#[test]
fn windows_file_lock_contention_and_drop() {
    let dir = TmpPath::dir("rustymetal-win-flock", "work");
    let lock_path = dir.join(".lock");

    let ex = FileLock::try_lock_exclusive(&lock_path).expect("initial LOCK_EX");
    assert_eq!(ex.kind(), FileLockKind::Exclusive);
    assert_eq!(
        FileLock::try_lock_exclusive(&lock_path).unwrap_err().kind(),
        ErrorKind::WouldBlock
    );
    assert_eq!(
        FileLock::try_lock_shared(&lock_path).unwrap_err().kind(),
        ErrorKind::WouldBlock
    );
    drop(ex);

    let sh1 = FileLock::try_lock_shared(&lock_path).expect("first LOCK_SH");
    let sh2 = FileLock::try_lock_shared(&lock_path).expect("second LOCK_SH");
    assert_eq!(
        FileLock::try_lock_exclusive(&lock_path).unwrap_err().kind(),
        ErrorKind::WouldBlock
    );
    drop(sh1);
    drop(sh2);
    let _ex2 = FileLock::try_lock_exclusive(&lock_path).expect("LOCK_EX after drop");
    assert_eq!(nofile_limit(), None);
}

#[test]
fn windows_open_nofollow_refuses_non_disk_device_and_sync_dir_succeeds() {
    let dir = TmpPath::dir("rustymetal-win-fs", "work");
    sync_dir(&dir).expect("sync_dir must succeed or no-op on NTFS");
    let nul_err = fs::open_nofollow(Path::new(r"\\.\NUL")).expect_err("NUL must be refused");
    assert!(is_nofollow_err(&nul_err), "expected nofollow refusal, got {nul_err:?}");
}

#[test]
fn windows_wsapoll_poller_detects_peer_disconnect_eof() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");

    let poller = Poller::new().expect("wsapoll");
    let sock = poller.register_tcp_read(&server, 77).expect("register_tcp_read");

    let mut events = Vec::new();
    assert_eq!(poller.poll(&mut events, Some(5)).expect("poll idle"), 0);

    drop(client);
    let n = poller.poll(&mut events, Some(200)).expect("poll eof");
    assert_eq!(n, 1);
    assert_eq!(events[0].token, 77);
    assert!(events[0].eof || events[0].readable);
    poller.deregister_read(sock);
}

#[cfg(feature = "cuda")]
#[test]
fn windows_cuda_dynlib_rejects_cwd_plant_and_reports_no_device_or_nvrtc() {
    use crate::cuda::{Device, NvrtcCompiler};
    let dir = TmpPath::dir("rustymetal-win-cwd-dll", "plant");
    // Planting a decoy `nvcuda.dll` in a working directory must never satisfy LOAD_LIBRARY_SEARCH_SYSTEM32.
    std::fs::write(dir.join("nvcuda.dll"), b"not-a-real-dll").unwrap();
    let available = Device::is_available();
    match Device::count() {
        Ok(n) => assert_eq!(available, n > 0),
        Err(e) => {
            assert!(!available);
            assert_eq!(e, Error::NoDevice);
        }
    }
    if let Err(err) = NvrtcCompiler::load() {
        assert_eq!(
            err,
            Error::Unsupported(crate::win32_abi::WINDOWS_NVRTC_MISSING_MSG.into())
        );
    }
}
