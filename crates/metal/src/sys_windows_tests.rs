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
fn set_file_rdahead_reports_unsupported() {
    let dir = TmpPath::dir("rustymetal-frdahead-win", "work");
    let p = dir.join("probe.bin");
    std::fs::write(&p, b"abc").unwrap();
    let f = File::open(&p).unwrap();
    assert_eq!(set_file_rdahead(&f, false), Err(Error::Unsupported("F_RDAHEAD is macOS-only".into())));
}

#[test]
fn windows_open_nofollow_refuses_non_disk_device_and_sync_dir_succeeds() {
    use crate::fs_ops::OpenNofollowOptions;
    use std::process::Command;

    let dir = TmpPath::dir("rustymetal-win-fs", "work");
    sync_dir(&dir).expect("sync_dir must succeed or no-op on NTFS");
    let nul_err = fs::open_nofollow(Path::new(r"\\.\NUL")).expect_err("NUL must be refused");
    assert!(is_nofollow_err(&nul_err), "expected nofollow refusal, got {nul_err:?}");

    // Native Windows reparse-point refusal: unprivileged NTFS directory junction + truncate(true).
    let real_dir = dir.join("real_dir");
    std::fs::create_dir(&real_dir).unwrap();
    let target_file = real_dir.join("target.bin");
    let sentinel = b"keep-reparse-target";
    std::fs::write(&target_file, sentinel).unwrap();

    let junction = dir.join("junction_dir");
    let mklink = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&junction)
        .arg(&real_dir)
        .output()
        .expect("spawn cmd mklink /J");
    assert!(
        mklink.status.success(),
        "mklink /J failed: stdout={} stderr={}",
        String::from_utf8_lossy(&mklink.stdout),
        String::from_utf8_lossy(&mklink.stderr)
    );

    let j_dir_err = fs::open_dir_nofollow(&junction).expect_err("junction dir open must fail");
    assert!(is_nofollow_err(&j_dir_err), "expected nofollow refusal on junction dir, got {j_dir_err:?}");
    let j_file_err = fs::open_nofollow(&junction).expect_err("junction open must fail");
    assert!(is_nofollow_err(&j_file_err), "expected nofollow refusal on junction, got {j_file_err:?}");
    let j_trunc_err = OpenNofollowOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&junction)
        .expect_err("junction truncate open must fail");
    assert!(is_nofollow_err(&j_trunc_err), "expected nofollow refusal on junction truncate, got {j_trunc_err:?}");
    assert_eq!(std::fs::read(&target_file).unwrap(), sentinel);
    std::fs::remove_dir(&junction).unwrap();

    // When Developer Mode / SeCreateSymbolicLinkPrivilege permits file symlinks, verify
    // `truncate(true)` refuses the symlink before truncation and preserves target bytes.
    let sym_file = dir.join("sym_target.bin");
    match std::os::windows::fs::symlink_file(&target_file, &sym_file) {
        Ok(()) => {
            let e_ro = fs::open_nofollow(&sym_file).expect_err("file symlink read must fail");
            assert!(is_nofollow_err(&e_ro), "got {e_ro:?}");
            let e_tr = OpenNofollowOptions::new()
                .write(true)
                .truncate(true)
                .open(&sym_file)
                .expect_err("file symlink truncate must fail");
            assert!(is_nofollow_err(&e_tr), "got {e_tr:?}");
            let e_ct = OpenNofollowOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&sym_file)
                .expect_err("file symlink create+truncate must fail");
            assert!(is_nofollow_err(&e_ct), "got {e_ct:?}");
            assert_eq!(
                std::fs::read(&target_file).unwrap(),
                sentinel,
                "symlink target bytes must stay untouched after refused truncate(true)"
            );
            std::fs::remove_file(&sym_file).unwrap();
        }
        Err(e) if e.raw_os_error() == Some(1314) => {
            // ERROR_PRIVILEGE_NOT_HELD on unprivileged non-Developer-Mode Windows hosts;
            // directory junction reparse refusal above already exercised FILE_ATTRIBUTE_REPARSE_POINT.
        }
        Err(e) => panic!("unexpected symlink_file error: {e:?}"),
    }
}

#[test]
fn windows_wsapoll_poller_detects_peer_disconnect_eof() {
    use std::io::{Read, Write};

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let mut client = TcpStream::connect(addr).expect("connect");
    let (mut server, _) = listener.accept().expect("accept");

    let poller = Poller::new().expect("wsapoll");
    let sock = poller.register_tcp_read(&server, 77).expect("register_tcp_read");

    let mut events = Vec::new();
    assert_eq!(poller.poll(&mut events, Some(5)).expect("poll idle"), 0);

    // Readable live-peer control: incoming bytes must report `readable` without `eof` or `error`.
    client.write_all(b"ping").expect("write ping");
    let n = poller.poll(&mut events, Some(200)).expect("poll live readable");
    assert_eq!(n, 1);
    assert_eq!(events[0].token, 77);
    assert!(events[0].readable, "live peer write must report readable, got {:?}", events[0]);
    assert!(!events[0].eof && !events[0].error, "live peer must not report eof/error: {:?}", events[0]);
    let mut recv = [0u8; 4];
    server.read_exact(&mut recv).expect("drain ping");
    assert_eq!(&recv, b"ping");
    assert_eq!(poller.poll(&mut events, Some(5)).expect("poll quiet after drain"), 0);

    // Peer disconnect must report `eof` or `error` (since `serve/watcher.rs` ignores `readable` alone).
    drop(client);
    let n = poller.poll(&mut events, Some(200)).expect("poll eof");
    assert_eq!(n, 1);
    assert_eq!(events[0].token, 77);
    assert!(
        events[0].eof || events[0].error,
        "peer disconnect must signal eof or error for watcher cancellation, got {:?}",
        events[0]
    );
    poller.deregister_read(sock);
}

#[cfg(feature = "cuda")]
#[test]
fn windows_cuda_dynlib_rejects_cwd_plant_and_reports_no_device_or_nvrtc() {
    use crate::cuda::dynlib::DynLib;
    use crate::cuda::{Device, NvrtcCompiler};
    use crate::win32_abi::LOAD_LIBRARY_SEARCH_SYSTEM32;
    use std::process::Command;

    const CHILD_ENV: &str = "RMX_WIN_CUDA_DYNLIB_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let dir = TmpPath::dir("rustymetal-win-cwd-dll", "plant");
        let decoy = dir.join("nvcuda.dll");
        // Copy a real loadable x86_64 Windows DLL without `cuInit` (`System32\version.dll`) into
        // the child's CWD so a buggy loader searching CWD would actually load the decoy.
        let planted = system_directory_windows()
            .map(|sys| sys.join("version.dll"))
            .filter(|p| p.is_file())
            .and_then(|src| std::fs::copy(src, &decoy).ok())
            .is_some();
        if !planted {
            std::fs::write(&decoy, b"not-a-real-dll").unwrap();
        }
        let out = Command::new(std::env::current_exe().unwrap())
            .arg("windows_cuda_dynlib_rejects_cwd_plant_and_reports_no_device_or_nvrtc")
            .arg("--nocapture")
            .current_dir(&dir)
            .env_remove("RUSTYMETAL_NVRTC_LIB")
            .env(CHILD_ENV, "1")
            .output()
            .expect("spawn child for CWD DLL plant test");
        assert!(
            out.status.success(),
            "child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    } else {
        // Fresh child with `current_dir` pointing at the decoy fixture directory.
        assert!(
            std::env::current_dir().unwrap().join("nvcuda.dll").is_file(),
            "child current_dir must contain planted nvcuda.dll decoy"
        );

        // Verify production driver loader seam passes exact `"nvcuda.dll\0"` + `LOAD_LIBRARY_SEARCH_SYSTEM32`
        // and cleanly propagates `None` when the library is absent.
        let mut captured_wide = Vec::new();
        let mut captured_flags = 0u32;
        let missing = DynLib::open_cuda_driver_with(|wide, flags| {
            captured_wide = wide.to_vec();
            captured_flags = flags;
            None
        });
        assert!(missing.is_none(), "missing-library seam result must be None");
        assert_eq!(String::from_utf16(&captured_wide).unwrap(), "nvcuda.dll\0");
        assert_eq!(captured_flags, LOAD_LIBRARY_SEARCH_SYSTEM32);

        // Exercise the live production driver loader with the decoy `nvcuda.dll` in CWD.
        match DynLib::open_cuda_driver() {
            Some(lib) => {
                assert!(
                    lib.has_symbol(c"cuInit"),
                    "loaded nvcuda.dll must be real System32 driver exporting cuInit, not CWD decoy"
                );
            }
            None => {
                assert!(!Device::is_available());
                assert_eq!(Device::count(), Err(Error::NoDevice));
            }
        }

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
                Error::Unsupported("cuda: nvrtc64_120_0.dll (or libnvrtc.so.12) not found; install CUDA Toolkit or pip install 'rustymetal[cuda-nvrtc]'".into())
            );
        }
    }
}
