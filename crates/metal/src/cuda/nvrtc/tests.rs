use super::*;
use crate::tmp_path::TmpPath;
use std::process::Command;

const BAD: &str = "cuda: RUSTYMETAL_NVRTC_LIB must be an absolute non-reparse regular file";
const MISSING: &str = "cuda: nvrtc64_120_0.dll (or libnvrtc.so.12) not found; install CUDA Toolkit or pip install 'rustymetal[cuda-nvrtc]'";

fn fixture(path: &Path) {
    fs::create_dir_all(path.parent().expect("fixture path has a parent")).expect("create parent");
    fs::write(path, b"loader fixture").expect("write fixture");
}

fn invalid_override(path: &Path) {
    assert_eq!(
        resolve::<()>(
            Platform::NATIVE,
            Some(path),
            || panic!("override queried toolkit"),
            || panic!("override queried executable"),
            |_| panic!("invalid path reached loader"),
        ),
        Err(Error::InvalidArgument(BAD.into())),
    );
}

#[test]
fn rejects_bad_env() {
    let root = TmpPath::dir("rmx-nvrtc", "bad-env");
    for path in [
        Path::new(""),
        Path::new("library"),
        &root,
        &root.join("missing"),
        &root.join("nul\0suffix"),
    ] {
        invalid_override(path);
    }
    #[cfg(unix)]
    {
        let target = root.join("real");
        fixture(&target);
        let symlink = root.join("symlink");
        std::os::unix::fs::symlink(&target, &symlink).expect("create symlink");
        invalid_override(&symlink);
        let fifo = root.join("fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("create FIFO")
                .success()
        );
        invalid_override(&fifo);
    }
    #[cfg(windows)]
    {
        invalid_override(Path::new(r"\\.\NUL"));
        let junction = root.join("junction");
        junction_to(&junction, &root);
        invalid_override(&junction);
        fs::remove_dir(junction).expect("remove junction");
    }
}

#[cfg(windows)]
fn junction_to(path: &Path, target: &Path) {
    let out = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(path)
        .arg(target)
        .output()
        .expect("create junction");
    assert!(out.status.success(), "mklink /J: {:?}", out);
}

#[test]
fn missing_nvrtc_error() {
    for (platform, names) in [
        (Platform::Linux, ["libnvrtc.so.13", "libnvrtc.so.12"]),
        (
            Platform::Windows,
            ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"],
        ),
    ] {
        let mut requests = Vec::new();
        assert_eq!(
            resolve::<()>(
                platform,
                None,
                || None,
                || None,
                |path| {
                    requests.push(path.to_owned());
                    None
                },
            ),
            Err(Error::Unsupported(MISSING.into())),
        );
        assert_eq!(requests, names.map(PathBuf::from));
    }
}

#[test]
fn override_never_falls_through() {
    let root = TmpPath::dir("rmx-nvrtc", "strict");
    let override_path = root.join("explicit lib");
    fixture(&override_path);
    for candidate in [None, Some(4)] {
        let actual = resolve(
            Platform::NATIVE,
            Some(&override_path),
            || panic!("strict override queried toolkit"),
            || panic!("strict override queried executable"),
            |path| {
                assert_eq!(path, override_path);
                candidate
            },
        );
        assert_eq!(
            actual,
            candidate.ok_or_else(|| Error::Unsupported(MISSING.into()))
        );
    }
}

#[test]
fn site_packages_probe_rejects_symlink_and_cwd_decoy() {
    const CHILD: &str = "RMX_NVRTC_CWD_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        // Make both relative probes viable if the resolver accidentally consults CWD.
        let toolkit = Path::new("cwd-cuda-decoy/lib64/libnvrtc.so.13");
        let wheel = Path::new("lib/python3.99/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.13");
        assert!(toolkit.is_file() && wheel.is_file());
        let mut fallback = Vec::new();
        let result = resolve(
            Platform::Linux,
            None,
            || Some("cwd-cuda-decoy".into()),
            || Some("bin/rustymetal".into()),
            |path| {
                fallback.push(path.to_owned());
                path.is_file().then_some(())
            },
        );
        assert_eq!(result, Err(Error::Unsupported(MISSING.into())));
        assert_eq!(
            fallback,
            ["libnvrtc.so.13", "libnvrtc.so.12"].map(PathBuf::from)
        );
    } else {
        let root = TmpPath::dir("rmx-nvrtc", "site-packages");
        let exe = root.join("Scripts/rustymetal.exe");
        let wheel_dir = root.join("Lib/site-packages/nvidia/cuda_nvrtc/bin");
        let decoy = root.join("decoy.dll");
        fixture(&decoy);
        let path13 = wheel_dir.join("nvrtc64_130_0.dll");
        let path12 = wheel_dir.join("nvrtc64_120_0.dll");
        fixture(&path13);
        #[cfg(unix)]
        std::os::unix::fs::symlink(&decoy, &path12).expect("create wheel leaf symlink");
        #[cfg(windows)]
        junction_to(&path12, &root);
        let mut requests = Vec::new();
        assert_eq!(
            resolve::<()>(
                Platform::Windows,
                None,
                || Some("cwd-cuda-decoy".into()),
                || Some(exe),
                |path| {
                    requests.push(path.to_owned());
                    None
                },
            ),
            Err(Error::Unsupported(MISSING.into())),
        );
        assert_eq!(
            requests,
            [
                path13,
                "nvrtc64_130_0.dll".into(),
                "nvrtc64_120_0.dll".into()
            ]
        );
        #[cfg(windows)]
        fs::remove_dir(path12).expect("remove fixture junction");

        fixture(&root.join("cwd-cuda-decoy/lib64/libnvrtc.so.13"));
        fixture(&root.join("lib/python3.99/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.13"));
        let child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "cuda::nvrtc::tests::site_packages_probe_rejects_symlink_and_cwd_decoy",
            ])
            .env(CHILD, "1")
            .env_remove("LD_LIBRARY_PATH")
            .current_dir(&root)
            .output()
            .expect("run isolated CWD fixture");
        assert!(child.status.success(), "{child:?}");
        assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
    }
}

#[cfg(all(windows, feature = "cuda"))]
#[test]
fn nvrtc_windows_loader_uses_hardened_flags() {
    use crate::cuda::dynlib::DynLib;
    use std::os::windows::ffi::OsStrExt;

    let basename = "nvrtc64_120_0.dll";
    let dirs = Platform::Windows.wheel_dirs(Path::new(r"C:\Python venv\Scripts"));
    assert_eq!(dirs.len(), 2);
    for (dir, expected) in dirs.into_iter().zip([
        r"C:\Python venv\Scripts\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll",
        r"C:\Python venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll",
    ]) {
        let path = dir.join(basename);
        assert!(!path.as_os_str().encode_wide().any(|unit| unit == 0x002F));
        let result = DynLib::open_nvrtc_candidate_with(&path, |wide, flags| {
            assert_eq!(flags, 0x0900);
            assert!(!wide.contains(&0x002F));
            assert_eq!(
                String::from_utf16(wide).expect("DLL path"),
                format!("{expected}\0")
            );
            None
        });
        assert!(result.is_none());
    }
    for (path, expected, flags) in [
        (
            "C:/CUDA Toolkit/bin/nvrtc64_120_0.dll",
            r"C:\CUDA Toolkit\bin\nvrtc64_120_0.dll",
            0x0900,
        ),
        (
            r"\\?\C:\CUDA Toolkit\bin/nvrtc64_120_0.dll",
            r"\\?\C:\CUDA Toolkit\bin/nvrtc64_120_0.dll",
            0x0900,
        ),
        (basename, basename, 0x1000),
    ] {
        let result = DynLib::open_nvrtc_candidate_with(Path::new(path), |wide, actual| {
            assert_eq!(actual, flags);
            if !path.starts_with(r"\\?\") {
                assert!(!wide.contains(&0x002F));
            }
            assert_eq!(
                String::from_utf16(wide).expect("DLL path"),
                format!("{expected}\0")
            );
            None
        });
        assert!(result.is_none());
    }
}

#[test]
fn site_packages_probe_order_and_bound() {
    let root = TmpPath::dir("rmx-nvrtc", "numeric-order");
    let exe = root.join("bin/rustymetal");
    let mut expected_dirs = Vec::new();
    for minor in (2..=21).rev() {
        for lib in ["lib", "lib64"] {
            let dest = root.join(format!(
                "{lib}/python3.{minor}/site-packages/nvidia/cuda_nvrtc/lib"
            ));
            fixture(&dest.join("libnvrtc.so.13"));
            fixture(&dest.join("libnvrtc.so.12"));
            if minor >= 14 {
                expected_dirs.push(dest);
            }
        }
    }
    fs::create_dir_all(root.join("lib/python3.500x")).expect("create malformed minor fixture");
    fs::write(root.join("lib64/python3.900"), "").expect("create nondirectory fixture");
    assert_eq!(linux_wheel_dirs(&root), expected_dirs);
    let toolkit = root.join("toolkit");
    let toolkit_dir = toolkit.join("lib64");
    fixture(&toolkit_dir.join("libnvrtc.so.13"));
    fixture(&toolkit_dir.join("libnvrtc.so.12"));
    let mut seen = Vec::new();
    let _: Result<()> = resolve(
        Platform::Linux,
        None,
        || Some(toolkit),
        || Some(exe),
        |path| {
            seen.push(path.to_owned());
            None
        },
    );
    let expected: Vec<_> = std::iter::once(toolkit_dir)
        .chain(expected_dirs)
        .flat_map(|dir| ["libnvrtc.so.13", "libnvrtc.so.12"].map(|name| dir.join(name)))
        .chain(["libnvrtc.so.13", "libnvrtc.so.12"].map(PathBuf::from))
        .collect();
    assert_eq!(seen, expected);

    let exe = root.join("Scripts");
    let toolkit = root.join("CUDA");
    let dirs = [
        toolkit.join("bin"),
        exe.join("nvidia/cuda_nvrtc/bin"),
        root.join("Lib/site-packages/nvidia/cuda_nvrtc/bin"),
    ];
    let mut expected: Vec<_> = dirs
        .into_iter()
        .flat_map(|dir| ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"].map(|name| dir.join(name)))
        .collect();
    for path in &expected {
        fixture(path);
    }
    expected.extend(["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"].map(PathBuf::from));
    let mut seen = Vec::new();
    let _: Result<()> = resolve(
        Platform::Windows,
        None,
        || Some(toolkit),
        || Some(exe.join("rustymetal.exe")),
        |path| {
            seen.push(path.to_owned());
            None
        },
    );
    assert_eq!(seen, expected);
}

#[test]
fn resolved_api_is_lazy_and_retries_candidates() -> Result<()> {
    let root = TmpPath::dir("rmx-nvrtc", "retry");
    let lib13 = root.join("lib64/libnvrtc.so.13");
    let lib12 = root.join("lib64/libnvrtc.so.12");
    fixture(&lib13);
    fixture(&lib12);
    let success = OnceLock::new();
    let failure = OnceLock::<Result<Arc<()>>>::new();
    assert!(success.get().is_none());
    assert!(failure.get().is_none());
    let mut seen = Vec::new();
    let resolved = cached_api(&success, || {
        resolve(
            Platform::Linux,
            None,
            || Some(root.to_path_buf()),
            || panic!("toolkit resolved"),
            |path| {
                seen.push(path.to_path_buf());
                (path == lib12).then_some(Arc::new(12))
            },
        )
    })?;
    assert_eq!(seen, [lib13, lib12]);
    assert_eq!(*resolved, 12);
    assert!(std::ptr::eq(
        resolved,
        cached_api(&success, || panic!("success must be cached"))?
    ));
    assert_eq!(
        cached_api(&failure, || resolve(
            Platform::Linux,
            None,
            || None,
            || None,
            |_| None
        )),
        Err(Error::Unsupported(MISSING.into())),
    );
    assert_eq!(
        cached_api(&failure, || panic!("failure must be cached")),
        Err(Error::Unsupported(MISSING.into())),
    );
    Ok(())
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
#[test]
fn driver_probe_leaves_nvrtc_uninitialized() {
    use crate::cuda::compile::nvrtc_api_initialized;
    use crate::cuda::{Device, NvrtcCompiler};
    const CHILD: &str = "RMX_NVRTC_LAZY_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        assert!(!nvrtc_api_initialized());
        assert!(Device::count().is_ok() || !Device::is_available());
        assert!(!nvrtc_api_initialized());
        assert!(
            matches!(NvrtcCompiler::load(), Err(Error::InvalidArgument(ref message)) if message == BAD)
        );
        assert!(nvrtc_api_initialized());
    } else {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "cuda::nvrtc::tests::driver_probe_leaves_nvrtc_uninitialized",
            ])
            .env(CHILD, "1")
            .env("RUSTYMETAL_NVRTC_LIB", "invalid-relative-override")
            .output()
            .expect("run isolated probe");
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}
