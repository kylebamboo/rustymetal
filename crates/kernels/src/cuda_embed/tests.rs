use super::build_support::{
    self, Tier, build_with, find_nvcc, nvcc_args, nvcc_command, parse_archs, sha256_hex,
};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[path = "../../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

const NO_NVCC: &str = "nvcc not found (set CUDA_PATH or NVCC; set RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1 for non-release check builds)";

fn cuda_env(name: &str) -> Option<OsString> {
    match name {
        "CARGO_FEATURE_CUDA" => Some("1".into()),
        "CARGO_CFG_TARGET_OS" => Some("linux".into()),
        _ => None,
    }
}

fn no_compile(_: &Path, _: &[OsString]) -> io::Result<()> {
    panic!("unexpected nvcc compilation")
}

#[test]
fn missing_nvcc() {
    for value in [None, Some("true"), Some("01"), Some("0")] {
        let err = build_with(
            Path::new("unused"),
            Path::new("unused"),
            |name| match name {
                "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY" => value.map(OsString::from),
                _ => cuda_env(name),
            },
            |_| false,
            no_compile,
        )
        .expect_err("only a literal 1 permits missing nvcc");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(err.to_string(), NO_NVCC);
    }
}

#[test]
fn release_forbids_nvrtc_only() -> io::Result<()> {
    let executable = std::env::current_exe()?.into_os_string();
    let err = build_with(
        Path::new("unused"),
        Path::new("missing-source-dir"),
        |name| match name {
            "PROFILE" => Some("release".into()),
            "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY" => Some("1".into()),
            "NVCC" => Some(executable.clone()),
            _ => cuda_env(name),
        },
        |_| panic!("release override must fail before discovery"),
        no_compile,
    )
    .expect_err("release override must fail even without sources");
    assert_eq!(
        err.to_string(),
        "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1 is forbidden for release builds"
    );
    Ok(())
}

#[test]
fn cuda_source_catalog_tracks_headers() -> io::Result<()> {
    let out = TmpPath::dir("rmx-cuda-sources", "catalog");
    let root = out.join("source");
    fs::create_dir(&root)?;
    fs::write(root.join("z.cu"), "")?;
    fs::write(root.join("a.cuh"), "")?;
    fs::write(root.join("readme.txt"), "")?;
    build_support::write_sources(&out, &root)?;
    let catalog = fs::read_to_string(out.join("cuda_sources.rs"))?;
    assert!(catalog.find("a.cuh").unwrap() < catalog.find("z.cu").unwrap());
    assert!(!catalog.contains("readme.txt"));
    Ok(())
}

#[test]
fn target_and_pre_c4_stubs_are_empty() -> io::Result<()> {
    let out = TmpPath::dir("rmx-cuda-embed", "empty");
    let missing_root = out.join("missing");
    let manifest = out.join("cuda_embedded.rs");
    build_support::build(
        &out,
        &missing_root,
        |_| None,
        |_| panic!("non-CUDA compiler probe"),
    )?;
    let stub = fs::read_to_string(&manifest)?;
    assert!(stub.contains("EMBEDDED_FATBINS_PRESENT: bool = false;"));
    assert!(stub.contains("EMBEDDED_CUDA_DOMAINS: &[EmbeddedCudaDomain] = &[];"));
    assert_eq!(
        super::EMBEDDED_FATBINS_PRESENT,
        !super::EMBEDDED_CUDA_DOMAINS.is_empty()
    );

    let nvcc = out.join("compiler");
    for (target, profile, allow, compiler) in [
        ("macos", "release", "1", None),
        ("windows", "debug", "1", None),
        ("linux", "release", "0", Some(&nvcc)),
    ] {
        build_with(
            &out,
            &missing_root,
            |name| match name {
                "CARGO_CFG_TARGET_OS" => Some(target.into()),
                "PROFILE" => Some(profile.into()),
                "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY" => Some(allow.into()),
                "NVCC" => compiler.map(|path| path.as_os_str().to_owned()),
                _ => cuda_env(name),
            },
            |path| {
                assert_eq!(Some(path), compiler.map(PathBuf::as_path));
                true
            },
            no_compile,
        )?;
        let expected = if target == "windows" {
            stub.replace("CUDA_NVRTC_ONLY: bool = false", "CUDA_NVRTC_ONLY: bool = true")
        } else {
            stub.clone()
        };
        assert_eq!(fs::read_to_string(&manifest)?, expected);
    }
    Ok(())
}

#[test]
fn nvcc_discovery_order() -> Result<(), Box<dyn std::error::Error>> {
    let root = TmpPath::dir("rmx-cuda-embed", "compiler roots");
    let explicit = root.join("explicit nvcc");
    let path1 = root.join("path 1");
    let path2 = root.join("path 2");
    let toolkit = root.join("cuda path");
    let home = root.join("cuda home");
    let path = std::env::join_paths([path1.as_path(), Path::new(""), Path::new("rel"), &path2])?;
    for (windows, basename, alternate) in [(false, "nvcc", "alt"), (true, "nvcc.exe", "alt.exe")] {
        for (input, explicit_order) in [
            (explicit.as_os_str(), vec![explicit.clone()]),
            (
                OsStr::new("alt"),
                vec![path1.join(alternate), path2.join(alternate)],
            ),
        ] {
            let mut seen = Vec::new();
            let result = find_nvcc(
                |name| match name {
                    "NVCC" => Some(input.to_owned()),
                    "CUDA_PATH" => Some(toolkit.as_os_str().to_owned()),
                    "CUDA_HOME" => Some(home.as_os_str().to_owned()),
                    "PATH" => Some(path.clone()),
                    _ => None,
                },
                windows,
                |path| {
                    seen.push(path.to_owned());
                    path == path2.join(basename)
                },
            );
            let mut expected = explicit_order;
            expected.extend([
                toolkit.join("bin").join(basename),
                home.join("bin").join(basename),
                path1.join(basename),
                path2.join(basename),
            ]);
            assert_eq!(seen, expected);
            assert_eq!(result, Some(path2.join(basename)));
        }
        assert_eq!(
            find_nvcc(
                |name| match name {
                    "CUDA_PATH" | "CUDA_HOME" => Some("relative/bin".into()),
                    "PATH" => Some("relative-bin".into()),
                    _ => None,
                },
                windows,
                |_| panic!("relative paths must be ignored")
            ),
            None
        );
    }
    let explicit = std::path::absolute("relative/bin/nvcc")?;
    assert_eq!(
        find_nvcc(
            |name| (name == "NVCC").then(|| "relative/bin/nvcc".into()),
            false,
            |path| path == explicit,
        ),
        Some(explicit),
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn watches_only_the_selected_nvcc() -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let out = TmpPath::dir("rmx-cuda-embed", "watch");
    let missing = out.join("missing nvcc");
    let toolkit = out.join("toolkit");
    let compiler = toolkit.join("bin/nvcc");
    fs::create_dir_all(toolkit.join("bin"))?;
    fs::write(&compiler, b"#!/bin/sh\n[ \"$1\" = --version ]\n")?;
    fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700))?;

    let mut watches = Vec::new();
    build_support::build(
        &out,
        &out.join("missing sources"),
        |name| match name {
            "NVCC" => Some(missing.as_os_str().to_owned()),
            "CUDA_PATH" => Some(toolkit.as_os_str().to_owned()),
            _ => cuda_env(name),
        },
        |path| watches.push(path.to_owned()),
    )?;
    assert_eq!(watches, [compiler]);
    Ok(())
}

#[test]
fn t2_t1_flag_isolation() -> io::Result<()> {
    let command = nvcc_command(Path::new("fixture-nvcc"));
    assert_eq!(
        command.get_envs().collect::<Vec<_>>(),
        ["NVCC_APPEND_FLAGS", "NVCC_PREPEND_FLAGS"].map(|name| (OsStr::new(name), None)),
    );
    assert_eq!(parse_archs(None)?, ["80", "86", "89", "90", "120"]);
    let archs = parse_archs(Some(OsStr::new("sm_120,sm_80,sm_120")))?;
    for (tier, flags) in [
        (
            Tier::ExactT2,
            &[
                "--fmad=false",
                "--ftz=true",
                "--prec-div=true",
                "--prec-sqrt=true",
                "-DRX_CUDA_EXACT=1",
            ][..],
        ),
        (Tier::FastT1, &["--use_fast_math", "-DRX_CUDA_FAST=1"][..]),
    ] {
        let mut expected = vec!["--fatbin", "-std=c++17", "--compress-mode=size"];
        expected.extend_from_slice(flags);
        expected.extend([
            "-gencode",
            "arch=compute_80,code=compute_80",
            "-gencode",
            "arch=compute_120,code=sm_120",
            "-gencode",
            "arch=compute_80,code=sm_80",
            "-o",
            "a b.fatbin",
            "a b.cu",
        ]);
        assert_eq!(
            nvcc_args(tier, &archs, Path::new("a b.cu"), Path::new("a b.fatbin")),
            expected.into_iter().map(OsString::from).collect::<Vec<_>>(),
        );
    }
    Ok(())
}

#[test]
fn normalizes_nvcc_compiler_version() {
    assert_eq!(
        build_support::normalize_compiler("  nvcc: NVIDIA compiler\r\nCUDA compilation tools, release 12.8  \n"),
        "nvcc: NVIDIA compiler CUDA compilation tools, release 12.8"
    );
    assert_eq!(build_support::normalize_compiler("  \r\n "), "");
}

#[test]
fn rejects_invalid_cuda_archs() {
    for value in [
        "",
        ",",
        "sm_",
        "sm_90a",
        " sm_90",
        "sm_90 ",
        "90",
        "sm_９０",
        "sm_80,",
        "sm_80,,sm_90",
    ] {
        assert_eq!(
            parse_archs(Some(OsStr::new(value)))
                .expect_err(value)
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse_archs(Some(OsStr::from_bytes(b"sm_\xff"))).is_err());
    }
}

#[test]
fn deterministic_manifest() -> io::Result<()> {
    let dir = TmpPath::dir("rmx-cuda-embed", "deterministic");
    let root = dir.join("src");
    fs::create_dir_all(root.join("fast/nested"))?;
    for name in [
        "z.cu",
        "fast/a.cu",
        "e\u{200b}.cu",
        "a space.cu",
        "fast/nested/skip.cu",
        "skip.h",
    ] {
        fs::write(root.join(name), "")?;
    }
    fs::create_dir(root.join("skip.cu"))?;
    let published = dir.join("cuda-fatbins");
    fs::create_dir(&published)?;
    let stale = published.join(format!("t1_{}.fatbin", sha256_hex(b"stale")));
    fs::write(&stale, b"stale")?;
    let env = |name: &str| match name {
        "NVCC" => Some(dir.join("nvcc").into_os_string()),
        "PROFILE" => Some("debug".into()),
        "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY" => Some("1".into()),
        _ => cuda_env(name),
    };
    let mut outputs = Vec::new();
    build_with(
        &dir,
        &root,
        env,
        |_| true,
        |_, args| {
            let output = Path::new(&args[args.len() - 2]);
            outputs.push(
                output
                    .file_name()
                    .expect("staged fatbin filename")
                    .to_owned(),
            );
            fs::write(output, b"abc")
        },
    )?;
    assert!(!stale.exists());
    assert_eq!(
        outputs,
        [
            "t2_a space.fatbin",
            "t2_e\u{200b}.fatbin",
            "t1_a.fatbin",
            "t2_z.fatbin"
        ]
        .map(OsString::from)
    );
    let manifest = dir.join("cuda_embedded.rs");
    let contents = fs::read_to_string(&manifest)?;
    assert!(contents.contains(
        "EMBEDDED_CUDA_NATIVE_SMS: &[&str] = &[\"sm_80\", \"sm_86\", \"sm_89\", \"sm_90\", \"sm_120\"];"
    ));
    let entries: Vec<_> = contents
        .lines()
        .filter(|line| line.contains("include_bytes!"))
        .collect();
    assert!(contents.contains("EMBEDDED_FATBINS_PRESENT: bool = true;"));
    assert_eq!(entries.len(), 4);
    assert!(entries[0].contains("name: \"a space\", tier: EmbeddedCudaTier::ExactT2"));
    assert!(entries[1].contains(r#"name: "e\u{200b}""#));
    assert!(entries[2].contains("name: \"a\", tier: EmbeddedCudaTier::FastT1"));
    let digest = sha256_hex(b"abc");
    assert!(entries[3].ends_with(&format!(
        "include_bytes!(\"cuda-fatbins/t2_{digest}.fatbin\") }},"
    )));
    assert!(entries.iter().all(|line| line.contains(&digest)));

    let error = build_with(
        &dir,
        &root,
        env,
        |_| true,
        |_, args| {
            let output = Path::new(&args[args.len() - 2]);
            fs::write(output, b"replacement")?;
            if output.ends_with("t1_a.fatbin") {
                return Err(io::Error::other("compiler failed"));
            }
            Ok(())
        },
    )
    .expect_err("compile failure must abort, including non-release builds");
    assert!(error.to_string().ends_with("compiler failed"));
    assert_eq!(fs::read_to_string(&manifest)?, contents);
    for prefix in ["t1", "t2"] {
        assert_eq!(
            fs::read(published.join(format!("{prefix}_{digest}.fatbin")))?,
            b"abc"
        );
    }
    build_with(
        &dir,
        &root,
        |name| match name {
            "RUSTYMETAL_CUDA_ARCHS" => Some("sm_100".into()),
            _ => env(name),
        },
        |_| true,
        |_, args| {
            assert!(args.iter().any(|arg| arg == "arch=compute_100,code=sm_100"));
            fs::write(Path::new(&args[args.len() - 2]), b"abc")
        },
    )?;
    assert!(fs::read_to_string(manifest)?.contains(
        "EMBEDDED_CUDA_NATIVE_SMS: &[&str] = &[\"sm_100\"];"
    ));
    Ok(())
}

#[test]
fn failed_manifest_write_preserves_live_fatbins_and_retries() -> io::Result<()> {
    let out = TmpPath::dir("rmx-cuda-embed", "manifest transaction");
    let root = out.join("src");
    fs::create_dir_all(root.join("fast"))?;
    fs::write(root.join("exact.cu"), b"exact v1")?;
    fs::write(root.join("fast/fast.cu"), b"fast v1")?;
    let rebuild = || {
        build_with(
            &out,
            &root,
            |name| match name {
                "NVCC" => Some(out.join("nvcc").into_os_string()),
                _ => cuda_env(name),
            },
            |_| true,
            |_, args| {
                let output = &args[args.len() - 2];
                let source = &args[args.len() - 1];
                fs::copy(source, output)?;
                Ok(())
            },
        )
    };
    let payload_name = |stem: &str, bytes: &[u8]| format!("{stem}_{}.fatbin", sha256_hex(bytes));
    let assert_payloads = |manifest: &str, payloads: [(&str, &[u8]); 2]| -> io::Result<()> {
        for (stem, bytes) in payloads {
            let name = payload_name(stem, bytes);
            assert!(manifest.contains(&format!(
                "sha256_hex: {:?}, bytes: include_bytes!(\"cuda-fatbins/{name}\")",
                sha256_hex(bytes)
            )));
            assert_eq!(fs::read(out.join("cuda-fatbins").join(name))?, bytes);
        }
        Ok(())
    };
    let first: [(&str, &[u8]); 2] = [("t2", b"exact v1"), ("t1", b"fast v1")];
    let second: [(&str, &[u8]); 2] = [("t2", b"exact v2"), ("t1", b"fast v2")];
    let manifest_path = out.join("cuda_embedded.rs");
    rebuild()?;
    let previous = fs::read_to_string(&manifest_path)?;
    assert_payloads(&previous, first)?;

    fs::write(root.join("exact.cu"), second[0].1)?;
    fs::write(root.join("fast/fast.cu"), second[1].1)?;
    let blocker = out.join("cuda_embedded.rs.tmp");
    fs::create_dir(&blocker)?;
    rebuild().expect_err("manifest temporary file is blocked by a directory");
    assert_eq!(fs::read_to_string(&manifest_path)?, previous);
    assert_payloads(&previous, first)?;
    for (stem, bytes) in second {
        assert_eq!(
            fs::read(out.join("cuda-fatbins").join(payload_name(stem, bytes)))?,
            bytes
        );
    }

    fs::remove_dir(blocker)?;
    rebuild()?;
    let committed = fs::read_to_string(&manifest_path)?;
    assert_ne!(previous, committed);
    assert_payloads(&committed, second)?;
    for (stem, bytes) in first {
        assert!(
            !out.join("cuda-fatbins")
                .join(payload_name(stem, bytes))
                .exists()
        );
    }

    fs::write(root.join("exact.cu"), b"exact v3")?;
    let bad = out
        .join("cuda-fatbins")
        .join(payload_name("t2", b"exact v3"));
    fs::write(&bad, b"wrong contents")?;
    let error = rebuild().expect_err("an existing version must contain the same bytes");
    assert_eq!(
        error.to_string(),
        format!("fatbin contents do not match: {}", bad.display())
    );
    assert_eq!(fs::read_to_string(&manifest_path)?, committed);
    assert_payloads(&committed, second)?;
    Ok(())
}

#[test]
fn fatbin_digest_matches_known_vector() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    );
}
