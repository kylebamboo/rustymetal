#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Integration tests for `capi-release-packaging`:
//! - Mach-O versioned `@rpath/librustymetal_capi.0.dylib` install name (`otool -D`)
//! - Strict `_rx_*`-only exported symbol table (`nm -gU` matches `include/rustymetal.h` 1:1)
//! - `RX_CAPI_ABI_VERSION` / `rx_abi_version()` handshake in C11 and Python `ctypes`
//! - Apple Silicon Homebrew search candidates (and explicit exclusion of `/usr/local/lib`)
//! - `crates/capi/rustymetal.pc.in` template and `scripts/sign-release.sh` dry-run & error paths.

mod common;
#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

use common::{compile_c, find_or_build_cdylib};
#[cfg(target_os = "macos")]
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use tmp_path::TmpPath;

#[cfg(target_os = "macos")]
fn parse_header_rx_symbols(header_src: &str) -> BTreeSet<String> {
    let bytes = header_src.as_bytes();
    let mut clean = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            clean.push(b' ');
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                }
                if bytes[i] == b'\n' {
                    clean.push(b'\n');
                }
                i += 1;
            }
            continue;
        }
        clean.push(bytes[i]);
        i += 1;
    }
    let text = String::from_utf8(clean).unwrap();
    let b = text.as_bytes();
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let is_rx = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_';
    let mut out = BTreeSet::new();
    let mut pos = 0;
    while pos + 3 < b.len() {
        if (pos == 0 || !is_ident(b[pos - 1])) && b[pos..].starts_with(b"rx_") {
            let mut j = pos + 3;
            while j < b.len() && is_rx(b[j]) {
                j += 1;
            }
            if j > pos + 3 && (j == b.len() || !is_ident(b[j])) {
                let mut k = j;
                while k < b.len() && b[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < b.len() && b[k] == b'(' {
                    out.insert(format!("_{}", &text[pos..j]));
                    pos = k + 1;
                    continue;
                }
            }
            pos = j;
            continue;
        }
        pos += 1;
    }
    out
}

#[cfg(target_os = "macos")]
#[test]
fn cdylib_has_versioned_install_name_and_only_rx_exports() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);

    let otool_d = Command::new("otool").args(["-D"]).arg(&dylib).output().unwrap();
    assert!(
        otool_d.status.success(),
        "otool -D failed: {}",
        String::from_utf8_lossy(&otool_d.stderr)
    );
    let otool_stdout = String::from_utf8_lossy(&otool_d.stdout);
    let install_name = otool_stdout.lines().nth(1).unwrap_or("").trim();
    assert_eq!(
        install_name, "@rpath/librustymetal_capi.0.dylib",
        "unexpected Mach-O install name:\n{otool_stdout}"
    );

    let nm = Command::new("nm").args(["-gU"]).arg(&dylib).output().unwrap();
    assert!(
        nm.status.success(),
        "nm -gU failed: {}",
        String::from_utf8_lossy(&nm.stderr)
    );
    let nm_stdout = String::from_utf8_lossy(&nm.stdout);
    let mut exported = BTreeSet::new();
    let mut leaked = Vec::new();
    for line in nm_stdout.lines() {
        let Some(sym) = line.split_whitespace().last() else {
            continue;
        };
        if !sym.starts_with("_rx_") {
            leaked.push(sym.to_string());
        }
        exported.insert(sym.to_string());
    }
    assert!(
        leaked.is_empty(),
        "cdylib leaked non-_rx_* global defined symbols: {leaked:?}"
    );
    assert!(
        exported.contains("_rx_abi_version"),
        "missing exported _rx_abi_version symbol"
    );

    let header_src = std::fs::read_to_string(manifest_dir.join("include/rustymetal.h")).unwrap();
    let expected = parse_header_rx_symbols(&header_src);
    assert_eq!(
        expected.len(),
        76,
        "expected 76 rx_* declarations in include/rustymetal.h"
    );
    assert_eq!(
        exported, expected,
        "exported cdylib symbols must match include/rustymetal.h declarations 1:1"
    );
}

#[test]
fn c11_abi_version_macro_and_symbol_match() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let dylib_dir = dylib.parent().unwrap();
    let work = TmpPath::dir("rustymetal-capi-abi-ver", "work");

    let c_src = work.join("abi_ver.c");
    let c_bin = work.join("abi_ver");
    std::fs::write(
        &c_src,
        r#"
#include "rustymetal.h"
#include <assert.h>

#if RX_CAPI_ABI_VERSION != 1u
#error "RX_CAPI_ABI_VERSION must be 1u"
#endif

int main(void) {
    assert(rx_abi_version() == RX_CAPI_ABI_VERSION);
    assert(rx_abi_version() == 1u);
    return 0;
}
"#,
    )
    .unwrap();

    let bin = compile_c(&manifest_dir, dylib_dir, &c_src, &c_bin);
    #[cfg(target_os = "macos")]
    {
        let otool_l = Command::new("otool").args(["-L"]).arg(&bin).output().unwrap();
        assert!(otool_l.status.success());
        let deps = String::from_utf8_lossy(&otool_l.stdout);
        assert!(
            deps.contains("@rpath/librustymetal_capi.0.dylib"),
            "compiled C11 consumer did not link against @rpath/librustymetal_capi.0.dylib:\n{deps}"
        );
    }

    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "C11 abi_ver binary failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn python_homebrew_candidates_and_abi_mismatch_errors() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let work = TmpPath::dir("rustymetal-capi-py-pkg", "work");

    // Build two tiny real shared libraries for end-to-end `_bind_library()` mismatch checks:
    // one returning ABI version 99, and one missing `rx_abi_version` altogether.
    let mismatch_c = work.join("abi_mismatch.c");
    let missing_c = work.join("abi_missing.c");
    std::fs::write(
        &mismatch_c,
        "#include <stdint.h>\nuint32_t rx_abi_version(void) { return 99u; }\n",
    )
    .unwrap();
    std::fs::write(&missing_c, "int unrelated_symbol(void) { return 0; }\n").unwrap();

    let dylib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let mismatch_lib = work.join(format!("libmismatch.{dylib_ext}"));
    let missing_lib = work.join(format!("libmissing.{dylib_ext}"));
    let shared_flag = if cfg!(target_os = "macos") { "-dynamiclib" } else { "-shared" };

    for (src, dst) in [(&mismatch_c, &mismatch_lib), (&missing_c, &missing_lib)] {
        let out = Command::new("cc")
            .args([shared_flag, "-fPIC"])
            .arg(src)
            .arg("-o")
            .arg(dst)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "failed to compile stub dylib {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let py_script = r#"
import os
import platform
import sys
from pathlib import Path
import rustymetal as rx

assert rx.EXPECTED_ABI_VERSION == 1
assert rx.abi_version() == 1

# 1. Verify Apple Silicon Darwin candidates include Homebrew prefixes after checkout target/
#    and explicitly exclude /usr/local/lib.
orig_platform = sys.platform
orig_machine = platform.machine
orig_env = os.environ.get("RUSTYMETAL_CAPI_LIB")
try:
    os.environ["RUSTYMETAL_CAPI_LIB"] = "/custom/override/librustymetal_capi.dylib"
    sys.platform = "darwin"
    platform.machine = lambda: "arm64"
    cands = rx._default_lib_candidates()
    cand_strs = [str(p) for p in cands]
    assert cand_strs[0] == "/custom/override/librustymetal_capi.dylib"
    hb_opt = "/opt/homebrew/opt/rustymetal/lib/librustymetal_capi.dylib"
    hb_lib = "/opt/homebrew/lib/librustymetal_capi.dylib"
    assert hb_opt in cand_strs, f"missing {hb_opt} in {cand_strs}"
    assert hb_lib in cand_strs, f"missing {hb_lib} in {cand_strs}"
    assert cand_strs.index(hb_opt) < cand_strs.index(hb_lib)
    # Homebrew candidates come after env, package-local, and target/{release,debug}
    target_indices = [i for i, s in enumerate(cand_strs) if "/target/" in s]
    assert target_indices and cand_strs.index(hb_opt) > max(target_indices)
    assert not any(s.startswith("/usr/local/lib") for s in cand_strs), (
        f"/usr/local/lib must be excluded on darwin+arm64: {cand_strs}"
    )

    # Non-arm64 Darwin must not add Apple Silicon Homebrew or /usr/local/lib paths
    platform.machine = lambda: "x86_64"
    x64_cands = [str(p) for p in rx._default_lib_candidates()]
    assert hb_opt not in x64_cands and hb_lib not in x64_cands
    assert not any(s.startswith("/usr/local/lib") for s in x64_cands)
finally:
    sys.platform = orig_platform
    platform.machine = orig_machine
    if orig_env is None:
        os.environ.pop("RUSTYMETAL_CAPI_LIB", None)
    else:
        os.environ["RUSTYMETAL_CAPI_LIB"] = orig_env

# 2. Direct unit checks for _verify_abi_version
class _FakeFn:
    def __init__(self, val):
        self._val = val
    def __call__(self):
        return self._val

class _WrongAbi:
    rx_abi_version = _FakeFn(2)

class _MissingAbi:
    pass

try:
    rx._verify_abi_version(_WrongAbi(), "fake.dylib")
    raise AssertionError("expected RuntimeError for ABI mismatch")
except RuntimeError as exc:
    msg = str(exc)
    assert "expected ABI version 1" in msg and "got 2" in msg, msg

try:
    rx._verify_abi_version(_MissingAbi(), "old.dylib")
    raise AssertionError("expected RuntimeError for missing rx_abi_version")
except RuntimeError as exc:
    msg = str(exc)
    assert "missing rx_abi_version" in msg and "expected ABI version 1" in msg, msg
"#;

    let py_out = Command::new("python3")
        .args(["-B", "-c", py_script])
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    assert!(
        py_out.status.success(),
        "Python candidate/ABI check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );

    // 3. End-to-end `_bind_library()` against real mismatched and missing-symbol dylibs
    let mismatch_probe = r#"
import rustymetal as rx
try:
    rx.version()
    raise AssertionError("expected RuntimeError on ABI version mismatch")
except RuntimeError as exc:
    msg = str(exc)
    assert "expected ABI version 1" in msg and "got 99" in msg, msg
"#;
    let mismatch_out = Command::new("python3")
        .args(["-B", "-c", mismatch_probe])
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &mismatch_lib)
        .output()
        .unwrap();
    assert!(
        mismatch_out.status.success(),
        "Python end-to-end ABI mismatch check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&mismatch_out.stdout),
        String::from_utf8_lossy(&mismatch_out.stderr)
    );

    let missing_probe = r#"
import rustymetal as rx
try:
    rx.version()
    raise AssertionError("expected RuntimeError on missing rx_abi_version")
except RuntimeError as exc:
    msg = str(exc)
    assert "missing rx_abi_version symbol" in msg and "expected ABI version 1" in msg, msg
"#;
    let missing_out = Command::new("python3")
        .args(["-B", "-c", missing_probe])
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &missing_lib)
        .output()
        .unwrap();
    assert!(
        missing_out.status.success(),
        "Python end-to-end missing symbol check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&missing_out.stdout),
        String::from_utf8_lossy(&missing_out.stderr)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn pkg_config_template_and_sign_release_script_dry_run() {
    use std::os::unix::fs::PermissionsExt;

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.join("../..").canonicalize().unwrap();
    let dylib = find_or_build_cdylib(&manifest_dir);

    // 1. Verify rustymetal.pc.in template fields & placeholders
    let pc_in = std::fs::read_to_string(manifest_dir.join("rustymetal.pc.in")).unwrap();
    for required in [
        "prefix=@PREFIX@",
        "libdir=${prefix}/lib",
        "includedir=${prefix}/include",
        "Version: @VERSION@",
        "Libs: -L${libdir} -lrustymetal_capi",
        "Libs.private: -framework Metal -framework Foundation -framework Accelerate",
        "Cflags: -I${includedir}",
    ] {
        assert!(
            pc_in.contains(required),
            "rustymetal.pc.in missing required line `{required}`:\n{pc_in}"
        );
    }

    // 2. Verify scripts/sign-release.sh permissions, syntax, --help, and error paths
    let script = repo_root.join("scripts/sign-release.sh");
    let meta = std::fs::metadata(&script).unwrap();
    assert!(
        meta.permissions().mode() & 0o111 != 0,
        "scripts/sign-release.sh must be executable"
    );

    let sh_syntax = Command::new("sh").arg("-n").arg(&script).output().unwrap();
    assert!(
        sh_syntax.status.success(),
        "sh -n failed: {}",
        String::from_utf8_lossy(&sh_syntax.stderr)
    );

    let help = Command::new(&script).arg("--help").output().unwrap();
    assert!(help.status.success(), "--help failed");
    assert!(
        String::from_utf8_lossy(&help.stdout).contains("--identity"),
        "--help missing --identity"
    );

    let unknown = Command::new(&script).arg("--bogus-option").output().unwrap();
    assert!(!unknown.status.success(), "unknown flag must fail");
    assert!(
        String::from_utf8_lossy(&unknown.stderr).contains("unknown option"),
        "expected unknown option diagnostic"
    );

    let missing_val = Command::new(&script).arg("--identity").output().unwrap();
    assert!(!missing_val.status.success(), "missing --identity value must fail");

    let work = TmpPath::dir("rustymetal-sign-release", "work");
    let fake_target = work.join("target");
    let release_dir = fake_target.join("release");
    let out_dir = work.join("dist");
    std::fs::create_dir_all(&release_dir).unwrap();

    // Missing artifacts under --skip-build must fail cleanly
    let missing_art = Command::new(&script)
        .args(["--skip-build", "--target-dir"])
        .arg(&fake_target)
        .arg("--out-dir")
        .arg(&out_dir)
        .env_remove("CODESIGN_IDENTITY")
        .env_remove("APPLE_SIGNING_IDENTITY")
        .env_remove("NOTARY_PROFILE")
        .output()
        .unwrap();
    assert!(!missing_art.status.success(), "missing CLI binary must fail");

    // Build a tiny stub `rustymetal` binary and copy the real `librustymetal_capi.dylib`
    let stub_c = work.join("stub_cli.c");
    std::fs::write(&stub_c, "int main(void) { return 0; }\n").unwrap();
    let stub_cli = release_dir.join("rustymetal");
    let cc_stub = Command::new("cc")
        .arg(&stub_c)
        .arg("-o")
        .arg(&stub_cli)
        .output()
        .unwrap();
    assert!(cc_stub.status.success());

    // Negative check: dylib with wrong install name / leaked symbol must be rejected
    let bad_c = work.join("bad_dylib.c");
    std::fs::write(&bad_c, "int leaked_symbol(void) { return 1; }\n").unwrap();
    let bad_dylib = release_dir.join("librustymetal_capi.dylib");
    let cc_bad = Command::new("cc")
        .args(["-dynamiclib", "-Wl,-install_name,@rpath/wrong.dylib"])
        .arg(&bad_c)
        .arg("-o")
        .arg(&bad_dylib)
        .output()
        .unwrap();
    assert!(cc_bad.status.success());
    let bad_install = Command::new(&script)
        .args(["--skip-build", "--version", "0.5.0-test", "--target-dir"])
        .arg(&fake_target)
        .arg("--out-dir")
        .arg(&out_dir)
        .env_remove("CODESIGN_IDENTITY")
        .env_remove("APPLE_SIGNING_IDENTITY")
        .env_remove("NOTARY_PROFILE")
        .output()
        .unwrap();
    assert!(!bad_install.status.success(), "wrong install name must fail");
    assert!(
        String::from_utf8_lossy(&bad_install.stderr).contains("unexpected install name"),
        "stderr: {}",
        String::from_utf8_lossy(&bad_install.stderr)
    );

    // Negative check: right install name, leaked non-_rx_* symbol must be rejected
    let cc_leak = Command::new("cc")
        .args([
            "-dynamiclib",
            "-Wl,-install_name,@rpath/librustymetal_capi.0.dylib",
        ])
        .arg(&bad_c)
        .arg("-o")
        .arg(&bad_dylib)
        .output()
        .unwrap();
    assert!(cc_leak.status.success());
    let leak_res = Command::new(&script)
        .args(["--skip-build", "--version", "0.5.0-test", "--target-dir"])
        .arg(&fake_target)
        .arg("--out-dir")
        .arg(&out_dir)
        .env_remove("CODESIGN_IDENTITY")
        .env_remove("APPLE_SIGNING_IDENTITY")
        .env_remove("NOTARY_PROFILE")
        .output()
        .unwrap();
    assert!(!leak_res.status.success(), "leaked symbol must fail");
    assert!(
        String::from_utf8_lossy(&leak_res.stderr).contains("non-_rx_*"),
        "stderr: {}",
        String::from_utf8_lossy(&leak_res.stderr)
    );

    // Positive check: real cdylib + stub CLI in default dry-run mode (unset identity)
    std::fs::copy(&dylib, &bad_dylib).unwrap();
    let dry = Command::new(&script)
        .args([
            "--skip-build",
            "--version",
            "0.5.0-test",
            "--prefix",
            "/opt/homebrew/opt/rustymetal",
            "--target-dir",
        ])
        .arg(&fake_target)
        .arg("--out-dir")
        .arg(&out_dir)
        .env_remove("CODESIGN_IDENTITY")
        .env_remove("APPLE_SIGNING_IDENTITY")
        .env_remove("NOTARY_PROFILE")
        .output()
        .unwrap();
    let dry_stdout = String::from_utf8_lossy(&dry.stdout);
    let dry_stderr = String::from_utf8_lossy(&dry.stderr);
    assert!(
        dry.status.success(),
        "sign-release.sh dry-run failed:\nstdout:\n{dry_stdout}\nstderr:\n{dry_stderr}"
    );
    assert!(dry_stdout.contains("defaulting to dry-run mode"));
    assert!(dry_stdout.contains("xcrun notarytool submit"));

    let tar_path = out_dir.join("rustymetal-0.5.0-test-darwin-arm64.tar.gz");
    let zip_path = out_dir.join("rustymetal-0.5.0-test-darwin-arm64.zip");
    let sha_path = out_dir.join("rustymetal-0.5.0-test-darwin-arm64.sha256");
    assert!(tar_path.is_file(), "missing tar.gz archive");
    assert!(zip_path.is_file(), "missing zip archive");
    assert!(sha_path.is_file(), "missing sha256 manifest");

    // Extract tar.gz and verify symlink + instantiated rustymetal.pc
    let unpack = work.join("unpack");
    std::fs::create_dir_all(&unpack).unwrap();
    let untar = Command::new("tar")
        .args(["-xzf"])
        .arg(&tar_path)
        .arg("-C")
        .arg(&unpack)
        .output()
        .unwrap();
    assert!(untar.status.success());

    let root_unpacked = unpack.join("rustymetal-0.5.0-test-darwin-arm64");
    assert!(root_unpacked.join("bin/rustymetal").is_file());
    assert!(root_unpacked.join("lib/librustymetal_capi.0.dylib").is_file());
    let link_target = std::fs::read_link(root_unpacked.join("lib/librustymetal_capi.dylib")).unwrap();
    assert_eq!(link_target, PathBuf::from("librustymetal_capi.0.dylib"));

    let pc_rendered =
        std::fs::read_to_string(root_unpacked.join("lib/pkgconfig/rustymetal.pc")).unwrap();
    assert!(pc_rendered.contains("prefix=/opt/homebrew/opt/rustymetal"));
    assert!(pc_rendered.contains("Version: 0.5.0-test"));
    assert!(!pc_rendered.contains("@PREFIX@"));
    assert!(!pc_rendered.contains("@VERSION@"));
}
