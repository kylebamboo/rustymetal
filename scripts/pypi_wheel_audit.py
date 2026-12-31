#!/usr/bin/env python3
"""Verify CLI wheel payloads, native dependencies, and release artifacts."""

import argparse
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import venv
import zipfile
from email.parser import BytesParser

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = {
    "macosx_14_0_arm64": "wheels-macos-arm64",
    "manylinux_2_28_x86_64": "wheels-linux-cuda",
    "win_amd64": "wheels-windows-cuda",
}
MAX_CUDA_WHEEL_BYTES = 100 * 1024**2


class AuditError(ValueError):
    pass


def forbidden(item):
    raise AuditError(f"forbidden runtime dependency or extra wheel payload: {item}")


def workspace_version():
    with (ROOT / "Cargo.toml").open("rb") as cargo:
        return tomllib.load(cargo)["workspace"]["package"]["version"]


def only_wheel(directory):
    wheels = sorted(directory.glob("*.whl"))
    if len(wheels) != 1 or not wheels[0].is_file():
        raise AuditError(f"expected exactly one wheel in {directory}")
    return wheels[0]


def check_record(archive, record, members):
    content = archive.read(record).decode("utf-8")
    seen = set()
    for row in csv.reader(io.StringIO(content, newline=""), strict=True):
        if len(row) != 3:
            raise AuditError(f"malformed RECORD row: {row!r}")
        name, digest, size = row
        if name not in members:
            forbidden(name)
        if name in seen:
            raise AuditError(f"duplicate RECORD path: {name}")
        seen.add(name)
        if name == record:
            if digest or size:
                raise AuditError("RECORD must omit its own digest and size")
            continue
        with archive.open(name) as payload:
            sha = hashlib.file_digest(payload, "sha256").digest()
        encoded = base64.urlsafe_b64encode(sha).decode("ascii").rstrip("=")
        if digest != f"sha256={encoded}" or size != str(members[name].file_size):
            raise AuditError(f"RECORD hash or size mismatch: {name}")
    for name in sorted(members.keys() - seen):
        forbidden(name)


def check_wheel(wheel, platform, version):
    stem = f"rustymetal-{version}"
    tag = f"py3-none-{platform}"
    if wheel.name != f"{stem}-{tag}.whl":
        raise AuditError(f"expected {stem}-{tag}.whl, got {wheel.name}")
    if platform != "macosx_14_0_arm64" and wheel.stat().st_size >= MAX_CUDA_WHEEL_BYTES:
        raise AuditError(f"{wheel.name} must be smaller than 100 MiB")
    info = f"{stem}.dist-info/"
    binary = f"{stem}.data/scripts/" + ("rustymetal.exe" if platform == "win_amd64" else "rustymetal")
    record = info + "RECORD"
    with zipfile.ZipFile(wheel) as archive:
        members = {}
        for member in archive.infolist():
            name = member.orig_filename
            kind = stat.S_IFMT(member.external_attr >> 16)
            safe_path = not any(c in name for c in "\\:\0") and all(
                part not in ("", ".", "..") for part in name.split("/")
            )
            if not safe_path or kind not in (0, stat.S_IFREG) or not (name == binary or name.startswith(info)):
                forbidden(name)
            if name in members:
                raise AuditError(f"duplicate ZIP member: {name}")
            members[name] = member

        for name in (binary, info + "METADATA", info + "WHEEL", record):
            if name not in members:
                raise AuditError(f"required wheel member missing: {name}")
        metadata = BytesParser().parsebytes(archive.read(info + "METADATA"))
        if metadata.get_all("Name") != ["rustymetal"] or metadata.get_all("Version") != [version]:
            raise AuditError(f"{wheel.name} METADATA does not match rustymetal {version}")
        wheel_metadata = BytesParser().parsebytes(archive.read(info + "WHEEL"))
        if wheel_metadata.get_all("Tag") != [tag]:
            raise AuditError(f"{wheel.name} WHEEL tag does not match {tag}")
        check_record(archive, record, members)
    print(f"{wheel.name}: {wheel.stat().st_size} bytes, verified ZIP, METADATA and RECORD")
    return binary


def command(args, **kwargs):
    output = subprocess.run(args, capture_output=True, text=True, timeout=120, **kwargs)
    if output.returncode:
        raise AuditError(f"{args[0]} exited {output.returncode}: {output.stdout}{output.stderr}")
    return output.stdout


def check_imports(platform, output):
    if platform == "win_amd64":
        names = re.findall(r"^[ \t]+([^\s]+\.dll)\s*$", output, re.MULTILINE | re.IGNORECASE)
        blocked = r"nvcuda\.dll|nvrtc64_.*\.dll|cudart64_.*\.dll|cublas.*\.dll|vcruntime140d\.dll"
    else:
        names = re.findall(r"\(NEEDED\)\s+Shared library:\s*\[([^\]]+)\]", output)
        blocked = r"lib(?:cuda|nvrtc|cudart|cublas)[^.]*\.so(?:\..*)?"
    for name in names:
        if re.fullmatch(blocked, name.rsplit("/", 1)[-1], re.IGNORECASE):
            forbidden(name)


def check_fatbins(executable, target_dir):
    source_root = ROOT / "crates/kernels/src/cuda"
    expected = {
        (tier, source.stem)
        for directory, tier in [(source_root, "ExactT2"), (source_root / "fast", "FastT1")]
        for source in directory.glob("*.cu")
        if source.is_file() and not source.is_symlink()
    }
    if not expected:
        return
    manifests = sorted(target_dir.glob("**/release/build/rustymetal-kernels-*/out/cuda_embedded.rs"))
    if len(manifests) != 1:
        raise AuditError(f"expected one release CUDA build manifest, found {len(manifests)}")
    manifest = manifests[0]
    entries = re.findall(
        r'^    EmbeddedCudaDomain \{ name: "([^"]*)", tier: EmbeddedCudaTier::(ExactT2|FastT1), '
        r'sha256_hex: "([0-9a-f]{64})", bytes: include_bytes!\("cuda-fatbins/([^"]*)"\) \},$',
        manifest.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    for escaped, tier, digest, name in entries:
        # Rust's Debug string escapes non-printing Unicode in otherwise valid domain names.
        domain = re.sub(r"\\u\{([0-9a-f]+)\}", lambda match: chr(int(match[1], 16)), escaped)
        prefix = "t2" if tier == "ExactT2" else "t1"
        if name != f"{prefix}_{digest}.fatbin" or (tier, domain) not in expected:
            raise AuditError(f"unexpected CUDA fatbin in manifest: {name}")
        expected.remove((tier, domain))
        fatbin = (manifest.parent / "cuda-fatbins" / name).read_bytes()
        if hashlib.sha256(fatbin).hexdigest() != digest:
            raise AuditError(f"CUDA fatbin does not match manifest digest: {name}")
        if not fatbin or fatbin not in executable:
            raise AuditError(f"stripped wheel executable is missing {name}")
    if expected:
        missing = ", ".join(f"{tier}/{domain}" for tier, domain in sorted(expected))
        raise AuditError(f"CUDA build manifest is missing fatbins for {missing}")
    print(f"verified {len(entries)} fatbin(s) in the stripped executable")


def check_native(wheel, platform, member, target_dir):
    with tempfile.TemporaryDirectory() as temporary, zipfile.ZipFile(wheel) as archive:
        binary = Path(temporary) / Path(member).name
        executable = archive.read(member)
        binary.write_bytes(executable)
        if platform == "win_amd64":
            check_imports(platform, command(["dumpbin", "/dependents", binary]))
        else:
            check_imports(platform, command(["readelf", "-d", binary]))
            report = command(["auditwheel", "show", wheel])
            print(report)
            tag = re.search(r'following platform tag:\s*"manylinux_2_(\d+)_x86_64"', report)
            if tag is None or int(tag[1]) > 28:
                raise AuditError("auditwheel did not confirm manylinux_2_28_x86_64 compatibility")
        print("verified native imports")
        check_fatbins(executable, target_dir)


def smoke(wheel, platform, version):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        venv.EnvBuilder(with_pip=True).create(root / "venv")
        windows = platform == "win_amd64"
        scripts = root / "venv" / ("Scripts" if windows else "bin")
        python = scripts / ("python.exe" if windows else "python")
        command([python, "-m", "pip", "--isolated", "install", "--no-deps", "--no-index", wheel.resolve()])
        binary = scripts / ("rustymetal.exe" if windows else "rustymetal")
        empty_cwd = root / "empty"
        empty_cwd.mkdir()
        # Supply only system executables and the Windows system root to the installed CLI.
        env = {"PATH": os.defpath}
        if windows:
            system_root = Path(os.environ["SystemRoot"])
            env = {"SystemRoot": str(system_root), "PATH": os.pathsep.join(map(str, (system_root / "System32", system_root)))}
        if command([binary, "--version"], cwd=empty_cwd, env=env).strip() != f"rustymetal {version}":
            raise AuditError("installed CLI reported an unexpected version")
        info = subprocess.run(
            [binary, "device-info"], cwd=empty_cwd, env=env, capture_output=True, text=True, timeout=30,
        )
        if not (
            (info.returncode == 0 and not info.stderr)
            or (info.returncode == 1 and not info.stdout and info.stderr.strip() == "Error: NoDevice")
        ):
            raise AuditError(f"device-info exited {info.returncode}: {info.stdout}{info.stderr}")
        print(f"installed CLI smoke passed (device-info exit {info.returncode})")


def check_toolkit(nvcc):
    compiler = command([nvcc, "--version"])
    code = command([nvcc, "--list-gpu-code"])
    arch = command([nvcc, "--list-gpu-arch"])
    print(compiler, code, arch, sep="\n")
    if not re.search(r"\brelease 12\.8,", compiler):
        raise AuditError("expected the CUDA 12.8 toolchain")
    required = {"sm_80", "sm_86", "sm_89", "sm_90", "sm_120"}
    if not required.issubset(code.split()) or "compute_80" not in arch.split():
        raise AuditError("nvcc is missing required SM targets or the compute_80 PTX floor")


def expected_platforms_for_tag(tag):
    if tag.startswith("v0.5."):
        return {"macosx_14_0_arm64": PLATFORMS["macosx_14_0_arm64"]}
    return dict(PLATFORMS)


def prepare_publish(artifacts, output, tag, version):
    if tag != f"v{version}":
        raise AuditError(f"release tag {tag} does not match workspace version {version}")
    expected = expected_platforms_for_tag(tag)
    expected_list = ", ".join(expected)
    wheels = []
    for platform, artifact in expected.items():
        try:
            wheel = only_wheel(artifacts / artifact)
        except AuditError as error:
            raise AuditError(
                f"release tag {tag} expects {len(expected)} wheel(s) ({expected_list}); "
                f"{platform} ({artifact}): {error}"
            ) from error
        check_wheel(wheel, platform, version)
        wheels.append(wheel)
    discovered = set(artifacts.rglob("*.whl"))
    expected_wheels = set(wheels)
    if discovered != expected_wheels:
        unexpected = sorted(
            path.relative_to(artifacts).as_posix()
            for path in (discovered - expected_wheels)
        )
        extra = f" (unexpected: {', '.join(unexpected)})" if unexpected else ""
        raise AuditError(
            f"release tag {tag} expects exactly {len(expected)} wheel(s) ({expected_list}), "
            f"found {len(discovered)}{extra}"
        )
    output.mkdir()
    checksums = []
    for wheel in sorted(wheels, key=lambda path: path.name):
        copied = shutil.copyfile(wheel, output / wheel.name)
        with copied.open("rb") as payload:
            checksums.append(f"{hashlib.file_digest(payload, 'sha256').hexdigest()}  {wheel.name}\n")
    (output / "SHA256SUMS.txt").write_text("".join(checksums), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    wheel = actions.add_parser("wheel")
    wheel.add_argument("directory", type=Path)
    wheel.add_argument("platform", choices=PLATFORMS)
    wheel.add_argument("--native-target-dir", type=Path)
    toolkit = actions.add_parser("toolkit")
    toolkit.add_argument("nvcc", type=Path)
    publish = actions.add_parser("prepare-publish")
    publish.add_argument("artifacts", type=Path)
    publish.add_argument("output", type=Path)
    publish.add_argument("tag")
    args = parser.parse_args()
    try:
        if args.action == "toolkit":
            check_toolkit(args.nvcc)
        elif args.action == "prepare-publish":
            prepare_publish(args.artifacts, args.output, args.tag, workspace_version())
        else:
            version = workspace_version()
            wheel = only_wheel(args.directory)
            member = check_wheel(wheel, args.platform, version)
            if args.native_target_dir is not None:
                check_native(wheel, args.platform, member, args.native_target_dir)
                smoke(wheel, args.platform, version)
    except (OSError, ValueError, zipfile.BadZipFile, csv.Error, subprocess.TimeoutExpired) as error:
        print(f"wheel-audit: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
