"""CPU-only wheel, loader-import, and release staging fixtures."""

import base64
from contextlib import redirect_stderr
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from scripts import pypi_wheel_audit as audit

VERSION = audit.workspace_version()
STEM = f"rustymetal-{VERSION}"
LINUX = "manylinux_2_28_x86_64"
WINDOWS = "win_amd64"
MACOS = "macosx_14_0_arm64"
INFO = STEM + ".dist-info/"
RECORD = INFO + "RECORD"


class WheelAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def wheel(self, platform=LINUX, directory=None, metadata_version=VERSION, tag=None,
              extra=None, unrecorded=False, duplicate=False, change_row=None):
        directory = self.root if directory is None else directory
        directory.mkdir(parents=True, exist_ok=True)
        filename = directory / f"{STEM}-py3-none-{platform}.whl"
        binary = f"{STEM}.data/scripts/rustymetal" + (".exe" if platform == WINDOWS else "")
        files = {
            binary: b"executable",
            INFO + "METADATA": f"Name: rustymetal\nVersion: {metadata_version}\n".encode(),
            INFO + "WHEEL": f"Wheel-Version: 1.0\nTag: {tag or 'py3-none-' + platform}\n".encode(),
            INFO + "licenses/LICENSE": b"license",
        }
        if extra:
            files[extra] = b"extra"
        records = []
        for name, contents in files.items():
            if unrecorded and name == INFO + "licenses/LICENSE":
                continue
            digest = base64.urlsafe_b64encode(hashlib.sha256(contents).digest()).decode().rstrip("=")
            records.append([name, f"sha256={digest}", str(len(contents))])
        if change_row:
            change_row(records)
        records.append([RECORD, "", ""])
        text = io.StringIO(newline="")
        csv.writer(text).writerows(records)
        with zipfile.ZipFile(filename, "w") as wheel:
            for name, contents in files.items():
                wheel.writestr(name, contents)
            wheel.writestr(RECORD, text.getvalue())
            if duplicate:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    wheel.writestr(binary, b"duplicate")
        return filename, binary

    def test_accepts_cli_wheels(self):
        for platform in (MACOS, LINUX, WINDOWS):
            with self.subTest(platform=platform):
                wheel, binary = self.wheel(platform)
                self.assertEqual(audit.check_wheel(wheel, platform, VERSION), binary)

    def test_forbidden_payload_exits_1(self):
        script = Path(audit.__file__).resolve()
        for name in ("lib/libcuda.so.1", "rustymetal/__init__.py", INFO + "../payload", INFO + "bad\\path"):
            with self.subTest(name=name):
                self.wheel(extra=name)
                run = subprocess.run(
                    [sys.executable, script, "wheel", self.root, LINUX],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(run.returncode, 1)
                self.assertEqual(run.stderr, f"wheel-audit: forbidden runtime dependency or extra wheel payload: {name}\n")

    def test_rejects_wrong_version_or_tag(self):
        wheel, _ = self.wheel(metadata_version="0.0.0")
        with self.assertRaisesRegex(audit.AuditError, "METADATA does not match"):
            audit.check_wheel(wheel, LINUX, VERSION)
        invalid, _ = self.wheel(tag="py3-none-linux_x86_64")
        with self.assertRaisesRegex(audit.AuditError, "WHEEL tag does not match"):
            audit.check_wheel(invalid, LINUX, VERSION)
        with self.assertRaisesRegex(audit.AuditError, "expected .*win_amd64.whl"):
            audit.check_wheel(invalid, WINDOWS, VERSION)

    def test_rejects_duplicate_or_unrecorded_zip_member(self):
        wheel, _ = self.wheel(duplicate=True)
        with self.assertRaisesRegex(audit.AuditError, "duplicate ZIP member"):
            audit.check_wheel(wheel, LINUX, VERSION)
        wheel, _ = self.wheel(unrecorded=True)
        with self.assertRaisesRegex(audit.AuditError, "extra wheel payload: .*licenses/LICENSE"):
            audit.check_wheel(wheel, LINUX, VERSION)

    def test_rejects_malformed_duplicate_and_incorrect_record_rows(self):
        for mutate, diagnostic in [
            (lambda rows: rows[0].pop(), "malformed RECORD row"),
            (lambda rows: rows.append(rows[0]), "duplicate RECORD path"),
            (lambda rows: rows[0].__setitem__(1, "sha256=incorrect"), "RECORD hash or size mismatch"),
            (lambda rows: rows[0].__setitem__(2, "0"), "RECORD hash or size mismatch"),
            (lambda rows: rows[0].__setitem__(0, "attic/payload"), "extra wheel payload: attic/payload"),
        ]:
            with self.subTest(diagnostic=diagnostic):
                wheel, _ = self.wheel(change_row=mutate)
                with self.assertRaisesRegex(audit.AuditError, diagnostic):
                    audit.check_wheel(wheel, LINUX, VERSION)

    def test_rejects_exact_size_cap(self):
        wheel, _ = self.wheel()
        with wheel.open("ab") as payload:
            payload.truncate(audit.MAX_CUDA_WHEEL_BYTES)
        with self.assertRaisesRegex(audit.AuditError, "smaller than 100 MiB"):
            audit.check_wheel(wheel, LINUX, VERSION)

    def test_elf_and_pe_import_families(self):
        def elf(name):
            return f" 0x0000000000000001 (NEEDED)             Shared library: [{name}]\n"

        audit.check_imports(LINUX, elf("libc.so.6"))
        for name in ["libcuda.so.1", "libnvrtc.so.12", "libnvrtc-builtins.so.12.8", "libcudart.so.12",
                     "libcublasLt.so.12", "/opt/cuda/lib/libnvrtc.so.12"]:
            with self.subTest(name=name), self.assertRaises(audit.AuditError) as error:
                audit.check_imports(LINUX, elf(name))
            self.assertEqual(str(error.exception), f"forbidden runtime dependency or extra wheel payload: {name}")
        audit.check_imports(WINDOWS, "    VCRUNTIME140.dll\n    KERNEL32.dll\n")
        for name in ["nvcuda.dll", "NVRTC64_120_0.DLL", "cudart64_12.dll", "cublasLt64_12.dll", "VCRUNTIME140D.dll"]:
            with self.subTest(name=name), self.assertRaises(audit.AuditError) as error:
                audit.check_imports(WINDOWS, f"  Image has the following dependencies:\n\n    {name}\n")
            self.assertEqual(str(error.exception), f"forbidden runtime dependency or extra wheel payload: {name}")

    def test_forbidden_import_exits_1(self):
        for platform, name, report in [
            (LINUX, "libcuda.so.1", "(NEEDED) Shared library: [libcuda.so.1]\n"),
            (WINDOWS, "NvCuda.dll", "    NvCuda.dll\n"),
        ]:
            with self.subTest(platform=platform):
                directory = self.root / platform
                self.wheel(platform, directory)
                argv = ["wheel-audit", "wheel", str(directory), platform, "--native-target-dir", "unused"]
                stderr = io.StringIO()
                with patch.object(sys, "argv", argv), patch.object(audit, "command", return_value=report), redirect_stderr(stderr):
                    self.assertEqual(audit.main(), 1)
                self.assertEqual(stderr.getvalue(), f"wheel-audit: forbidden runtime dependency or extra wheel payload: {name}\n")

    def test_toolkit_requires_pinned_release_architectures_and_ptx_floor(self):
        version = "Cuda compilation tools, release 12.8, V12.8.61"
        code = "sm_80\nsm_86\nsm_89\nsm_90\nsm_120\n"
        arch = "compute_80\n"
        with patch.object(audit, "command", side_effect=[version, code, arch]):
            audit.check_toolkit(Path("fixture-nvcc"))
        for responses in ([version, code, ""], [version, code.replace("sm_120", ""), arch],
                          ["release 13.0,", code, arch]):
            with patch.object(audit, "command", side_effect=responses), self.assertRaises(audit.AuditError):
                audit.check_toolkit(Path("fixture-nvcc"))

    def test_native_tool_failure_is_fatal(self):
        for platform in (LINUX, WINDOWS):
            tool = "dumpbin" if platform == WINDOWS else "readelf"
            wheel, binary = self.wheel(platform)
            failed = subprocess.CompletedProcess([tool], 3, stdout="", stderr="failed to read file")
            with patch.object(audit.subprocess, "run", return_value=failed):
                with self.assertRaisesRegex(audit.AuditError, f"{tool} exited 3"):
                    audit.check_native(wheel, platform, binary, self.root)

    def test_auditwheel_platform_must_be_compatible(self):
        wheel, binary = self.wheel()
        with patch.object(audit, "command", side_effect=["", 'following platform tag:\n"manylinux_2_34_x86_64"']):
            with self.assertRaisesRegex(audit.AuditError, "did not confirm"):
                audit.check_native(wheel, LINUX, binary, self.root)
        with patch.object(audit, "command", side_effect=["", 'following platform tag:\n"manylinux_2_17_x86_64"']):
            audit.check_native(wheel, LINUX, binary, self.root)

    def test_checks_fatbins_for_each_source(self):
        sources = self.root / "crates/kernels/src/cuda"
        (sources / "fast").mkdir(parents=True)
        (sources / "do\u200bmain.cu").touch()
        (sources / "fast/domain.cu").touch()
        out = self.root / "target/release/build/rustymetal-kernels-one/out"
        fatbins = out / "cuda-fatbins"
        fatbins.mkdir(parents=True)
        manifest = out / "cuda_embedded.rs"
        entries = []
        for domain, tier, prefix, payload in [
            (r"do\u{200b}main", "ExactT2", "t2", b"exact"),
            ("domain", "FastT1", "t1", b"fast"),
        ]:
            digest = hashlib.sha256(payload).hexdigest()
            name = f"{prefix}_{digest}.fatbin"
            (fatbins / name).write_bytes(payload)
            entries.append(
                f'    EmbeddedCudaDomain {{ name: "{domain}", tier: EmbeddedCudaTier::{tier}, '
                f'sha256_hex: "{digest}", bytes: include_bytes!("cuda-fatbins/{name}") }},\n'
            )
        manifest.write_text("".join(entries), encoding="utf-8")
        old_digest = hashlib.sha256(b"stale").hexdigest()
        (fatbins / f"t1_{old_digest}.fatbin").write_bytes(b"stale")
        with patch.object(audit, "ROOT", self.root):
            audit.check_fatbins(b"an exact and fast executable", self.root / "target")
            with self.assertRaisesRegex(audit.AuditError, "missing t1_"):
                audit.check_fatbins(b"an exact and stale executable", self.root / "target")
            (fatbins / name).write_bytes(b"changed")
            with self.assertRaisesRegex(audit.AuditError, "does not match manifest digest"):
                audit.check_fatbins(b"an exact and changed executable", self.root / "target")
            manifest.write_text(entries[0], encoding="utf-8")
            with self.assertRaisesRegex(audit.AuditError, "manifest is missing fatbins for FastT1/domain"):
                audit.check_fatbins(b"an exact and fast executable", self.root / "target")
            manifest.write_text(entries[0] * 2 + entries[1], encoding="utf-8")
            with self.assertRaisesRegex(audit.AuditError, "unexpected CUDA fatbin in manifest: t2_"):
                audit.check_fatbins(b"an exact and fast executable", self.root / "target")

    def test_prepare_publish_matches_tag_and_stages_three_sorted_hashes(self):
        artifacts = self.root / "artifacts"
        wheels = [self.wheel(platform, artifacts / name)[0] for platform, name in audit.PLATFORMS.items()]
        output = self.root / "dist"
        with self.assertRaisesRegex(audit.AuditError, "does not match workspace version"):
            audit.prepare_publish(artifacts, output, "v0.0.0", VERSION)
        self.assertFalse(output.exists())
        extra, _ = self.wheel(LINUX, artifacts / "unexpected-wheel")
        with self.assertRaisesRegex(audit.AuditError, "exactly three wheels"):
            audit.prepare_publish(artifacts, output, f"v{VERSION}", VERSION)
        extra.unlink()
        audit.prepare_publish(artifacts, output, f"v{VERSION}", VERSION)
        self.assertEqual({p.name for p in output.glob("*.whl")}, {p.name for p in wheels})
        self.assertEqual((output / "SHA256SUMS.txt").read_text().splitlines(), [
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
            for p in sorted(wheels, key=lambda path: path.name)
        ])


if __name__ == "__main__":
    unittest.main()
