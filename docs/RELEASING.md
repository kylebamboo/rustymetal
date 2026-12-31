# Releasing

Checklist for cutting a rustymetal release. The gate is a local run on Apple silicon (hosted macOS runners have no
Metal). Never push a tag you have not built and tested from a fresh clone. Neither `scripts/sign-release.sh` (local
macOS archive packaging) nor `.github/workflows/pypi.yml` (GitHub Actions PyPI wheel build and publish) runs this
checklist.

## Version rule

Pre-1.0 semver. Patch (`0.4.x`): fixes only. Minor (`0.x.0`): new features, and any change to a flag, a default,
a file format or the Rust API; list breaking changes under "Breaking changes" in [CHANGELOG.md](../CHANGELOG.md).
The C ABI (`crates/capi/include/rustymetal.h`) only gains symbols within a minor line.

The version lives in several places; bump them in one commit (`release: vX.Y.Z`):

- `Cargo.toml` (`[workspace.package] version`) and the `version = "..."` of the path dependencies in
  `crates/{capi,kernels,rustymetal}/Cargo.toml`
- `Cargo.lock` (`cargo update --workspace` or a build rewrites it; commit it — `pyproject.toml` builds with
  `locked = true`)
- nothing else: `pyproject.toml` reads `version`, `description`, `readme`, and `license` dynamically from
  `crates/rustymetal/Cargo.toml`, and the C ABI `rx_version`, its tests and the `rustymetal_version` field of
  `/api/version` read `CARGO_PKG_VERSION` (the `version` field is a fixed Ollama-compatible string)
- not `rust-version`: it is a feature-driven floor (1.88, let-chains) and moves only when the code starts using a newer
  Rust feature; the tested toolchain is stated in the docs, not in the manifest

Find any leftover with `git grep -n 'OLD.VERSION' -- ':!docs/fp-baselines'`. `OLLAMA_COMPAT_VERSION` (`0.3.1`) in
`crates/rustymetal/src/serve/ollama.rs` is the Ollama version the shim reports and is intentionally not bumped; ignore it
in that grep.

## Must be green

1. `make check` on the release commit (lint with clippy `-D warnings`, policy tests including size caps and the
   GPU shader-cache pruner, the full release suite, the debug/overflow subset; about 4 minutes on an M3 Ultra).
   Run it twice on a quiet machine. Known timing-sensitive tests: `encoder_server_bounds_connections`, and once
   `moe_expert_lora_training_dropout_peft_and_gguf_bit_exact` (GPU != CPU under heavy load). A single failure that
   passes on rerun is noted in the release notes, never skipped with `--no-verify`.
2. `make fpcheck` (after any macOS or Xcode update use `make fpcheck-full`) with zero mismatches.
3. `make test-real` (`cargo test --workspace --release -q -- --ignored`): optional, needs the model files named by the
   `RUSTYMETAL_*` variables in the tests (for example `RUSTYMETAL_QWEN4_GGUF`, `RUSTYMETAL_QWEN_MMPROJ`,
   `RUSTYMETAL_GEMMA_MMPROJ`, `RUSTYMETAL_SMALL4_GGUF`; see `git grep -h 'RUSTYMETAL_' crates/*/tests`). Run the ones for the
   models the notes claim. Files over 10 GB: take the memory lock first if other agents share the machine.
4. A fresh-clone check: `git clone` the release commit into an empty directory, follow "Try it in 5 minutes" in the
   [README](../README.md) verbatim (build, `generate`, `serve` plus a curl chat completion, streaming, a tool call),
   and confirm every relative link in README.md and docs resolves.
5. README, CLI_REFERENCE.md and SERVE_REFERENCE.md agree with `rustymetal <cmd> --help` for any flag that changed.
6. Toolchain: rustymetal tracks the latest stable Rust (tested on 1.100.1 for this release). Install it next to the default
   (`rustup toolchain install 1.100.1`), run `make check` and the README build with `RUSTUP_TOOLCHAIN=1.100.1` and your own
   `CARGO_TARGET_DIR`, and fix new lints so the code still builds on the session's older toolchain. `rust-version` in
   `Cargo.toml` is only the floor (1.88, let-chains); the bump commit leaves it alone, and the tested version goes in the
   release notes.
7. Privacy scan of the tree (each command must print nothing, or only items you accept):

   ```sh
   git grep -nIE 'hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}'        # tokens
   git grep -nIE '/(Users|home)/[A-Za-z0-9._-]+/'                                                         # home paths
   git grep -nIE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' | grep -v 'noreply'                     # e-mail addresses
   ```

   Also read `docs/FIXTURES.md` for third-party items.

## Cut the release

```sh
git switch main && git pull --ff-only          # main must contain everything on origin/main
# bump the version (see above), update CHANGELOG.md: rename [Unreleased] to [X.Y.Z] - DATE
make check
git commit -am "release: vX.Y.Z"
git tag -a vX.Y.Z -m "rustymetal X.Y.Z"           # annotated; tag only the commit that passed make check
git push origin main && git push origin vX.Y.Z # the only step that publishes (also triggers PyPI wheel CI)
```

Pushing a `v*` tag triggers [`.github/workflows/pypi.yml`](../.github/workflows/pypi.yml): on `v0.5.*` tags it builds,
verifies with `scripts/pypi_wheel_audit.py`, and publishes only the macOS `arm64` (`macosx_14_0_arm64`) CLI wheel
(skipping `linux-cuda` and `windows-cuda`); on other `v*` tags it also builds and publishes the Linux `x86_64`
(`manylinux_2_28_x86_64`, `--features cuda`) and Windows `x86_64` (`win_amd64`, `--features cuda`) CLI wheels via PyPI
OIDC Trusted Publishing.

Release notes: copy the matching section of CHANGELOG.md into the GitHub release (`gh release create vX.Y.Z
--notes-file ...`); add the Verification section and the Known issues.

## Package the macOS archive

`scripts/sign-release.sh` is Darwin-only (exit 2 on any other `uname`). With no `--identity` and no
`CODESIGN_IDENTITY` / `APPLE_SIGNING_IDENTITY` it dry-runs: it still builds (unless `--skip-build`), stages,
checks the install name and the export list, runs `codesign --verify --deep --strict` on the staged
binaries, and writes the archives. Developer ID signing (`codesign --force --options runtime
--timestamp --sign`) and `notarytool` run only when an identity is set and `--dry-run` was not
passed. The script never embeds keys.

| Flag | Default | Meaning |
|---|---|---|
| `--identity` | `CODESIGN_IDENTITY` or `APPLE_SIGNING_IDENTITY` | Developer ID Application identity. Empty means dry-run. |
| `--notary-profile` | `NOTARY_PROFILE` | Keychain profile for `xcrun notarytool submit`. Used only outside dry-run. |
| `--version` | workspace `version` in `Cargo.toml` | Archive name and the pkg-config `Version`. |
| `--out-dir` | `<repo>/dist` | Where the archives and checksum file are written. |
| `--prefix` | `/opt/homebrew/opt/rustymetal` | `@PREFIX@` in `crates/capi/rustymetal.pc.in`. |
| `--target-dir` | `$CARGO_TARGET_DIR` or `<repo>/target` | Cargo target directory. |
| `--skip-build` | off | Reuse `release/rustymetal` and `release/librustymetal_capi.dylib`. |
| `--dry-run` | on when no identity is set | Skip Developer ID signing and notarization. |

It builds `cargo build --release -p rustymetal --bin rustymetal` and `-p rustymetal-capi --lib`, then stages
`rustymetal-<version>-darwin-arm64/`:

- `bin/rustymetal`
- `lib/librustymetal_capi.0.dylib`, whose Mach-O install name must be `@rpath/librustymetal_capi.0.dylib`, plus the symlink `librustymetal_capi.dylib`
- `include/rustymetal.h`
- `lib/pkgconfig/rustymetal.pc` (`@PREFIX@` and `@VERSION@` filled in)

`otool -L` refuses a load command under `/Users/` or `/usr/local/` on either binary. `nm -gU` on the versioned
dylib must list only `_rx_*` symbols and must include `_rx_abi_version`. Outputs, next to each other in
`--out-dir`, are `rustymetal-<version>-darwin-arm64.tar.gz`, `.zip` (`ditto -c -k --keepParent`), and `.sha256`
(`shasum -a 256` of both archives). Notarization is `xcrun notarytool submit <zip> --keychain-profile <name> --wait`.

## PyPI binary wheel (GitHub Actions)

[`pyproject.toml`](../pyproject.toml) packages the stripped `rustymetal` CLI binary as a Python wheel via `maturin`
(`maturin>=1.7,<2.0`, `bindings = "bin"`, `manifest-path = "crates/rustymetal/Cargo.toml"`,
`targets = [{ name = "rustymetal", kind = "bin" }]`, `strip = true`, `locked = true`, `requires-python = ">=3.9"`,
`dependencies = []`). Metadata (`version`, `description`, `readme`, `license`) is read dynamically from
`crates/rustymetal/Cargo.toml`. Optional extra `cuda-nvrtc` declares
`nvidia-cuda-nvrtc-cu12>=12.4,<13; sys_platform == 'linux' or sys_platform == 'win32'` for Linux/Windows NVRTC JIT.
The wheel ships only the `rustymetal` CLI executable (usable via `uvx rustymetal`, `uv tool install rustymetal`, or
`pip install rustymetal`); it does not include `librustymetal_capi` or the `crates/capi/python/rustymetal` `ctypes`
bindings.

[`.github/workflows/pypi.yml`](../.github/workflows/pypi.yml) (`Publish to PyPI`) runs on `push` for `v*` tags and on
manual `workflow_dispatch`:

1. **`macos-metal` (`macos-15`)**: installs stable Rust for `aarch64-apple-darwin`, runs `PyO3/maturin-action@v1` with
   `MACOSX_DEPLOYMENT_TARGET=14.0`, `--release --out dist --compatibility pypi`, and `sccache: "true"`, and uploads
   `dist/*.whl` as the `wheels-macos-arm64` artifact.
2. **`linux-cuda` (`ubuntu-latest`, `needs: [macos-metal]`, `if: github.event_name == 'workflow_dispatch' || !startsWith(github.ref, 'refs/tags/v0.5.')`, container `nvidia/cuda:12.8.0-devel-rockylinux8`)**:
   skipped on `v0.5.*` release tags; otherwise installs native build tools, stable Rust, `maturin>=1.7,<2.0`, and `auditwheel`; runs
   `scripts/pypi_wheel_audit.py toolkit /usr/local/cuda/bin/nvcc`, `python3.11 -B -m unittest scripts.test_pypi_wheel_audit`,
   and `cargo test --release -p rustymetal-metal --features cuda --lib cuda::nvrtc`; builds
   `maturin build --release --features cuda --out dist --compatibility manylinux_2_28` with
   `CARGO_TARGET_DIR=target/pypi-wheel` and `CARGO_PROFILE_RELEASE_DEBUG=0`; runs
   `scripts/pypi_wheel_audit.py wheel dist manylinux_2_28_x86_64 --native-target-dir "$CARGO_TARGET_DIR"` (verifying
   ZIP/`METADATA`/`WHEEL`/`RECORD`, `< 100 MiB` wheel cap, `readelf -d` / `auditwheel show` compatibility and banned
   CUDA shared-library links, embedded fatbins when `.cu` sources exist, and an isolated-venv `--version` /
   `device-info` smoke test; on `workflow_dispatch`, also downloads and audits `wheels-macos-arm64`); and uploads
   `dist/*.whl` as `wheels-linux-cuda`.
3. **`windows-cuda` (`windows-latest`, `if: github.event_name == 'workflow_dispatch' || !startsWith(github.ref, 'refs/tags/v0.5.')`)**:
   skipped on `v0.5.*` release tags; otherwise installs stable Rust (`x86_64-pc-windows-msvc`), Python 3.11, and
   `maturin>=1.7,<2.0`; downloads and SHA-256-verifies `cuda_12.8.0_571.96_windows.exe` to extract `nvcc.exe` and
   `cudart` headers; activates the VS 2022 MSVC 14.44 toolset (`vcvarsall.bat x64 -vcvars_ver=14.44`); runs
   `scripts/pypi_wheel_audit.py toolkit`, `cuda::nvrtc`, and the Windows `dynlib` unit test; builds
   `maturin build --release --features cuda --out dist --compatibility pypi --target x86_64-pc-windows-msvc`; audits
   `dist` via `scripts/pypi_wheel_audit.py wheel dist win_amd64 --native-target-dir "%CARGO_TARGET_DIR%"` (`dumpbin /dependents`,
   fatbins, isolated-venv smoke test); and uploads `dist/*.whl` as `wheels-windows-cuda`.
4. **`publish` (`ubuntu-latest`, `needs: [macos-metal, linux-cuda, windows-cuda]`)**: runs on non-cancelled `push` of
   `refs/tags/v*` when `macos-metal` succeeds and either (`refs/tags/v0.5.*` with both `linux-cuda` and `windows-cuda`
   `skipped`) or (non-`v0.5.*` tags with both `linux-cuda` and `windows-cuda` `success`). Checks out the tagged source,
   downloads `wheels-*` into `artifacts`, runs
   `python scripts/pypi_wheel_audit.py prepare-publish artifacts dist "$GITHUB_REF_NAME"` (`expected_platforms_for_tag`
   verifies tag-to-version equality, requires only `macosx_14_0_arm64` on `v0.5.*` tags or all three named wheels on
   other `v*` tags, rejects any unexpected `*.whl` in `artifacts`, runs wheel integrity checks, and writes
   `dist/SHA256SUMS.txt`), uploads `dist/SHA256SUMS.txt`
   as `wheel-checksums`, installs `uv`, and runs `uv publish dist/*.whl` in GitHub Actions `environment: pypi` with
   `permissions: contents: read, id-token: write` (OIDC Trusted Publishing).

Triggering the workflow manually via `workflow_dispatch` builds, audits, and uploads all three wheel artifacts without
running the `publish` job.

## Rollback

- Before the push: `git tag -d vX.Y.Z` and `git reset --hard HEAD~1` (or amend the release commit).
- After the push: do not rewrite `main` or move a published tag. PyPI does not allow re-uploading the same version once
  `.github/workflows/pypi.yml` publishes it; fix forward with `X.Y.(Z+1)`, yank the bad version on PyPI if needed, and
  say in the notes which version is bad. A bad GitHub release can be edited or marked pre-release with `gh release edit`.
- Delete a mistaken tag on the remote only if nobody can have fetched it (minutes, not days):
  `git push origin :refs/tags/vX.Y.Z`.
