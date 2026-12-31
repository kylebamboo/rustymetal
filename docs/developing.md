# Developing rustymetal

## Crates

- `crates/metal`: the GPU & OS FFI boundary (one of only two FFI crates allowed `unsafe`, alongside
  `crates/capi`). Supports macOS, glibc Linux (`x86_64` / `aarch64`), and Windows
  (`x86_64-pc-windows-msvc`). On macOS it has a private Objective-C runtime module plus safe RAII
  wrappers: device, queue, bounds-checked buffers (zero-copy included), runtime MSL compilation,
  pipelines, encoders, sysctl queries, and `host` (`swap_usage`, `self_vm_footprint` /
  `self_phys_footprint`, `pid_rusage`, `signal_term_verified`). Across platforms it exposes safe
  `metal::sys::fs` filesystem helpers (`open_nofollow`, positional `read_at`/`write_at`,
  `FileId`/`FileStamp`, `sync_dir`, `FileLock`), `metal::sys::scatter` (cross-OS zero-dep host
  scatter I/O: Linux `io_uring`, Windows IOCP, Darwin `F_NOCACHE`/`F_RDAHEAD` `preadv` pool, plus
  macOS `raise_nofile_soft_limit` clamped to `DARWIN_OPEN_MAX = 10_240`), and `metal::cuda` — the zero-dependency CUDA Driver
  API (`libcuda.so.1` / `nvcuda.dll`), NVRTC (`libnvrtc.so.{13,12}` / `nvrtc64_{130,120}_0.dll`), and optional lazy
  Linux `libcufile.so.0` GPUDirect Storage (`metal::cuda::gds`) FFI/HAL layer, `CaptureMode::ThreadLocal` stream graph
  capture/replay (`CaptureGuard`, `CudaGraph`, `CudaGraphExec`, `capture_state`, `PinnedHostSlab`,
  `RegisteredSlabTransfer`, `pinned_host_live_bytes`), `[SlotArg; 32]` parameter validator, and content-addressed
  `PtxCache` (`RXCU` v1) enabled on glibc Linux (`x86_64` / `aarch64`) and Windows (`x86_64-pc-windows-msvc`) via
  `--features cuda` (forwarded by `crates/kernels`, `crates/rustymetal`, and `crates/capi`).
- `crates/reference`: the spec. `ops` (GPU-semantics f32 primitives), owned transcendentals, fixed-tree
  reductions, quantisation formats, random numbers, sorting.
- `crates/kernels`: MSL twins of the reference, a pipeline cache, build-time CUDA fatbin embedding
  (`build.rs` / `cuda_embed` under `--features cuda` on Linux/Windows), contract probes, and the
  `fpcheck` and `spillcheck` binaries.
- `crates/policy`: source-level checks for the engineering rules (std only; `cargo test -p policy`).
  It also keeps the macOS GPU shader archive cache bounded (`gpu_cache`): every process that opens a
  Metal device makes macOS leave a ~7 MB `gpuarchiver-<hex>` folder under
  `$(getconf DARWIN_USER_CACHE_DIR)com.apple.gpuarchiver` and nothing removes them (test runs filled it to
  171 GB). `make lint` runs it as an explicit step (`cargo run -p policy --bin gpu_cache`; plain
  `cargo test -p policy` never deletes anything). Above a soft limit (20 GB; `RUSTYMETAL_GPU_CACHE_LIMIT_GB`
  overrides) it deletes `gpuarchiver-*` folders with no write anywhere in their tree in the last 60
  minutes, oldest first, down to half the limit, and fails only if a fresh measurement is still above twice
  the limit (entries it never deletes count toward the size; if they alone exceed half the soft limit it only aims
  for the hard limit). Folders it must leave alone (recent, unreadable or oversized trees) are counted in the failure message. Only real directories that are direct children of the cache folder are removed. Sizes are
  estimated (about 1.5 s scan, evenly sampled, scaled by folder count) and re-measured at checkpoints.
  `RUSTYMETAL_GPU_CACHE_DIR` points it at another folder, which must be named `com.apple.gpuarchiver` or be
  allowed with `RUSTYMETAL_GPU_CACHE_PRUNE=1` (never `/`, `$HOME` or anything shallower than 3 components).
  It passes silently off macOS.
- `crates/rustymetal`: the lazy `Array` graph, `eval` (with fusion and a plan cache), the buffer pool, the
  GPU (Metal) and CPU (`reference`) streams, autodiff, optimizers, `nn`/`LlamaModel`, `bert`/`BertModel`,
  `moe`, `lora`, GGUF and safetensors I/O, and the BPE / SPM-BPE / WordPiece tokenizers.
- `crates/capi`: zero-dependency C11 ABI (`librustymetal_capi` `cdylib`/`staticlib`, `include/rustymetal.h`,
  `RX_CAPI_ABI_VERSION = 1`, macOS install name `@rpath/librustymetal_capi.0.dylib`)
  and Python `ctypes` wrapper (`crates/capi/python/rustymetal`); see [capi.md](capi.md).

```rust
use rustymetal::{Array, Device};
let a = Array::from_slice(&data, &[1024, 256], Device::Gpu)?.t(); // non-contiguous view
let b = Array::from_slice(&bias, &[1024], Device::Gpu)?;          // broadcasts
let y = (&a + &b).exp().sum(-1);                                  // lazy graph
let gpu = y.to_vec()?;                                            // eval on the GPU
// the same graph built on Device::Cpu gives identical bits
```

## Linux CPU builds

On glibc Linux (`x86_64` and `aarch64`) and Windows (`x86_64-pc-windows-msvc`) with default features,
`crates/metal` supplies host buffers and platform I/O for `Device::Cpu` (`sys_linux` / `host_linux`
on Linux; zero-dep Win32 `win32_abi` / `sys_windows` / `sys_windows_fs` / `host_windows` on Windows,
honoring 4 KiB pages vs. 64 KiB `MapViewOfFile` allocation granularity, `ReOpenFile` positional I/O,
`SetConsoleCtrlHandler`, `WSAPoll`, `LockFileEx`, and `CreateFileW` `FILE_FLAG_OPEN_REPARSE_POINT` +
`FILE_TYPE_DISK` no-follow checks). The virtual device reports `cpu-stub`. Command-buffer creation,
shader function lookup, and compute-pipeline creation return `Error::NoDevice`. The
[scanner Dockerfile](../.oss-scanner/Dockerfile) checks glibc layouts and constants, builds the
workspace, and runs the policy, reference, Metal wrapper and C ABI CPU checks.

Enabling `--features cuda` on glibc Linux (`x86_64` / `aarch64`) or Windows (`x86_64-pc-windows-msvc`)
swaps `linux_stub` for `metal::cuda`, a HAL scaffold that loads the CUDA driver and NVRTC on demand.
The driver uses `libcuda.so.1` on Linux and loads `nvcuda.dll` with
`LOAD_LIBRARY_SEARCH_SYSTEM32` (`0x0800`) on Windows. NVRTC (`crates/metal/src/cuda/nvrtc.rs`) uses
the strict absolute `RUSTYMETAL_NVRTC_LIB` override if set (rejecting relative, NUL-containing,
symlink/reparse, or non-regular paths with `Error::InvalidArgument` and failing without fallback if
loading fails). Otherwise it checks `CUDA_PATH` (`<CUDA_PATH>/lib64` on Linux, `<CUDA_PATH>\bin` on
Windows), the installed CLI's Python package layouts (`<exe>/../{lib,lib64}/python3.<minor>/site-packages/nvidia/cuda_nvrtc/lib`
on Linux, up to 16 dirs highest minor first with `lib` before `lib64`; `<exe_dir>\nvidia\cuda_nvrtc\bin`
then `<exe_dir>\..\Lib\site-packages\nvidia\cuda_nvrtc\bin` on Windows), and fixed library names for
CUDA 13 then 12 (`libnvrtc.so.13`/`libnvrtc.so.12` on Linux; `nvrtc64_130_0.dll`/`nvrtc64_120_0.dll`
on Windows). Explicit candidates must be regular files with a non-reparse, non-symlink final
component. Windows normalizes `/` to `\` on non-verbatim paths and uses `0x0900` for explicit paths
and `0x1000` for library names. A missing driver reports `Error::NoDevice` and missing NVRTC reports
`Error::Unsupported`. On Linux and Windows, `pip install 'rustymetal[cuda-nvrtc]'` installs the
optional CUDA 12 NVRTC package for JIT.

When building `crates/kernels` (or downstream workspace crates) with `--features cuda` on Linux or
Windows, `crates/kernels/build.rs` (`cuda_embed`) locates `nvcc` (`NVCC` > `CUDA_PATH/bin` >
`CUDA_HOME/bin` > absolute `PATH` entries, clearing `NVCC_PREPEND_FLAGS` and `NVCC_APPEND_FLAGS`)
and compiles `crates/kernels/src/cuda/*.cu` (Exact T2) and `crates/kernels/src/cuda/fast/*.cu` (Fast
T1) for `compute_80` PTX plus `RUSTYMETAL_CUDA_ARCHS` (comma-separated `sm_<digits>`, default
`sm_80,sm_86,sm_89,sm_90,sm_120`) into content-addressed embedded fatbins
(`cuda_embed::EMBEDDED_CUDA_DOMAINS`). Missing `nvcc`
fails the `--features cuda` build unless `RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1` is set on a
non-release profile (`PROFILE=release` forbids it).

Compiled PTX/CUBIN entries are cached in a symlink-safe `PtxCache`
(`RUSTYMETAL_CUDA_CACHE_DIR`, else `$XDG_CACHE_HOME/rustymetal/cuda-cache` >
`$HOME/.cache/rustymetal/cuda-cache` > UID-scoped temp dir on Unix, or absolute
`%LOCALAPPDATA%\rustymetal\cuda-cache` / `%USERPROFILE%\AppData\Local\rustymetal\cuda-cache` on
Windows, returning `None` to skip implicit disk caching when unresolved on Windows), and generated
MSL kernel fusion is disabled in `rustymetal::eval` (`eval.rs`). Pure-Rust ABI layouts, `SlotTable`
validation, `NvrtcCompileOptions`, `cuda::nvrtc` resolution, module-image validation, Win32 ABI
layout assertions, `PtxCache` tests (and non-CUDA `crates/kernels` `cuda_embed` unit tests) compile
and run with no CUDA SDK installed. `CommandQueue::begin_capture(CaptureMode::ThreadLocal)` returns a
`!Send + !Sync` RAII `CaptureGuard` (`CaptureMode::{Global, Relaxed}` fail closed with
`Error::Unsupported`), and `CaptureGuard::end_capture` produces a `CudaGraph` sealing deduplicated
`GraphRetained` owners (`CudaGraph::instantiate` → `CudaGraphExec`, draining `last_launch_event` on
drop with `drain_or_leak` fallback); `metal::cuda::gds` adds optional lazy-loaded Linux
`libcufile.so.0` GPUDirect Storage with a warning-once disable latch and fallback to
`StagedPinnedRing`. Model-level `[B, 1]` CUDA graph decode replay (`rustymetal::eval::{cuda_graph,
decode_arena, graph_exec}`, `rustymetal::serve::graph_decode`) stays on the eager fallback path
until `cuda-s5a` lands its Fast T1 SCB CUDA kernels (`REQUIRED_CUDA_GRAPH_PIPELINES`) and static SCB
decode encoder (`cuda_static_scb_decode_encoder_available() == false`). CUDA T2 routes admitted
kernels through those embedded modules on SM80 and newer. Use
`fpcheck --cuda-image embedded|ptx-jit|nvrtc --full` to certify a route on native hardware. GPU
certification is tracked in the [FP contract](FP_CONTRACT.md#cuda-exact-scope-and-certification).

## Engineering rules

These are enforced mechanically, not just by convention: `[workspace.lints]` in `Cargo.toml`
(compiler and clippy) and `crates/policy`, which covers source checks clippy can't express:
path-only dependencies, `objc_msgSend` confined to one file, no Metal math-library calls in MSL,
and reference math only through `ops`.

- **Zero external crates**, including macros. Small local declarative macros are fine.
- **`unsafe` lives only at the two FFI boundaries (`crates/metal` and `crates/capi`)** (`unsafe_code = "deny"`
  everywhere else, enforced by `crates/policy`). Raw `objc_msgSend` is reinterpreted in one private module of
  `crates/metal`, and `crates/capi` exposes only generation-safe `u64` handles (never raw Rust pointers),
  catching panics at every `extern "C"` entry point. Every unsafe block has a `// SAFETY:` comment
  (`clippy::undocumented_unsafe_blocks`). Each `Send`/`Sync` impl is justified in the crate-level
  thread-safety audit.
- **OS portability boundary (`no_unix_os_imports_in_rustymetal_src`):** `crates/policy` bans
  non-test `std::os::unix` and `std::os::fd` imports across `crates/rustymetal/src/**`; OS
  filesystem and process primitives live in `crates/metal::sys` (`metal::sys::fs`, `metal::host`).
- **Errors are `Result`**, with no `unwrap`/`expect` in library code (`clippy::unwrap_used`, `expect_used`).
  Shader failures carry the Metal compiler log. Operator sugar (`&a + &b`) panics like std operators do;
  every op has a `try_*` form.
- **Reference arithmetic goes only through `reference::ops`.** Kernels mirror the same op sequence.
- **Architecture and numerical source checks.** [`gauge_lint`](../crates/policy/tests/gauge_lint/main.rs)
  requires an explicit reference to each specialized `LlamaModel` field in the WSP, imatrix, width-ridge,
  residual-tap, adapter, context-shift and excision gates. It checks that the GGUF LoRA RoPE
  un-permutation set exactly matches the `ARCH_NAMES` entries mapped to `Arch::Llama`. It also
  checks for host `exp` and `ln` calls in production WSP and abliteration code, residual-stream
  direction mining in the WSP examples, and the relative floor and ratio cap in both norm-rescaling paths.
- **Floating-point test comparisons** can use `reference::check` for max-error assertions. The
  comparison helpers check equal lengths, finite inputs and finite differences before taking a
  maximum. The policy hygiene tests flag unchecked float maximum reductions, silent early
  exits for missing test fixtures, and hard-coded home-directory paths in Rust source.
- **Explicit graph and devices:** `eval()` is explicit and devices are explicit, with no hidden
  default-device state.
- **CLI hygiene.** The `cli_hygiene` policy scans selected CLI parsers for flags
  missing from help, checks serve CLI mappings against router JSON, and caps
  duplicated offload/WSP parsing while guarding against new parallel knobs.
  [Policy test](../crates/policy/tests/cli_hygiene/main.rs)
- **Architecture dependencies** are checked by `cargo test -p policy`. Run `make arch-graph`
  to regenerate the [architecture graph](ARCHITECTURE_GRAPH.md) and `make arch-graph-check`
  to verify its freshness and reject stale ratchet entries. Imports from lower layers into
  HTTP serving (M7) or CLI binaries (M8) are hard violations. The M7 re-exports point to
  `gguf::SamplingArch`, `filemap::file_identity`, and `json::json_quote`, where lower-layer
  callers can access those shared helpers.
- **Gates:**
  - bit-exact tests for every kernel, with a mutation check showing each test catches a non-equivalent
    change (for the quantised matmul family's merge step, a kill matrix: [MUTATION.md](MUTATION.md));
  - leak tests on the eval path;
  - `fpcheck --full` for any FP or compiler-flag change;
  - AddressSanitizer on the host side.
- **New semantics go into [FP_CONTRACT.md](FP_CONTRACT.md) (the index, or the `docs/fp-contract/` / `docs/FP_CONTRACT_*.md` area file it links to) before code.**
- **Deterministic kernel selection.** `ExecMode::Exact` (T2) uses fixed schedules and
  bypasses the profile cache with zero disk I/O. Normal Fast startup resolves a matching
  unified per-checkpoint profile (`profiles/<fingerprint>.json`, falling back to legacy
  schema-v2 `tune_profile.json`) without running candidate measurements unless `--autotune`,
  `--recalibrate`, or `--kv-quant auto` triggers bounded calibration on miss.
  `--no-tune-profile` / `--no-autotune` selects static T1 thresholds with zero disk I/O and
  skips cached serving settings. Keep dispatch tests explicit about the selected tuple and
  boundary. Run [`rustymetal tune`](SERVE_TUNING.md#generating-a-tune-profile) explicitly
  to calibrate and cache a per-checkpoint Fast GPU profile (or pass legacy flags like
  `--out` to run the bounded A–B–A hill-climber).

## Checks

```
make check          # clippy (all rules denied) + policy + full release test suite + targeted debug
                    # tests (`make test-debug`); the pre-commit hook (`make hooks`)
make mutants        # print the quantised matmul merge-step kill matrix (docs/MUTATION.md)
make all            # + whole workspace in the test profile (`make test-debug-full`), fpcheck --full,
                    # 2^32 sweeps, AddressSanitizer, leaks: run after macOS/Xcode updates
cargo run --release -p rustymetal-kernels --bin fpcheck -- --full   # FP contract check on this machine
cargo run --release -p rustymetal-kernels --bin spillcheck                  # Audit T1 decode, t1_lora_moe, D=72 flash prefill, contiguous sealed decode/merge, and paged/contiguous dyadic TQ4 spills
cargo run --release -p rustymetal-kernels --bin spillcheck -- --include-gemm  # Include tiled GEMM
cargo run --release -p rustymetal-kernels --bin spillcheck -- --paged-sealed  # Audit only the 51 paged sealed/dyadic pipelines
cargo run --release -p rustymetal-kernels --bin spillcheck -- --ratchet crates/kernels/tests/fixtures/spillcheck
cargo test --release -- --ignored                        # real-model tests (set the env vars they name)
```

`spillcheck` exits 1 if reflection reports either register spill flag (`kernelRegisterSpill` or `kernelThreadInvariantRegisterSpill`) on any audited kernel, or if any audited MLA dyadic, paged sealed/dyadic, or contiguous dyadic TQ4 pipeline exceeds `16 KiB` static threadgroup memory. The MLA audit covers 17 `t1_mla_dyadic_*` and three `t1_mla_page_moments_*` pipelines.

`make test`, including the release phase of `make check` and Gate #1, runs the default inventory
through the spill ratchet once on Apple silicon. The ratchet checks both spill bits against the
fixture for the exact GPU, macOS build, and capability tuple. The fixture lists pipelines with
nonzero spill bits. An audited name absent from the fixture is expected to have both bits clear. It also applies the existing
16,384-byte static threadgroup memory ceiling to the MLA dyadic and page-moments, paged
sealed/dyadic, and contiguous dyadic TQ4 families. A new bit, a cleared baseline bit, or a
removed pipeline with recorded spill bits fails the check. Verify intended baseline edits with two matching raw
captures under the GPU lock with `RUSTYMETAL_NO_PIPELINE_CACHE=1` and record their provenance in
the fixture. The debug suite skips the full scan.

An unbaselined profile returns 77 and skips the local integration test. Set
`RUSTMLX_SPILL_RATCHET_REQUIRED=1` to require a baseline. Gate #1 sets it through `make test`.

## Architecture capabilities

`LlamaModel::arch_id()` identifies the loaded decoder. `arch_caps()` starts from
`ArchId::base_caps()` and refines the KV, FFN, depth, speculation, and surgery axes
using the loaded model's configuration. For example, Gemma 4 with PLE or KV sharing
requires a single serving slot, and Qwen4 with flash attention falls back to per-slot
decode. Kimi-Linear shares `ArchId::Glm5` with the GLM-5 decoder.

[Capability types](../crates/rustymetal/src/nn/arch.rs) ·
[Instance dispatch](../crates/rustymetal/src/nn/arch_dispatch.rs)
Its decode list has 728 entries, or 726 without simdgroup BF16 support. The list includes
36 dense Q4_0 and 12 MoE Q4_0 pipelines.

`make test-debug` (the `metal`, `kernels` and `reference` crates plus five core `rustymetal` test
files, with debug assertions and overflow checks) and `make test-debug-full` (`cargo test
--workspace`) exist because the reference must give the same bits in every build profile. Release alone hid an LLVM fold that dropped the NaN
canonicalisation after `sqrt` (see `reference::ops::sqrt`) and a shift overflow in GGUF dequantisation.

Real-model tests are `#[ignore]` and read model paths from environment variables
(`RUSTYMETAL_MODEL_DIR`, `RUSTYMETAL_GGUF`, `RUSTYMETAL_MOE_DIR`, ...). Dev-only Python oracles (`scripts/`)
run in throwaway virtual environments and are never dependencies.

## Benchmarks

`examples/bench_decode.rs` (`--trace` lists one token's dispatches in order), `bench_prefill.rs`
(`--profile` for GPU time per kernel class, `--trace` for the costliest dispatches by shape),
`bench_gguf.rs`, `bench_gguf_mm.rs` (prefill-shaped fused GGUF and dense GEMMs: GPU time and TFLOP/s per weight shape), `bench_moe_mm.rs` (bucketed MoE prefill GEMM), `bench_gdr.rs` (the Gated DeltaNet scan), `bench_matmul.rs`, `bench_matvec.rs` (decode-shaped dense matmuls), `device_info.rs` (GPU limits and the buffer-pool cap), and
`qmm_quality.rs` (accuracy of the quantised matmul definition against f64 on real MLX layers).

### Multimodal embedding benchmark

```sh
cargo run --release --example bench_omni_embed -- \
  model.gguf --mmproj projector.gguf --track all --no-log
```

With an attached vision or audio projector the default is all four tracks. Otherwise
the default is Track 1 (text). Track 2 times a 224×224 image and full ordered
sequences of 8 and 16 synthetic 112×112 frames. Track 3 checks the three-frame
projector concatenation against independent image encodes, and Exact mode
fails on any bit difference. Track 4 reports image and video retrieval
separately, including Recall@1, shuffled recall, diagonal margins, and the
effect of omitting media. Its optional `--f16-baseline` accepts complete
`queries` and `candidates` maps keyed by fixture ID, or `fixture_ids` with both
`image_recall_at_1` and `video_recall_at_1` in `[0, 1]`. Both formats require every
evaluated fixture.

With an audio projector, Track 2 times end-to-end embedding for 10- and 30-second
WAV clips. Track 3 checks repeated-run parity separately for precomputed mel and
full WAV inputs (`track3-aud-mel-0` and `track3-aud-wav-0`).
`--reference-embeddings` requires all Track 3 IDs for the attached modalities.
Track 4 reports audio retrieval. The audio F16 report form uses `fixture_ids` and `audio_recall_at_1` in `[0, 1]`.
A vector baseline must cover every evaluated audio fixture.

Records append to `benchmarks/embeddings-history.jsonl` unless `--log PATH` or
`--no-log` is supplied. The example's `[T2]` prefix identifies benchmark
Track 2. Read the record's `mode` field for execution mode.
[Benchmark source](../crates/rustymetal/examples/bench_omni_embed/main.rs) ·
[Baseline reader](../crates/rustymetal/examples/bench_omni_embed/fixtures.rs)

### Multi-model router contention benchmark

`scripts/bench_router_contention.py` (Python 3 stdlib only, like `scripts/bench_matrix.py`; unit
tests `python3 -m unittest scripts.test_bench_router_contention`) drives one `rustymetal serve`
router process with a small model and a large model and, for every large-model `prefill_chunk` in
`256, 512, 1024, 2048` (3 repeats each), measures solo small-model decode tok/s, uncontended
large-model 4k TTFT, and contended small-model decode + large-model 4k TTFT with every decode
inter-token stall `> 50 ms` in chronological order. Results are a structured JSON file
(`--out`, default `bench-router-contention.json`; schema `rustymetal-router-contention-v1`) with
commit, CPU, memory, macOS and the binary stamp.

```sh
python3 scripts/bench_router_contention.py                     # default small qwen3-8b, large qwen4
# --small-model / --large-model take a known name (qwen3-8b, qwen4, glm47-flash, mistral-small4,
# looked up under ~/models) or a path; --chunks / --repeats / --tokens / --prompt-tokens override defaults
python3 scripts/bench_router_contention.py --large-model PATH --chunks 256,512 --out out.json
```

Guards: a dirty git tree is refused (`refusing to benchmark dirty working tree`, exit 2;
`--allow-dirty` permits a dev run and builds into `target/bench-router-contention/<head>-dirty`);
the binary is verified against the checked-out `HEAD` (`--bin PATH` must carry a
`<path>.commit` / `<target>/rustymetal-commit` stamp or a commit-tagged path; without `--bin` the
script builds into `target/bench-router-contention/<commit>` and reuses that build; a shared
`target/release` binary is refused); and the machine must be idle (no other `rustymetal` /
`llama-server` process, 1-min load average at most `BENCH_MAX_LOAD_AVG`, default `4.0`;
`--skip-idle-check` overrides). Missing model paths and invalid option values (a non-numeric
value, an empty or non-positive `--chunks`, non-positive `--repeats` / `--tokens` /
`--prompt-tokens`, non-finite or non-positive `--threshold-ms` / `--timeout`, unknown options) exit
non-zero (1) before any build. Options: `--small-model`, `--large-model`, `--chunks`, `--repeats`,
`--tokens`, `--prompt-tokens`, `--threshold-ms`, `--timeout`.
