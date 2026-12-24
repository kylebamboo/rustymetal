# Developing rustymetal

## Crates

- `crates/metal`: the Metal FFI boundary (one of only two FFI crates allowed `unsafe`, alongside
  `crates/capi`). It has a private Objective-C runtime module, plus safe RAII wrappers: device, queue,
  bounds-checked buffers (zero-copy included), runtime MSL compilation, pipelines, encoders, sysctl
  queries, and `host` (`swap_usage`, `self_vm_footprint` / `self_phys_footprint`, `pid_rusage`,
  `signal_term_verified`).
- `crates/reference`: the spec. `ops` (GPU-semantics f32 primitives), owned transcendentals, fixed-tree
  reductions, quantisation formats, random numbers, sorting.
- `crates/kernels`: MSL twins of the reference, a pipeline cache, contract probes, and the `fpcheck`
  and `spillcheck` binaries.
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

On glibc Linux x86_64 and aarch64, `crates/metal` supplies host buffers and platform I/O for
`Device::Cpu`. The virtual device reports `cpu-stub`. Command-buffer creation, shader function
lookup, and compute-pipeline creation return `Error::NoDevice`. The
[scanner Dockerfile](../.oss-scanner/Dockerfile) checks glibc layouts and constants, builds the
workspace, and runs the policy, reference, Metal wrapper and C ABI CPU checks.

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
- **Deterministic kernel selection (`T2` fixed; `T1` opt-in bounded tuning).** Under `ExecMode::Exact` (`T2`), kernel/fusion selection is a pure function of graph, shapes and source—never tuned, zero probes, zero caches—preserving `0-ULP` GPU == CPU. Under `ExecMode::Fast` (`T1`) and `serve` knobs, normal runs stay zero-probe and deterministic (`--no-tune-profile` reproduces static `T1`). Per-machine tuning is allowed **only** via explicit `rustymetal tune --model <path>` over a closed `make test`+`fpcheck`-covered space, keyed by `(chip_name, macos_build, rustymetal_git_sha, model_arch)` and gated by `A-B-A` 95% CI `>1.0`, `<=0.025`-nat divergence, shingle-loop, and wired-memory checks.

## Checks

```
make check          # clippy (all rules denied) + policy + full release test suite + targeted debug
                    # tests (`make test-debug`); the pre-commit hook (`make hooks`)
make mutants        # print the quantised matmul merge-step kill matrix (docs/MUTATION.md)
make all            # + whole workspace in the test profile (`make test-debug-full`), fpcheck --full,
                    # 2^32 sweeps, AddressSanitizer, leaks: run after macOS/Xcode updates
cargo run --release -p rustymetal-kernels --bin fpcheck -- --full   # FP contract check on this machine
cargo run --release -p rustymetal-kernels --bin spillcheck          # Audit T1 decode kernel register spills
cargo run --release -p rustymetal-kernels --bin spillcheck -- --include-gemm  # Include tiled GEMM
cargo test --release -- --ignored                        # real-model tests (set the env vars they name)
```

`spillcheck` exits 1 if reflection reports either register spill flag on any audited kernel.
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
