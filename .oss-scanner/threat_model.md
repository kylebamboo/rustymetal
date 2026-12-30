# RustyMetal Threat Model (OSS Scanner)

RustyMetal is a zero-dependency Rust + Apple Metal inference, fine-tuning, and model-serving
engine with a C11 / Python `ctypes` ABI. On Linux (`x86_64` and `aarch64` glibc) and Windows
(`x86_64-pc-windows-msvc`), `crates/metal` provides a host-backed CPU stub (plus feature-gated
CUDA Driver/NVRTC FFI) so parsers, tokenizers, HTTP serving, C ABI handle/memory guards,
and CPU execution run natively without a GPU.

## Trust Boundaries

1. **Untrusted model, checkpoint, media, and template artifacts** downloaded from third-party hubs
   or supplied by remote users (GGUF, Safetensors, multimodal projectors, images, audio, tokenizers,
   embedded Jinja2 chat templates, JSON Schema grammars, importance matrices, LoRA checkpoints,
   KV-cache snapshots, and WSP edit/patch files).
2. **`unsafe` FFI boundaries** confined strictly to `crates/capi/src/` (exported `extern "C"` ABI
   + `include/rustymetal.h` + Python `ctypes` wrappers) and `crates/metal/src/` (OS syscalls,
   Objective-C/Metal runtime calls, and feature-gated CUDA Driver/NVRTC FFI). Every other crate enforces `#![deny(unsafe_code)]`.
3. **Network and HTTP interfaces** exposed by `rustymetal serve`, the leaderboard web service, and
   outbound model-download / benchmark-sharing clients.

## In Scope (High / Critical Severity)

- **Untrusted model & artifact parsers** (memory corruption, panics/DoS, integer/allocation
  overflow, path traversal, symlink escape / TOCTOU):
  - `crates/rustymetal/src/gguf.rs`, `crates/rustymetal/src/gguf/**`, `crates/rustymetal/src/gguf_write/**`
  - `crates/rustymetal/src/safetensors.rs`, `crates/rustymetal/src/safetensors/**`, `crates/rustymetal/src/filemap.rs`
  - `crates/rustymetal/src/mmproj.rs`, `crates/rustymetal/src/imatrix.rs`
  - `crates/rustymetal/src/image/{png,inflate,jpeg*,gif,bmp}.rs`, `crates/rustymetal/src/image/webp/**`
  - `crates/reference/src/audio.rs`
  - `crates/rustymetal/src/json.rs`
  - `crates/rustymetal/src/tokenizer/**` (including `crates/rustymetal/src/tokenizer/jinja/**`)
  - `crates/rustymetal/src/grammar/**`
  - `crates/rustymetal/src/lora/checkpoint/**`
  - `crates/rustymetal/src/kvcache/persist.rs`, `crates/rustymetal/src/serve/{slot_store,disk_cache}.rs`
  - `crates/rustymetal/src/wsp/{report_replay,gguf_export,atomic_io}.rs`
- **`unsafe` FFI boundaries** (UB, invalid/unaligned pointer dereference, use-after-free, handle
  forgery, ABI mismatch, buffer over-read/over-write, memory/handle leaks on error paths):
  - `crates/capi/src/**`, `crates/capi/include/rustymetal.h`, `crates/capi/python/rustymetal/**`
  - `crates/metal/src/**`
- **Network / HTTP & outbound download inputs** (request smuggling, header/auth bypass, SSRF,
  path traversal, injection, unbounded request/response memory growth, PII leakage):
  - `crates/rustymetal/src/serve/**`
  - `site/leaderboard/lb_server.py`, `web/leaderboard.js`
  - `crates/rustymetal/src/bin/cli/{curl,bench_share,models}.rs`

## Out of Scope

- Local CLI flags and explicit operator-chosen filesystem paths, **except** `O_NOFOLLOW` symlink
  escape / TOCTOU invariants and atomic temp-file staging.
- Trusted model weights, floating-point / ULP numerical accuracy, and LLM prompt injection or
  generated text content.
- MSL shader arithmetic (`crates/kernels/src/msl/**/*.metal`) and GPU timing side-channels.
- Unauthenticated loopback `rustymetal serve` when `--api-key` is intentionally omitted by the
  operator.
- Test, policy, documentation, research, and benchmark trees:
  - `crates/*/tests/**`
  - `crates/policy/**`
  - `SWM/**`, `docs/**`, `scripts/**`, `benchmarks/**`
