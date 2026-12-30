# C11 ABI & Python `ctypes` Bindings (`crates/capi`)

`crates/capi` (`rustymetal-capi`) exposes `rustymetal`'s bit-exact Tier-2 (`GPU == CPU` 0-ULP) runtime to C, C++, and Python without adding a single external Rust crate or third-party Python wheel.

## Components

- **Shared / static library:** `librustymetal_capi.dylib` and `librustymetal_capi.a`, built via:
  ```sh
  cargo build --release -p rustymetal-capi
  ```
- **C11 / C++17 header:** `crates/capi/include/rustymetal.h`
- **Zero-dependency Python `ctypes` package:** `crates/capi/python/rustymetal/__init__.py` (pure Python 3 stdlib `ctypes`)

Metal execution and the release package target macOS on Apple silicon. On glibc Linux
(`x86_64` and `aarch64`) and Windows (`x86_64-pc-windows-msvc`), Cargo builds the CPU-only ABI
(`librustymetal_capi.so` / `rustymetal_capi.dll`) by default; `crates/capi` also forwards the opt-in
`cuda` Cargo feature (`--features cuda` -> `rustymetal/cuda`) for the Linux/Windows CUDA HAL scaffold
(CUDA compute kernels are not yet wired). The scanner container runs the C ABI library tests with the
Linux backend. [Developer setup](developing.md)

## macOS packaging and ABI version

`RX_CAPI_ABI_VERSION` is `1` (`crates/capi/src/lib.rs`, `#define RX_CAPI_ABI_VERSION 1u` in
`crates/capi/include/rustymetal.h`). `rx_abi_version()` returns that `uint32_t`. The Python package
exports `EXPECTED_ABI_VERSION` and `abi_version()`. Before it binds any other symbol,
`_verify_abi_version` raises `RuntimeError` when `rx_abi_version` is missing or returns anything
other than `1`.

On macOS, `crates/capi/build.rs` sets the cdylib install name to
`@rpath/librustymetal_capi.0.dylib` and passes `-Wl,-exported_symbols_list` built from every `rx_*(`
function declared in `include/rustymetal.h` (C comments stripped, identifiers sorted). Non-macOS
targets skip that link step. `crates/capi/rustymetal.pc.in` is the pkg-config template
(`Name: rustymetal`, `Libs: -lrustymetal_capi`, private Metal, Foundation, and Accelerate).
`scripts/sign-release.sh` fills `@PREFIX@` and `@VERSION@` and stages the archive described in
[RELEASING.md](RELEASING.md). (The PyPI `rustymetal` wheel in `pyproject.toml` uses `bindings = "bin"` and
ships only the `rustymetal` CLI executable, not `librustymetal_capi` or this `ctypes` package.)

Python library search order (`_default_lib_candidates`): `RUSTYMETAL_CAPI_LIB`, the package
directory, then `target/{release,debug}` and `deps` when the package path has a repo root
(`parents` longer than 3). On darwin arm64 / aarch64 it also looks in
`/opt/homebrew/opt/rustymetal/lib` and `/opt/homebrew/lib`. It does not search `/usr/local/lib`.

## FFI safety model

1. **Generation-safe opaque handles (`uint64_t`):** Rust objects (`Array`, `Tokenizer`, `LlamaModel`, `KvCache`, `BertModel`) never cross the FFI boundary as raw pointers. They reside in process-wide `Mutex<HashMap<u64, _>>` registries keyed by monotonically increasing non-zero `u64` IDs (`1, 2, ...`). Passing `0`, a forged ID, or an already-freed handle returns `RX_ERR_INVALID_HANDLE` (`6`) deterministically instead of causing use-after-free UB.
2. **No unwinding across `extern "C"`:** Every exported entry point wraps its body in `std::panic::catch_unwind` and returns an `rx_status_t` code (`RX_OK = 0`, `RX_ERR_INVALID_ARGUMENT = 1`, `RX_ERR_FORMAT = 2`, `RX_ERR_IO = 3`, `RX_ERR_UNSUPPORTED = 4`, `RX_ERR_INTERNAL = 5`, `RX_ERR_INVALID_HANDLE = 6`, `RX_ERR_BUDGET_EXCEEDED = 7`, raised by the weight-edit session when its forward budget is spent; mirrored in Python as `rustymetal.Status` matching `RustyMetalError.status`).
3. **Pointer checks and diagnostics.** Required typed output pointers must be non-null and aligned
   for their C type. Invalid pointers of either kind return `RX_ERR_INVALID_ARGUMENT`. A size
   query may pass a null buffer where the function documents it, with a valid length output
   pointer. Callers must supply live memory with the declared capacity. On a non-zero status,
   `rx_last_error()` returns a thread-local NUL-terminated UTF-8 message valid until the next
   `rx_*` call on the same thread.

## C11 quick start

Compile against `crates/capi/include/rustymetal.h` and link `-lrustymetal_capi`:

```c
#include "rustymetal.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const size_t shape[2] = {2, 2};
    rx_array_handle g1 = 0, g2 = 0;

    if (rx_array_from_f32(vals, 4, shape, 2, RX_DEVICE_GPU, &g1) != RX_OK) {
        fprintf(stderr, "error: %s\n", rx_last_error());
        return 1;
    }
    assert(rx_array_matmul(g1, g1, &g2) == RX_OK);

    float out[4] = {0};
    assert(rx_array_to_f32(g2, out, 4) == RX_OK);
    printf("[[%.1f, %.1f], [%.1f, %.1f]]\n", out[0], out[1], out[2], out[3]);

    rx_array_free(g1);
    rx_array_free(g2);
    return 0;
}
```

```sh
cc -std=c11 -Wall -Wextra -Werror -I crates/capi/include app.c \
  -L target/release -lrustymetal_capi -Wl,-rpath,"$PWD/target/release" -o app
```

## Python `ctypes` quick start

Point `PYTHONPATH` at `crates/capi/python` (override the library path with `RUSTYMETAL_CAPI_LIB` if `target/release` or `target/debug` is outside the repo tree). Import checks `rx_abi_version()` against `EXPECTED_ABI_VERSION` (`1`) before any other call:

```python
import rustymetal as rx

# 1. Lazy bit-exact Array ops (Device.GPU and Device.CPU produce identical IEEE-754 bits)
a = rx.Array.from_f32([1.5, -0.5, 2.0, 0.25, -1.0, 3.0], [2, 3], rx.Device.GPU)
b = rx.Array.from_f32([0.5, 1.0, -1.5, 2.0, 0.25, -0.75], [3, 2], rx.Device.GPU)
y = (a @ b).softmax(-1)
print(y.shape, y.to_list())

# 2. Causal LLM inference (Llama, Qwen, Mixtral, Phi-4, Gemma 4, ...) from GGUF or SafeTensors
tok = rx.Tokenizer.from_gguf("model.gguf")          # or rx.Tokenizer.from_file("tokenizer.json")
model = rx.LlamaModel.load_gguf("model.gguf", rx.Device.GPU)
prompt = tok.encode("What is the capital of France?", add_special_tokens=True)
out_ids = model.generate_greedy(prompt, max_new_tokens=32)
print(tok.decode(out_ids, skip_special_tokens=True))

# 3. BERT / nomic-bert embeddings with Matryoshka truncation & L2 normalization
emb_tok = rx.Tokenizer.from_gguf("nomic-embed-text-v1.5.Q8_0.gguf")
bert = rx.BertModel.load_gguf("nomic-embed-text-v1.5.Q8_0.gguf", rx.Device.GPU)
vec = bert.embed(
    emb_tok.encode("search_query: pure Rust Metal runtime", add_special_tokens=True),
    pooling=rx.Pooling.MEAN,
    truncate_dim=256,
    normalize=True,
)
print(vec.shape, vec.to_list()[:4])
```

## What the C API and Python package expose

Everything is in `crates/capi/include/rustymetal.h`, mirrored one to one by `crates/capi/python/rustymetal`:

| Object | C functions | Python |
|---|---|---|
| `Array` | `rx_array_from_f32` / `_from_u32`, `_eval`, `_ndim`, `_size`, `_dtype`, `_device`, `_shape`, `_astype`, `_to_device`, `_to_f32`, `_to_bits`, `_add`, `_mul`, `_matmul`, `_softmax`, `_rms_norm`, `_layer_norm`, `_swiglu`, `_free` | `Array` (`+`, `*`, `@`, `.softmax`, `.rms_norm`, `.layer_norm`, `Array.swiglu`, `.on`, `.to_list`, `.to_bits`) |
| `Tokenizer` | `rx_tokenizer_from_file` / `_from_json` / `_from_gguf`, `_vocab_size`, `_encode`, `_decode`, `_free` | `Tokenizer` |
| `LlamaModel` | `rx_model_load_safetensors(dir)` / `rx_model_load_gguf(path)`, `rx_model_vocab_size`, `rx_model_hidden_size`, `rx_model_forward`, `rx_model_generate_greedy`, `rx_sampler_params_default` + `rx_model_generate`, `rx_model_lora_load` / `_lora_detach` / `_has_lora`, `rx_model_set_exec_mode` / `rx_model_exec_mode`, `rx_inkling2_loop_depth_nlls`, `rx_model_free` | `LlamaModel.load_safetensors` / `.load_gguf`, `.forward`, `.generate_greedy`, `.generate` (`SamplerParams`), `.load_lora` / `.detach_lora` / `.has_lora`, `.exec_mode` (`ExecMode`), `.inkling2_loop_depth_nlls`, `.new_cache` |
| `KvCache` | `rx_cache_new(model)`, `rx_cache_len` (tokens cached), `rx_cache_free` | `KvCache` (`len(cache)`, `.close()`) |
| `BertModel` | `rx_bert_load_safetensors` / `_load_gguf`, `rx_bert_embedding_dim`, `rx_bert_forward`, `rx_bert_embed` (pooling, Matryoshka `truncate_dim`, `normalize`), `rx_bert_free` | `BertModel` |
| `WeightEditSession` | `rx_wsp_session_{new,free,save_state,load_state}`, `rx_wsp_forwards_remaining`, `rx_wsp_snapshot` / `_rollback` / `_commit`, `rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`, `rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`, `rx_wsp_seed_protected_direction`, `rx_wsp_scale_expert_scalar`, `rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`, `rx_wsp_edit_opts_default` | `WeightEditSession` (`forwards_remaining`, `snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`, `edits_json()`, `save_state()`, `load_state()`, `seed_protected_direction()`, `scale_expert_scalar()`); locate/apply targets are `WspTarget` and `WspExpertTarget` |
| version and last error | `rx_abi_version` (`RX_CAPI_ABI_VERSION = 1`), `rx_version`, `rx_last_error`, `rx_last_error_copy`, `rx_clear_error` | `rustymetal.abi_version()`, `rustymetal.version()`; `Status`, `RustyMetalError` reads `rx_last_error` |

Incremental decoding goes through a cache: create one with `rx_cache_new(model, &cache)` (Python
`model.new_cache()`), call `rx_model_forward(model, cache, tokens, n, last_only, &logits)` with the prompt
and then one token at a time; each call appends its tokens to the cache and returns the logits as an
`Array` handle (only the last position's row when `last_only`). `rx_model_generate_greedy` runs a whole
greedy generation on a fresh internal cache and returns token ids. Its output
capacity must be at least `max_new_tokens`, even if generation stops early.
[Greedy generation ABI](../crates/capi/src/models.rs)

### Sampled generation

`rx_model_generate(model, prompt, n, &params, out, capacity, &out_len)` runs the full reference-order
sampler chain (`docs/FP_CONTRACT_SAMPLING_EXT.md`) on a fresh internal cache. `rx_sampler_params_t`
mirrors `SamplerChainParams` field for field (temperature, `top_k`, `top_p`, `min_keep`, `min_p`,
`typical_p`, `top_n_sigma`, repeat / frequency / presence penalties with `repeat_last_n`, DRY
multiplier / base / allowed length / `dry_penalty_last_n` / sequence breakers, XTC probability /
threshold, Mirostat 0 or 2 with `tau` / `eta`), plus `seed`, `max_new_tokens` and stop token ids. The
tokens are exactly those of the Rust call

```rust
let mut state = SamplerState::new(&params, breakers, &prompt);
model.generate_with_sampler(&prompt, max_new_tokens, &stop, &params, &mut state, Key::new(seed), |_| {})
```

where `breakers` come from `dry_breakers_from_tokenizer(dry_tokenizer, dry_sequence_breakers)` when
`dry_tokenizer` is a tokenizer handle and DRY is active, and are empty (`DryBreakers::default()`)
otherwise. With the defaults (temperature 0) it equals `rx_model_generate_greedy`.

The struct is versioned by its leading `struct_size` field. Always initialise it with
`rx_sampler_params_default(&p, sizeof p)` before overriding fields. Both the initializer and
`rx_model_generate` require a size from 144 through 65,536 bytes, inclusive. Sizes outside this
range return `RX_ERR_INVALID_ARGUMENT`. The initializer writes the supplied size and zeroes the
bytes after the v1 layout. Generation returns `RX_ERR_INVALID_ARGUMENT` for a nonzero `reserved`
field or `RX_ERR_UNSUPPORTED` for a nonzero byte after the v1 layout. Later versions only append
fields whose zero value means "default".

Generation needs `capacity >= max_new_tokens`. For a size query, pass `out == NULL` and
`capacity == 0`. The query validates the sampler fields and the prompt and stop-token slices,
and resolves the model handle and any nonzero `dry_tokenizer` handle. It then returns
`max_new_tokens` in `out_len` without generating or tokenizing DRY sequence breakers.
[Sampled generation ABI](../crates/capi/src/generate.rs)

Python: `model.generate(prompt, max_new_tokens, rx.SamplerParams(temperature=0.8, top_k=40, seed=7),
stop_tokens=..., dry_tokenizer=tok, dry_sequence_breakers=[...])`.

### LoRA adapters

`rx_model_lora_load(model, path)` attaches an adapter to the model handle. A directory is a PEFT
adapter loaded with `LoraAdapter::load_into` (including `modules_to_save`). The directory loader
ignores `optimizer_state.safetensors` and `trainer_state.json` written by
[`lora-train`](FP_CONTRACT_LORA_RESUME.md). A file is a GGUF LoRA
loaded with `LoraAdapter::load_gguf` and `install_into`. Loading replaces any attached adapter, and
on error the model is unchanged. `rx_model_lora_detach(model, &was_attached)` is
`LoraAdapter::detach_from`: it restores the base weights, and later forwards are bit-for-bit the
base model's. `rx_model_has_lora` reports whether an adapter is attached. Python:
`model.load_lora(path)`, `model.detach_lora()`, `model.has_lora`.

A path to a single PEFT file (`adapter_model.safetensors`, `adapter_config.json`) is
`RX_ERR_INVALID_ARGUMENT` naming the two accepted kinds (PEFT directory, GGUF LoRA file).

**KV caches go stale.** Attaching or detaching an adapter (and changing the exec mode) changes what the
model computes, so a `KvCache` made earlier holds keys and values from the old weights. Every model
carries an epoch that these changes advance and every cache records the epoch it was created at;
`rx_model_forward` with an older cache returns `RX_ERR_INVALID_ARGUMENT` ("stale KV cache") and the
caller frees it and creates a new one with `rx_cache_new`. A cache used with a different model
handle also returns `RX_ERR_INVALID_ARGUMENT` before forward runs. Setting the same exec mode,
or detaching when nothing is attached, does not invalidate caches.

**Panics during an update.** If a LoRA load or exec-mode update panics (reported as `RX_ERR_INTERNAL`),
the model's lock is poisoned and its weights may be half-modified: every call except
`rx_model_lora_detach` and `rx_model_free` returns `RX_ERR_INTERNAL` ("model unusable"). A
successful `rx_model_lora_detach` restores the base weights (when an adapter is attached), clears the
poison and invalidates old caches. If the panic hit an adapter install after it began swapping
`modules_to_save` weights (`LlamaModel::install_in_progress`), they may be half-installed with nothing
recording which, so detach refuses ("model unrecoverable") and `rx_model_free` is the only way out.

### Weight-edit sessions (`WeightEditSession`, `rx_wsp_*`)

The weight-space patching session (`rustymetal::wsp::WeightEditSession`, header `rx_wsp_session_handle`,
`rx_wsp_edit_opts_t` with `struct_size` + `reserved == 0`, `rx_wsp_column_score_t`, `rx_wsp_head_score_t`)
is exposed for forward-only, gradient-free column/scalar edits: `rx_wsp_session_{new,free}`,
`rx_wsp_forwards_remaining`, `rx_wsp_{snapshot,rollback,commit}`,
`rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`,
`rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`,
`rx_wsp_seed_protected_direction`, `rx_wsp_scale_expert_scalar`,
`rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`. No gradient, backward, VJP or optimizer symbol
is exported. Each model supports one active session and returns `RX_ERR_UNSUPPORTED` for a
second session or concurrent LoRA load/detach. Forward calls enforce the budget before dispatch
(`RX_ERR_BUDGET_EXCEEDED`). `rx_wsp_session_free` attempts poison-safe rollback of open
`rx_wsp_snapshot` frames and retains edits applied outside a snapshot.

The model-slot KV-cache epoch advances after a successful apply, a successful rollback that
pops a frame, and on session free. If apply or rollback returns an error and changed
`LlamaModel::wsp_edit_epoch()`, the C ABI copies `LlamaModel::wsp_mutated()` to `wsp_dirty`
and advances the cache epoch before returning the error. Clean pre-write validation errors
leave both values unchanged. State load advances the cache epoch and sets `wsp_dirty` after
a successful nonempty replay or when failed replay leaves `LlamaModel::wsp_mutated()` true.
A successful restore after failed replay leaves the cache epoch unchanged.

`rx_model_forward` rejects caches from an older model-slot epoch with
`RX_ERR_INVALID_ARGUMENT` ("stale KV cache"). Free the stale cache and create a new one
with `rx_cache_new` before the next cached forward.

`rx_wsp_seed_protected_direction(handle, layer, target_kind, dir_f64, dir_len)` seeds a layer-level
protected FFN control direction (`dir_len == hidden_size`, finite non-zero `double`s; `target_kind`
must be `RX_WSP_TARGET_DENSE_MLP` = 1) via two-pass Modified Gram-Schmidt; it consumes 0 forward
budget, does not bump the KV-cache epoch, and inside an open snapshot frame `rx_wsp_rollback` /
`rx_wsp_session_free` unwind seeded directions in strict LIFO order. `rx_wsp_scale_expert_scalar(handle,
layer, expert, scale)` multiplies one Gemma 4 `router.per_expert_scale[expert]` entry in-place
(`scale == 1.0f` is a raw-bit no-op, uniform scaling across experts is refused), records pre-op raw
`u32` bits in any open snapshot frame and bumps the KV-cache epoch (0 forward budget consumed).
To persist a session, call `rx_wsp_session_save_state(session, path)` with zero open snapshots.
To restore it, call `rx_wsp_session_load_state(model, max_forwards, path, &session)` with an
unedited model matching the saved `W0Identity`, no active session, and `max_forwards >= 1`.
A full rollback to the unedited baseline followed by session close allows replay on the same
model handle. If edits remain applied after close, replay returns `RX_ERR_INVALID_ARGUMENT`.
Load restores the ordered edits and saved basis vectors and starts a new forward budget.
The Python methods are `session.save_state(path)` and
`rx.WeightEditSession.load_state(model, path, max_forwards=25)`.

Python: `with rx.WeightEditSession(model, max_forwards=25) as s:` exposes `forwards_remaining`,
`snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`,
`edits_json() -> dict`, `seed_protected_direction(layer, target, dir_f64)` and
`scale_expert_scalar(layer, expert, scale)`; `WspSession` aliases `WeightEditSession`.
Both `rx_wsp_session_new` and `rx_wsp_session_load_state` check WSP support and detach mapped
float WSP targets before constructing or restoring the session. To enable routed-expert column
projection and scaling on a live session, call `rx_wsp_set_allow_routed_experts(session, 1)`
(any nonzero value enables it) or `session.set_allow_routed_experts(True)` in Python. Pass
`0` or `False` to disable it. The setter checks the session handle, model lock poison state,
and model epoch. Routed-expert column apply calls without the opt-in return
`RX_ERR_UNSUPPORTED`. Session restoration always applies the default guard to saved
operations. Gemma 4 expert-scalar edits use the
scalar validation above.
Direct column edit calls accept attention output, dense MLP, and shared-expert targets.
On Gemma 4 PLE, residual-direction projection, protected-direction seeding, and
loading a session with saved directional bases return `RX_ERR_UNSUPPORTED`.
[WSP contract](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators)
The Qwen3.5 `LinearAttnOut` target is exposed by the Rust column edit API.
Full flag/ABI notes: [CLI_WSP.md](CLI_WSP.md).

### Inkling 2 loop-depth probe

`rx_inkling2_loop_depth_nlls(model, tokens, tokens_len, mask, mask_len, out_nlls, out_cap, &out_len)`
evaluates cacheless eval-only per-depth mean next-token NLLs across every loop depth `k = 1..num_passes`
in one shared-prelude pass (the decoder honors `rx_model_exec_mode`, while the output head always uses
exact chunked F32 projection; LoRA dropout is forced off and active LoRA adapters and in-place WSP edits
are respected). `tokens_len` must be at least `2`, and `mask` aligns to the `tokens_len - 1` next-token
targets (`tokens[i + 1]` predicted from hidden row `i`): pass `mask == NULL` and `mask_len == 0` to score
all positions, or a non-null `mask` of length `tokens_len - 1` with at least one non-zero byte. Both
`out_nlls` and `out_len` must be non-null with `out_cap >= num_passes` (no null-buffer size query);
invalid arguments return `RX_ERR_INVALID_ARGUMENT`, and non-Inkling2 or non-looped models return
`RX_ERR_UNSUPPORTED`. Python: `model.inkling2_loop_depth_nlls(tokens, mask=None) -> list[float]` maps any
truthy `bool | int` mask entry to `1`, starts with a 16-entry buffer and auto-retries once for
`16 < num_passes <= 1024`, and raises `RustyMetalError` with a `rustymetal.Status` code on failure.

### Execution mode

`rx_model_set_exec_mode(model, RX_EXEC_MODE_EXACT | RX_EXEC_MODE_FAST)` and `rx_model_exec_mode` set
and read `LlamaModel::exec_mode` for every later forward and generation on that handle. The default
stays `RX_EXEC_MODE_EXACT` (T2, GPU == CPU 0-ULP). `RX_EXEC_MODE_FAST` selects the T1 hardware
kernels on the GPU, which are not bit-exact against the CPU. Python: `model.exec_mode = rx.ExecMode.FAST`.

Models sit behind a read-write lock: forwards and generations on one handle may run concurrently,
while LoRA load / detach and the exec-mode switch wait for them and take exclusive access.

Not exposed: steering (the `rustymetal steer` / `abliterate` CLIs), KV-cache options (`KvCacheConfig`: window, quantised KV, chunked prefill),
sampled generation continuing a caller's cache, `GgufLoadOptions` (`--f32-residual`), multi-adapter
LoRA banks with per-adapter scales, batched BERT embedding (`embed_batch`), and training.
