/*
 * rustymetal C ABI header (C11 / C++17 compatible, zero external dependencies).
 *
 * Handle design:
 * - Every opaque object (`rx_array_handle`, `rx_tokenizer_handle`, `rx_model_handle`,
 *   `rx_cache_handle`, `rx_bert_handle`) is a non-zero 64-bit generation-checked integer handle
 *   (`uint64_t`, `0` = invalid/null handle) backed by a thread-safe Rust registry.
 * - Passing `0`, an unknown handle, or an already-freed handle never causes undefined behaviour:
 *   it returns an `rx_status_t` error code and populates the thread-local `rx_last_error()` string.
 * - Panics cannot cross the FFI boundary (`catch_unwind` converts any panic to `RX_ERR_INTERNAL`).
 */
#ifndef RUSTYMETAL_H
#define RUSTYMETAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t rx_array_handle;
typedef uint64_t rx_tokenizer_handle;
typedef uint64_t rx_model_handle;
typedef uint64_t rx_cache_handle;
typedef uint64_t rx_bert_handle;
typedef uint64_t rx_wsp_session_handle;

typedef enum rx_status_t {
    RX_OK = 0,
    RX_ERR_INVALID_ARGUMENT = 1,
    RX_ERR_FORMAT = 2,
    RX_ERR_IO = 3,
    RX_ERR_UNSUPPORTED = 4,
    RX_ERR_INTERNAL = 5,
    RX_ERR_INVALID_HANDLE = 6,
    RX_ERR_BUDGET_EXCEEDED = 7
} rx_status_t;

typedef enum rx_device_t {
    RX_DEVICE_GPU = 0,
    RX_DEVICE_CPU = 1
} rx_device_t;

typedef enum rx_dtype_t {
    RX_DTYPE_F32 = 0,
    RX_DTYPE_F16 = 1,
    RX_DTYPE_BF16 = 2,
    RX_DTYPE_U32 = 3
} rx_dtype_t;

typedef enum rx_exec_mode_t {
    RX_EXEC_MODE_EXACT = 0, /* Tier T2: pure-FMA fixed-order kernels, GPU == CPU 0-ULP (default) */
    RX_EXEC_MODE_FAST = 1   /* Tier T1: hardware simdgroup_matrix matmuls, faster, not bit-exact */
} rx_exec_mode_t;

/*
 * Sampler-chain parameters for `rx_model_generate` (mirrors `rustymetal::random::SamplerChainParams`;
 * docs/FP_CONTRACT_SAMPLING_EXT.md). Versioned by `struct_size`: always initialise with
 * `rx_sampler_params_default(&p, sizeof p)`, then override fields. The library refuses a
 * `struct_size` below the v1 size (144 bytes) and requires bytes past the fields it knows to be zero,
 * so a later header may append fields (whose zero value means "default") without breaking callers.
 */
typedef struct rx_sampler_params_t {
    uint32_t struct_size;          /* sizeof(rx_sampler_params_t) of the caller's header */
    uint32_t mirostat;             /* 0 = off, 2 = Mirostat v2 (1 is rejected) */
    uint64_t seed;                 /* Philox key = Key::new(seed); step s uses key.fold_in(s) */
    uint64_t max_new_tokens;
    const uint32_t *stop_tokens;   /* generation stops after emitting one of these (may be NULL if stop_len == 0) */
    uint64_t stop_len;
    rx_tokenizer_handle dry_tokenizer; /* 0 = none: DRY then runs without sequence breakers */
    const char *const *dry_sequence_breakers; /* NUL-terminated UTF-8; NULL with len 0 = default {"\n", ":", "\"", "*"} */
    uint64_t dry_sequence_breakers_len;
    float temperature;             /* 0 = greedy */
    uint32_t top_k;                /* 0 = off */
    float top_p;
    uint32_t min_keep;
    int32_t repeat_last_n;
    float repeat_penalty;
    float frequency_penalty;
    float presence_penalty;
    float dry_multiplier;          /* 0 = DRY off */
    float dry_base;
    uint32_t dry_allowed_length;
    int32_t dry_penalty_last_n;
    float top_n_sigma;             /* <= 0 = off */
    float typical_p;
    float min_p;
    float xtc_probability;
    float xtc_threshold;
    float mirostat_tau;
    float mirostat_eta;
    uint32_t reserved;             /* must be 0 */
} rx_sampler_params_t;

typedef enum rx_pooling_t {
    RX_POOLING_DEFAULT = -1,
    RX_POOLING_NONE = 0,
    RX_POOLING_MEAN = 1,
    RX_POOLING_CLS = 2,
    RX_POOLING_LAST = 3
} rx_pooling_t;

#define RX_CAPI_ABI_VERSION 1u

/* Version & thread-local diagnostics */
uint32_t rx_abi_version(void);
const char *rx_version(void);
/* The calling thread's last error message (NUL-terminated UTF-8; "" if none). The pointer is
 * owned by the library and valid only until the next `rx_*` call on this thread (a later error or
 * `rx_clear_error` frees it, like `dlerror`): copy it before calling again, or use
 * `rx_last_error_copy`. */
const char *rx_last_error(void);
/* Copy the last error message into `buf` (truncated to `capacity - 1` bytes, NUL-terminated when
 * `capacity > 0`) and set `*out_len` to its full length excluding the NUL. `buf` may be NULL when
 * `capacity == 0` (size query). Never changes the stored message. */
rx_status_t rx_last_error_copy(char *buf, size_t capacity, size_t *out_len);
void rx_clear_error(void);

/* Array lifecycle & inspection */
rx_status_t rx_array_from_f32(
    const float *data,
    size_t data_len,
    const size_t *shape,
    size_t ndim,
    rx_device_t device,
    rx_array_handle *out_handle
);
rx_status_t rx_array_from_u32(
    const uint32_t *data,
    size_t data_len,
    const size_t *shape,
    size_t ndim,
    rx_device_t device,
    rx_array_handle *out_handle
);
rx_status_t rx_array_eval(rx_array_handle handle);
rx_status_t rx_array_ndim(rx_array_handle handle, size_t *out_ndim);
rx_status_t rx_array_size(rx_array_handle handle, size_t *out_size);
rx_status_t rx_array_dtype(rx_array_handle handle, rx_dtype_t *out_dtype);
rx_status_t rx_array_device(rx_array_handle handle, rx_device_t *out_device);
rx_status_t rx_array_shape(rx_array_handle handle, size_t *out_dims, size_t capacity);
rx_status_t rx_array_astype(rx_array_handle handle, rx_dtype_t dtype, rx_array_handle *out_handle);
rx_status_t rx_array_to_device(rx_array_handle handle, rx_device_t device, rx_array_handle *out_handle);
rx_status_t rx_array_to_f32(rx_array_handle handle, float *out_data, size_t capacity);
rx_status_t rx_array_to_bits(rx_array_handle handle, uint32_t *out_bits, size_t capacity);
rx_status_t rx_array_free(rx_array_handle handle);

/* Bit-exact Tier-2 tensor operations */
rx_status_t rx_array_add(rx_array_handle a, rx_array_handle b, rx_array_handle *out_handle);
rx_status_t rx_array_mul(rx_array_handle a, rx_array_handle b, rx_array_handle *out_handle);
rx_status_t rx_array_matmul(rx_array_handle a, rx_array_handle b, rx_array_handle *out_handle);
rx_status_t rx_array_softmax(rx_array_handle x, intptr_t axis, rx_array_handle *out_handle);
rx_status_t rx_array_rms_norm(rx_array_handle x, rx_array_handle weight, float eps, rx_array_handle *out_handle);
rx_status_t rx_array_layer_norm(
    rx_array_handle x,
    rx_array_handle weight,
    rx_array_handle bias,
    float eps,
    rx_array_handle *out_handle
);
rx_status_t rx_array_swiglu(rx_array_handle gate, rx_array_handle up, rx_array_handle *out_handle);

/* Tokenizer (Hugging Face tokenizer.json BPE / WordPiece and GGUF BPE / SPM / WPM) */
rx_status_t rx_tokenizer_from_file(const char *path, rx_tokenizer_handle *out_handle);
rx_status_t rx_tokenizer_from_json(const char *json_utf8, size_t json_len, rx_tokenizer_handle *out_handle);
rx_status_t rx_tokenizer_from_gguf(const char *path, rx_tokenizer_handle *out_handle);
rx_status_t rx_tokenizer_vocab_size(rx_tokenizer_handle handle, size_t *out_vocab_size);
rx_status_t rx_tokenizer_encode(
    rx_tokenizer_handle handle,
    const char *text_utf8,
    size_t text_len,
    bool add_special_tokens,
    uint32_t *out_ids,
    size_t capacity,
    size_t *out_len
);
/* Decoded UTF-8 is written to `out_utf8` and its byte length (excluding any NUL) to `*out_len`;
 * a NUL terminator follows it when `capacity > *out_len`. `out_utf8 == NULL && capacity == 0`
 * is a size query (allocate `*out_len + 1` bytes for a C string). */
rx_status_t rx_tokenizer_decode(
    rx_tokenizer_handle handle,
    const uint32_t *ids,
    size_t ids_len,
    bool skip_special_tokens,
    char *out_utf8,
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_tokenizer_free(rx_tokenizer_handle handle);

/* Causal Decoder Models (`LlamaModel`: SafeTensors & GGUF) + KV Cache */
rx_status_t rx_model_load_safetensors(const char *dir_path, rx_device_t device, rx_model_handle *out_handle);
rx_status_t rx_model_load_gguf(const char *gguf_path, rx_device_t device, rx_model_handle *out_handle);
rx_status_t rx_model_vocab_size(rx_model_handle handle, size_t *out_vocab_size);
rx_status_t rx_model_hidden_size(rx_model_handle handle, size_t *out_hidden_size);
rx_status_t rx_cache_new(rx_model_handle model, rx_cache_handle *out_handle);
rx_status_t rx_cache_len(rx_cache_handle cache, size_t *out_len);
rx_status_t rx_cache_free(rx_cache_handle cache);
rx_status_t rx_model_forward(
    rx_model_handle model,
    rx_cache_handle cache,
    const uint32_t *tokens,
    size_t tokens_len,
    bool last_only,
    rx_array_handle *out_logits
);
rx_status_t rx_model_generate_greedy(
    rx_model_handle model,
    const uint32_t *prompt,
    size_t prompt_len,
    size_t max_new_tokens,
    const uint32_t *stop_tokens,
    size_t stop_len,
    uint32_t *out_tokens,
    size_t capacity,
    size_t *out_len
);
/* Fill `*out` (`struct_size` bytes, at least the v1 size) with the library defaults
 * (`SamplerChainParams::default()`: temperature 0, i.e. greedy; seed 0; no stop tokens; default DRY
 * breakers; no tokenizer) and set `out->struct_size = struct_size`. */
rx_status_t rx_sampler_params_default(rx_sampler_params_t *out, size_t struct_size);
/* Sampled generation on a fresh internal cache: the same tokens as the Rust
 * `LlamaModel::generate_with_sampler(prompt, max_new_tokens, stop, &params,
 * &mut SamplerState::new(&params, breakers, prompt), Key::new(seed), ..)`, where `breakers` are built
 * from `dry_tokenizer` when DRY is active and empty otherwise. Requires `capacity >= max_new_tokens`;
 * `out_tokens == NULL && capacity == 0` is a size query that validates `params` and the model
 * handle (RX_ERR_INVALID_HANDLE for a bad one) and sets `*out_len = max_new_tokens` (the required
 * capacity) without generating. `params->struct_size` (and the `struct_size` argument of
 * `rx_sampler_params_default`) above 65536 is RX_ERR_INVALID_ARGUMENT. */
rx_status_t rx_model_generate(
    rx_model_handle model,
    const uint32_t *prompt,
    size_t prompt_len,
    const rx_sampler_params_t *params,
    uint32_t *out_tokens,
    size_t capacity,
    size_t *out_len
);
/* LoRA: a directory path is a PEFT adapter (`LoraAdapter::load_into`, installs `modules_to_save`),
 * a file path a GGUF LoRA (`LoraAdapter::load_gguf` + `install_into`). Replaces any attached adapter;
 * on error the model is unchanged. A single PEFT file (`adapter_model.safetensors`,
 * `adapter_config.json`) is RX_ERR_INVALID_ARGUMENT: pass its directory. Detach restores the base
 * weights bit for bit; `out_detached` (may be NULL) receives whether an adapter was attached.
 * A successful attach / detach, and a change of the execution mode, invalidate every KV cache made
 * earlier on that model: `rx_model_forward` then returns RX_ERR_INVALID_ARGUMENT ("stale KV cache")
 * and the caller must free the cache and create a new one with `rx_cache_new`. A cache is also
 * refused with a model handle other than the one it was created for. If an update panicked, the
 * model reports RX_ERR_INTERNAL ("model unusable") until `rx_model_lora_detach` succeeds; if a LoRA
 * install had already swapped weights, they may be half-installed: detach then refuses
 * ("model unrecoverable") and the model can only be freed with `rx_model_free`. */
rx_status_t rx_model_lora_load(rx_model_handle model, const char *path);
rx_status_t rx_model_lora_detach(rx_model_handle model, bool *out_detached);
rx_status_t rx_model_has_lora(rx_model_handle model, bool *out_attached);
/* Execution tier of every later forward / generation on this model (default RX_EXEC_MODE_EXACT). */
rx_status_t rx_model_set_exec_mode(rx_model_handle model, rx_exec_mode_t mode);
rx_status_t rx_model_exec_mode(rx_model_handle model, rx_exec_mode_t *out_mode);
/* Cacheless eval-only per-depth loop exit probe for Inkling 2 Loop models: evaluates exact
 * chunked F32 mean next-token NLL across every loop depth k = 1..num_passes in one shared-prelude
 * pass (decoder honors `rx_model_exec_mode`, output head always uses exact chunked F32 projection;
 * LoRA dropout forced off; active LoRA adapters and in-place WSP edits respected).
 *
 * `tokens` has length `tokens_len >= 2`. `mask` is aligned to the `tokens_len - 1` next-token
 * targets (`target[i] = tokens[i + 1]` predicted from hidden row `i` for `0 <= i < tokens_len - 1`):
 * - If `mask == NULL` and `mask_len == 0`, all `tokens_len - 1` positions are scored.
 * - If `mask != NULL`, `mask_len` must equal `tokens_len - 1`, each non-zero byte scores that
 *   position, and at least one position must be non-zero.
 * - Passing `mask == NULL` with `mask_len != 0` returns `RX_ERR_INVALID_ARGUMENT`.
 *
 * Writes `num_passes` `float` mean NLLs to `out_nlls[0..num_passes]` (depth k = 1 at index 0,
 * full depth k = num_passes at index `num_passes - 1`) and sets `*out_len = num_passes`.
 * Requires `out_nlls != NULL`, `out_len != NULL`, and `out_cap >= num_passes`.
 * Refuses non-Inkling2 or non-looped models with `RX_ERR_UNSUPPORTED`. */
rx_status_t rx_inkling2_loop_depth_nlls(
    rx_model_handle model,
    const uint32_t *tokens,
    size_t tokens_len,
    const uint8_t *mask,
    size_t mask_len,
    float *out_nlls,
    size_t out_cap,
    size_t *out_len
);
rx_status_t rx_model_free(rx_model_handle handle);

/* Bidirectional Encoder Models (`BertModel`: BERT & nomic-bert SafeTensors & GGUF) */
rx_status_t rx_bert_load_safetensors(const char *dir_path, rx_device_t device, rx_bert_handle *out_handle);
rx_status_t rx_bert_load_gguf(const char *gguf_path, rx_device_t device, rx_bert_handle *out_handle);
rx_status_t rx_bert_embedding_dim(rx_bert_handle handle, size_t *out_dim);
rx_status_t rx_bert_forward(
    rx_bert_handle handle,
    const uint32_t *tokens,
    size_t tokens_len,
    rx_array_handle *out_hidden
);
rx_status_t rx_bert_embed(
    rx_bert_handle handle,
    const uint32_t *tokens,
    size_t tokens_len,
    rx_pooling_t pooling,
    size_t truncate_dim,
    bool normalize,
    rx_array_handle *out_embedding
);
rx_status_t rx_bert_free(rx_bert_handle handle);

/* Weight-Space Patching (WSP) — forward-only localization & transactional surgical weight edits
 * (zero gradient / backward / vjp / optimizer symbols). */
typedef enum rx_wsp_target_t {
    RX_WSP_TARGET_ATTN_OUT = 0,
    RX_WSP_TARGET_DENSE_MLP = 1,
    RX_WSP_TARGET_SHARED_EXPERT = 2
} rx_wsp_target_t;

typedef enum rx_wsp_expert_target_t {
    RX_WSP_EXPERT_MOE_DOWN = 0,
    RX_WSP_EXPERT_GEMMA4_MOE_DOWN = 1
} rx_wsp_expert_target_t;

typedef struct rx_wsp_column_score_t {
    uint64_t layer;
    uint64_t expert;      /* valid when has_expert != 0 */
    uint64_t col;
    double score;
    uint32_t has_expert;  /* 0 = dense/shared, 1 = expert */
    uint32_t reserved;    /* always 0 */
} rx_wsp_column_score_t;

typedef struct rx_wsp_head_score_t {
    uint64_t layer;
    uint64_t head;
    double score;
} rx_wsp_head_score_t;

/* Versioned edit options (v1 = 24 bytes); initialise with `rx_wsp_edit_opts_default`. */
typedef struct rx_wsp_edit_opts_t {
    uint32_t struct_size;     /* sizeof(rx_wsp_edit_opts_t) */
    uint32_t reserved;        /* must be 0 */
    uint32_t norm_preserving; /* 0 = standard projection, 1 = norm-preserving */
    float scalar;             /* alpha for projection ops */
    uint64_t expert;          /* expert index for expert projection ops */
} rx_wsp_edit_opts_t;

rx_status_t rx_wsp_edit_opts_default(rx_wsp_edit_opts_t *out, size_t struct_size);
rx_status_t rx_wsp_session_new(
    rx_model_handle model,
    uint64_t max_forwards,
    rx_wsp_session_handle *out_handle
);
/* Freeing a session auto-rolls back any uncommitted `rx_wsp_snapshot` frames (edits applied
 * without an open `rx_wsp_snapshot` frame are retained), bumps the model KV-cache epoch, and
 * releases the model's single-session WSP lock. */
rx_status_t rx_wsp_session_free(rx_wsp_session_handle handle);
rx_status_t rx_wsp_forwards_remaining(rx_wsp_session_handle handle, uint64_t *out_remaining);
rx_status_t rx_wsp_snapshot(rx_wsp_session_handle handle);
rx_status_t rx_wsp_rollback(rx_wsp_session_handle handle);
rx_status_t rx_wsp_commit(rx_wsp_session_handle handle);
rx_status_t rx_wsp_locate_down_proj_columns(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_target_t target,
    const double *d_res,
    size_t d_len,
    const double *mean_act_neg, /* both NULL for explicit static fallback */
    const double *mean_act_pos,
    size_t act_len,
    size_t top_k,
    rx_wsp_column_score_t *out_scores, /* NULL with capacity == 0 for size query */
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_wsp_locate_attention_heads(
    rx_wsp_session_handle handle,
    size_t layer,
    const double *d_res,
    size_t d_len,
    const double *neg_head_mass,
    const double *pos_head_mass,
    size_t num_heads,
    size_t top_k,
    rx_wsp_head_score_t *out_scores, /* NULL with capacity == 0 for size query */
    size_t capacity,
    size_t *out_len
);
/* Probes `neg_tokens` and `pos_tokens` MLP activations at `layer` (consumes 2 forwards from the
 * session budget before running) and returns T0 `f64` differential MoE expert column scores. */
rx_status_t rx_wsp_locate_moe_expert_columns(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_expert_target_t target,
    const double *d_res,
    size_t d_len,
    const uint32_t *neg_tokens,
    size_t neg_len,
    const uint32_t *pos_tokens,
    size_t pos_len,
    size_t top_k,
    rx_wsp_column_score_t *out_scores, /* NULL with capacity == 0 for size query */
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_wsp_apply_project_columns(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_target_t target,
    const size_t *cols,
    size_t cols_len,
    const float *dir_f32,
    size_t dir_len,
    const rx_wsp_edit_opts_t *opts
);
rx_status_t rx_wsp_apply_scale_columns(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_target_t target,
    const size_t *cols,
    size_t cols_len,
    float scale
);
rx_status_t rx_wsp_apply_scale_attention_head(
    rx_wsp_session_handle handle,
    size_t layer,
    size_t head,
    float scale
);
rx_status_t rx_wsp_set_allow_routed_experts(
    rx_wsp_session_handle handle,
    int32_t allow
);
rx_status_t rx_wsp_apply_project_expert_columns(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_expert_target_t target,
    const size_t *cols,
    size_t cols_len,
    const float *dir_f32,
    size_t dir_len,
    const rx_wsp_edit_opts_t *opts
);
rx_status_t rx_wsp_apply_scale_expert_columns(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_expert_target_t target,
    size_t expert,
    const size_t *cols,
    size_t cols_len,
    float scale
);
rx_status_t rx_wsp_generate_greedy(
    rx_wsp_session_handle handle,
    const uint32_t *prompt,
    size_t prompt_len,
    size_t max_new_tokens,
    const uint32_t *stop_tokens,
    size_t stop_len,
    uint32_t *out_tokens,
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_wsp_export_edits_json(
    rx_wsp_session_handle handle,
    char *out_buf, /* NULL with capacity == 0 for size query */
    size_t capacity,
    size_t *out_len
);
/* Seed a layer-level protected FFN control direction (`dir_f64` of length `hidden_size`,
 * finite non-zero `double`s; `target_kind` must be `RX_WSP_TARGET_DENSE_MLP`) via two-pass
 * Modified Gram-Schmidt. Consumes 0 forwards and does not bump the KV-cache epoch. When
 * called inside an open `rx_wsp_snapshot` frame, `rx_wsp_rollback` and `rx_wsp_session_free`
 * unwind seeded protected directions in strict LIFO order (`rx_wsp_commit` merges into the
 * parent snapshot frame or retains at session level). */
rx_status_t rx_wsp_seed_protected_direction(
    rx_wsp_session_handle handle,
    size_t layer,
    rx_wsp_target_t target_kind,
    const double *dir_f64,
    size_t dir_len
);
/* Multiply a single Gemma 4 `router.per_expert_scale[expert]` entry in-place (`scale == 1.0f`
 * is a raw-bit no-op; uniform scaling across all experts is refused), recording pre-op raw
 * `uint32_t` bits in any open `rx_wsp_snapshot` frame for bit-exact LIFO rollback and bumping
 * the model KV-cache epoch (0 forward budget consumed). */
rx_status_t rx_wsp_scale_expert_scalar(
    rx_wsp_session_handle handle,
    size_t layer,
    size_t expert,
    float scale
);
/* Atomically persist WSP session state (header-only W0 identity, collinearity floor, MGS bases,
 * and ordered ops[]) to `path` as `session.json` (`schema_version: 1`). Fails closed if any
 * snapshot frame is open, the model lacks a safetensors W0 identity, or `path` is unsafe. */
rx_status_t rx_wsp_session_save_state(
    rx_wsp_session_handle session,
    const char *path
);
/* Load `session.json` (`schema_version: 1`) from `path`, verify W0 identity and orthonormal bases,
 * replay ops[] atomically (0-ULP rollback on error), and open a new WSP session handle. Bumps the
 * model KV-cache epoch when `!ops.is_empty()` and refuses already-edited models. */
rx_status_t rx_wsp_session_load_state(
    rx_model_handle model,
    uint64_t max_forwards,
    const char *path,
    rx_wsp_session_handle *out_session
);

#ifdef __cplusplus
}
#endif

#endif /* RUSTYMETAL_H */
