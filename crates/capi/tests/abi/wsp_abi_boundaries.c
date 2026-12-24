/* Public C11 caller for WSP state transitions and output-pointer validation. */
#include "rustymetal.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t prompt[] = {1, 3, 5};
static const size_t prompt_len = sizeof(prompt) / sizeof(prompt[0]);
static const uint64_t budget = 4;

static void expect(rx_status_t actual, rx_status_t want, const char *call, const char *message) {
    if (actual == want && (!message || strstr(rx_last_error(), message))) return;
    fprintf(stderr, "%s returned %d, expected %d (%s); last error: %s\n",
            call, (int)actual, (int)want, message ? message : "", rx_last_error());
    exit(EXIT_FAILURE);
}

#define OK(call) expect((call), RX_OK, #call, NULL)
#define REFUSE(call, code, msg) expect((call), (code), #call, (msg))

static rx_model_handle model_at(const char *path, rx_device_t device) {
    rx_model_handle model = 0;
    OK(rx_model_load_safetensors(path, device, &model));
    return model;
}

static rx_cache_handle cache_for(rx_model_handle model) {
    rx_cache_handle cache = 0;
    OK(rx_cache_new(model, &cache));
    return cache;
}

static size_t cache_len(rx_cache_handle cache) {
    size_t len = SIZE_MAX;
    OK(rx_cache_len(cache, &len));
    return len;
}

static rx_wsp_session_handle session_for(rx_model_handle model) {
    rx_wsp_session_handle session = 0;
    OK(rx_wsp_session_new(model, budget, &session));
    return session;
}

static void logits_using(rx_model_handle model, rx_cache_handle cache, uint32_t *buf, size_t len) {
    rx_array_handle array = 0;
    size_t actual = 0;
    OK(rx_model_forward(model, cache, prompt, prompt_len, true, &array));
    OK(rx_array_size(array, &actual));
    assert(actual == len);
    OK(rx_array_to_bits(array, buf, len));
    OK(rx_array_free(array));
}

#define LOGITS_USING(model, cache, out) logits_using((model), (cache), (out), sizeof(out) / sizeof((out)[0]))

static void logits(rx_model_handle model, uint32_t *buf, size_t len) {
    rx_cache_handle cache = cache_for(model);
    logits_using(model, cache, buf, len);
    OK(rx_cache_free(cache));
}

#define LOGITS(model, out) logits((model), (out), sizeof(out) / sizeof((out)[0]))

static void stale(rx_model_handle model, rx_cache_handle cache) {
    size_t before = cache_len(cache);
    rx_array_handle out = UINT64_MAX;
    REFUSE(rx_model_forward(model, cache, prompt, prompt_len, true, &out),
           RX_ERR_INVALID_ARGUMENT, "stale KV cache");
    assert(out == UINT64_MAX);
    assert(cache_len(cache) == before);
    OK(rx_cache_free(cache));
}

static rx_status_t scale(rx_wsp_session_handle session, size_t col) {
    return rx_wsp_apply_scale_columns(session, 0, RX_WSP_TARGET_DENSE_MLP, &col, 1, 0.25f);
}

static rx_status_t routed_scale(rx_wsp_session_handle session, size_t expert) {
    const size_t cols[] = {0, 3};
    return rx_wsp_apply_scale_expert_columns(
        session, 0, RX_WSP_EXPERT_GEMMA4_MOE_DOWN, expert, cols, 2, 0.5f);
}

static void dense_lifecycle(const char *dir, const char *empty, const char *edited) {
    rx_model_handle model = model_at(dir, RX_DEVICE_GPU);
    uint32_t base[16], check[16], saved[16];
    LOGITS(model, base);
    rx_cache_handle before_create = cache_for(model);
    rx_wsp_session_handle session = session_for(model);
    LOGITS_USING(model, before_create, check);
    assert(memcmp(base, check, sizeof(base)) == 0);
    OK(rx_wsp_session_save_state(session, empty));
    OK(rx_wsp_snapshot(session));
    OK(scale(session, 0));
    stale(model, before_create);

    /* A clean validation error on an already-dirty model must retain the edited cache and undo frame. */
    rx_cache_handle edited_cache = cache_for(model);
    REFUSE(scale(session, 24), RX_ERR_INVALID_ARGUMENT, "column 24 out of range");
    LOGITS_USING(model, edited_cache, check);
    assert(memcmp(base, check, sizeof(base)) != 0);
    assert(cache_len(edited_cache) == prompt_len);
    OK(rx_wsp_rollback(session));
    stale(model, edited_cache);
    LOGITS(model, check);
    assert(memcmp(base, check, sizeof(base)) == 0);
    OK(rx_wsp_session_free(session));

    /* Successful rollback cleared the dirty replay guard, even on the same model handle. */
    rx_cache_handle before_empty = cache_for(model);
    OK(rx_wsp_session_load_state(model, budget, empty, &session));
    LOGITS_USING(model, before_empty, check);
    assert(memcmp(base, check, sizeof(base)) == 0);
    OK(scale(session, 2));
    stale(model, before_empty);
    LOGITS(model, saved);
    assert(memcmp(base, saved, sizeof(base)) != 0);
    OK(rx_wsp_session_save_state(session, edited));
    OK(rx_wsp_session_free(session));

    /* Closing a dirty session allows a new session but still refuses state replay. */
    rx_wsp_session_handle untouched = UINT64_MAX;
    rx_cache_handle cache_after_close = cache_for(model);
    REFUSE(rx_wsp_session_load_state(model, budget, empty, &untouched),
           RX_ERR_INVALID_ARGUMENT, "already-edited model");
    assert(untouched == UINT64_MAX);
    LOGITS_USING(model, cache_after_close, check);
    assert(memcmp(saved, check, sizeof(saved)) == 0);
    OK(rx_cache_free(cache_after_close));
    OK(rx_model_free(model));

    /* Load an empty state on a fresh mapping. No replay op can detach its first edit target. */
    model = model_at(dir, RX_DEVICE_GPU);
    OK(rx_wsp_session_load_state(model, budget, empty, &session));
    OK(scale(session, 2));
    LOGITS(model, check);
    assert(memcmp(saved, check, sizeof(saved)) == 0);
    OK(rx_wsp_session_free(session));
    OK(rx_model_free(model));

    model = model_at(dir, RX_DEVICE_GPU);
    rx_cache_handle before_replay = cache_for(model);
    OK(rx_wsp_session_load_state(model, budget, edited, &session));
    stale(model, before_replay);
    LOGITS(model, check);
    assert(memcmp(saved, check, sizeof(saved)) == 0);
    const size_t attn_col = 1;
    /* Replay touched only MLP; the ABI must also have detached the attention target. */
    OK(rx_wsp_apply_scale_columns(session, 0, RX_WSP_TARGET_ATTN_OUT, &attn_col, 1, 0.25f));
    LOGITS(model, check);
    assert(memcmp(saved, check, sizeof(saved)) != 0);
    OK(rx_wsp_session_free(session));
    OK(rx_model_free(model));
}

static void routed_lifecycle(const char *dir, const char *state) {
    rx_model_handle model = model_at(dir, RX_DEVICE_GPU);
    rx_wsp_session_handle session = session_for(model);
    size_t vocab = 0;
    OK(rx_model_vocab_size(model, &vocab));
    uint32_t *base = malloc(vocab * sizeof(*base));
    uint32_t *check = malloc(vocab * sizeof(*check));
    assert(base && check);
    logits(model, base, vocab);

    rx_cache_handle cache = cache_for(model);
    REFUSE(routed_scale(session, 2), RX_ERR_UNSUPPORTED, "frozen by default safe-target policy");
    OK(rx_wsp_set_allow_routed_experts(session, INT32_MIN));
    OK(rx_wsp_set_allow_routed_experts(session, 0));
    REFUSE(routed_scale(session, 2), RX_ERR_UNSUPPORTED, "frozen by default safe-target policy");
    logits_using(model, cache, check, vocab);
    assert(memcmp(base, check, vocab * sizeof(*base)) == 0);
    OK(rx_wsp_set_allow_routed_experts(session, INT32_MIN));
    OK(routed_scale(session, 2));
    stale(model, cache);

    logits(model, base, vocab);
    cache = cache_for(model);
    OK(rx_wsp_set_allow_routed_experts(session, 0));
    REFUSE(routed_scale(session, 1), RX_ERR_UNSUPPORTED, "frozen by default safe-target policy");
    logits_using(model, cache, check, vocab);
    assert(memcmp(base, check, vocab * sizeof(*base)) == 0);
    uint64_t remaining = 0;
    OK(rx_wsp_forwards_remaining(session, &remaining));
    assert(remaining == budget);
    OK(rx_wsp_session_save_state(session, state));

    OK(rx_model_set_exec_mode(model, RX_EXEC_MODE_FAST));
    REFUSE(rx_wsp_set_allow_routed_experts(session, 1), RX_ERR_INVALID_ARGUMENT,
           "model epoch changed outside WSP session");
    stale(model, cache);
    OK(rx_wsp_session_free(session));
    REFUSE(rx_wsp_set_allow_routed_experts(session, 1), RX_ERR_INVALID_HANDLE, "handle");
    OK(rx_model_free(model));

    model = model_at(dir, RX_DEVICE_GPU);
    logits(model, base, vocab);
    cache = cache_for(model);
    rx_wsp_session_handle refused = UINT64_MAX;
    REFUSE(rx_wsp_session_load_state(model, budget, state, &refused),
           RX_ERR_UNSUPPORTED, "frozen by default safe-target policy");
    assert(refused == UINT64_MAX);
    logits_using(model, cache, check, vocab);
    assert(memcmp(base, check, vocab * sizeof(*base)) == 0);
    OK(rx_cache_free(cache));
    session = session_for(model);
    REFUSE(routed_scale(session, 2), RX_ERR_UNSUPPORTED, "frozen by default safe-target policy");
    OK(rx_wsp_session_free(session));
    OK(rx_model_free(model));
    free(check);
    free(base);
}

static void pointer_boundaries(const char *dir) {
    rx_model_handle model = model_at(dir, RX_DEVICE_CPU);
    rx_cache_handle cache = cache_for(model);
    _Alignas(uint64_t) unsigned char bytes[2 * sizeof(uint64_t)];
    unsigned char original[sizeof(bytes)];
    memset(bytes, 0xA5, sizeof(bytes));
    memcpy(original, bytes, sizeof(bytes));
    /* Derive an in-bounds byte address, pass it through the API without a typed access here. */
    void *misaligned = bytes + 1;
    REFUSE(rx_wsp_session_new(model, budget, misaligned), RX_ERR_INVALID_ARGUMENT,
           "out_handle output pointer is unaligned");
    REFUSE(rx_model_forward(model, cache, prompt, prompt_len, true, misaligned),
           RX_ERR_INVALID_ARGUMENT, "out_logits output pointer is unaligned");
    REFUSE(rx_model_forward(model, cache, prompt, prompt_len, true, NULL),
           RX_ERR_INVALID_ARGUMENT, "out_logits output pointer is null");
    assert(memcmp(bytes, original, sizeof(bytes)) == 0);

    rx_wsp_session_handle session = session_for(model);
    rx_array_handle out = UINT64_MAX;
    REFUSE(rx_model_forward(model, cache, NULL, 1, true, &out), RX_ERR_INVALID_ARGUMENT,
           "tokens pointer is null with len 1");
    REFUSE(rx_wsp_apply_scale_columns(session, 0, RX_WSP_TARGET_DENSE_MLP, NULL, 0, 0.25f),
           RX_ERR_INVALID_ARGUMENT, "cols must be non-empty");
    REFUSE(rx_wsp_apply_scale_columns(session, 0, (rx_wsp_target_t)127, NULL, 0, 0.25f),
           RX_ERR_INVALID_ARGUMENT, "invalid rx_wsp_target_t 127");
    size_t len = SIZE_MAX;
    REFUSE(rx_wsp_export_edits_json(session, NULL, 1, &len),
           RX_ERR_INVALID_ARGUMENT, "out_buf output pointer is null");
    assert(len == SIZE_MAX);
    OK(rx_wsp_export_edits_json(session, NULL, 0, &len));
    assert(len > 0);
    size_t required = len;
    char byte = 'X';
    len = SIZE_MAX;
    REFUSE(rx_wsp_export_edits_json(session, &byte, 0, &len),
           RX_ERR_INVALID_ARGUMENT, "out_buf capacity 0");
    assert(len == required && byte == 'X');
    assert(out == UINT64_MAX && cache_len(cache) == 0);

    uint32_t base[16], check[16];
    LOGITS(model, base);
    LOGITS_USING(model, cache, check);
    assert(memcmp(base, check, sizeof(base)) == 0);
    OK(rx_cache_free(cache));
    OK(rx_wsp_session_free(session));
    OK(rx_model_free(model));
}

static void failed_replay_keeps_cache(const char *dir, const char *bad, const char *good) {
    rx_model_handle model = model_at(dir, RX_DEVICE_GPU);
    uint32_t base[16], after_failure[16];
    LOGITS(model, base);
    rx_cache_handle pre_failure = cache_for(model);
    rx_wsp_session_handle session = UINT64_MAX;
    REFUSE(rx_wsp_session_load_state(model, budget, bad, &session),
           RX_ERR_INVALID_ARGUMENT, "column 24 out of range");
    assert(session == UINT64_MAX);
    LOGITS_USING(model, pre_failure, after_failure);
    assert(memcmp(base, after_failure, sizeof(base)) == 0);
    OK(rx_wsp_session_load_state(model, budget, good, &session));
    stale(model, pre_failure);
    OK(rx_wsp_session_free(session));
    OK(rx_model_free(model));
}

int main(int argc, char **argv) {
    if (argc == 4) {
        failed_replay_keeps_cache(argv[1], argv[2], argv[3]);
    } else {
        assert(argc == 6);
        pointer_boundaries(argv[1]);
        dense_lifecycle(argv[1], argv[3], argv[4]);
        routed_lifecycle(argv[2], argv[5]);
    }
    return EXIT_SUCCESS;
}
