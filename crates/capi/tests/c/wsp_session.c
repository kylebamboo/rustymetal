#include "rustymetal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                               \
    do {                                                                          \
        rx_status_t _s = (expr);                                                  \
        if (_s != RX_OK) {                                                        \
            fprintf(stderr, "%s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, #expr,  \
                    (int)_s, rx_last_error());                                    \
            return 1;                                                             \
        }                                                                         \
    } while (0)

#define EXPECT_ERR(expr, code, substr)                                            \
    do {                                                                          \
        rx_status_t _s = (expr);                                                  \
        const char *_msg = rx_last_error();                                       \
        if (_s != (code) || strstr(_msg, (substr)) == NULL) {                     \
            fprintf(stderr, "%s:%d: %s -> got %d (%s), expected %d (%s)\n",       \
                    __FILE__, __LINE__, #expr, (int)_s, _msg, (int)(code),        \
                    (substr));                                                    \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static int forward_last_bits(rx_model_handle model, const uint32_t *toks, size_t n, uint32_t *out, size_t cap) {
    rx_cache_handle cache = 0;
    rx_array_handle logits = 0;
    size_t sz = 0;
    CHECK(rx_cache_new(model, &cache));
    CHECK(rx_model_forward(model, cache, toks, n, true, &logits));
    CHECK(rx_array_size(logits, &sz));
    if (sz != cap) {
        fprintf(stderr, "unexpected logits size %zu != %zu\n", sz, cap);
        return 1;
    }
    CHECK(rx_array_to_bits(logits, out, cap));
    CHECK(rx_array_free(logits));
    CHECK(rx_cache_free(cache));
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: wsp_session <dense_model_dir> <gemma4_model_dir>\n");
        return 2;
    }
    rx_model_handle model = 0;
    CHECK(rx_model_load_safetensors(argv[1], RX_DEVICE_GPU, &model));

    uint32_t prompt[3] = {1, 4, 7};
    uint32_t base_bits[16], edit_bits[16], rb_bits[16];
    if (forward_last_bits(model, prompt, 3, base_bits, 16) != 0) return 1;

    rx_cache_handle live_cache = 0;
    CHECK(rx_cache_new(model, &live_cache));

    rx_wsp_session_handle sess = 0;
    CHECK(rx_wsp_session_new(model, 1, &sess));

    /* Second concurrent session must fail with RX_ERR_UNSUPPORTED. */
    rx_wsp_session_handle dup = 0;
    if (rx_wsp_session_new(model, 1, &dup) != RX_ERR_UNSUPPORTED) {
        fprintf(stderr, "expected RX_ERR_UNSUPPORTED for second session\n");
        return 1;
    }

    /* 1. rx_wsp_seed_protected_direction validation + epoch preservation + LIFO rollback. */
    double valid_dir[16];
    double zero_dir[16];
    double nan_dir[16];
    for (int i = 0; i < 16; ++i) {
        valid_dir[i] = (i == 0) ? 1.0 : 0.0;
        zero_dir[i] = 0.0;
        nan_dir[i] = (i == 3) ? NAN : 1.0;
    }
    const double *unaligned_ptr = (const double *)(uintptr_t)1;

    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, NULL, 16),
               RX_ERR_INVALID_ARGUMENT, "dir_f64 pointer is null with len 16");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, NULL, 0),
               RX_ERR_INVALID_ARGUMENT, "dir_f64 pointer is null with len 0");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, unaligned_ptr, 16),
               RX_ERR_INVALID_ARGUMENT, "dir_f64 pointer is unaligned");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, valid_dir, SIZE_MAX),
               RX_ERR_INVALID_ARGUMENT, "overflows");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, nan_dir, 16),
               RX_ERR_INVALID_ARGUMENT, "dir_f64 contains non-finite double");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_ATTN_OUT, valid_dir, 16),
               RX_ERR_INVALID_ARGUMENT,
               "rx_wsp_seed_protected_direction: target must be RX_WSP_TARGET_DENSE_MLP (1), got 0");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_SHARED_EXPERT, valid_dir, 16),
               RX_ERR_INVALID_ARGUMENT,
               "rx_wsp_seed_protected_direction: target must be RX_WSP_TARGET_DENSE_MLP (1), got 2");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, valid_dir, 15),
               RX_ERR_INVALID_ARGUMENT,
               "seed_protected_ffn_direction: direction length 15 != hidden_size 16");
    double long_dir[17];
    for (int i = 0; i < 17; ++i) long_dir[i] = 1.0;
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, long_dir, 17),
               RX_ERR_INVALID_ARGUMENT,
               "seed_protected_ffn_direction: direction length 17 != hidden_size 16");
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, zero_dir, 16),
               RX_ERR_INVALID_ARGUMENT,
               "seed_protected_ffn_direction: direction must be finite and non-zero");

    /* ScaleExpertScalar refused on non-Gemma-4 dense model + non-finite scale check. */
    EXPECT_ERR(rx_wsp_scale_expert_scalar(sess, 0, 0, NAN),
               RX_ERR_INVALID_ARGUMENT, "scale must be finite, got NaN");
    EXPECT_ERR(rx_wsp_scale_expert_scalar(sess, 0, 0, 0.5f),
               RX_ERR_UNSUPPORTED, "ScaleExpertScalar requires a Gemma 4 model");

    /* Valid seed inside snapshot preserves live KV-cache epoch & 0 budget, then rolls back! */
    CHECK(rx_wsp_snapshot(sess));
    CHECK(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, valid_dir, 16));
    uint64_t rem_after_seed = 0;
    CHECK(rx_wsp_forwards_remaining(sess, &rem_after_seed));
    if (rem_after_seed != 1) {
        fprintf(stderr, "seed consumed forward budget\n");
        return 1;
    }
    rx_array_handle cached_logits = 0;
    CHECK(rx_model_forward(model, live_cache, prompt, 3, true, &cached_logits));
    CHECK(rx_array_free(cached_logits));
    CHECK(rx_cache_free(live_cache));

    /* Identical seed while active must fail collinearity; after rollback, re-seeding succeeds! */
    EXPECT_ERR(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, valid_dir, 16),
               RX_ERR_INVALID_ARGUMENT, "collinear with protected basis");
    CHECK(rx_wsp_rollback(sess));
    CHECK(rx_wsp_snapshot(sess));
    CHECK(rx_wsp_seed_protected_direction(sess, 0, RX_WSP_TARGET_DENSE_MLP, valid_dir, 16));

    size_t cols[2] = {0, 3};
    float dir[16];
    for (int i = 0; i < 16; ++i) dir[i] = (i % 2 == 0) ? 1.0f : -0.5f;
    rx_wsp_edit_opts_t opts;
    CHECK(rx_wsp_edit_opts_default(&opts, sizeof(opts)));
    CHECK(rx_wsp_apply_project_columns(sess, 0, RX_WSP_TARGET_DENSE_MLP, cols, 2, dir, 16, &opts));

    if (forward_last_bits(model, prompt, 3, edit_bits, 16) != 0) return 1;
    if (memcmp(base_bits, edit_bits, sizeof(base_bits)) == 0) {
        fprintf(stderr, "edit did not change logits\n");
        return 1;
    }

    size_t jlen = 0;
    CHECK(rx_wsp_export_edits_json(sess, NULL, 0, &jlen));
    char *jbuf = (char *)malloc(jlen + 1);
    if (!jbuf) return 1;
    CHECK(rx_wsp_export_edits_json(sess, jbuf, jlen + 1, &jlen));
    if (strstr(jbuf, "blk.0.ffn_down.weight") == NULL) {
        fprintf(stderr, "missing blk.0.ffn_down.weight in %s\n", jbuf);
        free(jbuf);
        return 1;
    }
    free(jbuf);

    uint32_t gen[4];
    size_t gen_len = 0;
    CHECK(rx_wsp_generate_greedy(sess, prompt, 3, 4, NULL, 0, gen, 4, &gen_len));
    uint64_t rem = 99;
    CHECK(rx_wsp_forwards_remaining(sess, &rem));
    if (rem != 0) return 1;
    rx_status_t exhausted = rx_wsp_generate_greedy(sess, prompt, 3, 4, NULL, 0, gen, 4, &gen_len);
    if (exhausted != RX_ERR_BUDGET_EXCEEDED || strcmp(rx_last_error(), "forward budget exhausted") != 0) {
        return 1;
    }

    CHECK(rx_wsp_rollback(sess));
    if (forward_last_bits(model, prompt, 3, rb_bits, 16) != 0) return 1;
    if (memcmp(base_bits, rb_bits, sizeof(base_bits)) != 0) {
        fprintf(stderr, "rollback did not restore baseline logits bit-for-bit\n");
        return 1;
    }

    CHECK(rx_wsp_session_free(sess));
    if (rx_wsp_session_free(sess) != RX_ERR_INVALID_HANDLE) return 1;
    CHECK(rx_model_free(model));

    /* 2. Freshly loaded BF16 Gemma 4 (prior to any forward pass!): rx_wsp_scale_expert_scalar. */
    rx_model_handle g4 = 0;
    CHECK(rx_model_load_safetensors(argv[2], RX_DEVICE_GPU, &g4));
    rx_cache_handle g4_stale_cache = 0;
    CHECK(rx_cache_new(g4, &g4_stale_cache));
    rx_wsp_session_handle g4_sess = 0;
    CHECK(rx_wsp_session_new(g4, 2, &g4_sess));

    /* Layer 1 has BF16 router.per_expert_scale on disk: must succeed before any forward! */
    CHECK(rx_wsp_snapshot(g4_sess));
    CHECK(rx_wsp_scale_expert_scalar(g4_sess, 1, 0, 0.5f));
    EXPECT_ERR(rx_wsp_scale_expert_scalar(g4_sess, 1, 4, 0.5f),
               RX_ERR_INVALID_ARGUMENT, "expert 4 out of range for layer 1 (4 experts)");

    /* Pre-edit cache must now fail stale due to epoch bump on rx_wsp_scale_expert_scalar. */
    rx_array_handle dummy = 0;
    EXPECT_ERR(rx_model_forward(g4, g4_stale_cache, prompt, 3, true, &dummy),
               RX_ERR_INVALID_ARGUMENT, "stale KV cache");
    CHECK(rx_cache_free(g4_stale_cache));
    CHECK(rx_wsp_rollback(g4_sess));

    /* Verify 0-ULP rollback across scale == 0.0f and scale == 1.0f on Gemma 4. */
    uint32_t g4_base[64], g4_zero[64], g4_rb[64];
    if (forward_last_bits(g4, prompt, 3, g4_base, 64) != 0) return 1;
    CHECK(rx_wsp_snapshot(g4_sess));
    CHECK(rx_wsp_scale_expert_scalar(g4_sess, 0, 1, 1.0f));
    if (forward_last_bits(g4, prompt, 3, g4_rb, 64) != 0) return 1;
    if (memcmp(g4_base, g4_rb, sizeof(g4_base)) != 0) {
        fprintf(stderr, "scale == 1.0f perturbed Gemma 4 logits\n");
        return 1;
    }
    CHECK(rx_wsp_scale_expert_scalar(g4_sess, 0, 0, 0.0f));
    CHECK(rx_wsp_scale_expert_scalar(g4_sess, 1, 1, 0.0f));
    if (forward_last_bits(g4, prompt, 3, g4_zero, 64) != 0) return 1;
    if (memcmp(g4_base, g4_zero, sizeof(g4_base)) == 0) {
        fprintf(stderr, "scale == 0.0f did not change Gemma 4 logits\n");
        return 1;
    }
    CHECK(rx_wsp_rollback(g4_sess));
    if (forward_last_bits(g4, prompt, 3, g4_rb, 64) != 0) return 1;
    if (memcmp(g4_base, g4_rb, sizeof(g4_base)) != 0) {
        fprintf(stderr, "scale == 0.0f rollback did not restore Gemma 4 baseline bit-for-bit\n");
        return 1;
    }

    /* Auto-rollback via rx_wsp_session_free with open snapshot containing seed + scale_expert_scalar. */
    double g4_dir[32];
    for (int i = 0; i < 32; ++i) g4_dir[i] = (i == 1) ? -2.0 : 0.0;
    CHECK(rx_wsp_snapshot(g4_sess));
    CHECK(rx_wsp_seed_protected_direction(g4_sess, 0, RX_WSP_TARGET_DENSE_MLP, g4_dir, 32));
    CHECK(rx_wsp_scale_expert_scalar(g4_sess, 0, 2, 0.0f));
    CHECK(rx_wsp_session_free(g4_sess));
    if (forward_last_bits(g4, prompt, 3, g4_rb, 64) != 0) return 1;
    if (memcmp(g4_base, g4_rb, sizeof(g4_base)) != 0) {
        fprintf(stderr, "session_free did not unwind scale_expert_scalar\n");
        return 1;
    }
    CHECK(rx_model_free(g4));
    return 0;
}
