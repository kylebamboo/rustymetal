#include "rustymetal.h"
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
    if (argc < 2) {
        fprintf(stderr, "usage: wsp_session <model_dir>\n");
        return 2;
    }
    rx_model_handle model = 0;
    CHECK(rx_model_load_safetensors(argv[1], RX_DEVICE_GPU, &model));

    uint32_t prompt[3] = {1, 4, 7};
    uint32_t base_bits[16], edit_bits[16], rb_bits[16];
    if (forward_last_bits(model, prompt, 3, base_bits, 16) != 0) return 1;

    rx_wsp_session_handle sess = 0;
    CHECK(rx_wsp_session_new(model, 1, &sess));

    /* Second concurrent session must fail with RX_ERR_UNSUPPORTED. */
    rx_wsp_session_handle dup = 0;
    if (rx_wsp_session_new(model, 1, &dup) != RX_ERR_UNSUPPORTED) {
        fprintf(stderr, "expected RX_ERR_UNSUPPORTED for second session\n");
        return 1;
    }

    CHECK(rx_wsp_snapshot(sess));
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

    /* Export edits.json two-call size query. */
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

    /* Budget = 1: first greedy generation succeeds, second returns RX_ERR_BUDGET_EXCEEDED (7). */
    uint32_t gen[4];
    size_t gen_len = 0;
    CHECK(rx_wsp_generate_greedy(sess, prompt, 3, 4, NULL, 0, gen, 4, &gen_len));
    uint64_t rem = 99;
    CHECK(rx_wsp_forwards_remaining(sess, &rem));
    if (rem != 0) {
        fprintf(stderr, "expected 0 forwards remaining, got %llu\n", (unsigned long long)rem);
        return 1;
    }
    rx_status_t exhausted = rx_wsp_generate_greedy(sess, prompt, 3, 4, NULL, 0, gen, 4, &gen_len);
    if (exhausted != RX_ERR_BUDGET_EXCEEDED || strcmp(rx_last_error(), "forward budget exhausted") != 0) {
        fprintf(stderr, "expected RX_ERR_BUDGET_EXCEEDED (7), got %d (%s)\n", (int)exhausted, rx_last_error());
        return 1;
    }

    /* Rollback restores baseline logits bit-identically. */
    CHECK(rx_wsp_rollback(sess));
    if (forward_last_bits(model, prompt, 3, rb_bits, 16) != 0) return 1;
    if (memcmp(base_bits, rb_bits, sizeof(base_bits)) != 0) {
        fprintf(stderr, "rollback did not restore baseline logits bit-for-bit\n");
        return 1;
    }

    CHECK(rx_wsp_session_free(sess));
    if (rx_wsp_session_free(sess) != RX_ERR_INVALID_HANDLE) {
        fprintf(stderr, "double free did not return RX_ERR_INVALID_HANDLE\n");
        return 1;
    }
    CHECK(rx_model_free(model));
    return 0;
}
