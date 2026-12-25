/* Public C11 sampler layout, field validation and generation buffer contracts. */
#include "boundary_checks.h"
#include <math.h>

enum { V1_SIZE = 144, MAX_SIZE = 64 * 1024, TOKEN_LIMIT = 4 };
_Static_assert(sizeof(rx_sampler_params_t) == V1_SIZE, "update the v1 layout fixture");

static const uint32_t untouched[TOKEN_LIMIT + 1] = {
    UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
};

static void refused(rx_model_handle model, const rx_sampler_params_t *params,
                    rx_status_t code, const char *message) {
    size_t len = SIZE_MAX;
    /* Query mode validates params and the handle even though it never decodes. */
    REFUSE(rx_model_generate(model, prompt, COUNT(prompt), params, NULL, 0, &len), code, message);
    assert(len == SIZE_MAX);
    uint32_t out[TOKEN_LIMIT + 1];
    memcpy(out, untouched, sizeof(out));
    REFUSE(rx_model_generate(model, prompt, COUNT(prompt), params, out, TOKEN_LIMIT, &len),
           code, message);
    assert(len == SIZE_MAX && memcmp(out, untouched, sizeof(out)) == 0);
}

static void sampler_layout(rx_model_handle model) {
    struct {
        rx_sampler_params_t params;
        unsigned char tail[MAX_SIZE + 1 - V1_SIZE];
    } caller;
    memset(&caller, 0xa5, sizeof(caller));

    _Alignas(rx_sampler_params_t) unsigned char raw[V1_SIZE + 1] = {0};
    const void *misaligned = raw + 1;
    rx_sampler_params_t *unaligned;
    /* Pass the address bits through the ABI without an under-aligned C pointer conversion. */
    _Static_assert(sizeof(unaligned) == sizeof(misaligned), "expected uniform pointer size");
    memcpy(&unaligned, &misaligned, sizeof(unaligned));
    INVALID(rx_sampler_params_default(NULL, V1_SIZE), "out output pointer is null");
    INVALID(rx_sampler_params_default(unaligned, V1_SIZE), "out output pointer is unaligned");
    for (size_t i = 0; i < sizeof(raw); ++i) assert(raw[i] == 0);
    INVALID(rx_sampler_params_default(&caller.params, V1_SIZE - 1), "struct_size");
    INVALID(rx_sampler_params_default(&caller.params, MAX_SIZE + 1), "struct_size");
    const unsigned char *bytes = (const unsigned char *)&caller;
    for (size_t i = 0; i < sizeof(caller); ++i) assert(bytes[i] == 0xa5);

    refused(model, NULL, RX_ERR_INVALID_ARGUMENT, "params pointer is null");
    refused(model, unaligned, RX_ERR_INVALID_ARGUMENT, "params pointer is unaligned");
    OK(rx_sampler_params_default(&caller.params, V1_SIZE));
    assert(caller.params.struct_size == V1_SIZE && caller.tail[0] == 0xa5);
    caller.params.struct_size = V1_SIZE - 1;
    refused(model, &caller.params, RX_ERR_INVALID_ARGUMENT, "< 144");
    caller.params.struct_size = MAX_SIZE + 1;
    refused(model, &caller.params, RX_ERR_INVALID_ARGUMENT, "> 65536");

    OK(rx_sampler_params_default(&caller.params, MAX_SIZE));
    assert(caller.params.struct_size == MAX_SIZE && caller.params.reserved == 0);
    assert(caller.tail[COUNT(caller.tail) - 1] == 0xa5);
    for (size_t i = 0; i < COUNT(caller.tail) - 1; ++i) assert(caller.tail[i] == 0);
    caller.params.max_new_tokens = TOKEN_LIMIT;
    size_t len = SIZE_MAX;
    OK(rx_model_generate(model, prompt, COUNT(prompt), &caller.params, NULL, 0, &len));
    assert(len == TOKEN_LIMIT);

    uint32_t output[TOKEN_LIMIT + 1], greedy[TOKEN_LIMIT];
    memcpy(output, untouched, sizeof(output));
    OK(rx_model_generate(model, prompt, COUNT(prompt), &caller.params, output, TOKEN_LIMIT, &len));
    assert(len == TOKEN_LIMIT && output[TOKEN_LIMIT] == UINT32_MAX);
    OK(rx_model_generate_greedy(model, prompt, COUNT(prompt), TOKEN_LIMIT, NULL, 0,
                                greedy, COUNT(greedy), &len));
    assert(len == TOKEN_LIMIT && memcmp(output, greedy, sizeof(greedy)) == 0);

    caller.tail[0] = 1;
    refused(model, &caller.params, RX_ERR_UNSUPPORTED, "non-zero fields past byte 144");
    caller.tail[0] = 0;
    caller.tail[COUNT(caller.tail) - 2] = 1;
    refused(model, &caller.params, RX_ERR_UNSUPPORTED, "non-zero fields past byte 144");
}

static void sampler_fields(rx_model_handle model, const rx_sampler_params_t *defaults) {
    rx_sampler_params_t p;
#define REJECT_FIELD(field, value) do {                                                   \
        p = *defaults;                                                                    \
        p.field = (value);                                                                 \
        refused(model, &p, RX_ERR_INVALID_ARGUMENT, #field);                               \
    } while (0)
    REJECT_FIELD(reserved, 1);
    REJECT_FIELD(mirostat, 1);
    REJECT_FIELD(mirostat, 256);
    REJECT_FIELD(temperature, NAN);
    REJECT_FIELD(temperature, INFINITY);
    REJECT_FIELD(temperature, -0.01f);
    REJECT_FIELD(top_p, -0.01f);
    REJECT_FIELD(top_p, 1.01f);
    REJECT_FIELD(min_p, INFINITY);
    REJECT_FIELD(typical_p, NAN);
    REJECT_FIELD(xtc_probability, 1.01f);
    REJECT_FIELD(repeat_penalty, 0.0f);
#undef REJECT_FIELD

    p = *defaults;
    p.dry_multiplier = 1.0f;
    p.dry_base = 0.5f;
    refused(model, &p, RX_ERR_INVALID_ARGUMENT, "dry_base");
    p = *defaults;
    p.stop_len = 1;
    refused(model, &p, RX_ERR_INVALID_ARGUMENT, "stop_tokens pointer is null");

    p = *defaults;
    p.dry_tokenizer = UINT64_MAX;
    refused(model, &p, RX_ERR_INVALID_HANDLE, "unknown or freed handle");
    p.dry_tokenizer = model;
    refused(model, &p, RX_ERR_INVALID_HANDLE, "unknown or freed handle");

    const char bad_utf8[] = "\xc3\x28";
    const char *entries[] = {":", NULL};
    p = *defaults;
    p.dry_sequence_breakers_len = COUNT(entries);
    refused(model, &p, RX_ERR_INVALID_ARGUMENT, "dry_sequence_breakers pointer is null");
    p.dry_sequence_breakers = entries;
    refused(model, &p, RX_ERR_INVALID_ARGUMENT, "dry_sequence_breakers entry pointer is null");
    entries[1] = bad_utf8;
    refused(model, &p, RX_ERR_INVALID_ARGUMENT, "dry_sequence_breakers entry is not valid UTF-8");
    entries[1] = "*";
    p.mirostat = 2;
    p.temperature = 1.0f;
    size_t len = SIZE_MAX;
    OK(rx_model_generate(model, prompt, COUNT(prompt), &p, NULL, 0, &len));
    assert(len == TOKEN_LIMIT);
}

static void generation_buffers(rx_model_handle model, const rx_sampler_params_t *p) {
    size_t len = SIZE_MAX;
    uint32_t out[TOKEN_LIMIT + 1];
    memcpy(out, untouched, sizeof(out));
    INVALID(rx_model_generate(model, prompt, COUNT(prompt), p, out, TOKEN_LIMIT - 1, &len),
            "out_tokens capacity");
    INVALID(rx_model_generate(model, prompt, COUNT(prompt), p, out, 0, &len),
            "out_tokens capacity");
    INVALID(rx_model_generate(model, prompt, COUNT(prompt), p, out, TOKEN_LIMIT, NULL),
            "out_len output pointer is null");
    INVALID(rx_model_generate(model, NULL, COUNT(prompt), p, out, TOKEN_LIMIT, &len), "prompt pointer is null");
    assert(len == SIZE_MAX && memcmp(out, untouched, sizeof(out)) == 0);

    _Alignas(uint32_t) unsigned char raw[sizeof(out) + 1] = {0};
    const void *misaligned = raw + 1;
    uint32_t *unaligned;
    _Static_assert(sizeof(unaligned) == sizeof(misaligned), "expected uniform pointer size");
    memcpy(&unaligned, &misaligned, sizeof(unaligned));
    INVALID(rx_model_generate(model, prompt, COUNT(prompt), p, unaligned, TOKEN_LIMIT, &len),
            "out_tokens pointer is unaligned");
    assert(len == SIZE_MAX);
    for (size_t i = 0; i < sizeof(raw); ++i) assert(raw[i] == 0);
    refused(0, p, RX_ERR_INVALID_HANDLE, "null handle");

    /* The query reports capacity even if a stop token ends the real call on the first step. */
    OK(rx_model_generate(model, prompt, COUNT(prompt), p, out, TOKEN_LIMIT, &len));
    assert(len == TOKEN_LIMIT && out[TOKEN_LIMIT] == UINT32_MAX);
    const uint32_t stop = out[0];
    rx_sampler_params_t early = *p;
    early.stop_tokens = &stop;
    early.stop_len = 1;
    OK(rx_model_generate(model, prompt, COUNT(prompt), &early, NULL, 0, &len));
    assert(len == TOKEN_LIMIT);
    memcpy(out, untouched, sizeof(out));
    OK(rx_model_generate(model, prompt, COUNT(prompt), &early, out, TOKEN_LIMIT, &len));
    assert(len == 1 && out[0] == stop);
    assert(memcmp(out + 1, untouched + 1, TOKEN_LIMIT * sizeof(out[0])) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    rx_model_handle model = 0;
    OK(rx_model_load_gguf(argv[1], RX_DEVICE_CPU, &model));
    sampler_layout(model);
    rx_sampler_params_t params;
    OK(rx_sampler_params_default(&params, sizeof(params)));
    params.max_new_tokens = TOKEN_LIMIT;
    sampler_fields(model, &params);
    generation_buffers(model, &params);
    OK(rx_model_free(model));
    return 0;
}
