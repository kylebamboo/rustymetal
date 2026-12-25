/* Public C11 handle tables, model validation and cache lifetime contracts. */
#include "boundary_checks.h"

enum { VOCAB = 16, EMBEDDING_DIM = 32 };
static const char bad_utf8[] = "\xc3\x28";

static rx_model_handle load_model(const char *path) {
    rx_model_handle model = 0;
    OK(rx_model_load_gguf(path, RX_DEVICE_CPU, &model));
    return model;
}

static rx_cache_handle new_cache(rx_model_handle model) {
    rx_cache_handle cache = 0;
    OK(rx_cache_new(model, &cache));
    return cache;
}

static size_t cache_len(rx_cache_handle cache) {
    size_t len = SIZE_MAX;
    OK(rx_cache_len(cache, &len));
    return len;
}

static void read_logits(rx_model_handle model, rx_cache_handle cache, uint32_t bits[VOCAB]) {
    rx_array_handle logits = 0;
    size_t size = SIZE_MAX;
    OK(rx_model_forward(model, cache, prompt, COUNT(prompt), true, &logits));
    OK(rx_array_size(logits, &size));
    assert(size == VOCAB);
    OK(rx_array_to_bits(logits, bits, VOCAB));
    OK(rx_array_free(logits));
}

static void refused_forward(rx_model_handle model, rx_cache_handle cache, const char *reason) {
    size_t before = cache_len(cache);
    rx_array_handle out = UINT64_MAX;
    INVALID(rx_model_forward(model, cache, prompt, COUNT(prompt), true, &out), reason);
    assert(out == UINT64_MAX && cache_len(cache) == before);
}

static void stale_cache(rx_model_handle model, rx_cache_handle cache) {
    refused_forward(model, cache, "stale KV cache");
    OK(rx_cache_free(cache));
}

struct HandleTable {
    uint64_t handle;
    size_t size;
    rx_status_t (*get_size)(uint64_t, size_t *);
    rx_status_t (*release)(uint64_t);
    const char *name;
};

static void rejected_handle(const struct HandleTable *table, uint64_t handle, const char *reason) {
    size_t size = SIZE_MAX;
    expect(table->get_size(handle, &size), RX_ERR_INVALID_HANDLE, table->name, reason);
    assert(size == SIZE_MAX);
    expect(table->release(handle), RX_ERR_INVALID_HANDLE, table->name, reason);
}

static void handle_lifetimes(rx_model_handle model, rx_tokenizer_handle tokenizer, rx_bert_handle bert) {
    const float value = 3.5f;
    const size_t dim = 1;
    rx_array_handle array = 0;
    OK(rx_array_from_f32(&value, 1, &dim, 1, RX_DEVICE_CPU, &array));

    const struct HandleTable tables[] = {
        {array, 1, rx_array_size, rx_array_free, "Array"},
        {tokenizer, 8, rx_tokenizer_vocab_size, rx_tokenizer_free, "Tokenizer"},
        {model, VOCAB, rx_model_vocab_size, rx_model_free, "LlamaModel"},
        {new_cache(model), 0, rx_cache_len, rx_cache_free, "KvCache"},
        {bert, EMBEDDING_DIM, rx_bert_embedding_dim, rx_bert_free, "BertModel"},
    };
    rx_array_handle logits = UINT64_MAX;
    REFUSE(rx_model_forward(model, array, prompt, COUNT(prompt), true, &logits),
           RX_ERR_INVALID_HANDLE, "unknown or freed handle");
    assert(logits == UINT64_MAX);

    for (size_t i = 0; i < COUNT(tables); ++i) {
        rejected_handle(&tables[i], 0, "null handle");
        rejected_handle(&tables[i], UINT64_MAX, "unknown");
        for (size_t j = 0; j < COUNT(tables); ++j) {
            if (i != j) rejected_handle(&tables[i], tables[j].handle, "unknown");
        }
    }
    for (size_t i = 0; i < COUNT(tables); ++i) {
        const struct HandleTable *table = &tables[i];
        size_t size = SIZE_MAX;
        expect(table->get_size(table->handle, &size), RX_OK, table->name, NULL);
        assert(size == table->size);
        expect(table->release(table->handle), RX_OK, table->name, NULL);
        rejected_handle(table, table->handle, "unknown or");
    }
}

static void input_validation(const char *model_path, const char *bert_path,
                             rx_bert_handle bert, rx_tokenizer_handle tokenizer) {
    const rx_device_t bad_device = (rx_device_t)2;
    const size_t dim = 1;
    const float value = 1.0f;
    uint64_t unchanged = UINT64_MAX;
    INVALID(rx_array_from_f32(&value, 1, &dim, 1, bad_device, &unchanged), "rx_device_t");
    assert(unchanged == UINT64_MAX);
    INVALID(rx_model_load_gguf(model_path, bad_device, &unchanged), "rx_device_t");
    assert(unchanged == UINT64_MAX);
    INVALID(rx_bert_load_gguf(bert_path, bad_device, &unchanged), "rx_device_t");
    assert(unchanged == UINT64_MAX);
    INVALID(rx_model_load_safetensors(bad_utf8, RX_DEVICE_CPU, &unchanged), "valid UTF-8");
    assert(unchanged == UINT64_MAX);
    INVALID(rx_bert_load_gguf(bad_utf8, RX_DEVICE_CPU, &unchanged), "valid UTF-8");
    assert(unchanged == UINT64_MAX);
    INVALID(rx_tokenizer_from_file(bad_utf8, &unchanged), "valid UTF-8");
    assert(unchanged == UINT64_MAX);
    INVALID(rx_bert_embed(bert, prompt, COUNT(prompt), (rx_pooling_t)4, 0, false, &unchanged), "rx_pooling_t");
    assert(unchanged == UINT64_MAX);
    OK(rx_bert_embed(bert, prompt, COUNT(prompt), RX_POOLING_MEAN, 0, false, &unchanged));
    size_t size = SIZE_MAX;
    OK(rx_array_size(unchanged, &size));
    assert(size == EMBEDDING_DIM);
    OK(rx_array_free(unchanged));

    const char text[] = "RustyMetal fast!";
    const char decoded[] = "rustymetal fast!";
    const uint32_t expected[] = {2, 4, 5, 6, 7, 3};
    const uint32_t untouched[] = {
        UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
    };
    uint32_t ids[COUNT(expected) + 1];
    memcpy(ids, untouched, sizeof(ids));
    size_t len = SIZE_MAX;
    INVALID(rx_tokenizer_encode(tokenizer, bad_utf8, sizeof(bad_utf8) - 1, true,
                                ids, COUNT(ids), &len), "valid UTF-8");
    assert(len == SIZE_MAX && memcmp(ids, untouched, sizeof(ids)) == 0);
    OK(rx_tokenizer_encode(tokenizer, text, sizeof(text) - 1, true, NULL, 0, &len));
    assert(len == COUNT(expected));
    INVALID(rx_tokenizer_encode(tokenizer, text, sizeof(text) - 1, true,
                                ids, COUNT(expected) - 1, &len), "encoded token count");
    assert(len == COUNT(expected) && memcmp(ids, untouched, sizeof(ids)) == 0);
    OK(rx_tokenizer_encode(tokenizer, text, sizeof(text) - 1, true, ids, COUNT(expected), &len));
    assert(len == COUNT(expected) && memcmp(ids, expected, sizeof(expected)) == 0);
    assert(ids[len] == UINT32_MAX);

    char out[sizeof(decoded) + 1];
    char canary[sizeof(out)];
    memset(canary, '!', sizeof(canary));
    memcpy(out, canary, sizeof(out));
    OK(rx_tokenizer_decode(tokenizer, ids, len, true, NULL, 0, &size));
    assert(size == sizeof(decoded) - 1);
    INVALID(rx_tokenizer_decode(tokenizer, ids, len, true, out, size - 1, &size), "decoded byte length");
    assert(size == sizeof(decoded) - 1 && memcmp(out, canary, sizeof(out)) == 0);
    OK(rx_tokenizer_decode(tokenizer, ids, len, true, out, size, &size));
    assert(size == sizeof(decoded) - 1 && out[size] == '!');
    assert(memcmp(out, decoded, size) == 0);
    OK(rx_tokenizer_decode(tokenizer, ids, len, true, out, size + 1, &size));
    assert(size == sizeof(decoded) - 1 && out[size + 1] == '!');
    assert(memcmp(out, decoded, sizeof(decoded)) == 0);
}

static void greedy_capacity(rx_model_handle model) {
    enum { STEPS = 3 };
    const uint32_t untouched[] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t out[STEPS + 1];
    memcpy(out, untouched, sizeof(out));
    size_t len = SIZE_MAX;
    INVALID(rx_model_generate_greedy(model, prompt, COUNT(prompt), STEPS, NULL, 0,
                                     out, STEPS - 1, &len), "out_tokens capacity");
    assert(len == SIZE_MAX && memcmp(out, untouched, sizeof(out)) == 0);
    OK(rx_model_generate_greedy(model, prompt, COUNT(prompt), STEPS, NULL, 0, out, STEPS, &len));
    assert(len == STEPS && out[STEPS] == UINT32_MAX);
    for (size_t i = 0; i < len; ++i) assert(out[i] < VOCAB);
}

static void cache_epochs(rx_model_handle model, rx_model_handle other, const char *adapter,
                         const char *weights_only, const char *config_only) {
    rx_cache_handle cache = new_cache(model);
    rx_cache_handle other_cache = new_cache(other);
    uint32_t base[VOCAB], attached[VOCAB], retry[VOCAB], concurrent[VOCAB];
    read_logits(model, cache, base);
    read_logits(other, other_cache, concurrent);
    assert(memcmp(base, concurrent, sizeof(base)) == 0);
    refused_forward(other, cache, "cache was created for model handle");
    refused_forward(model, other_cache, "cache was created for model handle");
    assert(cache_len(cache) == COUNT(prompt) && cache_len(other_cache) == COUNT(prompt));

    INVALID(rx_model_set_exec_mode(model, (rx_exec_mode_t)2), "rx_exec_mode_t");
    rx_exec_mode_t mode = RX_EXEC_MODE_FAST;
    OK(rx_model_exec_mode(model, &mode));
    assert(mode == RX_EXEC_MODE_EXACT);
    OK(rx_model_set_exec_mode(model, RX_EXEC_MODE_EXACT));
    read_logits(model, cache, retry);
    assert(cache_len(cache) == 2 * COUNT(prompt));

    OK(rx_model_set_exec_mode(model, RX_EXEC_MODE_FAST));
    stale_cache(model, cache);
    OK(rx_model_exec_mode(model, &mode));
    assert(mode == RX_EXEC_MODE_FAST);
    cache = new_cache(model);
    read_logits(model, cache, retry);
    OK(rx_model_set_exec_mode(model, RX_EXEC_MODE_EXACT));
    stale_cache(model, cache);

    cache = new_cache(model);
    OK(rx_model_lora_load(model, adapter));
    stale_cache(model, cache);
    bool has_adapter = false;
    OK(rx_model_has_lora(model, &has_adapter));
    assert(has_adapter);
    cache = new_cache(model);
    read_logits(model, cache, attached);
    assert(memcmp(base, attached, sizeof(base)) != 0);
    OK(rx_cache_free(cache));

    cache = new_cache(model);
    INVALID(rx_model_lora_load(model, weights_only), "not a single PEFT file");
    INVALID(rx_model_lora_load(model, config_only), "not a single PEFT file");
    INVALID(rx_model_lora_load(model, bad_utf8), "valid UTF-8");
    OK(rx_model_has_lora(model, &has_adapter));
    assert(has_adapter);
    read_logits(model, cache, retry);
    assert(cache_len(cache) == COUNT(prompt));
    assert(memcmp(attached, retry, sizeof(retry)) == 0);

    bool detached = false;
    OK(rx_model_lora_detach(model, &detached));
    assert(detached);
    stale_cache(model, cache);
    OK(rx_model_has_lora(model, &has_adapter));
    assert(!has_adapter);
    cache = new_cache(model);
    OK(rx_model_lora_detach(model, &detached));
    assert(!detached);
    read_logits(model, cache, retry);
    assert(memcmp(base, retry, sizeof(base)) == 0);
    OK(rx_cache_free(cache));

    read_logits(other, other_cache, concurrent);
    assert(cache_len(other_cache) == 2 * COUNT(prompt));
    OK(rx_model_free(other));
    rx_array_handle logits = UINT64_MAX;
    REFUSE(rx_model_forward(other, other_cache, prompt, COUNT(prompt), true, &logits),
           RX_ERR_INVALID_HANDLE, "unknown or freed handle");
    assert(logits == UINT64_MAX && cache_len(other_cache) == 2 * COUNT(prompt));
    OK(rx_cache_free(other_cache));
}

int main(int argc, char **argv) {
    assert(argc == 6);
    rx_model_handle model = load_model(argv[1]);
    rx_model_handle other = load_model(argv[1]);
    rx_tokenizer_handle tokenizer = 0;
    rx_bert_handle bert = 0;
    OK(rx_tokenizer_from_gguf(argv[5], &tokenizer));
    OK(rx_bert_load_gguf(argv[5], RX_DEVICE_CPU, &bert));
    input_validation(argv[1], argv[5], bert, tokenizer);
    greedy_capacity(model);
    cache_epochs(model, other, argv[2], argv[3], argv[4]);
    handle_lifetimes(model, tokenizer, bert);
    return 0;
}
