/*
 * Reproducible ARMv8.2-A FEAT_FP16 hardware binary16 oracle for EXL2
 * pre-shuffle serialized reconstruction (`turboderp-org/exllamav2` commit
 * `7dc12af3a81f34ac3f27cd7602ed539b638933ca`: `adaptivegptq.py:565-672`,
 * `ext.py:301-350`, `qdq_util.cuh:22-39`, `q_matrix.cu:349-430`).
 *
 * Build (Apple Silicon / ARMv8.2-A+FP16):
 *   cc -O2 -Wall -Wextra -Werror -march=armv8.2-a+fp16 \
 *      crates/reference/tests/fixtures/transcode/exl2/oracle_hw_fp16.c \
 *      -o /tmp/exl2_oracle_hw_fp16
 * Verify frozen fixtures:
 *   /tmp/exl2_oracle_hw_fp16 --verify crates/reference/tests/fixtures/transcode/exl2
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__aarch64__) || !defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
#error "Compile with -march=armv8.2-a+fp16 on an ARM64 FEAT_FP16 host"
#endif

#define EXL2_K 192
#define EXL2_N 257
#define EXL2_NPAD 288
#define EXL2_G 6
#define EXL2_KPRIME 28

static inline _Float16 bits_to_f16(uint16_t b) {
    _Float16 h;
    memcpy(&h, &b, sizeof(h));
    return h;
}

static inline uint16_t f16_to_bits(_Float16 h) {
    uint16_t b;
    memcpy(&b, &h, sizeof(b));
    return b;
}

static inline uint16_t hmul(uint16_t a, uint16_t b) {
    _Float16 ra = bits_to_f16(a), rb = bits_to_f16(b), r;
    __asm__("fmul %h0, %h1, %h2" : "=w"(r) : "w"(ra), "w"(rb));
    return f16_to_bits(r);
}

static inline uint16_t i16_to_h(int16_t x) {
    _Float16 r = (_Float16)x;
    return f16_to_bits(r);
}

static uint64_t splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fnv1a64_u16_le(const uint16_t *v, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        uint8_t lo = (uint8_t)(v[i] & 0xffu);
        uint8_t hi = (uint8_t)(v[i] >> 8);
        h = (h ^ lo) * 0x00000100000001b3ULL;
        h = (h ^ hi) * 0x00000100000001b3ULL;
    }
    return h;
}

static int check_or_write(const char *dir, const char *name, const uint8_t *buf, size_t nbytes,
                          int generate) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (generate) {
        FILE *f = fopen(path, "wb");
        if (!f || fwrite(buf, 1, nbytes, f) != nbytes) {
            fprintf(stderr, "write failed: %s\n", path);
            if (f) fclose(f);
            return 1;
        }
        fclose(f);
        return 0;
    }
    FILE *f = fopen(path, "rb");
    uint8_t *got = (uint8_t *)malloc(nbytes);
    int bad = (!f || !got || fread(got, 1, nbytes, f) != nbytes || fgetc(f) != EOF ||
               memcmp(got, buf, nbytes) != 0);
    if (bad) fprintf(stderr, "MISMATCH: %s\n", path);
    if (f) fclose(f);
    free(got);
    return bad;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "--verify") != 0 && strcmp(argv[1], "--generate") != 0)) {
        fprintf(stderr, "usage: %s <--verify|--generate> <fixture_dir>\n", argv[0]);
        return 2;
    }
    int gen = strcmp(argv[1], "--generate") == 0;
    const char *dir = argv[2];

    uint64_t fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    if ((fpcr & (1ULL << 19)) != 0) {
        fprintf(stderr, "FPCR.FZ16 must be 0 (got fpcr=0x%llx)\n", (unsigned long long)fpcr);
        return 1;
    }
    if (hmul(0x0100u, 0x1c00u) != 0x0001u || hmul(0x0080u, 0x1c00u) != 0x0000u ||
        hmul(0x0081u, 0x1c00u) != 0x0001u) {
        fprintf(stderr, "hardware binary16 subnormal self-check failed\n");
        return 1;
    }

    const uint16_t q_groups[EXL2_G * 2] = {8, 0, 6, 8, 5, 14, 4, 19, 3, 23, 2, 26};
    /* All 6 rates have nonzero scales (5-bit group uses 0x3c01 -> h=0x1c01). */
    const uint16_t q_scale_max[EXL2_G] = {0x3c00u, 0x0100u, 0x3c01u, 0x0081u, 0x3400u, 0xba00u};

    uint64_t rng = 0xE212000020261231ULL;
    uint32_t q_weight[EXL2_KPRIME * EXL2_NPAD];
    for (int i = 0; i < EXL2_KPRIME * EXL2_NPAD; i++) q_weight[i] = (uint32_t)splitmix64(&rng);
    uint32_t q_scale[EXL2_G * (EXL2_NPAD / 8)];
    for (int i = 0; i < EXL2_G * (EXL2_NPAD / 8); i++) q_scale[i] = (uint32_t)splitmix64(&rng);
    int32_t q_invperm[EXL2_K];
    int packed_to_logical[EXL2_K];
    for (int k = 0; k < EXL2_K; k++) {
        int p = (k * 37 + 13) % EXL2_K;
        q_invperm[k] = p;
        packed_to_logical[p] = k;
    }

    uint16_t expected_nk[EXL2_N * EXL2_K];
    for (int c = 0; c < EXL2_N; c++) {
        int decoded_acc = 0;
        for (int g = 0; g < EXL2_G; g++) {
            int b = (int)q_groups[2 * g];
            int start = (int)q_groups[2 * g + 1];
            int end = (g + 1 < EXL2_G) ? (int)q_groups[2 * (g + 1) + 1] : EXL2_KPRIME;
            int rows = ((end - start) * 32) / b;
            /* Point 1: h = RN16(raw_max * 2^-8), preserving subnormals. */
            uint16_t h = hmul(q_scale_max[g], 0x1c00u);
            /* Point 2: s = RN16(((nibble + 1)^2) * h). */
            uint32_t sw = q_scale[g * (EXL2_NPAD / 8) + c / 8];
            int16_t nib = (int16_t)((sw >> (4 * (c % 8))) & 0x0fu);
            int16_t sq = (int16_t)((nib + 1) * (nib + 1));
            uint16_t s = hmul(i16_to_h(sq), h);
            int16_t half_center = (int16_t)(1 << (b - 1));
            uint32_t mask = (1u << b) - 1u;
            for (int j = 0; j < rows; j++) {
                int bp = j * b;
                int pr = start + bp / 32;
                int bo = bp % 32;
                uint32_t w0 = q_weight[pr * EXL2_NPAD + c];
                uint32_t code;
                if (bo + b <= 32) {
                    code = (w0 >> bo) & mask;
                } else {
                    uint32_t w1 = q_weight[(pr + 1) * EXL2_NPAD + c];
                    code = ((w0 >> bo) | (w1 << (32 - bo))) & mask;
                }
                /* Point 3: v = RN16((code - 2^(b-1)) * s). */
                uint16_t v = hmul(i16_to_h((int16_t)((int)code - (int)half_center)), s);
                int logical_k = packed_to_logical[decoded_acc + j];
                expected_nk[c * EXL2_K + logical_k] = v;
            }
            decoded_acc += rows;
        }
    }

    int fail = 0;
    fail |= check_or_write(dir, "q_weight.bin", (const uint8_t *)q_weight, sizeof(q_weight), gen);
    fail |= check_or_write(dir, "q_groups.bin", (const uint8_t *)q_groups, sizeof(q_groups), gen);
    fail |= check_or_write(dir, "q_scale.bin", (const uint8_t *)q_scale, sizeof(q_scale), gen);
    fail |= check_or_write(dir, "q_scale_max.bin", (const uint8_t *)q_scale_max, sizeof(q_scale_max), gen);
    fail |= check_or_write(dir, "q_invperm.bin", (const uint8_t *)q_invperm, sizeof(q_invperm), gen);
    fail |= check_or_write(dir, "expected_nk.bin", (const uint8_t *)expected_nk, sizeof(expected_nk), gen);

    printf("EXL2 expected_nk FNV-1a-64=0x%016llx\n",
           (unsigned long long)fnv1a64_u16_le(expected_nk, EXL2_N * EXL2_K));
    if (fail) {
        fprintf(stderr, "EXL2 hardware FP16 oracle FAILED\n");
        return 1;
    }
    printf("EXL2 hardware FP16 oracle: ALL CHECKS PASSED (0-ULP)\n");
    return 0;
}
