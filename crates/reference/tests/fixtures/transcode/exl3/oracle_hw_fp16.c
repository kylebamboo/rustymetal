/*
 * Reproducible ARMv8.2-A FEAT_FP16 hardware binary16 oracle for EXL3 scalar
 * fallback reconstruction (`turboderp-org/exllamav3` commit
 * `a7c9ade2940f58281d77a556699ccb3c1bfe8454`: `codebook.cuh:69-102`,
 * `pack.cu:28-56,121-135`, `exl3_dq.cuh:15-29,267-319`,
 * `reconstruct.cu:622-752`, `hadamard_inner.cuh:164-174`).
 *
 * Build (Apple Silicon / ARMv8.2-A+FP16):
 *   cc -O2 -Wall -Wextra -Werror -march=armv8.2-a+fp16 \
 *      crates/reference/tests/fixtures/transcode/exl3/oracle_hw_fp16.c \
 *      -o /tmp/exl3_oracle_hw_fp16
 * Verify frozen fixtures:
 *   /tmp/exl3_oracle_hw_fp16 --verify crates/reference/tests/fixtures/transcode/exl3
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__aarch64__) || !defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
#error "Compile with -march=armv8.2-a+fp16 on an ARM64 FEAT_FP16 host"
#endif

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

static inline uint16_t hadd(uint16_t a, uint16_t b) {
    _Float16 ra = bits_to_f16(a), rb = bits_to_f16(b), r;
    __asm__("fadd %h0, %h1, %h2" : "=w"(r) : "w"(ra), "w"(rb));
    return f16_to_bits(r);
}

static inline uint16_t hsub(uint16_t a, uint16_t b) {
    _Float16 ra = bits_to_f16(a), rb = bits_to_f16(b), r;
    __asm__("fsub %h0, %h1, %h2" : "=w"(r) : "w"(ra), "w"(rb));
    return f16_to_bits(r);
}

static inline uint16_t hmul(uint16_t a, uint16_t b) {
    _Float16 ra = bits_to_f16(a), rb = bits_to_f16(b), r;
    __asm__("fmul %h0, %h1, %h2" : "=w"(r) : "w"(ra), "w"(rb));
    return f16_to_bits(r);
}

static inline uint16_t hfma(uint16_t a, uint16_t b, uint16_t c) {
    _Float16 ra = bits_to_f16(a), rb = bits_to_f16(b), rc = bits_to_f16(c), r;
    __asm__("fmadd %h0, %h1, %h2, %h3" : "=w"(r) : "w"(ra), "w"(rb), "w"(rc));
    return f16_to_bits(r);
}

static inline float h2f(uint16_t a) {
    _Float16 ra = bits_to_f16(a);
    float r;
    __asm__("fcvt %s0, %h1" : "=w"(r) : "w"(ra));
    return r;
}

static inline uint16_t f2h(float a) {
    _Float16 r;
    __asm__("fcvt %h0, %s1" : "=w"(r) : "w"(a));
    return f16_to_bits(r);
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

static uint64_t splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void build_lut(int cb, uint16_t lut[65536]) {
    for (uint32_t x = 0; x < 65536; x++) {
        if (cb == 0) { /* ThreeInst */
            uint32_t t = x * 89226354u + 64248484u;
            t = (t & 0x8fff8fffu) ^ 0x3b603b60u;
            lut[x] = hadd((uint16_t)(t & 0xffffu), (uint16_t)(t >> 16));
        } else if (cb == 1) { /* Mcg */
            uint32_t t = x * 0xCBAC1FEDu;
            t = (t & 0x8fff8fffu) ^ 0x3b603b60u;
            lut[x] = hadd((uint16_t)(t & 0xffffu), (uint16_t)(t >> 16));
        } else { /* Mul1 */
            uint32_t t = x * 0x83DCD12Du;
            uint32_t bsum = (t & 0xffu) + ((t >> 8) & 0xffu) +
                            ((t >> 16) & 0xffu) + ((t >> 24) & 0xffu);
            uint16_t a = (uint16_t)(0x6400u + bsum);
            lut[x] = hfma(a, 0x1eeeu, 0xc931u);
        }
    }
}

static void build_lane_perm(uint8_t pr[256], uint8_t pc[256]) {
    for (int l = 0; l < 32; l++) {
        uint8_t r = (uint8_t)(2 * (l % 4));
        uint8_t rows[4] = {r, (uint8_t)(r + 1), (uint8_t)(r + 8), (uint8_t)(r + 9)};
        uint8_t c0 = (uint8_t)(l / 4);
        for (int j = 0; j < 8; j++) {
            pr[8 * l + j] = rows[j & 3];
            pc[8 * l + j] = (j < 4) ? c0 : (uint8_t)(c0 + 8);
        }
    }
}

static inline uint32_t read_le_u32(const uint8_t *p, size_t widx) {
    const uint8_t *q = p + widx * 4;
    return (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
}

static uint16_t state_at(const uint8_t *sub, int two_k, int i) {
    int w = 8 * two_k;
    int period = 16 * w;
    int wcount = w / 2;
    int end = ((two_k & 1) == 0) ? (i + 1) * (two_k / 2)
                                 : (i + 1) * (two_k / 2) + (i + 1) / 2;
    int start = (period + end - 16) % period;
    int widx = start / 32;
    int boff = start % 32;
    uint32_t w0 = read_le_u32(sub, (size_t)widx);
    if (boff <= 16) {
        return (uint16_t)((w0 >> (16 - boff)) & 0xffffu);
    }
    uint32_t w1 = read_le_u32(sub, (size_t)((widx + 1) % wcount));
    return (uint16_t)(((w0 << (boff - 16)) | (w1 >> (48 - boff))) & 0xffffu);
}

static void fwht_128_norm(uint16_t v[128], int right_axis) {
    if (right_axis) {
        for (int i = 0; i < 128; i += 4) {
            float x0 = h2f(v[i]), x1 = h2f(v[i + 1]), x2 = h2f(v[i + 2]), x3 = h2f(v[i + 3]);
            float s0 = x0 + x1, d0 = x0 - x1, s1 = x2 + x3, d1 = x2 - x3;
            v[i] = f2h(s0 + s1);
            v[i + 1] = f2h(d0 + d1);
            v[i + 2] = f2h(s0 - s1);
            v[i + 3] = f2h(d0 - d1);
        }
    } else {
        for (int i = 0; i < 128; i += 4) {
            uint16_t x0 = v[i], x1 = v[i + 1], x2 = v[i + 2], x3 = v[i + 3];
            uint16_t s0 = hadd(x0, x1), d0 = hsub(x0, x1);
            uint16_t s1 = hadd(x2, x3), d1 = hsub(x2, x3);
            v[i] = hadd(s0, s1);
            v[i + 1] = hadd(d0, d1);
            v[i + 2] = hsub(s0, s1);
            v[i + 3] = hsub(d0, d1);
        }
    }
    for (int i = 0; i < 128; i++) v[i] = hmul(v[i], 0x2da8u);
    const int masks[5] = {4, 8, 16, 32, 64};
    for (int s = 0; s < 5; s++) {
        int m = masks[s];
        uint16_t prev[128];
        memcpy(prev, v, sizeof(prev));
        for (int idx = 0; idx < 128; idx++) {
            uint16_t own = (idx & m) ? (uint16_t)(prev[idx] ^ 0x8000u) : prev[idx];
            v[idx] = hadd(own, prev[idx ^ m]);
        }
    }
}

static void decode_tile(const uint8_t *trellis, int n_tiles, int k0, int n0, int two_k,
                        const uint16_t lut[65536], const uint16_t suh[128],
                        const uint16_t svh[128], const uint8_t pr[256], const uint8_t pc[256],
                        uint16_t out_nk[16384]) {
    uint16_t tile[16384];
    int sub_bytes = 16 * two_k;
    for (int tr = 0; tr < 8; tr++) {
        for (int tc = 0; tc < 8; tc++) {
            size_t sub_idx = (size_t)(k0 / 16 + tr) * (size_t)n_tiles + (size_t)(n0 / 16 + tc);
            const uint8_t *sub = trellis + sub_idx * (size_t)sub_bytes;
            for (int i = 0; i < 256; i++) {
                uint16_t st = state_at(sub, two_k, i);
                tile[(tr * 16 + pr[i]) * 128 + (tc * 16 + pc[i])] = lut[st];
            }
        }
    }
    uint16_t vec[128];
    for (int c = 0; c < 128; c++) {
        for (int r = 0; r < 128; r++) vec[r] = tile[r * 128 + c];
        fwht_128_norm(vec, 0);
        for (int r = 0; r < 128; r++) tile[r * 128 + c] = vec[r];
    }
    for (int r = 0; r < 128; r++) fwht_128_norm(&tile[r * 128], 1);
    for (int r = 0; r < 128; r++) {
        for (int c = 0; c < 128; c++) {
            uint16_t v = hmul(hmul(tile[r * 128 + c], suh[r]), svh[c]);
            out_nk[c * 128 + r] = v;
        }
    }
}

static void fill_scales(uint64_t *rng, uint16_t out[128]) {
    static const uint16_t specials[12] = {
        0x3c00, 0xbc00, 0x0000, 0x8000, 0x0001, 0x8001,
        0x03ff, 0x0400, 0x3800, 0xb800, 0x4200, 0xc000
    };
    for (int i = 0; i < 128; i++) {
        if (i < 12) {
            out[i] = specials[i];
        } else {
            uint64_t r = splitmix64(rng);
            uint16_t sign = (r & 1u) ? 0x8000u : 0u;
            uint16_t exp = (uint16_t)(10u + ((r >> 1) % 8u));
            uint16_t man = (uint16_t)((r >> 8) & 0x3ffu);
            out[i] = (uint16_t)(sign | (exp << 10) | man);
        }
    }
}

static int check_or_write_u16(const char *dir, const char *name, const uint16_t *data,
                              size_t count, int generate) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    size_t nbytes = count * 2;
    uint8_t *buf = (uint8_t *)malloc(nbytes);
    if (!buf) { fprintf(stderr, "oom\n"); return 1; }
    for (size_t i = 0; i < count; i++) {
        buf[2 * i] = (uint8_t)(data[i] & 0xffu);
        buf[2 * i + 1] = (uint8_t)(data[i] >> 8);
    }
    int rc = 0;
    if (generate) {
        FILE *f = fopen(path, "wb");
        if (!f || fwrite(buf, 1, nbytes, f) != nbytes) {
            fprintf(stderr, "write failed: %s\n", path);
            rc = 1;
        }
        if (f) fclose(f);
    } else {
        FILE *f = fopen(path, "rb");
        uint8_t *got = (uint8_t *)malloc(nbytes);
        if (!f || !got || fread(got, 1, nbytes, f) != nbytes || fgetc(f) != EOF ||
            memcmp(got, buf, nbytes) != 0) {
            fprintf(stderr, "MISMATCH: %s\n", path);
            rc = 1;
        }
        if (f) fclose(f);
        free(got);
    }
    free(buf);
    return rc;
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
    if (hfma(0x2401u, 0x27feu, 0x3c01u) != 0x3c01u || hmul(0x0100u, 0x1c00u) != 0x0001u) {
        fprintf(stderr, "hardware binary16 self-check failed\n");
        return 1;
    }

    uint16_t luts[3][65536];
    const char *lut_files[3] = {"lut_threeinst.bin", "lut_mcg.bin", "lut_mul1.bin"};
    const char *cb_names[3] = {"ThreeInst", "Mcg", "Mul1"};
    int fail = 0;
    for (int cb = 0; cb < 3; cb++) {
        build_lut(cb, luts[cb]);
        fail |= check_or_write_u16(dir, lut_files[cb], luts[cb], 65536, gen);
        printf("LUT %-9s FNV-1a-64=0x%016llx\n",
               cb_names[cb], (unsigned long long)fnv1a64_u16_le(luts[cb], 65536));
    }

    uint8_t pr[256], pc[256];
    build_lane_perm(pr, pc);

    const int rates_int[8] = {2, 4, 6, 8, 10, 12, 14, 16};
    const int rates_mul1[11] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
    uint16_t out[16384];
    for (int cb = 0; cb < 3; cb++) {
        const int *rates = (cb == 2) ? rates_mul1 : rates_int;
        int nr = (cb == 2) ? 11 : 8;
        for (int ri = 0; ri < nr; ri++) {
            int two_k = rates[ri];
            size_t tbytes = 64u * 16u * (size_t)two_k;
            uint8_t *trellis = (uint8_t *)malloc(tbytes);
            uint64_t rng = 0xE313000000000000ULL ^ ((uint64_t)cb << 32) ^
                           ((uint64_t)two_k << 16) ^ 0x5a5aULL;
            for (size_t i = 0; i < tbytes; i++) trellis[i] = (uint8_t)(splitmix64(&rng) & 0xffu);
            uint16_t suh[128], svh[128];
            fill_scales(&rng, suh);
            fill_scales(&rng, svh);
            decode_tile(trellis, 8, 0, 0, two_k, luts[cb], suh, svh, pr, pc, out);
            free(trellis);
            printf("TILE %-9s 2k=%2d FNV-1a-64=0x%016llx\n",
                   cb_names[cb], two_k, (unsigned long long)fnv1a64_u16_le(out, 16384));

            const char *fname = NULL;
            if (cb == 0 && two_k == 2) fname = "tile_threeinst_2k2.out.bin";
            else if (cb == 1 && two_k == 14) fname = "tile_mcg_2k14.out.bin";
            else if (cb == 2 && two_k == 3) fname = "tile_mul1_2k3.out.bin";
            else if (cb == 2 && two_k == 5) fname = "tile_mul1_2k5.out.bin";
            else if (cb == 2 && two_k == 7) fname = "tile_mul1_2k7.out.bin";
            else if (cb == 2 && two_k == 8) fname = "tile_mul1_2k8.out.bin";
            if (fname) fail |= check_or_write_u16(dir, fname, out, 16384, gen);
        }
    }

    /* 256x256 legacy sign carrier case at offset (128, 128), Mul1, 2k=5 (W=40). */
    size_t pbytes = 16u * 16u * 80u;
    uint8_t *ptrellis = (uint8_t *)malloc(pbytes);
    uint64_t rng = 0xCAFEBABE25625600ULL;
    for (size_t i = 0; i < pbytes; i++) ptrellis[i] = (uint8_t)(splitmix64(&rng) & 0xffu);
    uint16_t su_w[16], sv_w[16], suh[128], svh[128];
    for (int i = 0; i < 16; i++) {
        su_w[i] = (uint16_t)splitmix64(&rng);
        sv_w[i] = (uint16_t)splitmix64(&rng);
    }
    su_w[8] = (uint16_t)((su_w[8] & 0x7ffeu) | 0x0001u);
    sv_w[8] = (uint16_t)((sv_w[8] & 0x7ffeu) | 0x8000u);
    for (int w = 0; w < 8; w++) {
        for (int b = 0; b < 16; b++) {
            suh[w * 16 + b] = ((su_w[8 + w] >> b) & 1u) ? 0xbc00u : 0x3c00u;
            svh[w * 16 + b] = ((sv_w[8 + w] >> b) & 1u) ? 0xbc00u : 0x3c00u;
        }
    }
    decode_tile(ptrellis, 16, 128, 128, 5, luts[2], suh, svh, pr, pc, out);
    free(ptrellis);
    fail |= check_or_write_u16(dir, "plane256_mul1_2k5_off128_128.out.bin", out, 16384, gen);
    printf("PLANE256 off(128,128) FNV-1a-64=0x%016llx\n",
           (unsigned long long)fnv1a64_u16_le(out, 16384));

    if (fail) {
        fprintf(stderr, "EXL3 hardware FP16 oracle FAILED\n");
        return 1;
    }
    printf("EXL3 hardware FP16 oracle: ALL CHECKS PASSED (0-ULP)\n");
    return 0;
}
