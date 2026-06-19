/*
 * Unit test for Q3_K block layout, scale unpacking, and dot product.
 * Build:  cc -O2 -Wall -Wextra -std=c99 -o tests/test_q3k_dot tests/test_q3k_dot.c -lm -pthread
 * Run:    ./tests/test_q3k_dot
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QK_K 256

typedef struct {
    uint8_t  hmask[QK_K / 8];
    uint8_t  qs[QK_K / 4];
    uint8_t  scales[12];
    uint16_t d;
} block_q3_K;

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
} block_q8_K;

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x03ff;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ff;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline void q3_k_get_scales(const uint8_t *q, uint8_t *scales) {
    for (int i = 0; i < 4; i++) {
        scales[i +  0] = (uint8_t)((q[i + 0] & 0x0f) | ((q[i + 8] & 0x03) << 4));
        scales[i +  4] = (uint8_t)((q[i + 4] & 0x0f) | ((q[i + 8] & 0x0c) << 2));
        scales[i +  8] = (uint8_t)((q[i + 0] >> 4)   | ((q[i + 8] & 0x30)     ));
        scales[i + 12] = (uint8_t)((q[i + 4] >> 4)   | ((q[i + 8] & 0xc0) >> 2));
    }
}

static void q3_k_pack_scales(const uint8_t *src, uint8_t *dst) {
    memset(dst, 0, 12);
    for (int i = 0; i < 4; i++) {
        dst[i + 0] = (uint8_t)((src[i + 0] & 0x0f) | ((src[i + 8] & 0x0f) << 4));
        dst[i + 4] = (uint8_t)((src[i + 4] & 0x0f) | ((src[i + 12] & 0x0f) << 4));
        dst[i + 8] = (uint8_t)(((src[i + 0] >> 4) & 3) |
                               (((src[i + 4] >> 4) & 3) << 2) |
                               (((src[i + 8] >> 4) & 3) << 4) |
                               (((src[i + 12] >> 4) & 3) << 6));
    }
}

static void vec_dot_q3_K_q8_K(int n, float *s, const block_q3_K *x, const block_q8_K *y) {
    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * f16_to_f32(x[i].d);
        const int8_t *q8 = y[i].qs;
        const uint8_t *q3 = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        uint8_t scales[16];
        uint8_t m = 1;
        int is = 0;

        q3_k_get_scales(x[i].scales, scales);

        for (int n128 = 0; n128 < QK_K; n128 += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                const int sc0 = (int)scales[is++] - 32;
                int isum0 = 0;
                for (int l = 0; l < 16; l++) {
                    int q = (q3[l] >> shift) & 3;
                    q -= (hm[l] & m) ? 0 : 4;
                    isum0 += q * (int)q8[l];
                }
                sumf += d * (float)(sc0 * isum0);

                const int sc1 = (int)scales[is++] - 32;
                int isum1 = 0;
                for (int l = 0; l < 16; l++) {
                    int q = (q3[l + 16] >> shift) & 3;
                    q -= (hm[l + 16] & m) ? 0 : 4;
                    isum1 += q * (int)q8[l + 16];
                }
                sumf += d * (float)(sc1 * isum1);

                shift += 2;
                m <<= 1;
                q8 += 32;
        }
        q3 += 32;
    }
}

    *s = sumf;
}

static float ref_dot(const block_q3_K *bx, const block_q8_K *by) {
    uint8_t scales[16];
    q3_k_get_scales(bx->scales, scales);

    const float d = by->d * f16_to_f32(bx->d);
    const uint8_t *q3 = bx->qs;
    const uint8_t *hm = bx->hmask;
    const int8_t *q8 = by->qs;
    uint8_t m = 1;
    int is = 0;
    double sum = 0.0;

    for (int n128 = 0; n128 < QK_K; n128 += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            const int sc0 = (int)scales[is++] - 32;
            for (int l = 0; l < 16; l++) {
                int q = (q3[l] >> shift) & 3;
                q -= (hm[l] & m) ? 0 : 4;
                sum += (double)d * (double)sc0 * (double)q * (double)q8[l];
            }

            const int sc1 = (int)scales[is++] - 32;
            for (int l = 0; l < 16; l++) {
                int q = (q3[l + 16] >> shift) & 3;
                q -= (hm[l + 16] & m) ? 0 : 4;
                sum += (double)d * (double)sc1 * (double)q * (double)q8[l + 16];
            }

            shift += 2;
            m <<= 1;
            q8 += 32;
        }
        q3 += 32;
    }

    return (float)sum;
}

static void fill_q3_K(block_q3_K *bx, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < sizeof(bx->hmask); i++) {
        s = s * 1103515245u + 12345u;
        bx->hmask[i] = (uint8_t)(s >> 16);
    }
    for (size_t i = 0; i < sizeof(bx->qs); i++) {
        s = s * 1103515245u + 12345u;
        bx->qs[i] = (uint8_t)(s >> 16);
    }
    uint8_t scales[16];
    for (int i = 0; i < 16; i++) {
        s = s * 1103515245u + 12345u;
        scales[i] = (uint8_t)((s >> 16) & 63);
    }
    q3_k_pack_scales(scales, bx->scales);
    bx->d = (uint16_t)(0x3400u + (seed & 0x03ffu));
}

static void fill_q8_K(block_q8_K *by, uint32_t seed) {
    uint32_t s = seed;
    by->d = ((s & 0xffff) / 65536.0f) * 2.0f + 0.01f;
    for (int i = 0; i < QK_K; i++) {
        s = s * 1103515245u + 12345u;
        by->qs[i] = (int8_t)((s >> 16) & 0xff);
    }
    for (int j = 0; j < QK_K / 16; j++) {
        int32_t sum = 0;
        for (int l = 0; l < 16; l++) sum += (int32_t)by->qs[j * 16 + l];
        by->bsums[j] = (int16_t)sum;
    }
}

static int test_block_sizes(void) {
    int ok = (sizeof(block_q3_K) == 110 && sizeof(block_q8_K) == 292);
    printf("  block sizes: Q3_K=%zu (expect 110), Q8_K=%zu (expect 292): %s\n",
           sizeof(block_q3_K), sizeof(block_q8_K), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_scale_roundtrip(void) {
    uint8_t expected[16];
    uint8_t packed[12];
    uint8_t got[16];
    for (int i = 0; i < 16; i++) expected[i] = (uint8_t)((i * 7 + 5) & 63);

    q3_k_pack_scales(expected, packed);
    q3_k_get_scales(packed, got);

    int ok = 1;
    for (int i = 0; i < 16; i++) {
        if (got[i] != expected[i]) {
            printf("    scale[%d]: expected %u, got %u\n",
                   i, (unsigned)expected[i], (unsigned)got[i]);
            ok = 0;
        }
    }
    printf("  scale roundtrip: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_dot_known(void) {
    block_q3_K bx;
    block_q8_K by;
    uint8_t scales[16];
    memset(&bx, 0, sizeof(bx));
    memset(&by, 0, sizeof(by));

    bx.d = 0x3c00;
    memset(bx.hmask, 0xff, sizeof(bx.hmask));
    memset(bx.qs, 0x55, sizeof(bx.qs));
    for (int i = 0; i < 16; i++) scales[i] = 33;
    q3_k_pack_scales(scales, bx.scales);

    by.d = 1.0f;
    for (int i = 0; i < QK_K; i++) by.qs[i] = 1;
    for (int j = 0; j < QK_K / 16; j++) by.bsums[j] = 16;

    float result = 0.0f;
    vec_dot_q3_K_q8_K(QK_K, &result, &bx, &by);

    const float expected = 256.0f;
    int ok = fabsf(result - expected) < 0.001f;
    printf("  dot known: result=%.1f expected=%.1f: %s\n",
           result, expected, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_dot_reference(void) {
    int ok = 1;
    for (uint32_t seed = 1; seed <= 50; seed++) {
        block_q3_K bx;
        block_q8_K by;
        fill_q3_K(&bx, seed);
        fill_q8_K(&by, seed * 7 + 13);

        float result = 0.0f;
        vec_dot_q3_K_q8_K(QK_K, &result, &bx, &by);
        float expected = ref_dot(&bx, &by);

        const float err = fabsf(result - expected);
        const float rel = fabsf(expected) > 1e-3f ? err / fabsf(expected) : err;
        if (rel > 1e-5f && err > 1e-3f) {
            printf("    seed=%u: result=%.6f expected=%.6f rel_err=%.6f\n",
                   seed, result, expected, rel);
            ok = 0;
        }
    }

    printf("  dot vs reference (50 random blocks): %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(void) {
    int failures = 0;

    printf("Q3_K unit tests:\n");
    failures += test_block_sizes();
    failures += test_scale_roundtrip();
    failures += test_dot_known();
    failures += test_dot_reference();

    printf("\n%d/%d tests passed\n", 4 - failures, 4);
    return failures ? 1 : 0;
}
