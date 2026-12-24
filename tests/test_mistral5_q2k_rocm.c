/* Mistral 5 Q2_K expert down projection on ROCm: compares the decode kernel
 * with a scalar reference written from the block format, then times it.
 * Run with DS4_ROCM_M5_Q2K_DECODE=0 to check and time the generic kernel. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "ds4_gpu.h"

#define FE 4096u
#define K 10u
#define SLOTS 256u
#define ROW_BYTES (FE / 256u * 84u)

static uint32_t rng = 0x9e3779b9u;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
static float rndf(void) { return (float)(rnd() >> 8) / 8388608.0f - 1.0f; }

static float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31;
    const float m = e ? 1.0f + (h & 1023) / 1024.0f : (h & 1023) / 1024.0f;
    const float v = ldexpf(m, (e ? e : 1) - 15);
    return h & 0x8000 ? -v : v;
}

/* b: 16 scale/min nibble pairs, 64 bytes of codes, d and dmin in binary16. */
static double weight(const uint8_t *row, uint32_t col) {
    const uint8_t *b = row + col / 256u * 84u;
    const uint32_t j = col % 256u;
    uint16_t d, dm;
    memcpy(&d, b + 80, 2);
    memcpy(&dm, b + 82, 2);
    const uint32_t code = (b[16 + j / 128u * 32u + j % 32u] >> (2u * (j % 128u / 32u))) & 3u;
    return (double)half_to_float(d) * (b[j / 16u] & 15) * code -
           (double)half_to_float(dm) * (b[j / 16u] >> 4);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int check(const uint8_t *pool, const ds4_gpu_tensor *gpool, uint32_t T, uint32_t LD, int skip) {
    const uint64_t xn = (uint64_t)T * K * FE;
    float *x = malloc(xn * sizeof(float)), w[2 * K], out[2 * 1024];
    int32_t slot[2 * K];
    if (!x) return 0;
    for (uint64_t i = 0; i < xn; i++) x[i] = rnd() & 1u ? rndf() : 0.0f;
    for (uint32_t i = 0; i < T * K; i++) { slot[i] = (int32_t)(rnd() % SLOTS); w[i] = rndf(); }
    if (skip) slot[3] = -1;
    ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc(xn * sizeof(float)), *gw = ds4_gpu_tensor_alloc(sizeof(w)),
                   *gs = ds4_gpu_tensor_alloc(sizeof(slot)), *go = ds4_gpu_tensor_alloc(sizeof(out));
    int ok = gx && gw && gs && go && ds4_gpu_tensor_write(gx, 0, x, xn * sizeof(float)) &&
             ds4_gpu_tensor_write(gw, 0, w, T * K * sizeof(float)) &&
             ds4_gpu_tensor_write(gs, 0, slot, T * K * sizeof(int32_t)) &&
             ds4_gpu_m5_moe_experts_down_accum_buf_tensor(go, gx, gs, gw, gpool, 10u, T, SLOTS, K, T, FE, LD) &&
             ds4_gpu_synchronize() && ds4_gpu_tensor_read(go, 0, out, (uint64_t)T * LD * sizeof(float));
    double worst = 0.0;
    uint32_t bad = 0;
    for (uint32_t t = 0; ok && t < T; t++) {
        for (uint32_t r = 0; r < LD; r++) {
            double y = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t tk = t * K + k;
                if (slot[tk] < 0) continue;
                const uint8_t *row = pool + ((uint64_t)slot[tk] * LD + r) * ROW_BYTES;
                double v = 0.0;
                for (uint32_t c = 0; c < FE; c++) {
                    const double p = weight(row, c) * x[(uint64_t)tk * FE + c];
                    v += p;
                    mag += fabs(p * w[tk]);
                }
                y += v * w[tk];
            }
            const double err = fabs(out[t * LD + r] - y) / (mag + 1e-30);
            if (err > worst) worst = err;
            if (!(err < 1e-5)) bad++;
        }
    }
    printf("Q2_K down T=%u LD=%u skip=%d: worst relative error %.2e, failures %u/%u %s\n",
           T, LD, skip, worst, bad, T * LD, ok && !bad ? "PASS" : "FAIL");
    if (ok && LD == 768u) {
        double best = 1e9;
        for (int i = 0; i < 40; i++) {
            const double t0 = now_ms();
            for (int j = 0; j < 20; j++) {
                ok = ok && ds4_gpu_m5_moe_experts_down_accum_buf_tensor(go, gx, gs, gw, gpool, 10u, T, SLOTS, K, T, FE, LD);
            }
            ok = ok && ds4_gpu_synchronize();
            const double dt = (now_ms() - t0) / 20.0;
            if (dt < best) best = dt;
        }
        printf("  %.0f us per call, %.1f GB/s of weights\n", best * 1e3, (double)T * K * LD * ROW_BYTES / best / 1e6);
    }
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(go);
    free(x);
    return ok && !bad;
}

/* MXFP4 up projection, 32 columns per block: exponent byte, low codes 0..15,
 * high codes 16..31. The clamp is off, so the output is max(y, 0)^2. */
static double mx_weight(const uint8_t *row, uint32_t col) {
    static const double levels[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const uint8_t *b = row + col / 32u * 17u;
    const uint32_t q = (b[1 + col % 16u] >> (col % 32u / 16u * 4u)) & 15u;
    return ldexp(q & 8u ? -levels[q & 7u] : levels[q & 7u], (int)b[0] - 127);
}

static int check_up(uint32_t T) {
    enum { LDIM = 768, UROW = LDIM / 32 * 17 };
    const uint64_t bytes = (uint64_t)SLOTS * FE * UROW, on = (uint64_t)T * K * FE;
    uint8_t *pool = malloc(bytes);
    float *out = malloc(on * sizeof(float)), x[2 * LDIM];
    int32_t slot[2 * K];
    if (!pool || !out) return 0;
    for (uint64_t i = 0; i < bytes; i += 4) { const uint32_t v = rnd(); memcpy(pool + i, &v, 4); }
    for (uint64_t i = 0; i < bytes; i += 17) pool[i] = (uint8_t)(118u + rnd() % 8u);
    for (uint32_t i = 0; i < T * LDIM; i++) x[i] = rndf();
    for (uint32_t i = 0; i < T * K; i++) slot[i] = (int32_t)(rnd() % SLOTS);
    ds4_gpu_tensor *gp = ds4_gpu_tensor_alloc(bytes), *gx = ds4_gpu_tensor_alloc(sizeof(x)),
                   *gs = ds4_gpu_tensor_alloc(sizeof(slot)), *go = ds4_gpu_tensor_alloc(on * sizeof(float));
#define UP() ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(go, gx, gs, gp, 39u, T, SLOTS, K, T, LDIM, FE, 0.0f)
    int ok = gp && gx && gs && go && ds4_gpu_tensor_write(gp, 0, pool, bytes) &&
             ds4_gpu_tensor_write(gx, 0, x, T * LDIM * sizeof(float)) &&
             ds4_gpu_tensor_write(gs, 0, slot, T * K * sizeof(int32_t)) && UP() &&
             ds4_gpu_synchronize() && ds4_gpu_tensor_read(go, 0, out, on * sizeof(float));
    uint32_t bad = 0;
    double worst = 0.0;
    for (uint64_t i = 0; ok && i < on; i++) {
        const uint8_t *row = pool + ((uint64_t)slot[i / FE] * FE + i % FE) * UROW;
        double y = 0.0, mag = 1e-30;
        for (uint32_t c = 0; c < LDIM; c++) {
            const double p = mx_weight(row, c) * x[i / FE / K * LDIM + c];
            y += p;
            mag += fabs(p);
        }
        const double err = fabs(sqrt(out[i]) - (y > 0.0 ? y : 0.0)) / mag;
        if (err > worst) worst = err;
        if (!(err < 1e-5)) bad++;
    }
    printf("MXFP4 up T=%u: worst relative error %.2e, failures %u/%llu %s\n",
           T, worst, bad, (unsigned long long)on, ok && !bad ? "PASS" : "FAIL");
    double best = 1e9;
    for (int i = 0; ok && i < 40; i++) {
        const double t0 = now_ms();
        for (int j = 0; j < 20; j++) ok = ok && UP();
        ok = ok && ds4_gpu_synchronize();
        const double dt = (now_ms() - t0) / 20.0;
        if (dt < best) best = dt;
    }
    printf("  %.0f us per call, %.1f GB/s of weights\n", best * 1e3, (double)on * UROW / best / 1e6);
#undef UP
    ds4_gpu_tensor_free(gp); ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(go);
    free(pool); free(out);
    return ok && !bad;
}

/* Grouped expert product used when reading a prompt. */
static int check_grouped(uint32_t type, uint32_t T, int up) {
    const uint32_t cols = up ? 768u : FE, rows = 256u, ne = 32u, top = 4u;
    const uint64_t rb = type == 10u ? cols / 256u * 84u : cols / 32u * 17u;
    const uint64_t bytes = (uint64_t)ne * rows * rb, pairs = (uint64_t)T * top;
    const uint64_t xn = (up ? T : pairs) * cols;
    uint8_t *pool = malloc(bytes);
    float *x = malloc(xn * 4), *out = malloc(pairs * rows * 4);
    int32_t *lists = calloc((uint64_t)ne * T, 4), *counts = calloc(ne, 4), *ids = malloc(pairs * 4);
    if (!pool || !x || !out || !lists || !counts || !ids) return 0;
    for (uint64_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t v = rnd(); memcpy(pool + i, &v, 4); }
    if (type == 10u) for (uint64_t i = 0; i < bytes; i += 84) {
        const uint16_t d = (uint16_t)((8u + rnd() % 8u) << 10 | (rnd() & 1023u));
        const uint16_t dm = (uint16_t)((rnd() & 1u) << 15 | (8u + rnd() % 8u) << 10 | (rnd() & 1023u));
        memcpy(pool + i + 80, &d, 2); memcpy(pool + i + 82, &dm, 2);
    } else for (uint64_t i = 0; i < bytes; i += 17) pool[i] = (uint8_t)(118u + rnd() % 8u);
    for (uint64_t i = 0; i < xn; i++) x[i] = rndf();
    for (uint32_t t = 0; t < T; t++) for (uint32_t k = 0; k < top; k++) {
        const uint32_t e = (t + k * 7u + rnd() % 7u) % ne, p = t * top + k;
        ids[p] = (int32_t)((e * 5u) % ne);
        lists[(uint64_t)e * T + (uint32_t)counts[e]++] = (int32_t)p;
    }
    ds4_gpu_tensor *t[6] = {0};
    const void *src[5] = {pool, x, lists, counts, ids};
    const uint64_t len[5] = {bytes, xn * 4, (uint64_t)ne * T * 4, ne * 4u, pairs * 4};
    int ok = 1;
    for (int i = 0; i < 5; i++) ok = ok && (t[i] = ds4_gpu_tensor_alloc(len[i])) && ds4_gpu_tensor_write(t[i], 0, src[i], len[i]);
    ok = ok && (t[5] = ds4_gpu_tensor_alloc(pairs * rows * 4)) &&
         ds4_gpu_m5_expert_mm_tensor(t[5], t[1], t[2], t[3], t[4], t[0], NULL, 0, 0, type, ne, ne, T, top, cols, rows, up, 0.0f) &&
         ds4_gpu_synchronize() && ds4_gpu_tensor_read(t[5], 0, out, pairs * rows * 4);
    uint32_t bad = 0;
    double worst = 0.0;
    for (uint64_t p = 0; ok && p < pairs; p++) for (uint32_t r = 0; r < rows; r += 5u) {
        const uint8_t *row = pool + ((uint64_t)ids[p] * rows + r) * rb;
        const float *xr = x + (up ? p / top : p) * cols;
        double y = 0.0, mag = 1e-30;
        for (uint32_t c = 0; c < cols; c++) {
            const double v = (type == 10u ? weight(row, c) : mx_weight(row, c)) * xr[c];
            y += v; mag += fabs(v);
        }
        const double got = up ? sqrt(out[p * rows + r]) : out[p * rows + r];
        const double err = fabs(got - (up && y < 0.0 ? 0.0 : y)) / mag;
        if (err > worst) worst = err;
        if (!(err < 1e-5)) bad++;
    }
    printf("Grouped type %u T=%u up=%d: worst relative error %.2e, failures %u %s\n", type, T, up, worst, bad, ok && !bad ? "PASS" : "FAIL");
    for (int i = 0; i < 6; i++) ds4_gpu_tensor_free(t[i]);
    free(pool); free(x); free(out); free(lists); free(counts); free(ids);
    return ok && !bad;
}

/* Bulk Q8_0 product. It rounds scaled weights and activations to binary16,
 * so the bound is that of two binary16 roundings, not of FP32. */
static int check_q8(uint32_t T, uint32_t cols, uint32_t rows) {
    const uint64_t rb = cols / 32u * 34u, bytes = ((uint64_t)rows * rb + 4095u) & ~UINT64_C(4095);
    FILE *f = tmpfile();
    uint8_t *w = MAP_FAILED;
    if (f && !ftruncate(fileno(f), (off_t)bytes)) w = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fileno(f), 0);
    float *x = malloc((uint64_t)T * cols * 4), *out = malloc((uint64_t)T * rows * 4);
    if (w == MAP_FAILED || !x || !out) return 0;
    for (uint64_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t v = rnd(); memcpy(w + i, &v, 4); }
    for (uint64_t i = 0; i < (uint64_t)rows * rb; i += 34) {
        const uint16_t d = (uint16_t)((5u + rnd() % 4u) << 10 | (rnd() & 1023u));
        memcpy(w + i, &d, 2);
    }
    for (uint64_t i = 0; i < (uint64_t)T * cols; i++) x[i] = rndf();
    ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * cols * 4), *go = ds4_gpu_tensor_alloc((uint64_t)T * rows * 4);
    int ok = gx && go && ds4_gpu_set_model_fd(fileno(f)) && ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * cols * 4) &&
             ds4_gpu_qwen4_matmul_q8_0_tensor(go, w, bytes, 0, cols, rows, gx, T) &&
             ds4_gpu_synchronize() && ds4_gpu_tensor_read(go, 0, out, (uint64_t)T * rows * 4);
    uint32_t bad = 0;
    double worst = 0.0;
    for (uint32_t t = 0; ok && t < T; t += 3u) for (uint32_t r = 0; r < rows; r += 7u) {
        double y = 0.0, mag = 1e-30;
        for (uint32_t c = 0; c < cols; c++) {
            const uint8_t *b = w + (uint64_t)r * rb + c / 32u * 34u;
            uint16_t d;
            memcpy(&d, b, 2);
            const double v = (double)half_to_float(d) * (int8_t)b[2u + c % 32u] * x[(uint64_t)t * cols + c];
            y += v; mag += fabs(v);
        }
        const double err = fabs(out[(uint64_t)t * rows + r] - y) / mag;
        if (err > worst) worst = err;
        if (!(err < 1e-3)) bad++;
    }
    printf("Bulk Q8_0 T=%u %ux%u: worst relative error %.2e, failures %u %s\n", T, cols, rows, worst, bad, ok && !bad ? "PASS" : "FAIL");
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(go);
    munmap(w, bytes); fclose(f); free(x); free(out);
    return ok && !bad;
}

int main(void) {
    const uint64_t bytes = (uint64_t)SLOTS * 1024u * ROW_BYTES;
    uint8_t *pool = malloc(bytes);
    if (!pool || !ds4_gpu_init()) return 1;
    for (uint64_t i = 0; i < bytes; i += 4) { const uint32_t v = rnd(); memcpy(pool + i, &v, 4); }
    for (uint64_t i = 0; i < bytes; i += 84) {
        /* Small finite scales: exponent 8..15, either sign for dmin. */
        const uint16_t d = (uint16_t)((8u + rnd() % 8u) << 10 | (rnd() & 1023u));
        const uint16_t m = (uint16_t)((rnd() & 1u) << 15 | (8u + rnd() % 8u) << 10 | (rnd() & 1023u));
        memcpy(pool + i + 80, &d, 2);
        memcpy(pool + i + 82, &m, 2);
    }
    ds4_gpu_tensor *g = ds4_gpu_tensor_alloc(bytes);
    int ok = g && ds4_gpu_tensor_write(g, 0, pool, bytes);
    ok = ok && check(pool, g, 1, 768, 0);
    ok = ok && check(pool, g, 2, 768, 0);
    ok = ok && check(pool, g, 1, 768, 1);
    ok = ok && check(pool, g, 2, 766, 1);
    ok = check_up(1) && ok;
    ok = check_up(2) && ok;
    ok = check_grouped(10u, 100, 0) && ok;
    ok = check_grouped(10u, 530, 0) && ok;
    ok = check_grouped(39u, 100, 1) && ok;
    ok = check_grouped(39u, 530, 1) && ok;
    ok = check_q8(33, 768, 72) && ok;
    ok = check_q8(100, 3072, 200) && ok;
    ok = check_q8(230, 1536, 1100) && ok;
    ds4_gpu_tensor_free(g);
    ds4_gpu_cleanup();
    free(pool);
    printf("Mistral 5 Q2_K ROCm: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
