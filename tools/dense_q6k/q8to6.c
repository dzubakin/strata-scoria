// q8to6 SRC DST OFFSET NELEM ROWLEN: read NELEM Q8_0 values at OFFSET of SRC, requantize them to Q6_K with ggml's
// reference rounding (quantize_row_q6_K_ref, no imatrix) and write the Q6_K blocks at OFFSET of DST. ROWLEN (a
// multiple of 256) is the row length; Q6_K blocks never cross a row. Prints the relative RMS error of the Q6_K values
// against the Q8_0 values, and checks the library's Q8_0 dequantization against an own one (the fp16 path).
// Build: gcc -O2 -o q8to6 q8to6.c <libggml-base.a> -lstdc++ -lm -lpthread
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void dequantize_row_q8_0(const void* x, float* y, int64_t k);
void dequantize_row_q6_K(const void* x, float* y, int64_t k);
void quantize_row_q6_K_ref(const float* x, void* y, int64_t k);

static float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        float f = ldexpf((float) m, -24);
        return s ? -f : f;
    }
    if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int rd(int fd, void* p, size_t n, off_t off) {
    for (size_t got = 0; got < n;) {
        ssize_t r = pread(fd, (char*) p + got, n - got, off + (off_t) got);
        if (r <= 0) return -1;
        got += (size_t) r;
    }
    return 0;
}

static int wr(int fd, const void* p, size_t n, off_t off) {
    for (size_t put = 0; put < n;) {
        ssize_t r = pwrite(fd, (const char*) p + put, n - put, off + (off_t) put);
        if (r <= 0) return -1;
        put += (size_t) r;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: q8to6 SRC DST OFFSET NELEM ROWLEN\n");
        return 2;
    }
    const off_t off = (off_t) strtoull(argv[3], NULL, 10);
    const int64_t n = strtoll(argv[4], NULL, 10), row = strtoll(argv[5], NULL, 10);
    if (n <= 0 || row <= 0 || row % 256 || n % row) {
        fprintf(stderr, "q8to6: NELEM %lld / ROWLEN %lld: need ROWLEN %% 256 == 0 and NELEM %% ROWLEN == 0\n",
                (long long) n, (long long) row);
        return 2;
    }
    const int src = open(argv[1], O_RDONLY), dst = open(argv[2], O_WRONLY);
    if (src < 0 || dst < 0) {
        perror("q8to6: open");
        return 1;
    }
    const size_t q8_bytes = (size_t) (n / 32 * 34), q6_bytes = (size_t) (n / 256 * 210);
    uint8_t* q8 = malloc(q8_bytes);
    uint8_t* q6 = malloc(q6_bytes);
    float* f = malloc((size_t) n * sizeof(float));
    float* g = malloc((size_t) n * sizeof(float));
    if (!q8 || !q6 || !f || !g) {
        fprintf(stderr, "q8to6: out of memory\n");
        return 1;
    }
    if (rd(src, q8, q8_bytes, off)) {
        perror("q8to6: read");
        return 1;
    }
    dequantize_row_q8_0(q8, f, n);
    for (int64_t b = 0; b < n / 32; b += 4099) {   // spot check of the fp16 path
        uint16_t h;
        memcpy(&h, q8 + b * 34, 2);
        const float d = half_to_float(h);
        for (int j = 0; j < 32; ++j) {
            const float v = d * (float) (int8_t) q8[b * 34 + 2 + j];
            if (v != f[b * 32 + j]) {
                fprintf(stderr, "q8to6: Q8_0 dequant mismatch at block %lld: lib %g own %g\n", (long long) b,
                        f[b * 32 + j], v);
                return 1;
            }
        }
    }
    const size_t row_q6 = (size_t) (row / 256 * 210);
    for (int64_t r = 0; r < n / row; ++r) quantize_row_q6_K_ref(f + r * row, q6 + (size_t) r * row_q6, row);
    dequantize_row_q6_K(q6, g, n);
    double se = 0.0, s2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = (double) g[i] - (double) f[i];
        se += e * e;
        s2 += (double) f[i] * (double) f[i];
    }
    if (wr(dst, q6, q6_bytes, off)) {
        perror("q8to6: write");
        return 1;
    }
    if (fsync(dst)) perror("q8to6: fsync");
    printf("rel_rms %.6f q8_bytes %zu q6_bytes %zu\n", s2 > 0 ? sqrt(se / s2) : 0.0, q8_bytes, q6_bytes);
    return 0;
}
