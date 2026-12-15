// tests/cuda/mxfp8_quant_test.cu - the MXFP8 dense prompt path (STRATA_PF_MXFP8): the vector quantize and the direct
// Q5_K weight kernel give the bytes of the scalar route; a T that is no multiple of 16 gets its tail rows, and no
// element outside its N x T block of Y changes. Exit 77 off sm_120 / sm_121 or without the cuBLASLt MXFP8 build.
#include "strata/kernels/dequant_bf16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(STRATA_CUBLASLT_MXFP8)
#include "../../src/prefill/gemm_mxfp8.cuh"

namespace mx = strata::prefill::mxfp8;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mxfp8_quant_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

template <typename T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

// 16-bit rows with zero blocks, tiny and large values: the amax and the scale clamp edges.
std::vector<uint16_t> rows16(std::mt19937& rng, int rows, int K, bool bf16) {
    std::vector<uint16_t> v((size_t) rows * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> kind(0, 9);
    for (int r = 0; r < rows; ++r)
        for (int kb = 0; kb < K / 32; ++kb) {
            const int k = kind(rng);
            const float sc = k == 0 ? 0.0f : k == 1 ? 1e-6f : k == 2 ? 3e3f : 1.0f;
            for (int i = 0; i < 32; ++i) {
                const float f = nd(rng) * sc;
                uint16_t h;
                if (bf16) {
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    h = (uint16_t) (u >> 16);
                } else {
                    h = __half_as_ushort(__float2half(f));
                }
                v[(size_t) r * K + kb * 32 + i] = h;
            }
        }
    return v;
}

struct Sizes {
    int rows, K, nb, kb_pad, rows_pad;
    Sizes(int r, int k) : rows(r), K(k), nb(k >> 5), kb_pad(((k >> 5) + 3) & ~3), rows_pad((r + 127) & ~127) {}
    size_t sf() const { return (size_t) rows_pad * kb_pad; }
    unsigned grid() const { return (unsigned) (((int64_t) rows_pad * kb_pad + 7) / 8); }
};

template <bool BF16>
void quant_case(std::mt19937& rng) {
    const Sizes z(300, 2048);
    const std::vector<uint16_t> x = rows16(rng, z.rows, z.K, BF16);
    uint16_t* dx = dev(x);
    uint8_t *f0, *s0, *f1, *s1;
    const size_t nf = (size_t) z.rows * z.K;
    ck(cudaMalloc(&f0, nf), "f0");
    ck(cudaMalloc(&f1, nf), "f1");
    ck(cudaMalloc(&s0, z.sf()), "s0");
    ck(cudaMalloc(&s1, z.sf()), "s1");
    ck(cudaMemset(f1, 0xA5, nf), "memset");
    ck(cudaMemset(s1, 0xA5, z.sf()), "memset");
    mx::quant_16_to_mxfp8_kernel<BF16><<<z.grid(), 256>>>(dx, z.rows, z.rows_pad, z.K, z.nb, z.kb_pad, f0, s0);
    mx::State st;
    expect(st.quantize_16(dx, BF16, z.rows, z.K, f1, s1, nullptr), "quantize_16 launches");
    ck(cudaDeviceSynchronize(), "quant");
    expect(host(f0, nf) == host(f1, nf), BF16 ? "vector quantize: BF16 E4M3 bytes equal the scalar kernel"
                                              : "vector quantize: FP16 E4M3 bytes equal the scalar kernel");
    expect(host(s0, z.sf()) == host(s1, z.sf()), BF16 ? "vector quantize: BF16 UE8M0 scales equal, the pad rows too"
                                                      : "vector quantize: FP16 UE8M0 scales equal, the pad rows too");
    cudaFree(dx), cudaFree(f0), cudaFree(f1), cudaFree(s0), cudaFree(s1);
}

std::vector<uint8_t> q5k_blocks(std::mt19937& rng, int rows, int K) {
    std::vector<uint8_t> w((size_t) rows * (K / 256) * 176);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1e-4f, 2e-2f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) byte(rng);
    for (size_t b = 0; b < w.size(); b += 176) {
        const uint16_t d = __half_as_ushort(__float2half(scale(rng)));
        const uint16_t dm = __half_as_ushort(__float2half(scale(rng)));
        std::memcpy(&w[b], &d, 2);
        std::memcpy(&w[b + 2], &dm, 2);
    }
    return w;
}

void q5k_case(std::mt19937& rng) {
    const Sizes z(200, 2048);
    const std::vector<uint8_t> w = q5k_blocks(rng, z.rows, z.K);
    uint8_t* dw = dev(w);
    uint16_t* d16 = nullptr;
    uint8_t *f0, *s0, *f1, *s1;
    const size_t nf = (size_t) z.rows * z.K;
    ck(cudaMalloc(&d16, nf * 2), "d16");
    ck(cudaMalloc(&f0, nf), "f0");
    ck(cudaMalloc(&f1, nf), "f1");
    ck(cudaMalloc(&s0, z.sf()), "s0");
    ck(cudaMalloc(&s1, z.sf()), "s1");
    strata::kernels::dequant_f16(13, dw, 0, z.rows, z.K, d16, nullptr);
    mx::quant_16_to_mxfp8_kernel<false><<<z.grid(), 256>>>(d16, z.rows, z.rows_pad, z.K, z.nb, z.kb_pad, f0, s0);
    mx::State st;
    expect(st.direct_dequant_to_mxfp8(13, dw, z.rows, z.K, f1, s1, nullptr), "Q5_K takes the direct MXFP8 kernel");
    ck(cudaDeviceSynchronize(), "q5k");
    expect(host(f0, nf) == host(f1, nf), "direct Q5_K: E4M3 bytes equal dequant_f16 + quantize");
    expect(host(s0, z.sf()) == host(s1, z.sf()), "direct Q5_K: UE8M0 scales equal dequant_f16 + quantize");
    cudaFree(dw), cudaFree(d16), cudaFree(f0), cudaFree(f1), cudaFree(s0), cudaFree(s1);
}

// run_16 over T = 16 * 62 + 13 rows of a Q8_0 weight, Y with a wider row stride and guard rows: every row of the
// block holds the product (MXFP8 error, row-relative), the stride columns and the guard rows keep their sentinel.
void tail_case(std::mt19937& rng, float beta) {
    const int T = 16 * 62 + 13, N = 1024, K = 1024, ldc = N + 64, guard = 8;
    std::vector<float> wf((size_t) N * K), xf((size_t) T * K);
    std::vector<uint8_t> w((size_t) N * (K / 32) * 34);
    std::vector<uint16_t> x((size_t) T * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> q(-127, 127);
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < K / 32; ++b) {
            uint8_t* blk = &w[((size_t) n * (K / 32) + b) * 34];
            const __half dh = __float2half(0.01f);
            const uint16_t du = __half_as_ushort(dh);
            std::memcpy(blk, &du, 2);
            for (int i = 0; i < 32; ++i) {
                const int v = q(rng);
                blk[2 + i] = (uint8_t) (int8_t) v;
                wf[(size_t) n * K + b * 32 + i] = __half2float(dh) * (float) v;
            }
        }
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = __half_as_ushort(__float2half(nd(rng)));
        xf[i] = __half2float(__ushort_as_half(x[i]));
    }
    const float sentinel = 7.0f, base = 1.0f;
    std::vector<float> y((size_t) (T + guard) * ldc, sentinel);
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) y[(size_t) t * ldc + n] = base;
    uint8_t* dw = dev(w);
    uint16_t* dx = dev(x);
    float* dy = dev(y);
    mx::State st;
    const bool ran = st.init(nullptr, 0) && st.run_16(dx, false, dw, 8, nullptr, false, dy, T, N, K, ldc, beta,
                                                      nullptr, nullptr, nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "run_16");
    expect(ran, "run_16 takes T = 1005");
    expect(st.tail_done, "run_16 writes the 13 tail rows itself");
    const std::vector<float> out = host(dy, y.size());
    double worst = 0.0;
    bool outside = true;
    for (int t = 0; t < T + guard; ++t)
        for (int n = 0; n < ldc; ++n) {
            const float o = out[(size_t) t * ldc + n];
            if (t >= T || n >= N) outside = outside && o == sentinel;
        }
    for (int t = 0; t < T; ++t) {
        double e2 = 0.0, r2 = 0.0;
        for (int n = 0; n < N; ++n) {
            double ref = beta * base;
            for (int k = 0; k < K; ++k) ref += (double) wf[(size_t) n * K + k] * xf[(size_t) t * K + k];
            const double d = out[(size_t) t * ldc + n] - ref;
            e2 += d * d;
            r2 += ref * ref;
        }
        worst = std::max(worst, std::sqrt(e2 / r2));
    }
    std::printf("     beta %.0f: worst row error %.4f\n", beta, worst);
    expect(worst < 0.08, beta == 0.0f ? "beta 0: every row, the tail too, within the MXFP8 error"
                                      : "beta 1: every row, the tail too, within the MXFP8 error");
    expect(outside, beta == 0.0f ? "beta 0: the stride columns and the guard rows are untouched"
                                 : "beta 1: the stride columns and the guard rows are untouched");
    cudaFree(dw), cudaFree(dx), cudaFree(dy);
}

}  // namespace

int main() {
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || ma != 12) {
        std::printf("mxfp8_quant_test: skip, no sm_120 / sm_121 card\n");
        return 77;
    }
    setenv("STRATA_PF_MXFP8", "1", 1);
    setenv("STRATA_PF_MXFP8_MIN_T", "256", 1);
    setenv("STRATA_PF_MXFP8_CACHE_MIB", "0", 1);
    std::mt19937 rng(13617);
    quant_case<false>(rng);
    quant_case<true>(rng);
    q5k_case(rng);
    tail_case(rng, 0.0f);
    tail_case(rng, 1.0f);
    std::printf("mxfp8_quant_test: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}

#else
int main() {
    std::printf("mxfp8_quant_test: skip, built without STRATA_CUBLASLT_MXFP8\n");
    return 77;
}
#endif
