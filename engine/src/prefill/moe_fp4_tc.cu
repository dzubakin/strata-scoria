// src/prefill/moe_fp4_tc.cu - clean-room MIT Blackwell (sm_120a / sm_121a) mxf4nvf4 Tensor Core prompt experts.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived from NVIDIA's public PTX ISA 8.7+ specification for block-scaled FP4 matrix multiply-accumulate:
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// and Strata's own persistent tile scheduler / interleaved gate-up epilogue layout (src/prefill/moe_fused_iq.cu).
//
// v3 High-Bandwidth Coalesced Pipeline (NT=256, TR=64 single-pass, WR=128):
//   - 100% coalesced 32B/row weight loads: 8 consecutive lanes load 8 contiguous uint32 words of each 36B NVFP4 block,
//     eliminating 32-way strided L2/DRAM over-fetch;
//   - Single-pass TR=64 (8 warps = 2 weight-row halves x 4 routed-row quarters) eliminates double weight reads at T=2048;
//   - True software-pipelined register prefetch overlaps global weight loads + cp.async activations with mxf4nvf4 MMA
//     using only a single __syncthreads() per K=64 step (~21.2 KB smem, 0 spills).
#include "strata/prefill/moe_fp4_tc.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/emulate.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/quant/types.hpp"

namespace strata::prefill::fp4_tc {
namespace {

using strata::prefill::fused::Batch;
using strata::prefill::fused::NativeGeom;
using strata::prefill::fused::kMoeEmbd;
using strata::prefill::fused::kMoeFF;
using strata::prefill::fused::kTileRows;

constexpr int T_NVFP4 = (int) strata::quant::Type::NVFP4;
constexpr int AB = 80;
constexpr int K_STEP = 64;
constexpr int BS_NVFP4 = 36;
constexpr int NT = 512;          // 16 warps: wf in 0..3 (64 weight rows each -> 256 rows), wn in 0..3 (16 routed rows each -> 64 rows/pass)
constexpr int TR = 64;           // fused::group tile rows (single pass: zero double weight reads!)
constexpr int WR = 256;          // GU: 128 gate + 128 up = 128 SwiGLU features (2 NVFP4 blocks/fb); Down: 256 cols -> 2x fewer tiles & activation reads!
constexpr int W_STRIDE = 48;     // 32B qs + 16B pad (conflict-free ldmatrix)
constexpr int A_STRIDE = 48;

constexpr int GU_ROWS_N = 2 * kMoeFF;
constexpr int GU_ROWS_K = kMoeEmbd;
constexpr int D_ROWS_N = kMoeEmbd;
constexpr int D_ROWS_K = kMoeFF;
constexpr size_t X_ROW_BYTES = (size_t) (GU_ROWS_K / K_STEP) * AB;
constexpr size_t H_ROW_BYTES = (size_t) (D_ROWS_K / K_STEP) * AB;

static_assert(TR == kTileRows, "tile rows match fused::group");
constexpr bool kShapeOk = (GU_ROWS_K % K_STEP == 0) && (D_ROWS_K % K_STEP == 0) &&
                          (GU_ROWS_N % WR == 0) && (D_ROWS_N % WR == 0);

struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};

size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }

Tables tables_of(const void* scratch, int n_expert) {
    int32_t* p = (int32_t*) const_cast<void*>(scratch);
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) const_cast<void*>(scratch) + tiles_at(n_expert))};
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
#define STRATA_FP4_TC_DEV 1
#endif

__device__ __forceinline__ uint32_t ld32_unaligned(const uint8_t* p) {
    if (((uintptr_t) p & 1u) == 0u) {
        const uint16_t lo = __ldg((const uint16_t*) p);
        const uint16_t hi = __ldg((const uint16_t*) (p + 2));
        return (uint32_t) lo | ((uint32_t) hi << 16);
    }
    return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
           ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
}

__device__ __forceinline__ uint32_t ld32_fast(const uint8_t* p, bool aligned4) {
    return aligned4 ? __ldg((const uint32_t*) p) : ld32_unaligned(p);
}

#if defined(STRATA_FP4_TC_DEV)
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16_async(void* dst_smem, const void* src_glob) {
    const uint32_t d = smem_u32(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src_glob));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f)) {
        decoded_scale = 0.0f;
        return 0;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = (float) fp8;
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}
#endif

__global__ void quant_act_fp4_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
#if defined(STRATA_FP4_TC_DEV)
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;
    const int j = lane & 7;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float* xb = x + w * K_STEP;
        const float r0 = xb[16 * sub + j];
        const float r1 = xb[16 * sub + 8 + j];
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;

        float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));

        float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
        am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));

        const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
        float s_sub = 0.0f;
        const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
        const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
        const float denom = g_blk * s_sub;
        const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        const float q0 = v0 * inv;
        const float q1 = v1 * inv;

        uint8_t* out = xa + w * AB;
        out[lane] = pack_e2m1x2(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
        if (j == 0) out[32 + sub] = d_code;
        if (lane == 0) *(float*) (out + 36) = g_blk;
    }
#else
    (void) x; (void) nblk; (void) xa;
#endif
}

// Persistent Blackwell mxf4nvf4 MoE kernel (v4):
//   - 512 threads (16 warps): wf = warp >> 2 (0..3: 64 weight rows each = 256 rows), wn = warp & 3 (0..3: 16 routed rows each = 64 rows).
//   - Halves CTA tile count (5 GU tiles, 10 Down tiles) and halves global activation traffic vs WR=128 (~35 KB static smem, 0 spills).
template <bool GU>
__global__ void __launch_bounds__(NT, 1) fp4_tc_kernel(Batch b, NativeGeom geo, Tables tb, const uint8_t* __restrict__ act,
                                                       const int32_t* __restrict__ src, uint8_t* __restrict__ out,
                                                       float* __restrict__ dm) {
#if defined(STRATA_FP4_TC_DEV)
    if constexpr (!kShapeOk) return;
    constexpr int ROWS_N = GU ? GU_ROWS_N : D_ROWS_N;
    constexpr int ROWS_K = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = ROWS_K / K_STEP;
    constexpr int NFB = ROWS_N / WR;
    constexpr size_t ACT_ROW_BYTES = GU ? X_ROW_BYTES : H_ROW_BYTES;

    __shared__ alignas(16) uint8_t s_wqs[2][WR * W_STRIDE]; // 2 * 12,288 = 24,576 B
    __shared__ alignas(16) uint8_t s_aqs[2][TR * A_STRIDE]; // 2 *  3,072 =  6,144 B
    __shared__ uint32_t s_wsc[2][WR];                       // 2 *  1,024 =  2,048 B
    __shared__ uint32_t s_asc[2][TR];                       // 2 *    256 =    512 B
    __shared__ float s_agb[2][TR];                          // 2 *    256 =    512 B
    __shared__ int32_t s_row[TR];                           //                 256 B
    __shared__ float s_am32[4][TR];                         //               1,024 B (total 35,072 B)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf = warp >> 2;          // 0..3: 64 weight rows per wf (256 weight rows/CTA)
    const int wn = warp & 3;           // 0..3: 16 routed rows per wn
    const int nb0 = 16 * wn;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int rl = tid >> 3;           // 0..63: row offset within 64-row quarter
    const int lc = tid & 7;            // 0..7: 8 consecutive lanes load 32 contiguous bytes of qs!

    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * W_STRIDE + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * A_STRIDE + 16 * (lm & 1);

    const int t0 = tb.ts[b.e0];
    const int nwork = (tb.ts[b.e1] - t0) * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* blob = b.blob[e - b.e0];
        const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((geo.gu_row & 3u) == 0u) &&
                              ((geo.d_row & 3u) == 0u) && ((geo.up_off & 3u) == 0u) && ((geo.down_off & 3u) == 0u);
        const int rbase = fb * WR;

        const uint8_t* tail = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
        float s_gate = 1.0f, s_up = 1.0f, s_down = 1.0f;
        if constexpr (GU) {
            s_gate = __uint_as_float(ld32_fast(tail, aligned4));
            s_up = __uint_as_float(ld32_fast(tail + 4, aligned4));
        } else {
            s_down = __uint_as_float(ld32_fast(tail + 8, aligned4));
        }

        // Precompute the 4 row pointers owned by lane-group `rl` (rows rl, rl+64, rl+128, rl+192).
        auto row_ptr = [&](int row) -> const uint8_t* {
            if constexpr (GU) {
                return blob + ((row & 8) ? geo.up_off : 0) +
                       (size_t) (fb * (WR / 2) + 8 * (row >> 4) + (row & 7)) * geo.gu_row;
            } else {
                return blob + geo.down_off + (size_t) (rbase + row) * geo.d_row;
            }
        };
        const uint8_t* const wr0 = row_ptr(rl);
        const uint8_t* const wr1 = row_ptr(rl + 64);
        const uint8_t* const wr2 = row_ptr(rl + 128);
        const uint8_t* const wr3 = row_ptr(rl + 192);
        if (lc == 0) {
            pf_l2(wr0); pf_l2(wr1); pf_l2(wr2); pf_l2(wr3);
            if (NS > 3) {
                pf_l2(wr0 + 3 * BS_NVFP4); pf_l2(wr1 + 3 * BS_NVFP4);
                pf_l2(wr2 + 3 * BS_NVFP4); pf_l2(wr3 + 3 * BS_NVFP4);
            }
        }

        __syncthreads();
        if (tid < TR) {
            s_row[tid] = tid < nrows ? (GU ? src[row0 + tid] : (row0 + tid)) : -1;
            if (tid >= nrows) {
                s_asc[0][tid] = 0u; s_asc[1][tid] = 0u;
                s_agb[0][tid] = 0.0f; s_agb[1][tid] = 0.0f;
                uint4* z0 = (uint4*) (s_aqs[0] + tid * A_STRIDE);
                uint4* z1 = (uint4*) (s_aqs[1] + tid * A_STRIDE);
                z0[0] = make_uint4(0u, 0u, 0u, 0u); z0[1] = make_uint4(0u, 0u, 0u, 0u);
                z1[0] = make_uint4(0u, 0u, 0u, 0u); z1[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        auto issue_act = [&](int st, int buf) {
            if (tid < 2 * TR) {
                const int r = tid >> 1;
                const int h = tid & 1;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB;
                    cp16_async(s_aqs[buf] + r * A_STRIDE + 16 * h, ap + 16 * h);
                }
            } else if (tid < 3 * TR) {
                const int r = tid - 2 * TR;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB;
                    const uint2 meta = *(const uint2*) (ap + 32);
                    s_asc[buf][r] = meta.x;
                    s_agb[buf][r] = __uint_as_float(meta.y);
                }
            }
            cp_commit();
        };

        auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
            const size_t sb = (size_t) st * BS_NVFP4;
            const size_t qo = sb + 4 + (size_t) lc * 4;
            q0 = ld32_fast(wr0 + qo, aligned4);
            q1 = ld32_fast(wr1 + qo, aligned4);
            q2 = ld32_fast(wr2 + qo, aligned4);
            q3 = ld32_fast(wr3 + qo, aligned4);
            if (lc == 0) wsc = ld32_fast(wr0 + sb, aligned4);
            else if (lc == 1) wsc = ld32_fast(wr1 + sb, aligned4);
            else if (lc == 2) wsc = ld32_fast(wr2 + sb, aligned4);
            else if (lc == 3) wsc = ld32_fast(wr3 + sb, aligned4);
            else wsc = 0u;
        };

        auto store_w_smem = [&](int buf, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t wsc) {
            *(uint32_t*) (s_wqs[buf] + (rl + 0) * W_STRIDE + lc * 4) = q0;
            *(uint32_t*) (s_wqs[buf] + (rl + 64) * W_STRIDE + lc * 4) = q1;
            *(uint32_t*) (s_wqs[buf] + (rl + 128) * W_STRIDE + lc * 4) = q2;
            *(uint32_t*) (s_wqs[buf] + (rl + 192) * W_STRIDE + lc * 4) = q3;
            if (lc < 4) s_wsc[buf][lc * 64 + rl] = wsc;
        };

        // Stage 0 prologue.
        uint32_t wq0 = 0u, wq1 = 0u, wq2 = 0u, wq3 = 0u, wsc = 0u;
        issue_act(0, 0);
        load_w_regs(0, wq0, wq1, wq2, wq3, wsc);
        store_w_smem(0, wq0, wq1, wq2, wq3, wsc);

        float acc[4][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        for (int st = 0; st < NS; ++st) {
            const int buf = st & 1;
            const int nxt = buf ^ 1;
            cp_wait0();
            __syncthreads();

            // Issue stage st+1 async activation DMA + non-blocking global weight loads into registers BEFORE MMA!
            if (st + 1 < NS) {
                issue_act(st + 1, nxt);
                load_w_regs(st + 1, wq0, wq1, wq2, wq3, wsc);
                if (lc == 0 && ((st & 3) == 0) && st + 4 < NS) {
                    const size_t pf = (size_t) (st + 4) * BS_NVFP4;
                    pf_l2(wr0 + pf); pf_l2(wr1 + pf); pf_l2(wr2 + pf); pf_l2(wr3 + pf);
                }
            }

            if (on0) {
                uint32_t bq[4];
                ldsm4(bq, s_aqs[buf] + b_off);
                const uint32_t sfb0 = s_asc[buf][nb0 + g];
                const uint32_t sfb1 = on1 ? s_asc[buf][nb0 + 8 + g] : 0u;
                const float gb00 = s_agb[buf][nb0 + 2 * tig + 0];
                const float gb01 = s_agb[buf][nb0 + 2 * tig + 1];
                const float gb10 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 0] : 0.0f;
                const float gb11 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, s_wqs[buf] + a_off + 16 * i * W_STRIDE);
                    const uint32_t sfa = s_wsc[buf][64 * wf + 16 * i + tidx_a];

                    float d0[4] = {};
                    mma_nvfp4_m16n8k64(d0, a, bq[0], bq[1], sfa, sfb0);
                    acc[i][0][0] = fmaf(d0[0], gb00, acc[i][0][0]);
                    acc[i][0][1] = fmaf(d0[1], gb01, acc[i][0][1]);
                    acc[i][0][2] = fmaf(d0[2], gb00, acc[i][0][2]);
                    acc[i][0][3] = fmaf(d0[3], gb01, acc[i][0][3]);

                    if (on1) {
                        float d1[4] = {};
                        mma_nvfp4_m16n8k64(d1, a, bq[2], bq[3], sfa, sfb1);
                        acc[i][1][0] = fmaf(d1[0], gb10, acc[i][1][0]);
                        acc[i][1][1] = fmaf(d1[1], gb11, acc[i][1][1]);
                        acc[i][1][2] = fmaf(d1[2], gb10, acc[i][1][2]);
                        acc[i][1][3] = fmaf(d1[3], gb11, acc[i][1][3]);
                    }
                }
            }

            // Store prefetched stage st+1 weights into `nxt` smem AFTER MMA finishes reading `buf`!
            if (st + 1 < NS) {
                store_w_smem(nxt, wq0, wq1, wq2, wq3, wsc);
            }
        }

        if constexpr (GU) {
            float h_val[2][2][4] = {};
            float am_sub0[2][2] = {}, am_sub1[2][2] = {};
            if (on0) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gt = acc[i][n][c] * s_gate;
                            const float up = acc[i][n][2 + c] * s_up;
                            const float hv = (gt / (1.0f + __expf(-gt))) * up;
                            h_val[n][c][i] = isfinite(hv) ? hv : 0.0f;
                        }
                        float a0 = fmaxf(fabsf(h_val[n][c][0]), fabsf(h_val[n][c][1]));
                        float a1 = fmaxf(fabsf(h_val[n][c][2]), fabsf(h_val[n][c][3]));
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                        }
                        am_sub0[n][c] = a0;
                        am_sub1[n][c] = a1;
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (g == 0 && r < TR) s_am32[wf][r] = fmaxf(a0, a1);
                    }
                }
            }
            __syncthreads();
            if (on0) {
                const int wf_pair = wf >> 1;
                const int wf_half = wf & 1;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float am_64 = fmaxf(s_am32[2 * wf_pair + 0][r], s_am32[2 * wf_pair + 1][r]);
                            const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
                            float s0 = 0.0f, s1 = 0.0f;
                            const float r0 = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub0[n][c] / (g_blk * 6.0f)) : 0.0f;
                            const float r1 = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub1[n][c] / (g_blk * 6.0f)) : 0.0f;
                            const uint8_t d0 = encode_ue4m3(isfinite(r0) ? r0 : 0.0f, s0);
                            const uint8_t d1 = encode_ue4m3(isfinite(r1) ? r1 : 0.0f, s1);
                            const float den0 = g_blk * s0;
                            const float den1 = g_blk * s1;
                            const float inv0 = (den0 > 0.0f && isfinite(den0)) ? (1.0f / den0) : 0.0f;
                            const float inv1 = (den1 > 0.0f && isfinite(den1)) ? (1.0f / den1) : 0.0f;
                            const float q00 = h_val[n][c][0] * inv0;
                            const float q01 = h_val[n][c][1] * inv0;
                            const float q10 = h_val[n][c][2] * inv1;
                            const float q11 = h_val[n][c][3] * inv1;

                            uint8_t* dst_slot = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) (2 * fb + wf_pair) * AB;
                            dst_slot[16 * wf_half + 0 + g] = pack_e2m1x2(isfinite(q00) ? q00 : 0.0f, isfinite(q01) ? q01 : 0.0f);
                            dst_slot[16 * wf_half + 8 + g] = pack_e2m1x2(isfinite(q10) ? q10 : 0.0f, isfinite(q11) ? q11 : 0.0f);
                            if (g == 0) {
                                dst_slot[32 + 2 * wf_half + 0] = d0;
                                dst_slot[32 + 2 * wf_half + 1] = d1;
                                if (wf_half == 0) *(float*) (dst_slot + 36) = g_blk;
                            }
                        }
                    }
                }
            }
        } else if (on0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) {
                            dm[(size_t) (row0 + r) * kMoeEmbd + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q] * s_down;
                        }
                    }
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

// ------------------------------------------------------------------ STRATA_PF_FP4_PIPE=1: the pipelined expert path
// A persistent block walks the batch's tiles with one producer warp beside the consumer warps over a two-stage
// mbarrier full/empty ring; the producer runs ahead into the next tile while the consumers finish the last.  The
// schedule (K 256 a stage, the gate/up tile 192 routed rows x 64 gate rows x the same 64 up rows, the down tile
// 128 routed rows x 128 output rows) follows NInfer's shape-specialised NVFP4 expert kernel (Apache-2.0) as Basalt
// runs it; the code, the activation form and the copy path are Strata's own:
//   - an activation row in the pipe form is its stages of 256 values, each 128 code bytes (the 16-value groups in
//     block_nvfp4's split-half order, group i at byte 8 i) and 16 UE4M3 scales (group i at byte 128 + i), then one
//     FP32 row scale: 1168 bytes a hidden row, 304 bytes an H row.  One row scale lets each output keep a plain MMA
//     chain over K (the per-64 FP32 scale of quant_act_fp4_kernel costs four FMAs a product);
//   - a weight row's stage is four in-place NVFP4 blocks (144 bytes): one tensor-map copy a branch lands the tile's
//     rows as 144-byte smem rows (a copy a row costs the copy engine ~2.6x the time at 8 routed rows an expert);
//   - an activation row's stage is 144 bytes too, nine 16-byte cp.async of the producer warp (a lane pair covers 32
//     contiguous bytes); both operands read without bank conflicts (a 144-byte row is 36 words: eight rows land on
//     eight distinct 4-bank groups);
//   - gate/up stores SwiGLU H as BF16 into the first 1 KiB of each row's dm slot (dm is the down's output and free
//     until then), pipe_quant_kernel turns it into pipe-form H rows in `ha`, and down writes dm in FP32.
namespace pipe {

constexpr int kStep = 256;                         // K values a stage
constexpr int kRowStage = kStep / 64 * BS_NVFP4;   // 144: a row's bytes in one stage, weights and activations alike
constexpr int kStages = 2;
constexpr int kXRow = GU_ROWS_K / kStep * kRowStage + 16;   // a hidden row in the pipe form
constexpr int kHRow = D_ROWS_K / kStep * kRowStage + 16;    // an H row in the pipe form

using strata::prefill::fused::kMaxBatch;

// The weight tensor maps of one launch, a kernel argument: 128 maps of 128 bytes stay under the 32 KiB argument
// limit beside the Batch, so a batch of more experts runs as launches of kMapBatch.  The 64-byte alignment the copy
// engine needs is spelled out here: CUtensorMap's own alignas does not hold for a by-value argument on every host
// compiler.
constexpr int kMapBatch = 128;
struct alignas(64) MapBytes {
    unsigned long long w[16];
};
static_assert(sizeof(MapBytes) == sizeof(CUtensorMap), "a map argument is the descriptor's size");
struct Maps {
    MapBytes w[kMapBatch];
};

// cuTensorMapEncodeTiled through the runtime's driver entry point (no libcuda link); nullptr when the driver lacks it
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            (void) cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

template <bool GU> struct Shape {
    static constexpr int tok = GU ? 192 : 128;          // routed rows a block
    static constexpr int feat = GU ? 64 : 128;          // weight rows a branch
    static constexpr int branches = GU ? 2 : 1;
    static constexpr int row_warps = GU ? 2 : 4, tok_warps = GU ? 6 : 2;
    static constexpr int warps = row_warps * tok_warps, threads = (warps + 1) * 32;
    static constexpr int warp_tok = tok / tok_warps, warp_feat = feat / row_warps;
    static constexpr int mt = warp_tok / 16, nt = warp_feat / 8;
    static constexpr int w_rows = branches * feat;
    static constexpr int a_bytes = tok * kRowStage, stage = (tok + w_rows) * kRowStage;
    static constexpr int k = GU ? GU_ROWS_K : D_ROWS_K;
    static constexpr int steps = k / kStep;
    static constexpr int row_tiles = (GU ? kMoeFF : kMoeEmbd) / feat;
    static constexpr int act_row = GU ? kXRow : kHRow;
    // the stages, the full and empty barriers, then the batch's blocks prefix [kMaxBatch + 1], first rows and counts
    static constexpr int bar_off = kStages * stage;
    static constexpr int smem = bar_off + 2 * kStages * 8 + (3 * kMaxBatch + 1) * 4;
    static_assert(w_rows % 32 == 0 && tok % 64 == 0 && warp_tok % 16 == 0 && warp_feat % 8 == 0, "pipe tile shape");
};

constexpr bool kShape = (GU_ROWS_K % 512 == 0) && (D_ROWS_K % 512 == 0) && (kMoeFF % 64 == 0) && (kMoeEmbd % 128 == 0) &&
                        Shape<true>::smem <= 101376 && Shape<false>::smem <= 101376;

#if defined(STRATA_FP4_TC_DEV)
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@!done bra wait_%=;\n}\n" ::"r"(smem_u32(b)), "r"(parity), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed (noinc: the barrier's count holds it)
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
#endif

// The batch's experts [b.e0, b.e1) (at most kMapBatch; maps.w[i] = the weight matrix of b.blob[i]): rows `off` of the
// group order, a weight matrix of `steps` stages a row.  GU: act = the hidden rows in the pipe form gathered through
// src, H as BF16 into dm's rows; down: act = the H rows in the pipe form (group order), the products into dm in FP32.
template <bool GU>
__global__ void __launch_bounds__(Shape<GU>::threads, 1)
pipe_kernel(const __grid_constant__ Maps maps, const Batch b, const NativeGeom geo, const int32_t* __restrict__ off,
            const uint8_t* __restrict__ act, const int32_t* __restrict__ src, float* __restrict__ dm) {
#if defined(STRATA_FP4_TC_DEV)
    if constexpr (!kShape) return;
    using S = Shape<GU>;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + S::bar_off);
    uint64_t* empty = full + kStages;
    int32_t* s_bo = reinterpret_cast<int32_t*>(empty + kStages);   // blocks before expert i; s_bo[n] = all
    int32_t* s_r0 = s_bo + kMaxBatch + 1;
    int32_t* s_cnt = s_r0 + kMaxBatch;
    const int n = b.e1 - b.e0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) {
        int carry = 0;
        for (int i0 = 0; i0 < n; i0 += 32) {
            const int i = i0 + lane;
            int nb = 0;
            if (i < n) {
                const int r0 = off[b.e0 + i];
                const int cnt = b.blob[i] != nullptr ? off[b.e0 + i + 1] - r0 : 0;
                s_r0[i] = r0;
                s_cnt[i] = cnt;
                nb = (cnt + S::tok - 1) / S::tok;
            }
            int x = nb;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (i < n) s_bo[i] = carry + x - nb;
            carry += __shfl_sync(0xffffffffu, x, 31);
        }
        if (lane == 0) {
            s_bo[n] = carry;
            for (int s = 0; s < kStages; ++s) {
                mbar_init(full + s, 33);   // lane 0's expect_tx arrival (the map copies complete its bytes), 32 cp.async arrivals
                mbar_init(empty + s, S::warps);
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }
    __syncthreads();
    const int tasks = s_bo[n] * S::row_tiles;
    // task -> batch expert j, its block blk, the row tile rb (the row tiles of one block run side by side: they share
    // its activations in L2)
    auto job = [&](int task, int& j, int& blk, int& rb) {
        const int y = task / S::row_tiles;
        rb = task % S::row_tiles;
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (s_bo[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        blk = y - s_bo[lo];
    };

    if (warp == 0) {   // the producer
        int step = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
            int j, blk, rb;
            job(task, j, blk, rb);
            const int r0 = s_r0[j], first = blk * S::tok;
            const int cols = min(S::tok, s_cnt[j] - first);
            const int rows_ld = (cols + 63) & ~63;   // whole 64-row groups; a padded row reads the block's first row
            const CUtensorMap* wm = reinterpret_cast<const CUtensorMap*>(&maps.w[j]);
            // GU: the up rows follow the gate rows in the map, at row `half`
            const int half = GU ? (int) (geo.up_off / geo.gu_row) : 0;
            // the lane pair (lane >> 1) copies rows (lane >> 1) + 16 i, lane & 1 the even or odd 16-byte chunks
            const uint8_t* a_src[S::tok / 16];
#pragma unroll
            for (int i = 0; i < S::tok / 16; ++i) {
                const int r = (lane >> 1) + 16 * i;
                const int64_t row = (int64_t) r0 + first + (r < cols ? r : 0);
                a_src[i] = act + (size_t) (GU ? src[row] : row) * S::act_row + 16 * (lane & 1);
            }
            for (int kt = 0; kt < S::steps; ++kt, ++step) {
                const int st = step % kStages;
                mbar_wait(empty + st, ((step / kStages) & 1) ^ 1);
                uint8_t* as = smem + st * S::stage;
                uint8_t* ws = as + S::a_bytes;
                if (lane == 0) {
                    mbar_expect_tx(full + st, (uint32_t) (S::w_rows * kRowStage));
#pragma unroll
                    for (int br = 0; br < S::branches; ++br)
                        tma_load_2d(ws + br * S::feat * kRowStage, wm, kt * kRowStage, br * half + rb * S::feat, full + st);
                }
                const size_t ko = (size_t) kt * kRowStage;
#pragma unroll
                for (int i = 0; i < S::tok / 16; ++i) {
                    const int r = (lane >> 1) + 16 * i;
                    if (r >= rows_ld) continue;
                    uint8_t* d = as + r * kRowStage + 16 * (lane & 1);
#pragma unroll
                    for (int v = 0; v < kRowStage / 32; ++v) cp16_async(d + 32 * v, a_src[i] + ko + 32 * v);
                    if ((lane & 1) == 0) cp16_async(d + kRowStage - 16, a_src[i] + ko + kRowStage - 16);
                }
                cp_arrive(full + st);
            }
        }
        return;
    }

    // the consumers: warp (wm, wn) takes routed rows [16 mt wm, +16 mt) and weight rows [warp_feat wn, +warp_feat) of
    // each branch
    const int cw = warp - 1, wm = cw / S::row_warps, wn = cw % S::row_warps;
    const int g = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = (lane >> 4) * 16;
    const int sfa_row = ((tig & 1) << 3) + g;
    const int c0 = wm * S::warp_tok;
    int step = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int j, blk, rb;
        job(task, j, blk, rb);
        const int r0 = s_r0[j], first = blk * S::tok;
        const int cols = min(S::tok, s_cnt[j] - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < S::steps; ++kt, ++step) {
            const int st = step % kStages;
            mbar_wait(full + st, (step / kStages) & 1);
            if (c0 < cols) {
                const uint8_t* as = smem + st * S::stage;
                const uint8_t* ws = as + S::a_bytes;
#pragma unroll
                for (int hh = 0; hh < kStep / 64; ++hh) {
                    uint32_t af[S::mt][4] = {}, asc[S::mt] = {};
#pragma unroll
                    for (int m = 0; m < S::mt; ++m) {
                        const int base = c0 + 16 * m;
                        if (base >= cols) continue;
                        ldsm4(af[m], as + (base + a_row) * kRowStage + 32 * hh + a_col);
                        asc[m] = *reinterpret_cast<const uint32_t*>(as + (base + sfa_row) * kRowStage + 128 + 4 * hh);
                    }
#pragma unroll
                    for (int br = 0; br < S::branches; ++br) {
#pragma unroll
                        for (int nn = 0; nn < S::nt; ++nn) {
                            const uint8_t* p = ws + (br * S::feat + wn * S::warp_feat + nn * 8 + g) * kRowStage + hh * BS_NVFP4;
                            const uint32_t sb = *reinterpret_cast<const uint32_t*>(p);
                            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig);
                            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
#pragma unroll
                            for (int m = 0; m < S::mt; ++m)
                                if (c0 + 16 * m < cols) mma_nvfp4_m16n8k64(acc[m][br][nn], af[m], w0, w1, asc[m], sb);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the reads before the async refill
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + st);
        }
        if (c0 >= cols) continue;
        const uint8_t* tail = b.blob[j] + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
#pragma unroll
        for (int m = 0; m < S::mt; ++m) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = c0 + 16 * m + g + 8 * p;
                if (col >= cols) continue;
                const int64_t row = (int64_t) r0 + first + col;
                if constexpr (GU) {
                    const float gs = __ldg(reinterpret_cast<const float*>(act + (size_t) src[row] * S::act_row + S::steps * kRowStage));
                    const float sg = __ldg(reinterpret_cast<const float*>(tail)) * gs;
                    const float su = __ldg(reinterpret_cast<const float*>(tail + 4)) * gs;
                    uint16_t* h = reinterpret_cast<uint16_t*>(dm + (size_t) row * kMoeEmbd) + rb * S::feat + wn * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int nn = 0; nn < S::nt; ++nn) {
                        float v[2];
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const float gt = acc[m][0][nn][2 * p + c] * sg;
                            const float up = acc[m][1][nn][2 * p + c] * su;
                            const float hv = (gt / (1.0f + __expf(-gt))) * up;
                            v[c] = isfinite(hv) ? hv : 0.0f;
                        }
                        const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[0], v[1]);
                        *reinterpret_cast<__nv_bfloat162*>(h + 8 * nn) = h2;
                    }
                } else {
                    const float gs = __ldg(reinterpret_cast<const float*>(act + (size_t) row * S::act_row + S::steps * kRowStage));
                    const float sd = __ldg(reinterpret_cast<const float*>(tail + 8)) * gs;
                    float* o = dm + (size_t) row * kMoeEmbd + rb * S::feat + wn * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int nn = 0; nn < S::nt; ++nn)
                        *reinterpret_cast<float2*>(o + 8 * nn) = make_float2(acc[m][0][nn][2 * p] * sd, acc[m][0][nn][2 * p + 1] * sd);
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) off; (void) act; (void) src; (void) dm;
#endif
}

// Rows of COLS values (FP32, or BF16 when H) into the pipe form at out + row * the form's row bytes, a warp a row:
// the row scale gs = amax / (6 * 448), a group's UE4M3 scale amax16 / (6 gs), the codes v / (gs * scale).  Rows
// [0, rows), or with `off` the batch's group rows [off[e0], off[e1]).
template <int COLS, bool H_IN>
__global__ void pipe_quant_kernel(const void* __restrict__ in, int64_t in_ld, const int32_t* __restrict__ off, int e0,
                                  int e1, int64_t rows, uint8_t* __restrict__ out) {
#if defined(STRATA_FP4_TC_DEV)
    if constexpr (!kShape) return;
    constexpr int G = COLS / 16 / 32;   // 16-value groups a lane
    constexpr int ROW = COLS / kStep * kRowStage + 16;
    const int64_t lo = off != nullptr ? off[e0] : 0, hi = off != nullptr ? off[e1] : rows;
    const int lane = threadIdx.x & 31;
    const int64_t wpb = blockDim.x >> 5;
    for (int64_t r = lo + (int64_t) blockIdx.x * wpb + (threadIdx.x >> 5); r < hi; r += (int64_t) gridDim.x * wpb) {
        float v[G][16];
        float am[G];
        float amax = 0.0f;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int q = gi * 32 + lane;
            if constexpr (H_IN) {
                const uint4* p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(in) + r * in_ld + 16 * q);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 u = p[h];
                    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[gi][8 * h + 2 * k] = __uint_as_float(w[k] << 16);
                        v[gi][8 * h + 2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
                    }
                }
            } else {
                const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(in) + r * in_ld + 16 * q);
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 f = p[h];
                    v[gi][4 * h] = f.x; v[gi][4 * h + 1] = f.y; v[gi][4 * h + 2] = f.z; v[gi][4 * h + 3] = f.w;
                }
            }
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (!isfinite(v[gi][k])) v[gi][k] = 0.0f;
                m = fmaxf(m, fabsf(v[gi][k]));
            }
            am[gi] = m;
            amax = fmaxf(amax, m);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float gs = amax > 0.0f && isfinite(amax) ? amax * (1.0f / (6.0f * 448.0f)) : 0.0f;
        uint8_t* o = out + (size_t) r * ROW;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int q = gi * 32 + lane;
            float sdec = 0.0f;
            const uint8_t sc = encode_ue4m3(gs > 0.0f ? am[gi] / (gs * 6.0f) : 0.0f, sdec);
            const float den = gs * sdec;
            const float inv = den > 0.0f && isfinite(den) ? 1.0f / den : 0.0f;
            uint32_t wq[2] = {0u, 0u};
#pragma unroll
            for (int k = 0; k < 8; ++k) wq[k >> 2] |= (uint32_t) pack_e2m1x2(v[gi][k] * inv, v[gi][k + 8] * inv) << (8 * (k & 3));
            uint8_t* st = o + (q >> 4) * kRowStage;
            *reinterpret_cast<uint2*>(st + 8 * (q & 15)) = make_uint2(wq[0], wq[1]);
            st[128 + (q & 15)] = sc;
        }
        if (lane == 0) *reinterpret_cast<float*>(o + COLS / kStep * kRowStage) = gs;
    }
#else
    (void) in; (void) in_ld; (void) off; (void) e0; (void) e1; (void) rows; (void) out;
#endif
}

}  // namespace pipe

struct DevState {
    bool ok = false;
    bool pipe = false;   // the pipe kernels are set up (their dynamic shared memory granted, one block a multiprocessor)
    int sms = 0;
    int occ_gu = 1;
    int occ_d = 1;
};

const DevState& dev_state() {
    static std::mutex mu;
    static DevState per[32];
    static bool done[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        static const DevState none{};
        return none;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (!done[dev]) {
        DevState st;
        int major = 0, minor = 0, sms = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            const int mj = strata::cc_major_of(major);
            const int mn = strata::cc_minor_of(minor);
            if (kShapeOk && mj == 12 && (mn == 0 || mn == 1) && sms > 0) {
                cudaFuncAttributes attr_gu{}, attr_d{};
                int o_gu = 0, o_d = 0;
                if (cudaFuncGetAttributes(&attr_gu, fp4_tc_kernel<true>) == cudaSuccess &&
                    cudaFuncGetAttributes(&attr_d, fp4_tc_kernel<false>) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_gu, fp4_tc_kernel<true>, NT, 0) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d, fp4_tc_kernel<false>, NT, 0) == cudaSuccess &&
                    o_gu > 0 && o_d > 0) {
                    st.ok = true;
                    st.sms = sms;
                    st.occ_gu = o_gu;
                    st.occ_d = o_d;
                    int p_gu = 0, p_d = 0;
                    if (pipe::kShape && pipe::encode_fn() != nullptr &&
                        cudaFuncSetAttribute(pipe::pipe_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             pipe::Shape<true>::smem) == cudaSuccess &&
                        cudaFuncSetAttribute(pipe::pipe_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             pipe::Shape<false>::smem) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p_gu, pipe::pipe_kernel<true>, pipe::Shape<true>::threads,
                                                                      pipe::Shape<true>::smem) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p_d, pipe::pipe_kernel<false>, pipe::Shape<false>::threads,
                                                                      pipe::Shape<false>::smem) == cudaSuccess &&
                        p_gu > 0 && p_d > 0) {
                        st.pipe = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
        per[dev] = st;
        done[dev] = true;
    }
    return per[dev];
}

}  // namespace

namespace {
bool g_model_has_input_scale = true;
}

bool built() { return true; }

bool available() { return dev_state().ok; }

void set_model_has_input_scale(bool has_scale) { g_model_has_input_scale = has_scale; }

bool model_has_input_scale() { return g_model_has_input_scale; }

bool pipe_wanted() {
    static const bool asked = [] {
        const char* v = std::getenv("STRATA_PF_FP4_PIPE");
        return v != nullptr && v[0] == '1';
    }();
    if (!asked || !dev_state().pipe) return false;
    if (static bool said = false; !said) {
        said = true;
        std::fprintf(stderr, "strata: prompt NVFP4 experts on the pipelined tensor-map kernels (STRATA_PF_FP4_PIPE=1)\n");
    }
    return true;
}

bool wanted() {
    if (!available()) return false;
    bool degraded = false;
    const Nvfp4PrefillPath p =
        resolve_nvfp4_prefill_path(std::getenv("STRATA_PREFILL_NVFP4"), true, false, &degraded, g_model_has_input_scale);
    if (degraded && !g_model_has_input_scale) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "strata: STRATA_PREFILL_NVFP4=w4a4 requested, but model lacks <stem>.input_scale; "
                         "degrading to lossless W4A8 prefill.\n");
        }
    }
    return p == Nvfp4PrefillPath::FusedW4A4;
}

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (cols < 0 || cols % K_STEP != 0) {
        std::fprintf(stderr, "fp4_tc::quantize_act: cols=%lld must be a non-negative multiple of %d\n",
                     (long long) cols, K_STEP);
        std::exit(1);
    }
    if (rows <= 0 || cols == 0) return;
    if (cols == GU_ROWS_K && pipe_wanted()) {
        const DevState& d = dev_state();
        const unsigned grid = (unsigned) std::max<int64_t>(1, std::min<int64_t>((rows + 7) / 8, (int64_t) d.sms * 16));
        pipe::pipe_quant_kernel<GU_ROWS_K, false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, cols, nullptr, 0, 0, rows, (uint8_t*) xa);
        ck(cudaGetLastError(), "fp4_tc::quantize_act (pipe)");
        return;
    }
    const int64_t blocks_per_row = cols / K_STEP;
    static constexpr int64_t kMaxGridX = 0x7fffffffLL;
    if (rows > (kMaxGridX * 8) / blocks_per_row) {
        std::fprintf(stderr, "fp4_tc::quantize_act: rows=%lld cols=%lld exceeds CUDA grid.x limit\n",
                     (long long) rows, (long long) cols);
        std::exit(1);
    }
    const int64_t nblk = rows * blocks_per_row;
    // Each warp handles one 64-value block. Large prefill chunks need more than 65535 CTAs in grid.x.
    const unsigned grid = (unsigned) ((nblk + 7) / 8);
    quant_act_fp4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "fp4_tc::quantize_act");
}

void experts(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
             const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevState& d = dev_state();
    if (!d.ok || g.gu_type != T_NVFP4 || g.d_type != T_NVFP4) {
        std::fprintf(stderr, "fp4_tc::experts: unavailable on this device or non-NVFP4 types (%d / %d)\n",
                     g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables_of(scratch, n_expert);
    if (pipe_wanted()) {
        // the pipe form of `xa` came from quantize_act; H goes BF16 through dm's rows, then the pipe form into `ha`
        const bool geo_ok = g.gu_row == (size_t) (GU_ROWS_K / 64 * BS_NVFP4) && g.d_row == (size_t) (D_ROWS_K / 64 * BS_NVFP4) &&
                            (g.up_off & 15u) == 0 && (g.down_off & 15u) == 0;
        bool al = true;
        for (int i = 0; i < b.e1 - b.e0; ++i) al = al && (((uintptr_t) b.blob[i] & 15u) == 0);
        // the maps' row strides are whole 16 bytes, the up rows start on a gate row boundary
        const bool map_ok = g.gu_row % 16 == 0 && g.d_row % 16 == 0 && g.up_off % g.gu_row == 0 &&
                            g.up_off / g.gu_row >= (size_t) kMoeFF;
        if (!geo_ok || !map_ok || !al || b.e1 - b.e0 > pipe::kMaxBatch) {
            std::fprintf(stderr, "fp4_tc::experts (STRATA_PF_FP4_PIPE=1): the batch does not fit the pipe kernels "
                                 "(rows %zu / %zu bytes, offsets %zu / %zu, blobs 16-byte aligned %d, %d experts)\n",
                         g.gu_row, g.d_row, g.up_off, g.down_off, (int) al, b.e1 - b.e0);
            std::exit(1);
        }
        ck(cudaGetLastError(), "fp4_tc::experts (pipe): an earlier call");
        using SG = pipe::Shape<true>;
        using SD = pipe::Shape<false>;
        const pipe::EncodeFn enc = pipe::encode_fn();
        static thread_local pipe::Maps maps;
        // the launches of up to kMapBatch experts each: maps.w[i] = the matrix of c.blob[i]
        auto each = [&](bool gu, auto&& launch) {
            for (int e = b.e0; e < b.e1; e += pipe::kMapBatch) {
                Batch c;
                c.e0 = e;
                c.e1 = std::min(b.e1, e + pipe::kMapBatch);
                for (int i = 0; i < c.e1 - c.e0; ++i) {
                    c.blob[i] = b.blob[e - b.e0 + i];
                    if (c.blob[i] == nullptr) continue;   // an expert without rows: the kernels never read its map
                    const uint64_t rb = gu ? g.gu_row : g.d_row;
                    const cuuint64_t dim[2] = {rb, gu ? (cuuint64_t) (g.up_off / g.gu_row + kMoeFF) : (cuuint64_t) kMoeEmbd};
                    const cuuint64_t str[1] = {rb};
                    const cuuint32_t box[2] = {(cuuint32_t) pipe::kRowStage, (cuuint32_t) (gu ? SG::feat : SD::feat)};
                    const cuuint32_t es[2] = {1, 1};
                    void* base = const_cast<uint8_t*>(c.blob[i] + (gu ? 0 : g.down_off));
                    if (enc(reinterpret_cast<CUtensorMap*>(&maps.w[i]), CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dim, str, box,
                            es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                            gu ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
                        std::fprintf(stderr, "fp4_tc::experts (STRATA_PF_FP4_PIPE=1): the tensor map of expert %d failed\n", e + i);
                        std::exit(1);
                    }
                }
                launch(c, (int64_t) (c.e1 - c.e0));
            }
        };
        const unsigned grid_q = (unsigned) std::max<int64_t>(1, std::min<int64_t>((n + 7) / 8, (int64_t) d.sms * 16));
        each(true, [&](const Batch& c, int64_t nb) {
            const unsigned grid = (unsigned) std::max<int64_t>(1, std::min<int64_t>((n / SG::tok + nb) * SG::row_tiles, d.sms));
            pipe::pipe_kernel<true><<<grid, SG::threads, SG::smem, s>>>(maps, c, g, tb.off, (const uint8_t*) xa, src, dm);
            ck(cudaGetLastError(), "fp4_tc::experts (pipe gate/up)");
        });
        pipe::pipe_quant_kernel<D_ROWS_K, true><<<grid_q, 256, 0, s>>>(dm, 2 * (int64_t) kMoeEmbd, tb.off, b.e0, b.e1, n, (uint8_t*) ha);
        ck(cudaGetLastError(), "fp4_tc::experts (pipe H quantize)");
        each(false, [&](const Batch& c, int64_t nb) {
            const unsigned grid = (unsigned) std::max<int64_t>(1, std::min<int64_t>((n / SD::tok + nb) * SD::row_tiles, d.sms));
            pipe::pipe_kernel<false><<<grid, SD::threads, SD::smem, s>>>(maps, c, g, tb.off, (const uint8_t*) ha, nullptr, dm);
            ck(cudaGetLastError(), "fp4_tc::experts (pipe down)");
        });
        return;
    }
    const int64_t tiles = (n + TR - 1) / TR + (b.e1 - b.e0);
    const unsigned grid_gu = (unsigned) std::max<int64_t>(1, std::min<int64_t>(tiles * (GU_ROWS_N / WR), (int64_t) d.sms * d.occ_gu));
    const unsigned grid_d = (unsigned) std::max<int64_t>(1, std::min<int64_t>(tiles * (D_ROWS_N / WR), (int64_t) d.sms * d.occ_d));
    fp4_tc_kernel<true><<<grid_gu, NT, 0, s>>>(b, g, tb, (const uint8_t*) xa, src, (uint8_t*) ha, nullptr);
    fp4_tc_kernel<false><<<grid_d, NT, 0, s>>>(b, g, tb, (const uint8_t*) ha, src, nullptr, dm);
    ck(cudaGetLastError(), "fp4_tc::experts");
}

}  // namespace strata::prefill::fp4_tc
