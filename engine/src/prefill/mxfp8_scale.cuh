// src/prefill/mxfp8_scale.cuh - the MXFP8 (VEC32_UE8M0) block scale and its swizzled layout.
// The GEMM's quantize kernels use it. So do the prompt path's writers that emit a GEMM operand themselves.
#pragma once

#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::prefill::mxfp8 {

__device__ __forceinline__ size_t sf_swizzle_off(int r, int kb, int kb_pad) {
    const int rt = r >> 7;
    const int rm = r & 127;
    const int kt = kb >> 2;
    const int rk = kb & 3;
    const int outer_m = rm & 31;
    const int inner_m = rm >> 5;
    return ((size_t) rt * (size_t) (kb_pad >> 2) + (size_t) kt) * 512u + (size_t) outer_m * 16u +
           (size_t) inner_m * 4u + (size_t) rk;
}

__device__ __forceinline__ void amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int) ((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(127, e));
        ue8m0 = (uint8_t) (e + 127);
        inv = __uint_as_float((uint32_t) (127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}

// Four consecutive values of a 32-element block. Its 8 lanes are aligned to 8 in the warp, and all are active.
// The amax, scale and bytes equal quant_16_to_mxfp8_v8_kernel's over the same 16-bit values.
__device__ __forceinline__ void put4(float v0, float v1, float v2, float v3, uint8_t* dst, uint8_t* sf, int r, int kb,
                                     int kb_pad) {
    const unsigned gmask = 0xFFu << (threadIdx.x & 24);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 4));
    uint8_t ue8m0 = 1u;
    float inv = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);
    const __nv_fp8_e4m3 q0(v0 * inv), q1(v1 * inv), q2(v2 * inv), q3(v3 * inv);
    *reinterpret_cast<uint32_t*>(dst) =
        (uint32_t) q0.__x | ((uint32_t) q1.__x << 8) | ((uint32_t) q2.__x << 16) | ((uint32_t) q3.__x << 24);
    if ((threadIdx.x & 7) == 0) sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// The scale bytes of the padding rows [rows, rows_pad) as the quantize kernels write them (0x7F, a unit scale).
static __global__ void __launch_bounds__(256) pad_sf_kernel(uint8_t* __restrict__ sf, int rows, int rows_pad, int kb_pad) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) (rows_pad - rows) * kb_pad) return;
    sf[sf_swizzle_off(rows + (int) (i / kb_pad), (int) (i % kb_pad), kb_pad)] = 0x7Fu;
}

}  // namespace strata::prefill::mxfp8

#endif
