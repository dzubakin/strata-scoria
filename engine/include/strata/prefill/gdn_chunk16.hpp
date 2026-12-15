// strata/prefill/gdn_chunk16.hpp - the prompt GDN in 16-token chunks on the tensor cores (CUDA sm_90+).
#pragma once

#include <cstdint>

namespace strata::prefill {

/// Bytes of the work buffer gdn_chunk16 needs for T tokens (the q/k and control packets of every chunk).
uint64_t gdn_chunk16_work_bytes(int64_t T);

/// gdn_conv + gdn_recurrence in one pass: the conv runs inside the kernels that read it, no conv output is written.
/// Lossy: q/k, the state operand and Delta go through BF16.  `y` takes the BF16 pre-norm output (T * HV * S values),
/// `y16` the normalized FP16 rows at stride ld16.  Returns false, having launched nothing, on a geometry other than
/// S 128 / HK 16 / HV 32 or 48, a device below sm_90, or T < 1.
bool gdn_chunk16(float* history, const float* qkv, const float* conv_w, float* state, const float* gate, const float* beta,
                 const float* z, const float* gamma, float eps, float l2eps, void* work, void* y, uint16_t* y16, int64_t T,
                 int64_t ld16, void* stream);

}  // namespace strata::prefill
