// include/strata/core/host_ranges.hpp - host memory registered in pieces, and copies that never span two of them.
//
// STRATA_KV_HOST_LAZY=1 (layer.cpp) registers a streamed state's KV host copy in steps, one cudaHostRegister range
// each, as far as the requests reach.  HIP refuses one cudaMemcpyAsync whose host side spans two such ranges
// ("invalid argument", in both directions and with an explicit kind too); CUDA takes it.  Each such registration is
// noted here, and the copies that may touch a host copy (kv_stream.cu's stage, unstage and ring restore, the
// conversation snapshot's copy_nonblocking) go through copy_split_async: one call per piece, split at every noted
// range end inside the source or the target.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace strata::core {

/// Note one registered range [begin, begin + bytes).
void note_registered_range(const void* begin, size_t bytes);

/// Forget the range noted at `begin` (unregistered: STRATA_KV_HOST_SHRINK=1, kv_lazy.hpp).  A later registration
/// there may end inside the old one, and the old end would let one copy span two ranges.
void forget_registered_range(const void* begin);

/// cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream) in pieces that each stay inside one noted range on
/// either side.  With no range noted it is the one plain call.  Returns the first error.
cudaError_t copy_split_async(void* dst, const void* src, size_t bytes, cudaStream_t stream);

}  // namespace strata::core
