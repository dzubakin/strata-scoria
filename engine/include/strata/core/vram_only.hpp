#pragma once
// The VRAM-only experts (STRATA_VRAM_ONLY_MIB=<N>, --serve over the expert arena, one GPU).  The arena holds every
// expert of the mask in RAM, and the VRAM cache holds a second copy of thousands of them.  The cache's pre-fill puts
// the profile's pairs in rank order, so its low slots hold the most-routed experts.  Up to N MiB of those give their
// arena pages back: the whole pages of each blob are mapped afresh with no access (anonymous, private).  The RAM goes
// back, and a reader the engine's rules missed faults at once instead of computing with zeros.  Not MADV_DONTNEED:
// HIP (ROCm 7.1) keeps a registered range as a KFD SVM range and faults dropped pages back in (kv_lazy.hpp); a new
// mapping ends the SVM range there.  The VRAM slot is then the only copy, so the engine never evicts those experts:
// the adaptive tier's picks leave them out, the prompt path's loans stay above their slots, the float tier evicts no
// base expert, and the VRAM command refuses.
// The pick and the page span are pure; vram_only_punch maps the pages (vram_only_test, no GPU).

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

/// The residency indices (layer x n_expert + expert) whose arena copy goes, in slot order (the pre-fill's rank):
/// resident at a slot below `slot_end` (where no loan reaches), a base expert when `base` is not empty (the float
/// tier may evict and read an extra again), until the next blob would pass `budget` bytes.
inline std::vector<int64_t> vram_only_pick(const std::vector<int32_t>& res, int64_t n_expert, int64_t slot_end,
                                           const std::vector<uint8_t>& base,
                                           const std::function<uint64_t(int64_t)>& blob_bytes, uint64_t budget) {
    std::vector<std::pair<int32_t, int64_t>> by_slot;   // (slot, index)
    for (size_t i = 0; i < res.size(); ++i)
        if (res[i] >= 0 && res[i] < slot_end && (base.empty() || (i < base.size() && base[i] != 0)))
            by_slot.emplace_back(res[i], (int64_t) i);
    std::sort(by_slot.begin(), by_slot.end());
    std::vector<int64_t> out;
    uint64_t sum = 0;
    for (const auto& [slot, i] : by_slot) {
        const uint64_t b = blob_bytes(i / n_expert);
        if (b > budget - sum) break;
        sum += b;
        out.push_back(i);
    }
    return out;
}

/// The whole pages inside [p, p + n): [lo, hi); lo == hi when there is none.  A page shared with a neighbour stays.
inline std::pair<uintptr_t, uintptr_t> vram_only_span(uintptr_t p, uint64_t n, uintptr_t page) {
    const uintptr_t lo = (p + page - 1) / page * page, hi = (p + (uintptr_t) n) / page * page;
    return {lo, std::max(lo, hi)};
}

/// Maps the whole pages of [p, p + n) afresh with no access.  Returns the bytes given back, or -errno.  On a failure the
/// range may hold the old pages or none, so the caller treats it as given back all the same.
inline int64_t vram_only_punch(const uint8_t* p, uint64_t n) {
#ifndef _WIN32
    const auto [lo, hi] = vram_only_span((uintptr_t) p, n, (uintptr_t) sysconf(_SC_PAGESIZE));
    if (lo >= hi) return 0;
    void* m = mmap((void*) lo, hi - lo, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    return m == MAP_FAILED ? -(int64_t) errno : (int64_t) (hi - lo);
#else
    (void) p, (void) n;
    return -(int64_t) ENOSYS;
#endif
}

}  // namespace strata::core
