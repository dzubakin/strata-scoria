#pragma once
// The VRAM-only experts (STRATA_VRAM_ONLY_MIB=<N>, --serve over the expert arena, one GPU).  The arena holds every
// expert of the mask in RAM, and the VRAM cache holds a second copy of thousands of them.  The cache's pre-fill puts
// the profile's pairs in rank order, so its low slots hold the most-routed experts.  Up to N MiB of those give their
// arena pages back: the whole pages of each blob are mapped afresh with no access (anonymous, private).  The RAM goes
// back, and a reader the engine's rules missed faults at once instead of computing with zeros.  Not MADV_DONTNEED:
// the GPU driver faults dropped pages of a registered range back in (kv_lazy.hpp); a new mapping ends the range there.
// No GPU registration may ever cover a punched page.  A punch under the arena's one registration, or under ranges
// unregistered and registered again around the holes, made the GPU's copies out of the registered pages after a hole
// fault (HIP on Linux).  So the pick is predicted before the arena opens (vram_only_predict: the profile's base pairs in
// rank order, as the pre-fill places them), the arena registers only the gaps between the predicted blobs' whole pages
// that can hold a whole blob (vram_only_gaps, pin by need).  The holes are kept off huge pages, so the punch splits no
// huge page that a registered range shares.  After the pre-fill and the prompt path's loan, the predicted experts the cache holds below
// the loan (vram_only_confirm) are punched; the rest stay as unregistered RAM.  A punched blob reads as unpinned from
// the start, so no async copy and no PCIe read ever takes it.  The VRAM slot is then the only copy, so the engine never
// evicts those experts: the adaptive tier's picks leave them out, the prompt path's loans stay above their slots, the
// float tier evicts no base expert, and the VRAM command refuses.
// The prediction, the confirmation, the page span, the holes and the gaps are pure; vram_only_punch maps the pages
// (vram_only_test, no GPU).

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

/// The residency indices (layer x n_expert + expert) whose arena copy is to go, in rank order: the profile's pairs as
/// the cache's pre-fill admits them, a base expert only when `base` is not empty (the float tier may evict and read an
/// extra again), until the next blob would pass `budget` bytes.  A pair outside the geometry is skipped.
inline std::vector<int64_t> vram_only_predict(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t n_layers,
                                              int64_t n_expert, const std::vector<uint8_t>& base,
                                              const std::function<uint64_t(int64_t)>& blob_bytes, uint64_t budget) {
    std::vector<int64_t> out;
    std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
    uint64_t sum = 0;
    for (const auto& [l, e] : ranked) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) continue;
        const size_t i = (size_t) (l * n_expert + e);
        if (seen[i] || (!base.empty() && (i >= base.size() || base[i] == 0))) continue;
        seen[i] = 1;
        const uint64_t b = blob_bytes(l);
        if (b > budget - sum) break;
        sum += b;
        out.push_back((int64_t) i);
    }
    return out;
}

/// Of the predicted indices, those the cache holds at a slot below `slot_end` (where no loan reaches), in their order.
inline std::vector<int64_t> vram_only_confirm(const std::vector<int64_t>& predicted, const std::vector<int32_t>& res,
                                              int64_t slot_end) {
    std::vector<int64_t> out;
    for (const int64_t i : predicted)
        if (i >= 0 && (size_t) i < res.size() && res[(size_t) i] >= 0 && res[(size_t) i] < slot_end) out.push_back(i);
    return out;
}

/// The whole pages inside [p, p + n): [lo, hi); lo == hi when there is none.  A page shared with a neighbour stays.
inline std::pair<uintptr_t, uintptr_t> vram_only_span(uintptr_t p, uint64_t n, uintptr_t page) {
    const uintptr_t lo = (p + page - 1) / page * page, hi = (p + (uintptr_t) n) / page * page;
    return {lo, std::max(lo, hi)};
}

/// The holes of the given blobs (address, bytes) as offsets from `base`: each blob's whole pages, sorted, the touching
/// and overlapping ones merged; a blob with no whole page adds none.
inline std::vector<std::pair<uint64_t, uint64_t>> vram_only_holes(const std::vector<std::pair<uintptr_t, uint64_t>>& blobs,
                                                                  uintptr_t base, uintptr_t page) {
    std::vector<std::pair<uint64_t, uint64_t>> h;   // [start, end) first, (offset, length) on return
    for (const auto& [p, n] : blobs) {
        const auto [lo, hi] = vram_only_span(p, n, page);
        if (lo < hi) h.emplace_back((uint64_t) (lo - base), (uint64_t) (hi - base));
    }
    std::sort(h.begin(), h.end());
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (const auto& [a, b] : h) {
        if (!out.empty() && a <= out.back().second) out.back().second = std::max(out.back().second, b);
        else out.emplace_back(a, b);
    }
    for (auto& r : out) r.second -= r.first;
    return out;
}

/// The ranges (offset, length) of [0, total) outside `holes` (offset, length; sorted, disjoint): what the arena
/// registers.  A hole past `total` is cut there.  A gap shorter than `min_len` (the smallest blob) holds no whole blob,
/// so it is left out: it would only add a registration that no read uses.
inline std::vector<std::pair<uint64_t, uint64_t>> vram_only_gaps(const std::vector<std::pair<uint64_t, uint64_t>>& holes,
                                                                 uint64_t total, uint64_t min_len = 0) {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    uint64_t cur = 0;
    const auto add = [&](uint64_t a, uint64_t n) {
        if (n > 0 && n >= min_len) out.emplace_back(a, n);
    };
    for (const auto& [a, n] : holes) {
        if (a >= total) break;
        if (a > cur) add(cur, a - cur);
        cur = std::max(cur, std::min(total, a + n));
    }
    if (cur < total) add(cur, total - cur);
    return out;
}

/// True when a range of `regs` and a hole of `holes` (both (offset, length), sorted by offset, each disjoint) share a byte.
inline bool vram_only_meets(const std::vector<std::pair<uint64_t, uint64_t>>& regs,
                            const std::vector<std::pair<uint64_t, uint64_t>>& holes) {
    size_t h = 0;
    for (const auto& [a, n] : regs) {
        while (h < holes.size() && holes[h].first + holes[h].second <= a) ++h;
        if (h < holes.size() && holes[h].first < a + n) return true;
    }
    return false;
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
