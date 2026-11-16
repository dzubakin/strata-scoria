#pragma once
// The lazy KV host copy (STRATA_KV_HOST_LAZY=1, layer.cpp).  A streamed state's host copy is reserved whole (mmap, not
// touched) and registered with the GPU in steps as far as the requests reach.  So the RAM follows the longest request
// instead of the context.  Each array of the copy is a run of `pages` blocks on a page of its own.  A step is at least
// 8,192 cells and a whole number of 4 KiB pages in every array, so no page is registered twice and every registration
// starts on a page.  kv_lazy_pin grows the copy by one registration per array; kv_lazy_shrink (STRATA_KV_HOST_SHRINK=1)
// gives the registrations past a shorter conversation back and drops their pages, which read zero when pinned again.
// The register and unregister calls come from the caller (layer.cpp: cudaHostRegister mapped at the host address and
// noted for the split copies, strata/core/host_ranges.hpp), so the bookkeeping runs without a GPU (kv_lazy_test).

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

/// The cells a lazy copy pins when its state is set up, and the least a shrink keeps.
constexpr int64_t kKvLazyFirstCells = 16384;

struct KvLazy {
    std::vector<std::pair<uint8_t*, uint64_t>> arrays;   // each array's start and its bytes per block
    std::vector<int64_t> ends;                           // each registration's end block, in order (the first starts at 0)
    int64_t done = 0, pages = 0, page_cells = 0;         // blocks pinned, blocks in all, cells per block
};

/// Registers [p, p + n) for the GPU (and notes it for the split copies); false: nothing of it stays registered.
using KvLazyPin = std::function<bool(uint8_t* p, uint64_t n)>;
/// Unregisters [p, p + n), which one KvLazyPin call registered whole (and forgets its note).
using KvLazyUnpin = std::function<void(uint8_t* p, uint64_t n)>;

/// Blocks in one step.
inline int64_t kv_lazy_step(const KvLazy& l) {
    int64_t unit = 1;
    for (const auto& a : l.arrays) unit = std::lcm(unit, (int64_t) (4096 / std::gcd((uint64_t) 4096, a.second)));
    const int64_t min_blocks = (8192 + l.page_cells - 1) / l.page_cells;
    return unit * ((min_blocks + unit - 1) / unit);
}

/// The blocks pinned to hold `cells` cells: whole steps, at most `pages`.
inline int64_t kv_lazy_blocks(const KvLazy& l, int64_t cells) {
    const int64_t step = kv_lazy_step(l);
    return std::min(l.pages, ((cells + l.page_cells - 1) / l.page_cells + step - 1) / step * step);
}

/// Pins the copy as far as `cells` (whole steps): one registration per array for the blocks past `done`.  false: a
/// registration failed; the ones this call made are undone and `done` stays.
inline bool kv_lazy_pin(KvLazy& l, int64_t cells, const KvLazyPin& pin, const KvLazyUnpin& unpin) {
    const int64_t want = kv_lazy_blocks(l, cells);
    if (want <= l.done) return true;
    for (size_t i = 0; i < l.arrays.size(); ++i) {
        const auto& a = l.arrays[i];
        if (pin(a.first + (uint64_t) l.done * a.second, (uint64_t) (want - l.done) * a.second)) continue;
        for (size_t j = 0; j < i; ++j)
            unpin(l.arrays[j].first + (uint64_t) l.done * l.arrays[j].second, (uint64_t) (want - l.done) * l.arrays[j].second);
        return false;
    }
    l.ends.push_back(want);
    l.done = want;
    return true;
}

/// The pinned end a shrink to `cells` leaves: the step that holds them, never below kKvLazyFirstCells; `done` when
/// that gives back less than two steps (a conversation about as long as the last one keeps its pins).
inline int64_t kv_lazy_keep(const KvLazy& l, int64_t cells) {
    const int64_t keep = kv_lazy_blocks(l, std::max<int64_t>(cells, kKvLazyFirstCells));
    return keep + 2 * kv_lazy_step(l) <= l.done ? keep : l.done;
}

/// The pages of blocks [b, e) of every array go back to the system: an anonymous private mapping reads them as zero
/// next time.  Only pages no registration holds.
inline void kv_lazy_drop(const KvLazy& l, int64_t b, int64_t e) {
#ifndef _WIN32
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    for (const auto& a : l.arrays) {
        const uintptr_t lo = ((uintptr_t) (a.first + (uint64_t) b * a.second) + pg - 1) / pg * pg;
        const uintptr_t hi = (uintptr_t) (a.first + (uint64_t) e * a.second) / pg * pg;
        if (lo < hi) (void) madvise((void*) lo, hi - lo, MADV_DONTNEED);
    }
#else
    (void) l, (void) b, (void) e;
#endif
}

/// Gives back the pinned blocks past kv_lazy_keep(cells): the registrations wholly past it are unregistered; the one
/// that holds the new end is unregistered whole and its head registered again (its bytes stay); then the pages past
/// the new end are dropped.  Nothing may read or write the copy meanwhile (a quiet device).  Returns the blocks given
/// back (0: none).  -1: a head could not be registered again; the copy is then pinned to that registration's start
/// only, and the cells past it are lost to the GPU.
inline int64_t kv_lazy_shrink(KvLazy& l, int64_t cells, const KvLazyPin& pin, const KvLazyUnpin& unpin) {
    const int64_t keep = kv_lazy_keep(l, cells), was = l.done;
    if (keep >= was) return 0;
    auto start = [&] { return l.ends.size() > 1 ? l.ends[l.ends.size() - 2] : (int64_t) 0; };
    auto unpin_all = [&](int64_t b, int64_t e) {
        for (const auto& a : l.arrays) unpin(a.first + (uint64_t) b * a.second, (uint64_t) (e - b) * a.second);
    };
    while (!l.ends.empty() && start() >= keep) {
        unpin_all(start(), l.ends.back());
        l.ends.pop_back();
    }
    if (!l.ends.empty() && l.ends.back() > keep) {
        const int64_t b = start();
        unpin_all(b, l.ends.back());
        for (size_t i = 0; i < l.arrays.size(); ++i) {
            const auto& a = l.arrays[i];
            if (pin(a.first + (uint64_t) b * a.second, (uint64_t) (keep - b) * a.second)) continue;
            for (size_t j = 0; j < i; ++j)
                unpin(l.arrays[j].first + (uint64_t) b * l.arrays[j].second, (uint64_t) (keep - b) * l.arrays[j].second);
            l.ends.pop_back();
            l.done = b;
            kv_lazy_drop(l, keep, was);
            return -1;
        }
        l.ends.back() = keep;
    }
    l.done = keep;
    kv_lazy_drop(l, keep, was);
    return was - keep;
}

}  // namespace strata::core
