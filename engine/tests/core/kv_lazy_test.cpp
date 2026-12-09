// The lazy KV host copy's pins (strata/core/kv_lazy.hpp) on a real reservation, the GPU registration replaced by a
// ledger.  The ledger refuses a page registered twice, an unregister that is not exactly one earlier registration, and
// a registration that does not start on a page.  A round trip: pin to 150K cells, fill, shrink to 20K, pin to 100K.
// The kept bytes stay; the ones past the shrink read zero and leave the RAM; the ledger always holds [0, done) of every
// array exactly.  Also: no shrink by less than two steps; never below the first pin; whole registrations go without a
// pin again; a failed pin undoes its own registrations; pages the system holds (mlock) go back all the same; a range
// that cannot be mapped afresh reports its errno.  No GPU.   kv_lazy_test
#include "strata/core/kv_lazy.hpp"

#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

namespace sc = strata::core;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "kv_lazy_test:%d: FAIL %s\n", __LINE__, #c);     \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

struct Ledger {
    std::map<uintptr_t, uintptr_t> regs;   // begin -> end
    int pins = 0, unpins = 0, fail_at = -1;   // fail_at: the pin call (0-based, counted by `pins`) that fails
    bool pin(uint8_t* p, uint64_t n) {
        const int k = pins++;
        if (k == fail_at) return false;
        const uintptr_t b = (uintptr_t) p, e = b + n;
        if (n == 0 || b % 4096 != 0) { std::fprintf(stderr, "kv_lazy_test: a registration off a page\n"); ++g_fail; return false; }
        auto it = regs.lower_bound(b);
        if ((it != regs.end() && it->first < e) || (it != regs.begin() && std::prev(it)->second > b)) {
            std::fprintf(stderr, "kv_lazy_test: a page registered twice\n");
            ++g_fail;
            return false;
        }
        regs[b] = e;
        return true;
    }
    void unpin(uint8_t* p, uint64_t n) {
        ++unpins;
        auto it = regs.find((uintptr_t) p);
        if (it == regs.end() || it->second != (uintptr_t) p + n) {
            std::fprintf(stderr, "kv_lazy_test: an unregister of no registration\n");
            ++g_fail;
            return;
        }
        regs.erase(it);
    }
};

uint8_t pattern(size_t array, uint64_t at) { return (uint8_t) (1 + (array * 7 + at * 131 + at / 4096) % 251); }

// every array's registrations cover [0, done) blocks exactly, end to end, and end where l.ends say
bool ledger_matches(const sc::KvLazy& l, const Ledger& g) {
    size_t n = 0;
    for (const auto& a : l.arrays) {
        uintptr_t at = (uintptr_t) a.first;
        for (const int64_t e : l.ends) {
            auto it = g.regs.find(at);
            if (it == g.regs.end() || it->second != (uintptr_t) a.first + (uint64_t) e * a.second) return false;
            at = it->second;
            ++n;
        }
        if (at != (uintptr_t) a.first + (uint64_t) l.done * a.second) return false;
    }
    return n == g.regs.size();
}

// blocks [b, e) of every array hold the pattern (want = true) or zero
bool bytes_are(const sc::KvLazy& l, int64_t b, int64_t e, bool want) {
    for (size_t i = 0; i < l.arrays.size(); ++i) {
        const auto& a = l.arrays[i];
        for (uint64_t at = (uint64_t) b * a.second; at < (uint64_t) e * a.second; ++at)
            if (a.first[at] != (want ? pattern(i, at) : 0)) return false;
    }
    return true;
}
// the resident pages of blocks [b, e) of every array (mincore)
size_t resident(const sc::KvLazy& l, int64_t b, int64_t e) {
#ifdef __APPLE__
    using Vec = char;
#else
    using Vec = unsigned char;
#endif
    size_t n = 0;
    for (const auto& a : l.arrays) {
        const uintptr_t lo = ((uintptr_t) (a.first + (uint64_t) b * a.second) + 4095) & ~(uintptr_t) 4095;
        const uintptr_t hi = (uintptr_t) (a.first + (uint64_t) e * a.second) & ~(uintptr_t) 4095;
        if (lo >= hi) continue;
        std::vector<Vec> v((hi - lo) / 4096);
        if (mincore((void*) lo, hi - lo, v.data()) != 0) return SIZE_MAX;
        for (const Vec c : v) n += c & 1;
    }
    return n;
}
void fill(const sc::KvLazy& l, int64_t b, int64_t e) {
    for (size_t i = 0; i < l.arrays.size(); ++i)
        for (uint64_t at = (uint64_t) b * l.arrays[i].second; at < (uint64_t) e * l.arrays[i].second; ++at)
            l.arrays[i].first[at] = pattern(i, at);
}

// a copy as layer.cpp lays it out: 4096 blocks of 64 cells (262,144 cells), the hybrid K8V4 arrays, each on a page
sc::KvLazy make_copy() {
    sc::KvLazy l;
    l.pages = 4096;
    l.page_cells = 64;
    const uint64_t per[3] = {64 * 128, 64 * 4 * 2, 64 * 72};   // K int8, K scales, V Q4_0 (bytes per block)
    uint64_t bytes = 0;
    for (const uint64_t b : per) bytes += (b * (uint64_t) l.pages + 4095) & ~4095ull;
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) { std::fprintf(stderr, "kv_lazy_test: mmap failed\n"); std::exit(2); }
    uint64_t used = 0;
    for (const uint64_t b : per) {
        l.arrays.push_back({(uint8_t*) m + used, b});
        used += (b * (uint64_t) l.pages + 4095) & ~4095ull;
    }
    return l;
}
}  // namespace

int main() {
    Ledger g;
    const sc::KvLazyPin pin = [&](uint8_t* p, uint64_t n) { return g.pin(p, n); };
    const sc::KvLazyUnpin unpin = [&](uint8_t* p, uint64_t n) { g.unpin(p, n); };
    sc::KvLazy l = make_copy();
    const int64_t step = sc::kv_lazy_step(l), first = sc::kv_lazy_blocks(l, sc::kKvLazyFirstCells);
    CHECK(step == 128 && first == 256);   // 8,192 cells a step; the first pin is two steps
    uint64_t per_block = 0;
    for (const auto& a : l.arrays) per_block += a.second;
    CHECK(sc::kv_lazy_unpinned_bytes(l) == (uint64_t) l.pages * per_block);   // nothing pinned: the whole copy
    // #12825: what a pin to `cells` will hold, asked before the pin (the RAM copy makes that room first)
    CHECK(sc::kv_lazy_bytes_at(l, 0) == 0);
    CHECK(sc::kv_lazy_bytes_at(l, sc::kKvLazyFirstCells) == (uint64_t) first * per_block);
    CHECK(sc::kv_lazy_bytes_at(l, (int64_t) l.pages * l.page_cells * 2) == (uint64_t) l.pages * per_block);

    // grow: the first pin, then one more registration per array to 150K cells
    CHECK(sc::kv_lazy_pin(l, sc::kKvLazyFirstCells, pin, unpin) && l.done == first);
    CHECK(sc::kv_lazy_pin(l, 150000, pin, unpin));
    const int64_t long_end = sc::kv_lazy_blocks(l, 150000);
    CHECK(l.done == long_end && l.ends.size() == 2 && ledger_matches(l, g));
    CHECK(sc::kv_lazy_unpinned_bytes(l) == (uint64_t) (l.pages - long_end) * per_block);
    CHECK(sc::kv_lazy_bytes_at(l, 100) == (uint64_t) long_end * per_block);   // never below what is pinned now
    fill(l, 0, l.done);

    // a request about as long keeps its pins (less than two steps to give back)
    CHECK(sc::kv_lazy_shrink(l, 150000 - 64 * step, pin, unpin) == 0 && l.done == long_end && ledger_matches(l, g));

    // shrink to 20K: the second registration holds the new end, so it is unpinned whole and its head pinned again
    const int64_t keep = sc::kv_lazy_blocks(l, 20000);
    CHECK(keep == 384);
    const int pins0 = g.pins;
    CHECK(sc::kv_lazy_shrink(l, 20000, pin, unpin) == long_end - keep);
    CHECK(l.done == keep && g.pins - pins0 == 3 && ledger_matches(l, g));
    CHECK(l.drop_errno == 0 && resident(l, keep, long_end) == 0);   // the ones given back left the RAM (a read maps them)
    CHECK(bytes_are(l, 0, keep, true));          // the kept cells keep their bytes
    CHECK(bytes_are(l, keep, long_end, false));  // the ones given back read zero

    // grow again to 100K: the new registration starts at the kept end; its fresh pages are zero
    CHECK(sc::kv_lazy_pin(l, 100000, pin, unpin));
    const int64_t mid_end = sc::kv_lazy_blocks(l, 100000);
    CHECK(l.done == mid_end && l.ends.size() == 3 && ledger_matches(l, g));
    CHECK(bytes_are(l, 0, keep, true) && bytes_are(l, keep, mid_end, false));
    fill(l, keep, mid_end);

    // never below the first pin
    CHECK(sc::kv_lazy_shrink(l, 100, pin, unpin) == mid_end - first);
    CHECK(l.done == first && l.ends.size() == 1 && ledger_matches(l, g));
    CHECK(bytes_are(l, 0, first, true) && bytes_are(l, first, mid_end, false));

    // step-sized growth leaves one registration per step: a shrink to a step end pins nothing again
    for (int64_t c = 3; c <= 10; ++c) CHECK(sc::kv_lazy_pin(l, c * step * l.page_cells, pin, unpin));
    CHECK(l.done == 10 * step && l.ends.size() == 9 && ledger_matches(l, g));
    const int pins1 = g.pins, unpins1 = g.unpins;
    CHECK(sc::kv_lazy_shrink(l, 5 * step * l.page_cells, pin, unpin) == 5 * step);
    CHECK(l.done == 5 * step && g.pins == pins1 && g.unpins - unpins1 == 15 && ledger_matches(l, g));

    // a failed pin of the second array undoes the first array's registration and keeps `done`
    g.fail_at = g.pins + 1;
    CHECK(!sc::kv_lazy_pin(l, 9 * step * l.page_cells, pin, unpin));
    CHECK(l.done == 5 * step && ledger_matches(l, g));

    // a head that cannot be pinned again: -1, the copy pinned to that registration's start, the ledger consistent
    CHECK(sc::kv_lazy_pin(l, 12 * step * l.page_cells, pin, unpin) && ledger_matches(l, g));
    g.fail_at = g.pins + 2;
    CHECK(sc::kv_lazy_shrink(l, 7 * step * l.page_cells, pin, unpin) == -1);
    CHECK(l.done == 5 * step && ledger_matches(l, g));

    // pages the system holds past the new end: MADV_DONTNEED leaves them (HIP keeps a KFD SVM range after the
    // unregister and faults them back in; here an mlock refuses it); a new mapping gives them back all the same
    {
        sc::KvLazy m = make_copy();
        CHECK(sc::kv_lazy_pin(m, 150000, pin, unpin));
        fill(m, 0, m.done);
        const int64_t end = m.done, cut = sc::kv_lazy_blocks(m, 20000);
        if (mlock(m.arrays[0].first + (uint64_t) cut * m.arrays[0].second, 1 << 20) != 0) {
            std::printf("kv_lazy_test: mlock refused (raise ulimit -l): the held pages case is skipped\n");
        } else {
            CHECK(sc::kv_lazy_shrink(m, 20000, pin, unpin) == end - cut && m.drop_errno == 0);
            CHECK(resident(m, cut, end) == 0 && bytes_are(m, 0, cut, true) && bytes_are(m, cut, end, false));
        }
    }

    // a range that cannot be mapped afresh (an array past the user address space; nothing reads it): its errno in
    // drop_errno, the other arrays give their pages back; the next shrink starts with no errno
    {
        sc::KvLazy m = make_copy();
        m.arrays.push_back({(uint8_t*) (uintptr_t) 0xfff0000000000000ull, 4096});
        CHECK(sc::kv_lazy_pin(m, 150000, pin, unpin));
        sc::KvLazy real = m;
        real.arrays.pop_back();
        fill(real, 0, m.done);
        const int64_t end = m.done, cut = sc::kv_lazy_blocks(m, 20000);
        CHECK(sc::kv_lazy_shrink(m, 20000, pin, unpin) == end - cut && m.drop_errno != 0);
        CHECK(resident(real, cut, end) == 0 && bytes_are(real, cut, end, false));
        CHECK(sc::kv_lazy_shrink(m, 20000, pin, unpin) == 0 && m.drop_errno == 0);
        // a head that cannot be pinned again: -1, and the drop's errno all the same
        CHECK(sc::kv_lazy_pin(m, 150000, pin, unpin));
        g.fail_at = g.pins;
        CHECK(sc::kv_lazy_shrink(m, 80000, pin, unpin) == -1 && m.done == cut && m.drop_errno != 0);
    }

    std::printf("kv_lazy_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
