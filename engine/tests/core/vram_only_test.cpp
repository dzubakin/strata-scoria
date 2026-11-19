// The VRAM-only experts (strata/core/vram_only.hpp): the pick takes resident experts in slot order, only below the
// loan's first slot, only base experts when a base is set, and stops at the budget; the page span rounds inward; the
// punch gives a blob's whole pages back on a real mapping and leaves its neighbours' bytes; the holes merge; the
// registration split keeps the ranges no hole meets and registers the rest around the holes.  No GPU.   vram_only_test
#include "strata/core/vram_only.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sc = strata::core;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "vram_only_test:%d: FAIL %s\n", __LINE__, #c);   \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

bool resident(const uint8_t* p) {
    unsigned char v = 0;
    return mincore((void*) p, 1, &v) == 0 && (v & 1) != 0;
}

// the permissions of the mapping that holds `p` (/proc/self/maps), "" when none does
std::string perms(const uint8_t* p) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (f == nullptr) return "";
    char line[512];
    std::string out;
    while (out.empty() && std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long lo = 0, hi = 0;
        char pr[8] = {0};
        if (std::sscanf(line, "%lx-%lx %7s", &lo, &hi, pr) == 3 && (uintptr_t) p >= lo && (uintptr_t) p < hi) out = pr;
    }
    std::fclose(f);
    return out;
}
}  // namespace

int main() {
    // 2 layers x 4 experts; layer 1's blobs are twice layer 0's
    const int64_t NE = 4;
    const std::vector<int32_t> res = {5, -1, 0, 3,    // layer 0: e0 slot 5, e2 slot 0, e3 slot 3
                                      1, 4, -1, 2};   // layer 1: e0 slot 1, e1 slot 4, e3 slot 2
    auto bytes = [](int64_t l) -> uint64_t { return l == 0 ? 100 : 200; };

    // slot order, every resident one under a large budget and no loan
    CHECK((sc::vram_only_pick(res, NE, 1 << 20, {}, bytes, 1 << 20) == std::vector<int64_t>{2, 4, 7, 3, 5, 0}));
    // only below the loan's first slot
    CHECK((sc::vram_only_pick(res, NE, 3, {}, bytes, 1 << 20) == std::vector<int64_t>{2, 4, 7}));
    // the budget: slot 0 (100) + slot 1 (200) = 300 fit; slot 2 (200) would pass 450; nothing past the first that does not fit
    CHECK((sc::vram_only_pick(res, NE, 1 << 20, {}, bytes, 450) == std::vector<int64_t>{2, 4}));
    CHECK((sc::vram_only_pick(res, NE, 1 << 20, {}, bytes, 500) == std::vector<int64_t>{2, 4, 7}));
    CHECK(sc::vram_only_pick(res, NE, 1 << 20, {}, bytes, 99).empty());
    // only base experts when a base is set: the extras (layer 0 e2, layer 1 e3) stay
    const std::vector<uint8_t> base = {1, 1, 0, 1, 1, 1, 1, 0};
    CHECK((sc::vram_only_pick(res, NE, 1 << 20, base, bytes, 1 << 20) == std::vector<int64_t>{4, 3, 5, 0}));

    // the span: whole pages only
    CHECK((sc::vram_only_span(4096, 3 * 4096, 4096) == std::pair<uintptr_t, uintptr_t>{4096, 4 * 4096}));
    CHECK((sc::vram_only_span(4097, 3 * 4096, 4096) == std::pair<uintptr_t, uintptr_t>{2 * 4096, 4 * 4096}));
    CHECK((sc::vram_only_span(4097, 4096, 4096) == std::pair<uintptr_t, uintptr_t>{2 * 4096, 2 * 4096}));
    CHECK((sc::vram_only_span(100, 10, 4096) == std::pair<uintptr_t, uintptr_t>{4096, 4096}));

    // the punch on a real mapping: a blob from the middle of page 1 to the middle of page 5 gives pages 2-4 back; the
    // bytes of pages 1 and 5 stay, and the punched pages are no longer resident
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    uint8_t* m = (uint8_t*) mmap(nullptr, 8 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(m != MAP_FAILED);
    if (m != MAP_FAILED) {
        std::memset(m, 0x5a, 8 * pg);
        const uint8_t* blob = m + pg + pg / 2;
        const int64_t got = sc::vram_only_punch(blob, 4 * pg);
        CHECK(got == (int64_t) (3 * pg));
        CHECK(m[pg + pg / 2] == 0x5a && m[2 * pg - 1] == 0x5a);       // the head's shared page
        CHECK(m[5 * pg] == 0x5a && m[5 * pg + pg / 2 - 1] == 0x5a);   // the tail's shared page
        CHECK(m[0] == 0x5a && m[7 * pg] == 0x5a);
        CHECK(resident(m + pg) && !resident(m + 2 * pg) && !resident(m + 4 * pg) && resident(m + 5 * pg));
        // no access: a reader the engine missed faults instead of reading zeros
        CHECK(perms(m + 2 * pg) == "---p" && perms(m + 4 * pg) == "---p" && perms(m + 5 * pg) == "rw-p");
        CHECK(sc::vram_only_punch(m + 6 * pg + 1, pg) == 0);   // no whole page inside
        CHECK(m[6 * pg + 1] == 0x5a);
        munmap(m, 8 * pg);
    }

    // the holes: offsets from the base, whole pages, sorted, touching ones merged, a blob with no whole page adds none
    using R = std::vector<std::pair<uint64_t, uint64_t>>;
    const uintptr_t B = 10 * 4096;
    CHECK((sc::vram_only_holes({{B + 5 * 4096, 4096}, {B, 2 * 4096}, {B + 2 * 4096, 4096}, {B + 7 * 4096 + 1, 4096}}, B, 4096) ==
           R{{0, 3 * 4096}, {5 * 4096, 4096}}));
    CHECK((sc::vram_only_holes({{B + 100, 3 * 4096}, {B + 100, 3 * 4096}}, B, 4096) == R{{4096, 2 * 4096}}));
    CHECK(sc::vram_only_holes({{B + 1, 4096}}, B, 4096).empty());

    // the split: a range that meets no hole stays; one that does is dropped and its parts outside the holes come back
    {
        const auto s = sc::vram_only_split({{0, 100}}, {{10, 10}, {50, 20}});
        CHECK(s.keep.empty() && (s.drop == std::vector<uint64_t>{0}) && (s.redo == R{{0, 10}, {20, 30}, {70, 30}}));
    }
    {
        const auto s = sc::vram_only_split({{0, 40}, {60, 40}}, {{10, 5}});
        CHECK((s.keep == R{{60, 40}}) && (s.drop == std::vector<uint64_t>{0}) && (s.redo == R{{0, 10}, {15, 25}}));
    }
    {   // a hole across two ranges cuts both
        const auto s = sc::vram_only_split({{0, 40}, {50, 50}}, {{30, 30}});
        CHECK(s.keep.empty() && (s.drop == std::vector<uint64_t>{0, 50}) && (s.redo == R{{0, 30}, {60, 40}}));
    }
    {   // holes at both ends; a hole outside every range; a hole over a whole range
        const auto s = sc::vram_only_split({{0, 100}}, {{0, 10}, {90, 10}});
        CHECK(s.keep.empty() && (s.redo == R{{10, 80}}));
        const auto t = sc::vram_only_split({{0, 40}}, {{50, 10}});
        CHECK((t.keep == R{{0, 40}}) && t.drop.empty() && t.redo.empty());
        const auto u = sc::vram_only_split({{0, 40}, {50, 10}}, {{45, 20}});
        CHECK((u.keep == R{{0, 40}}) && (u.drop == std::vector<uint64_t>{50}) && u.redo.empty());
        const auto v = sc::vram_only_split({{0, 40}, {50, 10}}, {{40, 10}});   // a hole between two ranges, touching both
        CHECK((v.keep == R{{0, 40}, {50, 10}}) && v.drop.empty() && v.redo.empty());
    }

    if (g_fail == 0) std::printf("vram_only_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
