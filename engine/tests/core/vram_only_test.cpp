// The VRAM-only experts (strata/core/vram_only.hpp): the prediction takes the profile's pairs in rank order, only base
// experts when a base is set, skips repeats and pairs outside the geometry, and stops at the budget; the confirmation
// keeps the predicted experts the cache holds below the loan; the page span rounds inward; the punch gives a blob's whole
// pages back on a real mapping and leaves its neighbours' bytes; the holes merge; the gaps are the rest of the arena,
// none shorter than a blob; a registered range meets a hole only when they share a byte.  No GPU.   vram_only_test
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
    auto bytes = [](int64_t l) -> uint64_t { return l == 0 ? 100 : 200; };
    using P = std::vector<std::pair<int32_t, int32_t>>;
    using I = std::vector<int64_t>;
    const P ranked = {{0, 2}, {1, 0}, {1, 3}, {0, 3}, {1, 1}, {0, 0}};

    // rank order, every pair under a large budget
    CHECK((sc::vram_only_predict(ranked, 2, NE, {}, bytes, 1 << 20) == I{2, 4, 7, 3, 5, 0}));
    // the budget: 100 + 200 = 300 fit; the next 200 would pass 450; nothing past the first that does not fit
    CHECK((sc::vram_only_predict(ranked, 2, NE, {}, bytes, 450) == I{2, 4}));
    CHECK((sc::vram_only_predict(ranked, 2, NE, {}, bytes, 500) == I{2, 4, 7}));
    CHECK(sc::vram_only_predict(ranked, 2, NE, {}, bytes, 99).empty());
    // only base experts when a base is set: the extras (layer 0 e2, layer 1 e3) stay
    const std::vector<uint8_t> base = {1, 1, 0, 1, 1, 1, 1, 0};
    CHECK((sc::vram_only_predict(ranked, 2, NE, base, bytes, 1 << 20) == I{4, 3, 5, 0}));
    // a repeat counts once, a pair outside the geometry is skipped
    CHECK((sc::vram_only_predict({{0, 1}, {2, 0}, {0, 4}, {-1, 0}, {0, 1}, {1, 2}}, 2, NE, {}, bytes, 1 << 20) == I{1, 6}));
    CHECK((sc::vram_only_predict({{0, 1}, {0, 1}, {0, 2}}, 2, NE, {}, bytes, 200) == I{1, 2}));

    // the confirmation: the predicted experts held below the loan's first slot, in the prediction's order
    const std::vector<int32_t> res = {5, -1, 0, 3,    // layer 0: e0 slot 5, e2 slot 0, e3 slot 3
                                      1, 4, -1, 2};   // layer 1: e0 slot 1, e1 slot 4, e3 slot 2
    CHECK((sc::vram_only_confirm({2, 4, 7, 3, 5, 0}, res, 1 << 20) == I{2, 4, 7, 3, 5, 0}));
    CHECK((sc::vram_only_confirm({2, 4, 7, 3, 5, 0}, res, 3) == I{2, 4, 7}));
    CHECK((sc::vram_only_confirm({1, 6, 3, 9, -1}, res, 1 << 20) == I{3}));   // not cached, out of range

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

    // the gaps: the rest of [0, total), a hole past the end cut there, a gap shorter than the smallest blob left out
    CHECK((sc::vram_only_gaps({{10, 10}, {50, 20}}, 100) == R{{0, 10}, {20, 30}, {70, 30}}));
    CHECK((sc::vram_only_gaps({{0, 10}, {90, 20}}, 100) == R{{10, 80}}));
    CHECK((sc::vram_only_gaps({{0, 100}}, 100).empty()));
    CHECK((sc::vram_only_gaps({}, 100) == R{{0, 100}}));
    CHECK((sc::vram_only_gaps({{10, 10}, {150, 20}}, 100) == R{{0, 10}, {20, 80}}));
    CHECK((sc::vram_only_gaps({{10, 10}, {50, 20}}, 100, 30) == R{{20, 30}, {70, 30}}));
    CHECK((sc::vram_only_gaps({{10, 10}, {50, 20}}, 100, 31).empty()));

    // a registered range meets a hole only when they share a byte; touching is no meeting
    CHECK(!sc::vram_only_meets({{0, 10}, {20, 30}, {70, 30}}, {{10, 10}, {50, 20}}));
    CHECK(sc::vram_only_meets({{0, 11}}, {{10, 10}}));
    CHECK(sc::vram_only_meets({{0, 10}, {69, 31}}, {{10, 10}, {50, 20}}));
    CHECK(sc::vram_only_meets({{0, 100}}, {{40, 5}}));
    CHECK(sc::vram_only_meets({{42, 1}}, {{0, 10}, {40, 5}}));
    CHECK(!sc::vram_only_meets({}, {{0, 10}}) && !sc::vram_only_meets({{0, 10}}, {}));

    if (g_fail == 0) std::printf("vram_only_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
