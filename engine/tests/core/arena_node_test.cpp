// STRATA_ARENA_NODE (include/strata/core/arena_node.hpp).  No GPU.  Cases: the switch and headroom readers, the node
// meminfo reader on a real two-node sample and on a short one, the bound size (whole arena, a part in whole 2 MiB, none),
// and on Linux the real mbind of a fresh mapping to node 0, read back by get_mempolicy.
#include "strata/core/arena_node.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace an = strata::core::arena_node;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

// node 0 of a two-node laptop with the engine down (sysfs text, abridged)
const char* kNode0 =
    "Node 0 MemTotal:       33226532 kB\n"
    "Node 0 MemFree:         2248604 kB\n"
    "Node 0 MemUsed:        30977928 kB\n"
    "Node 0 Active(file):    5097376 kB\n"
    "Node 0 Inactive(file):  3000000 kB\n"
    "Node 0 FilePages:       8097376 kB\n"
    "Node 0 Mapped:          1922300 kB\n";

void readers() {
    CHECK(an::parse_node(nullptr) == -1);
    CHECK(an::parse_node("") == -1);
    CHECK(an::parse_node("0") == 0);
    CHECK(an::parse_node("1") == 1);
    CHECK(an::parse_node("63") == 63);
    CHECK(an::parse_node("64") == -1);
    CHECK(an::parse_node("-1") == -1);
    CHECK(an::parse_node("0x") == -1);
    CHECK(an::parse_node("node0") == -1);
    CHECK(an::parse_headroom(nullptr) == 3072 * kMiB);
    CHECK(an::parse_headroom("") == 3072 * kMiB);
    CHECK(an::parse_headroom("1024") == kGiB);
    CHECK(an::parse_headroom("0") == 0);
    CHECK(an::parse_headroom("-5") == 3072 * kMiB);
    CHECK(an::parse_headroom("2G") == 3072 * kMiB);
}

void meminfo() {
    const an::NodeMem m = an::parse_node_meminfo(kNode0);
    CHECK(m.ok);
    CHECK(m.free == 2248604ull << 10);
    CHECK(m.file == (5097376ull + 3000000ull) << 10);
    const an::NodeMem shortm = an::parse_node_meminfo("Node 0 MemFree: 100 kB\nNode 0 Active(file): 5 kB\n");
    CHECK(!shortm.ok);
    CHECK(!an::parse_node_meminfo("").ok);
}

void sizes() {
    an::NodeMem m;
    m.ok = true;
    m.free = 20 * kGiB;
    m.file = 10 * kGiB;
    const uint64_t arena = 23 * kGiB + 77 * kMiB + 4096;   // not a 2 MiB multiple: the whole arena binds as it is
    CHECK(an::bound_bytes(arena, m, 3 * kGiB) == arena);
    m.file = 5 * kGiB + 3 * kMiB;                           // gives 25 GiB + 3 MiB: 22 GiB + 3 MiB after the headroom
    CHECK(an::bound_bytes(arena, m, 3 * kGiB) == 22 * kGiB + 2 * kMiB);
    m.free = 1 * kGiB;
    m.file = 2 * kGiB;
    CHECK(an::bound_bytes(arena, m, 3 * kGiB) == 0);        // gives exactly the headroom
    m.ok = false;
    m.free = 40 * kGiB;
    CHECK(an::bound_bytes(arena, m, 0) == 0);               // no meminfo: nothing bound
}

void bind_switch() {
    unsetenv("STRATA_ARENA_NODE");
    CHECK(an::bind(nullptr, kGiB).empty());
    setenv("STRATA_ARENA_NODE", "x", 1);
    CHECK(an::bind(nullptr, kGiB).find("ignored") != std::string::npos);
    unsetenv("STRATA_ARENA_NODE");
}

#if defined(__linux__) && defined(SYS_get_mempolicy)
// a fresh 8 MiB mapping bound to node 0 with no headroom: get_mempolicy reads MPOL_BIND and node 0 at its first byte
void bind_real() {
    const uint64_t bytes = 8 * kMiB;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    if (p == MAP_FAILED) return;
    setenv("STRATA_ARENA_NODE", "0", 1);
    setenv("STRATA_ARENA_NODE_HEADROOM_MIB", "0", 1);
    const std::string note = an::bind(p, bytes);
    unsetenv("STRATA_ARENA_NODE");
    unsetenv("STRATA_ARENA_NODE_HEADROOM_MIB");
    CHECK(note.find("0.01 of 0.01 GiB bound") != std::string::npos);
    int mode = -1;
    unsigned long mask = 0;
    CHECK(syscall(SYS_get_mempolicy, &mode, &mask, (unsigned long) (sizeof mask * 8), p, 2ul /* MPOL_F_ADDR */) == 0);
    CHECK(mode == 2 /* MPOL_BIND */);
    CHECK(mask == 1ul);
    static_cast<volatile char*>(p)[0] = 1;   // a fault under the bind succeeds
    munmap(p, bytes);
    if (failed) std::fprintf(stderr, "bind note: %s\n", note.c_str());
}
#endif
}  // namespace

int main() {
    readers();
    meminfo();
    sizes();
    bind_switch();
#if defined(__linux__) && defined(SYS_get_mempolicy)
    bind_real();
#endif
    if (failed) {
        std::fprintf(stderr, "arena_node_test: %d failed\n", failed);
        return 1;
    }
    std::printf("arena_node_test: ok\n");
    return 0;
}
