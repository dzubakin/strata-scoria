// STRATA_ARENA_NODE=<n>: the anonymous expert arena takes its pages from NUMA node n (Linux).
//
// A machine whose RAM forms two nodes of unequal speed can put a large part of the arena on the slow node.  Example: a
// laptop with a 16 GB and a 32 GB module; node 0 is the dual-channel 32 GB, node 1 the single-channel 16 GB tail at half
// the read rate.  The default local policy spills an allocation to node 1 as soon as node 0 runs short of free pages,
// even while node 0 holds clean file cache.  The arena's pages are pinned by the register, so nothing moves them later:
// 28-51 % of the engine's memory stayed on node 1, a different share at each start.  MPOL_PREFERRED behaves like that default.
//
// So the engine binds the arena range (MPOL_BIND) before the register faults it in, and node n reclaims its cache for it.
// The guard binds only what the node can give: its free pages plus its file cache, less a headroom
// (STRATA_ARENA_NODE_HEADROOM_MIB, default 3072).  The rest of the arena keeps the default policy, so a full node spills
// as before and no allocation of the arena meets an OOM kill.  The hugetlb and shared-file arenas are not bound.
//
// Pure pieces, so they can be tested without a GPU: the switch reader, the node meminfo reader, the bound size.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::core::arena_node {

/// The node of STRATA_ARENA_NODE: 0..63, or -1 for unset, empty or anything else.
inline int parse_node(const char* v) {
    if (v == nullptr || *v == '\0') return -1;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 63) return -1;
    return (int) n;
}

/// The headroom of STRATA_ARENA_NODE_HEADROOM_MIB in bytes; 3 GiB when unset or not a number.
inline uint64_t parse_headroom(const char* v) {
    constexpr uint64_t kDefault = 3072ull << 20;
    if (v == nullptr || *v == '\0') return kDefault;
    char* end = nullptr;
    const long long mib = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || mib < 0) return kDefault;
    return (uint64_t) mib << 20;
}

/// What a node can give the arena now: free pages and file cache, from /sys/devices/system/node/node<n>/meminfo.
struct NodeMem {
    uint64_t free = 0, file = 0;
    bool ok = false;   ///< MemFree and both file lists were read
};

/// Reads the "Node <n> MemFree: <kB> kB", "Node <n> Active(file):" and "Node <n> Inactive(file):" lines.
inline NodeMem parse_node_meminfo(const std::string& text) {
    NodeMem m;
    int seen = 0;
    size_t at = 0;
    while (at < text.size()) {
        size_t eol = text.find('\n', at);
        if (eol == std::string::npos) eol = text.size();
        const std::string line = text.substr(at, eol - at);
        at = eol + 1;
        int node = 0;
        char key[64] = {0};
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "Node %d %63[^:]: %llu kB", &node, key, &kb) != 3) continue;
        const std::string k = key;
        if (k == "MemFree") { m.free = kb << 10; seen |= 1; }
        else if (k == "Active(file)") { m.file += kb << 10; seen |= 2; }
        else if (k == "Inactive(file)") { m.file += kb << 10; seen |= 4; }
    }
    m.ok = seen == 7;
    return m;
}

/// The bytes of an arena of `bytes` to bind: what the node can give less the headroom, at most the arena, in whole 2 MiB.
inline uint64_t bound_bytes(uint64_t bytes, const NodeMem& m, uint64_t headroom) {
    if (!m.ok) return 0;
    const uint64_t give = m.free + m.file;
    if (give <= headroom) return 0;
    const uint64_t b = std::min<uint64_t>(bytes, give - headroom);
    return b == bytes ? b : b & ~((2ull << 20) - 1);
}

inline std::string gib(uint64_t b) {
    char s[32];
    std::snprintf(s, sizeof s, "%.2f", (double) b / (1ull << 30));
    return s;
}

/// Binds the first part of the arena at `p` to the node of STRATA_ARENA_NODE before any of its pages is touched.
/// Returns the text the arena note gets ("" with the switch off).
inline std::string bind(void* p, uint64_t bytes) {
    const char* env = std::getenv("STRATA_ARENA_NODE");
    if (env == nullptr || *env == '\0') return "";
    const int node = parse_node(env);
    if (node < 0) return std::string("; STRATA_ARENA_NODE=") + env + " ignored: not a node number 0..63";
#if defined(__linux__) && defined(SYS_mbind)
    const std::string path = "/sys/devices/system/node/node" + std::to_string(node) + "/meminfo";
    std::string text;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        std::fclose(f);
    }
    const NodeMem m = parse_node_meminfo(text);
    if (!m.ok) return "; NUMA node " + std::to_string(node) + ": no meminfo at " + path + ", the arena is not bound";
    const uint64_t headroom = parse_headroom(std::getenv("STRATA_ARENA_NODE_HEADROOM_MIB"));
    const uint64_t b = bound_bytes(bytes, m, headroom);
    const std::string facts = " (node free " + gib(m.free) + " GiB + file cache " + gib(m.file) + " GiB, headroom " +
                              gib(headroom) + " GiB)";
    if (b == 0) return "; NUMA node " + std::to_string(node) + ": nothing bound" + facts;
    constexpr long kMpolBind = 2;   // MPOL_BIND of <linux/mempolicy.h>; the kernel reads maxnode - 1 bits of the mask
    unsigned long mask = 1ul << node;
    if (syscall(SYS_mbind, p, (unsigned long) b, kMpolBind, &mask, (unsigned long) (sizeof mask * 8 + 1), 0u) != 0)
        return "; NUMA node " + std::to_string(node) + ": mbind failed (errno " + std::to_string(errno) + "), not bound" + facts;
    return "; NUMA node " + std::to_string(node) + ": " + gib(b) + " of " + gib(bytes) + " GiB bound" + facts;
#else
    (void) p;
    (void) bytes;
    return "; STRATA_ARENA_NODE ignored: Linux only";
#endif
}

}  // namespace strata::core::arena_node
