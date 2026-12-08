// src/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's 10 experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the 512 unbiased logits), renormalised over the 10 picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
#include "strata/kernels/route_prior.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// one warp per token; 512 experts = 16 values per lane (as the native router)
__global__ void route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                  int32_t* __restrict__ ids, float* __restrict__ weights) {
    const float* lg = logits + (size_t) blockIdx.x * 512;
    int32_t* id = ids + (size_t) blockIdx.x * 10;
    float* w = weights + (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float p[16], s[16];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { p[i] = lg[lane + 32 * i]; mx = fmaxf(mx, p[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        s[i] = p[i] + (res[e] >= 0 ? lambda : 0.0f);      // the selection score
        p[i] = expf(p[i] - mx);                            // the router's probability (unnormalised)
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_id = -1, sel_n = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        // a fully degenerate token row (every s NaN or -inf: garbage logits) leaves be at the sentinel on every
        // lane: be >> 5 would index far past s[16], and writing the sentinel into ids kills the request on the
        // host's range check.
        if (be < 512 && (be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { sel_id = be; sel_p = bp; }
        sel_sum += bp;                                      // the same on every lane
        sel_n += (be < 512);
    }
    // Commit ids and weights together, only when every rank found a real candidate and the picked mass is
    // finite-positive.  Otherwise - a fully degenerate row, or a partially degenerate one where the prior can
    // rank only k < 10 entries - the whole row keeps the router's own top-10 and its weights: a token the prior
    // cannot rank in full is unrouted by it, which is exactly what "prior not applied" means.  Committing a
    // partial selection per rank instead would mix prior ids and router ids in one row (possibly duplicating an
    // expert) while the weights were renormalised over the picked subset only - trailing native picks would keep
    // their ids but lose their weight to 0, and a single surviving score would take weight 1.0.
    if (lane < 10 && sel_n == 10 && isfinite(sel_sum) && sel_sum > 0.0f) {
        id[lane] = sel_id;
        w[lane] = sel_p / sel_sum;
    }
}

}  // namespace

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                             int n_tok, void* stream) {
    if (n_tok <= 0) return;
    route_prior_k<<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights);
}

// ---- STRATA_EXPERT_MASK (route_prior.hpp).  A layer's mask is a 64-byte launch argument, not device memory.
//      So a launch inside a captured graph needs no set-up before the capture.
namespace {

struct ExpertMaskRow {
    uint32_t bits[16];   // 512 experts, a set bit = routable
};

struct ExpertMask {
    bool on = false;
    long max_id = -1;
    std::vector<ExpertMaskRow> rows;   // by layer; a layer past the end keeps every expert
};

[[noreturn]] void expert_mask_fail(const char* what, const char* path, const std::string& why) {
    std::fprintf(stderr, "strata: %s=%s: %s\n", what, path, why.c_str());
    std::exit(2);
}

// `what` names the setting in the messages (STRATA_EXPERT_MASK, STRATA_FLOAT_BASE)
ExpertMask expert_mask_parse(const char* what, const char* path) {
    ExpertMask m;
    std::ifstream f(path);
    if (!f) expert_mask_fail(what, path, "cannot be read");
    ExpertMaskRow all;
    std::fill(std::begin(all.bits), std::end(all.bits), 0xffffffffu);
    std::string line;
    long layers = 0, kept = 0;
    for (int no = 1; std::getline(f, line); ++no) {
        line = line.substr(0, line.find('#'));
        std::replace(line.begin(), line.end(), ',', ' ');
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const std::string at = "line " + std::to_string(no) + ": ";
        const size_t colon = line.find(':');
        char* end = nullptr;
        const long layer = std::strtol(line.c_str(), &end, 10);
        if (colon == std::string::npos || end == line.c_str() || layer < 0 || layer >= 4096)
            expert_mask_fail(what, path, at + "not `<layer>: <id> <id> ...`");
        if ((long) m.rows.size() <= layer) m.rows.resize((size_t) layer + 1, all);
        ExpertMaskRow row{};
        long n = 0;
        std::istringstream in(line.substr(colon + 1));
        for (long id; in >> id; ++n) {
            if (id < 0 || id >= 512) expert_mask_fail(what, path, at + "expert " + std::to_string(id) + " is outside 0..511");
            row.bits[id >> 5] |= 1u << (id & 31);
            m.max_id = std::max(m.max_id, id);
        }
        if (!in.eof()) expert_mask_fail(what, path, at + "a token that is not an expert id");
        if (n < 10) expert_mask_fail(what, path, at + "fewer than 10 experts for a top-10");
        m.rows[(size_t) layer] = row;
        ++layers;
        kept += n;
    }
    m.on = true;
    std::fprintf(stderr, "strata: %s=%s: %ld layers masked, %ld experts kept\n", what, path, layers, kept);
    return m;
}

ExpertMask expert_mask_load() {
    const char* path = std::getenv("STRATA_EXPERT_MASK");
    if (path == nullptr || *path == '\0') return ExpertMask{};
    return expert_mask_parse("STRATA_EXPERT_MASK", path);
}

const ExpertMask& expert_mask() {
    static const ExpertMask m = expert_mask_load();
    return m;
}

__global__ void expert_mask_k(float* logits, int64_t total, int64_t n_expert, ExpertMaskRow row) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t e = i % n_expert;
    if (!((row.bits[e >> 5] >> (e & 31)) & 1u)) logits[i] = -1e30f;
}

// ---- float extras: the live mask.  The host table changes at a window boundary; the device copy is what
//      the kernel reads, so a captured graph needs no new capture.
struct LiveMask {
    bool on = false;
    int64_t layers = 0;
    std::vector<uint32_t> host;               // layers x 16, a set bit = routable
    uint32_t* staged = nullptr;               // pinned: the upload's source
    float* demand_h = nullptr;                // pinned: layers x 512
    unsigned long long* rows_h = nullptr;     // pinned
    uint32_t* d_bits = nullptr;
    float* d_demand = nullptr;
    unsigned long long* d_rows = nullptr;
    cudaEvent_t up_ev = nullptr;
    bool dirty = false;
};

LiveMask& live() {
    static LiveMask m;
    return m;
}

// The shadow router: one warp a row, the route_prior_k shape.  It adds the row's unmasked top-10 weights
// (renormalised over the 10, as the native router does) to `demand`, then masks as expert_mask_k does.  Each lane
// writes only the logits it has read, so the masked bits equal expert_mask_k's.
__global__ void shadow_mask_k(float* __restrict__ logits, const uint32_t* __restrict__ bits,
                              float* __restrict__ demand, unsigned long long* __restrict__ rows) {
    float* lg = logits + (size_t) blockIdx.x * 512;
    const int lane = threadIdx.x;
    float s[16];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { s[i] = lg[lane + 32 * i]; mx = fmaxf(mx, s[i]); }
    mx = wmax(mx);
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_e = -1;
    for (int rank = 0; rank < 10; ++rank) {
        float best = -FLT_MAX;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
        }
        const float bp = expf(best - mx);
        if ((be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { sel_e = be; sel_p = bp; }
        sel_sum += bp;
    }
    if (lane < 10 && sel_e >= 0 && sel_e < 512) atomicAdd(demand + sel_e, sel_p / fmaxf(sel_sum, 1e-30f));
    if (rows != nullptr && lane == 0) atomicAdd(rows, 1ull);
#pragma unroll
    for (int i = 0; i < 16; ++i)
        if (!((bits[i] >> lane) & 1u)) lg[lane + 32 * i] = -1e30f;
}

}  // namespace

bool expert_mask_on() { return expert_mask().on; }

bool expert_mask_allows(int64_t layer, int64_t expert) {
    const ExpertMask& m = expert_mask();
    if (!m.on || layer < 0 || layer >= (int64_t) m.rows.size()) return true;
    if (expert < 0 || expert >= 512) return false;
    return ((m.rows[(size_t) layer].bits[expert >> 5] >> (expert & 31)) & 1u) != 0;
}

void expert_mask_apply(float* logits, int64_t n_tok, int64_t layer, int64_t n_expert, void* stream) {
    const LiveMask& lm = live();
    if (lm.on) {
        if (n_tok <= 0 || layer < 0 || layer >= lm.layers || n_expert != 512) return;
        shadow_mask_k<<<(unsigned) n_tok, 32, 0, (cudaStream_t) stream>>>(
            logits, lm.d_bits + layer * 16, lm.d_demand + layer * 512, layer == 0 ? lm.d_rows : nullptr);
        return;
    }
    const ExpertMask& m = expert_mask();
    if (!m.on || n_tok <= 0 || layer < 0 || layer >= (int64_t) m.rows.size()) return;
    if (!expert_mask_ids_fit(m.max_id, n_expert)) {
        std::fprintf(stderr, "strata: STRATA_EXPERT_MASK names expert %ld, this model has %lld a layer\n", m.max_id,
                     (long long) n_expert);
        std::exit(2);
    }
    const int64_t total = n_tok * n_expert;
    expert_mask_k<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(logits, total, n_expert,
                                                                                         m.rows[(size_t) layer]);
}

void expert_mask_read(const char* path, int64_t n_layers, std::vector<uint8_t>& keep) {
    const ExpertMask m = expert_mask_parse("STRATA_FLOAT_BASE", path);
    keep.assign((size_t) (n_layers * 512), 1);
    for (int64_t l = 0; l < n_layers && l < (int64_t) m.rows.size(); ++l)
        for (int64_t e = 0; e < 512; ++e)
            keep[(size_t) (l * 512 + e)] = (m.rows[(size_t) l].bits[e >> 5] >> (e & 31)) & 1u;
}

bool expert_mask_live_init(int64_t n_layers, const std::vector<uint8_t>& keep, std::string& err) {
    LiveMask& m = live();
    if (m.on || keep.size() != (size_t) (n_layers * 512)) {
        err = "the live expert mask: a second init, or a table of the wrong size";
        return false;
    }
    m.layers = n_layers;
    m.host.assign((size_t) (n_layers * 16), 0u);
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < 512; ++e)
            if (keep[(size_t) (l * 512 + e)] != 0) m.host[(size_t) (l * 16 + (e >> 5))] |= 1u << (e & 31);
    const size_t bits = m.host.size() * sizeof(uint32_t), dem = (size_t) (n_layers * 512) * sizeof(float);
    if (cudaHostAlloc((void**) &m.staged, bits, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &m.demand_h, dem, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &m.rows_h, sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &m.d_bits, bits) != cudaSuccess || cudaMalloc((void**) &m.d_demand, dem) != cudaSuccess ||
        cudaMalloc((void**) &m.d_rows, sizeof(unsigned long long)) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.up_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaMemcpy(m.d_bits, m.host.data(), bits, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(m.d_demand, 0, dem) != cudaSuccess || cudaMemset(m.d_rows, 0, sizeof(unsigned long long)) != cudaSuccess) {
        err = "the live expert mask: a CUDA allocation or copy failed";
        return false;
    }
    m.on = true;
    return true;
}

bool expert_mask_live_on() { return live().on; }

void expert_mask_live_set(int64_t layer, int64_t expert, bool on) {
    LiveMask& m = live();
    if (!m.on || layer < 0 || layer >= m.layers || expert < 0 || expert >= 512) return;
    uint32_t& w = m.host[(size_t) (layer * 16 + (expert >> 5))];
    const uint32_t b = 1u << (expert & 31);
    w = on ? (w | b) : (w & ~b);
    m.dirty = true;
}

bool expert_mask_live_demand(float* demand, int64_t& rows, void* stream, std::string& err) {
    LiveMask& m = live();
    rows = 0;
    if (!m.on) return true;
    const size_t dem = (size_t) (m.layers * 512) * sizeof(float);
    const cudaStream_t cs = (cudaStream_t) stream;
    if (cudaMemcpyAsync(m.demand_h, m.d_demand, dem, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaMemcpyAsync(m.rows_h, m.d_rows, sizeof(unsigned long long), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaMemsetAsync(m.d_demand, 0, dem, cs) != cudaSuccess ||
        cudaMemsetAsync(m.d_rows, 0, sizeof(unsigned long long), cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "the live expert mask: the demand read failed";
        return false;
    }
    std::memcpy(demand, m.demand_h, dem);
    rows = (int64_t) *m.rows_h;
    return true;
}

bool expert_mask_live_upload(void* stream, std::string& err) {
    LiveMask& m = live();
    if (!m.on || !m.dirty) return true;
    const size_t bits = m.host.size() * sizeof(uint32_t);
    // the previous upload has read `staged` before it changes (the window after it has run, so this does not wait)
    if (cudaEventSynchronize(m.up_ev) != cudaSuccess) {
        err = "the live expert mask: the previous upload failed";
        return false;
    }
    std::memcpy(m.staged, m.host.data(), bits);
    if (cudaMemcpyAsync(m.d_bits, m.staged, bits, cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess ||
        cudaEventRecord(m.up_ev, (cudaStream_t) stream) != cudaSuccess) {
        err = "the live expert mask: the upload failed";
        return false;
    }
    m.dirty = false;
    return true;
}

}  // namespace strata::kernels
