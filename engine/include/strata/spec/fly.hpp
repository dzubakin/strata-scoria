// include/strata/spec/fly.hpp - loose verification of a greedy verify window (FLy, arXiv 2511.22972), off by default.
//
// The exact rule stops a window at its first miss: the row whose head output differs from the draft it checks.  FLy
// defers a miss at a row whose target distribution is ambiguous (its entropy over the top 20 logits, renormalised, is at
// least theta).  The rows past a miss read the drafts as their input, so they already ran on the deferred draft: when
// the next W rows all match, the miss is accepted and the scan goes on; a later miss inside them, or a window too short
// to hold them, rejects at the miss as before.  A loosely accepted row commits the draft in place of the head output.
// Header only, no device types.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

struct FlyRule {
    bool on = false;
    double theta = 0.0;   ///< the least top-20 entropy (nats) a deferred miss needs
    int W = 2;            ///< the rows past a miss that must all match
};

/// STRATA_SPEC_FLY=<theta>[,<W>]: unset, empty or a bad value keeps the exact rule.
inline FlyRule fly_rule(const char* env) {
    FlyRule r;
    if (env == nullptr || env[0] == '\0') return r;
    char* end = nullptr;
    const double th = std::strtod(env, &end);
    if (end == env || !(th >= 0.0) || !std::isfinite(th)) return r;
    int W = 2;
    if (*end == ',') {
        const char* w = end + 1;
        const long v = std::strtol(w, &end, 10);
        if (end == w || v < 1 || v > 8) return r;
        W = (int) v;
    }
    if (*end != '\0') return r;
    r.on = true;
    r.theta = th;
    r.W = W;
    return r;
}

/// The entropy (nats) of the top `k` logits of a row, renormalised, and the k-th largest logit in `kth`.
inline double fly_top_entropy(const float* lg, int64_t n, float* kth) {
    constexpr int k = 20;
    float top[k];
    int m = 0;
    for (int64_t i = 0; i < n; ++i) {   // top[] stays sorted descending; top[k - 1] is the cut once full
        const float v = lg[i];
        if (m == k && !(v > top[k - 1])) continue;
        int j = m < k ? m++ : k - 1;
        while (j > 0 && top[j - 1] < v) { top[j] = top[j - 1]; --j; }
        top[j] = v;
    }
    if (m == 0) { *kth = INFINITY; return 0.0; }
    *kth = top[m - 1];
    const double mx = top[0];
    double s = 0.0, sv = 0.0;
    for (int j = 0; j < m; ++j) {
        const double e = std::exp((double) top[j] - mx);
        s += e;
        sv += e * ((double) top[j] - mx);
    }
    return std::log(s) - sv / s;
}

/// The last committed row under FLy, from the exact rule's `a` (< T - 1: row a missed).  window[r + 1] is the draft row r
/// checks, out[r] the head output of row r.  `defer(r)` judges the miss at row r (the entropy gate and any guard); it runs
/// only when the W rows past r fit in the window and all match.  An accepted row gets out[r] = window[r + 1].
template <class Defer>
int fly_accept(const int32_t* window, int32_t* out, int T, int a, int W, Defer&& defer, int64_t* loose) {
    int r = a;
    while (r < T - 1) {
        if (out[r] == window[r + 1]) { ++r; continue; }
        const int end = r + W;
        if (end > T - 2) return r;
        for (int j = r + 1; j <= end; ++j)
            if (out[j] != window[j + 1]) return r;
        if (!defer(r)) return r;
        out[r] = window[r + 1];
        ++*loose;
        r = end + 1;
    }
    return T - 1;
}

}  // namespace strata::spec
