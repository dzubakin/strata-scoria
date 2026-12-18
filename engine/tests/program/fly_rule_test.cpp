// The FLy loose-verification rule (strata/spec/fly.hpp): no GPU, no model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "strata/spec/fly.hpp"

using namespace strata::spec;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// The exact rule's a, then FLy over a window whose row r checks draft w[r + 1] against head output o[r].
static int run(std::vector<int32_t> w, std::vector<int32_t>& o, int W, std::vector<int> deferable, int64_t* loose,
               int* calls) {
    const int T = (int) w.size();
    int a = 0;
    while (a < T - 1 && w[(size_t) a + 1] == o[(size_t) a]) ++a;
    if (a == T - 1) return a;
    return fly_accept(w.data(), o.data(), T, a, W, [&](int r) {
        ++*calls;
        for (int d : deferable) if (d == r) return true;
        return false;
    }, loose);
}

int main() {
    // the env form
    CHECK(!fly_rule(nullptr).on);
    CHECK(!fly_rule("").on);
    CHECK(!fly_rule("x").on);
    CHECK(!fly_rule("0.1,0").on);
    CHECK(!fly_rule("0.1,2x").on);
    CHECK(!fly_rule("-1").on);
    CHECK(fly_rule("0.1").on && fly_rule("0.1").theta == 0.1 && fly_rule("0.1").W == 2);
    CHECK(fly_rule("0.5,3").on && fly_rule("0.5,3").W == 3);

    // window 0 1 2 3 4 5 6 (T 7), drafts 1..6; row 1 misses, rows 2 and 3 match: accepted, then rows 4, 5 match: all 7 commit
    {
        std::vector<int32_t> w = {0, 1, 2, 3, 4, 5, 6}, o = {1, 9, 3, 4, 5, 6, 7};
        int64_t loose = 0;
        int calls = 0;
        CHECK(run(w, o, 2, {1}, &loose, &calls) == 6);
        CHECK(loose == 1 && calls == 1);
        CHECK(o[1] == 2);   // the draft replaces the head output
        CHECK(o[6] == 7);   // the last row's output is the next token
    }
    // the gate refuses: the exact rule's a, the output untouched
    {
        std::vector<int32_t> w = {0, 1, 2, 3, 4, 5, 6}, o = {1, 9, 3, 4, 5, 6, 7};
        int64_t loose = 0;
        int calls = 0;
        CHECK(run(w, o, 2, {}, &loose, &calls) == 1);
        CHECK(loose == 0 && calls == 1 && o[1] == 9);
    }
    // a second miss inside the window rejects at the first, without the gate
    {
        std::vector<int32_t> w = {0, 1, 2, 3, 4, 5, 6}, o = {1, 9, 3, 8, 5, 6, 7};
        int64_t loose = 0;
        int calls = 0;
        CHECK(run(w, o, 2, {1}, &loose, &calls) == 1);
        CHECK(loose == 0 && calls == 0 && o[1] == 9);
    }
    // the window does not hold W rows past the miss: rows 3, 4 match but row 4 is past T - 2 = 3
    {
        std::vector<int32_t> w = {0, 1, 2, 3, 4}, o = {1, 2, 9, 4, 5};
        int64_t loose = 0;
        int calls = 0;
        CHECK(run(w, o, 2, {2}, &loose, &calls) == 2);
        CHECK(calls == 0 && o[2] == 9);
        // the buffers run past T, as the serve's do: the rows past T never count
        std::vector<int32_t> wl = {0, 1, 2, 3, 4, 5, 6}, ol = {1, 2, 9, 4, 5, 6, 7};
        CHECK(fly_accept(wl.data(), ol.data(), 5, 2, 2, [&](int) { ++calls; return true; }, &loose) == 2);
        CHECK(calls == 0 && loose == 0 && ol[2] == 9);
    }
    // exactly fits: miss at row 1 of T 5, rows 2 and 3 match (3 = T - 2), row 4 is the bonus
    {
        std::vector<int32_t> w = {0, 1, 2, 3, 4}, o = {1, 9, 3, 4, 8};
        int64_t loose = 0;
        int calls = 0;
        CHECK(run(w, o, 2, {1}, &loose, &calls) == 4);
        CHECK(loose == 1 && o[1] == 2 && o[4] == 8);
    }
    // two misses, both accepted at W 1; then a third miss the gate refuses
    {
        std::vector<int32_t> w = {0, 1, 2, 3, 4, 5, 6, 7}, o = {9, 2, 9, 4, 9, 6, 7, 8};
        int64_t loose = 0;
        int calls = 0;
        CHECK(run(w, o, 1, {0, 2}, &loose, &calls) == 4);
        CHECK(loose == 2 && calls == 3 && o[0] == 1 && o[2] == 3 && o[4] == 9);
    }

    // the top-20 entropy: one sure logit reads ~0, 20 equal logits read ln 20, the cut is the 20th largest
    {
        std::vector<float> lg(1000, -50.0f);
        lg[7] = 30.0f;
        float kth = 0.0f;
        CHECK(fly_top_entropy(lg.data(), (int64_t) lg.size(), &kth) < 1e-6);
        CHECK(kth == -50.0f);
        lg[7] = -50.0f;
        for (int i = 0; i < 20; ++i) lg[(size_t) i * 37] = 5.0f;
        lg[999] = 4.0f;
        const double h = fly_top_entropy(lg.data(), (int64_t) lg.size(), &kth);
        CHECK(std::fabs(h - std::log(20.0)) < 1e-9);
        CHECK(kth == 5.0f && lg[999] < kth);
        // the slow form: sort, renormalise the top 20
        std::vector<float> s = lg;
        std::sort(s.begin(), s.end(), [](float x, float y) { return x > y; });
        CHECK(s[19] == kth);
    }
    // a mixed row against the direct formula
    {
        std::vector<float> lg(500);
        for (size_t i = 0; i < lg.size(); ++i) lg[i] = (float) std::sin((double) i * 0.37) * 6.0f;
        float kth = 0.0f;
        const double h = fly_top_entropy(lg.data(), (int64_t) lg.size(), &kth);
        std::vector<float> s = lg;
        std::sort(s.begin(), s.end(), [](float x, float y) { return x > y; });
        double z = 0.0, zv = 0.0;
        for (int j = 0; j < 20; ++j) z += std::exp((double) s[(size_t) j] - s[0]);
        for (int j = 0; j < 20; ++j) {
            const double p = std::exp((double) s[(size_t) j] - s[0]) / z;
            zv -= p * std::log(p);
        }
        CHECK(std::fabs(h - zv) < 1e-9);
        CHECK(kth == s[19]);
    }
    // a sampled row: the entropy at the temperature, the cut by top_k, top_p and min_p over the top_k list
    {
        std::vector<float> lg(300, -50.0f);
        lg[3] = (float) std::log(0.5);
        lg[9] = (float) std::log(0.3);
        lg[27] = (float) std::log(0.15);
        lg[81] = (float) std::log(0.05);
        float cut = 0.0f, kth = 0.0f;
        const double h1 = fly_sampled_gate(lg.data(), (int64_t) lg.size(), 1.0, 20, 1.0, 0.0, &cut);
        CHECK(std::fabs(h1 - fly_top_entropy(lg.data(), (int64_t) lg.size(), &kth)) < 1e-12);   // temperature 1 = the greedy measure
        CHECK(cut == kth);                                    // no filter: the top 20
        CHECK(fly_sampled_gate(lg.data(), (int64_t) lg.size(), 2.0, 20, 1.0, 0.0, &cut) > h1);   // a hotter row reads wider
        fly_sampled_gate(lg.data(), (int64_t) lg.size(), 1.0, 3, 1.0, 0.0, &cut);
        CHECK(cut == lg[27]);                                 // top_k 3
        fly_sampled_gate(lg.data(), (int64_t) lg.size(), 1.0, 20, 0.79, 0.0, &cut);
        CHECK(cut == lg[9]);                                  // 0.5 + 0.3 reach 0.79
        fly_sampled_gate(lg.data(), (int64_t) lg.size(), 1.0, 2, 0.9, 0.0, &cut);
        CHECK(cut == lg[9]);                                  // top_k 2 first: 0.5 / 0.8 alone is under 0.9
        fly_sampled_gate(lg.data(), (int64_t) lg.size(), 1.0, 20, 0.95, 0.4, &cut);
        CHECK(cut == lg[9]);                                  // min_p 0.4: 0.15 < 0.4 * 0.5
        fly_sampled_gate(lg.data(), (int64_t) lg.size(), 0.0, 20, 1.0, 0.0, &cut);
        CHECK(std::isinf(cut));                               // no temperature: nothing passes
    }
    if (failed == 0) std::printf("fly_rule_test: ok\n");
    return failed == 0 ? 0 : 1;
}
