// src/kernels/expert_mask_fit_test.cpp - expert_mask_ids_fit: a mask fits a model whose experts its ids name.
#include "strata/kernels/route_prior.hpp"

#include <cstdio>

int main() {
    using strata::kernels::expert_mask_ids_fit;
    int fails = 0;
    const struct { long long max_id, n_expert; bool fit; const char* what; } cases[] = {
        {511, 512, true, "a 512-expert mask on the 512-expert model"},
        {255, 256, true, "a 256-expert model's own mask (Qwen4-35B-A3B)"},
        {300, 256, false, "a 512-expert mask on a model pruned to 256"},
        {256, 256, false, "an id one past a 256-expert model"},
        {100, 1024, false, "a model past the 512-bit mask row"},
    };
    for (const auto& c : cases)
        if (expert_mask_ids_fit(c.max_id, c.n_expert) != c.fit) {
            std::fprintf(stderr, "FAIL: %s: max id %lld, %lld experts: want %s\n", c.what, c.max_id, c.n_expert,
                         c.fit ? "fit" : "refused");
            ++fails;
        }
    std::printf("expert_mask_fit_test: %d failures\n", fails);
    return fails != 0;
}
