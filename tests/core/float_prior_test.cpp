// (asserts stay on in a Release build: the test is its own check)
#undef NDEBUG
#include "strata/core/float_prior.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using strata::core::FloatPrior;
using strata::core::float_out_score;
using strata::core::float_prior_decay;
using strata::core::parse_float_prior;

namespace {

constexpr double kHalf = 256.0;   // FloatTier::half, the demand D's half-life
constexpr int64_t kRound = 16;    // FloatTier::kRound

// One expert's D and Dl under the FloatTier::round update: D over every row, Dl over decode rows only.
struct Expert {
    float d = 0.0f, dl = 0.0f;
    void round(const FloatPrior& p, float demand_a_row, bool prompt_read = false, int64_t rows = kRound) {
        d = d * (float) std::pow(0.5, (double) rows / kHalf) + demand_a_row * (float) rows;
        if (p.on() && !prompt_read) dl = dl * float_prior_decay(p, rows) + demand_a_row * (float) rows;
    }
    void idle(const FloatPrior& p, int64_t tokens) {
        for (int64_t t = 0; t < tokens; t += kRound) round(p, 0.0f);
    }
};

// A session of 20 stretches of 1000 tokens.  X: a recurring rare expert (a 32-token chat line in a second language a
// stretch, 0.1 a row).  Z: a one-off of the last stretch (16 rows at 0.05, 336 tokens before the decision).  The tier
// then needs a slot for a newcomer: the extra of the lower score leaves.
void session(const FloatPrior& p, Expert& x, Expert& z) {
    for (int s = 0; s < 20; ++s) {
        x.round(p, 0.1f);
        x.round(p, 0.1f);
        x.idle(p, 1000 - 2 * kRound);
        z.idle(p, 1000);
    }
    z.round(p, 0.05f);   // the one-off, then 21 idle rounds for both
    z.idle(p, 336);
    x.idle(p, 352);
}

}  // namespace

int main() {
    std::string err;
    FloatPrior p;
    assert(parse_float_prior(nullptr, p, err) && !p.on());
    assert(parse_float_prior("", p, err) && !p.on());
    assert(parse_float_prior("1", p, err) && p.on() && p.w == 1.0 && p.half == 8192.0);
    assert(parse_float_prior("0.75,4096", p, err) && p.w == 0.75 && p.half == 4096.0);
    assert(parse_float_prior("0", p, err) && !p.on());
    FloatPrior bad;
    for (const char* v : {"abc", "1,100", "-1", "5", "1,x", "1,4096,9"}) {
        err.clear();
        assert(!parse_float_prior(v, bad, err) && !err.empty() && !bad.on());
    }

    FloatPrior on;
    assert(parse_float_prior("1,8192", on, err));
    assert(std::fabs(float_prior_decay(on, 8192) - 0.5f) < 1e-6f);
    assert(float_prior_decay(on, 0) == 1.0f);
    // Dl at D's scale: 32 x 256 / 8192 = 1; a hot extra keeps its own D
    assert(std::fabs(float_out_score(on, 0.0f, 32.0f, kHalf, false) - 1.0f) < 1e-6f);
    assert(float_out_score(on, 5.0f, 32.0f, kHalf, false) == 5.0f);

    // Off: the tier scores by D alone.  X has been idle longer than the weak one-off Z, so X leaves.
    FloatPrior off;
    Expert x0, z0;
    session(off, x0, z0);
    assert(float_out_score(off, x0.d, x0.dl, kHalf, false) < float_out_score(off, z0.d, z0.dl, kHalf, false));

    // On: X's session demand keeps it; the one-off leaves first.
    Expert x1, z1;
    session(on, x1, z1);
    assert(x1.d == x0.d && z1.d == z0.d);   // the prior does not touch D
    const float sx = float_out_score(on, x1.d, x1.dl, kHalf, false), sz = float_out_score(on, z1.d, z1.dl, kHalf, false);
    assert(sz < sx);
    // a newcomer still takes the slot of the one-off: the prior moves the choice, not the swap rule
    const float din = 4.0f;
    assert(din > sz * 1.25f + 0.5f);

    // A prompt read scores by D alone, so a new request's read can still take X's slot.
    assert(float_out_score(on, x1.d, x1.dl, kHalf, true) == x1.d);
    // A prompt read leaves Dl as it is.
    Expert r = x1;
    r.round(on, 0.0f, true, 4096);
    assert(r.dl == x1.dl && r.d < x1.d);

    std::cout << "float_prior_test: ok\n";
    return 0;
}
