// The float tier's session usage prior (STRATA_FLOAT_PRIOR=<w>[,<half>]).  The tier's demand D has a
// half-life of 256 tokens.  An expert that a session needs in short recurring stretches (a chat line in a second
// language, a code edit after long thinking) is cold in D when its next stretch starts, so the tier evicts it and the
// stretch runs on substitutes.  Dl is the decode demand with a session half-life.  An extra's eviction score becomes
// max(D, w Dl half_D / half): the extra that leaves first is cold now and rare over the session, in any domain.  A
// prompt-read round scores by D alone, so a new request's read still takes slots.  Header-only, CPU: the test pins
// the parse, the decay and the score.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>

namespace strata::core {

struct FloatPrior {
    double w = 0.0;          ///< the prior's weight; 0 = off, the tier scores by D alone
    double half = 8192.0;    ///< Dl's half-life in decode tokens
    bool on() const { return w > 0.0; }
};

// "<w>[,<half>]" with 0 <= w <= 4 and 512 <= half <= 1e6.  nullptr or "" = off.  A bad value: false, `err`, `out` off.
inline bool parse_float_prior(const char* v, FloatPrior& out, std::string& err) {
    out = FloatPrior{};
    if (v == nullptr || *v == '\0') return true;
    std::stringstream all(v);
    std::string one;
    double f[2] = {0.0, out.half};
    int n = 0;
    while (std::getline(all, one, ',')) {
        char* end = nullptr;
        if (n == 2 || one.empty()) n = 3;
        if (n < 2) f[n] = std::strtod(one.c_str(), &end);
        if (n >= 2 || end == one.c_str() || *end != '\0') {
            err = std::string("STRATA_FLOAT_PRIOR: \"") + v + "\" is not <w>[,<half>]";
            return false;
        }
        ++n;
    }
    if (!(f[0] >= 0.0 && f[0] <= 4.0) || !(f[1] >= 512.0 && f[1] <= 1e6)) {
        err = std::string("STRATA_FLOAT_PRIOR: \"") + v + "\" is out of range (0 <= w <= 4, 512 <= half <= 1e6)";
        return false;
    }
    out.w = f[0];
    out.half = f[1];
    return true;
}

// The factor that decays Dl over a decode round of `rows` rows.  A prompt read does not call it: Dl stays.
inline float float_prior_decay(const FloatPrior& p, int64_t rows) {
    return (float) std::pow(0.5, (double) rows / p.half);
}

// An extra's eviction score.  `d`: its score without the prior (D, or the burst lane's score); `dl`: its Dl; `d_half`:
// D's half-life.  Dl x d_half / half puts Dl at D's scale: an EMA's steady state is its rate x half / ln 2.
inline float float_out_score(const FloatPrior& p, float d, float dl, double d_half, bool prompt_read) {
    if (!p.on() || prompt_read) return d;
    return std::max(d, (float) (p.w * (double) dl * d_half / p.half));
}

}  // namespace strata::core
