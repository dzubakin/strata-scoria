// The scope of the float tier's recurring-rare reserve (STRATA_FLOAT_RESERVE_SCOPE=<lang>[,<lang>...]).  The
// reserve keeps the extras that a burst made hot through the stretch between bursts.  Global, it also keeps them in a
// task whose work needs the slots, and the task drops.  A scope names the language tables (STRATA_FLOAT_TABLES) it
// holds for.  The reserve then scores eviction candidates only while the extras follow one of them.  A request aimed
// at `ru` keeps its rare Russian experts.  A request aimed at another table or at none runs as without the reserve.  Dd and P still track every decode round, so the reserve has the session's peaks when the scope opens.
// Header-only, CPU: the test pins the parse, the hold rule and the table check.
#pragma once
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

struct FloatReserveScope {
    bool all = true;                  ///< no scope: the reserve holds for any table and for the boot set
    std::vector<std::string> langs;   ///< the tables it holds for, when not `all`
};

// "<lang>[,<lang>...]": a name has no space, comma or colon.  nullptr or "" = all.  A bad value: false, `err`, and
// `out` holds nowhere, so a typo never turns the global reserve on.
inline bool parse_float_reserve_scope(const char* v, FloatReserveScope& out, std::string& err) {
    out = FloatReserveScope{};
    if (v == nullptr || *v == '\0') return true;
    out.all = false;
    const std::string s(v);
    std::stringstream all(s);
    std::string one;
    std::vector<std::string> langs;
    bool bad = s.back() == ',';   // getline drops an empty last item
    while (!bad && std::getline(all, one, ',')) {
        bad = one.empty() || one.find_first_of(" \t:") != std::string::npos;
        langs.push_back(one);
    }
    if (bad) {
        err = "STRATA_FLOAT_RESERVE_SCOPE: \"" + s + "\" is not <lang>[,<lang>...]";
        return false;
    }
    out.langs = std::move(langs);
    return true;
}

// Whether the reserve scores this round.  `lang`: the table the extras follow ("" = the boot set, no aim yet).
inline bool float_reserve_holds(const FloatReserveScope& s, const std::string& lang) {
    return s.all || std::find(s.langs.begin(), s.langs.end(), lang) != s.langs.end();
}

// After the tables load: each scope name must be a loaded table.
inline bool float_reserve_scope_check(const FloatReserveScope& s, const std::vector<std::string>& tables,
                                      std::string& err) {
    for (const std::string& l : s.langs)
        if (std::find(tables.begin(), tables.end(), l) == tables.end()) {
            err = "STRATA_FLOAT_RESERVE_SCOPE: \"" + l + "\" names no table of STRATA_FLOAT_TABLES";
            return false;
        }
    return true;
}

}  // namespace strata::core
