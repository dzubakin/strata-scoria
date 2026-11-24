// The scope of the float tier's recurring-rare reserve (STRATA_FLOAT_RESERVE_SCOPE).  The reserve keeps the extras
// that a burst made hot through the stretch between bursts.  Global, it also keeps them in a task whose work needs
// the slots, and the task drops.  A scope ties the reserve to the request's `extras=<tag>` key and the language
// tables (STRATA_FLOAT_TABLES):
//   - unset or "": every request, as before the scope;
//   - "aimed": a request whose tag names a loaded table other than kDefaultTag;
//   - "<tag>[,<tag>...]": a request with one of these tags.
// Out of scope, a request runs as without the reserve.  Dd and P still track every decode round, so the reserve has
// the session's peaks when the scope opens.  Header-only, CPU: the test pins the parse, the hold rule and the check.
#pragma once
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

// The tag the server gives a request with no declared language (serve/server.py DEFAULT_TAG): do not change
inline const std::string kDefaultTag = "default";

struct FloatReserveScope {
    bool all = true;                  ///< no scope: the reserve holds for every request
    bool aimed = false;               ///< "aimed": it holds for a request whose tag has a table
    std::vector<std::string> langs;   ///< the tags it holds for, when neither
};

// "aimed" or "<tag>[,<tag>...]": a tag has no space, comma or colon, and "aimed" is no tag.  nullptr or "" = all.  A
// bad value: false, `err`, and `out` holds nowhere, so a typo never turns the global reserve on.
inline bool parse_float_reserve_scope(const char* v, FloatReserveScope& out, std::string& err) {
    out = FloatReserveScope{};
    if (v == nullptr || *v == '\0') return true;
    out.all = false;
    const std::string s(v);
    if (s == "aimed") {
        out.aimed = true;
        return true;
    }
    std::stringstream all(s);
    std::string one;
    std::vector<std::string> langs;
    bool bad = s.back() == ',';   // getline drops an empty last item
    while (!bad && std::getline(all, one, ',')) {
        bad = one.empty() || one == "aimed" || one.find_first_of(" \t:") != std::string::npos;
        langs.push_back(one);
    }
    if (bad) {
        err = "STRATA_FLOAT_RESERVE_SCOPE: \"" + s + "\" is not aimed or <tag>[,<tag>...]";
        return false;
    }
    out.langs = std::move(langs);
    return true;
}

// Whether the reserve scores in this request.  `tag`: its `extras=` key ("" = none); `has_table`: a table has that tag.
inline bool float_reserve_holds(const FloatReserveScope& s, const std::string& tag, bool has_table) {
    if (s.all) return true;
    if (s.aimed) return has_table && tag != kDefaultTag;
    return std::find(s.langs.begin(), s.langs.end(), tag) != s.langs.end();
}

// After the tables load: a scope needs a table for each tag it names, and "aimed" needs one table at least.
inline bool float_reserve_scope_check(const FloatReserveScope& s, const std::vector<std::string>& tables,
                                      std::string& err) {
    if (s.aimed && tables.empty()) {
        err = "STRATA_FLOAT_RESERVE_SCOPE: \"aimed\" needs STRATA_FLOAT_TABLES";
        return false;
    }
    for (const std::string& l : s.langs)
        if (std::find(tables.begin(), tables.end(), l) == tables.end()) {
            err = "STRATA_FLOAT_RESERVE_SCOPE: \"" + l + "\" names no table of STRATA_FLOAT_TABLES";
            return false;
        }
    return true;
}

}  // namespace strata::core
