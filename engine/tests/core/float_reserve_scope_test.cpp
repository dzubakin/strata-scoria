// (asserts stay on in a Release build: the test is its own check)
#undef NDEBUG
#include "strata/core/float_reserve_scope.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using strata::core::FloatReserveScope;
using strata::core::float_reserve_holds;
using strata::core::float_reserve_scope_check;
using strata::core::parse_float_reserve_scope;

int main() {
    std::string err;
    FloatReserveScope s;

    // Unset or empty: the reserve holds for every request, with a tag or without
    assert(parse_float_reserve_scope(nullptr, s, err) && s.all);
    assert(float_reserve_holds(s, "", false) && float_reserve_holds(s, "english", true));
    assert(parse_float_reserve_scope("", s, err) && s.all && float_reserve_holds(s, "x", false));

    // "aimed": a request whose tag has a table, in any language
    assert(parse_float_reserve_scope("aimed", s, err) && !s.all && s.aimed && s.langs.empty());
    assert(float_reserve_holds(s, "russian", true) && float_reserve_holds(s, "japanese", true));
    assert(!float_reserve_holds(s, "klingon", false));   // a tag with no table
    assert(!float_reserve_holds(s, "", false));          // no tag
    assert(!float_reserve_holds(s, "default", true));   // the table of the requests with no declared language

    // A tag list: only these tags, whatever else has a table
    assert(parse_float_reserve_scope("russian", s, err) && !s.all && !s.aimed);
    assert(s.langs == std::vector<std::string>{"russian"});
    assert(float_reserve_holds(s, "russian", true));
    assert(!float_reserve_holds(s, "english", true));   // a table out of the scope runs as without the reserve
    assert(!float_reserve_holds(s, "", false));
    assert(!float_reserve_holds(s, "russ", true));      // a whole tag, not a prefix
    assert(parse_float_reserve_scope("russian,brazilian-portuguese", s, err) && s.langs.size() == 2);
    assert(float_reserve_holds(s, "brazilian-portuguese", true) && !float_reserve_holds(s, "english", true));

    // A bad value: false, `err`, and the scope holds nowhere (a typo never turns the global reserve on)
    for (const char* v : {"ru,", ",ru", "ru,,en", "r u", "ru:x", ",", "aimed,ru"}) {
        FloatReserveScope bad;
        err.clear();
        assert(!parse_float_reserve_scope(v, bad, err) && !err.empty());
        assert(!bad.all && !bad.aimed && bad.langs.empty() && !float_reserve_holds(bad, "ru", true));
    }

    // A scope tag needs a loaded table.  No request can aim at a tag without one.
    const std::vector<std::string> tables{"english", "russian"};
    assert(parse_float_reserve_scope("russian", s, err));
    err.clear();
    assert(float_reserve_scope_check(s, tables, err) && err.empty());
    assert(parse_float_reserve_scope("russian,german", s, err));
    assert(!float_reserve_scope_check(s, tables, err) && err.find("\"german\"") != std::string::npos);
    err.clear();
    assert(!float_reserve_scope_check(s, {}, err) && !err.empty());
    assert(parse_float_reserve_scope("aimed", s, err));
    err.clear();
    assert(float_reserve_scope_check(s, tables, err));
    assert(!float_reserve_scope_check(s, {}, err) && !err.empty());
    assert(parse_float_reserve_scope(nullptr, s, err));
    err.clear();
    assert(float_reserve_scope_check(s, {}, err));   // no scope: nothing to check

    std::cout << "float_reserve_scope_test: ok\n";
    return 0;
}
