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

    // Unset or empty: the reserve holds everywhere, as before the scope (the boot set "" included)
    assert(parse_float_reserve_scope(nullptr, s, err) && s.all);
    assert(float_reserve_holds(s, "") && float_reserve_holds(s, "en") && float_reserve_holds(s, "ru"));
    assert(parse_float_reserve_scope("", s, err) && s.all && float_reserve_holds(s, "en"));

    // A scope: the reserve holds only while the extras follow a named table
    assert(parse_float_reserve_scope("ru", s, err) && !s.all && s.langs == std::vector<std::string>{"ru"});
    assert(float_reserve_holds(s, "ru"));
    assert(!float_reserve_holds(s, "en"));   // an English request runs as without the reserve
    assert(!float_reserve_holds(s, ""));     // no aim yet: the boot set
    assert(!float_reserve_holds(s, "r"));    // a whole name, not a prefix
    assert(parse_float_reserve_scope("ru,php", s, err) && s.langs.size() == 2);
    assert(float_reserve_holds(s, "php") && float_reserve_holds(s, "ru") && !float_reserve_holds(s, "en"));

    // A bad value: false, `err`, and the scope holds nowhere (a typo never turns the global reserve on)
    for (const char* v : {"ru,", ",ru", "ru,,en", "r u", "ru:x", ","}) {
        FloatReserveScope bad;
        err.clear();
        assert(!parse_float_reserve_scope(v, bad, err) && !err.empty());
        assert(!bad.all && bad.langs.empty() && !float_reserve_holds(bad, "ru"));
    }

    // A scope name needs a loaded table.  No request can aim at a name without one.
    const std::vector<std::string> tables{"en", "ru"};
    assert(parse_float_reserve_scope("ru", s, err));
    err.clear();
    assert(float_reserve_scope_check(s, tables, err) && err.empty());
    assert(parse_float_reserve_scope("ru,de", s, err));
    assert(!float_reserve_scope_check(s, tables, err) && err.find("\"de\"") != std::string::npos);
    err.clear();
    assert(!float_reserve_scope_check(s, {}, err) && !err.empty());
    assert(parse_float_reserve_scope(nullptr, s, err));
    err.clear();
    assert(float_reserve_scope_check(s, {}, err));   // no scope: nothing to check

    std::cout << "float_reserve_scope_test: ok\n";
    return 0;
}
