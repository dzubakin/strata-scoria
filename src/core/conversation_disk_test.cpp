#include "strata/core/conversation_disk.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
ConversationDiskEntry entry(const char* path, std::vector<int32_t> live, std::vector<int32_t> deepest = {},
                            uint64_t bytes = 100, bool cvec = true) {
    ConversationDiskEntry e;
    e.path = path;
    e.live.ids = std::move(live);
    e.deepest.ids = std::move(deepest);
    e.bytes = bytes;
    e.cvec = cvec;
    return e;
}
ConversationCheckpoint state(std::vector<int32_t> ids) {
    ConversationCheckpoint c;
    c.ids = std::move(ids);
    return c;
}
}

int main() {
    {   // best: the longest start, live or deepest checkpoint, never the whole prompt, same steering only
        ConversationDiskIndex disk(4, 0);
        disk.add(entry("a", {1, 2, 3, 4, 5}, {1, 2, 3}));
        disk.add(entry("b", {7, 8, 9}, {}, 100, false));
        const auto live = disk.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6}, {}, true);
        check(live.index == 0 && live.tokens == 5 && live.live, "a prompt that goes on from the live state");
        const auto deep = disk.best(std::vector<int32_t>{1, 2, 3, 9, 9}, {}, true);
        check(deep.index == 0 && deep.tokens == 3 && !deep.live, "a re-rendered reply resumes at the deepest checkpoint");
        check(disk.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, true).tokens == 3,
              "the last prompt token is never covered: the live state equal to the prompt does not match");
        check(disk.best(std::vector<int32_t>{7, 8, 9, 10}, {}, true).tokens == 0, "another steering mode does not match");
        check(disk.best(std::vector<int32_t>{7, 8, 9, 10}, {}, false).index == 1, "the same steering mode matches");
        check(disk.best(std::vector<int32_t>{5, 5}, {}, true).index == SIZE_MAX, "no match: no index");
    }
    {   // drop_superseded: the same conversation parked earlier goes, another one on the same root stays
        ConversationDiskIndex disk(4, 0);
        disk.add(entry("old", {1, 2, 3, 4}, {1, 2}));
        disk.add(entry("rerendered", {1, 2, 3, 9, 9}, {1, 2, 3}));
        disk.add(entry("sibling", {1, 2, 5, 6}, {1, 2, 5}));
        const auto gone = disk.drop_superseded(state({1, 2, 3, 4, 7, 8}), true);
        check(gone.size() == 2 && gone[0] == "old" && gone[1] == "rerendered",
              "the earlier copies (live a start, or deepest a start) go, in index order");
        check(disk.size() == 1 && disk.bytes() == 100, "the sibling stays, its bytes counted");
        check(disk.drop_superseded(state({1, 2, 5, 6, 1}), false).empty(), "another steering mode supersedes nothing");
    }
    {   // make_room: the oldest leave for a free slot and, with a byte cap, for the incoming bytes
        ConversationDiskIndex disk(2, 0);
        disk.add(entry("a", {1}));
        disk.add(entry("b", {2}));
        const auto gone = disk.make_room(0);
        check(gone.size() == 1 && gone[0] == "a" && disk.size() == 1, "a full index frees one slot, oldest first");
        ConversationDiskIndex capped(8, 250);
        capped.add(entry("x", {1}, {}, 100));
        capped.add(entry("y", {2}, {}, 100));
        check(capped.make_room(50).empty(), "room under the byte cap: nothing goes");
        const auto over = capped.make_room(60);
        check(over.size() == 1 && over[0] == "x" && capped.bytes() == 100, "over the byte cap: the oldest goes");
    }
    {   // take and clear
        ConversationDiskIndex disk(4, 0);
        disk.add(entry("a", {1}, {}, 10));
        disk.add(entry("b", {2}, {}, 20));
        const auto e = disk.take(1);
        check(e.path == "b" && disk.size() == 1 && disk.bytes() == 10, "take removes the entry and its bytes");
        const auto all = disk.clear();
        check(all.size() == 1 && all[0] == "a" && disk.size() == 0 && disk.bytes() == 0, "clear returns every path");
    }
    std::printf("conversation_disk_test: %d checks passed\n", checks);
}
