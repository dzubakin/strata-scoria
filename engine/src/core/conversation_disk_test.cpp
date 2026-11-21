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
    {   // covering: the copy that holds the longest start of an outgoing conversation (equal to it included); touch
        ConversationDiskIndex disk(4, 0);
        disk.add(entry("a", {1, 2, 3, 4, 5}, {1, 2, 3}));
        disk.add(entry("b", {1, 2, 9}, {}, 100, false));
        disk.add(entry("c", {7, 8}));
        const auto grown = disk.covering(state({1, 2, 3, 4, 5, 6, 7}), true);
        check(grown.index == 0 && grown.tokens == 5 && grown.live, "a conversation grown past its live copy: tail 2");
        const auto same = disk.covering(state({1, 2, 3, 4, 5}), true);
        check(same.index == 0 && same.tokens == 5, "an unchanged conversation is covered whole");
        const auto rerendered = disk.covering(state({1, 2, 3, 6, 6}), true);
        check(rerendered.index == 0 && rerendered.tokens == 3 && !rerendered.live,
              "a re-rendered reply is covered up to the deepest checkpoint");
        check(disk.covering(state({1, 2, 9, 9}), true).index == SIZE_MAX, "another steering mode covers nothing");
        check(disk.covering(state({7}), true).index == SIZE_MAX, "a copy longer than the conversation does not cover it");
        disk.touch(0);
        check(disk.at(2).path == "a" && disk.at(0).path == "b", "touch makes the entry the most recently parked");
        const auto gone = disk.make_room(0);
        check(disk.size() == 3 && gone.empty(), "a free slot: nothing goes");
        disk.add(entry("d", {4}));
        const auto full = disk.make_room(0);
        check(full.size() == 1 && full[0] == "b" && disk.at(1).path == "a", "the touched entry leaves after the older ones");
    }
    {   // keeps (STRATA_CONV_DISK_TAIL): the covering copy stays while the part past it is at most the bound
        ConversationDiskIndex disk(4, 0);
        disk.add(entry("a", {1, 2, 3, 4, 5}, {1, 2, 3}));
        const auto kept = disk.keeps(state({1, 2, 3, 4, 5, 6, 7}), true, 2);
        check(kept.index == 0 && kept.tokens == 5 && kept.live, "a tail of 2 within a bound of 2 keeps the copy");
        check(disk.keeps(state({1, 2, 3, 4, 5, 6, 7, 8}), true, 2).index == SIZE_MAX, "a tail of 3 over a bound of 2 writes");
        check(disk.keeps(state({1, 2, 3, 4, 5}), true, 0).index == SIZE_MAX, "a bound of 0 writes every park");
        const auto rerendered = disk.keeps(state({1, 2, 3, 6, 6}), true, 2);
        check(rerendered.index == 0 && rerendered.tokens == 3, "a re-rendered reply's tail counts from the deepest checkpoint");
        check(disk.keeps(state({9, 9}), true, 100).index == SIZE_MAX, "no copy covers another conversation");
        check(disk.keeps(state({1, 2, 3, 4, 5, 6}), false, 100).index == SIZE_MAX, "another steering mode keeps nothing");
    }
    {   // fit (STRATA_CONV_DISK_KEEP): an earlier run's files, added oldest first, within the slots and the budget
        ConversationDiskIndex disk(2, 0);
        disk.add(entry("old", {1}));
        disk.add(entry("mid", {2}));
        disk.add(entry("new", {3}));
        const auto over = disk.fit();
        check(over.size() == 1 && over[0] == "old" && disk.size() == 2, "fit: one entry over the slots, the oldest goes");
        check(disk.fit().empty() && disk.size() == 2, "fit: at the slots nothing goes (make_room frees one for a write)");
        ConversationDiskIndex budget(8, 250);
        budget.add(entry("a", {1}, {}, 100));
        budget.add(entry("b", {2}, {}, 100));
        budget.add(entry("c", {3}, {}, 100));
        const auto heavy = budget.fit();
        check(heavy.size() == 1 && heavy[0] == "a" && budget.bytes() == 200, "fit: over the budget, the oldest goes");
        ConversationDiskIndex exact(8, 200);
        exact.add(entry("a", {1}, {}, 100));
        exact.add(entry("b", {2}, {}, 100));
        check(exact.fit().empty(), "fit: bytes equal to the budget fit");
        ConversationDiskIndex none(0, 0);
        none.add(entry("a", {1}));
        check(none.fit().size() == 1 && none.size() == 0, "fit: no slot, no entry");
    }
    {   // the names a start sorts
        using N = ConversationDiskName;
        check(conversation_disk_name("strata-conv-1762990000-3.session") == N::park, "name: a park");
        check(conversation_disk_name(".strata-conv-1762990000-3.session.0123456789abcdef.tmp") == N::temporary,
              "name: a write that did not finish");
        check(conversation_disk_name("strata-conv-1762990000-3.session.bak") == N::other, "name: another end");
        check(conversation_disk_name("strata-conv-1-2.archive") == N::other, "name: another end of the park end's length");
        check(conversation_disk_name("strata-conv-1-2") == N::other, "name: no end");
        check(conversation_disk_name("strata-conv-x-3.session") == N::other, "name: no digits");
        check(conversation_disk_name("strata-conv-17-.session") == N::other, "name: no serial");
        check(conversation_disk_name("strata-conv-17.session") == N::other, "name: no dash");
        check(conversation_disk_name("strata-conv-17-3-4.session") == N::other, "name: two dashes");
        check(conversation_disk_name("my-notes.txt") == N::foreign, "name: not the tier's");
        check(conversation_disk_name(".strata-conv-x") == N::foreign, "name: a dot name that is no temporary");
    }
    std::printf("conversation_disk_test: %d checks passed\n", checks);
}
