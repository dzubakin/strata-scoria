// STRATA_CONV_DISK_DIR: parked conversations on a local disk instead of in RAM.  The serve writes the outgoing
// conversation of a switch as a session file (conversation_file.hpp: the running state, the deepest checkpoint, every
// K/V layer streamed from where it lives) and reads it back when a later prompt starts with it.  This index is what
// the serve knows about the files it wrote: the tokens each one holds (its live state and its deepest checkpoint, the
// two states a session file keeps), so a request finds the longest parked start of its prompt without opening a file.
// Pure bookkeeping: the caller writes, reads and removes the files; every call that drops an entry returns the paths
// to remove.  A file stays after a read: the conversation it holds is parked again later, and while that copy still
// holds all but a short tail of it, the park writes nothing (covering).
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace strata::core {

// What a name in the folder is to the start of a run (STRATA_CONV_DISK_KEEP sorts it; the default removes every
// strata-conv-* file).  A park: "strata-conv-<digits>-<digits>.session", the serve's own name.  A temporary file:
// ".strata-conv-<any>.tmp", the name session_file_write gives a write that did not finish.  Other: any other
// strata-conv-* name.  Foreign: none of the tier's names; it stays.
enum class ConversationDiskName { park, temporary, other, foreign };
inline ConversationDiskName conversation_disk_name(const std::string& name) {
    static const std::string stem = "strata-conv-", park_end = ".session", temp_end = ".tmp";
    auto ends = [&](const std::string& end) {
        return name.size() >= end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0;
    };
    if (name.rfind("." + stem, 0) == 0 && ends(temp_end)) return ConversationDiskName::temporary;
    if (name.rfind(stem, 0) != 0) return ConversationDiskName::foreign;
    if (!ends(park_end)) return ConversationDiskName::other;
    // <digits>-<digits> between the stem and the end
    const std::string mid = name.substr(stem.size(), name.size() - stem.size() - park_end.size());
    const size_t dash = mid.find('-');
    auto digits = [](const std::string& s) {
        if (s.empty()) return false;
        for (char c : s) if (c < '0' || c > '9') return false;
        return true;
    };
    return dash != std::string::npos && digits(mid.substr(0, dash)) && digits(mid.substr(dash + 1))
               ? ConversationDiskName::park
               : ConversationDiskName::other;
}

struct ConversationDiskEntry {
    std::string path;
    ConversationCheckpoint live, deepest;   // ids and pictures only (deepest: empty when the file holds none)
    bool cvec = true;
    uint64_t bytes = 0;
};

class ConversationDiskIndex {
public:
    struct Match {
        size_t index = SIZE_MAX;
        int64_t tokens = 0;
        bool live = false;
    };

    // `slots`: the most files kept (0: none); `budget`: their bytes together (0: no byte limit).
    ConversationDiskIndex(size_t slots, uint64_t budget) : slots_(slots), budget_(budget) {}
    size_t size() const { return entries_.size(); }
    uint64_t bytes() const { return bytes_; }
    size_t slots() const { return slots_; }

    // The longest start of `prompt` an entry holds (its live state or its deepest checkpoint), as
    // ConversationCache::best: the last prompt token is never covered, ties prefer the most recently parked entry.
    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            const int64_t a = conversation_prefix(e.live, prompt, images);
            if (a > m.tokens) m = {i, a, true};
            const int64_t b = conversation_prefix(e.deepest, prompt, images);
            if (b > m.tokens) m = {i, b, false};
        }
        return m;
    }

    // The entries the outgoing conversation `out` supersedes: the same conversation parked earlier, whose live state
    // or deepest checkpoint `out` starts with (same pictures, same steering).  They hold nothing `out` does not, apart
    // from a reply the client has since rendered again.  Removed; their paths returned.
    std::vector<std::string> drop_superseded(const ConversationCheckpoint& out, bool cvec) {
        std::vector<std::string> gone;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const bool held = e.cvec == cvec &&
                              (conversation_covers(out, e.live.ids, e.live.imgs) ||
                               (!e.deepest.ids.empty() && conversation_covers(out, e.deepest.ids, e.deepest.imgs)));
            if (held) { gone.push_back(take(i).path); continue; }
            ++i;
        }
        return gone;
    }

    // The entry that holds the longest start of the outgoing conversation `out` (its live state or its deepest
    // checkpoint, one equal to `out` included), same steering.  A park whose uncovered tail is short keeps that copy
    // instead of writing the whole conversation again (STRATA_CONV_DISK_TAIL): the next restore reads the tail.
    Match covering(const ConversationCheckpoint& out, bool cvec) const {
        Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            if ((int64_t) e.live.ids.size() > m.tokens && conversation_covers(out, e.live.ids, e.live.imgs))
                m = {i, (int64_t) e.live.ids.size(), true};
            if ((int64_t) e.deepest.ids.size() > m.tokens && conversation_covers(out, e.deepest.ids, e.deepest.imgs))
                m = {i, (int64_t) e.deepest.ids.size(), false};
        }
        return m;
    }

    // The copy a park of `out` keeps instead of writing: the covering() one, while the part of `out` past it is at
    // most `tail` tokens (STRATA_CONV_DISK_TAIL; 0: every park writes).  index SIZE_MAX: write.
    Match keeps(const ConversationCheckpoint& out, bool cvec, int64_t tail) const {
        if (tail <= 0) return {};
        const Match c = covering(out, cvec);
        if (c.index == SIZE_MAX || (int64_t) out.ids.size() - c.tokens > tail) return {};
        return c;
    }

    const ConversationDiskEntry& at(size_t index) const { return entries_.at(index); }

    // Entry `index` becomes the most recently parked one: make_room removes it last.
    void touch(size_t index) {
        ConversationDiskEntry e = std::move(entries_.at(index));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        entries_.push_back(std::move(e));
    }

    // Room for one more file of `incoming` bytes: the oldest entries leave until a slot is free and, with a byte
    // budget, the rest fits beside it.  Removed; their paths returned.
    std::vector<std::string> make_room(uint64_t incoming) {
        std::vector<std::string> gone;
        while (!entries_.empty() &&
               (entries_.size() >= slots_ || (budget_ != 0 && bytes_ + incoming > budget_)))
            gone.push_back(take(0).path);
        return gone;
    }

    // Within the limits again after entries were added as found.  STRATA_CONV_DISK_KEEP indexes an earlier run's
    // files, oldest first.  The oldest entries leave until at most `slots` stay and their bytes fit the budget.
    // Removed; their paths returned.
    std::vector<std::string> fit() {
        std::vector<std::string> gone;
        while (!entries_.empty() && (entries_.size() > slots_ || (budget_ != 0 && bytes_ > budget_)))
            gone.push_back(take(0).path);
        return gone;
    }

    void add(ConversationDiskEntry&& e) {
        bytes_ += e.bytes;
        entries_.push_back(std::move(e));
    }

    ConversationDiskEntry take(size_t index) {
        ConversationDiskEntry e = std::move(entries_.at(index));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        bytes_ -= e.bytes;
        return e;
    }

    std::vector<std::string> clear() {
        std::vector<std::string> gone;
        for (auto& e : entries_) gone.push_back(std::move(e.path));
        entries_.clear();
        bytes_ = 0;
        return gone;
    }

private:
    size_t slots_ = 0;
    uint64_t budget_ = 0, bytes_ = 0;
    std::deque<ConversationDiskEntry> entries_;   // least recently parked first
};

} // namespace strata::core
