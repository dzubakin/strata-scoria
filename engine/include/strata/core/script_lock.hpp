// include/strata/core/script_lock.hpp - STRATA_SCRIPT_LOCK=1: a pick may not continue a word in another script.
//
// A model that writes Russian inside an English context can break words: it starts a word in Cyrillic and goes on
// with Latin pieces (`б` + `rief`, `Т` + `est`), or starts an English word with a Cyrillic look-alike (`Р` +
// `ewrap`).  Banned the ASCII letters alone, it goes round through the nearest letter such a ban does not name:
// `и` + `ğ` + `hbour`, `стал` + `é`.  Each piece is a likely token on its own; the word they make is no word in any
// language.
//
// The lock bans such a continuation at the pick, for any two scripts.  Each letter has a script id (kScriptRanges:
// Latin, Greek, Cyrillic, Armenian, Hebrew, Arabic, the Indic scripts, Georgian and the rest).  The table comes from
// Unicode's character names (tools/script_lock_ranges.py).  Each token gets two ids from its own bytes:
//   - `start`, the script of its first letter: 0 when it starts with a space, a digit or a sign;
//   - `end`, the script of its last letter: 0 after a space, a digit or a sign at its end; kScriptCarry when it holds
//     nothing but marks or the tail of a character.
// The word so far has a script `w`.  Each token sets it to its end id; a carry token leaves it as it was.  While `w`
// is a script, a candidate whose start id is another script is banned (-inf).  A candidate that starts with a space,
// a digit or a sign starts a new word or is no letter, and stays free.
//
// The edges of a token are judged whole.  A combining mark (U+0300-U+036F and its kin), a variation selector, ZWJ and
// ZWNJ carry the letter before them on.  The continuation bytes a token starts with end the character the token before
// it started, and count there.  A token cut inside its last character is judged by the code points its bytes can still
// become.  One script among them is that script: 0xD0 and 0xD1 are Cyrillic, 0xC3 and 0xC4 Latin, E0 A4 Devanagari.
// Two scripts, or a script and a carry mark, give 0.
//
// Free on purpose: Han, Kana, Hangul, Thai, Lao, Khmer, Myanmar and Tibetan.  They write words with no space between
// them, or attach to a Latin word by rule (a Kana particle after `API`).  Fullwidth Latin is CJK typography.  Their
// letters have no id.  The server bans CJK per request where it must (STRATA_SERVE_CJK_BAN).
//
// The engine has no tokenizer: the tables come from the pack's `tokenizer/vocab.json` (tools/strata_tokenizer.py
// writes it: a JSON object of token text to id, the text in the GPT-2 byte alphabet).  The sampler reads the start
// table and, per row, a ban mask (`SamplerParams::script_start`, `script_ban`).  The verifier folds the word's script
// along the window from the end table (`script_window_bans`).  Off (the default), the sampler gets no table and every
// pick is the one it was before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

// STRATA_SCRIPT_LOCK=1 turns the lock on; any other value, or none, leaves it off.
inline bool script_lock_requested(const char* env) { return env != nullptr && env[0] == '1' && env[1] == '\0'; }

// The code point that starts at b[0] (n bytes left), or -1 for a byte that starts no complete UTF-8 character
// (a continuation byte, a cut sequence, a bad lead).  `len` gets the sequence length.
inline int32_t utf8_at(const unsigned char* b, size_t n, int& len) {
    len = 1;
    if (n == 0) return -1;
    const unsigned c = b[0];
    if (c < 0x80) return (int32_t) c;
    int need = 0;
    int32_t cp = 0;
    if ((c & 0xE0) == 0xC0) { need = 1; cp = (int32_t) (c & 0x1F); }
    else if ((c & 0xF0) == 0xE0) { need = 2; cp = (int32_t) (c & 0x0F); }
    else if ((c & 0xF8) == 0xF0) { need = 3; cp = (int32_t) (c & 0x07); }
    else return -1;
    if ((size_t) need >= n) return -1;
    for (int i = 1; i <= need; ++i) {
        if ((b[i] & 0xC0) != 0x80) return -1;
        cp = (cp << 6) | (int32_t) (b[i] & 0x3F);
    }
    len = need + 1;
    return cp;
}

// The script ids, in the order of tools/script_lock_ranges.py's SCRIPTS (keep the two in step).  0 is no locked
// script: a space, a digit, a sign, a letter of a free script.
enum : uint8_t {
    kScriptNone = 0,
    kScriptLatin, kScriptGreek, kScriptCyrillic, kScriptArmenian, kScriptHebrew, kScriptArabic, kScriptSyriac,
    kScriptThaana, kScriptNko, kScriptSamaritan, kScriptMandaic, kScriptDevanagari, kScriptBengali, kScriptGurmukhi,
    kScriptGujarati, kScriptOriya, kScriptTamil, kScriptTelugu, kScriptKannada, kScriptMalayalam, kScriptSinhala,
    kScriptGeorgian, kScriptEthiopic, kScriptCherokee, kScriptCanadian, kScriptOgham, kScriptRunic, kScriptMongolian,
    kScriptGlagolitic, kScriptCoptic, kScriptTifinagh, kScriptLisu, kScriptVai,
    kScriptCount = kScriptVai,   // the highest script id
    kScriptCarry = 0xFF,         // an end id only: the token carries the word's script on (marks, a character's tail)
};
static_assert(kScriptCount < 64, "a row's ban mask has one bit per script id");

inline constexpr const char* kScriptNames[kScriptCount + 1] = {
    "none", "Latin", "Greek", "Cyrillic", "Armenian", "Hebrew", "Arabic", "Syriac", "Thaana", "NKo", "Samaritan",
    "Mandaic", "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam",
    "Sinhala", "Georgian", "Ethiopic", "Cherokee", "Canadian", "Ogham", "Runic", "Mongolian", "Glagolitic", "Coptic",
    "Tifinagh", "Lisu", "Vai",
};

struct ScriptRange {
    uint32_t lo, hi;   // code points, both in
    uint8_t id;        // a script id or kScriptCarry
};

// The letters and marks of the locked scripts, ascending and disjoint.  A code point in no range has id 0.
inline constexpr ScriptRange kScriptRanges[] = {
    // BEGIN kScriptRanges
    // tools/script_lock_ranges.py, Unicode 15.0.0: 163 ranges
    {0x0041, 0x005A, kScriptLatin}, {0x0061, 0x007A, kScriptLatin}, {0x00C0, 0x00D6, kScriptLatin},
    {0x00D8, 0x00F6, kScriptLatin}, {0x00F8, 0x02AF, kScriptLatin}, {0x0300, 0x036F, kScriptCarry},
    {0x0370, 0x0374, kScriptGreek}, {0x0376, 0x037D, kScriptGreek}, {0x037F, 0x037F, kScriptGreek},
    {0x0386, 0x0386, kScriptGreek}, {0x0388, 0x03E1, kScriptGreek}, {0x03E2, 0x03EF, kScriptCoptic},
    {0x03F0, 0x03F5, kScriptGreek}, {0x03F7, 0x03FF, kScriptGreek}, {0x0400, 0x0481, kScriptCyrillic},
    {0x0483, 0x0489, kScriptCarry}, {0x048A, 0x052F, kScriptCyrillic}, {0x0531, 0x0559, kScriptArmenian},
    {0x0560, 0x0588, kScriptArmenian}, {0x0591, 0x05BD, kScriptHebrew}, {0x05BF, 0x05BF, kScriptHebrew},
    {0x05C1, 0x05C2, kScriptHebrew}, {0x05C4, 0x05C5, kScriptHebrew}, {0x05C7, 0x05F2, kScriptHebrew},
    {0x0610, 0x061A, kScriptArabic}, {0x0620, 0x065F, kScriptArabic}, {0x066E, 0x06D3, kScriptArabic},
    {0x06D5, 0x06DC, kScriptArabic}, {0x06DF, 0x06E8, kScriptArabic}, {0x06EA, 0x06EF, kScriptArabic},
    {0x06FA, 0x06FC, kScriptArabic}, {0x06FF, 0x06FF, kScriptArabic}, {0x0710, 0x074F, kScriptSyriac},
    {0x0750, 0x077F, kScriptArabic}, {0x0780, 0x07B1, kScriptThaana}, {0x07CA, 0x07F5, kScriptNko},
    {0x07FA, 0x07FD, kScriptNko}, {0x0800, 0x082D, kScriptSamaritan}, {0x0840, 0x085B, kScriptMandaic},
    {0x0860, 0x086A, kScriptSyriac}, {0x0870, 0x0887, kScriptArabic}, {0x0889, 0x088E, kScriptArabic},
    {0x0898, 0x08E1, kScriptArabic}, {0x08E3, 0x08FF, kScriptArabic}, {0x0900, 0x0963, kScriptDevanagari},
    {0x0971, 0x097F, kScriptDevanagari}, {0x0980, 0x09E3, kScriptBengali}, {0x09F0, 0x09F1, kScriptBengali},
    {0x09FC, 0x09FC, kScriptBengali}, {0x09FE, 0x09FE, kScriptBengali}, {0x0A01, 0x0A5E, kScriptGurmukhi},
    {0x0A70, 0x0A75, kScriptGurmukhi}, {0x0A81, 0x0AE3, kScriptGujarati}, {0x0AF9, 0x0AFF, kScriptGujarati},
    {0x0B01, 0x0B63, kScriptOriya}, {0x0B71, 0x0B71, kScriptOriya}, {0x0B82, 0x0BD7, kScriptTamil},
    {0x0C00, 0x0C63, kScriptTelugu}, {0x0C80, 0x0C83, kScriptKannada}, {0x0C85, 0x0CE3, kScriptKannada},
    {0x0CF1, 0x0CF3, kScriptKannada}, {0x0D00, 0x0D4E, kScriptMalayalam}, {0x0D54, 0x0D57, kScriptMalayalam},
    {0x0D5F, 0x0D63, kScriptMalayalam}, {0x0D7A, 0x0D7F, kScriptMalayalam}, {0x0D81, 0x0DDF, kScriptSinhala},
    {0x0DF2, 0x0DF3, kScriptSinhala}, {0x10A0, 0x10FA, kScriptGeorgian}, {0x10FD, 0x10FF, kScriptGeorgian},
    {0x1200, 0x135F, kScriptEthiopic}, {0x1380, 0x138F, kScriptEthiopic}, {0x13A0, 0x13FD, kScriptCherokee},
    {0x1401, 0x166C, kScriptCanadian}, {0x166F, 0x167F, kScriptCanadian}, {0x1681, 0x169A, kScriptOgham},
    {0x16A0, 0x16EA, kScriptRunic}, {0x16F1, 0x16F8, kScriptRunic}, {0x180B, 0x180D, kScriptMongolian},
    {0x180F, 0x180F, kScriptMongolian}, {0x1820, 0x18AA, kScriptMongolian}, {0x18B0, 0x18F5, kScriptCanadian},
    {0x1AB0, 0x1ACE, kScriptCarry}, {0x1C80, 0x1C88, kScriptCyrillic}, {0x1C90, 0x1CBF, kScriptGeorgian},
    {0x1D00, 0x1D25, kScriptLatin}, {0x1D26, 0x1D2A, kScriptGreek}, {0x1D2B, 0x1D2B, kScriptCyrillic},
    {0x1D62, 0x1D65, kScriptLatin}, {0x1D66, 0x1D6A, kScriptGreek}, {0x1D6B, 0x1D77, kScriptLatin},
    {0x1D79, 0x1D9A, kScriptLatin}, {0x1DC0, 0x1DFF, kScriptCarry}, {0x1E00, 0x1EFF, kScriptLatin},
    {0x1F00, 0x1FBC, kScriptGreek}, {0x1FBE, 0x1FBE, kScriptGreek}, {0x1FC2, 0x1FCC, kScriptGreek},
    {0x1FD0, 0x1FDB, kScriptGreek}, {0x1FE0, 0x1FEC, kScriptGreek}, {0x1FF2, 0x1FFC, kScriptGreek},
    {0x200C, 0x200D, kScriptCarry}, {0x2090, 0x209C, kScriptLatin}, {0x20D0, 0x20F0, kScriptCarry},
    {0x2184, 0x2184, kScriptLatin}, {0x2C00, 0x2C5F, kScriptGlagolitic}, {0x2C60, 0x2C7C, kScriptLatin},
    {0x2C7E, 0x2C7F, kScriptLatin}, {0x2C80, 0x2CE4, kScriptCoptic}, {0x2CEB, 0x2CF3, kScriptCoptic},
    {0x2D00, 0x2D2D, kScriptGeorgian}, {0x2D30, 0x2D6F, kScriptTifinagh}, {0x2D7F, 0x2D7F, kScriptTifinagh},
    {0x2D80, 0x2DDE, kScriptEthiopic}, {0x2DE0, 0x2DFF, kScriptCarry}, {0x3099, 0x309A, kScriptCarry},
    {0xA4D0, 0xA4FD, kScriptLisu}, {0xA500, 0xA60C, kScriptVai}, {0xA610, 0xA61F, kScriptVai},
    {0xA62A, 0xA62B, kScriptVai}, {0xA640, 0xA66E, kScriptCyrillic}, {0xA66F, 0xA672, kScriptCarry},
    {0xA674, 0xA67D, kScriptCarry}, {0xA67F, 0xA69B, kScriptCyrillic}, {0xA69E, 0xA69F, kScriptCarry},
    {0xA722, 0xA76F, kScriptLatin}, {0xA771, 0xA787, kScriptLatin}, {0xA78B, 0xA7D9, kScriptLatin},
    {0xA7F5, 0xA7F7, kScriptLatin}, {0xA7FA, 0xA7FF, kScriptLatin}, {0xA8E0, 0xA8F1, kScriptCarry},
    {0xA8F2, 0xA8F7, kScriptDevanagari}, {0xA8FB, 0xA8FB, kScriptDevanagari}, {0xA8FD, 0xA8FF, kScriptDevanagari},
    {0xAB01, 0xAB2E, kScriptEthiopic}, {0xAB30, 0xAB5A, kScriptLatin}, {0xAB60, 0xAB64, kScriptLatin},
    {0xAB65, 0xAB65, kScriptGreek}, {0xAB66, 0xAB68, kScriptLatin}, {0xAB70, 0xABBF, kScriptCherokee},
    {0xFB00, 0xFB06, kScriptLatin}, {0xFB13, 0xFB17, kScriptArmenian}, {0xFB1D, 0xFB28, kScriptHebrew},
    {0xFB2A, 0xFB4F, kScriptHebrew}, {0xFB50, 0xFBB1, kScriptArabic}, {0xFBD3, 0xFD3D, kScriptArabic},
    {0xFD50, 0xFDC7, kScriptArabic}, {0xFDF0, 0xFDFB, kScriptArabic}, {0xFE00, 0xFE0F, kScriptCarry},
    {0xFE20, 0xFE2F, kScriptCarry}, {0xFE70, 0xFEFC, kScriptArabic}, {0x102E0, 0x102E0, kScriptCoptic},
    {0x10376, 0x1037A, kScriptCarry}, {0x10EFD, 0x10EFF, kScriptArabic}, {0x1133B, 0x1133B, kScriptCarry},
    {0x11366, 0x11374, kScriptCarry}, {0x11AB0, 0x11ABF, kScriptCanadian}, {0x11FB0, 0x11FB0, kScriptLisu},
    {0x1D242, 0x1D244, kScriptCarry}, {0x1DF00, 0x1DF2A, kScriptLatin}, {0x1E000, 0x1E02A, kScriptCarry},
    {0x1E051, 0x1E06A, kScriptCyrillic}, {0x1E08F, 0x1E08F, kScriptCarry}, {0x1E7E0, 0x1E7FE, kScriptEthiopic},
    {0x1EE00, 0x1EEBB, kScriptArabic},
    // END kScriptRanges
};

// The first range that ends at or past `cp`.
inline const ScriptRange* script_range_from(uint32_t cp) {
    return std::lower_bound(std::begin(kScriptRanges), std::end(kScriptRanges), cp,
                            [](const ScriptRange& r, uint32_t c) { return r.hi < c; });
}

// The id of one code point: a script, kScriptCarry, or 0.
inline uint8_t script_of(uint32_t cp) {
    const ScriptRange* r = script_range_from(cp);
    return r != std::end(kScriptRanges) && r->lo <= cp ? r->id : (uint8_t) kScriptNone;
}

// The id of a character known only to lie in [lo, hi]: the one id the ranges meeting the span name (a script, or
// kScriptCarry), 0 when they name none or more than one.  Never a guess between two scripts.
inline uint8_t script_of_span(uint32_t lo, uint32_t hi) {
    uint8_t id = kScriptNone;
    for (const ScriptRange* r = script_range_from(lo); r != std::end(kScriptRanges) && r->lo <= hi; ++r) {
        if (id == kScriptNone) id = r->id;
        else if (id != r->id) return kScriptNone;
    }
    return id;
}

// A character cut at the end of a token: b[0] is a lead byte (C2-F4) and the n - 1 bytes after it, fewer than the
// lead needs, are continuation bytes.  [lo, hi] gets the code points the whole character can be.
inline bool utf8_partial_span(const unsigned char* b, size_t n, uint32_t& lo, uint32_t& hi) {
    if (n == 0) return false;
    const unsigned c = b[0];
    int need = 0;
    uint32_t cp = 0, least = 0;
    if (c >= 0xC2 && c <= 0xDF) { need = 1; cp = c & 0x1F; least = 0x80; }
    else if (c >= 0xE0 && c <= 0xEF) { need = 2; cp = c & 0x0F; least = 0x800; }
    else if (c >= 0xF0 && c <= 0xF4) { need = 3; cp = c & 0x07; least = 0x10000; }
    else return false;
    if (n > (size_t) need) return false;
    for (size_t i = 1; i < n; ++i) {
        if ((b[i] & 0xC0) != 0x80) return false;
        cp = (cp << 6) | (uint32_t) (b[i] & 0x3F);
    }
    const int left = 6 * (need - (int) (n - 1));
    lo = std::max(cp << left, least);
    hi = std::min((cp << left) | ((1u << left) - 1u), 0x10FFFFu);
    return lo <= hi;
}

// A token's two ids: the script of its first letter and of its last one.
struct ScriptIds {
    uint8_t start = kScriptNone;   // 0: it starts with no letter of a locked script (a space, a digit, a sign)
    uint8_t end = kScriptCarry;    // kScriptCarry: it holds nothing but marks and character tails
};

// The ids of one token's bytes.  Up to three continuation bytes at its start end the character the token before
// started and are skipped; a carry mark is skipped for both ids; a broken byte is no letter.
inline ScriptIds script_ids_of(const std::string& bytes) {
    const unsigned char* b = (const unsigned char*) bytes.data();
    const size_t n = bytes.size();
    ScriptIds ids;
    bool first = true;
    size_t i = 0;
    while (i < n && i < 3 && (b[i] & 0xC0) == 0x80) ++i;
    while (i < n) {
        int len = 1;
        uint8_t id = kScriptNone;
        uint32_t lo = 0, hi = 0;
        const int32_t cp = utf8_at(b + i, n - i, len);
        if (cp >= 0) {
            id = script_of((uint32_t) cp);
        } else if (utf8_partial_span(b + i, n - i, lo, hi)) {
            id = script_of_span(lo, hi);
            len = (int) (n - i);
        }
        i += (size_t) len;
        if (id == kScriptCarry) continue;
        if (first) ids.start = id;
        first = false;
        ids.end = id;
    }
    return ids;
}

// The word's script after a token with end id `end`: a carry token leaves it.
inline uint8_t script_word_after(uint8_t w, uint8_t end) { return end == kScriptCarry ? w : end; }

// The start ids a pick may not have while the word so far is in script `w`: bit s for every script s but `w`; none
// while `w` is no script.  Bit 0 is never set: a candidate that starts with no letter stays free.
inline uint64_t script_ban_mask(uint8_t w) {
    if (w == kScriptNone || w > kScriptCount) return 0;
    return ~(uint64_t) 1 & ~((uint64_t) 1 << w);
}

// The ban masks of a window's picks.  out[t] belongs to the pick that follows tokens[t]: the word's script is folded
// over before[0], before[1] (the two tokens before the window, oldest first; -1 none, nullptr: none known) and
// tokens[0..t].  An id outside the end table ends the word.
inline void script_window_bans(const std::vector<uint8_t>& end, const int32_t* before, const int32_t* tokens, int T,
                               uint64_t* out) {
    uint8_t w = kScriptNone;
    auto fold = [&](int32_t tok) {
        w = tok >= 0 && (size_t) tok < end.size() ? script_word_after(w, end[(size_t) tok]) : (uint8_t) kScriptNone;
    };
    if (before != nullptr) {
        if (before[0] >= 0) fold(before[0]);
        if (before[1] >= 0) fold(before[1]);
    }
    for (int t = 0; t < T; ++t) {
        fold(tokens[t]);
        out[t] = script_ban_mask(w);
    }
}

// The bytes of a token written in the GPT-2 byte alphabet (bytes 33-126, 161-172 and 174-255 as themselves, the other
// 68 as U+0100 + their order).  A text with a character outside the alphabet (a special token's literal) is its own
// UTF-8 bytes.
inline std::string gpt2_token_bytes(const std::string& text) {
    static const std::vector<int> back = [] {
        std::vector<int> m(0x200, -1);
        int shifted = 0;
        for (int b = 0; b < 256; ++b) {
            const bool self = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            m[(size_t) (self ? b : 0x100 + shifted++)] = b;
        }
        return m;
    }();
    std::string out;
    const unsigned char* b = (const unsigned char*) text.data();
    for (size_t i = 0; i < text.size();) {
        int len = 0;
        const int32_t cp = utf8_at(b + i, text.size() - i, len);
        if (cp < 0 || cp >= (int32_t) back.size() || back[(size_t) cp] < 0) return text;
        out.push_back((char) back[(size_t) cp]);
        i += (size_t) len;
    }
    return out;
}

// One JSON string at text[i] (the opening quote), unescaped to UTF-8; i ends past the closing quote.
inline bool json_string_at(const std::string& text, size_t& i, std::string& out) {
    out.clear();
    if (i >= text.size() || text[i] != '"') return false;
    ++i;
    auto put = [&](uint32_t cp) {
        if (cp < 0x80) out.push_back((char) cp);
        else if (cp < 0x800) { out.push_back((char) (0xC0 | (cp >> 6))); out.push_back((char) (0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    };
    auto hex4 = [&](size_t at, uint32_t& v) {
        if (at + 4 > text.size()) return false;
        v = 0;
        for (size_t k = at; k < at + 4; ++k) {
            const char h = text[k];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= (uint32_t) (h - '0');
            else if (h >= 'a' && h <= 'f') v |= (uint32_t) (h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= (uint32_t) (h - 'A' + 10);
            else return false;
        }
        return true;
    };
    while (i < text.size()) {
        const char c = text[i++];
        if (c == '"') return true;
        if (c != '\\') { out.push_back(c); continue; }
        if (i >= text.size()) return false;
        const char e = text[i++];
        switch (e) {
            case '"': case '\\': case '/': out.push_back(e); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t v = 0;
                if (!hex4(i, v)) return false;
                i += 4;
                if (v >= 0xD800 && v < 0xDC00 && i + 6 <= text.size() && text[i] == '\\' && text[i + 1] == 'u') {
                    uint32_t lo = 0;
                    if (hex4(i + 2, lo) && lo >= 0xDC00 && lo < 0xE000) {
                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                        i += 6;
                    }
                }
                put(v);
                break;
            }
            default: return false;
        }
    }
    return false;
}

// The start and end tables of a vocabulary from the text of a pack's tokenizer/vocab.json ({"token text": id, ...}).
// Each gets n_vocab ids.  An id the file does not name keeps 0 in both: it starts no word and ends the one before it.
// False (with `err`) for a text that is no such object or an id outside [0, n_vocab).
inline bool script_ids_from_vocab_json(const std::string& text, int64_t n_vocab, std::vector<uint8_t>& start,
                                       std::vector<uint8_t>& end, std::string& err) {
    start.assign((size_t) (n_vocab > 0 ? n_vocab : 0), kScriptNone);
    end.assign(start.size(), kScriptNone);
    size_t i = 0;
    auto ws = [&] { while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\r' || text[i] == '\t')) ++i; };
    ws();
    if (i >= text.size() || text[i] != '{') { err = "vocab.json is not a JSON object"; return false; }
    ++i;
    std::string key;
    int64_t named = 0;
    for (;;) {
        ws();
        if (i < text.size() && text[i] == '}') break;
        if (!json_string_at(text, i, key)) { err = "vocab.json: a token text is not a JSON string"; return false; }
        ws();
        if (i >= text.size() || text[i] != ':') { err = "vocab.json: no ':' after a token text"; return false; }
        ++i;
        ws();
        int64_t id = 0;
        size_t d = i;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9' && i - d < 12) id = id * 10 + (text[i++] - '0');
        if (i == d) { err = "vocab.json: a token id is not a number"; return false; }
        if (id >= n_vocab) { err = "vocab.json: token id " + std::to_string(id) + " is outside the model's vocabulary (" + std::to_string(n_vocab) + ")"; return false; }
        const ScriptIds ids = script_ids_of(gpt2_token_bytes(key));
        start[(size_t) id] = ids.start;
        end[(size_t) id] = ids.end;
        ++named;
        ws();
        if (i < text.size() && text[i] == ',') { ++i; continue; }
        if (i < text.size() && text[i] == '}') break;
        err = "vocab.json: no ',' or '}' after a token id";
        return false;
    }
    if (named == 0) { err = "vocab.json names no token"; return false; }
    return true;
}

// The start and end tables from `<pack>/tokenizer/vocab.json`.
inline bool script_ids_load(const std::string& pack, int64_t n_vocab, std::vector<uint8_t>& start, std::vector<uint8_t>& end,
                            std::string& err) {
    const std::string path = pack + "/tokenizer/vocab.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot read " + path; return false; }
    std::ostringstream s;
    s << f.rdbuf();
    if (!script_ids_from_vocab_json(s.str(), n_vocab, start, end, err)) { err = path + ": " + err; return false; }
    return true;
}

}  // namespace strata::core
