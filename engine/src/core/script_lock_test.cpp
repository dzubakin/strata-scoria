// src/core/script_lock_test.cpp - STRATA_SCRIPT_LOCK's script ids and ban rule (strata/core/script_lock.hpp), no GPU.
//
// The pieces are real tokens of the Qwen3.8 vocabulary: their ids, and their texts in the GPT-2 byte alphabet as the
// pack's tokenizer/vocab.json writes them.  The banned words are the broken words a local model wrote: `б` + `rief`,
// `Т` + `est`, `Р` + `ew`(rap), `Про` + `se`, `в` + `currently`; and the ones it wrote once Cyrillic after ASCII was
// banned: `и` + `ğ` + `hbour`, `стал` + `é`.  With a pack directory as its argument the test also reads that pack's
// tokenizer/vocab.json and checks the same ids there.
#include "strata/core/script_lock.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

namespace sl = strata::core;

int checks = 0, failures = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "script_lock_test: FAILED: %s\n", what.c_str());
        ++failures;
    }
}

constexpr int64_t kVocab = 248320;   // the Qwen3.8 head; the pack's vocab.json names ids 0..248319

// Real token ids of the Qwen3.8 vocabulary.
enum : int32_t {
    kB = 9629,            // б
    kRief = 4223,         // rief
    kTe = 32868,          // Т
    kEst = 467,           // est
    kEr = 32392,          // Р
    kEw = 360,            // ew
    kPro = 159806,        // Про
    kSe = 323,            // se
    kVe = 5301,           // в
    kCurrently = 56246,   // currently
    kOv = 148275,         // ов
    kSpThe = 279,         // " the"
    kSpTe = 48629,        // " Т"
    kDashRun = 22258,     // -run
    kNewline = 198,       // "\n"
    kEAcute = 933,        // é
    kLeadD0 = 140,        // the byte 0xD0 alone: the first half of a Cyrillic letter
    kContB1 = 109,        // the byte 0xB1 alone: a second half
    kIng = 286,           // ing
    kQuote = 1,           // "
    kBackslash = 59,      // backslash
    kI = 1739,            // и
    kNe = 76069,          // не
    kStal = 207551,       // стал
    kGBreve = 10689,      // ğ (U+011F)
    kH = 71,              // h
    kDecode = 17655,      // decode
    kAlpha = 18374,       // α
    kDelta = 168977,      // Δ
    kT = 83,              // t
    kAcute = 52033,       // U+0301 COMBINING ACUTE ACCENT alone
    kLeadC4 = 128,        // the byte 0xC4 alone: the first half of a Latin letter (U+0100-U+013F, ğ among them)
    kLeadD2 = 142,        // the byte 0xD2 alone: U+0480-U+04BF, Cyrillic letters and Cyrillic combining marks
    kLeadEFBC = 1486,     // the bytes EF BC: two thirds of a fullwidth sign or a fullwidth Latin letter
    kHan = 95789,         // U+4E2D, a Han character
    kKana = 15303,        // U+306E, a Hiragana particle
    kTwo = 17,            // 2
};

struct Tables {
    std::vector<uint8_t> start, end;
};

// The pick `next` after the tokens `seq` (the last one is the token the pick follows) is banned; `before` is the two
// tokens before `seq` (nullptr: none known).
bool banned(const Tables& tb, std::initializer_list<int32_t> seq, int32_t next, const int32_t* before = nullptr) {
    const std::vector<int32_t> toks(seq);
    std::vector<uint64_t> mask(toks.size(), ~(uint64_t) 0);
    sl::script_window_bans(tb.end, before, toks.data(), (int) toks.size(), mask.data());
    return strata::kernels::script_banned(mask.back(), tb.start[(size_t) next]);
}

void check_table(const Tables& tb, const std::string& where) {
    auto ban = [&](std::initializer_list<int32_t> seq, int32_t next, bool want, const char* what) {
        expect(banned(tb, seq, next) == want, where + ": " + what + (want ? " is not banned" : " is banned"));
    };
    // a word that goes on in another script: banned
    ban({kB}, kRief, true, "б + rief");
    ban({kTe}, kEst, true, "Т + est");
    ban({kEr}, kEw, true, "Р + ew");
    ban({kPro}, kSe, true, "Про + se");
    ban({kVe}, kCurrently, true, "в + currently");
    ban({kRief}, kTe, true, "rief + Т");
    ban({kIng}, kOv, true, "ing + ов");
    ban({kSpThe}, kTe, true, "' the' + Т");
    // ... through a Latin letter outside ASCII, the way round the first lock
    ban({kI}, kGBreve, true, "и + ğ");
    ban({kNe, kI}, kGBreve, true, "не и + ğ");
    ban({kStal}, kEAcute, true, "стал + é");
    ban({kB}, kEAcute, true, "б + é");
    // ... between Latin and Greek
    ban({kDecode}, kAlpha, true, "decode + α");
    ban({kDelta}, kT, true, "Δ + t");
    // ... across a combining mark, which carries the letter before it
    ban({kB, kAcute}, kRief, true, "б, U+0301 + rief");
    ban({kB, kAcute, kAcute}, kRief, true, "б, U+0301, U+0301 + rief");
    // ... across a character split into bytes: the lead byte names the script, the tail carries it
    ban({kLeadD0}, kRief, true, "0xD0 + rief");
    ban({kLeadD0, kContB1}, kRief, true, "0xD0, 0xB1 + rief");
    ban({kB}, kLeadC4, true, "б + 0xC4");
    ban({kI}, kLeadC4, true, "и + 0xC4");
    // a new word, a sign, a line break, the same script, no letter, a free script: free
    ban({kB}, kSpThe, false, "б + ' the'");
    ban({kStal}, kSpThe, false, "стал + ' the'");
    ban({kRief}, kSpTe, false, "rief + ' Т'");
    ban({kB}, kDashRun, false, "б + -run");
    ban({kB}, kNewline, false, "б + newline");
    ban({kB}, kOv, false, "б + ов");
    ban({kEst}, kIng, false, "est + ing");
    ban({kI, kGBreve}, kH, false, "ğ + h");   // the word is Latin from ğ on: the ban sat at ğ
    ban({kRief}, kEAcute, false, "rief + é");
    ban({kNewline}, kRief, false, "newline + rief");
    ban({kB}, kQuote, false, "б + quote");
    ban({kB}, kTwo, false, "б + 2");
    ban({kB}, kContB1, false, "б + 0xB1");          // a character's tail is judged at its lead
    ban({kRief}, kLeadD2, false, "rief + 0xD2");      // a Cyrillic letter or a combining mark: no guess
    ban({kB}, kLeadEFBC, false, "б + EF BC");         // a fullwidth sign or fullwidth Latin: free
    ban({kB, kAcute, kSpThe}, kTe, true, "б, U+0301, ' the' + Т");   // the space started a Latin word
    ban({kB, kNewline, kAcute}, kRief, false, "б, newline, U+0301 + rief");   // the line break ended the word
    // the free scripts: Han and Kana write words with no space, and either attaches to a word of a locked script
    ban({kHan}, kKana, false, "Han + Kana");
    ban({kKana}, kHan, false, "Kana + Han");
    ban({kB}, kHan, false, "б + Han");
    ban({kHan}, kRief, false, "Han + rief");
    // the two tokens before a window carry its word on; a window with none known folds over itself alone
    const int32_t before[2] = {kB, kAcute};
    expect(banned(tb, {kAcute}, kRief, before), where + ": б, U+0301 before the window, U+0301 + rief is not banned");
    expect(!banned(tb, {kAcute}, kRief), where + ": U+0301 + rief with nothing before is banned");
    const int32_t none_before[2] = {-1, kB};
    expect(banned(tb, {kAcute}, kRief, none_before), where + ": (none, б) before the window, U+0301 + rief is not banned");
    const int32_t outside[2] = {kB, (int32_t) kVocab};
    expect(!banned(tb, {kAcute}, kRief, outside), where + ": (б, an id outside the vocabulary) before the window, U+0301 + rief is banned");
    // the ids
    auto ids = [&](int32_t v, uint8_t s, uint8_t e, const char* what) {
        expect(tb.start[(size_t) v] == s && tb.end[(size_t) v] == e,
               where + ": ids of " + what + " are " + std::to_string(tb.start[(size_t) v]) + "/" + std::to_string(tb.end[(size_t) v]));
    };
    ids(kB, sl::kScriptCyrillic, sl::kScriptCyrillic, "б");
    ids(kPro, sl::kScriptCyrillic, sl::kScriptCyrillic, "Про");
    ids(kRief, sl::kScriptLatin, sl::kScriptLatin, "rief");
    ids(kGBreve, sl::kScriptLatin, sl::kScriptLatin, "ğ");
    ids(kEAcute, sl::kScriptLatin, sl::kScriptLatin, "é");
    ids(kAlpha, sl::kScriptGreek, sl::kScriptGreek, "α");
    ids(kSpThe, sl::kScriptNone, sl::kScriptLatin, "' the'");
    ids(kSpTe, sl::kScriptNone, sl::kScriptCyrillic, "' Т'");
    ids(kDashRun, sl::kScriptNone, sl::kScriptLatin, "-run");
    ids(kLeadD0, sl::kScriptCyrillic, sl::kScriptCyrillic, "0xD0");
    ids(kLeadC4, sl::kScriptLatin, sl::kScriptLatin, "0xC4");
    ids(kContB1, sl::kScriptNone, sl::kScriptCarry, "0xB1");
    ids(kAcute, sl::kScriptNone, sl::kScriptCarry, "U+0301");
    ids(kLeadD2, sl::kScriptNone, sl::kScriptNone, "0xD2");
    ids(kLeadEFBC, sl::kScriptNone, sl::kScriptNone, "EF BC");
    ids(kHan, sl::kScriptNone, sl::kScriptNone, "Han");
    ids(kNewline, sl::kScriptNone, sl::kScriptNone, "newline");
    ids(kQuote, sl::kScriptNone, sl::kScriptNone, "quote");
    ids(kBackslash, sl::kScriptNone, sl::kScriptNone, "backslash");
}

}  // namespace

int main(int argc, char** argv) {
    // the key: exactly "1"
    expect(sl::script_lock_requested("1"), "STRATA_SCRIPT_LOCK=1 is on");
    for (const char* v : {"0", "", "11", "true"}) expect(!sl::script_lock_requested(v), std::string("STRATA_SCRIPT_LOCK=") + v + " is off");
    expect(!sl::script_lock_requested(nullptr), "no STRATA_SCRIPT_LOCK is off");

    // the GPT-2 byte alphabet back to bytes: Ġ (U+0120) is the space, Ð± is б's two bytes
    expect(sl::gpt2_token_bytes("\xC4\xA0the") == " the", "GPT-2 decode of ' the'");
    expect(sl::gpt2_token_bytes("\xC3\x90\xC2\xB1") == "\xD0\xB1", "GPT-2 decode of б");
    expect(sl::gpt2_token_bytes("<|im_end|>") == "<|im_end|>", "a special token's text stays itself");

    // the range table: ascending, disjoint, every id a script or a carry mark
    {
        bool ok = true;
        uint32_t last = 0;
        for (const sl::ScriptRange& r : sl::kScriptRanges) {
            ok = ok && r.lo <= r.hi && (last == 0 || r.lo > last) &&
                 ((r.id >= 1 && r.id <= sl::kScriptCount) || r.id == sl::kScriptCarry);
            last = r.hi;
        }
        expect(ok && std::size(sl::kScriptRanges) > 100, "the range table is ascending and disjoint, its ids known");
    }

    // the code points
    auto of = [&](uint32_t cp, uint8_t want, const char* what) {
        expect(sl::script_of(cp) == want, std::string("script of ") + what + " is " + std::to_string(sl::script_of(cp)));
    };
    of('a', sl::kScriptLatin, "a");
    of('Z', sl::kScriptLatin, "Z");
    of('7', sl::kScriptNone, "7");
    of(' ', sl::kScriptNone, "space");
    of(0x00E9, sl::kScriptLatin, "U+00E9");
    of(0x011F, sl::kScriptLatin, "U+011F");
    of(0x1EBF, sl::kScriptLatin, "U+1EBF");
    of(0x00D7, sl::kScriptNone, "U+00D7 (multiplication sign)");
    of(0x00B5, sl::kScriptNone, "U+00B5 (micro sign)");
    of(0x0403, sl::kScriptCyrillic, "U+0403");
    of(0x0451, sl::kScriptCyrillic, "U+0451");
    of(0x0482, sl::kScriptNone, "U+0482 (a Cyrillic sign)");
    of(0x0483, sl::kScriptCarry, "U+0483 (a Cyrillic combining mark)");
    of(0x03B1, sl::kScriptGreek, "U+03B1");
    of(0x0394, sl::kScriptGreek, "U+0394");
    of(0x0301, sl::kScriptCarry, "U+0301");
    of(0x200D, sl::kScriptCarry, "ZWJ");
    of(0xFE0F, sl::kScriptCarry, "U+FE0F");
    of(0x05D0, sl::kScriptHebrew, "U+05D0");
    of(0x0627, sl::kScriptArabic, "U+0627");
    of(0x0915, sl::kScriptDevanagari, "U+0915");
    of(0x093E, sl::kScriptDevanagari, "U+093E (a Devanagari vowel sign)");
    of(0x0531, sl::kScriptArmenian, "U+0531");
    of(0x10D0, sl::kScriptGeorgian, "U+10D0");
    of(0x4E2D, sl::kScriptNone, "U+4E2D (Han)");
    of(0x306E, sl::kScriptNone, "U+306E (Hiragana)");
    of(0xAC00, sl::kScriptNone, "U+AC00 (Hangul)");
    of(0x0E01, sl::kScriptNone, "U+0E01 (Thai)");
    of(0xFF21, sl::kScriptNone, "U+FF21 (fullwidth Latin)");
    of(0x1F600, sl::kScriptNone, "an emoji");

    // a token's ids from its bytes
    auto tok = [&](const std::string& b, uint8_t s, uint8_t e, const char* what) {
        const sl::ScriptIds ids = sl::script_ids_of(b);
        expect(ids.start == s && ids.end == e, std::string("ids of ") + what + " are " + std::to_string(ids.start) + "/" +
                                                    std::to_string(ids.end));
    };
    tok("rief", sl::kScriptLatin, sl::kScriptLatin, "rief");
    tok(" the", sl::kScriptNone, sl::kScriptLatin, "' the'");
    tok("the ", sl::kScriptLatin, sl::kScriptNone, "'the '");
    tok("\xD0\xB1", sl::kScriptCyrillic, sl::kScriptCyrillic, "б");
    tok("\xD0\x83", sl::kScriptCyrillic, sl::kScriptCyrillic, "U+0403");
    tok("\xD2\x82", sl::kScriptNone, sl::kScriptNone, "U+0482");
    tok("a\xD0", sl::kScriptLatin, sl::kScriptCyrillic, "a, 0xD0");
    tok("\xD0\xB1\xB1", sl::kScriptCyrillic, sl::kScriptNone, "б and a stray tail byte");
    tok("\xB1rief", sl::kScriptLatin, sl::kScriptLatin, "a tail byte, rief");
    tok("\xB1", sl::kScriptNone, sl::kScriptCarry, "a tail byte alone");
    tok("\xCC\x81", sl::kScriptNone, sl::kScriptCarry, "U+0301");
    tok("e\xCC\x81", sl::kScriptLatin, sl::kScriptLatin, "e, U+0301");
    tok("\xCC\x81x", sl::kScriptLatin, sl::kScriptLatin, "U+0301, x");
    tok("\xC3", sl::kScriptLatin, sl::kScriptLatin, "0xC3");
    tok("\xCB", sl::kScriptNone, sl::kScriptNone, "0xCB (modifier letters, no script)");
    tok("\xCC", sl::kScriptNone, sl::kScriptCarry, "0xCC (combining marks)");
    tok("\xCD", sl::kScriptNone, sl::kScriptNone, "0xCD (combining marks and Greek)");
    tok("\xE0\xA4", sl::kScriptDevanagari, sl::kScriptDevanagari, "E0 A4");
    tok("\xE0", sl::kScriptNone, sl::kScriptNone, "0xE0");
    tok("\xE2", sl::kScriptNone, sl::kScriptNone, "0xE2 (punctuation, Glagolitic, Coptic, ...)");
    tok("\xEF\xBC", sl::kScriptNone, sl::kScriptNone, "EF BC");
    tok("\xF0\x9F", sl::kScriptNone, sl::kScriptNone, "F0 9F");
    tok("\xE4\xB8\xAD\xE3\x81\xAE", sl::kScriptNone, sl::kScriptNone, "Han, Kana");
    tok("7", sl::kScriptNone, sl::kScriptNone, "7");
    tok("", sl::kScriptNone, sl::kScriptCarry, "no bytes");
    tok("\xFF" "a", sl::kScriptNone, sl::kScriptLatin, "a broken byte, a");

    // the cut-character span: the code points the whole character can be
    {
        uint32_t lo = 0, hi = 0;
        expect(sl::utf8_partial_span((const unsigned char*) "\xD0", 1, lo, hi) && lo == 0x400 && hi == 0x43F, "span of 0xD0");
        expect(sl::utf8_partial_span((const unsigned char*) "\xE0\xA4", 2, lo, hi) && lo == 0x900 && hi == 0x93F, "span of E0 A4");
        expect(sl::utf8_partial_span((const unsigned char*) "\xE0", 1, lo, hi) && lo == 0x800 && hi == 0xFFF, "span of 0xE0");
        expect(sl::utf8_partial_span((const unsigned char*) "\xF4", 1, lo, hi) && lo == 0x100000 && hi == 0x10FFFF, "span of 0xF4");
        expect(!sl::utf8_partial_span((const unsigned char*) "\xD0\xB1", 2, lo, hi), "a whole character is no cut one");
        expect(!sl::utf8_partial_span((const unsigned char*) "\xC0", 1, lo, hi), "0xC0 starts no character");
        expect(!sl::utf8_partial_span((const unsigned char*) "\xE0" "a", 2, lo, hi), "a lead and a non-tail byte");
    }

    // the row mask
    expect(sl::script_ban_mask(sl::kScriptNone) == 0, "no word: no ban");
    expect(sl::script_ban_mask(sl::kScriptCarry) == 0, "a carry id is no word");
    {
        const uint64_t m = sl::script_ban_mask(sl::kScriptCyrillic);
        bool ok = (m & 1u) == 0 && ((m >> sl::kScriptCyrillic) & 1u) == 0;
        for (int s = 1; s <= sl::kScriptCount; ++s) ok = ok && (s == sl::kScriptCyrillic || ((m >> s) & 1u) != 0);
        expect(ok, "a Cyrillic word bans every other script and nothing else");
        expect(!strata::kernels::script_banned(m, sl::kScriptNone) && strata::kernels::script_banned(m, sl::kScriptLatin) &&
                   !strata::kernels::script_banned(m, sl::kScriptCyrillic) && !strata::kernels::script_banned(m, 200),
               "script_banned reads the mask");
    }

    // JSON strings: escapes and a surrogate pair
    {
        std::string out;
        size_t i = 0;
        const std::string s = R"J("\"\\\/\nĠ😀")J";
        expect(sl::json_string_at(s, i, out) && i == s.size() && out == "\"\\/\n\xC4\xA0\xF0\x9F\x98\x80", "JSON escapes");
    }

    // a vocab.json with the real pieces, both forms the file uses: raw UTF-8 text and \u escapes
    const std::string vocab = std::string("{\n  \"\xC3\x90\xC2\xB1\": 9629, ") + R"J("rief": 4223, "Ð¢": 32868,
        "est": 467, "Ðł": 32392, "ew": 360, "ÐŁÑĢÐ¾": 159806, "se": 323,
        "Ð²": 5301, "currently": 56246, "Ð¾Ð²": 148275, "Ġthe": 279,
        "ĠÐ¢": 48629, "-run": 22258, "Ċ": 198, "Ã©": 933, "Ð": 140, "±": 109,
        "ing": 286, "\"": 1, "\\": 59, "😀": 248000,
        "Ð¸": 1739, "Ð½Ðµ": 76069, "ÑģÑĤÐ°Ð»": 207551,
        "ÄŁ": 10689, "h": 71, "decode": 17655, "Î±": 18374, "ÎĶ": 168977, "t": 83,
        "Ìģ": 52033, "Ä": 128, "Ò": 142, "ï¼": 1486, "ä¸Ń": 95789,
        "ãģ®": 15303, "2": 17 }
)J";
    Tables tb;
    std::string err;
    expect(sl::script_ids_from_vocab_json(vocab, kVocab, tb.start, tb.end, err), "the vocab text reads: " + err);
    if (tb.start.size() == (size_t) kVocab && tb.end.size() == (size_t) kVocab) {
        check_table(tb, "inline");
        expect(tb.start[2] == 0 && tb.end[2] == 0 && tb.start[248000] == 0 && tb.end[248000] == 0,
               "an unnamed id and an emoji have ids 0");
    } else {
        expect(false, "the tables have n_vocab entries");
    }

    // a text that is no vocab.json
    for (const char* bad : {"[]", "{}", R"({"a": 248320})", R"({"a" 1})", R"({"a": x})", R"({"a": 1 "b": 2})", R"({"a": 1)"}) {
        Tables t;
        std::string e;
        expect(!sl::script_ids_from_vocab_json(bad, kVocab, t.start, t.end, e) && !e.empty(), std::string("refused: ") + bad);
    }

    // a pack's own vocab.json
    if (argc > 1) {
        Tables real;
        if (!sl::script_ids_load(argv[1], kVocab, real.start, real.end, err)) {
            expect(false, "the pack's vocab.json reads: " + err);
        } else {
            check_table(real, "pack");
            long long by[sl::kScriptCount + 1] = {};
            for (uint8_t s : real.start) by[s <= sl::kScriptCount ? s : 0] += 1;
            std::printf("script_lock_test: the pack's %lld tokens by the script of their first letter:", (long long) real.start.size());
            for (int s = 0; s <= sl::kScriptCount; ++s)
                if (by[s] != 0) std::printf(" %s %lld", sl::kScriptNames[s], by[s]);
            std::printf("\n");
        }
    }

    if (failures) {
        std::fprintf(stderr, "script_lock_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("script_lock_test: passed, %d checks\n", checks);
    return 0;
}
