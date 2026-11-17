// src/core/script_lock_test.cpp - STRATA_SCRIPT_LOCK's class table and ban rule (strata/core/script_lock.hpp), no GPU.
//
// The pieces are real tokens of the Qwen3.8 vocabulary: their ids, and their texts in the GPT-2 byte alphabet as the
// pack's tokenizer/vocab.json writes them.  The banned pairs are the broken words a local model wrote: `б` + `rief`,
// `Т` + `est`, `Р` + `ew`(rap), `Про` + `se`, `в` + `currently`.  With a pack directory as its argument the test also
// reads that pack's tokenizer/vocab.json and checks the same ids there.
#include "strata/core/script_lock.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sl = strata::core;
namespace sk = strata::kernels;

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
};

// The pick `next` right after the token `prev` is banned.
bool banned(const std::vector<uint8_t>& cls, int32_t prev, int32_t next) {
    return (cls[(size_t) next] & sk::script_ban(cls[(size_t) prev])) != 0;
}

void check_table(const std::vector<uint8_t>& cls, const std::string& where) {
    auto ban = [&](int32_t a, int32_t b, bool want, const char* pair) {
        expect(banned(cls, a, b) == want, where + ": " + pair + (want ? " is not banned" : " is banned"));
    };
    // a word that goes on in the other script: banned
    ban(kB, kRief, true, "б + rief");
    ban(kTe, kEst, true, "Т + est");
    ban(kEr, kEw, true, "Р + ew");
    ban(kPro, kSe, true, "Про + se");
    ban(kVe, kCurrently, true, "в + currently");
    ban(kRief, kTe, true, "rief + Т");
    ban(kIng, kOv, true, "ing + ов");
    ban(kSpThe, kTe, true, "' the' + Т");
    // a new word, a sign, a line break, the same script, no letter: free
    ban(kB, kSpThe, false, "б + ' the'");
    ban(kRief, kSpTe, false, "rief + ' Т'");
    ban(kB, kDashRun, false, "б + -run");
    ban(kB, kNewline, false, "б + newline");
    ban(kB, kOv, false, "б + ов");
    ban(kEst, kIng, false, "est + ing");
    ban(kB, kEAcute, false, "б + é");                  // é is no ASCII Latin letter
    ban(kLeadD0, kRief, false, "a lead byte + rief");  // half a character is no letter
    ban(kNewline, kRief, false, "newline + rief");
    ban(kB, kQuote, false, "б + quote");
    // the class bytes
    expect(cls[kB] == (sk::kScriptStartsCyrillic | sk::kScriptEndsCyrillic), where + ": class of б");
    expect(cls[kPro] == (sk::kScriptStartsCyrillic | sk::kScriptEndsCyrillic), where + ": class of Про");
    expect(cls[kRief] == (sk::kScriptStartsLatin | sk::kScriptEndsLatin), where + ": class of rief");
    expect(cls[kSpThe] == sk::kScriptEndsLatin, where + ": class of ' the'");
    expect(cls[kSpTe] == sk::kScriptEndsCyrillic, where + ": class of ' Т'");
    expect(cls[kDashRun] == sk::kScriptEndsLatin, where + ": class of -run");
    expect(cls[kNewline] == 0 && cls[kEAcute] == 0 && cls[kLeadD0] == 0 && cls[kContB1] == 0 && cls[kQuote] == 0 &&
               cls[kBackslash] == 0,
           where + ": a token with no letter has class 0");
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

    // the letters: U+0403 Ѓ is Cyrillic, U+0482 (a sign in the block) is not
    expect(sl::script_class_of("\xD0\x83") == (sk::kScriptStartsCyrillic | sk::kScriptEndsCyrillic), "Ѓ is Cyrillic");
    expect(sl::script_class_of("\xD2\x82") == 0, "U+0482 is no letter");
    expect(sl::script_class_of("a\xD0") == sk::kScriptStartsLatin, "a token cut inside a character ends with no letter");
    expect(sl::script_class_of("\xD0\xB1\xB1") == sk::kScriptStartsCyrillic, "a stray second half ends with no letter");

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
        "ing": 286, "\"": 1, "\\": 59, "😀": 248000 }
)J";
    std::vector<uint8_t> cls;
    std::string err;
    expect(sl::script_classes_from_vocab_json(vocab, kVocab, cls, err), "the vocab text reads: " + err);
    if (cls.size() == (size_t) kVocab) {
        check_table(cls, "inline");
        expect(cls[2] == 0 && cls[248000] == 0, "an unnamed id and an emoji have class 0");
    } else {
        expect(false, "the table has n_vocab entries");
    }

    // a text that is no vocab.json
    for (const char* bad : {"[]", "{}", R"({"a": 248320})", R"({"a" 1})", R"({"a": x})", R"({"a": 1 "b": 2})", R"({"a": 1)"}) {
        std::vector<uint8_t> c;
        std::string e;
        expect(!sl::script_classes_from_vocab_json(bad, kVocab, c, e) && !e.empty(), std::string("refused: ") + bad);
    }

    // a pack's own vocab.json
    if (argc > 1) {
        std::vector<uint8_t> real;
        if (!sl::script_classes_load(argv[1], kVocab, real, err)) {
            expect(false, "the pack's vocab.json reads: " + err);
        } else {
            check_table(real, "pack");
            int64_t lat = 0, cyr = 0;
            for (uint8_t c : real) {
                lat += (c & sk::kScriptStartsLatin) != 0;
                cyr += (c & sk::kScriptStartsCyrillic) != 0;
            }
            std::printf("script_lock_test: the pack's %lld tokens: %lld start with a Latin letter, %lld with a Cyrillic one\n",
                        (long long) real.size(), (long long) lat, (long long) cyr);
        }
    }

    if (failures) {
        std::fprintf(stderr, "script_lock_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("script_lock_test: passed, %d checks\n", checks);
    return 0;
}
