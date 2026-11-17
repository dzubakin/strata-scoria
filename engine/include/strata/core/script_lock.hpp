// include/strata/core/script_lock.hpp - STRATA_SCRIPT_LOCK=1: a pick may not continue a word in the other script.
//
// A model that writes Russian inside an English context can break words: it starts a word in Cyrillic and goes on
// with Latin pieces (`б` + `rief`, `Т` + `est`), or starts an English word with a Cyrillic look-alike (`Р` +
// `ewrap`).  Each piece is a likely token on its own; the word they make is no word in either language.
//
// The lock bans such a continuation at the pick.  Each token gets a class byte from its own bytes: it starts with a
// Latin letter, starts with a Cyrillic letter, ends with a Latin letter, ends with a Cyrillic letter.  A candidate is
// banned (-inf) when the token it follows ends with a letter of one script and the candidate starts with a letter of
// the other (`strata::kernels::script_ban`).  A candidate that starts with a space, a digit, a sign or a byte of a
// split character starts a new word or is no letter, and stays free.  Latin is ASCII A-Z and a-z; Cyrillic is
// U+0400-U+04FF less the signs U+0482-U+0489.
//
// The engine has no tokenizer: the table comes from the pack's `tokenizer/vocab.json` (tools/strata_tokenizer.py
// writes it: a JSON object of token text to id, the text in the GPT-2 byte alphabet).  The sampler reads the table and,
// per row, the token the row's pick follows (`SamplerParams::script_class`, `script_prev`).  Off (the default), the
// sampler gets no table and every pick is the one it was before.
#pragma once

#include "strata/kernels/sampler.hpp"

#include <cstdint>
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

inline bool script_latin(int32_t cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }
inline bool script_cyrillic(int32_t cp) { return cp >= 0x0400 && cp <= 0x04FF && !(cp >= 0x0482 && cp <= 0x0489); }

// The class byte of one token's bytes (strata::kernels::kScript* bits).
inline uint8_t script_class_of(const std::string& bytes) {
    const unsigned char* b = (const unsigned char*) bytes.data();
    const size_t n = bytes.size();
    if (n == 0) return 0;
    uint8_t c = 0;
    int len = 0;
    const int32_t first = utf8_at(b, n, len);
    if (script_latin(first)) c |= strata::kernels::kScriptStartsLatin;
    else if (script_cyrillic(first)) c |= strata::kernels::kScriptStartsCyrillic;
    // the last character: back over at most three continuation bytes to its lead, which must end the token exactly
    size_t s = n - 1;
    while (s > 0 && n - s < 4 && (b[s] & 0xC0) == 0x80) --s;
    const int32_t last = utf8_at(b + s, n - s, len);
    if (last >= 0 && s + (size_t) len == n) {
        if (script_latin(last)) c |= strata::kernels::kScriptEndsLatin;
        else if (script_cyrillic(last)) c |= strata::kernels::kScriptEndsCyrillic;
    }
    return c;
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

// The class table of a vocabulary from the text of a pack's tokenizer/vocab.json ({"token text": id, ...}).  `out` gets
// n_vocab bytes; an id the file does not name keeps class 0.  False (with `err`) for a text that is no such object or
// an id outside [0, n_vocab).
inline bool script_classes_from_vocab_json(const std::string& text, int64_t n_vocab, std::vector<uint8_t>& out,
                                           std::string& err) {
    out.assign((size_t) (n_vocab > 0 ? n_vocab : 0), 0);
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
        out[(size_t) id] = script_class_of(gpt2_token_bytes(key));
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

// The class table from `<pack>/tokenizer/vocab.json`.
inline bool script_classes_load(const std::string& pack, int64_t n_vocab, std::vector<uint8_t>& out, std::string& err) {
    const std::string path = pack + "/tokenizer/vocab.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot read " + path; return false; }
    std::ostringstream s;
    s << f.rdbuf();
    if (!script_classes_from_vocab_json(s.str(), n_vocab, out, err)) { err = path + ": " + err; return false; }
    return true;
}

}  // namespace strata::core
