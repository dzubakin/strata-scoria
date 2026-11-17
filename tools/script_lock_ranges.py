#!/usr/bin/env python3
"""Print the letter range table of STRATA_SCRIPT_LOCK (include/strata/core/script_lock.hpp, kScriptRanges).

A code point belongs to a script when its Unicode category is a letter or a mark and its name starts with the
script's name.  A mark named COMBINING, a variation selector, ZWNJ and ZWJ carry the script of the letter before them
(kScriptCarry).  Digits, signs, spaces and every other script stay out of the table: they are free.  Scripts that
write words with no space between them, or that attach to Latin words by rule (CJK, Kana, Hangul, Thai, Lao, Khmer,
Myanmar, Tibetan), are not in the list on purpose; FULLWIDTH LATIN is CJK typography and stays free with them.

A gap of unassigned code points between two ranges of one script is merged into the range: such a code point is in
no tokenizer vocabulary.  With no argument the table goes to stdout; `--write <header>` puts it between the header's
table markers in place:
    python3 tools/script_lock_ranges.py --write include/strata/core/script_lock.hpp
"""
import sys
import unicodedata

# The order gives the ids (1, 2, ...); keep it in step with kScriptNames in script_lock.hpp.
SCRIPTS = [
    "LATIN", "GREEK", "CYRILLIC", "ARMENIAN", "HEBREW", "ARABIC", "SYRIAC", "THAANA", "NKO", "SAMARITAN", "MANDAIC",
    "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA",
    "GEORGIAN", "ETHIOPIC", "CHEROKEE", "CANADIAN", "OGHAM", "RUNIC", "MONGOLIAN", "GLAGOLITIC", "COPTIC", "TIFINAGH",
    "LISU", "VAI",
]
CARRY = "Carry"
TOP = 0x30000


def script_of(cp):
    ch = chr(cp)
    cat = unicodedata.category(ch)
    if cat == "Cn":
        return None
    if cp in (0x200C, 0x200D):
        return CARRY
    if cat[0] not in "LM":
        return ""
    name = unicodedata.name(ch, "")
    if cat[0] == "M" and (name.startswith("COMBINING ") or name.startswith("VARIATION SELECTOR")):
        return CARRY
    first = name.split(" ", 1)[0]
    return first if first in SCRIPTS else ""


def ranges():
    out = []   # [lo, hi, script]
    pending_gap = None
    for cp in range(TOP):
        s = script_of(cp)
        if s is None:   # unassigned: joins the range around it when both sides are one script
            if out and pending_gap is None and out[-1][1] == cp - 1:
                pending_gap = cp
            continue
        if s == "":
            pending_gap = None
            continue
        if out and out[-1][2] == s and (out[-1][1] == cp - 1 or pending_gap is not None and out[-1][1] == pending_gap - 1):
            out[-1][1] = cp
        else:
            out.append([cp, cp, s])
        pending_gap = None
    return out


BEGIN = "    // BEGIN kScriptRanges"
END = "    // END kScriptRanges"


def table():
    rs = ranges()
    ident = {s: "kScript" + s.capitalize() for s in SCRIPTS}
    ident[CARRY] = "kScriptCarry"
    lines = [f"    // tools/script_lock_ranges.py, Unicode {unicodedata.unidata_version}: {len(rs)} ranges"]
    line = "   "
    for lo, hi, s in rs:
        item = f" {{0x{lo:04X}, 0x{hi:04X}, {ident[s]}}},"
        if len(line) + len(item) > 120:
            lines.append(line)
            line = "   "
        line += item
    lines.append(line)
    return lines


def main(argv):
    lines = table()
    if len(argv) == 3 and argv[1] == "--write":
        text = open(argv[2], encoding="utf-8").read().split("\n")
        if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
            print(f"{argv[2]}: no single pair of table markers", file=sys.stderr)
            return 1
        out = text[: text.index(BEGIN) + 1] + lines + text[text.index(END):]
        open(argv[2], "w", encoding="utf-8").write("\n".join(out))
        return 0
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
