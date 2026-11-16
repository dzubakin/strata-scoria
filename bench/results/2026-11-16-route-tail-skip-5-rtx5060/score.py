#!/usr/bin/env python3
"""Pair scores of the route tail skip run on the RTX 5060 Laptop, recomputed from rows.log.

    python3 score.py rows.log

A row is one fresh engine and five requests on one ~90K-token prompt: R1 reads the prompt and writes 400 tokens;
g400a, g400b, s400 and s1200 reuse it and write 400 or 1200. Row decode = all generated tokens of the row / their generation
time; row prefill = R1's prompt read rate. Rows named <round><letter> (z0a, r1b ...) are the reference (the live
config); r<round><arm> is an arm row and sits between two reference rows of its round.

Pair score of an arm row = 0.96 x Δdecode + 0.04 x Δprefill, Δ = arm / mean(its two neighbour refs) - 1, in %.
Null pairs: each inner reference row of a round against its two neighbours, the same form. The interval takes the
larger of the arm's own sd and the null sd, with the degrees of freedom of the sd taken; t at 97.5 %.
"""
import math
import re
import sys

T975 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
X = re.compile(r'^\S+ (\w+) X \w+ (?:sampled )?prompt \d+ tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, '
               r'(\d+) generated in (\d+) ms')
LONG = re.compile(r'^\S+ (\w+) long \w+ ROW-LONG ')


def rows_of(path):
    order, gen, pf = [], {}, {}
    for line in open(path, encoding='utf-8'):
        m = LONG.match(line)
        if m and m.group(1) not in order:
            order.append(m.group(1))
        m = X.match(line)
        if m:
            name, reused, read, read_ms, toks, ms = m.group(1), *map(int, m.group(2, 3, 4, 5, 6))
            g = gen.setdefault(name, [0, 0])
            g[0] += toks
            g[1] += ms
            if reused == 0:
                pf[name] = read / read_ms * 1000
    return [(n, gen[n][0] / gen[n][1] * 1000, pf[n]) for n in order if n in gen and n in pf]


def score(x, refs):
    rd = sum(r[1] for r in refs) / len(refs)
    rp = sum(r[2] for r in refs) / len(refs)
    return 0.96 * 100 * (x[1] / rd - 1) + 0.04 * 100 * (x[2] / rp - 1)


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main(path):
    rows = rows_of(path)
    ref = re.compile(r'^([a-z]\d+)[a-z]$')
    arm = re.compile(r'^r(\d+)([a-z][a-z0-9]+)$')
    nulls, pairs = [], {}
    rounds = {}
    for r in rows:
        m = ref.match(r[0])
        if m:
            rounds.setdefault(m.group(1), []).append(r)
    for refs in rounds.values():
        nulls += [score(refs[i], [refs[i - 1], refs[i + 1]]) for i in range(1, len(refs) - 1)]
    for i, r in enumerate(rows):
        m = arm.match(r[0])
        if m and 0 < i < len(rows) - 1 and ref.match(rows[i - 1][0]) and ref.match(rows[i + 1][0]):
            pairs.setdefault(m.group(2), []).append(score(r, [rows[i - 1], rows[i + 1]]))
    nsd = sd(nulls)
    print('null pairs: n %d mean %+.2f %% sd %.2f %%' % (len(nulls), sum(nulls) / len(nulls), nsd))
    for name, xs in pairs.items():
        mean = sum(xs) / len(xs)
        line = '%s: n %d pairs %s mean %+.2f %%' % (name, len(xs), ' '.join('%+.2f' % x for x in xs), mean)
        if len(xs) > 1:
            own = sd(xs)
            s, df = (own, len(xs) - 1) if own >= nsd else (nsd, len(nulls) - 1)
            half = T975[df] * s / math.sqrt(len(xs))
            line += ' 95 %% [%+.2f, %+.2f] (sd %.2f, df %d)' % (mean - half, mean + half, s, df)
        print(line)


if __name__ == '__main__':
    main(sys.argv[1])
