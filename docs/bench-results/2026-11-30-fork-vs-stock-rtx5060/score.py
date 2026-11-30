#!/usr/bin/env python3
"""Pair scores of the fork-vs-stock run on the RTX 5060 Laptop, recomputed from rows.log.

    python3 score.py rows.log [--metric=score|decode|prefill|followup]

Here the reference rows run the fork's served form and the arm rows (v57stk ...) run stock v0.2.23: a Δ below 0
means stock is slower.

A row is one fresh engine and five requests on one ~90K-token prompt: R1 reads the prompt and writes 400 tokens;
g400a, g400b, s400 and s1200 reuse it (a 7-token follow-up read) and write 400 or 1200. Row decode = all generated
tokens of the row over their generation time; row prefill = R1's read rate; row follow-up = the mean read time of the
four follow-up requests.

Rows <round><letter> (rg1a, rpb ...) run the reference form (the setting off); any other row sits between two
reference rows of its round and runs the setting on. Δ = arm / mean(its two neighbour refs) - 1, in %.
  score     0.96 x Δdecode + 0.04 x Δprefill (the keep score of the bench)
  decode    Δdecode
  prefill   Δprefill
  followup  Δ of the follow-up read time (below 0 = a faster read)
Null pairs: each inner reference row of a round against its two neighbours, the same form. The interval takes the
larger of the arm's own sd and the null sd, with the degrees of freedom of the sd taken; t at 97.5 %.
"""
import math
import re
import sys

T975 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
X = re.compile(r'^\S+ (\w+) X \w+ (?:sampled )?prompt \d+ tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, '
               r'(\d+) generated in (\d+) ms .*?, drafts accepted (\d+) of')
LONG = re.compile(r'^\S+ (\w+) long \w+ ROW-LONG ')
REF = re.compile(r'^([a-z]+\d*)([a-k])$')


def rows_of(path):
    order, rows = [], {}
    for line in open(path, encoding='utf-8'):
        m = LONG.match(line)
        if m and m.group(1) not in order:
            order.append(m.group(1))
        m = X.match(line)
        if m:
            name, reused, read, read_ms, toks, ms, acc = m.group(1), *map(int, m.group(2, 3, 4, 5, 6, 7))
            r = rows.setdefault(name, {'toks': 0, 'ms': 0, 'acc': 0, 'follow': []})
            r['toks'] += toks
            r['ms'] += ms
            r['acc'] += acc
            if reused == 0:
                r['prefill'] = read / read_ms * 1000
            else:
                r['follow'].append(read_ms)
    out = []
    for n in order:
        r = rows.get(n)
        if r and 'prefill' in r and r['follow']:
            out.append((n, {'decode': r['toks'] / r['ms'] * 1000, 'prefill': r['prefill'],
                            'followup': sum(r['follow']) / len(r['follow']), 'acc': r['acc'] / r['toks']}))
    return out


def delta(x, refs, key):
    return 100 * (x[key] / (sum(r[key] for r in refs) / len(refs)) - 1)


def value(x, refs, metric):
    if metric == 'score':
        return 0.96 * delta(x, refs, 'decode') + 0.04 * delta(x, refs, 'prefill')
    return delta(x, refs, metric)


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main(path, metric):
    rows = rows_of(path)
    rounds = {}
    for n, r in rows:
        m = REF.match(n)
        if m:
            rounds.setdefault(m.group(1), []).append(r)
    nulls = []
    for refs in rounds.values():
        nulls += [value(refs[i], [refs[i - 1], refs[i + 1]], metric) for i in range(1, len(refs) - 1)]
    pairs = []
    for i in range(1, len(rows) - 1):
        (n, r), (pn, p), (nn, q) = rows[i], rows[i - 1], rows[i + 1]
        mp, mn = REF.match(pn), REF.match(nn)
        if REF.match(n) or not mp or not mn or mp.group(1) != mn.group(1):
            continue
        pairs.append(value(r, [p, q], metric))
        print('%-8s decode %.2f vs %.2f/%.2f (%+.2f %%), prefill %.1f vs %.1f/%.1f (%+.2f %%), follow-up %.0f vs %.0f/%.0f'
              ' ms (%+.1f %%), accepted/token %.3f vs %.3f/%.3f -> %s %+.2f'
              % (n, r['decode'], p['decode'], q['decode'], delta(r, [p, q], 'decode'), r['prefill'], p['prefill'],
                 q['prefill'], delta(r, [p, q], 'prefill'), r['followup'], p['followup'], q['followup'],
                 delta(r, [p, q], 'followup'), r['acc'], p['acc'], q['acc'], metric, pairs[-1]))
    nsd = sd(nulls) if len(nulls) > 1 else 0.0
    if nulls:
        print('null pairs: n %d mean %+.2f %% sd %.2f %%' % (len(nulls), sum(nulls) / len(nulls), nsd))
    else:
        print('null pairs: none (two reference rows a round)')
    if not pairs:
        print('no arm pairs')
        return
    mean = sum(pairs) / len(pairs)
    line = '%s: n %d pairs %s mean %+.2f %%' % (metric, len(pairs), ' '.join('%+.2f' % x for x in pairs), mean)
    if len(pairs) > 1:
        own = sd(pairs)
        s, df = (own, len(pairs) - 1) if own >= nsd or len(nulls) < 2 else (nsd, len(nulls) - 1)
        half = T975[min(df, 10)] * s / math.sqrt(len(pairs))
        line += ' 95 %% [%+.2f, %+.2f] (sd %.2f, df %d)' % (mean - half, mean + half, s, df)
    print(line)


if __name__ == '__main__':
    opts = dict(a[2:].split('=', 1) for a in sys.argv[2:] if a.startswith('--') and '=' in a)
    main(sys.argv[1], opts.get('metric', 'score'))
