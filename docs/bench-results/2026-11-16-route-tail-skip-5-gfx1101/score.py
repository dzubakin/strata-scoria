#!/usr/bin/env python3
"""Pair scores and the sequential stop of one bench chain at one depth.

    python3 score.py <rows.log> <tag> [--depth 90] [--parts] [--alive ARM ...]

Reads the ROW lines after the last «CHAIN <tag> START» line. Refs are named rf<depth>-<NN>, arm rows
<arm><depth>-<N> or <arm>_<depth>-<N>. An arm row scores against the mean of its neighbour ref rows: 0.96 x d(decode, the mean of the
three answers) + 0.04 x d(prefill), in %. The sd of an arm is the larger of its own sd and the null sd: the interior
refs scored the same way against their neighbour refs; not under PRIOR_SD while the run has fewer than MIN_NULL.

--alive prints the arms of the list that get one more pair: the first pair above 0, the running mean above 0, the
95 % upper bound at KEEP or more, no keep yet, fewer than MAX_PAIRS pairs. Without --alive: one line per arm and
the null line. --parts adds the decode-only and the prefill-only pair scores of each arm, each with its own null.
"""
import math
import re
import sys

KEEP = 1.8   # the keep bar: a pooled pair mean of +1.8 % or more with the 95 % interval above 0
MAX_PAIRS = 6
PRIOR_SD = 2.9   # the pair noise of earlier sweeps on this machine
MIN_NULL = 6   # under it the run's few ref triplets may not lower the null below the prior
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131]


def rows_of(path, tag, depth):
    row = re.compile(r'^\S+ (\S+) ROW form \S+ %sK prefill ([\d.]+) tok/s decode ([\d.]+) tok/s / ([\d.]+) tok/s / '
                     r'([\d.]+) tok/s' % depth)
    start = 'CHAIN %s START' % tag
    rows = []
    for line in open(path, encoding='utf-8', errors='replace'):
        if start in line:
            rows = []
        m = row.match(line)
        if m:
            d = [float(x) for x in m.group(3, 4, 5)]
            rows.append((m.group(1), float(m.group(2)), sum(d) / 3))
    return rows


def score(x, refs, wd=0.96, wp=0.04):
    rp = sum(r[1] for r in refs) / len(refs)
    rd = sum(r[2] for r in refs) / len(refs)
    return wd * 100 * (x[2] / rd - 1) + wp * 100 * (x[1] / rp - 1)


def stats(xs, null):
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return mean, None, None
    own = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    half = T975[min(n - 2, len(T975) - 1)] * max(own, null) / math.sqrt(n)
    return mean, mean - half, mean + half


def pairs(rows, is_ref, arm_of, wd=0.96, wp=0.04):
    """(null sd, the ref triplet scores, {arm: [pair scores]}) under the weights of score()."""
    refs = [r for r in rows if is_ref(r[0])]
    nulls = [score(refs[i], [refs[i - 1], refs[i + 1]], wd, wp) for i in range(1, len(refs) - 1)]
    null = PRIOR_SD
    if len(nulls) >= 2:
        m = sum(nulls) / len(nulls)
        run = math.sqrt(sum((x - m) ** 2 for x in nulls) / (len(nulls) - 1))
        null = run if len(nulls) >= MIN_NULL else max(run, PRIOR_SD)
    samples = {}
    for i, r in enumerate(rows):
        m = arm_of(r[0])
        if not m or is_ref(r[0]):
            continue
        near = [x for x in (rows[i - 1] if i else None, rows[i + 1] if i + 1 < len(rows) else None)
                if x and is_ref(x[0])]
        if near:
            samples.setdefault(m[1], []).append(score(r, near, wd, wp))
    return null, nulls, samples


def main(argv):
    path, tag = argv[1], argv[2]
    args = argv[3:]
    depth, alive, parts = '90', None, False
    while args:
        a = args.pop(0)
        if a == '--depth':
            depth = args.pop(0)
        elif a == '--parts':
            parts = True
        elif a == '--alive':
            alive, args = args, []
    rows = rows_of(path, tag, depth)
    is_ref = re.compile(r'^rf%s-\d+$' % depth).match
    arm_of = re.compile(r'^([a-z][a-z0-9]*?)_?%s-\d+$' % depth).match
    null, nulls, samples = pairs(rows, is_ref, arm_of)
    if alive is not None:
        keep_on = []
        for arm in alive:
            xs = samples.get(arm, [])
            if not xs:
                continue   # a void row: no sample, the arm stops (early kill)
            mean, lo, hi = stats(xs, null)
            if xs[0] <= 0 or mean <= 0 or len(xs) >= MAX_PAIRS:
                continue
            if lo is not None and (hi < KEEP or (mean >= KEEP and lo > 0)):
                continue
            keep_on.append(arm)
        print(' '.join(keep_on))
        return
    print('null sd %.2f (%s, %d ref triplets: %s)' % (null, 'run' if len(nulls) >= MIN_NULL else 'not under the prior',
                                                      len(nulls), ' '.join('%+.1f' % x for x in nulls)))
    for arm, xs in samples.items():
        mean, lo, hi = stats(xs, null)
        if xs[0] <= 0 or mean <= 0:
            verdict = 'DROP'
        elif lo is None:
            verdict = 'MORE'
        elif mean >= KEEP and lo > 0:
            verdict = 'KEEP'
        elif hi < KEEP:
            verdict = 'DROP'
        else:
            verdict = 'UNPROVEN' if len(xs) >= MAX_PAIRS else 'MORE'
        ci = '[%+.2f, %+.2f]' % (lo, hi) if lo is not None else '[n/a]'
        print('%s: n %d samples %s mean %+.2f 95%% %s %s' % (arm, len(xs), ' '.join('%+.1f' % x for x in xs), mean,
                                                           ci, verdict))
    for part, w in (('decode', (1, 0)), ('prefill', (0, 1))) if parts else ():
        pnull, pnulls, psamples = pairs(rows, is_ref, arm_of, *w)
        for arm, xs in psamples.items():
            mean, lo, hi = stats(xs, pnull)
            ci = '[%+.2f, %+.2f]' % (lo, hi) if lo is not None else '[n/a]'
            print('%s %s: n %d samples %s mean %+.2f 95%% %s (null sd %.2f)' % (
                arm, part, len(xs), ' '.join('%+.1f' % x for x in xs), mean, ci, pnull))


if __name__ == '__main__':
    main(sys.argv)
