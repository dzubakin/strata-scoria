#!/usr/bin/env python3
"""Kept mass and decode of the float-tier run on the RTX 5060 Laptop, recomputed from the logs of this directory.

    python3 kept.py float-rounds.log [live-segments.txt]

float-rounds.log holds two kinds of engine lines, each prefixed by its row:
  strata float: round N pos P rows R kept K (all A) ...      one line a float round (STRATA_TRACE_FLOAT=1)
  strata serve: prompt ... G generated in T ms ...           one line an answer
Rows p1st and p2st run with STRATA_FLOAT_BASE unset: the float tier is off, so they print no round lines.
The topic row's `TURN n` lines split its log at the start of each topic turn.

live-segments.txt holds one SEGMENT line an engine run of the live serve: its rounds and its kept mean.
"""
import re
import sys

ROUND = re.compile(r'^(\w+) strata float: round \d+ pos (\d+) rows \d+ kept ([0-9.]+) ')
GEN = re.compile(r'^(\w+) strata serve: prompt .* (\d+) generated in (\d+) ms ')
TURN = re.compile(r'^(\w+) (TURN \d+|END)$')
LT = 0.8


def kept_line(name, kept, pos):
    n = len(kept)
    return ('%-14s rounds %4d  kept_mean %.4f  kept_min %.4f  under %.1f %.1f %%  pos_max %d'
            % (name, n, sum(kept) / n, min(kept), LT, 100.0 * sum(1 for k in kept if k < LT) / n, pos))


def read(path):
    kept, gen, pos = {}, {}, {}
    part = {}
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        m = TURN.match(line)
        if m:
            part[m.group(1)] = m.group(2)
            continue
        m = ROUND.match(line)
        if m:
            key = (m.group(1), part.get(m.group(1), 'row'))
            kept.setdefault(key, []).append(float(m.group(3)))
            pos[key] = max(pos.get(key, 0), int(m.group(2)))
            continue
        m = GEN.match(line)
        if m:
            gen.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
    return kept, gen, pos


def main():
    kept, gen, pos = read(sys.argv[1])
    print('Kept mass a row (the 90K rows of the float arm):')
    pooled = []
    for row in ('p1fl', 'p2fl'):
        print('  ' + kept_line(row, kept[(row, 'row')], pos[(row, 'row')]))
        pooled += kept[(row, 'row')]
    print('  ' + kept_line('pooled', pooled, max(pos[(r, 'row')] for r in ('p1fl', 'p2fl'))))
    for row in ('p1st', 'p2st'):
        print('  %-14s rounds %4d  (float tier off: no round lines)' % (row, len(kept.get((row, 'row'), []))))
    print('Kept mass a topic turn:')
    turns = sorted(k[1] for k in kept if k[0] == 'topic' and k[1].startswith('TURN'))
    pooled = []
    for t in turns:
        print('  ' + kept_line(t.lower().replace(' ', ''), kept[('topic', t)], pos[('topic', t)]))
        pooled += kept[('topic', t)]
    print('  ' + kept_line('pooled', pooled, max(pos[('topic', t)] for t in turns)))
    print('Decode, the float arm against the static mask (prefix reused, drafts included):')
    for fl, st in (('p1fl', 'p1st'), ('p2fl', 'p2st')):
        s1200 = {r: [g for g in gen[r] if g[0] == 1200][0] for r in (fl, st)}
        rate = {r: s1200[r][0] / s1200[r][1] for r in (fl, st)}
        allr = {r: sum(g[0] for g in gen[r]) / sum(g[1] for g in gen[r]) for r in (fl, st)}
        print('  %s - %s: s1200 %+.1f %% (%.1f vs %.1f tok/s); all %d answers %+.1f %%'
              % (fl, st, 100.0 * (rate[fl] / rate[st] - 1), 1000 * rate[fl], 1000 * rate[st], len(gen[fl]),
                 100.0 * (allr[fl] / allr[st] - 1)))
    if len(sys.argv) > 2:
        segs = [line.split() for line in open(sys.argv[2], encoding='utf-8') if line.startswith('SEGMENT ')]
        n = sum(int(s[2]) for s in segs)
        mean = sum(int(s[2]) * float(s[4]) for s in segs) / n
        under = sum(int(s[2]) * float(s[6].rstrip('%')) for s in segs) / n
        print('Live serve: %d engine runs, %d rounds, kept_mean %.4f, under %.1f %.2f %% of rounds'
              % (len(segs), n, mean, LT, under))
    return 0


if __name__ == '__main__':
    sys.exit(main())
