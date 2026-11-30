#!/usr/bin/env python3
"""pairs.py <rows.log> <cpu-all.txt> <round prefix,...>: per arm and pair (a sweep round <p>a <arm> <p>b ...), the
change against the mean of the two neighbour refs: pooled decode raw and drafter-adjusted (HB, 1.16 % a 0.01
acc/token), engine CPU ms a decoded token, engine cores, package W mean; then the mean and the 95 % t interval."""
import re, sys, collections, statistics as st
rows, cpuf, rounds = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
d = collections.defaultdict(lambda: {'t': 0, 'ms': 0, 'acc': 0})
for ln in open(rows, errors='replace'):
    m = re.search(r' (q\d+\w+) X \S+ prompt .*?, (\d+) generated in (\d+) ms.*?drafts accepted (\d+) of', ln)
    if m:
        r = d[m.group(1)]; r['t'] += int(m.group(2)); r['ms'] += int(m.group(3)); r['acc'] += int(m.group(4))
    m = re.search(r' (q\d+\w+) power: .*package W mean ([\d.]+)', ln)
    if m: d[m.group(1)]['w'] = float(m.group(2))
for ln in open(cpuf, errors='replace'):
    m = re.match(r'ROW (\S+) .*engine CPU ([\d.]+) ms/tok, ([\d.]+) cores', ln)
    if m: d[m.group(1)]['cpu'] = float(m.group(2)); d[m.group(1)]['cores'] = float(m.group(3))
for r in d.values():
    if r['t']: r['dec'] = 1000.0 * r['t'] / r['ms']; r['apt'] = r['acc'] / r['t']
out = collections.defaultdict(lambda: collections.defaultdict(list))
LET = 'abcdefgh'
for p in rounds:
    names = sorted({k[len(p):] for k in d if k.startswith(p) and k[len(p):] not in LET})
    order = [k for k in d if k.startswith(p)]   # run order = the log order
    seq = [k[len(p):] for k in order]
    for i, s in enumerate(seq):
        if s in LET or i == 0 or i + 1 >= len(seq): continue
        a, b = d[p + seq[i - 1]], d[p + seq[i + 1]]
        x = d[p + s]
        rel = lambda k: x[k] / ((a[k] + b[k]) / 2) - 1
        raw = rel('dec'); dacc = x['apt'] - (a['apt'] + b['apt']) / 2
        out[s]['raw'].append(raw); out[s]['hb'].append((1 + raw) / (1 + 1.16 * dacc) - 1)
        out[s]['cpu'].append(rel('cpu')); out[s]['cores'].append(rel('cores'))
        out[s]['dW'].append(x['w'] - (a['w'] + b['w']) / 2)
        print('%-14s raw %+6.2f %%  HB %+6.2f %%  CPU/tok %+6.2f %% (%.1f vs %.1f ms)  cores %+6.2f %%  W %+5.2f' % (
            p + s, 100 * raw, 100 * out[s]['hb'][-1], 100 * rel('cpu'), x['cpu'], (a['cpu'] + b['cpu']) / 2,
            100 * rel('cores'), out[s]['dW'][-1]))
for s, v in out.items():
    n = len(v['raw'])
    def ci(xs, k=100):
        m = st.mean(xs)
        if len(xs) < 2: return '%+.2f' % (k * m)
        h = T[len(xs) - 1] * st.stdev(xs) / len(xs) ** 0.5
        return '%+.2f [%+.2f, %+.2f]' % (k * m, k * (m - h), k * (m + h))
    print('ARM %-9s pairs %d | decode raw %s %% | HB %s %% | CPU/tok %s %% | cores %s %% | package W %s' % (
        s, n, ci(v['raw']), ci(v['hb']), ci(v['cpu']), ci(v['cores']), ci(v['dW'], 1)))
refs = [d[k]['dec'] for k in d if any(k == p + c for p in rounds for c in LET) and 'dec' in d[k]]
