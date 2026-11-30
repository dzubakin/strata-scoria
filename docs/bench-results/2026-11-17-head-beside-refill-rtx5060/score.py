#!/usr/bin/env python3
"""Score a prompt-tail row: the prompt tail of each aliased request, arm against the refs around it.

    score.py rows.log <ref name,...> <arm name,...>

Forms run in the order ref, arm, ref, arm, ref ...; an arm pairs with the mean of the refs just before and after it.
The metric: the mean «prompt tail ... ms in all» over the requests after the first (the first carries the graph
captures). Pair delta = 100 * (1 - arm / refs): a shorter tail is a positive delta. Guards: the mean decode and
prefill tok/s of the same requests, arm against refs.
"""
import re
import statistics as st
import sys

TAIL = re.compile(r' E (\S+) strata serve: prompt tail: refill ([\d.]+) ms, head back ([\d.]+) ms, ([\d.]+) ms in all \((\w+)\)')
PROMPT = re.compile(r' E (\S+) strata serve: prompt \d+ tokens = .* read in \d+ ms \(([\d.]+) tok/s\), \d+ generated in \d+ ms \(([\d.]+) tok/s\)')
T975 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def main():
    log, refs, arms = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(',')
    tails, pre, dec, mode = {}, {}, {}, {}
    for line in open(log, errors='replace'):
        m = TAIL.search(line)
        if m:
            tails.setdefault(m.group(1), []).append((float(m.group(2)), float(m.group(3)), float(m.group(4))))
            mode[m.group(1)] = m.group(5)
        m = PROMPT.search(line)
        if m:
            pre.setdefault(m.group(1), []).append(float(m.group(2)))
            dec.setdefault(m.group(1), []).append(float(m.group(3)))

    def mean(d, n, i=None):
        v = d.get(n, [])[1:]
        v = [x[i] for x in v] if i is not None else v
        return st.mean(v) if v else float('nan')

    for n in refs + arms:
        print('%-6s %-6s n %2d  refill %6.1f  head %6.1f  tail %6.1f ms  prefill %6.1f  decode %5.2f tok/s' % (
            n, mode.get(n, '-'), len(tails.get(n, [])[1:]), mean(tails, n, 0), mean(tails, n, 1), mean(tails, n, 2),
            mean(pre, n), mean(dec, n)))
    deltas, gp, gd = [], [], []
    for k, a in enumerate(arms):
        r = [refs[k], refs[k + 1]] if k + 1 < len(refs) else [refs[k]]
        rt = st.mean(mean(tails, x, 2) for x in r)
        d = 100 * (1 - mean(tails, a, 2) / rt)
        deltas.append(d)
        gp.append(100 * (mean(pre, a) / st.mean(mean(pre, x) for x in r) - 1))
        gd.append(100 * (mean(dec, a) / st.mean(mean(dec, x) for x in r) - 1))
        print('pair %s vs %s: tail %+.2f %% (shorter is +), prefill %+.2f %%, decode %+.2f %%' % (a, '+'.join(r), d, gp[-1], gd[-1]))
    n = len(deltas)
    mu = st.mean(deltas)
    h = T975.get(n - 1, 2.228) * st.stdev(deltas) / n ** 0.5 if n > 1 else float('inf')
    print('POOLED n %d tail %+.2f %% 95 %% %+.2f..%+.2f | prefill %+.2f %% decode %+.2f %%' % (
        n, mu, mu - h, mu + h, st.mean(gp), st.mean(gd)))


if __name__ == '__main__':
    main()
