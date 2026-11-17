"""Per row of a proof rows file: expert misses per output token, the ring counters and the KV streaming, R1 and pooled."""
import re, sys
X = re.compile(r'^\S+ (\w+) X (\w+) .*?(\d+) generated in (\d+) ms')
HIT = re.compile(r'hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\); (\d+) more read')
FS = re.compile(r'foresight swap: (\d+) experts served from the swap space, (\d+) copies\|(\d+) not landed yet, (\d+) no free slot\|(\d+) late')
KV = re.compile(r'KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM')
REF = re.compile(r'^[a-z]+\d*[a-k]$')
rows = {}
for line in open(sys.argv[1], errors='replace'):
    m = X.match(line)
    if not m:
        continue
    r, q, gen = m.group(1), m.group(2), int(m.group(3))
    h, f, k = HIT.search(line), FS.search(line), KV.search(line)
    rows.setdefault(r, []).append((q, gen, h and tuple(map(int, h.groups())), f and tuple(map(int, f.groups())),
                                   k and (float(k.group(1)), int(k.group(2)), float(k.group(3)))))
agg = {'ref': [], 'arm': []}
for r, reqs in rows.items():
    side = 'ref' if REF.match(r) else 'arm'
    gen = sum(x[1] for x in reqs)
    miss = sum(x[2][1] - x[2][0] for x in reqs if x[2]); look = sum(x[2][1] for x in reqs if x[2])
    r1 = reqs[0]
    r1miss = (r1[2][1] - r1[2][0]) / r1[1] if r1[2] else float('nan')
    last_f, last_k = reqs[-1][3], reqs[-1][4]
    ring = 'served %d copies %d not-landed %d late %d' % (last_f[0], last_f[1], last_f[2], last_f[4]) if last_f else 'no ring line'
    kvs = 'KV %.2f%% hit, %.0f MiB from RAM (R1 %.0f)' % (last_k[0], last_k[2], r1[4][2]) if last_k else 'no KV line'
    agg[side].append((miss / gen, r1miss, look / gen, last_k[2] / gen if last_k else 0, r1[4][2] if r1[4] else 0))
    print('%-7s %s gen %5d | misses/token %.1f (R1 %.1f), lookups/token %.1f, hit %.1f%% | %s | %s' % (
        r, side, gen, miss / gen, r1miss, look / gen, 100 * (1 - miss / look), ring, kvs))
for side, v in agg.items():
    if v:
        n = len(v)
        print('POOLED %s rows %d: misses/token %.1f, R1 misses/token %.1f, lookups/token %.1f, KV MiB from RAM a token %.2f, R1 KV MiB from RAM %.0f' % (
            side, n, sum(x[0] for x in v) / n, sum(x[1] for x in v) / n, sum(x[2] for x in v) / n, sum(x[3] for x in v) / n, sum(x[4] for x in v) / n))
