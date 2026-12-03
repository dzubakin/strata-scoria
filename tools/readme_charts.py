#!/usr/bin/env python3
"""Write the speed charts of README.md from the proof files:  docs/img/scoria-hero.svg, docs/img/scoria-vs-stock.svg

    python3 tools/readme_charts.py            write both charts
    python3 tools/readme_charts.py --print    print the numbers each bar takes, write nothing

Every bar is a measured tokens-a-second value with its number on it; stock and Scoria share one scale a column, so
the bar lengths compare. The numbers come from:

  desktop, 512 experts   docs/bench-results/2026-11-30-fork-vs-stock-gfx1101/rows.log (fork ROW lines, stock requests)
  laptop, 512 experts    docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/rows.log (score.py rows)
  laptop, UD-IQ3_XXS     docs/bench-results/2026-12-03-iq3xxs-form-rtx5060/engine.log (one row, no stock arm)
  256-expert coder       FORK.md «Minimum hardware for the 256-expert base» (the four coder-256 GGUF rows)

A new proof row needs only this script run again.  Standard library only.
"""
import argparse
import importlib.util
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'docs', 'bench-results')
GFX = os.path.join(RESULTS, '2026-11-30-fork-vs-stock-gfx1101', 'rows.log')
RTX = os.path.join(RESULTS, '2026-11-30-fork-vs-stock-rtx5060')
IQ3 = os.path.join(RESULTS, '2026-12-03-iq3xxs-form-rtx5060', 'engine.log')
FORK = os.path.join(ROOT, 'FORK.md')
REQ = re.compile(r'prompt (\d+) tokens = (\d+) reused \+ \d+ read in (\d+) ms \(([\d.]+) tok/s\), '
                 r'(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)')


def desktop_512():
    """Fork: the ROW form lines (prefill, row decode over three 400-token answers); stock: the 90K requests."""
    fork_pf, fork_dec, stock_pf, stock_dec = [], [], [], []
    for line in open(GFX, encoding='utf-8'):
        m = re.search(r' ROW form prefill 90K prefill ([\d.]+) tok/s decode ([\d.]+) tok/s / ([\d.]+) tok/s / '
                      r'([\d.]+) tok/s', line)
        if m:
            fork_pf.append(float(m.group(1)))
            fork_dec.append(3 / sum(1 / float(v) for v in m.group(2, 3, 4)))
            continue
        m = REQ.search(line)
        if m and int(m.group(1)) > 80000:
            if int(m.group(2)) == 0:
                stock_pf.append(float(m.group(4)))
            stock_dec.append(float(m.group(7)))
    return fork_pf, fork_dec, stock_pf, stock_dec


def laptop_512():
    """The rows of score.py: refs run the served fork form, the `stk` rows run stock v0.2.23."""
    spec = importlib.util.spec_from_file_location('score_rtx5060', os.path.join(RTX, 'score.py'))
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    rows = score.rows_of(os.path.join(RTX, 'rows.log'))
    fork = [r for n, r in rows if not n.endswith('stk')]
    stock = [r for n, r in rows if n.endswith('stk')]
    return ([r['prefill'] for r in fork], [r['decode'] for r in fork],
            [r['prefill'] for r in stock], [r['decode'] for r in stock])


def laptop_iq3():
    """One row: R1's read rate, and all generated tokens of the ~90K requests over their generation time."""
    pf, toks, ms = [], 0, 0
    for line in open(IQ3, encoding='utf-8'):
        m = REQ.search(line)
        if m and int(m.group(1)) > 80000:
            if int(m.group(2)) == 0:
                pf.append(float(m.group(4)))
            toks += int(m.group(5))
            ms += int(m.group(6))
    return pf, [toks / ms * 1000]


def coder_256():
    """FORK.md's coder-256 GGUF rows: {(host, arm): (decode lo, hi, prefill lo, hi)}."""
    out = {}
    pat = re.compile(r'^\| (Desktop|Laptop), (fork at `--float-extras 0`|stock v0\.2\.23), coder-256 GGUF \|.*'
                     r'decode ([\d.]+)-([\d.]+) tok/s, prefill ([\d.]+)-([\d.]+) tok/s')
    for line in open(FORK, encoding='utf-8'):
        m = pat.match(line)
        if m:
            arm = 'stock' if m.group(2).startswith('stock') else 'fork'
            out[(m.group(1), arm)] = tuple(float(v) for v in m.group(3, 4, 5, 6))
    if len(out) != 4:
        sys.exit('readme_charts: FORK.md holds %d of the 4 coder-256 rows' % len(out))
    return out


def coder_gain(host):
    """The multiples README's coder row states, {'decode': '×1.15', ...}; none where it states no multiple."""
    card = {'Desktop': 'RX 7800 XT 16 GB', 'Laptop': 'RTX 5060 Laptop 8 GB'}[host]
    for line in open(os.path.join(ROOT, 'README.md'), encoding='utf-8'):
        if line.startswith('| %s; 256-expert coder' % card):
            gain = line.split(' | ')[3]
            return {k: '×' + v for k, v in re.findall(r'(decode|prefill) ×([\d.]+)', gain)}
    sys.exit('readme_charts: README.md has no coder row for the %s' % host)


def mean(v):
    return sum(v) / len(v)


def fmt(values, digits):
    lo, hi = round(min(values), digits), round(max(values), digits)
    one = '%.*f' % (digits, lo)
    return one if lo == hi else '%s-%.*f' % (one, digits, hi)


def ratio(fork, stock, by_range):
    """Scoria as a multiple of stock: of the means, or over each stock reading when stock has one row."""
    if by_range:
        lo, hi = mean(fork) / max(stock), mean(fork) / min(stock)
        return '×%.1f-%.1f' % (lo, hi) if round(lo, 1) != round(hi, 1) else '×%.1f' % lo
    r = mean(fork) / mean(stock)
    return '×%.2f' % r if r < 3 else '×%.1f' % r


def groups():
    """A group: a host and form, its note, and per column (stock values or None, Scoria values, multiple)."""
    d_pf, d_dec, ds_pf, ds_dec = desktop_512()
    l_pf, l_dec, ls_pf, ls_dec = laptop_512()
    i_pf, i_dec = laptop_iq3()
    c = coder_256()

    def coder(host):
        # FORK.md gives ranges of 3 runs, not their means: the multiple comes from README's Gain cell.
        f, s = c[(host, 'fork')], c[(host, 'stock')]
        gain = coder_gain(host)
        return ((list(s[2:]), list(f[2:]), gain.get('prefill', '')), (list(s[:2]), list(f[:2]), gain.get('decode', '')))
    hero = [
        ('Desktop · RX 7800 XT 16 GB · 32 GB RAM', 'full model, UD-IQ3_XXS 83.6 GB · 30.11 · one pair, no interval: '
         'stock cannot finish a row', (ds_pf, d_pf, ratio(d_pf, ds_pf, True)),
         (ds_dec, d_dec, ratio(d_dec, ds_dec, True))),
        ('Laptop · RTX 5060 8 GB · 48 GB RAM', 'full model, UD-IQ2_XS 75.8 GB · 30.11 · 3 pairs, 95 % interval',
         (ls_pf, l_pf, ratio(l_pf, ls_pf, False)), (ls_dec, l_dec, ratio(l_dec, ls_dec, False))),
        ('Laptop · RTX 5060 8 GB · 48 GB RAM', 'full model, UD-IQ3_XXS 83.6 GB: the higher-quality file, so decode sits below the '
         'UD-IQ2_XS row · 03.12 · one row, Scoria only', (None, i_pf, ''), (None, i_dec, '')),
    ]
    coders = [
        ('Desktop · RX 7800 XT 16 GB · 32 GB RAM', '256-expert coder IQ1_M, no float extras · 3 runs an arm · '
         'speed matches, 3.6 GiB less peak RAM') + coder('Desktop'),
        ('Laptop · RTX 5060 8 GB · 48 GB RAM', '256-expert coder IQ1_M, no float extras · 3 runs an arm')
        + coder('Laptop'),
    ]
    return hero, coders


TITLE = {
    'hero': ('Strata Scoria against stock Strata v0.2.23: the full 512-expert Qwen3.8-Flash-Next',
             'Tokens a second on a ~90K-token prompt; same box, model file and prompt for stock and Scoria. Stock '
             'reads the experts that miss RAM from the SSD on every prompt. A bar ends at the mean of the rows; its '
             'number gives their range.'),
    'coder': ('Strata Scoria against stock Strata v0.2.23: the 256-expert coder model',
              'Tokens a second on a ~90K-token prompt; the model fits RAM, so stock reads no experts from the SSD. '
              'Proofs: FORK.md «Minimum hardware for the 256-expert base». A bar ends at the mean; its number gives the '
              'range of the runs.'),
}
COLS = (('Prefill: reading the prompt, tok/s', 0), ('Decode: writing the answer, tok/s', 0))
W, PAD, COL_W, LABEL_W, BAR_MAX = 900, 16, 426, 92, 210
BAR_H, ROW_H = 18, 24
STYLE = (
    '.h1{font:600 17px sans-serif;fill:rgb(31,35,40)}.h{font:600 14px sans-serif;fill:rgb(31,35,40)}'
    '.c{font:600 13px sans-serif;fill:rgb(89,99,110)}.t{font:12.5px sans-serif;fill:rgb(31,35,40)}'
    '.s{font:11px sans-serif;fill:rgb(89,99,110)}.v{font:600 12.5px sans-serif;fill:rgb(31,35,40)}'
    '.x{font:600 12.5px sans-serif;fill:rgb(188,58,8)}.sc{fill:rgb(217,72,15)}.st{fill:rgb(175,184,193)}'
    '.ln{stroke:rgb(209,217,224);stroke-width:1}.bg{fill:rgb(255,255,255);stroke:rgb(209,217,224)}'
    '@media (prefers-color-scheme: dark){.h1,.h,.t,.v{fill:rgb(230,237,243)}.c,.s{fill:rgb(145,152,161)}'
    '.x{fill:rgb(255,140,66)}.sc{fill:rgb(255,140,66)}.st{fill:rgb(110,118,129)}.ln{stroke:rgb(61,68,77)}'
    '.bg{fill:rgb(13,17,23);stroke:rgb(61,68,77)}}')


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def bar(out, x0, y, values, top, cls, digits, extra):
    """A bar from 0 to the mean, the number of the readings after it, and the multiple in its own colour."""
    w = max(2.0, BAR_MAX * mean(values) / top)
    out.append('<rect class="%s" x="%d" y="%d" width="%.1f" height="%d" rx="3"/>' % (cls, x0, y, w, BAR_H))
    out.append('<text class="v" x="%.1f" y="%d">%s</text>' % (x0 + w + 6, y + 13, fmt(values, digits)))
    if extra:
        out.append('<text class="x" x="%.1f" y="%d">%s</text>'
                   % (x0 + w + 12 + 7.2 * len(fmt(values, digits)), y + 13, extra))


def chart(kind, rows):
    title, sub = TITLE[kind]
    body = ['<text class="h1" x="%d" y="28">%s</text>' % (PAD, title)]
    words, line, y = sub.split(), '', 48
    for word in words:
        if len(line) + len(word) > 150:
            body.append('<text class="s" x="%d" y="%d">%s</text>' % (PAD, y, esc(line.strip())))
            line, y = '', y + 15
        line += ' ' + word
    body.append('<text class="s" x="%d" y="%d">%s</text>' % (PAD, y, esc(line.strip())))
    y += 30
    tops = [max(max(v) for g in rows for v in (g[2 + i][0], g[2 + i][1]) if v) * 1.02 for i in range(2)]
    for i, (name, _) in enumerate(COLS):
        body.append('<text class="c" x="%d" y="%d">%s</text>' % (PAD + i * (COL_W + 16), y, name))
    y += 10
    digits = (0, 1)
    for host, note, *cols in rows:
        body.append('<line class="ln" x1="%d" y1="%d" x2="%d" y2="%d"/>' % (PAD, y, W - PAD, y))
        body.append('<text class="h" x="%d" y="%d">%s</text>' % (PAD, y + 20, esc(host)))
        body.append('<text class="s" x="%d" y="%d">%s</text>' % (PAD, y + 36, esc(note)))
        y += 46
        arms = [('stock v0.2.23', 0, 'st'), ('Scoria', 1, 'sc')]
        if all(col[0] is None for col in cols):
            arms = arms[1:]
        for arm, k, cls in arms:
            for i, col in enumerate(cols):
                x0 = PAD + i * (COL_W + 16)
                body.append('<text class="t" x="%d" y="%d">%s</text>' % (x0, y + 13, arm))
                bar(body, x0 + LABEL_W, y, col[k], tops[i], cls, digits[i], col[2] if k == 1 else '')
            y += ROW_H
        y += 6
    y += 8
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
           'aria-label="%s">\n<style>%s</style>\n<rect class="bg" x="0.5" y="0.5" width="%d" height="%d" rx="6"/>\n'
           '%s\n</svg>\n' % (W, y, W, y, esc(title), STYLE, W - 1, y - 1, '\n'.join(body)))
    return svg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--print', action='store_true', help='print the numbers of each bar, write nothing')
    args = ap.parse_args()
    hero, coders = groups()
    if args.print:
        for host, note, *cols in hero + coders:
            print('%s | %s' % (host, note))
            for name, col in zip(('prefill', 'decode'), cols):
                print('  %-7s stock %s  Scoria %s  %s' % (name, fmt(col[0], 1) if col[0] else '-', fmt(col[1], 1),
                                                         col[2]))
        return
    for name, kind, rows in (('scoria-hero.svg', 'hero', hero), ('scoria-vs-stock.svg', 'coder', coders)):
        path = os.path.join(ROOT, 'docs', 'img', name)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(chart(kind, rows))
        print('wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
