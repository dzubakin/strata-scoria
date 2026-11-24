"""tools/make_masks.py - the expert masks of the float tier and its language table, built from routing traces.

The float tier (FORK.md) reads three files of one format, the mask format of src/kernels/cuda/route_prior.cu: one
line a layer, `<layer>: <id> <id> ...`.  This tool writes them into `--out-dir`:

- `base-<B>.mask` (STRATA_FLOAT_BASE): the first B experts of each layer's rank.  These experts never leave.
- `extras-<lang>.txt` (STRATA_FLOAT_TABLES=<lang>:<file>): every non-base expert of each layer in rank order, with
  `# mass <m> ...`, the trace mass of each.  A request's `extras=<lang>` aims the extras at this table.  The server
  tags a request by the client's declared language ("Always respond in Japanese." -> `japanese`), and a request
  with none as `default`: the default `--lang`.
- `boot-<B>-n<N>.mask` (STRATA_EXPERT_MASK): the base plus the first N experts of the table.  Start the engine with
  `--float-extras N`, the same N.  `--extras 37,55` writes one boot mask for each N.

The rank: the larger trace mass first, and the smaller id first on a tie.  The trace mass of an expert is its mean
routing weight a token.  Each record's k weights are renormalised to sum to 1, so a layer sums to 1 over its
experts.  The serve path writes zero weights (its fused kernel does not surface them); such a record counts each of
its k experts at 1/k, so the rank becomes a rank by routed frequency.

Record the traces with a one-shot engine run of a typical prompt, `--dump-routing FILE`, see tools/make_profile.py.
Record them without STRATA_EXPERT_MASK: a masked run routes only to the masked experts, and its trace cannot rank
the others.

`--base FILE` keeps a base you already have (for example, the expert set of a pruned pack): the traces then pick
only the table and the extras, and the boot masks are named after the base, `base-<tag>.mask` -> `boot-<tag>-n<N>`.
`--rank TABLE` takes the extras from a table you already have instead of traces; it needs `--base`.

A table for a language you write in: `--lang-traces` are the traces of requests in that language, and the table
ranks the first `--lang-head` experts of each layer by them, then the rest by the main traces.  A tab that answers
in Japanese still thinks and calls tools in English, so its table keeps the work experts after the head.  The mass
of an expert is then its mean over both trace sets.

    python tools/make_masks.py TRACE [TRACE ...] --out-dir DIR --extras 55 [--base-size 256]
    python tools/make_masks.py TRACE [TRACE ...] --base base-256.mask --out-dir DIR --extras 44 --lang japanese \
        --lang-traces JA_TRACE [JA_TRACE ...] --lang-head 22
    python tools/make_masks.py TRACE [TRACE ...] --out-dir DIR --extras 55 --base base-sc256.mask
    python tools/make_masks.py --rank extras-en.txt --base base-256.mask --out-dir DIR --extras 37,55

Each written file is read back with the engine's rules and compared, or the tool exits non-zero.
"""
from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

N_LAYER, N_EXPERT = 48, 512
TOP_K = 10         # route_prior.cu refuses a mask line with fewer experts than its top-10
MAX_K = 64
INT = re.compile(r"[+-]?[0-9]+")


def fail(message):
    raise SystemExit(f"make_masks: {message}")


def layers_text(layers):
    return ("layer " if len(layers) == 1 else "layers ") + ", ".join(str(la) for la in layers)


def read_trace(path, sums, records, n_layer=N_LAYER, n_expert=N_EXPERT):
    """Adds one `--dump-routing` file to `sums[layer][expert]` and `records[layer]`; returns a note or None.

    Record = int32 layer, int32 k, k int32 ids, k float32 weights.  A half record at the end (a crashed run) is
    dropped: the engine flushes the trace as it goes."""
    blob = Path(path).read_bytes()
    off = 0
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        if not 0 <= layer < n_layer:
            fail(f"{path}: byte {off}: layer {layer} is outside 0..{n_layer - 1}")
        if not 0 < k <= MAX_K:
            fail(f"{path}: byte {off}: k {k} is outside 1..{MAX_K}")
        end = off + 8 + 8 * k
        if end > len(blob):
            break
        ids = struct.unpack_from("<%di" % k, blob, off + 8)
        weights = struct.unpack_from("<%df" % k, blob, off + 8 + 4 * k)
        total = sum(weights)
        for e, w in zip(ids, weights):
            if not 0 <= e < n_expert:
                fail(f"{path}: byte {off}: expert {e} is outside 0..{n_expert - 1}")
            sums[layer][e] += w / total if total > 0 else 1.0 / k
        records[layer] += 1
        off = end
    if off < len(blob):
        return f"{path}: the last {len(blob) - off} bytes are half a record (a crashed run): dropped"
    return None


def rank(mass_row):
    return sorted(range(len(mass_row)), key=lambda e: (-mass_row[e], e))


def parse_line(path, no, body, n_layer, n_expert):
    """`<layer>: <id> <id> ...` -> (layer, ids in file order); commas count as spaces."""
    at = f"{path}:{no}: "
    head, colon, rest = body.replace(",", " ").partition(":")
    head = head.strip()
    if not colon or not INT.fullmatch(head) or not 0 <= int(head) < n_layer:
        fail(at + f"not `<layer>: <id> <id> ...` with a layer in 0..{n_layer - 1}")
    ids = []
    for w in rest.split():
        if not INT.fullmatch(w):
            fail(at + f"{w!r} is not an expert id")
        if not 0 <= int(w) < n_expert:
            fail(at + f"expert {w} is outside 0..{n_expert - 1}")
        ids.append(int(w))
    return int(head), ids


def read_mask(path, n_layer=N_LAYER, n_expert=N_EXPERT):
    """{layer: sorted ids}, by the rules of expert_mask_parse; a layer without a line is absent."""
    rows = {}
    for no, line in enumerate(Path(path).read_bytes().decode("utf-8").split("\n"), 1):
        body = line.split("#", 1)[0]
        if not body.replace(",", " ").strip():
            continue
        layer, ids = parse_line(path, no, body, n_layer, n_expert)
        if layer in rows:
            fail(f"{path}:{no}: a second line of layer {layer}")
        if len(set(ids)) < TOP_K:
            fail(f"{path}:{no}: fewer than {TOP_K} experts for a top-{TOP_K}")
        rows[layer] = sorted(set(ids))
    return rows


def read_table(path, n_layer=N_LAYER, n_expert=N_EXPERT):
    """{layer: (ids in rank order, masses)}, by the rules of the engine's load_tables."""
    rows = {}
    for no, line in enumerate(Path(path).read_bytes().decode("utf-8").split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        body, _, comment = line.partition("#")
        layer, ids = parse_line(path, no, body, n_layer, n_expert)
        if layer in rows:
            fail(f"{path}:{no}: a second line of layer {layer}")
        if len(set(ids)) != len(ids):
            fail(f"{path}:{no}: an expert is listed twice")
        words = comment.split()
        try:
            masses = [float(w) for w in words[1:]]
        except ValueError:
            masses = []
        if words[:1] != ["mass"] or len(masses) != len(ids):
            fail(f"{path}:{no}: `# mass` does not give one mass for each id")
        rows[layer] = (ids, masses)
    return rows


def write_mask(path, rows):
    Path(path).write_bytes("".join(f"{la}: {' '.join(str(e) for e in sorted(rows[la]))}\n"
                                   for la in sorted(rows)).encode())


def write_table(path, lang, rows, base_name, n_records):
    lines = [f'# float extras table "{lang}": {len(rows)} layers, the non-base experts of each in rank order and '
             f"their trace mass\n",
             f"# base {base_name}; {n_records} routing records; built by tools/make_masks.py\n"]
    for la in sorted(rows):
        ids, masses = rows[la]
        lines.append(f"{la}: {' '.join(str(e) for e in ids)} # mass {' '.join('%.6g' % m for m in masses)}\n")
    Path(path).write_bytes("".join(lines).encode())


def parse_extras(text):
    words = [w.strip() for w in text.split(",") if w.strip()]
    if not words or not all(INT.fullmatch(w) and int(w) >= 1 for w in words):
        fail(f"--extras {text!r}: give one or more counts of 1 or more, comma-separated")
    return sorted({int(w) for w in words})


def span(rows):
    sizes = sorted(len(ids) for ids in rows.values())
    return f"{sizes[0]}" if sizes[0] == sizes[-1] else f"{sizes[0]}-{sizes[-1]}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="routing traces from --dump-routing")
    ap.add_argument("--out-dir", required=True, help="the directory for the masks and the table")
    ap.add_argument("--extras", required=True, help="N[,N...]: the --float-extras values, one boot mask each")
    ap.add_argument("--base-size", type=int, help="experts a layer in the base the traces pick (default 256)")
    ap.add_argument("--base", help="a base mask you have: the traces or --rank pick only the extras")
    ap.add_argument("--rank", help="a table (extras-<lang>.txt) to take the extras from, instead of traces")
    ap.add_argument("--lang", default="default", help="the <lang> of the table, as STRATA_FLOAT_TABLES names it (default)")
    ap.add_argument("--lang-traces", nargs="+", help="traces of requests in the table's language")
    ap.add_argument("--lang-head", type=int, help="experts a layer the --lang-traces rank first")
    ap.add_argument("--layers", type=int, default=N_LAYER, help=f"layers of the model (default {N_LAYER})")
    ap.add_argument("--n-expert", type=int, default=N_EXPERT, help=f"experts a layer (default {N_EXPERT})")
    a = ap.parse_args(argv)

    n_layer, n_expert = a.layers, a.n_expert
    extras = parse_extras(a.extras)
    if a.rank and a.traces:
        fail("give traces or --rank, not both")
    if not a.rank and not a.traces:
        fail("give the --dump-routing traces, or --rank with --base")
    if a.rank and not a.base:
        fail("--rank needs --base: a table lists the experts outside one base")
    if a.base and a.base_size is not None:
        fail("give --base or --base-size, not both")
    if (a.lang_traces is None) != (a.lang_head is None):
        fail("give --lang-traces and --lang-head together")
    if a.lang_traces and a.rank:
        fail("--lang-traces needs the main traces, not --rank")
    if a.lang_head is not None and a.lang_head < 1:
        fail(f"--lang-head {a.lang_head}: give 1 or more")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.lang):
        fail(f"--lang {a.lang!r}: letters, digits, '_' and '-' only")

    if a.base:
        base = read_mask(a.base, n_layer, n_expert)
        missing = [la for la in range(n_layer) if la not in base]
        if missing:
            fail(f"{a.base}: no line for {layers_text(missing)}; the engine keeps every expert of such a layer, "
                 f"so the float tier has no slot there")
        tag = re.sub(r"^base-", "", Path(a.base).stem)
        base_name = Path(a.base).name
        sizes = {la: len(ids) for la, ids in base.items()}
    else:
        size = 256 if a.base_size is None else a.base_size
        if size < TOP_K:
            fail(f"--base-size {size}: the engine needs at least {TOP_K} experts a layer")
        tag, base_name = str(size), f"base-{size}.mask"
        sizes = {la: size for la in range(n_layer)}
    for la in range(n_layer):
        if sizes[la] + extras[-1] > n_expert:
            fail(f"layer {la}: {sizes[la]} base experts and {extras[-1]} extras exceed the {n_expert} experts "
                 f"of a layer")

    mass, notes, n_records = None, [], 0
    if a.rank:
        table = read_table(a.rank, n_layer, n_expert)
        order = {}
        for la in range(n_layer):
            if la not in table:
                fail(f"{a.rank}: no line for layer {la}")
            ids = table[la][0]
            inside = [e for e in ids if e in set(base[la])]
            if inside:
                fail(f"{a.rank}: layer {la}: expert {inside[0]} is in the base")
            if len(ids) < extras[-1]:
                fail(f"{a.rank}: layer {la} ranks {len(ids)} experts, fewer than {extras[-1]} extras")
            order[la] = ids
    else:
        sums, records = [[0.0] * n_expert for _ in range(n_layer)], [0] * n_layer
        for t in a.traces:
            note = read_trace(t, sums, records, n_layer, n_expert)
            if note:
                notes.append(note)
        missing = [la for la in range(n_layer) if records[la] == 0]
        if missing:
            fail(f"the traces have no record of {layers_text(missing)}")
        n_records = sum(records)
        mass = [[s / records[la] for s in sums[la]] for la in range(n_layer)]
        ranks = [rank(mass[la]) for la in range(n_layer)]
        if not a.base:
            base = {la: sorted(ranks[la][:sizes[la]]) for la in range(n_layer)}
        order = {la: [e for e in ranks[la] if e not in set(base[la])] for la in range(n_layer)}

    table_order, table_mass = order, mass
    if a.lang_traces:
        lsums, lrecords = [[0.0] * n_expert for _ in range(n_layer)], [0] * n_layer
        for t in a.lang_traces:
            note = read_trace(t, lsums, lrecords, n_layer, n_expert)
            if note:
                notes.append(note)
        missing = [la for la in range(n_layer) if lrecords[la] == 0]
        if missing:
            fail(f"the --lang-traces have no record of {layers_text(missing)}")
        n_records += sum(lrecords)
        table_mass = [[(sums[la][e] + lsums[la][e]) / (records[la] + lrecords[la]) for e in range(n_expert)]
                      for la in range(n_layer)]
        table_order = {}
        for la in range(n_layer):
            head = [e for e in rank(lsums[la]) if e not in set(base[la])][:a.lang_head]
            table_order[la] = head + [e for e in order[la] if e not in set(head)]

    out = Path(a.out_dir)
    files = []
    if not a.base:
        files.append((out / base_name, base))
    if not a.rank:
        files.append((out / f"extras-{a.lang}.txt", {la: (table_order[la], [table_mass[la][e] for e in table_order[la]])
                                                    for la in range(n_layer)}))
    for n in extras:
        files.append((out / f"boot-{tag}-n{n}.mask",
                      {la: sorted(set(base[la]) | set(order[la][:n])) for la in range(n_layer)}))

    out.mkdir(parents=True, exist_ok=True)
    for note in notes:
        print(note)
    for path, rows in files:
        if path.suffix == ".txt":
            write_table(path, a.lang, rows, base_name, n_records)
            back = {la: ids for la, (ids, _) in read_table(path, n_layer, n_expert).items()}
            if back != {la: ids for la, (ids, _) in rows.items()}:
                fail(f"{path} did not survive the round trip")
            print(f"{path}: {span({la: ids for la, (ids, _) in rows.items()})} non-base experts a layer in rank order")
            continue
        write_mask(path, rows)
        if read_mask(path, n_layer, n_expert) != rows:
            fail(f"{path} did not survive the round trip")
        kept = ""
        if mass is not None:
            share = [sum(mass[la][e] for e in rows[la]) for la in range(n_layer)]
            low = min(range(n_layer), key=lambda la: share[la])
            kept = (f", trace mass kept {sum(share) / n_layer:.4f} a layer (the lowest {share[low]:.4f}, "
                    f"layer {low})")
        print(f"{path}: {span(rows)} experts a layer{kept}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
