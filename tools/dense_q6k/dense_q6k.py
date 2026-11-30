#!/usr/bin/env python3
"""dense_q6k.py SRC DST Q8TO6 [--dry]: turn the Q8_0 dense projections of a GGUF shard copy into Q6_K in place.

This builds the laptop form's model file from the public Unsloth UD-IQ2_XS GGUF (FORK.md, «Reproduce the served
forms»). Only shard 2 of 3 holds such tensors.

DST is a byte copy of SRC. For each tensor whose name ends in .attn_qkv.weight, .ssm_out.weight,
.ffn_gate_shexp.weight or .ffn_up_shexp.weight, has type Q8_0 and a row length divisible by 256, Q8TO6 writes the
Q6_K blocks at the tensor's data offset in DST, then this script sets the tensor's type to Q6_K (14) in DST's
header. Offsets and the file size stay: the Q6_K data is shorter than the Q8_0 data it replaces, the tail of that
range is left unread. So every other tensor (the experts, which the pack's native_experts.txt addresses by absolute
offset) stays where it was, and a pack prepared from the plain file serves the converted one. A row length not
divisible by 256 (ffn_down_shexp, 640) keeps Q8_0. On the UD-IQ2_XS shard 2 that is 168 tensors, 1771.4 MB of Q8_0
into 1367.7 MB of Q6_K.

Q8TO6 is q8to6.c next to this script, built against the ggml library of an engine build:

    gcc -O2 -o q8to6 tools/dense_q6k/q8to6.c <build-dir>/ggml/src/libggml-base.a -lstdc++ -lm -lpthread

The rounding is ggml's reference Q6_K quantizer with no importance matrix, so the result is the same bytes on any
host. --dry lists the tensors it would convert and changes nothing.
"""
import os
import struct
import subprocess
import sys

SUFFIXES = (".attn_qkv.weight", ".ssm_out.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight")
SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def header(path):
    """The tensor directory: (name, dims, type, type_pos, offset), and the data section start."""
    out = []
    with open(path, 'rb') as f:
        def rd(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))

        def rs():
            (n,) = rd('Q')
            return f.read(n).decode('utf-8', 'replace')

        def rv(t):
            if t == 8:
                return rs()
            if t == 9:
                (et,) = rd('I')
                (n,) = rd('Q')
                if et == 8:
                    for _ in range(n):
                        rs()
                    return None
                f.read(n * struct.calcsize('<' + SZ[et]))
                return None
            return rd(SZ[t])[0]

        assert f.read(4) == b'GGUF'
        rd('I')
        (nt,) = rd('Q')
        (nkv,) = rd('Q')
        align = 32
        for _ in range(nkv):
            k = rs()
            (t,) = rd('I')
            v = rv(t)
            if k == 'general.alignment':
                align = v
        for _ in range(nt):
            name = rs()
            (nd,) = rd('I')
            dims = rd('Q' * nd)
            pos = f.tell()
            (ty,) = rd('I')
            (off,) = rd('Q')
            out.append((name, dims, ty, pos, off))
        start = (f.tell() + align - 1) // align * align
    return out, start


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    dry = '--dry' in sys.argv
    src, dst, tool = args
    assert os.path.getsize(src) == os.path.getsize(dst), 'DST is not a copy of SRC (size)'
    tensors, start = header(src)
    dtensors, dstart = header(dst)
    assert dstart == start and [(t[0], t[4]) for t in dtensors] == [(t[0], t[4]) for t in tensors], 'DST directory differs'
    picked, kept = [], []
    for name, dims, ty, pos, off in tensors:
        if not name.endswith(SUFFIXES):
            continue
        if ty != 8 or dims[0] % 256:
            kept.append((name, ty, dims))
            continue
        picked.append((name, dims, ty, pos, off))
    if dry:
        print('kept: %d (%s)' % (len(kept), ', '.join(sorted({k[0].split('.', 2)[2] for k in kept}))))
    q8 = q6 = 0
    with open(dst, 'r+b') as w:
        for name, dims, ty, pos, off in picked:
            n = 1
            for d in dims:
                n *= d
            if dry:
                print('would convert %s %s' % (name, list(dims)))
                continue
            dtype = dtensors[[t[0] for t in dtensors].index(name)][2]
            if dtype == 14:
                print('%s already Q6_K in DST: skipped' % name)
                continue
            r = subprocess.run([tool, src, dst, str(start + off), str(n), str(dims[0])], capture_output=True, text=True)
            if r.returncode:
                sys.exit('%s: %s%s' % (name, r.stdout, r.stderr))
            w.seek(pos)
            w.write(struct.pack('<I', 14))
            w.flush()
            os.fsync(w.fileno())
            print('%s %s %s' % (name, list(dims), r.stdout.strip()), flush=True)
            q8 += n // 32 * 34
            q6 += n // 256 * 210
    if not dry:
        after, _ = header(dst)
        types = {t[0]: t[2] for t in after}
        bad = [p[0] for p in picked if types[p[0]] != 14]
        moved = [a[0] for a, b in zip(after, tensors) if a[4] != b[4] or a[0] != b[0]]
        print('DONE converted %d, Q8_0 %.1f MB -> Q6_K %.1f MB, not Q6_K after: %d, moved: %d' %
              (len(picked), q8 / 1e6, q6 / 1e6, len(bad), len(moved)))


if __name__ == '__main__':
    main()
