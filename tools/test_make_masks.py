"""Tests for tools/make_masks.py, without a model: synthetic routing traces and masks.

    python -m unittest tools.test_make_masks
"""
from __future__ import annotations

import io
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_masks as MM  # noqa: E402

DIMS = ["--layers", "2", "--n-expert", "16"]   # a tiny model: 2 layers of 16 experts, top-10 routing

# Layer 0 has two records. The first has real weights: expert i weighs i - 5 before the renormalisation.
# The second has zero weights, as the serve path writes them. Layer 1 has one record of ten equal weights.
TRACE = [
    (0, list(range(15, 5, -1)), [float(i - 5) for i in range(15, 5, -1)]),
    (0, list(range(10)), [0.0] * 10),
    (1, list(range(10)), [1.0] * 10),
]

# The rank of layer 0 by mass: 15 .0909, 9 .0864, 14 .0818, 8 .0773, 13 .0727, 7 .0682, 12 .0636, 6 .0591,
# 11 .0545, 0-5 .05 each, 10 .0455. The tie 0-5 puts the smaller id first.
# Expert 10 is routed as often as expert 1, but its weight is smaller, so it ranks lower.
BASE = b"0: 0 6 7 8 9 11 12 13 14 15\n1: 0 1 2 3 4 5 6 7 8 9\n"
BOOT = b"0: 0 1 2 6 7 8 9 11 12 13 14 15\n1: 0 1 2 3 4 5 6 7 8 9 10 11\n"
TABLE = (b'# float extras table "default": 2 layers, the non-base experts of each in rank order and their trace mass\n'
         b"# base base-10.mask; 3 routing records; built by tools/make_masks.py\n"
         b"0: 1 2 3 4 5 10 # mass 0.05 0.05 0.05 0.05 0.05 0.0454545\n"
         b"1: 10 11 12 13 14 15 # mass 0 0 0 0 0 0\n")


def write_trace(path, records, tail=b""):
    """`--dump-routing` records: int32 layer, int32 k, k int32 ids, k float32 weights."""
    with open(path, "wb") as f:
        for layer, ids, weights in records:
            f.write(struct.pack("<ii", layer, len(ids)))
            f.write(struct.pack("<%di" % len(ids), *ids))
            f.write(struct.pack("<%df" % len(weights), *weights))
        f.write(tail)


def run(*argv):
    with redirect_stdout(io.StringIO()):
        return MM.main([str(a) for a in argv])


class FromATrace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_trace_gives_the_expected_mask_bytes(self):
        write_trace(self.dir / "t.bin", TRACE)
        run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 10, "--extras", 2, *DIMS)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["base-10.mask", "boot-10-n2.mask", "extras-default.txt"])
        self.assertEqual((self.out / "base-10.mask").read_bytes(), BASE)
        self.assertEqual((self.out / "boot-10-n2.mask").read_bytes(), BOOT)
        self.assertEqual((self.out / "extras-default.txt").read_bytes(), TABLE)

    def test_two_traces_add_up(self):
        write_trace(self.dir / "a.bin", TRACE[:1])
        write_trace(self.dir / "b.bin", TRACE[1:])
        run(self.dir / "a.bin", self.dir / "b.bin", "--out-dir", self.out, "--base-size", 10, "--extras", 2, *DIMS)
        self.assertEqual((self.out / "boot-10-n2.mask").read_bytes(), BOOT)

    def test_several_extras_give_one_boot_mask_each(self):
        write_trace(self.dir / "t.bin", TRACE)
        run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 10, "--extras", "1,3", "--lang", "ru", *DIMS)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["base-10.mask", "boot-10-n1.mask", "boot-10-n3.mask", "extras-ru.txt"])
        self.assertEqual((self.out / "boot-10-n3.mask").read_bytes(),
                         b"0: 0 1 2 3 6 7 8 9 11 12 13 14 15\n1: 0 1 2 3 4 5 6 7 8 9 10 11 12\n")

    def test_a_truncated_last_record_is_dropped(self):
        # the engine flushes the trace as it goes, so a crashed run leaves half a record at the end
        write_trace(self.dir / "t.bin", TRACE, tail=struct.pack("<iiii", 1, 10, 15, 14))
        run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 10, "--extras", 2, *DIMS)
        self.assertEqual((self.out / "boot-10-n2.mask").read_bytes(), BOOT)

    def test_a_layer_without_records_is_an_error(self):
        write_trace(self.dir / "t.bin", TRACE[:2])
        with self.assertRaises(SystemExit) as e:
            run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 10, "--extras", 2, *DIMS)
        self.assertIn("layer 1", str(e.exception.code))
        self.assertFalse(self.out.exists())

    def test_a_layer_outside_the_model_is_an_error(self):
        write_trace(self.dir / "t.bin", TRACE + [(2, list(range(10)), [1.0] * 10)])
        with self.assertRaises(SystemExit) as e:
            run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 10, "--extras", 2, *DIMS)
        self.assertIn("layer 2", str(e.exception.code))

    def test_a_base_below_the_top_k_is_an_error(self):
        write_trace(self.dir / "t.bin", TRACE)
        with self.assertRaises(SystemExit) as e:
            run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 9, "--extras", 2, *DIMS)
        self.assertIn("--base-size 9", str(e.exception.code))
        self.assertFalse(self.out.exists())

    def test_base_and_extras_must_fit_the_layer(self):
        write_trace(self.dir / "t.bin", TRACE)
        with self.assertRaises(SystemExit):
            run(self.dir / "t.bin", "--out-dir", self.out, "--base-size", 10, "--extras", 7, *DIMS)


class FromAGivenBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.base = self.dir / "base-x.mask"
        self.base.write_bytes(b"0: 0 1 2 3 4 5 6 7 8 9\n1: 6 7 8 9 10 11 12 13 14 15\n")
        write_trace(self.dir / "t.bin", TRACE)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_base_stays_and_the_extras_come_from_the_trace(self):
        out = self.dir / "out"
        run(self.dir / "t.bin", "--out-dir", out, "--base", self.base, "--extras", 2, *DIMS)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["boot-x-n2.mask", "extras-default.txt"])
        self.assertEqual((out / "boot-x-n2.mask").read_bytes(),
                         b"0: 0 1 2 3 4 5 6 7 8 9 14 15\n1: 0 1 6 7 8 9 10 11 12 13 14 15\n")
        rows = MM.read_table(out / "extras-default.txt", 2, 16)
        self.assertEqual(rows[0][0], [15, 14, 13, 12, 11, 10])
        self.assertEqual(rows[0][1], [0.0909091, 0.0818182, 0.0727273, 0.0636364, 0.0545455, 0.0454545])
        self.assertEqual(rows[1][0], [0, 1, 2, 3, 4, 5])

    def test_a_language_table_ranks_its_head_by_the_language_traces_and_the_rest_by_the_work(self):
        weights = [9.0, 8.0] + [1.0] * 8
        write_trace(self.dir / "ja.bin", [(0, [10, 11, 0, 1, 2, 3, 4, 5, 6, 7], weights),
                                           (1, [5, 4, 6, 7, 8, 9, 10, 11, 12, 13], weights)])
        plain, out = self.dir / "plain", self.dir / "out"
        run(self.dir / "t.bin", "--out-dir", plain, "--base", self.base, "--extras", 2, *DIMS)
        run(self.dir / "t.bin", "--out-dir", out, "--base", self.base, "--extras", 2, "--lang", "japanese",
            "--lang-traces", self.dir / "ja.bin", "--lang-head", 2, *DIMS)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["boot-x-n2.mask", "extras-japanese.txt"])
        rows = MM.read_table(out / "extras-japanese.txt", 2, 16)
        self.assertEqual(rows[0][0], [10, 11, 15, 14, 13, 12])
        self.assertEqual(rows[1][0], [5, 4, 0, 1, 2, 3])
        self.assertAlmostEqual(rows[0][1][0], (0.0909091 + 9 / 25) / 3, places=5)   # the mean over 2 + 1 records
        self.assertEqual((out / "boot-x-n2.mask").read_bytes(), (plain / "boot-x-n2.mask").read_bytes(),
                         "the boot masks follow the main traces")

    def test_the_language_options_go_together_and_need_the_main_traces(self):
        write_trace(self.dir / "ja.bin", [(0, list(range(10)), [1.0] * 10), (1, list(range(10)), [1.0] * 10)])
        write_trace(self.dir / "ja-0.bin", [(0, list(range(10)), [1.0] * 10)])   # no record of layer 1
        run(self.dir / "t.bin", "--out-dir", self.dir / "ok", "--base", self.base, "--extras", 2,
            "--lang-traces", self.dir / "ja.bin", "--lang-head", 1, *DIMS)
        for extra in (["--lang-head", 2], ["--lang-traces", self.dir / "ja.bin"],
                      ["--lang-traces", self.dir / "ja.bin", "--lang-head", 0],
                      ["--lang-traces", self.dir / "ja-0.bin", "--lang-head", 2]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                run(self.dir / "t.bin", "--out-dir", self.dir / "out", "--base", self.base, "--extras", 2, *extra, *DIMS)

    def test_a_table_gives_the_same_boot_as_its_trace(self):
        first, second = self.dir / "first", self.dir / "second"
        run(self.dir / "t.bin", "--out-dir", first, "--base", self.base, "--extras", "2,5", *DIMS)
        run("--rank", first / "extras-default.txt", "--out-dir", second, "--base", self.base, "--extras", "2,5", *DIMS)
        self.assertEqual(sorted(p.name for p in second.iterdir()), ["boot-x-n2.mask", "boot-x-n5.mask"])
        for name in ("boot-x-n2.mask", "boot-x-n5.mask"):
            self.assertEqual((second / name).read_bytes(), (first / name).read_bytes())

    def test_a_table_that_ranks_a_base_expert_is_an_error(self):
        table = self.dir / "extras-en.txt"
        table.write_text("0: 9 10 11 # mass 0.3 0.2 0.1\n1: 0 1 2 # mass 0.3 0.2 0.1\n")
        with self.assertRaises(SystemExit) as e:
            run("--rank", table, "--out-dir", self.dir / "out", "--base", self.base, "--extras", 2, *DIMS)
        self.assertIn("9", str(e.exception.code))

    def test_a_table_shorter_than_the_extras_is_an_error(self):
        table = self.dir / "extras-en.txt"
        table.write_text("0: 10 11 # mass 0.3 0.2\n1: 0 1 # mass 0.3 0.2\n")
        with self.assertRaises(SystemExit):
            run("--rank", table, "--out-dir", self.dir / "out", "--base", self.base, "--extras", 3, *DIMS)

    def test_a_base_without_a_layer_is_an_error(self):
        # the engine reads a missing line as all experts: the float tier would have no slot to fill
        self.base.write_bytes(b"0: 0 1 2 3 4 5 6 7 8 9\n")
        with self.assertRaises(SystemExit) as e:
            run(self.dir / "t.bin", "--out-dir", self.dir / "out", "--base", self.base, "--extras", 2, *DIMS)
        self.assertIn("layer 1", str(e.exception.code))

    def test_a_rank_needs_a_base(self):
        with self.assertRaises(SystemExit):
            run("--rank", self.dir / "t.txt", "--out-dir", self.dir / "out", "--extras", 2, *DIMS)


class MaskFormat(unittest.TestCase):
    """The reader keeps the engine's rules (expert_mask_parse in src/kernels/cuda/route_prior.cu)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.mask"

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, text):
        self.path.write_bytes(text)
        return MM.read_mask(self.path, 2, 16)

    def test_commas_comments_and_crlf(self):
        rows = self.read(b"# a comment\r\n0: 1,2 3, 4 5 6 7 8 9 10 # tail\r\n\r\n  \t\n1:0 1 2 3 4 5 6 7 8 9\n")
        self.assertEqual(rows, {0: list(range(1, 11)), 1: list(range(10))})

    def test_a_written_mask_reads_back_to_the_same_bytes(self):
        self.path.write_bytes(BOOT)
        again = Path(self.tmp.name) / "again.mask"
        MM.write_mask(again, MM.read_mask(self.path, 2, 16))
        self.assertEqual(again.read_bytes(), BOOT)

    def test_fewer_than_ten_experts_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.read(b"0: 1 2 3 4 5 6 7 8 9\n")

    def test_an_expert_outside_the_layer_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.read(b"0: 1 2 3 4 5 6 7 8 9 16\n")

    def test_a_token_that_is_not_an_id_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.read(b"0: 1 2 3 4 5 6 7 8 9 1x\n")

    def test_a_line_without_a_colon_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.read(b"0 1 2 3 4 5 6 7 8 9 10\n")


if __name__ == "__main__":
    unittest.main()
