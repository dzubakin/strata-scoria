# `STRATA_ROUTE_TAIL_SKIP=5` against 7 on gfx1101: +5.13 % at ~90K

An upstream setting: a missed expert that every token of a verify window routes at rank 5 or lower is skipped (the box
served 7). It changes which experts a window reads, so it can change the output: a quality check came before any
switch. A tuning result for one card, not fork code.

Box and model: as in [2026-11-16-fuse-convab-gfx1101](../2026-11-16-fuse-convab-gfx1101/README.md). The reference is
that run's served configuration plus `STRATA_FUSE_CONVAB=1` (kept there), with `STRATA_ROUTE_TAIL_SKIP=7`.

## Method

The rows, the pair score, the null, the interval and the sequential stop are those of the fuse-convab run (its README,
«Method»). The chain opens with a warm-up row `wu`: the first row after an engine start reads the prompt at about half
speed, so it is not judged. A second arm `rt0` ran in the same chain: a build without the RoPE table, judged by its
prefill only (three fixed pairs).

## Result

Null: 6 reference triplets, sd 1.60 %.

| arm | pair scores (%) | mean | 95 % interval | decode | prefill | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `ts5` | +5.1 +3.0 +3.6 +8.9 | **+5.13** | **[+0.90, +9.36]** | +5.35 [+0.94, +9.76] | −0.11 [−0.31, +0.09] | KEEP |
| `rt0` | +1.8 −0.9 −2.0 | −0.36 | [−5.31, +4.58] | −0.38 | +0.12 [−0.46, +0.70] | no prefill gain on HIP |

Reproduce: `python3 score.py rows.log tail-skip --parts`.

## Quality check

41 hard tasks, greedy, the served form against `ts5`. The first pass lost four tasks on `ts5`. Their rerun (4 rounds a
form) and a second rerun (one task ×8, nine tasks the first pass did not reach ×1) gave 30/33 rows solved on both
forms: the misses do not exceed the served form's own. Verdict: holds.

## Files

- `rows.log`: the chain's lines, START to END (host paths and run labels replaced).
- `score.py`: the pair scores, the null and the verdicts from `rows.log`.
