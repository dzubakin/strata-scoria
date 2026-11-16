# `STRATA_ROUTE_TAIL_SKIP=5` against 6 on an RTX 5060 Laptop: +3.14 % at ~90K

An upstream setting: a missed expert that every token of a verify window routes at rank 5 or lower is skipped (the
box served 6). It can change the output, so a quality check came with it. A tuning result for one card, not fork
code. Served on this box since the run.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA, Linux, the platform power profile on «performance» for the
whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: the fork line on upstream v0.2.13
with the RoPE table skip.

## Reference configuration

The box's served configuration of that day: `--expert-cache auto --spec 6 --draft dflash2 --draft-conf 0.8 --kv int8
--kv-resident 32768 (the fit takes it down to 4096) --adapt-swaps 320 --adapt-decay 0.97 --float-extras 44
--prefill-head-alias --max-context 262144`; env `STRATA_FS_RING=64`, `STRATA_FS_RING_AHEAD=2`,
`STRATA_LOOKAHEAD_K=6`, `STRATA_FS_RING_INFLIGHT=2`, `STRATA_EXPERT_MASK` (256 base and 44 extras a layer),
`STRATA_FLOAT_BASE` (256 a layer), `STRATA_ROUTE_TAIL_SKIP=6`. The ROW lines of `rows.log` list the bench's own
additions to it (the logger cuts long lines).

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens; `g400a`,
  `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Row decode = all generated tokens of the row over their
  generation time; row prefill = `R1`'s read rate.
- Rows `z0a`, `z0b` and `r<round><letter>` are the reference; `r<round><arm>` sits between two reference rows of its
  round. Pair score = 0.96 × Δdecode + 0.04 × Δprefill against the mean of the two neighbours, in %.
- Null: each inner reference row of a round against its two neighbours (3 here: mean +1.57 %, sd 1.99 %). The
  interval takes the larger of the arm's own sd and the null sd, with the degrees of freedom of the sd taken.
- Round 1 ran four arms; an arm went on while its pairs stayed above 0 on the mean, up to 6 pairs. KEEP: mean ≥ +1.8 %
  and the lower bound above 0.

## Result

| arm | pair scores (%) | mean | 95 % interval | verdict |
| --- | --- | --- | --- | --- |
| `ts5` = `STRATA_ROUTE_TAIL_SKIP=5` | +5.98 +1.94 +4.27 +4.88 −1.07 +2.83 | **+3.14** | **[+0.50, +5.78]** (sd 2.51, df 5) | KEEP |
| `rt0` = a build without the RoPE table | −0.06 | −0.06 | — | prefill +10.36 %, decode −0.50 % |
| `ae2` = `--adapt-every 2` | −1.85 | −1.85 | — | DROP |
| `as480` = `--adapt-swaps 480` | −1.03 | −1.03 | — | DROP |

`ts5` decode +3.27 %, prefill −0.06 % (means). Its draft acceptance stays inside the references' range.

Reproduce: `python3 score.py rows.log`.

## Quality check

Hard tasks: 10/11 with `ts5`, 9/11 with the reference. Mixed-script words: 3.9 per 10k against 5.3. No language drift,
no CJK replies.

## Files

- `rows.log`: the chain's lines from its start specs to the last row (host paths and run labels replaced; long lines
  cut by the logger).
- `score.py`: the pair scores, the null and the interval from `rows.log`.
