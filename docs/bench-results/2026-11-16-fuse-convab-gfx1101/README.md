# `STRATA_FUSE_CONVAB=1` on gfx1101: +4.44 % at ~90K

An upstream switch, off by default on gfx1101: the GDN conv and the a/b projections run in one launch. This is a
tuning result for one card, not fork code. Kept and served on this box since the run.

Box: Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, Ryzen 5 5600X, 32 GB RAM, NVMe SSD, Linux. Model:
Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: the fork line on upstream v0.2.13.

## Reference configuration

The box's served configuration of that day: `--expert-cache auto --prefill auto --spec 5 --draft dflash2 --kv int8
--kv-resident 32768 --vram-reserve-mib 833 --pcie-frac 0.75 --adapt-swaps 320 --adapt-decay 0.97 --float-extras 55
--max-context 262144`; env `STRATA_FS_RING=64`, `STRATA_FS_RING_AHEAD=2`, `STRATA_EXPERT_MASK` (a boot mask of 256
base and 55 extras a layer), `STRATA_FLOAT_BASE` (256 a layer), `STRATA_FLOAT_BURST=0.06,4,32,2,16`,
`STRATA_FLOAT_BURST_GUARD=1`, `STRATA_EOS_MIN=0.9,8`, `STRATA_ROUTE_TAIL_SKIP=7`, `STRATA_KV_HOST_LAZY=1` and the
HIP kernel switches. Each arm adds one setting to it.

## Method

- A row is a fresh engine and one 89,542-token prompt with three answers of 400 tokens. Answer 1 reads the prompt;
  answers 2 and 3 reuse it. Row decode = the mean of the three decode rates; row prefill = answer 1's read rate.
- Each arm row sits between two reference rows (`rf90-NN`). Pair score = 0.96 × Δdecode + 0.04 × Δprefill against the
  mean of the two neighbours, in %.
- Null: each inner reference row against its two neighbour references (8 here, sd 2.40 %). The interval uses the
  larger of the arm's own sd and the null sd, t at 97.5 % with n − 1 degrees of freedom.
- Sequential stop: after each round an arm gets one more pair while its first pair and its mean are above 0 and the
  upper bound reaches +1.8 %, up to 6 pairs. KEEP: mean ≥ +1.8 % and the lower bound above 0.
- Three arms of one family ran together: `fh` = `STRATA_FUSE_HITS=1`, `qh` = `STRATA_QFUSE_HC=1`, `cv` =
  `STRATA_FUSE_CONVAB=1`, `all` = the three.

## Result

| arm | pair scores (%) | mean | 95 % interval | decode | prefill | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `cv` | +5.4 +4.9 +4.7 +2.7 | **+4.44** | **[+0.61, +8.26]** | +4.62 | −0.02 | KEEP |
| `qh` | +3.0 −1.9 −3.7 | −0.85 | [−9.49, +7.79] | −0.88 | −0.15 | DROP |
| `fh` | −3.2 | −3.21 | — | −3.33 | −0.28 | DROP |
| `all` | −2.2 | −2.24 | — | −2.33 | −0.08 | DROP |

Reproduce: `python3 score.py rows.log fuse-convab --parts`.

## Quality check before serving it

The same box, the served configuration against it plus `cv`, greedy:

- 41 hard tasks: 38/41 on both forms. `cv` lost one task and won another; both solved 4 of 4 times on both forms in a
  rerun of 4 rounds.
- Mixed-script words in Russian replies: 0.0 per 10k with `cv`, 4.1 per 10k without. Russian requests answered in
  Russian: 15/15 on both. No drift into Chinese, no CJK replies.
- RSS peak and available RAM: the same on both forms.

## Files

- `rows.log`: the chain's lines, START to END: per row the start, the three answers, the ROW line, the I/O line.
  Host paths and run labels are replaced by `strata`, `serve/server.py` or `<path>`.
- `score.py`: the pair scores, the null and the verdicts from `rows.log`.

The chain driver starts the box's system service and is not part of this record.
