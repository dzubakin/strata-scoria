# `--short-read 32` on an RTX 5060 Laptop: a follow-up read of 7 tokens takes 87 ms instead of 520 ms at ~90K

An upstream setting: a follow-up request with at most 32 fresh tokens reads them through the decode windows. The
batched prompt path is skipped. With `--prefill-head-alias`, such a read also keeps the output head loaded. The
output does not change by design, so the run judges the read time of the follow-up requests. A tuning result for
one card, not fork code. Served on this box.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA, Linux, the platform power profile on «balanced» for the
whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: the fork's live line at `4628cd567`
with seven local commits of the box on top (CPU pool, sampler and serve settings, the same on both sides).

## Reference and arm

- Reference rows (`sra` .. `srd`): the box's served configuration with `--short-read 0`.
- Arm rows (`srs321` .. `srs323`): the served configuration as it is, `--short-read 32`.
- The served configuration of that day: `--expert-cache auto --spec 6 --draft dflash2 --draft-conf 0.8 --kv int8
  --kv-resident 32768 --adapt-swaps 320 --adapt-decay 0.97 --float-extras 44 --prefill-head-alias --vram-reserve-mib
  1095 --max-context 262144`; env `STRATA_FS_RING=64`, `STRATA_FS_RING_AHEAD=2`, `STRATA_LOOKAHEAD_K=6`,
  `STRATA_FS_RING_INFLIGHT=2`, `STRATA_ROUTE_TAIL_SKIP=5`, `STRATA_KV_HOST_LAZY=1`, `STRATA_KV_HOST_SHRINK=1`,
  `STRATA_EXPERT_MASK` (256 base and 44 extras a layer), `STRATA_FLOAT_BASE` (256 a layer). The ROW lines of
  `rows.log` list the bench's own additions to it (the logger cuts long lines).

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens; `g400a`,
  `g400b`, `s400` and `s1200` reuse it, read 7 new tokens and write 400 or 1200. Row follow-up = the mean read time of
  these four requests.
- Three fixed pairs: ref, arm, ref, arm, ref, arm, ref. Δ = arm / mean(its two neighbour refs) − 1, in %.
- Null: the two inner reference rows against their neighbours. The interval takes the larger of the arm's own sd and
  the null sd, with the degrees of freedom of the sd taken.

## Result

| metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| follow-up read time | −83.11 −83.00 −83.78 | **−83.30** | **[−161.83, −4.77]** (null sd 10.70, df 1) |
| decode (all five answers) | −0.99 −3.98 +1.20 | −1.26 | [−7.71, +5.20] (sd 2.60, df 2) |

Every follow-up read of an arm row took 83-97 ms (12 reads); every one of a reference row took 491-635 ms (16 reads).
Row means: 86, 89 and 86 ms against 501-550 ms. The wide interval comes from the reference rows' own spread (a null
of two pairs), not from the arm. Prompt reads are the same (±0.2 %). Decode stays inside the noise: the low pair
(−3.98) has fewer accepted drafts a token (0.529 against 0.559/0.556). The package power holds: −0.03 W a pair.

Reproduce: `python3 score.py rows.log --metric=followup` (and `--metric=decode`).

## Files

- `rows.log`: the chain's lines from its start specs to the last row (host paths replaced; long lines cut by the
  logger).
- `score.py`: the pair Δ, the null and the interval from `rows.log`, one metric a call.
