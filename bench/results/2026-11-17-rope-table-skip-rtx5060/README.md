# No RoPE table on an RTX 5060 Laptop: prompt reads +8.67 % at ~90K

Fork code (`28f7b675b`): the native rope and the native indexer compute the angles themselves. So the engine
builds no RoPE table. The table held 64 MiB of VRAM; the expert cache takes it. The output does not change
by design, so the run judges the prompt read rate and checks that decode is no worse. Served on this box.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA, Linux, the platform power profile on «balanced» for the
whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: the fork's live line at `4628cd567`
with seven local commits of the box on top (CPU pool, sampler and serve settings, the same on both sides).

## Reference and arm

- Reference rows (`rpa` .. `rpd`): the engine built from the same tree with `28f7b675b` reverted. The table is back:
  436 expert cache slots.
- Arm rows (`rpsk1` .. `rpsk3`): the served engine, without the table: 466 slots.
- Both run the box's served configuration of that day: `--expert-cache auto --spec 6 --draft dflash2 --draft-conf 0.8
  --kv int8 --kv-resident 32768 --adapt-swaps 320 --adapt-decay 0.97 --float-extras 44 --prefill-head-alias
  --short-read 32 --vram-reserve-mib 1095 --max-context 262144`; env `STRATA_FS_RING=64`, `STRATA_FS_RING_AHEAD=2`,
  `STRATA_LOOKAHEAD_K=6`, `STRATA_FS_RING_INFLIGHT=2`, `STRATA_ROUTE_TAIL_SKIP=5`, `STRATA_KV_HOST_LAZY=1`,
  `STRATA_KV_HOST_SHRINK=1`, `STRATA_EXPERT_MASK` (256 base and 44 extras a layer), `STRATA_FLOAT_BASE` (256 a layer).
  The ROW lines of `rows.log` list the bench's own additions to it (the logger cuts long lines).

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens; `g400a`,
  `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Row prefill = `R1`'s read rate; row decode = all
  generated tokens of the row over their generation time.
- Three fixed pairs: ref, arm, ref, arm, ref, arm, ref. Δ = arm / mean(its two neighbour refs) − 1, in %.
- Null: the two inner reference rows against their neighbours. The interval takes the larger of the arm's own sd and
  the null sd, with the degrees of freedom of the sd taken.

## Result

| metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| prefill (`R1` read rate) | +8.21 +8.80 +9.00 | **+8.67** | **[+4.11, +13.23]** (null sd 0.62, df 1) |
| decode (all five answers) | +2.33 +1.01 +0.35 | +1.23 | the null of decode is wide (sd 3.39, df 1) |

Prefill 1081.6 / 1083.8 / 1085.2 tok/s against 992.9 .. 999.8 tok/s for the reference rows. Decode is no worse. Draft
acceptance stays inside the references' range (0.543 .. 0.562 accepted drafts a token). The package power holds:
+0.25 W a pair.

Reproduce: `python3 score.py rows.log --metric=prefill` (and `--metric=decode`).

## Files

- `rows.log`: the chain's lines from its start specs to the last row (host paths replaced; long lines cut by the
  logger).
- `score.py`: the pair Δ, the null and the interval from `rows.log`, one metric a call.
