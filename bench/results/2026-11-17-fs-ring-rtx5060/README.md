# The foresight ring on an RTX 5060 Laptop: not proven; the box runs 1.7 % faster without it at ~90K

The ring recipe of this box: `STRATA_FS_RING=64`, `STRATA_FS_RING_AHEAD=2`, `STRATA_LOOKAHEAD_K=6`,
`STRATA_FS_RING_INFLIGHT=2` and `--vram-reserve-mib 1095` (the reserve that holds the ring's room). The ring stages
predicted experts ahead of the layers that need them. The output does not change by design, so the run judges speed.
A tuning result for one card, not fork code. An earlier form of the box measured +5.4 / +5.5 % with the ring (two
samples, an earlier score); this run does not repeat it.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA, Linux, the platform power profile on «balanced» for both
chains. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: the fork's live line at `4628cd567` with
seven local commits of the box on top (CPU pool, sampler and serve settings, the same on both sides).

## Two rows

- `rows-rg.log` (17.11, 22:24-22:35): reference rows `rg1a`, `rg1b` = the served configuration without the ring
  recipe; arm row `rg1rg` = the served configuration with it. The sequential stop ends this row at its first pair.
- `rows-ng.log` (17.11 23:33 - 18.11 00:34): reference rows `ngNa`, `ngNb` = the served configuration with the ring
  recipe; arm rows `ngNng` = the same without it. Six pairs, the cap of the bench. Here the arm is «ring off», so the
  ring's own effect is the sign-inverted Δ.
- Without the recipe the engine keeps the default reserve of 700 MiB and prices the late allocations itself: the
  automatic expert cache gets 509 slots (642 resident) against 466 (586 resident) with the ring.
- The served configuration of that day: `--expert-cache auto --spec 6 --draft dflash2 --draft-conf 0.8 --kv int8
  --kv-resident 32768 --adapt-swaps 320 --adapt-decay 0.97 --float-extras 44 --prefill-head-alias --short-read 32
  --vram-reserve-mib 1095 --max-context 262144`; env `STRATA_FS_RING=64`, `STRATA_FS_RING_AHEAD=2`,
  `STRATA_LOOKAHEAD_K=6`, `STRATA_FS_RING_INFLIGHT=2`, `STRATA_ROUTE_TAIL_SKIP=5`, `STRATA_KV_HOST_LAZY=1`,
  `STRATA_KV_HOST_SHRINK=1`, `STRATA_EXPERT_MASK` (256 base and 44 extras a layer), `STRATA_FLOAT_BASE` (256 a
  layer). The ROW lines list the bench's own additions to it (the logger cuts long lines).

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens; `g400a`,
  `g400b`, `s400` and `s1200` reuse it, read 7 new tokens and write 400 or 1200. Row decode = all generated tokens
  over their generation time; row prefill = `R1`'s read rate.
- Pairs: ref, arm, ref in each round. Δ = arm / mean(its two neighbour refs) − 1, in %. Score = 0.96 × Δdecode +
  0.04 × Δprefill.
- The bench keeps a flag arm at a mean score of +1 % or more with the 95 % interval above 0. A round holds two
  reference rows, so there is no null of ref-to-ref pairs: the interval uses the arm's own sd.

## Result

| row | arm | metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- | --- | --- |
| `rg` | ring on | score | −1.66 | −1.66 | one pair |
| `ng` | ring off | score | +2.17 +2.26 −0.06 +3.20 +2.39 +0.40 | **+1.73** | **[+0.39, +3.06]** (sd 1.27, df 5) |
| `ng` | ring off | decode | +2.28 +2.36 −0.05 +3.32 +2.50 +0.40 | +1.80 | [+0.41, +3.19] |
| `ng` | ring off | prefill | −0.45 −0.24 −0.16 +0.37 −0.29 +0.31 | −0.08 | [−0.43, +0.28] |

Both rows point the same way: the ring costs decode on this form, and the prompt read does not change. Accepted
drafts a token stay level (0.546-0.562 for the arm against 0.529-0.577 for the refs), so the drafts do not explain
the gap. The 7-token follow-up reads do not separate: +6.5 % [−2.8, +15.8] for ring off over 6 pairs, +17.4 % for
ring on in the one `rg` pair. The package power holds: +0.09 W a pair [−0.34, +0.53] for ring off.

Reproduce: `python3 score.py rows-ng.log` (and `--metric=decode`, `--metric=prefill`, `--metric=followup`), and the
same for `rows-rg.log`.

## Why the box is faster without the ring

- Not the expert cache. Without the ring the expert misses rise: 177.3 against 116.3 a token, a hit rate of 52 %
  against 69 %. The ring does its job: about 184 copies a token, 27 % of them used.
- Not the KV window either. The server fits the start to the card (`serve/server.py` `engine_args` →
  `strata_control/vram_fit.py` `fit_start`). On CUDA it shrinks only `--kv-resident`, and the reserve counts
  against the room. With the ring's reserve of 1095 MiB the engine starts with `--kv-resident 4096`; without it,
  with 8192 (the configuration asks 32768). So the ring form streams 56 % more KV from RAM: 4.23 against 2.71 MiB a
  token. A third row splits this out: `rows-kw.log` (18.11, 01:07-01:31 and 02:10-02:35, two chains) runs the box
  without the ring recipe. The reference rows `kwa`..`kwd` and `kxa`..`kxd` start at the fitted 8192. The arm rows
  `kwk41`..`kwk43` and `kxk44`..`kxk46` start with `--kv-resident 4096` pinned. The arms stream the same extra KV:
  4.18 against 2.69 MiB a token. They lose little if any speed: score −0.47 %, [−3.04, +2.11], over 6 pairs;
  decode −0.49 %, prefill +0.01 %. The bench's own read that evens out the accepted drafts gives −0.69 %,
  [−1.80, +0.41]. Neither read reaches the 1.7 % gap.
- So the cost belongs to the ring itself. A fourth row measures it: `rows-zr.log` (18.11, 01:52-02:09) runs the ring
  recipe at 32 and 128 slots against the box without it. The arms hold the 8192 window by `user_args`; their
  reserves (774 and 1229 MiB) make room for the ring. The KV read from RAM stays level: 2.69
  against 2.68 MiB a token. The ring cuts the misses to 119 from 175 a token, yet both arms lose at the first pair:
  32 slots −2.16 %, 128 slots −5.21 % (prefill −8.12 %). The likely part: the ring copies cross the same PCIe link
  as the cache misses.

Reproduce: `python3 why.py rows-ng.log` (and `rows-rg.log`, `rows-kw.log`, `rows-zr.log`); `python3 score.py
rows-kw.log` (and `rows-zr.log`).

## Files

- `rows-rg.log`, `rows-ng.log`, `rows-kw.log`, `rows-zr.log`: each chain's lines from its start specs to the last row
  (host paths replaced; long lines cut by the logger).
- `score.py`: the pair Δ and the interval from one rows file, one metric a call.
- `why.py`: per row, the expert misses a token, the ring counters and the KV read from RAM.
