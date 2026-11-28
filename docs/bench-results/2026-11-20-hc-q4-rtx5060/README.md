# `STRATA_HC_Q4` on an RTX 5060 Laptop: decode +3.09 % at ~90K, a lossy switch

Fork code (`44b142b0e`): `STRATA_HC_Q4=1` reads the layers' hyper-connection down / up rows as Q4_0. The engine
requantizes them from the GGUF's Q8_0 bytes at load. It changes sampled text, so the run judges speed and leaves
the quality decision to the gate. Served on this box.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, the platform power profile on «balanced» for the
whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: `44b142b0e` plus the bench parity
fix on top (same build on both sides, checked in `/proc`).

## Reference and arm

- Reference rows (`hqx1a`/`hqx1b` … `hqx6a`/`hqx6b`): the box's served configuration as it is.
- Arm rows (`hqx1hq4` … `hqx6hq4`): the served configuration plus `STRATA_HC_Q4=1`, one key a side.
- Both run serve-newform.json (the `SERVE` line of `rows.log`); the ROW lines of `rows.log` list the bench's own
  additions to it (the logger cuts long lines).
- A build control ran apart from the flag: old build against new, two pairs. It read +1.20 % on decode, inside
  the day's A/A (1.9 %). The rebuild does not move the verdict.

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens;
  `g400a`, `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Row decode = all generated tokens of the
  row over their generation time; row prefill = `R1`'s read rate.
- Six fixed pairs, one a round: ref, arm, ref. Δ = arm / mean(its two neighbour refs) − 1, in %.
- Null: none (two reference rows a round). The interval takes the arm's own sd with the degrees of freedom of the
  sd taken; t at 97.5 %.
- The arm is lossy. It keeps on the decode centre: over the +1.8 % bar of its class, with the lower bound above 0.

## Result

| metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| decode (all five answers) | +2.42 +0.58 +1.52 +1.43 +5.29 +7.27 | **+3.09** | **[+0.34, +5.83]** (sd 2.62, df 5) |
| prefill (`R1` read rate) | +1.10 +0.83 +1.30 +2.07 +1.17 +0.38 | +1.14 | [+0.55, +1.73] (sd 0.56, df 5) |

The bench's stop pooled reading of the same pairs: decode +3.01 % [+0.39, +5.63]. The two largest pairs carry the
mean: without the last pair the centre reads +2.21 % and the interval [+0.05, +4.38]; the dropped reference row ran
slow (134.7 engine ms a token against 115-121 in the others). Both readings clear the bar with the lower bound
above 0.

Reproduce: `python3 score.py rows.log --metric=decode` (and `--metric=prefill`).

## What else the run measured

- Resident expert-cache slots: 1286 against 1519 with the key (+233). The down / up rows shrink by 0.33 GiB, the
  engine says («… as Q4_0»). VRAM max: 7712 against 7710 MiB.
- Engine CPU time: −3.7 % [−6.9, −0.5] over the six pairs, every pair below 0. Expert-cache misses: tokens
  −8.6 % [−11.5, −5.7], share −10.7 % [−12.6, −8.8]. Cache hit rate over the five answers: 70.2 % against
  66.8 / 66.3 %.
- Draft acceptance does not show a token change: g400a 212 of 252 against 214 / 217 (the reference rows differ
  too). The arm is lossy by design; the gate below decides.

## Quality

- Bench parity of the read: the Q4_0 read of the down / up rows against the bf16 read of the same values. Mixed
  relative RMS: 1.9-2.4e-4, under 5e-3 at all temperature steps. The prompt-path dequant is bitwise equal.
  Break proof: a nibble flip in `qb_codes` takes the parity check to 1.6e-1 → the check fails as intended.
- Gate 1 (hard tasks): strict-by-task FAIL the first time, 9/11 against 10/11 — lost m01 and v2-18, won j01.
  Gate 2 passed: mixed script 0.0 against 0.0 per 10k, Russian 15/15, drift 0, CJK 0, abrupt end stops 2/26
  against 1/23.
- Rerun of the three tasks, two rounds a side a form: m01 1/4 against 0/4, v2-18 4/4 against 4/4, j01 4/4 against
  3/4. Pooled with the gate: m01 1/5 against 1/5, v2-18 4/5 against 5/5, j01 5/5 against 3/5 → no loss pattern;
  gate 1 holds. m01 fails in 18 of 20 gate forms without the flag (history check).

## Verdict

KEEP on speed: the centre is over the +1.8 % lossy-switch bar and the 95 % lower bound stays above 0; the gate
shows no loss pattern. The flag stays off; serving it on belongs to the owner.

## Files

- `rows.log`: the chain's lines from its start specs to the last row (host paths replaced, the serve unit name
  removed, long lines cut by the logger).
- `score.py`: the pair Δ, the null and the interval from `rows.log`, one metric a call.
