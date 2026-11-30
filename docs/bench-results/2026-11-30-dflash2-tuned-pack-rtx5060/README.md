# The tuned DFlash2 drafter pack on an RTX 5060 Laptop: decode +2.76 % at ~90K

Upstream setting, no fork code: the DFlash2 drafter pack `qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`
(the tuned `strata1` pack of the upstream feed, with its selector in Q4_0 rows) at `--draft-conf 0.7`, against the
stock pack `qwen3.8-flash-next-dflash2.q4_0.pack` at `--draft-conf 0.8`.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, the platform power profile on «performance» for the
whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer), its
[dense projections at Q6_K](../../../FORK.md#the-laptops-dense-projections-at-q6_k). Engine: the fork line at `f6f616e9c`
(upstream v0.2.23 merged), the same binary for every row.

## Reference and arm

- Reference rows (`u811a`/`u811b` … `u815a`/`u815b`): the box's served form of that day: `--spec 6`, the stock
  pack, `--draft-conf 0.8`.
- Arm rows (`u811tq7` … `u815tq7`): the same form with the tuned pack and `--draft-conf 0.7` (`tq7`). The
  selector in Q4_0 rows frees VRAM: the expert cache holds 916 slots against 809.
- The `start specs` line and the ROW lines of `rows.log` list the bench's own additions (the logger cuts long lines).

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens;
  `g400a`, `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Row decode = all generated tokens of the row
  over their generation time; row prefill = `R1`'s read rate.
- Fixed pairs ref, arm, ref, one a round, under a sequential stop (bar +1 %, at most 6 pairs). The stop read the
  pooled first answer and kept the arm after 5 pairs: +2.44 %, 95 % [+1.16, +3.73] (the `STOP` lines).
- `score.py` recomputes the pairs from all five answers: Δ = arm / mean(its two neighbour refs) − 1, in %; score =
  0.96 × Δ decode + 0.04 × Δ prefill. No null pairs (two reference rows a round); the interval takes the arm's own
  sd, t at 97.5 %.

## Result

| metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| score (all five answers) | +0.93 +3.48 +3.21 +3.90 +2.29 | **+2.76** | **[+1.29, +4.23]** (sd 1.18, df 4) |
| prefill (`R1` read rate) | +0.17 +0.19 −0.16 −0.17 −0.19 | −0.03 | [−0.27, +0.21] |
| bench stop (first answer, pooled) | +0.85 +3.10 +2.82 +3.43 +2.01 | +2.44 | [+1.16, +3.73] |

Accepted drafts per generated token rise from 0.51-0.56 (refs) to 0.57-0.60 (arm). The drafter is lossless: the
target model verifies every drafted token, so the text does not change and no quality gate runs.

Reproduce: `python3 score.py rows.log --metric=score` (and `--metric=prefill`).

## Scope

- One box, one model, one prompt length. On a Radeon RX 7800 XT 16 GB with the same packs at `--draft-conf` 0.5
  the tuned pack lost the first ~90K pair (decode −1.77 %): there the stock pack stays.
- `--draft-conf` 0.6 with this pack is unmeasured at ~90K.

## Files

- `rows.log`: the chain's lines from its start specs to the serve restore (host paths replaced, the serve unit name
  and the run tag removed, long lines cut by the logger).
- `score.py`: the pair Δ and the interval from `rows.log`, one metric a call.
