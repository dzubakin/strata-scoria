# The draft head loads beside the refill on an RTX 5060 Laptop: the prompt tail 7.6 % shorter

Fork code: `STRATA_HEAD_BESIDE_REFILL=1`. With `--prefill-head-alias` an 8 GB card lends the output head's and the
drafter's room to the prompt read. After the read the engine refills the lent expert slots and loads the head back.
Unset, it does the two in series; set, the head loads on its own stream beside the refill's copies.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, the platform power profile on «balanced». Model:
Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer), DFlash2 drafter, `--prefill-head-alias`. Engine: the fork line
of 17.11 (upstream v0.2.15 base), one binary for every form; the key alone switches the order.

## Reference and arm

- Reference forms `r1` … `r7`: the key unset (the engine prints «(serial)» on each tail line).
- Arm forms `a1` … `a6`: `STRATA_HEAD_BESIDE_REFILL=1` («(beside)»).
- Order r1 a1 r2 a2 … a6 r7, each a fresh engine; one 6000-token first prompt, then 12 more turns.

## Method

- The metric, set before the run: «Z ms in all» of the engine line `strata serve: prompt tail: refill X ms, head
  back Y ms, Z ms in all`, the mean over requests 2..13 of a form (the first carries the graph captures).
- Pair Δ = 100 × (1 − arm / mean(the refs before and after)): a shorter tail is a positive Δ. Guards: prefill and
  decode tok/s of the same requests. t interval at 97.5 % over the 6 pairs.

## Result (`python3 score.py rows.log r1,r2,r3,r4,r5,r6,r7 a1,a2,a3,a4,a5,a6`)

| pair | tail Δ (shorter +) | prefill | decode |
| --- | --- | --- | --- |
| a1 | +12.33 % | +1.18 % | −0.59 % |
| a2 | +17.70 % | +0.99 % | +3.48 % |
| a3 | −1.31 % | −0.04 % | +0.33 % |
| a4 | +4.51 % | +0.88 % | +0.40 % |
| a5 | +6.89 % | +0.89 % | −0.10 % |
| a6 | +5.48 % | +0.39 % | +2.50 % |
| **pooled, n 6** | **+7.60 %, 95 % [+0.66, +14.53]** | +0.72 % | +1.01 % |

KEEP on its metric; served on this box. The size: about 16 ms of a ~207 ms tail per aliased request, about 0.2 % of
a turn. A logprob parity check of the two orders passed (5 prompts).

## Scope

- Only the head-alias layout uses it: a 16 GB card that runs no head alias gets nothing from it.

## Files

- `rows.log`: the bench driver's log with the engine lines (host paths replaced, the serve unit name, the run tag
  and the bench labels removed).
- `score.py`: the pairs and the pooled interval.
