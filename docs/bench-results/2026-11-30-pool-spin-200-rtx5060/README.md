# CPU pool spin of 200 µs on an RTX 5060 Laptop: engine CPU a token −43.6 % at held decode, ~90K

Upstream setting, no fork code: `STRATA_POOL_SPIN_US=200`. The CPU expert pool's workers spin this long before they
sleep; the default is 20 ms (`kSpinBeforeSleep{20}`, `include/strata/kernels/cpu/pool.hpp`). On a box that runs
the missed experts on the CPU (here ~20 % of the lookups), a 20 ms spin keeps every worker busy across the whole
gap between two layers.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, the platform power profile on «performance» (power
limit 50 W) for the whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer), its
[dense projections at Q6_K](../../../FORK.md#the-laptops-dense-projections-at-q6_k), CPU expert offload.
Engine: the fork line at `f6f616e9c` (upstream v0.2.23 merged), the same binary for every row.

## Reference and arm

- Reference rows (`q81a`/`q81b`, `q82a`/`q82b`, `q83a`/`q83b`): the box's served form of that day, the key unset.
- Arm rows: `…pspin200` (`STRATA_POOL_SPIN_US=200`) and `…pspin500` (500), each between its round's two refs.

## Method

- A row is a fresh engine and five requests on one ~90K-token prompt (the same form as the other laptop proofs).
- Row decode = all generated tokens over their generation time. «HB» adjusts decode for the drafter's acceptance
  (1.16 % a 0.01 accepted draft a token), so a pair is not judged on drafter luck.
- Engine CPU a token = the engine's CPU time in decode (from `/proc/<pid>/stat` samples) over the decoded tokens
  (`cpu.txt`, one `ROW` line a row). Package W = the CPU package power mean over the row.
- Δ = arm / mean(its two neighbour refs) − 1, in %; the mean of 3 pairs with a t interval at 97.5 %.
- Keep rule for a CPU lever: a cut of the CPU a token with decode held (decode centre above −1 %).

## Result (`python3 score.py rows.log cpu.txt q81,q82,q83`)

| arm | decode raw | decode HB | engine CPU a token | engine cores | package W |
| --- | --- | --- | --- | --- | --- |
| **200 µs** | +1.02 % [−6.83, +8.86] | +0.83 % [−2.68, +4.33] | **−43.63 % [−46.22, −41.04]** | −43.19 % | −2.20 W |
| 500 µs | +0.38 % [−7.26, +8.02] | −0.03 % [−1.57, +1.50] | −23.16 % [−29.06, −17.25] | −22.63 % | −2.73 W |

Per pair (200 µs): CPU a token 56.6 vs 99.5 ms, 53.3 vs 96.6 ms, 53.8 vs 94.2 ms. The 200 µs arm frees about 2.6
of the ~6 engine cores and holds decode: KEEP, served on this box. A spin of 2 ms already lost decode on a screen
(−5.3 %): the spin must stay well under a layer gap. 100 µs and 0 are unmeasured.

## Scope

- A CPU-offload box. A card that holds every expert in VRAM runs the pool rarely; there the key is unmeasured.

## Files

- `rows.log`: the chain's lines (host paths replaced, the serve unit name and the run tag removed).
- `cpu.txt`: the per-row engine CPU lines.
- `score.py`: the pairs and intervals of the table.
