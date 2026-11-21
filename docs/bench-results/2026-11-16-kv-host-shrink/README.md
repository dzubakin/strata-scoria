# The lazy K/V host copy gives its RAM back: `STRATA_KV_HOST_SHRINK=1`

Fork feature, opt-in. With `--kv-resident N` the K/V cells past the first N live in a host copy that the card streams.
`STRATA_KV_HOST_LAZY=1` pins that copy only as far as the requests reach; `STRATA_KV_HOST_SHRINK=1` (with it) gives
the pages past a shorter conversation back to the OS. A RAM lever: it claims no speed.

Model: Qwen3.8-Flash-Next UD-IQ2_XS, 512 experts a layer, with the float tier. Engine: the fork line on upstream
v0.2.13 with the shrink commits (the same code is on the v0.2.15 line).

| Box | Card, backend | Raw |
| --- | --- | --- |
| desktop | Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, 32 GB RAM | `rss-gfx1101.log` |
| laptop | GeForce RTX 5060 Laptop 8 GB (sm_120), CUDA | `rss-rtx5060.log` |

## Method

Two arms on each box run the box's served configuration in a fresh engine. `ns` sets `STRATA_KV_HOST_LAZY=1` only;
`ks` adds `STRATA_KV_HOST_SHRINK=1`. Each arm reads a 200K-token prompt, then a 20K-token prompt of another
conversation (another filler seed, so nothing is reused). After each answer the driver reads the engine's `VmRSS` and
`RssAnon` from `/proc/<pid>/status` and `MemAvailable` from `/proc/meminfo`, again 2 s later, and greps the engine
log for the copy's pin and unpin lines.

## Result

RssAnon after the 20K prompt (GiB):

| Box | `ns` (lazy only) | `ks` (lazy + shrink) | Δ | engine log of `ks` |
| --- | --- | --- | --- | --- |
| desktop | 27.15 | 25.03 | −2.12 | unpinned to 24576 cells, 0.29 GiB of 3.09 (2.13 GiB back) |
| laptop | 28.07 | 25.95 | −2.12 | the same line |

- After the 200K prompt both arms hold the same RAM: RssAnon 27.59 GiB on the desktop and 28.49 GiB on the laptop.
  The laptop log shows the copy pinned to 204800 cells, 2.42 GiB of 3.09.
- The drop equals the logged 2.13 GiB on both backends. Available RAM rises by +2.2 GiB (desktop) and +2.07 GiB
  (laptop, +2.04 GiB 2 s later).
- On the laptop the 20K answer took 18 s (`ns`) and 19 s (`ks`); the 200K answer 195 s and 194 s.
- Parity on the laptop: the shrink build against the served build, greedy, 96 tokens with top-5 log-probs, five
  prompts; one of them runs after a shrink. PASS: the log-prob gaps across builds stay within twice the gaps of one
  build against itself.

## Files

- `rss-gfx1101.log`: the desktop rows: the arm start line (its env), the RSS reads after 200K and 20K, the shrink line.
- `rss-rtx5060.log`: the laptop rows in the same order.

The drivers start the boxes' system services and read host paths; they are not part of this record. Host paths and
run labels in the rows are replaced by `strata`, `serve/server.py` or `<path>`.
