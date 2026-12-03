# The RTX 5060 Laptop on the UD-IQ3_XXS file: prefill 1101 tok/s, decode 56.3 tok/s at ~90K, one row

The laptop's speed on the same full 512-expert UD-IQ3_XXS GGUF that the desktop serves: a higher-precision file than
the laptop's UD-IQ2_XS form of [2026-11-30-fork-vs-stock-rtx5060](../2026-11-30-fork-vs-stock-rtx5060/README.md).

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, 48 GB of RAM, the platform power profile on
«performance». Model: the full 512-expert Qwen3.8-Flash-Next UD-IQ3_XXS GGUF and its base pack.

## Form

The fork with the float tier: the 256-expert Coder base plus 24 extras a layer (280 slots a layer), `--kv int8`,
`--kv-resident 8192`, the stock DFlash2 drafter pack at `--spec 6` and `--draft-conf 0.8`, the Cyrillic draft
vocabulary. The first line of `engine.log` gives the full argument list.

## Method

One row: a fresh engine, a 47-token warm-up request, then five requests on one 89,419-token prompt. `R1` reads the
prompt and writes 400 tokens; four follow-ups reuse it and write 400, 400, 400 and 1200 tokens. Row decode = all
generated tokens of the five requests over their generation time; row prefill = `R1`'s read rate. The same method as
the 30.11 laptop rows.

## Result

| metric | value |
| --- | --- |
| prefill, 89,419 tokens (`R1`) | 1101.4 tok/s (81.2 s) |
| decode, all five answers | 56.3 tok/s (2800 tokens in 49.7 s) |
| decode, per answer | 52.7, 57.4, 57.7, 54.8, 57.4 tok/s |
| drafts accepted | 1498 of 1857 |

## Scope

- One row on 03.12: no pairs, no interval, no stock arm. It shows the laptop's speed on this file, not a gain.
- Its form differs from the 30.11 laptop rows in the file (UD-IQ3_XXS against UD-IQ2_XS with dense Q6_K), the extras
  (24 against 44) and the drafter (the stock pack at `--draft-conf 0.8` against the tuned pack at 0.7), so the two
  are not a pair.

## Files

- `engine.log`: the engine's start arguments, the mask, float tier, expert cache and drafter lines, and the six
  request lines (host paths replaced).
