# Strata Scoria

This is a fork of [Strata](https://github.com/Niko1221/Strata) (MIT License) on the v0.2.34 release. It adds a
"float tier" of MoE experts: the engine keeps a fixed base set of experts a layer and swaps a few more in and out by
demand. It also carries memory work for 16 GB and 8 GB cards, a few serve features and some fixes. Qwen4-35B-A3B
runs too: [Qwen4-35B-A3B](#qwen4-35b-a3b).

It is not an official Strata release. Use the upstream project unless you need one of the features below.

## Qwen4-35B-A3B

Since the v0.2.26 merge the fork also serves Qwen4-35B-A3B, upstream's `q4_lite` model: 40 layers of 256 experts,
8 routed a token. Both test boxes run it every day as their local coding model, on Unsloth's UD-IQ4_XS GGUF. Build
with `-DSTRATA_GEOMETRY=q4_lite` and prepare the model by upstream's [docs/QWEN4_35B.md](docs/QWEN4_35B.md): the
40-block trunk view, its pack, and shard 2 as `--ple-gguf`. The float tier and the expert masks are for the
512-expert model and stay off here.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON -DSTRATA_GEOMETRY=q4_lite
cmake --build build-cuda --target strata -j8
```

One stream at a ~90K-token prompt, UD-IQ4_XS, 8-bit K/V cache, DFlash2 drafting; measured on the v0.2.26 base, the
last two rows on this v0.2.34 line:

| Box | Form | Prefill tok/s | Decode tok/s | Read |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP | the served form before the flags below | 2086-2130 | 87.7-95.0 | rows of one bench, no pair |
| RX 7800 XT | plus `STRATA_ATTN_LANECELL=0 STRATA_ATTN_PRE75=1` | 2023-2075 | 101.2-106.1 | decode +11.49 %, [+5.28, +17.71]; prefill −0.75 %, [−4.27, +2.77]; 3 pairs |
| RX 7800 XT | plus `STRATA_ROUTE_WIN=1`: the served form now | | 105.9-111.7 | `STRATA_ROUTE_WIN=1` alone: decode +4.76 %, 8 pairs |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA | the served form | 1824-1826 ⚠ | 101.5-112.9 ⚠ | rows of one bench, no pair |
| RX 7800 XT | v0.2.34: the served form now, strict: lossy switches off, `--max-context 131072` | 2353 | 114.1-140.0 | 1 start, 3 answers, no pair |
| RTX 5060 Laptop | v0.2.34: the served form now, lossy switches on, `--max-context 131072`, GPU power up to 115 W | 4918-4954 | 141.3-184.5 | 2 starts, 4 answers each, no pair |

The lossy switches of the v0.2.34 laptop row: `STRATA_ROUTE_TAIL_SKIP=3`, `STRATA_SPEC_FLY=0.1` and
`STRATA_ECHOROUTE=res`. The desktop row has all three off. The laptop with all of them off and no RAM cap: decode
112.2-130.8 tok/s (2 starts); prefill stays.

Strict turns off these three switches and nothing else, so it is not bit-exact. Both boxes keep the 8-bit K/V cache
and faster kernels whose output differs from the reference: `STRATA_PF_MXFP8`, `STRATA_PF_MXFP8_HCDOWN`,
`STRATA_PF_R16`, `STRATA_GDN_BCHUNK` and `STRATA_SELECT_F16=2` on the laptop, `STRATA_HIP_WMMA`, `STRATA_PF_GEMM`,
`STRATA_SELECT_WMMA` and `STRATA_ROUTE_WIN` on the desktop. Both sides of the gates below have them, so the gates do
not measure their cost.

Hard-task gates against the strict form, 11 tasks, 18 passes a side:

- Laptop, all three switches, on the NVFP4 pack: 169 of 198 answers are correct, the strict form has 172. The fail rate
  is 1.5 points higher, its one-sided 95 % upper bound is 7.2 points against a limit of 10. The speed rows use another
  pack, UD-IQ4_XS; the three switches together have no gate on it.
- Laptop, the tail skip with `STRATA_ECHOROUTE=res`, on UD-IQ4_XS: 171 of 198 against 180. It passes with a small loss:
  the fail rate is 4.5 points higher, the upper bound is 9.8 points.
- Laptop, one of these tasks again with a varied first line, on the NVFP4 pack: the strict form solves it in 8 of 36
  passes, the tail skip in 4 of 36, `STRATA_SPEC_FLY=0.1` alone in 3 of 36, all three switches in 3 of 36. The tail
  skip with `STRATA_ECHOROUTE=res` ran on 18 of these lines: 4 against 6. The gap is not proven: the one-sided p is
  0.09 or more for each. All four are below the strict form, so a loss is not excluded.
- Desktop, `STRATA_SPEC_FLY=0.1` alone, on UD-IQ4_XS: the first gate did not pass, 174 of 198 against 188, upper bound
  11.7 points. Over half of that gap is one task. Its greedy passes on this box repeat long parts of each other, so they
  are not 18 independent draws. The task was run again with a varied first line: 2 of 18 passes solve it, the strict
  form has 5. With these counts it is 171 of 198 against 180: the fail rate is 4.5 points higher, the upper bound is 9.8
  points. It passes with a small loss and no margin: one more miss would fail it. The desktop serves the strict form.

⚠ Measured on a build one engine commit older than the v0.2.26 release state. That commit changes a drafting path
these settings do not take (a lookup window over 8 rows).

On v0.2.28 each box ran a parity bench of the new build against the v0.2.26 one in the same served form. The desktop
reads the same: decode +0.14 %, [−1.95, +2.24], prefill −0.19 %, [−1.51, +1.14], 11 pairs. The laptop reads the
prompt faster: prefill +4.78 %, [+4.72, +4.84], 6 pairs, from `STRATA_PF_FUSED_KQD`, upstream's v0.2.28 default on
sm_120; decode is not proven either way (−1.03 %, [−2.38, +0.32]). The laptop serves v0.2.28 with
`STRATA_GU_NT512=0 STRATA_GR_DOWN_RPW=4` (upstream settings; decode +0.18 %, [−2.30, +2.66], 6 pairs, not proven).

The desktop card runs undervolted (−175 mV GFX offset) under a 190 W power cap (stock 212 W), so it holds higher
clocks than a stock card. A stock card may read lower; that is not measured. The three flags are upstream switches;
the rows are the fork's measurement of them on gfx1101. `STRATA_ROUTE_WIN=1` is not bitwise on gfx1101, so it passed
a quality gate (coding tasks, Russian replies, mixed scripts) before it went live.

What the fork adds for this model:

- **DFlash2 drafting.** The drafter takes Qwen4's shapes: 16 query and 2 K/V heads, hidden width 2048. Upstream's
  [QWEN4_35B.md §13](docs/QWEN4_35B.md#13-dflash2-through-the-server-opt-in-nvidia-drafting-config-chosen-packs-and-the-qwen4-tap)
  named this port as the blocker; since v0.2.29 upstream ships its own port for NVIDIA. The drafter is the RadixArk Qwen4-35B-A3B-Dflash2 checkpoint, packed by
  `terminal/tools/dflash2_pack.py` (§11 there), run with `--draft-tap block-input --draft-conf 0.3`. On the laptop: decode
  +9.56 %, [+7.19, +11.94], over the MTP drafter at ~90K; 6 pairs ⚠.
- **A greedy CJK ban.** `STRATA_SERVE_CJK_BAN=1` guards a greedy request whose last turn neither holds nor asks for
  CJK text. Then neither the model nor the MTP draft head picks a CJK token. `STRATA_BAN_IDS` names the id file.
- **`STRATA_IQ256_ON_512`.** The IQ4_XS gate/up expert rows take the AVX-2 kernels on an AVX-512 CPU. Opt-in; the
  served forms leave it off.
- **The fork's memory knobs carry over.** The desktop serves with `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1
  STRATA_VRAM_ONLY_MIB=1400`. The conversation cache parks two conversations in RAM on both boxes.
- **The asynchronous adaptive tier under a RAM cap.** A cgroup cap at start, `--memory-limit-mib` or an expert arena
  that did not fit turns the tier's VRAM swap rounds onto a helper thread by itself. It acts as `--adapt-async 1`
  does. On the
  laptop at a ~90K-token prompt, the served form under a 22 GiB cap: decode +6.2 %, [+3.2, +9.3], 5 pairs; prefill
  flat. Under 16 GiB: decode +10.9 %, [−1.5, +23.3], 3 pairs; prefill −1.9 %. The default form at 22 GiB gains
  nothing (−0.5 %, 3 pairs). With no cap the switch stays off. `--adapt-async 0` or `STRATA_ADAPT_ASYNC=0` keeps the
  blocking tier. The expert arena's room check counts the lazy K/V copy's growth up to `--max-context`, so a capped
  form sizes its context. Under 22 GiB, `--max-context 262144` keeps the arena (decode 172 tok/s, prefill 4930 tok/s);
  the full 371712 falls back to the RAM copy (decode 150 tok/s, prefill 4026 tok/s). The rows are not in this
  repository.

## RAM savings

Each row is a before/after pair of host RAM on the same box, model and prompt. The speed side of each row, the
notes and the speed at each RAM cap of the laptop: [README](README.md#ram-savings).

Which model fits which RAM: Qwen3.8-Flash-Next does not fit a 32-48 GB box; the float tier is the mechanism.
Qwen4-35B-A3B UD-IQ4_XS fits the 48 GB laptop and serves under a RAM cap too.

| Model, box | Change | RAM before → after | Proof |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next full 512-expert UD-IQ2_XS, laptop | the whole served fork form against stock v0.2.23, ~90K prompt | peak process RSS 39.9-41.2 → 28.1-28.2 GiB (≈ −12 GiB); decode ×1.19, prefill ×4.4 | [2026-11-30-fork-vs-stock-rtx5060](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md) |
| Qwen3.8-Flash-Next, desktop / laptop | `STRATA_KV_HOST_SHRINK=1` with `STRATA_KV_HOST_LAZY=1`, a 20K turn after a 200K one | RssAnon 27.15 → 25.03 GiB on desktop, 28.07 → 25.95 GiB on laptop (−2.12 each); available RAM +2.2 GiB on desktop, +2.07 GiB on laptop; the 20K answer 18 s → 19 s, the 200K one 195 s → 194 s | [2026-11-16-kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| Qwen4-35B-A3B UD-IQ4_XS, laptop | `--ple-io direct` (upstream setting): the engine reads the PLE table from disk instead of mapping it | peak process RSS 34.36 → 23.66 GiB (−10.7) at ~90K; file-backed pages, available RAM unchanged (19.65 → 19.70 GiB); prefill −1.33 %, [−1.45, −1.20]; decode +2.98 %, [−1.35, +7.31], inside the bench's 3.1 % A/A spread; 3 pairs | rows not in this repository |
| Qwen4-35B-A3B UD-IQ4_XS, desktop | `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1` | process RSS idle after a ~90K turn 23.11 → 20.71 GiB (−2.40); at start 22.65 → 20.23 GiB; decode 107.4 → 111.5 tok/s, prefill 2086.8 → 2082.7 tok/s; one row an arm, no interval | rows not in this repository |

The `--ple-io direct` saving is file-backed: the mapped PLE pages were ones the kernel can drop, so available RAM
stays the same. It takes ~11 GiB out of the engine's resident set, not out of the page cache. The KV rows are
anonymous memory the engine gives back to the system. Each lever is on in its box's served form.

```sh
.venv/bin/python serve/server.py --engine strata --config my-config.json --port 8080
```

The RAM knobs sit in the run config's `args`: `--float-extras N` and `--memory-limit-mib`.

## Headline: the fork against stock Strata v0.2.23

The end-to-end gain of each box's served fork configuration over stock upstream v0.2.23 on the same box, model and
prompt. It is the combined effect of every row of "What the fork changes" and of the tuned upstream settings of
"Measured on the test boxes"; those rows measure one change each.

| Box | Stock v0.2.23 | Fork (served configuration) | Gain |
| --- | --- | --- | --- |
| Desktop, RX 7800 XT 16 GB, 32 GB RAM, HIP; full 512-expert UD-IQ3_XXS, ~90K prompt | loads only with `--resident-budget-gib 15`, swaps 8.5 GiB by the third answer; prefill 248 tok/s, decode 11.4-15.2 tok/s | prefill 1873-1907 tok/s, decode ≈ 63 tok/s, no swap growth | prefill ≈ 7.6×, decode 4.1-5.5×; one pair, no interval: stock cannot finish a row ([proof](docs/bench-results/2026-11-30-fork-vs-stock-gfx1101/README.md)) |
| Laptop, RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA; full 512-expert UD-IQ2_XS with dense projections at Q6_K ([reproduce](#reproduce-the-served-forms)), ~90K prompt | prefill 247-264 tok/s, decode 52.2-56.9 tok/s, RSS 40-41 GiB | prefill 1119-1126 tok/s, decode 60.1-68.7 tok/s, RSS 28 GiB | decode +19 % (stock −16.13 %, [−27.24, −5.01]), prefill ~4.4× (stock −77.47 %, [−79.61, −75.32]); 3 pairs ([proof](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md)) |

Both arms of each row read the same weights ([Same weights in both arms](#same-weights-in-both-arms)). Install,
configuration and model choice: [docs/FORK-GUIDE.md](docs/FORK-GUIDE.md).

## The float tier: the full model on a 32 GB RAM box

Qwen3.8-Flash-Next has 512 experts a layer. Its GGUF is 83.6 GB at UD-IQ3_XXS and 75.8 GB at UD-IQ2_XS: the
model does not fit in 32 GB of RAM, nor in 48. Before the float tier, our desktop (32 GB RAM) ran a pruned pack: 256
experts a layer, the other 256 cut out, so the router never saw them.

The float tier runs the full model instead. A base of 256 experts a layer stays resident: the expert set of the
ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder, the 256-expert prune its authors made for code. The base never
changes; [why](#why-the-coder-base-stays-fixed). The rest floats: 22 (desktop) or 44 (laptop) more slots a layer take
the experts the conversation asks for, read from the SSD by demand. A shadow router scores all 512 experts on every
token, so the routable set follows the text: code, prose, another language.

| | Desktop | Laptop |
| --- | --- | --- |
| RAM | 32 GB | 48 GB |
| Model | UD-IQ3_XXS, 83.6 GB on disk | UD-IQ2_XS with dense projections at Q6_K, 75.8 GB on disk |
| Resident experts a layer | 256 + 22 of 512 | 256 + 44 of 512 |
| Engine resident memory, serving | 25.2 GiB, 4.5 GiB of RAM left available | 26.0 GiB |

The memory row is a read of the serving engines (`VmRSS`), not a bench. On the laptop the float tier serves 0.902
of the full model's routing weight over ~90K-token rows, 0.860 over six topic changes and 0.911 over 1.05 million
rounds of live use ([2026-11-30-float-tier-kept-mass](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md)).
A static mask with no extras failed our Russian-language gate (not measured in a proof record). For a real 256-expert model against stock
v0.2.23, see [Minimum hardware for the 256-expert base](#minimum-hardware-for-the-256-expert-base). Stock Strata v0.2.23 on the same desktop and GGUF swaps during load with its automatic RAM copy; it loads with
`--resident-budget-gib 15`, then reads the GGUF from the SSD on every prompt and swaps 8.5 GiB within three answers
(the headline table above).

### One knob for any RAM size

`--float-extras N` sets the floating slots a layer, so the resident set grows or shrinks with the RAM the box has.
One slot a layer costs about 94 MiB at UD-IQ3_XXS: 48 layers × 1.95 MiB an expert, computed from the 46.8 GiB of
expert weights the engine reports for 512 experts a layer. 22 extras are ~2.0 GiB, 44 are ~4.1 GiB. Pick N so the
serving engine leaves a few GiB of RAM available; the memory row above shows two working points.

### Why the Coder base stays fixed

The base is the expert set of a published 256-expert prune: the ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder. Its
authors chose the 256 experts of each layer for code, all layers at once. We tried to replace that set, and each try
did worse in our tests (none measured in a proof record):

- A base of the top 256 experts of our own routing trace: the float tier diverged more from the full model (KL
  +49.6 % against the Coder base); decode stayed about equal.
- A fixed set of 293 experts a layer, picked from our traces and closer to the full model by KL, solved fewer of
  our coding tasks than the Coder's 256: 12 of 21 sampled runs against 15 of 21, a gap within the noise.
- A base of 224 experts failed our task quality gate.
- A base of 128 experts stopped mid-text in 36 of 127 answers, against 6 of 44 for the 256 base.

So the base stays fixed, and the extras carry what the conversation needs beyond code.

### How often the resident set hits the full model

A trace replay of the full 512-expert UD-IQ2_XS routing on 20 prompts (11 Russian chats, 9 work tasks; decode
picks only) gives the share of routed picks that a resident expert serves:

| Experts a layer | Form | Hit, cold start | Hit, warm |
| --- | --- | --- | --- |
| 256 | the best fixed set of 256 (pick share) | 0.747 | 0.747 |
| 285 | the best fixed set of 285 (pick share) | 0.844 | 0.844 |
| 300 | 256 base + 44 float extras (the laptop's form) | 0.807 | 0.854 |
| 311 | 256 base + 55 float extras | 0.828 | 0.876 |
| 311 | the best fixed set of 311 (pick share) | 0.873 | 0.873 |

A miss does not drop the token's expert choice silently: the router only routes to resident experts, so a miss is
routing weight the model cannot use until a later round swaps the expert in. This is a replay, not a bench: one
model, one prompt set, no interval, no proof directory; the desktop's 278-slot form is not replayed.

### Tune it to your workload

The resident set can follow your own work more closely. Record routing traces of your typical prompts: a one-shot
run with `--dump-routing FILE`, without `STRATA_EXPERT_MASK` ([docs/BUILD-FORK.md](docs/BUILD-FORK.md#5-make-the-expert-masks),
step 5). Then build the masks with `tools/make_masks.py`. `--base FILE` keeps a base you already have, such as
[masks/base-sc256.mask](masks/README.md), the Coder set. The traces then rank only the extras. There are three ways to serve more of the model:

| Way | How | What backs it |
| --- | --- | --- |
| More floating slots | `--extras N` in `make_masks.py`, `--float-extras N` on the engine, the same N | measured: [2026-11-30-float-tier-kept-mass](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md) (kept mass at 44 extras) |
| More pinned experts | the boot mask `boot-<tag>-n<N>.mask` alone as `STRATA_EXPERT_MASK`, with `STRATA_FLOAT_BASE` unset: the base plus the top N of your trace, fixed, no swap rounds | replay only: the fixed sets of 285 and 311 in the table above |
| A whole base from your trace | `--base-size B` instead of `--base` | replay only; at 256 such a base did worse than the Coder set ([above](#why-the-coder-base-stays-fixed)) |

Every slot a layer costs RAM: about 94 MiB at UD-IQ3_XXS ([One knob for any RAM size](#one-knob-for-any-ram-size)),
whether the slot is pinned or floating. In the replay a fixed set of 311 and the 256 + 55 float form hit about as
often (0.873 and 0.876 warm). A fixed set stays the same when the topic changes; the float form follows it.

### Minimum hardware for the 256-expert base

| Host | VRAM | RAM | Status |
| --- | --- | --- | --- |
| Desktop, fork at `--float-extras 0` | 16 GB card (the auto expert cache fills the free VRAM: 15.3 GiB used) | 25.2 GiB peak RSS, no swap, on a 32 GB host | measured: 90K prompt, 2 runs, decode 66-73 tok/s, prefill 1909-1941 tok/s |
| Laptop, fork at `--float-extras 0` | 8 GB card (7.5 GiB used, the same auto cache) | 24.7 GiB peak RSS on a 48 GB host | measured: 89K prompt, 2 runs, decode 66.3-69.1 tok/s, prefill ~1130 tok/s |
| Laptop, fork at `--float-extras 0`, coder-256 GGUF | 8 GB card (7.6 GiB used, the auto cache) | 28.5 GiB peak RSS on a 48 GB host | measured: 90K prompt, 3 runs, decode 57.0-59.0 tok/s, prefill 1126-1135 tok/s |
| Laptop, stock v0.2.23, coder-256 GGUF | 8 GB card (7.0 GiB used) | 30.1 GiB peak RSS | measured: 90K prompt, 3 runs, decode 50.0-50.3 tok/s, prefill 566-573 tok/s |
| Desktop, fork at `--float-extras 0`, coder-256 GGUF | 16 GB card (15.3 GiB used, the auto cache) | 24.9 GiB peak RSS, 5.3 GiB of RAM left available | measured: 90K prompt, 3 runs, decode 65.4-66.5 tok/s, prefill 1911-1927 tok/s |
| Desktop, stock v0.2.23, coder-256 GGUF | 16 GB card (15.2 GiB used) | 28.5 GiB peak RSS, 1.1 GiB of RAM left available | measured: 90K prompt, 3 runs, decode 62.9-66.0 tok/s, prefill 1949-1951 tok/s |

The VRAM column is what the automatic expert cache took, not a floor: the cache fills the free VRAM on both cards.
The first two rows run the fork on the 512-expert model of its host with a 256-expert base and no float extras.
The coder rows run a real 256-expert model (ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder, IQ1_M) on unmodified
stock v0.2.23 and on the fork, with stock as the base. On the laptop the fork is ×1.15 at decode and ×1.99 at
prefill (3 runs an arm, each between two serving-form reference runs; the paired decode gap is +11.7 % [+1.9, +21.4];
every fork prefill run is above 1125 tok/s, every stock run below 575 tok/s). On the desktop the two match: decode
×1.02 (paired +3.0 % [−3.3, +9.3], not proven) and prefill ×0.99. A 256-expert model fits in the desktop's RAM, so
stock reads nothing from the SSD there; the fork's gain on the desktop is memory, 3.6 GiB less peak RSS. The large
gaps in the headline table come from stock streaming the full 512-expert model from the SSD.

## Reproduce the served forms

The measured rows ran these files and settings. Everything below is public: the model files from Hugging Face, the
masks in [masks/](masks/README.md), the run configs in [docs/fork-configs/](docs/FORK-GUIDE.md#4-the-reference-configurations).

### The model files

Both boxes run Unsloth's Dynamic v3.1 GGUF of Qwen3.8-Flash-Next from
[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), revision
`d96201194f103c906994f283f504209dc8d2a10c`. The upstream setup knows both sizes, downloads them at that revision,
checks each file's size and SHA-256 and prepares the pack, the tokenizer and the expert profile:

```sh
./setup.sh --build --no-start --family unsloth --model UD-IQ2_XS    # the laptop; UD-IQ3_XXS for the desktop
```

The desktop serves the file as it is. The laptop serves it with one more step, below.

| Shard of UD-IQ3_XXS (desktop) | Bytes | SHA-256 |
| --- | --- | --- |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf` | 10,946,618 | `9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915` |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf` | 49,946,027,488 | `aacaff3bdb9032c2c3be428167930809735f65d3cfb204eba07d85e421e7ddf4` |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf` | 4,869,325,888 | `ef8f14e790ab471b363f146d5e8664eefbaf03e5776f317a1fb96a2bc7707b07` |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf` | 28,800,138,432 | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |

| Shard of UD-IQ2_XS (laptop) | Bytes | SHA-256 as downloaded | SHA-256 as served |
| --- | --- | --- | --- |
| `Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf` | 10,946,618 | `91e8dc8f1428ce25d48fd1f711e4bf1f42215c5bac0f32eeb5608e6ec7ae91e9` | the same |
| `Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf` | 47,021,008,288 | `11a67c82f54a9edf683d6b708062de78d803921a18a6cb2bf1dd55949b4ef9bd` | `dc17e2a6a4a7b3311e94506a1ca81e765386a45689d0b1e854a1e43fffda4ce4` |
| `Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf` | 28,800,138,432 | `05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6` | the same |

### The laptop's dense projections at Q6_K

The laptop file is not the download as it is. Its 168 dense projections that the download stores as Q8_0
(`attn_qkv`, `ssm_out`, the shared expert's `ffn_gate_shexp` and `ffn_up_shexp`) are requantized to Q6_K: 1771.4 MB
become 1367.7 MB, which leaves the 8 GB card room for more cached experts. The routed experts do not change. This is a
lossy step. On the laptop it gave decode +4.88 % [+3.49, +6.27] and prefill −3.22 % over the plain file (6 pairs at
~90K) and passed our task-quality gate; a KL screen against the full model put it lowest of the 7 smaller forms we
tried, 0.0249 (neither is measured in a proof record). [tools/dense_q6k/](tools/dense_q6k/dense_q6k.py) rebuilds it:

```sh
gcc -O2 -o q8to6 tools/dense_q6k/q8to6.c build-cuda/ggml/src/libggml-base.a -lstdc++ -lm -lpthread
mkdir dense-q6k && cd dense-q6k
ln -s <download dir>/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf .
ln -s <download dir>/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf .
cp <download dir>/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf .
python3 ../tools/dense_q6k/dense_q6k.py <download dir>/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf \
    Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf ../q8to6
sha256sum Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf    # dc17e2a6…fda4ce4
```

The step keeps every offset and the file size, so the pack that setup prepared from the plain file serves the
converted one: point `--native` at the new directory's first shard. The rounding is ggml's reference Q6_K quantizer
with no importance matrix, so any host writes the same bytes.

### Same weights in both arms

The headline multipliers compare the fork and stock v0.2.23 on the same weights: both arms read the same GGUF (the
laptop's dense-Q6_K file, the desktop's plain one), keep `--kv int8` (an 8-bit K/V cache) and the upstream
`STRATA_HC_Q8=1` (8-bit hyper-connection weights) and `STRATA_ROUTE_TAIL_SKIP=5`. The `CMP` lines of each proof's
`rows.log` list everything the stock arm changes, and no change touches a weight format. A lower quant is a fit
choice: it moves both arms alike.

### Masks and settings

- Masks: [masks/](masks/README.md) holds the base `base-sc256.mask` and the boot masks `boot-sc256-n44.mask`
  (laptop) and `boot-sc256-n22.mask` (desktop), the files the boxes serve.
- Settings: the run configs [laptop-8gb-cuda.json](docs/fork-configs/laptop-8gb-cuda.json) and
  [desktop-16gb-hip.json](docs/fork-configs/desktop-16gb-hip.json) are the served `args` and `env` with the paths
  replaced. Fill in the paths and start as [BUILD-FORK.md](docs/BUILD-FORK.md) shows.
- Drafters: the desktop's stock DFlash2 `q4_0` pack and the laptop's tuned `strata1.q4_0-selq4` pack both come from
  the upstream drafter feed ([2026-11-30-dflash2-tuned-pack-rtx5060](docs/bench-results/2026-11-30-dflash2-tuned-pack-rtx5060/README.md)).
- The desktop's `STRATA_HIPBLASLT_TUNING` names a hipBLASLt tuning file made on that card; it is optional, and
  `terminal/tools/hip/` holds the upstream files of other cards.

## Status

- Desktop: Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, Ryzen 5 5600X, 32 GB RAM, NVMe SSD, Linux.
- Laptop: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux.
- Model: Qwen3.8-Flash-Next UD-IQ3_XXS (desktop) and UD-IQ2_XS with dense projections at Q6_K (laptop), 512
  experts a layer ([Reproduce the served forms](#reproduce-the-served-forms)). The expert mask code runs only for a 512-expert model.
- The SYCL and Metal builds are not tested.
- The base is v0.2.34; the measured rows of this page were taken on the v0.2.23 base. The fork takes each upstream
  release by a merge ([docs/FORK-SYNC.md](docs/FORK-SYNC.md)).

Build and run steps: [docs/BUILD-FORK.md](docs/BUILD-FORK.md). Install, configuration and recommendations:
[docs/FORK-GUIDE.md](docs/FORK-GUIDE.md).

## What the fork changes

Every row below is a change of the fork's own code, from all its commits over upstream v0.2.23. Each is off until
you set its knob, except the rows marked "always on". With no fork knob set, the engine behaves as upstream v0.2.34.
"Desktop / laptop" shows the knob in the served configuration of each test box ([docs/FORK-GUIDE.md](docs/FORK-GUIDE.md)
§4). "Proof" links the proof directory of a measured row; "no separate measurement" means the change has none;
"no proof directory" means its rows are not in this repository. The fork claims no gain for either. The headline table above measures all rows together.

### Speed levers

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| The split GDN scan of the prompt read runs on a card under 48 SMs | `STRATA_GDN_TC_ANY_SMS=1` | off / on | [2026-11-26-gdn-tc-any-sms-rtx5060](docs/bench-results/2026-11-26-gdn-tc-any-sms-rtx5060/README.md) |
| No RoPE table when native rope and the native indexer compute the angles | — | always on (CUDA, HIP) | [2026-11-17-rope-table-skip-rtx5060](docs/bench-results/2026-11-17-rope-table-skip-rtx5060/README.md) |
| The draft head loads beside the refill of the lent expert slots after a `--prefill-head-alias` read | `STRATA_HEAD_BESIDE_REFILL=1` | off / on | [2026-11-17-head-beside-refill-rtx5060](docs/bench-results/2026-11-17-head-beside-refill-rtx5060/README.md) |
| IQ3_XXS, IQ3_S and IQ2_S gate-up rows of a CPU expert run load a block at once, with in-register grid lookups | `STRATA_IQ_FAST=1` | off / on | no separate measurement; needs AVX-512 |
| Hyper-connection down and up rows read as Q4_0: a lossy requantization, sampled text changes | `STRATA_HC_Q4=1` | off / off | [2026-11-20-hc-q4-rtx5060](docs/bench-results/2026-11-20-hc-q4-rtx5060/README.md) |
| Foresight ring: one shared slot ring a card copies the predicted experts ahead of their layer | `STRATA_FS_RING`, `STRATA_FS_RING_AHEAD`, `STRATA_FS_RING_INFLIGHT` | on / off | laptop: a loss, [2026-11-17-fs-ring-rtx5060](docs/bench-results/2026-11-17-fs-ring-rtx5060/README.md); desktop: no separate measurement |
| A rows-aware PCIe pick for the missed experts | `STRATA_PCIE_ROWS` | off / off | no separate measurement |
| Verify: the CPU expert rows of a layer join before the next layer's FFN read; a stats counter | `STRATA_VERIFY_DEFER_CPU`, `STRATA_VERIFY_DEFER_CPU_STATS` | off / off | no separate measurement |
| CPU pool workers wait by MONITORX/MWAITX (x86-64, GCC or Clang build) | `STRATA_POOL_UMWAIT`, `STRATA_POOL_UMWAIT_C02` | off / off | no separate measurement |
| Loose verification of the draft: a miss at a high-entropy row is kept when the next rows match; lossy | `STRATA_SPEC_FLY=<theta>` | off / 0.1 | no proof directory |
| Core-protected residency routing, a port of upstream PR 9339; lossy | `STRATA_ECHOROUTE=res`, `balanced` or `fast` | off / res | no proof directory |
| The prompt read pulls its host tables and PLE rows by a kernel, off the expert copy queue | `STRATA_PREFILL_PULL=1` | off / on | no proof directory |
| The NVFP4 prompt experts run on pipelined bulk-copy kernels (CUDA) | `STRATA_PF_FP4_PIPE=1` | off / on | no proof directory |
| The prompt GDN runs in 16-token chunks on the tensor cores (CUDA); lossy | `STRATA_GDN_BCHUNK=1` | off / on | no proof directory |
| INT8 prompt attention on transposed m16n8k32 products, a port of upstream PR 9540 (CUDA) | `STRATA_PA_I8_TR=1` | off / on | no proof directory |
| The fused Q/K convolution of the prompt GDN, a port of upstream PR 9681 (CUDA) | `STRATA_GDN_FUSE_QK=1` | off / off | no proof directory |
| The Q6_K decode head on a cp.async path, a port of upstream PR 9443 (CUDA) | `STRATA_Q6K_BM64_DEC=1` | off / off | no proof directory |
| Two DFlash2 and hyper-connection decode kernels, a port of upstream PR 9620 (CUDA) | `STRATA_DF2_GEMM4_NC=1`, `STRATA_GR_DOWN_W1_CS=1` | off / off | no proof directory |
| The Q4_K expert down takes the multi-token CPU rows; bit-exact | `STRATA_KQ_DOWN_Q4K=1`, `STRATA_KQ512_DOWN_MIN` | off / off | no proof directory |

### Memory and VRAM

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| Lazy K/V host copy: pins the streamed copy only as far as the requests reach; its shrink gives the steps back to a shorter conversation | `STRATA_KV_HOST_LAZY=1`, `STRATA_KV_HOST_SHRINK=1` | on / on; not on Windows | [2026-11-16-kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| The K/V staging pool of the prompt read is sized by the request, not by `--max-context` | `STRATA_KV_STAGE_PROMPT=1` | off / on | no proof directory |
| The float arena fits the room left under a cgroup memory limit | `STRATA_ROOM_CACHE_DIV`, `STRATA_ARENA_AFTER_GIB`, `STRATA_ARENA_LIMIT_HEADROOM_GIB` | always on; the knobs tune it (Linux) | no separate measurement |
| Under a short RAM budget (a cgroup cap at start, `--memory-limit-mib`, an expert arena that did not fit) the adaptive tier runs asynchronously by itself, as `--adapt-async 1`; the measured self-choice also covers the resident RAM mode | `--adapt-async 0`, `STRATA_ADAPT_ASYNC=0` turn it off | always on; acts only under a RAM cap | laptop, Qwen4 UD-IQ4_XS, ~90K, served form under a 22 GiB cap: decode +6.2 %, [+3.2, +9.3], 5 pairs; rows not in this repository |
| Arena pages of the hottest cached experts around the predicted pick stay in VRAM only; the rest go back | `STRATA_VRAM_ONLY_MIB=<mib>` | 2300 / off | no speed gain; it makes the IQ3_XXS model fit on 16 GB |
| `--prefill-head-alias` works with DFlash2; the drafter's experts can be lent to the alias layout; a 2560 MiB margin rung | `STRATA_ALIAS_DRAFT_ROOM`, `STRATA_ALIAS_MARGIN_MIB` | off / flag on, knobs off | no separate measurement |
| `--prefill-head-alias` keeps the head for a short follow-up read through the decode windows | — | always on with the flag | no separate measurement |

### Drafter and DFlash2

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| The draft head's long id runs read in place | `STRATA_DF2_HEAD=runs` | off / off | no separate measurement |
| The draft graphs, the native head and the slot drafters follow a head that `--prefill-head-alias` moved | `STRATA_DF2_HEAD=native`, `STRATA_BATCH_DF2` | the fixes always on | no separate measurement |
| Draft traces: the main head's top-1 probability at the next anchor; the MTP drafter run beside each DFlash2 round | `STRATA_SPEC_TRACE`, `STRATA_SPEC_SHADOW_MTP` | off / off | debugging |

### Float tier

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| A routing mask, a fixed base set of experts a layer, N extras swapped in by demand every 16 tokens | `STRATA_EXPERT_MASK`, `STRATA_FLOAT_BASE`, `--float-extras N`, `STRATA_TRACE_FLOAT` | 22 extras / 44 extras | laptop kept mass: [2026-11-30-float-tier-kept-mass](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md) |
| A burst lane for a sudden demand, with its guard | `STRATA_FLOAT_BURST`, `STRATA_FLOAT_BURST_GUARD` | on / on | no separate measurement |
| A reserve, a boot prior, a read aim and a session usage prior that keeps the extras a session needs in short recurring stretches | `STRATA_FLOAT_RESERVE`, `STRATA_FLOAT_BOOT_PRIOR`, `STRATA_FLOAT_READ_AIM`, `STRATA_FLOAT_PRIOR` | off / off | no separate measurement |
| Language tables: the request's language aims the extras before the prompt read; any declared language keys its own table; the server takes the language from the client's Language section and sends it only to an engine with `--float-extras` | `STRATA_FLOAT_TABLES`, `STRATA_FLOAT_RESERVE_SCOPE` | off / off | no separate measurement |
| `tools/make_masks.py` builds the masks and the language table from routing traces | — | tool | — |

### Hardware support and build

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| The serve stop bound runs on every backend, not only HIP (an upstream fix taken early) | — | always on | no separate measurement |
| `STRATA_IQ_FAST` fills its tables behind the CPU feature check, not in a static initialiser | — | always on | — |
| The K/V shrink maps the dropped pages afresh, so the RAM comes back under HIP | — | always on | — |
| The conversation disk tier's environment reads link in every build | — | always on | — |

### Fixes and parity

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| `lm_run` takes the pack's expert count, not a fixed 512 | — | always on | — |
| `--prefill-head-alias` restores the output head at one reserved address | — | always on | — |
| The fit keeps a `--kv-resident` set by hand after setup wrote the config | — | always on | — |
| The lazy K/V host copy stops at each registered range | — | always on | — |
| The ring: an unread prediction frees its slot after its layer; a copy that cannot land in time is dropped; the copy stream syncs every 1024 copies | — | with the ring | — |
| `verify_parity` checks the deferred CPU verify kernels | — | test tool | — |
| The host K/V exchange runs on HIP where the lazy host copy is one address; a restore with the exchange on keeps no retained K/V | — | always on | — |

### Serve and config

| Change | Knob | Desktop / laptop | Proof |
| --- | --- | --- | --- |
| End-token floor: an end token below `tau` is replaced by the best other token, at most `k` times a request | `STRATA_EOS_MIN=<tau>[,<k>]` | `0.9,8` / `0.9,8` | no separate measurement |
| Picks that mix two scripts in a word or continue a word in another script are banned | `STRATA_SCRIPT_LOCK=1` | on / on | [2026-11-18-script-lock-universal-rtx5060](docs/bench-results/2026-11-18-script-lock-universal-rtx5060/README.md) (parity and quality, no speed claim) |
| Conversation disk tier: a parked conversation goes to a session file, a second tier of the RAM cache; an index finds the copy that covers a conversation; a write guard (no park of a continued conversation, a kept copy, the SSD write counter); parks across engine runs and on a service stop; only long replies; no `--mtp` needed | `STRATA_CONV_DISK_DIR`, `STRATA_CONV_DISK_KEEP`, `STRATA_CONV_DISK_MIN_REPLY`, `STRATA_CONV_DISK_BENCH` | off / off | no separate measurement |
| The conversation cache drops a conversation by a client key (`X-Strata-Conversation`, `POST /v1/conversations/drop`, `DROP <key>`), expires idle images and logs each eviction and re-read | `--conversation-cache-ttl <s>` | 7200 / 7200 | no separate measurement |
| No park for a prompt that continues the live conversation | `STRATA_PARK_CONTINUE` | 50 / off | no separate measurement |
| The serve settings below: a CJK ban, the main client first, an eager restart, the extras key, `logit_bias` for the end-token floor | see "Serve settings" | see the configs | no separate measurement |
| Serve: words-only loop check, a recovery tail, run log times, boolean strings, a doubled `</parameter>` ends at its first close; the STOP of a request that ends early never raises | — | always on | — |
| Diagnostics: each CPU-expert run runs again over warm caches, cold and hot ms a request | `STRATA_POOL_HOT_PROBE` | off / off | debugging |
| The tuner (`strata_control/tune_knobs.py`): arms for the fork levers on the cards they were measured on; arms for short follow-up reads judged on the follow-up metric; fixes of its RAM guard, its quick budget, its engine count, its base settings and its lib dirs | — | tool | — |

Besides these rows: commits of tests, docs, proof records and neutral renames.

The register `terminal/data/settings-register.json` lists every engine setting, ours included;
[docs/SETTINGS.md](docs/SETTINGS.md) lists the switches meant for people.

### Serve settings

The server reads these from the run config's `env` (the eager restart and the main-first hold also from its own
environment). They are outside the engine register, which scans the engine sources only.

| Setting | Value | Effect |
| --- | --- | --- |
| `STRATA_SERVE_CJK_BAN` | `1` | A request whose last human turn has no CJK letter, and that sends no `logit_bias`, bans every CJK token. |
| `STRATA_SERVE_MAIN_FIRST` | `<grace_s>[,<cap_s>[,<min_tokens>]]` | Holds other clients' requests while a main request runs and `grace_s` after it; a held request goes after `cap_s` (1800). Off with `--batch`. |
| `STRATA_SERVE_MAIN_UA` | a regex | The User-Agent of the main client (`^claude-cli/` when unset). |
| `STRATA_SERVE_EAGER_RESTART` | `1` | A dead engine starts again at once, not with the next request. |

## How the float tier works

1. `STRATA_EXPERT_MASK=<file>` names the experts each layer may route to. The router gives every other expert the
   logit -1e30, so the full model routes as a pruned model would. The expert arena reads only the masked experts.
2. `STRATA_FLOAT_BASE=<file>` names the base experts: they never leave. `--float-extras N` adds N slots a layer.
3. A shadow router sums each token's top-10 routing weights over all 512 experts into a demand table.
4. A round runs every 16 tokens, at a window boundary. It swaps the extras of least demand for the outside experts
   of most demand. An I/O thread reads the new expert into the free slot; a later round makes it routable. Decode never
   waits on a read.

"Kept mass" is the share of the full model's routing weight that the routable experts serve. On the earlier
IQ3_XXS model, with a 256-expert base and 37 extras, it rose from 0.83-0.87 (static mask) to 0.89-0.91 at the same
decode speed. These numbers were measured before the proof form and have no proof record. The boxes
now run 256 base experts with 22 extras on IQ3_XXS (desktop) and 44 on IQ2_XS (laptop). The laptop form has a proof
record: kept mass 0.902 over ~90K-token rows, 0.860 over six topic changes, 0.911 over 1.05 million live rounds.
Against a static mask of the same 300 experts, decode shows no gain or loss on the long answer (+3.5 % and −6.7 %
over two pairs); the rate over all answers is ~4 % lower in both pairs, which two pairs cannot settle
([2026-11-30-float-tier-kept-mass](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md)). The desktop form
is not measured.

The end-token floor: `STRATA_EOS_MIN=<tau>[,<k>]`. The model sometimes stops mid-text with an end token of
probability 0.25-0.89, while a clean end has 0.999 (median; not measured in a proof record). The floor replaces an
end token below `tau` with the best other token, at most `k` times a request. The desktop runs `0.9,8`.

## Measured on the test boxes

Each row is a kept change of a box's served configuration. The proof directories hold the rows, the scorer and the
method. A change without a proof record makes no claim here.

Desktop (RX 7800 XT 16 GB, HIP):

| Change | Result | Proof |
| --- | --- | --- |
| `STRATA_FUSE_CONVAB=1` (upstream setting) | +4.44 %, 95 % interval [+0.61, +8.26], 4 pairs at ~90K; served | [2026-11-16-fuse-convab-gfx1101](docs/bench-results/2026-11-16-fuse-convab-gfx1101/README.md) |
| `STRATA_ROUTE_TAIL_SKIP` 5 against 7 (upstream setting) | +5.13 %, [+0.90, +9.36], 4 pairs; the quality check holds | [2026-11-16-route-tail-skip-5-gfx1101](docs/bench-results/2026-11-16-route-tail-skip-5-gfx1101/README.md) |
| `STRATA_KV_HOST_LAZY=1` + `STRATA_KV_HOST_SHRINK=1` | 200K → 20K conversation: RssAnon −2.12 GiB; served | [2026-11-16-kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |

Laptop (RTX 5060 Laptop 8 GB, CUDA):

| Change | Result | Proof |
| --- | --- | --- |
| `STRATA_ROUTE_TAIL_SKIP` 5 against 6 (upstream setting) | +3.14 %, [+0.50, +5.78], 6 pairs; the quality check holds; served | [2026-11-16-route-tail-skip-5-rtx5060](docs/bench-results/2026-11-16-route-tail-skip-5-rtx5060/README.md) |
| `STRATA_KV_HOST_LAZY=1` + `STRATA_KV_HOST_SHRINK=1` | RssAnon −2.12 GiB, as on the desktop; served | [2026-11-16-kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| The ring: `STRATA_FS_RING=64`, `_AHEAD=2`, `STRATA_LOOKAHEAD_K=6`, `STRATA_FS_RING_INFLIGHT=2`, `--vram-reserve-mib 1095` | not proven: on the form of 17.11 the box runs +1.73 %, [+0.39, +3.06], 6 pairs, without it (decode, the prompt read flat); an earlier form measured +5.4 / +5.5 %. Off since 18.11: the box serves without it | [2026-11-17-fs-ring-rtx5060](docs/bench-results/2026-11-17-fs-ring-rtx5060/README.md) |
| No RoPE table | prefill +8.67 %, [+4.11, +13.23], 3 pairs; decode +1.23 %; served. On the desktop (HIP): no gain | [2026-11-17-rope-table-skip-rtx5060](docs/bench-results/2026-11-17-rope-table-skip-rtx5060/README.md) |
| `--short-read 32` (upstream) | a follow-up read −83 % (87 ms against ~520 ms at ~90K), 3 pairs; served | [2026-11-17-short-read-32-rtx5060](docs/bench-results/2026-11-17-short-read-32-rtx5060/README.md) |
| `STRATA_GDN_TC_ANY_SMS=1` | prompt prefill +2.78 %, 3 pairs at ~89K (95 % interval above the +1.8 % bar, quality gate PASS); served | [2026-11-26-gdn-tc-any-sms-rtx5060](docs/bench-results/2026-11-26-gdn-tc-any-sms-rtx5060/README.md) |
| `STRATA_HC_Q4=1` | decode +3.09 %, [+0.34, +5.83], 6 pairs at ~90K; a lossy switch: sampled text changes | [2026-11-20-hc-q4-rtx5060](docs/bench-results/2026-11-20-hc-q4-rtx5060/README.md) |
| `STRATA_HEAD_BESIDE_REFILL=1` with `--prefill-head-alias` | the prompt tail (refill and head back) 7.60 % shorter, 95 % interval of the cut [+0.66, +14.53], 6 pairs; served | [2026-11-17-head-beside-refill-rtx5060](docs/bench-results/2026-11-17-head-beside-refill-rtx5060/README.md) |
| The tuned DFlash2 drafter pack `strata1.q4_0-selq4` at `--draft-conf 0.7` against the stock pack at 0.8 (upstream packs) | decode +2.76 %, [+1.29, +4.23], 5 pairs at ~90K (the sequential stop read +2.44 %, [+1.16, +3.73]); served | [2026-11-30-dflash2-tuned-pack-rtx5060](docs/bench-results/2026-11-30-dflash2-tuned-pack-rtx5060/README.md) |
| `STRATA_POOL_SPIN_US=200` (upstream setting) | engine CPU a token −43.63 %, [−46.22, −41.04], 3 pairs at ~90K; decode held; served | [2026-11-30-pool-spin-200-rtx5060](docs/bench-results/2026-11-30-pool-spin-200-rtx5060/README.md) |
| The universal script lock (`STRATA_SCRIPT_LOCK=1`) | parity PASS, no speed claim; the quality gate PASS | [2026-11-18-script-lock-universal-rtx5060](docs/bench-results/2026-11-18-script-lock-universal-rtx5060/README.md) |

## Not in this fork

- Machine-specific parts: service units, run configs, build wrappers, bench chains, hipBLASLt tables.
- Expert masks and language tables: a good mask depends on your workload. `tools/make_masks.py` builds them from a
  routing trace of your own (docs/BUILD-FORK.md, step 5).
- Levers that measured neutral or worse on the test boxes.

## Support the fork

The fork is a one-person project tested on two home machines. Support pays for test hardware and runs.

Donations: [Boosty](https://boosty.to/dzubakin), one-time or monthly. Crypto:

| Coin | Network | Address |
|---|---|---|
| BTC | Bitcoin | `bc1qpq60zuacs5mw7g39e3hq8hxef2x8zfdhee30hq` |
| USDT | TRON (TRC-20) only | `TS7GATNUrhYnBGzJbpQHiUKygzQcoP7sAw` |
| TON | TON | `UQCZrDbMvfQGXc9YrIgePxoxxfehg-icryZAJ_6IHPDhvVmF` |

Send USDT only over TRC-20: a transfer on another network to this address is lost.

Strata itself is by Niko1221: support upstream at https://github.com/sponsors/Niko1221.

## License and credits

MIT, the same as upstream (see [LICENSE](LICENSE)). Strata is by Niko1221 and the Strata contributors.
