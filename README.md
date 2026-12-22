<h1 align="center">Strata Scoria</h1>

<p align="center"><b>The full 512-expert Qwen3.8-Flash-Next on a 16 GB or 8 GB graphics card and a 32-48 GB box.</b><br>
A float tier of MoE experts follows the conversation; every speed gain is measured with pairs and a 95 % interval.<br>
<b>Qwen4-35B-A3B too:</b> decode 120-185 tok/s at a ~90K-token prompt on the same two cards.</p>

<p align="center">
  <a href="https://github.com/dzubakin/strata-scoria/releases"><img src="https://img.shields.io/github/v/release/dzubakin/strata-scoria?include_prereleases&label=release&color=orange" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux-informational" alt="Platform: Linux">
  <img src="https://img.shields.io/badge/GPU-ROCm%20HIP%20%7C%20CUDA-informational" alt="GPU: ROCm HIP or CUDA">
  <a href="https://github.com/Niko1221/Strata"><img src="https://img.shields.io/badge/fork%20of-Niko1221%2FStrata%20v0.2.34-lightgrey" alt="Fork of Niko1221/Strata v0.2.34"></a>
</p>

<p align="center">
  <a href="#the-float-tier">Float tier</a> · <a href="#measured-against-stock-strata">Measured</a> ·
  <a href="#qwen4-35b-a3b">Qwen4-35B-A3B</a> · <a href="#ram-savings">RAM savings</a> · <a href="#quick-start"><b>Quick start</b></a> · <a href="#what-else-the-fork-changes">Other changes</a> ·
  <a href="#tested-hardware">Hardware</a> · <a href="#credits-and-support">Credits</a> ·
  <a href="#русский">Русский</a>
</p>

![Prefill and decode in tokens a second, stock v0.2.23 against Scoria, on the full 512-expert model at a ~90K-token prompt: the desktop, the laptop, and the laptop on the desktop's UD-IQ3_XXS file](docs/img/scoria-hero.svg)

**Measured against stock v0.2.23 at ~90K tokens:**

- RTX 5060 Laptop 8 GB: prefill 247-264 → 1119-1126 tok/s (×4.4), decode 52.2-56.9 → 60.1-68.7 tok/s (×1.19);
  3 pairs, 95 % interval.
- RX 7800 XT 16 GB: prefill 248 → 1873-1907 tok/s (×7.6), decode 11.4-15.2 → ≈ 63 tok/s (×4.1-5.5); one pair, no
  interval: stock cannot finish a row.
- The laptop on the desktop's UD-IQ3_XXS file: prefill 1101 tok/s, decode 56.3 tok/s. It is the higher-quality
  file: its experts are larger, so decode sits below the UD-IQ2_XS row above. One row, no stock arm
  ([proof](docs/bench-results/2026-12-03-iq3xxs-form-rtx5060/README.md)).

The float tier serves 0.90 of the full model's routing weight at ~90K
([proof](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md)).

Strata Scoria is a fork of [Strata](https://github.com/Niko1221/Strata), a local LLM engine, on its v0.2.34 release.
It is for one setup: a big mixture-of-experts model such as Qwen3.8-Flash-Next or
[Qwen4-35B-A3B](#qwen4-35b-a3b) on a consumer card with 8-16 GB of VRAM, on Linux. Every fork change is opt-in: with
no fork knob set, the engine behaves as upstream v0.2.34. It is not an official Strata release.

## The float tier

Qwen3.8-Flash-Next has 512 experts a layer. Its GGUF is 83.6 GB at UD-IQ3_XXS and 75.8 GB at UD-IQ2_XS: more than
the RAM of a 32 or 48 GB box. Stock Strata reads what does not fit from the SSD on every prompt. A pruned 256-expert
pack fits, but its router never sees the other half of the model.

The float tier keeps the full model and makes its resident part follow the text:

- **Base.** A fixed set of experts a layer (`STRATA_FLOAT_BASE`) stays resident and never leaves. On the test
  boxes it is the 256 experts a layer of the ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder: its authors' prune for
  code. Our own trace picks of a base and smaller bases did worse in our tests, so the base stays fixed
  ([why](FORK.md#why-the-coder-base-stays-fixed)).
- **Extras.** `--float-extras N` adds N slots a layer. They float: they hold the experts the conversation asks for
  now, such as code, prose or another language.
- **Shadow router.** It scores all 512 experts on every token and sums their routing weight into a demand table.
- **Swap rounds.** Every 16 tokens a round swaps the extras of least demand for the outside experts of most demand.
  An I/O thread reads the new expert from the SSD into a free slot, and a later round makes it routable. Decode never
  waits on a read.

![One layer of the laptop form: 256 base experts, 44 floating slots and 212 experts on the SSD; the swap round; the share of routed picks a resident expert serves in a trace replay](docs/img/float-tier.svg)

**One knob for any RAM size.** One slot a layer costs about 94 MiB at UD-IQ3_XXS (48 layers × 1.95 MiB an expert),
so 22 extras are ~2.0 GiB and 44 are ~4.1 GiB. Pick N so the serving engine leaves a few GiB of RAM available. The two
test boxes:

| | Desktop | Laptop |
| --- | --- | --- |
| RAM | 32 GB | 48 GB |
| Model on disk | UD-IQ3_XXS, 83.6 GB | UD-IQ2_XS with dense projections at Q6_K, 75.8 GB |
| Resident experts a layer | 256 + 22 of 512 | 256 + 44 of 512 |
| Engine resident memory, serving | 25.2 GiB, 4.5 GiB of RAM left available | 26.0 GiB |

**How often the resident set serves a pick.** A trace replay of the full UD-IQ2_XS routing on 20 prompts: the
laptop's 256 + 44 form serves 0.854 of the routed picks warm (0.807 from a cold start), against 0.747 for the best
fixed set of 256. It is a replay, not a bench: one model, one prompt set, no interval.

**How much of the model's routing weight it serves.** The laptop's form keeps 0.902 of the full model's routing
weight over ~90K-token rows, 0.860 over six topic changes and 0.911 over 1.05 million rounds of live use
([proof](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md)).

**Tune it to your workload.** The resident set is not tied to the Coder base: pin any number of experts, the
ones your own domain needs. Record a routing trace of your own prompts, then run `tools/make_masks.py`
([docs/BUILD-FORK.md](docs/BUILD-FORK.md#5-make-the-expert-masks), step 5). Keep the Coder base with `--base` and
rank the extras by your trace. Then pick one way to serve more of the model:

- more floating slots, `--float-extras N`: the measured way;
- more pinned experts: the base plus the top N of your trace as one static mask, with no swap rounds;
- a whole base from your trace, `--base-size B`.

Each slot a layer costs ~94 MiB of RAM at UD-IQ3_XXS. The last two ways have replay numbers only:
[tune it to your workload](FORK.md#tune-it-to-your-workload). More: [the float tier in
FORK.md](FORK.md#the-float-tier-the-full-model-on-a-32-gb-ram-box) and [how it works](FORK.md#how-the-float-tier-works).

## Measured against stock Strata

The base of every row is unmodified stock Strata v0.2.23 on the same box, model and prompt (~90K tokens). The fork
side is the box's served configuration: the float tier, the fork's memory knobs and the tuned upstream settings
together. Each proof directory holds the rows, the scorer and the method. These rows were measured on the v0.2.23
base (release v0.2.23-scoria.1); they are not re-measured after the v0.2.26 merge.

| Box and model | Stock v0.2.23 | Scoria | Gain | Proof |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP; full 512-expert UD-IQ3_XXS | loads only with `--resident-budget-gib 15`, swaps 8.5 GiB by the third answer; prefill 248 tok/s, decode 11.4-15.2 tok/s | prefill 1873-1907 tok/s, decode ≈ 63 tok/s, no swap growth | prefill ≈ 7.6×, decode 4.1-5.5×; one pair, no interval: stock cannot finish a row | [fork-vs-stock-gfx1101](docs/bench-results/2026-11-30-fork-vs-stock-gfx1101/README.md) |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA; full 512-expert UD-IQ2_XS, dense projections at Q6_K | prefill 247-264 tok/s, decode 52.2-56.9 tok/s, RSS 40-41 GiB | prefill 1119-1126 tok/s, decode 60.1-68.7 tok/s, RSS 28 GiB | prefill ~4.4×, decode +19 % (stock −16.13 %, 95 % interval [−27.24, −5.01]); 3 pairs | [fork-vs-stock-rtx5060](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md) |
| RTX 5060 Laptop 8 GB; 256-expert coder (IQ1_M), `--float-extras 0` | decode 50.0-50.3 tok/s, prefill 566-573 tok/s | decode 57.0-59.0 tok/s, prefill 1126-1135 tok/s | decode ×1.15 (paired +11.7 %, [+1.9, +21.4]), prefill ×1.99; 3 runs an arm | [FORK.md](FORK.md#minimum-hardware-for-the-256-expert-base) |
| RX 7800 XT 16 GB; 256-expert coder (IQ1_M), `--float-extras 0` | decode 62.9-66.0 tok/s, prefill 1949-1951 tok/s, 28.5 GiB peak RSS | decode 65.4-66.5 tok/s, prefill 1911-1927 tok/s, 24.9 GiB peak RSS | speed matches (decode +3.0 %, [−3.3, +9.3], not proven); 3.6 GiB less peak RSS | [FORK.md](FORK.md#minimum-hardware-for-the-256-expert-base) |

![Prefill and decode in tokens a second, stock v0.2.23 against Scoria, for the two 256-expert coder rows above](docs/img/scoria-vs-stock.svg)

The chart at the top of this page draws the first two rows. The large gaps of the first two rows come from stock streaming the 512-expert model from the SSD; a 256-expert model
fits in RAM, and there the fork's gain is the laptop's prompt read and the desktop's memory. Each kept change on its
own, with its pairs and interval: [FORK.md](FORK.md#measured-on-the-test-boxes). Changes that measured neutral or
worse are listed there as such.

Both arms of a row read the same weights: the same GGUF, the same 8-bit K/V cache; a lower quant is a fit choice and
moves both alike. The exact files with their SHA-256, the laptop's dense-Q6_K step, the masks and the served
settings: [Reproduce the served forms](FORK.md#reproduce-the-served-forms).

## Qwen4-35B-A3B

Since the v0.2.26 merge the fork also serves Qwen4-35B-A3B, upstream's `q4_lite` model: 40 layers of 256 experts,
8 routed a token. Both test boxes run it every day as their local coding model, on Unsloth's UD-IQ4_XS GGUF. Build
with `-DSTRATA_GEOMETRY=q4_lite` and prepare the model by upstream's [docs/QWEN4_35B.md](docs/QWEN4_35B.md): the
40-block trunk view, its pack, and shard 2 as `--ple-gguf`. The float tier and the expert masks are for the
512-expert model and stay off here.

One stream at a ~90K-token prompt, UD-IQ4_XS, 8-bit K/V cache, DFlash2 drafting; measured on the v0.2.26 base, the last two
rows on this v0.2.34 line:

| Box | Form | Prefill tok/s | Decode tok/s | Read |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP | the served form before the flags below | 2086-2130 | 87.7-95.0 | rows of one bench, no pair |
| RX 7800 XT | plus `STRATA_ATTN_LANECELL=0 STRATA_ATTN_PRE75=1` | 2023-2075 | 101.2-106.1 | decode +11.49 %, [+5.28, +17.71]; prefill −0.75 %, [−4.27, +2.77]; 3 pairs |
| RX 7800 XT | plus `STRATA_ROUTE_WIN=1`: the served form now | | 105.9-111.7 | `STRATA_ROUTE_WIN=1` alone: decode +4.76 %, 8 pairs |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA | the served form | 1824-1826 ⚠ | 101.5-112.9 ⚠ | rows of one bench, no pair |
| RX 7800 XT | v0.2.34: the served form now, lossy switches on | 2370-2375 | 119.6-143.0 | 2 starts, 3 answers each, no pair |
| RTX 5060 Laptop | v0.2.34: the served form now, lossy switches on, `--max-context 131072`, GPU power up to 115 W | 4918-4954 | 141.3-184.5 | 2 starts, 4 answers each, no pair |

The lossy switches of the v0.2.34 rows: `STRATA_ROUTE_TAIL_SKIP=3` and `STRATA_SPEC_FLY=0.1` on both boxes,
`STRATA_ECHOROUTE=res` on the laptop. With all of them off and no RAM cap: decode 114.1-140.0 tok/s on the desktop
(1 start), 112.2-130.8 tok/s on the laptop (2 starts); prefill stays.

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
  that did not fit turns the tier's VRAM swap rounds onto a helper thread by itself, as `--adapt-async 1` does. On the
  laptop at a ~90K-token prompt, the served form under a 22 GiB cap: decode +6.2 %, [+3.2, +9.3], 5 pairs; prefill
  flat. Under 16 GiB: decode +10.9 %, [−1.5, +23.3], 3 pairs; prefill −1.9 %. The default form at 22 GiB gains
  nothing (−0.5 %, 3 pairs). With no cap the switch stays off. `--adapt-async 0` or `STRATA_ADAPT_ASYNC=0` keeps the
  blocking tier. The expert arena's room check counts the lazy K/V copy's growth up to `--max-context`, so a capped
  form sizes its context: under 22 GiB, `--max-context 262144` keeps the arena (decode 172 tok/s, prefill 4930 tok/s);
  the full 371712 falls back to the RAM copy (decode 166 tok/s, prefill 4494 tok/s). The rows are not in this
  repository.

## RAM savings

Host RAM decides whether a big MoE model fits a 32-48 GB box at all, so the fork measures it like speed. Each row is a
before/after pair on the same box, model and prompt; a row without its pair makes no claim here.

| Model and box | Change | RAM before → after | Speed | Proof |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next, full 512-expert UD-IQ2_XS; RTX 5060 Laptop 8 GB, 48 GB RAM | the whole served fork form against stock v0.2.23, ~90K-token prompt | peak process RSS 39.9-41.2 → 28.1-28.2 GiB (≈ −12 GiB) | faster too: decode ×1.19, prefill ×4.4 | [fork-vs-stock-rtx5060](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md) |
| Qwen3.8-Flash-Next; RX 7800 XT 16 GB, 32 GB RAM | `STRATA_KV_HOST_SHRINK=1` on top of `STRATA_KV_HOST_LAZY=1`: a 20K-token turn after a 200K one | RssAnon 27.15 → 25.03 GiB (−2.12); available RAM +2.2 GiB | a RAM lever, no speed claim | [kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| Qwen3.8-Flash-Next; RTX 5060 Laptop 8 GB, 48 GB RAM | the same | RssAnon 28.07 → 25.95 GiB (−2.12); available RAM +2.07 GiB | the 20K answer 18 s → 19 s, the 200K one 195 s → 194 s | [kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| Qwen4-35B-A3B UD-IQ4_XS; RTX 5060 Laptop 8 GB, 48 GB RAM | `--ple-io direct` (upstream setting): the engine reads the PLE table from disk instead of mapping it | peak process RSS 34.36 → 23.66 GiB (−10.7) at a ~90K-token prompt | prefill −1.33 %, [−1.45, −1.20]; decode held: +2.98 %, [−1.35, +7.31], inside the bench's 3.1 % A/A spread; 3 pairs | rows not in this repository |
| Qwen4-35B-A3B UD-IQ4_XS; RX 7800 XT 16 GB, 32 GB RAM | `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1` | process RSS idle after a ~90K-token turn 23.11 → 20.71 GiB (−2.40); at start 22.65 → 20.23 GiB | no cost seen: decode 107.4 → 111.5 tok/s, prefill 2086.8 → 2082.7 tok/s; one row an arm, no interval | rows not in this repository |

The `--ple-io direct` saving is file-backed: the mapped PLE pages were ones the kernel can drop, so available RAM
stays the same (19.65 → 19.70 GiB). It takes ~11 GiB out of the engine's resident set, not out of the page cache.
The KV rows are anonymous memory the engine gives back to the system. Each lever is on in its box's served form.

## Quick start

Scoria ships as source: the release has no binaries. Build the engine for your card
([docs/BUILD-FORK.md](docs/BUILD-FORK.md) has the details and the checks):

```sh
git clone https://github.com/dzubakin/strata-scoria.git
cd strata-scoria

# AMD (tested on gfx1101): put your card's architecture in CMAKE_HIP_ARCHITECTURES
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DSTRATA_MMQ=ON -DSTRATA_PREFILL_MMQ=ON
cmake --build build-hip --target strata -j4

# NVIDIA (tested on sm_120, CUDA 13): put your card's compute capability in CMAKE_CUDA_ARCHITECTURES
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON
cmake --build build-cuda --target strata -j8
```

Then:

1. Prepare the model with the upstream setup and point the run config's `exe` at your build
   ([BUILD-FORK.md §4](docs/BUILD-FORK.md#4-prepare-the-model)).
2. Build the expert masks from a routing trace of your workload ([§5](docs/BUILD-FORK.md#5-make-the-expert-masks)).
3. Start with the float tier off, then turn it on and size `--float-extras` to your RAM
   ([docs/FORK-GUIDE.md](docs/FORK-GUIDE.md); the reference configurations of both test boxes are in its §4).

## What else the fork changes

- **Memory and VRAM for 8 and 16 GB cards.** A lazy K/V host copy that gives its pages back to a shorter
  conversation (RssAnon −2.12 GiB after a 200K → 20K turn, [proof](docs/bench-results/2026-11-16-kv-host-shrink/README.md));
  a float arena that fits the room under a cgroup memory limit; `STRATA_VRAM_ONLY_MIB`, which keeps the hottest
  cached experts in VRAM so the IQ3_XXS model fits a 16 GB card (no speed claim).
- **Speed levers.** No RoPE table when the native rope computes the angles (laptop prefill +8.67 %,
  [+4.11, +13.23]); the split GDN scan of the prompt read on a card under 48 SMs (laptop prefill +2.78 %); the draft
  head loaded beside the expert refill (the prompt tail 7.60 % shorter). Each has its proof directory.
- **Serve.** An end-token floor against early stops (`STRATA_EOS_MIN`), a script lock against words that mix two
  scripts (parity and quality pass), a conversation disk tier, a CJK ban, a main-client-first hold and an eager
  restart. A client drops its parked conversation by its own key (`X-Strata-Conversation`,
  `POST /v1/conversations/drop`); `--conversation-cache-ttl` expires idle ones; the log names every eviction.
- **Fixes.** Among them: `lm_run` takes the pack's expert count, `--prefill-head-alias` works with DFlash2 and
  restores the output head, and the serve stop bound runs on every backend.

Every change with its knob, its value on each test box and its proof: [FORK.md](FORK.md#what-the-fork-changes).

## Tested hardware

- Desktop: Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, Ryzen 5 5600X, 32 GB RAM, NVMe SSD, Linux. The card runs at
  a −175 mV GFX offset under a 190 W power cap.
- Laptop: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Ryzen 7 250, 48 GB RAM, Linux.
- Models: Qwen3.8-Flash-Next, 512 experts a layer; Qwen4-35B-A3B, 256 experts a layer. The expert mask code runs
  only for a 512-expert model.
- Not tested: the SYCL and Metal builds, Windows.

## Credits and support

Strata is by Niko1221 and the Strata contributors; Scoria keeps its MIT license ([LICENSE](LICENSE)) and takes each
upstream release by a merge ([docs/FORK-SYNC.md](docs/FORK-SYNC.md)). The fork's own work is
[its commits over v0.2.34](https://github.com/dzubakin/strata-scoria/compare/v0.2.34...main). GitHub's contributor
list shows the upstream authors first: the fork keeps the whole upstream history, so each upstream release merges
cleanly.

- A bug in fork-only code (the float tier and the changes in [FORK.md](FORK.md)):
  [this repository's issues](https://github.com/dzubakin/strata-scoria/issues). A bug that stock Strata shows too:
  [upstream's issues](https://github.com/Niko1221/Strata/issues). A vulnerability: [SECURITY.md](.github/SECURITY.md).
- Support the fork: [FORK.md](FORK.md#support-the-fork). Support upstream:
  [GitHub Sponsors of Niko1221](https://github.com/sponsors/Niko1221).
- The upstream README and docs: [Niko1221/Strata](https://github.com/Niko1221/Strata#readme).

---

## Русский

<p align="center">
  <a href="#плавающий-ярус">Плавающий ярус</a> · <a href="#замеры-против-стокового-strata">Замеры</a> ·
  <a href="#qwen4-35b-a3b-1">Qwen4-35B-A3B</a> · <a href="#экономия-ram">Экономия RAM</a> · <a href="#быстрый-старт"><b>Быстрый старт</b></a> · <a href="#что-ещё-меняет-форк">Другие изменения</a> ·
  <a href="#проверенное-железо">Железо</a> · <a href="#авторы-и-поддержка">Авторы</a>
</p>

**Полная Qwen3.8-Flash-Next на 512 экспертов на видеокарте 16 GB или 8 GB и машине с 32-48 GB RAM.** Плавающий
ярус экспертов MoE следует за разговором. Каждый прирост скорости измерен парами и 95 % интервалом.
**Qwen4-35B-A3B тоже:** decode 120-185 tok/s на промпте ~90K токенов на тех же двух видеокартах.

![Prefill и decode в токенах в секунду, стоковый v0.2.23 против Scoria, полная модель на 512 экспертов, промпт ~90K токенов: десктоп, ноутбук и ноутбук на файле UD-IQ3_XXS десктопа](docs/img/scoria-hero.svg)

**Замеры против стокового v0.2.23 на ~90K токенов:**

- RTX 5060 Laptop 8 GB: prefill 247-264 → 1119-1126 tok/s (×4.4), decode 52.2-56.9 → 60.1-68.7 tok/s (×1.19);
  3 пары, 95 % интервал.
- RX 7800 XT 16 GB: prefill 248 → 1873-1907 tok/s (×7.6), decode 11.4-15.2 → ≈ 63 tok/s (×4.1-5.5); одна пара, без
  интервала: стоковый движок не может закончить прогон.
- Ноутбук на файле UD-IQ3_XXS десктопа: prefill 1101 tok/s, decode 56.3 tok/s. Это файл выше качеством: его эксперты
  крупнее, поэтому decode ниже, чем в замере UD-IQ2_XS выше. Один замер, без замера стокового движка
  ([данные, англ.](docs/bench-results/2026-12-03-iq3xxs-form-rtx5060/README.md)).

Плавающий ярус обслуживает 0.90 веса маршрутизации полной модели на ~90K
([данные, англ.](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md)).

Strata Scoria — форк [Strata](https://github.com/Niko1221/Strata), локального движка LLM, на его релизе v0.2.34.
Форк сделан под одну задачу: большая модель mixture-of-experts, например Qwen3.8-Flash-Next или
[Qwen4-35B-A3B](#qwen4-35b-a3b-1), на потребительской видеокарте с 8-16 GB VRAM, на Linux. Каждое изменение форка
включается явно: если ни одна настройка форка не задана, движок ведёт себя как upstream v0.2.34. Это не официальный
релиз Strata.

### Плавающий ярус

У Qwen3.8-Flash-Next 512 экспертов на слой. Её GGUF весит 83.6 GB в UD-IQ3_XXS и 75.8 GB в UD-IQ2_XS. Это больше
RAM машины на 32 или 48 GB. Стоковый Strata на каждом промпте читает с SSD то, что не влезло. Обрезанный пак на 256
экспертов влезает, но его роутер никогда не видит вторую половину модели.

Плавающий ярус (float tier) сохраняет полную модель, а её резидентная часть следует за текстом:

- **База.** Фиксированный набор экспертов на слой (`STRATA_FLOAT_BASE`) всегда в памяти и никогда не выгружается. На
  тестовых машинах это 256 экспертов на слой из ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder: обрезка авторов под
  код. Наши собственные базы по трассе и базы меньшего размера в наших тестах вышли хуже, поэтому база фиксирована
  ([почему, англ.](FORK.md#why-the-coder-base-stays-fixed)).
- **Extras.** `--float-extras N` добавляет N слотов на слой. Они плавают: держат тех экспертов, которых разговор
  просит сейчас, например код, прозу или другой язык.
- **Теневой роутер.** Он оценивает все 512 экспертов на каждом токене и суммирует их вес маршрутизации в таблицу
  спроса.
- **Раунды замены.** Каждые 16 токенов раунд меняет extras с наименьшим спросом на внешних экспертов с наибольшим.
  Поток I/O читает нового эксперта с SSD в свободный слот, и следующий раунд делает его доступным роутеру. Decode
  никогда не ждёт чтения.

![Один слой формы ноутбука: 256 базовых экспертов, 44 плавающих слота и 212 экспертов на SSD; раунд замены; доля выбранных роутером экспертов, которые обслуживает резидентный эксперт, в replay трассы](docs/img/float-tier.svg)

**Одна настройка для любого объёма RAM.** Один слот на слой стоит около 94 MiB в UD-IQ3_XXS (48 слоёв × 1.95 MiB на
эксперта), поэтому 22 extras — это ~2.0 GiB, а 44 — ~4.1 GiB. Выберите N так, чтобы при работающем движке оставалось
несколько GiB свободной RAM. Две тестовые машины:

| | Десктоп | Ноутбук |
| --- | --- | --- |
| RAM | 32 GB | 48 GB |
| Модель на диске | UD-IQ3_XXS, 83.6 GB | UD-IQ2_XS с плотными проекциями в Q6_K, 75.8 GB |
| Резидентных экспертов на слой | 256 + 22 из 512 | 256 + 44 из 512 |
| Резидентная память движка при работе | 25.2 GiB, свободно 4.5 GiB RAM | 26.0 GiB |

**Как часто резидентный набор обслуживает выбор роутера.** Replay трассы полной маршрутизации UD-IQ2_XS на 20
промптах: форма ноутбука 256 + 44 обслуживает 0.854 выборов в прогретом состоянии (0.807 с холодного старта), против
0.747 у лучшего фиксированного набора из 256. Это replay, а не бенчмарк: одна модель, один набор промптов, без
интервала.

**Какую долю веса маршрутизации модели он обслуживает.** Форма ноутбука сохраняет 0.902 веса маршрутизации полной
модели на прогонах ~90K токенов, 0.860 на шести сменах темы и 0.911 на 1.05 миллиона раундов живой работы
([данные, англ.](docs/bench-results/2026-11-30-float-tier-kept-mass/README.md)).

**Настройте под свою нагрузку.** Резидентный набор не привязан к базе Coder: закрепите любое число экспертов,
тех, что нужны именно в вашей области. Запишите трассу маршрутизации своих промптов, затем запустите `tools/make_masks.py`
([docs/BUILD-FORK.md, англ.](docs/BUILD-FORK.md#5-make-the-expert-masks), шаг 5). Оставьте базу Coder через
`--base` и ранжируйте extras по своей трассе. Затем выберите один способ обслужить большую часть модели:

- больше плавающих слотов, `--float-extras N`: измеренный способ;
- больше закреплённых экспертов: база плюс верхние N из вашей трассы одной статической маской, без раундов замены;
- целая база из вашей трассы, `--base-size B`.

Каждый слот на слой стоит ~94 MiB RAM в UD-IQ3_XXS. У последних двух способов есть только цифры replay:
[tune it to your workload (англ.)](FORK.md#tune-it-to-your-workload). Подробнее: [плавающий ярус в FORK.md
(англ.)](FORK.md#the-float-tier-the-full-model-on-a-32-gb-ram-box) и [как он работает (англ.)](FORK.md#how-the-float-tier-works).

### Замеры против стокового Strata

База каждого замера — немодифицированный стоковый Strata v0.2.23 на той же машине, модели и промпте (~90K токенов).
Сторона форка — рабочая конфигурация машины: плавающий ярус, параметры памяти форка и настроенные параметры upstream
вместе. В каждой папке данных лежат прогоны, скрипт подсчёта и метод. Эти замеры сняты на базе v0.2.23 (релиз
v0.2.23-scoria.1); после merge v0.2.26 их не переснимали.

| Машина и модель | Стоковый v0.2.23 | Scoria | Прирост | Данные (англ.) |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP; полная UD-IQ3_XXS на 512 экспертов | грузится только с `--resident-budget-gib 15`, к третьему ответу 8.5 GiB в swap; prefill 248 tok/s, decode 11.4-15.2 tok/s | prefill 1873-1907 tok/s, decode ≈ 63 tok/s, swap не растёт | prefill ≈ 7.6×, decode 4.1-5.5×; одна пара, без интервала: стоковый движок не может закончить прогон | [fork-vs-stock-gfx1101](docs/bench-results/2026-11-30-fork-vs-stock-gfx1101/README.md) |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA; полная UD-IQ2_XS на 512 экспертов, плотные проекции в Q6_K | prefill 247-264 tok/s, decode 52.2-56.9 tok/s, RSS 40-41 GiB | prefill 1119-1126 tok/s, decode 60.1-68.7 tok/s, RSS 28 GiB | prefill ~4.4×, decode +19 % (сток −16.13 %, 95 % интервал [−27.24, −5.01]); 3 пары | [fork-vs-stock-rtx5060](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md) |
| RTX 5060 Laptop 8 GB; coder на 256 экспертов (IQ1_M), `--float-extras 0` | decode 50.0-50.3 tok/s, prefill 566-573 tok/s | decode 57.0-59.0 tok/s, prefill 1126-1135 tok/s | decode ×1.15 (в парах +11.7 %, [+1.9, +21.4]), prefill ×1.99; 3 прогона на вариант | [FORK.md](FORK.md#minimum-hardware-for-the-256-expert-base) |
| RX 7800 XT 16 GB; coder на 256 экспертов (IQ1_M), `--float-extras 0` | decode 62.9-66.0 tok/s, prefill 1949-1951 tok/s, пиковый RSS 28.5 GiB | decode 65.4-66.5 tok/s, prefill 1911-1927 tok/s, пиковый RSS 24.9 GiB | скорость совпадает (decode +3.0 %, [−3.3, +9.3], не доказано); пиковый RSS на 3.6 GiB меньше | [FORK.md](FORK.md#minimum-hardware-for-the-256-expert-base) |

![Prefill и decode в токенах в секунду, стоковый v0.2.23 против Scoria, для двух строк coder на 256 экспертов выше](docs/img/scoria-vs-stock.svg)

Первый график этого раздела рисует первые две строки. Большой разрыв в первых двух строках идёт от того, что стоковый
движок читает модель на 512 экспертов с SSD. Модель на 256 экспертов влезает в RAM, и там выигрыш форка — чтение
промпта на ноутбуке и память на десктопе. Каждое принятое изменение по отдельности, с его парами и интервалом:
[FORK.md (англ.)](FORK.md#measured-on-the-test-boxes). Изменения, которые в замерах вышли нейтральными или хуже,
перечислены там же как таковые.

Оба варианта замера читают одни и те же веса: тот же GGUF, тот же 8-битный K/V-кэш. Более низкий квант — это выбор под
объём памяти, и он сдвигает оба варианта одинаково. Точные файлы с их SHA-256, шаг плотного Q6_K на ноутбуке, маски и
рабочие настройки: [Reproduce the served forms (англ.)](FORK.md#reproduce-the-served-forms).

### Qwen4-35B-A3B

После merge v0.2.26 форк обслуживает и Qwen4-35B-A3B, модель `q4_lite` из upstream: 40 слоёв по 256 экспертов,
8 экспертов на токен. Обе тестовые машины каждый день работают на ней как на локальной модели для кода, на GGUF
UD-IQ4_XS от Unsloth. Соберите движок с `-DSTRATA_GEOMETRY=q4_lite` и подготовьте модель по
[docs/QWEN4_35B.md из upstream (англ.)](docs/QWEN4_35B.md): вид trunk на 40 блоков, его пак и второй шард как
`--ple-gguf`. Плавающий ярус и маски экспертов сделаны для модели на 512 экспертов, здесь они выключены.

Один поток на промпте ~90K токенов, UD-IQ4_XS, 8-битный K/V-кэш, черновики DFlash2; замерено на базе v0.2.26, две последние
строки — на этой линии v0.2.34:

| Машина | Конфигурация | Prefill tok/s | Decode tok/s | Замер |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP | рабочая конфигурация до флагов ниже | 2086-2130 | 87.7-95.0 | прогоны одного замера, без пар |
| RX 7800 XT | плюс `STRATA_ATTN_LANECELL=0 STRATA_ATTN_PRE75=1` | 2023-2075 | 101.2-106.1 | decode +11.49 %, [+5.28, +17.71]; prefill −0.75 %, [−4.27, +2.77]; 3 пары |
| RX 7800 XT | плюс `STRATA_ROUTE_WIN=1`: рабочая конфигурация сейчас | | 105.9-111.7 | `STRATA_ROUTE_WIN=1` отдельно: decode +4.76 %, 8 пар |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA | рабочая конфигурация | 1824-1826 ⚠ | 101.5-112.9 ⚠ | прогоны одного замера, без пар |
| RX 7800 XT | v0.2.34: рабочая конфигурация сейчас, ключи с потерями включены | 2370-2375 | 119.6-143.0 | 2 запуска по 3 ответа, без пар |
| RTX 5060 Laptop | v0.2.34: рабочая конфигурация сейчас, ключи с потерями включены, `--max-context 131072`, мощность GPU до 115 W | 4918-4954 | 141.3-184.5 | 2 запуска по 4 ответа, без пар |

Ключи с потерями в строках v0.2.34: `STRATA_ROUTE_TAIL_SKIP=3` и `STRATA_SPEC_FLY=0.1` на обеих машинах,
`STRATA_ECHOROUTE=res` на ноутбуке. Без них и без лимита RAM: decode 114.1-140.0 tok/s на десктопе (1 запуск) и
112.2-130.8 tok/s на ноутбуке (2 запуска); prefill прежний.

⚠ Замерено на сборке, которая на один коммит движка старше итогового состояния релиза v0.2.26. Этот коммит меняет путь
черновиков, который при этих настройках не работает (окно lookup больше 8 строк).

На v0.2.28 каждая машина прошла замер паритета: новая сборка против сборки v0.2.26 в той же рабочей конфигурации.
Десктоп показывает то же: decode +0.14 %, [−1.95, +2.24], prefill −0.19 %, [−1.51, +1.14], 11 пар. Ноутбук читает
промпт быстрее: prefill +4.78 %, [+4.72, +4.84], 6 пар, за счёт `STRATA_PF_FUSED_KQD` — в v0.2.28 upstream включает его
по умолчанию на sm_120; decode не доказан ни в одну сторону (−1.03 %, [−2.38, +0.32]). Ноутбук работает на v0.2.28 с
`STRATA_GU_NT512=0 STRATA_GR_DOWN_RPW=4` (параметры upstream; decode +0.18 %, [−2.30, +2.66], 6 пар, не доказано).

Видеокарта десктопа работает с андервольтом (смещение GFX −175 mV) под лимитом мощности 190 W (сток 212 W), поэтому
держит частоты выше стоковой карты. Стоковая карта может показать меньше; это не замерено. Все три флага — переключатели
upstream; в таблице замеры форка на gfx1101. `STRATA_ROUTE_WIN=1` на gfx1101 не побитово точен, поэтому перед
включением он прошёл гейт качества: задачи по коду, ответы на русском, смешанные алфавиты.

Что форк добавляет для этой модели:

- **Черновики DFlash2.** Драфтер принимает формы Qwen4: 16 голов запроса и 2 головы K/V, ширина скрытого слоя 2048.
  [QWEN4_35B.md §13 из upstream (англ.)](docs/QWEN4_35B.md#13-dflash2-through-the-server-opt-in-nvidia-drafting-config-chosen-packs-and-the-qwen4-tap)
  называл этот порт блокером; с v0.2.29 upstream поставляет свой порт для NVIDIA. Драфтер — чекпойнт RadixArk Qwen4-35B-A3B-Dflash2, упакованный
  `terminal/tools/dflash2_pack.py` (там же §11), с `--draft-tap block-input --draft-conf 0.3`. На ноутбуке: decode +9.56 %,
  [+7.19, +11.94], против драфтера MTP на ~90K; 6 пар ⚠.
- **Жадный запрет CJK.** `STRATA_SERVE_CJK_BAN=1` защищает жадный запрос, если его последний ход не содержит и не
  просит текст CJK. Тогда ни модель, ни draft-голова MTP не выбирают токен CJK. `STRATA_BAN_IDS` задаёт файл с id.
- **`STRATA_IQ256_ON_512`.** Строки gate/up экспертов IQ4_XS идут через ядра AVX-2 на процессоре с AVX-512.
  Включается явно; рабочие конфигурации его не включают.
- **Параметры памяти форка работают и здесь.** Десктоп работает с `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1
  STRATA_VRAM_ONLY_MIB=1400`. Кэш разговоров держит в RAM два разговора на обеих машинах.
- **Асинхронный адаптивный ярус под лимитом RAM.** Лимит cgroup при старте, `--memory-limit-mib` или арена экспертов,
  которая не влезла, сами переводят раунды подкачки яруса в VRAM на отдельный поток, как `--adapt-async 1`. На
  ноутбуке при промпте ~90K, рабочая форма под лимитом 22 GiB: decode +6.2 %, [+3.2, +9.3], 5 пар; prefill не
  меняется. Под 16 GiB: decode +10.9 %, [−1.5, +23.3], 3 пары; prefill −1.9 %. Форма по умолчанию при 22 GiB ничего
  не выигрывает (−0.5 %, 3 пары). Без лимита переключатель не срабатывает. `--adapt-async 0` или
  `STRATA_ADAPT_ASYNC=0` оставляют блокирующий ярус. Проверка места под арену экспертов учитывает рост ленивой копии
  K/V до `--max-context`, поэтому форма под лимитом подбирает контекст: под 22 GiB `--max-context 262144` сохраняет
  арену (decode 172 tok/s, prefill 4930 tok/s); полный 371712 уходит на копию в RAM (decode 166 tok/s, prefill
  4494 tok/s). Строк замеров нет в этом репозитории.

### Экономия RAM

От объёма RAM зависит, влезет ли большая модель MoE на машину с 32-48 GB вообще, поэтому форк замеряет память так же,
как скорость. Каждая строка — пара «до/после» на той же машине, модели и промпте; строка без пары здесь ничего не
утверждает.

| Модель и машина | Изменение | RAM до → после | Скорость | Данные (англ.) |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next, полная UD-IQ2_XS на 512 экспертов; RTX 5060 Laptop 8 GB, 48 GB RAM | вся рабочая конфигурация форка против стокового v0.2.23, промпт ~90K токенов | пиковый RSS процесса 39.9-41.2 → 28.1-28.2 GiB (≈ −12 GiB) | и быстрее: decode ×1.19, prefill ×4.4 | [fork-vs-stock-rtx5060](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md) |
| Qwen3.8-Flash-Next; RX 7800 XT 16 GB, 32 GB RAM | `STRATA_KV_HOST_SHRINK=1` поверх `STRATA_KV_HOST_LAZY=1`: ход на 20K токенов после хода на 200K | RssAnon 27.15 → 25.03 GiB (−2.12); доступная RAM +2.2 GiB | параметр памяти, на скорость не претендует | [kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| Qwen3.8-Flash-Next; RTX 5060 Laptop 8 GB, 48 GB RAM | то же | RssAnon 28.07 → 25.95 GiB (−2.12); доступная RAM +2.07 GiB | ответ на 20K 18 с → 19 с, на 200K 195 с → 194 с | [kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| Qwen4-35B-A3B UD-IQ4_XS; RTX 5060 Laptop 8 GB, 48 GB RAM | `--ple-io direct` (параметр upstream): движок читает таблицу PLE с диска, а не отображает её в память | пиковый RSS процесса 34.36 → 23.66 GiB (−10.7) на промпте ~90K токенов | prefill −1.33 %, [−1.45, −1.20]; decode держится: +2.98 %, [−1.35, +7.31], внутри разброса A/A замера 3.1 %; 3 пары | прогонов нет в репозитории |
| Qwen4-35B-A3B UD-IQ4_XS; RX 7800 XT 16 GB, 32 GB RAM | `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1` | RSS процесса в простое после хода ~90K токенов 23.11 → 20.71 GiB (−2.40); на старте 22.65 → 20.23 GiB | потерь не видно: decode 107.4 → 111.5 tok/s, prefill 2086.8 → 2082.7 tok/s; один прогон на вариант, без интервала | прогонов нет в репозитории |

Экономия `--ple-io direct` — файловые страницы: отображённые страницы PLE ядро может сбросить, поэтому доступная RAM
не меняется (19.65 → 19.70 GiB). Из резидентного набора движка уходит ~11 GiB, из страничного кэша — нет. Строки K/V —
анонимная память, которую движок отдаёт системе. Каждый параметр включён в рабочей конфигурации своей машины.

### Быстрый старт

Scoria поставляется исходниками: в релизе нет бинарников. Соберите движок под свою видеокарту
([docs/BUILD-FORK.md, англ.](docs/BUILD-FORK.md) — подробности и проверки):

```sh
git clone https://github.com/dzubakin/strata-scoria.git
cd strata-scoria

# AMD (tested on gfx1101): put your card's architecture in CMAKE_HIP_ARCHITECTURES
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DSTRATA_MMQ=ON -DSTRATA_PREFILL_MMQ=ON
cmake --build build-hip --target strata -j4

# NVIDIA (tested on sm_120, CUDA 13): put your card's compute capability in CMAKE_CUDA_ARCHITECTURES
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON
cmake --build build-cuda --target strata -j8
```

Для AMD впишите архитектуру своей карты в `CMAKE_HIP_ARCHITECTURES`, для NVIDIA — compute capability в
`CMAKE_CUDA_ARCHITECTURES`. Затем:

1. Подготовьте модель через setup из upstream и укажите в `exe` конфига запуска свою сборку
   ([BUILD-FORK.md §4, англ.](docs/BUILD-FORK.md#4-prepare-the-model)).
2. Соберите маски экспертов из трассы маршрутизации своей нагрузки ([§5, англ.](docs/BUILD-FORK.md#5-make-the-expert-masks)).
3. Начните с выключенным плавающим ярусом, затем включите его и подберите `--float-extras` под свою RAM
   ([docs/FORK-GUIDE.md, англ.](docs/FORK-GUIDE.md); эталонные конфигурации обеих тестовых машин — в его §4).

### Что ещё меняет форк

- **Память и VRAM для карт на 8 и 16 GB.** Ленивая копия K/V в памяти хоста, которая отдаёт страницы обратно, когда
  разговор становится короче (RssAnon −2.12 GiB после хода 200K → 20K, [данные, англ.](docs/bench-results/2026-11-16-kv-host-shrink/README.md));
  арена плавающего яруса, которая укладывается в лимит памяти cgroup; `STRATA_VRAM_ONLY_MIB`, который держит самых
  горячих кэшированных экспертов в VRAM, чтобы модель IQ3_XXS влезла в карту на 16 GB (без заявки о скорости).
- **Рычаги скорости.** Нет таблицы RoPE, когда нативный rope сам считает углы (prefill на ноутбуке +8.67 %,
  [+4.11, +13.23]); раздельный скан GDN при чтении промпта на карте меньше 48 SM (prefill на ноутбуке +2.78 %);
  draft-голова грузится рядом с подкачкой экспертов (хвост промпта короче на 7.60 %). У каждого есть своя папка данных.
- **Serve.** Нижняя граница для токена конца против ранних остановок (`STRATA_EOS_MIN`), блокировка письменности
  против слов из двух алфавитов (паритет и качество пройдены), дисковый ярус разговоров, запрет CJK, приоритет
  главного клиента и быстрый перезапуск. Клиент сбрасывает свой отложенный разговор по своему ключу
  (`X-Strata-Conversation`, `POST /v1/conversations/drop`); `--conversation-cache-ttl` убирает простаивающие; журнал
  называет каждое вытеснение.
- **Исправления.** Среди них: `lm_run` берёт число экспертов из пака, `--prefill-head-alias` работает с DFlash2 и
  восстанавливает выходную голову, а граница остановки serve работает на каждом бэкенде.

Каждое изменение с его настройкой, значением на каждой тестовой машине и данными: [FORK.md (англ.)](FORK.md#what-the-fork-changes).

### Проверенное железо

- Десктоп: Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, Ryzen 5 5600X, 32 GB RAM, NVMe SSD, Linux. Видеокарта
  работает со смещением GFX −175 mV под лимитом мощности 190 W.
- Ноутбук: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Ryzen 7 250, 48 GB RAM, Linux.
- Модели: Qwen3.8-Flash-Next, 512 экспертов на слой; Qwen4-35B-A3B, 256 экспертов на слой. Код масок экспертов
  работает только для модели на 512 экспертов.
- Не проверено: сборки SYCL и Metal, Windows.

### Авторы и поддержка

Strata написан Niko1221 и участниками Strata. Scoria сохраняет его лицензию MIT ([LICENSE](LICENSE)) и берёт каждый
релиз upstream через merge ([docs/FORK-SYNC.md, англ.](docs/FORK-SYNC.md)). Собственная работа форка —
[его коммиты поверх v0.2.34](https://github.com/dzubakin/strata-scoria/compare/v0.2.34...main). Список контрибьюторов
на GitHub показывает авторов upstream первыми: форк хранит всю историю upstream, поэтому каждый релиз upstream
сливается чисто.

- Баг в коде только форка (плавающий ярус и изменения из [FORK.md](FORK.md), англ.):
  [issues этого репозитория](https://github.com/dzubakin/strata-scoria/issues). Баг, который есть и в стоковом
  Strata: [issues upstream](https://github.com/Niko1221/Strata/issues). Уязвимость: [SECURITY.md (англ.)](.github/SECURITY.md).
- Поддержать форк: [FORK.md (англ.)](FORK.md#support-the-fork). Поддержать upstream:
  [GitHub Sponsors Niko1221](https://github.com/sponsors/Niko1221).
- README и документация upstream: [Niko1221/Strata (англ.)](https://github.com/Niko1221/Strata#readme).
