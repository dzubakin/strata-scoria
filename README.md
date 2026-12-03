<h1 align="center">Strata Scoria</h1>

<p align="center"><b>The full 512-expert Qwen3.8-Flash-Next on a 16 GB or 8 GB graphics card and a 32-48 GB box.</b><br>
A float tier of MoE experts follows the conversation; every speed gain is measured with pairs and a 95 % interval.</p>

<p align="center">
  <a href="https://github.com/dzubakin/strata-scoria/releases"><img src="https://img.shields.io/github/v/release/dzubakin/strata-scoria?include_prereleases&label=release&color=orange" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux-informational" alt="Platform: Linux">
  <img src="https://img.shields.io/badge/GPU-ROCm%20HIP%20%7C%20CUDA-informational" alt="GPU: ROCm HIP or CUDA">
  <a href="https://github.com/Niko1221/Strata"><img src="https://img.shields.io/badge/fork%20of-Niko1221%2FStrata%20v0.2.23-lightgrey" alt="Fork of Niko1221/Strata v0.2.23"></a>
</p>

<p align="center">
  <a href="#the-float-tier">Float tier</a> · <a href="#measured-against-stock-strata">Measured</a> ·
  <a href="#quick-start"><b>Quick start</b></a> · <a href="#what-else-the-fork-changes">Other changes</a> ·
  <a href="#tested-hardware">Hardware</a> · <a href="#credits-and-support">Credits</a>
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

Strata Scoria is a fork of [Strata](https://github.com/Niko1221/Strata), a local LLM engine, on its v0.2.23 release.
It is for one setup: a big mixture-of-experts model such as Qwen3.8-Flash-Next on a consumer card with 8-16 GB of
VRAM, on Linux. Every fork change is opt-in: with no fork knob set, the engine behaves as upstream v0.2.23. It is not
an official Strata release.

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

**Tune it to your workload.** Record a routing trace of your own prompts, then run `tools/make_masks.py`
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
together. Each proof directory holds the rows, the scorer and the method.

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
  restart.
- **Fixes.** Among them: `lm_run` takes the pack's expert count, `--prefill-head-alias` works with DFlash2 and
  restores the output head, and the serve stop bound runs on every backend.

Every change with its knob, its value on each test box and its proof: [FORK.md](FORK.md#what-the-fork-changes).

## Tested hardware

- Desktop: Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, Ryzen 5 5600X, 32 GB RAM, NVMe SSD, Linux.
- Laptop: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, 48 GB RAM, Linux.
- Model: Qwen3.8-Flash-Next, 512 experts a layer. The expert mask code runs only for a 512-expert model.
- Not tested: the SYCL and Metal builds, Windows.

## Credits and support

Strata is by Niko1221 and the Strata contributors; Scoria keeps its MIT license ([LICENSE](LICENSE)) and takes each
upstream release by a merge ([docs/FORK-SYNC.md](docs/FORK-SYNC.md)). The fork's own work is
[its commits over v0.2.23](https://github.com/dzubakin/strata-scoria/compare/v0.2.23...main). GitHub's contributor
list shows the upstream authors first: the fork keeps the whole upstream history, so each upstream release merges
cleanly.

- A bug in fork-only code (the float tier and the changes in [FORK.md](FORK.md)):
  [this repository's issues](https://github.com/dzubakin/strata-scoria/issues). A bug that stock Strata shows too:
  [upstream's issues](https://github.com/Niko1221/Strata/issues). A vulnerability: [SECURITY.md](.github/SECURITY.md).
- Support the fork: [FORK.md](FORK.md#support-the-fork). Support upstream:
  [GitHub Sponsors of Niko1221](https://github.com/sponsors/Niko1221).
- The upstream README and docs: [Niko1221/Strata](https://github.com/Niko1221/Strata#readme).
