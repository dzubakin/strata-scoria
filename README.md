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

Strata Scoria is a fork of [Strata](https://github.com/Niko1221/Strata), a local LLM engine, on its v0.2.23 release.
It is for one setup: a big mixture-of-experts model such as Qwen3.8-Flash-Next on a consumer card with 8-16 GB of
VRAM, on Linux. Every fork change is opt-in: with no fork knob set, the engine behaves as upstream v0.2.23. It is not
an official Strata release.

## The float tier

Qwen3.8-Flash-Next has 512 experts a layer. Its GGUF is 83.6 GB at UD-IQ3_XXS and 75.8 GB at UD-IQ2_XS: more than
the RAM of a 32 or 48 GB box. Stock Strata reads what does not fit from the SSD on every prompt. A pruned 256-expert
pack fits, but its router never sees the other half of the model.

The float tier keeps the full model and makes its resident part follow the text:

- **Base.** A fixed set of experts a layer (`STRATA_FLOAT_BASE`, 256 on the test boxes) stays resident and never
  leaves.
- **Extras.** `--float-extras N` adds N slots a layer for the experts the conversation asks for: code, prose,
  another language.
- **Shadow router.** It scores all 512 experts on every token and sums their routing weight into a demand table.
- **Swap rounds.** Every 16 tokens a round swaps the extras of least demand for the outside experts of most demand.
  An I/O thread reads the new expert from the SSD into a free slot, and a later round makes it routable. Decode never
  waits on a read.

**One knob for any RAM size.** One slot a layer costs about 94 MiB at UD-IQ3_XXS (48 layers × 1.95 MiB an expert),
so 22 extras are ~2.0 GiB and 44 are ~4.1 GiB. Pick N so the serving engine leaves a few GiB of RAM available. The two
test boxes:

| | Desktop | Laptop |
| --- | --- | --- |
| RAM | 32 GB | 48 GB |
| Model on disk | UD-IQ3_XXS, 83.6 GB | UD-IQ2_XS, 75.8 GB |
| Resident experts a layer | 256 + 22 of 512 | 256 + 44 of 512 |
| Engine resident memory, serving | 25.2 GiB, 4.5 GiB of RAM left available | 26.0 GiB |

**How often the resident set serves a pick.** A trace replay of the full UD-IQ2_XS routing on 20 prompts: the
laptop's 256 + 44 form serves 0.854 of the routed picks warm (0.807 from a cold start), against 0.747 for the best
fixed set of 256. It is a replay, not a bench: one model, one prompt set, no interval.

The masks and the language tables that aim the extras before the prompt read come from a routing trace of your own
workload: `tools/make_masks.py` ([docs/BUILD-FORK.md](docs/BUILD-FORK.md#5-make-the-expert-masks), step 5).
More: [the float tier in FORK.md](FORK.md#the-float-tier-the-full-model-on-a-32-gb-ram-box) and
[how it works](FORK.md#how-the-float-tier-works).

## Measured against stock Strata

The base of every row is unmodified stock Strata v0.2.23 on the same box, model and prompt (~90K tokens). The fork
side is the box's served configuration: the float tier, the fork's memory knobs and the tuned upstream settings
together. Each proof directory holds the rows, the scorer and the method.

| Box and model | Stock v0.2.23 | Scoria | Gain | Proof |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP; full 512-expert UD-IQ3_XXS | loads only with `--resident-budget-gib 15`, swaps 8.5 GiB by the third answer; prefill 248 tok/s, decode 11.4-15.2 tok/s | prefill 1873-1907 tok/s, decode ≈ 63 tok/s, no swap growth | prefill ≈ 7.6×, decode 4.1-5.5×; one pair, no interval: stock cannot finish a row | [fork-vs-stock-gfx1101](docs/bench-results/2026-11-30-fork-vs-stock-gfx1101/README.md) |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA; full 512-expert UD-IQ2_XS | prefill 247-264 tok/s, RSS 40-41 GiB | prefill 1119-1126 tok/s, RSS 28 GiB | prefill ~4.4×, decode +19 % (stock −16.13 %, 95 % interval [−27.24, −5.01]); 3 pairs | [fork-vs-stock-rtx5060](docs/bench-results/2026-11-30-fork-vs-stock-rtx5060/README.md) |
| RTX 5060 Laptop 8 GB; 256-expert coder (IQ1_M), `--float-extras 0` | decode 50.0-50.3 tok/s, prefill 566-573 tok/s | decode 57.0-59.0 tok/s, prefill 1126-1135 tok/s | decode ×1.15 (paired +11.7 %, [+1.9, +21.4]), prefill ×1.99; 3 runs an arm | [FORK.md](FORK.md#minimum-hardware-for-the-256-expert-base) |
| RX 7800 XT 16 GB; 256-expert coder (IQ1_M), `--float-extras 0` | decode 62.9-66.0 tok/s, prefill 1949-1951 tok/s, 28.5 GiB peak RSS | decode 65.4-66.5 tok/s, prefill 1911-1927 tok/s, 24.9 GiB peak RSS | speed matches (decode +3.0 %, [−3.3, +9.3], not proven); 3.6 GiB less peak RSS | [FORK.md](FORK.md#minimum-hardware-for-the-256-expert-base) |

The large gaps of the first two rows come from stock streaming the 512-expert model from the SSD; a 256-expert model
fits in RAM, and there the fork's gain is the laptop's prompt read and the desktop's memory. Each kept change on its
own, with its pairs and interval: [FORK.md](FORK.md#measured-on-the-test-boxes). Changes that measured neutral or
worse are listed there as such.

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

The download buttons and install lines in the upstream part of this page install upstream Strata, not Scoria.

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
upstream release by a merge ([docs/FORK-SYNC.md](docs/FORK-SYNC.md)).

- A bug in fork-only code (the float tier and the changes in [FORK.md](FORK.md)):
  [this repository's issues](https://github.com/dzubakin/strata-scoria/issues). A bug that stock Strata shows too:
  [upstream's issues](https://github.com/Niko1221/Strata/issues). A vulnerability: [SECURITY.md](.github/SECURITY.md).
- Support the fork: [FORK.md](FORK.md#support-the-fork). Support upstream:
  [GitHub Sponsors of Niko1221](https://github.com/sponsors/Niko1221).

<br>

---

## Upstream Strata README

> Everything below is the README of upstream Strata v0.2.23, kept as is so each upstream release merges cleanly. Its
> download buttons and install lines install **upstream Strata binaries**, not Scoria; its sponsors and support links
> are upstream's. To run Scoria, see [Quick start](#quick-start).


<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.23-windows-x64-setup.exe` · `Strata-0.2.23-linux-x86_64.AppImage` · `Strata-0.2.23-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

