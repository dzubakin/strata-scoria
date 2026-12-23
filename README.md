<h1 align="center">Strata Scoria</h1>

<p align="center"><b>The full 512-expert Qwen3.8-Flash-Next on a 16 GB or 8 GB graphics card and a 32-48 GB box.</b><br>
A float tier of MoE experts follows the conversation; every speed gain is measured with pairs and a 95 % interval.<br>
<b>Qwen4-35B-A3B too:</b> decode 114-185 tok/s at a ~90K-token prompt on the same two cards.</p>

<p align="center">
  <a href="https://github.com/dzubakin/strata-scoria/releases"><img src="https://img.shields.io/github/v/release/dzubakin/strata-scoria?include_prereleases&label=release&color=orange" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux-informational" alt="Platform: Linux">
  <img src="https://img.shields.io/badge/GPU-ROCm%20HIP%20%7C%20CUDA-informational" alt="GPU: ROCm HIP or CUDA">
  <a href="https://github.com/Niko1221/Strata"><img src="https://img.shields.io/badge/fork%20of-Niko1221%2FStrata%20v0.2.34-lightgrey" alt="Fork of Niko1221/Strata v0.2.34"></a>
</p>

<p align="center">
  <a href="#qwen4-35b-a3b">Qwen4-35B-A3B</a> · <a href="#ram-savings">RAM savings</a> · <a href="#measured-against-stock-strata">Measured</a> ·
  <a href="#quick-start"><b>Quick start</b></a> · <a href="#what-else-the-fork-changes">Other changes</a> · <a href="#how-a-change-is-kept">How a change is kept</a> ·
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

## Qwen4-35B-A3B

Since the v0.2.26 merge the fork also serves Qwen4-35B-A3B, upstream's `q4_lite` model: 40 layers of 256 experts,
8 routed a token. Both test boxes run it every day as their local coding model, on Unsloth's UD-IQ4_XS GGUF. The
float tier and the expert masks are for the 512-expert model and stay off here.

Build the engine with the model shape flag:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON -DSTRATA_GEOMETRY=q4_lite
cmake --build build-cuda --target strata -j8
```

Prepare the model by upstream's [docs/QWEN4_35B.md](docs/QWEN4_35B.md): the 40-block trunk view, its pack, and
shard 2 as `--ple-gguf`. Start the server with the command in [RAM savings](#ram-savings).

One stream at a ~90K-token prompt, UD-IQ4_XS, 8-bit K/V cache, DFlash2 drafting, on the v0.2.34 line:

| Box | Form | Prefill tok/s | Decode tok/s | Read |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP | served form, strict: lossy switches off, `--max-context 131072` | 2353 | 114.1-140.0 | 1 start, 3 answers, no pair |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA | served form, lossy switches on, `--max-context 131072`, GPU power up to 115 W | 4918-4954 | 141.3-184.5 | 2 starts, 4 answers each, no pair |

The lossy switches of the laptop row: `STRATA_ROUTE_TAIL_SKIP=3`, `STRATA_SPEC_FLY=0.1` and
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

The desktop card runs undervolted (−175 mV GFX offset) under a 190 W power cap (stock 212 W), so it holds higher
clocks than a stock card. A stock card may read lower; that is not measured. The earlier v0.2.26 rows and the
v0.2.28 parity pairs: [FORK.md](FORK.md#qwen4-35b-a3b).

The settings that matter for this model:

- **DFlash2 drafting.** The drafter takes Qwen4's shapes: 16 query and 2 K/V heads, hidden width 2048. Upstream's
  [QWEN4_35B.md §13](docs/QWEN4_35B.md#13-dflash2-through-the-server-opt-in-nvidia-drafting-config-chosen-packs-and-the-qwen4-tap)
  named this port as the blocker; since v0.2.29 upstream ships its own port for NVIDIA. The drafter is the RadixArk
  Qwen4-35B-A3B-Dflash2 checkpoint, run with `--draft-tap block-input --draft-conf 0.3`. On the laptop: decode
  +9.56 %, [+7.19, +11.94], over the MTP drafter at ~90K; 6 pairs ⚠.
- **A greedy CJK ban.** `STRATA_SERVE_CJK_BAN=1` guards a greedy request whose last turn neither holds nor asks
  for CJK text. Then neither the model nor the MTP draft head picks a CJK token. `STRATA_BAN_IDS` names the id file.
- **`STRATA_IQ256_ON_512`.** The IQ4_XS gate/up expert rows take the AVX-2 kernels on an AVX-512 CPU. Opt-in; the
  served forms leave it off.
- **The fork's memory knobs carry over.** The desktop serves with `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1
  STRATA_VRAM_ONLY_MIB=1400`. The conversation cache parks two conversations in RAM on both boxes.
- **The asynchronous adaptive tier under a RAM cap.** A cgroup cap at start, `--memory-limit-mib` or an expert
  arena that did not fit turns the tier's VRAM swap rounds onto a helper thread by itself. On the laptop at a
  ~90K-token prompt, the served form under a 22 GiB cap: decode +6.2 %, [+3.2, +9.3], 5 pairs; prefill flat. Under
  16 GiB: decode +10.9 %, [−1.5, +23.3], 3 pairs; prefill −1.9 %. The default form at 22 GiB gains nothing
  (−0.5 %, 3 pairs). With no cap the switch stays off; `--adapt-async 0` or `STRATA_ADAPT_ASYNC=0` keeps the
  blocking tier. The capped form sizes its context: under 22 GiB, `--max-context 262144` keeps the arena (decode
  172 tok/s, prefill 4930 tok/s); the full 371712 falls back to the RAM copy (decode 150 tok/s, prefill 4026
  tok/s). The rows are not in this repository.

⚠ Measured on a build one engine commit older than the v0.2.26 release state. That commit changes a drafting path
these settings do not take (a lookup window over 8 rows).

## RAM savings

Host RAM decides whether a big MoE model fits a 32-48 GB box at all, so the fork measures it like speed. The table
below holds single runs: it shows the speed under each cap and proves no gain.

Which model fits which RAM: Qwen3.8-Flash-Next weighs 75.8-83.6 GB on disk. It does not fit a 32 or 48 GB box.
The float tier below is the mechanism that makes it fit. Qwen4-35B-A3B UD-IQ4_XS fits the 48 GB laptop with room
to spare. The engine also serves it under a RAM cap.

The laptop under caps, Qwen4-35B-A3B UD-IQ4_XS, with what this repository ships: its expert ranking and the
default 4 GiB RAM headroom. A ~90K-token prompt, `--max-context 131072`, one run a row, no pair, on the v0.2.34
line. Working mode = the three lossy switches of the Qwen4 section on. Strict = all three off:

| RAM cap | Mode | Decode tok/s | Prefill tok/s |
| --- | --- | --- | --- |
| 22 GiB | working | 169.9 | 4931 |
| 22 GiB | strict | 119.4 | 4926 |
| 20 GiB | working | 147.5 | 4278 |
| 20 GiB | strict | 94.0 | 4242 |
| 18 GiB | working | 143.8 | 3457 |
| 18 GiB | strict | 62.1 | 3461 |
| 16 GiB | working | 109.5 | 2879 |
| 16 GiB | strict | 40.5 | 2846 |

Below 22 GiB the expert arena does not fit under the cap. The other RAM levers, each with its pair:
[FORK.md](FORK.md#ram-savings).

```sh
.venv/bin/python serve/server.py --engine strata --config my-config.json --port 8080
```

The RAM knobs sit in the run config's `args`. `--float-extras N` sizes the float tier to the RAM you leave.
`--memory-limit-mib` sets the cap of the table above.

### The float tier

The float tier keeps the full 512-expert model and makes its resident part follow the text:

- **Base.** A fixed set of experts a layer (`STRATA_FLOAT_BASE`) stays resident and never leaves.
- **Extras.** `--float-extras N` adds N slots a layer. They float: they hold the experts the conversation asks
  for now.
- **Shadow router.** It scores all 512 experts on every token and sums their routing weight into a demand table.
- **Swap rounds.** Every 16 tokens a round swaps the extras of least demand for the outside experts of most
  demand. An I/O thread reads the new expert from the SSD; decode never waits on a read.

![One layer of the laptop form: 256 base experts, 44 floating slots and 212 experts on the SSD; the swap round; the share of routed picks a resident expert serves in a trace replay](docs/img/float-tier.svg)

One slot a layer costs ~94 MiB at UD-IQ3_XXS. The resident set grows with the RAM the box has. The desktop
serves 256 + 22 of 512, the laptop 256 + 44. The laptop's form keeps 0.902 of the full model's routing weight over
~90K-token rows, 0.860 over six topic changes and 0.911 over 1.05 million rounds of live use. The boxes' memory
rows, the trace replay and the tuning ways: [the float tier in FORK.md](FORK.md#the-float-tier-the-full-model-on-a-32-gb-ram-box).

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

The chart at the top of this page draws the first two rows. Their large gaps come from stock streaming the
512-expert model from the SSD. A 256-expert model fits in RAM, and there the fork's gain is the laptop's prompt read
and the desktop's memory. Each kept change on its own, with its pairs and interval: [FORK.md](FORK.md#measured-on-the-test-boxes). Changes that measured neutral or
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
  restart. A client drops its parked conversation by its own key (`X-Strata-Conversation`,
  `POST /v1/conversations/drop`); `--conversation-cache-ttl` expires idle ones; the log names every eviction.
- **Fixes.** Among them: `lm_run` takes the pack's expert count, `--prefill-head-alias` works with DFlash2 and
  restores the output head, and the serve stop bound runs on every backend.

Every change with its knob, its value on each test box and its proof: [FORK.md](FORK.md#what-the-fork-changes).

## How a change is kept

A change reaches a served form only through the gates below. Every gate runs on the same box, model and prompt as
the served form, at a ~90K-token prompt.

- **Paired runs against the live form.** A candidate is the live configuration plus one change. The live
  configuration runs between the candidates. The verdict reads pairs: each candidate against the mean of its
  neighbour reference runs. A candidate that loses its first pair is usually dropped there.
- **The bars.** +1 % for a flag: a setting the engine already has, an environment variable, a command-line option
  or a build option. +1.8 % for own code: a patch of the fork that upstream lacks. +5 % for a lossy change: one
  that changes the generated tokens.
- **The 95 % interval above 0.** A keep needs its mean at the bar, and the 95 % interval of the paired
  differences above 0. The interval is the noise guard; the bar only stops the chase of tiny effects.
- **Decode holds.** A change that keeps on the prompt read alone must not slow the answer. Decode holds when its
  centre is at least −1 % and its 95 % upper bound is at least 0. Or the code never runs in the answer path.
- **The hard task set.** A fixed set of hard coding tasks, run against the live form. The change passes while its
  fail rate stays not worse than the live form's. The one-sided 95 % upper bound of the difference stays under
  0.10. The stop is fixed before the start: 18 passes of 11 tasks a side for the laptop form, and only a failure ends
  the gate earlier.
- **The Russian quality gate.** Long Russian replies are replayed and judged before a lossy change goes live.
  A batch of lossy changes builds one combined form. One gate runs over it: hard tasks, Russian replies, mixed
  scripts and CJK.
- **An engine switch passes a speed parity pair.** A new build reads against the live build, asking «not
  slower». Decode and prefill read apart; the margin is 1 % on the laptop and 2 % on the desktop.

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
  <a href="#qwen4-35b-a3b-1">Qwen4-35B-A3B</a> · <a href="#экономия-ram">Экономия RAM</a> · <a href="#замеры-против-стокового-strata">Замеры</a> ·
  <a href="#быстрый-старт"><b>Быстрый старт</b></a> · <a href="#что-ещё-меняет-форк">Другие изменения</a> · <a href="#как-мы-принимаем-изменения">Как мы принимаем изменения</a> ·
  <a href="#проверенное-железо">Железо</a> · <a href="#авторы-и-поддержка">Авторы</a>
</p>

**Полная Qwen3.8-Flash-Next на 512 экспертов на видеокарте 16 GB или 8 GB и машине с 32-48 GB RAM.** Плавающий
ярус экспертов MoE следует за разговором. Каждый прирост скорости измерен парами и 95 % интервалом.
**Qwen4-35B-A3B тоже:** decode 114-185 tok/s на промпте ~90K токенов на тех же двух видеокартах.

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

### Qwen4-35B-A3B

После merge v0.2.26 форк обслуживает и Qwen4-35B-A3B, модель `q4_lite` из upstream: 40 слоёв по 256 экспертов,
8 экспертов на токен. Обе тестовые машины каждый день работают на ней как на локальной модели для кода, на GGUF
UD-IQ4_XS от Unsloth. Плавающий ярус и маски экспертов сделаны для модели на 512 экспертов, здесь они выключены.

Соберите движок с флагом формы модели:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON -DSTRATA_GEOMETRY=q4_lite
cmake --build build-cuda --target strata -j8
```

Подготовьте модель по [docs/QWEN4_35B.md из upstream (англ.)](docs/QWEN4_35B.md): вид trunk на 40 блоков, его пак
и второй шард как `--ple-gguf`. Сервер запускается командой из раздела [Экономия RAM](#экономия-ram).

Один поток на промпте ~90K токенов, UD-IQ4_XS, 8-битный K/V-кэш, черновики DFlash2, сборка на базе v0.2.34:

| Машина | Конфигурация | Prefill tok/s | Decode tok/s | Замер |
| --- | --- | --- | --- | --- |
| RX 7800 XT 16 GB, 32 GB RAM, HIP | рабочая конфигурация, строгий режим: ключи с потерями выключены, `--max-context 131072` | 2353 | 114.1-140.0 | 1 запуск, 3 ответа, без пар |
| RTX 5060 Laptop 8 GB, 48 GB RAM, CUDA | рабочая конфигурация, ключи с потерями включены, `--max-context 131072`, мощность GPU до 115 W | 4918-4954 | 141.3-184.5 | 2 запуска по 4 ответа, без пар |

Ключи с потерями в строке ноутбука: `STRATA_ROUTE_TAIL_SKIP=3`, `STRATA_SPEC_FLY=0.1` и `STRATA_ECHOROUTE=res`.
На десктопе все три выключены. Ноутбук без них и без лимита RAM: decode 112.2-130.8 tok/s (2 запуска); prefill
прежний.

Строгий режим выключает только эти три ключа и не даёт побитово точного результата. На обеих машинах остаются 8-битный
K/V-кэш и быстрые ядра, вывод которых отличается от эталонного: `STRATA_PF_MXFP8`, `STRATA_PF_MXFP8_HCDOWN`,
`STRATA_PF_R16`, `STRATA_GDN_BCHUNK` и `STRATA_SELECT_F16=2` на ноутбуке, `STRATA_HIP_WMMA`, `STRATA_PF_GEMM`,
`STRATA_SELECT_WMMA` и `STRATA_ROUTE_WIN` на десктопе. Они включены на обеих сторонах проверок ниже, поэтому их цену
проверки не показывают.

Проверка на сложных задачах против строгого режима, 11 задач, по 18 проходов на сторону:

- Ноутбук, все три ключа, пак NVFP4: верны 169 ответов из 198, у строгого режима — 172. Доля ошибок выше на 1.5 п.п.,
  верхняя граница (односторонняя, 95 %) — 7.2 п.п. при допуске 10. Скорость в таблице снята на другом паке, UD-IQ4_XS;
  на нём все три ключа вместе не проверялись.
- Ноутбук, `STRATA_ROUTE_TAIL_SKIP=3` и `STRATA_ECHOROUTE=res`, пак UD-IQ4_XS: 171 из 198 против 180. Проверка пройдена
  с небольшой потерей: доля ошибок выше на 4.5 п.п., верхняя граница — 9.8 п.п.
- Ноутбук, одна из этих задач ещё раз, с меняющейся первой строкой промпта, пак NVFP4: строгий режим решает её в 8
  проходах из 36, `STRATA_ROUTE_TAIL_SKIP=3` — в 4 из 36, один `STRATA_SPEC_FLY=0.1` — в 3 из 36, все три ключа — в 3
  из 36. `STRATA_ROUTE_TAIL_SKIP=3` вместе с `STRATA_ECHOROUTE=res` прогнали на 18 из этих строк: 4 против 6. Разница
  не доказана: односторонний p везде не ниже 0.09. Все четыре результата ниже строгого режима, так что потеря не
  исключена.
- Десктоп, только `STRATA_SPEC_FLY=0.1`, пак UD-IQ4_XS: первая проверка не пройдена, 174 из 198 против 188, верхняя
  граница — 11.7 п.п. Больше половины этой разницы — одна задача. Её проходы без сэмплинга на этой машине повторяют друг
  друга большими кусками, это не 18 независимых попыток. Задачу прогнали ещё раз с меняющейся первой строкой промпта:
  она решена в 2 проходах из 18, в строгом режиме — в 5. С этими числами — 171 из 198 против 180: доля ошибок выше на
  4.5 п.п., верхняя граница — 9.8 п.п. Проверка пройдена с небольшой потерей и без запаса: ещё одна ошибка — и она не
  пройдена. Десктоп работает в строгом режиме.

Видеокарта десктопа работает с андервольтом (смещение GFX −175 mV) под лимитом мощности 190 W (сток 212 W),
поэтому держит частоты выше стоковой карты. Стоковая карта может показать меньше; это не замерено. Замеры на базе
v0.2.26 и сравнение скорости с v0.2.28: [FORK.md (англ.)](FORK.md#qwen4-35b-a3b).

Настройки, которые здесь важны:

- **Черновики DFlash2.** Драфтер принимает формы Qwen4: 16 голов запроса и 2 головы K/V, ширина скрытого слоя 2048.
  С v0.2.29 upstream поставляет свой порт для NVIDIA
  ([QWEN4_35B.md §13, англ.](docs/QWEN4_35B.md#13-dflash2-through-the-server-opt-in-nvidia-drafting-config-chosen-packs-and-the-qwen4-tap)).
  Драфтер форка — чекпойнт RadixArk Qwen4-35B-A3B-Dflash2 с `--draft-tap block-input --draft-conf 0.3`. На ноутбуке:
  decode +9.56 %, [+7.19, +11.94], против драфтера MTP на ~90K; 6 пар ⚠.
- **Запрет CJK при жадной генерации.** `STRATA_SERVE_CJK_BAN=1` действует, если в последнем сообщении запроса нет
  иероглифов и их не просят. Тогда ни модель, ни draft-голова MTP не выбирают токен CJK. `STRATA_BAN_IDS` задаёт файл с id.
- **`STRATA_IQ256_ON_512`.** Строки gate/up экспертов IQ4_XS идут через ядра AVX-2 на процессоре с AVX-512.
  Включается явно; рабочие конфигурации его не включают.
- **Параметры памяти форка работают и здесь.** Десктоп работает с `STRATA_KV_HOST_LAZY=1 STRATA_KV_HOST_SHRINK=1
  STRATA_VRAM_ONLY_MIB=1400`. Кэш разговоров держит в RAM два разговора на обеих машинах.
- **Асинхронный адаптивный ярус под лимитом RAM.** Лимит cgroup при старте, `--memory-limit-mib` или арена экспертов,
  которая не влезла, сами переводят раунды подкачки яруса в VRAM на отдельный поток. На ноутбуке при промпте ~90K,
  рабочая форма под лимитом 22 GiB: decode +6.2 %, [+3.2, +9.3], 5 пар; prefill не меняется. Под 16 GiB:
  decode +10.9 %, [−1.5, +23.3], 3 пары; prefill −1.9 %. Форма по умолчанию при 22 GiB ничего не выигрывает
  (−0.5 %, 3 пары). Без лимита переключатель не срабатывает; `--adapt-async 0` или `STRATA_ADAPT_ASYNC=0` оставляют
  блокирующий ярус. Под лимитом важен размер контекста: при 22 GiB и `--max-context 262144` арена помещается
  (decode 172 tok/s, prefill 4930 tok/s); при полном 371712 движок работает с копией в RAM (decode 150 tok/s,
  prefill 4026 tok/s). Строк замеров нет в этом репозитории.

⚠ Замерено на сборке, которая на один коммит движка старше итогового состояния релиза v0.2.26. Этот коммит меняет путь
черновиков, который при этих настройках не работает (окно lookup больше 8 строк).

### Экономия RAM

От объёма RAM зависит, влезет ли большая модель MoE на машину с 32-48 GB вообще, поэтому форк замеряет память так
же, как скорость. В таблице ниже одиночные прогоны: она показывает скорость под каждым лимитом, но не доказывает
прирост.

Какая модель под какой объём RAM: Qwen3.8-Flash-Next весит 75.8-83.6 GB на диске. Целиком в 32
или 48 GB она не помещается; работать на такой машине ей позволяет плавающий ярус, о нём ниже. Qwen4-35B-A3B
UD-IQ4_XS помещается в 48 GB ноутбука с запасом и работает даже под лимитом RAM.

Ноутбук под лимитами, Qwen4-35B-A3B UD-IQ4_XS. Всё взято из этого репозитория: рейтинг экспертов из поставки и
запас RAM 4 GiB по умолчанию. Промпт ~90K токенов, `--max-context 131072`, один прогон на строку, без пар, сборка
на базе v0.2.34. Рабочий режим — все три ключа с потерями из раздела Qwen4 включены, строгий — все три выключены:

| Лимит RAM | Режим | Decode tok/s | Prefill tok/s |
| --- | --- | --- | --- |
| 22 GiB | рабочий | 169.9 | 4931 |
| 22 GiB | строгий | 119.4 | 4926 |
| 20 GiB | рабочий | 147.5 | 4278 |
| 20 GiB | строгий | 94.0 | 4242 |
| 18 GiB | рабочий | 143.8 | 3457 |
| 18 GiB | строгий | 62.1 | 3461 |
| 16 GiB | рабочий | 109.5 | 2879 |
| 16 GiB | строгий | 40.5 | 2846 |

Ниже 22 GiB арена экспертов под лимит не влезает. Другие рычаги памяти, каждый со своей парой:
[FORK.md (англ.)](FORK.md#ram-savings).

```sh
.venv/bin/python serve/server.py --engine strata --config my-config.json --port 8080
```

Настройки памяти задаются в `args` конфига запуска. `--float-extras N` задаёт размер плавающего яруса: подберите
его под свободную RAM. `--memory-limit-mib` задаёт лимит из таблицы выше.

#### Плавающий ярус

Плавающий ярус сохраняет полную модель на 512 экспертов, а её резидентная часть следует за текстом:

- **База.** Фиксированный набор экспертов на слой (`STRATA_FLOAT_BASE`) всегда в памяти и никогда не выгружается.
- **Extras.** `--float-extras N` добавляет N слотов на слой. Они плавают: держат тех экспертов, которых разговор
  просит сейчас.
- **Теневой роутер.** Он оценивает все 512 экспертов на каждом токене и суммирует их вес маршрутизации в таблицу
  спроса.
- **Раунды замены.** Каждые 16 токенов раунд меняет extras с наименьшим спросом на внешних экспертов с наибольшим
  спросом. Поток I/O читает нового эксперта с SSD в свободный слот; decode никогда не ждёт чтения.

![Один слой формы ноутбука: 256 базовых экспертов, 44 плавающих слота и 212 экспертов на SSD; раунд замены; доля выбранных роутером экспертов, которые обслуживает резидентный эксперт, в replay трассы](docs/img/float-tier.svg)

Один слот на слой стоит около 94 MiB в UD-IQ3_XXS, поэтому резидентный набор растёт вместе с объёмом RAM машины.
Десктоп обслуживает 256 + 22 из 512, ноутбук 256 + 44. Форма ноутбука сохраняет 0.902 веса маршрутизации полной
модели на прогонах ~90K токенов, 0.860 на шести сменах темы и 0.911 на 1.05 миллиона раундов живой работы.
Память обеих машин, replay трассы и способы настройки: [плавающий ярус в FORK.md (англ.)](FORK.md#the-float-tier-the-full-model-on-a-32-gb-ram-box).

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

Первые две строки показаны на графике в начале русской части. Большой разрыв в них возникает потому, что стоковый
движок читает модель на 512 экспертов с SSD. Модель на 256 экспертов влезает в RAM, и там выигрыш форка — чтение
промпта на ноутбуке и память на десктопе. Каждое принятое изменение по отдельности, с его парами и интервалом:
[FORK.md (англ.)](FORK.md#measured-on-the-test-boxes). Там же перечислены изменения, которые ничего не дали или
сделали хуже.

Оба варианта замера читают одни и те же веса: тот же GGUF, тот же 8-битный K/V-кэш. Более низкий квант — это выбор под
объём памяти, и он сдвигает оба варианта одинаково. Точные файлы с их SHA-256, шаг плотного Q6_K на ноутбуке, маски и
рабочие настройки: [Reproduce the served forms (англ.)](FORK.md#reproduce-the-served-forms).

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
  горячих кэшированных экспертов в VRAM, чтобы модель IQ3_XXS влезла в карту на 16 GB (прирост скорости не заявлен).
- **Рычаги скорости.** Нет таблицы RoPE, когда нативный rope сам считает углы (prefill на ноутбуке +8.67 %,
  [+4.11, +13.23]); раздельный скан GDN при чтении промпта на карте меньше 48 SM (prefill на ноутбуке +2.78 %);
  draft-голова грузится рядом с подкачкой экспертов (хвост промпта короче на 7.60 %). У каждого есть своя папка данных.
- **Serve.** Нижняя граница для токена конца против ранних остановок (`STRATA_EOS_MIN`), блокировка письменности
  против слов из двух алфавитов (скорость и качество проверены), дисковый ярус разговоров, запрет CJK, приоритет
  главного клиента и быстрый перезапуск. Клиент сбрасывает свой отложенный разговор по своему ключу
  (`X-Strata-Conversation`, `POST /v1/conversations/drop`); `--conversation-cache-ttl` убирает простаивающие; журнал
  называет каждое вытеснение.
- **Исправления.** Среди них: `lm_run` берёт число экспертов из пака, `--prefill-head-alias` работает с DFlash2 и
  восстанавливает выходную голову, а граница остановки serve работает на каждом бэкенде.

Каждое изменение с его настройкой, значением на каждой тестовой машине и данными: [FORK.md (англ.)](FORK.md#what-the-fork-changes).

### Как мы принимаем изменения

Изменение попадает в рабочую конфигурацию, только если прошло проверки ниже. Они идут на той же машине и с той же
моделью, что и рабочая конфигурация, на промпте ~90K токенов.

- **Сравнение парами.** Кандидат — это рабочая конфигурация плюс одно изменение. Прогоны кандидатов чередуются с
  прогонами рабочей конфигурации, и каждый кандидат сравнивается со средним двух соседних. Кандидат, который
  проиграл первую пару, обычно дальше не идёт.
- **Пороги.** +1 % для флага: настройка, которая уже есть в движке, переменная окружения, ключ командной строки
  или параметр сборки. +1.8 % для своего кода: патч форка, которого нет в upstream. +5 % для изменения с потерями:
  того, что меняет генерируемые токены.
- **95 % интервал выше 0.** Чтобы изменение приняли, средний прирост по парам должен дойти до порога, а весь 95 %
  интервал — лежать выше 0. Интервал защищает от шума, порог — от погони за мелочами.
- **Генерация не замедляется.** Изменение, которое ускоряет только чтение промпта, не должно тормозить ответ. Средняя
  разница decode должна быть не ниже −1 %, а верхняя граница 95 % интервала — не ниже 0. Проверка не нужна, если
  этот код при генерации не работает.
- **Сложные задачи.** Постоянный набор сложных задач по коду решают обе конфигурации: рабочая и с изменением. Доля
  ошибок не должна вырасти: верхняя граница разницы (односторонняя, 95 %) должна быть ниже 0.10. Условие
  остановки задаётся заранее: для ноутбука это 18 проходов по 11 задач на каждую сторону, раньше проверку
  останавливает только провал.
- **Качество русского текста.** Перед включением изменения с потерями модель заново пишет длинные ответы на русском, и
  их оценивают. Если таких изменений несколько, их проверяют вместе одним набором: сложные задачи, русские ответы,
  слова из смешанных алфавитов и иероглифы.
- **Новая версия движка не медленнее старой.** Новая сборка сравнивается парами с рабочей, decode и prefill отдельно.
  Допуск — 1 % на ноутбуке и 2 % на десктопе.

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