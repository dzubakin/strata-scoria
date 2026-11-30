# Strata Scoria: install, configure, choose a model

The short path from a clean Linux machine to a running server, the two configurations we serve every day, and
what we recommend for each card class. A claim with a proof links its proof directory; a claim without one says
«unmeasured». Full details of each step: [BUILD-FORK.md](BUILD-FORK.md).

## 1. Install

You need Linux, a C++ toolchain, CMake, Python 3, git and the GPU toolkit: ROCm with HIP for an AMD card, CUDA 12 or
13 for an NVIDIA card. The fork ships no binaries: you build the engine.

```sh
git clone <this repository's URL> strata-scoria
cd strata-scoria
```

Build the engine for your card (one of the two):

```sh
# AMD, tested on an RX 7800 XT (gfx1101). Put your card's architecture in CMAKE_HIP_ARCHITECTURES.
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_MMQ=ON -DSTRATA_PREFILL_MMQ=ON
cmake --build build-hip --target strata -j4

# NVIDIA, tested on an RTX 5060 Laptop GPU (sm_120). Put your card's compute capability in CMAKE_CUDA_ARCHITECTURES.
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON
cmake --build build-cuda --target strata -j8
```

Set up the Python side, the model and the tokenizer with the upstream script, without starting anything:

```sh
./setup.sh --build --no-start
```

Download the model GGUF files and the DFlash2 drafter pack the way upstream describes, or point the config at the
files you already have.

## 2. First start: the fork with the float tier off

Copy the reference config of your card class (§4), set the paths, and remove three entries: `--float-extras N` from
`args`, `STRATA_EXPERT_MASK` and `STRATA_FLOAT_BASE` from `env`. The engine then serves the whole model with every
other fork knob of the config. Start the server:

```sh
.venv/bin/python serve/server.py --engine strata --config my-config.json --port 8080
```

It answers the OpenAI and Anthropic APIs on `http://127.0.0.1:8080`. Keep it on `127.0.0.1` unless you set an API
key (see the upstream docs).

## 3. Turn the float tier on

1. Record a routing trace of your own typical work and build the masks: [BUILD-FORK.md](BUILD-FORK.md) §5. We use a
   base of 256 experts a layer; fewer failed our task tests.
2. Put the masks and `--float-extras N` back into the config. `N` is the RAM knob: each extra costs host RAM.
3. With `STRATA_TRACE_FLOAT=1` the engine prints one `strata float:` line a round; no line means a mask did not load.

## 4. The reference configurations

Both are the configs our two boxes serve, with the paths replaced and the host set to `127.0.0.1`. The machine
parts are out: the disk tier knobs (inert on our boxes), the logs and the service wrappers.

| | Desktop | Laptop |
| --- | --- | --- |
| File | [fork-configs/desktop-16gb-hip.json](fork-configs/desktop-16gb-hip.json) | [fork-configs/laptop-8gb-cuda.json](fork-configs/laptop-8gb-cuda.json) |
| Card | Radeon RX 7800 XT 16 GB, HIP | GeForce RTX 5060 Laptop GPU 8 GB, CUDA 13 |
| Model | Qwen3.8-Flash-Next UD-IQ3_XXS | Qwen3.8-Flash-Next UD-IQ2_XS, dense projections at Q6_K ([how](../FORK.md#the-laptops-dense-projections-at-q6_k)) |
| Float tier | base 256 + 22 extras | base 256 + 44 extras |
| Drafter | DFlash2 stock `q4_0` pack, `--spec 5`, `--draft-conf 0.5` | DFlash2 tuned `strata1.q4_0-selq4` pack, `--spec 6`, `--draft-conf 0.7` |
| Memory layout | `--kv-resident 32768`, `STRATA_VRAM_ONLY_MIB=2300` | `--prefill-head-alias`, `--short-read 32`, the CPU runs the experts the cache misses |

The keys that matter most:

| Key | What it does | Desktop | Laptop |
| --- | --- | --- | --- |
| `--float-extras N` + the two masks | the float tier | 22 | 44 |
| `--spec`, `--draft-conf`, `--draft-model` | the drafter (§5) | 5, 0.5, stock | 6, 0.7, tuned |
| `--kv int8`, `--kv-resident` | the K/V cache form and its VRAM window | int8, 32768 | int8, 32768 (the start fit lowers it to the room) |
| `STRATA_KV_HOST_LAZY`, `STRATA_KV_HOST_SHRINK` | less host RAM for long contexts | 1, 1 | 1, 1 |
| `STRATA_ROUTE_TAIL_SKIP` | skips the weakest routed experts a token | 5 | 5 |
| `STRATA_FUSE_CONVAB` | one launch for the GDN conv and its projections | 1 | — (lost on CUDA) |
| `STRATA_GDN_TC_ANY_SMS` | the tensor-core GDN prompt scan on a card under 48 SMs | — | 1 |
| `STRATA_POOL_SPIN_US` | the CPU pool's spin before sleep | — (default) | 200 |
| `STRATA_HEAD_BESIDE_REFILL` | the draft head loads beside the refill | — | 1 |
| `STRATA_SCRIPT_LOCK` | bans picks that mix scripts inside a word | 1 | 1 |
| `STRATA_EOS_MIN` | an end-token floor against early stops | 0.9,8 | 0.9,8 |
| `STRATA_FS_RING`, `STRATA_FS_RING_AHEAD` | the foresight swap ring | 64, 2 | off |

## 5. Recommendations

| Choice | Our pick | Why | Proof |
| --- | --- | --- | --- |
| Model on a 16 GB card | UD-IQ3_XXS | better answers than IQ2_XS at a decode cost | unmeasured |
| Model on an 8 GB card | UD-IQ2_XS | fits with the head alias and the CPU expert pool | unmeasured |
| Drafter on an 8 GB CUDA card | DFlash2 tuned `strata1.q4_0-selq4`, `--draft-conf 0.7` | decode +2.76 % [+1.29, +4.23] | [2026-11-30-dflash2-tuned-pack-rtx5060](bench-results/2026-11-30-dflash2-tuned-pack-rtx5060/README.md) |
| Drafter on a 16 GB HIP card | DFlash2 stock `q4_0`, `--draft-conf 0.5` | the tuned pack lost the first ~90K pair there | in the scope of the proof above |
| MTP drafter instead of DFlash2 | no | slower than DFlash2 on our boxes | unmeasured |
| `--spec` | 5 on the desktop, 6 on the laptop | a per-card result | unmeasured |
| Route tail skip | 5 | desktop +5.13 %, laptop +3.14 % | [gfx1101](bench-results/2026-11-16-route-tail-skip-5-gfx1101/README.md), [rtx5060](bench-results/2026-11-16-route-tail-skip-5-rtx5060/README.md) |
| GDN conv fuse (AMD) | on | +4.44 % | [2026-11-16-fuse-convab-gfx1101](bench-results/2026-11-16-fuse-convab-gfx1101/README.md) |
| Host K/V shrink | on | RssAnon −2.12 GiB after a 200K → 20K conversation | [2026-11-16-kv-host-shrink](bench-results/2026-11-16-kv-host-shrink/README.md) |
| `--short-read 32` on an 8 GB card | on | a follow-up read −83 % | [2026-11-17-short-read-32-rtx5060](bench-results/2026-11-17-short-read-32-rtx5060/README.md) |
| GDN tensor-core scan, small card | on | prompt read +2.78 % | [2026-11-26-gdn-tc-any-sms-rtx5060](bench-results/2026-11-26-gdn-tc-any-sms-rtx5060/README.md) |
| CPU pool spin on a CPU-offload box | 200 µs | engine CPU a token −43.6 %, decode held | [2026-11-30-pool-spin-200-rtx5060](bench-results/2026-11-30-pool-spin-200-rtx5060/README.md) |
| Head beside refill (head alias) | on | the prompt tail 7.6 % shorter | [2026-11-17-head-beside-refill-rtx5060](bench-results/2026-11-17-head-beside-refill-rtx5060/README.md) |
| Foresight ring on an 8 GB card | off | the box runs +1.73 % without it | [2026-11-17-fs-ring-rtx5060](bench-results/2026-11-17-fs-ring-rtx5060/README.md) |
| Foresight ring on a 16 GB card | on (64, ahead 2) | inside the noise at 16 GB | unmeasured |
| `STRATA_HC_Q4` | off | +3.09 %, but a lossy switch: the text changes | [2026-11-20-hc-q4-rtx5060](bench-results/2026-11-20-hc-q4-rtx5060/README.md) |
| Script lock | on | parity and quality PASS, no speed claim | [2026-11-18-script-lock-universal-rtx5060](bench-results/2026-11-18-script-lock-universal-rtx5060/README.md) |

An NVIDIA desktop card and the SYCL and Metal builds are untested: start from the laptop config without
`--prefill-head-alias` and measure.
