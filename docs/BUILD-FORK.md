# Build and run the float-tier fork

These steps add to the upstream guides: [SOURCE_INSTALL.md](SOURCE_INSTALL.md) and [AMD_HIP.md](AMD_HIP.md). Read
[FORK.md](../FORK.md) first for what the fork changes.

## 1. Get the source

```sh
git clone <this fork's URL> strata-fork
cd strata-fork
git checkout sync/v0.2.23-rc
```

## 2. Build the engine

The requirements are the upstream ones. `-DSTRATA_MMQ=ON` builds llama.cpp's MMQ prompt kernels; a default build
leaves them out since v0.2.15, and the prompt read is slower without them.

AMD (tested on gfx1101). Set the architecture of your card:

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DSTRATA_MMQ=ON -DSTRATA_PREFILL_MMQ=ON
cmake --build build-hip --target strata -j4
```

NVIDIA (tested on an RTX 5060 Laptop GPU, sm_120, CUDA 13):

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_MMQ=ON
cmake --build build-cuda --target strata -j8
```

A hand-built HIP engine has no hipBLASLt tuning table. Point the engine at the table for your card as
[AMD_HIP.md](AMD_HIP.md) describes, or prompt reads run slower.

## 3. Run the checks

On a machine without a GPU:

```sh
python tools/check --only cmake-cpu,py-serve,py-tools,py-tests
```

The fork adds CPU tests for its own parts (`kv_lazy_test`, `float_prior_test`, `conversation_disk_test`,
`serve/test_float_extras.py`, `serve/test_main_first.py`, `tools/test_make_masks.py`).

## 4. Prepare the model

Use the upstream setup for the model pack, the tokenizer and the MTP runtime:

```sh
./setup.sh --build --no-start
```

The float tier needs a 512-expert model (Qwen3.8-Flash-Next). Start the engine from the fork's binary: set `exe` in
the run config to `build-hip/strata` or `build-cuda/strata`.

## 5. Make the expert masks

The fork ships no masks: a good mask depends on your workload. Both mask files use one format:

```text
# comment
0: 3 17 25 40 ...
1: 8 11 19 ...
```

Each line names a layer and the expert ids (0-511) that the layer may route to. A layer without a line keeps all
512 experts.

- The base mask (`STRATA_FLOAT_BASE`): the experts that never leave. We use 256 a layer. Fewer than 256 failed our
  task tests.
- The boot mask (`STRATA_EXPERT_MASK`): the base plus the first `N` extras of each layer, where `N` is the
  `--float-extras` value. The float tier swaps the extras from there.

To build them, record a routing trace of a typical prompt: a one-shot run with `--dump-routing FILE` (see
`tools/make_profile.py`). Record it without `STRATA_EXPERT_MASK`, so that every expert can be routed. Then run:

```sh
python tools/make_masks.py trace-*.bin --out-dir masks --base-size 256 --extras 55
```

The tool ranks the experts of each layer by their mean routing weight a token. It writes `masks/base-256.mask`,
`masks/boot-256-n55.mask` and the language table `masks/extras-default.txt`
(`STRATA_FLOAT_TABLES=default:masks/extras-default.txt`).
It also prints the share of the trace's routing weight that each mask keeps. Use `--base FILE` to keep a base you
already have. Use `--rank TABLE` to make the boot masks for another `N` from a table, without a trace.

### A table for the language you write in

The server tags each request with the language that the client declares. Claude Code declares it in the system
prompt: "Always respond in Japanese." gives the tag `japanese`. A request with no declared language gets `default`.
When a table has the tag, the engine moves the extras to that table before it reads the prompt. A tag without a
table moves nothing.

The model routes the words of a language other than English to experts that English work seldom uses. After an
English stretch (thinking, tool calls) the float tier has evicted them, and the first words of the answer run on
substitutes. A language table brings them back. To build one:

1. Record the traces of a few typical requests in your language: one-shot runs with `--dump-routing FILE`, without
   `STRATA_EXPERT_MASK`. Use real requests from your own work.
2. Build the table from your work traces (step 5) and the language traces. Take your base, so the boot masks stay:

   ```sh
   python tools/make_masks.py trace-*.bin --base masks/base-256.mask --out-dir masks --extras 55 \
       --lang japanese --lang-traces ja-*.bin --lang-head 27
   ```

   The first `--lang-head` experts of each layer come from the language traces, the rest from your work traces. A
   tab that answers in Japanese still thinks and calls tools in English, so the table keeps the work experts too.
   About half of `--float-extras` is a good start.
3. Add the table: `STRATA_FLOAT_TABLES=default:masks/extras-default.txt,japanese:masks/extras-japanese.txt`.
4. Optionally, add `STRATA_FLOAT_RESERVE=18,0.5` with `STRATA_FLOAT_RESERVE_SCOPE=aimed`. The reserve keeps the
   language experts through the English stretches of a tab with a language table. Other requests run without it.

## 6. Configure the server

Add the knobs to the run config (the JSON that `serve/server.py --config` reads). An example for a 16 GB card with
32 GB RAM; replace the paths:

```json
{
  "exe": "build-hip/strata",
  "args": ["--pack", "/path/to/pack", "--native", "/path/to/model-00001-of-00003.gguf",
           "--expert-cache", "auto", "--spec", "5", "--draft", "dflash2", "--kv", "int8",
           "--kv-resident", "32768", "--max-context", "262144", "--float-extras", "55"],
  "env": {
    "STRATA_EXPERT_MASK": "/path/to/boot-256-n55.mask",
    "STRATA_FLOAT_BASE": "/path/to/base-256.mask",
    "STRATA_FLOAT_BURST": "0.06,4,32,2,16",
    "STRATA_FLOAT_BURST_GUARD": "1",
    "STRATA_FS_RING": "64",
    "STRATA_FS_RING_AHEAD": "2",
    "STRATA_KV_HOST_LAZY": "1",
    "STRATA_KV_HOST_SHRINK": "1",
    "STRATA_EOS_MIN": "0.9,8",
    "STRATA_SERVE_CJK_BAN": "1",
    "STRATA_TRACE_FLOAT": "1"
  }
}
```

An 8 GB card adds `--prefill-head-alias` and `--short-read 32`, takes fewer extras (44) and sets the ring's
`STRATA_LOOKAHEAD_K=6` and `STRATA_FS_RING_INFLIGHT=2` with `--vram-reserve-mib 1095`.

Start the server as upstream does: `.venv/bin/python serve/server.py --engine strata --config <file> --port 8080`.

## 7. Check that the float tier runs

With `STRATA_TRACE_FLOAT=1` the engine prints one `strata float:` line a round. The line shows the swaps and the
kept share. No such line means the base or the boot mask did not load: the start log names the reason.

## Optional knobs

| Knob | Effect |
| --- | --- |
| `STRATA_FLOAT_SWAPS` | swaps a 1000 tokens over all layers (default 960, 0 = demand only) |
| `STRATA_FLOAT_HALF` | the demand's half-life in tokens (default 256) |
| `STRATA_FLOAT_TABLES=<lang>:<file>,...` | language tables; a request's `extras=<lang>` aims the extras |
| `STRATA_FLOAT_RESERVE=<R>,<kappa>[,<half>]` | keeps extras that a burst made hot |
| `STRATA_FLOAT_RESERVE_SCOPE=aimed` or `<tag>,...` | the reserve holds only for a request whose language tag has a table, or for these tags (unset = every request) |
| `STRATA_FLOAT_BOOT_PRIOR=<c>` | keeps the boot extras unless a newcomer has clear demand |
| `STRATA_FLOAT_READ_AIM=<X>` | a prompt read takes X more swaps |
| `STRATA_FLOAT_PRIOR` | a session usage prior keeps the extras a session needs in short recurring stretches |
| `STRATA_EOS_LOG=1` | logs each emitted end token with the head's three best tokens |

## Keep up with upstream

The fork takes each upstream release by a merge, not a rebase, so its published history does not change. The
maintainer's procedure, with the rule for each kind of conflict, the checks and the switch:
[FORK-SYNC.md](FORK-SYNC.md).
