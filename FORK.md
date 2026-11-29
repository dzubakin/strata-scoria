# Strata float-tier fork

This is a fork of [Strata](https://github.com/Niko1221/Strata) (MIT License) on the v0.2.22 release. It adds a
"float tier" of MoE experts: the engine keeps a fixed base set of experts a layer and swaps a few more in and out by
demand. It also carries memory work for 16 GB and 8 GB cards, a few serve features and some fixes.

It is not an official Strata release. Use the upstream project unless you need one of the features below.

## Status

- Desktop: Radeon RX 7800 XT 16 GB (gfx1101), ROCm HIP, Ryzen 5 5600X, 32 GB RAM, NVMe SSD, Linux.
- Laptop: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux.
- Model: Qwen3.8-Flash-Next UD-IQ2_XS, 512 experts a layer. The expert mask code runs only for a 512-expert model.
- The SYCL and Metal builds are not tested.
- The base is v0.2.22. The fork takes each upstream release by a merge ([docs/FORK-SYNC.md](docs/FORK-SYNC.md)).

Build and run steps: [docs/BUILD-FORK.md](docs/BUILD-FORK.md).

## What the fork changes

Each feature is off until you set its knob, except the rows marked "always on". With no fork knob set, the engine
behaves as upstream v0.2.22.

| Feature | Knob | Default | Scope |
| --- | --- | --- | --- |
| Float tier: a routing mask, base experts, demand-swapped extras | `STRATA_EXPERT_MASK`, `STRATA_FLOAT_BASE`, `--float-extras N` | off | 512-expert models |
| Float tier tuning: burst lane, reserve, boot prior, read aim, session prior | `STRATA_FLOAT_BURST`, `STRATA_FLOAT_RESERVE`, `STRATA_FLOAT_RESERVE_SCOPE`, `STRATA_FLOAT_BOOT_PRIOR`, `STRATA_FLOAT_READ_AIM`, `STRATA_FLOAT_PRIOR` | off | float tier |
| Language tables: a request's language aims the extras before the prompt read | `STRATA_FLOAT_TABLES` | off | float tier; the server sends the language only to an engine with `--float-extras` |
| The float arena fits the room left under a cgroup memory limit | `STRATA_ROOM_CACHE_DIV`, `STRATA_ARENA_AFTER_GIB`, `STRATA_ARENA_LIMIT_HEADROOM_GIB` | always on; the knobs tune it | Linux |
| Foresight swap ring: one shared slot ring a card for the predicted experts | `STRATA_FS_RING`, `STRATA_FS_RING_AHEAD`, `STRATA_FS_RING_INFLIGHT` | off | CUDA, HIP |
| Lazy K/V host copy and its shrink | `STRATA_KV_HOST_LAZY`, `STRATA_KV_HOST_SHRINK` | off; not on Windows | `--kv-resident` |
| No RoPE table when native rope and the native indexer compute the angles | — | always on | CUDA, HIP |
| End-token floor | `STRATA_EOS_MIN` | off | any model |
| Conversation disk tier: parked conversations as session files | `STRATA_CONV_DISK_DIR` and its `STRATA_CONV_DISK_*` knobs | off | Linux |
| No park for a prompt that continues the live conversation | `STRATA_PARK_CONTINUE` | off | conversation cache |
| `--prefill-head-alias` with DFlash2, the drafter's experts lent to the alias layout | `STRATA_ALIAS_DRAFT_ROOM`, `STRATA_ALIAS_MARGIN_MIB` | off | 8 GB cards |
| DFlash2 draft head: `=runs` reads the head's long id runs in place; the draft graphs and the slot drafters follow a moved head | `STRATA_DF2_HEAD`, `STRATA_BATCH_DF2` | `runs` off; the fixes always on | DFlash2 |
| A rows-aware PCIe pick for the missed experts | `STRATA_PCIE_ROWS` | off | CUDA, HIP |
| The split GDN scan runs on a card under 48 SMs | `STRATA_GDN_TC_ANY_SMS` | off | CUDA, prompt prefill |
| IQ3/IQ2 gate-up rows load a block at once | `STRATA_IQ_FAST` | off | CPU expert runs; needs AVX-512 |
| Picks that mix or continue across scripts are banned | `STRATA_SCRIPT_LOCK` | off; served configs set it | any model |
| The draft head loads beside the first answer tokens' refill | `STRATA_HEAD_BESIDE_REFILL` | off | head-alias |
| Hyper-connection rows read as Q4_0, a lossy requantization | `STRATA_HC_Q4` | off | fused GR runs |
| Arena pages go to the hottest cached experts around the predicted pick | `STRATA_VRAM_ONLY_MIB=<mib>` | off | Linux, with `--serve`, CUDA and HIP |
| Draft traces | `STRATA_SPEC_TRACE`, `STRATA_SPEC_SHADOW_MTP` | off | debugging |
| `lm_run` takes the pack's expert count | — | always on (bug fix) | any pruned pack |
| Serve: words-only loop check, a recovery tail, run log times, boolean strings, a doubled `</parameter>` ends at its first close | — | always on | any model |
| The fit keeps a `--kv-resident` set by hand | — | always on | `strata_control` |
| `tools/make_masks.py`: masks and language tables from routing traces | — | tool | float tier |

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
decode speed. The boxes now run 256 base experts with 55 extras (desktop) or 44 (laptop) on IQ2_XS; that kept mass
has no proof record yet.

The end-token floor: `STRATA_EOS_MIN=<tau>[,<k>]`. The model sometimes stops mid-text with an end token of
probability 0.25-0.89, while a clean end has 0.999 (median). The floor replaces an end token below `tau` with the best
other token, at most `k` times a request. The desktop runs `0.9,8`.

## Measured on the test boxes

Each row is a kept change of a box's served configuration. The proof directories hold the rows, the scorer and the
method. A row marked "proof pending" was measured before the current proof form; its run is planned.

Desktop (RX 7800 XT 16 GB, HIP):

| Change | Result | Proof |
| --- | --- | --- |
| `STRATA_FUSE_CONVAB=1` (upstream setting) | +4.44 %, 95 % interval [+0.61, +8.26], 4 pairs at ~90K; served | [2026-11-16-fuse-convab-gfx1101](docs/bench-results/2026-11-16-fuse-convab-gfx1101/README.md) |
| `STRATA_ROUTE_TAIL_SKIP` 5 against 7 (upstream setting) | +5.13 %, [+0.90, +9.36], 4 pairs; the quality check holds | [2026-11-16-route-tail-skip-5-gfx1101](docs/bench-results/2026-11-16-route-tail-skip-5-gfx1101/README.md) |
| `STRATA_KV_HOST_LAZY=1` + `STRATA_KV_HOST_SHRINK=1` | 200K → 20K conversation: RssAnon −2.12 GiB; served | [2026-11-16-kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| `STRATA_FS_RING=64` + `STRATA_FS_RING_AHEAD=2` | as an 8 GB card: +14.4 %; at 16 GB inside the noise; served | proof pending |
| `--short-read 32` with `--prefill-head-alias` (upstream) | as an 8 GB card: a follow-up read 896 → 261 ms | proof pending |
| Float tier, base 256 + 55 extras | kept mass on IQ2_XS | proof pending |

Laptop (RTX 5060 Laptop 8 GB, CUDA):

| Change | Result | Proof |
| --- | --- | --- |
| `STRATA_ROUTE_TAIL_SKIP` 5 against 6 (upstream setting) | +3.14 %, [+0.50, +5.78], 6 pairs; the quality check holds; served | [2026-11-16-route-tail-skip-5-rtx5060](docs/bench-results/2026-11-16-route-tail-skip-5-rtx5060/README.md) |
| `STRATA_KV_HOST_LAZY=1` + `STRATA_KV_HOST_SHRINK=1` | RssAnon −2.12 GiB, as on the desktop; served | [2026-11-16-kv-host-shrink](docs/bench-results/2026-11-16-kv-host-shrink/README.md) |
| The ring: `STRATA_FS_RING=64`, `_AHEAD=2`, `STRATA_LOOKAHEAD_K=6`, `STRATA_FS_RING_INFLIGHT=2`, `--vram-reserve-mib 1095` | not proven: on the form of 17.11 the box runs +1.73 %, [+0.39, +3.06], 6 pairs, without it (decode, the prompt read flat); an earlier form measured +5.4 / +5.5 %. Off since 18.11: the box serves without it | [2026-11-17-fs-ring-rtx5060](docs/bench-results/2026-11-17-fs-ring-rtx5060/README.md) |
| No RoPE table | prefill +8.67 %, [+4.11, +13.23], 3 pairs; decode +1.23 %; served. On the desktop (HIP): no gain | [2026-11-17-rope-table-skip-rtx5060](docs/bench-results/2026-11-17-rope-table-skip-rtx5060/README.md) |
| `--short-read 32` (upstream) | a follow-up read −83 % (87 ms against ~520 ms at ~90K), 3 pairs; served | [2026-11-17-short-read-32-rtx5060](docs/bench-results/2026-11-17-short-read-32-rtx5060/README.md) |
| `STRATA_GDN_TC_ANY_SMS=1` | prompt prefill +2.78 %, 3 pairs at ~89K (95 % interval above the +1.8 % bar, quality gate PASS); served | [2026-11-26-gdn-tc-any-sms-rtx5060](docs/bench-results/2026-11-26-gdn-tc-any-sms-rtx5060/README.md) |
| Float tier, base 256 + 44 extras | kept mass on IQ2_XS | proof pending |
| `STRATA_HC_Q4=1` | decode +3.09 %, [+0.34, +5.83], 6 pairs at ~90K; a lossy switch: sampled text changes | [2026-11-20-hc-q4-rtx5060](docs/bench-results/2026-11-20-hc-q4-rtx5060/README.md) |
| The universal script lock (`STRATA_SCRIPT_LOCK=1`) | parity PASS, no speed claim; the quality gate PASS | [2026-11-18-script-lock-universal-rtx5060](docs/bench-results/2026-11-18-script-lock-universal-rtx5060/README.md) |

## Not in this fork

- Machine-specific parts: service units, run configs, build wrappers, bench chains, hipBLASLt tables.
- Expert masks and language tables: a good mask depends on your workload. `tools/make_masks.py` builds them from a
  routing trace of your own (docs/BUILD-FORK.md, step 5).
- Levers that measured neutral or worse on the test boxes.

## License and credits

MIT, the same as upstream (see [LICENSE](LICENSE)). Strata is by Niko1221 and the Strata contributors.
