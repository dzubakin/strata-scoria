# Fork vs stock v0.2.23 on a 16 GB Radeon in a 32 GB box: the full 512-expert model at ~90K

The question: can stock upstream v0.2.23 serve the full 512-expert Qwen3.8-Flash-Next UD-IQ3_XXS GGUF on a
desktop with 16 GB of VRAM and 32 GB of RAM, and how fast, next to the fork's float tier on the same box?

Box: Radeon RX 7800 XT 16 GB (gfx1101), ROCm/HIP, Linux, 31.2 GiB of RAM, 8.5 GiB of swap, one NVMe drive.
Model: the full 512-expert UD-IQ3_XXS GGUF (four shards) and its base pack, `--max-context 262144`.

## Arms

- Fork: the box's served form, the fork line with the float tier (`--float-extras 22` over a 256-expert boot
  mask), the DFlash2 drafter (`--spec 5`, `--draft-conf 0.5`).
- Stock: upstream v0.2.23 built from its tag for the same card, with upstream's own server, the same arguments
  minus `--float-extras`, the same drafter pack and draft settings, and none of the fork-only environment keys.
  The `engine started` lines of `rows.log` give the full argument list.

## Method

- One row = a fresh engine and three requests on one 89,542-token prompt: answer 1 reads the prompt and writes 400
  tokens, answers 2 and 3 reuse it and write 400 each.
- A RAM guard watches the system swap every 5 s and stops the stock engine above a set limit, so the box stays
  usable; the limit was raised from run to run to see how far stock gets.
- Fork rows ran right before each stock run in the same chain (the `warmup` and `rf90-01` ROW lines).

## Result

| run | stock form | outcome |
| --- | --- | --- |
| 1 | automatic RAM copy (sized to 20.62 GiB) | guard stop during load: swap +605 MiB (limit 512), RSS 28.9 GiB |
| 2 | automatic RAM copy (sized to 20.70 GiB) | guard stop ~85 s into load, before the model is served: swap +7.6 GiB (limit 4096) |
| 3 | `--resident-budget-gib 17` | loads; the 90K prompt streams the GGUF from the SSD (~0.9 GB/s, ~296 GiB read in ~400 s); guard stop at decode start (swap +3.2 GiB, limit 2048) |
| 4 | `--resident-budget-gib 15` | loads; answers 1 and 2 complete; guard stop in answer 3 (swap 8.25 GiB, limit 6144) |

Run 4 against the fork rows of the same chain:

| metric | stock v0.2.23 (run 4) | fork | Δ |
| --- | --- | --- | --- |
| prefill, 89,542 tokens | 248.1 tok/s (360.9 s) | 1873-1907 tok/s | ≈ −87 % |
| decode, 400 tokens | 11.4 tok/s (answer 1), 15.2 tok/s (answer 2) | 56.6-68.4 tok/s per answer, ≈ 63 | ≈ −79 % |
| RAM | peak RSS 29.1 GiB, system swap to 8.5 GiB | RSS 26.5 GiB, peak 27.0 GiB, ~3.2 GiB available, no swap growth | |
| SSD reads | 337 GiB in 485 s (745 MB/s mean) | ~4.4 GiB for answer 1, ~1 GiB for answers 2-3 | |

Stock's own prefill plan says why: «file set 25.4 GiB does not fit the page cache 6.5 GiB -> about 109.1 GB read
from the drive per 32768-token prompt». With a resident budget the experts that do not fit RAM are read from the
GGUF on every prompt chunk, and the decode pages them in again (answer 2: 7.5 GB read, 38,134 major faults).

**This is one pair with no interval.** Stock cannot finish a row on this box, so the usual paired protocol (fresh
engines, several rounds, a 95 % interval) cannot run; the deltas above are single readings. What the run does show
plainly: in 32 GB of RAM stock v0.2.23 serves this model only with a hand-set `--resident-budget-gib`, and even
then it pushes the box into swap within three answers; the fork serves it with RAM to spare.

## Scope

- One box, one model, one prompt length. A 64 GB box would hold stock's automatic RAM copy; that is not measured
  here.
- The fork's gain here is the float tier as a whole (which experts stay in VRAM and RAM, and how the rest is read),
  not one switch.
- Quality is not compared: both arms run the same weights and a lossless drafter.

## Files

- `rows.log`: the chain's lines (host paths replaced, the serve unit and run tags removed, long lines cut by the
  logger), then selected lines of the stock engine's log for each of the four runs: the start arguments, the RAM
  copy sizing, the prefill plan, and the per-request timings and file-tier I/O.
- The swap and RSS figures come from the box's 5 s memory sampler, which is not shipped: it lists the host's
  processes.
