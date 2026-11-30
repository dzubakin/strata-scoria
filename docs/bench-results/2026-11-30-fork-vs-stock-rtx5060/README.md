# Fork vs stock v0.2.23 on an RTX 5060 Laptop: decode −16 %, prefill −77 % for stock at ~90K

The end-to-end gap between the box's served fork form and stock upstream v0.2.23 on the same laptop, model and
prompt.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, 48 GB of RAM, the platform power profile on
«performance» for the whole chain. Model: the full 512-expert Qwen3.8-Flash-Next UD-IQ2_XS GGUF with its
[dense projections at Q6_K](../../../FORK.md#the-laptops-dense-projections-at-q6_k); both arms read this same file.

## Reference and arm

- Reference rows (`v57a`/`v57b` … `v59a`/`v59b`): the fork's served form of that day: the float tier (a 256-expert
  base plus 44 extras a layer), the fork's memory knobs, the tuned DFlash2 drafter pack at `--spec 6`,
  `--draft-conf 0.7`.
- Arm rows (`v57stk` … `v59stk`): stock v0.2.23 built from its tag for the same card, with upstream's own server.
  The arm drops `--float-extras` and every environment key the stock tree never reads. It also drops
  `--prefill-head-alias`: stock refuses it without `--mtp`. The drafter goes back to the stock pack at `--spec 5`,
  `--draft-conf 0.5`. Model, context and the other upstream arguments stay as served.
- The `CMP` lines of `rows.log` list each arm's exact changes against the served form.

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens;
  `g400a`, `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Row decode = all generated tokens of the row
  over their generation time; row prefill = `R1`'s read rate.
- Three fixed rounds of ref, arm, ref. Δ = arm / mean(its two neighbour refs) − 1, in %. The interval takes the
  arm's own sd, t at 97.5 % (df 2).

## Result

| metric | pair Δ for stock (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| decode (all five answers) | −11.97 −20.86 −15.56 | **−16.13** | **[−27.24, −5.01]** |
| prefill (`R1` read rate) | −78.05 −77.88 −76.47 | **−77.47** | **[−79.61, −75.32]** |
| score (0.96 × decode + 0.04 × prefill) | −14.61 −23.14 −17.99 | −18.58 | [−29.25, −7.91] |

Read from the fork's side: the fork decodes ~1.19× and prefills ~4.4× as fast as stock on this box. The fork reads
the 90K prompt at 1119-1126 tok/s; stock reads it at 247-264 tok/s (339-362 s against ~80 s).

Memory: stock peaks at 39.9-41.2 GiB of process RSS (the service unit at 42.6-42.8 GiB) against 28.1-28.2 GiB for
the fork. VRAM peaks at 7438 MiB (stock) and 7722 MiB (fork).

Reproduce: `python3 score.py rows.log --metric=decode` (and `--metric=prefill`, `--metric=score`).

## Scope

- One box, one model, one prompt length, three pairs.
- The gap is the fork's whole served form: the float tier, the memory knobs, the serve fixes, and the tuned upstream
  drafter pack and `--spec 6` (the stock arm runs the stock pack at `--spec 5`). The tuned pack alone is worth
  +2.76 % decode on this box
  ([2026-11-30-dflash2-tuned-pack-rtx5060](../2026-11-30-dflash2-tuned-pack-rtx5060/README.md)).
- Quality is not compared: both arms run the same weights and a lossless drafter.

## Files

- `rows.log`: the chain's lines from its start specs to its end (host paths replaced, the serve unit name and the run
  tag removed).
- `score.py`: the pair Δ and the interval from `rows.log`, one metric a call.
