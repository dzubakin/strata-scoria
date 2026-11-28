# The universal script lock on an RTX 5060 Laptop: a parity run and a quality gate

The fork carries it in commits `3bef256e1` and `d0d1fed5c`. `STRATA_SCRIPT_LOCK=1` bans a sampler candidate whose
start letter sits in another word's script. The earlier form banned Latin-ASCII glue only; the universal one
carries the word's script across combining marks and split-byte tokens. It gives a script id to each letter of 33
alphabets; Han, Kana, Hangul and the like stay free by design. No speed claim follows: the run measures parity and
the gate.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, the platform power profile on «balanced» for the
whole run. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer). Engine: refs the served line of that day with
the prior form of the lock; arms the same configuration and the universal engine.

## Reference and arm

- Reference rows (`ula` .. `ulg`): the served engine with the prior form of the lock on. Seven of them, back to
  back, make the chain's reference triplets.
- Arm rows (`ulu1` .. `ulu6`): the same serve, engine at the universal form. Each arm sits between two reference
  rows.
- Both run serve-newform.json (the `SERVE` line of `rows.log`); the ROW lines list the bench's own additions (the
  logger cuts long lines).
- The pooled score is 0.96 x Δ decode + 0.04 x Δ prefill. Null pairs: five, from the inner reference rows.

## Result: parity

| metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| pooled score | −4.55 −1.84 +0.68 +0.97 +0.52 −1.86 | **−1.01** | **[−3.27, +1.24]** (sd 2.15, df 5) |
| decode | −4.73 −1.92 +0.67 +1.01 +0.54 −1.94 | −1.06 | [−3.40, +1.28] |
| prefill | −0.26 +0.15 +0.76 −0.05 +0.03 +0.08 | +0.12 | [−0.47, +0.71] |

The decode gaps follow the draft acceptance of the sampled texts (0.533 against 0.569 / 0.575 in two pairs). With
the acceptance held, the mean reads +0.12 % [−1.02, +1.27]. Package power paired: +0.01 W [−0.50, +0.52]. Every
interval holds 0: no proven loss → **parity PASS** (the keep rule reads the centre −1.01 % ≥ −1.8 %).

Reproduce: `python3 score.py rows.log --metric=score` (and `--metric=decode` / `--metric=prefill`).

## Quality gate and tests

- Ru replay to 80K: mixed script 0.0/10k (0 of 2350 Cyrillic words) against live 0.0/10k (0 of 2035); Russian
  requests answered in Russian 15/15 a side; drift 0, CJK 0; one engine start each. Abrupt end stops 2/19 against
  4/15: inside the run-to-run spread. The universal rule over the same replies: 0 of 2318 against 0 of 1986 →
  **gate PASS**. The replay does not provoke the leak, so it shows no regression, not the fix.
- `script_lock_test` on the box's pack: rc 0 (215 checks of real vocabulary pieces); GPU `sampler_parity` ctest 4/4
  with the lock off stays bitwise equal; the break builds `row0`, `rowidx`, `anyletter` come up red.
- A cross-host control ran on the desktop form of the same engine: parity PASS there too. The pooled score read
  −0.44 % [−3.49, +2.60]. The ru gate PASS: the hard set lost none of live's passes, mixed 0.0 against 0.0/10k,
  Russian 16/16. Its rows sit there, not here.

## Verdict

The universal form takes the prior form's place at no proven cost. Parity PASS in both readings and the gate PASS;
the leak routes close by the unit tests and the GPU tests. Switched on the serve lines of both test hosts that
day. The lock is on by default now (`STRATA_SCRIPT_LOCK=1`).

## Files

- `rows.log`: the chain's lines from its start spec to the last row (host paths replaced, the serve unit name
  removed, long lines cut by the logger).
- `score.py`: the pair Δ, the null and the interval from `rows.log`, one metric a call.
