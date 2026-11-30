# Tensor-core split GDN scan on an RTX 5060 Laptop: prompt prefill +2.78 % at ~90K

Fork code (`195f150aa`): `STRATA_GDN_TC_ANY_SMS=1` lifts the SM-count test for the tensor-core split GDN scan only.
The auto path probes the one-block `tc` form first; it keeps its own SM test and stays ineligible here. On 26 SMs the
probe refuses both tensor-core forms and the scan runs its plain piped variant. The key lets the split variant stand.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120, 26 SMs), CUDA 13, Linux, the platform power profile on
«performance» for the whole chain. Model: Qwen3.8-Flash-Next UD-IQ2_XS (512 experts a layer), its
[dense projections at Q6_K](../../../FORK.md#the-laptops-dense-projections-at-q6_k). Engine: the served
line at `f452d5be8`; the arm engine is that tree's `gdn_rec_tc` (engine/src/prefill/kernels.cu) with the one change
applied as an object swap, the rest of the objects and the link the same.

## Reference and arm

- Reference rows (`tk751a`/`tk751b`, `tk752a`/`tk752b`, `tk761a`/`tk761b`): the served engine. The tensor-core
  probe refuses the one-block `tc` («26 SMs < 48 value heads») and the scan takes the plain split form.
- Arm rows (`tk751tck` …): the engine copy with `STRATA_GDN_TC=1 STRATA_GDN_TC_ANY_SMS=1`. The engine logs
  `strata ab: STRATA_GDN_TC_ANY_SMS active=1 (split scan, 26 SMs < 48 value heads)` at every row start: the key
  runs in production.
- Both run the box's served configuration of that day (serve-newform.json in the `SERVE` line of `rows.log`); the
  ROW lines of `rows.log` list the bench's own additions to it (the logger cuts long lines).
- Warm-up rows `o675kw` and `o676kw` precede the rounds; they are not in any pair.

## Method

- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens;
  `g400a`, `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Row prefill = `R1`'s read rate; row decode
  = all generated tokens of the row over their generation time.
- Three fixed pairs, one per round: ref, arm, ref. The chain ran two rounds, then a top-up chain read the earlier
  pairs' state and added the third round. Δ = arm / mean(its two neighbour refs) − 1, in %.
- Null: none (two reference rows a round). The interval takes the arm's own sd with the degrees of freedom of the
  sd taken; t at 97.5 %.
- The arm changes sampled text. It is judged on prefill against the +1.8 % bar of a lossy prompt arm; decode must
  hold.

## Result

| metric | pair Δ (%) | mean | 95 % interval |
| --- | --- | --- | --- |
| prefill (`R1` read rate) | +2.74 +2.69 +2.90 | **+2.78** | **[+2.51, +3.04]** (sd 0.11, df 2) |
| decode (all five answers) | −0.56 +2.58 +5.10 | +2.37 | [−4.67, +9.42] (sd 2.84, df 2) |

The arm reads the cold 89,419-token prompt in 78.9-79.2 s (1128-1134 tok/s) against 81.2-81.5 s
(1098-1102 tok/s) for its reference rows. Decode holds: the centre is above −1 and the interval covers 0, and the
key never runs in decode (the GDN scan reads the prompt path only).

Reproduce: `python3 score.py rows.log --metric=prefill` (and `--metric=decode`).

## Quality gate

- Block 1: the hard set 9/11 against A's 10/11. The one discordant task (j01) is flaky on this model family
  (earlier gates read it failed in 4 of 7 runs). The replay gate passed clean: mixed script 0.0/10k, drift 0,
  CJK 0, end stops 0/22 against 5/28. The gap over the 11 pairs read UNDECIDED, so block 2 ran the hard set alone.
- Block 2: the hard set 11/11 against A's 8/11. Pooled over the 22 paired tasks: the arm lost 1, won 3; gap
  −0.091, one-sided 95 % upper bound +0.066 under the non-inferiority δ 0.10 → PASS.
- Verdict: KEEP on prefill (the 95 % lower bound above the +1.8 % bar, gate PASS), decode holds. Not served: the
  flag stays off, the switch decision belongs to the owner.

## Files

- `rows.log`: the chain's lines from its start specs to the last row (host paths replaced, the serve unit name
  removed, long lines cut by the logger).
- `score.py`: the pair Δ, the null and the interval from `rows.log`, one metric a call.
