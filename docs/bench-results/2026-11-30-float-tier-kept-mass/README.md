# Float tier kept mass on an RTX 5060 Laptop: 0.902 at ~90K, 0.860 over topic changes, 0.911 in live use

How much of the full 512-expert model's routing weight the float tier serves, in the laptop's served form.

Box: GeForce RTX 5060 Laptop GPU 8 GB (sm_120), CUDA 13, Linux, 48 GB of RAM, the platform power profile on
«performance». Model: the full 512-expert Qwen3.8-Flash-Next UD-IQ2_XS GGUF with its
[dense projections at Q6_K](../../../FORK.md#the-laptops-dense-projections-at-q6_k).

## Arms

- Float arm (`p1fl`, `p2fl`): the box's served form with `STRATA_TRACE_FLOAT=1`. The base is the 256 experts a
  layer of the ISTA-DASLab GSQ-RCO Coder prune (`base-sc256.mask`, `STRATA_FLOAT_BASE`); the boot mask adds the
  first 44 extras (`boot-sc256-n44.mask`, `STRATA_EXPERT_MASK`); `--float-extras 44`.
- Static arm (`p1st`, `p2st`): the same form with `STRATA_FLOAT_BASE` unset. The engine then routes over the boot
  mask's 300 experts a layer and runs no float rounds.
- The `LIVEENV` lines of `rows.log` show the float keys of each arm.

## Method

- "Kept mass" of a round: the share of the full model's routing weight (the shadow router's top-10 over all 512
  experts) that the routable experts serve. The engine prints one line a round, every 16 tokens.
- A row is a fresh engine and five requests on one 89,419-token prompt: `R1` reads it and writes 400 tokens;
  `g400a`, `g400b`, `s400` and `s1200` reuse it and write 400 or 1200. Pair 1 runs static then float, pair 2 float
  then static.
- The topic series (`topic`): a fresh float-arm engine reads the same 90K prompt. Then it answers six short
  requests of a new conversation, 250 tokens each. The six topics are unrelated: a clinic notice, a bug triage, a
  Python rewrite, coin flips, a soup recipe, a translation. The `TURN n` lines split its log by request.
- Live use: the box's own serve runs with `STRATA_TRACE_FLOAT=1` on real work. `live-segments.txt` is the table of
  its log: one line an engine run (94 runs, 1,051,214 rounds).

## Result

| Set | Rounds | Kept mass, mean | Rounds under 0.8 |
| --- | --- | --- | --- |
| ~90K rows, float arm (2 rows) | 337 | **0.902** | 0.9 % |
| Topic changes (6 turns) | 81 | **0.860** (0.726-0.894 a turn) | 11.1 % |
| Live serve (94 engine runs) | 1,051,214 | **0.911** (0.875-0.933 over the 54 runs of 1000+ rounds) | 6.7 % |

- The float tier stays active to the end of the 90K prompt (round `pos` 90,613). The lowest round of a row (0.508)
  is the prompt read: one round spans the whole 89K-token read.
- A topic change lowers the mean by about 4 points; no turn collapses. The sixth turn has only 3 rounds (a
  167-character answer).
- The static arm prints no round line, by design: the engine starts the float tier only with `STRATA_FLOAT_BASE`.
  So the run gives no kept-mass difference between the arms.

Decode, float arm against static arm, prefix reused, the DFlash2 drafter on:

| Pair | `s1200` answer | All six answers of the row |
| --- | --- | --- |
| 1 (static, then float) | +3.5 % (65.6 against 63.4 tok/s) | −3.9 % |
| 2 (float, then static) | −6.7 % (56.5 against 60.6 tok/s) | −4.1 % |

On the `s1200` answer the sign flips between the pairs: no gain, no loss. The all-answer rate is ~4 % lower for the
float arm in both pairs; two pairs cannot prove or rule out that cost. The draft acceptance swings between rows (74-83
% on `s1200`), and both rates include the draft cycle.

Reproduce: `python3 kept.py float-rounds.log live-segments.txt`.

## Scope

- One box, one model, one 90K prompt, two pairs; one topic series; one box's live traffic.
- No quality comparison: kept mass is a routing measure, not a task score.
- The desktop's form (256 + 22 extras on UD-IQ3_XXS) is not in this run.

## Files

- `float-rounds.log`: the round and answer lines of the five engine logs, each prefixed by its row.
- `rows.log`: the chain's lines (host paths replaced, the run tags removed).
- `live-segments.txt`: one line an engine run of the live serve.
- `kept.py`: the tables above from these files.
