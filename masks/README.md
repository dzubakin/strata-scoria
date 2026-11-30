# Expert masks of the test boxes

The masks the two test boxes serve with the float tier. The format and the tool that makes your own:
[docs/BUILD-FORK.md §5](../docs/BUILD-FORK.md#5-make-the-expert-masks).

| File | Knob | Experts a layer | Box | SHA-256 |
| --- | --- | --- | --- | --- |
| `base-sc256.mask` | `STRATA_FLOAT_BASE` | 256 | both | `fff577debb3add75a2dc749cadc7e45d7b4a900c7a648505f2ea44e0c33c0d99` |
| `boot-sc256-n44.mask` | `STRATA_EXPERT_MASK`, with `--float-extras 44` | 300 | laptop | `1568e9a7bb49abd27bdb98a70fd80d23d8a7516c784047f0afcdd161c119a4fd` |
| `boot-sc256-n22.mask` | `STRATA_EXPERT_MASK`, with `--float-extras 22` | 278 | desktop | `20282009aaa3d551d53b819c21aa590405526cfa80f8888c42de4d66899a635a` |

- The base is the expert set of the ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder, the 256-expert prune its authors
  made for code: in each of the 48 layers, the 256 expert ids that the Coder keeps. Why this base and why it stays
  fixed: [FORK.md](../FORK.md#why-the-coder-base-stays-fixed).
- A boot mask is the base plus the first 44 or 22 experts of each layer from a ranking of our own routing traces:
  the extras the engine starts with. The swap rounds replace them by demand, so a boot mask ranked from your own
  traces (`tools/make_masks.py --base base-sc256.mask`) changes only the first minutes of a session.
- Each boot mask holds the whole base in every layer.
