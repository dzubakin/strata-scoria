# Taking an upstream release into the fork

The maintainer's procedure for each upstream release. [BUILD-FORK.md](BUILD-FORK.md) has the build steps for fork
users.

## 1. Merge, do not rebase

The fork is published as a fork of upstream. A rebase rewrites the published commits and breaks every clone. A merge
keeps them, and the merge commit records how each conflict was resolved.

Cadence: each upstream release tag that touches `engine/src/`, at least monthly. A release with only app or
packaging changes waits for the next one.

## 2. Merge on a scratch branch

```sh
git fetch upstream --tags
git switch -c sync/vX.Y.Z main           # the published line; merge the branch back into main when green
git merge --no-edit vX.Y.Z
git diff --name-only --diff-filter=U
```

## 3. Resolve the conflicts

Record each conflict and its resolution in the merge message. The merge of v0.2.15 (954 upstream commits past
v0.2.13) had conflicts in ten files. Each kind has a rule:

| Place | Kind | Rule |
| --- | --- | --- |
| `CMakeLists.txt`, test case files | both sides add tests | keep both |
| `src/program/generate.cpp` | both sides add state or a step in one place (the float extras flag, the extras key, the end-token floor, the park at exit) | keep both; a token that upstream forces wins over the floor |
| `include/strata/core/conversation_cache.hpp` | upstream moved the eviction loop | move the fork's `on_evict` call with it, so the disk tier still gets every evicted entry |
| `src/core/expert_source.cpp` and its header | upstream's container rule covers what a fork rule covered | take upstream's rule; keep the fork's knob (`STRATA_ROOM_CACHE_DIV`) on top of it |
| `serve/server.py` | upstream removed or moved code next to a fork patch | take upstream's side; keep the extras key, the CJK ban, the main-first hold and the eager restart |
| `README.md` | conflicts by design: the page is the fork's own and links the upstream README | keep ours (`git checkout --ours README.md`); then read upstream's README diff (`git diff <old tag> <new tag> -- README.md`) for anything the fork docs must carry, such as a new knob or a changed install step; update the base version the page names. Four upstream tests read upstream's README lines; they leave `README.md` out (`test_install_scripts_env`, `test_tui2_023_versions`) or skip (`test_net_install_sh` `test_the_readme_lines`, `test_inkling_lineup` `test_the_docs_list_the_five_builds_and_the_gsq_credit`): on a conflict in them keep that change |
| `.github/CONTRIBUTING.md`, `docs/README.md` | a fork block at the top of an upstream text | keep the fork block; take upstream's side below it; update the base version the block names |
| a file whose fork change upstream took since | — | take upstream's side |
| `terminal/data/settings-register.json`, `docs/SETTINGS.md` | generated; the register also keeps hand fields (`HAND_FIELDS` in `tools/settings_register.py`) | take upstream's; copy the hand fields of the fork's own keys from the fork side of the merge into it; then regenerate (below). Upstream's file lacks the fork's keys, so the regenerate alone leaves them without a status |

A small script can apply these rules to one merge. Read each hunk first: let the script stop on a hunk of another
shape, not guess.

The merge of v0.2.22 (upstream b28ca95e3, 40 commits past v0.2.21.1) had one conflict: the generated register
`terminal/data/settings-register.json`. Take upstream's side. The fork's 48 own keys copy from the fork side, with
their hand fields; upstream's hand fields win where both sides set one, none differed. Then regenerate with
`--docs`. `STRATA_VRAM_ONLY_MIB` gets status `opt-in`.

Then regenerate the register and the settings page on the merged history:

```sh
python tools/settings_register.py
python tools/settings_register.py --docs
```

## 4. Check on the desk

1. `python tools/check --only cmake-cpu,py-serve,py-tools,py-tests` on the merge and on the plain tag. Only a
   failure on the merge alone counts.
2. A machine without a GPU or without IPv6 fails some cases on the plain tag too (a GPU ordinal, an IPv6 loopback,
   a terminal storage path).
3. A host syntax check of `src/program/generate.cpp` with the CUDA headers, then the HIP and CUDA builds.
4. Scan the merge's own lines for private data, as for any fork commit.

## 5. Build and pair on each test box

Build only while no benchmark runs on the box, and under `nice -n 19`. Build in a separate tree: the served engine
keeps serving until the switch.

1. A parity pair: the merged build against the served build, the same run config, greedy answers with log-probs.
   The gaps across builds stay within twice the gaps of one build against itself.
2. A speed pair at ~90K tokens: the pooled score stays inside the noise of the served build.
3. The task tests pass as on the served engine; the float tier's `strata float:` lines appear and the kept share
   stays in its usual range.
4. Switch the served engine to the new binary. Keep the old binary and the old run config for a rollback.

## 6. Publish

Fast-forward the fork branch to the sync merge. Push it only with the owner's yes. Then note the new base in
[FORK.md](../FORK.md).
