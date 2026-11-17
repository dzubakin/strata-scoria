"""The fork's tuner arms: each one is planned only on the cards and setups it was measured on."""
from __future__ import annotations

import unittest

from strata_control import tune_knobs

BASE = ["--pack", "P", "--native", "m.gguf", "--expert-cache", "auto", "--prefill", "auto", "--spec", "4",
        "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"]
FORK_ARMS = {"fs_ring_64", "fs_ring_64_k6i2", "fuse_convab", "unbuffered_load", "kv_host_dma"}


def ctx_of(backend: str, vram_mib: int, *, base=None, **kw) -> tune_knobs.Context:
    ctx = tune_knobs.Context(backend=backend, family="flash-next", vram_mib=vram_mib, ram_gib=128, model_gib=60.0,
                             context_tokens=131072, base_args=list(BASE if base is None else base), **kw)
    ctx.facts = {"workers": 6}
    return ctx


def planned(ctx: tune_knobs.Context) -> set[str]:
    return {p.arm.id for p in tune_knobs.plan_arms(ctx, mode="thorough")[0]} & FORK_ARMS


class ForkArmsTest(unittest.TestCase):
    def test_eight_gb_cards_get_the_ring_of_their_backend(self):
        self.assertEqual(planned(ctx_of("cuda", 8188, allow_placement=True)), {"fs_ring_64_k6i2", "unbuffered_load"})
        self.assertEqual(planned(ctx_of("hip", 8176, allow_placement=True)),
                         {"fs_ring_64", "fuse_convab", "unbuffered_load", "kv_host_dma"})

    def test_a_sixteen_gb_card_gets_no_ring_and_no_unbuffered_load(self):
        self.assertEqual(planned(ctx_of("hip", 16368, allow_placement=True)), {"fuse_convab", "kv_host_dma"})
        self.assertEqual(planned(ctx_of("cuda", 16303, allow_placement=True)), set())

    def test_placement_arms_wait_for_the_users_tick(self):
        self.assertEqual(planned(ctx_of("hip", 8176)), {"unbuffered_load", "kv_host_dma"})

    def test_kv_host_dma_needs_kv_streaming(self):
        whole = [a for a in BASE if a not in ("--kv-resident", "32768")]
        self.assertNotIn("kv_host_dma", planned(ctx_of("hip", 16368, base=whole)))
        above = whole + ["--kv-resident", "131072"]
        self.assertNotIn("kv_host_dma", planned(ctx_of("hip", 16368, base=above)))
        self.assertIn("kv_host_dma", planned(ctx_of("hip", 16368)))

    def test_prompt_knobs_are_judged_on_prompt_speed(self):
        arms = {a.id: a for a in tune_knobs.ARMS}
        self.assertEqual(arms["unbuffered_load"].metric, "prompt")
        self.assertEqual(arms["kv_host_dma"].metric, "prompt")

    def test_fork_arms_pass_the_never_list(self):
        pairs = [(ctx, p) for ctx in (ctx_of("cuda", 8188, allow_placement=True), ctx_of("hip", 8176, allow_placement=True))
                 for p in tune_knobs.plan_arms(ctx, mode="thorough")[0] if p.arm.id in FORK_ARMS]
        self.assertEqual(len(pairs), 6)
        for ctx, p in pairs:
            self.assertEqual(tune_knobs.check_setting(p.args, p.env, ctx), [], p.arm.id)


if __name__ == "__main__":
    unittest.main()
