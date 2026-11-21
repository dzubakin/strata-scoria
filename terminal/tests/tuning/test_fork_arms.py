"""The fork's tuner arms: each one is planned only on the cards and setups it was measured on."""
from __future__ import annotations

import unittest

from strata_control import autotune, tune_knobs

from tests.tuning.stub_session import FakeClock, StubSession, flag
from tests.tuning.test_autotune import make_ctx

BASE = ["--pack", "P", "--native", "m.gguf", "--expert-cache", "auto", "--prefill", "auto", "--spec", "4",
        "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"]
FORK_ARMS = {"fs_ring_64", "fs_ring_64_k6i2", "fuse_convab", "unbuffered_load", "kv_host_dma"}
SHORT_READ_ARMS = {"short_read_32", "short_read_32_8g"}


def ctx_of(backend: str, vram_mib: int, *, base=None, **kw) -> tune_knobs.Context:
    ctx = tune_knobs.Context(backend=backend, family="flash-next", vram_mib=vram_mib, ram_gib=128, model_gib=60.0,
                             context_tokens=131072, base_args=list(BASE if base is None else base), **kw)
    ctx.facts = {"workers": 6}
    return ctx


def planned(ctx: tune_knobs.Context) -> set[str]:
    return {p.arm.id for p in tune_knobs.plan_arms(ctx, mode="thorough")[0]} & FORK_ARMS


def short_read_planned(ctx: tune_knobs.Context) -> dict[str, tune_knobs.PlannedArm]:
    return {p.arm.id: p for p in tune_knobs.plan_arms(ctx, mode="thorough")[0] if p.arm.id in SHORT_READ_ARMS}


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

    def test_a_bigger_card_gets_short_read_alone_judged_on_followup(self):
        got = short_read_planned(ctx_of("hip", 16368))
        self.assertEqual(set(got), {"short_read_32"})
        self.assertEqual(got["short_read_32"].args, {"--short-read": 32})
        self.assertEqual(got["short_read_32"].arm.metric, "followup")

    def test_an_eight_gb_card_gets_short_read_with_the_head_alias(self):
        got = short_read_planned(ctx_of("hip", 8176))
        self.assertEqual(set(got), {"short_read_32_8g"})
        self.assertEqual(got["short_read_32_8g"].args, {"--short-read": 32, "--prefill-head-alias": True})

    def test_short_read_arms_are_skipped_when_the_user_already_set_it(self):
        base = BASE + ["--short-read", "64"]
        self.assertEqual(short_read_planned(ctx_of("cuda", 16303, base=base)), {})
        self.assertEqual(short_read_planned(ctx_of("hip", 8176, base=base)), {})

    def test_a_tuner_run_with_the_short_read_arm_sends_followup_reads(self):
        clock = FakeClock()
        sess = StubSession(model=lambda a, e, tune=None: 60.0,
                           followup=lambda a, e: 450.0 if flag(a, "--short-read") == "32" else 900.0,
                           clock=clock, noise=0.001)
        ctx = make_ctx()
        t = autotune.Tuner(sess, list(ctx.base_args), {}, ctx, autotune.Options(budget_s=3600), clock=clock,
                           sleep=clock.sleep, system=sess.system, total_ram_mib=64000, total_vram_mib=12000,
                           quiet=lambda: None)
        t.run()
        self.assertGreater(sess.followups, 0, "the follow-up arm must make the run send follow-up reads")


if __name__ == "__main__":
    unittest.main()
