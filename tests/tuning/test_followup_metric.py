"""The follow-up read metric: the TTFT of a short user turn on a warm conversation.

A follow-up read is a 7-30 token user turn sent after a warm conversation turn; `--short-read 32` cuts its time.
`metric()` judges an arm on it (`use == "followup"`), and the request set sends those reads only when such an arm
is planned."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from strata_control import autotune, tune_knobs
from strata_control.tune_session import RequestSet, RunResult, WorkerEngine, WorkerSession

from tests.tuning.stub_session import FakeClock, StubSession, flag
from tests.tuning.test_autotune import BASE, make_ctx


def followup_ms_of(args, env):
    return 450.0 if flag(args, "--short-read") == "32" else 900.0


def fake_plan(ctx, *, mode="quick", history_bad=None):
    arm = tune_knobs.Arm(id="short_read_32", label="short follow-up reads", answer="exact",
                         set_args={"--short-read": 32}, metric="followup")
    return [tune_knobs.PlannedArm(arm=arm, args={"--short-read": 32}, env={})], []


class FollowupTunerTest(unittest.TestCase):
    def run_with(self, followup, plan=None, progress=None):
        clock = FakeClock()
        sess = StubSession(model=lambda a, e, tune=None: 60.0, followup=followup, clock=clock, noise=0.001)
        kw = {"side_effect": plan} if plan else {"return_value": ([], [])}
        with mock.patch.object(tune_knobs, "plan_arms", **kw):
            t = autotune.Tuner(sess, BASE, {}, make_ctx(), autotune.Options(budget_s=3600), clock=clock,
                                sleep=clock.sleep, system=sess.system, total_ram_mib=64000, total_vram_mib=12000,
                                quiet=lambda: None, progress=progress)
            return sess, t.run()

    def test_an_arm_judged_on_followup_wins_when_the_read_gets_faster(self):
        sess, r = self.run_with(followup_ms_of, fake_plan)
        self.assertGreater(sess.followups, 0, "the follow-up arm must send follow-up requests")
        self.assertEqual(r.settings["args"], {"--short-read": 32}, r.notes)
        self.assertAlmostEqual(r.base["followup_ttft_ms"], 900.0, delta=10)
        self.assertAlmostEqual(r.chosen["followup_ttft_ms"], 450.0, delta=10)

    def test_an_arm_that_slows_the_followup_read_loses(self):
        sess, r = self.run_with(lambda a, e: 450.0 if flag(a, "--short-read") != "32" else 1800.0, fake_plan)
        self.assertEqual(r.settings["args"], {}, r.notes)

    def test_a_run_without_a_followup_arm_sends_no_followup_requests(self):
        sess, r = self.run_with(lambda a, e: 900.0)
        self.assertEqual(sess.followups, 0)

    def test_the_readout_shows_the_followup_ttft_when_measured(self):
        seen = []
        self.run_with(followup_ms_of, fake_plan, progress=lambda p: seen.append(dict(p)))
        rows = [row for p in seen for row in (p.get("speeds") or [])]
        self.assertTrue(any(row.get("followup_ttft_ms") for row in rows))

    def test_metric_without_a_followup_number_is_none(self):
        self.assertIsNone(autotune.metric({"decode_tok_s": 60.0, "pp_tok_s": 1500.0}, "followup"))
        self.assertIsNone(autotune.metric(RunResult(), "followup"))

    def test_a_faster_read_is_a_higher_number(self):
        self.assertGreater(autotune.metric({"followup_ttft_ms": 261.0}, "followup"),
                           autotune.metric({"followup_ttft_ms": 896.0}, "followup"))


class FollowupWorker(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *a):  # noqa: ANN002
        pass

    def do_GET(self):  # noqa: N802
        body = json.dumps({"data": [{"id": "m"}]}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FollowupWorker.requests.append(req["messages"])
        if not req.get("stream"):
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "Noted."}}],
                               "usage": {"prompt_tokens": 512, "completion_tokens": 16},
                               "timings": {"prompt_ms": 800.0, "prompt_n": 512, "cache_n": 0,
                                           "predicted_n": 100, "predicted_per_second": 50.0}}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"We"}}]}\n\n')
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"l"},"finish_reason":"stop"}],'
                         b'"timings":{"cache_n":500,"prompt_n":20,"prompt_ms":260.0,'
                         b'"predicted_n":2,"predicted_per_token_ms":36.0}}\n\n')
        self.wfile.write(b"data: [DONE]\n\n")


class FakeProc:
    pid = 0

    def poll(self):
        return None


class FollowupSessionTest(unittest.TestCase):
    """The real session's follow-up reads: a streamed short turn that continues the warm conversation."""

    def engine(self):
        srv = HTTPServer(("127.0.0.1", 0), FollowupWorker)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = Path(tmp.name) / "engine.log"
        log.write_text("")
        session = WorkerSession(base_config={"args": []}, serve_dir=".", workdir=tmp.name)
        return WorkerEngine(session, FakeProc(), srv.server_address[1], "k", [log], 1.0, None, lambda x: None)

    def test_followup_reads_continue_the_warm_conversation_and_carry_both_ttfts(self):
        FollowupWorker.requests = []
        eng = self.engine()
        with mock.patch.object(WorkerSession, "system", lambda s: {}), \
                mock.patch("strata_control.tune_machine.gpu_used_mib", return_value=None):
            res = eng.measure(RequestSet(warmups=0, decodes=1, pp_tokens=0, followups=2))
        self.assertEqual(res.followup_ttft_ms, 296.0)          # engine clock: prompt_ms + the first decode step
        self.assertGreater(res.followup_client_ttft_ms, 0.0)   # observed here
        self.assertEqual(len(FollowupWorker.requests), 4)      # one decode, the warm turn, then two short reads
        self.assertEqual([m["role"] for m in FollowupWorker.requests[-1]],
                         ["user", "assistant", "user", "assistant", "user"])
        self.assertNotEqual(FollowupWorker.requests[-1][-1]["content"],
                            FollowupWorker.requests[-2][-1]["content"])


if __name__ == "__main__":
    unittest.main()
