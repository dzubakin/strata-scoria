"""Local patch: the main client first (serve/main_first.py).  Another client's request waits at the
queue while a main request is queued or runs and for the grace after it; it sends keep-alives meanwhile, leaves at a
disconnect, and goes at the cap.  No process, no GPU.

    python -m unittest serve.test_main_first -v
"""
import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve import main_first
from serve.frontend import ChatTemplate
from serve.main_first import MainFirst
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
CLAUDE_CODE = "claude-cli/2.1.322 (external, cli)"
SCRIPT = "Python-urllib/3.12"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Rules(unittest.TestCase):
    def test_parse(self):
        for off in (None, "", " ", "0"):
            self.assertIsNone(main_first.parse(off))
        m = main_first.parse("120")
        self.assertEqual((m.grace_s, m.cap_s, m.min_tokens, m.ua.pattern), (120.0, 1800.0, 0, "^claude-cli/"))
        m = main_first.parse("60,600,16384", "^my-agent/")
        self.assertEqual((m.grace_s, m.cap_s, m.min_tokens, m.ua.pattern), (60.0, 600.0, 16384, "^my-agent/"))
        for bad in ("abc", "120,", ",600", "0.0", "-5", "120,60", "1,2,3,4", "5000", "nan", "120,inf", "1,2,-1"):
            with self.assertRaises(ValueError, msg=bad):
                main_first.parse(bad)
        with self.assertRaisesRegex(ValueError, "STRATA_SERVE_MAIN_UA"):
            main_first.parse("120", "(")

    def test_main_is_the_agent_by_its_user_agent_or_a_large_max_tokens(self):
        m = MainFirst(120)
        self.assertTrue(m.is_main(CLAUDE_CODE, 256))
        self.assertFalse(m.is_main(SCRIPT, 64000))
        self.assertFalse(m.is_main(None, None))
        self.assertFalse(m.is_main("", 64000))
        t = MainFirst(120, min_tokens=16384)
        self.assertTrue(t.is_main(SCRIPT, 16384))
        self.assertFalse(t.is_main(SCRIPT, 16383))
        self.assertFalse(t.is_main(SCRIPT, True))
        self.assertFalse(t.is_main(SCRIPT, None))

    def test_the_hold_follows_the_main_requests_the_grace_and_the_cap(self):
        c = Clock()
        m = MainFirst(120, 1800, clock=c)
        self.assertEqual(m.left(c()), 0.0)                 # a start has seen no main request: nothing waits
        m.begin()
        since = c()
        self.assertEqual(m.left(since), 1800.0)            # a main request queued or running: up to the cap
        c.t += 300
        m.end()
        self.assertEqual(m.left(since), 120.0)             # the grace after its end
        c.t += 100
        self.assertEqual(m.left(since), 20.0)
        c.t += 20
        self.assertEqual(m.left(since), 0.0)               # the main client idle for the grace: it goes
        c.t += 5
        self.assertEqual(m.left(since), 0.0)               # never below 0
        m.begin()
        m.begin()
        m.end()
        self.assertEqual(m.left(since), 1800.0 - 425)      # one main request still active: no grace yet
        c.t += 1375
        self.assertEqual(m.left(since), 0.0)               # the cap, though the main request still runs
        self.assertEqual(m.note_release(since), (1800.0, True))
        c.t += 10
        self.assertEqual(m.left(since), 0.0)
        self.assertEqual((m.held, m.capped), (1, 1))


class Hold(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        p = mock.patch.object(server, "QUEUE_BEAT_S", 0.1)
        p.start()
        self.addCleanup(p.stop)

    def post(self, agent, stream=True):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        self.addCleanup(c.close)
        body = {"stream": stream, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
        c.request("POST", "/v1/chat/completions", json.dumps(body),
                  {"Content-Type": "application/json", "User-Agent": agent})
        return c.getresponse()

    def test_a_script_waits_while_the_main_client_works_then_runs(self):
        mf = self.svc.main_first = MainFirst(0.3, 30)
        mf.begin()                                          # a main request is queued or running
        r = self.post(SCRIPT)
        seen = b""
        t0 = time.monotonic()
        while seen.count(b": keep-alive") < 2 and time.monotonic() - t0 < 5:
            seen += r.fp.readline()
        self.assertGreaterEqual(seen.count(b": keep-alive"), 2, seen)
        self.assertEqual(self.svc.status["queued"], 1)
        self.assertFalse(self.svc.fifo.locked())            # held before the turn: it never took it
        ended = time.monotonic()
        mf.end()
        rest = r.read()
        self.assertIn(b"[DONE]", rest)
        self.assertGreaterEqual(time.monotonic() - ended, 0.3)   # the grace after the main request's end
        self.assertEqual((mf.held, mf.capped, mf.active), (1, 0, 0))

    def test_a_main_request_runs_at_once_and_holds_the_next_script_for_the_grace(self):
        mf = self.svc.main_first = MainFirst(0.5, 30)
        mf.begin()                                          # another main request is active: a main one never waits for it
        self.assertIn(b"[DONE]", self.post(CLAUDE_CODE).read())
        self.assertEqual(mf.held, 0)
        mf.end()
        t0 = time.monotonic()
        self.assertIn(b"[DONE]", self.post(SCRIPT).read())
        self.assertGreaterEqual(time.monotonic() - t0, 0.4)
        self.assertEqual((mf.held, mf.active), (1, 0))

    def test_a_main_request_counts_until_it_leaves(self):
        c = Clock()
        mf = self.svc.main_first = MainFirst(60, 600, clock=c)
        self.svc.fifo.acquire()                             # a script holds the turn
        self.addCleanup(self.svc.fifo.release)
        cancel = threading.Event()
        cancel._strata_user_agent = CLAUDE_CODE
        run = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, cancel)
        self.assertEqual(next(run), ("ping", None))
        self.assertEqual((mf.active, mf.last_end), (1, None))
        c.t += 7
        run.close()                                         # the client left while it waited for the turn
        self.assertEqual((mf.active, mf.last_end), (0, 1007.0))  # the grace runs from its leaving

    def test_a_held_request_leaves_at_a_disconnect(self):
        mf = self.svc.main_first = MainFirst(60, 600)
        mf.begin()
        cancel = threading.Event()
        run = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, cancel)
        self.assertEqual(next(run), ("ping", None))
        self.assertEqual(self.svc.status["queued"], 1)
        cancel.set()
        rest = list(run)
        self.assertEqual([k for k, _ in rest], ["done"])
        self.assertEqual(rest[0][1]["finish"], "cancel")
        self.assertEqual((self.svc.status["queued"], mf.held), (0, 0))
        self.assertFalse(self.svc.fifo.locked())

    def test_a_held_request_goes_at_the_cap(self):
        mf = self.svc.main_first = MainFirst(0.2, 0.4)
        mf.begin()                                          # a main request that does not end
        self.addCleanup(mf.end)
        t0 = time.monotonic()
        self.assertIn(b"[DONE]", self.post(SCRIPT).read())
        self.assertGreaterEqual(time.monotonic() - t0, 0.4)
        self.assertEqual((mf.held, mf.capped), (1, 1))

    def test_the_main_client_is_never_refused_at_the_admission_limit(self):
        self.svc.max_queue = 0                              # one call admitted at a time
        mf = self.svc.main_first = MainFirst(0.2, 30)
        mf.begin()                                          # a main request is active: a script is held
        held = self.post(SCRIPT)                            # it keeps the one admission place while held
        self.assertEqual(held.status, 200)
        refused = self.post(SCRIPT)
        self.assertEqual(refused.status, 429)
        self.assertIn(b"admission_full", refused.read())
        self.assertIn(b"[DONE]", self.post(CLAUDE_CODE).read())
        mf.end()
        self.assertIn(b"[DONE]", held.read())
        self.assertEqual((self.svc.admission_rejected, mf.held), (1, 1))

    def test_off_nothing_waits(self):
        self.assertIsNone(self.svc.main_first)
        t0 = time.monotonic()
        self.assertIn(b"[DONE]", self.post(SCRIPT).read())
        self.assertLess(time.monotonic() - t0, 2)


if __name__ == "__main__":
    unittest.main()
