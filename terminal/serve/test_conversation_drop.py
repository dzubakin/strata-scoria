"""A client's conversation key (X-Strata-Conversation): the GEN key conv=<key>, the engine's DROP command, POST
/v1/conversations/drop, and the eviction and drop lines the conversation-cache card reads."""
import io
import json
import queue
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ConvCacheLog, EngineDied, Service, StrataEngine, serve
from serve.test_lifecycle import ResidentEngine


class DropEngine(ResidentEngine):
    """The resident test engine with the DROP command; it keeps the cancel Event of each request."""
    def __init__(self, tok):
        super().__init__(tok)
        self.drops, self.cancels = [], []

    def drop_conversation(self, key, timeout=60.0):
        self.drops.append(key)
        return {"dropped": 2, "tokens": 90000, "bytes": 3 << 30, "live": key == "live"}

    def generate(self, ids, max_new, sampling, cancel, *args, **kwargs):
        self.cancels.append(cancel)
        yield from self.reply.generate(ids, max_new, sampling, cancel, *args, **kwargs)


class EngineCommand(unittest.TestCase):
    def engine(self, replies):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.proc.stdin = io.StringIO()
        e.ended = False
        e.lines = queue.Queue()
        for r in replies:
            e.lines.put(r)
        return e

    def test_the_line_and_the_answer(self):
        e = self.engine(["strata serve: conversation cache: evicted 5 tokens (drop; key=tab-1; 0.1 MiB, idle 3 s); "
                         "parked=0 bytes=0 evictions=1\n", "DROPPED 1 90000 3221225472 1\n"])
        self.assertEqual(e.drop_conversation("tab-1"), {"dropped": 1, "tokens": 90000, "bytes": 3221225472, "live": True})
        self.assertEqual(e.proc.stdin.getvalue(), "DROP tab-1\n")

    def test_an_older_engine_a_bad_answer_and_a_dead_one(self):
        with self.assertRaises(NotImplementedError):
            self.engine(["ERR expected: GEN <max_new> <ids>\n"]).drop_conversation("k")
        with self.assertRaises(EngineDied):
            self.engine(["DROPPED 1 -5 0 0\n"]).drop_conversation("k")
        with self.assertRaises(EngineDied):
            self.engine([None]).drop_conversation("k")

    def gen_line(self, cancel, **kinds):
        engine = object.__new__(server.StrataEngine)
        engine.proc = mock.Mock()
        engine.proc.poll.return_value = None
        engine.proc.stdin = io.StringIO()
        engine.lines = mock.Mock()
        engine.lines.get.return_value = "DONE 0 1 1 0 length"
        engine.can_stop, engine.silence_s, engine.log_path = True, 10, None
        for k, v in kinds.items():
            setattr(engine, k, v)
        list(engine.generate([1, 2], 1, {}, cancel))
        return engine.proc.stdin.getvalue().splitlines()[0]

    def test_gen_carries_the_key(self):
        cancel = threading.Event()
        self.assertNotIn("conv=", self.gen_line(cancel))
        cancel._strata_conv = "tab-1"
        self.assertTrue(self.gen_line(cancel).startswith("GEN 1"), self.gen_line(cancel))
        self.assertIn(" conv=tab-1 ", self.gen_line(cancel))
        self.assertNotIn("conv=", self.gen_line(cancel, split_engine=True))   # its GEN parser refuses unknown keys
        cancel._strata_conv = "bad key"
        self.assertNotIn("conv=", self.gen_line(cancel))


class Route(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = DropEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read().decode())

    def test_drop_between_requests(self):
        self.engine.loaded = True
        code, body = self.request("/v1/conversations/drop", {"key": "tab-1"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body, {"status": "ok", "dropped": 2, "tokens": 90000, "bytes": 3 << 30, "live": False})
        self.assertEqual(self.engine.drops, ["tab-1"])

    def test_a_running_request_queues_the_drop(self):
        self.engine.loaded = True
        with self.svc.fifo:                                   # a request is running
            code, body = self.request("/v1/conversations/drop", {"key": "tab-2"})
            self.assertEqual(code, 202, body)
            self.assertEqual(body["status"], "queued")
            time.sleep(0.2)
            self.assertEqual(self.engine.drops, [])
        for _ in range(100):
            if self.engine.drops:
                break
            time.sleep(0.02)
        self.assertEqual(self.engine.drops, ["tab-2"])

    def test_unloaded_bad_input_foreign_page_and_an_engine_without_it(self):
        code, body = self.request("/v1/conversations/drop", {"key": "tab-1"})
        self.assertEqual((code, body["status"], body["dropped"]), (200, "not loaded", 0))
        self.engine.loaded = True
        for bad in ({}, {"key": ""}, {"key": "a b"}, {"key": 5}, {"key": "x" * 129}):
            self.assertEqual(self.request("/v1/conversations/drop", bad)[0], 400, bad)
        self.assertEqual(self.request("/v1/conversations/drop", {"key": "k"}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/conversations/drop", {"key": "k"}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.engine.drops, [])
        with mock.patch.object(DropEngine, "drop_conversation", side_effect=NotImplementedError("no DROP")):
            self.assertEqual(self.request("/v1/conversations/drop", {"key": "k"})[0], 501)

    def test_the_header_reaches_the_request(self):
        chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        code, body = self.request("/v1/chat/completions", chat, {"X-Strata-Conversation": "tab:7.a_b-c"})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.engine.cancels[-1]._strata_conv, "tab:7.a_b-c")
        self.assertEqual(self.request("/v1/chat/completions", chat)[0], 200)
        self.assertIsNone(self.engine.cancels[-1]._strata_conv)
        code, body = self.request("/v1/chat/completions", chat, {"X-Strata-Conversation": "a/b"})
        self.assertEqual(code, 400, body)
        self.assertIn("X-Strata-Conversation", body["error"]["message"])
        self.assertEqual(len(self.engine.cancels), 2)


class CacheCard(unittest.TestCase):
    PARK = ("strata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=3 bytes=314572800 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")
    SLOT_CAP = ("strata serve: conversation cache: evicted 80000 tokens (slot cap; id=00ab12cd34ef5678; 2048.0 MiB, idle 900 s); "
                "parked=2 bytes=209715200 evictions=1\n")
    TTL = ("strata serve: conversation cache: evicted 5000 tokens (TTL; key=tab-1; 100.0 MiB, idle 7200 s); "
           "parked=1 bytes=104857600 evictions=2\n")
    DROP = ("strata serve: conversation cache: drop key=tab-2: 1 parked image, 5000 tokens, 100.0 MiB; "
            "parked=0 bytes=0 evictions=3\n")

    def test_evictions_and_a_drop_move_the_card(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(self.PARK, encoding="utf-8")
            card = ConvCacheLog()
            self.assertEqual(card.poll(str(log), 0)["parked"], 3)
            for line, parked, evictions in ((self.SLOT_CAP, 2, 1), (self.TTL, 1, 2), (self.DROP, 0, 3)):
                with log.open("a", encoding="utf-8") as f:
                    f.write(line)
                st = card.poll(str(log), 0)
                self.assertEqual((st["parked"], st["bytes"], st["evictions"]), (parked, parked * 104857600, evictions), line)
            self.assertEqual(st["parks"], 1)


if __name__ == "__main__":
    unittest.main()
