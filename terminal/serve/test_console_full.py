"""The server's console cannot be written (a full disk under a service whose output is appended to a file): a request
still ends with its answer, and /health names the failure until a write goes through again."""
from __future__ import annotations

import errno
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, LineTimes, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANSWER = "The answer is four, written slowly."


class FullFile:
    """A text stream on a full disk: every write and flush fails with ENOSPC until `full` is cleared."""

    def __init__(self):
        self.full, self.text = True, []

    def write(self, text):
        if self.full:
            raise OSError(errno.ENOSPC, "No space left on device")
        self.text.append(text)
        return len(text)

    def flush(self):
        if self.full:
            raise OSError(errno.ENOSPC, "No space left on device")


class ConsoleOnFullDisk(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        # ~0.05 s a token: the request runs past the one-second progress line, which is printed with flush=True
        self.engine = MockEngine(self.tok, "Two and two.</think>\n\n" + ANSWER, max_context=4096, delay_s=0.05)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.out, self.err = FullFile(), FullFile()
        # the streams __main__ installs, over a console that cannot be written
        patch = mock.patch.multiple(sys, stdout=LineTimes(self.out), stderr=LineTimes(self.err))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(server.CONSOLE.reset)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return json.loads(r.read())

    def ask(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 200}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())

    def test_the_request_ends_with_its_answer(self):
        try:
            code, b = self.ask()
        except (urllib.error.URLError, ConnectionError) as e:
            self.fail(f"the request died on the console write: {e!r}")
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertFalse(self.svc.status.get("busy"), "the request left the server busy")

    def test_health_names_the_failure_until_a_write_goes_through(self):
        self.assertIsNone(self.get("/health")["console_error"])
        print("a progress line", flush=True)
        failure = self.get("/health")["console_error"]
        self.assertIsNotNone(failure)
        self.assertIn("No space left on device", failure["error"])
        self.assertEqual(failure["errno"], errno.ENOSPC)
        self.assertGreaterEqual(failure["dropped"], 1)
        self.out.full = self.err.full = False
        print("the disk has room again", flush=True)
        self.assertIsNone(self.get("/health")["console_error"])
        self.assertIn("the disk has room again", "".join(self.out.text))


class FailsMidAnswer(MockEngine):
    """Raises after five tokens: a defect in the request path, as the console write once was."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
            if i == 5:
                raise RuntimeError("a defect in the request path")
            yield t


class AFailedRequestIsAnError(unittest.TestCase):
    """The history row of a request that failed says "error".  It used to keep the "length" a request starts with,
    so the failed requests read as answers cut at max_tokens after 0..100 tokens."""

    def test_the_history_row_says_error(self):
        tok = ByteTokenizer()
        svc = Service(FailsMidAnswer(tok, "Two and two.</think>\n\nfour"), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 200}
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=30)
        caught.exception.close()
        self.assertEqual(caught.exception.code, 500)
        self.assertEqual([row["finish"] for row in svc.history], ["error"])
        self.assertFalse(svc.status.get("busy"))


if __name__ == "__main__":
    unittest.main()
