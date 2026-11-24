"""Local patch: the float extras' `extras=<lang>` key goes only to an engine that runs the float extras tier."""

import unittest
from pathlib import Path

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, StrataEngine, float_extras_on

ROOT = Path(__file__).resolve().parents[1]
EN = [{"role": "user", "content": "what is the capital of France?"}]
RU = [{"role": "user", "content": "".join(map(chr, range(0x430, 0x440))) + "?"}]   # Cyrillic letters


class FloatExtrasKey(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=8192)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def prepared(self, messages):
        req = {"temperature": 0}
        self.svc.prepare(messages, None, {}, 16, req=req)
        return req

    def test_a_stock_engine_gets_no_language(self):
        self.assertEqual(self.prepared(RU), {"temperature": 0})
        self.assertNotIn("extras=", StrataEngine.sampling_keys(self.prepared(EN)))

    def test_a_float_extras_engine_gets_the_language_of_the_last_human_turn(self):
        self.engine.float_extras = True
        self.assertEqual(self.prepared(RU)["strata_extras"], "ru")
        self.assertEqual(self.prepared(EN)["strata_extras"], "en")
        self.assertIn(" extras=en", StrataEngine.sampling_keys(self.prepared(EN)))

    def test_the_language_section_of_a_claude_code_client_beats_the_last_human_turn(self):
        self.engine.float_extras = True
        section = "# Language\nAlways respond in russian. Use russian for all explanations."
        tool_turn = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "Read", "arguments": {}}}]},
                     {"role": "tool", "content": "def f(): pass"}]
        in_system = [{"role": "system", "content": "You are Claude Code.\n\n" + section}] + EN + tool_turn
        self.assertEqual(self.prepared(in_system)["strata_extras"], "ru")
        in_first_user = [{"role": "user", "content": "<system-reminder>\n" + section + "\n</system-reminder>\nfix the test"},
                         {"role": "assistant", "content": "ok"}] + EN
        self.assertEqual(self.prepared(in_first_user)["strata_extras"], "ru")
        english = [{"role": "system", "content": "# Language\nAlways respond in English."}] + RU
        self.assertEqual(self.prepared(english)["strata_extras"], "en")
        later = [EN[0], {"role": "assistant", "content": "ok"}, {"role": "user", "content": section}, {"role": "assistant",
                 "content": "ok"}] + EN
        self.assertEqual(self.prepared(later)["strata_extras"], "en", "only the system and the first user message")
        other = [{"role": "system", "content": "# Language\nAlways respond in klingon."}] + RU
        self.assertEqual(self.prepared(other)["strata_extras"], "ru", "a language with no key: the last human turn")

    def test_the_engine_arguments_turn_the_tier_on(self):
        self.assertTrue(float_extras_on(["--serve", "--float-extras", "55", "--spec", "5"]))
        self.assertFalse(float_extras_on(["--serve", "--spec", "5"]))
        self.assertFalse(float_extras_on(["--float-extras", "0"]))
        self.assertFalse(float_extras_on(["--float-extras", "44", "--float-extras", "0"]), "the engine reads the last one")
        self.assertFalse(float_extras_on(["--float-extras"]))

    def test_the_engine_object_reads_its_arguments_and_a_split_engine_never_gets_the_key(self):
        args = ["--serve", "--float-extras", "44"]
        self.assertTrue(StrataEngine("/nonexistent/strata", args, lazy=True).float_extras)
        self.assertFalse(StrataEngine("/nonexistent/strata", ["--serve"], lazy=True).float_extras)
        self.assertFalse(StrataEngine("/nonexistent/strata-split-2", args, lazy=True).float_extras)


if __name__ == "__main__":
    unittest.main()
