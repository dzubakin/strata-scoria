"""Local patch: the float extras' `extras=<tag>` key goes only to an engine that runs the float extras tier and has a
table for the tag."""

import unittest
from pathlib import Path

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, StrataEngine, float_extras_on, float_table_tags

ROOT = Path(__file__).resolve().parents[1]
EN = [{"role": "user", "content": "what is the capital of France?"}]
RU = [{"role": "user", "content": "".join(map(chr, range(0x430, 0x440))) + "?"}]   # Cyrillic letters
TABLES = frozenset({"default", "russian", "brazilian-portuguese"})


def section(language):
    return [{"role": "system", "content": f"You are Claude Code.\n\n# Language\nAlways respond in {language}. Use it."}]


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

    def test_a_request_with_no_declared_language_gets_the_default_tag_whatever_it_is_written_in(self):
        self.engine.float_extras = True
        self.engine.float_tables = TABLES
        self.assertEqual(self.prepared(RU)["strata_extras"], "default")
        self.assertEqual(self.prepared(EN)["strata_extras"], "default")
        self.assertIn(" extras=default", StrataEngine.sampling_keys(self.prepared(EN)))

    def test_any_declared_language_with_a_table_is_its_tag_and_one_with_no_table_gets_no_key(self):
        self.engine.float_extras = True
        self.engine.float_tables = TABLES
        self.assertEqual(self.prepared(section("Brazilian  Portuguese") + EN)["strata_extras"], "brazilian-portuguese")
        self.assertEqual(self.prepared(section("Russian") + EN)["strata_extras"], "russian")
        self.assertNotIn("strata_extras", self.prepared(section("klingon") + RU), "no table: the engine keeps its extras")
        self.engine.float_tables = frozenset({"russian"})
        self.assertNotIn("strata_extras", self.prepared(EN), "no default table: no key")
        self.engine.float_tables = frozenset()
        self.assertEqual(self.prepared(section("russian") + RU), {"temperature": 0}, "no tables: no key")

    def test_the_language_section_of_a_claude_code_client_beats_the_last_human_turn(self):
        self.engine.float_extras = True
        self.engine.float_tables = TABLES | {"english"}
        section = "# Language\nAlways respond in russian. Use russian for all explanations."
        tool_turn = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "Read", "arguments": {}}}]},
                     {"role": "tool", "content": "def f(): pass"}]
        in_system = [{"role": "system", "content": "You are Claude Code.\n\n" + section}] + EN + tool_turn
        self.assertEqual(self.prepared(in_system)["strata_extras"], "russian")
        in_first_user = [{"role": "user", "content": "<system-reminder>\n" + section + "\n</system-reminder>\nfix the test"},
                         {"role": "assistant", "content": "ok"}] + EN
        self.assertEqual(self.prepared(in_first_user)["strata_extras"], "russian")
        english = [{"role": "system", "content": "# Language\nAlways respond in English."}] + RU
        self.assertEqual(self.prepared(english)["strata_extras"], "english")
        later = [EN[0], {"role": "assistant", "content": "ok"}, {"role": "user", "content": section}, {"role": "assistant",
                 "content": "ok"}] + EN
        self.assertEqual(self.prepared(later)["strata_extras"], "default", "only the system and the first user message")

    def test_the_engine_arguments_turn_the_tier_on(self):
        self.assertTrue(float_extras_on(["--serve", "--float-extras", "55", "--spec", "5"]))
        self.assertFalse(float_extras_on(["--serve", "--spec", "5"]))
        self.assertFalse(float_extras_on(["--float-extras", "0"]))
        self.assertFalse(float_extras_on(["--float-extras", "44", "--float-extras", "0"]), "the engine reads the last one")
        self.assertFalse(float_extras_on(["--float-extras"]))

    def test_the_table_tags_come_from_the_engine_environment(self):
        env = {"STRATA_FLOAT_TABLES": "default:/m/extras-default.txt,russian:C:\\m\\extras-ru.txt,,bad"}
        self.assertEqual(float_table_tags(env), {"default", "russian"})
        self.assertEqual(float_table_tags({}), frozenset())
        args = ["--serve", "--float-extras", "44"]
        self.assertEqual(StrataEngine("/nonexistent/strata", args, env=env, lazy=True).float_tables, {"default", "russian"})
        self.assertEqual(StrataEngine("/nonexistent/strata", ["--serve"], env=env, lazy=True).float_tables, frozenset(),
                         "no float extras tier: no tags")

    def test_the_engine_object_reads_its_arguments_and_a_split_engine_never_gets_the_key(self):
        args = ["--serve", "--float-extras", "44"]
        self.assertTrue(StrataEngine("/nonexistent/strata", args, lazy=True).float_extras)
        self.assertFalse(StrataEngine("/nonexistent/strata", ["--serve"], lazy=True).float_extras)
        self.assertFalse(StrataEngine("/nonexistent/strata-split-2", args, lazy=True).float_extras)


if __name__ == "__main__":
    unittest.main()
