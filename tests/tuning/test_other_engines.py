"""`tune_machine.other_engines`: an engine is a process whose executable is the engine binary and which carries
`--serve` as its own token. The tune CLI with its `--serve-dir` argument, and a wrapper around it, are not engines."""

from __future__ import annotations

import unittest
from unittest import mock

from strata_control import tune_machine

PS = """  111 timeout 3600 /opt/strata/bin/strata tune auto --serve-dir /tmp/tune-x
  222 /opt/strata/bin/strata tune auto --serve-dir /tmp/tune-x
  333 /opt/strata/bin/strata --serve --model m.gguf --port 8080
"""


class OtherEnginesTest(unittest.TestCase):
    def test_only_an_engine_binary_with_a_serve_token_counts(self):
        with mock.patch.object(tune_machine, "_run", return_value=PS):
            found = tune_machine.other_engines(own_pids=set())
        self.assertEqual(len(found), 1, found)
        self.assertIn("--serve --model", found[0])

    def test_an_engine_this_tune_started_is_not_reported(self):
        with mock.patch.object(tune_machine, "_run", return_value=PS):
            self.assertEqual(tune_machine.other_engines(own_pids={333}), [])
