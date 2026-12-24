"""#14622: an odd number of backticks on the tag's own line hid the tool call that followed them.

A model quoting a hook message wrote prose with backticks of its own and left the count odd ("...matching `'` ...
use `"..."`, `$'...'` ..."), then wrote its real call on the same line.  The inline-code parity counted the odd
span and `_in_code` read the `<tool_call>` as a quoted example: the tag came out as literal text, and with
`recover` off the whole call was lost.  The #4923 rule (an unmatched backtick with prose after it on its line is
a stray mark) now covers the tag's own line, so the call is taken; a backtick at the line's end or glued to the
tag still opens a span and keeps the quote as text (#804/#1058).

    python -m unittest serve.test_parser_stray_backtick_same_line
"""
import unittest

from serve.frontend import OutputParser

TOOLS = [{"name": "exec_command", "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}}}, "required": ["cmd"]}]

CALL = ('<tool_call>\n<function=exec_command>\n<parameter=cmd>\necho "it\'s fine"\n</parameter>\n'
        '</function>\n</tool_call>')

REPORT_LINE = ("The PreToolUse hook blocked it: **`BASH-SYNTAX: bash -n rejects the command - unexpected EOF "
               "while looking for matching `'` (the apostrophe inside `'...'` closes the quote); use `\"...\"`, "
               "`$'...'` or a heredoc.** Nothing ran. Proceeding with the corrected form using double quotes:")


def delivered(text, chunk=0, recover=False):
    """The tool calls and the answer text the parser delivers for `text`, whole (`chunk=0`) or in `chunk` pieces."""
    p = OutputParser(False, list(TOOLS), stream_tools=True, recover=recover)
    evs = []
    if chunk:
        for i in range(0, len(text), chunk):
            evs += p.feed(text[i:i + chunk])
    else:
        evs = p.feed(text)
    evs += p.finish("stop")
    return ([e.call for e in evs if e.kind == "tool_call"],
            "".join(e.text for e in evs if e.kind == "content"))


class StrayBacktickOnTheTagLine(unittest.TestCase):
    def each(self, text):
        for recover in (False, True):
            for chunk in (0, 1, 3, 7):
                yield recover, chunk, delivered(text, chunk, recover)

    def test_a_call_after_a_stray_backtick_on_the_same_line_is_a_call(self):
        # The live shape of the report (o6688b, qwen.w/out1.txt:677).  Its hook quote holds nine
        # backticks, prose follows the last, the call is glued to the line's end.
        for recover, chunk, (calls, answer) in self.each(REPORT_LINE + ":" + CALL):
            with self.subTest(recover=recover, chunk=chunk):
                self.assertEqual([c.name for c in calls], ["exec_command"])
                self.assertEqual(calls[0].arguments, {"cmd": "echo \"it's fine\""})
                self.assertNotIn("<tool_call>", answer)
                self.assertTrue(answer.startswith(REPORT_LINE))

    def test_a_short_stray_backtick_before_a_call_on_the_same_line(self):
        text = "the hook said `unexpected EOF` for `' so use quotes: " + CALL
        for recover, chunk, (calls, answer) in self.each(text):
            with self.subTest(recover=recover, chunk=chunk):
                self.assertEqual([c.name for c in calls], ["exec_command"])
                self.assertNotIn("<tool_call>", answer)

    def test_a_call_on_its_own_line_after_a_stray_backtick_line_is_a_call(self):
        # The #4923 shape with the call on the next line: already a call before #14622, kept.
        text = REPORT_LINE + ":\n" + CALL
        for recover, chunk, (calls, answer) in self.each(text):
            with self.subTest(recover=recover, chunk=chunk):
                self.assertEqual([c.name for c in calls], ["exec_command"])

    def test_a_backtick_glued_to_the_tag_still_quotes_it(self):
        # #804/#1058, kept: the opening backtick is right before the tag, the span closes after it.
        text = "The format is `" + CALL + "` and nothing else."
        for recover, chunk, (calls, answer) in self.each(text):
            with self.subTest(recover=recover, chunk=chunk):
                self.assertEqual(calls, [])
                self.assertEqual(answer, text)


if __name__ == "__main__":
    unittest.main()