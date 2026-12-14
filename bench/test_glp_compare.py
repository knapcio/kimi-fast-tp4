"""Offline gate regressions. Successful quality grades alone cannot establish equal outputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

COMPARE = Path(__file__).resolve().parents[1] / "scripts/glp_compare.py"


def fixture(run):
    rows = []
    guards = []
    for i in range(30):
        rows.append(dict(kind="measure", key=str(i), id=str(i), seed=None, variant=0, repeat=0, pos=i,
                         prompt_tokens=9, cached_tokens=0, done_marker=True, valid_decode=True, ok=True,
                         sha256="d"*64, text=dict(content="ok", reasoning="", tool_calls=[]), tool_calls=0,
                         finish_reason="stop", completion_tokens=7, decode_tokens=6, ttft_s=0.1, decode_s=0.2,
                         spec_request=dict(source="response", spec_steps=3, accepted=3, draft_tokens=6)))
        guards.append({"id":str(i), "pass":True, "ok":True, "error":None, "sha256":"e"*64,
                       "answer":"ok", "content":"ok", "finish_reason":"stop", "completion_tokens":1})
    return dict(schema="test", tool_version="test", prompt_set=dict(sha256="f"*64), run_id=run,
                settings=dict(mode="quick", temperature=0, conc=1, skip_tools=False, expected_jobs=30, sentinels=0),
                request_template=dict(model="test"), requests=rows, summary=dict(failed=0),
                guard=dict(items=guards, total=30, passed=30, truncated=0))


class Compare(unittest.TestCase):
    def check(self, candidate, status, *args):
        with tempfile.TemporaryDirectory() as t:
            left, right = Path(t)/"a", Path(t)/"b"
            left.write_text(json.dumps(fixture("a")))
            right.write_text(json.dumps(candidate))
            p = subprocess.run([sys.executable, "-B", COMPARE, left, right, *args],
                               text=True, capture_output=True)
            self.assertEqual(p.returncode, status, p.stderr or p.stdout)
            return json.loads(p.stdout) if p.stdout else None

    def test_equal_output_independent_of_speed(self):
        doc = fixture("b")
        doc["requests"][0]["decode_s"] = 1.
        res = self.check(doc, 0)
        self.assertTrue(res["recorded_outputs_equal"])
        self.assertEqual(res["candidate"]["acceptance"], 0.5)
        self.assertEqual(res["candidate"]["tokens_per_step"], 2)
        self.assertLess(res["candidate"]["pooled_decode_tok_s"], res["control"]["pooled_decode_tok_s"])

    def test_differences_despite_perfect_grades(self):
        doc = fixture("b")
        doc["guard"]["items"][3]["sha256"] = "0"*64
        self.assertEqual(self.check(doc, 1)["changed_guard_outputs"], ["3"])
        doc["requests"][2]["text"]["reasoning"] = "changed"
        doc["requests"][4]["text"]["tool_calls"].append({"name":"lookup"})
        doc["requests"][4]["tool_calls"] = 1
        res = self.check(doc, 1)
        self.assertEqual(res["changed_outputs"], ["measure/2", "measure/4"])
        self.assertEqual(res["changed_tools"], ["measure/4"])
        self.assertFalse(self.check(doc, 0, "--report-only")["recorded_outputs_equal"])

    def test_invalid_evidence(self):
        self.check(fixture("a"), 2)
        for key, value in (("text", None), ("sha256", ""), ("spec_request", {}), ("cached_tokens", 4),
                           ("valid_decode", False), ("key", "0")):
            doc = fixture("b")
            doc["requests"][1][key] = value
            self.check(doc, 2, "--report-only")
        doc = fixture("b")
        doc["guard"]["passed"] = 29
        self.check(doc, 2, "--report-only")


if __name__ == "__main__":
    unittest.main()
