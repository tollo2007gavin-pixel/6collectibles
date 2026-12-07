import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import luna_whitening as luna
import sol_whitening as sol


class SolWhiteningTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        bank = json.loads((root / "luna_references.json").read_text(encoding="utf-8"))
        self.refs = luna.references(bank, "target")
        self.photos = [ref["path"] for ref in self.refs[:3]]

    def test_uses_one_uncached_request_with_october_rules(self):
        stage = {"decision": "not_clean", "cost_usd": 0.03}
        caller = Mock(return_value=stage)
        result = sol.classify(*self.photos, self.refs, caller=caller)
        caller.assert_called_once()
        body = caller.call_args.args[0]
        self.assertEqual(body["model"], "gpt-6-sol")
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertEqual(body["max_completion_tokens"], 4500)
        self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})
        self.assertEqual(body["messages"][0]["content"], sol.SYSTEM)
        content = body["messages"][1]["content"]
        self.assertEqual(sum(part["type"] == "image_url" for part in content), 11)
        self.assertTrue(all("prompt_cache_breakpoint" not in part for part in content))
        self.assertEqual(result["decision"], "not_clean")
        self.assertEqual(result["stages"], [stage])

    def test_unexpected_cache_hit_cannot_pass(self):
        caller = Mock(return_value={
            "decision": "clean", "cost_usd": 0.03,
            "usage": {"prompt_tokens_details": {"cached_tokens": 6969}},
        })
        result = sol.classify(*self.photos, self.refs, caller=caller)
        self.assertEqual(result["decision"], "needs_review")
        self.assertIn("cache use", result["error"])

    def test_response_cost_uses_sol_rates(self):
        raw = {
            "usage": {"prompt_tokens": 11000, "completion_tokens": 800},
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"decision":"clean","location":"edges","evidence":"intact blue ink"}',
            }}],
        }
        with patch.dict(luna.os.environ, {"OPENAI_API_KEY": "offline-test"}):
            with patch.object(luna.providers, "_post", return_value=raw):
                result = sol.classify(*self.photos, self.refs)
        self.assertEqual(result["decision"], "clean")
        self.assertAlmostEqual(result["cost_usd"], 0.03)
