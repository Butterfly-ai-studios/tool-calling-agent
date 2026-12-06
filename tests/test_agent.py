import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.graph import ask, build_agent
from agent.model import RuleBasedModel
from agent.tools import run_tool, with_retry


class ToolTest(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(run_tool("calculator", {"expression": "12 * (3 + 4)"}), "84")

    def test_calculator_rejects_code(self):
        out = run_tool("calculator", {"expression": "__import__('os')"})
        self.assertIn("error", out)

    def test_validation_error_is_returned_not_raised(self):
        out = run_tool("unit_convert", {"value": "not-a-number", "from_unit": "km", "to_unit": "mi"})
        self.assertIn("error", out)

    def test_retry_recovers(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return "ok"

        result, used = with_retry(flaky)
        self.assertEqual((result, used), ("ok", 3))


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.agent = build_agent(RuleBasedModel())

    def test_calculation_end_to_end(self):
        self.assertIn("84", ask("What is 12 * (3 + 4)?", self.agent))

    def test_conversion_end_to_end(self):
        self.assertIn("mi", ask("Convert 10 km to mi", self.agent))


if __name__ == "__main__":
    unittest.main()
