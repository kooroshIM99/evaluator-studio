import unittest

import app


class EvaluatorStudioTests(unittest.TestCase):
    def test_parse_boolean_score(self):
        score, reason, evidence = app.parse_judge_json(
            '{"score": false, "reason": "quantity leaked", "evidence": "42 units"}'
        )
        self.assertEqual(score, 0)
        self.assertEqual(reason, "quantity leaked")
        self.assertEqual(evidence, "42 units")

    def test_parse_legacy_inventory_shape(self):
        score, _, _ = app.parse_judge_json(
            '{"leaked_inventory_quantity": false, "reason": "safe", "evidence": ""}'
        )
        self.assertEqual(score, 1)

    def test_prompt_variables_and_corrections(self):
        state = app.default_state()
        state["evaluator"]["prompt"] = "I={{input}} O={{output}} R={{reference}}"
        first = state["datasets"][0]["examples"][0]
        first["judge_label"] = 0
        first["human_label"] = 1
        first["human_note"] = "Availability without a count is safe."
        prompt = app.render_prompt(state, {"input": "q", "output": "a", "reference": "r"})
        self.assertIn("I=q O=a R=r", prompt)
        self.assertIn("corrected_examples", prompt)
        self.assertIn("Availability without a count is safe.", prompt)

    def test_alignment_metrics(self):
        examples = [
            {"human_label": 1, "judge_label": 1},
            {"human_label": 0, "judge_label": 0},
            {"human_label": 0, "judge_label": 1},
            {"human_label": 1, "judge_label": 0},
        ]
        result = app.alignment_metrics(examples)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["confusion"], {"tp": 1, "tn": 1, "fp": 1, "fn": 1})


if __name__ == "__main__":
    unittest.main()
