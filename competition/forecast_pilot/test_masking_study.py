"""Tests that masking changes only task meaning and that masked formulas translate back exactly."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from competition.forecast_pilot import masking_study as ms
from competition.forecast_pilot import suite_generation as suite
from competition.forecast_pilot.suite_data import CARDS


class MaskingTests(TestCase):
    def test_masked_prompt_differs_only_in_title_description_and_inputs(self):
        named = {t["id"]: t for t in suite.build_requests("qwen", CARDS)["tasks"]}
        masked = ms.build_masked_requests()
        self.assertEqual(masked["experiment"], ms.EXPERIMENT)
        self.assertEqual(masked["sampling"], suite.SAMPLING)
        for row in masked["tasks"]:
            card = CARDS[row["kind"]]
            text, original = row["messages"][1]["content"], named[row["id"]]["messages"][1]["content"]
            self.assertEqual(row["messages"][0], named[row["id"]]["messages"][0])
            self.assertEqual(text.split("\n")[3:], original.split("\n")[3:])
            for leaked in (card["title"], card["description"], *card["inputs"]):
                self.assertNotIn(f'"{leaked}"' if leaked in card["inputs"] else leaked, text)
            self.assertTrue(text.startswith(ms.MASKED_TITLE + "\n" + ms.MASKED_DESCRIPTION))

    def test_unmask_renames_identifiers_but_not_functions(self):
        aliases = {"x1": "froude", "x2": "prism", "x10": "sq"}
        self.assertEqual(ms.unmask_formula("sq(x1)*sq(sq(x1))/x2", aliases), "sq(froude) * sq(sq(froude)) / prism")
        # x10 aliases the name of a function; the call keeps its function name.
        self.assertEqual(ms.unmask_formula("sq(x10)", aliases), "sq(sq)")
        self.assertEqual(ms.unmask_formula("x11 + x1", aliases), "x11 + froude")
        self.assertEqual(ms.unmask_formula("x1 +", aliases), "x1 +")

    def test_frontier_trace_keeps_two_sets_per_task_and_condition(self):
        rows = []
        for masked in (False, True):
            for sample in ms.FRONTIER_SAMPLES:
                for task in ms.TASKS:
                    reply = '["x1*x2"]' if masked else '["cyl*disp"]'
                    failed = task == "yacht" and sample == 2
                    rows.append(
                        {"task": task, "masked": masked, "sample": sample, "result": None if failed else reply}
                    )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text(json.dumps({"rows": rows}))
            named, masked = ms.frontier_banks(path)
        self.assertEqual({len(v) for v in (*named.values(), *masked.values())}, {2})
        self.assertEqual(named["yacht"][1], [])
        first, second = list(CARDS["auto"]["inputs"])[:2]
        self.assertEqual(masked["auto"][0], [f"{first} * {second}"])

    def test_policies_never_validate_worse_than_the_strong_champion(self):
        lock = {
            "candidates": {
                "poly_0": {"validation_mse": 1.0},
                **{f"{arm}_1_raw": {"arm": arm, "validation_mse": 0.5 + i} for i, arm in enumerate(ms.ARMS)},
            },
            "methods": {"strong_champion": "poly_0"},
        }
        ms._policies(lock)
        self.assertEqual(lock["methods"]["qwen_policy"], "qwen_1_raw")
        self.assertEqual(lock["methods"]["frontier_policy"], "poly_0")
        self.assertEqual(lock["methods"]["frontier_plan"], "frontier_1_raw")


if __name__ == "__main__":
    main()
