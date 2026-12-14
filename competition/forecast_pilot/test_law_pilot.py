"""Tests for the second law-training pilot: stories, the greedy baseline, its summary, selection and scoring."""

import json
import unittest
from pathlib import Path

import numpy as np

from competition.forecast_pilot import law_pilot, law_tasks, law_training
from competition.forecast_pilot.law_stories import EXTRA_STORIES

RESULTS = Path(__file__).resolve().parent / "results" / "law-training"


class LawPilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = law_pilot.build_tasks(law_pilot.training_families(), 8, law_pilot.TRAIN_SEED)

    def test_extra_stories_stay_out_of_held_out_families_and_eval_terms(self):
        for story in EXTRA_STORIES:
            self.assertNotIn(story.family, law_tasks.HELD_OUT_FAMILIES)
            for seed in range(3):
                task = law_tasks.build_task(story, seed)
                self.assertEqual(law_tasks.card_violations(task["card"]), [], story.title)
                self.assertTrue(np.all(np.isfinite(task["data"].target.to_numpy())), story.title)

    def test_first_pilot_prompts_still_match_the_committed_requests(self):
        committed = json.loads((RESULTS / "run" / "requests.json").read_text())["train"]
        rebuilt = law_tasks.build_tasks(law_tasks.training_families(), len(committed), law_training.TRAIN_SEED)
        self.assertEqual([r["id"] for r in committed], [t["id"] for t in rebuilt])
        self.assertEqual(committed[-1]["messages"], law_tasks.messages(rebuilt[-1]["card"]))

    def test_summary_reads_training_rows_only(self):
        data = self.tasks[0]["data"]
        before = law_pilot.Greedy(data).summary()
        shifted = data.target.copy()
        test = np.asarray(data.split) == "test"
        shifted[test] = shifted[test] * 50 + 7
        after = law_pilot.Greedy(type(data)(data.features, shifted, data.split, data.groups)).summary()
        self.assertEqual(before, after)

    def test_empty_or_invalid_sets_score_ratio_one(self):
        greedy = law_pilot.Greedy(self.tasks[0]["data"])
        self.assertEqual(greedy.score([])["ratio"], 1.0)
        self.assertAlmostEqual(greedy.score(["not_an_input*2"])["ratio"], 1.0)

    def test_selection_keeps_the_law_and_drops_junk(self):
        for task in self.tasks[:4]:
            greedy = law_pilot.Greedy(task["data"])
            junk = [f"sin(997*{task['axis']})", f"cos(613*{task['axis']}+1)"]
            picked = law_pilot.select_formulas(greedy, [*junk, task["reference"]])
            self.assertEqual(picked["formulas"][0], task["reference"], task["id"])
            self.assertLess(picked["ratio"], law_pilot.GAIN_THRESHOLD)
            self.assertEqual(law_pilot.select_formulas(greedy, junk)["formulas"], [], task["id"])

    def test_evaluation_counts_declines_apart_from_unread_replies(self):
        task = self.tasks[0]
        _, scores = law_pilot._task_scores(
            (task, ["[]", "no formulas", f'["{task["reference"]}"]', "```json\n[]\n```"], "lasso")
        )
        self.assertEqual(scores["declined_rate"], 0.5)
        self.assertEqual(scores["unread_rate"], 0.25)
        self.assertEqual(scores["pass_rate"], 0.25)

    def test_spread_rewards_rank_the_law_above_junk_and_an_empty_reply(self):
        task = self.tasks[1]
        _, rewards, _ = law_pilot._rewards(
            (task, [f'["{task["reference"]}"]', f'["sin(997*{task["axis"]})"]', "[]"], "lasso")
        )
        law, junk, empty = rewards
        self.assertGreater(law, 0.5)
        self.assertAlmostEqual(empty, 0.0)
        self.assertGreater(law, junk)

    def test_least_squares_greedy_charges_padding_the_lasso_absorbs(self):
        task = self.tasks[2]
        law, axis = task["reference"], task["axis"]
        padded = [law, f"sin(997*{axis})", f"cos(613*{axis})"]
        lasso, ols = law_pilot.Greedy(task["data"]), law_pilot.Greedy(task["data"], "ols")
        lasso_cost = lasso.score(padded)["ratio"] / lasso.score([law])["ratio"]
        ols_cost = ols.score(padded)["ratio"] / ols.score([law])["ratio"]
        self.assertLess(ols.score([law])["ratio"], law_pilot.GAIN_THRESHOLD)
        self.assertGreater(ols_cost, lasso_cost)
        with self.assertRaises(ValueError):
            ols.summary()


if __name__ == "__main__":
    unittest.main()
