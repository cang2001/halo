"""Tests for the synthetic law tasks, the extrapolation scorer and the SFT target selection."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from competition.forecast_pilot import law_tasks, law_training

RADIATION = next(s for s in law_tasks.STORIES if s.title == "Radiant heat from a hot plate")


class LawTaskTests(unittest.TestCase):
    def test_same_seed_draws_the_same_task_and_a_new_seed_a_new_one(self):
        first, again, other = (law_tasks.build_task(RADIATION, s) for s in (5, 5, 6))
        self.assertTrue(first["data"].target.equals(again["data"].target))
        self.assertFalse(first["data"].target.equals(other["data"].target))

    def test_range_split_puts_the_highest_axis_values_in_test(self):
        task = law_tasks.build_task(RADIATION, 5)
        axis, split = task["data"].features["plate_temp"], np.asarray(task["data"].split)
        self.assertGreater(axis[split == "test"].min(), axis[split == "train"].max())

    def test_training_cards_hold_no_evaluation_terms_and_held_out_families_stay_out(self):
        tasks = law_tasks.build_tasks(law_tasks.training_families(), 60, 3)
        self.assertEqual([t["id"] for t in tasks if law_tasks.card_violations(t["card"])], [])
        self.assertFalse({t["family"] for t in tasks} & set(law_tasks.HELD_OUT_FAMILIES))

    def test_a_card_naming_an_evaluation_input_is_flagged(self):
        card = {"title": "Hull drag", "description": "Predict drag.", "inputs": {"froude": "speed (m/s)"}}
        self.assertEqual(law_tasks.card_violations(card), ["froude", "hull"])


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.task = law_tasks.build_task(RADIATION, 11)

    def test_the_planted_law_extrapolates_and_an_irrelevant_feature_does_not(self):
        law = law_training.score_set(self.task["data"], [self.task["reference"]])
        noise = law_training.score_set(self.task["data"], ["sin(area*7)"])
        self.assertLess(law["ratio"], 0.05)
        self.assertGreater(noise["ratio"], 0.9)

    def test_an_unparseable_or_unknown_formula_scores_as_no_change(self):
        result = law_training.score_set(self.task["data"], ["plate_temp**4", "froude*2"])
        self.assertEqual(result["valid"], [])
        self.assertEqual(result["ratio"], 1.0)

    def test_replies_in_code_fences_read_the_same_as_bare_arrays(self):
        bare = law_training.extract_formulas('["a*b", "log(c)"]')
        fenced = law_training.extract_formulas('Here:\n```json\n["a*b", "log(c)"]\n```')
        self.assertEqual(bare, fenced)
        self.assertEqual(law_training.extract_formulas("no array here"), [])
        wrapped = '```json\n[{"formula": "a*b"}, {"formula": "log(c)"}]\n```'
        self.assertEqual(law_training.extract_formulas(wrapped), bare)
        self.assertEqual(law_training.extract_formulas('[{"a": "x", "b": "y"}]'), [])
        named = '[{"feature_name": "area", "formula": "a*b"}, {"feature_name": "lc", "formula": "log(c)"}]'
        self.assertEqual(law_training.extract_formulas(named), bare)

    def test_targets_keep_only_passing_distinct_sets_best_first(self):
        law, weak = [self.task["reference"]], ["sq(plate_temp)"]
        candidates = [{"source": "qwen", "formulas": f} for f in (weak, law, law, ["sin(area*7)"], ["froude"])]
        kept = law_training.select_targets(self.task, candidates)
        self.assertEqual(kept[0]["formulas"], law)
        self.assertLessEqual(len(kept), law_training.KEEP_PER_TASK)
        self.assertTrue(all(k["ratio"] <= law_training.GAIN_THRESHOLD for k in kept))
        self.assertEqual(len({tuple(k["formulas"]) for k in kept}), len(kept))


class EvaluateTests(unittest.TestCase):
    def test_a_model_that_writes_the_law_beats_one_that_writes_noise(self):
        tasks = law_tasks.build_tasks(law_tasks.HELD_OUT_FAMILIES, 6, 9)
        base = {"rows": [{"id": t["id"], "completion": '["sin(1)"]'} for t in tasks for _ in range(2)]}
        tuned = {
            "rows": [{"id": t["id"], "completion": json.dumps([t["reference"]])} for t in tasks for _ in range(2)]
        }
        summary = law_training.evaluate(tasks, {"base": base, "tuned": tuned})["summary"]["held_out_synthetic"]
        self.assertLess(summary["tuned_minus_base_mean_log_ratio"]["upper"], 0)
        self.assertGreater(summary["tuned_minus_base_pass_rate"]["lower"], 0)
        self.assertEqual(summary["base"]["pass_rate"], 0.0)

    def test_a_baseline_equal_to_the_models_error_scores_a_ratio_of_one(self):
        tasks = law_tasks.build_tasks(law_tasks.HELD_OUT_FAMILIES, 2, 9)
        rows = {"rows": [{"id": t["id"], "completion": json.dumps([t["reference"]])} for t in tasks]}
        own = {t["id"]: law_training.score_set(t["data"], [t["reference"]])["mse"] for t in tasks}
        scored = law_training.evaluate(tasks, {"m": rows}, own)["tasks"]["m"]
        self.assertTrue(all(abs(scored[t["id"]]["sets"][0]["ratio"] - 1) < 1e-12 for t in tasks))

    def test_the_strong_baseline_beats_the_plain_lasso_on_a_curved_law(self):
        task = law_tasks.build_task(RADIATION, 11)
        strong = law_training.strong_baseline_mse(task["data"])
        self.assertLess(strong["mse"], law_training.score_set(task["data"], [])["plain_mse"])
        self.assertIn(strong["kind"], law_training.GRIDS)


class SftTests(unittest.TestCase):
    def test_excluding_a_family_drops_its_rows_and_keeps_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tasks = law_tasks.build_tasks(
                law_tasks.training_families(), law_training.TRAIN_COUNT, law_training.TRAIN_SEED
            )
            reply = {t["id"]: json.dumps([t["reference"]]) for t in tasks[:24]}
            (directory / "qwen-train.json").write_text(
                json.dumps({"rows": [{"id": k, "completion": v} for k, v in reply.items()]})
            )
            (directory / "frontier-trace.json").write_text(json.dumps({"rows": []}))
            full = law_training.build_sft(directory)
            ablated = law_training.build_sft(directory, ("power",), "sft-ablated")
            detail = json.loads((directory / "sft-summary.json").read_text())["tasks_detail"]
            powered = sum(bool(d["kept"]) and d["id"].startswith("power/") for d in detail)
            self.assertGreater(powered, 0)
            self.assertEqual(ablated["tasks_with_target"], full["tasks_with_target"] - powered)
            rows = (directory / "sft-ablated" / "train.jsonl").read_text()
            self.assertNotIn("Jet exhaust noise", rows)

    def test_format_control_matches_kept_counts_and_draws_only_base_replies(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tasks = law_tasks.build_tasks(
                law_tasks.training_families(), law_training.TRAIN_COUNT, law_training.TRAIN_SEED
            )
            rows = [
                {"id": t["id"], "completion": json.dumps([f"log({t['axis']}+{k})"])}
                for t in tasks[:10]
                for k in range(3)
            ]
            rows.append({"id": tasks[0]["id"], "completion": json.dumps([tasks[0]["reference"]])})
            (directory / "qwen-train.json").write_text(json.dumps({"rows": rows}))
            detail = [{"id": t["id"], "kept": [{}] * (i % 3)} for i, t in enumerate(tasks[:10])]
            (directory / "sft-summary.json").write_text(json.dumps({"tasks_detail": detail}))
            summary = law_training.build_format_control(directory)
            self.assertEqual(sum(summary["rows"].values()), sum(i % 3 for i in range(10)))
            self.assertEqual(summary["rows_short_of_sft"], 0)
            written = [
                json.loads(line)["messages"][-1]["content"]
                for name in ("train", "test")
                for line in (directory / "sft-format-control" / f"{name}.jsonl").read_text().splitlines()
            ]
            replies = {json.dumps(law_training.extract_formulas(r["completion"])) for r in rows}
            self.assertTrue(set(written) <= replies)

    def test_limiting_sources_keeps_only_that_sources_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tasks = law_tasks.build_tasks(
                law_tasks.training_families(), law_training.TRAIN_COUNT, law_training.TRAIN_SEED
            )[:6]
            qwen = [{"id": t["id"], "completion": json.dumps([f"sq({t['axis']})"])} for t in tasks]
            claude = [{"id": t["id"], "result": json.dumps([t["reference"]])} for t in tasks]
            (directory / "qwen-train.json").write_text(json.dumps({"rows": qwen}))
            (directory / "frontier-trace.json").write_text(json.dumps({"rows": claude}))
            both = law_training.build_sft(directory)
            self_only = law_training.build_sft(directory, name="sft-self", sources=("qwen",))
            self.assertGreater(both["sources"]["claude"], 0)
            self.assertEqual(self_only["sources"]["claude"], 0)
            self.assertNotIn(tasks[0]["reference"], (directory / "sft-self" / "train.jsonl").read_text())

    def test_grpo_groups_reward_the_planted_law_above_a_wrong_guess(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tasks = law_tasks.build_tasks(
                law_tasks.training_families(), law_training.TRAIN_COUNT, law_training.TRAIN_SEED
            )[:4]
            rows = []
            for t in tasks:
                rows.append({"id": t["id"], "completion": json.dumps([t["reference"]])})
                rows.append({"id": t["id"], "completion": json.dumps([f"sin({t['axis']})"])})
                rows.append({"id": t["id"], "completion": "no formulas here"})
            (directory / "qwen-train.json").write_text(json.dumps({"rows": rows}))
            summary = law_training.build_grpo(directory)
            self.assertEqual(sum(summary["groups"].values()), 4)
            for line in (directory / "grpo" / "train.jsonl").read_text().splitlines():
                group = json.loads(line)
                law, guess, unread = group["rewards"]
                self.assertGreater(law, guess)
                self.assertEqual(unread, 0.0)
                self.assertEqual(group["completions"][0][0]["role"], "assistant")

    def test_credit_reward_charges_a_useless_feature_beside_the_law(self):
        task = law_tasks.build_tasks(law_tasks.training_families(), 1, law_training.TRAIN_SEED)[0]
        law = task["reference"]
        junk = f"sin(1000*{task['axis']})"
        alone = law_training.feature_credit(task["data"], [law])
        padded = law_training.feature_credit(task["data"], [law, junk, "not a formula("])
        self.assertGreater(alone["contributions"][law], law_training.CREDIT_THRESHOLD)
        self.assertLessEqual(padded["contributions"].get(junk, 0.0), law_training.CREDIT_THRESHOLD)
        gap = law_training.credit_reward(alone) - law_training.credit_reward(padded)
        self.assertAlmostEqual(
            gap,
            2 * law_training.USELESS_PENALTY
            + law_training.grpo_reward(alone["ratio"])
            - law_training.grpo_reward(padded["ratio"]),
        )
        self.assertGreater(gap, law_training.USELESS_PENALTY)

    def test_pooled_difference_averages_seeds_per_task_before_comparing(self):
        def scores(values):
            ids = ["synthetic/a", "synthetic/b", "real/c"]
            return {i: {"mean_log_ratio": v, "pass_rate": 0.0} for i, v in zip(ids, values, strict=True)}

        scorecard = {
            "tasks": {
                "base": scores([0.0, 0.0, 0.0]),
                "s0": scores([-1.0, -3.0, 1.0]),
                "s1": scores([-3.0, -1.0, 1.0]),
            }
        }
        result = law_training.pooled_difference(scorecard, ["s0", "s1"], "base")["pooled_minus_reference"]
        synthetic = result["held_out_synthetic"]["mean_log_ratio"]
        self.assertEqual((synthetic["mean"], synthetic["lower"], synthetic["upper"]), (-2.0, -2.0, -2.0))
        self.assertEqual(result["real"]["mean_log_ratio"]["mean"], 1.0)

    def test_ols_charges_a_useless_feature_that_the_lasso_ignores(self):
        task = law_tasks.build_tasks(law_tasks.training_families(), 1, law_training.TRAIN_SEED)[0]
        law, axis = task["reference"], task["axis"]
        junk = [f"sin(997*{axis})", f"cos(613*{axis})", f"sin(389*{axis}+1)"]
        lasso_gap = (
            law_training.score_set(task["data"], [law, *junk])["ratio"]
            / law_training.score_set(task["data"], [law])["ratio"]
        )
        ols = law_training.score_set(task["data"], [law, *junk], "ols")["ratio"]
        ols_law = law_training.score_set(task["data"], [law], "ols")["ratio"]
        self.assertLess(ols_law, 0.9)
        self.assertGreater(ols / ols_law, lasso_gap)

    def test_reader_takes_a_formula_written_under_feature(self):
        reply = json.dumps(
            [{"feature": "log(x+1)", "description": "log of x"}, {"feature": "sq(y)", "description": "y"}]
        )
        self.assertEqual(law_training.extract_formulas(reply), ["log(x+1)", "sq(y)"])
        mixed = json.dumps([{"formula": "x*y", "feature": "ignored", "description": "product"}])
        self.assertEqual(law_training.extract_formulas(mixed), ["x*y"])


if __name__ == "__main__":
    unittest.main()
