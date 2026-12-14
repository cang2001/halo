"""Check the law probe's expression rules, the law-shape rules, pass@k and sample scoring on planted data."""

from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import knowledge_study as study
from competition.forecast_pilot import suite_generation as suite
from competition.forecast_pilot.suite_data import CARDS
from competition.forecast_pilot.test_ceiling import _planted


class KnowledgeStudyTests(TestCase):
    def test_pass_at_k_matches_hand_counts(self):
        self.assertEqual(study.pass_at_k(32, 0, 32), 0.0)
        self.assertEqual(study.pass_at_k(32, 32, 1), 1.0)
        self.assertAlmostEqual(study.pass_at_k(4, 1, 1), 0.25)
        self.assertAlmostEqual(study.pass_at_k(4, 1, 2), 0.5)
        self.assertEqual(study.pass_at_k(4, 1, 4), 1.0)
        with self.assertRaises(ValueError):
            study.pass_at_k(4, 1, 5)

    def test_yacht_expression_must_rise_at_least_as_steeply_as_the_fourth_power(self):
        for expression in ("Fn**4", "0.1*Fn^8", "exp(16*Fn)", "`Rr = 3*math.exp(12*Fn)`."):
            self.assertTrue(study.expression_passes("yacht", expression), expression)
        for expression in ("Fn**2", "5*Fn", "1/Fn**4", "Fn + x", "log(", None):
            self.assertFalse(study.expression_passes("yacht", expression), expression)

    def test_concrete_expression_needs_falling_ratio_and_concave_age(self):
        self.assertTrue(study.expression_passes("concrete", "96.5/14**w * log(t)"))
        self.assertTrue(study.expression_passes("concrete", "(1/w)*sqrt(t)"))
        self.assertFalse(study.expression_passes("concrete", "100*w*log(t)"))
        self.assertFalse(study.expression_passes("concrete", "(1/w)*t**2"))

    def test_building_expression_must_be_conduction(self):
        law = "(U_wall*A_wall + U_roof*A_roof + U_glass*A_glass)*dT"
        self.assertTrue(study.expression_passes("building", law))
        self.assertFalse(study.expression_passes("building", "U_glass*A_glass**2*dT"))
        self.assertFalse(study.expression_passes("building", "(U_wall*A_wall + U_roof*A_roof)*dT"))

    def test_probe_keeps_the_last_expression_line(self):
        text = "Roughly EXPRESSION: Fn\nmore text\nEXPRESSION: Fn**6"
        self.assertEqual(study.parse_probe(text), {"expression": "Fn**6"})
        self.assertEqual(study.parse_probe("no formula"), {"expression": None})

    def test_law_shape_rules(self):
        frame = pd.DataFrame({"froude": [0.1, 0.2, 0.3], "prism": [0.5, 0.55, 0.6]})
        self.assertTrue(study.law_shaped("yacht", "sq(sq(froude))", frame))
        self.assertTrue(study.law_shaped("yacht", "-sq(sq(froude))*prism", frame))
        self.assertTrue(study.law_shaped("yacht", "exp(16*froude)", frame))
        self.assertFalse(study.law_shaped("yacht", "sq(froude)", frame))
        self.assertFalse(study.law_shaped("yacht", "1/sq(sq(froude))", frame))
        self.assertFalse(study.law_shaped("yacht", "prism", frame))
        self.assertTrue(study.law_shaped("concrete", "log(age)*water/(cement+0.6*slag)", frame))
        self.assertTrue(study.law_shaped("concrete", "cement/(water+1)", frame))
        self.assertFalse(study.law_shaped("concrete", "age*water", frame))
        self.assertIsNone(study.law_shaped("building", "glass*height", frame))

    def test_sample_batches_reuse_the_original_prompts_at_new_seeds(self):
        original = {t["kind"]: t["messages"] for t in suite.build_requests("qwen", CARDS)["tasks"]}
        batch = study.build_suite_samples()
        self.assertEqual(len(batch["tasks"]), 64)
        self.assertEqual({t["seed"] for t in batch["tasks"]}, set(study.SAMPLE_SEEDS))
        self.assertEqual(len({t["id"] for t in batch["tasks"]}), 64)
        for task in batch["tasks"]:
            self.assertEqual(task["messages"], original[task["kind"]])
        concrete = study.build_domain_samples()
        demo = [t for t in concrete["tasks"] if t["arm"] == "qwen_demo"]
        self.assertEqual(len(demo), 32)
        self.assertIn(domain.DEMOS, demo[0]["messages"][1]["content"])
        self.assertNotIn(
            domain.DEMOS, next(t for t in concrete["tasks"] if t["arm"] == "qwen")["messages"][1]["content"]
        )
        probe = study.build_probe_requests()
        self.assertEqual(len(probe["tasks"]), 12)
        self.assertIn("EXPRESSION:", probe["tasks"][1]["messages"][1]["content"])

    def test_samples_reach_the_reference_only_when_they_carry_the_planted_law(self):
        law = ["(sq(speed)*sq(sq(speed)))*(1/shape)"]
        junk = ["noise_input*flag"]
        references = {"codex": [law, junk], "qwen": [junk, junk]}
        sets = {"qwen": [law if i % 4 == 0 else junk for i in range(8)]}
        with threadpool_limits(limits=1), patch.dict(study.REGIMES, {"synthetic": "original"}):
            result = study.score_samples("synthetic", sets, references, _planted(False))
        scored = result["prompts"]["qwen"]
        self.assertEqual(scored["n"], 8)
        self.assertEqual(scored["reaches_reference"], 2)
        self.assertEqual([s["reaches_reference"] for s in scored["samples"]], [i % 4 == 0 for i in range(8)])
        self.assertTrue(scored["amplifiable"])
        self.assertAlmostEqual(scored["pass_at_k"]["reaches_reference"][1], 0.25)
        self.assertLess(result["reference_validation_mse"], result["search_validation_mse"] * 10)
        self.assertTrue(np.isfinite(result["strong_champion_validation_mse"]))


if __name__ == "__main__":
    main()
