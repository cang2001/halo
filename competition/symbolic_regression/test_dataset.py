"""Checks for frozen task export, fitting-only normalization, and prompt isolation."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from competition.forecast_pilot import law_tasks, law_training
from competition.forecast_pilot.domain_data import DomainData
from competition.symbolic_regression import dataset


class DatasetTests(unittest.TestCase):
    def test_export_preserves_frozen_arrays_and_task_partition(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "dataset"
            manifest = dataset.export_dataset(output)
            self.assertEqual(manifest["task_counts"], {"train": 270, "validation": 30, "held_out": 60, "calibration": 3})
            expected = law_tasks.build_tasks(law_tasks.training_families(), 300, 20261210)
            expected += law_tasks.build_tasks(law_tasks.HELD_OUT_FAMILIES, 60, 20261211)
            validation = set(np.random.default_rng(20261212).choice(300, 30, replace=False).tolist())
            for i, task in enumerate(expected):
                entry = manifest["tasks"][i]
                self.assertEqual(entry["id"], task["id"])
                partition = "held_out" if i >= 300 else "validation" if i in validation else "train"
                self.assertEqual(entry["task_partition"], partition)
                directory = output / entry["path"]
                np.testing.assert_array_equal(np.load(directory / "X.npy"), task["data"].features.to_numpy())
                np.testing.assert_array_equal(np.load(directory / "y.npy"), task["data"].target.to_numpy())
                self.assertEqual(Counter(np.load(directory / "row_split.npy")), {"train": 144, "valid": 48, "test": 48})
            family_sets = [
                {entry["family"] for entry in manifest["tasks"] if entry["task_partition"] in partitions}
                for partitions in ({"train", "validation"}, {"held_out"})
            ]
            self.assertFalse(family_sets[0] & family_sets[1])
            selected = json.loads((output / "baseline_tasks.json").read_text())
            self.assertEqual(len(selected["tasks"]), 12)
            self.assertEqual(Counter(entry["family"] for entry in selected["tasks"])["calibration"], 3)
            self.assertEqual(selected["dataset_manifest_sha256"], hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest())

    def test_scales_and_prompts_use_only_fitting_rows_and_keep_full_precision(self):
        x = np.array([0.123456789123, 0.765432198765, 12345.6789, 98765.4321])
        y = np.array([0.234567891234, 0.876543219876, 45678.9123, 76543.2198])
        split = np.array(["train", "train", "valid", "test"])
        task = {
            "id": "example/0", "family": "example", "axis": "raw", "reference": "DO_NOT_PUT_ORACLE_IN_PROMPT",
            "card": {"title": "Example", "description": "Predict response.", "inputs": {"raw": "distance (m)"}},
            "data": DomainData(pd.DataFrame({"raw": x}), pd.Series(y), split, np.arange(len(x))),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset._export_task(root, task, "example", "train")
            loaded = dataset.load_task(root / "example")
            self.assertEqual(loaded["metadata"]["feature_scales"], [x[1]])
            self.assertEqual(loaded["metadata"]["y_scale"], y[1])
            np.testing.assert_array_equal(np.load(root / "example/X.npy")[:, 0], x)
            np.testing.assert_array_equal(loaded["X"][:, 0], x / x[1])
            messages = dataset.build_messages(loaded)
            prompt = messages[1]["content"]
            rows = prompt.split("x0,y\n", 1)[1].splitlines()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0], f"{x[0] / x[1]:.6g},{y[0] / y[1]:.6g}")
            self.assertNotEqual(float(rows[0].split(",")[0]), loaded["X"][0, 0])
            self.assertNotIn(task["reference"], json.dumps(messages))
            changed = {**loaded, "X": loaded["X"].copy(), "y": loaded["y"].copy()}
            changed["X"][2:] = 999999
            changed["y"][2:] = -999999
            self.assertEqual(dataset.build_messages(changed), messages)
            task["data"].features.iloc[2:, 0] = 999999
            task["data"].target.iloc[2:] = -999999
            self.assertEqual(dataset._metadata(task, "example", "train"), loaded["metadata"])

    def test_exports_are_deterministic_and_calibrations_have_separate_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(law_training, "TRAIN_COUNT", 6), patch.object(law_training, "EVAL_COUNT", 3):
                first = dataset.export_dataset(root / "first")
                second = dataset.export_dataset(root / "second")
            self.assertEqual(first, second)
            for path in (root / "first").rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (root / "second" / path.relative_to(root / "first")).read_bytes())
            for entry in first["tasks"]:
                if entry["task_partition"] == "calibration":
                    loaded = dataset.load_task(root / "first" / entry["path"])
                    self.assertEqual(Counter(loaded["split"]), {"train": 32, "valid": 16, "test": 16})
                    self.assertEqual(len(np.unique(loaded["X"][:, 0])), 64)
            with self.assertRaises(FileExistsError):
                dataset.export_dataset(root / "first")


if __name__ == "__main__":
    unittest.main()
