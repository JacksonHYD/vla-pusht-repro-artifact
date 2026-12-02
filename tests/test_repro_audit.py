import contextlib
import copy
import importlib.util
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "repro_audit.py"
spec = importlib.util.spec_from_file_location("repro_audit", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def task(task_id, successes):
    return {"task_group": "test", "task_id": task_id, "metrics": {
        "successes": successes, "max_rewards": [0.0] * len(successes),
        "done_steps": [30] * len(successes)}}


def run_cli(command, a, b):
    output = io.StringIO()
    with patch.object(audit, "load", side_effect=[a, b]), contextlib.redirect_stdout(output):
        code = audit.main([command, "A.json", "B.json", "--json"])
    return code, json.loads(output.getvalue())


class ConfigTests(unittest.TestCase):
    def test_all_conventions_and_stable_order(self):
        keys = ("crop_shape crop_is_random use_group_norm pretrained_backbone_weights "
                "normalization_mapping use_separate_rgb_encoder_per_camera n_action_steps "
                "horizon batch_size steps seed").split()
        cfg = dict.fromkeys(keys, 1)
        cfg["normalization_mapping"] = {"VISUAL": "MEAN_STD"}
        code, result = run_cli("diff-config", {"policy": {}}, {"policy": cfg})
        self.assertEqual(code, 0)
        diffs = result["diffs"]
        self.assertEqual(len(diffs), len(keys))
        paths = [d["path"] for d in diffs]
        self.assertEqual(paths, sorted(paths))
        self.assertIn("policy.normalization_mapping.VISUAL", paths)
        self.assertTrue(all(d["high_impact"] and "A" not in d for d in diffs))

    def test_missing_null_types_and_arrays(self):
        a = {"gone": None, "blocks": [{"seed": True}], "equal": {}, "crop_shape": [2, 3]}
        b = {"blocks": [{"seed": 1}], "equal": {}, "crop_shape": [2, 4]}
        _, result = run_cli("diff-config", a, b)
        self.assertEqual(result["diffs"], [
            {"path": "blocks[0].seed", "A": True, "B": 1, "high_impact": True},
            {"path": "crop_shape", "A": [2, 3], "B": [2, 4], "high_impact": True},
            {"path": "gone", "A": None, "high_impact": False}])


class DeterminismTests(unittest.TestCase):
    def setUp(self):
        self.doc = {"per_task": [task(0, [True]), task(1, [False, True])]}

    def test_identical(self):
        code, result = run_cli("check-det", self.doc, copy.deepcopy(self.doc))
        self.assertEqual((code, result), (0, {"identical": True, "tasks": 2, "episodes": 3}))

    def test_each_metric_in_second_task(self):
        for name, value in (("successes", False), ("max_rewards", -0.0), ("done_steps", 31)):
            with self.subTest(metric=name):
                other = copy.deepcopy(self.doc)
                other["per_task"][1]["metrics"][name][1] = value
                code, result = run_cli("check-det", self.doc, other)
                self.assertEqual(code, 1)
                self.assertEqual(result["path"], "per_task[1].metrics.%s[1]" % name)

    def test_length_and_invalid_artifact(self):
        other = copy.deepcopy(self.doc)
        other["per_task"][1]["metrics"]["successes"].pop()
        code, result = run_cli("check-det", self.doc, other)
        self.assertEqual(code, 1)
        self.assertEqual(result["path"], "per_task[1].metrics.successes.length")
        del other["per_task"][0]["metrics"]["done_steps"]
        code, result = run_cli("check-det", self.doc, other)
        self.assertEqual(code, 2)
        self.assertIn("done_steps", result["error"])


class ComparisonTests(unittest.TestCase):
    def test_reordered_tasks_and_partial_overlap(self):
        a = {"per_task": [task(1, [0, 0, 1]), task(2, [0, 0]), task(3, [1])]}
        b = {"per_task": [task(2, [1, 1, 0]), task(1, [1, 1])]}
        code, result = run_cli("compare", a, b)
        self.assertEqual((code, result["pairs"]), (0, 4))
        self.assertEqual([result[k]["unpaired"] for k in ("A", "B")], [2, 1])
        self.assertEqual((result["A_only"], result["B_only"]), (0, 4))
        self.assertEqual(result["mcnemar_p"], 0.125)
        self.assertEqual(result["difference_B_minus_A"], 1)
        self.assertEqual(result["paired_bootstrap95"], [1, 1])
        self.assertEqual(result["paired_normal95"], [1, 1])
        self.assertAlmostEqual(result["A"]["wilson95"][1], 0.4898908, places=6)

    def test_single_pair_and_no_overlap(self):
        a = {"per_task": [task(0, [False])]}
        code, result = run_cli("compare", a, a)
        self.assertEqual(code, 0)
        self.assertIsNone(result["paired_normal95"])
        self.assertEqual(result["mcnemar_p"], 1)
        self.assertEqual(result["paired_bootstrap95"], [0, 0])
        code, result = run_cli("compare", a, {"per_task": [task(1, [True])]})
        self.assertEqual(code, 2)
        self.assertIn("no shared episodes", result["error"])

    def test_invalid_success(self):
        doc = {"per_task": [task(0, ["false"])]}
        code, result = run_cli("compare", doc, doc)
        self.assertEqual(code, 2)
        self.assertIn("successes[0]", result["error"])

    def test_archived_pusht_results(self):
        data = ROOT / "results" / "eval"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "compare", str(data / "dp_ab_baseline_200.json"),
             str(data / "dp_ab_gn_crop_200.json"), "--json"],
            capture_output=True, text=True, check=True)
        result = json.loads(proc.stdout)
        self.assertEqual(result["pairs"], 200)
        self.assertEqual([result[k]["successes"] for k in ("A", "B")], [66, 127])
        self.assertEqual((result["A_only"], result["B_only"]), (20, 81))
        self.assertAlmostEqual(result["mcnemar_p"], 6.93093e-10, delta=1e-15)
        self.assertAlmostEqual(result["difference_B_minus_A"], 0.305)
        self.assertAlmostEqual(result["A"]["binomial_sd"], 0.03325, places=4)
        self.assertAlmostEqual(result["paired_normal95"][0], 0.2158, places=4)
        self.assertEqual(result["paired_bootstrap95"], [0.215, 0.39])


if __name__ == "__main__":
    unittest.main()
