# SPDX-License-Identifier: MIT
"""No-GPU contract checks for proposed TP8/PP1,2,4 DSV4 multi-node layouts."""
import copy
import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix"
check = runpy.run_path(str(BOOK / "check.py"))["validate"]


def spec(name):
    return json.loads((BOOK / "configs" / f"{name.lower()}.json").read_text())


class TestDSV4TP8PPNoDP(unittest.TestCase):
    def test_measured_geometry_not_gpu_results(self):
        cases = (
            ("M2-1", 2, 2, 1, 2, 8),
            ("M2-2", 2, 2, 2, 2, 16),
            ("M2-3", 2, 4, 2, 4, 16),
            ("M4-1", 4, 2, 1, 2, 8),
            ("M4-2", 4, 2, 4, 2, 32),
            ("M4-3", 4, 4, 4, 4, 32),
        )
        for name, nodes, actor_pp, rollout_pp, actor_gpus, rollout_gpus in cases:
            with self.subTest(name=name):
                report = check(spec(name))
                self.assertEqual(report["topology_cpu_check"], "PASS")
                self.assertEqual(report["gpu_bitwise_validation"], "NOT_RUN")
                self.assertFalse(report["actual_gpu_execution_allowed"])
                self.assertEqual(report["allocated_nodes"], nodes)
                self.assertEqual(report["actor_pp"], actor_pp)
                self.assertEqual(report["rollout_pp"], rollout_pp)
                self.assertEqual(report["rollout_tp"], 8)
                self.assertEqual(report["actor_phase_active_gpus"], actor_gpus)
                self.assertEqual(report["rollout_phase_active_gpus"], rollout_gpus)
                self.assertEqual(report["dense_dp"], 1)

    def test_fail_closed_no_dp_and_no_fallback(self):
        cases = [
            ("M4-3", "actor", "dense_dp", 2),
            ("M4-2", "actor", "tp", 2),
            ("M4-2", "rollout", "dp", 2),
            ("M4-2", "rollout", "tp", 4),
            ("M4-2", "rollout", "ep", 4),
            ("M4-3", "actor", "ep", 8),
        ]
        for name, part, key, value in cases:
            with self.subTest(name=name, part=part, key=key):
                c = spec(name)
                c[part][key] = value
                with self.assertRaises(ValueError):
                    check(c)

    def test_no_fake_gpu_success_or_bad_stage_splitting(self):
        c = spec("M4-2")
        c["scope"] = "PASS"
        with self.assertRaises(ValueError):
            check(c)
        c = spec("M4-2")
        c["rollout"]["layer_split"] = [10, 11, 11, 10]
        with self.assertRaises(ValueError):
            check(c)
        c = spec("M4-1")
        c["rollout"]["physical_assignments"][3]["gpus"] = []
        with self.assertRaises(ValueError):
            check(c)

    def test_site_must_be_filled_for_deployment(self):
        with self.assertRaisesRegex(ValueError, "actual site"):
            check(spec("M4-2"), require_site=True)


if __name__ == "__main__":
    unittest.main()
