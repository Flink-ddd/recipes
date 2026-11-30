# SPDX-License-Identifier: MIT
"""Checks that original N1–N5 historical proof is not confused with new DP1 43L plans."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "models/deepseek-v4/rocm/single-node-7l/configs"


class TestSevenLayerEvidenceContracts(unittest.TestCase):
    def test_all_five_historical_profiles_and_limits(self):
        for index, tp in enumerate((1, 2, 4, 8, 8), 1):
            p = json.loads((DIR / f"n{index}.json").read_text())
            with self.subTest(group=index):
                self.assertEqual(p["name"], f"N{index}")
                self.assertEqual(p["model"]["original_layers"], list(range(7)))
                self.assertEqual(p["actor"]["pp"], 2)
                self.assertEqual(p["actor"]["tp"], 1)
                self.assertEqual(p["actor"]["etp"], 1)
                self.assertEqual(p["actor"]["cp"], 1)
                self.assertEqual(p["rollout"]["tp"], tp)
                self.assertEqual(p["rollout"]["dp"], 1)
                self.assertEqual(p["workloads"]["fixed"]["status"], "PASS_HISTORICAL")
                self.assertEqual(p["workloads"]["fixed"]["mismatch_count"], 0)
                self.assertEqual(p["workloads"]["copy"]["effective_updates"], 3)
                self.assertEqual(p["workloads"]["dapo"]["effective_updates"], 0)
                self.assertEqual(p["workloads"]["dapo"]["mismatch_count"], 0)
                if index < 5:
                    self.assertEqual(p["actor"]["dense_dp"], 1)
                    self.assertEqual(p["actor"]["ep"], 1)
                else:
                    self.assertEqual(p["actor"]["dense_dp"], 4)
                    self.assertEqual(p["actor"]["ep"], 4)
                    self.assertEqual(p["actor"]["expert_dp"], 1)
                self.assertEqual(
                    p["workloads"]["lcc"]["status"],
                    (
                        "PASS_3_UPDATES_HISTORICAL_MI300X"
                        if index <= 3
                        else "INTERRUPTED_UPDATE_1_MI308X"
                        if index == 4
                        else "NOT_RUN"
                    ),
                )

    def test_historical_evidence_is_not_new_four_node_profile(self):
        for index in range(1, 6):
            p = json.loads((DIR / f"n{index}.json").read_text())
            self.assertIn("HISTORICAL", p["scope"])
            self.assertEqual(p["hardware"]["nodes"], 1)
            self.assertNotEqual(p["scope"], "CANDIDATE_UNVALIDATED")


if __name__ == "__main__":
    unittest.main()
