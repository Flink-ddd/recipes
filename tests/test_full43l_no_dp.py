# SPDX-License-Identifier: MIT
"""CPU-only regression tests. They do NOT certify full-model GPU/bitwise support."""

import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "models/deepseek-v4/rocm/full-43l-no-dp"
PLANNER = runpy.run_path(str(BOOK / "preflight.py"))
check = PLANNER["check"]
proposed_command = PLANNER["proposed_command"]


def candidate(name):
    c = json.loads((BOOK / "configs" / (name.lower() + "-four-node.json")).read_text())
    for i, node in enumerate(c["nodes"]):
        node["ip"] = "10.71.0." + str(i + 10)
        if i:
            node["ssh"] = "node-" + str(i)
    c["network"]["interface"] = "hsn0"
    c["network"]["rdma"] = False
    c["network"]["ray_head"] = c["nodes"][0]["ip"]
    return c


class TestFull43NoDPPlan(unittest.TestCase):
    def test_three_topologies(self):
        for name, pp in (("M1", 4), ("M2", 8), ("M3", 16)):
            with self.subTest(group=name):
                c = candidate(name)
                report = check(c)
                self.assertEqual(report["config_validation"], "PASS")
                self.assertEqual(report["gpu_acceptance"], "NOT_RUN")
                self.assertEqual(report["actor_devices"], pp)
                self.assertEqual(report["rollout_devices"], pp)
                self.assertEqual(report["total_active_devices"], 2 * pp)
                self.assertEqual(sum(c["actor"]["layer_split"]), 43)
                self.assertEqual(len(c["actor"]["layer_split"]), pp)
                preview = proposed_command(c)
                self.assertFalse(preview["execution_allowed"])
                self.assertEqual(
                    preview["environment"]["RLK_DSV4_PP_SPLIT"],
                    ",".join(str(x) for x in c["actor"]["layer_split"]),
                )
                self.assertIn("trainer.nnodes=2", preview["shell_preview"])
                self.assertIn("rollout", preview["shell_preview"])

    def test_data_parallelism_cannot_be_enabled(self):
        c = candidate("M3")
        c["actor"]["dp"] = 2
        with self.assertRaisesRegex(ValueError, "TP1/EP1/ETP1/CP1/DP1"):
            check(c)
        c = candidate("M2")
        c["rollout"]["dp"] = 2
        with self.assertRaisesRegex(ValueError, "one TP1"):
            check(c)

    def test_no_expert_parallel_or_tp_fallback(self):
        c = candidate("M2")
        c["actor"]["ep"] = 4
        with self.assertRaises(ValueError):
            check(c)
        c = candidate("M2")
        c["rollout"]["tp"] = 8
        with self.assertRaises(ValueError):
            check(c)

    def test_wrong_layer_split_is_rejected(self):
        c = candidate("M1")
        c["actor"]["layer_split"] = [10, 11, 11, 11]
        with self.assertRaises(ValueError):
            check(c)
        c = candidate("M3")
        c["actor"]["layer_split"] = [2, *c["actor"]["layer_split"][1:]]
        with self.assertRaises(ValueError):
            check(c)

    def test_unedited_template_cannot_pass(self):
        c = json.loads((BOOK / "configs/m1-four-node.json").read_text())
        with self.assertRaisesRegex(ValueError, "real IPv4"):
            check(c)

    def test_4node_stage_ownership_cannot_overlap(self):
        c = candidate("M1")
        c["nodes"][2]["role"] = "actor"
        with self.assertRaisesRegex(ValueError, "nodes 0/1"):
            check(c)
        c = candidate("M3")
        c["nodes"][3]["ip"] = c["nodes"][2]["ip"]
        with self.assertRaisesRegex(ValueError, "unique"):
            check(c)


if __name__ == "__main__":
    unittest.main()
