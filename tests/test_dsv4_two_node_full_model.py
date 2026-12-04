# SPDX-License-Identifier: MIT
"""CPU-only tests for the distinct 16-GPU full-model matrix."""

import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix"
check = runpy.run_path(str(BOOK / "check.py"))["validate"]


def spec(name):
    return json.loads((BOOK / "configs" / f"{name.lower()}.json").read_text())


class TestTwoNodeFullModel(unittest.TestCase):
    def test_layouts_and_rank_ownership(self):
        for name, ep, tp, engines in (
            ("M2F-1", 8, 8, 2),
            ("M2F-2", 8, 4, 4),
            ("M2F-3", 4, 8, 2),
            ("M2F-4", 8, 8, 2),
            ("M2F-5", 8, 8, 2),
        ):
            with self.subTest(name=name):
                c = spec(name)
                receipt = check(c)
                self.assertEqual(receipt["actor_pp"], 2)
                self.assertEqual(receipt["actor_ep"], ep)
                self.assertEqual(receipt["rollout_tp"], tp)
                self.assertEqual(receipt["rollout_engines"], engines)
                self.assertEqual(receipt["actor_phase_active_gpus"], 16)
                self.assertEqual(receipt["rollout_phase_active_gpus"], 16)
                self.assertEqual(c["actor"]["expert_dp"], 8 // ep)
                self.assertEqual(c["actor"]["layer_split"], [22, 21])
                self.assertFalse(receipt["actual_gpu_execution_allowed"])
                self.assertEqual(receipt["gpu_bitwise_validation"], "NOT_RUN")
                for maps in receipt["planned_rank_maps"].values():
                    ranks = [tuple(rank) for group in maps for rank in group]
                    self.assertEqual(len(ranks), 16)
                    self.assertEqual(set(ranks), {(n, g) for n in range(2) for g in range(8)})

    def test_cross_node_groups_and_no_local_fallback(self):
        ref = spec("M2F-1")
        for name, role, key in (
            ("M2F-4", "rollout", "engine_rank_map"),
            ("M2F-5", "actor", "stage_rank_map"),
        ):
            c = spec(name)
            for group in c[role][key]:
                self.assertEqual([sum(n == i for n, _ in group) for i in range(2)], [4, 4])
            c[role][key] = ref[role][key]
            with self.assertRaisesRegex(ValueError, "rank map"):
                check(c)

    def test_site_requires_two_distinct_nodes(self):
        c = spec("M2F-1")
        c["hardware"].update(architecture="gfx942", model="MI308X")
        c["model"]["checkpoint_dir"] = "/models/DSV4"
        c["dataset"].update(train_path="/data/train.parquet", val_path="/data/val.parquet")
        c["site"].update(
            node_ips=["10.0.0.1", "10.0.0.2"],
            network_interface="ib0",
            shared_work_dir="/shared/m2f",
            rdma=True,
        )
        self.assertEqual(check(c, require_site=True)["allocated_nodes"], 2)
        c["site"]["node_ips"].append("10.0.0.3")
        with self.assertRaisesRegex(ValueError, "2 distinct"):
            check(c, require_site=True)

    def test_bad_capacity_proxy_and_priority_are_rejected(self):
        c = spec("M2F-1")
        c["model"]["original_layers"] = 4
        with self.assertRaises(ValueError):
            check(c)
        c = spec("M2F-3")
        c["priority"] = "OPTIONAL"
        with self.assertRaises(ValueError):
            check(c)


if __name__ == "__main__":
    unittest.main()
