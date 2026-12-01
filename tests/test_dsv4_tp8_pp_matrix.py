# SPDX-License-Identifier: MIT
"""CPU-only contracts for proposed DSV4 full-model multi-node profiles."""

import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix"
check = runpy.run_path(str(BOOK / "check.py"))["validate"]


def spec(name):
    return json.loads((BOOK / "configs" / f"{name.lower()}.json").read_text())


class TestDSV4FullModelTopology(unittest.TestCase):
    def test_four_node_performance_matrix_uses_all_32_gpus(self):
        for name, ep, tp, pp, engines, split in (
            ("M4-1", 8, 8, 1, 4, [43]),
            ("M4-2", 8, 4, 1, 8, [43]),
            ("M4-3", 4, 8, 1, 4, [43]),
            ("M4-4", 8, 8, 1, 4, [43]),
            ("M4-5", 8, 8, 1, 4, [43]),
        ):
            with self.subTest(name=name):
                c = spec(name)
                receipt = check(c)
                self.assertEqual(c["schema_version"], 4)
                self.assertEqual(c["actor"]["ep"], ep)
                self.assertEqual(c["actor"]["pp"], 4)
                self.assertEqual(c["actor"]["dense_dp"], 8)
                self.assertEqual(c["actor"]["expert_dp"], 8 // ep)
                self.assertEqual(c["rollout"]["instances"], engines)
                self.assertEqual(c["rollout"]["layer_split"], split)
                self.assertEqual(receipt["topology_cpu_check"], "PASS")
                self.assertEqual(receipt["gpu_bitwise_validation"], "NOT_RUN")
                self.assertFalse(receipt["actual_gpu_execution_allowed"])
                self.assertEqual(receipt["actor_phase_active_gpus"], 32)
                self.assertEqual(receipt["rollout_phase_active_gpus"], 32)
                self.assertEqual(receipt["actor_ep"], ep)
                self.assertEqual(receipt["rollout_engines"], engines)
                self.assertEqual(receipt["rollout_tp"], tp)
                self.assertEqual(receipt["rollout_pp"], pp)
                self.assertEqual(receipt["performance"]["status"], "NOT_RUN")

    def test_cross_node_groups_and_no_local_fallback(self):
        ref = spec("M4-1")
        tp = spec("M4-4")
        ep = spec("M4-5")
        self.assertEqual(tp["actor"]["stage_rank_map"], ref["actor"]["stage_rank_map"])
        self.assertEqual(ep["rollout"]["engine_rank_map"], ref["rollout"]["engine_rank_map"])
        for groups in (tp["rollout"]["engine_rank_map"], ep["actor"]["stage_rank_map"]):
            self.assertEqual(len({tuple(rank) for group in groups for rank in group}), 32)
            for group in groups:
                self.assertEqual(len(group), 8)
                self.assertEqual(len({node for node, gpu in group}), 2)
                self.assertEqual(sum(node == group[0][0] for node, gpu in group), 4)
        tp["rollout"]["engine_rank_map"] = ref["rollout"]["engine_rank_map"]
        with self.assertRaisesRegex(ValueError, "Rollout engine rank map"):
            check(tp)
        ep["actor"]["stage_rank_map"] = ref["actor"]["stage_rank_map"]
        with self.assertRaisesRegex(ValueError, "Actor stage rank map"):
            check(ep)

    def test_two_node_diagnostic_cases_remain_available(self):
        for name, pp, actor_count, rollout_count in (
            ("M2-1", 1, 2, 8),
            ("M2-2", 2, 2, 16),
            ("M2-3", 2, 4, 16),
        ):
            with self.subTest(name=name):
                report = check(spec(name))
                self.assertEqual(report["topology_cpu_check"], "PASS")
                self.assertFalse(report["actual_gpu_execution_allowed"])
                self.assertEqual(report["rollout_pp"], pp)
                self.assertEqual(report["actor_phase_active_gpus"], actor_count)
                self.assertEqual(report["rollout_phase_active_gpus"], rollout_count)

    def test_invalid_actor_rollout_ranks_and_replica_count_fail(self):
        changes = [
            ("M4-1", "actor", "ep", 1),
            ("M4-2", "actor", "dense_dp", 1),
            ("M4-3", "actor", "tp", 2),
            ("M4-3", "rollout", "instances", 2),
            ("M4-2", "rollout", "pp", 2),
            ("M4-1", "rollout", "tp", 4),
        ]
        for name, role, field, value in changes:
            with self.subTest(name=name, role=role, field=field):
                candidate = spec(name)
                candidate[role][field] = value
                with self.assertRaises(ValueError):
                    check(candidate)

    def test_no_fake_acceptance_or_invalid_performance_contract(self):
        bad = spec("M4-3")
        bad["scope"] = "PASS"
        with self.assertRaises(ValueError):
            check(bad)

        bad = spec("M4-3")
        bad["benchmark"]["status"] = "PASS"
        with self.assertRaises(ValueError):
            check(bad)

        bad = spec("M4-2")
        bad["benchmark"]["measured_steps"] = 1
        with self.assertRaises(ValueError):
            check(bad)

        bad = spec("M4-1")
        bad["strategy"]["one_rollout_instance"] = True
        with self.assertRaises(ValueError):
            check(bad)

    def test_bad_layer_ownership_and_gpu_mapping_fail(self):
        c = spec("M4-4")
        c["rollout"]["layer_split"] = [21, 22]
        with self.assertRaises(ValueError):
            check(c)
        c = spec("M4-1")
        c["rollout"]["physical_assignments"][2]["gpus"] = [0, 1]
        with self.assertRaises(ValueError):
            check(c)

    def test_actual_site_values_required_for_deployment(self):
        c = spec("M4-3")
        with self.assertRaises(ValueError):
            check(c, require_site=True)
        c["hardware"]["architecture"] = "gfx942"
        c["hardware"]["model"] = "MI300X"
        c["model"]["checkpoint_dir"] = "/models/DeepSeek-V4-Flash"
        c["dataset"]["train_path"] = "/data/train.parquet"
        c["dataset"]["val_path"] = "/data/val.parquet"
        c["site"]["node_ips"] = [f"10.0.0.{x}" for x in range(1, 5)]
        c["site"]["network_interface"] = "ib0"
        c["site"]["shared_work_dir"] = "/shared/dsv4"
        c["site"]["rdma"] = True
        self.assertEqual(check(c, require_site=True)["topology_cpu_check"], "PASS")


if __name__ == "__main__":
    unittest.main()
