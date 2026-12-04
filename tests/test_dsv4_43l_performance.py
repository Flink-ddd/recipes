# SPDX-License-Identifier: MIT
"""CPU-only tests for the full-43L GPU-receipt performance aggregator."""

import hashlib
import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "models/deepseek-v4/rocm/full-43l-no-dp/aggregate_performance.py"
TOOLS = runpy.run_path(str(MODULE))
aggregate = TOOLS["run"]
collect = TOOLS["collect"]


def fixture(directory, *, group="M4-1"):
    verifier = directory / "verifier.json"
    verifier.write_text('{"status":"PASS","test_fixture":true}')
    ep, tp, pp, instances = TOOLS["LAYOUTS"][group]
    nodes = 2 if group.startswith("M2F-") else 4
    return {
        "group": group,
        "matrix_schema_version": 4,
        "status": "PASS",
        "gpu_count": nodes * 8,
        "actor_tp_pp_ep": [1, nodes, ep],
        "rollout_tp_pp_ep": [tp, pp, 1],
        "rollout_engines": instances,
        "actual_rank_maps": TOOLS["expected_rank_maps"](group),
        "communicator_membership_verified": True,
        "hardware": "UNIT_TEST_ONLY",
        "numerical": {
            "effective_updates": 3,
            "mismatches": 0,
            "compared_tokens": 1000,
            "fresh_fixed_audit": True,
            "all_engines_verified": True,
            "cross_config": {
                "reference_group": "M2F-1" if nodes == 2 else "M4-1",
                "reference_manifest_sha256": "e" * 64,
                "actor_compared_tokens": 100,
                "actor_mismatches": 0,
                "rollout_compared_tokens": 100,
                "rollout_mismatches": 0,
            },
        },
        "evidence": {
            "model_sha256": "a" * 64,
            "dataset_sha256": "b" * 64,
            "image_digest": "sha256:" + "c" * 64,
            "recipe_commit": "d" * 40,
            "independent_verifier_file": str(verifier),
            "independent_verifier_sha256": hashlib.sha256(verifier.read_bytes()).hexdigest(),
        },
        "benchmark": {
            "status": "PASS",
            "warmup_steps": 5,
            "measured_steps": 20,
            "logical_output_tokens": 4000,
            "measured_wall_seconds": 100.0,
            "peak_hbm_gib": 105.5,
            "end_to_end_seconds_total": 100.0,
            "rollout_seconds_total": 50.0,
            "actor_logprob_seconds_total": 10.0,
            "actor_train_seconds_total": 30.0,
            "sync_seconds_total": 5.0,
            "rccl_seconds_total": 2.0,
        },
    }


class TestFullModelGPUReceiptAggregator(unittest.TestCase):
    def test_no_receipts_do_not_invent_results(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            rows = aggregate(directory / "missing", directory / "out")
            self.assertEqual([row["status"] for row in rows], ["NOT_RUN"] * 5)
            self.assertTrue(all(row["logical_output_tokens_per_second"] == "N/A" for row in rows))
            self.assertIn("N/A", (directory / "out/matrix.md").read_text())

    def test_provenance_checked_fixture_computes_throughput(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            input_dir = directory / "receipts"
            input_dir.mkdir()
            for group in TOOLS["NAMES"]:
                input_dir.joinpath(group.lower() + ".json").write_text(
                    json.dumps(fixture(directory, group=group))
                )
            rows = aggregate(input_dir, directory / "out")
            self.assertEqual([r["status"] for r in rows], ["PASS"] * 5)
            self.assertTrue(all(r["logical_output_tokens_per_second"] == 40.0 for r in rows))
            self.assertEqual(rows[1]["rollout_engines"], 8)
            self.assertEqual(rows[2]["actor_tp_pp_ep"], "1/4/4")
            self.assertEqual(rows[0]["actor_train_seconds_per_step"], 1.5)
            self.assertEqual(rows[0]["peak_hbm_gib"], 105.5)

    def test_two_node_report_is_separate_and_optional_cases_can_be_missing(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            for group in TOOLS["TWO_NODE_NAMES"][:3]:
                path = directory / (group.lower() + ".json")
                path.write_text(json.dumps(fixture(directory, group=group)))
            rows = aggregate(directory, directory / "out", matrix="m2f")
            self.assertEqual([r["status"] for r in rows], ["PASS"] * 3 + ["NOT_RUN"] * 2)
            self.assertTrue(all(r["actor_gpus"] == 16 for r in rows))
            self.assertIn("Required delivery: PASS", (directory / "out/matrix.md").read_text())
            self.assertTrue(all(r["status"] == "NOT_RUN" for r in aggregate(directory, directory / "m4")))

    def test_two_node_wrong_reference_or_local_fallback_is_rejected(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            path = directory / "m2f-4.json"
            value = fixture(directory, group="M2F-4")
            value["actual_rank_maps"] = TOOLS["expected_rank_maps"]("M2F-1")
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "actual rank maps"):
                collect(path, "M2F-4")
            value = fixture(directory, group="M2F-4")
            value["numerical"]["cross_config"]["reference_group"] = "M4-1"
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "missing M2F-1 reference"):
                collect(path, "M2F-4")

    def test_wrong_engine_count_or_bitwise_failure_rejected(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            value = fixture(directory)
            value["rollout_engines"] = 1
            file = directory / "m4-1.json"
            file.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "engine count"):
                collect(file, "M4-1")
            value = fixture(directory)
            value["numerical"]["mismatches"] = 1
            file.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "mismatches"):
                collect(file, "M4-1")

    def test_cross_node_local_fallback_rejected(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            for group in ("M4-4", "M4-5"):
                value = fixture(directory, group=group)
                value["actual_rank_maps"] = TOOLS["expected_rank_maps"]("M4-1")
                file = directory / (group.lower() + ".json")
                file.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, "actual rank maps"):
                    collect(file, group)

    def test_cross_config_mismatch_rejected(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            value = fixture(directory, group="M4-2")
            value["numerical"]["cross_config"]["actor_mismatches"] = 1
            file = directory / "m4-2.json"
            file.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "cross-config actor mismatches"):
                collect(file, "M4-2")

    def test_steady_state_and_evidence_are_required(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            value = fixture(directory)
            file = directory / "m4-1.json"
            value["benchmark"]["measured_steps"] = 1
            file.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "twenty measured"):
                collect(file, "M4-1")
            value = fixture(directory)
            value["evidence"]["independent_verifier_sha256"] = "0" * 64
            file.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "verifier digest"):
                collect(file, "M4-1")

    def test_fail_and_blocked_never_publish_throughput(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            value = fixture(directory)
            value["status"] = "BLOCKED"
            value["reason"] = "GPU memory unavailable"
            file = directory / "m4-1.json"
            file.write_text(json.dumps(value))
            row = collect(file, "M4-1")
            self.assertEqual(row["status"], "BLOCKED")
            self.assertEqual(row["logical_output_tokens_per_second"], "N/A")
            self.assertEqual(row["reason"], "GPU memory unavailable")


if __name__ == "__main__":
    unittest.main()
