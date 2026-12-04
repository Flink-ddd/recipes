# SPDX-License-Identifier: MIT
"""CPU-only regression checks for the AMD DSV4 handoff entry point."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "models/deepseek-v4/rocm/full-43l-no-dp"
SCRIPT = BOOK / "amd_preflight.sh"
CASES = (
    "M2-1",
    "M2-2",
    "M2-3",
    "M4-1",
    "M4-2",
    "M4-3",
    "M4-4",
    "M4-5",
    "M2F-1",
    "M2F-2",
    "M2F-3",
    "M2F-4",
    "M2F-5",
)


def invoke(work, profile, *, strict=False, arch="gfx942"):
    env = dict(os.environ)
    env.update(WORK=str(work), PROFILE=profile, GPU_ARCH=arch)
    return subprocess.run(
        ["bash", str(SCRIPT)] + (["--check-site"] if strict else []),
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestAMDRecipeHandoff(unittest.TestCase):
    def test_all_candidates_are_cpu_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for profile in CASES:
                with self.subTest(profile=profile):
                    lower = profile.lower()
                    shutil.copyfile(
                        BOOK / "topology-matrix/configs" / f"{lower}.json", work / f"{lower}.json"
                    )
                    proc = invoke(work, profile)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    report = json.loads((work / f"{lower}-cpu-contract.json").read_text())
                    image = json.loads((work / f"{lower}-docker-plan.json").read_text())
                    self.assertEqual(report["candidate"], profile)
                    self.assertEqual(report["topology_cpu_check"], "PASS")
                    self.assertEqual(report["gpu_bitwise_validation"], "NOT_RUN")
                    self.assertFalse(report["actual_gpu_execution_allowed"])
                    self.assertEqual(image["status"], "DRY_RUN")

    def test_site_check_requires_edited_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            candidate = work / "m4-3.json"
            shutil.copyfile(BOOK / "topology-matrix/configs/m4-3.json", candidate)
            fail = invoke(work, "M4-3", strict=True)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("hardware.architecture", fail.stderr)

            spec = json.loads(candidate.read_text())
            spec["hardware"]["architecture"] = "gfx942"
            spec["hardware"]["model"] = "MI300X"
            spec["model"]["checkpoint_dir"] = "/models/DeepSeek-V4-Flash"
            spec["dataset"]["train_path"] = "/data/dapo-train.parquet"
            spec["dataset"]["val_path"] = "/data/dapo-val.parquet"
            spec["site"]["node_ips"] = [f"10.7.0.{i}" for i in range(1, 5)]
            spec["site"]["network_interface"] = "ib0"
            spec["site"]["shared_work_dir"] = str(work)
            spec["site"]["rdma"] = False
            candidate.write_text(json.dumps(spec))
            ok = invoke(work, "M4-3", strict=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)

    def test_missing_config_and_unsupported_arch_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            self.assertNotEqual(invoke(work, "M4-3").returncode, 0)
            self.assertNotEqual(invoke(work, "M4-3", arch="gfx999").returncode, 0)

    def test_docs_refer_to_same_handoff_and_dont_claim_gpu_pass(self):
        overview = (BOOK.parent / "README.md").read_text()
        full = (BOOK / "README.md").read_text()
        runbook = (BOOK / "AMD-RUNBOOK.md").read_text()
        self.assertIn("AMD-RUNBOOK.md", overview)
        self.assertIn("AMD-RUNBOOK.md", full)
        self.assertIn("amd_preflight.sh", runbook)
        self.assertIn("GPU acceptance: NOT RUN", SCRIPT.read_text())
        self.assertIn("M4-3", runbook)
        self.assertIn("ACTOR", runbook.upper())
        self.assertIn("verl", runbook.lower())


if __name__ == "__main__":
    unittest.main()
