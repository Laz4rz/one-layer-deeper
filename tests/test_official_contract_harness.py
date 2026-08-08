from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/validate-official-contract.py"
PIN = "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f"
EXPECTED = (
    "baseline_adamw",
    "diffusion_gidd",
    "diffusion_gidd_uniform",
    "diffusion_gidd_uniform_official",
    "dlms",
    "loopholing_dlms",
    "nextlat_dlms",
    "nextlat_dlms_p0",
    "recurrent_dlms",
    "recurrent_forward",
)


def load_harness():
    spec = importlib.util.spec_from_file_location("official_contract_harness", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OfficialContractHarnessTests(unittest.TestCase):
    def test_pin_and_exact_submission_set_are_explicit(self) -> None:
        harness = load_harness()
        self.assertEqual(harness.OFFICIAL_COMMIT, PIN)
        self.assertEqual(harness.EXPECTED_SUBMISSIONS, EXPECTED)
        self.assertEqual(harness.discover_submissions(ROOT), tuple(sorted(EXPECTED)))

    def test_target_selection_is_ordered_and_rejects_unknown_names(self) -> None:
        harness = load_harness()
        self.assertEqual(
            harness.selected_names(["recurrent_forward,baseline_adamw"]),
            ["baseline_adamw", "recurrent_forward"],
        )
        with self.assertRaisesRegex(ValueError, "unknown submission"):
            harness.selected_names(["not_a_submission"])

    def test_targeted_machine_summary_uses_pinned_archive(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--submission", "baseline_adamw", "--json"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        summary = json.loads(completed.stdout)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["official_commit"], PIN)
        self.assertEqual(summary["selected_names"], ["baseline_adamw"])
        result = summary["results"][0]
        self.assertTrue(result["ok"])
        self.assertEqual(result["trainable_tensors"], result["finite_gradient_tensors"])
        self.assertGreater(result["finite_nonzero_gradient_tensors"], 0)
        self.assertTrue(result["state_versions_unchanged"])
        self.assertIn(f"one-layer-deeper-official-{PIN}/benchmark", result["benchmark_path"])


if __name__ == "__main__":
    unittest.main()
