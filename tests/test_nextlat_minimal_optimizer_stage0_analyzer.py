from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts/slurm/analyze-nextlat-optimizer-p1-stage0.py"
CONFIGS = (
    ("A0", "fused_adamw", "fused_adamw", 0.2),
    ("A1", "fused_adamw", "fused_adamw", 0.1),
    ("M0", "muon", "muon", 0.3),
    ("M1", "muon", "muon", 0.2),
    ("L0", "lion", "lion", 0.25),
    ("L1", "lion", "lion", 0.15),
    ("R0", "radam", "radam", 0.12),
    ("R1", "radam", "radam", 0.14),
)
EXPECTED_STATE = {
    "fused_adamw": 31_000_159,
    "muon": 15_550_020,
    "lion": 15_500_052,
    "radam": 31_000_159,
}


def load_module():
    spec = importlib.util.spec_from_file_location(
        "nextlat_minimal_analyzer_test", ANALYZER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sealed_root(tmp_path: Path) -> Path:
    data = (
        tmp_path
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    data.mkdir(parents=True)
    lines = [json.dumps({"instance_id": index}) + "\n" for index in range(40)]
    (data / "dataset_config.json").write_text("{}\n")
    (data / "train.jsonl").write_text("".join(lines))
    (data / "train_probe.jsonl").write_text("".join(lines[:32]))
    for directory in (
        "configs",
        "status/runs",
        "status/cuda-preflight",
        "results/runs",
    ):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    fields = (
        "run_id",
        "config_id",
        "family",
        "optimizer_kind",
        "seed",
        "learning_rate",
        "beta1",
        "beta2",
        "weight_decay",
        "ns_steps",
        "source",
        "manifest",
        "grid_order",
    )
    tasks = []
    for order, (config_id, family, kind, loss) in enumerate(CONFIGS):
        (tmp_path / f"status/cuda-preflight/{config_id}.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "device": "cuda",
                    "all_state_on_device": True,
                    "all_state_finite": True,
                    "state_roundtrip": "passed",
                    "source_sha256": config_id.lower() * 32,
                }
            )
        )
        for seed in (601, 607):
            run_id = f"s0-{config_id.lower()}-zero-seed{seed}"
            tasks.append(
                {
                    "run_id": run_id,
                    "config_id": config_id,
                    "family": family,
                    "optimizer_kind": kind,
                    "seed": seed,
                    "learning_rate": 0.001,
                    "beta1": 0.9,
                    "beta2": 0.98,
                    "weight_decay": 0.03,
                    "ns_steps": 0,
                    "source": f"{config_id}.py",
                    "manifest": f"seed{seed}.json",
                    "grid_order": order,
                }
            )
            (tmp_path / f"status/runs/{run_id}.exit-code").write_text("0\n")
            (tmp_path / f"results/runs/{run_id}.official.json").write_text(
                json.dumps(
                    {
                        "seeds": [
                            {
                                "seed": seed,
                                "optimizer_state_elements_after_first_step": EXPECTED_STATE[
                                    kind
                                ],
                                "training_seconds": 60.0,
                                "completed_training_steps": 500 - order,
                                "final_train_loss": loss,
                                "evaluation": {"train_probe": {"example_count": 32}},
                            }
                        ],
                        "structured_metrics": [
                            {"type": "train", "step": 1, "loss": 1.0},
                            {"type": "train", "step": 100, "loss": loss},
                            {
                                "type": "evaluation",
                                "split": "train_probe",
                                "loss": 2.0,
                            },
                        ],
                    }
                )
            )
    with (tmp_path / "configs/stage0-tasks.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(tasks)
    return tmp_path


def test_sealed_stage0_analyzer_uses_train_fit_only(sealed_root: Path) -> None:
    analyzer = load_module()
    result = analyzer.analyze(sealed_root)
    assert result["data_policy"]["status"] == "sealed-train-only"
    assert result["data_policy"]["evaluation_outcomes_used"] is False
    assert [row["config_id"] for row in result["safe_representatives"]] == [
        "A1",
        "M1",
        "L1",
        "R0",
    ]


def test_stage0_analyzer_rejects_any_id_or_ood_runtime_file(sealed_root: Path) -> None:
    analyzer = load_module()
    data = (
        sealed_root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    (data / "test.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="not train-only"):
        analyzer.analyze(sealed_root)
