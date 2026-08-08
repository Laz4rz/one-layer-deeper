from __future__ import annotations

import ast
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark.validation import lint_submission_source

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/nextlat-extended"
SCRIPT_DIR = ROOT / "scripts/slurm"
GENERATOR = SCRIPT_DIR / "generate-nextlat-optimizer-p1-e1.py"
IMPLEMENTATIONS = SCRIPT_DIR / "nextlat-optimizer-p1-implementations.pyfrag"
VALIDATOR = SCRIPT_DIR / "validate-nextlat-optimizer-p1-contracts.py"
CONFIG = SCRIPT_DIR / "configs/nextlat-optimizer-p1-e1.json"
SBATCH = SCRIPT_DIR / "nextlat-optimizer-p1-stage0.sbatch"
SUBMIT = SCRIPT_DIR / "submit-nextlat-optimizer-p1-stage0.sh"
WORKER = SCRIPT_DIR / "run-nextlat-optimizer-p1-worker.sh"
BASE = FIXTURES / "base.py"
OFFICIAL = ROOT
MANIFEST = OFFICIAL / "benchmark/manifests/h100_easy_e1.json"
EXPECTED_CONFIG_IDS = ("A0", "A1", "M0", "M1", "L0", "L1", "R0", "R1")
EXPECTED_STATE = {
    "A0": 31_000_159,
    "M0": 15_550_020,
    "L0": 15_500_052,
    "R0": 31_000_159,
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("nextlat-minimal-optimizer-stage0")
    generator = load_module(GENERATOR, "nextlat_minimal_optimizer_generator_test")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            base_source=str(BASE),
            implementations=str(IMPLEMENTATIONS),
            base_manifest=str(MANIFEST),
        )
    )
    return root


def test_generates_exact_standalone_two_seed_lr_grid(generated: Path) -> None:
    with (generated / "configs/stage0-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 16
    assert len({task["run_id"] for task in tasks}) == 16
    assert [task["config_id"] for task in tasks[:8]] == list(EXPECTED_CONFIG_IDS)
    assert [task["config_id"] for task in tasks[8:]] == list(
        reversed(EXPECTED_CONFIG_IDS)
    )
    assert {int(task["seed"]) for task in tasks} == {601, 607}
    assert all(
        sum(task["config_id"] == config_id for task in tasks) == 2
        for config_id in EXPECTED_CONFIG_IDS
    )
    sources = {task["config_id"]: generated / task["source"] for task in tasks}
    assert len(sources) == 8
    for config_id, source in sources.items():
        text = source.read_text()
        ast.parse(text)
        lint_submission_source(source)
        assert len(text.encode()) <= 256 * 1024
        assert "DECODER_KL_WEIGHT = 0.0" in text
        assert 'LR_SCHEDULE = "constant"' in text
        assert f'OPTIMIZER_VARIANT = "{config_id}"' in text
        assert "build_advanced_optimizer" in text
        assert "google/automl/blob/6a54c874" in text
    graph = json.loads((generated / "configs/stage0-graph.json").read_text())
    assert graph["status"] == "prepared-not-launched"
    assert graph["standalone_source_count"] == 8
    assert graph["task_count"] == 16
    assert graph["gpu_count"] == 8
    assert graph["automatic_successor_stages"] is False
    assert graph["hosted_submission"] is False


@pytest.mark.parametrize(
    ("config_id", "kind"),
    (("A0", "fused_adamw"), ("M0", "muon"), ("L0", "lion"), ("R0", "radam")),
)
def test_isolated_official_post_step_device_and_state_roundtrip(
    generated: Path,
    tmp_path: Path,
    config_id: str,
    kind: str,
) -> None:
    with (generated / "configs/stage0-tasks.tsv").open(newline="") as handle:
        task = next(
            item
            for item in csv.DictReader(handle, delimiter="\t")
            if item["config_id"] == config_id
        )
    output = tmp_path / f"{config_id}.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(OFFICIAL)
    completed = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "check-source",
            "--source",
            str(generated / task["source"]),
            "--expected-config",
            config_id,
            "--expected-kind",
            kind,
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(output.read_text())
    assert result["status"] == "passed"
    assert result["device"] == "cpu"
    assert result["initial_official_state_elements"] == 0
    assert result["initial_recursive_state_elements"] == 0
    assert result["post_step_official_state_elements"] == EXPECTED_STATE[config_id]
    assert result["post_step_recursive_state_elements"] == EXPECTED_STATE[config_id]
    assert result["state_roundtrip"] == "passed"
    assert result["all_state_on_device"] is True
    assert result["all_state_finite"] is True
    if kind == "muon":
        assert [
            (group["parameter_count"], group["parameter_elements"])
            for group in result["parameter_groups"]
        ] == [(27, 15_450_112), (28, 49_940)]
        assert result["cuda_wiring"] == {
            "fallback_capturable": True,
            "fallback_fused": True,
        }
    elif kind == "fused_adamw":
        assert result["cuda_wiring"] == {"capturable": True, "fused": True}
    elif kind == "radam":
        assert result["cuda_wiring"] == {
            "capturable": True,
            "foreach": True,
            "decoupled_weight_decay": True,
        }
    else:
        assert result["cuda_wiring"] == {"capturable_not_applicable": True}


def test_generator_and_launcher_fail_closed(generated: Path, tmp_path: Path) -> None:
    generator = load_module(
        GENERATOR, "nextlat_minimal_optimizer_generator_failure_test"
    )
    spec = json.loads(CONFIG.read_text())
    spec["stage0_configurations"].pop()
    bad_spec = tmp_path / "bad.json"
    bad_spec.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="IDs/order changed"):
        generator.load_and_validate_spec(bad_spec)

    sbatch = SBATCH.read_text()
    submit = SUBMIT.read_text()
    worker = WORKER.read_text()
    assert "#SBATCH --gres=gpu:h100:8" in sbatch
    assert "#SBATCH --no-requeue" in sbatch
    assert "#SBATCH --time=00:20:00" in sbatch
    assert "exactly eight visible CUDA GPUs" in sbatch
    assert "--device cuda" in sbatch
    assert sbatch.index("--device cuda") < sbatch.index(
        "run-nextlat-optimizer-p1-worker.sh"
    )
    assert "CUDA optimizer preflight failed; no timed training was started" in sbatch
    assert "automatic replay/requeue is forbidden" in sbatch
    assert "materialize-stage1" not in sbatch
    assert 'submit_stage0="${SUBMIT_STAGE0:-0}"' in submit
    assert "CONFIRM_STAGE0=submit-16-runs-on-8-h100s" in submit
    assert "sbatch --parsable --no-requeue" in submit
    assert "Prepared and CPU-validated 16-run Stage 0; no Slurm job submitted" in submit
    assert "optimizer_state_elements_after_first_step" in worker
    assert "expected exactly one RESULT_JSON line" in worker


def test_full_cpu_preflight_covers_every_generated_source(
    generated: Path, tmp_path: Path
) -> None:
    output = tmp_path / "all-contracts.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(OFFICIAL)
    completed = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "check-run-root",
            "--run-root",
            str(generated),
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=360,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(output.read_text())
    assert result["status"] == "passed"
    assert result["launch_eligible"] is True
    assert result["required_configuration_count"] == 8
    assert result["passed_configuration_count"] == 8
    assert result["failed_configuration_count"] == 0
    assert result["isolation"] == "one fresh Python process per standalone source"
