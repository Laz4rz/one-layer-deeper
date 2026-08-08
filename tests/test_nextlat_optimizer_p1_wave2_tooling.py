from __future__ import annotations

import ast
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark.validation import lint_submission_source

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/nextlat-extended"
SCRIPT_DIR = ROOT / "scripts/slurm"
GENERATOR = SCRIPT_DIR / "generate-nextlat-optimizer-p1-wave2-stage0.py"
VALIDATOR = SCRIPT_DIR / "validate-nextlat-optimizer-p1-wave2-contracts.py"
IMPLEMENTATIONS = SCRIPT_DIR / "nextlat-optimizer-p1-wave2-implementations.pyfrag"
CONFIG = SCRIPT_DIR / "configs/nextlat-optimizer-p1-wave2-stage0.json"
SBATCH = SCRIPT_DIR / "nextlat-optimizer-p1-wave2-stage0.sbatch"
SUBMIT = SCRIPT_DIR / "submit-nextlat-optimizer-p1-wave2-stage0.sh"
ANALYZER = SCRIPT_DIR / "analyze-nextlat-optimizer-p1-wave2-stage0.py"
BASE = FIXTURES / "base.py"
OFFICIAL = ROOT
MANIFEST = OFFICIAL / "benchmark/manifests/h100_easy_e1.json"
SOURCE_DATA = FIXTURES / "data"
EXPECTED_IDS = (
    "B0",
    "E0",
    "E1",
    "E2",
    "S0",
    "S1",
    "S2",
    "P0",
    "P1",
    "F0",
    "F1",
    "N0",
    "N1",
    "U0",
    "U1",
    "U2",
)
EXPECTED_STATES = {
    "B0": (31_000_159, 31_000_159),
    "E0": (46_500_156, 46_500_156),
    "S0": (31_000_104, 31_000_104),
    "P0": (31_000_104, 46_107_752),
    "F0": (82_108, 82_108),
    "N0": (31_000_214, 31_000_214),
    "U0": (15_550_020, 15_550_020),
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
    root = tmp_path_factory.mktemp("nextlat-optimizer-wave2")
    runtime = (
        root / "evaluator/data/generated/"
        "squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    runtime.mkdir(parents=True)
    shutil.copy2(SOURCE_DATA / "dataset_config.json", runtime)
    shutil.copy2(SOURCE_DATA / "train.jsonl", runtime)
    lines = (SOURCE_DATA / "train.jsonl").read_bytes().splitlines(keepends=True)
    (runtime / "train_probe.jsonl").write_bytes(b"".join(lines[:32]))
    generator = load_module(GENERATOR, "nextlat_optimizer_wave2_generator_test")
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


def test_exact_train_only_two_seed_grid_and_standalone_sources(generated: Path) -> None:
    with (generated / "configs/stage0-wave2-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 32
    assert [task["config_id"] for task in tasks[:16]] == list(EXPECTED_IDS)
    assert [task["config_id"] for task in tasks[16:]] == list(reversed(EXPECTED_IDS))
    assert {int(task["seed"]) for task in tasks} == {733, 739}
    sources = {task["config_id"]: generated / task["source"] for task in tasks}
    assert len(sources) == 16
    for config_id, source in sources.items():
        text = source.read_text()
        ast.parse(text)
        lint_submission_source(source)
        assert len(text.encode()) <= 256 * 1024
        assert "DECODER_KL_WEIGHT = 0.0" in text
        assert f'OPTIMIZER_VARIANT = "{config_id}"' in text
        assert "c3d73c09f1287e5c33b95189bb0aa7de0a5a7667" in text
        assert "70785b53e778d0e872c0bbb75ff4ee54ee10c291" in text
        assert "a1e553530fde97d0e6b307d7c82ac6d38b072340" in text
        assert "7269437d655783a26cba32aa88195b741ff496aa" in text
    graph = json.loads((generated / "configs/stage0-wave2-graph.json").read_text())
    assert graph["train_only"] is True
    assert graph["task_count"] == 32
    assert graph["standalone_source_count"] == 16
    assert graph["waves"] == 4
    assert graph["automatic_successor_stages"] is False


@pytest.mark.parametrize(
    ("config_id", "kind"),
    (
        ("B0", "fused_adamw"),
        ("E0", "ademamix"),
        ("S0", "schedule_free_adamw"),
        ("P0", "bounded_soap"),
        ("F0", "device_safe_adafactor"),
        ("N0", "capturable_nadam"),
        ("U0", "native_muon"),
    ),
)
def test_each_family_cpu_step_exhaustive_state_and_roundtrip(
    generated: Path,
    tmp_path: Path,
    config_id: str,
    kind: str,
) -> None:
    with (generated / "configs/stage0-wave2-tasks.tsv").open(newline="") as handle:
        task = next(
            task
            for task in csv.DictReader(handle, delimiter="\t")
            if task["config_id"] == config_id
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
    assert (
        result["post_step_official_state_elements"],
        result["post_step_recursive_state_elements"],
    ) == EXPECTED_STATES[config_id]
    assert result["state_roundtrip"] == "passed"
    assert result["all_state_on_device"] is True
    assert result["all_state_finite"] is True
    if kind == "schedule_free_adamw":
        assert result["schedule_free_lifecycle"]["status"] == "passed"
        assert result["cuda_wiring"] == {
            "external_scheduler": False,
            "foreach": True,
            "train_mode": True,
        }


def test_launcher_and_analysis_are_fail_closed_and_efficacy_free() -> None:
    sbatch = SBATCH.read_text()
    submit = SUBMIT.read_text()
    analyzer = ANALYZER.read_text()
    assert "#SBATCH --gres=gpu:h100:8" in sbatch
    assert "#SBATCH --no-requeue" in sbatch
    assert "16 CUDA source preflights required" in sbatch
    assert sbatch.index("--device cuda") < sbatch.index(
        "run-nextlat-optimizer-p1-wave2-worker.sh"
    )
    assert "CUDA source preflight failed; no timed training started" in sbatch
    assert "paired-efficacy.execution-state.txt" in sbatch
    assert "not-created:not-launched" in sbatch
    assert 'submit_stage0="${SUBMIT_STAGE0_WAVE2:-0}"' in submit
    assert "CONFIRM_STAGE0_WAVE2=submit-32-train-only-runs-on-8-h100s" in submit
    assert "dataset_config.json,train.jsonl,train_probe.jsonl" in submit
    assert 'official_score_used_for_selection": False' in analyzer
    assert 'minimum_update_ratio_each_seed": 0.60' in analyzer
    assert 'maximum_one_representative_per_family": True' in analyzer


def test_reference_bundle_has_complete_pinned_licenses_and_notices() -> None:
    import hashlib

    reference = SCRIPT_DIR / "reference/nextlat-optimizer-wave2"
    provenance = json.loads((reference / "provenance.json").read_text())
    assert provenance["schema_version"] == 1
    assert len(provenance["references"]) == 3
    assert {item["spdx"] for item in provenance["references"]} == {
        "MIT",
        "Apache-2.0",
    }
    for item in provenance["references"]:
        snapshot = reference / item["snapshot"]
        license_path = reference / item["license_file"]
        assert (
            hashlib.sha256(snapshot.read_bytes()).hexdigest()
            == item["repository_sha256"]
        )
        assert (
            hashlib.sha256(license_path.read_bytes()).hexdigest()
            == item["license_sha256"]
        )
        assert license_path.stat().st_size > 1_000
    for item in provenance["transitive_licenses"]:
        license_path = reference / item["license_file"]
        assert (
            hashlib.sha256(license_path.read_bytes()).hexdigest()
            == item["license_sha256"]
        )
        if item["notice_file"] is not None:
            notice = reference / item["notice_file"]
            assert (
                hashlib.sha256(notice.read_bytes()).hexdigest() == item["notice_sha256"]
            )
    notices = (reference / provenance["notices"]).read_text()
    for name in ("AdEMAMix", "Schedule-Free AdamW", "SOAP", "PyTorch", "GaLore"):
        assert name in notices
