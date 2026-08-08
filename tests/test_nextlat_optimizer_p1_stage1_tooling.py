from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark.validation import lint_submission_source

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/nextlat-extended"
SCRIPT_DIR = ROOT / "scripts/slurm"
GENERATOR = SCRIPT_DIR / "generate-nextlat-optimizer-p1-stage1.py"
ANALYZER = SCRIPT_DIR / "analyze-nextlat-optimizer-p1-stage1.py"
IMPLEMENTATIONS = SCRIPT_DIR / "nextlat-optimizer-p1-implementations.pyfrag"
VALIDATOR = SCRIPT_DIR / "validate-nextlat-optimizer-p1-contracts.py"
CONFIG = SCRIPT_DIR / "configs/nextlat-optimizer-p1-e1.json"
SBATCH = SCRIPT_DIR / "nextlat-optimizer-p1-stage1.sbatch"
SUBMIT = SCRIPT_DIR / "submit-nextlat-optimizer-p1-stage1.sh"
TELEMETRY = SCRIPT_DIR / "nextlat-optimizer-p1-stage1-telemetry.py"
BASE = FIXTURES / "base.py"
STAGE0_SUMMARY = FIXTURES / "minimal-stage0/analysis/stage0-operational-summary.json"
DATA = FIXTURES / "data"
OFFICIAL = ROOT
MANIFEST = OFFICIAL / "benchmark/manifests/h100_easy_e1.json"
CONFIG_IDS = ("A1", "M1", "L1", "R0")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("nextlat-optimizer-stage1")
    generator = load_module(GENERATOR, "nextlat_optimizer_stage1_generator_test")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            base_source=str(BASE),
            implementations=str(IMPLEMENTATIONS),
            base_manifest=str(MANIFEST),
            stage0_summary=str(STAGE0_SUMMARY),
            source_data_root=str(DATA),
        )
    )
    return root


def test_generates_exact_paired_graph_and_frozen_id_partition(generated: Path) -> None:
    with (generated / "configs/stage1-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 16
    assert len({task["run_id"] for task in tasks}) == 16
    assert {int(task["seed"]) for task in tasks} == {613, 617}
    assert {task["config_id"] for task in tasks} == set(CONFIG_IDS)
    assert {
        (task["config_id"], int(task["seed"]), task["variant"]) for task in tasks
    } == {
        (config_id, seed, variant)
        for config_id in CONFIG_IDS
        for seed in (613, 617)
        for variant in ("nextlat-full", "nextlat-zero")
    }
    sources = {generated / task["source"] for task in tasks}
    assert len(sources) == 8
    for source in sources:
        ast.parse(source.read_text())
        lint_submission_source(source)
        assert len(source.read_bytes()) <= 256 * 1024
        text = source.read_text()
        assert "LATENT_LOSS_WEIGHT = 0.0" in text
        assert 'AUXILIARY_SCHEDULE = "linear_1_250"' in text
        assert "return min(max(call / 250, 0.0), 1.0)" in text
        assert 'LR_SCHEDULE = "constant"' in text

    for config_id in CONFIG_IDS:
        full_task = next(
            task
            for task in tasks
            if task["config_id"] == config_id and task["variant"] == "nextlat-full"
        )
        zero_task = next(
            task
            for task in tasks
            if task["config_id"] == config_id and task["variant"] == "nextlat-zero"
        )
        full = (generated / full_task["source"]).read_text().splitlines()
        zero = (generated / zero_task["source"]).read_text().splitlines()
        differences = [
            (left, right)
            for left, right in zip(zero, full, strict=True)
            if left != right
        ]
        assert differences == [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]

    partition = json.loads(
        (generated / "configs/id-partition-attestation.json").read_text()
    )
    assert partition["status"] == "frozen"
    assert partition["outcomes_consulted"] is False
    assert partition["development_examples"] == 100
    assert partition["confirmation_examples"] == 50
    assert partition["development_per_time_steps"] == {"1": 34, "2": 33, "3": 33}
    assert partition["confirmation_per_time_steps"] == {"1": 16, "2": 17, "3": 17}
    assert partition["runtime_data_root_files"] == [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]
    assert sum(1 for _ in (generated / "data/development-id/test.jsonl").open()) == 100
    assert sum(1 for _ in (generated / "partitions/confirmation-id.jsonl").open()) == 50
    graph = json.loads((generated / "configs/stage1-graph.json").read_text())
    assert graph["task_count"] == 16
    assert graph["pair_count"] == 8
    assert graph["ood_access"] is False
    assert graph["confirmation_access"] is False
    assert graph["automatic_stage2_launch"] is False
    assert graph["hosted_submission"] is False


def component(step: int, fingerprint: str = "same") -> dict:
    return {
        "step": step,
        "diffusion_loss": 1.0,
        "latent_loss": 2.0,
        "decoder_kl_loss": 3.0,
        "normalized_latent_error_mean": 0.5,
        "decoder_total_variation_mean": 0.4,
        "target_reset_count": 1,
        "source_reset_count": 2,
        "time_mean": 0.3,
        "target_time_mean": 0.4,
        "stochastic_fingerprints": {"draw": fingerprint} if step == 1 else {},
    }


def paired_side(variant: str, fingerprint: str = "same") -> dict:
    configuration = {
        "ENDPOINT": "p1",
        "DECODER_KL_WEIGHT": 0.1 if variant == "nextlat-full" else 0.0,
    }
    return {
        "task": {
            "pair_id": "a1-seed613",
            "config_id": "A1",
            "family": "fused_adamw",
            "optimizer_kind": "fused_adamw",
            "seed": "613",
        },
        "model_state_elements": 15_500_052,
        "optimizer_state_elements": 31_000_159,
        "optimizer_contract": {"groups": 1},
        "task_configuration": configuration,
        "components": [component(step, fingerprint) for step in (1, 25, 50, 75, 100)],
        "steps_per_second": 9.0,
        "completed_steps": 500,
        "strict_development": {
            "loss": 2.7,
            "public_correct_examples": 2,
            "syntax_valid_rate": 0.9,
            "length_match_rate": 0.8,
            "support_invalid_count": 0,
        },
    }


def test_paired_analysis_fails_closed_on_common_draw_or_coverage_change() -> None:
    analyzer = load_module(ANALYZER, "nextlat_optimizer_stage1_analyzer_test")
    full = paired_side("nextlat-full")
    zero = paired_side("nextlat-zero")
    record = analyzer.paired_record(full, zero, 5)
    assert record["pair_contract_attestation"]["common_stochastic_draws"] is True
    assert record["tail_kl_target_ratio"] == 1.0

    mismatched = paired_side("nextlat-zero", fingerprint="different")
    with pytest.raises(ValueError, match="common stochastic draws differ"):
        analyzer.paired_record(full, mismatched, 5)

    truncated = paired_side("nextlat-zero")
    truncated["components"] = truncated["components"][:4]
    with pytest.raises(ValueError, match="insufficient common tail"):
        analyzer.paired_record(full, truncated, 5)


def test_launcher_prohibits_successors_and_telemetry_is_development_only() -> None:
    sbatch = SBATCH.read_text()
    submit = SUBMIT.read_text()
    telemetry = (
        TELEMETRY.read_text() + (SCRIPT_DIR / "nextlat_paired_telemetry.py").read_text()
    )
    assert "#SBATCH --gres=gpu:h100:8" in sbatch
    assert "#SBATCH --no-requeue" in sbatch
    assert "exactly eight visible CUDA GPUs" in sbatch
    assert (
        "CUDA paired-source preflight failed; no timed training was started" in sbatch
    )
    assert "analyze-nextlat-optimizer-p1-stage1.py" in sbatch
    assert "not-materialized:not-launched" in sbatch
    assert "sbatch --parsable --no-requeue" in submit
    assert "CONFIRM_STAGE1=submit-16-paired-runs-on-8-h100s" in submit
    assert "materialize-stage2" not in submit
    assert "hosted" in submit
    assert '"evaluation_splits": ("test",)' in telemetry
    assert '"confirmation_loaded": False' in telemetry
    assert '"ood_loaded": False' in telemetry
    assert VALIDATOR.is_file()
