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
SCRIPTS = ROOT / "scripts/slurm"
GENERATOR = SCRIPTS / "generate-nextlat-optimizer-p1-wave2-stage1.py"
ANALYZER = SCRIPTS / "analyze-nextlat-optimizer-p1-wave2-stage1.py"
CONFIG = SCRIPTS / "configs/nextlat-optimizer-p1-wave2-stage1.json"
IMPLEMENTATIONS = SCRIPTS / "nextlat-optimizer-p1-wave2-implementations.pyfrag"
VALIDATOR = SCRIPTS / "validate-nextlat-optimizer-p1-wave2-stage1-contracts.py"
TELEMETRY = SCRIPTS / "nextlat-optimizer-p1-wave2-stage1-telemetry.py"
WORKER = SCRIPTS / "run-nextlat-optimizer-p1-wave2-stage1-worker.sh"
SBATCH = SCRIPTS / "nextlat-optimizer-p1-wave2-stage1.sbatch"
SUBMIT = SCRIPTS / "submit-nextlat-optimizer-p1-wave2-stage1.sh"
BASE = FIXTURES / "base.py"
WAVE2_SUMMARY = FIXTURES / "wave2-stage0/analysis/stage0-wave2-operational-summary.json"
WAVE1_SUMMARY = FIXTURES / "minimal-stage0/analysis/stage0-operational-summary.json"
FROZEN_ROOT = FIXTURES / "minimal-stage1"
FAILED_SOAP_ROOT = FIXTURES / "failed-soap"
OFFICIAL = ROOT
CONFIG_IDS = ("A1", "E0", "S2", "F1", "N1", "U1")
WEIGHTS = (0.01, 0.03, 0.1)
SEEDS = (757, 761)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("nextlat-optimizer-wave2-stage1")
    generator = load_module(GENERATOR, "nextlat_optimizer_wave2_stage1_generator_test")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            base_source=str(BASE),
            implementations=str(IMPLEMENTATIONS),
            base_manifest=str(FIXTURES / "h100_easy_e1.json"),
            wave2_summary=str(WAVE2_SUMMARY),
            wave1_summary=str(WAVE1_SUMMARY),
            frozen_development_root=str(FROZEN_ROOT / "data/development-id"),
            frozen_partition_attestation=str(
                FROZEN_ROOT / "configs/id-partition-attestation.json"
            ),
            failed_soap_campaign_root=str(FAILED_SOAP_ROOT),
        )
    )
    return root


def test_materializes_exact_72_run_graph_and_no_confirmation_or_ood(
    generated: Path,
) -> None:
    with (generated / "configs/stage1-wave2-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 72
    assert len({task["run_id"] for task in tasks}) == 72
    assert {
        (
            task["config_id"],
            float(task["kl_weight"]),
            int(task["seed"]),
            task["variant"],
        )
        for task in tasks
    } == {
        (config_id, weight, seed, variant)
        for config_id in CONFIG_IDS
        for weight in WEIGHTS
        for seed in SEEDS
        for variant in ("nextlat-full", "nextlat-zero")
    }
    assert len({task["cell_id"] for task in tasks}) == 18
    assert len({task["pair_id"] for task in tasks}) == 36
    sources = {generated / task["source"] for task in tasks}
    assert len(sources) == 36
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
        for weight in WEIGHTS:
            selected = [
                task
                for task in tasks
                if task["config_id"] == config_id and float(task["kl_weight"]) == weight
            ]
            full = (
                (
                    generated
                    / next(
                        task["source"]
                        for task in selected
                        if task["variant"] == "nextlat-full"
                    )
                )
                .read_text()
                .splitlines()
            )
            zero = (
                (
                    generated
                    / next(
                        task["source"]
                        for task in selected
                        if task["variant"] == "nextlat-zero"
                    )
                )
                .read_text()
                .splitlines()
            )
            differences = [
                (left, right)
                for left, right in zip(zero, full, strict=True)
                if left != right
            ]
            assert differences == [
                ("DECODER_KL_WEIGHT = 0.0", f"DECODER_KL_WEIGHT = {weight!r}")
            ]

    assert sorted(
        path.name for path in (generated / "data/development-id").iterdir()
    ) == ["dataset_config.json", "test.jsonl", "train.jsonl"]
    assert not (generated / "partitions").exists()
    assert all(task["config_id"] != "P1" for task in tasks)
    assert sum(1 for _ in (generated / "data/development-id/test.jsonl").open()) == 100
    exclusion = json.loads(
        (generated / "configs/soap-exclusion-attestation.json").read_text()
    )
    assert exclusion["status"] == "attested-operational-exclusion-only"
    assert exclusion["excluded_config_id"] == "P1"
    assert exclusion["source_campaign_execution_state"] == "failed:1"
    assert len(exclusion["failed_treatment_run_ids"]) == 6
    assert exclusion["matched_zero_controls_completed"] == 6
    assert exclusion["partial_run_metrics_accessed"] is False
    assert exclusion["partial_non_soap_results_analyzed"] is False
    assert exclusion["partial_efficacy_ranking_performed"] is False
    partition = json.loads(
        (generated / "configs/development-partition-attestation.json").read_text()
    )
    assert partition["confirmation_files_present"] == 0
    assert partition["ood_files_present"] == 0
    graph = json.loads((generated / "configs/stage1-wave2-graph.json").read_text())
    assert graph["task_count"] == 72
    assert graph["pair_count"] == 36
    assert graph["standalone_source_count"] == 36
    assert graph["confirmation_files_materialized"] == 0
    assert graph["ood_files_materialized"] == 0
    assert graph["automatic_successor_launch"] is False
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
    return {
        "task": {
            "pair_id": "e0-k001-seed757",
            "cell_id": "E0-k001",
            "config_id": "E0",
            "family": "ademamix",
            "optimizer_kind": "ademamix",
            "kl_weight": "0.01",
            "seed": "757",
        },
        "model_state_elements": 15_500_084,
        "optimizer_state_elements": 46_500_156,
        "optimizer_contract": {"groups": 1},
        "task_configuration": {
            "ENDPOINT": "p1",
            "DECODER_KL_WEIGHT": 0.01 if variant == "nextlat-full" else 0.0,
        },
        "components": [component(step, fingerprint) for step in (1, 25, 50, 75, 100)],
        "steps_per_second": 9.0,
        "completed_steps": 500,
        "final_train_loss": 0.1,
        "strict_development": {
            "loss": 2.7,
            "public_correct_examples": 2,
            "syntax_valid_rate": 0.9,
            "length_match_rate": 0.8,
            "support_invalid_count": 0,
        },
    }


def test_pair_analysis_fails_closed_on_draw_and_tail_changes() -> None:
    analyzer = load_module(ANALYZER, "nextlat_optimizer_wave2_stage1_analyzer_test")
    full = paired_side("nextlat-full")
    zero = paired_side("nextlat-zero")
    record = analyzer.paired_record(full, zero, 5)
    assert record["pair_contract_attestation"]["common_stochastic_draws"] is True
    assert record["tail_auxiliary_target_ratio"] == 1.0
    assert record["final_train_loss_ratio"] == 1.0
    with pytest.raises(ValueError, match="common stochastic draws differ"):
        analyzer.paired_record(full, paired_side("nextlat-zero", "different"), 5)
    truncated = paired_side("nextlat-zero")
    truncated["components"] = truncated["components"][:4]
    with pytest.raises(ValueError, match="insufficient common tail"):
        analyzer.paired_record(full, truncated, 5)


def test_fail_closed_launcher_and_id_only_selection_contract() -> None:
    sbatch = SBATCH.read_text()
    submit = SUBMIT.read_text()
    telemetry = (
        TELEMETRY.read_text() + (SCRIPTS / "nextlat_paired_telemetry.py").read_text()
    )
    analyzer = ANALYZER.read_text()
    assert "#SBATCH --gres=gpu:h100:8" in sbatch
    assert "#SBATCH --no-requeue" in sbatch
    assert "exactly 72 unique tasks" in sbatch
    assert "exactly 36 standalone sources" in sbatch
    assert (
        "CUDA paired-source preflight failed; no timed training was started" in sbatch
    )
    assert "analyze-nextlat-optimizer-p1-wave2-stage1.py" in sbatch
    assert "not-materialized:not-launched" in sbatch
    assert "sbatch --parsable --no-requeue" in submit
    assert "CONFIRM_STAGE1_WAVE2=submit-72-paired-runs-on-8-h100s" in submit
    assert "failed_soap_campaign_root" in submit
    assert "partial_failed_campaign_efficacy_analyzed=false" in submit
    assert "partial_non_soap_results_analyzed" in sbatch
    assert "confirmation" in submit and "ood" in submit and "hosted" in submit
    assert "materialize" not in SUBMIT.name
    assert '"evaluation_splits": ("test",)' in telemetry
    assert '"phase": "paired-wave2-stage1"' in telemetry
    assert '"confirmation_loaded": False' in telemetry
    assert '"ood_loaded": False' in telemetry
    assert '"maximum_advanced_cells": 3' in analyzer
    assert '"maximum_advanced_per_optimizer_family": 1' in analyzer
    assert VALIDATOR.is_file() and WORKER.is_file()
