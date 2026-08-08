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
GENERATOR = SCRIPT_DIR / "generate-nextlat-optimizer-p1-wave2-stage2.py"
ANALYZER = SCRIPT_DIR / "analyze-nextlat-optimizer-p1-wave2-stage2.py"
TELEMETRY = SCRIPT_DIR / "nextlat-optimizer-p1-wave2-stage2-telemetry.py"
SBATCH = SCRIPT_DIR / "nextlat-optimizer-p1-wave2-stage2.sbatch"
SUBMIT = SCRIPT_DIR / "submit-nextlat-optimizer-p1-wave2-stage2.sh"
CONFIG = SCRIPT_DIR / "configs/nextlat-optimizer-p1-wave2-stage2.json"
STAGE1 = FIXTURES / "wave2-stage1"
PARTITION = FIXTURES / "minimal-stage1"
DATA = FIXTURES / "data"
OFFICIAL = ROOT
SEEDS = (769, 773, 787, 797)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("nextlat-optimizer-wave2-stage2")
    generator = load_module(GENERATOR, "nextlat_optimizer_wave2_stage2_generator_test")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            stage1_root=str(STAGE1),
            frozen_partition_root=str(PARTITION),
            base_manifest=str(FIXTURES / "h100_easy_e1.json"),
            source_data_root=str(DATA),
        )
    )
    return root


def test_generates_exact_confirmation_only_two_cell_graph(generated: Path) -> None:
    with (generated / "configs/stage2-wave2-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 16
    assert len({task["run_id"] for task in tasks}) == 16
    assert {
        (task["config_id"], int(task["seed"]), task["variant"]) for task in tasks
    } == {
        (config, seed, variant)
        for config in ("N1", "U1")
        for seed in SEEDS
        for variant in ("nextlat-full", "nextlat-zero")
    }
    assert {float(task["kl_weight"]) for task in tasks} == {0.1}
    assert len({task["source"] for task in tasks}) == 4
    for relative in {task["source"] for task in tasks}:
        source = generated / relative
        ast.parse(source.read_text())
        lint_submission_source(source)
    for config in ("n1", "u1"):
        full = (
            (generated / f"submissions/wave2-stage2/{config}-k010-full.py")
            .read_text()
            .splitlines()
        )
        zero = (
            (generated / f"submissions/wave2-stage2/{config}-k010-zero.py")
            .read_text()
            .splitlines()
        )
        assert [
            (left, right)
            for left, right in zip(zero, full, strict=True)
            if left != right
        ] == [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]

    data_root = generated / "data/confirmation-id"
    assert sorted(path.name for path in data_root.iterdir()) == [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]
    assert sum(1 for _ in (data_root / "test.jsonl").open()) == 50
    assert not (generated / "inputs/stage1-wave2-paired-selection.json").exists()
    advancement = json.loads(
        (generated / "inputs/stage1-wave2-advancement-attestation.json").read_text()
    )
    assert advancement["development_metrics_copied"] is False
    assert advancement["development_artifacts_copied"] is False
    graph = json.loads((generated / "configs/stage2-wave2-graph.json").read_text())
    assert graph["task_count"] == 16 and graph["pair_count"] == 8
    assert graph["maximum_concurrent_tasks"] == 8 and graph["waves"] == 2
    assert graph["development_access"] is False and graph["ood_access"] is False
    assert graph["conflict_method_launch"] is False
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
            "pair_id": "n1-k010-seed769",
            "cell_id": "N1-k010",
            "config_id": "N1",
            "family": "capturable_nadam",
            "optimizer_kind": "capturable_nadam",
            "kl_weight": "0.1",
            "seed": "769",
        },
        "model_state_elements": 15_500_052,
        "optimizer_state_elements": 31_000_214,
        "optimizer_contract": {"groups": 1},
        "task_configuration": {
            "ENDPOINT": "p1",
            "DECODER_KL_WEIGHT": 0.1 if variant == "nextlat-full" else 0.0,
        },
        "components": [component(step, fingerprint) for step in (1, 25, 50, 75, 100)],
        "steps_per_second": 9.0,
        "completed_steps": 500,
        "final_train_loss": 0.1,
        "strict_confirmation": {
            "loss": 2.7,
            "public_correct_examples": 2,
            "syntax_valid_rate": 0.9,
            "length_match_rate": 0.8,
            "support_invalid_count": 0,
        },
        "strict_train": {"loss": 0.1, "public_correct_examples": 500},
    }


def test_confirmation_pair_enforces_common_draws_and_tail() -> None:
    analyzer = load_module(ANALYZER, "nextlat_optimizer_wave2_stage2_analyzer_test")
    full = paired_side("nextlat-full")
    zero = paired_side("nextlat-zero")
    record = analyzer.paired_record(full, zero, 5)
    assert record["pair_contract_attestation"]["common_stochastic_draws"] is True
    assert record["confirmation_correct_delta"] == 0
    assert record["train_full_correct"] == 500
    with pytest.raises(ValueError, match="common stochastic draws differ"):
        analyzer.paired_record(full, paired_side("nextlat-zero", "different"), 5)
    truncated = paired_side("nextlat-zero")
    truncated["components"] = truncated["components"][:4]
    with pytest.raises(ValueError, match="insufficient common tail"):
        analyzer.paired_record(full, truncated, 5)


def test_launcher_is_bounded_and_has_no_successor_command() -> None:
    sbatch = SBATCH.read_text()
    submit = SUBMIT.read_text()
    telemetry = (
        TELEMETRY.read_text() + (SCRIPT_DIR / "nextlat_paired_telemetry.py").read_text()
    )
    assert "#SBATCH --gres=gpu:h100:8" in sbatch
    assert "#SBATCH --no-requeue" in sbatch
    assert "requires exactly eight visible CUDA GPUs" in sbatch
    assert (
        "CUDA paired-source preflight failed; no timed training was started" in sbatch
    )
    assert "analyze-nextlat-optimizer-p1-wave2-stage2.py" in sbatch
    assert "CONFIRM_STAGE2_WAVE2=submit-16-confirmation-runs-on-8-h100s" in submit
    assert "sbatch --parsable --no-requeue" in submit
    assert "materialize-nextlat-optimizer-p1-conflict-stage.py" not in sbatch + submit
    assert '"evaluation_splits": ("train", "test")' in telemetry
    assert '"development_loaded": False' in telemetry
    assert '"confirmation_loaded": True' in telemetry
    assert '"ood_loaded": False' in telemetry
