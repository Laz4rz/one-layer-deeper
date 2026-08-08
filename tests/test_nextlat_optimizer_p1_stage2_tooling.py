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
GENERATOR = SCRIPT_DIR / "generate-nextlat-optimizer-p1-stage2.py"
ANALYZER = SCRIPT_DIR / "analyze-nextlat-optimizer-p1-stage2.py"
MATERIALIZER = SCRIPT_DIR / "materialize-nextlat-optimizer-p1-conflict-stage.py"
VALIDATOR = SCRIPT_DIR / "validate-nextlat-optimizer-p1-contracts.py"
TELEMETRY = SCRIPT_DIR / "nextlat-optimizer-p1-stage2-telemetry.py"
SBATCH = SCRIPT_DIR / "nextlat-optimizer-p1-stage2.sbatch"
SUBMIT = SCRIPT_DIR / "submit-nextlat-optimizer-p1-stage2.sh"
CONFIG = SCRIPT_DIR / "configs/nextlat-optimizer-p1-e1.json"
STAGE1 = FIXTURES / "minimal-stage1"
DATA = FIXTURES / "data"
OFFICIAL = ROOT
MANIFEST = OFFICIAL / "benchmark/manifests/h100_easy_e1.json"
SEEDS = (619, 631, 641, 643)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("nextlat-optimizer-stage2")
    generator = load_module(GENERATOR, "nextlat_optimizer_stage2_generator_test")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            stage1_root=str(STAGE1),
            base_manifest=str(MANIFEST),
            source_data_root=str(DATA),
        )
    )
    return root


def test_generates_exact_confirmation_only_l1_graph(generated: Path) -> None:
    with (generated / "configs/stage2-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 8
    assert len({task["run_id"] for task in tasks}) == 8
    assert {task["config_id"] for task in tasks} == {"L1"}
    assert {(int(task["seed"]), task["variant"]) for task in tasks} == {
        (seed, variant)
        for seed in SEEDS
        for variant in ("nextlat-full", "nextlat-zero")
    }
    assert len({task["source"] for task in tasks}) == 2
    for relative in {task["source"] for task in tasks}:
        source = generated / relative
        ast.parse(source.read_text())
        lint_submission_source(source)
        text = source.read_text()
        assert "LEARNING_RATE = 0.0001" in text
        assert 'OPTIMIZER_KIND = "lion"' in text
        assert "LATENT_LOSS_WEIGHT = 0.0" in text
        assert 'AUXILIARY_SCHEDULE = "linear_1_250"' in text
        assert "return min(max(call / 250, 0.0), 1.0)" in text

    full = (generated / "submissions/stage2/l1-lion-full.py").read_text().splitlines()
    zero = (generated / "submissions/stage2/l1-lion-zero.py").read_text().splitlines()
    assert [
        (left, right) for left, right in zip(zero, full, strict=True) if left != right
    ] == [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]

    attestation = json.loads(
        (generated / "configs/confirmation-partition-attestation.json").read_text()
    )
    assert attestation["status"] == "frozen-confirmation-runtime"
    assert attestation["confirmation_examples"] == 50
    assert attestation["development_examples_present"] == 0
    assert attestation["ood_examples_present"] == 0
    assert attestation["runtime_data_root_files"] == [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]
    assert sum(1 for _ in (generated / "data/confirmation-id/test.jsonl").open()) == 50
    assert not (generated / "partitions/development-id.jsonl").exists()
    graph = json.loads((generated / "configs/stage2-graph.json").read_text())
    assert graph["task_count"] == 8
    assert graph["pair_count"] == 4
    assert graph["development_reuse"] is False
    assert graph["ood_access"] is False
    assert graph["automatic_conflict_method_launch"] is False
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
            "pair_id": "l1-seed619",
            "config_id": "L1",
            "family": "lion",
            "optimizer_kind": "lion",
            "seed": "619",
        },
        "model_state_elements": 15_500_052,
        "optimizer_state_elements": 15_500_052,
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
        "strict_train": {
            "loss": 0.1,
            "public_correct_examples": 500,
        },
    }


def test_confirmation_pair_fails_closed_on_draw_or_tail_change() -> None:
    analyzer = load_module(ANALYZER, "nextlat_optimizer_stage2_analyzer_test")
    full = paired_side("nextlat-full")
    zero = paired_side("nextlat-zero")
    record = analyzer.paired_record(full, zero, 5)
    assert record["pair_contract_attestation"]["common_stochastic_draws"] is True
    assert record["confirmation_correct_delta"] == 0
    assert record["train_full_correct"] == 500

    with pytest.raises(ValueError, match="common stochastic draws differ"):
        analyzer.paired_record(
            full, paired_side("nextlat-zero", fingerprint="different"), 5
        )
    truncated = paired_side("nextlat-zero")
    truncated["components"] = truncated["components"][:4]
    with pytest.raises(ValueError, match="insufficient common tail"):
        analyzer.paired_record(full, truncated, 5)


def test_successor_materializer_is_strict_and_never_launches(tmp_path: Path) -> None:
    materializer = load_module(MATERIALIZER, "nextlat_optimizer_materializer_test")
    root = tmp_path
    (root / "analysis").mkdir()
    (root / "submissions/stage2").mkdir(parents=True)
    for name in ("l1-lion-full.py", "l1-lion-zero.py"):
        (root / "submissions/stage2" / name).write_text(name)
    payload = {
        "status": "completed",
        "confirmation_status": "fail",
        "branch_decision": "stop-optimizer-branch",
        "conflict_method_stage_materialization_eligible": False,
        "conflict_method_stage_launched": False,
        "hosted_submission_created": False,
        "hosted_submission_launched": False,
        "confirmation_gates": {"gate": False},
    }
    (root / "analysis/stage2-confirmation.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="did not authorize"):
        materializer.materialize(root)
    assert not (root / "successors").exists()

    payload.update(
        confirmation_status="pass",
        branch_decision="materialize-conflict-method-stage-not-launch",
        conflict_method_stage_materialization_eligible=True,
        confirmation_gates={"gate": True},
    )
    (root / "analysis/stage2-confirmation.json").write_text(json.dumps(payload))
    result = materializer.materialize(root)
    assert result["materialization_status"] == "materialized-not-launched"
    assert result["launch_authorized"] is False
    assert result["launch_command_present"] is False
    assert result["hosted_submission"] is False


def test_launcher_and_telemetry_enforce_confirmation_contract() -> None:
    sbatch = SBATCH.read_text()
    submit = SUBMIT.read_text()
    telemetry = (
        TELEMETRY.read_text() + (SCRIPT_DIR / "nextlat_paired_telemetry.py").read_text()
    )
    assert "#SBATCH --gres=gpu:h100:8" in sbatch
    assert "#SBATCH --no-requeue" in sbatch
    assert "Stage 2 requires exactly eight visible CUDA GPUs" in sbatch
    assert (
        "CUDA paired-source preflight failed; no timed training was started" in sbatch
    )
    assert "analyze-nextlat-optimizer-p1-stage2.py" in sbatch
    assert "materialize-nextlat-optimizer-p1-conflict-stage.py" in sbatch
    assert "sbatch --parsable --no-requeue" in submit
    assert "CONFIRM_STAGE2=submit-8-confirmation-runs-on-8-h100s" in submit
    assert "stage1-output-sha256.txt" in submit
    assert "sha256sum -c" in submit
    assert '"evaluation_splits": ("train", "test")' in telemetry
    assert '"development_loaded": False' in telemetry
    assert '"confirmation_loaded": True' in telemetry
    assert '"ood_loaded": False' in telemetry
    assert VALIDATOR.is_file()
