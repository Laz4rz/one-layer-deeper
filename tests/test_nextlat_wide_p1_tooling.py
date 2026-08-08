from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmark import ModelSpec, OptimizerSpec
from benchmark.validation import validate_optimizer

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts/slurm/generate-nextlat-wide-p1-e1.py"
BASE = ROOT / "submissions/nextlat_dlms/submission.py"
SPEC = ROOT / "scripts/slurm/configs/nextlat-wide-p1-e1.json"
STAGE0_ANALYZER = ROOT / "scripts/slurm/analyze-nextlat-wide-p1-stage0.py"
STAGE_ANALYZER = ROOT / "scripts/slurm/analyze-nextlat-wide-p1-stage.py"
TELEMETRY = ROOT / "scripts/slurm/nextlat-wide-p1-telemetry.py"
WORKER = ROOT / "scripts/slurm/run-nextlat-wide-p1-worker.sh"
STAGE0_SBATCH = ROOT / "scripts/slurm/nextlat-wide-p1-stage0.sbatch"
SUBMIT_STAGE = ROOT / "scripts/slurm/submit-nextlat-wide-p1-stage.sh"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def generator_module():
    return load_module(GENERATOR, "test_nextlat_wide_generator")


def source_config(generator, **overrides):
    values = {
        "size_id": "M",
        "num_blocks": 3,
        "d_model": 192,
        "num_heads": 6,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "beta2": 0.98,
        "optimizer_variant": "adamw",
        "schedule": "legacy_cosine",
        "scheduler_horizon": 100_000,
        "remedy_id": "R0",
        "gradient_scale": 1.0,
        "latent_weight": 0.1,
        "kl_weight": 0.03,
    }
    values.update(overrides)
    return generator.SourceConfig(**values)


def test_exact_wide_task_graph_counts_and_panels(tmp_path: Path) -> None:
    generator = generator_module()
    spec = json.loads(SPEC.read_text())
    stage0 = generator.stage0_rows(spec)
    stage1 = generator.stage1_rows(spec)
    stage2 = generator.slot_rows(spec, 2)
    stage3 = generator.slot_rows(spec, 3)
    validation = generator.validate_graph(spec, stage0, stage1, stage2, stage3)
    assert validation["stage_run_maxima"] == {
        "stage0": 16,
        "stage1": 144,
        "stage2": 96,
        "stage3": 8,
        "total": 264,
    }
    assert validation["stage1_panel_runs"] == {
        "weight": 48,
        "system": 60,
        "remedy": 30,
        "repeat": 6,
    }
    assert validation["lion_included"] is False
    generator.write_tsv(tmp_path / "stage1.tsv", stage1)
    with (tmp_path / "stage1.tsv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle, delimiter="\t"))) == 144


def test_dynamic_stage2_and_stage3_resolution_is_exact() -> None:
    generator = generator_module()
    spec = json.loads(SPEC.read_text())
    stage1_selection = {
        "status": "selected",
        "stage": 1,
        "ood_used_for_selection": False,
        "advancing_sizes": [
            {
                "size_id": size,
                "levels": {
                    "weight": ["W01", "WB10"],
                    "system": ["S1", "S9"],
                    "remedy": ["R1", "R4"],
                },
            }
            for size in ("M", "D", "L")
        ],
    }
    stage2 = generator.resolved_stage_rows(spec, stage1_selection, 2)
    assert len(stage2) == 96
    assert len({row["pair_id"] for row in stage2}) == 24
    for pair_id in {row["pair_id"] for row in stage2}:
        assert {
            (int(row["seed"]), row["variant"])
            for row in stage2
            if row["pair_id"] == pair_id
        } == {
            (seed, variant)
            for seed in (521, 523)
            for variant in ("nextlat-full", "nextlat-zero")
        }
    stage3 = generator.resolved_stage_rows(
        spec,
        {
            "status": "selected",
            "stage": 2,
            "ood_used_for_selection": False,
            "selected_cell": {
                "size_id": "L",
                "weight_id": "WB10",
                "system_id": "S9",
                "remedy_id": "R4",
            },
        },
        3,
    )
    assert len(stage3) == 8
    assert {int(row["seed"]) for row in stage3} == {541, 547, 557, 563}
    assert {row["variant"] for row in stage3} == {
        "nextlat-full",
        "nextlat-zero",
    }


def test_transformed_pair_has_common_draws_and_only_weight_source_diffs(
    tmp_path: Path,
) -> None:
    generator = generator_module()
    base = BASE.read_text()
    zero_text = generator.transform_source(
        base, source_config(generator, latent_weight=0.0, kl_weight=0.0)
    )
    full_text = generator.transform_source(base, source_config(generator))
    differences = [
        (left, right)
        for left, right in zip(
            zero_text.splitlines(), full_text.splitlines(), strict=True
        )
        if left != right
    ]
    assert differences == [
        ("LATENT_LOSS_WEIGHT = 0.0", "LATENT_LOSS_WEIGHT = 0.1"),
        ("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.03"),
    ]
    zero_path, full_path = tmp_path / "zero.py", tmp_path / "full.py"
    zero_path.write_text(zero_text)
    full_path.write_text(full_text)
    zero = load_module(zero_path, "test_wide_zero")
    full = load_module(full_path, "test_wide_full")
    model_spec = ModelSpec(17, 4, 500_000_000)
    torch.manual_seed(91)
    zero_model = zero.build_model(model_spec)
    torch.manual_seed(91)
    full_model = full.build_model(model_spec)
    prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
    prompt_mask = torch.ones_like(prompt, dtype=torch.bool)
    labels = torch.tensor([[7, 8], [9, 10]])
    valid = torch.ones_like(labels, dtype=torch.bool)
    _, zero_deferred = zero_model(prompt, attention_mask=prompt_mask)
    _, full_deferred = full_model(prompt, attention_mask=prompt_mask)
    torch.manual_seed(117)
    zero_loss, zero_debug = zero_deferred.compute(labels, valid)
    torch.manual_seed(117)
    full_loss, full_debug = full_deferred.compute(labels, valid)
    for key in ("diffusion_loss", "latent_loss", "decoder_kl_loss"):
        assert torch.equal(zero_debug[key], full_debug[key])
    assert torch.equal(zero_loss, zero_debug["diffusion_loss"])
    expected = (
        full_debug["diffusion_loss"]
        + 0.1 * full_debug["latent_loss"]
        + 0.03 * full_debug["decoder_kl_loss"]
    )
    assert torch.allclose(full_loss, expected, atol=1e-7)


def test_remedies_budget_schedules_and_exact_optimizer_grouping(tmp_path: Path) -> None:
    generator = generator_module()
    transformed = generator.transform_source(
        BASE.read_text(),
        source_config(
            generator,
            optimizer_variant="adamw_transition_lr3x",
            schedule="budget_wsd",
            scheduler_horizon=200,
            remedy_id="R4",
            gradient_scale=0.0,
        ),
    )
    path = tmp_path / "r4.py"
    path.write_text(transformed)
    module = load_module(path, "test_wide_r4")
    assert module.auxiliary_multiplier(1) == 1.0
    assert module.lr_factor(30) == 1.0
    assert module.lr_factor(165) == 1.0
    assert module.lr_factor(200) < 0.2
    model = module.build_model(ModelSpec(17, 4, 500_000_000))
    bundle = module.build_optimizer(
        model, OptimizerSpec(training_time_seconds=60.0, device_type="cpu")
    )
    validate_optimizer(bundle, model, torch.device("cpu"))
    assert len(bundle.optimizer.param_groups) == 2
    assert [group["initial_lr"] for group in bundle.optimizer.param_groups] == [
        1e-3,
        3e-3,
    ]
    grouped = [
        parameter
        for group in bundle.optimizer.param_groups
        for parameter in group["params"]
    ]
    assert len(grouped) == len({id(parameter) for parameter in grouped})
    assert {id(parameter) for parameter in grouped} == {
        id(parameter) for parameter in model.parameters()
    }

    prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
    mask = torch.ones_like(prompt, dtype=torch.bool)
    labels = torch.tensor([[7, 8], [9, 10]])
    _, deferred = model(prompt, attention_mask=mask)
    _, debug = deferred.compute(labels, torch.ones_like(labels, dtype=torch.bool))
    auxiliary = debug["latent_loss"] + debug["decoder_kl_loss"]
    auxiliary.backward()
    backbone_aux_gradient = sum(
        0.0 if parameter.grad is None else parameter.grad.abs().sum().item()
        for parameter in model.backbone.parameters()
    )
    transition_aux_gradient = sum(
        0.0 if parameter.grad is None else parameter.grad.abs().sum().item()
        for parameter in model.transition.parameters()
    )
    assert backbone_aux_gradient == 0.0
    assert transition_aux_gradient > 0.0


def test_warmup_remedy_boundaries(tmp_path: Path) -> None:
    generator = generator_module()
    modules = {}
    for remedy, scale in (("R1", 1.0), ("R2", 1.0), ("R5", 0.1)):
        path = tmp_path / f"{remedy}.py"
        path.write_text(
            generator.transform_source(
                BASE.read_text(),
                source_config(generator, remedy_id=remedy, gradient_scale=scale),
            )
        )
        modules[remedy] = load_module(path, f"test_wide_{remedy}")
    assert modules["R1"].auxiliary_multiplier(100) == 0.0
    assert modules["R1"].auxiliary_multiplier(175) == 0.5
    assert modules["R1"].auxiliary_multiplier(250) == 1.0
    assert modules["R2"].auxiliary_multiplier(1) == 1 / 250
    assert modules["R2"].auxiliary_multiplier(250) == 1.0
    assert modules["R5"].AUXILIARY_GRADIENT_SCALE == 0.1


def test_ood_is_not_loaded_or_projected_before_promotion(monkeypatch) -> None:
    stage0 = load_module(STAGE0_ANALYZER, "test_wide_stage0_ood")
    telemetry = load_module(TELEMETRY, "test_wide_telemetry_ood")

    class SealedEvaluation(dict):
        def __getitem__(self, key):
            if key == "ood":
                raise AssertionError("OOD was accessed before promotion")
            return super().__getitem__(key)

    official = {
        "manifest": "id-only",
        "score": {"sealed_aggregate": True},
        "seeds": [
            {
                "seed": 1,
                "completed_training_steps": 100,
                "training_seconds": 60.0,
                "training_batch_size": 256,
                "model_state_elements": 10,
                "optimizer_state_elements_after_first_step": 20,
                "evaluation": SealedEvaluation(
                    test={"loss": 1.0, "correct_examples": 1}
                ),
            }
        ],
    }
    projected = stage0.project_official_id_result(official)
    assert projected["seeds"][0]["evaluation"] == {
        "test": {"loss": 1.0, "correct_examples": 1}
    }
    assert "score" not in projected

    loaded_splits = []

    class FakeDataset(torch.utils.data.Dataset):
        def __init__(self, root, split):
            del root
            loaded_splits.append(split)

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {"index": index}

    monkeypatch.setattr(telemetry, "SquaringModTokenizedDataset", FakeDataset)
    config = SimpleNamespace(
        data_root="sealed",
        seed=1,
        pin_memory=False,
        eval_batch_size=1,
        batch_size=1,
        shuffle_train=False,
        shuffle_eval=False,
        num_workers=0,
        drop_last=False,
    )
    loaders = telemetry.make_id_only_dataloaders(config, torch.device("cpu"))
    assert loaded_splits == ["train", "test"]
    assert set(loaders) == {"train", "test"}
    assert 'preloaded["ood"]' not in TELEMETRY.read_text()


def task_row(**overrides) -> dict[str, str]:
    row = {
        "run_id": "run",
        "stage": "1",
        "role": "screen",
        "panel": "weight",
        "level_id": "W01",
        "pair_id": "pair",
        "seed": "509",
        "variant": "nextlat-full",
        "size_id": "M",
        "num_blocks": "3",
        "d_model": "192",
        "num_heads": "6",
        "batch_size": "256",
        "learning_rate": "0.001",
        "beta2": "0.98",
        "optimizer_variant": "adamw",
        "schedule": "legacy_cosine",
        "horizon_key": "M-b256",
        "remedy_id": "R0",
        "gradient_scale": "1.0",
        "latent_weight": "0.1",
        "kl_weight": "0.03",
        "grid_order": "0",
    }
    row.update(overrides)
    return row


def pair_run(variant: str) -> dict:
    task = task_row(
        variant=variant,
        latent_weight="0.0" if variant == "nextlat-zero" else "0.1",
        kl_weight="0.0" if variant == "nextlat-zero" else "0.03",
    )
    configuration = {
        "ENDPOINT": "p1",
        "D_MODEL": 192,
        "NUM_BLOCKS": 3,
        "NUM_HEADS": 6,
        "TRAIN_BATCH_SIZE": 256,
        "LEARNING_RATE": 0.001,
        "BETAS": [0.9, 0.98],
        "LATENT_LOSS_WEIGHT": float(task["latent_weight"]),
        "DECODER_KL_WEIGHT": float(task["kl_weight"]),
        "AUXILIARY_REMEDY": "R0",
        "AUXILIARY_SCHEDULE": "immediate",
        "AUXILIARY_GRADIENT_SCALE": 1.0,
        "OPTIMIZER_VARIANT": "adamw",
        "LR_SCHEDULE": "cosine",
        "SCHEDULER_TOTAL_STEPS": 100_000,
    }
    component = {
        "step": 1,
        "diffusion_loss": 1.0,
        "latent_loss": 2.0,
        "decoder_kl_loss": 3.0,
        "normalized_latent_error_mean": 0.5,
        "decoder_total_variation_mean": 0.4,
        "target_reset_count": 5,
        "source_reset_count": 6,
        "time_mean": 0.5,
        "target_time_mean": 0.6,
        "stochastic_fingerprints": {"draw": "same"},
    }
    strict = {
        split: {
            "loss": 1.0,
            "public_correct_examples": 2,
            "extracted_answer_correct_examples": 2,
            "syntax_valid_rate": 1.0,
            "length_match_rate": 1.0,
        }
        for split in ("train", "test")
    }
    return {
        "task": task,
        "components": [component],
        "model_state_elements": 10,
        "optimizer_state_elements": 20,
        "optimizer_contract": {
            "groups": 1,
            "parameter_count": 2,
            "parameter_elements": 10,
            "initial_learning_rates": [0.001],
            "parameter_names_sha256": "same",
        },
        "task_configuration_contract": configuration,
        "completed_steps": 100,
        "steps_per_second": 2.0,
        "strict": strict,
    }


def test_stage1_to_stage3_pair_attestations_fail_closed(tmp_path: Path) -> None:
    stage0 = load_module(STAGE0_ANALYZER, "test_wide_stage0_contract")
    stage = load_module(STAGE_ANALYZER, "test_wide_stage_contract")
    full, zero = pair_run("nextlat-full"), pair_run("nextlat-zero")
    assert stage.id_pair_record(full, zero)["pair_id"] == "pair"

    bad_optimizer = deepcopy(zero)
    bad_optimizer["optimizer_contract"]["initial_learning_rates"] = [0.002]
    with pytest.raises(ValueError, match="optimizer-group"):
        stage.id_pair_record(full, bad_optimizer)

    bad_component = deepcopy(zero)
    bad_component["components"][0]["latent_loss"] += 1e-3
    with pytest.raises(ValueError, match="unweighted"):
        stage.id_pair_record(full, bad_component)

    bad_configuration = deepcopy(zero)
    bad_configuration["task_configuration_contract"]["TRAIN_BATCH_SIZE"] = 128
    with pytest.raises(ValueError, match="task configurations"):
        stage.id_pair_record(full, bad_configuration)

    task = task_row()
    expected = stage0.expected_task_configuration(tmp_path, task)
    assert (
        stage0.validate_task_configuration(
            tmp_path, task, {"task_configuration": expected}, "run"
        )
        == expected
    )
    wrong = deepcopy(expected)
    wrong["SCHEDULER_TOTAL_STEPS"] = 99
    with pytest.raises(ValueError, match="SCHEDULER_TOTAL_STEPS"):
        stage0.validate_task_configuration(
            tmp_path, task, {"task_configuration": wrong}, "run"
        )

    telemetry = {
        "optimizer_parameter_groups": [
            {
                "group_index": 0,
                "initial_lr": 0.001,
                "parameter_count": 2,
                "parameter_elements": 10,
                "parameter_names": ["backbone.a", "transition.b"],
            }
        ]
    }
    assert stage0.validate_optimizer_groups(telemetry, task, "run")["groups"] == 1
    telemetry["optimizer_parameter_groups"][0]["initial_lr"] = 0.002
    with pytest.raises(ValueError, match="differs from task"):
        stage0.validate_optimizer_groups(telemetry, task, "run")


def write_successor_fixture(root: Path) -> None:
    generator = generator_module()
    for directory in ("status", "results", "configs", "env", "submissions/stage2"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for suffix in ("workers.exit-code", "analysis.exit-code", "overall.exit-code"):
        (root / "status" / f"stage1.{suffix}").write_text("0\n")
    (root / "status" / "stage1.execution-state.txt").write_text("completed:selected\n")
    (root / "status" / "stage2.execution-state.txt").write_text("not-launched\n")
    selection_path = root / "results" / "stage1-selection.json"
    selection_path.write_text(
        json.dumps({"status": "selected", "stage": 1}, sort_keys=True) + "\n"
    )
    task_path = root / "configs" / "stage2-tasks.tsv"
    task_path.write_text("run_id\tsource\nrun\tsubmissions/stage2/run.py\n")
    source_path = root / "submissions" / "stage2" / "run.py"
    source_path.write_text("VALUE = 1\n")
    manifest_path = root / "env" / "stage2-materialized-sha256.txt"
    manifest_path.write_text(
        f"{generator.sha256(task_path)}  {task_path}\n"
        f"{generator.sha256(source_path)}  {source_path}\n"
    )
    materialization = {
        "status": "materialized",
        "stage": 2,
        "selection_sha256": generator.sha256(selection_path),
        "tasks_sha256": generator.sha256(task_path),
        "tasks": 1,
        "source_count": 1,
        "immutable_manifest": str(manifest_path),
        "immutable_manifest_sha256": generator.sha256(manifest_path),
    }
    (root / "results" / "stage2-materialization.json").write_text(
        json.dumps(materialization, sort_keys=True) + "\n"
    )


@pytest.mark.parametrize(
    "missing",
    ["workers.exit-code", "analysis.exit-code", "overall.exit-code"],
)
def test_successor_requires_every_predecessor_lifecycle_status(
    tmp_path: Path, missing: str
) -> None:
    generator = generator_module()
    write_successor_fixture(tmp_path)
    assert generator.validate_successor_readiness(tmp_path, 2)["status"] == "passed"
    (tmp_path / "status" / f"stage1.{missing}").unlink()
    with pytest.raises(ValueError, match="lifecycle status"):
        generator.validate_successor_readiness(tmp_path, 2)


def test_stage1_requires_complete_stage0_lifecycle_and_horizon_lineage(
    tmp_path: Path,
) -> None:
    generator = generator_module()
    for directory in ("status", "results", "configs", "env", "submissions/stage1"):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    (tmp_path / "status" / "overall.exit-code").write_text("0\n")
    (tmp_path / "status" / "stage0.workers.exit-code").write_text("0\n")
    (tmp_path / "status" / "stage0.analysis.exit-code").write_text("0\n")
    (tmp_path / "status" / "stage0.execution-state.txt").write_text(
        "completed:passed\n"
    )
    (tmp_path / "status" / "stage1.execution-state.txt").write_text("not-launched\n")
    (tmp_path / "results" / "stage0-analysis.json").write_text(
        json.dumps({"status": "passed", "stage1_safe_to_launch": True}, sort_keys=True)
        + "\n"
    )
    horizons = tmp_path / "results" / "frozen-horizons.json"
    horizons.write_text(json.dumps({"status": "frozen"}) + "\n")
    horizon_hash = generator.sha256(horizons)
    (tmp_path / "status" / "stage0.safe-to-launch-stage1").write_text(
        f"safe\nfrozen_horizons_sha256={horizon_hash}\n"
    )
    task_path = tmp_path / "configs" / "stage1-tasks.tsv"
    task_path.write_text("run_id\tsource\nrun\tsubmissions/stage1/run.py\n")
    source_path = tmp_path / "submissions" / "stage1" / "run.py"
    source_path.write_text("VALUE = 1\n")
    manifest_path = tmp_path / "env" / "stage1-materialized-sha256.txt"
    manifest_path.write_text(
        f"{generator.sha256(task_path)}  {task_path}\n"
        f"{generator.sha256(source_path)}  {source_path}\n"
    )
    materialization = {
        "status": "materialized",
        "stage": 1,
        "frozen_horizons_sha256": horizon_hash,
        "stage1_tasks_sha256": generator.sha256(task_path),
        "tasks": 1,
        "source_count": 1,
        "immutable_manifest": str(manifest_path),
        "immutable_manifest_sha256": generator.sha256(manifest_path),
    }
    (tmp_path / "results" / "stage1-materialization.json").write_text(
        json.dumps(materialization, sort_keys=True) + "\n"
    )
    assert generator.validate_successor_readiness(tmp_path, 1)["status"] == "passed"

    (tmp_path / "status" / "stage0.safe-to-launch-stage1").write_text(
        "safe\nfrozen_horizons_sha256=wrong\n"
    )
    with pytest.raises(ValueError, match="does not bind frozen horizons"):
        generator.validate_successor_readiness(tmp_path, 1)


def test_successor_requires_materialization_lineage_and_manifest(
    tmp_path: Path,
) -> None:
    generator = generator_module()
    write_successor_fixture(tmp_path)
    materialization_path = tmp_path / "results" / "stage2-materialization.json"
    materialization = json.loads(materialization_path.read_text())
    materialization["selection_sha256"] = "0" * 64
    materialization_path.write_text(json.dumps(materialization) + "\n")
    with pytest.raises(ValueError, match="bind predecessor selection"):
        generator.validate_successor_readiness(tmp_path, 2)

    write_successor_fixture(tmp_path)
    source = tmp_path / "submissions" / "stage2" / "run.py"
    source.write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="artifact differs"):
        generator.validate_successor_readiness(tmp_path, 2)

    submit = SUBMIT_STAGE.read_text()
    assert "pre-submit-predecessor-output-verify.txt" in submit
    assert "verify-successor" in submit


def test_stage0_manifest_excludes_every_live_batch_and_slurm_stream() -> None:
    text = STAGE0_SBATCH.read_text()
    for exclusion in (
        '! -path "$RUN_ROOT/logs/batch.log"',
        '! -path "$RUN_ROOT/logs/slurm-*.out"',
        '! -path "$RUN_ROOT/logs/slurm-*.err"',
    ):
        assert exclusion in text
    assert text.index("completed:passed") < text.index("stage0-output-sha256.txt")


def write_monitor_record(root: Path, run_id: str) -> tuple[Path, Path]:
    stage0 = load_module(STAGE0_ANALYZER, "test_wide_stage0_monitor_writer")
    directory = root / "telemetry" / "gpu"
    directory.mkdir(parents=True)
    monitor = directory / f"{run_id}.csv"
    monitor.write_text(
        ",".join(stage0.GPU_MONITOR_COLUMNS) + "\n1.5,123,GPU-1,100,0,200,50,300\n"
    )
    status = directory / f"{run_id}.status.json"
    status.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": run_id,
                "classification": "gating",
                "monitor_exit_code": 0,
                "validation_status": "passed",
                "csv_sha256": hashlib.sha256(monitor.read_bytes()).hexdigest(),
                "sample_rows": 1,
                "columns": list(stage0.GPU_MONITOR_COLUMNS),
            },
            sort_keys=True,
        )
        + "\n"
    )
    return monitor, status


def test_gpu_monitor_is_schema_validated_and_gating(tmp_path: Path) -> None:
    stage0 = load_module(STAGE0_ANALYZER, "test_wide_stage0_monitor")
    monitor, status = write_monitor_record(tmp_path, "run")
    assert stage0.validate_gpu_monitor(tmp_path, "run")["classification"] == "gating"

    payload = json.loads(status.read_text())
    payload["monitor_exit_code"] = 1
    payload["validation_status"] = "failed"
    status.write_text(json.dumps(payload) + "\n")
    with pytest.raises(ValueError, match="gating success"):
        stage0.validate_gpu_monitor(tmp_path, "run")

    monitor, status = write_monitor_record(tmp_path / "malformed", "run")
    monitor.write_text("bad,columns\n")
    payload = json.loads(status.read_text())
    payload["csv_sha256"] = hashlib.sha256(monitor.read_bytes()).hexdigest()
    status.write_text(json.dumps(payload) + "\n")
    with pytest.raises(ValueError, match="columns differ"):
        stage0.validate_gpu_monitor(tmp_path / "malformed", "run")

    worker = WORKER.read_text()
    assert '"classification": "gating"' in worker
    assert 'wait "$monitor_pid" || true' not in worker
