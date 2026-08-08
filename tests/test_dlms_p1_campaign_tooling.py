# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/slurm"
PLAIN = ROOT / "submissions/dlms/submission.py"
LOOPHOLING = ROOT / "submissions/loopholing_dlms/submission.py"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield load(SCRIPTS / "dlms_p1_campaign.py", "dlms_p1_campaign_test")
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def generator(campaign):
    return load(
        SCRIPTS / "generate-dlms-p1-campaign.py",
        "generate_dlms_p1_campaign_test",
    )


def exact_configuration(campaign, method: str):
    return campaign.SourceConfiguration(
        method=method,
        depth=4,
        width=256,
        heads=4,
        batch_size=256,
        pad_loss_weight=1.0,
        loophole_rate=0.9 if method == "loopholing" else 0.0,
        optimizer_kind="adamw",
        learning_rate=3e-4,
        schedule="cosine",
        schedule_horizon=100_000,
        exact_anchor=True,
    )


def test_exact_current_sources_are_hash_bound_and_byte_exact(campaign) -> None:
    for method, path in (("plain", PLAIN), ("loopholing", LOOPHOLING)):
        assert campaign.sha256(path) == campaign.SOURCE_SHA256[method]
        source = path.read_text()
        generated, attestation = campaign.transform_source(
            source, exact_configuration(campaign, method)
        )
        assert generated.encode() == path.read_bytes()
        assert attestation["kind"] == "byte-exact-current-default-anchor"
        assert attestation["changed_assignments"] == {}
        assert attestation["optimizer_replaced"] is False


def test_configured_transform_is_audited_and_method_specific(campaign) -> None:
    plain_cfg = campaign.SourceConfiguration(
        method="plain",
        depth=2,
        width=128,
        heads=4,
        batch_size=64,
        pad_loss_weight=0.3,
        loophole_rate=0.0,
        optimizer_kind="capturable_nadam",
        learning_rate=6e-4,
        schedule="wsd",
        schedule_horizon=777,
    )
    generated, attestation = campaign.transform_source(PLAIN.read_text(), plain_cfg)
    for line in (
        "D_MODEL = 128",
        "NUM_BLOCKS = 2",
        "TRAIN_BATCH_SIZE = 64",
        "PAD_LOSS_WEIGHT = 0.3",
        "LEARNING_RATE = 0.0006",
        "LR_SCHEDULE = 'wsd'",
        "SCHEDULER_TOTAL_STEPS = 777",
        'OPTIMIZER_KIND = "capturable_nadam"',
        "torch.optim.NAdam",
    ):
        assert line in generated
    assert "LOOPHOLE_SELF_COND_RATE" not in generated
    assert set(attestation["changed_assignments"]) <= campaign.ASSIGNMENT_ALLOWLIST
    assert attestation["optimizer_replaced"] is True

    loophole_cfg = campaign.SourceConfiguration(
        method="loopholing",
        depth=4,
        width=512,
        heads=4,
        batch_size=128,
        pad_loss_weight=0.0,
        loophole_rate=0.5,
        optimizer_kind="native_muon",
        learning_rate=1e-3,
        schedule="constant",
        schedule_horizon=999,
    )
    generated, _ = campaign.transform_source(LOOPHOLING.read_text(), loophole_cfg)
    assert "LOOPHOLE_SELF_COND_RATE = 0.5" in generated
    assert 'OPTIMIZER_KIND = "native_muon"' in generated
    assert "campaign_optimizer_parameter_groups" in generated
    assert "parameter.ndim == 2" in generated
    assert "15_500_052" not in generated
    assert "15_450_112" not in generated
    assert "complete and disjoint" in generated


def test_transform_grid_fails_closed(campaign) -> None:
    with pytest.raises(ValueError, match="plain DLMS"):
        campaign.SourceConfiguration(method="plain", loophole_rate=0.5).validate()
    with pytest.raises(ValueError, match="audited campaign grid"):
        campaign.SourceConfiguration(method="loopholing", loophole_rate=0.7).validate()
    with pytest.raises(ValueError, match="architecture"):
        campaign.SourceConfiguration(
            method="plain", width=192, loophole_rate=0.0
        ).validate()
    damaged = PLAIN.read_text().replace('ENDPOINT = "p1"', 'ENDPOINT = "p0"')
    with pytest.raises(ValueError, match="endpoint p1"):
        campaign.transform_source(
            damaged,
            campaign.SourceConfiguration(method="plain", loophole_rate=0.0),
        )


def make_root(tmp_path: Path, campaign) -> Path:
    root = tmp_path / "run"
    (root / "inputs").mkdir(parents=True)
    (root / "configs/source-attestations").mkdir(parents=True)
    (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    ).mkdir(parents=True)
    (root / "inputs/plain-current.py").write_bytes(PLAIN.read_bytes())
    (root / "inputs/loopholing-current.py").write_bytes(LOOPHOLING.read_bytes())
    manifest = {
        "name": "test",
        "data": {"drop_last": True},
        "runtime": {"total_training_time_seconds": 60, "device": "cuda:0"},
    }
    campaign.atomic_json(root / "inputs/h100_easy_e1.pinned-official.json", manifest)
    data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    (data / "dataset_config.json").write_text("{}\n")
    lines = [
        json.dumps({"instance_id": f"train-{index}"}) + "\n" for index in range(600)
    ]
    (data / "train.jsonl").write_text("".join(lines))
    (data / "train_probe.jsonl").write_text("".join(lines[:32]))
    return root


def fixed_spec(campaign) -> dict:
    return {
        "schema_version": 1,
        "official_commit": campaign.OFFICIAL_COMMIT,
        "source_sha256": campaign.SOURCE_SHA256,
        "training_budget_seconds": 60,
        "stage0a_seeds": list(campaign.STAGE0A_SEEDS),
        "stage0b_seeds": list(campaign.STAGE0B_SEEDS),
        "batch_sizes": list(campaign.BATCHES),
        "expected": {
            "stage0a_tasks": 16,
            "stage0a_unique_sources": 8,
            "stage0b_tasks": 96,
            "stage0b_unique_sources": 48,
            "maximum_campaign_training_runs": 324,
        },
    }


def test_fsx_independent_stage_graph_counts_and_split_isolation(
    tmp_path: Path, campaign, generator
) -> None:
    root = make_root(tmp_path, campaign)
    graph = generator.materialize_stage0a(root, fixed_spec(campaign))
    tasks = campaign.read_tsv(root / "configs/stage0a-tasks.tsv")
    assert graph["training_runs"] == 16
    assert graph["unique_sources"] == 8
    assert len(tasks) == 16
    assert {int(row["seed"]) for row in tasks} == {1009, 1013}
    assert {int(row["batch_size"]) for row in tasks} == {64, 128, 256}
    assert sum(row["role"] == "byte-exact-current-default-anchor" for row in tasks) == 4
    for method in campaign.METHODS:
        anchors = [
            row
            for row in tasks
            if row["method"] == method and row["role"].startswith("byte-exact")
        ]
        assert anchors and all(
            row["source_sha256"] == campaign.SOURCE_SHA256[method] for row in anchors
        )

    data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    (data / "test.jsonl").write_text("leak\n")
    with pytest.raises(ValueError, match="split isolation"):
        campaign.validate_train_only_root(data)


def test_stage0b_requires_bound_pass_and_materializes_without_launch(
    tmp_path: Path, campaign, generator
) -> None:
    root = make_root(tmp_path, campaign)
    generator.materialize_stage0a(root, fixed_spec(campaign))
    analysis = root / "analysis/stage0a-operational-summary.json"
    campaign.atomic_json(
        analysis, {"status": "passed", "launch_eligible_stage0b": True}
    )
    horizons = root / "configs/stage0a-frozen-horizons.json"
    values = {
        f"{method}:b{batch}": 500 + batch
        for method in campaign.METHODS
        for batch in campaign.BATCHES
    }
    campaign.atomic_json(
        horizons,
        {"stage0a_summary_sha256": campaign.sha256(analysis), "horizons": values},
    )
    graph = generator.materialize_stage0b(root, fixed_spec(campaign), horizons)
    tasks = campaign.read_tsv(root / "configs/stage0b-tasks.tsv")
    assert graph["status"] == "materialized-not-submitted"
    assert graph["automatic_submission"] is False
    assert len(tasks) == 96
    assert len({row["source"] for row in tasks}) == 48
    assert (
        root / "status/stage0b.execution-state.txt"
    ).read_text() == "materialized:not-submitted\n"

    other = make_root(tmp_path / "bad", campaign)
    generator.materialize_stage0a(other, fixed_spec(campaign))
    bad_analysis = other / "analysis/stage0a-operational-summary.json"
    campaign.atomic_json(
        bad_analysis, {"status": "passed", "launch_eligible_stage0b": True}
    )
    bad_horizons = other / "configs/stage0a-frozen-horizons.json"
    campaign.atomic_json(
        bad_horizons, {"stage0a_summary_sha256": "0" * 64, "horizons": values}
    )
    with pytest.raises(ValueError, match="not bound"):
        generator.materialize_stage0b(other, fixed_spec(campaign), bad_horizons)


def test_rounded_metric_serialization_is_exact_and_finite(campaign) -> None:
    assert campaign.rounded_metric_matches(0.11107288300991058, 0.111)
    assert campaign.rounded_metric_matches(0.1115, round(0.1115, 3))
    assert not campaign.rounded_metric_matches(0.1116, 0.111)
    assert not campaign.rounded_metric_matches(float("nan"), 0.0)
    assert not campaign.rounded_metric_matches(0.0, float("inf"))
    assert not campaign.rounded_metric_matches("not-a-number", 0.0)


def test_recovery_and_launch_tooling_is_job_independent() -> None:
    recovery = SCRIPTS / "repair-dlms-p1-nadam-roundtrip.py"
    campaign_submit = (SCRIPTS / "submit-dlms-p1-campaign.sh").read_text()
    development_submit = (SCRIPTS / "submit-dlms-p1-stage1-development.sh").read_text()
    development_batch = (SCRIPTS / "dlms-p1-stage1-development.sbatch").read_text()
    development_analyzer = (
        SCRIPTS / "analyze-dlms-p1-stage1-development.py"
    ).read_text()

    assert not recovery.exists()
    for source in (campaign_submit, development_submit):
        assert "/admin/home/" not in source
        assert "/fsx/" not in source
    assert "20283" not in "".join(
        path.read_text() for path in SCRIPTS.glob("*dlms*p1*") if path.is_file()
    )
    assert "MATERIALIZED_TASK_SHA256" not in development_analyzer
    assert "MATERIALIZED_GRAPH_SHA256" not in development_analyzer
    assert "sha256(materialized_tasks)" in development_batch
    assert "completed:passed-no-cell-advanced" in development_batch


def test_lifecycle_and_telemetry_are_fail_closed_and_dlms_specific() -> None:
    telemetry = (SCRIPTS / "dlms_p1_telemetry.py").read_text()
    worker = (SCRIPTS / "run-dlms-p1-worker.sh").read_text()
    batch = (SCRIPTS / "dlms-p1-stage0a.sbatch").read_text()
    submit = (SCRIPTS / "submit-dlms-p1-campaign.sh").read_text()
    analyzer = (SCRIPTS / "analyze-dlms-p1-stage0a.py").read_text()
    assert "torch.rand((), device=loss.device)" in telemetry
    assert (
        '"time"' in telemetry and '"noisy"' in telemetry and '"per_token"' in telemetry
    )
    assert "latent_loss" not in telemetry and "decoder_kl_loss" not in telemetry
    assert "loophole_self_conditioned" in telemetry
    assert "optimizer_roundtrip" in telemetry
    assert "common draws differ" in analyzer
    assert "shared initialization differs" in analyzer
    assert "--no-requeue" in batch and "SLURM_RESTART_COUNT" in batch
    assert "sha256sum -c" in batch and "stage0b.execution-state.txt" in batch
    assert "afterany" not in batch + submit
    assert "submit_command" not in batch and "SUBMIT_STAGE0B" not in batch
    assert "unset LD_LIBRARY_PATH" in worker
    assert "runner_rc" in worker and "trap write_status EXIT" in worker
