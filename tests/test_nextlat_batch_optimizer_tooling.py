from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/slurm"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def telemetry():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield load_module(
            SCRIPTS / "nextlat_paired_telemetry.py", "nextlat_paired_telemetry_test"
        )
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def analyzer():
    return load_module(
        SCRIPTS / "analyze-nextlat-batch-optimizer-interaction.py",
        "nextlat_batch_analyzer_test",
    )


class FakeDataset:
    def __len__(self) -> int:
        return 600


class FakeLoader:
    def __init__(self, batch_size: int, batches: int, *, drop_last: bool = True):
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.dataset = FakeDataset()
        self.batches = batches

    def __len__(self) -> int:
        return self.batches


def test_actual_post_resize_loader_lifecycle_is_attested(telemetry, analyzer) -> None:
    raw = telemetry.capture_dataloader_accounting(
        FakeLoader(128, 4),
        task_batch_size=128,
        completed_steps=401,
        training_seconds=60.0,
        official_batch_size=128,
        resize_applied=True,
    )
    assert raw["capture_point"] == "official-training-loader-after-batch-resolution"
    assert raw["batches_per_cycle"] == 4
    assert raw["completed_full_cycles"] == 100
    assert raw["partial_cycle_steps"] == 1
    resolved = analyzer.resolve_dataloader_accounting(
        raw,
        batch_size=128,
        completed_steps=401,
        training_seconds=60.0,
    )
    assert resolved["lifecycle_mode"] == "direct-post-resolution-loader-attestation"
    assert resolved["historical_overlay"] is False


def test_loader_lifecycle_fails_closed_and_legacy_requires_overlay(
    telemetry, analyzer
) -> None:
    with pytest.raises(ValueError, match="actual official training loader"):
        telemetry.capture_dataloader_accounting(
            FakeLoader(256, 1),
            task_batch_size=128,
            completed_steps=100,
            training_seconds=60.0,
            official_batch_size=128,
            resize_applied=True,
        )

    legacy = {
        "physical_train_examples": 600,
        "train_batch_size": 128,
        "drop_last": True,
        "pre_resize_manifest_batches_per_cycle": 1,
        "batches_per_cycle": 1,
        "completed_full_cycles": 401,
        "partial_cycle_steps": 0,
        "completed_training_steps": 401,
        "processed_examples_including_repeated_cycles": 401 * 128,
        "steps_per_second": 401 / 60,
        "examples_per_second": 401 * 128 / 60,
    }
    with pytest.raises(ValueError, match="post-resolution"):
        analyzer.resolve_dataloader_accounting(
            legacy,
            batch_size=128,
            completed_steps=401,
            training_seconds=60.0,
        )
    resolved = analyzer.resolve_dataloader_accounting(
        legacy,
        batch_size=128,
        completed_steps=401,
        training_seconds=60.0,
        allow_historical_legacy=True,
    )
    assert resolved["lifecycle_mode"] == "historical-overlay-resolved-pre-resize-marker"


def test_shared_runtime_has_explicit_development_access_and_thin_entrypoints(
    telemetry,
) -> None:
    campaign = telemetry.CAMPAIGNS["batch-interaction"]
    assert campaign["evaluated_splits"] == ["development_id"]
    assert campaign["attest_loader_lifecycle"] is True
    shared_worker = (SCRIPTS / "run-nextlat-paired-worker.sh").read_text()
    assert 'case "$campaign"' in shared_worker
    for stem in (
        "optimizer-p1-stage1",
        "optimizer-p1-stage2",
        "optimizer-p1-wave2-stage1",
        "optimizer-p1-wave2-stage2",
        "batch-optimizer-interaction",
        "batch-optimizer-confirmation",
    ):
        telemetry_entry = (SCRIPTS / f"nextlat-{stem}-telemetry.py").read_text()
        worker_entry = (SCRIPTS / f"run-nextlat-{stem}-worker.sh").read_text()
        assert "from nextlat_paired_telemetry import main" in telemetry_entry
        assert "run-nextlat-paired-worker.sh" in worker_entry
