from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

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
def worker():
    return load_module(
        SCRIPTS / "nextlat-inference-use-worker.py", "nextlat_inference_worker_test"
    )


@pytest.fixture(scope="module")
def analyzer():
    return load_module(
        SCRIPTS / "analyze-nextlat-inference-use.py", "nextlat_inference_analyzer_test"
    )


def test_call_schedules_and_meter_are_exact(worker) -> None:
    worker.self_test()
    for method, expected in worker.EXPECTED_CALLS.items():
        providers = worker.schedule(method)
        observed = (
            providers.count("F"),
            17 if method.startswith("blend-") else providers.count("T"),
        )
        assert observed == expected
    meter = worker.CallMeter(torch.device("cpu"), detailed=False)
    assert meter.full(lambda: "full") == "full"
    assert meter.transition(lambda: "transition") == "transition"
    assert meter.summary() == {
        "full_calls": 1,
        "transition_calls": 1,
        "full_call_cuda_ms": [],
        "transition_call_cuda_ms": [],
        "full_call_cuda_ms_sum": 0,
        "transition_call_cuda_ms_sum": 0,
    }


def test_rng_boundary_attestor_and_crn_fixture(worker, monkeypatch) -> None:
    counter = {"value": 0}

    def hashes(_device):
        counter["value"] += 1
        return {"cpu": f"cpu-{counter['value']}", "cuda": "fixture"}

    monkeypatch.setattr(worker, "rng_hashes", hashes)
    attestor = worker.BoundaryAttestor(torch.device("cpu"))
    attestor.boundary("prior")
    for index in range(18):
        attestor.boundary(f"update-{index:02d}")
    attestor.finish()
    assert len(attestor.records) == 19
    with pytest.raises(AssertionError, match="more than 19"):
        attestor.boundary("update-18")


def test_hash_and_state_mutation_guards_use_local_fixtures(
    worker, tmp_path: Path
) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"nextlat-inference-fixture")
    assert worker.sha256_file(payload) == (
        "d5e3ddefda0ae1c603c34aaff1629b9d539b0b3c599a3006e023043b288e55aa"
    )

    module = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1)).eval()
    before_hash = worker.state_fingerprint(module)
    before_versions = worker.versions(module)
    worker.assert_unchanged_versions(module, before_versions, "fixture")
    with torch.no_grad():
        module[0].weight.add_(1)
    assert worker.state_fingerprint(module) != before_hash
    with pytest.raises(AssertionError, match="version changed"):
        worker.assert_unchanged_versions(module, before_versions, "mutated-fixture")


def test_shadow_controls_are_aggregated_from_tensor_fixtures(worker) -> None:
    accumulator = worker.ShadowAccumulator()
    teacher_logits = torch.tensor([[[0.0, 2.0, 1.0], [1.0, 0.0, 2.0]]])
    teacher_latent = torch.tensor([[[1.0, 2.0], [2.0, 1.0]]])
    mask = torch.tensor([[True, True]])
    accumulator.compare(
        "identity_one_step",
        teacher_logits,
        teacher_latent,
        teacher_logits.clone(),
        teacher_latent.clone(),
        mask,
        0,
        3,
    )
    shuffled_logits = teacher_logits.flip(-1)
    shuffled_latent = teacher_latent.flip(-1)
    accumulator.compare(
        "shuffled_one_step",
        teacher_logits,
        teacher_latent,
        shuffled_logits,
        shuffled_latent,
        mask,
        0,
        3,
    )
    summary = accumulator.summary()
    assert summary["identity_one_step"]["decoder_tv"] == 0
    assert summary["identity_one_step"]["normalized_latent_error"] == 0
    assert summary["shuffled_one_step"]["decoder_tv"] > 0
    assert summary["shuffled_one_step"]["normalized_latent_error"] > 0


def test_corrected_cuda_timing_and_crn_result_validation(analyzer) -> None:
    boundaries = [{"label": f"b-{index}"} for index in range(19)]
    methods = {}
    for method, (full_calls, transition_calls) in analyzer.EXPECTED_CALLS.items():
        methods[method] = {
            "rng_initial": {"cpu": "same", "cuda": "same"},
            "rng_boundaries": boundaries,
            "rng_final": {"cpu": "final", "cuda": "final"},
            "metrics": {
                "example_count": 100,
                "public_correct": 1,
                "strict_correct": 1,
                "syntax_invalid": 0,
                "length_mismatch": 0,
                "eos_missing": 0,
                "empty_answer": 0,
                "support_invalid": 0,
                "noncanonical_post_eos_tail": 0,
                "strict_exact_accuracy": 0.01,
            },
            "quality_calls": {
                "full_calls": full_calls,
                "transition_calls": transition_calls,
            },
            "timing": {
                "full_calls": full_calls,
                "transition_calls": transition_calls,
                "sampler_cuda_ms": 20.0,
                "sampler_wall_ms": 21.0,
                "official_shaped_wall_ms": 22.0,
                "full_call_cuda_ms": [1.0] * full_calls,
                "transition_call_cuda_ms": [0.5] * transition_calls,
            },
        }
    draws = [
        {
            "draw": index,
            "seed": 1000 + index,
            "baseline_replay_parity": True,
            "methods": methods,
        }
        for index in range(16)
    ]
    result = {
        "status": "completed",
        "checkpoint_id": "fixture",
        "family": "family-a",
        "seed": 7,
        "source_sha256": "source",
        "checkpoint_sha256": "checkpoint",
        "development_sha256": "development",
        "draw_count": 16,
        "draw_seeds": [1000 + index for index in range(16)],
        "methods": list(analyzer.METHODS),
        "model_state_elements": 5,
        "state_mutation_check": "passed",
        "baseline_replay_parity": "passed_all_draws",
        "crn_boundary_attestation": "passed_all_methods_all_draws_19_boundaries_plus_final",
        "model_state_fingerprint_before": "same",
        "model_state_fingerprint_after": "same",
        "draws": draws,
    }
    item = {
        "id": "fixture",
        "family": "family-a",
        "seed": 7,
        "source_sha256": "source",
        "checkpoint_sha256": "checkpoint",
    }
    config = {
        "development_sha256": "development",
        "development_draw_seeds": [1000 + index for index in range(16)],
        "expected_model_state_elements": 5,
    }
    analyzer.validate_result(result, item, config)
    timing = analyzer.method_latency([result], "baseline")
    assert timing["sampler_cuda_ms"]["p50"] == 20.0
    assert timing["examples_per_second_cuda_p50"] == 5_000.0


def test_materializer_uses_explicit_hashed_local_input_manifest(tmp_path: Path) -> None:
    import hashlib
    import json
    import subprocess

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    development = inputs / "development"
    development.mkdir()
    (development / "test.jsonl").write_text(
        "".join(json.dumps({"instance_id": index}) + "\n" for index in range(100))
    )
    (development / "dataset_config.json").write_text(
        json.dumps(
            {
                "partition_role": "training plus frozen development ID only",
                "confirmation_present": False,
                "ood_present": False,
                "split_counts": {"test": 100},
            }
        )
        + "\n"
    )
    sources = []
    for family in ("direct", "wide"):
        source = inputs / f"{family}.py"
        source.write_text(f"FAMILY = {family!r}\n")
        sources.append(source)
    retained_manifest = inputs / "official.json"
    retained_manifest.write_text("{}\n")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    rows = []
    for index in range(8):
        checkpoint = inputs / f"checkpoint-{index}.pt"
        checkpoint.write_bytes(f"checkpoint-{index}".encode())
        family_index = index // 4
        family = ("direct", "wide")[family_index]
        source = sources[family_index]
        rows.append(
            {
                "id": f"{family}-{index}",
                "family": family,
                "seed": index,
                "run_id": f"run-{index}",
                "source_original": str(source),
                "source": f"inputs/sources/{family}.py",
                "source_sha256": digest(source),
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": digest(checkpoint),
                "manifest_path": str(retained_manifest),
                "manifest_sha256": digest(retained_manifest),
                "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
                "shuffled_control_id": f"{family}-{family_index * 4 + (index + 1) % 4}",
            }
        )
    descriptor = tmp_path / "inference-inputs.json"
    descriptor.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
                "evaluator_root": str(ROOT),
                "development_root": str(development),
                "development_sha256": digest(development / "test.jsonl"),
                "development_config_sha256": digest(
                    development / "dataset_config.json"
                ),
                "checkpoints": rows,
            }
        )
        + "\n"
    )
    run_root = tmp_path / "campaign"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "materialize-nextlat-inference-use.py"),
            "--run-root",
            str(run_root),
            "--script-dir",
            str(SCRIPTS),
            "--input-manifest",
            str(descriptor),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    config = json.loads((run_root / "configs/prespecification.json").read_text())
    assert len(config["checkpoints"]) == 8
    assert (run_root / "status/materialization-state.txt").read_text() == (
        "completed:not-launched\n"
    )
    assert "/fsx" not in (SCRIPTS / "materialize-nextlat-inference-use.py").read_text()
