from __future__ import annotations

import ast
import csv
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from benchmark.validation import lint_submission_source

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/nextlat-extended"
SCRIPTS = ROOT / "scripts/slurm"
GENERATOR = SCRIPTS / "generate-nextlat-formulation-p1-stage1.py"
CONFIG = SCRIPTS / "configs/nextlat-formulation-p1-stage1.json"
ANCHOR_ROOT = FIXTURES / "objective"
FROZEN = FIXTURES / "minimal-stage1"
OFFICIAL = ROOT


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator():
    return load_module(GENERATOR, "nextlat_formulation_generator_test")


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory, generator) -> Path:
    root = tmp_path_factory.mktemp("nextlat-formulation")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            anchor_full=str(
                ANCHOR_ROOT / "submissions/objective-routing/m0-baseline-full.py"
            ),
            anchor_zero=str(
                ANCHOR_ROOT / "submissions/objective-routing/m0-baseline-zero.py"
            ),
            base_manifest=str(FIXTURES / "h100_easy_e1.json"),
            frozen_development_root=str(FROZEN / "data/development-id"),
            frozen_partition_attestation=str(
                FROZEN / "configs/id-partition-attestation.json"
            ),
        )
    )
    return root


def read_tasks(root: Path) -> list[dict[str, str]]:
    with (root / "configs/formulation-tasks.tsv").open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_oa_is_deterministic_strength_two(generator) -> None:
    cells = generator.oa_cells()
    assert [cell["id"] for cell in cells] == [f"F{i:02d}" for i in range(36)]
    factors = {
        "head": ("H0", "H1", "H2"),
        "loss": ("L0", "L1", "L2"),
        "pairing": ("P0", "P1", "P2"),
        "mask": ("M0", "M1"),
        "temperature": (1, 2),
        "decoder_weight": (0.03, 0.1),
    }
    for name, levels in factors.items():
        assert Counter(cell[name] for cell in cells) == Counter(
            {level: 36 // len(levels) for level in levels}
        )
    names = tuple(factors)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            assert Counter((cell[left], cell[right]) for cell in cells) == Counter(
                {
                    (a, b): 36 // (len(factors[left]) * len(factors[right]))
                    for a in factors[left]
                    for b in factors[right]
                }
            )


def test_exact_graph_sources_and_development_isolation(generated: Path) -> None:
    tasks = read_tasks(generated)
    assert len(tasks) == len({task["run_id"] for task in tasks}) == 74
    assert len({task["source"] for task in tasks}) == 74
    assert {(task["formulation_id"], task["variant"]) for task in tasks} == {
        (formulation_id, variant)
        for formulation_id in [f"F{i:02d}" for i in range(36)] + ["A0"]
        for variant in ("nextlat-full", "nextlat-zero")
    }
    assert {int(task["seed"]) for task in tasks} == {821}
    for task in tasks:
        source = generated / task["source"]
        ast.parse(source.read_text())
        lint_submission_source(source)
        assert source.stat().st_size <= 256 * 1024
    assert sorted(
        path.name for path in (generated / "data/development-id").iterdir()
    ) == ["dataset_config.json", "test.jsonl", "train.jsonl"]
    assert sum(1 for _ in (generated / "data/development-id/train.jsonl").open()) == 600
    assert sum(1 for _ in (generated / "data/development-id/test.jsonl").open()) == 100
    graph = json.loads((generated / "configs/formulation-graph.json").read_text())
    assert graph["oa_cell_count"] == 36
    assert graph["pair_count"] == 37
    assert graph["task_count"] == graph["standalone_source_count"] == 74
    assert graph["stage2_materialized"] is False
    assert graph["muon_materialized"] is False
    assert graph["confirmation_files_materialized"] == 0
    assert graph["ood_files_materialized"] == 0
    assert graph["hosted_submission"] is False


def test_full_zero_pairs_differ_only_in_coefficients(generated: Path) -> None:
    tasks = read_tasks(generated)
    for formulation_id in [f"F{i:02d}" for i in range(36)] + ["A0"]:
        selected = [task for task in tasks if task["formulation_id"] == formulation_id]
        source = {
            task["variant"]: (generated / task["source"]).read_text().splitlines()
            for task in selected
        }
        differences = [
            (left, right)
            for left, right in zip(
                source["nextlat-zero"], source["nextlat-full"], strict=True
            )
            if left != right
        ]
        if formulation_id == "A0":
            assert differences == [
                ("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")
            ]
        else:
            assert differences[0] == (
                "LATENT_LOSS_WEIGHT = 0.0",
                "LATENT_LOSS_WEIGHT = 0.1",
            )
            assert differences[1][0] == "DECODER_KL_WEIGHT = 0.0"
            assert len(differences) == 2


def test_transition_loss_mask_pairing_and_temperature_sources(generated: Path) -> None:
    tasks = read_tasks(generated)
    text_by_head = {}
    for head in ("H0", "H1", "H2"):
        task = next(
            task
            for task in tasks
            if task["transition_head"] == head and task["variant"] == "nextlat-full"
        )
        text_by_head[head] = (generated / task["source"]).read_text()
    assert "self.delta_projection = nn.Linear(input_dim, D_MODEL" in text_by_head["H0"]
    assert "nn.Linear(input_dim, 2 * D_MODEL" in text_by_head["H1"]
    assert (
        "self.attention_qkv = nn.Linear(bottleneck, 3 * bottleneck"
        in text_by_head["H2"]
    )
    assert "is_causal=False" in text_by_head["H2"]
    assert (
        "attn_mask=key_mask.to(dtype=torch.bool)[:, None, None]" in text_by_head["H2"]
    )
    for text in text_by_head.values():
        assert "source_condition.detach(), target_condition.detach()" in text
        assert "return source_latent +" in text
    all_text = "\n".join(
        (generated / task["source"]).read_text() for task in tasks[:72]
    )
    for fragment in (
        'LATENT_TARGET_LOSS == "L0"',
        'LATENT_TARGET_LOSS == "L1"',
        'LATENT_TARGET_LOSS == "L2"',
        'AUXILIARY_MASK == "M0"',
        'TIME_PAIRING == "P0"',
        'TIME_PAIRING == "P1"',
        'TIME_PAIRING == "P2"',
        "temperature * temperature",
        "target_energy.gt(1e-12)",
        "random_offset = torch.randint(0, 4",
        "grid = torch.linspace(1 - T_EPS, 0.0, model.sampling_steps + 1",
    ):
        assert fragment in all_text


def test_loss_identities_and_zero_delta_exclusion() -> None:
    prediction = torch.tensor([[[2.0, 0.0], [5.0, 7.0]]], requires_grad=True)
    source = torch.tensor([[[1.0, 0.0], [5.0, 7.0]]], requires_grad=True)
    target = torch.tensor([[[3.0, 0.0], [5.0, 7.0]]])
    mask = torch.tensor([[True, True]])
    target_delta = (target - source.detach()).detach()
    predicted_delta = prediction - source
    energy = target_delta.square().mean(dim=-1).detach()
    normalized_mse = (predicted_delta - target_delta).square().mean(
        dim=-1
    ) / energy.clamp_min(1e-8)
    assert torch.allclose(normalized_mse[0, 0], torch.tensor(0.25))
    active = mask & energy.gt(1e-12)
    cosine = 1 - F.cosine_similarity(predicted_delta, target_delta, dim=-1, eps=1e-8)
    cosine_loss = (cosine * active).sum() / active.sum().clamp_min(1)
    assert active.tolist() == [[True, False]]
    assert torch.isfinite(cosine_loss)
    (gradient,) = torch.autograd.grad(cosine_loss, prediction, retain_graph=True)
    assert torch.equal(gradient[:, 1], torch.zeros_like(gradient[:, 1]))

    teacher = torch.tensor([[[1.0, -1.0]]])
    student = torch.tensor([[[0.25, -0.25]]], requires_grad=True)
    temperature = 2.0
    teacher_log = F.log_softmax(teacher / temperature, dim=-1)
    student_log = F.log_softmax(student / temperature, dim=-1)
    kl = F.kl_div(student_log, teacher_log, reduction="none", log_target=True).sum(-1)
    squared_temperature_kl = temperature**2 * kl
    assert torch.isfinite(squared_temperature_kl).all()
    assert not torch.allclose(squared_temperature_kl, kl)


def test_parameter_state_contracts_and_fail_closed_launchers() -> None:
    validator = load_module(
        SCRIPTS / "validate-nextlat-formulation-p1-contracts.py",
        "nextlat_formulation_validator_test",
    )
    assert validator.HEAD_CONTRACTS == {
        "H0": {
            "parameter_tensors": 53,
            "parameter_elements": 15_041_300,
            "model_state_elements": 15_041_332,
        },
        "H1": {
            "parameter_tensors": 55,
            "parameter_elements": 17_138_452,
            "model_state_elements": 17_138_484,
        },
        "H2": {
            "parameter_tensors": 60,
            "parameter_elements": 15_435_028,
            "model_state_elements": 15_435_060,
        },
        "LEGACY": {
            "parameter_tensors": 55,
            "parameter_elements": 15_500_052,
            "model_state_elements": 15_500_084,
        },
    }
    sbatch = (SCRIPTS / "nextlat-formulation-p1-stage1.sbatch").read_text()
    submit = (SCRIPTS / "submit-nextlat-formulation-p1-stage1.sh").read_text()
    analyzer = (SCRIPTS / "analyze-nextlat-formulation-p1-stage1.py").read_text()
    telemetry = (SCRIPTS / "nextlat-formulation-p1-stage1-telemetry.py").read_text() + (
        SCRIPTS / "nextlat_formulation_telemetry.py"
    ).read_text()
    assert (
        'component_sum = debug["diffusion_loss"] + debug["weighted_auxiliary_loss"]'
        in telemetry
    )
    assert 'key == "time_horizon"' in telemetry
    assert 'torch.ones_like(debug["time"], dtype=torch.long)' in telemetry
    assert "sequential CUDA source preflight failed; timed runs forbidden" in sbatch
    assert "worker failure; analysis and successors forbidden" in sbatch
    assert "submit-74-paired-stage1-runs-seed821-on-8-h100s" in submit
    assert "maximum_advanced_formulations" in analyzer
    assert "level_counts" in analyzer
    assert 'stage2_job_launched": False' in analyzer
    for shell in (
        SCRIPTS / "run-nextlat-formulation-p1-stage1-worker.sh",
        SCRIPTS / "nextlat-formulation-p1-stage1.sbatch",
        SCRIPTS / "submit-nextlat-formulation-p1-stage1.sh",
    ):
        subprocess.run(["bash", "-n", str(shell)], check=True)
