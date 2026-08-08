from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmark.validation import lint_submission_source

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/nextlat-extended"
SCRIPTS = ROOT / "scripts/slurm"
GENERATOR = SCRIPTS / "generate-nextlat-objective-routing-p1-stage1.py"
CONFIG = SCRIPTS / "configs/nextlat-objective-routing-p1-stage1.json"
BASE = FIXTURES / "base.py"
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
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("objective-routing")
    generator = load_module(GENERATOR, "objective_routing_generator_test")
    generator.initialize(
        SimpleNamespace(
            run_root=str(root),
            spec=str(CONFIG),
            base_source=str(BASE),
            base_manifest=str(FIXTURES / "h100_easy_e1.json"),
            frozen_development_root=str(FROZEN / "data/development-id"),
            frozen_partition_attestation=str(
                FROZEN / "configs/id-partition-attestation.json"
            ),
        )
    )
    return root


def test_exact_bounded_graph_and_development_isolation(generated: Path) -> None:
    with (generated / "configs/objective-routing-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    assert len(tasks) == 28
    assert len({task["run_id"] for task in tasks}) == 28
    assert {
        (task["method_id"], int(task["seed"]), task["variant"]) for task in tasks
    } == {
        (f"M{index}", seed, variant)
        for index in range(7)
        for seed in (809, 811)
        for variant in ("nextlat-full", "nextlat-zero")
    }
    sources = {generated / task["source"] for task in tasks}
    assert len(sources) == 14
    for source in sources:
        ast.parse(source.read_text())
        lint_submission_source(source)
        assert len(source.read_bytes()) <= 256 * 1024
    assert sorted(
        path.name for path in (generated / "data/development-id").iterdir()
    ) == ["dataset_config.json", "test.jsonl", "train.jsonl"]
    assert sum(1 for _ in (generated / "data/development-id/test.jsonl").open()) == 100
    graph = json.loads((generated / "configs/objective-routing-graph.json").read_text())
    assert graph["task_count"] == 28
    assert graph["pair_count"] == 14
    assert graph["standalone_source_count"] == 14
    assert graph["confirmation_files_materialized"] == 0
    assert graph["ood_files_materialized"] == 0
    assert graph["hosted_submission"] is False


def test_every_full_zero_pair_differs_only_in_treatment_switch(
    generated: Path,
) -> None:
    with (generated / "configs/objective-routing-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    for method_id in (f"M{index}" for index in range(7)):
        selected = [task for task in tasks if task["method_id"] == method_id]
        full = (
            generated
            / next(
                task["source"] for task in selected if task["variant"] == "nextlat-full"
            )
        ).read_text()
        zero = (
            generated
            / next(
                task["source"] for task in selected if task["variant"] == "nextlat-zero"
            )
        ).read_text()
        differences = [
            (left, right)
            for left, right in zip(zero.splitlines(), full.splitlines(), strict=True)
            if left != right
        ]
        assert differences == [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]


def test_detached_gradient_scaling_has_exact_jacobian() -> None:
    source = torch.tensor([1.0, -2.0], requires_grad=True)
    target = torch.tensor([3.0, 4.0], requires_grad=True)
    scaled_source = source.detach() + 0.1 * (source - source.detach())
    scaled_target = target.detach() + 0.1 * (target - target.detach())
    loss = (2 * scaled_source).sum() + (3 * scaled_target).sum()
    source_gradient, target_gradient = torch.autograd.grad(loss, (source, target))
    assert torch.equal(source_gradient, torch.full_like(source, 0.2))
    assert torch.equal(target_gradient, torch.full_like(target, 0.3))


def test_target_detach_and_head_only_routes() -> None:
    source = torch.tensor([1.0, 2.0], requires_grad=True)
    target = torch.tensor([3.0, 4.0], requires_grad=True)
    head = torch.tensor([0.5, -0.25], requires_grad=True)
    target_detached = (source * head + target.detach()).sum()
    source_gradient, target_gradient, head_gradient = torch.autograd.grad(
        target_detached, (source, target, head), allow_unused=True
    )
    assert source_gradient is not None
    assert target_gradient is None
    assert head_gradient is not None
    head_only = (source.detach() * head + target.detach()).sum()
    source_gradient, target_gradient, head_gradient = torch.autograd.grad(
        head_only, (source, target, head), allow_unused=True
    )
    assert source_gradient is None
    assert target_gradient is None
    assert head_gradient is not None


def test_priority_pcgrad_never_opposes_main_activation_gradient() -> None:
    main = torch.tensor([1.0, 0.0])
    auxiliary = torch.tensor([-2.0, 3.0])
    dot_before = (main * auxiliary).sum()
    coefficient = torch.minimum(
        dot_before / main.square().sum().clamp_min(1e-20),
        torch.zeros_like(dot_before),
    )
    projected = auxiliary - coefficient * main
    assert dot_before < 0
    assert torch.allclose((main * projected).sum(), torch.tensor(0.0))
    aligned = torch.tensor([2.0, 3.0])
    aligned_dot = (main * aligned).sum()
    aligned_coefficient = torch.minimum(
        aligned_dot / main.square().sum(), torch.zeros_like(aligned_dot)
    )
    assert torch.equal(aligned - aligned_coefficient * main, aligned)


def test_ratio_is_clipped_and_stateless_and_uncertainty_switch_is_exact() -> None:
    diffusion = torch.tensor(8.0, requires_grad=True)
    kl = torch.tensor(1.0, requires_grad=True)
    ratio = (diffusion.detach() / kl.detach().clamp_min(1e-8)).clamp(0.25, 4.0)
    weighted = ratio * kl
    diffusion_gradient, kl_gradient = torch.autograd.grad(
        weighted, (diffusion, kl), allow_unused=True
    )
    assert ratio.item() == 4.0
    assert diffusion_gradient is None
    assert kl_gradient.item() == 4.0

    log_scale = torch.tensor(0.0, requires_grad=True)
    full_switch = torch.tensor(0.1)
    full = full_switch * (torch.exp(-log_scale) * kl.detach() + log_scale)
    (full_gradient,) = torch.autograd.grad(full, (log_scale,))
    assert torch.allclose(full_gradient, torch.tensor(0.0))
    zero_scale = torch.tensor(0.25, requires_grad=True)
    zero = 0.0 * (torch.exp(-zero_scale) * kl.detach() + zero_scale)
    (zero_gradient,) = torch.autograd.grad(zero, (zero_scale,))
    assert zero_gradient.item() == 0.0


def test_learned_uncertainty_is_registered_and_optimizer_included_source(
    generated: Path,
) -> None:
    source = generated / "submissions/objective-routing/m6-learned-uncertainty-full.py"
    text = source.read_text()
    assert "self.uncertainty_log_scale = nn.Parameter(torch.zeros(()))" in text
    assert "parameters = [parameter for parameter in model.parameters()" in text
    assert "effective_auxiliary_multiplier" in text
    assert "uncertainty_regularizer = (" in text
    assert "* uncertainty_log_scale" in text


def test_launchers_fail_closed_and_forbid_successors() -> None:
    sbatch = (SCRIPTS / "nextlat-objective-routing-p1-stage1.sbatch").read_text()
    submit = (SCRIPTS / "submit-nextlat-objective-routing-p1-stage1.sh").read_text()
    worker = (SCRIPTS / "run-nextlat-objective-routing-p1-stage1-worker.sh").read_text()
    assert "timed runs forbidden" in sbatch
    assert "worker failure; analysis and successors forbidden" in sbatch
    assert "SUBMIT_OBJECTIVE_ROUTING" in submit
    assert "submit-28-paired-runs-on-8-h100s" in submit
    assert "confirmation" not in worker.lower()
    assert "ood" not in worker.lower()


def test_m6_fit_gate_uses_positive_unweighted_diffusion_not_negative_total_loss() -> (
    None
):
    analyzer = load_module(
        SCRIPTS / "analyze-nextlat-objective-routing-p1-stage1.py",
        "objective_routing_analyzer_m6_fit_test",
    )

    def side(variant: str, diffusion: float) -> dict:
        components = []
        for step in (1, 25, 50, 75, 100):
            components.append(
                {
                    "step": step,
                    "diffusion_loss": 1.0 if step == 1 else diffusion,
                    "latent_loss": 2.0,
                    "decoder_kl_loss": 3.0,
                    "normalized_latent_error_mean": 0.5,
                    "decoder_total_variation_mean": 0.4,
                    "target_reset_count": 1,
                    "source_reset_count": 2,
                    "time_mean": 0.3,
                    "target_time_mean": 0.2,
                    "stochastic_fingerprints": {"draw": "same"} if step == 1 else {},
                }
            )
        return {
            "task": {
                "pair_id": "m6-seed809",
                "method_id": "M6",
                "method_slug": "learned-uncertainty",
                "method_eligible": "true",
                "seed": "809",
            },
            "model_state_elements": 10,
            "optimizer_state_elements": 20,
            "optimizer_parameter_names": ["uncertainty_log_scale"],
            "task_configuration": {
                "DECODER_KL_WEIGHT": 0.1 if variant == "nextlat-full" else 0.0
            },
            "components": components,
            # A learned uncertainty regularizer made historical total train loss
            # negative. This value must no longer participate in the fit gate.
            "final_train_loss": -3.0 if variant == "nextlat-full" else 0.2,
            "steps_per_second": 10.0,
            "completed_steps": 500,
            "strict_development": {
                "loss": 2.7,
                "public_correct_examples": 3,
                "syntax_valid_rate": 0.9,
                "length_match_rate": 0.8,
                "support_invalid_count": 0,
            },
        }

    record = analyzer.paired_record(
        side("nextlat-full", 0.9), side("nextlat-zero", 1.0), 5
    )
    assert record["unweighted_diffusion_fit_ratio"] == pytest.approx(0.9)
    assert "final_train_loss_ratio" not in record
    with pytest.raises(ValueError, match="unweighted diffusion fit must be positive"):
        analyzer.paired_record(side("nextlat-full", 0.9), side("nextlat-zero", 0.0), 5)
