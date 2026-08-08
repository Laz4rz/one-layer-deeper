from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/nextlat-extended"
SCRIPTS = ROOT / "scripts/slurm"
STAGE1 = FIXTURES / "formulation-stage1"
OFFICIAL = ROOT


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_stage2a_materializes_exact_fresh_development_graph(tmp_path: Path) -> None:
    generator = load(
        SCRIPTS / "generate-nextlat-formulation-p1-stage2a.py",
        "nf_stage2a_generator_test",
    )
    generator.initialize(
        SimpleNamespace(
            run_root=str(tmp_path),
            spec=str(SCRIPTS / "configs/nextlat-formulation-p1-stage2a.json"),
            stage1_root=str(STAGE1),
            base_manifest=str(FIXTURES / "h100_easy_e1.json"),
        )
    )
    tasks = list(
        csv.DictReader((tmp_path / "configs/stage2a-tasks.tsv").open(), delimiter="\t")
    )
    assert len(tasks) == 24 and len({task["source"] for task in tasks}) == 12
    assert {
        (task["formulation_id"], int(task["seed"]), task["variant"]) for task in tasks
    } == {
        (fid, seed, variant)
        for fid in ("F20", "F13", "F09", "F11", "F24", "F14")
        for seed in (827, 829)
        for variant in ("nextlat-full", "nextlat-zero")
    }
    graph = json.loads((tmp_path / "configs/stage2a-graph.json").read_text())
    assert graph["pair_count"] == 12 and graph["muon_sensitivity_materialized"] is False
    assert (
        not (tmp_path / "data/confirmation-id").exists()
        and not (tmp_path / "data/ood").exists()
    )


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
        "target_time_mean": 0.2,
        "stochastic_fingerprints": {"draw": fingerprint} if step == 1 else {},
    }


def side(variant: str, fingerprint: str = "same") -> dict:
    return {
        "task": {
            "pair_id": "f20-seed827",
            "formulation_id": "F20",
            "formulation_slug": "slug",
            "stage1_rank": "1",
            "seed": "827",
            "transition_head": "H1",
            "latent_loss": "L2",
            "auxiliary_mask": "M0",
            "time_pairing": "P0",
            "temperature": "1",
            "decoder_weight": "0.03",
        },
        "model_state_elements": 1,
        "optimizer_state_elements": 2,
        "optimizer_parameter_names": ["p"],
        "task_configuration": {
            "LATENT_LOSS_WEIGHT": 0.1 if variant == "nextlat-full" else 0.0,
            "DECODER_KL_WEIGHT": 0.03 if variant == "nextlat-full" else 0.0,
        },
        "components": [component(step, fingerprint) for step in (1, 25, 50, 75, 100)],
        "steps_per_second": 10.0,
        "completed_steps": 600,
        "final_train_loss": 1.0,
        "strict_development": {
            "loss": 2.7,
            "public_correct_examples": 3,
            "syntax_valid_rate": 0.9,
            "length_match_rate": 0.8,
            "support_invalid_count": 0,
        },
        "maximum_reported_component_sum_error": 0.0,
        "maximum_float32_component_sum_error": 0.0,
        "maximum_objective_total_error": 0.0,
    }


def test_stage2a_pair_fails_closed_on_common_draw_change(tmp_path: Path) -> None:
    analyzer = load(
        SCRIPTS / "analyze-nextlat-formulation-p1-stage2a.py",
        "nf_stage2a_analyzer_test",
    )
    full_path = tmp_path / "full.py"
    zero_path = tmp_path / "zero.py"
    zero_path.write_text("LATENT_LOSS_WEIGHT = 0.0\nDECODER_KL_WEIGHT = 0.0\n")
    full_path.write_text("LATENT_LOSS_WEIGHT = 0.1\nDECODER_KL_WEIGHT = 0.03\n")
    full = side("nextlat-full")
    zero = side("nextlat-zero")
    full["task"]["source"] = "full.py"
    zero["task"]["source"] = "zero.py"
    record = analyzer.paired_record(tmp_path, full, zero, 5)
    assert (
        record["seed"] == 827
        and record["pair_contract_attestation"]["common_stochastic_draws"]
    )
    changed = side("nextlat-zero", "different")
    changed["task"]["source"] = "zero.py"
    with pytest.raises(ValueError, match="common stochastic draws differ"):
        analyzer.paired_record(tmp_path, full, changed, 5)


def test_muon_materializer_is_conditional_and_never_launches(tmp_path: Path) -> None:
    materializer = load(
        SCRIPTS / "materialize-nextlat-formulation-p1-muon-sensitivity.py",
        "nf_muon_materializer_test",
    )
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis/formulation-stage2a-selection.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "selection_status": "stop",
                "advanced_count": 0,
                "advanced": [],
                "muon_sensitivity_materialization_eligible": False,
                "muon_sensitivity_job_launched": False,
                "confirmation_examples_accessed": 0,
                "ood_examples_accessed": 0,
            }
        )
    )
    with pytest.raises(ValueError, match="did not authorize"):
        materializer.materialize(tmp_path)
    assert not (tmp_path / "successors").exists()
    source = next(
        (STAGE1 / "submissions/formulation").glob("f20-*-full.py")
    ).read_text()
    transformed = materializer.transform(source)
    assert "torch.optim.Muon(" in transformed and "launch" not in transformed
