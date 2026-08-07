#!/usr/bin/env python3
"""Log one paired uniform-p1 checkpoint evaluation to W&B."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    args = _parse_args()
    mode = os.environ.get("WANDB_MODE", "disabled")
    if mode == "disabled":
        print("W&B logging disabled")
        return

    import wandb

    result = _load_json(args.result)
    run_id = str(result["run_id"])
    run_dir = Path(os.environ.get("RUN_DIR", args.result.parent.parent))
    group = os.environ.get("WANDB_RUN_GROUP", run_dir.name)
    project = os.environ.get("WANDB_PROJECT", "one-layer-deeper")
    entity = os.environ.get("WANDB_ENTITY") or None
    wandb_id = hashlib.sha256(f"{group}:{run_id}".encode()).hexdigest()[:8]
    config = {
        "source_run_id": run_id,
        "manifest": result["manifest"],
        "seed": result["seed"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "submission_sha256": result["submission_sha256"],
        "model_state_elements": result["model_state_elements"],
        "diffusion_endpoint": result["diffusion_endpoint"],
        "time_conditioning": result["time_conditioning"],
        "sampling_draws": result["sampling_draws"],
        "sampling_seed": result["sampling_seed"],
        "corruption_draws": result["corruption_draws"],
        "corruption_seed": result["corruption_seed"],
        "paired_sampling_contract": result["paired_sampling_contract"],
        "paired_corruption_contract": result["paired_corruption_contract"],
        **result["run_config"],
    }
    metrics: dict[str, int | float] = {
        "score/official_mean_exact_accuracy": result["score"][
            "official_exact_accuracy"
        ],
        "score/strict_mean_exact_accuracy": result["score"][
            "strict_exact_accuracy"
        ],
        "score/length_mean_exact_accuracy": result["score"][
            "length_exact_accuracy"
        ],
        "score/normalized_edit_mean_accuracy": result["score"][
            "normalized_edit_accuracy"
        ],
        "score/heldout_gidd_loss": result["score"]["heldout_gidd_loss"],
    }
    for split, split_result in result["splits"].items():
        sampling = split_result["sampling_validation"]["metrics"]
        diffusion = split_result["diffusion_validation"]["metrics"]
        for metric in (
            "official_exact_accuracy",
            "strict_exact_accuracy",
            "length_exact_accuracy",
            "normalized_edit_accuracy",
            "digit_accuracy_given_correct_length",
        ):
            value = sampling[metric]["mean"]
            sem = sampling[metric]["mc_sem"]
            if value is not None:
                metrics[f"sampling/{split}_{metric}"] = value
            if sem is not None:
                metrics[f"sampling/{split}_{metric}_mc_sem"] = sem
        for metric in (
            "gidd_loss",
            "denoise_all_cross_entropy",
            "denoise_all_token_accuracy",
            "denoise_replacement_selected_cross_entropy",
            "denoise_replacement_selected_token_accuracy",
            "denoise_changed_cross_entropy",
            "denoise_changed_token_accuracy",
        ):
            value = diffusion[metric]["mean"]
            sem = diffusion[metric]["mc_sem"]
            if value is not None:
                metrics[f"proper_eval/{split}_{metric}"] = value
            if sem is not None:
                metrics[f"proper_eval/{split}_{metric}_mc_sem"] = sem

    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=f"{group}-{run_id}",
        id=wandb_id,
        resume="allow",
        job_type="p1-checkpoint-paired-eval",
        tags=[
            "proper-eval",
            "uniform-p1",
            "time-conditioned",
            "strict-decoding",
            "paired-sampling",
            "paired-corruption",
            str(result["run_config"].get("MODEL_SIZE", "unknown-size")),
        ],
        config=config,
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")
        run.log(metrics)
        for key, value in metrics.items():
            run.summary[key] = value
        run.summary["single_training_seed"] = True
        run.summary["sampling_mc_draws"] = result["sampling_draws"]
        run.summary["corruption_mc_draws"] = result["corruption_draws"]
        result["wandb_url"] = run.url
        _write_json(args.result, result)
        run.save(
            str(args.result.resolve()),
            base_path=str(args.result.resolve().parent),
            policy="now",
        )
        run.save(
            str(args.log.resolve()),
            base_path=str(args.log.resolve().parent),
            policy="now",
        )
        print(f"W&B run: {run.url}", flush=True)


if __name__ == "__main__":
    main()
