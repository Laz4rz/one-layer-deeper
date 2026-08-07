#!/usr/bin/env python3
"""Upload one completed proper-eval result as a separate W&B run."""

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
        print("W&B upload disabled")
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
        "sampling_draws": result.get("sampling_draws", 1),
        "sampling_seed": result.get("sampling_seed"),
        "validation_draws": result["validation_draws"],
        "corruption_seed": result["corruption_seed"],
        "paired_corruption_contract": result["paired_corruption_contract"],
        "paired_sampling_contract": result.get("paired_sampling_contract"),
        **result["run_config"],
    }
    metrics: dict[str, int | float] = {
        "score/official_mean_exact_accuracy": result["score"][
            "official_mean_exact_accuracy"
        ],
        "score/strict_mean_exact_accuracy": result["score"][
            "strict_mean_exact_accuracy"
        ],
        "score/length_mean_exact_accuracy": result["score"][
            "length_mean_exact_accuracy"
        ],
        "score/normalized_edit_mean_accuracy": result["score"][
            "normalized_edit_mean_accuracy"
        ],
    }
    for split, split_result in result["splits"].items():
        sample = split_result["sample"]
        sampling = split_result.get("sampling_validation")
        sampling_metrics = sampling["metrics"] if sampling is not None else None

        def sampled_metric(name: str):
            if sampling_metrics is not None:
                return sampling_metrics[name]["mean"]
            return sample[name]

        diffusion = split_result["diffusion_validation"]["metrics"]
        metrics.update(
            {
                f"score/{split}_official_exact_accuracy": sampled_metric(
                    "official_exact_accuracy"
                ),
                f"score/{split}_strict_exact_accuracy": sampled_metric(
                    "strict_exact_accuracy"
                ),
                f"score/{split}_suffix_only_correct": sample[
                    "suffix_only_correct"
                ],
                f"score/{split}_length_exact_accuracy": sampled_metric(
                    "length_exact_accuracy"
                ),
                f"score/{split}_normalized_edit_accuracy": sampled_metric(
                    "normalized_edit_accuracy"
                ),
                f"diagnostic/{split}_unique_raw_outputs": sample[
                    "unique_raw_outputs"
                ],
                f"proper_eval/{split}_gidd_loss": diffusion["gidd_loss"]["mean"],
                f"proper_eval/{split}_gidd_loss_mc_sem": diffusion["gidd_loss"][
                    "mc_sem"
                ],
                f"proper_eval/{split}_denoise_masked_cross_entropy": diffusion[
                    "denoise_masked_cross_entropy"
                ]["mean"],
                f"proper_eval/{split}_denoise_masked_token_accuracy": diffusion[
                    "denoise_masked_token_accuracy"
                ]["mean"],
                f"proper_eval/{split}_denoise_all_cross_entropy": diffusion[
                    "denoise_all_cross_entropy"
                ]["mean"],
                f"proper_eval/{split}_denoise_all_token_accuracy": diffusion[
                    "denoise_all_token_accuracy"
                ]["mean"],
                f"proper_eval/{split}_denoise_answer_eos_cross_entropy": diffusion[
                    "denoise_answer_eos_cross_entropy"
                ]["mean"],
                f"proper_eval/{split}_denoise_answer_eos_token_accuracy": diffusion[
                    "denoise_answer_eos_token_accuracy"
                ]["mean"],
                f"proper_eval/{split}_denoise_pad_cross_entropy": diffusion[
                    "denoise_pad_cross_entropy"
                ]["mean"],
                f"proper_eval/{split}_denoise_pad_token_accuracy": diffusion[
                    "denoise_pad_token_accuracy"
                ]["mean"],
                f"proper_eval/{split}_denoise_corrupted_answer_eos_cross_entropy": diffusion[
                    "denoise_corrupted_answer_eos_cross_entropy"
                ]["mean"],
                f"proper_eval/{split}_denoise_corrupted_answer_eos_token_accuracy": diffusion[
                    "denoise_corrupted_answer_eos_token_accuracy"
                ]["mean"],
                f"proper_eval/{split}_denoise_corrupted_pad_cross_entropy": diffusion[
                    "denoise_corrupted_pad_cross_entropy"
                ]["mean"],
                f"proper_eval/{split}_denoise_corrupted_pad_token_accuracy": diffusion[
                    "denoise_corrupted_pad_token_accuracy"
                ]["mean"],
            }
        )

    tags = [
        "proper-eval",
        str(result["run_config"].get("DIFFUSION_ENDPOINT", "unknown-endpoint")),
        "strict-decoding",
        "paired-sampling",
        "paired-corruption",
        str(result["run_config"].get("MODEL_SIZE", "unknown-size")),
    ]
    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=f"{group}-{run_id}",
        id=wandb_id,
        resume="allow",
        job_type="checkpoint-proper-eval",
        tags=tags,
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
        run.summary["sampling_mc_draws"] = result.get("sampling_draws", 1)
        run.summary["validation_mc_draws"] = result["validation_draws"]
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
