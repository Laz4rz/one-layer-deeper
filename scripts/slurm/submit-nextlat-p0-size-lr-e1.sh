#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_dir="${DATA_DIR:-/fsx/mikolaj/data/one-layer-deeper/data/generated}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
sanity_root="${P0_SANITY_ROOT:?P0_SANITY_ROOT must point to the passed p0 sanity run}"
p1_root="${P1_CAMPAIGN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-size-lr-e1-20260808T043048Z}"
run_name="${1:-nextlat-p0-size-lr-e1-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$data_dir/.one-layer-public-v1.complete" ]] || { echo "missing dataset marker" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ -f "$sanity_root/results/sanity-summary.json" ]] || { echo "missing p0 sanity summary" >&2; exit 1; }
[[ -f "$sanity_root/status/post-run-verification.json" ]] || { echo "missing p0 sanity verification" >&2; exit 1; }
[[ -f "$p1_root/results/campaign-summary.json" && -f "$p1_root/results/run-records.json" ]] || { echo "missing completed p1 campaign" >&2; exit 1; }
prerequisite_json=$("$venv_dir/bin/python" "$script_dir/verify-nextlat-prerequisites.py" \
  --p0-sanity-root "$sanity_root" --p1-campaign-root "$p1_root")
[[ ! -e "$run_root" ]] || { echo "run already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{checkpoints,configs,env/runs,inputs,logs/runs,manifests,results/runs,scripts,status/runs,submissions,telemetry/components,telemetry/gpu,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
ln -s "$data_dir" "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$repo_dir/submissions/nextlat_dlms_p0/submission.py" "$run_root/inputs/nextlat-base.py"
cp "$repo_dir/submissions/dlms/submission.py" "$run_root/inputs/plain-dlms-base.py"
cp "$repo_dir/submissions/loopholing_dlms/submission.py" "$run_root/inputs/loopholing-base.py"
cp "$sanity_root/results/sanity-summary.json" "$run_root/inputs/p0-sanity-summary.json"
cp "$sanity_root/status/post-run-verification.json" "$run_root/inputs/p0-sanity-verification.json"
cp "$sanity_root/env/immutable-sha256.txt" "$run_root/inputs/p0-sanity-immutable-sha256.txt"
cp "$sanity_root/env/final-output-sha256.txt" "$run_root/inputs/p0-sanity-final-output-sha256.txt"
cp "$p1_root/results/campaign-summary.json" "$run_root/inputs/p1-campaign-summary.json"
cp "$p1_root/results/run-records.json" "$run_root/inputs/p1-run-records.json"
cp "$p1_root/results/selection.json" "$run_root/inputs/p1-selection.json"
cp "$p1_root/status/post-run-verification.json" "$run_root/inputs/p1-post-run-verification.json"
cp "$p1_root/env/immutable-sha256.txt" "$run_root/inputs/p1-immutable-sha256.txt"
cp "$p1_root/env/final-output-sha256.txt" "$run_root/inputs/p1-final-output-sha256.txt"
cp "$script_dir/nextlat-size-lr-telemetry.py" "$run_root/scripts/"
cp "$script_dir/verify-nextlat-prerequisites.py" "$run_root/scripts/"
cp "$script_dir/analyze-nextlat-p0-size-lr-e1.py" "$run_root/scripts/"
cp "$script_dir/run-nextlat-size-lr-worker.sh" "$run_root/scripts/"
cp "$script_dir/nextlat-p0-size-lr-e1.sbatch" "$run_root/scripts/"
cp "$script_dir/configs/nextlat-size-lr-e1.tsv" "$run_root/configs/sizes.tsv"
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

# Close the verification/copy race and retain a machine-readable prerequisite attestation.
prerequisite_json_after=$("$venv_dir/bin/python" "$script_dir/verify-nextlat-prerequisites.py" \
  --p0-sanity-root "$sanity_root" --p1-campaign-root "$p1_root")
[[ "$prerequisite_json_after" == "$prerequisite_json" ]] || {
  echo "prerequisite artifacts changed while snapshotting" >&2
  exit 1
}
printf '%s\n' "$prerequisite_json_after" > "$run_root/env/prerequisite-verification.json"
cmp "$sanity_root/results/sanity-summary.json" "$run_root/inputs/p0-sanity-summary.json"
cmp "$sanity_root/status/post-run-verification.json" "$run_root/inputs/p0-sanity-verification.json"
cmp "$sanity_root/env/immutable-sha256.txt" "$run_root/inputs/p0-sanity-immutable-sha256.txt"
cmp "$sanity_root/env/final-output-sha256.txt" "$run_root/inputs/p0-sanity-final-output-sha256.txt"
cmp "$p1_root/results/campaign-summary.json" "$run_root/inputs/p1-campaign-summary.json"
cmp "$p1_root/results/run-records.json" "$run_root/inputs/p1-run-records.json"
cmp "$p1_root/results/selection.json" "$run_root/inputs/p1-selection.json"
cmp "$p1_root/status/post-run-verification.json" "$run_root/inputs/p1-post-run-verification.json"
cmp "$p1_root/env/immutable-sha256.txt" "$run_root/inputs/p1-immutable-sha256.txt"
cmp "$p1_root/env/final-output-sha256.txt" "$run_root/inputs/p1-final-output-sha256.txt"

RUN_ROOT="$run_root" "$venv_dir/bin/python" - <<'PY'
from __future__ import annotations
import csv
import json
import os
from pathlib import Path

root = Path(os.environ["RUN_ROOT"])
base = (root / "inputs" / "nextlat-base.py").read_text()
base_manifest = json.loads((root / "inputs" / "h100_easy_e1.pinned-official.json").read_text())
expected_commit = "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f"
assert (root / "evaluator" / ".official-contract-commit").read_text().strip() == expected_commit
assert base_manifest["runtime"]["total_training_time_seconds"] == 60
assert base_manifest["data"]["seed"] == 45
assert base.count('ENDPOINT = "p0"') == 1


def exactly(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one {old!r}, found {source.count(old)}")
    return source.replace(old, new)


plain = (root / "inputs" / "plain-dlms-base.py").read_text()
plain = exactly(plain, 'ENDPOINT = "p1"', 'ENDPOINT = "p0"')
plain = exactly(plain, 'IMPLEMENTATION = "dlms"', 'IMPLEMENTATION = "dlms_p0_control"')
(root / "submissions" / "control-dlms-p0.py").write_text(plain)
loopholing = (root / "inputs" / "loopholing-base.py").read_text()
loopholing = exactly(loopholing, 'ENDPOINT = "p1"', 'ENDPOINT = "p0"')
loopholing = exactly(
    loopholing,
    'IMPLEMENTATION = "loopholing_dlms"',
    'IMPLEMENTATION = "loopholing_dlms_p0_control"',
)
(root / "submissions" / "control-loopholing-p0.py").write_text(loopholing)

sizes = []
with (root / "configs" / "sizes.tsv").open(newline="") as handle:
    for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t", fieldnames=("size_id", "num_blocks", "d_model", "num_heads", "size_order")):
        row = {key: value.strip() for key, value in row.items()}
        assert int(row["d_model"]) % int(row["num_heads"]) == 0
        sizes.append(row)
assert len(sizes) == 4

seeds = (74, 101, 211, 307, 401)
for seed in seeds:
    manifest = json.loads(json.dumps(base_manifest))
    manifest["runtime"]["seeds"] = [seed]
    path = root / "manifests" / f"h100_easy_e1-seed{seed}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")

learning_rates = (
    ("lr3em4", "3e-4"),
    ("lr1em3", "1e-3"),
    ("lr3em3", "3e-3"),
)
fields = (
    "run_id", "role", "pair_id", "seed", "variant", "size_id",
    "num_blocks", "d_model", "num_heads", "learning_rate",
    "latent_weight", "kl_weight", "source", "manifest",
)
screen = []
replication_candidates = []
pair_index = 0
for size in sizes:
    for lr_id, lr in learning_rates:
        pair_id = f'{size["size_id"]}-{lr_id}'
        sources = {}
        for variant, latent_weight, kl_weight in (
            ("nextlat-zero", "0.0", "0.0"),
            ("nextlat-full", "1.0", "1.0"),
        ):
            source = base
            replacements = (
                ("D_MODEL = 256", f'D_MODEL = {size["d_model"]}'),
                ("NUM_BLOCKS = 4", f'NUM_BLOCKS = {size["num_blocks"]}'),
                ("NUM_HEADS = 4", f'NUM_HEADS = {size["num_heads"]}'),
                ("LEARNING_RATE = 3e-4", f"LEARNING_RATE = {lr}"),
                ("LATENT_LOSS_WEIGHT = 1.0", f"LATENT_LOSS_WEIGHT = {latent_weight}"),
                ("DECODER_KL_WEIGHT = 1.0", f"DECODER_KL_WEIGHT = {kl_weight}"),
            )
            for old, new in replacements:
                if source.count(old) != 1:
                    raise ValueError(f"expected exactly one {old!r}")
                source = source.replace(old, new)
            source_rel = f"submissions/{pair_id}-{variant}.py"
            (root / source_rel).write_text(source)
            sources[variant] = source_rel

        # Rotate launch order so one treatment is not permanently tied to lower GPU slots.
        variant_order = ("nextlat-zero", "nextlat-full") if pair_index % 2 == 0 else ("nextlat-full", "nextlat-zero")
        for variant in variant_order:
            weight = "0.0" if variant == "nextlat-zero" else "1.0"
            screen.append({
                "run_id": f"screen-{pair_id}-{variant}-s74", "role": "screen",
                "pair_id": pair_id, "seed": "74", "variant": variant,
                "size_id": size["size_id"], "num_blocks": size["num_blocks"],
                "d_model": size["d_model"], "num_heads": size["num_heads"],
                "learning_rate": lr, "latent_weight": weight, "kl_weight": weight,
                "source": sources[variant], "manifest": "manifests/h100_easy_e1-seed74.json",
            })
        for seed in seeds[1:]:
            for variant in ("nextlat-zero", "nextlat-full"):
                weight = "0.0" if variant == "nextlat-zero" else "1.0"
                replication_candidates.append({
                    "run_id": f"rep-{pair_id}-{variant}-s{seed}", "role": "replication",
                    "pair_id": pair_id, "seed": str(seed), "variant": variant,
                    "size_id": size["size_id"], "num_blocks": size["num_blocks"],
                    "d_model": size["d_model"], "num_heads": size["num_heads"],
                    "learning_rate": lr, "latent_weight": weight, "kl_weight": weight,
                    "source": sources[variant], "manifest": f"manifests/h100_easy_e1-seed{seed}.json",
                })
        pair_index += 1

screen.extend((
    {
        "run_id": "control-dlms-p0-s74", "role": "control", "pair_id": "context-control",
        "seed": "74", "variant": "dlms-p0", "size_id": "b4d256h4", "num_blocks": "4",
        "d_model": "256", "num_heads": "4", "learning_rate": "3e-4",
        "latent_weight": "-", "kl_weight": "-", "source": "submissions/control-dlms-p0.py",
        "manifest": "manifests/h100_easy_e1-seed74.json",
    },
    {
        "run_id": "control-loopholing-p0-s74", "role": "control", "pair_id": "context-control",
        "seed": "74", "variant": "loopholing-p0", "size_id": "b4d256h4", "num_blocks": "4",
        "d_model": "256", "num_heads": "4", "learning_rate": "3e-4",
        "latent_weight": "-", "kl_weight": "-", "source": "submissions/control-loopholing-p0.py",
        "manifest": "manifests/h100_easy_e1-seed74.json",
    },
))
assert len(screen) == 26
assert len(replication_candidates) == 96
for name, rows in (("screen-tasks.tsv", screen), ("replication-candidates.tsv", replication_candidates)):
    with (root / "configs" / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

prespecification = {
    "end_goal": "Determine whether absorbing-endpoint p0 NextLat latent/KL auxiliary learning improves official-shaped Easy E1 diffusion fit or strict held-out ID accuracy under a 60-second H100 budget, and compare it descriptively with the completed p1 campaign.",
    "endpoint": "p0",
    "official_evaluator_commit": expected_commit,
    "screen_seed": 74,
    "replication_seeds": [101, 211, 307, 401],
    "data_manifest_seed_field": 45,
    "training_budget_seconds": 60,
    "grid": {
        "sizes": sizes,
        "learning_rates": [lr for _, lr in learning_rates],
        "treatments": {"nextlat-full": [1.0, 1.0], "nextlat-zero": [0.0, 0.0]},
    },
    "pairing": "Within each size/LR/seed, sources differ only in LATENT_LOSS_WEIGHT and DECODER_KL_WEIGHT; evaluator seed and all stochastic draws are common.",
    "selection_rule": "Lexicographically maximize common-seed posthoc ID test fields: full-zero public exact correct, full public exact correct, full-zero extracted-answer exact correct, full extracted-answer exact correct, negative full sampled-token loss, then negative prespecified grid order. OOD is forbidden for selection.",
    "promotion_rule": "Across four fresh seeds, require positive mean full-zero strict ID-test public exact accuracy, strictly positive deltas on at least 3/4 seeds, and more aggregate ID-test correct examples. OOD is contextual only.",
    "controls": "Materialized plain p0 DLMS and p0 Loopholing run once at seed 74 as unmatched contextual sanity controls; they are excluded from sweep selection.",
    "sanity_gate": "The copied p0 sanity summary and verification must both report passed before this launcher creates or submits the sweep.",
    "endpoint_comparison": "The completed p1 campaign summary, selection, verification, and run records are byte-snapshotted before submission. p0 selection remains ID-only and independent; OOD is contextual in all endpoint comparisons.",
    "telemetry": "Pinned official runner wrapped only to retain model/checkpoint and sample already-computed objective diagnostics every 25 steps; posthoc train/test/OOD use common deterministic diagnostic seeds.",
}
(root / "configs" / "prespecification.json").write_text(json.dumps(prespecification, indent=2, sort_keys=True) + "\n")
PY

# Validate pair matching, manifests, and standalone syntax before freezing inputs.
RUN_ROOT="$run_root" "$venv_dir/bin/python" - <<'PY'
from __future__ import annotations
import ast
import csv
import json
import os
from pathlib import Path

root = Path(os.environ["RUN_ROOT"])
with (root / "configs" / "screen-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
by_pair = {}
for task in tasks:
    if task["role"] == "screen":
        by_pair.setdefault(task["pair_id"], {})[task["variant"]] = task
assert len(by_pair) == 12
for pair_id, variants in by_pair.items():
    zero = (root / variants["nextlat-zero"]["source"]).read_text().splitlines()
    full = (root / variants["nextlat-full"]["source"]).read_text().splitlines()
    differences = [(a, b) for a, b in zip(zero, full, strict=True) if a != b]
    assert differences == [
        ("LATENT_LOSS_WEIGHT = 0.0", "LATENT_LOSS_WEIGHT = 1.0"),
        ("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 1.0"),
    ], (pair_id, differences)
for path in sorted((root / "submissions").glob("*.py")):
    source = path.read_text()
    assert source.count('ENDPOINT = "p0"') == 1, path
    ast.parse(source, filename=str(path))
for seed in (74, 101, 211, 307, 401):
    manifest = json.loads((root / "manifests" / f"h100_easy_e1-seed{seed}.json").read_text())
    assert manifest["runtime"]["seeds"] == [seed]
    assert manifest["runtime"]["total_training_time_seconds"] == 60
print(json.dumps({"matched_pairs": len(by_pair), "standalone_sources": len(list((root / "submissions").glob("*.py"))), "manifests": 5}))
PY

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_dir=$official_dir"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "data=$data_dir"
  echo "data_link=$(readlink "$run_root/evaluator/data/generated")"
  echo "venv=$venv_dir"
  echo "p0_sanity_root=$sanity_root"
  echo "p0_sanity_summary_sha256=$(sha256sum "$run_root/inputs/p0-sanity-summary.json" | cut -d' ' -f1)"
  echo "p1_campaign_root=$p1_root"
  echo "p1_campaign_summary_sha256=$(sha256sum "$run_root/inputs/p1-campaign-summary.json" | cut -d' ' -f1)"
  echo "host=$(hostname)"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
git -C "$repo_dir" diff > "$run_root/env/local-worktree.diff"
find "$run_root/evaluator" "$run_root/configs" "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" "$run_root/submissions" \
  -type f -print0 | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/pre-submit-immutable-verify.txt"

submit_command=(sbatch --parsable
  --output="$run_root/logs/slurm-%j.out"
  --error="$run_root/logs/slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-p0-size-lr-e1.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/submit-command.txt"
printf '\n' >> "$run_root/status/submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"
echo "Submitted Slurm job $job_id"
echo "Run root: $run_root"
