# One Layer Deeper experiment journal

Append-only notes for One Layer Deeper experiments on the Arcee H100 cluster.
Each milestone records the hypothesis, immutable source/config snapshots, Slurm
job and run directory, essential numerical results, comparison with the
hypothesis, and the resulting decision.

## 2026-08-03 — Provided AdamW baseline matrix

### Hypothesis and purpose

The provided one-block AdamW Transformer should establish a reproducible local
floor across the five public Easy and five public Medium tasks. We expect it to
perform best on the fixed-modulus Easy tasks and to weaken as modulus diversity,
modulus size, and held-out squaring depth increase. This milestone is a vanilla
reference for judging later logging-only changes; W&B scaffolding should not
change its training trajectories or final metrics.

### Run contract

- Submission: `submissions/baseline_adamw/submission.py`, snapshotted into the
  run directory.
- Manifests: public `h100_easy_e1`–`e5` and `h100_medium_m1`–`m5`, snapshotted
  into the run directory.
- Runtime: Python 3.13.5, PyTorch 2.12.1+cu130, NumPy 2.5.0,
  jsonargparse 4.49.0.
- Hardware: one Arcee node with eight H100s; each evaluator process receives
  exactly one visible GPU.
- Data: evaluator-owned public datasets generated once under
  `/fsx/mikolaj/data/one-layer-deeper/data/generated`.
- Metrics: evaluator console logs, structured metrics, split results, depth
  profiles, and final `RESULT_JSON`; W&B disabled.
- Attempt 1: Slurm job `17930`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/vanilla-20260803-221946`.
  Cancelled after 2m22s because each worker step inherited the full 512 GB job
  memory request, so Slurm ran only one of eight GPU workers. Artifacts retained.
- Corrected run: Slurm job `17931`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/vanilla-20260803-224459`.
  Each worker step explicitly requests 64 GB so eight one-GPU workers can run
  concurrently. Completed successfully in 11m22s; all ten task exit codes were
  zero.

### Artifact contract

- `baseline-node.sbatch` and `run-baseline-worker.sh`: submitted launcher
  snapshots.
- `configs/`: the ten manifest/submission pairings and execution order.
- `benchmark/manifests/` and `submissions/`: immutable evaluator-input
  snapshots.
- `logs/<task>.log`: complete per-task stdout/stderr.
- `results/<task>.json`: extracted final evaluator result.
- `status/<task>.exit-code`: independent task status.

### Results and hypothesis comparison

| Task | Mean exact accuracy | Test | OOD | Training steps |
| --- | ---: | ---: | ---: | ---: |
| e1 | 1.3333% | 2.6667% | 0.0000% | 353 |
| e2 | 0.5000% | 0.0000% | 1.0000% | 1,024 |
| e3 | 1.1875% | 1.2500% | 1.1250% | 1,645 |
| e4 | 0.3646% | 0.3125% | 0.4167% | 3,241 |
| e5 | 0.2083% | 0.2500% | 0.1667% | 2,431 |
| m1 | 0.0667% | 0.0333% | 0.1000% | 56,890 |
| m2 | 0.0822% | 0.0444% | 0.1200% | 67,913 |
| m3 | 0.2708% | 0.2083% | 0.3333% | 53,226 |
| m4 | 0.0611% | 0.1000% | 0.0222% | 66,688 |
| m5 | 0.1333% | 0.1000% | 0.1667% | 67,484 |

The Easy mean score was 0.7188%, versus 0.1228% for Medium (5.85x
higher), so the broad Easy-over-Medium hypothesis held. The fine-grained
difficulty ordering did not: e1 was best, but e3 outperformed e2, while m3 was
the strongest Medium task. No task certified even the first depth rung on the
standard or OOD-n ladders. This baseline is therefore a reproducible but weak
floor rather than evidence of robust iterative generalization.

### Decision

Use job `17931` and its ten result JSON files as the vanilla reference. The next
milestone may add minimal W&B scaffolding, with trajectories and final metrics
compared against these artifacts. Treat job `17930` only as launcher-debugging
evidence, not as a scientific baseline.
