# Loopholing p1 parameter scaling on E2–E5 and M1–M5

Status: planned

## Hypothesis

The Easy1-selected Loopholing p1 configuration may underfit harder tasks because
its 681K-parameter backbone is too small. Holding the endpoint, objective,
optimizer, wall-clock budget, seed, and sampler contract fixed while varying
only width should show whether train fit or held-out accuracy improves
systematically with capacity. If the 2.10M- and 7.29M-parameter variants do not
improve over 681K, insufficient parameter count is not the primary bottleneck
under this training budget. The 267K variant tests whether the selected model
was already larger than necessary.

## Contract

- Tasks: E2–E5 and M1–M5. Easy tasks train for 60 seconds; Medium tasks train
  for 600 seconds, matching their manifests.
- Model family: Loopholing DLMS, uniform p1 endpoint, depth 2, widths
  `64/128/256/512`, respectively `1/2/4/8` heads. The expected model-state
  sizes from the E1 grid are approximately 267K, 681K, 2.10M, and 7.29M.
- Fixed optimization: LR `3e-3`, PAD loss weight `0`, batch 256, seed 74,
  AdamW and schedule settings identical to the E1-selected run.
- Canvas lengths are `5/6/6/6/7/7/7/9/7` for E2/E3/E4/E5/M1/M2/M3/M4/M5.
  Each retains answer, internal EOS, and at least one terminal PAD position at
  the configured maximum prompt length.
- Denoising budgets are `10/11/12/11/12/14/13/21/15`, respectively. This is
  the maximum generated suffix length for each task, allowing one p1 adaptive
  token update per denoiser call. Both adaptive and native ancestral sampling
  use the same task budget.
- Training uses only each task's train split. Evaluation occurs after training
  on the complete train, public ID/test, and public OOD splits. Public held-out
  labels do not enter optimization.
- One seed is a capacity diagnostic, not an uncertainty estimate. LR remains
  fixed to isolate width; the experiment does not identify each width's
  individually optimal LR.
- Four Slurm nodes run concurrently, one width per 8×H100 node. Each node runs
  its nine task cells with at most eight one-GPU workers.

## Planned evidence

Preserve immutable source/config snapshots, checksums, Slurm and per-run logs,
checkpoints, result JSONs, W&B runs, exact-value TSVs, and SVG/PNG figures.
Figures show adaptive train/ID/OOD accuracy against parameter count, both-
sampler task×size heatmaps, and optimization diagnostics. The result note will
state whether capacity changed train fit and held-out accuracy, compare that
with the hypothesis, identify failures, and retain the one-seed/fixed-LR caveat.

## Result note

Pending.
