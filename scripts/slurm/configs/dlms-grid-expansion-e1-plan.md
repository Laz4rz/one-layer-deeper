# Easy1 DLMS learning-rate and model-size expansion

Status: planned

## Hypothesis

The original four-rate, nine-architecture sweeps are too sparse to identify
the optimization boundary or distinguish monotone capacity trends from
isolated one-seed fluctuations. Extending both ends of the learning-rate range
and both ends of the width range should reveal where training fit collapses,
whether larger models need systematically different rates, and whether p0,
p1, plain DLMS, and Loopholing have consistent response surfaces.

## Contract

- Reuse all 576 completed training cells from the masked-p0 and uniform-p1
  sweeps; do not retrain overlapping configurations.
- New learning rates: `1e-5`, `3e-5`, `1e-2`, and `3e-2`.
- New widths: `64` and `1024`, each at depths `2`, `4`, and `8`.
- Completed rectangular analysis grid: endpoints `p0/p1` × implementations
  plain/Loopholing × eight learning rates × five widths × three depths × four
  PAD loss weights = 1,920 cells.
- Incremental training workload: 1,344 cells, seed 74, batch 256, and the same
  60-second wall-time budget.
- Evaluation uses the common native ancestral and adaptive samplers with ten
  denoiser transitions on the complete 600 train, 150 ID/test, and 100 OOD
  splits. Test and OOD remain evaluation-only.
- Slurm runs eight one-GPU cells per 8×H100 node with at most four nodes
  concurrently.

## Planned evidence

The final analysis merges the two completed base runs with this incremental
run and retains exact TSV provenance. Publication figures include shared-scale
learning-rate response curves, accuracy heatmaps, Loopholing-minus-plain
heatmaps, p1-minus-p0 heatmaps, parameter-count scaling frontiers, and selected
raw loss/throughput diagnostics. Every figure identifies the endpoint,
sampler, split, seed count, aggregation, and whether selection used ID data.

## Result note

Pending. Record fit boundaries, stable trends, failure cells, comparison with
the hypothesis, and follow-up configurations only after the merged grid is
complete.
