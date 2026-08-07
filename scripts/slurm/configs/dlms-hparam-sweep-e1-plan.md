# Easy1 DLMS hyperparameter sweep

Status: planned

## Hypothesis

A moderate PAD loss weight should improve completion length and strict held-out
accuracy without letting trailing PAD tokens dominate the objective. Loopholing
may improve iterative denoising at matched architecture and compute, especially
under the native ancestral sampler, but its extra self-conditioning pass may
reduce optimizer steps completed within the 60-second training budget.

## Contract

- Endpoint: masked p0.
- Implementations: plain DLMS and Loopholing DLMS.
- One training seed: 74.
- Full Cartesian sweep over learning rate, width, depth, and PAD loss weight.
- Sequential inference budget: 10 denoiser calls, matching the maximum Easy1
  generated suffix length. Parallel argmax remains a labelled one-call reference.
- Evaluation: strict exact accuracy on all 600 train, 150 ID/test, and 100 OOD
  examples. Test and OOD are evaluation-only and never enter optimization.
- Loss evidence: total, PAD weighted/unweighted, non-PAD, digit, and EOS loss
  trajectories against optimizer step and wall time.

## Result note

Pending. Record the essential result, comparison with the hypothesis, failures,
and selected follow-up configurations after the sweep completes.
