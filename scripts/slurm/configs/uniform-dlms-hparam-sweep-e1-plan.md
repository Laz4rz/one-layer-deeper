# Easy1 uniform-p1 DLMS hyperparameter sweep

Status: planned

## Hypothesis

With the same 60-second training budget and architecture/LR/PAD-weight grid as
the masked-p0 sweep, uniform-p1 diffusion will trade the p0 mask prior's
one-position refinement for a fully stochastic answer canvas. The matched
comparison tests whether that endpoint changes fitting, ID accuracy, OOD
accuracy, or Loopholing's value under native iterative sampling.

## Contract

- Endpoint: uniform p1, with time conditioning enabled.
- Implementations: plain DLMS and Loopholing DLMS.
- One training seed: 74.
- Full Cartesian sweep over learning rate, width, depth, and PAD loss weight.
- Ten native denoiser transitions under ancestral and adaptive sampling.
- Evaluation: strict exact accuracy on all 600 train, 150 ID/test, and 100 OOD
  examples. Test and OOD are evaluation-only and never enter optimization.
- Loss evidence: total, PAD weighted/unweighted, non-PAD, digit, and EOS loss
  trajectories against optimizer step and wall time.

## Result note

Pending. Record the essential result, comparison with the masked-p0 sweep,
failures, and selected follow-up configurations after the sweep completes.
