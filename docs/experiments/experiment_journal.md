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

## 2026-08-03 — Post-run W&B scaffolding

### Hypothesis and purpose

Replaying evaluator-owned `structured_metrics` only after each task finishes
should make the exact vanilla trajectories, split metrics, and final scores
available in W&B without changing the time-limited training loop. A W&B-enabled
rerun should therefore match job `17931` up to normal run-to-run variation from
wall-clock-bounded step counts.

### Implementation contract

- The benchmark runner and `baseline_adamw/submission.py` remain unchanged.
- W&B is opt-in through `WANDB_MODE`; vanilla remains disabled by default.
- One W&B run is created per manifest and grouped by the Slurm run name.
- The uploader replays bounded training metrics, records final summaries, and
  attaches the original task log and result JSON.
- W&B upload failures are recorded separately and do not change a successful
  evaluator exit code.
- API credentials are inherited from the submission environment and are never
  stored in repository configs or run snapshots.

### Results and hypothesis comparison

- Run: Slurm job `17963`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/wandb-baseline-20260803-231158`.
- W&B: entity/project `arcee-ai/one-layer-deeper`, group
  `wandb-baseline-20260803-231158`.
- Preflight: replaying vanilla job `17931` task e1 in W&B offline mode
  completed successfully, including training history, split/final/depth
  summaries, and attached log/result files.
- Historical upload: all ten job `17931` results were replayed successfully to
  W&B group `vanilla-20260803-224459`; every
  `status/<task>.wandb-replay-exit-code` is zero. Run IDs are e1 `pcomriac`,
  e2 `sa6h1p8q`, e3 `gidib71v`, e4 `20g7v9h7`, e5 `97xzytw8`, m1
  `03et0x2l`, m2 `p6vrht7e`, m3 `5it8kehw`, m4 `hv9kkyvx`, and m5
  `d89qzbf0`.
- Cloud verification of e1 recovered the expected score 0.0133333, test
  accuracy 0.027, OOD accuracy 0, no certified depth, and both `e1.json` and
  `e1.log` as run files.
- Follow-up observability fix: evaluation, score, runtime, and depth values are
  logged once to run history in addition to run summary, enabling W&B panels
  across tasks. Existing runs are resumed in final-history-only mode so their
  training histories and files are not duplicated.
- Existing-run update: all ten final-history updates completed with exit status
  zero. Cloud verification of e1 found the expected evaluation/score/depth
  record at history step 5 and exactly five original training-loss rows, proving
  that the resume did not duplicate its training curve.

The historical plots are now available. Fresh job `17963` remains pending for
the instrumentation-vs-vanilla comparison.

### Decision

Run the same ten manifests with W&B enabled, then compare their structured
histories and final scores against job `17931`.

## 2026-08-04 — PDiff GIDD adaptation, e1 verification

### Hypothesis and purpose

The current PDiff masked-GIDD pipeline can be reproduced inside the official
submission boundary by keeping its prompt-plus-completion canvas internally and
using a final token-to-one-hot adapter only for evaluator output. On e1, the
corrected p0 constant-pi objective should remain finite and show a coherent
training trajectory rather than immediate overflow, NaN, or a flat random-loss
failure. Exact accuracy is secondary for this first integration gate.

### Implementation contract

- Submission: `submissions/diffusion_gidd/submission.py`.
- Source: the dirty PDiff working tree based on commit
  `a7c8e57b4f2775461e864389f32d49a030a8e508`; each relevant source/config file
  is copied into the immutable run directory with SHA-256 checksums.
- Model: PDiff bidirectional AdaLN DiT, 4 layers, width 256, 4 heads, SDPA,
  rotary positions, and disabled time conditioning.
- Diffusion process: absorbing masked diffusion, not uniform diffusion. For
  each clean completion token independently,
  `q(x_t | x_0) = (1 - t) delta(x_0) + t delta(MASK)`; the constant stationary
  distribution `pi` places all probability on the internal `MASK` symbol.
  Continuous times are sampled with PDiff's low-discrepancy scheme. The
  reproduced configuration disables explicit time conditioning, so the DiT
  uses a learned constant AdaLN condition even though corruption level `t`
  remains part of the objective.
- Training: the corrected structural-zero-safe constant-pi GIDD loss operates
  on a supervised completion canvas containing answer tokens, internal EOS,
  and PAD. Optimization uses the paper AdamW/cosine-warmup settings.
- Sampler: PDiff adaptive greedy top-1 unmasking. E1 begins with all 13 canvas
  positions masked and uses 13 reverse iterations at linearly decreasing times
  from `1 - eps` to `eps`. Each iteration predicts every unresolved position,
  selects the position whose best non-MASK token has the highest confidence,
  and commits that token's argmax. It is not multinomial, temperature-based, or
  a uniform reverse transition. Generated internal EOS determines the exposed
  answer length.
- Evaluation adapter: the sampler's discrete answer is placed into the
  evaluator-owned answer fields and exposed as one-hot logits; exact accuracy
  remains meaningful while evaluator cross-entropy is synthetic. During
  evaluation the model receives only `input_ids` and `attention_mask`; labels
  and target positions are applied by the evaluator only after forward returns.
- E1 split semantics: all examples use fixed `N=323`; train and test cover
  `t in {1, 2, 3}`, while OOD holds out `t=6`. An audit found no duplicated full
  prompt or `(x, t)` pair across train/test/OOD. Values of `x` do recur at
  different `t` (including 99 of 100 OOD examples), so OOD here means unseen
  time depth rather than unseen modulus or unseen base.
- Verification gate: one e1 H100 run with finite, non-degenerate training
  metrics and complete retained logs/results. Run identifiers and results will
  be appended after execution.
- Submitted run: Slurm job `18020`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-e1-20260804-001715`.
  It reached the first optimizer step, then failed evaluator validation because
  AdamW's scalar state was not CUDA-capturable. Artifacts are retained as
  launcher-debugging evidence only.
- Corrected run: Slurm job `18064`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-e1-20260804-003659`.
  AdamW now uses the evaluator-required CUDA `capturable` mode. The job
  completed successfully in 1m13s with exit code zero.

### Results and hypothesis comparison

| Step | Elapsed | GIDD loss | Sampled train exact accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 3.0s | 0.477 | 0.0% |
| 100 | 11.6s | 0.388 | 0.0% |
| 200 | 20.4s | 0.181 | 0.0% |
| 300 | 29.3s | 0.089 | 1.6% |
| 400 | 38.2s | 0.073 | 0.4% |
| 500 | 47.7s | 0.062 | 0.0% |
| 600 | 56.5s | 0.059 | 0.0% |
| 639 | 60.0s | 0.053 | 3.5% |

- The corrected p0 objective stayed finite for all 639 steps and fell from
  0.477 to 0.053, an 89% reduction. This supports the integration hypothesis
  and passes the non-degenerate-training verification gate.
- Test exact accuracy was 6.0% (9/150) and OOD exact accuracy was 6.0%
  (6/100), for a 6.0% mean score. The observed single-run score is 4.5x the
  vanilla e1 reference of 1.333%, but the small counts and single seed do not
  establish robust superiority. Neither run certified a depth rung.
- The model contained 4,071,476 persistent state elements and AdamW contained
  8,142,938 state elements after its first step. Evaluation finished in 3.13s.
- The complete result JSON, logs, source/config snapshots, and exit statuses
  are retained in the corrected run root. W&B upload exited zero and is
  available as run `w0g8nqvg` in `arcee-ai/one-layer-deeper`.

### Decision

The e1 integration gate is passed: the adapted model, GIDD trainer, sampler,
and evaluator output adapter execute together under the official timed runner
with a coherent learning curve. Use job `18064` as the first diffusion
reference; job `18020` is not a scientific result.

## 2026-08-04 — Uniform constant-pi GIDD, e1 comparison

### Hypothesis and purpose

Changing only the GIDD limiting distribution from the absorbing MASK endpoint
to the uniform/no-mask endpoint should provide a controlled masked-versus-
uniform comparison. The p1 objective should remain finite and decrease during
the 60-second e1 window. Accuracy may be weaker because the adaptive p1 sampler
starts from random non-MASK tokens and can spend multiple iterations revising
the same position instead of resolving each canvas position exactly once.

### Implementation contract

- Submission: `submissions/diffusion_gidd_uniform/submission.py`.
- Controlled settings inherited from job `18064`: 4-layer, width-256,
  4-head bidirectional AdaLN DiT; SDPA and rotary positions; disabled explicit
  time conditioning; 13-token EOS/PAD completion canvas; batch size 256; AdamW
  and cosine warmup; one 60-second e1 seed; the same evaluator output adapter.
- Diffusion process: GIDD constant-pi with `p_uniform=1`, not UDLM. For e1,
  `pi` is uniform over the 19 non-MASK internal symbols (17 benchmark symbols
  plus internal EOS and PAD) and assigns zero probability to MASK. Each clean
  canvas token follows
  `q(x_t | x_0) = (1 - t) delta(x_0) + t Uniform(non-MASK)` with independently
  sampled replacement events and low-discrepancy continuous times.
- Loss: PDiff's no-mask `GiddLossConstantPi`. The unsupported MASK dimension is
  removed before clean log-softmax and q/p calculations; clipped loss weights
  remain in `[0.1, 1.0]`.
- Sampler: PDiff no-mask `GIDDAdaptiveSampler` with top-k 1, temperature zero,
  and 13 reverse iterations from `1 - eps` to `eps`. The initial canvas is drawn
  uniformly from `pi`. At each iteration it greedily revises the position with
  maximum `pi(z_t) * (max_x p_theta(x | z_t) - p_theta(z_t | z_t))`. Every
  canvas position remains eligible on every iteration, so a position may be
  revised repeatedly and the sampler is not required to touch all 13 positions.
  This is not the UDLM stochastic DDPM posterior sampler.
- E1 data and isolation semantics are unchanged from the preceding milestone:
  fixed `N=323`, test at held-out prompts for `t in {1, 2, 3}`, OOD at unseen
  `t=6`, no labels or target positions passed into evaluation forward.
- Verification gate: a completed H100 e1 run with finite, non-degenerate
  training metrics and retained result/log/source artifacts. Run identifiers,
  W&B URL, results, and comparison with the hypothesis will be appended after
  execution.

### Run and artifacts

- Slurm job `18096`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-uniform-e1-20260804-011415`.
- The job completed successfully in 1m14s with evaluator and W&B exit codes
  both zero. The run snapshot's submission is byte-identical to the working
  submission, and the retained PDiff source/config checksum manifest excludes
  itself.
- W&B: entity/project `arcee-ai/one-layer-deeper`, run `qlonwnon`, tagged with
  the actual submission name `diffusion_gidd_uniform`.

### Results and hypothesis comparison

| Step | Elapsed | Uniform GIDD loss | Sampled train exact accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 3.0s | 1.141 | 0.0% |
| 100 | 12.0s | 0.814 | 0.0% |
| 200 | 21.0s | 0.209 | 0.0% |
| 300 | 30.0s | 0.115 | 0.8% |
| 400 | 39.5s | 0.095 | 1.2% |
| 500 | 48.5s | 0.088 | 0.8% |
| 600 | 57.5s | 0.090 | 2.7% |
| 627 | 60.0s | 0.095 | 2.0% |

- The p1 objective stayed finite for all 627 steps and fell from 1.141 to
  0.095, a 91.7% reduction, before flattening near 0.09. This supports the
  finite, non-degenerate-training hypothesis. Absolute p0 and p1 loss values
  are not directly comparable because their constant-pi objectives differ.
- Test exact accuracy was 2.0% (3/150) and OOD exact accuracy was 5.0% (5/100),
  for a 3.5% mean score. Masked p0 job `18064` produced 6.0% on both splits,
  so uniform p1 was 2.5 percentage points lower in this one-seed comparison.
  The small counts do not establish a reliable performance ordering.
- Neither p0 nor p1 certified a standard or OOD-n depth rung. Uniform p1 did
  reach 10.5% (4/38) on the isolated seen-N `t=4` cohort, but this small rung
  does not alter the failed certification result.
- Uniform p1 used the same 4,071,476 model-state and 8,142,938 post-step
  optimizer-state elements as p0. Evaluation completed in 3.15s.

### Decision

The uniform constant-pi integration gate is passed. Retain job `18096` as the
controlled p1 reference alongside masked p0 job `18064`. The observed lower
mean accuracy is consistent with the hypothesis about a less constrained
revisable-position sampler, but a causal or performance conclusion requires
additional seeds and sampler diagnostics.

## 2026-08-04 — E1 bounded-canvas p0/p1 rerun

### Hypothesis and purpose

The preceding p0/p1 adapters conservatively reused the benchmark's 13-token
maximum prompt length as the completion-canvas length. E1 outputs are values in
`[0, 322]`, so three decimal tokens plus internal EOS give an exact four-token
upper bound. Replacing the 13-token canvas with this four-token bound should
remove nine unnecessary PAD targets and four-token sampling should reduce
evaluation cost. Within the fixed 60-second training allowance, the shorter
prompt-plus-completion sequence should permit more optimizer steps and direct a
larger fraction of the objective toward answer/EOS prediction.

### Controlled implementation

- Rerun both existing constant-pi submissions: absorbing MASK p0 and uniform
  non-MASK p1. Model, loss, optimizer, batch size, seed, time allowance, and
  adaptive top-1 sampler are otherwise unchanged from jobs `18064` and `18096`.
- The completion canvas contains at most three answer digits and internal EOS.
  It does not contain the prompt. The full prompt is still concatenated with
  the canvas and supplies bidirectional conditioning to every denoising pass.
- Explicit diffusion-time conditioning remains disabled in both submissions,
  matching the preceding runs.
- Final model weights are copied to CPU and serialized only after timed
  training and timed evaluation have both completed. Checkpoint I/O therefore
  does not reduce either benchmark allowance. Each immutable run directory
  retains the checkpoint, submission, manifest, configs, logs, and results.

### Verification and comparison

Compare completed training steps, final loss trajectory, test/OOD exact
accuracy, and evaluation wall time against p0 job `18064` and p1 job `18096`.
Loss magnitudes are not directly comparable across canvas lengths because the
objective averages over a different token set. Run identifiers and results are
appended after completion.

### Runs and retained checkpoints

- Masked p0: Slurm job `18111`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-e1-canvas4-20260804`,
  W&B run `d54w9wj8`, checkpoint
  `checkpoints/diffusion-gidd-e1/seed-74.pt` (16,301,770 bytes).
- Uniform p1: Slurm job `18112`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-uniform-e1-canvas4-20260804`,
  W&B run `m58er55w`, checkpoint
  `checkpoints/diffusion-gidd-uniform-e1/seed-74.pt` (16,301,770 bytes).
- Both evaluator runs, W&B uploads, and checkpoint writes completed with exit
  code zero. Each checkpoint contains the final model state, seed, model spec,
  and completed training-step count; optimizer state is intentionally omitted
  because these artifacts are for inference-time sampler comparisons.

### Results and hypothesis comparison

| Process | Canvas | Steps | Test | OOD | Mean | Eval time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Masked p0 reference (`18064`) | 13 | 639 | 6.0% | 6.0% | 6.0% | 3.13s |
| Masked p0 bounded (`18111`) | 4 | 626 | 6.0% | 4.0% | 5.0% | 2.38s |
| Uniform p1 reference (`18096`) | 13 | 627 | 2.0% | 5.0% | 3.5% | 3.15s |
| Uniform p1 bounded (`18112`) | 4 | 641 | 2.0% | 6.0% | 4.0% | 2.38s |

- The bounded canvas reduced evaluation wall time by 24.0% for p0 and 24.5%
  for p1. This supports the inference-efficiency part of the hypothesis.
- Training throughput did not improve consistently: p0 completed 13 fewer
  steps while p1 completed 14 more. At this scale, removing nine sequence
  positions is not a dominant or reliably measurable part of timed step cost.
- Exact accuracy remained in the same low, noisy regime. P0 mean accuracy fell
  one point and p1 rose half a point; neither run certified any seen-N or OOD-N
  depth rung. A single seed and these small correct counts do not establish an
  accuracy effect.
- Final four-token losses were 0.151 for p0 and 0.253 for p1. They are not
  evidence of worse fitting relative to the lower 13-token losses because the
  former objective no longer receives a dominant set of easy PAD targets.

### Decision

Use the four-token checkpoints from jobs `18111` and `18112` for E1 sampler
step-scaling and remasking experiments. The bound is exact, removes irrelevant
PAD generation, and measurably lowers evaluation cost, even though this run did
not support a training-throughput or accuracy gain.

## 2026-08-04 — Vanilla adaptive inference-step saturation

### Hypothesis and purpose

Measure how the unchanged adaptive samplers use additional inference operations
before introducing remasking. The masked p0 sampler should improve, if at all,
only from one through four steps because each step irreversibly resolves one of
the four canvas masks. The uniform p1 sampler can revisit any canvas position,
so its accuracy may continue changing beyond four steps before plateauing or
degrading.

### Evaluation contract

- Evaluate the saved four-token checkpoints from p0 job `18111` and p1 job
  `18112`; perform no further training and do not modify checkpoint state.
- Use the exact adaptive top-1 rules that produced those checkpoints. This is
  not ancestral posterior sampling and does not include remasking.
- Masked p0 steps: `1, 2, 3, 4`. Uniform p1 steps:
  `1, 2, 4, 8, 16, 32, 64, 128`, stopping after the first point that exhausts
  its 30-second test-plus-OOD evaluation allowance.
- Reinitialize the sampler RNG to seed 74 at each point. For p1 this gives each
  step count the same initial uniform canvas, so longer trajectories share the
  shorter trajectory's starting state. P0 is greedy and deterministic.
- The full prompt remains bidirectional conditioning context. Explicit
  diffusion-time conditioning remains disabled, so the sweep varies the number
  of commit/revision operations rather than adding timestep information to the
  network.
- Record test and OOD exact accuracy with correct/example counts, their
  benchmark-style unweighted mean, and synchronized wall time. Each method is
  one seed, so plots show raw trajectories without uncertainty bands.
- Log p0 and p1 as separate W&B runs with `sampling_steps` as the metric axis.
  Retain the canonical sweep script, immutable submitted snapshot, configs,
  copied checkpoints, logs, checksums, and raw JSON under one Slurm run root.

### Planned decision

Use the completed vanilla curves as the control for the next masked-p0
remasking milestone. A remasking method counts as inference scaling only if it
improves the p0 accuracy-versus-time frontier beyond the four-step vanilla
endpoint on the same checkpoint and evaluation splits.

### Run and artifacts

- Slurm job `18116`, completed with exit code zero in 17 seconds on one H100
  inside one allocated node.
- Run root:
  `/fsx/mikolaj/runs/one-layer-deeper/adaptive-step-sweep-e1-20260804`.
- Masked p0 W&B run: `6inmtjnw`. Uniform p1 W&B run: `sopni48e`.
- Both per-sampler exit codes are zero. Raw JSON, logs, copied checkpoints,
  submissions, manifest, sweep code/config, and SHA-256 provenance are retained
  in the run root.

### Results

Masked p0:

| Steps | Test | OOD | Mean | Measured wall time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0/150 (0.00%) | 0/100 (0.00%) | 0.00% | 0.671s |
| 2 | 0/150 (0.00%) | 0/100 (0.00%) | 0.00% | 0.187s |
| 3 | 0/150 (0.00%) | 2/100 (2.00%) | 1.00% | 0.189s |
| 4 | 8/150 (5.33%) | 4/100 (4.00%) | 4.67% | 0.196s |

Uniform p1:

| Steps | Test | OOD | Mean | Measured wall time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0/150 (0.00%) | 0/100 (0.00%) | 0.00% | 0.588s |
| 2 | 0/150 (0.00%) | 0/100 (0.00%) | 0.00% | 0.169s |
| 4 | 1/150 (0.67%) | 4/100 (4.00%) | 2.33% | 0.187s |
| 8 | 1/150 (0.67%) | 4/100 (4.00%) | 2.33% | 0.216s |
| 16 | 1/150 (0.67%) | 4/100 (4.00%) | 2.33% | 0.279s |
| 32 | 1/150 (0.67%) | 4/100 (4.00%) | 2.33% | 0.411s |
| 64 | 1/150 (0.67%) | 4/100 (4.00%) | 2.33% | 0.663s |
| 128 | 1/150 (0.67%) | 4/100 (4.00%) | 2.33% | 1.176s |

### Hypothesis comparison and caveats

- P0 behaves as predicted: accuracy appears only after the third commitment and
  is highest at the fourth, after which no unresolved mask remains. Vanilla p0
  has no defined step-scaling path beyond four operations.
- P1 reaches an observed greedy fixed point at four operations. Test/OOD counts
  and losses are exactly identical from 4 through 128 steps, while wall time
  rises monotonically. Formal revisability therefore does not produce useful
  inference scaling for this checkpoint; additional greedy revisions are
  no-ops after the fixed point.
- Each script's first point includes one-time CUDA/model warm-up, whereas later
  points reuse the warmed process. The 1-step wall times are therefore not
  comparable to the steady-state timing points. Accuracy-versus-step results
  are unaffected; a fair isolated latency curve would require a controlled
  warm-up or a fresh process for every point.
- The p1 sweep intentionally resets sampler RNG at every point, unlike the
  post-training evaluation whose RNG state followed training, so its four-step
  count need not reproduce job `18112`. P0 is greedy, but its loaded-checkpoint
  four-step test count is 8/150 versus 9/150 immediately after training; this
  one-example difference indicates numerical nondeterminism near an argmax and
  reinforces that the observed accuracies are low-count single-run estimates.

### Decision

Use the four-step loaded-checkpoint p0 point as the direct control for masked
remasking on the same evaluation harness. The vanilla sweep has saturated both
samplers by four operations, far below the 30-second budget, leaving substantial
room for a revisable masked sampler to demonstrate genuine inference-time
scaling.

## 2026-08-04 — Corrected 30-step warm-up, p0/p1 rerun

### Problem and hypothesis

The preceding canvas-4 p0/p1 runs retained `WARMUP_STEPS=1000` from a much
longer training regime even though E1 completes only about 630 optimizer steps
in 60 seconds. Consequently, neither run reached its declared `3e-4` learning
rate: at step 626 the linear warm-up was only near `1.88e-4`, and its average
learning rate was much lower. This invalidates those checkpoints as sensible
foundations for architecture/LR scaling.

Changing only `WARMUP_STEPS` from 1000 to 30 should bring both models to the
declared learning rate during the first few seconds and give most of the timed
window to full-rate optimization. The corrected runs should learn faster in
wall-clock time, although exact accuracy remains a noisy one-seed measurement.

### Controlled implementation

- Rerun both four-token submissions: absorbing MASK p0 and uniform non-MASK
  p1, seed 74, batch 256, 60-second training, unchanged four-step adaptive
  evaluation, and disabled explicit time conditioning.
- The sole training change is `WARMUP_STEPS: 1000 -> 30`. The existing cosine
  horizon remains 100,000 steps, so decay after warm-up is negligible during
  this short run.
- Save final model-only checkpoints after timed evaluation, and retain W&B
  histories, exact results, logs, configs, and immutable source snapshots.
- Run p0 and p1 sequentially so at most one cluster node is allocated at once.

### Planned comparison

Compare wall-time-aligned training trajectories, completed steps, test/OOD
exact accuracy, and evaluation time against canvas-4 p0 job `18111` and p1 job
`18112`. Do not proceed to the size/LR sweep until both corrected runs and
checkpoints complete successfully.

### Runs and retained checkpoints

- Masked p0: Slurm job `18122`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-e1-canvas4-warmup30-20260804`,
  W&B run `l9fl2dd0`, checkpoint
  `checkpoints/diffusion-gidd-e1/seed-74.pt`, SHA-256
  `22103a7c70a4d7a609ae5de369c0b08ad71761087116bdcfa9652f84f03a58fe`.
- Uniform p1: Slurm job `18124`, run root
  `/fsx/mikolaj/runs/one-layer-deeper/diffusion-gidd-uniform-e1-canvas4-warmup30-20260804`,
  W&B run `8hehcd1r`, checkpoint
  `checkpoints/diffusion-gidd-uniform-e1/seed-74.pt`, SHA-256
  `bc96de1a44b0fc3532978bf98688524598c775b1ff2e3c285d3d62a16c2a6835`.
- Both evaluator runs, checkpoint writes, and W&B uploads completed with exit
  code zero.

### Wall-time-aligned training comparison

| Process | Warm-up | Step 100 loss | Step 500 loss | Final steps | Final loss | Last-batch one-pass training proxy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Masked p0 (`18111`) | 1000 | 0.444 | 0.154 | 626 | 0.151 | 2.0% |
| Masked p0 (`18122`) | 30 | 0.246 | 0.084 | 641 | 0.036 | 57.0% |
| Uniform p1 (`18112`) | 1000 | 0.942 | 0.257 | 641 | 0.253 | 4.3% |
| Uniform p1 (`18124`) | 30 | 0.336 | 0.162 | 631 | 0.057 | 45.3% |

The corrected warm-up strongly improves optimization for both processes. Step
counts remain comparable, so the difference is attributable to the LR schedule
rather than additional training operations.

### Evaluation comparison

| Process | Warm-up | Test | OOD | Mean | Eval time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Masked p0 (`18111`) | 1000 | 6.0% | 4.0% | 5.0% | 2.38s |
| Masked p0 (`18122`) | 30 | 0.67% | 8.0% | 4.33% | 2.29s |
| Uniform p1 (`18112`) | 1000 | 2.0% | 6.0% | 4.0% | 2.38s |
| Uniform p1 (`18124`) | 30 | 2.0% | 9.0% | 5.5% | 2.32s |

### Hypothesis comparison and decision

- The optimization hypothesis is strongly supported: both losses fall much
  faster and sampled train exact accuracy rises by tens of percentage points.
- Improved fitting does not translate cleanly to held-out prompts. P0 loses
  5.33 test percentage points while gaining four OOD points; p1 holds test
  accuracy and gains three OOD points. With only 150 test and 100 OOD examples,
  one seed, and stochastic/numerically sensitive decoding, these small score
  differences do not establish a generalization ordering.
- The 600-example training split is traversed hundreds of times in 60 seconds.
  The large train/test gap after warm-up correction makes overfitting and LR
  schedule central variables for the proposed size sweep; training loss alone
  cannot select a model.
- Supersede jobs `18111` and `18112` as training foundations. Use the warm-up-30
  checkpoints from jobs `18122` and `18124` for any subsequent checkpoint
  inference comparisons. Revisit the architecture/LR sweep design with this
  generalization gap explicitly represented before launching it.

## 2026-08-04 — Time-conditioned p1 warm-up comparison and saturation

### Hypothesis

The previous uniform-p1 model used AdaLN structurally but supplied the same
zero-time condition at every denoising step. Routing normalized diffusion time
through the existing AdaLN path should let the model learn different behavior
at different noise levels and may prevent the four-step greedy fixed point seen
without time conditioning. Comparing 30-step and 1000-step optimizer warm-ups
tests whether the faster E1-fitting schedule also helps the time-conditioned
model or mainly increases overfitting.

### Controlled implementation and run contract

- Keep the p1 corruption process, four-token answer canvas, model size
  (4 layers, width 256, 4 heads; about 4.07M parameters), optimizer, seed 74,
  batch size 256, 60-second training budget, and official test/OOD evaluation
  unchanged.
- Change only the AdaLN conditioning input from a constant zero to the sampled
  normalized diffusion time `sigma`.
- Train two immutable source snapshots, with `WARMUP_STEPS=30` and
  `WARMUP_STEPS=1000`, concurrently on two H100s in one allocated node. Save
  final model-only checkpoints after official evaluation and retain W&B
  histories, results, logs, configs, checksums, and submitted sources.
- After both trainings succeed, evaluate each saved checkpoint at
  `1, 2, 4, 8, 16, 32, 64, 128` uniform-p1 update steps. Reset sampler RNG to
  seed 74 at every point, allow 30 seconds for test plus OOD per point, and log
  each curve as its own W&B run.

### Saturation-harness correction

The earlier checkpoint sweep constructed the model itself in BF16 when AMP was
enabled. The official runner instead retains FP32 model weights and uses BF16
only inside autocast operations. Loading an FP32 checkpoint into that BF16
model silently downcast the weights, so job `18116` remains useful as an
exploratory curve but is not an exact checkpoint replay; its apparent
loaded-checkpoint discrepancy should not be attributed to numerical
nondeterminism alone. This milestone corrects the harness to match the official
runner before measuring the new p1 saturation curves.

### Planned comparison

Compare both official evaluations and the complete accuracy-versus-step curves
against the no-time-conditioning p1 controls. The hypothesis is supported only
if time conditioning changes the post-four-step trajectory and improves the
accuracy frontier, rather than merely spending more evaluation time. Run IDs,
W&B links, measurements, and the hypothesis comparison remain pending until
Slurm job `18126` completes. Its retained run root is
`/fsx/mikolaj/runs/one-layer-deeper/timecond-p1-warmups-and-saturation-e1-20260804`.

### Run and official evaluation

Slurm job `18126` completed with exit code zero in 84 seconds. Both training
runs, both checkpoint writes, both saturation sweeps, and all four W&B uploads
succeeded.

| Conditioning | Warm-up | Steps | Final loss | Last-batch one-pass training proxy | Test (n=150) | OOD (n=100) | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant (control `18124`) | 30 | 631 | 0.057 | 45.3% | 2.00% | 9.00% | 5.50% |
| Time-conditioned | 30 | 663 | 0.073 | 32.0% | 2.00% | 3.00% | 2.50% |
| Constant (control `18112`) | 1000 | 641 | 0.253 | 4.3% | 2.00% | 6.00% | 4.00% |
| Time-conditioned | 1000 | 663 | 0.238 | 1.6% | 3.33% | 4.00% | 3.67% |

- Warm-up-30 training W&B: `gn1ow7wo`; checkpoint SHA-256
  `b719a02003393ffa447bc10e4b80cfca8bb084eb1773be5c325ad17234633b79`.
- Warm-up-1000 training W&B: `2wpr70a0`; checkpoint SHA-256
  `8d35128e105e34488cfce68212d60bacfd2ddb69c6cbdb630bc1dbe204cb11d5`.
- Saturation W&B runs: warm-up 30 `o8hp19ti`, warm-up 1000 `6sxcmkvy`.

### Inference saturation

Values are the benchmark's unweighted mean of test and OOD exact accuracy.
Each cell is one seed with 150 test and 100 OOD examples; no uncertainty band
is implied.

| Steps | Warm-up 30 mean | Warm-up 1000 mean |
| ---: | ---: | ---: |
| 1 | 0.00% | 0.33% |
| 2 | 0.00% | 0.67% |
| 4 | **3.50%** | **4.00%** |
| 8 | 2.83% | 3.67% |
| 16 | 2.83% | 3.67% |
| 32 | 2.83% | 3.00% |
| 64 | 2.83% | 3.00% |
| 128 | 2.83% | 3.00% |

The one-step timing point in each process includes model/CUDA warm-up. All
other points complete in 0.16--1.13 seconds, still far below the 30-second
allowance.

### Hypothesis comparison and decision

- Time conditioning does change the post-four-step behavior: the warm-up-1000
  curve changes again at 8 and 32 steps instead of remaining at the original
  immediate fixed point. This supports the mechanism portion of the
  hypothesis.
- It does not improve inference scaling. Both checkpoints peak at four steps,
  and every additional-step point is worse. The useful-frontier portion of the
  hypothesis is rejected for this greedy p1 sampler.
- Explicit time conditioning also fails to improve official four-step
  generalization: mean accuracy falls from 5.50% to 2.50% with warm-up 30 and
  from 4.00% to 3.67% with warm-up 1000. The warm-up-30 model still fits the
  training split much more strongly without improving test accuracy.
- Do not spend more inference budget on the vanilla greedy p1 update rule based
  on these checkpoints. AdaLN time conditioning alone is insufficient; any
  further p1 work needs a different sampler or objective and a new controlled
  milestone.

## 2026-08-04 — Masked-p0 model-size and constant-LR screen

### Hypothesis

Under the fixed 60-second E1 training budget, increasing model capacity should
initially improve held-out accuracy but eventually reduce useful optimization
because larger models complete fewer steps. The best learning rate should fall
with width approximately as `3e-4 * sqrt(256 / width)`. A three-point bracket
around that rule should expose both under-training and unstable/overfitting
regimes at each size.

### Controlled sweep

- Keep masked p0, the four-token completion canvas, constant AdaLN condition,
  condition width 128, MLP ratio 4, batch size 256, seed 74, four-step adaptive
  evaluation, the official 60-second training budget, and test/OOD splits
  unchanged.
- Use exact constant learning rates: generated source snapshots set
  `WARMUP_STEPS=0` and `LR_MIN_FACTOR=1.0`, making the scheduler multiplier 1.0
  at every step.
- Run 15 configurations on one eight-H100 node. Eight worker processes consume
  the matrix in two waves, so no second node is requested.
- Save every final checkpoint after official evaluation. Retain W&B histories,
  raw results, logs, per-run configs and source snapshots, the matrix, manifest,
  runner snapshot, and SHA-256 provenance in one immutable run root.

| Size | Layers | Width | Heads | Parameters | Learning rates |
| --- | ---: | ---: | ---: | ---: | --- |
| S | 2 | 128 | 2 | 0.681M | `2.1e-4`, `4.2e-4`, `8.5e-4` |
| M | 4 | 256 | 4 | 4.071M | `1.5e-4`, `3.0e-4`, `6.0e-4` |
| L | 6 | 384 | 6 | 12.581M | `1.2e-4`, `2.45e-4`, `4.9e-4` |
| XL | 8 | 512 | 8 | 28.567M | `1.1e-4`, `2.1e-4`, `4.2e-4` |
| XXL | 12 | 768 | 12 | 92.411M | `0.87e-4`, `1.73e-4`, `3.46e-4` |

### Planned readout

Compare test, OOD, and mean exact accuracy; completed optimizer steps and
examples processed; wall-time training trajectories; score versus parameter
count; and a size-by-LR heatmap. Select by held-out score rather than training
loss because the warm-up correction exposed severe train/test overfitting. Job
`18128` now runs the matrix, with artifacts retained under
`/fsx/mikolaj/runs/one-layer-deeper/p0-size-lr-sweep-e1-20260804`. W&B links,
results, and the hypothesis comparison remain pending until it completes.

### Completed results

Slurm job `18128` completed with exit code zero in 154 seconds. All 15 official
evaluations, W&B uploads, and final checkpoints succeeded. The parameter counts
below are the runner's measured state-element counts; they supersede the small
rounding/counting differences in the planned estimates above.

| Size | Parameters | LR | Steps | Last-batch parallel all-mask proxy | Test (n=150) | OOD (n=100) | Mean | W&B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S | 680,884 | 2.1e-4 | 561 | 0.0% | 4.00% | 6.00% | 5.00% | `oobvandq` |
| S | 680,884 | 4.2e-4 | 563 | 0.4% | 6.00% | 11.00% | **8.50%** | `uwojl9d3` |
| S | 680,884 | 8.5e-4 | 563 | 0.8% | 2.00% | 4.00% | 3.00% | `vdkulbt6` |
| M | 4,071,476 | 1.5e-4 | 562 | 10.5% | 2.67% | 6.00% | **4.33%** | `x0bemnke` |
| M | 4,071,476 | 3.0e-4 | 562 | 24.2% | 2.67% | 5.00% | 3.83% | `ta7x2laa` |
| M | 4,071,476 | 6.0e-4 | 563 | 32.8% | 2.00% | 5.00% | 3.50% | `r38y5nu7` |
| L | 12,580,532 | 1.2e-4 | 559 | 48.0% | 2.67% | 3.00% | 2.83% | `detamjbr` |
| L | 12,580,532 | 2.45e-4 | 559 | 57.0% | 1.33% | 6.00% | 3.67% | `kktubv2l` |
| L | 12,580,532 | 4.9e-4 | 457 | 25.0% | 4.00% | 4.00% | **4.00%** | `onwl6u2a` |
| XL | 28,567,348 | 1.1e-4 | 455 | 10.9% | 2.67% | 3.00% | 2.83% | `rbuux6fs` |
| XL | 28,567,348 | 2.1e-4 | 457 | 39.8% | 2.00% | 3.00% | 2.50% | `3y52basx` |
| XL | 28,567,348 | 4.2e-4 | 455 | 69.9% | 2.67% | 5.00% | **3.83%** | `5qwnibhd` |
| XXL | 92,411,444 | 0.87e-4 | 454 | 19.9% | 4.00% | 4.00% | **4.00%** | `pmhj8mfx` |
| XXL | 92,411,444 | 1.73e-4 | 454 | 71.1% | 1.33% | 6.00% | 3.67% | `d3khc0no` |
| XXL | 92,411,444 | 3.46e-4 | 454 | 79.3% | 2.67% | 5.00% | 3.83% | `vlcnfbes` |

At batch size 256, the runs processed about 116k--144k sampled training
examples. All values are single-seed observations; held-out counts are small
and no uncertainty estimate is available.

### Hypothesis comparison, caveat, and decision

- The capacity hypothesis is rejected in this range. The smallest S model at
  `4.2e-4` is the clear observed winner at 8.50% mean accuracy (9/150 test and
  11/100 OOD), 4.17 percentage points above the best M cell. Every model from M
  through XXL remains between 2.50% and 4.33%.
- The last-batch parallel all-mask proxy rises to 69.9% for XL and 79.3% for
  XXL, versus 0.4% for the winning S run, without a corresponding test gain.
  This does not yet establish full-train memorization: the proxy accepts all
  four simultaneous denoiser argmaxes, whereas official p0 inference commits
  positions across sequential passes. A matched full-train sampler evaluation
  is required before interpreting the gap.
- The proposed square-root LR rule is not supported as a selector: observed
  best cells occur at the center for S, low for M, high for L/XL, and low for
  XXL. Differences among the larger models are only a few solved examples.
- One cell is throughput-confounded: L at `4.9e-4` ran in the heavy second wave
  and completed 457 steps, while the other two identical-size L runs in the
  first wave completed 559. Its LR comparison is therefore not controlled for
  examples processed. More generally, S/M/most-L ran in the lighter first wave
  and XL/XXL in the heavier second wave, so isolated size-throughput scaling
  would require balanced or rotated co-scheduling.
- Use S at `4.2e-4` as the current p0 candidate for a confirmatory seed run or
  subsequent sampler work. Do not select larger capacity from training loss;
  no larger model beat even the previous M held-out baseline in this screen.

## 2026-08-04 — Complete-output masked sampler matrix

### Correction motivating the milestone

The earlier masked-p0 saturation points at one through three steps were not
complete generations. The legacy adaptive implementation equated a step with
one token commitment, leaving three, two, or one MASK tokens in the four-slot
canvas. Exact-answer accuracy at those budgets therefore measured output
completeness as much as model quality. Its four-step endpoint remains valid.

The training-history `exact_accuracy` is also not official train-split
accuracy. In training mode the adapter starts from four MASKs, takes one
denoiser pass, and accepts all four positionwise argmaxes simultaneously on the
current batch. Official evaluation instead uses a sequential sampler. Previous
journal references are relabeled as a one-pass training proxy accordingly.

### Hypothesis

Once every budget produces a complete answer, confidence-adaptive commitment
should beat arbitrary left-to-right or right-to-left commitment at the larger
budgets because it delays the least-confident positions. Ancestral posterior
sampling may correct greedy errors, but its sampling variance may hurt this
single-checkpoint, single-seed comparison.

### Implementation and evidence contract

- Define inference budget as denoiser calls per example. Every primary masked
  sampler must produce a complete four-token canvas at every requested budget.
- Parallel argmax uses one all-mask denoiser call and accepts all four outputs.
- Left-to-right, right-to-left, and confidence-adaptive sampling recompute
  logits on the current canvas at every call. For budgets 1, 2, 3, and 4 they
  commit `4`; `2,2`; `2,1,1`; and `1,1,1,1` tokens respectively.
- Ancestral sampling ports PDiff's constant-pi posterior transition, samples
  all positions at every reverse step, and uses a final `s=0` transition so no
  MASK probability remains. RNG resets independently for every split and
  budget.
- Retain the old one-token-per-call adaptive sampler only as an explicitly
  incomplete `legacy_adaptive` audit option; exclude it from primary curves.
- Evaluate the full 600-example train split with `drop_last=false`, then test
  (150) and OOD (100). Give train its own 30-second diagnostic timeout and
  preserve the benchmark-style shared 30-second test-plus-OOD timeout.
- Record requested budget, actual denoiser-call count, synchronized evaluation
  time, exact correct/example counts, timeout/censoring status, raw JSON, W&B
  curves, immutable configs, source, checkpoints, and PDiff provenance.

The submitted scope runs all five complete samplers on the winning S checkpoint.
The reusable broader example also retains optional parallel-argmax and corrected
adaptive diagnostics for M and XXL, but those are outside this run. Results and
hypothesis comparison follow below.

### Run and artifacts

- Slurm job `18132` completed with exit code zero in 24 seconds on one
  eight-H100 node. Five GPUs ran the five sampler tasks concurrently; all W&B
  uploads succeeded, and no train or scored
  evaluation hit its 30-second timeout.
- Run root:
  `/fsx/mikolaj/runs/one-layer-deeper/masked-sampler-matrix-s-e1-20260804`.
  It retains the immutable config, copied checkpoint and submission, evaluator,
  PDiff ancestral source and base commit, checksums, logs, exit codes, and raw
  JSON for every sampler.
- W&B runs: parallel argmax `szo0hun7`, left-to-right `p7nhqjr9`,
  right-to-left `q17mmuei`, adaptive `ausze2dw`, and ancestral `dxugilne`.

### Results

The values below are the benchmark-style unweighted mean of test and OOD exact
accuracy. A dash means that the sampler has no requested point at that budget,
not a zero or failure.

| Sampler | 1 call | 2 calls | 3 calls | 4 calls |
| --- | ---: | ---: | ---: | ---: |
| Parallel argmax | 1.00% | — | — | — |
| Left-to-right | 1.00% | 3.00% | 3.00% | 4.50% |
| Right-to-left | 1.00% | 1.00% | 2.50% | 2.33% |
| Confidence-adaptive | 1.00% | 1.33% | 4.67% | **8.50%** |
| Ancestral | 1.17% | 2.17% | 3.50% | 3.50% |

At each sampler's four-call endpoint, the exact split counts are:

| Sampler | Train diagnostic (n=600) | Test (n=150) | OOD (n=100) | Mean |
| --- | ---: | ---: | ---: | ---: |
| Left-to-right | 29 (4.83%) | 9 (6.00%) | 3 (3.00%) | 4.50% |
| Right-to-left | 28 (4.67%) | 1 (0.67%) | 4 (4.00%) | 2.33% |
| Confidence-adaptive | 31 (5.17%) | 9 (6.00%) | 11 (11.00%) | **8.50%** |
| Ancestral | 5 (0.83%) | 6 (4.00%) | 3 (3.00%) | 3.50% |

Parallel argmax has only its defined one-call point: train 1/600 (0.17%), test
0/150, and OOD 2/100 (2.00%). Every greedy method has that same one-call result,
as required: all four commit the same positionwise argmaxes from the same fully
masked input when the budget forces all positions to be committed at once.
Ancestral is stochastic and therefore differs at one call.

### Hypothesis comparison and decision

- Confidence-adaptive is best at three and four calls, and its four-call 8.50%
  mean is 4.00 percentage points above left-to-right, 6.17 above
  right-to-left, and 5.00 above ancestral. This supports the confidence-ordering
  hypothesis at the useful end of the budget range, although left-to-right is
  better at two calls.
- Ancestral does not improve the frontier; it plateaus at a 3.50% mean at three
  and four calls. With one stochastic seed, this is an observed trajectory, not
  a stable sampler ranking.
- Adaptive at four calls exactly reproduces the source checkpoint's official
  9/150 test and 11/100 OOD result. Its matched full-train diagnostic is only
  31/600, close to test rather than dramatically higher. The earlier 0.4%
  number was a last-training-batch, one-pass parallel proxy and was never
  full-train sequential accuracy.
- All scored groups completed in at most 0.20 seconds after synchronization;
  the inference time allowance is not active at budgets through four.

Retain four-call confidence-adaptive as the S checkpoint control. Use this exact
complete-output harness for any remasking comparison; a new sampler must exceed
the 8.50% mean frontier on the same checkpoint and splits before claiming an
inference-time improvement.

## 2026-08-04 — Cartesian depth, width, batch, and LR screen

### Hypothesis

The preceding diagonal size sweep coupled depth and width and fixed physical
batch size at 256. A Cartesian architecture grid should separate depth from
width effects. Larger effective batches may suppress the rapid memorization
seen in wide models, while the broad LR grid should expose a batch-dependent
optimization window under the fixed 60-second allowance.

### Controlled grid and batch semantics

- Architectures are the Cartesian product of depths `2,4,8` and widths
  `128,256,512`. Attention head count follows width as `2,4,8`, preserving
  64 dimensions per head. This gives nine architectures rather than three
  coupled diagonal presets.
- Effective batch sizes are `64,512,1024,2048`. Batch 64 and 512 are physical.
  Batch 1024 accumulates two physical 512 microbatches and batch 2048
  accumulates four. Each microbatch loss is divided by the accumulation count;
  gradient clipping and AdamW/scheduler stepping occur once after the complete
  effective batch. This maximum-throughput definition necessarily revisits
  records because E1 contains only 600 fixed training examples.
- The ten constant learning rates are logarithmically spaced:
  `1e-6`, `2.782559e-6`, `7.742637e-6`, `2.154435e-5`, `5.994843e-5`,
  `1.668101e-4`, `4.641589e-4`, `1.291550e-3`, `3.593814e-3`, and `1e-2`.
- The full matrix contains 360 single-seed, 60-second trainings. It is split
  into 45 eight-GPU, one-node Slurm array elements with at most 16 nodes active
  concurrently. Individual configuration failures are retained and do not
  prevent other array elements from running; divergence is expected at part
  of the deliberately broad high-LR range.
- Save every successful final checkpoint. Record optimizer steps, completed
  microbatches, examples used in updates, physical/effective batch size,
  training trajectory, official test/OOD results, and a separate full
  600-example train diagnostic using the same complete four-call adaptive
  sampler. The train diagnostic runs outside the official scoring budget.
- W&B runs, raw JSON, logs, per-run source/configs, array shards, checksums,
  checkpoint metadata, and failure statuses remain under one immutable run
  root. The OOD `t=6` split has only nine distinct answers among 100 examples,
  so OOD accuracy is reported but not interpreted as a monotone difficulty
  measure.

### Decision rule

Use held-out test and OOD exact counts as the primary screen, with full-train
adaptive accuracy as an overfitting diagnostic. The last-minibatch one-pass
proxy is retained only as a training trace. Compare throughput by optimizer
steps, microbatches, examples, and wall time; do not treat step-aligned runs as
compute-aligned when effective batches differ. Slurm array `18175` contains
45 one-node tasks with
at most 16 active concurrently. Its immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/p0-arch-batch-lr-grid-e1-20260804-052559`.

### Completed run and artifacts

- All 45 Slurm array elements completed with exit code zero. Every one of the
  360 evaluator runs, checkpoint writes, and W&B uploads also exited zero; no
  cell is missing or censored. Node elements took 75--104 seconds including
  training, official evaluation, train diagnostic, checkpoint I/O, and upload.
- The run root above retains 360 raw result JSON files, 360 final checkpoints,
  360 source/config pairs, 45 exact eight-run array shards, per-run and
  per-array logs/status, W&B metadata, submitted scripts, and SHA-256 source
  provenance. `results/summary.tsv` is the derived 360-row plotting/audit table.
- Representative W&B runs: raw score ceiling `w6ulxcib`, strongest point in
  the best median LR band `c1n7u7be`, and maximum matched-train fit `jkwmc95o`.

### Primary results

No new cell exceeds the preceding S control's 8.50% official mean. The grid's
maximum is 8.33%, reached by 33 configurations. Twenty-seven configurations
share the exact same matched counts: train 16/600, test 10/150, and OOD 10/100.
This repeated low-learning plateau is consistent with a common prediction
regime; per-example predictions were not retained, so it is not claimed as a
proven identical predictor. The previous S control and these plateau cells each
solve 20/250 held-out examples; their 8.50% versus 8.33% difference comes from
the benchmark's unweighted averaging of differently sized test and OOD splits.

Batch summaries aggregate 90 single-seed cells each. Median is across cells,
not an uncertainty estimate or a seed aggregate.

| Effective batch | Median held-out mean | Best held-out mean | Zero-score cells | Maximum matched train accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 2.58% | 8.33% | 28/90 | 67.67% |
| 512 | 2.08% | 8.33% | 34/90 | **89.00%** |
| 1024 | **3.00%** | 8.33% | 34/90 | 54.17% |
| 2048 | 0.00% | 8.33% | 51/90 | 5.17% |

The middle LR region is more broadly useful than either endpoint, even though
isolated plateau cells make the raw maximum uninformative.

| Constant LR | Median held-out mean | Best held-out mean | Zero-score cells (of 36) | Maximum train accuracy |
| ---: | ---: | ---: | ---: | ---: |
| `1e-6` | 0.00% | 8.33% | 20 | 2.67% |
| `2.782559e-6` | 0.00% | 8.33% | 23 | 2.67% |
| `7.742637e-6` | 0.00% | 8.33% | 20 | 2.67% |
| `2.154435e-5` | 0.00% | 8.33% | 23 | 9.50% |
| `5.994843e-5` | 1.92% | 8.33% | 14 | 63.33% |
| `1.668101e-4` | 3.58% | 8.33% | 4 | 69.17% |
| `4.641589e-4` | 3.42% | 7.83% | 3 | **89.00%** |
| `1.29155e-3` | **4.42%** | 7.00% | 3 | 71.00% |
| `3.593814e-3` | 0.75% | 8.33% | 15 | 4.67% |
| `1e-2` | 0.00% | 8.33% | 22 | 2.67% |

The maximum-fit configuration is depth 4, width 512, batch 512, and LR
`4.641589e-4`: it reaches 534/600 (89.00%) matched full-train adaptive accuracy
but only 2/150 test and 2/100 OOD, a 1.67% held-out mean. This is now a matched
sampler comparison and establishes severe memorization rather than a
last-minibatch proxy artifact. In contrast, depth 8, width 512, batch 64, and LR
`1.29155e-3` is the strongest point in the best median LR band: 13/600 train,
9/150 test, and 8/100 OOD for a 7.00% mean. It remains below the S control while
using about 42 times as many parameters.

### Hypothesis comparison and decision

- The LR-window hypothesis is supported only as a broad-screen statement:
  median held-out performance peaks at `1.29155e-3` and collapses at both ends.
  Raw maxima are dominated by the repeated 8.33% plateau and cannot select LR.
- Larger batch does suppress memorization at the extreme: no batch-2048 cell
  exceeds 31/600 train accuracy. It does not improve generalization; batch 2048
  has a zero median and 51/90 zero-score cells. Batch 1024 has the highest
  batch-level median at 3.00%, but the differences are only a few solved
  examples and have no seed replication.
- Cartesian depth/width scaling does not expose a held-out capacity ordering.
  Every one of the nine architectures reaches the same 8.33% plateau, while
  attainable train fit generally grows with width. Capacity primarily expands
  memorization in this finite-data, 60-second regime.
- The original S batch-256 checkpoint remains the held-out control. Do not
  replace it with any grid checkpoint based on this screen. Before treating the
  8.33% plateau as learned behavior, retain per-example predictions and compare
  their output distribution with explicit constant/mode baselines. Any final
  architecture or batch conclusion requires seed replication around a narrow
  non-degenerate LR region rather than selecting among 360 noisy cells.

## 2026-08-04 — Prediction-level audit of the flat sweep

### Hypothesis

The nearly flat held-out loss and repeated 16/600 train, 10/150 test, and
10/100 OOD exact counts could have come from any combination of an unchanged
checkpoint, malformed/incomplete sampling, a common collapsed prediction, or
loss/accuracy semantics that do not represent a decoded number. Audit raw
canvases and reconstructed evaluator outputs before changing training.

### Diagnostic and artifacts

Slurm job `18223` completed four checkpoint audits in seven seconds. The
immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/p0-prediction-audit-e1-20260804-061212`.
It retains the submitted scripts, input manifest and submission snapshots,
checksums, logs, statuses, and per-example JSON for the repeated plateau cell,
the maximum-train-fit cell, the strongest point in the best median-LR band,
and the preceding S control. Each record contains the prompt and target token
IDs, raw sampled four-token canvas, first-EOS decoded prefix, benchmark-adapter
prediction, strict decoded-number result, and unwritten-field count.

The audit exactly reconstructs every previously reported train, test, and OOD
count and every reported evaluation loss. No checkpoint leaves a MASK token
after four adaptive calls. No sampled prefix contains an internal token before
EOS, and all sampled canvases contain EOS in positions 1--3. The issue is not
an incomplete sampler or a failed checkpoint/config load.

### Results

The evaluator loss is not a denoising validation loss or model NLL. Evaluation
first samples discrete tokens, then `_sampled_tokens_to_logits` emits a fixed
logit of one on each sampled public token and zero everywhere else. With the
17-token public vocabulary, every target token therefore has exactly one of
three cross-entropies:

- written and correct: `log(exp(1) + 16) - 1 = 1.929500684`;
- written and wrong: `log(exp(1) + 16) = 2.929500684`;
- no adapter write at that target field: `log(17) = 2.833213344`.

Consequently the sweep's narrow test-loss range of 2.653--2.863 only summarizes
sampled token correctness and missing writes; it cannot measure confidence or
track the custom diffusion training loss. In contrast, the 360 checkpoints
span nine verified parameter counts, final training losses from 0.0218 to
0.7098, and matched train exact accuracies from 0% to 89%. Architecture and LR
did reach and materially change training.

The repeated plateau cell is fully collapsed. For every one of the 600 train,
150 test, and 100 OOD examples it samples `[8, 8, 8, EOS]`, which decodes to
decimal `111` because digit token IDs begin at seven. The adapter right-aligns
that prefix onto whichever target fields the evaluator selects. The benchmark
therefore scores the suffix as `1` for a one-digit target even though the raw
decoded number is `111`. This explains the repeated counts exactly: train has
14 targets equal to `1` and two equal to `111`; test has nine `1` and one
`111`; OOD has ten `1` and no `111`.

| Checkpoint | Train official / strict decoded | Test official / strict decoded | OOD official / strict decoded | Unique raw train outputs |
| --- | ---: | ---: | ---: | ---: |
| Repeated plateau | 16 / 2 | 10 / 1 | 10 / 0 | 1 |
| Best median-LR band | 13 / 6 | 9 / 6 | 8 / 0 | 10 |
| Previous S control | 31 / 27 | 9 / 6 | 11 / 6 | 25 |
| Maximum train fit | 534 / 534 | 2 / 1 | 2 / 2 | 84 |

Here "strict decoded" requires the pre-EOS sequence to have exactly the target
length and tokens. The official API instead defines exactness only over the
evaluator-selected answer fields; it does not expose target length to
`model.forward`. Thus the suffix behavior is a mismatch between treating the
diffusion canvas as a variable-length generated number and the benchmark's
known-field scoring contract, not label leakage into the input.

### Hypothesis comparison and decision

- The flat loss is explained by the sampled one-hot adapter. It is a synthetic
  post-decoding error statistic and must not be used for model or LR selection.
- The repeated 8.33% plateau is not a learned generalization ceiling. It is the
  score of the collapsed constant-`111` field predictor, strongly inflated by
  one-digit suffix matches. Under strict decoded-number scoring its held-out
  mean is 0.33%, not 8.33%.
- Larger models and the middle LR range do learn substantially different
  functions. The maximum-fit cell's 534/600 train result and 84 distinct train
  outputs prove this, but its strict held-out mean remains only 1.33%; severe
  memorization is real after removing the scoring artifact.
- Do not select a checkpoint from the official loss or raw plateau score. A
  correction now requires an explicit semantic choice: keep benchmark-native
  answer-field accuracy and add diffusion-native confidence diagnostics, or
  change the evaluation contract to score EOS-aware decoded numbers. No metric
  or adapter behavior is changed by this audit.

## 2026-08-04 — Proper paired evaluation of the 360-cell grid

### Hypothesis

The sampled one-hot adapter erased confidence and made the preceding evaluation
loss unsuitable for comparing architecture, batch, or learning rate. Replaying
the saved checkpoints with the actual constant-pi GIDD objective should recover
a continuous optimization signal. Strict EOS-aware accuracy should remove the
constant-`111` suffix plateau, while a train/held-out comparison should separate
underfitting from memorization without rerunning training.

### Evaluation contract and artifacts

- Replay all 360 checkpoints from the Cartesian grid; do not retrain or modify
  any checkpoint or original W&B run.
- Evaluate the complete 600-example train split, 150-example test split, and
  100-example `t=6` OOD split. Training still has one seed, 74.
- For each split and checkpoint, estimate the exact reproduced constant-pi GIDD
  training objective with eight fixed stochastic corruption draws. Split/draw
  seeds, example order, and evaluation batch size are identical across all
  cells, so comparisons are paired. Report the draw mean, standard deviation,
  and Monte Carlo standard error; these quantify corruption-draw noise, not
  training-seed uncertainty.
- Also report clean-token cross-entropy and accuracy on masked positions, the
  official answer-field exact score, strict pre-EOS decoded-number exact score,
  suffix-only matches, EOS/mask validity, and raw-output diversity. Preserve the
  old sampled-adapter cross-entropy only as a diagnostic.
- Slurm array `18224` used 45 eight-H100, one-node tasks with at most 16 active
  concurrently. All 45 tasks, 360 checkpoint evaluations, 360 exact
  reproductions of the original official counts, and 360 isolated W&B uploads
  completed successfully. Array elements took approximately 13--15 seconds.
- The immutable run root is
  `/fsx/mikolaj/runs/one-layer-deeper/p0-proper-eval-grid-e1-20260804-063200`.
  It contains source/config/result snapshots, paired draw-level JSON, logs,
  statuses, checksums, W&B artifacts, and the canonical 360-row
  `results/summary.tsv`. The W&B group has the same run-root basename.

### Primary result: LR structure is now visible

Values below are medians across the 36 architecture/batch cells at each LR.
Held-out GIDD loss is the unweighted mean of test and OOD draw-mean losses;
lower is better. Strict accuracy remains a single-seed discrete outcome.

| Constant LR | Median train GIDD loss | Median held-out GIDD loss | Median held-out masked CE | Median strict held-out exact | Best strict held-out exact |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1e-6` | 0.4817 | 0.4855 | 2.9047 | 0.00% | 2.50% |
| `2.782559e-6` | 0.4683 | 0.4720 | 2.8232 | 0.00% | 2.00% |
| `7.742637e-6` | 0.4403 | 0.4443 | 2.6564 | 0.00% | 4.33% |
| `2.154435e-5` | 0.3888 | 0.3945 | 2.3572 | 0.00% | 3.67% |
| `5.994843e-5` | 0.2413 | 0.2873 | 1.8420 | 0.33% | 4.00% |
| `1.668101e-4` | 0.1836 | 0.2530 | 1.6851 | 1.50% | **6.00%** |
| `4.641589e-4` | **0.1709** | 0.2388 | 1.5393 | 2.25% | 5.83% |
| `1.29155e-3` | 0.1906 | **0.2342** | **1.5155** | **2.58%** | 5.83% |
| `3.593814e-3` | 0.2632 | 0.2603 | 1.5984 | 0.00% | 2.17% |
| `1e-2` | 0.3741 | 0.3785 | 2.2753 | 0.00% | 2.50% |

The proper loss reveals the expected broad U-shaped LR response. Both endpoints
underfit. The useful window is approximately `1.7e-4`--`1.3e-3`, with the best
median held-out objective and masked CE at `1.29155e-3`. The correlation between
the last recorded training-minibatch loss and paired full-train GIDD loss is
0.986, independently validating that the new metric measures the trained
objective rather than the sampled adapter.

### Batch and architecture structure

| Effective batch | Median train GIDD loss | Median held-out GIDD loss | Median strict held-out exact | Best strict held-out exact |
| ---: | ---: | ---: | ---: | ---: |
| 64 | **0.2411** | **0.2716** | **0.58%** | 5.83% |
| 512 | 0.2893 | 0.3556 | 0.33% | 4.00% |
| 1024 | 0.3740 | 0.3794 | 0.00% | **6.00%** |
| 2048 | 0.3805 | 0.3864 | 0.00% | 4.33% |

Under a fixed 60-second budget, batch 64 provides the strongest typical
optimization and held-out objective. Large accumulated batches process many
repeated records per optimizer update and make fewer updates; their worse
continuous losses are visible even where discrete exact accuracy is zero.

Architecture medians are not monotone: median held-out GIDD ranges from 0.3170
for depth 2/width 256 to 0.3825 for depth 4/width 512. Capacity nevertheless has
a large train-fit effect: the best train GIDD loss falls from 0.1618 for depth
2/width 128 to 0.0192 for depth 4/width 512. The absence of a held-out capacity
ordering is therefore real generalization behavior under this time/data budget,
not a flat-metric artifact.

### Checkpoint-level findings

- The minimum continuous held-out loss is depth 4, width 128, batch 64, LR
  `1.29155e-3`: held-out GIDD 0.1911, strict held-out exact 3.67%, and official
  exact 4.50%. Its W&B run is `318a3ef8`.
- The maximum strict score is depth 8, width 512, batch 1024, LR
  `1.668101e-4`: test 9/150 and OOD 6/100, or 6.00% on each split and in their
  unweighted mean. Its held-out GIDD is 0.2428 and its official mean is 8.33%;
  W&B run `3d1ad8a0`.
- The maximum-fit depth-4/width-512/batch-512/LR-`4.641589e-4` checkpoint has
  train GIDD 0.0192 but held-out GIDD 0.5636, strict held-out exact 1.33%, and
  official exact 1.67%. The continuous metric makes its severe overfitting
  unambiguous.
- The constant-`111` plateau checkpoint has held-out GIDD 0.3171 and strict
  held-out exact 0.33%, despite its official 8.33%. It is neither a loss optimum
  nor a strict-accuracy ceiling.

Across all cells, train and held-out GIDD loss correlate at 0.848 because most
of the grid ranges from gross underfitting into the useful LR window. The
extreme low-train-loss cells then separate sharply through a growing
generalization gap. Train strict exact and held-out strict exact correlate only
0.336, while the old official train/held-out scores correlate only 0.126.

### Hypothesis comparison and decision

- The hypothesis is supported: a proper diffusion validation objective restores
  strong LR and batch structure that the sampled one-hot loss could not expose.
- The suffix plateau disappears under strict decoding, as predicted. Exact
  accuracy remains coarse at these sample sizes, so continuous paired GIDD loss
  and masked CE are the primary optimization/model-selection measures; strict
  exact is the secondary task metric, and official field exact is retained only
  for competition compatibility.
- Do not select the maximum-memorization checkpoint or any constant-output
  plateau. For a focused follow-up, center LR around `1.7e-4`--`1.3e-3`, favor
  batch 64 under the fixed-time constraint, and replicate seeds before making
  an architecture claim.

## 2026-08-04 — Accuracy-centered readout of the proper-eval grid

### Question

Loss is useful only as a model-selection signal; exact answer accuracy remains
the task outcome. Determine whether strict decoded accuracy contains usable
sweep structure, quantify how much the official field metric is distorted by
suffix acceptance, and specify the additional accuracy diagnostics needed
before changing the representation or sampler.

### Accuracy audit

Across 360 cells, official held-out accuracy has mean 2.70%, median 1.92%, and
33 cells tied at its 8.33% maximum. Strict EOS-aware decoded accuracy has mean
0.92%, median 0%, and a unique 6.00% maximum. Official accuracy exceeds strict
accuracy in 187/360 cells and is equal in the other 173; it is never lower.
Those 187 cells contain 1,541 suffix-only held-out matches, inflating the mean
cell score by 1.78 percentage points. The 33 official maxima include strict
scores from 0% through 6%, so the official maximum does not rank full-number
accuracy.

Strict accuracy nevertheless has clear aggregate LR structure. Values are
descriptive means across the 36 architecture/batch cells at each LR, not seed
means or uncertainty estimates.

| Constant LR | Mean strict held-out exact | Nonzero cells | Best strict held-out exact |
| ---: | ---: | ---: | ---: |
| `1e-6` | 0.13% | 3/36 | 2.50% |
| `2.782559e-6` | 0.19% | 6/36 | 2.00% |
| `7.742637e-6` | 0.36% | 10/36 | 4.33% |
| `2.154435e-5` | 0.50% | 12/36 | 3.67% |
| `5.994843e-5` | 0.90% | 20/36 | 4.00% |
| `1.668101e-4` | 1.72% | 29/36 | **6.00%** |
| `4.641589e-4` | 2.31% | **32/36** | 5.83% |
| `1.29155e-3` | **2.33%** | 30/36 | 5.83% |
| `3.593814e-3` | 0.44% | 13/36 | 2.17% |
| `1e-2` | 0.27% | 7/36 | 2.50% |

Batch 64 has the strongest descriptive strict mean at 1.27% and 53/90 nonzero
cells, followed by batch 512 at 1.06%, batch 1024 at 1.02%, and batch 2048 at
0.32%. Architecture means occupy a narrow, non-monotone 0.69%--1.11% range;
depth 4/width 256 is highest descriptively, but these are single-seed cells
mixed across deliberately poor LRs and do not establish an architecture win.

Held-out GIDD loss and strict accuracy have Spearman correlation -0.577;
masked-token accuracy and strict accuracy correlate at 0.657. Every one of the
20 lowest-GIDD-loss cells has nonzero strict accuracy, with mean 3.03%, versus
the whole-grid mean of 0.92%. Thus proper loss is a useful screen but not an
accuracy substitute or exact ranker. The best strict cell's 9/150 test and
6/100 OOD estimates have wide 95% Wilson intervals of 3.19%--11.01% and
2.78%--12.48%, respectively. Selecting a unique maximum from 360 one-seed
cells without replication would overstate evidence.

The current aggregates cannot fully decompose length and digit errors because
they retain marginal length histograms rather than the prediction/target pair
for every example. Available evidence already rules out a length-only problem:
the maximum-strict checkpoint predicts length three for all 150 test examples;
114 targets have length three, but only nine complete answers are correct.
Digit/content errors therefore dominate its in-distribution failures. OOD also
has a substantial length-shift error, but exact per-example pairing is required
to quantify it.

### Accuracy metric decision proposed for confirmation

Keep strict decoded exact as the primary research outcome and official field
exact only as a compatibility metric. Add three diagnostics derived from the
same decoded prediction: exact output-length accuracy, normalized token edit
accuracy `1 - edit_distance(prediction, target) / max(lengths)`, and digit
accuracy conditional on correct length. Report each by split, target length,
and time step, retain per-example pairs for paired comparisons, and attach
Wilson intervals to absolute exact rates. These diagnostics give smooth,
interpretable partial-credit signals while preserving strict exact as the only
success criterion. No evaluation or training behavior is changed by this
analysis.

## 2026-08-04 — Per-example accuracy replay and failure decomposition

### Hypothesis and evaluation contract

The useful LR window should improve more than the proper diffusion loss. If it
learns the task, it should also improve decoded output length, edit similarity,
and digit content before exact accuracy saturates. Conversely, if the isolated
strict-accuracy maxima are output-mode coincidences, their correct-example sets
and sampled outputs should expose that instability.

Replay every saved checkpoint on exactly the same 600 train, 150 test, and 100
OOD examples used by the proper evaluation; do not retrain or change sampling.
The sampler remains the vanilla four-step adaptive sampler for the constant-pi
masked-diffusion (`p0`) checkpoints with a four-token generation canvas. Labels
are used only after sampling for scoring and are not passed to the model.

Strict pre-EOS decoded-number exact remains the primary outcome. The additional
diagnostics are exact output-length accuracy, normalized Levenshtein accuracy
`1 - distance / max(target length, prediction length)`, and digit accuracy
conditional on predicting the correct output length. The last measure is
selection-conditioned and must not be compared as if it used the same token
population in every cell. Each absolute exact rate also stores a Wilson 95%
interval. Results are broken down by split, target length, and time step, and
every prompt/target/prediction/canvas tuple is retained for paired analysis.

Slurm array `18273` used 45 eight-H100, one-node tasks with at most 16 active
concurrently. All 45 tasks, 360 checkpoint replays, 360 prior official/strict
count assertions, and 360 W&B updates completed successfully. This produced
306,000 per-example rows. The existing proper-eval W&B runs in group
`p0-proper-eval-grid-e1-20260804-063200` now contain the new accuracy metrics and
per-example artifacts rather than a disconnected second run per checkpoint.

The immutable replay root is
`/fsx/mikolaj/runs/one-layer-deeper/p0-accuracy-audit-grid-e1-20260804-072517`.
Its primary derived artifacts are `results/summary.tsv`,
`results/breakdowns.tsv`, `results/accuracy-diagnostics.json`, and
`results/checkpoint-overlap.tsv`. The first generated breakdown TSV omitted the
conditional-digit numerator and denominator even though the source JSON and
W&B artifacts contained them. The summarizer was corrected and both derived
tables were regenerated without a GPU replay or metric change.

### Primary result: LR first teaches length, then partial content

The whole-grid split means distinguish memorization from generation:

| Split | Strict exact | Output-length exact | Normalized edit accuracy | Digit accuracy given correct length |
| --- | ---: | ---: | ---: | ---: |
| Train | 4.10% | 40.91% | 16.99% | 31.04% |
| Test | 0.83% | 39.08% | 13.78% | 24.30% |
| OOD | 1.01% | 30.05% | 12.57% | 23.54% |

Across LR, the smooth accuracy diagnostics reproduce the broad optimization
window. Values below pool the 36 architecture/batch cells at each LR; strict,
length, and edit are unweighted test/OOD means.

| Constant LR | Strict exact | Length exact | Normalized edit | Conditional digit |
| ---: | ---: | ---: | ---: | ---: |
| `1e-6` | 0.13% | 1.40% | 8.48% | 22.36% |
| `2.782559e-6` | 0.19% | 0.83% | 5.25% | 23.86% |
| `7.742637e-6` | 0.36% | 16.57% | 7.49% | 24.28% |
| `2.154435e-5` | 0.50% | 22.63% | 7.42% | 23.75% |
| `5.994843e-5` | 0.90% | 41.88% | 13.23% | 23.25% |
| `1.668101e-4` | 1.72% | 59.48% | 19.72% | 23.64% |
| `4.641589e-4` | 2.31% | 63.08% | 21.02% | 24.16% |
| `1.29155e-3` | **2.33%** | **64.27%** | **21.22%** | 24.10% |
| `3.593814e-3` | 0.44% | 60.32% | 19.53% | 25.54% |
| `1e-2` | 0.27% | 15.18% | 8.39% | 21.48% |

The main LR gain is learning when to emit EOS and producing a more similar
answer, not a comparable gain in digit correctness after conditioning on
length. Across all cells, strict exact has Pearson correlation 0.416 with
length accuracy, 0.438 with normalized edit accuracy, and only 0.084 with the
selection-conditioned digit measure. Held-out GIDD loss correlates -0.507 with
strict exact. These correlations are descriptive over one-seed sweep cells.

Batch 64 is again strongest descriptively: mean held-out strict/length/edit are
1.27%/45.57%/15.56%, versus 0.32%/26.34%/12.30% for batch 2048. Conditional
digit accuracy remains approximately 23%--26% across batches. The nine
architecture presets have strict means of 0.69%--1.11% and no monotone depth or
width ordering; no architecture conclusion is supported.

### Length-specific failure and exact-content ceiling

Pooling the 108 cells in the three useful LR bands
`1.668101e-4`, `4.641589e-4`, and `1.29155e-3` shows a strong default to
three-digit outputs:

| Split / target length | Examples per checkpoint | Length exact | Strict exact |
| --- | ---: | ---: | ---: |
| Test / 1 digit | 13 | 0.93% | 0.57% |
| Test / 2 digits | 23 | 4.87% | 0.20% |
| Test / 3 digits | 114 | 96.26% | 2.27% |
| OOD / 1 digit | 10 | 11.02% | 8.24% |
| OOD / 2 digits | 12 | 24.15% | 3.01% |
| OOD / 3 digits | 78 | 59.70% | 1.60% |

Thus two separate errors exist. EOS/length modeling is badly wrong for short
in-distribution answers. Even where the common three-digit test length is
nearly always correct, digit accuracy is only 23.91% and full-answer exact is
2.27%, so answer content is the larger remaining ceiling. Length accuracy
alone is unsafe: the constant-`111` checkpoint has 77% mean held-out length
accuracy but only 0.33% strict exact.

### Winner audit and paired-example overlap

The unique 6% cell is not a robust algorithmic solution. It has only eight
distinct predictions on each held-out split. On test it emits `101` 56 times,
`120` 42 times, and `220` 20 times; those three strings account for all nine
correct answers. On OOD it emits `35` 57 times, and all six OOD successes are
target `35`. Its train strict exact is only 3%, despite 6% on both held-out
splits. This does not imply leakage: it is a small-sample output-mode alignment
selected as the maximum of 360 one-seed cells.

The next two strict leaders confirm instability. One predicts 30/22 unique
test/OOD strings, while the other predicts only 5/4; the latter emits `188` on
91/100 OOD examples and obtains all nine OOD successes from that answer. Among
the top three checkpoints, the correct-example sets are almost disjoint:

- leader versus runner-up: 15 and 14 correct, only one shared, 28/250 oracle
  union;
- leader versus third: 15 and 13 correct, none shared, 28/250 oracle union;
- runner-up versus third: 14 and 13 correct, two shared, 25/250 oracle union.

No pairwise McNemar test is significant; the discordant counts are too small.
The diagnostic oracle union of the held-out-selected top three is 39/250
(15.6%), versus 15/250 (6%) for the leader. It is not an unbiased ensemble
score, because both checkpoint selection and the oracle use these same held-out
labels. It does show that isolated exact matches are dominated by different
learned output modes rather than a stable shared solution.

### Hypothesis comparison and decision

- The hypothesis is partly supported. Useful LRs and batch 64 improve output
  length and edit similarity, so the continuous loss improvement is not empty.
  Exact content, however, improves much less and remains the primary ceiling.
- The strict maxima are mode-sensitive, as hypothesized. A single 360-cell
  held-out winner should not be promoted as the baseline checkpoint; accuracy
  comparisons now require replicated training seeds and a selection split that
  is separate from the final reported test/OOD scores.
- Keep strict exact as the primary outcome, accompanied by length and edit
  diagnostics. Conditional digit accuracy is useful only with its numerator,
  denominator, and length breakdown.
- The next accuracy-improvement experiment should separately target short-answer
  EOS/length behavior and three-digit content, centered on the established LR
  window and smaller effective batches. Sampler or loss changes should be
  compared on replicated seeds rather than chosen from this held-out replay.

## 2026-08-05 — Time-conditioned uniform-p1 architecture, batch, and LR screen

### Hypothesis

The matched p0 sweep established a broad useful LR window and a small-batch
advantage, but strict exact accuracy remained dominated by unstable output
modes. Repeating the same Cartesian training grid for the time-conditioned
uniform-p1 endpoint will determine whether its corruption process and adaptive
generation dynamics move that optimization window or improve the accuracy
frontier under the same 60-second budget.

This is a matched systems comparison, not a pure one-variable endpoint
ablation. The p0 grid uses absorbing MASK corruption, a fully masked initial
canvas, and disabled explicit time conditioning. This p1 grid uses uniform
replacement corruption over all non-MASK internal symbols, initializes its
canvas from that uniform prior, and routes diffusion time through AdaLN. Those
three properties jointly define the requested p1 implementation.

### Controlled grid and run contract

- Use the Cartesian product of depths `2,4,8`, widths `128,256,512`, effective
  batches `64,512,1024,2048`, and the same ten logarithmically spaced LRs from
  `1e-6` through `1e-2`: 360 single-seed cells.
- Preserve 64 dimensions per attention head with head counts `2,4,8` for the
  three widths. Use seed 74, the E1 manifest, a four-token answer canvas, and a
  60-second training allowance.
- Match p0 batch semantics exactly: batches 64 and 512 are physical; batch 1024
  uses two physical-512 microbatches and batch 2048 uses four. Divide each
  microbatch loss by the accumulation count and step AdamW, clipping, and the
  scheduler only after the complete effective batch.
- Every selected LR is constant within its run: `WARMUP_STEPS=0` and
  `LR_MIN_FACTOR=1.0`. Thus the grid varies LR value but does not use warm-up or
  cosine decay.
- The p1 model is the existing time-conditioned AdaLN implementation. Training
  replaces clean canvas tokens with draws from the uniform non-MASK prior;
  four-step adaptive inference begins from that prior and greedily selects one
  revisable canvas position per step.
- Save every final checkpoint. Retain per-run source/config snapshots, raw
  evaluator JSON, complete logs and status files, W&B trajectories, array
  shards, checksums, and submitted Slurm sources under one immutable run root.
- Use 45 one-node, eight-H100 array tasks with eight isolated one-GPU workers
  per node and at most 16 array elements active concurrently.
- The training run records official test/OOD evaluation and a full 600-example
  train diagnostic. Because the field adapter can accept suffixes and its
  reported cross-entropy is synthetic, neither is sufficient for the final
  p0/p1 comparison. After training completes, replay all successful checkpoints
  with the same proper GIDD and strict per-example accuracy contracts used for
  p0 before drawing a scientific conclusion.

### Implementation note and completed training run

The prior p1 submission fixed physical train/eval batch size at 256 and exposed
no gradient-accumulation setting. The sweep adds the same configurable batch
and accumulation fields already used by p0; their defaults remain 256 and one,
so existing p1 behavior is unchanged outside generated grid snapshots.

Slurm array `18584` was submitted with 45 tasks and concurrency 16. Its
immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/p1-arch-batch-lr-grid-e1-20260805-053951`.
Online W&B export was unavailable for this submission, so
`WANDB_MODE=offline` retained each run's W&B history and files inside the run
root for later manual upload. All 45 array elements, 360 trainings, 360 final
checkpoints, 360 result writes, and 360 offline-W&B logging steps completed with
exit code zero. Array elements took approximately 75--93 seconds including the
60-second training allowance, official evaluation, full-train diagnostic,
checkpoint I/O, and logging.

The original single-trajectory official score has mean 2.50%, median 2.17%,
and maximum 8.33% across cells. Its nominal maximum is depth 8, width 512,
batch 64, LR `1e-2`, but that checkpoint has only 2.67% official train accuracy
and final loss 6.41; it is not treated as a learned winner. Maximum official
train fit is 52.0% at depth 4, width 512, batch 512, LR `4.641589e-4`, with
6.67% test and 5.00% OOD official accuracy. These values are operational
completion diagnostics only: suffix acceptance and unpaired stochastic p1
sampling prevent a p0/p1 scientific comparison until the paired replay below
finishes.

## 2026-08-05 — Paired stochastic sampling and proper GIDD replay for p1

### Hypothesis and reason for a distinct p1 contract

The completed p1 training sweep cannot be ranked from its original official
evaluation. In addition to the known field-adapter suffix acceptance, uniform
p1 begins inference from a random prior canvas. The original single sampling
trajectory follows training and therefore inherits an RNG state that depends on
the preceding run. Resetting identical sampler seeds for every checkpoint and
averaging multiple draws should separate repeatable model behavior from this
sampling noise. Proper uniform-corruption GIDD validation should independently
recover the smooth optimization structure.

### Paired evaluation contract

- Replay all 360 saved checkpoints without retraining. Require seed 74, an
  exactly matching model specification, strict state-dict loading, a uniform
  non-MASK prior, enabled time-conditioned AdaLN, a four-token answer canvas,
  and four adaptive update calls.
- Evaluate the complete fixed 600-example train, 150-example test, and
  100-example `t=6` OOD splits. Dataset generation remains seed 74; labels are
  used only after generation for scoring.
- For each split and checkpoint, run eight sampler draws. Reset sampler RNG to
  base seed `1117403 + split_offset + draw`, where offsets are train `0`, test
  `10000`, and OOD `20000`. The same example order and eight seeds are therefore
  paired across all cells.
- Each p1 sample begins with four independent draws from the uniform prior over
  every non-MASK internal symbol, including EOS and PAD. At each of four
  iterations the adaptive confidence rule chooses one position to revise; all
  positions remain eligible, so a position may be selected more than once.
- For every sampling draw, retain every prompt, target, raw canvas, first-EOS
  decoded prediction, adapter prediction, target length, time step, and
  validity counter. Report official field exact, strict EOS-aware exact, output
  length exact, normalized edit accuracy, and digit accuracy conditional on
  correct length. Report per-draw values plus their mean, sampling standard
  deviation, and Monte Carlo standard error. Wilson intervals inside a draw
  quantify example-count uncertainty only.
- Independently run eight proper constant-pi GIDD corruption draws per split,
  using base seed `917403` with the same split offsets. Sample low-discrepancy
  diffusion time, select positions for replacement with probability `t`, draw
  replacement symbols from the uniform non-MASK prior, and evaluate the exact
  reproduced p1 loss. Report GIDD loss and denoising cross-entropy/accuracy over
  all positions, replacement-selected positions, and positions whose sampled
  replacement actually differs from the clean token.
- The official score from training is preserved only as provenance and is not
  asserted against the paired replay because it used a different, post-training
  RNG trajectory. Checkpoint SHA-256, source SHA-256, configs, split/draw seeds,
  full results, logs, statuses, submitted scripts, and offline W&B files remain
  under one immutable run root.
- Use 45 one-node, eight-H100 array tasks with eight isolated one-GPU workers
  per node and at most 16 tasks active concurrently. W&B remains offline; no
  source or result data is exported by the job.

### Planned interpretation

Use strict exact averaged over sampler draws as the primary task outcome and
paired uniform-p1 GIDD loss as the primary continuous optimization signal.
Official field exact remains a compatibility diagnostic. Architecture, batch,
or LR claims remain single-training-seed results even though sampler and
corruption Monte Carlo uncertainty are now measured. Submission identifiers,
completion status, results, and hypothesis comparison are pending.

Slurm array `18631` was submitted with 45 tasks and concurrency 16. Its
immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/p1-paired-eval-grid-e1-20260805-060015`.
The initial acceptance check found 15 array elements running and the remainder
pending for resources. The submitted snapshot contains all source helpers,
per-checkpoint source/config/result inputs, the fixed draw seeds, checksums,
logs, result/status directories, and offline-W&B destination.

All 45 array elements and all 360 checkpoint evaluations subsequently
completed with exit code zero, including 360 offline-W&B writes. Across cells,
paired strict exact accuracy has mean 1.17%, median 0.54%, and maximum 3.96%.
The highest strict cell is `p1-d4-w256-bs512-lr07-e1` at LR
`1.291550e-3`; it also reaches 50.31% strict train accuracy and is therefore an
overfit held-out winner rather than a stable recommendation. The minimum
held-out GIDD loss is 0.28849 at `p1-d2-w128-bs512-lr08-e1`, whose strict score
is 2.44%. `p1-d8-w256-bs64-lr05-e1` is the useful accuracy/loss compromise,
with 3.92% strict accuracy and 0.30116 held-out GIDD loss. The broad LR optimum
remains in the middle of the grid and batch 64 has the best mean strict score;
architecture ordering remains weak. P1 improves the mean strict score over the
matched p0 grid (1.17% versus 0.92%) but not the held-out-selected maximum
(3.96% versus 6.00%). This supports the optimization-window hypothesis while
leaving exact generalization noisy and single-training-seed limited.

## 2026-08-05 — Paired inference-budget saturation of selected p1 checkpoints

### Hypothesis

The four adaptive updates used by the training evaluator may not be the best
inference budget for every learned p1 model. Because every p1 canvas position
remains revisable, extra calls can refine an already filled four-token canvas.
The best proper-loss and accuracy/loss-compromise checkpoints may therefore
benefit from additional calls even if the held-out-selected overfit checkpoint
does not. Paired stochastic replay should distinguish a real saturation trend
from random prior initialization.

### Run contract

- Replay `p1-d4-w256-bs512-lr07-e1` (highest paired strict score, explicitly
  overfit), `p1-d2-w128-bs512-lr08-e1` (lowest held-out GIDD), and
  `p1-d8-w256-bs64-lr05-e1` (accuracy/loss Pareto point) without retraining.
- Sweep adaptive update counts `1,2,4,8,16,32,64,128`. One update count is the
  exact number of denoiser calls per generated example; the eight repeated
  draws estimate sampling variability and are not part of that per-example
  inference budget.
- Evaluate the full fixed 150-example test and 100-example OOD splits with the
  same eight paired sampler seeds used in the 360-cell replay: base `1117403`
  plus split offsets `10000` and `20000`, plus draw index. Reset those seeds at
  every step point so curves are paired within and across checkpoints.
- Retain every prompt, target, raw four-token canvas, decoded prediction, and
  adapter prediction for every split, draw, and completed point. Report strict,
  official, length, normalized-edit, and conditional digit accuracies with
  per-draw values, mean, sampling standard deviation, and Monte Carlo standard
  error. The combined score pairs equal-index test/OOD draws before computing
  uncertainty.
- Give each complete step point a 30-second safety budget, checked before and
  after every split draw. Stop higher step points after the first timeout rather
  than silently changing the workload.
- Run the three checkpoints concurrently on three isolated GPUs of one H100
  node. Snapshot the exact submissions, copied checkpoints, prior paired-eval
  records, configs, evaluator sources, checksums, logs, results, statuses, and
  offline-W&B curves under one immutable run root.

Slurm job `18678` was submitted on one eight-H100 node. Its immutable run root
is
`/fsx/mikolaj/runs/one-layer-deeper/p1-paired-saturation-e1-20260805-062658`.
It failed before evaluation because the generated shell config did not quote
the space-separated step list; sourcing the config consequently treated the
second step value as a command. No GPU experiment ran. The failed root is
retained as provenance, and the submitter now quotes that single value. The
replacement is Slurm job `18679`, accepted running on one node, with immutable
run root
`/fsx/mikolaj/runs/one-layer-deeper/p1-paired-saturation-e1-20260805-062800`.
All three workers and offline-W&B writes completed with exit code zero. Every
step point through 128 finished within the 30-second safety budget; the slowest
was the depth-8 Pareto checkpoint at 128 calls (16.0 seconds).

### Results and hypothesis comparison

| checkpoint role | 1 step | 2 steps | 4 steps | 8 steps | 16 steps | 32 steps | 64 steps | 128 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| best held-out GIDD | 0.13% | 0.65% | **2.44%** | 2.06% | 1.94% | 2.10% | 2.21% | 2.17% |
| held-out-selected overfit | 0.04% | 0.33% | 3.96% | **4.60%** | 4.27% | 4.15% | 4.19% | 4.44% |
| accuracy/loss Pareto | 0.10% | 0.48% | **3.92%** | 3.65% | 2.98% | 2.73% | 2.79% | 2.73% |

Values are paired-draw mean strict exact accuracy over the equally weighted
test and OOD splits; `n=8` sampler draws at each cell. At four calls, Monte
Carlo standard errors are 0.31, 0.18, and 0.41 percentage points respectively.
The full JSON contains per-draw values and every per-example prediction.

The hypothesis is mostly rejected. Four adaptive updates are the robust peak
for the proper-loss and Pareto checkpoints. Revisions after the four-token
canvas has received four update opportunities do not improve their exact
content: the Pareto checkpoint declines to roughly 2.7--3.0%, while the
proper-loss checkpoint stays near 2.0--2.2%. The held-out-selected overfit
checkpoint alone rises to 4.60% at eight calls, but its later path is non-
monotonic and remains within a few Monte Carlo standard errors of that peak.
Length and normalized-edit accuracy are nearly saturated by four to eight
calls for all three. Keep four calls as the default p1 budget; treat more calls
as a checkpoint-specific tuning choice requiring independent selection data,
not as a general inference improvement.

## 2026-08-05 — Replicated E1 optimization screen

### Hypothesis

The 360-cell p0 and p1 grids identify broad useful LR regions but their maxima
are selected from one training seed and 250 held-out examples. Replicating a
small number of scientifically distinct cells should reveal whether the p0
large-model winner, the small loss-optimal cells, and p1's small/Pareto cells
are stable effects. A matched warmup-30 ablation tests whether the earlier
constant-LR grids were disadvantaged by removing the short warmup.

### Planned contract

- Train four fresh seeds (`17,31,53,97`) for eight selected cells: 32 total
  60-second E1 runs. Seed 74 remains external search evidence and is not one of
  these confirmatory repetitions.
- P0 cells: depth 4/width 128/batch 64/LR `1.291550e-3` (best GIDD), depth
  2/width 256/batch 64/the same LR (held-out accuracy), depth 8/width 512/
  effective batch 1024/LR `1.668101e-4` (held-out winner), and a warmup-30
  version of the first cell.
- P1 cells: depth 2/width 128/batch 64/LR `4.641589e-4` (small accuracy/loss
  cell), depth 8/width 256/batch 64/LR `1.668101e-4` (Pareto cell), depth
  4/width 128/batch 512/LR `1.291550e-3` (mid-size accuracy cell), and a
  warmup-30 version of the first cell.
- Constant cells use no warmup and LR factor 1.0. Warmup cells linearly rise
  from `1e-6` for 30 optimizer steps and retain the source cosine schedule with
  floor factor 0.1. Other optimizer and loss settings remain unchanged.
- Save every final checkpoint and original evaluator result, full train
  diagnostic, source/config/manifest snapshots, logs, statuses, checksums, and
  offline-W&B history. Follow training with strict/proper checkpoint replay;
  p1 sampling uses paired draws. Compare raw seed points and paired schedule
  deltas, not only means or the old search maxima.
- Use a four-element Slurm array at concurrency four. Each element occupies one
  eight-H100 node and runs eight isolated one-GPU trainings, respecting the
  four-node research ceiling.

Slurm array `18680` was submitted with four tasks at concurrency four; all four
were accepted running on distinct nodes. Its immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-replicated-screen-20260805-063555`.
All 32 trainings, checkpoints, results, and offline-W&B writes completed with
exit code zero. Before proper evaluation, an experimental-design audit found
that the run-list order placed all four seeds of a variant on the same node.
Because node throughput controls optimizer steps under a 60-second deadline,
variant and node were confounded; observed mean steps differed by as much as
roughly 15% between nominally matched cells. This run is retained as exploratory
provenance but will not support architecture or schedule conclusions. The
replacement orders one complete eight-variant block per seed and therefore runs
every within-seed comparison on one shared node. Its submission identifier,
immutable root, proper results, and hypothesis comparison are pending.

The corrected replacement is Slurm array `18684`, accepted with all four tasks
running on distinct nodes. Its immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-replicated-screen-seed-blocked-20260805`.
All 32 corrected trainings, checkpoints, original results, and offline-W&B
writes completed with exit code zero. Slurm array `18688` then began the
four-node strict/proper replay from immutable run root
`/fsx/mikolaj/runs/one-layer-deeper/e1-replicated-eval-20260805-064223`.

All 32 strict/proper evaluations and offline-W&B writes completed with exit
code zero. Each p1 checkpoint used eight paired sampler draws, and every p0/p1
checkpoint used eight paired corruption draws. The run root contains an exact
per-seed `results/summary.tsv` and derived `results/summary.json`.

### Results and hypothesis comparison

| endpoint / cell | strict exact mean | seed SEM | individual seed values | held-out GIDD |
| --- | ---: | ---: | --- | ---: |
| p0 best-GIDD small | 3.63% | 0.94 pp | 2.00, 6.33, 3.17, 3.00% | 0.2425 |
| p0 held-out mid | **3.75%** | 1.32 pp | 0.83, 6.67, 5.17, 2.33% | 0.2156 |
| p0 held-out large | 1.75% | 0.65 pp | 1.67, 0.33, 3.50, 1.50% | 0.2290 |
| p0 small + warmup 30 | 1.00% | 0.30 pp | 0.67, 1.33, 1.67, 0.33% | **0.2131** |
| p1 stable small | 2.68% | 0.56 pp | 2.31, 2.98, 1.38, 4.04% | 0.3040 |
| p1 Pareto | 2.78% | 0.16 pp | 3.04, 2.94, 2.33, 2.79% | 0.3007 |
| p1 mid | **3.56%** | 0.31 pp | 3.65, 2.75, 3.58, 4.27% | 0.3036 |
| p1 small + warmup 30 | 2.69% | 0.22 pp | 2.04, 3.02, 2.75, 2.96% | **0.2960** |

Uncertainty is standard error across four independent training seeds; p1
sampler Monte Carlo uncertainty is measured inside each seed and is not used as
a substitute for training-seed variation. Percentages are equally weighted
test/OOD strict exact accuracy.

The hypothesis is supported. Search-selected maxima were substantially
optimistic: p0's 6% large-model winner falls to 1.75% across fresh seeds, while
the p1 Pareto cell falls from 3.92% to 2.78%. P0's small and mid cells remain
competitive near 3.6--3.8%, but their seed dispersion is large. The p1
depth-4/width-128/batch-512 cell has the best replicated p1 mean (3.56%) and a
much smaller seed SEM (0.31 points); it is the preferred p1 continuation.

Warmup 30 is not an accuracy improvement. In the seed- and node-blocked paired
comparison it changes p0 strict accuracy by `-2.63 +/- 0.85` percentage points
and p1 by `+0.02 +/- 0.51` points. It lowers held-out GIDD by 0.029 for p0 and
0.008 for p1 despite the p0 accuracy regression, further demonstrating that a
better proper diffusion loss does not guarantee better exact generation in
this implementation. Keep constant LR for the next study.

## 2026-08-05 — Matched E1 training-time scaling beyond the competition budget

### Hypothesis and planned contract

The replicated screen cannot distinguish optimization-time limits from a
generalization/data ceiling. Training the same selected configurations for 60,
300, and 900 seconds should separate them: continued train-fit and GIDD gains
without held-out strict gains indicate a data/generalization ceiling, whereas
held-out improvements indicate the 60-second competition budget was the main
constraint.

- Use the replicated p0 mid cell (depth 2, width 256, batch 64, LR
  `1.291550e-3`) and replicated p1 mid cell (depth 4, width 128, batch 512, the
  same LR), both with constant LR and no warmup.
- Train budgets 60 seconds (competition control), 300 seconds (5x), and 900
  seconds (15x) for seeds `17,31,53,97`: 24 runs. The longer points are
  explicitly non-competition diagnostics.
- Block by seed and node: one array element contains all six endpoint/budget
  cells for one seed. Six isolated GPUs run concurrently on each eight-H100
  node, with four nodes active and two GPUs intentionally idle per node.
- Save every checkpoint, evaluator result, train diagnostic, source/config/
  manifest snapshot, checksum, log, status, and offline-W&B history. Follow
  training with the same strict/proper paired replay, preserving individual
  seed points and comparing both wall-clock budget and examples processed.

Slurm array `18692` was submitted with four tasks at concurrency four; all four
were accepted running on distinct nodes. Its immutable training run root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-training-time-scaling-20260805-064601`.
All 24 training runs, final checkpoints, original results, and offline-W&B
files completed with exit code zero. Slurm array `18696` was then submitted
for the four-node paired/proper replay and accepted with all four tasks running.
Its immutable evaluation run root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-training-time-eval-20260805-0702`.
All 24 paired/proper evaluations and offline-W&B writes completed with exit
code zero. Exact per-seed values are retained in `results/summary.tsv` and the
derived groups and paired deltas in `results/summary.json`.

### Results and hypothesis comparison

| endpoint | budget | train strict | held-out strict | seed SEM | held-out GIDD | held-out length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 | 60 s | 2.92% | **2.33%** | 0.89 pp | **0.215** | **63.63%** |
| p0 | 300 s | 41.58% | 1.71% | 0.49 pp | 0.416 | 54.29% |
| p0 | 900 s | 98.71% | 2.21% | 0.46 pp | 0.986 | 50.42% |
| p1 | 60 s | 4.63% | **2.82%** | 0.12 pp | **0.309** | **68.13%** |
| p1 | 300 s | 98.98% | 2.57% | 0.39 pp | 5.008 | 60.04% |
| p1 | 900 s | 98.92% | 2.55% | 0.48 pp | 5.398 | 60.93% |

Uncertainty is the standard error across four independent training seeds. P1
strict values average eight sampler draws inside each training seed; that
Monte Carlo replication is not counted as additional training seeds. The
300- and 900-second rows are diagnostic non-competition budgets.

The optimization-time hypothesis is decisively rejected for these settings.
P0 processes about 116k, 611k, and 1.93M examples and moves from 2.9% to 98.7%
train strict accuracy, yet its held-out strict score does not improve; the
seed-paired 900-minus-60 delta is `-0.13 +/- 1.23` percentage points. P1
processes about 156k, 824k, and 2.61M examples and reaches 99.0% train strict
by 300 seconds, while its paired strict delta is `-0.26 +/- 0.49` points at
300 seconds and `-0.27 +/- 0.55` at 900 seconds. Held-out proper loss and
valid-length rate worsen sharply, especially p1 GIDD from 0.309 to 5.01--5.40.
The later label-reuse audit strengthens this conclusion. P1 test/OOD non-reuse
strict is 2.38%/3.06% at 60 seconds, 1.03%/0.71% at 300 seconds, and
1.57%/0.00% at 900 seconds. At 900 seconds every OOD correct prediction comes
from the eight cyclic-reuse cases. Audit artifacts are retained as
`results/ood-label-reuse.tsv` and `results/ood-label-reuse.json` under the
evaluation root.
Longer training therefore memorizes the 600 E1 examples and damages held-out
denoising rather than overcoming the competition time limit. The nested
unique-data curve is the next test of whether that ceiling moves with more
distinct examples.

## 2026-08-05 — E1 unique-training-data learning curve

### Hypothesis and planned contract

If 600 unique E1 training prompts are a binding constraint, held-out strict
accuracy should rise with the number of unique training examples at fixed
60-second compute. If accuracy saturates well below 600 while the number of
epochs rises on smaller subsets, more data is unlikely to be the immediate
bottleneck under this model and loss.

- Construct nested train-only subsets of size `75,150,300,600` from the
  original 600-example E1 train split. Preserve the original test, OOD, and
  depth splits byte-for-byte.
- Select subsets without reading labels: stratify equally across `t=1,2,3`,
  sort each group by SHA-256 of prompt `input_ids`, and take nested prefixes.
  Record source indices, prompt hashes, source-file hash, and per-time counts.
- Train the replicated p0-mid and p1-mid configurations for the competition
  60-second budget at seeds `17,31,53,97`: 32 runs. One seed and all eight
  endpoint/data-size cells share a node, so data-size comparisons are blocked
  by seed and node.
- Compare strict/proper replay, train fit, optimizer steps, examples processed,
  and implied epochs. Store all subset files, selection metadata, manifests,
  source/config snapshots, checkpoints, results, logs, statuses, checksums, and
  offline-W&B histories in immutable run roots.

Slurm array `18700` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training run
root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-data-size-scaling-20260805-0705`.
It contains the nested datasets and selection metadata in addition to the
training provenance above. Twelve p1 cells at support sizes 75, 150, and 300
failed before training: batch size 512 cannot form a complete batch from those
physical files while the benchmark enforces `drop_last=true`. The remaining 20
cells completed, but this mixed run is excluded from the learning-curve
analysis and retained only as failed provenance.

The corrected design holds the physical train file at 600 rows for every cell
and varies only its unique support. The selected 75, 150, 300, and 600 examples
are repeated exactly 8, 4, 2, and 1 times respectively. Thus every support can
use the unchanged selected p0/p1 batch size, and loader epoch length and
throughput remain comparable. Selection remains label-free and nested. A local
preflight verified 600 rows at every point, exact repeat factors, equal
time-step strata, and zero missing members in each nested transition.

Replacement Slurm array `18704` was submitted at concurrency four and accepted
on four distinct nodes. Its immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-data-size-scaling-balanced-20260805-0708`.
All 32 trainings, final checkpoints, original results, and offline-W&B writes
completed with exit code zero. Slurm array `18708` was then submitted for the
four-node paired/proper replay and accepted on four distinct nodes. Its
immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-data-size-eval-balanced-20260805-0708`.
All 32 paired/proper evaluations and offline-W&B writes completed with exit
code zero. Exact per-seed values are in `results/summary.tsv`; grouped means,
seed uncertainty, and seed-paired differences are in `results/summary.json`.

### Results and hypothesis comparison

| endpoint | unique prompts | train strict | held-out strict | seed SEM | held-out GIDD | held-out length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 | 75 | 99.00% | 0.88% | 0.18 pp | 1.214 | 46.92% |
| p0 | 150 | 89.33% | 1.17% | 0.36 pp | 0.778 | 51.71% |
| p0 | 300 | 24.92% | 1.29% | 0.32 pp | 0.376 | 53.54% |
| p0 | 600 | 3.38% | **2.29%** | 0.79 pp | **0.223** | **60.38%** |
| p1 | 75 | 98.80% | 1.34% | 0.13 pp | 5.313 | 56.78% |
| p1 | 150 | 95.42% | 1.46% | 0.19 pp | 4.781 | 60.03% |
| p1 | 300 | 29.05% | 2.20% | 0.17 pp | 0.894 | 64.25% |
| p1 | 600 | 4.11% | **3.20%** | 0.32 pp | **0.308** | **69.38%** |

All rows use 600 physical training rows and essentially matched throughput:
p0 averages 1,759--1,767 optimizer steps and p1 291--297. Uncertainty is the
standard error across four training seeds; p1 sampling uses eight paired draws
inside each seed.

A later per-example cyclic-label audit recomputed the reuse subset from each
size-specific train manifest. For p1, test/OOD-averaged non-reuse strict is
0.84%, 0.68%, 1.66%, and 3.14% at 75, 150, 300, and 600 unique prompts. At the
full 600 support, test/OOD non-reuse strict is 2.40%/3.87%. The 75-support OOD
score was mostly one reusable label, but the full-support improvement remains
after excluding every target equal to a train target for the same `(N,x)` at
another t. Thus the data-support conclusion is not a label-reuse artifact.

The unique-data hypothesis is supported. Held-out strict, valid-length rate,
and proper GIDD all improve with unique support while train memorization falls.
The seed-paired 600-minus-75 strict difference is `+1.42 +/- 0.93` percentage
points for p0 and `+1.86 +/- 0.41` for p1; the corresponding GIDD changes are
-0.991 and -5.005. P1 is monotone at every support point, and p0 is monotone in
the mean although noisier. Combined with the longer-time study, the evidence
identifies unique training data/generalization—not insufficient optimizer
steps—as the immediate E1 ceiling. Any additional-data diagnostic must remain
explicitly out of competition and must prove zero overlap with fixed test/OOD
prompts before training.

## 2026-08-05 — Transfer of replicated E1 configurations to harder tasks

### Hypothesis and planned contract

The E1-selected configurations may encode a useful optimization recipe rather
than an E1-only accident. Direct transfer should retain nontrivial strict or
partial-output accuracy on larger fixed-modulus and variable-modulus tasks;
failure despite improved proper loss would localize the limitation to task
complexity/generalization rather than E1 hyperparameter search.

- Transfer the replicated p0-mid configuration (depth 2, width 256, batch 64,
  LR `1.291550e-3`) and p1-mid configuration (depth 4, width 128, batch 512,
  the same LR), unchanged except for task-required output canvas length.
- Evaluate E2 (fixed modulus 899; canvas 4; 60-second competition budget), E3
  (variable 10/11-bit modulus at fixed depth; canvas 5; 60 seconds), E5
  (variable modulus and depth; canvas 5; 60 seconds), and M1 (fixed modulus
  10403 at depths 4/8/16; canvas 6; 600-second competition budget).
- Use seeds `17,31,53,97`. One node contains both endpoints on all four tasks
  for one seed, filling eight GPUs; four seed-blocked nodes run concurrently.
- Canvas length equals maximum public answer digits plus internal EOS. It does
  not contain conditioning tokens. The evaluator validates the configured
  canvas and matching denoising-call count before replay.
- Preserve strict, official, length, normalized-edit, conditional-digit, proper
  GIDD, train-fit, and depth-profile diagnostics wherever defined, along with
  all source/config/manifest snapshots, checkpoints, per-example p1 records,
  logs, statuses, checksums, and offline-W&B artifacts.

Slurm array `18712` was submitted with four seed-blocked tasks at concurrency
four and accepted on four distinct nodes. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/transfer-task-screen-20260805-0711`.
All 32 trainings, final checkpoints, original results, and offline-W&B writes
completed with exit code zero. Slurm array `18717` was then submitted for the
four-node paired/proper replay and accepted on four distinct nodes. Its
immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/transfer-task-eval-20260805-0720`.
All 32 paired/proper evaluations and offline-W&B writes completed with exit
code zero. Exact per-seed rows are in `results/summary.tsv`; grouped means,
seed uncertainty, and paired p1-minus-p0 differences are in
`results/summary.json`.

### Results and hypothesis comparison

| task | endpoint | train strict | held-out strict | seed SEM | held-out GIDD | valid length | digit accuracy given valid length |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 | p0 | 0.05% | 0.14% | 0.09 pp | 0.326 | 81.44% | 12.37% |
| E2 | p1 | 1.10% | **0.68%** | 0.06 pp | 0.385 | 85.72% | 12.09% |
| E3 | p0 | 0.20% | **0.27%** | 0.18 pp | 0.298 | 48.84% | 11.64% |
| E3 | p1 | 0.16% | 0.11% | 0.01 pp | 0.498 | 44.56% | 13.59% |
| E5 | p0 | 0.07% | 0.04% | 0.03 pp | **0.308** | 37.66% | 13.29% |
| E5 | p1 | 0.09% | **0.12%** | 0.02 pp | 0.602 | 38.65% | 13.52% |
| M1 | p0 | 0.06% | 0.05% | 0.02 pp | **0.250** | 86.57% | 10.47% |
| M1 | p1 | 0.06% | **0.08%** | 0.01 pp | 0.364 | 77.02% | 10.54% |

Uncertainty is standard error across four training seeds; p1 uses eight paired
sampler draws inside each seed. No seed for either endpoint certifies even the
first seen-N or OOD-N depth point.

A subsequent per-example cyclic-label audit separates the finite-group shortcut
identified on M1 from genuine non-reuse predictions. E2 contains 17/480 test
and 30/300 OOD cases whose target is already attached to the same `(N,x)` at a
different public training depth. P1 accuracy is 1.471% versus 0.533% on E2 test
reuse/non-reuse cases and 1.771% versus 0.683% on OOD; nevertheless, only 9.68%
and 21.63% of its correct predictions come from reuse cases. E3 has zero such
test cases and 13/800 OOD cases; its p1 non-reuse accuracies are 0.129% test and
0.091% OOD, with only 3.57% of OOD correct predictions from reuse. E5 has
6/1,200 test and 20/600 OOD reuse cases; none of the mean 1.281 correct test
examples per checkpoint/draw and only 0.063 of the mean 0.750 OOD correct
examples come from reuse. Thus the already tiny E2/E3/E5 transfer scores are
predominantly non-reuse and do not share official M1's near-total shortcut
dependence.

The direct-transfer hypothesis is mostly rejected. The E1 recipes reliably
learn output-length structure, but their conditional digit accuracy is only
about 10--14% and strict exact remains below 0.7% on every harder task. P1 has a
clear E2 strict advantage over p0 (`+0.54 +/- 0.12` percentage points paired),
but p0 is better on E3 and has lower proper loss on every task. E5 and M1 show
negligible exact performance and essentially zero train exact accuracy, so
their immediate issue is underfitting/capacity/optimization rather than the
E1-like memorization regime. This supports the planned E5 longer-time and M1
capacity/lower-LR follow-ups, but not a claim that one unchanged E1 recipe
transfers broadly.

## 2026-08-05 — Replicated E1 objective and regularization ablations

### Hypothesis and planned contract

The time and unique-support studies show rapid memorization rather than a lack
of optimizer steps. Minimal regularization and objective controls may improve
generalization without reopening the already broad architecture/LR/batch grid.

- Keep the selected p0 depth-2/width-256/batch-64 and p1
  depth-4/width-128/batch-512 cells, LR `1.291550e-3`, constant schedule, no
  warmup, and the 60-second competition budget.
- For each endpoint compare the exact control to weight decay `0.3` versus
  `0.03`, minimum clipped GIDD loss weight `0.01` versus `0.1`, and one explicit
  time-conditioning ablation. P0 adds sigma-conditioned AdaLN to its source
  no-time-conditioning path; p1 removes sigma-conditioning from its established
  AdaLN path. All other source remains identical.
- Use seeds `17,31,53,97`, with all eight variants for one seed sharing one
  eight-H100 node. Report raw seed points and seed-paired variant-minus-control
  differences for strict, official, length, normalized edit, conditional digit,
  GIDD, train-fit, loss, and throughput metrics.
- Preserve generated source/config/manifest snapshots, checkpoints, original
  and paired/proper results, per-example p1 records, logs, statuses, checksums,
  and offline-W&B files. No result claim will be selected from a single seed.

Slurm array `18723` was submitted with four seed-blocked tasks at concurrency
four and accepted on four distinct nodes. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-regularization-screen-20260805-0726`.
All 32 trainings, final checkpoints, original results, and offline-W&B writes
completed with exit code zero. Slurm array `18727` was then submitted for the
four-node paired/proper replay and accepted on four distinct nodes. Its
immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-regularization-eval-20260805-0726`.
All 32 paired/proper evaluations and offline-W&B writes completed with exit
code zero. Exact per-seed rows are in `results/summary.tsv`; grouped means and
seed-paired variant-minus-control differences are in `results/summary.json`.

### Results and hypothesis comparison

| endpoint | variant | held-out strict | seed SEM | paired delta vs control | held-out GIDD | valid length |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| p0 | control | 1.46% | 0.31 pp | — | 0.224 | 62.25% |
| p0 | low loss floor | 2.17% | 0.54 pp | +0.71 +/- 0.44 pp | 0.225 | 62.25% |
| p0 | weight decay 0.3 | 3.13% | 0.49 pp | +1.67 +/- 0.59 pp | **0.199** | 62.96% |
| p0 | time-conditioned | **4.33%** | 0.73 pp | **+2.88 +/- 0.71 pp** | 0.233 | **63.50%** |
| p1 | control | **3.64%** | 0.30 pp | — | **0.306** | 66.74% |
| p1 | low loss floor | 2.93% | 0.31 pp | -0.71 +/- 0.31 pp | 0.312 | 67.02% |
| p1 | weight decay 0.3 | 2.95% | 0.22 pp | -0.69 +/- 0.49 pp | 0.311 | 65.95% |
| p1 | no time conditioning | 3.06% | 0.31 pp | -0.57 +/- 0.42 pp | 0.327 | **68.07%** |

Uncertainty is standard error across four training seeds; p1 uses eight paired
sampler draws inside each seed. Throughput is matched within endpoint, so the
paired changes are not explained by extra optimizer steps.

The hypothesis is partly supported and endpoint-specific. Explicit sigma
conditioning is a substantial p0 exact-accuracy improvement even though its
proper GIDD is slightly worse, while stronger weight decay improves both p0
strict accuracy and GIDD. Their combination is therefore a justified next p0
refinement. P1's established time conditioning is validated: removing it
worsens strict and GIDD. Neither stronger weight decay nor a lower loss floor
improves p1, so retain its original objective settings.

A later finite-group label-reuse audit confirms that the E1 p1 result is not
the M1 shortcut. Only 7/150 test and 8/100 OOD examples have a target equal to
a public train target for the same `(N,x)` at another t. P1 control obtains
8.73% and 7.61% of its test/OOD correct predictions from those small subsets;
non-reuse strict remains 2.49% test and 4.72% OOD. The immutable audit files
are `results/ood-label-reuse.tsv` and `results/ood-label-reuse.json` under the
evaluation root. Existing p0 result files did not retain per-example samples;
the proper evaluator now records them without changing sampling, so the
planned p0 interaction replay will audit both endpoints.

## 2026-08-05 — M1 capacity and lower-LR follow-up

### Hypothesis and planned contract

M1 has 27,000 unique training prompts and a 600-second competition budget, so
unlike E1 it may remain capacity- or optimization-limited. A seed-blocked
follow-up will test whether more depth/width transfers and whether the user's
lower-LR hypothesis becomes beneficial specifically for the largest model.

- For each endpoint compare the direct-transfer control to depth 4/width 256,
  depth 8/width 512 at LR `1.291550e-3`, and the same depth-8/width-512 model at
  LR `1.668101e-4`. P0 retains batch 64 and p1 batch 512; schedules remain
  constant without warmup.
- Use the M1 600-second competition budget, six-token completion canvas, and
  seeds `17,31,53,97`. One seed and all eight endpoint/variant cells share one
  eight-H100 node; four nodes run concurrently.
- Treat both variant-minus-control and low-LR-minus-high-LR differences as
  paired across training seeds. Report strict/partial-output/proper-loss/train
  fit, throughput, and depth certification. Use a longer Slurm safety timeout
  for the full M1 paired replay without changing its per-example sampler call
  budget.

Slurm array `18731` was submitted with four seed-blocked tasks at concurrency
four and accepted on four distinct nodes. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-architecture-lr-screen-20260805-0730`.
All 32 trainings, final checkpoints, original results, and offline-W&B writes
completed with exit code zero. Slurm array `18735` was then submitted for the
four-node paired/proper replay with a 40-minute Slurm safety limit and accepted
on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-architecture-lr-eval-20260805-0810`.
All 32 paired/proper evaluations completed with exit code zero. Exact per-seed
rows are in `results/summary.tsv`; grouped means and seed-paired differences are
in `results/summary.json`.

### Results and hypothesis comparison

| endpoint | architecture / LR | held-out strict | seed SEM | proper-sampling train strict | held-out GIDD |
| --- | --- | ---: | ---: | ---: | ---: |
| p0 | control, 2x256 / `1.29155e-3` | 0.029% | 0.014 pp | 0.005% | 0.250 |
| p0 | 4x256 / `1.29155e-3` | 0.017% | 0.010 pp | 0.024% | 0.252 |
| p0 | 8x512 / `1.29155e-3` | 0.000% | 0.000 pp | 0.002% | 0.264 |
| p0 | 8x512 / `1.668101e-4` | **0.062%** | 0.020 pp | 0.051% | **0.245** |
| p1 | control, 4x128 / `1.29155e-3` | 0.073% | 0.009 pp | 0.058% | 0.364 |
| p1 | 4x256 / `1.29155e-3` | 1.869% | 0.691 pp | 13.902% | 1.058 |
| p1 | 8x512 / `1.29155e-3` | 0.124% | 0.057 pp | 0.300% | 0.366 |
| p1 | 8x512 / `1.668101e-4` | **2.105%** | 0.378 pp | **31.246%** | 2.559 |

The p1 low-LR XL strict values are 2.829%, 1.771%, 2.617%, and 1.202%
for seeds 17, 31, 53, and 97. Its seed-paired improvement over the same XL
model at high LR is +1.981 +/- 0.414 percentage points; its improvement over
the direct-transfer control is +2.032 +/- 0.378 points. The p1 4x256 result is
also a replicated capacity gain, although noisier (+1.796 +/- 0.693 points
over control). P0 remains effectively at chance at every tested size.

The gain is strongly split-dependent and the aggregate must not hide this.
For p1 low-LR XL, test strict is 0.231% versus 0.066% for high-LR XL, a paired
+0.166 +/- 0.041-point gain; OOD strict is 3.978% versus 0.182%, a paired
+3.796 +/- 0.806-point gain. M1 OOD is unseen `t=32` at the same fixed modulus
and overlapping x population, not unseen modulus: new-modulus behavior belongs
to the separate OOD-N depth suite. By time step, low-LR XL obtains 0.003%,
0.113%, 0.578%, and 3.978% strict at `t=4,8,16,32`; 4x256 obtains 0.000%,
0.219%, 1.422%, and 3.192%. Thus the result is specifically stronger
performance at larger t, but a retained per-example audit shows this is not
general depth extrapolation.

There is no exact `(N,x,t)` prompt overlap between train and either held-out
split. Because splitting is by prompt, however, 2,682/2,694 distinct test x
values (99.55%) and 2,995/3,000 OOD x values (99.83%) also occur in train at
another t. Finite-group exponent cycling makes 568/3,000 t=32 targets (18.93%)
exactly equal a public train target for the same x at t=4, 8, or 16. For the
four low-LR XL seeds, mean correct t=32 examples per draw split into
158.5/0.0, 100.375/0.375, 152.25/0.625, and 65.25/0.0 for label-reuse versus
non-reuse subsets. Non-reuse strict accuracy is only 0%--0.026%. The OOD gain
therefore measures retrieval/reuse of cyclically identical seen labels, not a
learned repeated-squaring algorithm. This is a benchmark semantic shortcut,
not label leakage into training. The regenerated `summary.json` and
`summary.tsv` retain test and OOD strict separately; scientific model selection
will prioritize ID test, while official combined/OOD scores remain for
competition comparability. The reusable audit artifacts are
`results/ood-label-reuse.tsv` and `results/ood-label-reuse.json`: low-LR XL is
20.97% accurate on the 568 reuse cases, 0.0103% on the 2,432 non-reuse cases,
and obtains 99.80% of its OOD correct predictions from the reuse subset.

ID test has the same, smaller semantic shortcut: 345/3,000 examples (11.50%)
have a target equal to a public train target for the same `(N,x)` at another
t. Low-LR XL obtains 97.92% of its test correct predictions from those cases;
its reuse/non-reuse accuracies are 1.984% and 0.0035%. The 4x256 model obtains
91.49% of test correct predictions from reuse; reuse/non-reuse accuracies are
3.940% and 0.106%, with the latter dominated by seed 31. The audit JSON/TSV
contains both split decompositions and raw seed values.

The hypothesis is supported only for official benchmark score: p1 capacity and
the lower XL LR improve exact matches by learning the benchmark's cyclic
label-reuse shortcut. There is not yet evidence that XL learns the modular-
squaring rule on non-reuse examples. The approximately 70%--84% live batch
accuracies and original train diagnostic use the suffix-permissive, right-
aligned adapter metric; they are not full-answer exact. For seed 17, the same
proper sampling draws give 82.10% official train exact, 30.80% strict decoded
train exact, and only 35.96% correct output length, matching the runner's saved
82.06% official diagnostic. In the first draw, all 13,880 official-correct but
strict-wrong train examples contain exactly one extra generated token. The
same discrepancy is only 7/3,000 test and 2/3,000 OOD examples, so it does not
explain the held-out ceiling. Across seeds, proper strict is 31.25% and does
not imply comparable held-out accuracy (2.11%). GIDD becomes
much worse as official exact improves, so it is not a safe selection metric in
this regime. The p1-only LR-by-time follow-up remains useful: non-reuse accuracy
will distinguish delayed algorithmic learning from stronger memorization.

## 2026-08-05 — M1 p1 XL learning-rate by training-time follow-up

### Hypothesis and planned contract

P1 XL at LR `1.668101e-4` begins its sharp fitting transition only after about
300 seconds and is still improving at the 600-second cutoff. Longer training
may therefore improve M1 held-out accuracy, unlike E1 where it only memorized.
A still lower LR may delay that transition but yield a less memorizing fit.

- Train only p1 depth 8/width 512/batch 512 at LRs `1.668101e-4` and
  `4.641589e-5`, budgets 600, 1,800, and 3,600 seconds, and seeds
  `17,31,53,97`: 24 runs, six simultaneous GPUs on each of four seed-blocked
  nodes. The 1,800/3,600-second cells are explicitly outside the competition
  budget.
- Preserve the M1 six-token canvas, uniform-p1 corruption/prior, AdaLN time
  conditioning, constant LR, no warmup, final checkpoints, original results,
  logs, exact configs, checksums, and offline-W&B histories.
- Proper evaluation will use eight fixed paired sampling draws and eight fixed
  corruption draws per checkpoint. Compare longer-minus-600 within LR and
  lower-minus-higher LR within each budget using paired training seeds. Rising
  train fit with rising held-out strict/edit supports optimization limitation;
  rising train fit with flat/falling held-out supports a data ceiling. Report
  ID test strict as the scientific outcome and decompose t=32 OOD into cyclic
  label-reuse/non-reuse subsets; retain combined/OOD only for official-score
  comparability.

Slurm array `18739` was submitted with four seed-blocked tasks at concurrency
four, a 70-minute safety limit, and accepted on four distinct nodes. Its
immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-p1-lr-time-scaling-20260805-0820`.
All 24 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18745` was then
submitted for the 24-checkpoint paired/proper replay, six checkpoints per node,
and accepted running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-p1-lr-time-eval-20260805-0847`.
All 24 proper evaluations and all 24 offline-W&B writes completed with exit
code zero. Exact per-seed results, grouped means, and seed-paired deltas are in
`results/summary.tsv` and `results/summary.json`; the per-example finite-group
audit is in `results/ood-label-reuse.tsv` and
`results/ood-label-reuse.json`.

### Results and hypothesis comparison

| LR | budget | train strict | ID test strict | OOD strict | combined strict | seed SEM | test non-reuse | OOD non-reuse | held-out GIDD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1.668101e-4` | 600 s | 31.37% | 0.147% | 3.929% | 2.038% | 0.398 pp | 0.001% | 0.013% | 2.737 |
| `1.668101e-4` | 1,800 s | 33.59% | 0.189% | 4.658% | 2.423% | 0.578 pp | 0.000% | 0.001% | **2.262** |
| `1.668101e-4` | 3,600 s | 54.21% | 0.171% | **4.952%** | **2.561%** | 0.552 pp | 0.022% | 0.013% | 2.624 |
| `4.641589e-5` | 600 s | 29.28% | **0.208%** | 2.884% | 1.546% | 0.099 pp | 0.012% | 0.003% | 3.277 |
| `4.641589e-5` | 1,800 s | 33.06% | 0.145% | 3.960% | 2.053% | 0.425 pp | 0.015% | 0.021% | 4.363 |
| `4.641589e-5` | 3,600 s | 33.38% | 0.108% | 4.042% | 2.075% | 0.315 pp | 0.018% | 0.009% | 4.223 |

The 1,800/3,600-second rows process about 23.7M/47.5M examples versus 7.87M
at 600 seconds. Final training loss falls from 0.01423 to 0.00252 at the higher
LR and from 0.04011 to 0.00179 at the lower LR. Yet ID test strict remains
between 0.108% and 0.208%. The paired 3,600-minus-600 combined changes are
`+0.523 +/- 0.171` points at the higher LR and `+0.529 +/- 0.262` at the lower
LR, but they are OOD-only: test changes are +0.024 and -0.100 points while OOD
changes are +1.023 and +1.157 points.

The per-example decomposition rejects an algorithmic interpretation of those
aggregate gains. Depending on the cell, about 87%--100% of test correct and
99.5%--100% of OOD correct predictions come from cyclically reusable labels.
At the higher LR, 3,600 seconds changes test non-reuse by only
`+0.021 +/- 0.018` points, with the raw paired change dominated by seed 97,
and changes OOD non-reuse by `0.000 +/- 0.004` points. The lower-LR non-reuse
changes are similarly minute and uncertain. Its 3,600-second checkpoint is
also worse than the higher LR by `-0.486 +/- 0.685` combined points and has
1.60 higher held-out GIDD; delaying optimization does not rescue transfer.

The optimization-time hypothesis is rejected. Six times the competition time
substantially improves fit and strengthens associative cyclic-label retrieval,
but provides no replicated evidence of modular-squaring generalization. Keep
600 seconds for competition-compatible M1 comparisons, do not select from the
shortcut-dominated combined/OOD score alone, and use the x-disjoint diagnostic
as the next architecture/LR decision surface.

## 2026-08-05 — M1 p1 architecture/LR refinement at competition budget

### Hypothesis and planned contract

The first M1 screen only separates capacity and LR at a few coupled points:
4x256 works at the old high LR while 8x512 needs a lower LR. A focused slice
can determine whether width, depth, or their combination is responsible and
locate a usable LR for each scale without another large one-seed search.

- At the 600-second competition budget and batch 512, compare 4x256, 4x512,
  8x256, and 8x512 at LR `4.641589e-4`. Add `1.291550e-3` and
  `1.668101e-4` for 4x256, and `1.668101e-4` plus `4.641589e-5` for 8x512.
  This is eight p1 cells per seed over seeds `17,31,53,97`, one full node per
  seed and four nodes concurrently.
- Preserve the same M1 data, six-token canvas, uniform-p1/AdaLN objective,
  constant LR, no warmup, final checkpoint and offline artifact contract.
  Proper evaluation will use the same fixed eight sampling/corruption draws.
- Make paired width and depth comparisons at LR `4.641589e-4`, and paired LR
  comparisons within 4x256 and 8x512. Select by replicated held-out strict and
  partial-output metrics, not live batch train accuracy or GIDD alone. Rank
  scientific transfer by ID test and audit t=32 OOD label reuse separately.

Slurm array `18781` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/m1-p1-architecture-lr-refinement-20260805-0950`.
After the x-disjoint diagnostic, this wave is interpreted as official benchmark
retrieval/competition optimization, not evidence of algorithmic transfer.
All 32 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18785` was then
submitted for the four-node paired/proper replay and accepted running on four
distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-p1-architecture-lr-refinement-eval-20260805-1002`.
All 32 proper evaluations and offline-W&B writes completed with exit code zero.
The immutable result directory contains `summary.{json,tsv}` and
`ood-label-reuse.{json,tsv}`. Percentages below are four-seed means; uncertainty
on held-out strict is the seed SEM over paired seeds.

| architecture / LR | train strict | held-out strict | ID test | OOD | held-out length | held-out edit | held-out digit, correct length | test non-reuse | OOD non-reuse | test correct from reuse | OOD correct from reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4x256 / `1.291550e-3` | 14.127% | 1.963 +/- 0.803% | 0.545% | 3.381% | 66.63% | 17.36% | 16.64% | 0.1507% | 0.0283% | 84.07% | 99.02% |
| 4x256 / `4.641589e-4` | 22.737% | 1.096 +/- 0.235% | 0.402% | 1.790% | 66.05% | 16.20% | 15.20% | 0.0306% | 0.0244% | 92.82% | 98.53% |
| 4x256 / `1.668101e-4` | 23.017% | 1.648 +/- 0.393% | 0.216% | 3.081% | 66.27% | 16.92% | 16.08% | 0.0094% | 0.0141% | 96.08% | 99.32% |
| 4x512 / `4.641589e-4` | 31.100% | 1.933 +/- 0.118% | 0.392% | 3.474% | 66.10% | 17.82% | 17.38% | 0.0271% | 0.0128% | 96.41% | 99.72% |
| 8x256 / `4.641589e-4` | 16.603% | 1.623 +/- 0.409% | 0.381% | 2.865% | 74.14% | 16.27% | 15.51% | 0.0388% | 0.0411% | 90.22% | 98.45% |
| 8x512 / `1.668101e-4` | 31.275% | 1.985 +/- 0.362% | 0.146% | 3.824% | 69.26% | 17.34% | 16.60% | 0.0047% | 0.0013% | 96.46% | 99.98% |
| 8x512 / `4.641589e-4` | 28.854% | 1.915 +/- 0.563% | 0.173% | 3.657% | 71.97% | 17.14% | 16.42% | 0.0153% | 0.0064% | 92.93% | 99.74% |
| 8x512 / `4.641589e-5` | 28.853% | 1.602 +/- 0.066% | 0.164% | 3.040% | 66.34% | 17.17% | 16.46% | 0.0024% | 0.0051% | 98.45% | 99.85% |

At the common `4.641589e-4` LR, widening 4x256 to 4x512 gives the only
precise paired aggregate gain, `+0.837 +/- 0.163` held-out points. It changes ID
test by `-0.010` points but OOD by `+1.684` points. Making 4x256 deeper gives
`+0.527 +/- 0.491` points, and making it both deeper and wider gives
`+0.819 +/- 0.381`; those effects likewise come from OOD (`+1.075` and
`+1.868` points) while ID test changes by `-0.021` and `-0.229` points.
Within 4x256, both lower LRs increase train fit by about 8.6--8.9 points but
reduce held-out strict by `0.315--0.867` points relative to the old high LR.
Within 8x512, neither `4.641589e-4` nor `4.641589e-5` separates reliably from
`1.668101e-4`.

The capacity hypothesis is accepted only for the shortcut-dominated official
surface: width improves cyclic-label retrieval. It is rejected as evidence of
algorithmic transfer. Depending on cell, 84.1--98.5% of correct ID-test samples
and 98.5--100.0% of correct OOD samples come from the finite-group reuse subset;
non-reuse exact accuracy is at most 0.151% on test and 0.041% on OOD. Together
with the x-disjoint result, no architecture/LR cell learns a transferable
modular-squaring procedure. For a competition-score branch, retain 4x512 at
`4.641589e-4` and 8x512 at `1.668101e-4`; for scientific decisions, do not rank
these cells by the combined official score.

## 2026-08-05 — Out-of-competition M1 x-disjoint diagnostic

### Hypothesis and planned contract

The official prompt-level M1 split reuses almost every x across train/test and
allows cyclically identical labels across t. A matched x-grouped split can test
whether the same p1 capacity/LR settings learn anything beyond associative
retrieval while holding row counts, fixed modulus, ID time steps, model, and
600-second budget constant.

- Generate a separate public diagnostic dataset with fixed `N=101*103`, ID
  `t=4,8,16`, 10,000 x groups, `split_group=x`, and seed 45. It has exactly
  27,000 train rows from 9,000 x and 3,000 test rows from 1,000 disjoint x;
  train/test have zero x or prompt overlap. The benchmark-compatible t=32 OOD
  has 3,000 rows and is interpreted separately because 2,636 x overlap train.
  Train target entropy is identical to three decimals (10.312 bits), and
  official/x-disjoint test entropy is 10.017/9.949 bits with nearly identical
  output-length distributions, so the diagnostic is not made harder by a
  large label-imbalance shift.
- Dataset root:
  `/fsx/mikolaj/data/one-layer-deeper/data/generated/squaring_mod_new11_medium_bidirectional_fixed_n_10403_t4816_xsplit_diag_s45`.
  SHA256 values for config/train/test/OOD are respectively
  `d6961a4c9779b5adb0b703b41a04e9c368418fe81bad32f75c7a9eaf6f13d2ab`,
  `960b9c872cac25c131da1a4a266fb56338fd2a68d43d2a5fe6b9351d9c4b29cf`,
  `b270d9f9d07d09c97a5a4c571d0ff477ecec56f4deedafa98a1dae75e50f3f32`,
  and `02c6f9099c583f502a661beda31c2e835e4f5ff4aedb7869603bbcd740dbd8fb`.
- Run the same eight-cell p1 architecture/LR refinement and seeds
  `17,31,53,97`. ID test strict/non-reuse exact is the primary diagnostic; any
  official-split winner that collapses here is a retrieval optimizer rather
  than an algorithmic transfer improvement.

Slurm array `18749` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/m1-p1-x-disjoint-architecture-lr-20260805-0856`.
All 32 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18753` was then
submitted for the four-node paired/proper replay and accepted running on four
distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-p1-x-disjoint-architecture-lr-eval-20260805-0907`.
All 32 proper evaluations and offline-W&B writes completed with exit code zero.
Exact seed rows and replicated comparisons are in `results/summary.tsv` and
`results/summary.json`; `results/ood-label-reuse.tsv` and
`results/ood-label-reuse.json` verify zero reusable test cases and decompose
the intentionally overlapping OOD split.

### Results and hypothesis comparison

| architecture / LR | train strict | x-disjoint test strict | seed SEM | test length | test conditional digit | OOD strict | OOD non-reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4x256 / `1.291550e-3` | 15.56% | 0.028% | 0.010 pp | 52.02% | 10.56% | 1.133% | 0.050% |
| 4x256 / `4.641589e-4` | 23.76% | 0.022% | 0.012 pp | 44.83% | 11.04% | 2.522% | 0.038% |
| 4x256 / `1.668101e-4` | 14.29% | 0.033% | 0.012 pp | 42.75% | 10.83% | 0.917% | 0.036% |
| 4x512 / `4.641589e-4` | 30.53% | 0.013% | 0.007 pp | 47.01% | 10.73% | **4.613%** | 0.003% |
| 8x256 / `4.641589e-4` | 9.45% | **0.115%** | 0.066 pp | **66.30%** | **11.05%** | 1.979% | **0.078%** |
| 8x512 / `4.641589e-4` | 26.72% | 0.010% | 0.006 pp | 62.35% | 10.45% | 2.521% | 0.004% |
| 8x512 / `1.668101e-4` | **31.15%** | 0.006% | 0.004 pp | 52.68% | 10.43% | 4.209% | 0.003% |
| 8x512 / `4.641589e-5` | 30.18% | 0.007% | 0.002 pp | 45.61% | 10.68% | 3.889% | 0.028% |

Every test row is non-reuse by construction. The best constant-answer baseline
on this public test is 8/3,000, or 0.267%; all eight replicated model means are
below it. The nominal 8x256 leader is seed-unstable (per-seed means 0.042%,
0.308%, 0.025%, and 0.083%) and does not improve content: test normalized edit
is 12.74% and conditional-digit accuracy 11.05%, comparable to the
10.43%--11.04% range of every other cell. Its better 66.30% output-length rate
therefore does not establish partial modular arithmetic.

The OOD contrast is sharp. That split retains 2,636/3,000 x values seen during
training and contains 502 cyclically reusable labels. Across cells, 86.9%--
99.96% of OOD correct predictions come from those 502 cases; non-reuse exact
stays between 0.003% and 0.078%. Increasing fit from the 8x256 cell to 4x512 or
8x512 raises OOD retrieval to roughly 4%--4.6% while reducing x-disjoint test
to at most 0.013%.

The algorithmic-transfer hypothesis is rejected across this architecture/LR
slice. Capacity and LR control how strongly p1 stores and retrieves seen-x
labels, but no replicated setting learns useful modular-squaring content for
new x. Official M1 architecture/batch work may still optimize the competition
shortcut and will be labeled as such; it is not the next scientific priority.
Proceed first to the non-reuse E1 p0 interaction and harder-task/data-support
diagnostics.

## 2026-08-05 — M1 p1 batch-size/LR refinement

### Hypothesis and planned contract

Every successful M1 p1 result so far uses batch 512, but the broad E1 p1 grid
favored batch 64 on mean strict accuracy. Smaller batches provide more optimizer
updates and gradient noise within the same 600-second budget and may reduce the
sharp retrieval/memorization behavior seen at batch 512.

- For 4x256 at LR `1.291550e-3`, compare physical/effective batches 64, 256,
  and 512; at LR `4.641589e-4`, compare batches 64 and 512. For 8x512 at LR
  `1.668101e-4`, compare batches 64, 256, and 512. All use accumulation one,
  constant LR, no warmup, M1 canvas six, and the 600-second competition budget.
- Replicate the eight cells at seeds `17,31,53,97`, blocked one seed/node.
  Compare batch sizes with paired seeds while reporting optimizer steps and
  examples processed because wall-clock throughput changes with batch.
- Run first on official M1 for competition score, but select scientific
  improvements by test non-reuse exact. If a smaller-batch winner emerges,
  transfer only that setting to the x-disjoint diagnostic.

Slurm array `18789` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/m1-p1-batch-lr-refinement-20260805-1021`.
All 32 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18793` was then
submitted for the four-node paired/proper replay and accepted running on four
distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/m1-p1-batch-lr-refinement-eval-20260805-1035`.
All 32 proper evaluations and offline-W&B writes completed with exit code zero.
Exact seed rows and paired effects are retained in `results/summary.{json,tsv}`;
the reuse decomposition is in `results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| architecture / batch / LR | train strict | held-out strict | seed SEM | ID test | OOD | test non-reuse | OOD non-reuse | steps | examples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4x256 / 64 / `1.291550e-3` | 0.026% | 0.020% | 0.003 pp | 0.023% | 0.017% | 0.0200% | 0.0154% | 28,657 | 1.83M |
| 4x256 / 256 / `1.291550e-3` | 0.230% | 0.139% | 0.057 pp | 0.161% | 0.117% | 0.1330% | 0.0925% | 26,799 | 6.86M |
| 4x256 / 512 / `1.291550e-3` | 14.322% | 1.897% | 0.650 pp | 0.547% | 3.248% | 0.1283% | 0.0321% | 24,977 | 12.79M |
| 4x256 / 64 / `4.641589e-4` | 0.031% | 0.028% | 0.005 pp | 0.027% | 0.029% | 0.0282% | 0.0270% | 28,656 | 1.83M |
| 4x256 / 512 / `4.641589e-4` | 23.461% | 1.027% | 0.212 pp | 0.342% | 1.713% | 0.0306% | 0.0398% | 25,067 | 12.83M |
| 8x512 / 64 / `1.668101e-4` | 0.033% | 0.029% | 0.004 pp | 0.028% | 0.030% | 0.0282% | 0.0244% | 17,184 | 1.10M |
| 8x512 / 256 / `1.668101e-4` | 8.448% | 0.431% | 0.113 pp | 0.175% | 0.686% | 0.0483% | 0.0527% | 16,388 | 4.20M |
| 8x512 / 512 / `1.668101e-4` | 31.184% | **2.120%** | 0.376 pp | 0.217% | **4.023%** | 0.0177% | 0.0051% | 15,508 | 7.94M |

At 4x256/high LR, batch 256 and 64 lose `1.758 +/- 0.679` and
`1.878 +/- 0.649` held-out points paired against batch 512. At 8x512, they lose
`1.689 +/- 0.336` and `2.091 +/- 0.378` points. Smaller batches make only
0.8--3.7k more optimizer updates, but each update contains fewer examples:
processed examples fall by 3.75--10.95M, and train strict collapses by
14.1--31.2 points. The proposed extra-update/noise benefit never reaches the
fitting transition in this fixed wall time.

The smaller-batch hypothesis is rejected. Batch 512 remains the competition
choice for these M1 p1 scales. The best aggregate cell, 8x512/batch512, is
again an OOD-retrieval result: 90.5% of its correct ID-test samples and 99.9%
of its correct OOD samples come from the reuse subsets, with only 0.0177% and
0.0051% non-reuse exact. No smaller-batch cell provides a replicated clean
transfer signal, so none is promoted to the x-disjoint diagnostic.

## 2026-08-05 — E5 training-time scaling beyond its competition budget

### Hypothesis and planned contract

E5 has 4,800 train prompts but only a 60-second competition budget. Unlike E1,
its larger, variable-modulus/depth support may prevent immediate memorization,
so additional optimizer time could improve rather than damage generalization.

- Train the direct-transfer p0 and p1 configurations at 60, 300, and 900
  seconds for seeds `17,31,53,97`. The 300/900-second cells are explicitly
  non-competition diagnostics; all use canvas length five, constant LR, and no
  warmup.
- Block all six endpoint/budget cells for one seed on one node, using six GPUs;
  four nodes run concurrently. Retain final checkpoints, exact source/config/
  manifest snapshots, original evaluator output, logs, statuses, checksums, and
  offline-W&B history.
- Follow with the same paired/proper replay and compare each longer budget to
  its same-seed 60-second control. Continued train/loss improvement plus rising
  held-out strict/partial-output metrics supports time limitation; rising train
  fit with flat or falling held-out metrics supports another data/generalization
  ceiling.

A pre-submission split audit found zero exact-prompt overlap, 6/1,200 test and
20/600 OOD cyclic label-reuse cases. In the existing four-seed p1 transfer
replay, none of the mean 1.281 correct test examples per checkpoint/draw and
only 0.063 of the mean 0.750 OOD correct examples came from reuse cases. E5's
tiny starting accuracy is therefore predominantly non-reuse, making it a
cleaner longer-time diagnostic than official M1.
The public target-mode baselines are 1.00% on test and 2.00% on OOD (the most
frequent exact answers occur 12/1,200 and 12/600 times); report them alongside
model exact accuracy so sub-mode scores are not mistaken for learned transfer.

Slurm array `18765` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e5-training-time-scaling-20260805-0923`.
All 24 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18769` was then
submitted for the four-node paired/proper replay and accepted running on four
distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e5-training-time-eval-20260805-0940`.
All 24 proper evaluations and offline-W&B writes completed with exit code zero.
Exact seed rows and paired time deltas are in `results/summary.tsv` and
`results/summary.json`; per-example cyclic-reuse decomposition is in
`results/ood-label-reuse.tsv` and `results/ood-label-reuse.json`.

### Results and hypothesis comparison

| endpoint | budget | train strict | test strict | OOD strict | held-out strict | seed SEM | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 | 60 s | 0.09% | **0.188%** | **0.208%** | **0.198%** | 0.069 pp | **0.317** |
| p0 | 300 s | 0.12% | 0.021% | 0.042% | 0.031% | 0.031 pp | 0.309 |
| p0 | 900 s | **32.55%** | 0.146% | 0.042% | 0.094% | 0.039 pp | 0.715 |
| p1 | 60 s | 0.08% | **0.089%** | 0.109% | 0.099% | 0.010 pp | **0.555** |
| p1 | 300 s | 48.98% | 0.042% | **0.427%** | **0.234%** | 0.040 pp | 5.661 |
| p1 | 900 s | **50.17%** | 0.021% | 0.219% | 0.120% | 0.016 pp | 4.986 |

For p0, the seed-paired 900-minus-60 change is `-0.104 +/- 0.060` held-out
points despite +32.46 train points; test/OOD changes are -0.042/-0.167 points.
For p1, 300 seconds adds 48.90 train points and `+0.135 +/- 0.038` combined
points, but test changes by -0.047 while OOD changes by +0.318. At 900 seconds
the paired test change is -0.068 points and the combined change has shrunk to
`+0.021 +/- 0.019`.

The OOD-only p1 improvement is another finite-group shortcut. At 300 seconds,
94.5% of OOD correct predictions come from the 20/600 cyclic-reuse cases and
non-reuse OOD strict is only 0.027%; at 900 seconds the corresponding values
are 90.0% and 0.032%. Test non-reuse is 0.042%/0.021% at 300/900 seconds. P0's
900-second OOD correct predictions all come from reuse, although its test
non-reuse score remains 0.147%. Every cell is also far below the public
constant-answer baselines of 1.00% test and 2.00% OOD, so none constitutes
useful exact transfer.

The longer-time hypothesis is rejected. E5's 4,800 distinct training examples
delay the fitting transition—p1 fits by 300 seconds and p0 only near 900—but
once fit rises, held-out proper loss worsens and non-reuse exact does not.
Competition time is not the main limitation for either transferred recipe;
more of the same training mainly memorizes prompts and the small reusable-label
subset.

## 2026-08-05 — Out-of-competition E1 cross-task data augmentation

### Hypothesis and planned contract

The nested-support curve identifies unique data as E1's immediate ceiling. A
diagnostic mixture can test whether more public examples from the same modular-
squaring family teach transferable structure, even when their modulus/depth
distribution is E2 rather than E1. This is explicitly not a competition-
compatible E1 run.

- Keep all 600 E1 train prompts and add nested, prompt-hash-selected prefixes
  of 0, 300, 900, or 1,800 E2 train prompts, stratified equally across E2
  `t=1,2,4`. Selection uses only `input_ids` and time-step strata, never labels.
- Preserve E1 test, OOD, and every depth file byte-for-byte. A preflight found
  that public E2 train is not automatically disjoint from E1's OOD-N depth
  profiles: the first 300-prefix exposed 13 overlaps, and 93 of all 1,920 E2
  train prompts overlap some E1 evaluation/depth prompt. Exclude all 93 before
  selection, then hard-fail if any selected prompt overlaps any E1 non-train
  split. The validated 1,800-prefix has zero overlap and 600 prompts from each
  E2 time stratum.
- Train the unchanged selected p0/p1 configurations for 60 seconds at seeds
  `17,31,53,97`, blocked by seed and node. Compare same-seed E1 held-out strict,
  partial-output, GIDD, train-fit, and throughput metrics to the E1-only
  control. An improvement supports cross-modulus data transfer; a regression
  means extra off-distribution prompts do not substitute for more E1 support.
- Preserve constructed datasets, selection/exclusion metadata, source hashes,
  configs, checkpoints, results, logs, statuses, checksums, and offline-W&B
  files. Interpret only the fixed E1 held-out/depth files.

Slurm array `18773` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e1-cross-task-augmentation-20260805-0943`.
The launcher constructed and revalidated all four leakage-filtered train roots
before submission. All 32 trainings, final checkpoints, original evaluator
results, and offline-W&B writes completed with exit code zero. Slurm array
`18777` was then submitted for the four-node paired/proper replay and accepted
running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-cross-task-augmentation-eval-20260805-0945`.
All 32 proper evaluations and offline-W&B writes completed with exit code zero.
Exact seed rows and paired augmentation effects are in `results/summary.tsv`
and `results/summary.json`. The reuse analyzer gained an explicit
`--reference-run-id` mode: it uses the E1-only training split to define reuse
only after proving every varying-data manifest has exactly identical decoded
test/OOD rows. Its persisted outputs are `results/ood-label-reuse.tsv` and
`results/ood-label-reuse.json`; default common-dataset safety is unchanged.

### Results and hypothesis comparison

| endpoint | added E2 prompts | train strict | test strict | OOD strict | held-out strict | seed SEM | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 | 0 | 2.67% | 2.33% | 0.75% | 1.54% | 0.45 pp | **0.2224** |
| p0 | 300 | 2.11% | 1.83% | 0.75% | 1.29% | 0.38 pp | 0.2311 |
| p0 | 900 | 0.98% | **3.67%** | 0.00% | **1.83%** | 0.22 pp | 0.2250 |
| p0 | 1,800 | 0.41% | 0.00% | 0.00% | 0.00% | 0.00 pp | 0.2436 |
| p1 | 0 | 3.77% | 1.98% | 3.41% | 2.69% | 0.05 pp | 0.3084 |
| p1 | 300 | 2.32% | 1.77% | 2.13% | 1.95% | 0.37 pp | 0.3231 |
| p1 | 900 | 1.56% | 2.21% | **4.16%** | **3.18%** | 0.09 pp | 0.2998 |
| p1 | 1,800 | 1.50% | **2.40%** | 3.94% | 3.17% | 0.12 pp | **0.2991** |

P1 has a non-monotonic small-mixture transition: +300 hurts, while +900 and
+1,800 improve held-out strict by `+0.490 +/- 0.085` and
`+0.474 +/- 0.129` points paired across seeds. The larger mixtures also reduce
train strict by about 2.2 points and improve GIDD by 0.0086--0.0093, consistent
with broader support reducing E1 memorization rather than merely fitting more.
The cleanest outcome is +1,800 test non-reuse: 1.97% to 2.43%, a paired
`+0.459 +/- 0.115`-point gain, with all four seed differences positive. OOD
non-reuse changes from 3.30% to 3.74% (`+0.442 +/- 0.556`), noisier but not the
source of the ID improvement. Added E2 rows use a different modulus and cannot
create new E1 same-`(N,x)` reuse cases.

Wall-clock throughput is a caveat, not a sufficient alternative explanation.
At p1 +0/+1,800, mean steps rise from 280 to 806 and processed examples from
143k to 412k because very short one-batch E1 epochs have high restart overhead.
However, prior same-data time scaling shows that extra E1 updates reduce rather
than improve held-out accuracy, while here train fit falls and non-reuse test
improves. The evidence therefore favors unique cross-modulus support, although
a compute-matched mixture study would isolate it more sharply.

P0 does not transfer reliably. Its +900 cell gains 1.33 test points but loses
0.75 OOD points (`+0.292 +/- 0.375` combined), and +1,800 collapses strict to
zero despite better length/edit statistics. The p0 representation/objective is
more sensitive to the changed target distribution.

The cross-task-data hypothesis is supported for p1 at sufficiently large
mixtures and rejected for p0. This is explicitly outside competition rules,
but it strengthens the earlier unique-support result: additional related-task
data, not longer replay of the same prompts, is the first intervention here to
produce a replicated clean ID non-reuse gain.

## 2026-08-05 — P0 time-conditioning and weight-decay interaction

### Hypothesis and planned contract

The independent E1 ablations show that p0 time conditioning and weight decay
0.3 both improve strict accuracy. A focused interaction screen will determine
whether the gains combine and whether the optimum is a broad regularization
region rather than another selected single-seed spike. The aggregate gains are
split-asymmetric: control is 2.67% test/0.25% OOD, time conditioning is
3.67%/5.00%, and weight decay 0.3 is 2.50%/3.75%. Therefore report paired test
and OOD separately and use the newly retained p0 records to measure accuracy
outside E1's 7-test/8-OOD cyclic-label-reuse subsets.

- Hold p0 at depth 2/width 256/batch 64, constant LR, no warmup, and 60 seconds.
  Replicate eight cells across seeds `17,31,53,97`: time-conditioned weight
  decay 0, 0.03, 0.1, 0.3, and 1.0; time-conditioned weight decay 0.3 plus loss
  floor 0.01; no-time weight decay 0.3; and time-conditioned weight decay 0.3
  at LR `4.641589e-4`.
- Block all eight variants for one seed on one node. Use the time-conditioned
  weight-decay-0.03 cell as the paired control, preserve all checkpoints and
  offline artifacts, and select recommendations by four-seed mean/delta plus
  GIDD/partial-output consistency—not the best raw seed.

Slurm array `18757` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e1-p0-time-weight-decay-screen-20260805-0917`.
All 32 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18761` was then
submitted for the four-node proper replay and accepted running on four distinct
nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p0-time-weight-decay-eval-20260805-0919`.
All 32 proper evaluations and offline-W&B writes completed with exit code zero.
Exact seed rows and paired variant-minus-control effects are in
`results/summary.tsv` and `results/summary.json`; the newly retained p0 records
successfully produced `results/ood-label-reuse.tsv` and
`results/ood-label-reuse.json`.

### Results and hypothesis comparison

| time conditioning / WD / objective | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| time / 0.03 control | 1.21% | 0.42 pp | 2.17% | 0.25% | 1.92% | 0.27% | 0.2144 |
| time / 0 | **4.25%** | 1.72 pp | **4.50%** | 4.00% | **4.37%** | 4.35% | 0.2117 |
| time / 0.1 | 2.79% | 0.49 pp | 3.33% | 2.25% | 3.32% | 1.90% | 0.2010 |
| time / 0.3 | 3.83% | 1.11 pp | 1.67% | **6.00%** | 1.75% | **5.71%** | **0.2008** |
| time / 1.0 | 2.83% | 0.94 pp | 1.17% | 4.50% | 1.22% | 3.80% | 0.2093 |
| time / 0.3 / low loss floor | 3.88% | 1.08 pp | 2.00% | 5.75% | 2.10% | 5.44% | 0.2009 |
| no time / 0.3 | 2.58% | 0.39 pp | 2.67% | 2.50% | 2.62% | 1.63% | 0.2036 |
| time / 0.3 / lower LR | 2.25% | 0.54 pp | 1.50% | 3.00% | 1.40% | 2.72% | 0.2154 |

All values are four-seed means. Relative to the within-wave time/WD0.03
control, WD0 changes strict by `+3.04 +/- 1.58` points, WD0.1 by
`+1.58 +/- 0.57`, and WD0.3 by `+2.63 +/- 0.74`. The WD0 mean is highest but
seed-variable; WD0.3 has the best GIDD and a more precise aggregate gain.
Within-wave throughput is effectively exact: group means span only
1,985.5--1,988.5 optimizer steps, so these paired changes are not a step-count
artifact.
Raising WD from 0.3 to 1.0 changes strict by `-1.00 +/- 0.27` points. At WD0.3,
time conditioning changes combined strict by `+1.25 +/- 1.08` points versus
no time, split as -1.00 test and +3.50 OOD; the interaction direction is not
replicated precisely. Lowering the loss floor at WD0.3 is neutral
(`+0.04 +/- 0.39`), while the lower LR raises train fit but changes held-out
strict by `-1.58 +/- 1.01` points.

The gains are not explained by E1's small cyclic-label subsets. Time/WD0 has
4.37% test and 4.35% OOD non-reuse strict; time/WD0.3 has 1.75% and 5.71%.
This validates the p0 record extension and preserves WD0 and WD0.3 as the two
accuracy/regularization candidates, rather than selecting a reusable-label
mode.

A required reproducibility caveat prevents combining this table naively with
the earlier regularization milestone. The earlier time/WD0.03 source and
manifest are byte-identical to this control apart from run labels, but its
four seeds stopped at 1,756--1,828 optimizer steps; the current control reaches
1,902--2,045 because a node contains a different mix of companion workloads.
The earlier/current held-out means are 4.33%/1.21%. Under a wall-clock budget,
same-source runs are not fixed-step replicas, and E1 is sensitive to modest
additional overfitting. Only within-wave, seed-blocked effects above are treated
as causal. A later fixed-step or same-mixture replication is required before
calling time/WD0 or time/WD0.3 a stable final winner.

The combination hypothesis is partly supported: a broad time-conditioned
WD0--0.3 region beats the anomalously weak WD0.03 control, but the specific
time-by-WD0.3 interaction is uncertain and split-asymmetric. Do not promote a
single setting yet; retain WD0 and WD0.3 for a matched-compute replication.

## 2026-08-05 — Compute-matched p1 cross-task data/time trajectories

### Hypothesis and planned contract

The first E1+E2 diagnostic produced a replicated non-reuse ID gain for p1, but
the larger unique dataset also reduced short-epoch restart overhead and raised
the number of optimizer steps in 60 seconds. A fixed physical dataset length
and a time trajectory can isolate support diversity from that throughput
change and test whether related unique data delays same-data overfitting.

- Compare the same 600 E1 train prompts repeated four times against 600 E1 plus
  1,800 leakage-filtered E2 train prompts. Both physical train files contain
  exactly 2,400 rows; the unique supports are 600 and 2,400. Preserve E1 test,
  OOD, and depth files byte-for-byte and retain the prior prompt-only nested E2
  selection and hard zero-overlap check.
- Hold p1 at 4x128, batch 512, LR `1.291550e-3`, constant LR, no warmup, and a
  four-token canvas. Train both data conditions at 60, 180, 600, and 1,800
  seconds for seeds `17,31,53,97`. The 60-second point is competition-budget
  compute but the mixed data is not competition-compatible; all longer points
  are explicitly out-of-competition diagnostics.
- Block all eight data/time cells for one seed on one eight-H100 node, with
  four nodes concurrently. Follow every saved final checkpoint with eight
  paired sampling and corruption draws. Primary comparisons are same-budget
  E2-minus-control strict/non-reuse accuracy and within-data time trajectories;
  the difference-in-differences tests whether unique support changes the
  effect of longer training.
- Retain constructed datasets and selection metadata, exact manifests/source/
  configs, checkpoints, results, logs, statuses, checksums, and offline-W&B
  histories. Report optimizer steps and processed examples to verify that the
  physical-length match removed the prior throughput caveat.

The launcher constructed and revalidated both fixed-2,400-row datasets, then
submitted Slurm array `18797` with four seed-blocked tasks at concurrency four.
It was accepted running on four distinct nodes. The immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-cross-task-compute-matched-20260805-1041`.
All 32 trainings, final checkpoints, original evaluator results, and offline-
W&B writes completed with exit code zero. Slurm array `18801` was then
submitted for the four-node paired/proper replay and accepted running on four
distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-cross-task-compute-matched-eval-20260805-1114`.
All 32 proper evaluations and offline-W&B writes completed with exit code zero.
Exact seed rows and paired data/time effects are in `results/summary.{json,tsv}`;
the E1-control-defined reuse audit is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| E2 added / budget | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD | steps / examples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 / 60 s | 94.99% | 2.90% | 0.54 pp | 1.96% | 3.84% | 1.18% | 0.03% | 3.302 | 995 / 0.509M |
| 1,800 / 60 s | 1.90% | 2.27% | 0.41 pp | 2.29% | 2.25% | **2.34%** | **2.14%** | **0.300** | 998 / 0.511M |
| 0 / 180 s | 99.73% | 3.10% | 0.49 pp | 1.98% | 4.22% | 1.12% | 0.51% | 5.088 | 3,068 / 1.571M |
| 1,800 / 180 s | 92.65% | 3.17% | 0.45 pp | 1.56% | 4.78% | 0.68% | 0.58% | 3.009 | 3,070 / 1.572M |
| 0 / 600 s | 99.78% | 3.69% | 1.42 pp | 3.67% | 3.72% | 2.23% | 0.31% | 5.445 | 10,438 / 5.344M |
| 1,800 / 600 s | 98.74% | 3.03% | 0.60 pp | 1.46% | 4.59% | 0.76% | 0.54% | 4.326 | 10,441 / 5.346M |
| 0 / 1,800 s | 99.92% | **4.77%** | 2.00 pp | **5.60%** | 3.94% | **4.24%** | 0.31% | 5.664 | 31,808 / 16.286M |
| 1,800 / 1,800 s | 99.06% | 2.97% | 0.60 pp | 1.81% | 4.13% | 0.90% | 0.20% | 4.274 | 31,821 / 16.292M |

The physical match succeeds: within every budget, the conditions differ by at
most 13 mean optimizer steps and 0.007M examples. At 60 seconds, adding E2
changes aggregate strict by `-0.630 +/- 0.474` points, but that aggregate is
misleading. It changes non-reuse test by **`+1.158 +/- 0.426` points** and
non-reuse OOD by **`+2.106 +/- 0.409` points**. The repeated-E1 control obtains
32.7% of test and 99.1% of OOD correct predictions from just 7/150 and 8/100
reuse cases; the mixed model obtains only 3.5% and 12.3% from them. It also
improves length by 12.44 points, edit by 2.47 points, and held-out GIDD by
3.002 despite 93.1 points lower train fit. This confirms that the first
augmentation's clean-content gain was not an epoch-restart/throughput artifact.

The benefit is narrow in optimization time. At 180 seconds, mixed-minus-control
non-reuse changes are `-0.437 +/- 0.447` test and `+0.068 +/- 0.510` OOD points;
at 600 seconds they are `-1.464 +/- 0.765` and `+0.238 +/- 0.564`; at 1,800
seconds they are `-3.344 +/- 2.637` and `-0.102 +/- 0.420`. Mixed-data train fit
jumps from 1.9% to 92.6% by 180 seconds, and its GIDD rises from 0.300 to
3.009--4.326. Longer training does not preserve or amplify the clean gain.
The repeated-control 1,800-second mean is itself seed-unstable (2.00-point
SEM) and should not be read as a robust algorithmic improvement.

The unique-related-data hypothesis is accepted at the 60-second early-stopped
point and the claim that it prevents eventual memorization is rejected. More
unique data produces the clearest replicated clean-content improvement in the
campaign, but p1 still crosses into memorization quickly. For E1 p1, retain the
60-second 600-E1+1,800-E2 diagnostic as the scientific clean-transfer recipe;
do not extend training merely because the larger dataset has not yet fit.

## 2026-08-05 — Fresh-seed fixed-step p0 weight-decay replication

### Hypothesis and planned contract

The wall-clock p0 interaction screen found a broad time-conditioned WD 0--0.3
region, but an identical source/config control changed sharply across waves
when node throughput moved its stopping point from roughly 1,800 to 2,000
steps. A fresh-seed fixed-step design can determine whether the WD effect is
real and whether its ordering changes across that narrow fitting transition.

- Compare time-conditioned WD `0`, `0.03`, `0.1`, and `0.3` at exactly 1,600
  and 2,000 optimizer steps. Hold p0 at 2x256, batch 64, LR
  `1.291550e-3`, constant LR, no warmup, loss floor 0.1, and canvas four.
- Use fresh seeds `101,211,307,401`, with all eight WD/step cells for one seed
  sharing an eight-H100 node. Set a 180-second safety time budget so `MAX_STEPS`,
  rather than node speed, is the stopping condition; this diagnostic is not a
  competition-budget run.
- Follow all 32 final checkpoints with the existing eight-draw proper replay
  and finite-group label-reuse audit. Report paired WD-minus-WD0.03 effects
  within each fixed step and paired 2,000-minus-1,600 effects within each WD.
  A stable WD effect must reproduce in direction across both step targets and
  remain present outside the tiny reuse subsets.
- Retain exact manifests/source/configs, checkpoints, logs, statuses, results,
  checksums, per-example records, and offline-W&B artifacts under immutable
  run roots.

Slurm array `18805` was submitted with four fresh-seed-blocked tasks at
concurrency four and accepted running on four distinct nodes. Its immutable
training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p0-fixed-step-weight-decay-20260805-1118`.
All 32 trainings stopped at exactly the requested 1,600 or 2,000 steps; all
checkpoints, original evaluator results, and offline-W&B writes completed with
exit code zero. Slurm array `18811` then completed the four-node proper replay
before the post-submit queue check. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p0-fixed-step-weight-decay-eval-20260805-1120`.
All 32 proper evaluations, four array tasks, and offline-W&B writes have zero
status. Exact rows and paired effects are in `results/summary.{json,tsv}` and
the non-reuse decomposition is in `results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| WD / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 / 1,600 | 3.71% | 3.17% | 1.34 pp | 3.33% | 3.00% | 3.50% | 3.26% | 0.2354 |
| 0.03 / 1,600 | 4.21% | **4.00%** | 1.38 pp | 2.50% | **5.50%** | 2.62% | **5.98%** | **0.2006** |
| 0.1 / 1,600 | 4.46% | 2.92% | 0.70 pp | 1.83% | 4.00% | 1.92% | 4.35% | 0.2038 |
| 0.3 / 1,600 | 5.71% | 3.67% | 0.97 pp | 2.83% | 4.50% | 2.97% | 4.08% | 0.2237 |
| 0 / 2,000 | 5.08% | 1.67% | 0.79 pp | 2.33% | 1.00% | 2.45% | 1.09% | 0.2103 |
| 0.03 / 2,000 | 4.42% | 3.17% | 1.31 pp | 2.33% | 4.00% | 2.45% | 3.80% | **0.2019** |
| 0.1 / 2,000 | 4.88% | 1.50% | 0.30 pp | 2.50% | 0.50% | 2.62% | 0.54% | 0.2067 |
| 0.3 / 2,000 | 6.75% | **3.71%** | 1.05 pp | **2.67%** | **4.75%** | **2.62%** | **4.35%** | 0.2279 |

Relative to WD0.03, WD0/0.1/0.3 change 1,600-step strict by
`-0.83 +/- 1.18`, `-1.08 +/- 0.95`, and `-0.33 +/- 1.50` points. At 2,000
steps the changes are `-1.50 +/- 2.01`, `-1.67 +/- 1.60`, and
`+0.54 +/- 0.91`. None is a replicated accuracy improvement. The
2,000-minus-1,600 effect is `-1.50 +/- 1.70` for WD0,
`-0.83 +/- 1.58` for WD0.03, `-1.42 +/- 0.74` for WD0.1, and
`+0.04 +/- 0.98` for WD0.3. Stronger WD0.3 is the only step-stable mean, but it
has worse GIDD and does not beat WD0.03 precisely. Reuse removal leaves the
same ordering; the effects are not driven by the 7-test/8-OOD reuse cases.

The prior claim that a WD0--0.3 region beats WD0.03 is rejected on fresh seeds
at fixed compute. The narrower statement that WD0.3 can stabilize p0 across
the 1,600--2,000-step transition is weakly supported, not an accuracy win.
Retain time conditioning, but keep WD0.03 as the conservative competition
default; if exact fixed-step control is available, select around 1,600 steps
rather than relying on a 60-second wall-clock stop. Do not promote WD0 or WD0.3
from the earlier wall-clock wave.

## 2026-08-05 — Fixed-step related-data transfer to harder E2

### Hypothesis and planned contract

Unique E2 examples improve E1 p1 in the first augmentation diagnostic. If that
effect reflects reusable cross-modulus structure rather than only regularizing
the smaller task, adding leakage-clean E1 examples should also improve E2 at a
fixed number of updates/examples. E2 is the only harder direct-transfer task
where p1 already has a precise advantage over p0, making it the most sensitive
harder-task target.

- Compare the unchanged 1,920-example E2 train split against E2 plus all 600
  E1 train prompts. A prompt-only audit found zero E1-train overlap with every
  E2 evaluation/depth prompt. Preserve all E2 non-train files byte-for-byte and
  store the selection audit with the constructed datasets.
- Hold p1 at 4x128, batch 512, time-conditioned uniform diffusion, constant LR,
  no warmup, and canvas four. Cross LR `1.291550e-3` and `4.641589e-4` with
  exact optimizer-step targets 700 and 3,000 for both data conditions. Fixed
  steps make processed examples equal even though physical file lengths differ.
- Replicate seeds `17,31,53,97`, one full eight-cell block per eight-H100 node,
  with four nodes concurrently. A 600-second manifest time is only a safety
  bound; `MAX_STEPS` is the intended stopping condition, so every cell is an
  out-of-competition diagnostic.
- Follow all 32 final checkpoints with the E2 paired eight-draw proper replay
  and finite-group reuse audit. Report paired E1-added-minus-E2-only effects
  within LR/step and 3,000-minus-700 effects within data/LR, including ID,
  OOD, non-reuse, partial-output, train-fit, and GIDD metrics.
- Retain exact datasets, manifests/source/configs, checkpoints, logs, statuses,
  results, per-example records, checksums, and offline-W&B artifacts in
  immutable run roots.

The launcher constructed both datasets and verified that all 600 source E1
prompts are clean against every E2 evaluation/depth prompt. Slurm array `18815`
was submitted with four seed-blocked tasks at concurrency four and accepted
running on four distinct nodes. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e2-p1-cross-task-fixed-step-20260805-1124`.
All 32 trainings stopped at exactly 700 or 3,000 optimizer steps; all final
checkpoints, original evaluator results, and offline-W&B writes completed with
exit code zero. Slurm array `18823` was then submitted for the four-node E2
paired/proper replay and accepted running on four distinct nodes. Its immutable
evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e2-p1-cross-task-fixed-step-eval-20260805-1127`.
All 32 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired effects are in
`results/summary.{json,tsv}`; the reuse decomposition is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| E1 added / LR / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 / 1.29155e-3 / 700 | 1.21% | **0.750%** | 0.038 pp | 0.469% | 1.031% | 0.452% | 0.914% | 0.3855 |
| 600 / 1.29155e-3 / 700 | 1.29% | 0.489% | 0.066 pp | 0.436% | 0.542% | 0.432% | 0.544% | 0.3897 |
| 0 / 4.64159e-4 / 700 | 0.95% | 0.527% | 0.058 pp | 0.378% | 0.677% | 0.378% | 0.648% | **0.3849** |
| 600 / 4.64159e-4 / 700 | 1.23% | 0.520% | 0.056 pp | 0.384% | 0.656% | 0.378% | 0.648% | 0.3867 |
| 0 / 1.29155e-3 / 3,000 | 93.83% | **1.467%** | 0.268 pp | 0.527% | 2.406% | 0.344% | 0.139% | 4.4984 |
| 600 / 1.29155e-3 / 3,000 | 92.46% | 1.347% | 0.061 pp | **0.736%** | 1.958% | **0.533%** | 0.116% | 4.5280 |
| 0 / 4.64159e-4 / 3,000 | 96.09% | 1.167% | 0.288 pp | 0.241% | 2.094% | 0.162% | 0.093% | 6.2720 |
| 600 / 4.64159e-4 / 3,000 | 94.00% | **1.609%** | 0.214 pp | 0.573% | **2.646%** | 0.304% | 0.093% | 4.9563 |

At 700 steps, adding E1 changes held-out strict by `-0.261 +/- 0.103`
points at the high LR and `-0.007 +/- 0.037` at the lower LR. The paired
non-reuse test/OOD changes are `-0.020 +/- 0.100` / `-0.370 +/- 0.188`
points and effectively `0.000 +/- 0.079` / `0.000 +/- 0.053`, respectively.
There is therefore no early clean-transfer benefit in the harder direction.

At 3,000 steps, adding E1 changes held-out strict by `-0.120 +/- 0.230`
points at the high LR and `+0.442 +/- 0.378` at the lower LR. The aggregate
test/OOD changes are `+0.208 +/- 0.179` / `-0.448 +/- 0.388` and
`+0.332 +/- 0.095` / `+0.552 +/- 0.679`; the corresponding non-reuse changes
are only `+0.189 +/- 0.202` / `-0.023 +/- 0.123` and
`+0.142 +/- 0.139` / `0.000 +/- 0.132`. At 3,000 steps, 93--97% of correct
OOD predictions come from the finite reuse subset, so the apparently larger
OOD aggregates are not evidence of broad rule transfer.

Moving from 700 to 3,000 steps raises training strict accuracy by 91--95
points and held-out strict by only 0.64--1.09 points. It also raises held-out
GIDD by 4.1--5.9 despite lowering training loss to about 0.02. The model is
fitting the E2 train set while its probability assignments on unseen examples
become substantially worse.

The bidirectional-transfer hypothesis is rejected: the clean E2-to-E1 early
benefit does not reverse when E1 is added to E2. Related data may weakly
regularize the lower-LR late-fit model, but the effect is imprecise and largely
absent on non-reuse OOD. For harder E2, lower LR reduces late-fit GIDD when E1
is present, but neither data condition resolves the dominant memorization
ceiling. Subsequent tuning should target the fit transition and unique support,
not extend training after train accuracy approaches saturation.

## 2026-08-05 — Mixed-data p1 LR and fit-transition refinement

### Hypothesis and planned contract

The compute-matched E1 study found the campaign's clearest clean-content gain
for 600 unique E1 plus 1,800 unique E2 examples near 1,000 updates, but the gain
vanished after roughly 3,000 updates at LR `1.291550e-3`. A lower LR may widen
that useful early-transfer region by delaying rapid interpolation of the mixed
training set.

- Reconstruct the audited physical 2,400-row mixed dataset containing all 600
  E1 train examples and 1,800 deterministically selected E2 train examples.
  Preserve all E1 evaluation files byte-for-byte and retain the overlap audit.
- Hold p1 at 4x128, batch 512, time-conditioned AdaLN, uniform corruption,
  constant LR, no warmup, and a four-token canvas. Cross LRs `1.291550e-3` and
  `4.641589e-4` with exact optimizer-step targets `600,1000,1800,3000`.
- Use seeds `17,31,53,97`, with the eight LR/step cells for a seed sharing one
  eight-H100 node. The 600-second manifest budget is only a safety bound; all
  cells are out-of-competition fixed-step diagnostics.
- Follow all 32 final checkpoints with the paired eight-draw E1 proper replay
  and finite-group reuse audit. Select the transition by non-reuse test/OOD,
  strict held-out accuracy, train fit, and GIDD jointly—not raw aggregate
  accuracy alone.
- Retain datasets, source/config/manifest snapshots, final checkpoints, logs,
  statuses, per-example results, summaries, checksums, and offline-W&B files in
  immutable run roots.

Slurm array `18830` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-fit-transition-20260805-113425`.
All 32 trainings reached their exact requested step target; checkpoints,
original evaluator results, and offline-W&B writes completed with zero status.
Slurm array `18836` was then submitted for the paired/proper replay and
accepted running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-fit-transition-eval-20260805-1138`.
All 32 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired effects are in
`results/summary.{json,tsv}`; the non-reuse decomposition is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| LR / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.29155e-3 / 600 | 1.23% | 2.349% | 0.328 pp | 2.042% | 2.656% | 1.945% | 2.615% | **0.3066** |
| 4.64159e-4 / 600 | 1.15% | **2.719%** | 0.295 pp | 2.188% | **3.250%** | **2.207%** | **3.159%** | 0.3089 |
| 1.29155e-3 / 1,000 | 1.91% | 2.703% | 0.409 pp | 2.312% | 3.094% | 2.360% | 2.649% | 0.3040 |
| 4.64159e-4 / 1,000 | 2.09% | **3.089%** | 0.226 pp | **2.396%** | **3.781%** | **2.404%** | **3.465%** | **0.3017** |
| 1.29155e-3 / 1,800 | 32.51% | 2.557% | 0.308 pp | **1.958%** | 3.156% | 1.530% | 1.087% | 0.9368 |
| 4.64159e-4 / 1,800 | 42.22% | **3.807%** | 0.181 pp | 1.896% | **5.719%** | **1.552%** | **2.649%** | **0.9179** |
| 1.29155e-3 / 3,000 | 90.45% | **2.661%** | 0.383 pp | **1.104%** | **4.219%** | **0.568%** | **1.053%** | **3.0497** |
| 4.64159e-4 / 3,000 | 94.78% | 2.250% | 0.366 pp | 0.938% | 3.563% | 0.328% | 0.645% | 3.8442 |

At 1,800 steps, the paired lower-minus-high-LR effect is
`+1.250 +/- 0.273` points held-out and `+2.562 +/- 0.514` OOD. The
non-reuse test/OOD effects are `+0.022 +/- 0.378` and
`+1.562 +/- 0.567`: the gain contains a real clean-OOD component but no test
improvement. Reuse still supplies 57.0% of lower-LR OOD successes at this
point, versus only 18.9% on test, so the aggregate OOD magnitude should not be
read as broad rule accuracy.

At 600 and 1,000 steps the lower LR is directionally better but imprecise. At
3,000 steps its effect reverses (`-0.411 +/- 0.451` held-out); train strict is
about 95%, GIDD is 3.84, non-reuse test/OOD collapse to 0.33/0.65%, and 51/83%
of correct test/OOD predictions come from reuse. Relative to 600 steps, the
lower-LR 1,800 point gains `+1.089 +/- 0.190` held-out points while train fit
rises by 41.1 points; extending to 3,000 loses `0.469 +/- 0.290` held-out
points while train fit rises another 52.6 points.

The hypothesis is supported in a narrow sense: lower LR widens the mixed-data
fit transition and exposes a precise 1,800-step peak, including improved clean
OOD accuracy. It does not prevent eventual memorization, and it does not
improve clean test accuracy at that peak. Use LR `4.641589e-4` and exactly
1,800 steps for the next mixed-data architecture comparison; do not extend the
selected recipe to 3,000 steps.

## 2026-08-05 — Mixed-data p1 fixed-step architecture scaling

### Hypothesis and planned contract

The 4x128 mixed-data model has a precise generalization peak at 1,800 steps and
LR `4.641589e-4`. At that shared fit point, increasing width may improve clean
content modeling, while excess depth may accelerate memorization without
improving unseen accuracy.

- Hold the audited 600-E1+1,800-E2 physical dataset, p1 corruption/sampler,
  time-conditioned AdaLN, batch 512, constant LR `4.641589e-4`, no warmup,
  WD 0.03, loss floor 0.1, canvas four, and exactly 1,800 optimizer steps.
- Run the full Cartesian product of depths `2,4,8` and widths `128,256,512`.
  Preserve 64 dimensions per attention head. Replicate seeds `17,31,53,97`
  for 36 total trainings.
- Split the 36 fixed-step runs into five at-most-eight-GPU array elements at
  concurrency four. Since every run executes exactly 1,800 updates and 921,600
  examples, node throughput cannot change the scientific stopping point.
- Follow all final checkpoints with eight-draw paired E1 sampling, proper p1
  corruption replay, and finite-group reuse decomposition. Report paired
  within-seed width and depth deltas, including clean non-reuse test/OOD.
- Retain all constructed data, sources/configs/manifests, checkpoints, logs,
  statuses, results, per-example records, summaries, checksums, and offline-W&B
  files in immutable run roots.

Slurm array `18840` was submitted with five at-most-eight-run tasks at
concurrency four. The acceptance check found four tasks running on distinct
nodes and the fifth held only by the explicit array concurrency limit. Its
immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-fixed-step-architecture-20260805-114404`.
All 36 trainings reached exactly 1,800 steps; checkpoints, original evaluator
results, and offline-W&B writes completed with zero status. Slurm array `18848`
was then submitted for the five-shard paired/proper replay at concurrency four.
The acceptance check found four tasks running on distinct nodes and the fifth
held only by the explicit array limit. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-fixed-step-architecture-eval-20260805-1151`.
All 36 proper evaluations, five array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired effects are in
`results/summary.{json,tsv}`; the non-reuse audit is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| architecture | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x128 | 3.79% | 2.635% | **0.122 pp** | **2.271%** | 3.000% | **2.142%** | **2.785%** | **0.3166** |
| 2x256 | 51.20% | 2.646% | 0.405 pp | 1.979% | 3.312% | 1.158% | 1.189% | 1.7155 |
| 2x512 | 89.20% | 2.479% | 0.238 pp | 1.021% | 3.938% | 0.524% | 0.374% | 2.4503 |
| 4x128 | 42.22% | **3.807%** | 0.181 pp | 1.896% | **5.719%** | 1.552% | 2.649% | 0.9179 |
| 4x256 | 93.62% | 2.516% | 0.542 pp | 1.188% | 3.844% | 0.568% | 0.238% | 2.8012 |
| 4x512 | 96.03% | 2.682% | 0.421 pp | 1.521% | 3.844% | 0.765% | 0.238% | 3.1557 |
| 8x128 | 88.89% | 3.062% | 0.447 pp | 1.625% | 4.500% | 0.656% | 0.034% | 2.8287 |
| 8x256 | 94.64% | 2.141% | 0.488 pp | 0.875% | 3.406% | 0.852% | 0.000% | 2.7474 |
| 8x512 | 95.42% | 2.250% | 0.423 pp | 0.625% | 3.875% | 0.459% | 0.713% | 3.1642 |

At width 128, 4x128 improves aggregate held-out over 2x128 by
`+1.172 +/- 0.258` points, but its paired non-reuse test/OOD changes are
`-0.590 +/- 0.140` and `-0.136 +/- 0.630`. Reuse supplies 57.0% of its OOD
successes versus 14.0% for 2x128. Depth eight loses `0.745 +/- 0.507`
aggregate points relative to depth four and its non-reuse OOD falls almost to
zero.

At depth two, widening 128 to 256 changes aggregate by only
`+0.010 +/- 0.386` points while raising train strict by 47.4 points and GIDD by
1.40. Its non-reuse test/OOD changes are `-0.983 +/- 0.498` and
`-1.596 +/- 0.803`. Widening to 512 changes aggregate by
`-0.156 +/- 0.139`, raises train strict to 89.2%, and loses
`1.617 +/- 0.347` / `2.412 +/- 0.262` non-reuse test/OOD points. At depth
four and eight, widening likewise provides no paired aggregate benefit and
substantially worsens clean accuracy.

The width-improves-content hypothesis is rejected. Capacity primarily moves
the same fixed-step run farther into memorization and finite-group label reuse.
The narrow 2x128 model has the best clean profile and is still barely fit at
1,800 steps, whereas 4x128 is the official aggregate winner because it is near
the transition and has begun exploiting OOD reuse. The next study should map
the delayed 2x128 transition at longer exact step counts; architecture should
not be scaled wider without retuning its stopping point.

## 2026-08-05 — Mixed-data 2x128 delayed fit transition

### Hypothesis and planned contract

At the shared 1,800-step point, p1 2x128 has only 3.79% train strict but the
best clean test/OOD profile in the architecture grid. Its useful transition
may occur later than 4x128's, allowing more optimization before memorization
and label reuse dominate.

- Hold the audited 600-E1+1,800-E2 dataset, p1 objective/sampler, 2x128 model,
  batch 512, time conditioning, constant schedule, no warmup, WD 0.03, loss
  floor 0.1, and canvas four.
- Cross exact step targets `1800,3000,5000,8000` with LRs `1.291550e-3` and
  `4.641589e-4`. The high LR tests whether faster fitting reaches a better
  clean peak; the lower LR tests whether the delayed transition is broader.
- Replicate seeds `17,31,53,97`, one eight-cell block per eight-H100 node, with
  four nodes concurrently. The 600-second manifest time is a safety bound;
  every cell is an out-of-competition fixed-step diagnostic.
- Properly replay all 32 final checkpoints with eight paired sampling and
  corruption draws, then decompose finite-group label reuse. Select by
  non-reuse test/OOD and held-out strict jointly with train fit and GIDD.
- Retain all sources/configs/manifests, constructed data, checkpoints, logs,
  statuses, results, per-example records, summaries, checksums, and offline-W&B
  files under immutable roots.

Slurm array `18853` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-small-fit-transition-20260805-115255`.
All 32 trainings reached their exact requested step target, including every
8,000-step cell; checkpoints, original evaluator results, and offline-W&B
writes completed with zero status. Slurm array `18857` was then submitted for
the four-node paired/proper replay and accepted running on four distinct nodes.
Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-small-fit-transition-eval-20260805-1203`.
All 32 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired effects are in
`results/summary.{json,tsv}`; the non-reuse decomposition is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| LR / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.29155e-3 / 1,800 | 6.43% | **3.198%** | 0.264 pp | **2.583%** | **3.812%** | 1.901% | 2.446% | 0.4089 |
| 4.64159e-4 / 1,800 | 3.79% | 2.635% | **0.122 pp** | 2.271% | 3.000% | **2.142%** | **2.785%** | **0.3166** |
| 1.29155e-3 / 3,000 | 60.20% | 2.453% | 0.805 pp | 1.625% | 3.281% | 0.874% | 0.577% | 2.0903 |
| 4.64159e-4 / 3,000 | 53.80% | 1.917% | 0.259 pp | 1.833% | 2.000% | 1.267% | 0.815% | 1.3729 |
| 1.29155e-3 / 5,000 | 92.50% | 2.359% | 0.310 pp | 1.688% | 3.031% | 0.983% | 0.442% | 3.7586 |
| 4.64159e-4 / 5,000 | 94.08% | 1.995% | 0.343 pp | 0.833% | 3.156% | 0.306% | 0.374% | 4.0868 |
| 1.29155e-3 / 8,000 | 96.24% | 2.578% | 0.398 pp | 1.500% | 3.656% | 0.306% | 0.272% | 4.5692 |
| 4.64159e-4 / 8,000 | 96.67% | 2.104% | 0.464 pp | 1.146% | 3.062% | 0.503% | 0.510% | 4.9111 |

At 1,800 steps, the higher LR improves aggregate held-out by
`+0.562 +/- 0.239` points, but the lower LR remains better on non-reuse test
and OOD by 0.241 and 0.340 points. Thus the aggregate LR gain is already tilted
toward reuse rather than clean content.

Longer training is uniformly harmful. Relative to 1,800 steps, 3,000 changes
held-out by `-0.719 +/- 0.208` at the lower LR and
`-0.745 +/- 0.733` at the higher LR while raising train strict by 50.0 and
53.8 points. At 5,000, the corresponding held-out changes are
`-0.641 +/- 0.232` and `-0.839 +/- 0.256`; at 8,000 they remain
`-0.531 +/- 0.410` and `-0.620 +/- 0.205`. GIDD rises from 0.32--0.41 to
4.57--4.91. By 8,000, 87--92% of correct OOD predictions come from the tiny
reuse subset and non-reuse OOD is only 0.27--0.51%.

The delayed-clean-peak hypothesis is rejected. The 2x128 model begins
memorizing between 1,800 and 3,000 steps, and training to 5,000 or 8,000 cannot
recover clean accuracy. Smaller capacity delays interpolation but does not
raise the best clean frontier. Across the mixed-data campaign, 4x128 at the
lower LR and 1,000 steps remains the best early clean configuration; 4x128 at
1,800 is the aggregate/reuse-tilted peak. Do not use longer-than-competition
training as an accuracy remedy on E1.

## 2026-08-05 — Replicated winner inference-budget saturation

### Hypothesis and planned contract

The earlier p1 saturation used three seed-74 checkpoints selected from the
one-seed search. The replicated E1-only winner and the new mixed-data early
and aggregate peaks may have different revision behavior. A training-seed
replicated saturation run will test whether four adaptive calls remains the
robust inference budget after model selection is no longer single-seed.

- Replay four seeds each of: the E1-only 4x128/batch-512/high-LR replicated
  winner; mixed-data 4x128/lower-LR/1,000-step early clean point; and the same
  mixed model at the 1,800-step aggregate/reuse-tilted peak. No retraining.
- Sweep exact adaptive denoiser-call counts `1,2,4,8,16,32,64,128`. Use the
  same eight paired sampling draws, split offsets, fixed E1 test/OOD examples,
  four-token canvas, and 30-second safety limit per complete step point as the
  established saturation pipeline.
- Treat the four training seeds as the inferential replication unit. Preserve
  within-checkpoint Monte Carlo draws, but do not substitute them for
  training-seed uncertainty. Compare step counts within seed and regime.
- Run the 12 checkpoint workers in two at-most-eight-GPU Slurm array elements.
  Retain exact source configs/submissions/checkpoints, prior paired evaluations,
  per-example predictions, logs, statuses, checksums, and offline-W&B curves
  under one immutable root.

Slurm array `18861` was submitted with two at-most-eight-worker tasks and
accepted running on two distinct nodes. Its immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/p1-selected-saturation-e1-20260805-120538`.
All 12 checkpoint workers, two array tasks, every requested step point through
128 calls, and all offline-W&B writes completed with zero status. Exact
per-seed/step rows and paired deltas are in `results/summary.{json,tsv}`; the
stepwise finite-group decomposition is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

Mean held-out strict exact across four independent training seeds:

| checkpoint regime | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1-only replicated winner | 0.120% | 0.531% | **3.563%** | 3.484% | 3.458% | 3.453% | 3.516% | 3.547% |
| mixed early clean, 1,000 steps | 0.120% | 0.630% | 3.089% | 3.177% | 3.104% | **3.234%** | 3.167% | 3.073% |
| mixed aggregate peak, 1,800 steps | 0.255% | 0.755% | 3.807% | 4.016% | 4.099% | 4.375% | **4.443%** | 4.391% |

For the E1-only winner, four calls is the exact mean peak; 128-minus-four is
only `-0.016` points. For the mixed early-clean checkpoint, 32-minus-four is
`+0.146 +/- 0.157` points, with non-reuse test/OOD changes
`-0.109 +/- 0.299` and `+0.340 +/- 0.439`; this is not a replicated gain.

The mixed 1,800-step checkpoint is different. Its 64-minus-four effect is
`+0.635 +/- 0.351` held-out points, split into
`+0.396 +/- 0.403` test and `+0.875 +/- 0.342` OOD. The finite-group audit
leaves `+0.087 +/- 0.245` non-reuse test and
`+0.713 +/- 0.285` non-reuse OOD, while the fraction of OOD successes from
reuse falls by 4.55 points. Thus the OOD refinement is not solely extra
retrieval of reusable labels, although it does not transfer to ID test.

The hypothesis is partly supported and checkpoint-specific. Four adaptive
calls remains the robust default for the E1-only and early-clean regimes. A
late-transition mixed checkpoint can use additional revisions to improve clean
OOD, with a broad 32--128-call plateau and a mean peak at 64. That option costs
16x the denoiser calls: on the saturation workload, mean evaluation time rises
from 2.24 seconds at four calls to 5.96 seconds at 64 (128,000 versus 8,000
denoising example-calls). Use 64 only when the checkpoint and OOD-oriented
selection contract match this result; do not make it the universal sampler
default.

## 2026-08-05 — Time-conditioned p0 fixed-step architecture scaling

### Hypothesis and planned contract

P0's earlier architecture evidence mixes a one-seed wall-clock grid with a
replicated screen whose step counts varied by node workload. The fixed-step WD
replication identifies 1,600 steps as the conservative transition point for
the time-conditioned WD0.03 recipe. Holding that point can determine whether
the replicated 2x256 preference is architectural or another throughput effect.

- Hold original E1-only data, masked-p0, time-conditioned AdaLN, batch 64,
  constant LR `1.291550e-3`, no warmup, WD 0.03, loss floor 0.1, canvas four,
  and exactly 1,600 optimizer steps.
- Compare 2x128/256/512, 4x128/256/512, and 8x128/256 across fresh seeds
  `101,211,307,401`. Omit only 8x512: both the one-seed Cartesian grid and the
  replicated large-model screen already reject it, while eight cells keep one
  complete paired seed block on each eight-H100 node.
- Follow all 32 checkpoints with proper masked-diffusion replay and retained
  per-example records. Report paired width/depth deltas, test/OOD, non-reuse,
  train fit, GIDD, and partial-output metrics.
- The 180-second manifest time is a safety bound; every cell is an
  out-of-competition fixed-step diagnostic. Retain sources/configs/manifests,
  checkpoints, logs, statuses, results, summaries, checksums, and offline-W&B
  files under immutable run roots.

Slurm array `18863` was submitted with four fresh-seed-blocked tasks at
concurrency four and accepted running on four distinct nodes. Its immutable
training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p0-fixed-step-architecture-20260805-121212`.
All 32 trainings reached exactly 1,600 steps; checkpoints, original evaluator
results, and offline-W&B writes completed with zero status. Slurm array `18867`
was then submitted for the four-node proper replay and accepted running on four
distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p0-fixed-step-architecture-eval-20260805-1215`.
All 32 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired effects are in
`results/summary.{json,tsv}`; the non-reuse audit is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| architecture | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x128 | 3.25% | 3.292% | 1.113 pp | 2.833% | 3.750% | 2.622% | 3.804% | 0.2066 |
| 2x256 | 4.21% | **4.000%** | 1.381 pp | 2.500% | **5.500%** | 2.622% | **5.978%** | **0.2006** |
| 2x512 | 0.88% | 1.625% | 1.222 pp | 1.000% | 2.250% | 1.049% | 2.446% | 0.2440 |
| 4x128 | 5.04% | 3.375% | **0.546 pp** | 2.500% | 4.250% | 2.273% | 3.261% | 0.2180 |
| 4x256 | 6.21% | 2.083% | 0.438 pp | 1.667% | 2.500% | 1.399% | 1.630% | 0.2231 |
| 4x512 | 0.75% | 0.167% | 0.167 pp | 0.333% | 0.000% | 0.350% | 0.000% | 0.2363 |
| 8x128 | 7.79% | 2.000% | 0.446 pp | 2.500% | 1.500% | 2.448% | 1.087% | 0.2089 |
| 8x256 | 8.04% | 2.875% | 0.800 pp | 2.500% | 3.250% | 2.448% | 2.174% | 0.2232 |

At depth two, 256-minus-128 is `+0.708 +/- 1.755` points and 512-minus-128
is `-1.667 +/- 1.728`; neither establishes a width gain. At depth four,
256-minus-128 is a precise `-1.292 +/- 0.369`, and 512-minus-128 is
`-3.208 +/- 0.692`. At width 128, depth four changes the 2x128 result by only
`+0.083 +/- 1.263`, while depth eight changes it by
`-1.292 +/- 1.299`. The clean non-reuse metrics preserve the same small-model
frontier; cyclic label reuse does not explain the ranking.

The architecture-gain hypothesis is rejected. P0's 2x256 cell retains the
highest mean and best GIDD but is seed-variable; 4x128 is a slightly lower,
more stable accuracy alternative. Width scaling is harmful once depth reaches
four, and no tested depth increase is a replicated improvement. Retain 2x256
for the established accuracy recipe or 4x128 when seed stability matters; do
not spend the E1 budget on larger p0 capacity.

## 2026-08-05 — P1 related-task support breadth at fixed compute

### Hypothesis and planned contract

The clean p1 gain from E2 augmentation establishes that unique related support
matters, but does not distinguish task breadth from simply having more E2
examples. A broader, leakage-clean mixture of E2/E3/E5 may improve E1 clean
generalization or further delay the memorization transition.

- Construct three physical 4,800-row train files with identical E1 held-out
  files: 600 E1 prompts repeated 8x; 600 E1 plus 1,800 clean E2 prompts repeated
  2x; and 600 E1 plus 1,400 prompts each from E2/E3/E5, all unique. Rank source
  candidates by hashes of `input_ids` only, never labels; exclude every prompt
  overlapping any E1 evaluation/depth file and deduplicate across source tasks.
- Hold p1 at 4x128, batch 512, time conditioning, constant LR
  `4.641589e-4`, no warmup, WD 0.03, loss floor 0.1, and canvas four. Compare
  all three support conditions at exactly 1,000 and 1,800 steps. Add 3,000 and
  5,000 steps only for the broad mixture to test whether twice the unique
  support moves the memorization boundary.
- Replicate seeds `17,31,53,97`, one eight-cell block per node and four nodes
  concurrently. Fixed steps and the equal physical file length make update
  count, examples processed, and epoch-restart overhead directly comparable.
- Follow all 32 checkpoints with paired proper replay and finite-group reuse
  decomposition. Retain data-selection audits, sources/configs/manifests,
  checkpoints, logs, statuses, results, per-example records, summaries,
  checksums, and offline-W&B artifacts in immutable roots.

The launcher constructed and hashed all three 4,800-row datasets, including
the 4,800-unique E2/E3/E5 mixture, after the overlap/deduplication checks.
Slurm array `18871` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-support-breadth-20260805-122048`.
All 32 trainings reached their exact requested step target; checkpoints,
original evaluator results, and offline-W&B writes completed with zero status.
Slurm array `18875` was then submitted for the four-node paired/proper replay
and accepted running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-support-breadth-eval-20260805-1226`.
Exact per-seed rows and paired effects are in `results/summary.{json,tsv}`;
the finite-group decomposition is in `results/ood-label-reuse.{json,tsv}`.
The reuse audit was also recomputed against each constructed train file. All
three conditions have the same 7/150 test and 8/100 OOD reusable-label rows;
none of the E2/E3/E5 additions creates an extra reusable E1 target.

### Results and hypothesis comparison

| support / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 repeated, 1,000 | 96.01% | 2.792% | 0.642 pp | 1.333% | 4.250% | 0.721% | 0.238% | 4.0396 |
| E1 repeated, 1,800 | 99.01% | 2.182% | 0.455 pp | 1.333% | 3.031% | 0.656% | 0.102% | 4.7560 |
| E1 + E2 narrow, 1,000 | 2.03% | **3.208%** | 0.212 pp | **2.604%** | 3.812% | **2.622%** | **3.906%** | **0.2968** |
| E1 + E2 narrow, 1,800 | 44.28% | 2.870% | 0.171 pp | 1.708% | 4.031% | 1.333% | 0.951% | 1.0927 |
| E1 + E2/E3/E5 broad, 1,000 | 0.21% | 0.021% | 0.012 pp | 0.042% | 0.000% | 0.044% | 0.000% | 1.4525 |
| E1 + E2/E3/E5 broad, 1,800 | 1.03% | 0.042% | 0.029 pp | 0.021% | 0.063% | 0.022% | 0.000% | 1.9466 |
| E1 + E2/E3/E5 broad, 3,000 | 39.52% | 0.000% | 0.000 pp | 0.000% | 0.000% | 0.000% | 0.000% | 5.9733 |
| E1 + E2/E3/E5 broad, 5,000 | 50.74% | 0.016% | 0.016 pp | 0.000% | 0.031% | 0.000% | 0.000% | 8.2142 |

At 1,000 steps, narrow E2 support beats repeated E1 by
`+0.417 +/- 0.702` held-out points and `+1.271 +/- 0.375` test points while
using the same 512,000 processed examples. More importantly, it lowers GIDD
by `3.743 +/- 0.303` and raises the clean non-reuse test/OOD rates to
2.622%/3.906%, whereas the repeated-E1 score is mostly finite-group retrieval.
The clean-support part of the hypothesis is therefore reproduced.

Broader support is decisively harmful under the tested allocation. Relative
to narrow E2 at 1,000 steps, the E2/E3/E5 mixture changes held-out accuracy by
`-3.188 +/- 0.204` points, test by `-2.563 +/- 0.150`, and OOD by
`-3.813 +/- 0.282`. Longer training lowers its train loss from 0.368 to 0.023
and raises train strict from 0.21% to 50.74%, but never produces nonzero mean
clean test accuracy and drives GIDD to 8.214. Thus the broad-data failure is
neither too few optimization steps nor an E1 evaluation-overlap artifact.

The breadth hypothesis is rejected for the equal-row mixture. This experiment
does not yet identify whether the cause is E3, E5, their combination, or the
drop in E1 physical exposure from 25% in the narrow mixture to 12.5% in the
broad mixture. The next diagnostic will hold E1 exposure at 25% and isolate
the three related sources before changing model or optimizer settings.

## 2026-08-05 — P1 support-source isolation at fixed E1 exposure

### Hypothesis and planned contract

The broad-support collapse may come from one incompatible source task or from
halving E1's physical exposure. Hold E1 at the narrow mixture's 1,200/4,800
physical rows and change only the related-source allocation.

- Compare E1+E3 narrow and E1+E5 narrow, each with 600 E1 plus 1,800 source
  prompts repeated twice, against the completed E1+E2 narrow reference.
  Also test 600 E1 repeated twice plus 1,200 unique prompts each from E2/E3/E5.
- Select source rows by hashes of `input_ids` only. Exclude not just exact E1
  evaluation prompts but every source `(N,x)` appearing in any E1 evaluation
  file, so the added sources cannot enlarge E1's finite-label-reuse subset.
- Hold the prior 4x128 p1 recipe, batch 512, constant LR `4.641589e-4`, no
  warmup, WD 0.03, loss floor 0.1, canvas four, and exact 1,000/1,800 steps.
  Use the same seeds `17,31,53,97` and the same 8-draw paired replay.
- Treat the already-completed E2-narrow cells as the paired reference rather
  than deterministically retraining them. The 24 new trainings are
  out-of-competition fixed-step diagnostics. Retain constructed datasets,
  selection audits, configs, checkpoints, logs, statuses, per-example results,
  checksums, summaries, and offline-W&B files under immutable roots.

The hypothesis is that an E3-only or E5-only comparison will identify the
source responsible for negative transfer. If neither narrow source collapses,
the failure instead requires multi-source interference; if both collapse, the
fixed-modulus E2 relationship is unusually important rather than breadth
being beneficial in general.

The launcher constructed and hashed all three datasets. Each has exactly
4,800 physical rows and 1,200 E1 rows; unique support is 2,400 for each narrow
condition and 4,200 for the broad condition. A post-construction audit found
zero added source rows sharing an `(N,x)` pair with any E1 evaluation row.
Slurm array `18879` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e1-p1-support-source-isolation-20260805-123334`.
Results and hypothesis comparison are pending.

All 24 trainings reached their requested exact step target; checkpoints,
original evaluator results, and offline-W&B writes completed with zero status.
Slurm array `18883` was then submitted for four-node paired/proper replay and
accepted running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-support-source-isolation-eval-20260805-123520`.
All 24 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact new and reference rows and paired effects are in
`results/summary.{json,tsv}`; the common E1 finite-reuse audit is in
`results/ood-label-reuse.{json,tsv}`.

### Results and adapter limitation

| source / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 narrow, 1,000 | 2.03% | **3.208%** | 0.212 pp | **2.604%** | **3.812%** | **2.622%** | **3.906%** | **0.2968** |
| E3 narrow, 1,000 | 2.68% | 0.167% | 0.139 pp | 0.208% | 0.125% | 0.131% | 0.136% | 1.7327 |
| E5 narrow, 1,000 | 2.82% | 0.010% | 0.010 pp | 0.021% | 0.000% | 0.022% | 0.000% | 1.7195 |
| broad 25%-E1, 1,000 | 0.21% | 0.062% | 0.036 pp | 0.125% | 0.000% | 0.131% | 0.000% | 1.2658 |
| E2 narrow, 1,800 | 44.28% | **2.870%** | 0.171 pp | **1.708%** | **4.031%** | 1.333% | 0.951% | 1.0927 |
| E3 narrow, 1,800 | 58.34% | 0.057% | 0.057 pp | 0.083% | 0.031% | 0.066% | 0.034% | 6.5061 |
| E5 narrow, 1,800 | 57.54% | 0.010% | 0.010 pp | 0.021% | 0.000% | 0.022% | 0.000% | 6.1964 |
| broad 25%-E1, 1,800 | 1.70% | 0.000% | 0.000 pp | 0.000% | 0.000% | 0.000% | 0.000% | 3.0062 |

Numerically, both isolated variable-modulus sources reproduce the collapse.
At 1,000 steps E3-minus-E2 is `-3.042 +/- 0.224` held-out points and
E5-minus-E2 is `-3.198 +/- 0.207`; restoring E1 from 12.5% to 25% does not
rescue the broad mixture (`-3.146 +/- 0.199` versus E2). The input-pair audit
still gives only the common 7 test and 8 OOD finite-reuse rows.

However, inspection after this result found an unaccounted adapter mismatch,
so these differences cannot be interpreted as clean semantic-transfer
effects. The p1 adapter hardcodes a four-position clean canvas as at most three
label digits followed by internal EOS: `_clean_canvas` uses
`canvas_length - 1`. E1 and E2 labels satisfy this bound, but the constructed
E3-narrow file contains 504 four-digit physical rows (10.5%), E5-narrow 482
(10.0%), and the broad file 356 (7.4%). For every such row the custom loss
silently retains only the first three digits and writes EOS into position four.
Thus the E3/E5 objectives contain systematically truncated targets.

The source-isolation hypothesis remains unresolved. What is established is
that the current E1 four-token adapter cannot be used unchanged for E3/E5
mixtures. A valid follow-up requires an explicit design choice: use a
five-position train canvas and decide whether E1 inference remains four or
five positions, or construct an input-defined three-digit source subset. No
such redesign is made autonomously in this milestone. The valid E1+E2 result
is unaffected because both fixed moduli have at most three-digit residues.

## 2026-08-05 — P1 E1+E2 low-LR clean-frontier refinement

### Hypothesis and planned contract

The valid E1+E2 trajectory has its best clean calibration near 1,000 updates
at LR `4.641589e-4`; by 1,800 updates its aggregate accuracy rises but clean
test/OOD fall as memorization begins. A lower LR may move the fit transition
later enough to use 1,800 updates without losing clean generalization.

- Hold the established 600-E1 + 1,800-E2 unique dataset, p1 4x128, batch 512,
  time-conditioned AdaLN, constant LR, no warmup, WD 0.03, loss floor 0.1,
  canvas four, and seeds `17,31,53,97`.
- Cross exact steps 1,000/1,800 with LRs `1.0e-4`, `2.154435e-4`,
  `3.162278e-4`, and `6.812921e-4`. The existing `4.641589e-4` and
  `1.291550e-3` four-seed cells remain external references, so no deterministic
  reruns are spent on them.
- Follow all 32 new checkpoints with the same 8-draw paired replay and common
  finite-label-reuse audit. Select on clean non-reuse test/OOD and GIDD as well
  as aggregate strict accuracy; training fit alone is not a success metric.
- These are out-of-competition fixed-step diagnostics. Retain exact data,
  source/config/manifests, checkpoints, logs, statuses, per-example results,
  checksums, summaries, and offline-W&B files in immutable roots.

The hypothesis is that LR `2.15e-4` or `3.16e-4` at 1,800 steps will occupy a
better clean frontier than the current 1,000-step point by trading update size
for more distinct minibatch/corruption draws.

Slurm array `18887` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-lr-refinement-20260805-123921`.
All 32 trainings reached their exact requested step target; checkpoints,
original evaluator results, and offline-W&B writes completed with zero status.
Slurm array `18891` was submitted for four-node paired/proper replay and
accepted running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-lr-refinement-eval-20260805-124203`.
All 32 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired within-wave effects are in
`results/summary.{json,tsv}`; the reuse decomposition is in
`results/ood-label-reuse.{json,tsv}`. SHA-256 verifies that the train and E1
held-out files are byte-identical to the earlier reference trajectory.

### Results and hypothesis comparison

| LR / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00e-4 / 1,000 | 1.11% | 2.542% | 0.293 pp | 1.958% | 3.125% | 1.901% | 3.023% | 0.3167 |
| 1.00e-4 / 1,800 | 2.67% | 2.740% | 0.226 pp | 2.292% | 3.188% | 2.142% | 2.548% | 0.3264 |
| 2.15e-4 / 1,000 | 1.56% | 2.740% | **0.028 pp** | 2.417% | 3.062% | 2.360% | 2.989% | 0.3066 |
| 2.15e-4 / 1,800 | 8.26% | 2.885% | 0.105 pp | 2.208% | 3.563% | 1.923% | 2.208% | 0.4107 |
| 3.16e-4 / 1,000 | 1.74% | 2.641% | 0.293 pp | 2.438% | 2.844% | **2.448%** | 2.582% | 0.3028 |
| 3.16e-4 / 1,800 | 18.96% | 2.859% | 0.120 pp | 2.188% | 3.531% | 1.858% | 1.936% | 0.5371 |
| 6.81e-4 / 1,000 | 2.41% | **3.021%** | 0.240 pp | **2.479%** | **3.562%** | 2.404% | **3.295%** | **0.3002** |
| 6.81e-4 / 1,800 | 56.79% | **3.120%** | 0.443 pp | 1.958% | **4.281%** | 1.049% | 0.917% | 1.1971 |

The hypothesis is rejected. Against the byte-identical `4.641589e-4`
reference, every LR has a lower paired aggregate mean at both step points. At
1,800 steps the paired deficits range from `-0.688 +/- 0.527` points for
`6.81e-4` to `-1.068 +/- 0.275` for `1e-4`; at 1,000, `6.81e-4` is closest at
`-0.068 +/- 0.331`. Lower LR does delay fitting, but extra minibatch/corruption
draws do not create a better clean frontier. The strongest new clean test cell
is 3.16e-4/1,000 at 2.448%, while the reference's clean test/OOD are
2.404%/3.465%; the tiny test trade is accompanied by a much larger OOD loss.

Retain `4.641589e-4` as the E1+E2 LR. The only remaining useful local question
is whether the clean knee lies just before or after its existing 1,000-step
point; a narrow 800/1,200-step interpolation can answer that without reopening
the broad LR search.

## 2026-08-05 — P1 E1+E2 final LR/step-knee interpolation

### Hypothesis and planned contract

The established `4.641589e-4` point is the LR winner, while `6.812921e-4` is
the only nearby shoulder. Test 800 and 1,200 exact updates at those two LRs and
their geometric midpoint `5.623413e-4`, using the same E1+E2 data, 4x128
model, batch 512, constant schedule, no warmup, four-token canvas, and four
training seeds. Existing 1,000-step cells anchor the interpolation.

The 24 new out-of-competition checkpoints will receive the same 8-draw paired
replay and reuse audit. The hypothesis is that 1,200 updates at the midpoint
can gain aggregate accuracy without the non-reuse collapse seen by 1,800;
otherwise 1,000 updates is the resolved clean operating point.

Slurm array `18895` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-lr-step-knee-20260805-124502`.
All 24 trainings reached their exact requested step target; checkpoints,
original evaluator results, and offline-W&B writes completed with zero status.
Slurm array `18899` was submitted for four-node paired/proper replay and
accepted running on four distinct nodes. Its immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-mixed-lr-step-knee-eval-20260805-124702`.
All 24 proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact rows and paired within-wave effects are in
`results/summary.{json,tsv}`; the reuse decomposition is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| LR / steps | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.64e-4 / 800 | 1.39% | **3.130%** | 0.211 pp | 2.292% | **3.969%** | 2.273% | **4.008%** | 0.3025 |
| 4.64e-4 / 1,200 | 3.26% | 2.943% | 0.302 pp | 2.167% | 3.719% | 2.163% | 3.363% | 0.3074 |
| 5.62e-4 / 800 | 1.52% | 3.099% | 0.244 pp | 2.479% | 3.719% | 2.404% | 3.804% | 0.3002 |
| 5.62e-4 / 1,200 | 4.62% | 2.974% | 0.270 pp | 2.104% | 3.844% | 1.967% | 3.363% | 0.3482 |
| 6.81e-4 / 800 | 1.62% | 2.844% | **0.131 pp** | **2.688%** | 3.000% | **2.688%** | 2.887% | **0.2975** |
| 6.81e-4 / 1,200 | 4.25% | 2.995% | 0.223 pp | 2.146% | 3.844% | 2.032% | 3.295% | 0.3225 |

The midpoint/1,200 hypothesis is rejected. Relative to the established
4.64e-4/1,000 point, 5.62e-4/1,200 changes held-out by
`-0.115 +/- 0.113` points, non-reuse test by `-0.437 +/- 0.307`, and
non-reuse OOD by `-0.102 +/- 0.085`; its GIDD is also 0.0466 higher. Every
1,200-step cell is below the 1,000-step aggregate mean and loses clean test.

At 4.64e-4, 800 updates is statistically coequal with 1,000:
`+0.042 +/- 0.309` held-out, `-0.104 +/- 0.279` test, and
`+0.188 +/- 0.377` OOD. The non-reuse changes are
`-0.131 +/- 0.300` test and `+0.543 +/- 0.549` OOD. It uses 20% fewer updates
and averaged 49.65 seconds versus 61.00 seconds for 1,000, but both are
explicitly outside the competition training budget.

No single cell dominates the established point. Retain 4.64e-4/1,000 as the
balanced research default; use 4.64e-4/800 only as a cheaper OOD-leaning
alternative. The valid E1+E2 LR/step search is now saturated at the resolution
supported by four training seeds.

## 2026-08-05 — Campaign synthesis and handoff

The 28 milestones above are consolidated in
`docs/experiments/campaign_summary_2026-08-05.md`. A dependency-free SVG of
the four central replicated relationships is in
`docs/experiments/figures/campaign_key_results_2026-08-05.svg`; its exact
plotted values and seed SEMs are in the adjacent TSV, and its renderer is
`scripts/analysis/plot_campaign_key_results.py`.

The final evidence-backed decisions are:

- More unique support improves E1 while more time on the same support causes
  memorization. This is the campaign's strongest causal conclusion.
- Keep the replicated small E1 architectures: time-conditioned p0 2x256 and
  time-conditioned p1 4x128. Keep constant LR/no warmup, p0 WD0.03, and p1's
  original WD0.03/loss floor. Large E1 models and stronger p1 regularization
  do not replicate as improvements.
- Keep four adaptive p1 calls as the general inference default. A late mixed
  checkpoint has a real OOD-specific 64-call gain, but it is not portable to
  the E1-only or early-clean checkpoints and costs 16x denoiser calls.
- The valid E1+E2 clean diagnostic saturates at LR `4.641589e-4` and roughly
  800--1,000 exact updates. The 1,000-step point remains the balanced research
  default; 800 is a cheaper OOD-leaning alternative. This path is explicitly
  outside the competition data and time contract.
- Harder-task strict transfer is not solved. Official M1 improvements are
  finite-group retrieval, and the x-disjoint diagnostic remains below the
  trivial constant-answer baseline. Do not use combined/OOD M1 score as
  evidence of learned modular squaring.
- The last E3/E5 source-isolation wave exposed a four-token adapter mismatch:
  four-digit source targets were truncated before the loss. Retain its
  artifacts as a failed compatibility diagnostic only. A five-token or
  input-defined three-digit redesign requires an explicit user decision.

All final training/evaluation arrays completed with zero run and array status;
offline W&B artifacts, checkpoints, logs, raw per-example evaluations,
summaries, and checksums remain in their immutable FSX roots. No online W&B
export was attempted.

## 2026-08-05 — Final E1 competition-budget head-to-head

### Hypothesis and planned contract

The conservative p0 and p1 recommendations were replicated previously, but
their absolute wall-clock means moved when the eight companion workloads on a
node changed. A final minimal head-to-head can remove that recommendation
caveat without using fixed-step or out-of-competition evidence.

- Train exactly two E1 controls per seed on the official 60-second manifest:
  time-conditioned p0 2x256/batch64 and time-conditioned p1
  4x128/batch512. Both use LR `1.291550e-3`, constant schedule, no warmup,
  WD 0.03, loss floor 0.1, four-token canvas, and original endpoint objective.
- Use seeds `17,31,53,97`; each node runs exactly the same p0+p1 pair, with one
  seed per node and four nodes concurrently. The six unused GPUs are deliberate
  so endpoint and seed see an identical, low-contention companion contract.
- Stop only by the official 60-second wall clock (`MAX_STEPS=100000` safety),
  report realized steps/examples/training seconds, and preserve final
  checkpoints, original results, sources/config/manifests, logs, statuses,
  checksums, and offline-W&B artifacts.
- Follow all eight checkpoints with proper replay: eight paired p1 sampling
  draws, eight paired corruption draws, retained p0/p1 per-example records, and
  the common finite-group reuse decomposition. This is a competition-compatible
  validation, not another model-selection search.

The hypothesis is that p1 retains its lower training-seed dispersion and a
competitive or better mean while p0 remains more seed-variable. Regardless of
ordering, this wave becomes the clean final wall-clock reference because both
endpoints share the exact same node workload.

Slurm array `18903` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Each array task runs exactly
the p0+p1 pair. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-final-competition-validation-20260805-125624`.
All eight substantive worker status files are zero and all checkpoints,
original results, and offline-W&B writes are complete. The enclosing four
array-task status files are `1`: this launcher started all eight GPU slots even
though each shard intentionally contained only the p0+p1 pair, and the six
unused `No run configured` workers returned `2`. The immutable wrapper status
is retained as provenance; no configured training worker failed. Slurm array
`18907` was submitted for the
four-node proper replay and accepted running on four distinct nodes. Its
immutable evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-final-competition-validation-eval-20260805-125902`.
All eight proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact seed rows and group means are in
`results/summary.{json,tsv}`; the per-example reuse decomposition is in
`results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| endpoint | train strict | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | held-out GIDD | steps | examples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 2x256/b64 | 2.875% | **3.000%** | 1.401 pp | **3.000%** | 3.000% | **3.147%** | 3.261% | **0.2181** | 1,913 | 122,448 |
| p1 4x128/b512 | **4.021%** | 2.833% | **0.323 pp** | 1.917% | **3.750%** | 1.836% | **3.668%** | 0.3081 | 302 | 154,624 |

Both endpoints used the intended wall clock: p0 averaged 60.047 seconds and p1
60.049. Node-speed variation still changes realized steps across seeds, but it
cannot confound endpoint with companion workload because every node ran the
same pair.

There is no resolved aggregate winner. The seed-paired p1-minus-p0 effect is
`-0.167 +/- 1.561` held-out points. Its split effects are
`-1.083 +/- 0.892` on ID test and `+0.750 +/- 2.743` on OOD; non-reuse changes
are `-1.311 +/- 0.962` and `+0.408 +/- 2.912`. The p0 mean is carried by very
large seed dispersion (raw held-out 3.333%, 6.667%, 0%, 2.000%), while p1 is
much tighter (3.438%, 2.063%, 2.542%, 3.292%). Neither endpoint's result is
explained by the small finite-reuse subsets; p0 obtains none of its correct
predictions from them, and p1 retains 1.836%/3.668% non-reuse test/OOD.

The stability hypothesis is supported and mean superiority is unresolved.
Use p1 4x128 as the robust default when one training seed must be chosen; use
p0 2x256 as an ID-test-oriented alternative only with seed replication or
checkpoint selection that does not touch held-out evaluation. Do not claim a
p0/p1 aggregate accuracy difference from these four seeds. This paired
60-second wave is the final competition-compatible E1 reference.

## 2026-08-05 — Final E1 endpoint variance confirmation

### Hypothesis and planned contract

The final head-to-head resolves p1 stability but leaves p0's mean uncertain:
its four seed values span 0%--6.67%. Repeat the exact, byte-identical
two-worker-per-node competition contract at additional seeds
`101,211,307,401`, without changing any model, data, optimizer, sampler, or
budget field. Follow all eight checkpoints with the same proper replay and
reuse audit, then pool the two waves only after verifying source/data identity
and realized 60-second timing.

The hypothesis is that p1 retains a lower seed variance on the additional
seeds. Eight total independent training seeds should determine whether p0's
slightly higher first-wave mean is reproducible or only a variance artifact.
All configs, checkpoints, logs, statuses, per-example results, checksums, and
offline-W&B artifacts remain immutable; this is confirmatory replication, not
new model selection.

Slurm array `18911` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/e1-final-competition-confirmation-20260805-130132`.
All eight substantive worker status files are zero and all checkpoints,
original results, and offline-W&B writes are complete. As in the byte-identical
first wave, the enclosing array-task statuses are `1` solely because the six
unused GPU slots returned `No run configured`; no configured training worker
failed. Slurm array `18915` was submitted for four-node
proper replay and accepted running on four distinct nodes. Its immutable
evaluation root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-final-competition-confirmation-eval-20260805-130304`.
All eight proper evaluations, four array tasks, and offline-W&B writes completed
with zero status. Exact second-wave rows are in `results/summary.{json,tsv}`
and the reuse decomposition in `results/ood-label-reuse.{json,tsv}`. The
contract-checking combiner verified identical endpoint source hashes, model/
optimizer/budget fields, and dataset root across both waves, then persisted
`results/combined-eight-seed.{json,tsv}`.

### Results and hypothesis comparison

The second wave alone reproduces equality: p0 is
`2.833 +/- 0.379` held-out points and p1 is `2.839 +/- 0.308`. Pooling the two
identical-contract waves gives:

| endpoint | held-out strict | seed SEM | test | OOD | test non-reuse | OOD non-reuse | train strict | training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 2x256/b64 | **2.917%** | 0.673 pp | **3.083%** | 2.750% | **3.059%** | 2.853% | 3.688% | 60.040 |
| p1 4x128/b512 | 2.836% | **0.207 pp** | 1.875% | **3.797%** | 1.836% | **3.601%** | **4.966%** | 60.070 |

Across eight paired seeds, p1-minus-p0 is only
`-0.081 +/- 0.749` aggregate points: the endpoint means are unresolved and
practically equal at this resolution. The split is reproducible, however.
P1-minus-p0 is `-1.208 +/- 0.469` on ID test and
`+1.047 +/- 1.307` on OOD. After removing reusable labels the changes are
`-1.224 +/- 0.539` and `+0.747 +/- 1.391`. P0 therefore has a replicated ID
test advantage; p1's mean OOD advantage remains too seed-variable for a
directional claim. P1 is much more stable in aggregate: its eight-seed SEM is
0.207 points versus p0's 0.673.

The hypothesis is supported. The first-wave p0 6.67%/0% extremes were variance,
not a reproducible aggregate lead. Use p1 as the robust single-seed or
combined-score default. Use p0 when ID test/non-reuse performance is the
primary target and training multiple seeds is acceptable. Do not claim an
aggregate endpoint winner; the contract-verified eight-seed estimate is the
final E1 competition reference.

## 2026-08-05 — Final E1 error profile and endpoint overlap

### Hypothesis and analysis contract

The eight-seed endpoint split may reflect different arithmetic competence, or
it may be an output-format prior. Decompose the existing proper replay by
known task depth and target length, retaining training seed as the inference
unit. For p1, average its eight paired sampling draws within each training
seed; p0 has one deterministic sample. Report strict exact, correct decoded
length, normalized edit accuracy, and digit accuracy conditional on correct
length. Also measure draw-averaged p0/p1 exact-answer overlap. Oracle unions
are explicitly answer-aware upper bounds and are not deployable samplers.

No checkpoint was selected and no new evaluation was run. The analysis uses
all 16 results from the two byte-identical final competition waves. Exact
per-seed cells and aggregate JSON are preserved as
`results/error-profile-eight-seed.{json,tsv}` and
`results/endpoint-overlap-eight-seed.{json,tsv}` under the final confirmation
evaluation root.

### Results and hypothesis comparison

The arithmetic-depth hypothesis is rejected. P0 is ahead on every ID depth,
not one particular recurrence count: its strict exact rates are 1.25%, 2.25%,
and 5.75% at `t=1,2,3`, versus p1's 0.719%, 1.531%, and 3.375%. The dominant
difference is length. P0 obtains 4.057% exact on three-digit test targets and
has the correct length on 99.34% of them, but obtains zero exact on one- and
two-digit targets and has their correct length only 0% and 1.63% of the time.
P1 reduces three-digit length accuracy to 86.90%, but raises one-/two-digit
length accuracy to 1.44%/11.62% and their strict exact to 0.841%/0.611%.

On OOD, p1's exact advantage (3.797% versus 2.750%) coexists with effectively
identical normalized edit accuracy (20.522% versus 20.542%) and conditional
digit accuracy (23.062% versus 23.219%). It comes from a different length
prior: p1 improves strict exact on one-/two-digit targets from 2.50%/0% to
6.406%/3.776%, while the three-digit rates are nearly equal. The endpoints
therefore redistribute low-quality guesses across output lengths; neither has
learned a clearly stronger recurrence algorithm.

Correct sets are almost disjoint. A paired draw solves the same example with
both endpoints on only 0.052% of ID and 0.109% of OOD rows. The answer-aware
union is 4.906% ID and 6.438% OOD, compared with p0's 3.083%/2.750% and p1's
1.875%/3.797%. Across eight p1 draws, the unavailable answer-aware oracle sees
the target somewhere on 12.167% ID and 21.0% OOD; adding p0 raises this to
14.833%/23.25%. This proves substantial sampled support but does not supply an
answer-free selector. Future inference work should target calibration or
candidate selection rather than merely adding stochastic draws.

A minimal answer-free selector was tested post hoc: plurality voting over the
eight raw four-call p1 canvases (32 denoiser calls), with uniform random
tie-breaking among top-frequency canvases. It regresses ID from 1.875% to
1.542% (`-0.333 +/- 0.194` points) and raises OOD from 3.797% to 4.448%
(`+0.651 +/- 0.366`). Only about 62% of examples have a unique plurality
winner and the top candidate receives only about 30% of votes. Plain
self-consistency is therefore another OOD-specific trade, not a general
selector. Exact artifacts are `results/p1-consensus-eight-seed.{json,tsv}`.

## 2026-08-05 — E1 answer-length resampling response curve

### Hypothesis and planned contract

The public E1 train rows are strongly length-skewed: 24/600 (4.0%) have a
one-digit answer, 112/600 (18.7%) have two digits, and 464/600 (77.3%) have
three. The final error profile shows both endpoints largely reproduce an
output-length prior. If sampling imbalance is causal, tempering these
frequencies should recover short-answer exact accuracy without new unique data
or a model redesign.

Build four deterministic 1,536-row physical train sets that all retain all 600
unique public train rows and are divisible by both endpoint batch sizes. The
target length counts are natural `61/287/1188`, mild power tempering
`115/364/1057`, square-root tempering `203/439/894`, and balanced
`512/512/512`. Compare the final time-conditioned p0 2x256/batch64 and p1
4x128/batch512 recipes at the same LR `1.291550e-3`, WD 0.03, constant
schedule, no warmup, and official 60-second wall clock. Block the eight cells
by seeds `17,31,53,97`, one eight-GPU node per seed and four nodes concurrently.

The natural 1,536-row condition is a same-workload control for duplicated-row
physicalization. All variants use only the original 600 unique E1 training
rows; no test/OOD prompt or label enters training. Preserve final checkpoints,
manifests, resampling audits, source snapshots, statuses, logs, offline W&B,
and proper eight-draw per-example replay. The hypothesis is that mild or
square-root tempering improves aggregate strict accuracy by correcting length
errors, while full balancing may overcorrect and lose three-digit accuracy.

Two pre-submission launcher errors changed no cluster state. Invoking the
canonical submitter directly first stopped at its missing executable bit
before creating a run root. Invoking it with `bash` then exposed a `jq` shell-
quoting error after source/data staging but before config generation or
`sbatch`. That partial root is retained as
`/fsx/mikolaj/runs/one-layer-deeper/e1-length-resampling-20260805-1320` with
marker `ABORTED_BEFORE_SUBMISSION_JQ_QUOTING`; it has no Slurm job, checkpoint,
or result and is not an experiment. The quoting was corrected before the
immutable submitted root below was prepared.

Slurm array `18919` was submitted with four seed-blocked tasks at concurrency
four and accepted on four distinct nodes. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-length-resampling-20260805-1323`.
All 32 trainings, checkpoints, four array tasks, and offline-W&B writes
completed with zero status. Slurm array `18923` ran the four-node proper
replay; its immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-length-resampling-eval-20260805-1320`.
All 32 evaluations, four tasks, and offline-W&B writes completed with zero
status. The first post-hoc summarizer snapshot exposed a p0/p1 record-schema
difference and stopped before output; the preserved `v2` derives p0 target
length from `target_tokens`, matching the earlier validated error profiler.
Exact rows and paired effects are in `results/summary.{json,tsv}`.

### Results and hypothesis comparison

| endpoint | condition | held-out strict | seed SEM | test | OOD | length exact | edit accuracy | train strict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 | natural | 3.125% | 0.734 pp | 2.500% | 3.750% | 64.42% | 20.17% | 7.16% |
| p0 | mild | 2.375% | 0.579 pp | 2.500% | 2.250% | 58.88% | 19.49% | 2.99% |
| p0 | sqrt | **3.417%** | 0.722 pp | 3.833% | 3.000% | 48.75% | 18.08% | 12.86% |
| p0 | balanced | 2.792% | **0.458 pp** | **4.333%** | 1.250% | 25.62% | 16.22% | 46.53% |
| p1 | natural | 2.484% | **0.233 pp** | 1.500% | 3.469% | 62.14% | 19.20% | 84.43% |
| p1 | mild | **3.339%** | 0.301 pp | **2.333%** | **4.344%** | **64.01%** | **20.71%** | 92.58% |
| p1 | sqrt | 3.078% | 0.718 pp | 2.063% | 4.094% | 62.20% | 19.79% | **93.75%** |
| p1 | balanced | 2.708% | 0.375 pp | 1.792% | 3.625% | 59.84% | 19.44% | 88.93% |

The p1 hypothesis is supported at the mild setting. Relative to its paired
natural control, mild tempering changes held-out strict by
`+0.854 +/- 0.340` points, ID test by `+0.833 +/- 0.295`, OOD by
`+0.875 +/- 0.639`, length exact by `+1.865` points, and normalized edit by
`+1.512` points. The edit gain rules out a pure EOS-boundary artifact. Full
balancing does not help, consistent with overcorrection.

P0 does not have an aggregate win. Square-root tempering changes held-out by
only `+0.292 +/- 1.454` points. Full balance raises ID test by
`+1.833 +/- 0.739` but lowers OOD by `-2.500 +/- 0.866`, length exact by
38.79 points, and edit by 3.95 points. Its 46.5% train strict shows it has
learned the reweighted distribution, but the trade is not a generalization
gain. Retain natural p0. Confirm p1 mild at fresh seeds before promoting it.

## 2026-08-05 — P1 mild length-resampling confirmation

### Hypothesis and planned contract

Repeat only p1 natural versus mild at fresh seeds `101,211,307,401`. Each node
runs the identical two-checkpoint pair under the same public 600-row support,
1,536-row physicalization, time-conditioned 4x128/batch512 model, LR
`1.291550e-3`, WD 0.03, constant/no-warmup schedule, and official 60-second
wall clock. Use four nodes concurrently, then replay all eight checkpoints
with the same paired eight-draw evaluator. The within-wave hypothesis is that
mild again improves held-out strict and does not pay for ID gains with OOD or
edit regressions. This is confirmatory; no additional tempering value is
searched.

Slurm array `18927` was submitted with four seed-blocked two-worker tasks and
accepted running on four distinct nodes. Its immutable training root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-length-resampling-confirmation-20260805-1330`.
All eight trainings, checkpoints, four tasks, and offline-W&B writes completed
with zero status. Slurm array `18931` ran the proper replay on four nodes; its
immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-length-resampling-confirmation-eval-20260805-1335`.
All eight evaluations, four tasks, and offline-W&B writes completed with zero
status. Exact results and the same finite-group reuse audit are retained as
`results/summary.{json,tsv}` and
`results/input-pair-target-reuse.{json,tsv}`.

### Results and hypothesis comparison

The aggregate direction is only partially reproduced. Mild minus natural is
`+0.479 +/- 0.468` held-out points, `-0.042 +/- 1.608` ID test, and
`+1.000 +/- 0.921` OOD. Length exact changes by `-0.917` points and normalized
edit by `-0.146`; there is no replicated broad sequence-quality improvement.
The fresh wave used 829 updates on average versus 746 in the eight-worker
screen because it deliberately ran only the two paired variants per node.
Within-wave pairing keeps the treatment comparison valid, but raw checkpoint
means across the two companion workloads must not be treated as an identical
training contract.

The reuse decomposition rejects the clean-generalization hypothesis. On the
143/150 ID non-reuse rows, mild minus natural is
`-0.415 +/- 1.115` points; on the 92/100 OOD non-reuse rows it is only
`+0.068 +/- 0.424`. The 7-row ID reuse subset changes by
`+7.589 +/- 12.358` and the 8-row OOD reuse subset by
`+11.719 +/- 9.768`. Mild p1 obtains 93.5% of its OOD correct samples from
those eight cyclic rows. Together with wave one (97.2%), this establishes that
length tempering changes finite-group retrieval rather than modular squaring.

Do not replace the conservative natural p1 recommendation for scientific
generalization. Mild tempering remains a noisy competition-surface heuristic:
its aggregate mean direction is positive in both waves, but its fresh-seed
effect is unresolved and its clean effect is null. No further tempering search
is warranted.

## 2026-08-05 — P1 mild inference-budget saturation

### Hypothesis and planned contract

Run all eight mild checkpoints from both length-resampling waves through the
existing paired saturation evaluator at `1,2,4,8,16,32,64,128` adaptive calls,
eight sampling draws per point, common sampler seeds, and a 30-second timeout
per point. One node runs one checkpoint per GPU. Preserve raw per-example
predictions and call-accounting statuses. The question is whether more calls
amplify the cyclic-retrieval shortcut or turns the sampled support into clean
accuracy; no checkpoint is selected by held-out score.

Slurm array `18935` was submitted as one eight-GPU task and accepted running
on one node. Its immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/p1-mild-length-saturation-e1-20260805-1345`.
All eight checkpoint sweeps and the array task completed with zero status.
Exact call curves are in `results/summary.{json,tsv}` and the finite-group
decomposition in `results/ood-label-reuse.{json,tsv}`.

### Results and hypothesis comparison

| adaptive calls | held-out strict | seed SEM | test | OOD | eval seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.138% | 0.020 pp | 0.104% | 0.172% | 2.48 |
| 2 | 0.542% | 0.075 pp | 0.333% | 0.750% | 2.16 |
| 4 | 3.310% | 0.281 pp | 2.167% | 4.453% | 2.31 |
| 8 | 3.346% | 0.285 pp | 2.177% | 4.516% | 2.56 |
| 16 | 3.406% | 0.278 pp | 2.281% | 4.531% | 3.06 |
| 32 | **3.411%** | 0.291 pp | **2.292%** | 4.531% | 4.06 |
| 64 | **3.419%** | 0.282 pp | 2.229% | **4.609%** | 6.05 |
| 128 | 3.411% | **0.269 pp** | 2.229% | 4.594% | 10.01 |

The support-to-selection hypothesis is rejected for clean accuracy. Relative
to four calls, 32 calls gives a small replicated held-out change of
`+0.102 +/- 0.022` points, but test and OOD non-reuse change by exactly zero
at the reported precision. ID reuse rises by 2.679 points and OOD reuse by
0.977, accounting for the full `+0.125`/`+0.078` aggregate changes. At 64
calls, OOD improves by `+0.156 +/- 0.118` overall; non-reuse changes only
`+0.034 +/- 0.084`, while reuse rises by 1.562 points. Even there, 94.25% of
all OOD correct samples come from the eight-row cyclic subset.

Four adaptive calls remains the clean/general default. Thirty-two calls is a
small, 1.76x-latency retrieval-oriented option; 64 is a 2.62x-latency
OOD-retrieval option. Neither changes the conclusion that mild resampling is a
finite-group shortcut. More inference budget cannot turn its sampled support
into modular-squaring generalization.

## 2026-08-05 — Cycle-aware p1 length tempering

### Hypothesis and planned contract

The public train set contains 17 cyclic rows whose target repeats for the same
`(N,x)` at another train time step: 7/24 one-digit rows and 10/464 three-digit
rows. Standard mild physicalization expands these 17 rows to 57/1,536. It may
therefore conflate learning the EOS/short-answer prior with overrepresenting
fixed-point and short-cycle retrieval.

Build a cycle-aware mild dataset with the identical `115/364/1057` target-
length counts and all 600 unique public train rows, but keep each of the 17
cyclic rows exactly once and allocate every additional repeat within its
length class to non-cyclic rows. Compare natural, standard mild, and
cycle-aware mild p1 on fresh seeds `509,607,701,809`, three workers per node,
four nodes concurrently, and the unchanged official 60-second 4x128/batch512,
LR `1.291550e-3`, WD 0.03, constant/no-warmup contract. Follow all 12
checkpoints with proper eight-draw replay and the same 7/8-row reuse audit.

The hypothesis is that cycle-aware mild retains improved short-output/edit
behavior but removes the reuse-only aggregate gain. A positive paired
non-reuse effect would be the first evidence that length tempering helps clean
generalization; a null effect would close this intervention family.

Slurm array `18940` ran the four seed-blocked three-worker training tasks on
four nodes. Its immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-cycle-aware-length-20260805-1410`.
All 12 trainings, final checkpoints, four tasks, and offline-W&B writes
completed with zero status. Slurm array `18944` ran proper eight-draw replay
on the same four-checkpoint blocks; its immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-p1-cycle-aware-length-eval-20260805-1415`.
All 12 evaluations, four tasks, and offline-W&B writes completed with zero
status. The dataset audit verifies identical length counts and 1,536 physical
rows for both mild variants: standard mild contains 57 cyclic row instances,
whereas cycle-aware mild contains exactly the 17 unique cyclic rows once each.

### Results and hypothesis comparison

| condition | held-out strict | seed SEM | test | OOD | length exact | edit accuracy | train strict | mean steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| natural | 3.146% | 0.501 pp | 1.229% | **5.063%** | **63.07%** | 19.83% | **96.00%** | 826 |
| standard mild | 2.823% | **0.310 pp** | 1.771% | 3.875% | 60.66% | 19.63% | 89.83% | 826 |
| cycle-aware mild | **3.292%** | 0.425 pp | **2.583%** | 4.000% | 61.20% | **20.05%** | 95.00% | 826 |

Cycle-aware mild minus natural changes held-out strict by
`+0.146 +/- 0.909` points, aggregate test by `+1.354 +/- 1.156`, aggregate OOD
by `-1.063 +/- 1.999`, length exact by `-1.870`, and normalized edit by
`+0.220`. On the clean non-reuse rows, its paired changes are
`+1.180 +/- 0.951` ID and `+0.170 +/- 0.290` OOD. The ID direction is
suggestive, but it is unresolved with four seeds and does not transfer into a
broad held-out/OOD gain. On the small reuse subsets, test changes by
`+4.911 +/- 14.218` and OOD by `-15.234 +/- 22.293`; removing cycle
oversampling therefore does suppress the previous retrieval enrichment.

The standard-mild result is also unstable in this wave: relative to natural
it changes held-out by `-0.323 +/- 0.498`, test by `+0.542 +/- 0.227`, and OOD
by `-1.188 +/- 1.039`. Its clean non-reuse changes are only
`+0.219 +/- 0.411` ID and `+0.204 +/- 0.088` OOD, while the tiny reuse subsets
again dominate the aggregate movement.

The broad-clean-improvement hypothesis is rejected. The intervention did what
the mechanism predicted—preventing cyclic examples from receiving additional
weight—but did not yield a resolved held-out or OOD gain. Retain natural p1,
keep the cycle-aware result as the decisive mechanistic control, and close the
length-resampling family. Exact aggregate and paired rows are preserved as
`results/summary.{json,tsv}` and
`results/input-pair-target-reuse.{json,tsv}` under the evaluation root.

## 2026-08-05 — Final data-versus-time and artifact-integrity audit

### Hypothesis and analysis contract

The E1 ceiling could still be unfinished optimization disguised by noisy exact
accuracy, or it could be insufficient unique support. Contrast two existing
four-seed paired interventions without mixing their raw absolute means:

- increase unique public E1 support from 75 to 600 prompts (8x), holding the
  physical train set at 600 rows and training at 60 seconds; and
- increase training time from 60 to 300 and 900 seconds (5x and 15x), holding
  unique support at all 600 public E1 prompts.

For each endpoint, report within-wave paired changes in held-out strict, train
strict, held-out normalized edit, and proper GIDD loss. Dividing the endpoint
contrast by `log2(resource multiplier)` is a descriptive change per resource
doubling, not a fitted extrapolation. No new checkpoint selection or model
evaluation is performed. Exact seed values are retained in
`docs/experiments/data_vs_time_contrast_2026-08-05.{json,tsv}`.

Separately, inventory every root in the campaign summary. Require the root,
substantive zero worker/array status, checksum file with no missing referenced
path, and retain counts of checkpoints, result JSONs, offline-W&B runs, logs,
and wrapper-status warnings. Never rewrite an immutable failure marker.

### Results and hypothesis comparison

| endpoint | paired intervention | held-out strict | train strict | held-out edit | proper GIDD |
| --- | --- | ---: | ---: | ---: | ---: |
| p0 | 75 -> 600 unique (8x) | `+1.417 +/- 0.927` pp | `-95.625 +/- 1.171` pp | `+1.660 +/- 0.530` pp | `-0.991 +/- 0.119` |
| p0 | 60 -> 900 seconds (15x) | `-0.125 +/- 1.225` pp | `+95.792 +/- 0.416` pp | `-2.740 +/- 1.972` pp | `+0.770 +/- 0.054` |
| p1 | 75 -> 600 unique (8x) | `+1.865 +/- 0.406` pp | `-94.682 +/- 0.910` pp | `+1.352 +/- 0.652` pp | `-5.005 +/- 0.297` |
| p1 | 60 -> 900 seconds (15x) | `-0.271 +/- 0.553` pp | `+94.286 +/- 1.359` pp | `-0.839 +/- 0.872` pp | `+5.089 +/- 0.176` |

The p1 unique-support held-out change is positive in all four paired seeds;
p0 is positive in three of four. By contrast, the 900-second held-out change
is positive in only two p1 seeds and one p0 seed. Expressed descriptively per
doubling, unique support changes held-out strict by
`+0.622 +/- 0.135` p1 points and `+0.472 +/- 0.309` p0 points, whereas extra
training time changes it by `-0.069 +/- 0.142` and
`-0.032 +/- 0.314`. Proper loss and edit accuracy invert in the same direction:
more unique support improves them while more passes over fixed support worsen
them.

The unfinished-optimization hypothesis is rejected for this model/objective
family. More time is sufficient to move both endpoints from near-zero to
about 99% train strict, but it does not move held-out strict; making the
memorization problem harder with eight times more unique support improves
held-out sequence quality instead. Future gains require genuinely new support
or a representation/objective change, not another duration or width sweep.

The selected-root audit passes all 36 roots: 900 checkpoint files, 940 result JSON
files, 900 offline-W&B runs, 900 substantive worker statuses, and 4,374
checksum references are present. It records two explicit wrapper warnings for
the final E1 training waves: their configured workers are all zero, but the
enclosing array status is one because six intentionally unused GPU slots
returned `No run configured`. The immutable markers remain unchanged. Exact
inventory rows are `docs/experiments/campaign_artifact_audit_2026-08-05.{json,tsv}`.

An exhaustive journal-citation inventory is separately retained as
`docs/experiments/campaign_journal_root_inventory_2026-08-05.{json,tsv}`. It
includes exploratory, superseded, failed, and pre-submission roots rather than
only decision artifacts. All 85 cited roots exist; 72 satisfy the later strict
contract. Of the 13 exceptions, ten early roots predate checksum manifests,
two checksum-complete roots are the explicitly failed first p1-saturation and
partial first data-size waves, and one is the length-resampling root aborted
before submission above. None is a missing FSX root or a missing path named by
an existing checksum manifest.

For direct reuse,
`docs/experiments/final_e1_checkpoint_index_2026-08-05.{json,tsv}` indexes all
16 final competition-compatible p0/p1 checkpoint snapshots. Each row carries
its checkpoint checksum, immutable submission/config paths and source
checksum, substantive worker status, realized steps, and proper replay
metrics. The index verifies a single p0 source hash and a single p1 source hash
across both eight-seed waves; no source drift is hidden by the pooled result.

## 2026-08-05 — M2--M5 transfer of stable and capacity p1 recipes

### Hypothesis and planned contract

The campaign leaves two defensible p1 operating points rather than one
universal winner. The E1-stable recipe (time-conditioned uniform constant-pi
AdaLN, 4 blocks x 128 width x 2 heads, batch 512, LR `1.291550e-3`) is robust
under limited support. The M1-capacity recipe (8 x 512 x 8 heads, batch 512,
LR `1.668101e-4`) fits the larger Medium training set and gives the best M1
official score, although M1 proper replay attributes that score to cyclic
same-input retrieval. Transfer both unchanged recipes to M2--M5 to determine
whether capacity/lower LR helps tasks whose test sets are cleaner than M1.

- Use seeds `17,31,53,97`, the official 600-second Medium budget, WD 0.03,
  loss floor 0.1, constant LR, no warmup, and final checkpoint saving. One
  seed-blocked node runs both variants on all four tasks, exactly eight GPUs;
  four nodes run concurrently. This is 32 competition-budget trainings.
- Canvas is maximum public answer digits plus internal EOS and excludes the
  conditioning prompt: six positions on M2/M3/M5 and eight on M4. A mandatory
  pre-submission audit reads every public train/test/OOD label and rejects any
  mismatch before `sbatch`.
- Follow all checkpoints with eight common-seed sampling draws and eight
  corruption draws. Rank with strict EOS-aware exact accuracy, normalized edit,
  length, conditional digit quality, and proper GIDD—not the suffix-permissive
  original metric. Retain per-example decoded records.
- Decompose test and OOD by whether the target appears in public training for
  the same `(N,x)` at another time step. M2 has 236/9,000 test and 576/5,000
  OOD reuse rows; M3 has 0/2,400 and 4/3,000; M4 has 0/9,000 and 15/9,000;
  M5 has 96/9,000 and 162/3,000. M3/M4 test strict is therefore the cleanest
  scientific transfer surface. Report constant-answer baselines too,
  especially M2's 0.756% test and 0.960% OOD modes.
- Preserve immutable source/manifest/config snapshots, task audit, Slurm logs
  and statuses, final checkpoints, raw/original and proper-evaluation JSON,
  checksum manifests, offline-W&B runs, grouped seed means, paired
  capacity-minus-stable effects, and the reuse audit.

The hypothesis is that the XL recipe improves fit and official M2/M5 scores,
but only a paired improvement on M3/M4 test or another non-reuse subset counts
as evidence that the M1 capacity result transfers beyond retrieval. M1 is not
rerun because both selected recipes already have four-seed proper M1 results.

Slurm array `18958` was submitted with four seed-blocked tasks at concurrency
four and accepted running on four distinct nodes. Its immutable training root
is `/fsx/mikolaj/runs/one-layer-deeper/medium-transfer-best-20260805-1815`.
The submitted root contains 32 run configs, four eight-worker shards, exact
source/manifest/launcher snapshots, the task-contract audit, and input
checksums. All jobs use `WANDB_MODE=offline`. All 32 trainings completed with
zero substantive and offline-W&B exit statuses, and all four enclosing array
tasks exited zero; the root contains 32 final checkpoints and 32 original
result JSON files.

The first proper-evaluation attempt, Slurm array `18964` at immutable root
`/fsx/mikolaj/runs/one-layer-deeper/medium-transfer-best-eval-20260805-1827`,
failed before model loading. The launcher staged
`p1-paired-eval-checkpoint.py` but omitted its dynamically loaded
`accuracy-audit-checkpoint.py` dependency, so every worker raised the same
`FileNotFoundError`. This produced no evaluation measurements and does not
affect the training artifacts. The failed root and logs are retained; the
launcher was minimally corrected to stage that helper before a fresh run.

### Proper-evaluation results

The corrected Slurm array `18974` completed at immutable root
`/fsx/mikolaj/runs/one-layer-deeper/medium-transfer-best-eval-20260805-1833`.
All 32 evaluation workers, 32 offline-W&B exports, and four enclosing array
tasks exited zero. Each checkpoint has eight common-seed sampling draws and
eight corruption draws with raw per-example records. The aggregate and reuse
artifacts are `results/summary.{json,tsv}` and
`results/input-pair-target-reuse.{json,tsv}`. Values below are percentages;
uncertainty is seed SEM over four paired training seeds.

| Task | Stable train strict | XL train strict | Stable test strict | XL test strict | Paired XL - stable | Stable OOD strict | XL OOD strict | Paired XL - stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 | 0.2354% | 0.2372% | 0.2615% +/- 0.0033 | 0.2632% +/- 0.0119 | +0.0017 +/- 0.0094 pp | 0.6981% +/- 0.0247 | 0.7062% +/- 0.0101 | +0.0081 +/- 0.0215 pp |
| M3 | 7.2306% | 31.7814% | 0.0039% +/- 0.0025 | 0.0026% +/- 0.0026 | -0.0013 +/- 0.0013 pp | 0.0031% +/- 0.0020 | 0.0021% +/- 0.0012 | -0.0010 +/- 0.0026 pp |
| M4 | 0.0027% | 0.0042% | 0.0028% +/- 0.0013 | 0.0017% +/- 0.0010 | -0.0010 +/- 0.0017 pp | 0.0000% +/- 0.0000 | 0.0007% +/- 0.0004 | +0.0007 +/- 0.0004 pp |
| M5 | 0.0065% | 0.0767% | 0.0090% +/- 0.0009 | 0.0295% +/- 0.0059 | +0.0205 +/- 0.0063 pp | 0.0135% +/- 0.0039 | 0.0063% +/- 0.0036 | -0.0073 +/- 0.0020 pp |

The exact-answer constant-mode test/OOD references are 0.7556%/0.9600% on
M2, 0.4583%/0.6667% on M3, 0.1889%/0.1778% on M4, and 0.3778%/0.3333% on
M5. Every diffusion cell is below its task's constant answer on both strict
held-out surfaces. On the legacy suffix-permissive official mean, stable/XL
score 0.6495%/0.6635% on M2, 0.1563%/0.1445% on M3,
0.0550%/0.0519% on M4, and 0.1109%/0.1417% on M5. The provided one-run AdamW
means were 0.0822%, 0.2708%, 0.0611%, and 0.1333%, respectively. Thus M2 looks
substantially better than AdamW only under the permissive metric; it still
does not beat the strict constant-mode floor.

The non-reuse decomposition preserves the scientific conclusion. M3 and M4
test contain no reuse rows, so their near-zero test values are already clean.
On M2 test, stable/XL non-reuse strict is 0.2585%/0.2578%, a paired
`-0.0007 +/- 0.0099` pp difference; OOD non-reuse is
0.7106%/0.6993%, a `-0.0113 +/- 0.0257` pp difference. On M5 test, XL does
retain a small positive non-reuse effect: 0.0260% versus 0.0081%, or
`+0.0179 +/- 0.0055` pp. That effect is seed-consistent but not broad: M5 OOD
non-reuse moves in the opposite direction, 0.0066% versus 0.0132%, or
`-0.0066 +/- 0.0022` pp. Reused targets account for only 13.25% of XL's M5
test correct predictions, so they do not explain the test gain.

### Hypothesis comparison and decision

The broad transfer hypothesis fails. XL capacity materially improves fit only
on M3 and M5, but M3 is the decisive counterexample: train strict rises from
7.23% to 31.78% while clean test stays near zero and slightly regresses. M2
fit and held-out strict are unchanged, and M4 remains effectively zero. The
M5 non-reuse test gain is the one partial success, but its absolute accuracy
is two orders of magnitude below the constant mode and it reverses on OOD.

Do not promote either recipe as a Medium solution and do not treat the M1 XL
official score as evidence of a generally transferable capacity recipe. The
32-run result strengthens the campaign conclusion: lower LR and more capacity
can improve training fit or a narrow task surface, but do not solve modular
squaring generalization under the public competition budget. Retain the M5 XL
checkpoint family only as a task-specific diagnostic for studying why ID test
improves while OOD regresses.

## 2026-08-05 — M3 capacity as a fixed-time exposure throttle

### Hypothesis and submitted contract

The M3 XL endpoint processed about 7.8M examples from 21.6k unique prompts,
roughly 361 dataset passes, and began fitting rapidly near step 5k before
continuing to about step 15.2k. This endpoint therefore does not describe a
low-data learning curve. Under the fixed 600-second competition budget, a
larger architecture may improve held-out behavior by trading excess optimizer
steps and repeated exposure for capacity. This is an implicit fixed-time
early-stopping test, not a claim that parameter count alone regularizes.

Run one exploratory seed (`17`) on M3 with time-conditioned uniform constant-pi
p1, AdaLN, canvas six, batch 512, WD 0.03, loss floor 0.1, constant LR
`1.668101e-4`, no warmup, and exactly 600 seconds of wall-clock training for
each architecture:

| variant | blocks x width x heads | purpose |
| --- | --- | --- |
| XL | `8 x 512 x 8` | exact control |
| wide768 | `8 x 768 x 12` | width-only increase |
| XXL | `12 x 768 x 12` | target the observed fit-transition region |
| giant | `16 x 1024 x 16` | much lower-exposure, high-capacity endpoint |

Save checkpoints after steps 1k, 2k, 4k, and 6k when reached, plus the final
endpoint. Snapshot I/O remains inside the same 600-second wall-clock budget;
it is not added back to training time. Because every run uses batch 512, equal
step checkpoints are also equal processed-example checkpoints. Evaluate every
available checkpoint with full train/test/OOD strict decoding and eight
common-seed corruption draws. Compare both matched step/exposure and final
fixed-time endpoints. Only a clean M3 test improvement can support the
hypothesis; train fit, permissive suffix accuracy, or one seed alone cannot.

Slurm training job `18984` and dependent proper-evaluation job `18985` were
submitted one node at a time. Immutable artifact roots are
`/fsx/mikolaj/runs/one-layer-deeper/m3-capacity-throttle-20260805-202020` and
`/fsx/mikolaj/runs/one-layer-deeper/m3-capacity-throttle-20260805-202020-eval`.
They contain source/config/manifest/launcher snapshots, checksums, logs,
statuses, checkpoints, result JSONs, and offline-W&B files. Results and the
hypothesis comparison are pending.

### Completed training endpoints and failed first evaluation

Training job `18984` completed in 10m28s with all four workers at exit zero.
All four final checkpoints and every scheduled checkpoint that was reached
were retained, for 19 checkpoints total. The final endpoints are:

| variant | parameters | steps | processed examples | dataset passes | train diagnostic | test official | OOD official |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XL | 28,567,348 | 14,911 | 7,634,432 | 353.45 | 62.9954% | 0.1667% | 0.1000% |
| wide768 | 61,700,660 | 13,006 | 6,659,072 | 308.29 | 61.3102% | 0.2917% | 0.1667% |
| XXL | 92,411,444 | 9,172 | 4,696,064 | 217.41 | 54.8472% | 0.2917% | 0.1333% |
| giant | 214,478,132 | 5,479 | 2,805,248 | 129.87 | 47.1019% | 0.0833% | 0.1333% |

These are the original runner's suffix-permissive official accuracies, not the
planned strict paired measurements. The wider models produce seven correct M3
test examples each versus four for XL and two for giant, but counts this small
and one stochastic seed do not establish an improvement. The capacity ladder
did successfully place the giant endpoint close to the observed 5k-step fit
transition while reducing exposure from 353 to 130 passes.

Dependent evaluation job `18985` failed after 47 seconds and produced zero
result JSONs. The immutable failed root and all 19 logs remain retained. The
launcher incorrectly used `proper-eval-checkpoint.py`, whose corruption path
is the masked-p0 contract: it replaces selected clean tokens with `mask_id`.
Uniform p1 removes the MASK dimension before its GIDD gather, so all 15
periodic evaluations hit a CUDA index-out-of-bounds assertion. The four final
evaluations instead first hit the evaluator's exact replay-count assertion;
that assertion is also invalid for stochastic uniform-prior p1 sampling. The
correct existing path is `p1-paired-eval-checkpoint.py`, which resets common
sampling seeds and uses uniform non-MASK corruption. No training rerun is
needed. A fresh immutable evaluation root and resubmission are pending user
confirmation; the failed root will not be rewritten.

## 2026-08-05 — Correct packed conditional GIDD construction

### Fault and corrected contract

Inspection against the original PDiff/GIDD data path found that the competition
adapter did not construct the sequence it claimed to reproduce. It concatenated
the generated canvas after the rectangular, batch-padded condition tensor. For a
10-token condition in a batch whose longest condition had length 15, the model
therefore saw `10 condition + 5 PAD + answer canvas`; the answer began at rotary
position 15 rather than immediately at position 10. The same example's answer
position could change with batch composition. Training and inference shared this
fault, so earlier diffusion checkpoints remain valid measurements of the old
adapter but are not faithful PDiff/GIDD reproductions.

The corrected p0 and p1 adapters use a fixed packed model length of
`max_condition_length + answer_suffix_allowance`. For M3 this is `15 + 6 = 21`.
Each row is independently constructed as follows:

- training: unchanged condition immediately followed by the clean answer, an
  internal EOS, and internal PAD through position 20; corruption is applied only
  on the entire post-condition suffix, while loss is supervised only on the real
  answer plus EOS;
- inference: unchanged condition immediately followed by MASK at p0 or uniform
  non-MASK prior draws at p1 through position 20;
- attention: full bidirectional attention over every packed position, with no
  causal mask and no batch-padding hole between condition and suffix;
- decoding: take exactly the positions after that row's condition, stop at the
  first EOS, remove PAD, and compare the remaining token list directly with the
  ground-truth token list. The old right-aligned output-field projection remains
  only as an API compatibility surface and is not used for proper accuracy.

The correction also removes the extra fully corrupted denoising forward that had
been run only to populate the runner's live training-accuracy field. The custom
loss now performs the only training forward. Consequently live runner training
accuracy is intentionally not a meaningful metric; final checkpoint train
accuracy is measured by the same strict extractor as test and OOD.

A local contract check passed for both endpoints: two conditions of lengths 10
and 9 began their suffixes at positions 10 and 9 in the same padded minibatch;
answer/EOS loss masks had the expected lengths; EOS/PAD extraction was exact;
both p0 and p1 losses were finite and differentiable.

### Controlled comparison plan and hypothesis

Run four M3 seed-17 cells for the official 600-second budget with batch 512,
constant LR, no warmup, WD 0.03, canvas allowance six, final checkpoint saving,
and otherwise identical endpoint implementations:

| endpoint | architecture | LR | purpose |
| --- | --- | ---: | --- |
| masked p0 | `4 x 128 x 2` | `1.291550e-3` | stable-size control |
| masked p0 | `8 x 512 x 8` | `1.668101e-4` | capacity control |
| uniform p1 | `4 x 128 x 2` | `1.291550e-3` | stable-size control |
| uniform p1 | `8 x 512 x 8` | `1.668101e-4` | capacity control |

One node runs the four cells concurrently. A dependent one-node evaluation runs
full train/test/OOD direct-extraction accuracy plus eight common-seed corruption
draws. The primary hypothesis is that removing the variable PAD gap makes the
conditional representation stable and materially improves strict train fit and
held-out decoding relative to the legacy adapter. The p0/p1 and stable/XL
contrasts are exploratory; one seed cannot establish small differences. Source,
configs, manifests, logs, checkpoints, result JSON, checksum manifests, and
offline-W&B artifacts are retained together under immutable run roots.

Slurm training job `18991` was accepted and started on one eight-H100 node with
all four comparison workers active. Dependent strict-evaluation job `18992` is
registered with `afterok:18991`. Immutable artifact roots are
`/fsx/mikolaj/runs/one-layer-deeper/m3-packed-gidd-comparison-20260805-213005`
and
`/fsx/mikolaj/runs/one-layer-deeper/m3-packed-gidd-comparison-20260805-213005-eval`.
Results and hypothesis comparison are pending.

### Completed comparison and hypothesis result

Both Slurm jobs completed at exit zero: training `18991` in 10m21s and strict
evaluation `18992` in 33s. All four training workers, all four evaluators, and
all eight offline-W&B writers exited zero. The two immutable roots contain four
final checkpoints, four original runner JSONs, four direct-extraction evaluation
JSONs, complete per-example records, source/config/manifest snapshots, logs,
statuses, and checksums.

The 600-second training endpoints and direct one-draw extraction accuracies are:

| endpoint / size | params | steps | train strict | test strict | OOD strict | test/OOD mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p0 stable | 1,274,036 | 26,965 | 29.9074% (6,460/21,600) | 0.0417% (1/2,400) | 0.0667% (2/3,000) | 0.0542% |
| p0 XL | 28,567,348 | 18,019 | 80.8194% (17,457/21,600) | 0.0000% (0/2,400) | 0.0667% (2/3,000) | 0.0333% |
| p1 stable | 1,274,036 | 27,128 | 19.9120% (4,301/21,600) | 0.1667% (4/2,400) | 0.0667% (2/3,000) | 0.1167% |
| p1 XL | 28,567,348 | 18,355 | 93.9444% (20,292/21,600) | 0.0417% (1/2,400) | 0.1333% (4/3,000) | 0.0875% |

For the exact legacy p1 seed-17 controls with the batch-padding gap, eight-draw
mean train strict was 11.2303% for stable and 31.6059% for XL; both test and OOD
strict were exactly zero in all eight draws. The corrected single-draw train
endpoints are therefore +8.68 pp stable and +62.34 pp XL. The new p1 held-out
counts are too small, and the sampling contracts differ (one new draw versus an
eight-draw legacy mean), to interpret the nonzero counts as an improvement.
They also remain far below M3's constant-answer references of 0.4583% test and
0.6667% OOD.

The corrected construction materially improves learnability and especially XL
training fit, so the packing fault was substantial. It does not explain the
held-out failure: capacity still converts lower loss into memorization rather
than modular squaring generalization. The broad hypothesis therefore only passes
on strict train fit and fails on the decisive held-out criterion. The p0/p1
ranking is not stable across model size—p0 is better at stable size, p1 at XL—so
this one-seed comparison does not select an endpoint. Live runner training
accuracy remains intentionally zero and must not be used; the table above is the
checkpoint extractor measurement.

All eight offline-W&B runs were subsequently synced successfully to the
`arcee-ai/one-layer-deeper` project: four training-curve runs under group
`m3-packed-gidd-comparison-20260805-213005` and four direct/denoising endpoint
runs under group `m3-packed-gidd-comparison-20260805-213005-eval`.

## 2026-08-05 — Correct packed construction on all Easy tasks

### Hypothesis and submitted contract

The corrected M3 comparison showed that removing the variable batch-padding
gap materially improves strict train fit, especially for the larger model, but
does not by itself solve held-out generalization. Test whether that conclusion
holds on the five Easy tasks using the campaign's replicated Easy-selected
sizes rather than the M3 capacity controls:

- masked p0: 2 blocks x 256 width x 4 heads, batch 64;
- uniform p1: 4 blocks x 128 width x 2 heads, batch 512;
- both endpoints: time-conditioned AdaLN, LR `1.291550e-3`, WD 0.03, loss
  floor 0.1, constant LR, no warmup, and each Easy manifest's official
  60-second wall-clock budget.

Use seeds `17,31,53,97` on E1--E5: 40 training runs. Each task is one
eight-worker array shard containing both endpoints at all four seeds; the five
task nodes run at array concurrency four. This keeps every task/endpoint/seed
cell competition-compatible while using full nodes. Save every final
checkpoint.

A read-only audit of all public train/test/OOD records found maximum condition
lengths 10, 10, 12, 12, and 12 and maximum answer lengths 3, 3, 4, 4, and 4
for E1--E5. Evaluator-owned condition model limits are 13, 13, 13, 15, and 13.
E1/E2 therefore use four suffix positions (answer plus EOS) and packed model
length 17; E3/E5 use five suffix positions and packed model length 18; E4 uses
five suffix positions and packed model length 20. The suffix begins immediately
after each row's true condition and extends through the fixed packed model end;
only answer plus EOS is supervised.

Follow all 40 checkpoints with full train/test/OOD direct extraction. Masked
p0 uses one deterministic sampling draw; uniform p1 uses eight common-seed
sampling draws. Both use eight common-seed corruption draws. Compare taskwise
four-seed means, seed-paired p1-minus-p0 effects, and corrected-minus-legacy
effects where byte-compatible legacy Easy controls exist. The matching legacy
held-out strict references are E1 3.00%/2.833%, E2 0.14%/0.68%, E3
0.27%/0.11%, and E5 0.04%/0.12% for p0/p1; E4 has no prior diffusion control.

The primary hypothesis is that correct packing improves strict train fit on
all tasks. A held-out improvement is plausible on fixed-modulus E1/E2 but is
not assumed: M3 indicates that the construction correction can expose a data
ceiling rather than remove it. E3--E5 are expected to remain the harder
generalization cases. Retain immutable source/config/manifest snapshots,
checksums, logs, statuses, checkpoints, original results, paired proper
results with per-example records, and offline-W&B artifacts.

Slurm training array `18998` and dependent paired-evaluation array `18999`
were submitted with five task-blocked array entries at concurrency four. E1--E4
started concurrently on four distinct eight-H100 nodes; E5 is correctly held by
the array concurrency limit. Immutable artifact roots are
`/fsx/mikolaj/runs/one-layer-deeper/easy-packed-best-20260805-215538` and
`/fsx/mikolaj/runs/one-layer-deeper/easy-packed-best-20260805-215538-eval`.
Results and legacy comparison are pending.

### Completed results and comparison

Both arrays completed successfully. All five training tasks, all five paired
evaluation tasks, all 40 training workers, all 40 evaluators, and all 80
offline-W&B writers have zero exit status. Training array entries took
1m16s--1m19s; paired evaluation entries took 19s--1m05s. The roots contain 40
final checkpoints, 40 original runner results, and 40 direct paired results.
The aggregate artifacts are `results/summary.{json,tsv}` with
`results/summary.SHA256SUMS`; the retained generator is
`inputs/summarize-easy-packed-best.py`.

Four-seed direct strict results are percentages. P1 values average eight
sampling draws within each training seed; p0 is deterministic. `Delta legacy`
is corrected minus the matching old-adapter four-seed control with paired seed
SEM. E4 has no legacy diffusion control.

| task | endpoint | train strict | test strict | OOD strict | held-out strict | legacy held-out | delta legacy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | p0 | 2.083% | 1.667% | 2.000% | 1.833 +/- 0.701% | 3.000% | -1.167 +/- 1.578 pp |
| E1 | p1 | **5.292%** | **2.667%** | **3.313%** | **2.990 +/- 0.278%** | 2.833% | +0.156 +/- 0.474 pp |
| E2 | p0 | 0.039% | 0.156% | 0.000% | 0.078 +/- 0.050% | 0.135% | -0.057 +/- 0.105 pp |
| E2 | p1 | **1.253%** | **0.553%** | **0.792%** | **0.673 +/- 0.043%** | 0.679% | -0.007 +/- 0.083 pp |
| E3 | p0 | 0.070% | 0.031% | 0.094% | 0.063 +/- 0.026% | 0.266% | -0.203 +/- 0.190 pp |
| E3 | p1 | **3.776%** | **0.207%** | **0.156%** | **0.182 +/- 0.018%** | 0.111% | **+0.070 +/- 0.014 pp** |
| E4 | p0 | 0.090% | **0.078%** | 0.063% | 0.070 +/- 0.015% | — | — |
| E4 | p1 | **0.114%** | 0.053% | **0.211%** | **0.132 +/- 0.076%** | — | — |
| E5 | p0 | 0.021% | 0.021% | 0.042% | 0.031 +/- 0.020% | 0.042% | -0.010 +/- 0.046 pp |
| E5 | p1 | **0.515%** | **0.221%** | **0.245%** | **0.233 +/- 0.029%** | 0.116% | **+0.117 +/- 0.028 pp** |

The new seed-paired p1-minus-p0 held-out effects are +1.156 +/- 0.813 pp on
E1, +0.594 +/- 0.035 on E2, +0.119 +/- 0.024 on E3, +0.062 +/- 0.063 on E4,
and +0.202 +/- 0.049 on E5. Thus p1 is decisively better at the selected sizes
on E2, E3, and E5; E1 points the same way but retains p0 seed variance, and E4
is unresolved.

Corrected p1 is statistically unchanged from legacy on E1/E2, but produces
small replicated gains on E3 and E5. Its corresponding corrected-minus-legacy
train changes are +1.271 +/- 0.993, +0.153 +/- 0.080, +3.616 +/- 2.957, and
+0.422 +/- 0.028 pp for E1/E2/E3/E5. P0 does not share the gain: train and
held-out means are flat or lower on every comparable task. The primary
all-endpoint train-fit hypothesis is therefore rejected; the benefit is
endpoint-specific to uniform p1.

Absolute generalization remains weak. Relative to the one-run provided AdamW
means, p1 is better on E1 (2.990% versus 1.333%) and E2 (0.673% versus 0.500%),
far worse on E3 (0.182% versus 1.188%) and E4 (0.132% versus 0.365%), and only
slightly above E5 (0.233% versus 0.208%). The packing correction improves the
variable-modulus p1 results but does not close the task gap. Promote
time-conditioned p1 4x128 as the corrected Easy diffusion default; retain p0
2x256 only as the E1 ID-oriented high-variance alternative from the legacy
eight-seed evidence, not as the general Easy choice.

### Provenance metadata erratum

The submitted per-run environment files hard-coded the descriptive fields
`CONDITION_MODEL_MAX_LENGTH=15` and derived `MODEL_LENGTH=19/20`. The model
never reads those fields: it computes packed length from evaluator-owned
`ModelSpec.max_seq_len + canvas_length`. Actual checkpoint/evaluation packed
lengths were 17, 17, 18, 20, and 18 for E1--E5, as confirmed in every result.
Training, sampling, and scores are unaffected. Submitted snapshots remain
unchanged; the reusable launcher is corrected and the exact machine-readable
erratum is retained as
`docs/experiments/easy_packed_config_metadata_erratum_2026-08-05.json` and in
the evaluation root's `inputs/` directory.

All 80 offline-W&B runs were synced successfully to the
`arcee-ai/one-layer-deeper` project: 40 training histories under group
`easy-packed-best-20260805-215538` and 40 paired sampling/denoising endpoints
under group `easy-packed-best-20260805-215538-eval`.

## 2026-08-05 — Nonzero output-projection initialization pilot

### Fault, pilot contract, and hypothesis

Every diffusion run through the corrected packed Easy campaign still copied
PDiff's explicit zero initialization of the final vocabulary projection's
weight and bias. Combined with zero-initialized AdaLN residual gates, this
means the first backward pass cannot transmit any gradient from the logits
into the backbone: the output projection must first move away from zero before
the residual gates and then the residual branches can begin learning. The
adapter now retains PyTorch's default random initialization for that projection
while leaving the AdaLN modulation initialization unchanged.

Run an exact competition-budget pilot against the retained zero-head controls:
E1 and E3, masked p0 and uniform p1, and seeds 17 and 31, for eight cells on one
eight-H100 node. Use the same selected architectures, batches, LR, WD, loss
floor, time conditioning, packed suffixes, no-warmup constant schedule, and
official 60-second training budget as milestone `easy-packed-best-20260805-215538`.
Save final checkpoints and follow with the same strict train/test/OOD direct
extractor: one p0 sampling draw, eight common-seed p1 sampling draws, and eight
common corruption draws. The only intended model difference from each paired
legacy cell is final-projection initialization.

The primary hypothesis is substantially faster optimization, visible as lower
endpoint training loss and higher strict train accuracy in both endpoints.
Because previous runs were strongly data/generalization limited, held-out
accuracy is an explicit measurement rather than an assumed consequence: the
fix may improve representation learning, or may only let the models memorize
the training set sooner. Logs, configs, source snapshots, checkpoints, strict
evaluation records, checksums, and offline-W&B artifacts are retained under a
fresh immutable run root. Results are pending.

### Pilot result and throughput caveat

Slurm training job `19079` and strict-evaluation job `19080` both completed at
exit zero. All eight trainers, eight evaluators, and sixteen offline-W&B writers
also exited zero. The immutable roots are
`/fsx/mikolaj/runs/one-layer-deeper/output-init-pilot-20260805-233634` and
`/fsx/mikolaj/runs/one-layer-deeper/output-init-pilot-20260805-233634-eval`.
The exact random-versus-zero source diff consists only of removing
`nn.init.zeros_(self.linear.weight)` and
`nn.init.zeros_(self.linear.bias)` from `DiTFinalLayer`; manifests and semantic
hyperparameters match. Machine-readable paired results are retained as
`results/summary.{json,tsv}` with `results/summary.SHA256SUMS`.

Two-seed means are below. Strict values are direct checkpoint extraction;
held-out is the test/OOD mean. Loss is the final stochastic training
microbatch, so the separately measured train-set GIDD loss is included where
it materially changes the interpretation.

| task / endpoint | output init | steps | final train loss | train strict | held-out strict | train GIDD loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E1 p0 | zero | 1,945 | 0.2283 | 2.083% | 1.833% | 0.2003 |
| E1 p0 | random | 1,783.5 | **0.1421** | **4.417%** | 1.000% | **0.1702** |
| E1 p1 | zero | 292 | 0.2615 | 4.802% | 2.844% | 0.2634 |
| E1 p1 | random | 281.5 | 0.2531 | 4.135% | 2.302% | 0.2635 |
| E3 p0 | zero | 3,751 | 0.3268 | 0.031% | 0.031% | **0.2809** |
| E3 p0 | random | 3,789.5 | **0.2868** | **0.078%** | **0.156%** | 0.2878 |
| E3 p1 | zero | 1,345 | **0.2740** | **6.773%** | **0.164%** | **0.2827** |
| E3 p1 | random | 1,153 | 0.3699 | 0.387% | 0.090% | 0.3646 |

The blanket optimization hypothesis is rejected by this pilot. E1 p0 is the
one clear positive: despite 8.3% fewer steps, its strict train accuracy rises
2.33 percentage points, train GIDD loss falls 0.0301, and masked-token accuracy
rises 5.48 points. E1 p1 is effectively unchanged within two-seed variation.
E3 p0 remains near the floor; its tiny held-out increase is three test examples
per draw on average and no OOD examples, so it is not evidence of transfer.

The large apparent E3 p1 regression is not an initialization conclusion. The
new mixed-task node delivered 14.3% fewer p1 optimizer steps than the prior
task-blocked control. In the old seed-17 curve, rapid fitting starts only after
step 1,200 and accelerates through step 1,345; the new seed-17 run ended at
step 1,141 before that transition. Because this is a fixed wall-clock benchmark,
the historical comparison is therefore throughput-confounded even though its
source and manifests are exact. A decisive follow-up should colocate zero- and
random-head variants contemporaneously on the same node (or compare at a fixed
step checkpoint) before selecting the initialization globally. No held-out
improvement from random initialization is established by the present pilot.

All sixteen offline-W&B runs were synced successfully to
`arcee-ai/one-layer-deeper`, with training group
`output-init-pilot-20260805-233634` and evaluation group
`output-init-pilot-20260805-233634-eval`.

## 2026-08-06 — Zero-head versus random-head output-health audit

### Question and evidence contract

Inspect the retained sample records side by side rather than using only exact
accuracy. The audit aligns zero- and random-head outputs by task, endpoint,
training seed, split, sampling draw, and example index for E1/E3, p0/p1, and
seeds 17/31. It covers 203,400 sample-record observations across train/test/OOD,
including 66,600 held-out observations. P0 has one deterministic draw; p1 has
eight common-seed draws.

An answer is syntactically healthy only when the decoded output is nonempty and
contains decimal digit IDs 7--16 exclusively. This is stricter than the existing
evaluator's `invalid_tokens_before_eos` field, which treats every public-vocabulary
ID as valid even though IDs 0--6 are conditioning/control symbols (`PAD`, `BOS`,
`N`, `X`, `T`, `ANS`, and the dataset's public `EOS`) and can never be an answer
digit. The audit separately counts internal PAD before the adapter's internal
EOS, missing internal EOS, empty extraction, and residual internal MASK.

The full machine-readable artifacts and representative aligned examples are in
`output-init-pilot-20260805-233634-eval/results/output-health/`, with retained
analysis source and SHA-256 checksums.

### Held-out health and side-by-side result

Rates pool both training seeds and all sampling draws. `Top mode` is the mean
per-draw share assigned to the single most frequent decoded output; lower is
less collapsed. Strict and length are included to distinguish syntactic health
from task correctness.

| task / endpoint | init | syntactically valid | public control in answer | internal PAD before EOS | missing EOS | length exact | strict exact | top mode |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 p0 | zero | 100.00% | 0 | 0 | 0 | 74.40% | **1.80%** | 45.08% |
| E1 p0 | random | 100.00% | 0 | 0 | 0 | **76.80%** | 1.20% | **37.83%** |
| E1 p1 | zero | 100.00% | 0 | 0 | 0 | **76.70%** | **2.775%** | 15.89% |
| E1 p1 | random | 100.00% | 0 | 0 | 0 | 76.55% | 2.400% | **11.82%** |
| E3 p0 | zero | **100.00%** | 0 | 0 | 0 | 15.09% | 0.031% | **26.38%** |
| E3 p0 | random | 99.88% | 0 | 0 | 0 | **32.13%** | **0.156%** | 38.69% |
| E3 p1 | zero | **99.67%** | **0.301%** | **0.027%** | 3.492% | **54.49%** | **0.164%** | **2.16%** |
| E3 p1 | random | 82.85% | 16.121% | 3.617% | **0** | 47.63% | 0.090% | 3.28% |

No residual MASK occurs anywhere in the 203,400 observations. E1 is clean for
both initializations. Random-head E1 p0 is less mode-collapsed and slightly
better at length, although zero-head retains higher held-out strict accuracy.
E1 p1 is also clean on both sides: zero has marginally better correctness and
random has marginally better diversity. E3 p0 is clean on both sides; random
matches length much more often but concentrates more strongly on its top modes,
so neither is uniformly healthier.

E3 p1 is decisive: zero-head is substantially healthier. Random-head emits a
conditioning/control symbol inside 16.12% of held-out decoded answers and puts
internal PAD before EOS in another overlapping 3.62%; 1.03% decode empty. The
failure is seed-specific but severe: random seed 17 is syntactically valid on
only 65.70% of held-out sample draws, with public controls in 32.24% and PAD
before EOS in 7.23%. Random seed 31 is 100% syntactically valid. Zero-head seed
17/31 validity is 99.91%/99.44%. The random seed-17 control-token counts are
nearly flat across `PAD/BOS/N/X/ANS/public-EOS` (843--874 each; `T` 453), which
is strongly consistent with uniform-p1 prior symbols surviving or being
recreated rather than a meaningful learned answer distribution. This is an
inference from final canvases; the retained records do not contain the initial
prior draw needed to prove token survival directly.

Representative common-seed records make the distinction concrete:

| task / endpoint | target | zero-head output | random-head output | observation |
| --- | --- | --- | --- | --- |
| E1 p0 | `120` | `288` | `120` | ordinary semantic disagreement; both clean |
| E1 p1 | `118` | `118` | `137` | ordinary semantic disagreement; both clean |
| E3 p1 | `41` | `306` | `50<PUBLIC_PAD>` | random emits a public control token |
| E3 p1 | `335` | `582` | `<X>0` | random canvas contains `<X><PAD>0<EOS>`; PAD is silently removed by extraction |
| E3 p1 | `1526` | `1412311` | `1056` | zero misses EOS on this OOD record; random terminates cleanly |

Repeated tokens after the first internal `<EOS>` in either canvas are not answer
corruption: those suffix positions are unsupervised, the extractor stops at the
first EOS, and the tail is discarded. The meaningful corruption is before EOS.

### Decision

Do not treat random output initialization as globally healthier. It looks
healthy for p0 and E1 p1, but the current random-head E3 p1 seed-17 checkpoint
has a major answer-alphabet failure, while zero-head E3 p1 is clearly safer.
The likely next design question is whether p1's prior and suffix logits should
exclude conditioning-only public tokens and use only the answer alphabet plus
internal EOS/PAD. That would change the constant-pi objective/support and is not
implemented as part of this read-only audit.

## 2026-08-06 — Restricted answer-support p1 pilot

### Implementation, numerical correction, and hypothesis

Restrict uniform p1 consistently to the completion alphabet: decimal digit IDs
7--16 plus internal EOS 17 and internal PAD 18. Conditioning/control IDs 0--6
and internal MASK 19 now have exact zero prior probability; prior sampling uses
only IDs 7--18; denoising and adaptive sampling normalize only over that same
support. P0 is unchanged and is retained as a contemporaneous throughput/control
endpoint.

The first implementation exposed a dormant structural-zero bug in the adapted
constant-pi loss: the scalar loss was finite, but putting multiple `-inf` logits
through full-vocabulary `log_softmax` produced NaN output-projection gradients.
No Slurm job was submitted in that state. The corrected loss selects supervised
answer/EOS positions first, slices logits to the 12 supported symbols, remaps
clean/noisy token IDs to that local support, and computes the same constant-pi
KL/importance objective there. A local contract check found a finite loss and
finite gradients for all 50 parameter tensors receiving gradients; sampled
prior IDs were exactly within 7--18.

Rerun the previous pilot matrix on one eight-H100 node: E1/E3 x p0/p1 x seeds
17/31, official 60-second budget, same selected architectures, batches, LR,
schedule, packed construction, random output projection, checkpoint saving,
and strict evaluation. P1 uses eight common-seed sampling and corruption draws;
p0 uses one deterministic sampling draw and eight corruption draws. The direct
reference is `output-init-pilot-20260805-233634`: p0 should act as a no-source-
change control, while p1 differs only in prior/logit/loss support.

Primary hypothesis: p1 produces no conditioning/control symbols or residual
MASK in decoded answers, eliminating the E3 seed-17 corruption. Secondary
hypothesis: removing impossible answer classes improves or preserves length,
edit, denoising, and strict accuracy; it may still fail to improve semantic
generalization. Retain source/config/manifest snapshots, logs, checkpoints,
strict per-example records, checksums, offline-W&B artifacts, and a refreshed
output-health comparison. Results are pending.

### Completed result

Training job `19128` and dependent strict-evaluation job `19129` completed at
exit zero. All eight trainers, eight evaluators, and sixteen offline-W&B writers
have zero status. Training took 1m19s and evaluation 41s. The immutable roots
are `/fsx/mikolaj/runs/one-layer-deeper/p1-answer-support-pilot-20260806-041358`
and its `-eval` sibling; they contain eight checkpoints, eight original results,
eight per-example strict results, source/config/manifest snapshots, logs,
checksums, aggregate `results/summary.{json,tsv}`, and a paired output-health
audit under `results/output-health/`.

Two-seed p1 results compare the unrestricted random-head reference with the
restricted answer-support candidate. Strict held-out is the equal-weight
test/OOD mean; health rates below pool held-out example-draw records.

| task / metric | unrestricted p1 | answer-support p1 | candidate minus reference |
| --- | ---: | ---: | ---: |
| E1 optimizer steps | 281.5 | 277.0 | -4.5 |
| E1 train strict | 4.135% | **5.302%** | +1.167 +/- 0.708 pp |
| E1 test strict | **2.792%** | 2.667% | -0.125 pp |
| E1 OOD strict | 1.813% | **3.063%** | +1.250 pp |
| E1 held-out strict | 2.302% | **2.865%** | +0.563 +/- 0.042 pp |
| E1 train GIDD loss | 0.2635 | **0.2564** | -0.0071 |
| E3 optimizer steps | 1,153 | 1,185 | +32 |
| E3 final train loss | 0.3699 | **0.3174** | -0.0525 |
| E3 train strict | 0.387% | **2.439%** | +2.053 +/- 2.307 pp |
| E3 test strict | **0.102%** | 0.070% | -0.031 pp |
| E3 OOD strict | 0.078% | **0.188%** | +0.109 pp |
| E3 held-out strict | 0.090% | **0.129%** | +0.039 +/- 0.023 pp |
| E3 train GIDD loss | 0.3646 | **0.3204** | -0.0442 |
| E3 masked-token accuracy | 37.27% | **44.48%** | +7.21 pp |

The contemporaneous p0 controls, whose source did not change, also moved by
+0.583 pp on E1 held-out and +0.250 pp on E3 held-out. Therefore the small p1
held-out gains cannot be cleanly assigned to answer support from this two-seed
wall-clock pilot. The optimization and output-validity effects are much clearer.

| E3 p1 held-out output health | unrestricted | answer support |
| --- | ---: | ---: |
| nonempty digit-only decoded answer | 82.85% | **98.64%** |
| conditioning/control symbol in answer | 16.12% | **0.00%** |
| residual MASK | 0.00% | 0.00% |
| internal PAD before EOS | **3.62%** | 5.08% |
| missing internal EOS | **0.00%** | 0.039% |
| empty decoded answer | **1.03%** | 1.36% |
| target-length exact | 47.63% | **59.68%** |
| normalized edit accuracy | **14.93%** | 14.80% |
| top-mode share | 3.28% | **1.96%** |

The primary hypothesis passes exactly: no public control token and no MASK is
present in any restricted p1 decoded answer. The failed unrestricted seed-17
cell improves from 65.70% to 99.98% syntactic validity, with public-control
emission falling from 32.24% to zero. Restricted seed 31 has no public controls
but uses internal PAD before EOS on 10.04% of held-out draws and decodes empty on
2.70%; pooled candidate PAD use is 5.08%. This is permitted by the approved
digits/EOS/PAD support and PAD is removed by extraction, but it is the remaining
canvas-health defect. Excluding PAD from p1 support would be a separate design
change.

The secondary hypothesis passes for E3 optimization, denoising, length control,
and diversity, but not for edit similarity; strict held-out evidence remains too
small and confounded by ordinary rerun variation. Adopt restricted answer
support as the safer p1 implementation because it removes an unequivocal
invalid-output channel. Do not yet claim that it improves semantic
generalization.

All sixteen offline-W&B runs were synced successfully to
`arcee-ai/one-layer-deeper`, under training group
`p1-answer-support-pilot-20260806-041358` and evaluation group
`p1-answer-support-pilot-20260806-041358-eval`.

## 2026-08-06 — Full-canvas PAD-supervision p1 pilot

### Correction and hypothesis

The restricted-support p1 pilot corrupted and attended to the complete suffix
canvas, but its training loss selected only answer digits and internal EOS.
Trailing internal PAD positions were therefore never positive reconstruction
targets. P1 could learn to replace a corrupting PAD at a supervised digit/EOS
position, but it could not learn where PAD itself belongs. This was inconsistent
with the intended clean canvas `[answer, EOS, PAD...]`.

The p1 clean-sequence loss mask now equals the complete generation mask, so
every position immediately after the uncorrupted condition contributes to the
constant-pi loss: answer, EOS, and all trailing PAD. Prior and output support
remain restricted to digits/EOS/PAD. A local two-example contract check found
the exact expected clean canvases and supervised 4/6 PAD targets respectively;
the scalar loss was finite and all 50 parameter-gradient tensors were finite.

Rerun the same official-60-second E1/E3 x p0/p1 x seeds 17/31 matrix used by
the answer-support pilot. P0 remains unchanged as a contemporaneous control;
the direct p1 reference is `p1-answer-support-pilot-20260806-041358`, differing
only by full-canvas PAD supervision. Retain checkpoints, strict per-example
evaluation, output-health artifacts, logs, configuration/source snapshots,
checksums, and offline W&B runs.

Hypothesis: positive PAD supervision reduces PAD before EOS and improves EOS /
length structure. The main risk is that the more numerous easy PAD targets
dominate a short wall-clock run and reduce digit learning or strict accuracy.

### Completed result

Training job `19137` and dependent strict-evaluation job `19138` completed at
exit zero in 1m18s and 40s. All eight training cells, eight evaluation cells,
and sixteen offline-W&B writers exited zero; all sixteen W&B runs were then
synced successfully. The immutable roots are
`/fsx/mikolaj/runs/one-layer-deeper/p1-full-canvas-loss-pilot-20260806-044547`
and its `-eval` sibling. They retain eight checkpoints, source/config/manifest
snapshots, logs, strict per-example results, paired summaries, and output-health
artifacts. The result-summary SHA-256 is
`c696e689c06a6ce00b1691fb0820c608487d5d222f0ff33399b5d2cc571a2642`;
the output-health-summary SHA-256 is
`da7c36f17a8c04caf281ab5c35cff93406fb1e8e31f7b178fa2f2634cc46cc53`.

The direct two-seed p1 comparison is:

| task / metric | answer+EOS loss | full answer/EOS/PAD loss | full minus reference |
| --- | ---: | ---: | ---: |
| E1 optimizer steps | 277.0 | 270.5 | -6.5 |
| E1 train strict | **5.302%** | 3.469% | -1.833 +/- 0.813 pp |
| E1 test strict | **2.667%** | 2.333% | -0.333 pp |
| E1 OOD strict | 3.063% | **4.438%** | +1.375 pp |
| E1 held-out strict | 2.865% | **3.385%** | +0.521 +/- 0.208 pp |
| E3 optimizer steps | 1,185.0 | 1,130.5 | -54.5 |
| E3 train strict | **2.439%** | 0.490% | -1.949 +/- 1.898 pp |
| E3 test strict | 0.070% | **0.125%** | +0.055 pp |
| E3 OOD strict | 0.188% | **0.227%** | +0.039 pp |
| E3 held-out strict | 0.129% | **0.176%** | +0.047 +/- 0.008 pp |

Final/GIDD/denoising loss and denoising-token accuracy are not directly
comparable across these p1 variants: the candidate averages over a different,
much larger position set containing many easy PAD targets. Their large apparent
improvement is expected from the changed measurement and is not evidence of
better digit denoising. Strict answer accuracy and sampled-output health remain
comparable.

| E3 p1 held-out output health | answer+EOS loss | full canvas loss |
| --- | ---: | ---: |
| nonempty digit-only decoded answer | 98.64% | **100.00%** |
| conditioning/control symbol or MASK | 0.00% | 0.00% |
| internal PAD before EOS | 5.08% | **0.00%** |
| missing internal EOS | 0.039% | **0.00%** |
| empty decoded answer | 1.36% | **0.00%** |
| target-length exact | 59.68% | **65.86%** |
| normalized edit accuracy | **14.80%** | 13.47% |
| mean predicted length (target 2.977) | 3.074 | **2.997** |

The structural hypothesis passes strongly and consistently across both seeds:
full PAD supervision removes every PAD-before-EOS, missing-EOS, and empty E3 p1
sample in 25,600 held-out example-draw records, while moving mean answer length
almost exactly onto the target mean. E1 already had no PAD-before-EOS and its
length-exact rate instead fell from 76.63% to 68.75%.

The predicted risk also appears: train strict falls on both tasks and normalized
edit accuracy falls on held-out E1 and E3, consistent with full-weight PAD
targets consuming too much of the short training objective. Small held-out
strict gains are encouraging but not decisive; unchanged p0 rerun controls moved
+0.417 pp on E1 and -0.313 pp on E3. Treat full loss as the correct structural
endpoint and the baseline for a PAD-weight sweep, not yet as evidence of better
semantic learning. No PAD down-weighting was applied in this milestone.

The synced W&B groups are `p1-full-canvas-loss-pilot-20260806-044547` and
`p1-full-canvas-loss-pilot-20260806-044547-eval` in
`arcee-ai/one-layer-deeper`.

## 2026-08-06 — Current-contract p0/p1 architecture scaling grid

### Contract correction, question, and hypothesis

The prior full-canvas correction applied only to uniform p1. Masked p0 still
supervised answer/EOS positions only and allowed conditioning/control IDs as
clean sampled suffix symbols. A new p0/p1 scaling comparison would therefore
have confounded endpoint behavior with different clean-output contracts. Before
this grid, p0 was normalized to the same suffix contract as p1: unchanged
condition, full bidirectional attention, full `[answer, EOS, PAD...]` canvas
supervision, clean output support restricted to decimal digits/internal
EOS/internal PAD, random output projection, and explicit AdaLN time
conditioning. P0 retains absorbing-MASK corruption and masked adaptive
sampling; p1 retains uniform answer-support corruption and revisable adaptive
sampling. Local two-example contracts for both endpoints found exact full
canvas masks, exact clean output IDs 7--18, finite losses, and finite gradients
for all 50 parameter tensors receiving gradients.

The primary question is now: under the official 60-second allowance, does
strict held-out accuracy exhibit a reproducible parameter-scaling frontier once
the construction, output support, initialization, and PAD objective are fixed,
and does that frontier differ between masked p0 and uniform p1? The main
hypothesis is that useful LR decreases with capacity, but additional capacity
still converts primarily into train fit rather than held-out modular
generalization. A secondary hypothesis is that full-canvas supervision keeps
PAD/EOS structure healthy across sizes while answer/EOS denoising—not aggregate
PAD-dominated denoising—tracks semantic performance.

### Planned matrix and evidence contract

- Tasks: E1 and E3, each at its official 60-second budget.
- Endpoints: normalized masked p0 and uniform p1.
- Cartesian architectures: depths `2,4,8,12` x widths `128,256,512,768`, with
  heads equal to width/64; add the `16x1024` giant tail endpoint. This is 17
  architectures from small models through the established 214M-parameter tail.
- Constant LRs with no warmup: `5.994843e-5`, `1.668101e-4`, `4.641589e-4`,
  `1.291550e-3`, and `3.593814e-3`; WD 0.03 and loss floor 0.1 remain fixed.
- Seeds `17,31,53`. P0 uses its established physical/effective batch 64; p1
  uses its established batch 512. There is no accumulation.
- Total: 1,020 training cells, split into 127 full eight-GPU node shards plus
  one four-cell shard. Run at array concurrency 16. Individual numerical or
  infrastructure failures are retained per cell and do not cancel unrelated
  cells or the dependent evaluation.
- Save every successful final checkpoint. Strict replay uses one deterministic
  p0 sampling draw, eight common-seed p1 draws, and eight common-seed corruption
  draws for both. Record full train/test/OOD strict, length, edit, PAD-before-EOS,
  missing-EOS, empty/invalid output, output diversity, optimizer steps,
  processed examples, parameter count, and wall time.
- Because full PAD supervision makes aggregate denoising metrics easy to
  improve mechanically, report answer/EOS and PAD CE/accuracy separately for
  all and corrupted positions. Do not compare aggregate GIDD/denoising values
  with historical answer+EOS-only objectives as if their denominators matched.
- The primary scaling surface uses raw seed points and seed SEM for held-out
  strict versus parameter count, with LR represented explicitly. Keep p0/p1
  panels aligned within each task; accompany plots with exact TSV/JSON rows,
  throughput/exposure views, failures, hypotheses, and immutable provenance.

Training array `19141` and dependent strict-evaluation array `19142` were
submitted with 128 array entries and throttle 16. Immutable roots are
`/fsx/mikolaj/runs/one-layer-deeper/current-contract-scaling-grid-20260806-050626`
and its `-eval` sibling. The scheduler initially exposed only one available
node; the configured throttle remains 16 and does not reduce scheduler
parallelism. The first 40 training cells, spanning both endpoints, completed at
zero status. A category-aware CPU integration replay of the first p0 checkpoint
also completed: its train corrupted answer/EOS accuracy was 54.64% versus
95.43% corrupted PAD accuracy, directly demonstrating why the separated
denominators are necessary. Full results are pending.

### Completed result

Both arrays completed without a failed cell. Training job `19141` produced
1,020/1,020 zero training statuses, 1,020 checkpoints, 1,020 result JSONs, and
1,020 zero offline-W&B writer statuses. Its array ran from 05:07:31 to 05:30:07
UTC (22m36s overall). Evaluation job `19142` produced 1,020/1,020 zero
evaluation statuses, 1,020 strict per-example result JSONs, and 1,020 zero
offline-W&B writer statuses; it ran from 05:30:07 to 05:41:10 UTC (11m03s).
Cloud sync was then stopped on request after 845/1,020 training records and
958/1,020 evaluation records had acquired local `.synced` markers. All 2,040
offline records remain retained; the remaining 175 training and 62 evaluation
records were intentionally not retried.

The primary metric below is the equal-weight test/OOD strict mean across three
training seeds; uncertainty is seed SEM. Each row is selected from 85 complete
architecture/LR configurations, so the selected mean is useful for choosing a
candidate but is upward-selected and is not an unbiased final estimate.

| task | endpoint | selected architecture | parameters | LR | examples in 60s | train | test | OOD | held-out |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | masked p0 | 8x768 | 61.70M | 4.64e-4 | 83,605 | 36.722% | 2.889% | 7.000% | **4.944 +/- 0.807%** |
| E1 | uniform p1 | 12x512 | 42.75M | 4.64e-4 | 143,701 | 58.778% | 1.667% | 6.333% | **4.000 +/- 0.154%** |
| E3 | masked p0 | 12x768 | 92.41M | 5.99e-5 | 87,360 | 0.604% | 0.417% | 0.583% | **0.500 +/- 0.063%** |
| E3 | uniform p1 | 12x512 | 42.75M | 4.64e-4 | 431,787 | 76.049% | 0.365% | 1.260% | **0.812 +/- 0.067%** |

Capacity has a real but bounded positive frontier. Taking the best complete
architecture/LR within each parameter band gives E1 p0 held-out
4.167%/4.667%/4.944%, E1 p1 3.417%/3.951%/4.000%, E3 p0
0.354%/0.396%/0.500%, and E3 p1 0.393%/0.641%/0.812% for `<5M`, `5--30M`,
and `>=30M` parameters respectively. Architecture-best accuracy has positive
rank association with parameters in all four surfaces, strongest for uniform
p1. This is not monotonic size scaling: the 214.48M 16x1024 tail falls to
3.889%, 3.403%, 0.312%, and 0.284% in the same E1-p0, E1-p1, E3-p0, E3-p1
order. Under a fixed 60-second budget it processes only 50k--122k E1 or
66k--277k E3 examples, and additional capacity beyond roughly 43--92M is
compute-starved rather than beneficial.

The proposed monotone LR-with-size hypothesis is rejected. The broad optimum
is endpoint-specific but does not decrease cleanly with parameter count.
Across all 17 architectures, `1.67e-4` has the highest mean held-out result for
p0 on both tasks (3.294% E1 and 0.309% E3), while `4.64e-4` is best for p1
(2.982% E1 and 0.391% E3) and is the architecture winner in 9/17 p1 cases on
each task. `3.59e-3` is consistently harmful. Individual p0 winners are noisy
and occasionally choose a larger LR on a floor-level result, so they should not
be read as a smooth scaling law.

Relative to the immediately preceding full-canvas p1 pilot, selected E1 p1
improves from 3.385% to 4.000% held-out and selected E3 p1 from 0.176% to
0.812%. At the pilot's original 4x128 architecture, however, the new values are
2.882% and 0.232%; most of the E3 gain and all of the E1 selected-candidate gain
therefore come from architecture/LR search, not an automatic rerun lift. The
normalized p0 source differs materially from the preceding p0 controls, so
their changes are not an isolated hyperparameter comparison.

Full-canvas/output-support health holds across the selected candidates:
digit-only syntactic validity is 99.979--100%, conditioning/control-symbol rate
is zero, PAD-before-EOS is 0--0.268%, missing-EOS is 0--0.267%, and empty output
is 0--0.021%. The remaining accuracy ceiling is therefore not explained by the
previous invalid-symbol corruption. Instead, semantic generalization remains
the dominant failure. For example, selected E3 p1 reaches 93.34% train versus
32.84% held-out answer/EOS denoising accuracy (89.18% versus 28.16% when only
corrupted answer/EOS positions are counted), and 76.05% train strict versus
0.812% held-out strict. P0 E3 remains substantially underfit; p1 E3 fits the
training distribution but does not transfer the rule reliably.

The endpoint comparison is not an isolated p0-versus-p1 corruption ablation:
p0 used batch 64 and one deterministic sampling draw, while p1 used batch 512
and eight sampling draws. On E1 the selected p0 advantage over p1 is only about
1.15 combined seed SEM and is not decisive after hyperparameter selection. On
E3 selected p1 exceeds selected p0 by 0.313 percentage points (about 3.4
combined seed SEM before selection correction), making p1 the stronger E3
candidate for replication.

Exact artifacts are under the evaluation root's `results/scaling/`: raw
seed-level `runs.tsv`, three-seed `aggregate.tsv`, best-LR-per-architecture and
best-overall TSVs, `summary.json`, accuracy/capacity and throughput/capacity SVG
figures, and `SHA256SUMS`. The summary JSON SHA-256 is
`58e008875629025d4a042e467ea976460c6a8d5d47dcdb5c8a5f9e2d08a51738`.
An additional requested scaling view is retained under
`docs/experiments/figures/current-contract-scaling-20260806/`: seed-level and
three-seed-SEM scatter figures for final training loss and held-out strict
accuracy versus parameter count with LR encoded explicitly, plus exact-value
LR-by-architecture heatmaps for both metrics. The loss figures state that p0
and p1 objectives must be interpreted within their own panels; no smoothing or
architecture-connecting trajectory is used. `SHA256SUMS` covers all four SVGs.

Conclusion: the recent construction, support, initialization, and PAD fixes
produce healthy outputs and unlock a useful medium-capacity frontier,
especially for E3 p1. They do not create monotonic scaling, and making the
model arbitrarily larger within the official wall-clock budget is not a
solution. Promote 12x512 at `4.64e-4` as the p1 replication candidate on both
tasks; retain 8x768/`4.64e-4` for E1 p0 and 12x768/`5.99e-5` for E3 p0, subject
to fresh confirmatory seeds because all four were selected from a large grid.

## 2026-08-06 — P1 longer-training schedule trajectories

### Question, limitation, and hypothesis

This milestone tests whether the selected uniform-p1 E1/E3 checkpoints benefit
from substantially longer training, and whether constant LR, cosine decay, or
warmup-stable-decay (WSD) best preserves held-out accuracy as training loss
continues to fall. The six starting points are the selected `12x512`,
`4.641589e-4` cells from the current-contract grid: E1 and E3 at seeds
`17,31,53`.

The old checkpoints contain model weights and training counters but no
optimizer, scheduler, RNG, or data-loader cursor. These experiments are
therefore explicitly **weights-only warm starts**, not exact continuations.
Every branch constructs a fresh AdamW optimizer, fresh scheduler, fresh RNG
stream, and shuffled data iterator from the recorded seed. This limitation is
part of the comparison contract and must remain visible in plots and results.
New periodic and final checkpoints retain model weights plus optimizer,
scheduler, Python/NumPy/PyTorch RNG states, and counters for future work.

Hypothesis: constant LR will produce the strongest additional train fit but may
saturate or regress held-out strict accuracy; cosine may reduce late-stage
overfitting; WSD's short low-LR warmup may absorb the fresh-optimizer transient,
its stable phase may retain useful learning speed, and its late decay may give
the strongest accuracy stability. A loss decrease alone does not confirm the
hypothesis; the decision is based on paired-seed train/test/OOD strict accuracy
and answer/EOS versus PAD denoising metrics.

### Matrix and evidence contract

- Tasks E1/E3, seeds `17,31,53`, one fixed `12x512` architecture and base LR
  `4.641589e-4`: six source checkpoints crossed with three schedules, for 18
  training branches.
- Each branch receives 420 additional wall-clock seconds. Save/evaluate at
  extension times +60, +180, and +420 seconds, corresponding to nominal total
  training times 120, 240, and 480 seconds when the source 60 seconds is added.
- Constant holds 1.0x LR. Cosine decays from 1.0x to 0.1x over the extension.
  WSD warms from 0.1x to 1.0x over 5%, stays at 1.0x for 75%, then cosine-decays
  to 0.1x over the final 20%.
- Scheduler horizons are normalized per source task/seed to seven times its
  observed 60-second optimizer-step count: E1 horizons 1,890/1,995/2,009 and
  E3 horizons 6,020/5,635/6,055 for seeds 17/31/53. Wall time remains the
  termination authority, so actual steps and examples are reported.
- Proper evaluation covers full train/test/OOD sets with eight common-seed p1
  sampling draws and eight common-seed corruption draws at all 54 checkpoints.
  Record strict/length/edit accuracy, structural output health, aggregate GIDD
  loss, and separated answer/EOS and PAD CE/accuracy on all and corrupted
  positions. Retain raw seed rows and paired schedule deltas; no cloud W&B
  upload is requested, while local offline records and all logs remain saved.

Training array `19414` and dependent proper-evaluation array `19415` were
submitted. The training matrix occupies three eight-GPU array entries with
throttle three; the 54 checkpoint evals occupy seven entries with throttle
four. Immutable roots are
`/fsx/mikolaj/runs/one-layer-deeper/p1-schedule-extension-20260806-065322` and
its `-eval` sibling. All 18 training cells stopped at their first +60-second
checkpoint because full-state serialization referenced an out-of-scope local
name (`optimizer`) instead of `bundle.optimizer`; the wrappers retained status
1 and all 54 dependent cells were explicitly skipped with status 125. No
checkpoint or result from this failed launch is used as experimental evidence.

The one-line serializer bug was corrected and the full immutable campaign was
resubmitted as training array `19425` and dependent evaluation array `19426`.
The replacement roots are
`/fsx/mikolaj/runs/one-layer-deeper/p1-schedule-extension-20260806-070458` and
its `-eval` sibling.

### Completed result

Training array `19425` completed all 18 cells at status zero in 7m18s--7m23s
per node shard. It retained 54 checkpoints (18 each at +60, +180, and +420
seconds), 18 runner result JSONs, and 18 zero-status offline-W&B records. The
training root occupies 26 GB because every checkpoint contains model,
optimizer, scheduler, RNG, and counter state. The original 60-second sources
remain weights-only starts: no old optimizer, scheduler, RNG, or data cursor
was reconstructed.

The first dependent eval array `19426` found a second infrastructure-only
issue: proper eval used PyTorch's restricted `weights_only=True` loader, while
the new full-state checkpoint included a NumPy RNG object. All 54 cells exited
before model evaluation and are status 1; none is experimental evidence. The
trusted-local loader was changed to `weights_only=False`, one real checkpoint
was preflighted successfully, and no training was rerun. Fresh eval-only array
`19440` then completed 54/54 proper eval cells and 54/54 offline-W&B records at
status zero. Its immutable root is
`/fsx/mikolaj/runs/one-layer-deeper/p1-schedule-extension-20260806-070458-eval-rerun-20260806-071808`.

Held-out strict accuracy below is the equal-weight mean of full test and OOD
strict accuracy, averaged across the three paired training seeds; all p1
values use eight common sampling draws. Times include the original source
checkpoint's 60 seconds. Values are percentages.

| task | schedule | 60 s source | 120 s | 240 s | 480 s |
| --- | --- | ---: | ---: | ---: | ---: |
| E1 | constant | 4.000 | 3.743 | 3.514 | 3.660 |
| E1 | cosine | 4.000 | 4.083 | 3.889 | 3.569 |
| E1 | WSD | 4.000 | 4.111 | 3.347 | 3.639 |
| E3 | constant | 0.812 | 0.839 | 0.969 | 1.026 |
| E3 | cosine | 0.812 | 0.982 | 0.919 | **1.089** |
| E3 | WSD | 0.812 | 0.878 | 0.846 | 1.000 |

E1 rejects the useful-longer-training hypothesis. Train strict rises from
58.78% at the source to 99.66--100% at 480 seconds, but final held-out strict
falls by 0.340 pp constant, 0.431 pp cosine, and 0.361 pp WSD. The small
120-second cosine/WSD increases (+0.083/+0.111 pp) are seed-variable and do not
persist. Train GIDD loss falls from 0.0514 to 0.000677 constant and below
`1e-6` for cosine/WSD, while held-out GIDD loss rises from 0.470 to
2.065/2.553/2.273. Held-out answer/EOS CE rises from 2.066 to
6.997/8.250/8.079. This is direct memorization with worsening held-out
probability quality, not a hidden accuracy benefit from more optimization.

E3 shows a small but real exact-accuracy benefit that is not accompanied by
better held-out loss. All three schedules improve every seed by 480 seconds.
Paired source-relative gains are +0.214 +/- 0.091 pp constant, +0.276 +/-
0.112 pp cosine, and +0.188 +/- 0.012 pp WSD (seed SEM). Cosine has the highest
selected mean, but its direct advantage over constant is only +0.063 +/- 0.204
pp and is not schedule-decisive; WSD has the most consistent source-relative
gain. Train strict rises from 76.05% to 99.11--100%, while train GIDD loss falls
from 0.0323 to 0.00190 or lower. In contrast, held-out GIDD loss rises from
1.189 to 2.087/3.236/3.030 and held-out answer/EOS CE from 3.751 to
7.102/9.751/9.246. The exact-match lift therefore coexists with increasingly
overconfident held-out errors and should not be described as broad denoising
generalization.

The schedule hypothesis is only partially supported. WSD does absorb the
fresh-optimizer restart more gently on some early loss measurements and gives
the tightest final E3 accuracy improvement, but it does not preserve held-out
loss and is not the top mean accuracy. Cosine drives the deepest final train
fit and the highest selected E3 exact accuracy, yet also the worst E3 held-out
loss. Constant is the least bad final held-out-loss branch on both tasks. The
main conclusion is task-dependent: stop extending this E1 candidate; on E3,
longer training buys roughly 0.2--0.3 pp exact accuracy at a severe calibration
and denoising-loss cost, with no decisive schedule winner from three seeds.

Exact artifacts are under the successful eval root's `results/analysis/`:
`runs.tsv` (60 rows including six common sources), `aggregate.tsv`,
`paired_deltas.tsv`, `paired_delta_aggregate.tsv`, and `summary.json`. The
summary SHA-256 is
`e2d72e2eff192b857f04f0631ec3b176d1a7e3566b3d37f2e7904575396c6d3a`.
No cloud W&B upload was performed.

Requested figures are retained under `results/analysis/figures/`. The
held-out-strict SVG shows all three raw seed paths plus three-seed means and SEM
whiskers; E1/E3 use visibly separate, task-specific accuracy ranges. The GIDD
loss SVG shows train and held-out panels for both tasks on one shared log scale,
making the fit/generalization divergence directly comparable. An interactive
HTML version adds schedule visibility controls and exact-value hover readout.
The corresponding SHA-256 values are `b23321591a9c...` for
`heldout-strict-trajectories.svg`, `660244484df5...` for
`gidd-loss-trajectories.svg`, and `cfee0b8339a3...` for
`p1-extension-trajectories.html`; full hashes are in the sibling `SHA256SUMS`.

## 2026-08-06 — Current-contract transfer to all Medium tasks

### Question and hypothesis

This campaign asks whether the corrected full-canvas p0/p1 configurations that
formed the strongest Easy-task scaling frontier transfer to the five public
Medium tasks and, critically, whether any candidate begins to certify the
Hard-style seen-N or OOD-N depth ladder. The hypothesis is that the corrected
packing, clean suffix support, nonzero output initialization, and full
answer/EOS/PAD supervision will improve on the obsolete pre-correction Medium
runs, but capacity transfer alone may still fail to certify T=1. A hosted Hard
attempt is gated on the public certification profiles rather than mean exact
accuracy alone.

### Matrix and evidence contract

- Tasks M1--M5 at the official 600-second Medium budget and seeds `17,31,53`.
- Candidates are the corrected-grid winners: masked p0 `8x768`, LR
  `4.641589e-4`, batch 64; masked p0 `12x768`, LR `5.994843e-5`, batch 64;
  and uniform p1 `12x512`, LR `4.641589e-4`, batch 512. All use constant LR,
  zero warmup, WD 0.03, explicit time conditioning, and save final checkpoints.
- The answer+EOS canvases are M1/M2/M3/M4/M5 = `6/7/6/9/7`. A new audit scans
  train, test, OOD, every seen-N depth rung, and every OOD-N depth rung. This
  corrects the old Medium task table, which omitted depth-profile labels when
  sizing canvases and left no EOS slot for the largest M2/M4/M5 OOD-N answers.
- Total: 45 training cells in six eight-GPU node shards (the final shard has
  five cells), with array concurrency four. The runner retains official
  test/OOD metrics and the complete T=`1,2,4,8,16,32,64` profiles. Dependent
  proper evaluation retains full train/test/OOD strict, structural output
  health, and separated answer/EOS versus PAD denoising metrics, using one p0
  sampling draw and eight common-seed p1 draws.
- Rank candidates in hosted-Hard order: consecutive seen-N Max T, consecutive
  OOD-N Max T, first-uncertified-rung accuracy, then ordinary held-out exact.
  If no candidate reliably certifies T=1, do not spend the daily Hard attempt.
  No cloud W&B upload is requested; local logs, offline records, checkpoints,
  configs, hashes, and result JSONs remain part of the immutable artifacts.

The depth-aware task audit passed with maximum answer digits `5/6/5/8/6` and
the configured answer+EOS canvases `6/7/6/9/7`. Training array `19489` and
dependent proper-evaluation array `19490` were submitted. Their immutable roots
are `/fsx/mikolaj/runs/one-layer-deeper/current-contract-medium-transfer-20260806-164043`
and its `-eval` sibling. At submission verification, four training node shards
were running, two were held by the configured array throttle, and evaluation
was correctly dependency-pending. Results are pending.

## 2026-08-06 — Medium PAD-loss-weight screen

### Question and hypothesis

The current full-canvas objective gives answer digits, EOS, and trailing PAD
positions equal contribution. This single-seed screen asks whether reducing
only the PAD contribution allows more useful answer/EOS learning on harder
tasks without reintroducing malformed suffixes. The hypothesis is that a
moderate reduction may improve held-out exact accuracy, while an aggressive
reduction may damage EOS/PAD structure. The existing PAD weight 1.0 seed-17
cells from the current-contract Medium transfer are the matched controls.

### Matrix and evidence contract

- Tasks M2, M3, and M5 at the official 600-second budget; seed 17 only.
- Candidates: masked p0 `12x768` at LR `5.994843e-5`, batch 64, and uniform p1
  `12x512` at LR `4.641589e-4`, batch 512.
- New PAD loss weights `0.5`, `0.1`, and `0.01`; answer and EOS retain weight
  1.0. The objective retains the fixed supervised-token-count denominator, so
  this changes only PAD's additive contribution rather than renormalizing the
  remaining token weights.
- Total: 18 training cells in three eight-GPU node shards, followed by proper
  evaluation of strict train/test/OOD accuracy, output health, and separated
  answer/EOS versus PAD metrics. Official runner results also retain both depth
  certification profiles. No cloud W&B upload is requested.

The first preparation root,
`/fsx/mikolaj/runs/one-layer-deeper/medium-pad-weight-20260806-175011`, failed
before any Slurm submission because its generated Python contained literal
`\\n` escape text in the inserted weighting block. No result from that root is
experimental evidence. The launcher escaping was corrected and the exact
generated loss block passed syntax compilation.

Corrected training array `19509` and dependent proper-evaluation array `19510`
were submitted. Their immutable roots are
`/fsx/mikolaj/runs/one-layer-deeper/medium-pad-weight-20260806-175530` and its
`-eval` sibling. Both arrays were scheduler-accepted; training was initially
priority-pending and evaluation dependency-pending. Results are pending.

## 2026-08-06 — E1 fixed-subset overfit localization

### Question and hypothesis

E1 contains only 600 training examples, so repeated training without near-perfect
strict train accuracy cannot reasonably be attributed to insufficient model
capacity. This audit asks whether the corrected packed construction can memorize
32 fixed E1 examples and, if not, whether failure first appears in fully-corrupted
denoising, one-shot extraction, or the native adaptive sampler. The hypothesis
was that a fundamental packing/loss/evaluation mismatch would prevent both small
and large models from reaching strict 100% even on the fixed subset.

### Run and results

Slurm job `19578` completed successfully in `00:02:01`. Four independent GPU
workers trained for 3,000 optimizer steps with the explicit `<ANS>` boundary,
full answer/EOS/PAD loss, PAD corruption rate 0.5, canvas allowance 5, and four
fixed-seed evaluation draws. The immutable artifact root is
`/fsx/mikolaj/runs/one-layer-deeper/e1-overfit-audit-20260806-222516`; it retains
per-checkpoint JSON traces, logs, final checkpoints, exact submission snapshots,
the audit driver, manifest, data-loader code, and submitted sbatch snapshot.

- P0 control (`4x256`, 4.07M parameters, LR `3e-4`, warmup 30) reached 100%
  native adaptive strict by step 250 and finished with 100% fully-corrupted
  digit/EOS/PAD accuracy, 100% one-shot strict, 100% adaptive strict, and loss
  `8.20e-9`.
- P1 control (`4x256`, 4.07M parameters, LR `3e-4`, warmup 30) reached 93.75%
  native adaptive strict by step 250 and finished with 100% fully-corrupted
  digit/EOS/PAD accuracy, 100% one-shot strict, 100% adaptive strict, and loss
  `4.58e-9`.
- P0 notebook-scale (`12x512`, 42.75M parameters, LR `1e-6`, no warmup) finished
  at 26.58% fully-corrupted digit accuracy, 37.50% EOS, 99.35% PAD, 6.25%
  one-shot strict, and 18.75% adaptive strict; loss was `0.0904`.
- P1 notebook-scale (`12x512`, 42.75M parameters, LR `1e-6`, no warmup) finished
  at 1.27% fully-corrupted digit accuracy, 4.69% EOS, 99.51% PAD, 0% one-shot
  strict, and 0.78125% adaptive strict; loss was `0.2018`.

The fundamental-pipeline hypothesis is falsified for the corrected construction:
both endpoints can memorize and decode the fixed examples perfectly, and the
sampler/extractor agree once fully-corrupted denoising is learned. The observed
failure is reproduced specifically by the notebook's very large model at LR
`1e-6`, where optimization collapses toward PAD long before learning digits or
EOS. This audit covers a fixed 32-example subset, not the complete 600-example
E1 train split, so it localizes the failure but does not yet establish the best
full-split LR. No W&B upload was performed.

## 2026-08-06 — E1 Loopholing architecture comparison

### Question and hypothesis

This milestone asks whether the deterministic latent path from Loopholing
Discrete Diffusion Models improves the corrected conditional GIDD pipeline, and
separates any training benefit from a sampler-only change. The hypothesis is
that Loopholing should improve strict accuracy most at limited denoiser-call
budgets by preserving pre-sampling context, with a larger effect for revisable
uniform p1 than absorbing masked p0. If ancestral gains appear equally for
baseline checkpoints, the improvement is sampler-driven rather than learned
latent propagation.

### Matrix and evidence contract

- E1, seed 17, 1,000 optimizer steps, batch 512, LR `1e-4`, cosine decay,
  warmup 10, PAD loss weight 1.0, and PAD corruption rate 0.01.
- Cartesian architecture grid: depths `2/4/8` by widths `128/256/512`, with
  eight heads throughout.
- Both endpoints p0/p1 and both training modes: the corrected original model
  without Loopholing, and Loopholing with detached self-conditioning rate 0.9.
- Total: 36 final-checkpoint training runs on one 8xH100 node. Every checkpoint
  is evaluated on 512 train examples, the full 150-example ID-test split, and
  the full 100-example OOD split with both adaptive and standard ancestral
  sampling at `1/2/4/8/15` denoiser calls.
- Retained evidence includes training traces and final loss, first-pass and
  self-conditioned fully-corrupted digit/EOS/PAD accuracy, strict sampling
  accuracy and runtime, final checkpoints, per-run logs, the exact notebook
  snapshot, config grid, runner sources, and submitted sbatch snapshot. The
  reduced PAD corruption schedule is intentionally retained as the requested
  hybrid and is not forced to the paper's shared schedule. No W&B upload is
  performed.

Slurm job `19588` was submitted with immutable artifact root
`/fsx/mikolaj/runs/one-layer-deeper/lddm-arch-comparison-e1-20260806-231510`.

### Result

All 36 runs and 1,080 sampling evaluations completed successfully. The
hypothesis was not supported: Loopholing produced no consistent held-out gain
over the matched baseline checkpoints. Its clearest positive effect was instead
on training fit. At 15 adaptive calls, mean strict train accuracy increased
from 61.78% to 63.69% for p0 (+1.91 pp) and from 35.61% to 37.93% for p1
(+2.32 pp; eight wins in nine architectures). For the corresponding p1
held-out evaluations, ID accuracy fell from 2.81% to 2.59% (-0.22 pp), while
OOD changed from 3.78% to 3.89% (+0.11 pp). For p0, ID was unchanged at 1.04%
and OOD fell from 2.89% to 1.78% (-1.11 pp).

The largest positive held-out aggregate was p1 ancestral ID at 15 calls
(1.33% to 1.93%, +0.59 pp; six wins, two ties, one loss), but it did not repeat
on OOD (1.11% to 1.00%) and absolute counts are small. Conversely, p1 adaptive
ID at eight calls fell by 0.59 pp across the grid, with Loopholing losing in
seven of nine architectures. The best single-run ID score was 4.67% for both
methods; the best OOD score was 7.00% for both methods. Thus no new best
checkpoint was established by this milestone.

Final training loss moved in opposite directions by endpoint. Loopholing
lowered p0 loss in eight of nine architectures, but raised p1 loss in eight of
nine. Fully-corrupted digit/EOS diagnostics were architecture-dependent and
did not show a stable self-conditioning advantage. Training took 1.07x--1.18x
the matched baseline time in this small-model regime.

Interpretation: the latent recurrence can increase train-set recovery, most
consistently for p1 adaptive sampling, but in this one-seed E1 grid it behaves
like extra fitting capacity rather than a generalization improvement. The
paired architecture grid is stronger evidence than choosing the best run, but
the 150/100-example held-out splits make sub-percentage changes count-noisy; a
claimed small gain would require additional seeds or a larger evaluation set.

Primary artifacts are `training-summary.tsv`, `sampling-summary.tsv`, and the
`analysis/` directory under the immutable run root. The aggregate figure is
`analysis/heldout-delta-vs-budget.svg`; exact paired and aggregate results are
in `analysis/paired-sampling-deltas.tsv` and
`analysis/aggregate-sampling-deltas.tsv`. Summary SHA-256 prefixes are
`c04c5226` (training), `9ad28245` (sampling), `97526d06` (paired), and
`5abbadca` (aggregate). No W&B upload was performed.

## 2026-08-07 — Direct recurrent and implicit forward-model comparison

### Question and hypothesis

This milestone asks whether the release-blog mechanisms are useful as direct
conditional solvers for E1, rather than as recurrent blocks inside a diffusion
denoiser. The evaluator supplies only the uncorrupted conditional prompt. Each
new model processes that prompt with bidirectional attention and returns normal
vocabulary logits; evaluator-owned `target_positions` select the answer logits.
There is no answer canvas, corruption, p0/p1 endpoint, diffusion sampler, or
answer extractor in these direct families. DLM and Loopholing DLM remain
separate comparator families.

The hypothesis was that shared recurrent computation, ACT, an equilibrium
solve, input recall with incremental-progress training, or Huginn-style random
depth could give better low-data fit/generalization or inference-depth scaling
than an untied feed-forward Transformer and the existing DLM/L-DLM models.

### Implementations and evidence contract

The isolated standalone source is
`submissions/recurrent_forward/submission.py`. All models share nonzero token
and position embeddings, pre-norm bidirectional Transformer blocks with
attention and MLP residual connections, a final RMSNorm, and an ordinary tied
vocabulary head. The implemented families are:

- untied feed-forward depth controls;
- a fixed shared-block loop with a parameter-free recurrence signal;
- Universal Transformer-style per-token ACT, including remainder weighting and
  a ponder penalty;
- a fixed-point DEQ with damped forward iteration and implicit-gradient
  backward iteration;
- Deep Thinking with input recall and the paper's full-depth plus sampled
  `n`-no-grad/`k`-grad incremental-progress objective;
- Huginn-style prelude, input-recall adapter, shared recurrent core, coda,
  random latent initialization, lognormal-Poisson training depth, and gradients
  through only the final recurrent steps.

ACT records both logical per-token updates and dense block calls. Because the
attention implementation is dense, token halting does not imply a proportional
wall-clock saving: the whole block continues until the final live token halts.
DEQ records forward NFE, residual, and convergence. Huginn evaluation uses one
fixed stochastic draw per split/budget. These are direct implementations of the
mechanisms, but not claims of bit-identical reproduction of any authors'
training recipe.

Stage A used E1 seed 17, 1,000 optimizer steps, batch 512, width 256, and four
learning rates (`3e-5`, `1e-4`, `3e-4`, `1e-3`). Direct recurrent models used a
two-block core and four train recurrences. Feed-forward controls used depth two
(parameter-matched) and depth eight (compute-matched). Standard/Loopholing
p0/p1 DLMs used depth two. Direct inference budgets were `1/2/4/8/16/32`;
DLM/L-DLM used adaptive and ancestral `1/2/4/8/15`. Every evaluation retained
strict train (512 examples), complete ID test (150), and complete OOD (100), as
well as loss, runtime, memory, and mechanism diagnostics.

The first Stage A job, `19592`, retained 28 successful direct runs but ended
FAILED after `00:02:15` because all 16 comparator invocations used the previous
notebook/`--loopholing` CLI while another local task had changed the shared
runner to standalone `--submission-file`. This is an orchestration failure, not
an experimental result. The immutable partial root is
`/fsx/mikolaj/runs/one-layer-deeper/direct-recurrence-stage-a-e1-20260806-235040`.
The root was not modified. The uniquely determined interface repair selected
the new `submissions/dlms` or `submissions/loopholing_dlms` source and reran only
the 16 missing comparators. Repair job `19593` completed 16/16 in `00:01:10` at
`/fsx/mikolaj/runs/one-layer-deeper/direct-recurrence-stage-a-comparators-e1-20260806-235607`.

Stage B used the Stage A accuracy-selected LR per family, one seed, and the same
1,000-step/batch-512 contract. It contained 141 cells: feed-forward widths
`128/256/512` by depths `1/2/4/8/16`; five recurrent families at widths
`128/256/512`, physical cores `1/2`, and train recurrence `2/4/8`; and four
DLM/L-DLM endpoint families at widths `128/256/512` by depths `2/4/8`. Job
`19594` completed 141/141 with no failures in `00:10:40`. No individual
training cell exceeded 60 seconds; the maximum was 48.29 seconds. Its immutable
root is
`/fsx/mikolaj/runs/one-layer-deeper/direct-recurrence-stage-b-e1-20260807-000053`.

### Results

The hypothesis is not supported as a general claim. The clearest useful result
is parameter-efficient train fit from simple shared recurrence, not a decisive
held-out improvement from the more elaborate mechanisms.

- The untied feed-forward control `128x4` (796,032 parameters) reached 100%
  train strict, 1.33% ID, and 8.00% OOD at its native four block calls: 4.67%
  mean held-out.
- Fixed loop `256`, two shared blocks, four recurrences (1,586,432 parameters)
  reached 100% train strict, 3.33% ID, and 7.00% OOD: 5.17% mean held-out. A
  400,000-parameter `128`, two-block, eight-recurrence model reached 99.41%
  train and 4.83% mean held-out. Weight sharing therefore preserves enough
  capacity to memorize E1 with fewer persistent parameters, but the apparent
  +0.50 pp held-out edge over the best fit-qualified feed-forward cell is only
  a few examples on one seed and is not a robust generalization claim.
- Deep Thinking `128`, two blocks, eight recurrences (432,896 parameters)
  reached 100% train, 2.67% ID, and 5.00% OOD: 3.83% mean held-out. Larger
  widths generally optimized worse within the same 1,000-step budget.
- Stage B's held-out-selected ACT LR (`1e-4`) reached at most 17.19% train;
  Huginn reached 30.66%; and DEQ reached 7.42%. Seven of 18 DEQ cells met the
  `1e-3` fixed-point tolerance by 32 inference iterations; the median residual
  was `1.14e-3`. Training caps of `2/4/8` were usually not converged, so this is
  an honest poor DEQ comparison point, not evidence that equilibrium models
  intrinsically fail the task. ACT also did not reliably learn to halt: at cap
  32, median token updates were 30.58, with halted fractions ranging 0--100%.
- The Stage A higher-LR ACT cell (`3e-4`) did reach 100% train, so Stage B's
  `1e-4` ACT architecture grid is an LR-selection miss rather than a capacity
  limit. Its selection was driven by noisy held-out counts.
- At 15 adaptive calls, Stage A LR `1e-3` reached train strict 81.25%/79.10%
  for DLM/L-DLM p0 and 95.31%/89.84% for DLM/L-DLM p1. Their corresponding
  mean held-out scores were 2.33%/1.67% and 2.33%/3.00%. Stage B selected
  `3e-5` for both L-DLM grids from held-out noise; consequently their scaling
  grids underfit and must not be read as the families' capacity frontier.

The held-out selection pathology is measurable. E1 train/test/OOD contain
72/51/9 distinct answer sequences, and the most frequent answer accounts for
3.83%/6.00%/17.00% of each split. Several nominal "best held-out" recurrent
cells had only 2--10% train accuracy while scoring 6--10% OOD, which is
frequency/shortcut level. Analysis therefore retains two tables: the literal
accuracy-selected result and a fit-prioritized result that requires at least
90% train recovery when available and otherwise labels the family's maximum
train cell unqualified. Feed-forward, fixed-loop, and Deep Thinking have
fit-qualified Stage B cells. ACT, DEQ, Huginn, and all four selected-LR
diffusion grids do not under that Stage B contract, although the Stage A
higher-LR p1 diffusion cells nearly or fully qualify.

Interpretation: on 600 E1 training examples, greater width is not automatically
useful at fixed optimizer steps. The most reliable direct solvers are the plain
untied Transformer and the fixed shared loop; both memorize, but neither
generalizes far beyond low-single-digit ID accuracy. Deep Thinking can also
memorize with a small recurrent model but pays for its two training branches.
ACT needs a fit-selected LR/ponder calibration, DEQ needs a converged training
solve, and Huginn needs depth/LR training calibration before their scaling
curves are fair. Loopholing again does not establish a gain over matched DLM.
These results are one seed with no uncertainty interval, and direct answer-token
CE/auxiliary objectives are numerically different from diffusion denoising
objectives; raw loss values must not be compared across those families.

### Artifacts

The Stage B `analysis/` directory retains normalized `run-summary.tsv` and
`evaluation-summary.tsv`, literal `stage-b-best-by-family.tsv`,
shortcut-resistant `stage-b-fit-prioritized-by-family.tsv`, and three SVGs:
`stage-a-lr-native.svg`, `stage-b-scaling.svg`, and
`stage-b-inference-saturation.svg`. Their SHA-256 prefixes are respectively
`1fbf04bc`, `59ee2248`, and `4807c318`; the fit-prioritized table prefix is
`9ddabac6`. The direct checkpoint directories retain configured standalone
submission snapshots. Run roots retain configs, launchers, worker and runner
snapshots, logs, final checkpoints, result JSONs, and summaries. No W&B upload
was performed.

## 2026-08-07 — Recurrent denoiser: connecting the fixed loop to diffusion

### Question and hypothesis

This milestone tests whether the best simple direct architecture mechanism—a
small Transformer core reused for several latent iterations—can be moved
inside the diffusion denoiser without changing the corrected generative
contract. The hypothesis was that a weight-tied inner loop would retain the
parameter-efficient fitting behavior of the direct fixed-loop model, and that
additional inner recurrence at inference might substitute for some outer
diffusion transitions. A secondary hypothesis was that Loopholing's latent
carry between outer transitions would complement the recurrent inner core.

### Implementation and evaluation contract

The new isolated submission is `submissions/recurrent_dlms/submission.py`.
It preserves the existing packed bidirectional sequence
`[condition, <ANS>, corrupted answer/EOS/PAD suffix]`, full generated-suffix
loss, p0 masked and p1 uniform corruption endpoints, adaptive and ancestral
samplers, and EOS/PAD-aware answer extraction. The only backbone change is a
group of `PHYSICAL_BLOCKS` DiT blocks reused `DENOISER_RECURRENCE` times per
denoiser call. Every inner iteration sees the same diffusion time and receives
the parameter-free sinusoidal recurrence signal used by the successful direct
fixed loop. Training and inference recurrence are separate knobs. Optional
Loopholing adds the detached pseudo-context training pass and carries the
previous denoiser latent between outer sampling transitions; it is orthogonal
to weight sharing.

The E1 pilot used width 256, two physical blocks, heads 8, batch 512, seed 17,
1,000 optimizer steps, cosine decay after 10 warmup steps, pad corruption rate
0.01, and full generated-canvas loss. The Cartesian grid was p0/p1 ×
standard/Loopholing × training inner recurrence `1/2/4` × LR
`3e-4/1e-3`, for 24 training cells. Standard and Loopholing models contained
2,098,724 and 2,099,236 persistent state elements respectively.

Every checkpoint was evaluated with adaptive and ancestral sampling on 512
train examples, the complete 150-example ID test split, and the complete
100-example OOD split. The prespecified `(inner recurrence × outer steps)`
pairs were `1×{1,2,4,8,15}`, `2×{1,2,4,8,15}`,
`4×{1,2,4,8}`, and `8×{1,2,4}`. Total denoiser backbone work is reported as
`2 × inner recurrence × outer steps` physical-block evaluations. Common random
seeds were retained across compute allocations within each split and sampler.
This produced 2,448 strict split evaluations.

Normal-priority Slurm job `19606` completed all 24 cells without failure in
`00:02:15`. The immutable run root is
`/fsx/mikolaj/runs/one-layer-deeper/recurrent-dlms-pilot-e1-20260807-004934`.
The source passed the competition submission lint and CPU objective/backward
checks for p0/p1, standard/Loopholing, both samplers, and inference recurrence
`1/2/4` before submission. The first postprocessing invocation contained a
field-name typo (`best_train_accuracy` versus the generated
`best_train_train_accuracy`); this affected no training or evaluation result
and was repaired before regenerating the analysis artifacts.

### Results

The hypothesis is supported only for optimization, not for held-out quality or
an inner/outer compute substitution.

- LR `1e-3` was decisive. Across the 12 high-LR cells, mean final supervised
  token accuracy was 94.94% and mean best strict train completion was 61.67%,
  versus 84.71% and 7.57% at LR `3e-4`. These token accuracies are measured on
  each final training step's sampled corruption, not on fully corrupted
  end-to-end generation; the separate fully corrupted first-pass diagnostic
  was only 53--77%, so high per-token accuracy and lower strict completion are
  consistent.
- The maximum-fit configurations were p0 standard train-R1 (75.98% strict
  train), p0 Loopholing train-R2 (75.00%), p1 standard train-R2 (80.47%), and
  p1 Loopholing train-R2 (82.23%). All used LR `1e-3`, adaptive sampling, and
  the inference recurrence matching the trained recurrence. The corresponding
  mean held-out rates were 1.00%, 0.83%, 2.67%, and 1.67%.
- The best fit-qualified held-out setting (requiring at least 50% strict train)
  was p1 Loopholing trained with R4 at LR `1e-3`, evaluated ancestrally with
  inner R4 and four outer steps: 66.21% train (339/512), 1.33% ID (2/150),
  5.00% OOD (5/100), and 3.17% equal-split held-out mean. This is slightly
  above the earlier non-recurrent p1 L-DLM's 3.00% one-seed mean, but below the
  direct fixed-loop model's 5.17%; the differences are only a few held-out
  examples and are not evidence of a generalization gain.
- More inner inference recurrence was not monotonically useful. The strongest
  strict-train result in every endpoint/mode used inference recurrence equal to
  the training recurrence. Increasing recurrence beyond that often collapsed
  accuracy, so the shared denoiser learned a depth-specific computation rather
  than a convergent refinement process.
- Inner work did not replace outer transitions at matched block compute. For
  example, the selected p1 standard train-R2 checkpoint reached 68.55% strict
  train with adaptive `2×8` (32 block evaluations), while adaptive `4×4` at the
  same 32 block evaluations reached 0.20%. This is partly structural:
  `_adaptive_update` changes only one generated canvas position per outer
  transition. One, two, or four outer calls therefore cannot finish the full
  suffix reliably, regardless of inner denoiser depth. Ancestral sampling
  updates the entire suffix each transition and consequently has nonzero
  low-step accuracy, but it still showed no reliable benefit from inference
  recurrence beyond the trained depth.
- Training cost rose as expected with recurrence: mean 1,000-step time was
  25.70 s at train-R1, 31.20 s at R2, and 41.26 s at R4. Weight sharing keeps
  persistent parameters almost constant but does not make repeated block
  evaluations free.

Interpretation: the direct fixed-loop mechanism can be connected cleanly to
the diffusion objective, and p1 recurrent denoisers fit E1 somewhat better
than the two-block one-pass denoiser. The result does not establish improved
held-out generalization. More importantly, the current recurrent core is not
an anytime denoiser: test-time inner-depth scaling does not work beyond the
depth seen during training, and outer sampler steps perform a different role
that inner computation cannot replace. A next design would need an explicit
convergence or random-depth training objective if anytime inner recurrence is
desired. Changing adaptive to update multiple positions under small outer
budgets is a separate sampler design decision and was not made in this
milestone.

### Artifacts

The immutable run retains the launch grid, sbatch and worker snapshots,
configured submission beside every checkpoint, per-run logs, all result JSONs,
and `training-summary.tsv`/`evaluation-summary.tsv`. The `analysis/` directory
contains exact `run-summary.tsv`, all `fit-qualified-settings.tsv`, selected
fit configurations and settings, plus `training-fit.svg` and
`inner-outer-saturation.svg`. SHA-256 prefixes are `263aaddf` for the training
summary, `8df3e28f` for the 2,448-row evaluation summary, `92a48f33` for the
fit-qualified table, `63e95703` for the training-fit figure, and `8080caeb`
for the saturation figure. The standalone submission source prefix is
`fb647dfe`. No W&B upload was performed.

## 2026-08-07 — Uniform-p1 DLMS and Loopholing DLMS sweep

### Question and hypothesis

This matched sweep asks whether the uniform-p1 endpoint changes 60-second E1
fitting, ID accuracy, OOD accuracy, or the value of Loopholing relative to the
completed masked-p0 DLMS sweep. The hypothesis is that the fully stochastic
answer canvas will change the optimization/sampling trade-off; Loopholing may
help iterative p1 sampling but may also reduce optimizer progress under the
fixed wall-time budget.

### Contract

Job `19667` was launched with run root
`/fsx/mikolaj/runs/one-layer-deeper/uniform-dlms-hparam-sweep-e1-20260807-020910`.
It covers the complete 288-cell Cartesian product of plain/Loopholing DLMS,
LR `1e-4/3e-4/1e-3/3e-3`, width `128/256/512`, depth `2/4/8`, and PAD loss
weight `0/0.1/0.3/1.0`; every cell uses seed 74, batch 256, and a 60-second
training budget. The endpoint is uniform p1 with time conditioning. Both
implementations are evaluated with their valid native ancestral and adaptive
samplers for ten transitions on the complete 600-example train, 150-example
ID/test, and 100-example OOD splits. The Slurm array runs eight one-GPU cells
per 8×H100 node with a cap of four nodes. W&B is online. The immutable run
directory snapshots the plan, launchers, sources, configs, checksums, logs,
checkpoints, result JSONs, summary tables, and SVG/PNG/TSV figures.

After 72 completed cells, the primary accuracy-figure layout was revised at
the user's request without changing training or evaluation: six sampler ×
split line-chart views now group panels by method then PAD weight, and use one
depth × width model-size line per learning-rate curve. The pre-revision
plotter is retained beside the revised analysis snapshot in the run root; the
revision note records both the scope and the fact that it affects only derived
figures.

### Results

Pending. No conclusion should be drawn until the sweep finishes; the figure
status labels distinguish pending and failed cells from observed zero accuracy.

## 2026-08-07 — DLMS learning-rate and model-size grid expansion

### Question and hypothesis

This milestone extends the completed masked-p0 and uniform-p1 DLMS sweeps to
test whether their apparent learning-rate and capacity patterns persist on a
dense rectangular grid. The hypothesis is that adding two rates below and
above the original range and widths below and above the original range will
expose stable fit boundaries, size-dependent optimal rates, and any consistent
plain-versus-Loopholing or p1-versus-p0 response rather than isolated one-seed
peaks.

### Contract

Array job `19722` and dependent merged-analysis job `19723` were submitted with
immutable run root
`/fsx/mikolaj/runs/one-layer-deeper/dlms-grid-expansion-e1-20260807-032456`.
The expansion reuses all 576 completed base cells and trains only 1,344 new
cells. The final 1,920-cell grid is p0/p1 × plain/Loopholing × LR
`1e-5/3e-5/1e-4/3e-4/1e-3/3e-3/1e-2/3e-2` × width
`64/128/256/512/1024` × depth `2/4/8` × PAD loss weight
`0/0.1/0.3/1`. Every new cell uses seed 74, batch 256, a 60-second training
budget, and ten-transition ancestral/adaptive evaluation on all 600 train,
150 ID/test, and 100 OOD examples. Eight one-GPU cells share each 8×H100 node;
the array concurrency cap is four nodes. W&B is online.

The dependent analysis merges raw result JSONs rather than copying displayed
summaries. It writes merged run, accuracy, trace, coverage, duplicate, and
figure-index TSVs. The planned 52-figure SVG/PNG pack contains shared-scale
learning-rate response curves, absolute-accuracy heatmaps, paired
Loopholing-minus-plain and p1-minus-p0 heatmaps, ID-selected parameter-scaling
frontiers, selected raw loss/token-accuracy dynamics, and fixed-wall-time
compute scaling. Every derived figure has an exact filtered TSV and states its
selection, pairing, scale, seed, and missingness contract.

### Results

The hypothesis is partially supported: the expansion exposes a clear
optimization boundary and a few reproducible-looking response regions, but it
does not reveal positive model-size scaling or a consistent Loopholing gain.
These are single-seed observations, not uncertainty-qualified estimates.

The array completed all 168 Slurm tasks. Of the 1,344 new cells, 1,307
produced complete train/evaluation records and 37 terminated on an explicit
non-finite-loss guard. Combined with the 576 base cells, the final evidence is
1,883 measured cells plus 37 observed numerical divergences: all 1,920 planned
cells are accounted for, with zero duplicate or unexplained missing cells.
Every divergent log ends in `FloatingPointError: non-finite training loss`;
there were no OOM or infrastructure failures. Divergence is concentrated at
the new upper boundary: 8 cells at LR `1e-2` and 29 at `3e-2`; 31 are p1 and
6 p0. It also concentrates in larger widths (17 at 1024 and 13 at 512) and
higher PAD weights (14 at 1.0 and 12 at 0.3). Failure steps range from 52 to
3,351, with median 1,382. Re-running unchanged cells would therefore not be a
meaningful recovery action.

- Both endpoints can memorize E1 under this budget. Seven of the eight
  endpoint × method × sampler groups contain a 100% strict-train cell; the
  remaining p1-Loopholing ancestral maximum is 99.67%. The corresponding ID
  scores of these train-maximized cells are only 0.67--2.00%, so fit alone does
  not predict held-out completion.
- Under the prespecified ID-only selection rule, the best p0 result is plain
  adaptive at depth 2, width 64, LR `3e-2`, PAD weight 0.3: 2.00% train
  (12/600), 6.00% ID (9/150), and 7.00% OOD (7/100). Its weak train score makes
  the ID maximum compatible with small-split selection noise rather than a
  learned generalization result.
- The best p1 result is Loopholing adaptive at depth 2, width 128, LR `3e-3`,
  PAD weight 0: 92.33% train (554/600), 13.33% ID (20/150), and 5.00% OOD
  (5/100). Plain p1 adaptive at the same width/depth with LR `3e-3` and PAD
  weight 0.3 reaches 99.83% train (599/600), 12.67% ID (19/150), and 7.00% OOD
  (7/100). Thus p1 supplies the strongest simultaneous fit/ID pockets, but its
  OOD result remains single-digit and the one-example ID difference between
  methods is not evidence for Loopholing.
- Paired comparisons confirm that point. Across the complete comparable grid,
  Loopholing changes held-out mean accuracy by only -0.051 to +0.161
  percentage points depending on endpoint/sampler/split, with median zero in
  every held-out comparison. Its mean strict-train delta is negative in all
  four endpoint/sampler views (-1.36 to -2.23 points). P1-minus-p0 held-out
  means range from approximately zero to +0.64 points, also with median zero;
  p1's advantage is concentrated in selected response pockets rather than
  spread across the grid.
- ID-selected accuracy does not increase with parameter count. All eight
  endpoint × method × sampler frontiers have negative descriptive correlation
  between log model-state size and ID accuracy (-0.20 to -0.66), and the best
  p1 cells use width 128 rather than the new 1024-width boundary. Under a fixed
  60-second budget, larger/deeper architectures also receive fewer optimizer
  steps, so this rules out a positive fixed-wall-time scaling trend; it does
  not isolate capacity from optimization compute.
- PAD weight 0.3 is selected most often by the per-architecture ID frontier
  (43/120 selections), followed by 1.0 (32), 0.1 (24), and 0 (21). This is a
  weak one-seed preference, not a settled optimum. The raw loss traces also
  show why loss values cannot be compared naively across PAD weights: the
  ID-best ancestral p1-Loopholing run uses PAD weight 0 and falls from loss
  0.520 to 0.00884 while its sampled-corruption supervised-token accuracy ends
  at only 43.71%. The ID-best ancestral plain p1 run uses PAD weight 0.3 and
  falls from 0.643 to 0.00616 while token accuracy rises to 99.91%. P0 selected
  losses fall smoothly to 0.0747 (plain) and 0.0677 (Loopholing), ending at
  33.05% and 62.28% sampled-corruption token accuracy respectively. These
  token metrics are training diagnostics, distinct from strict full-completion
  accuracy.

Interpretation: the expanded rates and widths successfully identify the
usable optimizer region. The productive p1 neighborhood is around depth 2,
width 128--512, LR `1e-3`--`3e-3`, and moderate PAD supervision; LR `1e-2`
and especially `3e-2` become unsafe as width/PAD supervision increase. The
data do not support scaling width/depth further under the same 60-second
budget, nor do they support Loopholing as a general improvement. A follow-up
should spend seeds around the compact p1 neighborhood and keep ID-based model
selection fixed before evaluating OOD; no OOD value was used for selection in
this milestone.

The original dependent postprocess job `19723` generated all 52 partial
figures but exited nonzero because its strict completion check treated the 37
guarded divergences as unexplained missing cells. After the user approved
treating them as experimental outcomes, the derived analysis was regenerated
without changing any training/evaluation record. Absolute heatmaps now use a
pale-red crossed cell for divergence, paired heatmaps cross cells where either
side diverged, and LR-response panels count divergences outside the accuracy
axis so they cannot be read as zero accuracy. The final
`analysis-summary.json` status is `complete_with_divergences`.

### Artifacts

The run-root `analysis/` directory contains 52 matched SVG/PNG figures and an
exact TSV for every figure, plus merged run/accuracy/trace tables,
`grid-coverage.tsv`, `divergence-cells.tsv`, `duplicate-cells.tsv`, and the
figure index. The main overview is `id-selected-scaling-frontier.*`; the
absolute and paired landscapes are the `accuracy-heatmap-*`,
`loopholing-minus-plain-*`, and `p1-minus-p0-*` families; loss, token accuracy,
and throughput retain their own exact tables. SHA-256 prefixes are `4f2a0d11`
for the analysis summary, `e1a16104` for the divergence table, `1bf5a3d8` for
the selected-frontier TSV, `bbd5bc4d` for its SVG, `5347490c` for the p1
ancestral ID heatmap, and `b7b662ff` for the corresponding
Loopholing-minus-plain view. The divergence-aware plotter prefix is
`345b5479`.

## 2026-08-07 — Time-budgeted direct fixed-loop recurrence on E1–E5 and M1–M5

### Question and hypothesis

This campaign isolates the simplest successful direct recurrent family from
the preceding E1 architecture comparison: an uncorrupted conditional prompt,
bidirectional attention, a fixed number of applications of a shared
Transformer core, and direct answer-token cross-entropy. There is no diffusion
canvas, corruption process, time conditioning, denoising sampler, or answer
extractor in this family. Training and inference use the same direct fixed-loop
forward model, while inference recurrence is varied only to measure depth
saturation.

The hypothesis was that a broader architecture/LR search under each task's
official wall-clock allowance, followed by batch/schedule refinement, would
identify compact recurrent models that both fit the small public training sets
and transfer more reliably than the earlier one-seed E1 pilots. A secondary
hypothesis was that extra applications of the learned shared core at inference
could improve strict accuracy beyond the recurrence used during training.

### Contract and staged selection

- Tasks were all ten public trainable problems, E1–E5 and M1–M5. Easy cells
  trained for 60 seconds and Medium cells for 600 seconds. W&B was disabled;
  configs, immutable source snapshots, logs, checkpoints, result JSONs,
  summaries, exact-value tables, and figures remain in the run roots.
- Stage A was the complete 300-cell product of ten tasks, ten architecture
  profiles, and LRs `1e-4/3e-4/1e-3`, with batch 512 and cosine decay after a
  2% warmup. Profiles covered width `128/256/512`, one/two/four physical shared
  blocks, train recurrence `1/2/4/8`, and the two relevant 256-wide head-count
  choices. Checkpoints at 25/50/75/100% of the time budget were screened on
  512 train, 512 ID-test, and 512 OOD examples where the split was that large.
- Stage B retained two fit-qualified Stage A bases per task and crossed them
  with batch `128/512/1024` and three schedules: constant with no warmup,
  cosine with no warmup, and cosine with 5% warmup. That batch/schedule product
  produced 180 new training conditions. The Stage A
  2%-warmup references remained eligible, allowing schedule/batch selection
  without discarding the Stage A baseline.
- Stage C selected one fit-qualified finalist per task, retrained it with seeds
  `17/31/53`, saved all four time checkpoints, evaluated the complete train,
  ID-test, and OOD splits, and evaluated inference recurrence
  `1/2/4/8/16/32`. It contains 30 training runs and 720 seed-level
  checkpoint/recurrence evaluations. The fit-qualified threshold for each task
  was 80% of its best three-seed mean train accuracy (with a 1% absolute
  floor), preventing frequency-level underfit checkpoints from being promoted
  as generalization wins.

There were two orchestration exceptions, neither silently discarded. The
first Stage A launcher, job `19634`, failed before creating an experiment cell
because its shell table parser used `index` as an awk variable. The immutable
non-evidence root is
`/fsx/mikolaj/runs/one-layer-deeper/direct-fixed-loop-stage-a-all-tasks-20260807-012950`.
The corrected job `19646` completed and audited all 300 cells at
`/fsx/mikolaj/runs/one-layer-deeper/direct-fixed-loop-stage-a-all-tasks-20260807-013302`.
In Stage B, E1 has only 600 training examples, so the official
without-replacement loader with `drop_last=True` could not produce a
batch-1024 update. Job `19711` preserved those six failures and completed the
other 174 cells. After explicit user selection of sampling with replacement,
repair job `19721` reran exactly those six E1/batch-1024 cells with true
1024-example replacement batches. The combined Stage B screen contains exactly
180 runs and 720 checkpoint rows; each row records whether training used
without-replacement or with-replacement sampling.

### Results

The primary confirmatory view is the final checkpoint evaluated at the same
recurrence used during training. Values below are three-seed means; held-out is
the equal-weight mean of strict ID-test and OOD accuracy, and `±` is the sample
standard deviation across seeds rather than SEM.

| task | train recurrence | full train | ID-test | OOD | held-out |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 2 | 100.000% | 2.889% | 4.000% | 3.444 ± 0.977% |
| E2 | 4 | 99.931% | 0.764% | 1.444% | 1.104 ± 0.423% |
| E3 | 4 | 99.771% | 0.583% | 0.583% | 0.583 ± 0.036% |
| E4 | 1 | 99.896% | 0.208% | 0.417% | 0.312 ± 0.091% |
| E5 | 2 | 93.215% | 0.472% | 0.333% | 0.403 ± 0.127% |
| M1 | 1 | 87.954% | 0.033% | 0.133% | 0.083 ± 0.060% |
| M2 | 1 | 95.065% | 0.063% | 0.147% | 0.105 ± 0.016% |
| M3 | 2 | 100.000% | 0.208% | 0.167% | 0.188 ± 0.077% |
| M4 | 1 | 99.891% | 0.041% | 0.037% | 0.039 ± 0.020% |
| M5 | 1 | 99.886% | 0.115% | 0.056% | 0.085 ± 0.026% |

The main hypothesis is rejected. The direct shared-loop model can memorize or
nearly memorize every public training split within the official budget, but
this does not turn into rule-level held-out generalization. The gap is already
large on E1 and becomes extreme on Medium: M3 is 100% on train and 0.188% on
held-out, while M4/M5 are approximately 99.9% on train and below 0.1% on
held-out. This rules out insufficient train fit as the main explanation for
the Medium failure of this family.

The inference-depth hypothesis is also rejected. Among settings that preserve
at least 80% of each task's best train fit, native recurrence is optimal for
E1, E2, E3, E5, M2, M4, and M5; E4 and M1 prefer an earlier checkpoint but
still use native recurrence. The only meaningful fit-qualified exception is
M3: the half-time checkpoint improves from train recurrence two to inference
recurrence four, reaching 0.300% held-out at 92.53% train. More recurrence does
not continue that trend. Several literal high-recurrence maxima—for example
E1 at recurrence 16 and E3 at recurrence 32—occur only after train accuracy
collapses to roughly 1–2%; these are answer-frequency/shortcut equilibria, not
better reasoning, and are intentionally excluded from the promoted result.

Stage A/B sampled screens were materially optimistic. The selected E1 cell was
5.50% held-out in its selection screen but 3.44% after full-split three-seed
retraining. Similar small-count selection noise changed several apparent
checkpoint and schedule winners. The E1 replacement-sampled batch-1024 repair
never won selection; its best fit-qualified screen result was 3.33% held-out,
so the loader repair restored grid completeness without creating an advantage.

Relative to the preceding one-seed E1 comparison, the earlier fixed-loop pilot
reported 5.17% held-out and its best feed-forward control 4.67%; the new 3.44%
three-seed fixed-loop estimate shows that the apparent one-seed edge was not
stable. Relative to the corrected diffusion architecture grid, direct E1 is
below the selected masked-p0 4.94% and uniform-p1 4.00% estimates, while direct
E3 at 0.58% lies between masked-p0 0.50% and uniform-p1 0.81%. Those diffusion
numbers were themselves selected over large grids, so this is orientation, not
a paired significance claim. The robust cross-family conclusion is narrower:
both direct recurrence and diffusion can obtain high training fit, and neither
currently demonstrates strong modular generalization.

No hidden or online-evaluation labels entered training. However, Stage A/B
selected hyperparameters and checkpoints using the public ID-test/OOD splits,
and Stage C evaluates those same public splits with fresh training seeds.
Consequently the reported public held-out numbers are selection-biased and are
not an independent test estimate. They are appropriate for diagnosing this
research campaign, not for claiming a final unbiased competition score.

### Artifacts

- Stage A root:
  `/fsx/mikolaj/runs/one-layer-deeper/direct-fixed-loop-stage-a-all-tasks-20260807-013302`
  (`300/300` audit-valid runs, 1,200 checkpoint rows).
- Stage B main root:
  `/fsx/mikolaj/runs/one-layer-deeper/direct-fixed-loop-stage-b-all-tasks-20260807-030112`;
  replacement repair root:
  `/fsx/mikolaj/runs/one-layer-deeper/direct-fixed-loop-stage-b-e1-replacement-repair-20260807-031120`.
  The combined 180-run screen SHA-256 is
  `c49fa175c9736831ebcc109ad1039e10d5aeeeb3b78d33786888b868918b4148`.
- Stage C root:
  `/fsx/mikolaj/runs/one-layer-deeper/direct-fixed-loop-stage-c-all-tasks-20260807-040837`
  (`30/30` audit-valid runs). Its `analysis/` directory contains all 720 raw
  seed rows, 240 three-seed aggregate rows, exact final/native and setting
  leader tables, and shared-axis full-train and held-out recurrence-saturation
  SVGs. SHA-256 prefixes are `3e97707f` for `seed-results.tsv`, `3107147e` for
  `aggregate-results.tsv`, `0fd976c7` for `final-native-recurrence.tsv`,
  `2262578a` for `task-setting-leaders.tsv`, `5761dc7c` for the train figure,
  and `f2a0f382` for the held-out figure.

Conclusion: plain fixed-loop recurrence is an efficient memorizer but is not a
solution to the competition's low-data generalization problem. The campaign
does not justify a Hard submission from this family, and inference recurrence
scaling cannot rescue a model that has learned a shortcut rather than the
underlying rule.

## 2026-08-07 — Hosted Hard attempt: corrected uniform p1

### Candidate and hypothesis

The direct fixed-loop campaign was rejected for Hard because its near-perfect
training fit did not transfer. Among the three corrected diffusion candidates
evaluated on M1–M5, uniform p1 `12x512` had the highest three-seed/task-average
official exact score (`0.2068%`), ahead of the E3-tuned masked-p0 candidate
(`0.1874%`) and E1-tuned masked-p0 candidate (`0.1169%`). It also led the E3
Easy comparison at `0.812%` held-out. No candidate certified even T=1 on a
public Medium seen-N or OOD-N ladder, so the prior remains that a meaningful
Hard score is unlikely; the attempt tests whether uniform p1's small relative
advantage transfers to the hidden family.

The public transfer code used task-specific answer canvases. Hard hides its
required answer length, so after explicit user confirmation the submitted file
uses the largest public-tested allowance: the M4 nine-token canvas. It retains
the exact evaluated immediate-suffix contract rather than introducing the
later, unpaired `<ANS>` construction change.

### Submitted contract

- Uniform-p1 constant-pi GIDD with adaptive greedy sampling.
- Twelve blocks, width 512, eight heads; 42.75M model-state elements in the
  matched public runs.
- Batch 512, LR `4.641589e-4`, constant schedule, zero warmup, WD `0.03`, full
  answer/EOS/PAD canvas loss, and explicit diffusion-time conditioning.
- Exact source:
  `/fsx/mikolaj/runs/one-layer-deeper/current-contract-medium-transfer-20260806-164043/submissions/p1-shared-best-m4-seed17/submission.py`
  (23,350 bytes; SHA-256
  `41f54c73c2fc188249a10f5152457e9a40f867cbab706ae6c37b9a509d11b77b`).
- Local validation passed immediately before upload. The authenticated account
  had no active job.

Hosted submission `0d825274-bf6a-4cfb-b4de-38b5c09074f4` was accepted for
Hard dataset `h1` and entered `queued` state. This consumed the one UTC-day
Hard attempt, leaving zero attempts for the day. Submission status URL:
`https://onelayerdeeper.ai/submissions/0d825274-bf6a-4cfb-b4de-38b5c09074f4`.

### Result

The hosted run failed before training. It started at `05:47:14.099622 UTC` and
finished at `05:47:18.460057 UTC` after 4.36 seconds with generic service code
`EVALUATION_FAILED`, no result, and no structured metric. The exact uploaded
file passed the local static source validator but could not import against the
official API: it supplied the locally added
`Submission(gradient_accumulation_steps=1)` argument, while the official
`Submission` dataclass has no such field. Replaying that constructor against
the official API deterministically raises `TypeError: Submission.__init__()
got an unexpected keyword argument 'gradient_accumulation_steps'`. Thus this
attempt did not test the model, optimizer, hidden data, canvas allowance, or
the stated transfer hypothesis.

There is a second contract incompatibility after removing that argument. The
original adapter returns dummy training logits and invokes the denoiser from
`token_training_loss` after labels become available. The current official
rules prohibit loss functions from initiating nested model calls. A subsequent
official-contract experiment must therefore change the training objective,
not merely remove the unsupported constructor field.

## 2026-08-07 — Official-contract endpoint-only uniform-p1 rerun

### Question and hypothesis

This rerun asks whether the closest uniform-p1 objective expressible through
the exact official model-then-loss boundary can execute and learn on public M4.
The evaluator invokes `model(prompt)` before providing labels to
`token_training_loss`, so arbitrary-time target-dependent p1 corruption is not
available without a forbidden nested model call. At the p1 endpoint, however,
the noisy canvas is uniform and independent of the clean answer. The model can
therefore draw and denoise that canvas during its one official forward, return
the already-computed internal logits through `auxiliary`, and leave the loss to
construct only clean answer/EOS/PAD targets.

The primary hypothesis is operational: this endpoint-only formulation should
import, train, and evaluate under the unmodified official evaluator. The
learning hypothesis is deliberately weak because `t=0.9999` leaves only a tiny
clean component in the constant-pi bridge; it may learn substantially less
than the prior arbitrary-time target-corruption p1 candidate.

### Exact contract

- Official evaluator commit
  `e32c2f985f8ed4107c96d00271448777954ecc0c`, copied without runner or API
  modifications.
- Unchanged official M4 manifest and official seed 74: 600 training seconds,
  300 evaluation seconds, bf16 AMP, batch 512 by submission, evaluation batch
  256, and the public M4 data.
- Uniform-p1 endpoint training at `t=1-1e-4`: one model forward samples a full
  uniform answer/EOS/PAD canvas and computes internal denoiser logits. The
  custom loss performs no model call and uses those logits for full-canvas
  constant-pi loss. Adaptive p1 inference is unchanged.
- Candidate architecture and optimization remain 12 blocks, width 512, eight
  heads, LR `4.641589e-4`, constant schedule, no warmup, and WD `0.03`.
- No local-only `Submission` fields, gradient accumulation, W&B upload, or
  checkpoint-saving evaluator extension.

The exact official loader accepted the snapshotted submission. A two-example
CPU preflight through model forward, token loss, and backward produced finite
loss `1.3666933e-7`, 130 finite gradient tensors, and 1,729,548 nonzero gradient
elements. The small loss magnitude is expected from the endpoint construction
and is part of the learning hypothesis, not evidence of successful training.

### Artifacts and status

Run root:
`/fsx/mikolaj/runs/one-layer-deeper/official-contract-endpoint-p1-m4-20260807-075736`.
It contains the pinned upstream Git checkout, official manifest, exact
submission, canonical/snapshotted Slurm launchers, config and hypothesis,
checksums, and will retain the complete evaluator log and result. Canonical
launchers live under `/admin/home/mikolaj/scripts/one-layer-deeper/`.

Normal-priority Slurm job `19909` was submitted on one 8×H100 node with one GPU
made visible to the exact official evaluator. Initial state was `RUNNING` on
`ip-10-53-81-128`.

### Result and Hard decision

Job `19909` completed successfully with exit code zero in 10:47. The exact
official runner completed 13,160 optimizer steps in 600.003 seconds; model
state was 42,749,748 elements and post-step-one optimizer state was 85,499,562
elements. This validates the operational hypothesis: the endpoint-only source
imports, trains, and evaluates under the unmodified official contract.

The learning hypothesis resolved at its pessimistic extreme. Final train
objective was `6.7327115e-8`, while the evaluator-reported training exact
accuracy remained zero throughout. M4 test and OOD each scored exactly 0/9,000
(`0.0000%`) with losses `2.83321355` and `2.83321354`. Every seen-N and OOD-N
depth rung from T=1 through 64 scored 0/768, so neither profile certified T=1.
The endpoint bridge provides finite gradients but no useful learning signal at
this `t=0.9999` configuration. It must not be promoted to Hard on performance.

The authenticated hosted history also shows the failed Hard run from earlier
on 2026-08-07. Since Hard permits one accepted attempt per UTC day and failed
accepted evaluations count, no additional Hard upload is available before the
next UTC reset. Even after reset the current endpoint-only candidate is source-
compatible but not submission-worthy; passing the runtime contract and
learning the task are separate gates.

## 2026-08-07 — Loopholing p1 parameter scaling on E2–E5 and M1–M5

### Question and hypothesis

The E1 Loopholing winner was a uniform-p1, depth-2, width-128 model with two
heads, LR `3e-3`, PAD loss weight `0`, batch 256, seed 74, and adaptive
sampling. Its 681K parameters may be insufficient for the harder tasks. This
milestone varies only width (`64/128/256/512`, approximately
267K/681K/2.10M/7.29M parameters) while retaining the selected optimization
and model family. The hypothesis is that systematic train-fit or held-out gains
at 2.10M and 7.29M would identify capacity as a bottleneck; a flat or declining
curve would reject parameter count as the primary limitation under the fixed
time and LR contract. Width 64 tests whether 681K was already more capacity
than required.

### Contract and leakage boundary

- Train fresh models on E2–E5 for 60 seconds and M1–M5 for 600 seconds, using
  only the corresponding training split. Evaluate the complete train, public
  ID/test, and public OOD splits after training. No held-out label enters the
  optimizer, corruption process, checkpoint selection, or configuration
  selection for this milestone.
- Use Loopholing DLMS with the uniform-p1 endpoint, depth 2, LR `3e-3`, PAD
  loss weight `0`, batch 256, seed 74, and both adaptive and native ancestral
  evaluation. The E1-selected adaptive sampler is primary.
- Task-specific canvases E2–M5 are `5/6/6/6/7/7/7/9/7`. They cover the maximum
  answer, internal EOS, and at least one terminal PAD. Sampling budgets are
  `10/11/12/11/12/14/13/21/15`, equal to each task's maximum generated suffix
  length and therefore permit one adaptive token update per denoiser call.
- This is a one-seed fixed-LR capacity diagnostic, not an uncertainty estimate
  or a per-size optimization sweep. Public ID/OOD are reported diagnostic
  splits and remain selection-biased at the campaign level.
- Four 8×H100 nodes run concurrently, one width per node and at most eight
  one-GPU task cells per node. W&B replay happens after each timed training
  section, so logging is excluded from the official training budget.

### Artifacts

Planned immutable run root:
`/fsx/mikolaj/runs/one-layer-deeper/loopholing-p1-task-scaling-e2-m5-20260807-050344`.
It will contain source and manifest snapshots, per-cell configs, checksums,
Slurm and worker logs, checkpoints, result JSONs, W&B metadata, exact-value
TSVs, and SVG/PNG scaling figures. The reusable launcher is
`/admin/home/mikolaj/scripts/one-layer-deeper/submit-loopholing-p1-task-scaling.sh`.

### Result note

Jobs `19898_[0-3]` completed all four width shards in 12:10–12:26 with exit
code zero; dependent postprocessor `19899` completed in three seconds. All
`36/36` training/evaluation cells and all `36/36` online W&B replays have zero
exit status. No OOM, non-finite loss, traceback, missing result, or partial
split occurred.

The capacity hypothesis is rejected under the fixed E1-selected optimization
contract. Adaptive macro-average strict accuracies across the nine harder
tasks were:

| width | parameters | full train | ID/test | OOD |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 266,996 | 0.1900% | 0.1596% | 0.2964% |
| 128 | 681,140 | 0.2008% | 0.2267% | 0.1665% |
| 256 | 2,099,252 | 1.2109% | 0.2910% | 0.3718% |
| 512 | 7,294,772 | 0.3234% | 0.0713% | 0.1751% |

The apparent width-256 macro gain is almost entirely E2: its adaptive full
train accuracy changes from 0.68% at width 128 to 9.58% at width 256, then
falls to 1.72% at width 512. Its ID/OOD values follow the same non-monotone
pattern (`1.04/0.67%`, `2.08/2.33%`, `0.21/0.67%`). Every other task remains
below 0.52% full-train accuracy at every size. Thus the 30.6× increase from
267K to 7.29M parameters neither restores fit nor yields a monotone held-out
gain. Width 512 is worse than width 128 on both adaptive macro ID and OOD.

Native ancestral sampling is not a rescue: its width-64/128/256/512 macro
train accuracies are `0.0556/0.0980/0.3453/0.1273%`, macro ID
`0.0636/0.1852/0.1427/0.1480%`, and macro OOD
`0.0948/0.1609/0.0946/0.1265%`. M2 adaptive OOD rises from 0.54% to 0.74%
across width despite only 0.45–0.51% train accuracy; this isolated split effect
is not evidence of learned task fit. The optimizer-step counts are comparable
within each official time tier, and final objectives are not monotonically
improved by size.

The result is narrower than proving capacity irrelevant: LR `3e-3` was selected
on E1 and deliberately held fixed. A size- or task-specific optimization sweep
would be required before excluding capacity under a retuned regime. What this
milestone does establish is that simply scaling the E1 winner from 681K through
7.29M parameters does not make it fit the harder tasks.

Artifacts are complete at the planned run root. SHA-256 prefixes are `e908ec75`
for `run-summary.tsv`, `fbef8f23` for `accuracy-summary.tsv`, `0d52d679` for
`training-trace.tsv`, `ee745935` for the exact figure-data TSV, `88cae638` for
the reviewed adaptive scaling SVG, `6c935ef7` for the two-sampler heatmaps,
and `bb671fb3` for the optimization diagnostic. The visualization review moved
the legend away from the title, retained shared comparison scales, explicitly
labels the one-seed design, and keeps exact percentages in the heatmap/TSV.
