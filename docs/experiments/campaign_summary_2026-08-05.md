# One Layer Deeper diffusion campaign summary — 2026-08-05

This is the decision-oriented handoff for the 38 journal milestones run on
2026-08-05. The experiment journal remains the source of truth for hypotheses,
run contracts, Slurm identifiers, raw means, seed-paired effects, and immutable
artifact roots. Every recommendation below uses four independent training
seeds unless explicitly labeled as search evidence.

![Key replicated results](figures/campaign_key_results_2026-08-05.svg)

The plotted values and seed SEMs are also retained in
`figures/campaign_key_results_2026-08-05.tsv`.

The exact paired resource contrasts behind the data-versus-time conclusion are
retained in `data_vs_time_contrast_2026-08-05.{json,tsv}`.

![Length-resampling reuse audit](figures/length_resampling_reuse_2026-08-05.svg)

The second figure separates aggregate, non-reuse, and cyclic-reuse effects;
its exact values are in `figures/length_resampling_reuse_2026-08-05.tsv`.

## Bottom line

1. E1 is limited primarily by unique training support and generalization, not
   by optimizer time. Increasing unique E1 prompts from 75 to 600 improves p1
   held-out strict from 1.34% to 3.20% and p0 from 0.88% to 2.29% at matched
   physical size. Extending E1 training from 60 to 900 seconds drives both
   endpoints to about 99% train strict without improving held-out strict.
2. The conservative E1 p1 recipe is uniform constant-pi diffusion with
   time-conditioned AdaLN, 4 blocks x 128 width x 2 heads, batch 512, constant
   LR `1.291550e-3`, no warmup, WD 0.03, loss floor 0.1, four-token canvas, and
   four adaptive calls. It is more stable across seeds than search-selected p1
   large models. Four calls is the robust sampler default; extra revisions are
   checkpoint-specific rather than a universal improvement.
3. The conservative E1 p0 recipe is masked diffusion with time-conditioned
   AdaLN, 2 blocks x 256 width x 4 heads, batch 64, constant LR
   `1.291550e-3`, no warmup, WD 0.03, loss floor 0.1, and a four-token canvas.
   Fixed-step evidence favors roughly 1,600 updates, but that point is outside
   the competition wall-clock contract. Larger p0 width is harmful; WD 0.3 is
   a stability option, not a replicated accuracy win.
4. Two identical-contract 60-second waves give the final eight-seed endpoint
   reference. Aggregate means are unresolved: p0 is 2.917% +/- 0.673 pp, p1
   2.836% +/- 0.207 pp, and paired p1-minus-p0 is
   `-0.081 +/- 0.749` points. P1 is the robust single-seed default. P0 has a
   replicated ID-test advantage (`+1.208 +/- 0.469` points over p1) and is the
   ID-oriented alternative when multiple training seeds are acceptable.
5. Adding 1,800 leakage-filtered E2 prompts gives p1 its clearest clean-content
   gain at early stopping. At matched 60-second compute it improves E1
   non-reuse test/OOD by `+1.158 +/- 0.426` and `+2.106 +/- 0.409` points.
   This is a scientific diagnostic, not a competition-compatible recipe.
   Fixed-step refinement resolves LR `4.641589e-4` and about 800--1,000 updates
   as the clean knee; longer training memorizes and removes the gain.
6. Harder-task transfer remains unsolved. Correct-canvas direct transfer stays
   below 0.7% strict on E2/E3/E5/M1. The new 32-run M2--M5 screen confirms the
   same result: M3 XL reaches 31.78% train strict but only 0.0026% test strict;
   M2 and M4 show no paired capacity gain. M5 XL has a small seed-consistent
   non-reuse test gain (`+0.0179 +/- 0.0055` pp) but regresses non-reuse OOD
   (`-0.0066 +/- 0.0022` pp), and every cell remains below its constant-answer
   baseline. Official M1 p1 scores near 2%--4% are overwhelmingly cyclic label
   retrieval: the x-disjoint test remains below a 0.267% constant-answer
   baseline. More capacity, smaller LR, smaller batch, or 6x competition
   training time does not establish modular-squaring generalization.
7. The final endpoint difference is mostly an output-length prior. P0 is
   nearly always the correct length on three-digit answers but almost never on
   shorter answers; p1 trades some three-digit accuracy for shorter outputs.
   Mild p1 answer-length tempering has a blocked eight-seed aggregate gain of
   `+0.667 +/- 0.277` points, but clean test/OOD changes are
   `-0.109 +/- 0.541` and `-0.153 +/- 0.241`. The gain is cyclic retrieval on
   the 7-test/8-OOD same-input subsets, not arithmetic generalization. A final
   cycle-aware control prevents those rows from being oversampled. It changes
   clean ID/OOD by only `+1.180 +/- 0.951` and `+0.170 +/- 0.290` points, while
   aggregate OOD changes by `-1.063 +/- 1.999`; this is not a resolved broad
   gain. Keep the natural training distribution and four adaptive calls as the
   scientific default, and close the length-resampling branch.

## Measurement rules that must remain in future work

- Rank generation with strict EOS-aware exact accuracy, not the original
  right-aligned field metric. The old adapter could accept a correct suffix
  with an extra generated token; proper replay preserves raw canvases and
  decoded predictions and rejects those cases.
- For p1, use fixed paired sampler seeds and average multiple draws. A single
  post-training RNG trajectory is not a stable checkpoint comparison.
- Keep proper GIDD loss as an optimization diagnostic, not the sole selection
  metric. Across several replicated waves it improves while strict exact
  regresses, and it becomes very poor during high-fit memorization.
- Always decompose test/OOD exact accuracy by finite-group label reuse for
  repeated-squaring tasks. M1's official surface is dominated by this subset;
  E1's smaller 7-test/8-OOD subsets can still distort aggregate trends.
- Report accuracy, length exact, and edit accuracy by target length. Aggregate
  exact can move through a learned EOS/length prior while conditional digit
  quality is unchanged. Treat answer-aware unions and any-draw oracles only as
  upper bounds; plurality voting over eight p1 draws regresses ID accuracy.
- Block variants by training seed and node for wall-clock experiments. A
  variant-grouped array confounded node throughput with optimizer steps and is
  retained only as failed/exploratory provenance.
- Canvas length is maximum public answer digits plus internal EOS. It never
  includes conditioning tokens. The E1/E2 adapter uses four positions;
  E3/E5 require five and M1 six.

## Important invalidated diagnostic

The final E3/E5 support-source mixture used the E1 four-position adapter even
though 7.4%--10.5% of its physical train rows had four-digit labels. The custom
loss silently copied only three digits and wrote EOS over position four. Those
results correctly demonstrate that the current E1 adapter is incompatible
with E3/E5 mixed training, but they do not prove semantic negative transfer.
A valid redesign must explicitly choose between a five-position train canvas
with four- or five-position E1 inference, or an input-defined three-digit
source subset. No such design decision was made in this campaign.

## Selected immutable artifacts

| question | training root | proper-evaluation root |
| --- | --- | --- |
| replicated E1 p0/p1 screen | `e1-replicated-screen-seed-blocked-20260805` | `e1-replicated-eval-20260805-064223` |
| E1 longer training | `e1-training-time-scaling-20260805-064601` | `e1-training-time-eval-20260805-0702` |
| E1 unique-data curve | `e1-data-size-scaling-balanced-20260805-0708` | `e1-data-size-eval-balanced-20260805-0708` |
| correct-canvas harder-task transfer | `transfer-task-screen-20260805-0711` | `transfer-task-eval-20260805-0720` |
| p0 fixed-step WD replication | `e1-p0-fixed-step-weight-decay-20260805-1118` | `e1-p0-fixed-step-weight-decay-eval-20260805-1120` |
| p0 fixed-step architecture | `e1-p0-fixed-step-architecture-20260805-121212` | `e1-p0-fixed-step-architecture-eval-20260805-1215` |
| final E1 60-second p0/p1 reference | `e1-final-competition-validation-20260805-125624` | `e1-final-competition-validation-eval-20260805-125902` |
| final E1 fresh-seed confirmation | `e1-final-competition-confirmation-20260805-130132` | `e1-final-competition-confirmation-eval-20260805-130304` |
| E1 answer-length response curve | `e1-length-resampling-20260805-1323` | `e1-length-resampling-eval-20260805-1320` |
| p1 mild fresh-seed confirmation | `e1-p1-length-resampling-confirmation-20260805-1330` | `e1-p1-length-resampling-confirmation-eval-20260805-1335` |
| p1 mild eight-seed call saturation | — | `p1-mild-length-saturation-e1-20260805-1345` |
| p1 cycle-aware length control | `e1-p1-cycle-aware-length-20260805-1410` | `e1-p1-cycle-aware-length-eval-20260805-1415` |
| compute-matched E1+E2 trajectory | `e1-cross-task-compute-matched-20260805-1041` | `e1-cross-task-compute-matched-eval-20260805-1114` |
| E1+E2 fit transition | `e1-p1-mixed-fit-transition-20260805-113425` | `e1-p1-mixed-fit-transition-eval-20260805-1138` |
| E1+E2 architecture | `e1-p1-mixed-fixed-step-architecture-20260805-114404` | `e1-p1-mixed-fixed-step-architecture-eval-20260805-1151` |
| selected p1 inference saturation | — | `p1-selected-saturation-e1-20260805-120538` |
| final E1+E2 low-LR screen | `e1-p1-mixed-lr-refinement-20260805-123921` | `e1-p1-mixed-lr-refinement-eval-20260805-124203` |
| final E1+E2 knee | `e1-p1-mixed-lr-step-knee-20260805-124502` | `e1-p1-mixed-lr-step-knee-eval-20260805-124702` |
| M1 x-disjoint diagnostic | `m1-p1-x-disjoint-architecture-lr-20260805-0856` | `m1-p1-x-disjoint-architecture-lr-eval-20260805-0907` |
| M2--M5 stable versus XL transfer | `medium-transfer-best-20260805-1815` | `medium-transfer-best-eval-20260805-1833` |

All roots above are under `/fsx/mikolaj/runs/one-layer-deeper/`. Each contains
checksums, source/config/manifest snapshots, logs, statuses, checkpoints where
applicable, raw JSON, per-example replay where supported, aggregate JSON/TSV,
and offline W&B artifacts.

The M2--M5 transfer roots were completed after the retained 36-root artifact
audit below and are therefore not included in its inventory totals; their own
status and checksum artifacts are preserved at the roots shown above.

The retained inventory is `campaign_artifact_audit_2026-08-05.{json,tsv}`.
It verifies all 36 selected roots, 900 checkpoint files, 940 result JSON files, 900
offline-W&B runs, 900 substantive worker statuses, and 4,374 checksum-file
references. It records two non-fatal provenance warnings: the final E1
training waves have clean configured-worker statuses but nonzero enclosing
array statuses because their launchers also started six intentionally unused
GPU slots per node. The immutable status files were not rewritten.

For complete negative-result provenance,
`campaign_journal_root_inventory_2026-08-05.{json,tsv}` also inventories every
FSX root cited anywhere in the chronological journal, including superseded,
failed, legacy, and aborted-before-submission roots. All 85 cited roots exist:
72 pass the later strict contract; ten early roots predate checksum manifests,
two checksum-complete roots are explicitly documented failed/partial waves,
and one root was aborted before submission. No existing checksum manifest
points to a missing path.

## Recommended next decisions

The exact competition-budget p0/p1 recipe rows are retained in
`scripts/slurm/configs/e1-final-competition-validation.tsv`; the prose below
does not replace that machine-readable contract.

All 16 final reference snapshots are indexed in
`final_e1_checkpoint_index_2026-08-05.{json,tsv}` with checkpoint SHA256,
submission/config snapshot, worker status, realized steps, and proper metrics.
The index verifies one identical p0 source hash and one identical p1 source
hash across both eight-seed waves.

- If the objective is E1 competition score with one training seed, use the
  final p1 4x128 recipe for stability. Keep p0 2x256 as a replicated
  ID-oriented branch. The contract-verified eight-seed comparison supports
  p0's ID-test advantage but not a claim that either endpoint has higher
  aggregate mean accuracy.
- Do not promote mild answer-length resampling from its aggregate score. Its
  blocked eight-seed gain is entirely absent on clean same-input/non-cyclic
  rows, 32--64 inference calls only refine that retrieval shortcut, and a
  cycle-aware control does not establish a broad clean gain.
- If the objective is scientific generalization, prioritize new unique support
  or a representation/objective change. More steps, more width, and stronger
  fitting repeatedly increase memorization without clean transfer.
- Before any E3/E5 mixed-data work, make the train/eval canvas policy explicit
  and add a hard assertion that `max(valid_label_length) <= canvas_length - 1`.
- For M1, retain 8x512/batch512/LR `1.668101e-4` only as an official retrieval
  branch. Use x-disjoint test strict/non-reuse as the scientific decision
  surface; the present architecture/LR family has not beaten the trivial mode.
