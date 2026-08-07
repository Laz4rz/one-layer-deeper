# Slurm baseline runs

The launcher requests one eight-H100 node and assigns one evaluator process to
each GPU. Vanilla runs leave W&B disabled:

```bash
./scripts/slurm/submit-vanilla.sh
```

To replay completed evaluator metrics to W&B without adding network work to the
timed training loop, provide W&B configuration when submitting:

```bash
WANDB_MODE=online \
WANDB_PROJECT=one-layer-deeper \
WANDB_ENTITY=your-entity \
./scripts/slurm/submit-vanilla.sh
```

`WANDB_API_KEY` must already be available in the submission environment; never
put it in a checked-in script or config. `WANDB_ENTITY` is optional. Use
`WANDB_MODE=offline` to keep replay data in the run directory for later sync.

Each manifest creates one W&B run named `<Slurm run name>-<task>`, and the ten
runs share the Slurm run name as their W&B group. The uploader replays bounded
training metrics, records split/final/depth summaries, and attaches the raw task
log and result JSON. Evaluation, score, runtime, and depth values are also
logged once to run history so W&B can create cross-run panels. W&B failures are
non-fatal and are recorded separately as
`status/<task>.wandb-exit-code` with details in
`logs/<task>.wandb.log`.

## DLMS implementations

Plain DLMS and Loopholing DLMS are independent submission entrypoints:

- `submissions/dlms/submission.py`
- `submissions/loopholing_dlms/submission.py`

Their self-contained inspectors are `notebooks/dlms_submission_inspector.ipynb`
and `notebooks/loopholing_dlms_submission_inspector.ipynb`. The architecture
comparison worker selects and snapshots one explicit submission file for each
grid row; neither entrypoint imports or switches to the other implementation.
The older combined notebook remains unchanged as experiment provenance.

## Easy1 DLMS hyperparameter sweep

`submit-dlms-hparam-sweep-e1.sh` prepares 288 p0 runs covering plain DLMS and
Loopholing DLMS across four learning rates, three widths, three depths, and four
PAD loss weights. The Slurm array uses one eight-H100 node at a time and places
eight independent sweep cells on its GPUs.

Every cell trains for the official 60-second Easy1 budget, saves a checkpoint,
and records total plus PAD/non-PAD loss trajectories. It then reports strict
exact accuracy on the complete 600-example train, 150-example ID/test, and
100-example OOD splits. Sequential samplers use ten denoiser calls; parallel
argmax is retained as an explicitly labelled one-call reference. Plain DLMS
uses parallel argmax, left-to-right, right-to-left, adaptive, and ancestral;
Loopholing DLMS uses its native ancestral sampler and adaptive sampler.

```bash
WANDB_MODE=online ./scripts/slurm/submit-dlms-hparam-sweep-e1.sh
```

The run directory contains exact-value `run-summary.tsv`, `training-trace.tsv`,
and `accuracy-summary.tsv` tables, along with the planned hypothesis, immutable
input hashes, raw results, logs, checkpoints, and W&B replay status.

After each sequential array element, the summarizer refreshes a paper-style
figure suite under `figures/`: six strict-accuracy line charts (ancestral or
adaptive × train, ID/test, or OOD), grouped by method then PAD loss weight,
with one depth×width architecture line across learning rate; plus unsmoothed
loss dynamics and fixed-wall-time compute scaling. Every figure is emitted as
SVG and PNG with a matching exact plotted-data TSV. Partial figures label
their completion count; final figures state that the sweep has one seed and
therefore no uncertainty estimate.

## Masked-p0 architecture, batch, and LR grid

`submit-p0-arch-batch-lr-grid-e1.sh` expands the Cartesian product of depths
`2,4,8`, widths `128,256,512`, effective batch sizes `64,512,1024,2048`, and
ten logarithmically spaced learning rates from `1e-6` through `1e-2`. Widths
use one 64-dimensional attention head per 64 hidden dimensions.

Batch 64 and 512 are physical batches. Effective batch 1024 uses two physical
512 microbatches; effective batch 2048 uses four. The timed runner averages
the microbatch losses, accumulates gradients, clips once, and performs one
AdamW/scheduler update per effective batch. It records physical batch size,
accumulation, effective batch size, optimizer steps, microbatches, and examples
used in completed updates.

The 360 configurations are divided into 45 eight-run Slurm array elements,
each using one eight-H100 node. Array concurrency is capped at 16 nodes.

```bash
WANDB_MODE=online \
./scripts/slurm/submit-p0-arch-batch-lr-grid-e1.sh
```

Every successful configuration retains its checkpoint and official test/OOD
evaluation. An opt-in diagnostic also evaluates the complete 600-example train
split with the same four-call adaptive sampler outside the official evaluation
budget, avoiding comparison with the last-minibatch one-pass training proxy.

## Masked-checkpoint sampler matrices

`submit-masked-sampler-matrix-e1.sh` accepts a JSON matrix followed by an
optional run name. Each checkpoint lists any subset of the configured samplers;
checkpoint×sampler pairs are distributed across the node's eight GPUs.

```bash
WANDB_MODE=online \
./scripts/slurm/submit-masked-sampler-matrix-e1.sh \
  ./scripts/slurm/configs/masked-sampler-matrix-e1.json
```

Budgets count denoiser calls per example. `parallel_argmax` has budget one;
left-to-right, right-to-left, and adaptive samplers distribute all four token
commitments across budgets one through four; ancestral sampling performs the
requested number of posterior reverse steps and ends at `s=0`. Every primary
sampler must return a complete canvas. `legacy_adaptive` is retained only for
auditing the old partial-canvas curve.

Each budget point receives a separate 30-second full-train diagnostic group
and a shared 30-second test-plus-OOD scored group. Timeouts are recorded, never
converted to zero scores, and higher budgets for that sampler are marked
skipped after a scored-group timeout. Results and W&B runs are written per
checkpoint×sampler pair.
