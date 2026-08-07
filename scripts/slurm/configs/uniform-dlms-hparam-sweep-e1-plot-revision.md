# Post-submission figure revision — 2026-08-07

The training and evaluation contract is unchanged. After 72 of 288 p1 cells
completed, the primary accuracy figures were changed to six line-chart
small-multiple views: one for each ancestral/adaptive sampler and train/ID/OOD
split. Each view is grouped by method and PAD loss weight; each line is one
depth × width architecture; learning rate is the horizontal axis and strict
exact accuracy the vertical axis. All eight panels in a figure share its
accuracy scale. Pending, failed, and missing-evaluation cells remain gaps and
are included in the matching exact TSV.

The submitted pre-revision plotter is retained in the run directory as
`plot-dlms-hparam-sweep.pre-line-grid.py`. This revision affects only generated
analysis artifacts, not model code, optimizer updates, checkpoints, or
evaluations.
