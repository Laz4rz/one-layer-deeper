# Post-completion figure revision — 2026-08-07

The completed masked-p0 sweep's training and evaluation artifacts are
unchanged. Its primary accuracy figures were re-rendered after completion to
match the uniform-p1 figure layout: six line-chart small-multiple views, one
for each ancestral/adaptive sampler and train/ID/OOD split. Each view is
grouped by method and PAD loss weight, with one depth × width model-size line
across learning rate. Panels in the same figure share an accuracy scale.

The submitted pre-revision plotter is retained in the run directory as
`plot-dlms-hparam-sweep.pre-line-grid.py`. This revision affects only derived
analysis artifacts, not model code, optimizer updates, checkpoints, or
evaluations.
