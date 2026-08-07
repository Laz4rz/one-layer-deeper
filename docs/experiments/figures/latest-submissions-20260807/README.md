# Latest submissions figure suite (20260807)

Reproducible conference-style figures covering all eight submission types without pooling incompatible contracts. Figures 1–4 form the concise main suite; Figures 5–7 are diagnostics.

- **Figure 1:** evidence/contract overview. Green means an exact selected latest artifact, not byte identity with normalized local source; Orange GIDD rows are nearest corrected 2026-08-06 evidence.
- **Figure 2:** exact recurrent-forward Stage-C full-train versus ID/OOD results, three raw seeds and descriptive SD; exact AdamW seed-74 orientation.
- **Figure 3:** exact matched E1 plain-DLMS versus Loopholing grid deltas. Train and held-out panels use separate symmetric scales; divergences are separate and never zero-filled.
- **Figure 4:** selected corrected p0/p1 E1/E3 campaign reference. Replay draws per seed are E1 p0/p1 250/2,000 and E3 1,600/12,800; SDs are descriptive across three seeds under these unequal endpoint replay sizes.
- **Figure 5:** exact recurrent-DLMS adaptive compute envelopes (one seed, fixed steps).
- **Figure 6:** exact Loopholing harder-task width scaling (one seed; unconnected points; accuracy axes anchored at zero).
- **Figure 7:** exact official endpoint-only M4 trajectory/outcome and depth certification.

Every figure has PDF, editable SVG, and 400-dpi PNG. Exact plotted data are adjacent TSV files. `provenance.json` records immutable artifact hashes, all eight local submission hashes, all 30 selected recurrent-forward configured snapshot hashes, and contract caveats. Snapshot files embed experiment knobs and need not hash identically to the normalized local submission. Public ID/OOD data informed selection in several campaigns; these are diagnostics, not independent hidden-test estimates.

## Data dependency and regeneration

The immutable run tree defaults to `/fsx/mikolaj/runs/one-layer-deeper`, so that mount must be available. Override it with `--fsx-root` or `ONE_LAYER_DEEPER_RUNS`. The output defaults to `docs/experiments/figures/latest-submissions-20260807`; use `--output-date YYYYMMDD` or the full `--output-dir` path.

```bash
uv run python scripts/analysis/plot-latest-submissions-conference.py --force
uv run python scripts/analysis/plot-latest-submissions-conference.py --fsx-root /path/to/runs --output-date 20260807 --force
```

The script validates expected names, seed/grid coverage, pair counts, and denominators. Without `--force` it refuses an existing output. With `--force`, it first verifies the target directory name starts with `latest-submissions-`, then removes and recreates that suite directory so stale files cannot survive. Verify outputs from the suite directory with `sha256sum -c SHA256SUMS`.
