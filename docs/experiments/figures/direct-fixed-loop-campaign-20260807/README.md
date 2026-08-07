# Direct fixed-loop conference figures

All percentages are strict exact-match accuracy. Held-out is the equal-weight mean of public ID-test and OOD accuracy. Whiskers are one sample standard deviation across the three training seeds 17, 31, and 53; translucent points or paths are the raw seeds.

- Figure 1: complete-split final/native recurrent results and the train-to-held-out gap.
- Figure 2: final-checkpoint recurrence saturation. Open circles mark each model's training recurrence.
- Figure 3: the one-run public screen against the three-seed, full-split replication at the same selected checkpoint and recurrence.
- Figure 4: grid-selected direct recurrent, corrected masked-p0, and corrected uniform-p1 context on E1/E3. It is not a paired comparison.

The public ID/OOD splits informed architecture/checkpoint selection, so these public results are selection-biased and are not hidden-test estimates.
