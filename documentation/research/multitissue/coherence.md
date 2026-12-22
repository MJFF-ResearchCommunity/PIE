# Exploratory check of angular coherence in repeat MRI

22 December 2026 UTC. Recorded after seeing the primary and repeat results and before implementing or running the shuffle analysis. This is a diagnostic of the pre-existing activation threshold. All 216 human training folds activated the directional component. In the synthetic negative control none of 800 baseline folds activated it. No primary analysis will be revised.

## Question

Does the activation rule distinguish a shared directional pattern from large, incoherent direction-to-direction variation on real acquisitions? Use the two verified repeat inventories, both sides of all 54 scans, two training folds each, unchanged outside selection, gradient order, training baseline scale and angular statistic. Require the original strengths and activation decisions to reproduce for each training fold. Keep measurements with failed tensor estimates in this diagnostic.

## Procedure

For each training fold generate 99 controls with seed 2026122241 and separate streams by panel (later 0, scanner 1), visit index, side and fold. For each outside voxel independently shuffle direction order within each nonzero nominal shell. Keep each shell's values, voxel means, within-voxel dispersion, mask and noise scale unchanged. Recompute the leading singular value after the usual centering and its ratio to the working noise scale and dimension term. Count values above 1.25 using the unchanged rule.

Report total activations among all shuffled folds and the fraction of observed folds with a score strictly above all 99 of their own shuffled scores. Report the median observed strength and median of each fold's median shuffled strength. Also give median within-person shuffled activation across the eight side-visit folds with a 95% whole-person bootstrap interval using the existing study convention. Keep panels separate. Do not count permutations or sides as independent participants. This control breaks angular correspondence while preserving marginal variation. It is not a sample of people without tracts and cannot estimate anatomical false positives. This is descriptive only. No parameter fitting, cutoff selection or clinical inference.
