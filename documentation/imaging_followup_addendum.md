# Separate technical experiments, 17 December 2026

Decided after the four analyses in [the first plan](imaging_followup_plan.md). Their results and the historical ON-Harmony and CovBat results were known. No new harmonised or simulated outcomes were examined before this addendum. No changes to the previous analyses.

## Direct scanner calibration

Question motivated by the inconclusive CovBat comparison and by *Comparison of traveling-subject and ComBat harmonization methods for assessing structural brain characteristics* (https://pubmed.ncbi.nlm.nih.gov/34402132/). Is a scanner shift measured within people a better correction than ComBat when a complete travelling panel exists? Use ON-Harmony, all 20 people, one first usable session on each of six scanners per phase. Require complete panels. Hold out every scan of one person, fit within phase to the nine others, apply separately to each held-out scan. Do not use the held-out person's other scans for calibration. Repeat for each person.

For each of the 15 reliability volumes, average each training participant's log volume across scanners, subtract this person mean from their log volumes, average residuals by scanner, and divide held-out volumes by the exponentiated offset for that scanner. In a balanced panel this is a log-scale scanner fixed effect. Compare with uncorrected, PIE ComBat as in the travelling study, and CovBat with 95% variance and no score shrinkage. Both statistical harmonisers use the same positive features and linear covariates. Never tune on the test person. Drop any non-gated features with nonpositive or missing values using training data only, and require positive complete reliability volumes throughout.

Primary statistic is the median across seven structures of the ratio of pooled within-person across-scanner coefficients of variation (SD as % of individual mean, then average left and right SDs) for calibration versus ComBat. Also compare with uncorrected data and report CovBat vs ComBat and each structure. Use 2,000 paired phase-stratified participant bootstrap resamples of the held-out results (seed 20261217), conditional on the fits. As folds overlap, intervals are descriptive. To warrant further study require both upper bounds vs ComBat and raw below one, plus the ratio of between-person SDs of each of the 15 person-mean volumes vs raw within 0.90–1.10. Not a PPMI retest or a demonstration of disease preservation.

## Diffusion tensor sanity check

Use simulated b0 plus 60 evenly distributed b=1000 directions and a fixed tissue tensor with eigenvalues (1.1, 0.7, 0.6) × 10⁻³ mm²/s, illustrative only. Mix 0%, 5%, 10% and 20% isotropic water signal (D = 0.003) into the noiseless signal before PIE's WLS fit. Require recovery of pure-tissue MD and FA to 1e−8 absolute tolerance. Report bias in mixed voxels even when physicality checks pass. This is a mechanism check, with no claim about the actual fraction in PPMI.
