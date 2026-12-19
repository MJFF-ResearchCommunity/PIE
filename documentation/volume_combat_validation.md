# Validation of paired log ComBat for regional volumes

**18 December 2026** · [Preregistered methods](preregistration_volume_combat.md) · [Implementation and literature review](volume_combat.md) · [Original study](srpbs_validation.md)

Paired log ComBat passed the technical reanalysis on SRPBS and an independent feasibility study on [ds000206](https://openneuro.org/datasets/ds000206). It remains opt-in. Its benefit over raw measurements replicated with smaller magnitude. There is no convincing advantage over the simpler paired offsets. Neither dataset can establish clinical validity.

## Reason for the follow-up

The original raw ComBat point estimates were valid. Of 10,000 participant bootstrap draws, 1,101 had at least one invalid prediction and one had fewer than three distinct people. The earlier comparison required at least 9,500 usable draws. It failed, and both original intervals remain withheld. The new study has its own decision rules.

Replaying all feasible folds reproduced the standard implementation and explained every invalid draw. Counts include repeated copies of people and repeated bootstrap patterns. Among 8,099,190 weighted held-out target values, 5,486 (0.0677%) were negative. None were zero or nonfinite. The denominator includes the remaining folds of a draw after a failure. Each draw needed 810 valid target measurements.

* 5,226 negatives (95.3%) were positive immediately after scanner-location subtraction. Applying the residual multiplier around the fitted centre took them below zero. For 5,062 negatives (92.3%), the multiplier exceeded 1.
* The intermediate location subtraction alone gave 687 nonpositive values, including some rescued by rescaling. Disabling the last step of an already fitted model is different from fitting a mean-only model.
* 5,279 negatives (96.2%) involved the lateral ventricles. 5,235 (95.4%) lay outside at least one training covariate range, compared with 44.7% of all evaluated values. The negative rate was 25.8 times higher outside the ranges. This is an association, with overlapping categories and highly dependent observations.
* Failure was frequent in draws with four distinct participants (323/567), rare with seven (8/2,120). Small training sets make both fitted covariate centres and residual scales unstable. Repeated copies do not add new independent people.

The prospective response was an opt-in log-domain mean-only fit with training-person fixed effects. It corrects estimated location on a positive measurement scale without needing a held-out person's other scans. The prior raw API remains available. No clipping, imputation or screening by test outcome was used.

## Held-out results

The statistic is the median of seven bilateral structure-level within-person CV ratios against raw volumes. Lower is better. For a label to count as retained, the ratio of between-person SDs of site-averaged volumes had to be in [0.90, 1.10]. Both panels retained all 15 labels with the paired method.

| Method | SRPBS ratio | SRPBS 95% interval | SD retained | ds000206 ratio | SD retained |
|---|---:|---:|---:|---:|---:|
| **Paired log ComBat** | **0.648** | **0.570 to 0.776** | **15/15** | **0.891** | **15/15** |
| Paired offsets | 0.648 | 0.567 to 0.776 | 15/15 | 0.897 | 15/15 |
| Ordinary log mean-only | 0.801 | 0.690 to 1.160 | 15/15 | 0.995 | 15/15 |
| Ordinary log location-scale | 0.690 | 0.676 to 2.121 | 14/15 | 1.006 | 4/15 |
| Original raw ComBat | 0.709 | Withheld | 14/15 | 1.031 | 5/15 |

| Structure | SRPBS raw CV % | SRPBS paired CV % | ds000206 raw CV % | ds000206 paired CV % |
|---|---:|---:|---:|---:|
| Putamen | 5.47 | 2.26 | 2.22 | 2.04 |
| Caudate | 4.06 | 2.62 | 2.43 | 2.16 |
| Thalamus | 3.71 | 1.93 | 2.85 | 1.64 |
| Pallidum | 5.98 | 4.74 | 2.86 | 2.57 |
| Hippocampus | 3.81 | 2.76 | 1.71 | 1.54 |
| Amygdala | 4.90 | 3.41 | 4.40 | 3.36 |
| Lateral ventricles | 5.46 | 3.54 | 3.10 | 2.37 |

**SRPBS reanalysis.** All 54 scans from the original nine people and six scanners were retained. The sample had constant sex. All four follow-up methods gave 9,999 estimable samples. The remaining draw was structurally ineligible. Paired log ComBat reduced median scanner CV by 35.2% with SD ratios of 0.9897 to 1.0127. The ratio against offsets was 1.0198 (95% percentile interval 0.9757 to 1.0186). The interval includes 1 and narrowly excludes its own point estimate. This is possible in a discrete, biased bootstrap. Recomputing all draws independently from weighted moments reproduced the interval bounds to within 6 × 10⁻¹⁵. The secondary offset/full log ComBat ratio was 0.9311 (0.3146 to 0.9527). The two raw-relative medians cannot be divided to recover these direct comparisons.

**Independent feasibility study.** The [OpenfMRI DWI Traveling Human Phantom Study](https://legacy.openfmri.org/dataset/ds000206/) was unused in the PIE validation records reviewed. We used the accompanying MPRAGE images only. All 40 selected T1 images from five volunteers at eight centres had distinct voxel hashes, none shared with the SRPBS selection. All passed automated QC and registration. All 3,640 volumes were positive. Source statistics and estimated intracranial volume were independently checked. No demographic imputation or replacement visits were used. The centre and protocol serve as proxies for scanner identity. Device serials were unavailable. Minor echo-time variation at UW was visible in metadata.

Median scanner CV fell 10.9%. All seven structures improved, between-person SD ratios ranged from 0.9957 to 1.0086 and all five leave-one-person-out sensitivity analyses gave ratios below 1 (0.7552 to 0.9171). No within-person site permutation out of 9,999 was as favourable as the observed statistic (one-sided p = 0.0001 with the plus-one rule). This tests consistent site alignment assuming exchangeability. It does not transform 40 images into 40 independent participants. Order or drift could mimic site effects. Direct paired/offset and offset/full log ratios were 0.9931 and 0.8191. Ordinary full log ComBat kept predictions positive, but ventricular CV increased from 3.10% to 12.12%.

## Known-truth checks

Median ratios of held-out log RMSE to raw error, with central 95% across 500 simulated panels per scenario.

| Scenario | Paired log ComBat | Offsets |
|---|---:|---:|
| Common scanner shifts | 0.6217 [0.5949, 0.6512] | 0.6012 [0.5761, 0.6289] |
| No scanner shift | 1.0016 [0.9996, 1.0030] | 1.0510 [1.0424, 1.0573] |
| Shifts with unequal noise | 0.7470 [0.7181, 0.7757] | 0.7207 [0.6927, 0.7482] |

Offsets performed better in both simulated shift scenarios. Shrinkage reduced the penalty when there was no shift. These simulations use independent Gaussian terms in log space, so they cannot establish what happens in real disease states or feature covariance structures.

## Provenance and interpretation

The initial local registration was `d7d82a174cf643764c2fa4becc34b7d3f30b4817` at 22:02:15 UTC on 18 December 2026. It preceded the new simulations, reanalysis, image acquisition and external scoring. It followed SRPBS diagnosis, selection of the external panel using metadata, and synthetic software tests. There was no public registration or independent attestation of time. No changes to registered code or decision rules were required.

The public PIE model matched the shifts derived from a separate neuroCombat 0.2.12 fit with fixed training-person effects in all held-out folds. Across 8,554 predictions, the maximum relative discrepancy was below 6 × 10⁻¹⁵. The original raw, offset and ComBat CVs also matched. Numerical agreement and preserved SDs do not establish preservation of individual anatomy, diagnosis, longitudinal effects or multivariate associations. The next study should use a larger independent travelling cohort, balanced scan order and repeated same-scanner sessions, with explicit tests of disease and demographic effects. Keep the raw values, compare both paired methods, and withhold entire participants from calibration.

Data were obtained from the DecNef Project Brain Data Repository through the Japanese Strategic Research Program for the Promotion of Brain Science, supported by AMED. See [SRPBS data access](https://bicr-resource.atr.jp/srpbsts/), [Yamashita et al.](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000042), [Tanaka et al.](https://doi.org/10.1038/s41597-021-01004-8) and the [original diffusion study by Magnotta et al.](https://doi.org/10.1089/brain.2012.0112). The second dataset was obtained from the OpenfMRI database, accession ds000206, via OpenNeuro.
