# Directional variation, signal loss and tissue evidence in diffusion MRI

22 December 2026 · Experimental MRI methods

**PIE detected controlled noise and signal loss, but the new weighting failed both human repeatability tests.** The median absolute difference in estimated posterior nigral free-water signal fraction was 4.76 percentage points across visits and 5.94 across scanners. The required limit was 3. The estimator remains opt-in for research.

A useful pattern emerged. Background variation can be large without predicting how a new diffusion direction will look. Testing that prediction rejected several sources of spurious signal. A localized artifact that tracks gradient direction can still pass. Even a second diffusion strength left some of those artifacts indistinguishable from tissue under these tests.

[Methods and reproducibility](methods.md) · [Primary plan](plan.md) · [Human plan](repeats.md) · [Control correction](precision.md) · [Secondary plan](shells.md)

## Does the signal predict unseen directions?

A diffusion scan measures the same neighborhood in many directions. PIE now tests whether spatial differences around the nigra predict measurements omitted one direction at a time, after removing the response shared across each local image plane. A large fluctuation alone cannot satisfy this rule. Dispersion measures how much unexplained variation remains. It can include imaging effects and imperfect signal modeling.

The first experiment used 100 fresh simulated anatomies under seven matched conditions. Each supplied two training halves. A band is a region with a distinct diffusion response outside the target. Each row shows activations, the median ratio of high to low dispersion (90th to 10th percentile), the number of scenes with directionally predictable dispersion and the median predictive skill for spatial contrast. Skill above zero beats the mean-only reference.

| Scene | Old strength / 200 | Angular evidence / 200 | Dispersion ratio | Directional spread / 100 | Skill [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant noise | 0 | 0 | 1.19 | 7 | -0.352 [-0.357, -0.348] |
| Directional noise | 200 | 0 | 2.24 | 100 | -0.356 [-0.361, -0.350] |
| Sparse loss | 184 | 0 | 1.20 | 6 | -0.352 [-0.357, -0.348] |
| Smooth plane loss | 200 | 0 | 1.20 | 6 | -0.352 [-0.357, -0.348] |
| Band | 200 | 200 | 1.26 | 1 | 0.613 [0.611, 0.617] |
| Band + noise + loss | 200 | 200 | 2.12 | 100 | 0.282 [0.280, 0.293] |
| Focal attenuation | 200 | 44 | 1.20 | 5 | 0.001 [-0.009, 0.009] |

- **Noise.** On the directional noise challenge, dispersion tracked the injected standard deviation with median Spearman ρ = 0.958 [0.955, 0.961], above the 0.70 target. With combined corruption it was 0.946 [0.940, 0.950]. Under constant background noise, 7/100 scenes showed directional dispersion, within the limit of 10.
- **Loss.** PIE detected 400/400 injected plane losses alone and 393/400 alongside noise and a band. In each case zero of 31,600 unaltered plane–direction pairs were flagged. The thresholds were at least 85% detection and at most 2% false alarms.
- **Band.** The four primary no-band conditions gave zero activations. Both band conditions gave 200/200. All primary simulation checks passed. The prespecified focal counterexample, outside these criteria, still triggered 44/200 times without a band.

## Did this help the actual measurement?

Each number below is the median absolute error in simulated target fraction, in percentage points. All four methods returned estimates for all 100 scenes per condition. Weighted requires angular evidence and reduces the influence of low-quality training frames on localization. Evidence uses the same rule without weighting. Previous is the [earlier multitissue estimator](../multitissue/README.md). Static fixes the anatomy and separates three regions.

| Scene | Weighted | Evidence | Previous | Static |
| --- | ---: | ---: | ---: | ---: |
| Constant noise | 0.693 | 0.693 | 0.693 | 0.693 |
| Directional noise | 1.129 | 1.129 | 1.211 | 1.129 |
| Sparse loss | 1.487 | 1.487 | 1.361 | 1.487 |
| Smooth plane loss | 9.986 | 9.986 | 9.684 | 9.986 |
| Band | 0.771 | 0.774 | 0.774 | 0.708 |
| Band + noise + loss | 2.247 | 2.052 | 2.052 | 2.206 |
| Focal attenuation | 2.042 | 2.029 | 0.948 | 2.153 |

Rejecting a spurious fourth component did not repair corrupted measurements. With smooth plane attenuation the detector never activated, yet the weighted fraction missed truth by almost ten points. With a band, noise and loss together, weighting **increased** the median paired error by 0.252 points relative to evidence alone (97.5% interval 0.039 to 0.455). [Paired comparisons](methods.md) cover every condition.

## What happened on measured scans?

We reused 14 later visits in seven people and 40 scans in 20 other people. Each scan supplied two sides and two training halves per side. These panels were known during development. They lack independent labels for noise, artifacts, neighboring tissue and true posterior fraction.

| Panel | Old | Evidence | Shuffled | Skill [95%] | Shuffled skill [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visits | 56 / 56 | 56 / 56 | 1 / 56 | 0.732 [0.618, 0.761] | -0.215 [-0.220, -0.162] |
| Scanners | 160 / 160 | 156 / 160 | 1 / 160 | 0.519 [0.426, 0.534] | -0.216 [-0.236, -0.199] |

For each disrupted input, PIE reassigned gradient labels in common across all voxels. Both panels met the ≤5% activation limit. This tests whether the labels matter. It cannot establish which tissue or acquisition effect produced a pattern. A [previous shuffle test](../multitissue/coherence.md) independently rearranged each voxel and used a different null model.

Residual dispersion varied with direction, especially in the higher shells. The median 90th-to-10th percentile ratios were 1.43 across visits and 1.41 in the scanner study. The [acquisition diagnostics](methods.md) show modest agreement between sides, inconsistent associations with motion across acquisitions and few severe loss flags. In separate modified copies, PIE found 205/216 injected local losses and all 216 added-noise directions. Every panel and shell passed the planned injection thresholds. Original scans were used for the estimates below.

### Repeatability failed

Results are medians of within-person changes in bilateral mean fraction, in percentage points. Signed change is second minus first. Intervals are 95% whole-person bootstrap intervals. ICC measures absolute agreement for one measurement. Passing required every planned pair, median absolute change ≤3 and upper interval limit ≤5.

| Panel and method | Pairs | Absolute [95%] | Signed [95%] | ICC | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visits · Weighted | 7 / 7 | 4.76 [1.22, 8.62] | -4.69 [-8.62, 0.00] | 0.406 | No |
| Visits · Evidence | 7 / 7 | 4.74 [1.30, 8.58] | -4.74 [-8.58, 0.00] | 0.412 | No |
| Visits · Previous | 7 / 7 | 4.74 [1.30, 8.58] | -4.74 [-8.58, 0.00] | 0.412 | No |
| Visits · Static | 6 / 7 | 6.52 [1.21, 10.66] | -6.23 [-10.66, 1.50] | -0.051 | No |
| Scanners · Weighted | 16 / 20 | 5.94 [2.21, 22.47] | 4.90 [1.17, 22.47] | 0.168 | No |
| Scanners · Evidence | 16 / 20 | 5.61 [2.53, 22.87] | 5.09 [1.19, 22.87] | 0.163 | No |
| Scanners · Previous | 16 / 20 | 5.61 [2.53, 22.87] | 5.09 [1.19, 22.87] | 0.167 | No |
| Scanners · Static | 15 / 20 | 8.66 [3.02, 24.09] | 4.64 [0.00, 24.09] | 0.169 | No |

Nine of 80 side fits failed the weighted tensor checks across scanners. Five scans were missing a bilateral result and four people lacked a complete pair. All eligible visits were attempted. None of the paired comparisons met the superiority rule. Averaging both sides can hide opposing errors. The weighted scanner discrepancy rose from 5.94 to 7.73 when taking each side's absolute difference before averaging.

## Does a second diffusion strength resolve the ambiguity?

We registered a separate test after seeing the focal result. In another 100 new simulated anatomies, PIE used the high diffusion strength to predict spatial contrast at the low strength. The second test required a prediction scaled by the ratio of diffusion strengths to beat both an unchanged prediction and zero contrast.

**The combined rule missed its prespecified target.** With a localized gain error, it reduced false activations from 42 to 11 of 200 on the same new scenes. The limit was 10. It retained all 200 band detections in both clean and combined challenges. An artifact designed to scale with diffusion weighting still passed 76/200 times. This extra check was diagnostic only. It did not change the repeat estimates.

The human data passed both checks in 56/56 visit folds and 153/160 scanner folds. Those results support predictable spatial contrast. Determining its physical source will require an independent control.

## Next discriminating experiment

Hold anatomy and nominal diffusion strengths fixed while independently changing acquisition conditions. Acquire repeated directions in a different order, rotate the head relative to the gradient system, record motion per volume and include independent noise measurements. Compare predictions in anatomical and scanner coordinates using untouched repeats. A tissue-linked pattern should follow the anatomy under that intervention. A scanner-linked pattern may follow the scanner axes or encoding order. Include independent anatomical references and retain the same repeatability and coverage criteria before considering a change to the default estimator.
