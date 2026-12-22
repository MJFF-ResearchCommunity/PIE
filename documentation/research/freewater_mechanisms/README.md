# Brain mask exclusions and scanner repeatability in nigral diffusion MRI

**PIE's original brain mask rejected measurable signal at the proposed locations. The preregistered alternative recovered one of seven scans. No tested change met the Skyra repeatability target.** PIE retains its original defaults. These retrospective diagnostics cannot establish accuracy in the substantia nigra.

[Methods and reproduction](methods.md) · [Preceding alignment results](../freewater_alignment/README.md)

## Why seven scans failed

We reproduced all 12 linked placements on ds006072. The seven rejections involved four people. The blocker was the requirement that at least 95% of the proposed region lie inside a brain mask calculated from the diffusion baseline. The mask excluded 287 of 412 proposed voxels across those visits. Every excluded voxel had positive observations at b0, 500 and 1,500 s/mm², and all 412 passed the physical fit checks when assessed for diagnosis. Separate brain masks from b0 and the linked structural image each covered all 287 excluded voxels.

| Diagnostic | Seven rejected scans | Five accepted scans |
| --- | ---: | ---: |
| Proposed voxels | 412 | 247 |
| Median b0 at proposed locations, relative to brain | 29.7% | 30.7% |
| Median b0 at atlas locations, relative to brain | 50.8% | 52.7% |
| Median global threshold, relative to brain | 51.3% | 51.1% |
| Median coverage after filtering and thresholding | 0.0% | 83.3% |
| Median coverage after dilation and filling | 24.6% | 100% |
| Median b0 coefficient of variation | 6.24% | 6.75% |
| Median held-out prediction error relative to b0 | 5.76% | 5.87% |

Both groups had low baseline intensity at the proposed locations. The difference arose in how the surrounding neighborhood survived filtering, thresholding and dilation. The excluded voxels remained connected to the exterior of the binary mask, so filling enclosed holes could not restore them. A smaller median kernel recovered only nine excluded voxels and accepted none of the 12 visits. Using the low-shell mask alone recovered only 16 excluded voxels and lost two previously accepted visits. Similar predictions on withheld signals do not establish correct anatomy.

The original and low-shell masks shared the same thresholding procedure. Their correlated omissions could outvote the more inclusive b0 brain extraction. Requiring structural support as well as the vote changed no decisions. The target was at least four recoveries without losses. Neither voting branch met it.

| Eligibility rule | Accepted of 12 linked scans | Complete pairs of 7 scheduled | Median absolute repeat error [95% interval], points | Held-out error |
| --- | ---: | ---: | ---: | ---: |
| Original | 5 | 2 | 5.78 [3.45, 8.12] | 6.05% |
| Two of three masks | 6 | 3 | 3.45 [1.49, 8.12] | 5.99% |
| Vote plus structural support | 6 | 3 | 3.45 [1.49, 8.12] | 5.99% |
| Exploratory b0 BET plus structural and signal checks | 12 | 6 | 2.40 [1.29, 5.78] | 5.80% |

**The exploratory rule was chosen after examining the failures.** It retained the 95% cutoff on both b0 BET and structural support and required positive measured signals. All seven previously rejected scans became eligible. On the two pairs common to all methods the estimates and errors were unchanged. The different medians reflect who could be measured. One scheduled pair still lacked a structural image. The upper error limit remained above five points.

As a separate check, we compared brain masks on all 20 corrected B-Q MINDED runs against each scanner's supplied structural mask. For the exploratory comparison only b0 BET entered the candidate mask. Both alternatives met the technical limits specified for the vote. In both scanner groups the median paired change in local recall was zero, with median recall already 100%.

| Mask | Whole-brain Dice | Precision | Paired Dice change [95% interval] | Paired precision change [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.896 | 0.812 | Reference | Reference |
| Vote | 0.918 | 0.851 | +0.022 [0.020, 0.024] | +0.038 [0.036, 0.041] |
| Exploratory b0 BET | 0.920 | 0.854 | +0.027 [0.022, 0.030] | +0.045 [0.038, 0.050] |

This comparison helps check whether masks expanded outside the brain on another protocol. Local recall had a ceiling effect. The reference provides no information on which voxels inside the brain belong to the substantia nigra.

## What changed between Skyra runs?

All 20 corrected runs reproduced their prior measurements using the saved motion and distortion estimates. Only six people had compatible Skyra repeats and four different people had compatible Prisma repeats. These are within-scanner comparisons. Neither group is a new test set.

| Repeat analysis | Skyra median [95% interval] | Prisma median [95% interval] |
| --- | ---: | ---: |
| Motion and distortion correction | 2.32 [1.26, 6.21] | 1.19 [0.46, 2.85] |
| Match same-side tissue | 3.69 [0.40, 4.29] | 4.63 [1.13, 5.85] |
| Share relative noise within pair | 1.91 [0.63, 6.75] | 0.95 [0.45, 3.40] |
| Both changes | 3.07 [0.21, 4.48] | 4.53 [1.14, 6.09] |

Values are absolute differences in free-water percentage points. Every arm retained all pairs. The median must be ≤3 and the upper limit ≤5. Only the Prisma control and noise probe met both. No alternative demonstrated improvement over its control. The paired change in Skyra error was −0.54 [−2.61, 1.74] for tissue matching, −0.07 [−0.96, 0.54] for noise and −0.39 [−2.54, 0.91] for both. Median paired changes can differ from differences of group medians. On Prisma, matching increased paired error by 2.48 [0.66, 4.91].

**A small group and one large difference.** Three Skyra estimates rose and three fell. The median signed change was +0.08 points. The largest absolute change of 8.30 accounted for 42.4% of total absolute disagreement. Both sides fell by about eight points in that pair. Across all six, median absolute changes were 1.84 left and 3.22 right. Omitting one person at a time moved the median between 1.41 and 3.23 and the upper limit between 4.12 and 8.30. We retained all six. On Prisma, the largest error was 2.85 points, or 50.0% of the total. Leave-one-out medians ranged from 0.94 to 1.45, with upper limits from 1.45 to 2.85.

**Mixed spatial and signal effects.** The largest Skyra discrepancy occurred with the smallest center separation (0.50 mm) and highest matching coverage (77.5%). Matching reduced it to 4.15 points but worsened other pairs. It also had the largest changes in normalized signal on both shells and the largest fitted gain change. Other pairs had greater displacement, rotation, field shift and relative noise. This limits a simple explanation based on poor alignment or a single noise scale.

| Worse-run measure or absolute change | Corrected Skyra, n = 6 | Corrected Prisma, n = 4 | Original Skyra, n = 37 | Original Prisma, n = 38 |
| --- | ---: | ---: | ---: | ---: |
| Movement | 0.26 | −0.80 | 0.44 | 0.39 |
| Regional b0 variation | 0.26 | 0.60 | 0.39 | 0.46 |
| Relative noise | 0.09 | 0.00 | 0.38 | 0.37 |
| Model residual | 0.49 | −0.40 | 0.44 | 0.36 |
| Matching coverage | 0.89 | 0.80 | 0.11 | −0.14 |
| Center distance | 0.09 | −0.20 | — | — |
| Regional field shift | 0.03 | 0.40 | — | — |
| Change at 700 relative to b0 | 0.54 | 1.00 | — | — |
| Change at 1,200 relative to b0 | 0.77 | 0.40 | — | — |

Entries are descriptive Spearman correlations with absolute repeat disagreement. Dashes mark measures outside this comparison. The broader uncorrected panels include the corrected participants. Their motion and noise measures differ as detailed in the methods. In the larger panels movement, baseline variation and fit residuals all tracked disagreement to some degree. Skyra had 37/38 usable uncorrected pairs and median error 2.14 [1.08, 3.94]. Prisma had 38/38 and 2.07 [1.51, 2.96]. Those figures do not establish a scanner-specific defect or show whether correction helped.

### Did the signal association recur on the same tissue?

In the exploratory comparison we matched the physical samples before measuring signal changes. We separated a common shift of the two diffusion shells relative to b0 from a change in the ratio of high to low signal. The latter removes the shared b0 denominator.

| Skyra group | Usable pairs | Common shift, signed | Common shift, magnitude | High-to-low ratio, signed | High-to-low ratio, magnitude |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corrected | 6 | −0.77 | −0.26 | 0.43 | 0.54 |
| All uncorrected | 37 | −0.06 | 0.12 | 0.28 | 0.07 |
| Other uncorrected participants | 28 | −0.02 | 0.07 | 0.19 | 0.11 |

These are rank correlations with full-region free-water changes. In the six corrected Skyra pairs, a larger increase in signal relative to b0 tended to accompany a fall in estimated fraction. The magnitude of that shift did not reliably track the size of the error. The signal relationship weakened substantially outside the small corrected group. With both signals and fractions restricted to physically matched tissue, the signed common-shift correlations were −0.77, −0.21 and −0.10 respectively. On Prisma they were −0.80, −0.66 and −0.66. The uncorrected comparison differs in processing as well as sample size. These associations share data with the estimator and cannot distinguish baseline instability from motion, tissue composition or model sensitivity.

## Implications

Preserve the failed primary decisions. Brain-mask coverage, a valid tensor, accurate nigral localization and repeatable fractions are separate requirements. The next validation should use independently labeled nigral anatomy in diffusion space and repeated 500/1,500 acquisitions with multiple b0s and reverse encoding. Separate baseline and shell instability using repeat references or independent quality measurements. B-Q MINDED's 700/1,200 protocol cannot confirm performance at the intended settings.
