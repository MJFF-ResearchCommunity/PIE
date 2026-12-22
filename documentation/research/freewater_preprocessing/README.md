# Posterior nigral free water at 500 and 1,500 s/mm²

**The acquired protocol did not meet the repeatability target.** Among six adults with two scans each, joint susceptibility, eddy-current and motion correction improved agreement in the four participants who could be compared on both pipelines. The median individual reduction in absolute repeat difference was **0.93 percentage points**. The primary combination of correction and a strict native noise estimate left only one complete pair. The new methods remain opt-in research tools. No existing acceptance threshold or clinical default changed.

The [San Diego traveling-subject release](https://doi.org/10.18112/openneuro.ds005664.v1.1.2) supplied real 500 and 1,500 scans, one unweighted reference and 15 directions per shell. This tests a shorter sampling schedule than the design supported by the [original optimization study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4312191/). There is no same-subject alternative shell pair at the same settings. This experiment cannot establish which acquisition is best, measure anatomical accuracy, or support use across scanners or for individual disease monitoring.

See the [methods and reproduction commands](methods.md) and [comparison with published methods](literature.md). The acquisition and analysis plans were recorded in local version history before the relevant outcomes. The denoising, pooled-variance and initialization studies were separate exploratory additions.

## Repeatability in San Diego

The endpoint is the equally weighted average of left and right posterior nigral free-water **signal fractions**. The unit is an absolute percentage point. For example, a move from 20% to 24% counts as 4 points. The research target required all six pairs, median absolute difference ≤3 and upper 95% bootstrap limit ≤5. Intervals resample people, with no interval for a single pair. These cutoffs are engineering targets.

| Registered arm | Usable visits | Complete pairs | Absolute difference, median [95% interval] | Physical fits / attempted |
| --- | ---: | ---: | ---: | ---: |
| Original images | 11/12 | 5/6 | 6.30 [4.18, 7.85] | 757/820 |
| Original images with noise model | 4/12 | 1/6 | 7.05 | 325/359 |
| Joint correction alone | 11/12 | 5/6 | 4.46 [2.22, 6.95] | 721/772 |
| Joint correction with half noise scale | 5/12 | 1/6 | 6.95 | 314/329 |
| **Joint correction with full noise scale, primary** | **5/12** | **1/6** | **6.97** | **314/329** |

**Why the apparent improvement is smaller on matched participants.** The two groups of five complete pairs differ by one person. On the four common participants, all four absolute differences decreased with joint correction alone. The median signed change in absolute disagreement was −0.93 points [−5.63, −0.09]. The interval is descriptive, with only four participants and incomplete coverage. It cannot establish superiority. The primary arm versus original images had one common pair, a change of −0.07 points. Excluding the pair with unequal slice thickness left one of five complete pairs and the same 6.97-point difference.

| Measurement, five available pairs each | Mean signed repeat difference | Approximate 95% limits of agreement | ICC(A,1) [95% interval] |
| --- | ---: | ---: | ---: |
| Original | −4.09 | −14.32 to +6.15 | 0.47 [−0.93, 0.61] |
| Joint correction alone | −2.67 | −11.24 to +5.90 | 0.31 [−1.29, 0.62] |

The ICC estimates are very imprecise. The raw single-measure ANOVA estimator can give negative estimates, including values below −1 in bootstrap samples. The interval was not clipped. Absolute agreement and stability of participant rankings are different properties.

**Acquisition checks.** All 12 opposing-reference image correlations increased after field estimation. The median rose from 0.256 to 0.963 within a fixed forward mask. Median scan-mean estimated absolute displacement was 0.53 mm. Eddy flagged 92 of 19,809 slice observations (0.46%). These checks use fit inputs and model predictions. They do not quantify residual error against independent motion or distortion measurements.

**Where coverage failed.** All 24 initial placements passed the whole-mask and laterality screens. Each branch independently places its own region, so voxel counts differ. Negative tensor eigenvalues accounted for all 63 raw and 51 corrected rejections without a noise model. Among physical fits, 148 raw and 158 corrected estimates lay within 0.001 of zero. The strict patch estimator failed before fitting on seven visits. At just nine of 820 centers it could not identify a valid noise spectrum, affecting one or two patches per failed visit. The remaining five visits had a median estimated SD of 2.75% of baseline. Requiring every patch to succeed made the regional noise model impractical here.

## Additional checks on the same scans

**Combining overlapping noise estimates.** The exploratory DIPY scale was available across all visits, with median SD 2.81% of baseline. It combines overlapping local estimates and can include single-component noise estimates. The extra coverage did not establish repeatability.

| Exploratory arm | Complete pairs | Median absolute difference [95% interval] |
| --- | ---: | ---: |
| Original, pooled scale | 5/6 | 6.33 [4.18, 7.88] |
| Denoised original, pooled scale | 5/6 | 6.39 [3.86, 8.01] |
| Joint correction, pooled scale | 5/6 | 4.50 [2.23, 6.97] |

Each arm yielded 11 of 12 visits. Denoising changed matched absolute error by +0.07 points [−0.33, +0.29] in five people. Keeping the pooled noise treatment fixed, joint correction changed matched absolute error by −0.96 points [−5.64, −0.08] in four people. In the strict noise comparison denoising left one usable pair at 7.11 points versus 7.05 on the original. No denoised volumes were passed to joint correction.

**Searching for a better starting value.** A two-stage fraction search with weighted tensor estimates yielded the same valid versus invalid classification for every voxel in each branch. The median absolute shift among accepted fits was under 0.000005 points on both original and corrected data. The five-pair median remained 6.30 and 4.46 points respectively. The tested initialization does not explain the rejected tensors.

## Did changing the spacing help in a second cohort?

The [Valladolid test/retest release](https://doi.org/10.18112/openneuro.ds008695.v1.0.1) includes 500, 1,400 and 1,600 s/mm². There is no 1,500 shell. PIE reused this aligned cohort as a secondary check with 32 directions per shell and 11 reference frames across two normalized blocks. All 22 visits reached fitting. Each arm had 1,350 sampled voxels.

| Shells in s/mm² | Usable scans | Complete pairs | Physical fits | Negative tensors | Near zero among physical fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 700 / 1,200 | 3/22 | 1/11 | 930 | 420 | 269 |
| 500 / 1,400 | 5/22 | 1/11 | 940 | 409 | 154 |
| 500 / 1,600 | 5/22 | 1/11 | 961 | 389 | 131 |

One additional solver failure occurred at 500/1,400. In the only complete participant the absolute differences were 0.27, 0.91 and 1.31 points respectively. The sample cannot rank repeatability. The wider spacing reduced the count of near-zero estimates but still left most visits without adequate bilateral coverage.

## What the numerical controls explain

**Spacing and magnitude bias.** PIE recovered the known noiseless signals. The worst absolute fraction error was below 4 × 10⁻¹¹. The table uses the same measured directions, one b0 and 600 simulated voxels per row. The alternative b labels are hypothetical. Mean absolute error (MAE), mean signed error and the matched change in absolute error use percentage points. A positive change means larger errors under the noise model.

| Shells | SNR | Physical fits, zero / noise | Estimated / true SD | MAE, zero / noise | Signed error, zero / noise | Matched change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 / 1,500 | 15 | 598 / 598 | 0.971 | 9.65 / 9.89 | +1.92 / +0.18 | +0.24 |
| 700 / 1,200 | 15 | 576 / 580 | 0.979 | 11.49 / 12.00 | +1.48 / +0.04 | +0.49 |
| 500 / 1,500 | 40 | 600 / 600 | 0.988 | 3.99 / 4.04 | −0.53 / −0.77 | +0.05 |
| 700 / 1,200 | 40 | 600 / 600 | 0.988 | 5.35 / 5.43 | −0.97 / −1.20 | +0.08 |

The 500/1,500 spacing had less absolute error in this simulation. At low SNR the magnitude model reduced average signed error but did not improve individual accuracy. Comparisons use 598, 576, 600 and 600 common fits. Each SD ratio is the median of the six cell-level ratios.

**What additional measurements could buy.** A separate exploratory simulation used new matched draws and independent extra observations. All 60 noiseless controls met the 0.0001 fraction tolerance. The first two numerical columns are MAE on physically accepted fits. The last two show the change in MAE versus the measured schedule on the same 598 and 600 draws.

| References and directions per shell | MAE at SNR 15 | MAE at SNR 40 | Change at 15 | Change at 40 |
| --- | ---: | ---: | ---: | ---: |
| 1 reference, 15 directions | 9.84 | 4.18 | — | — |
| 6 references, 15 directions | 7.39 | 2.84 | −2.44 | −1.34 |
| 1 reference, 32 directions | 8.77 | 3.69 | −1.04 | −0.49 |
| 6 references, 32 directions | 5.83 | 2.17 | −4.00 | −2.00 |

At SNR 15 the four rows retained 599, 598, 600 and 600 of 600 fits. All succeeded at SNR 40. The searched initialization and fixed start gave the same MAE to two decimals at the measured budget. The larger improvement from extra references deserves a test in real data. The simulations hold per-volume noise fixed and do not hold acquisition time fixed. They omit motion, distortion, drift and model mismatch.

## How denoising affects small structures

This exploratory simulation put a true 30% fraction at the center of a 9 × 9 × 9 cube. Surrounding tissue had a 10% fraction outside the chosen target. Both fits used the known magnitude scale. All 100 simulated fits per setting and method were physical. The numbers below are center-voxel errors in percentage points.

| Target | SNR | Raw MAE | Denoised MAE | Denoised signed error |
| --- | ---: | ---: | ---: | ---: |
| Uniform cube | 15 | 10.21 | 0.56 | −0.10 |
| 3 × 3 × 3 voxels | 15 | 10.21 | 3.16 | −0.55 |
| Single voxel | 15 | 10.21 | 19.12 | −19.12 |
| Uniform cube | 40 | 3.55 | 0.17 | −0.03 |
| 3 × 3 × 3 voxels | 40 | 3.55 | 1.18 | −0.10 |
| Single voxel | 40 | 3.55 | 3.77 | −0.98 |

The median pooled SD was 97–99% of the known SD across these settings. At SNR 15 an isolated 30% target fell to an average fitted fraction of about 10.9% after denoising. Center-signal RMSE rose from 0.065 to 0.081 in that case. Good dispersion estimates can coexist with loss of spatial detail. A uniform phantom alone would have missed this failure.

## Decision

Keep the joint correction available for further research and report failed fits in the denominator. The strongest next test is a repositioned repeat acquisition with multiple measured b0 images, more directions and blinded posterior-region references. The present data cannot establish that changing the spacing alone caused an improvement. Within-person repeatability, between-scanner agreement and sensitivity to disease are separate endpoints.

PIE's numerical and processing tests cover schedule integrity, opposite-phase geometry, motion outputs, known fraction recovery, physical checks, native noise estimation and spatial specificity. The selected 58-module regression run passed 514 tests with one warning from an existing masked DIPY denoising test. ANTs reported unspecified units in intermediate registration images. The acquisition grids passed the millimeter checks. A clean analysis replay used the same saved field and movement solutions, so the replay tests the downstream measurements conditional on those corrections.
