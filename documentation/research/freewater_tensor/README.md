# Free-water fitting with positive tissue tensors

**The new fit restored measurements but did not establish repeatability.** In seven people with repeat scans at b = 500 and 1,500 s/mm², an exploratory weaker penalty recovered 97 of the 100 fits previously rejected for a negative tissue diffusivity. The number with measurements at both visits rose from three to six. Their median absolute repeat difference was 4.29 percentage points, above the target of three. The new estimator remains an opt-in research method.

[Study methods and reproduction](methods.md) · [Earlier reference study](../freewater_reference_design/README.md)

## Why the solver failed

PIE estimates a tissue diffusion tensor and a free-water signal fraction from the same measurements. With noise or limited information, different combinations can predict very similar signals. In the original fit the tensor could describe negative diffusion in some direction, which is physically impossible. PIE rejected those results. Requiring positivity alone moved many solutions close to zero, where they remained unstable. This also occurred in an earlier PIE comparison using a Cholesky factorization.

The new solver represents the tensor as a matrix exponential and tests its distance from the zero boundary. A penalty discourages extreme directional differences. The stronger version restored more voxel fits on the seven-person panel but underestimated known free-water fractions in several simulations. A separately registered exploratory version reduced the penalty. Neither estimator fills a rejected voxel with a substitute value.

## Real 500 and 1,500 measurements

The [ds006072 baseline panel](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) has seven b0 references, 15 directions at 500 and 60 at 1,500. Only rigid motion correction was supported. These are the same 14 visits as the previous study. Neither balanced angular sampling nor linked expert posterior labels were available.

| Model | Valid fits of 976 | Usable visits | Complete pairs | Median absolute repeat difference [95% interval], points |
| --- | ---: | ---: | ---: | ---: |
| Calibrated control | 814 | 7/14 | 3/7 | 1.46 [0.87, 3.22] |
| Log tensor alone | 810 | 7/14 | 3/7 | 1.46 [0.87, 3.22] |
| Registered stronger penalty | 944 | 13/14 | 6/7 | 2.82 [0.70, 6.63] |
| Exploratory weaker penalty | 919 | 13/14 | 6/7 | 4.29 [2.20, 6.05] |

**Why the medians differ.** The weaker fit retained all three originally complete people. Among those same three, the median change in absolute error was −0.005 points [−0.275, +3.963]. The larger six-person median includes previously unusable scans. Neither comparison supports a claim of improved repeatability.

**What became measurable.** The weaker fit gained 108 voxel estimates and lost three. The seven-person panel retained five near-singular rejections, 50 safety-bound failures and two solver failures. Near-zero fractions increased from 107 to 109, compared with 162 under the stronger penalty. These counts include all scans, even if a bilateral mean could not be reported.

**Prediction.** Fifteen measurements per voxel at 1,000 s/mm² stayed out of fitting. On 811 common valid voxel observations the weaker model changed normalized prediction error by a median +0.002 points [−0.003, +0.010] across all seven participants. Among 108 newly estimable voxels, median prediction error was 3.33% across the five people with such voxels on both visits. Comparable prediction does not establish the accuracy of a fitted compartment fraction.

## Two scanners with two runs each

[B-Q MINDED](https://doi.org/10.5281/zenodo.6473268) provides 38 participants scanned twice on each scanner. This analysis used the 700 and 1,200 shells. It provides a separate stress test of fitting behavior with different diffusion weighting.

| Model | Valid fits of 5,600 | Usable scans of 152 | All four scans of 38 people | Near-zero fractions |
| --- | ---: | ---: | ---: | ---: |
| Calibrated control | 4,610 | 64 | 2 | 1,293 |
| Log tensor alone | 4,592 | 60 | 2 | 1,282 |
| Registered stronger penalty | 5,559 | 151 | 37 | 2,935 |
| Exploratory weaker penalty | 5,565 | 151 | 37 | 1,773 |

The weaker fit recovered 932 of 933 previously rejected negative tensors. It lost six previously valid voxels and retained every originally complete person. Among the 961 newly valid fits, 614 had a local noise-sensitivity estimate exceeding ten percentage points. For comparison, this flag occurred in 3,374 of 4,610 valid control fits and 4,042 of 5,565 weaker fits. The much smaller 500/1,500 study had six such flags among 108 gains. This diagnostic describes local model sensitivity, without measuring individual accuracy.

| Weaker penalty comparison | Complete pairs | Median absolute difference [95% interval], points | Met all criteria |
| --- | ---: | ---: | --- |
| Prisma repeats | 38/38 | 2.07 [1.51, 2.96] | Yes |
| Skyra repeats | 37/38 | 2.14 [1.08, 3.94] | No |
| Across scanners, first run | 38/38 | 3.39 [2.32, 5.39] | No |
| Across scanners, second run | 37/38 | 2.02 [1.49, 3.37] | No |
| Across scanners, mean of both runs | 37/38 | 2.33 [0.94, 3.58] | No |

The first-scanner result is exploratory. The 37-person comparison of scanner averages cannot be interpreted as an improvement over the control's two people. On those two matched people the absolute error increased by a median 2.33 points.

## Simulations with known answers

All four fits recovered all 18 noiseless examples in each series. The noisy tests included different water fractions, tissue shapes, signal-to-noise ratios and both balanced and asymmetric sampling. Each cell needed ≥90% valid fits, absolute median signed bias ≤3 points and median absolute error ≤10 points.

| Method | Original noisy cells passed | Fresh noisy cells passed | Largest absolute cell bias in fresh data | Valid fits in fresh data |
| --- | ---: | ---: | ---: | ---: |
| Control | 34/36 | 34/36 | 2.21 points | 9,153/9,216 |
| Log tensor alone | 34/36 | 34/36 | 2.21 points | 9,153/9,216 |
| Stronger penalty | 30/36 | 29/36 | 6.33 points | 9,216/9,216 |
| Weaker penalty | 36/36 | 36/36 | 2.23 points | 9,216/9,216 |

The stronger penalty's worst signed bias in the original controls was −7.53 points. In fresh draws, its median fractional anisotropy error reached −0.122 in one cell. The weaker model reduced that negative bias, but fractional anisotropy was still overestimated by up to 0.282 in noisy cells. Water-fraction recovery does not validate other tensor measurements. The fresh series varied directions and noise, while retaining the same two-compartment signal assumptions.

## Interpretation

Stronger stabilization can improve completeness while suppressing real directional variation. The weaker option warrants independent testing. The next decisive study needs balanced repeat acquisitions with linked reverse phase data and blinded manual posterior regions in the same people. Keep the signal model fixed when comparing manual and automated placement. No default measurement, patient interpretation or clinical threshold changed.
