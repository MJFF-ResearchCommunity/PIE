# Do recovered free-water measurements repeat?

**PIE produced usable bilateral measurements on 151 of 152 B-Q MINDED scans, up from 64 with the calibrated control. Only the Prisma repeat comparison met the regional agreement target.** In a separate series with individual anatomical masks, the new fit doubled the number of complete scanner pairs from 7 to 14 of 20. Errors on the seven people measurable both ways did not clearly improve. The estimator remains an opt-in research method.

[Methods, preregistration and reproduction](methods.md) · [Previous tensor study](../freewater_tensor/README.md)

These are four related analyses of previously studied panels. The plan was recorded locally before the new comparisons. This is a retrospective investigation of measurement reliability. None of the human panels has the complete target acquisition and independent expert posterior nigral labels. There is no independent clinical validation here.

## 1. Regions recovered by the new tensor fit

A physically plausible diffusion tensor can still give a different free-water fraction when a person is scanned twice. PIE now matches nearby sample locations across scans before examining fitted values. The comparison uses the same weaker shape penalty everywhere. **Stable** means that the calibrated control accepted both observations. **Recovered** means that it rejected at least one. Both observations must pass the new fit. These terms describe fit availability.

| Repeated scanner, 38 people each | Spatial matches | Valid at both visits | Stable pairs · error | Recovered pairs · error | Paired excess [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prisma | 1,015 | 1,007 | 733 · 6.50 | 274 · 7.72 | +1.31 [−0.15, 4.03] |
| Skyra | 1,009 | 995 | 694 · 7.61 | 301 · 10.89 | +1.78 [−0.17, 6.11] |

Errors are median absolute differences in free-water percentage points. First take a median within each person and group. For the last column, subtract those two numbers **within each person** before taking the median across people. Both intervals include zero. Recovered locations may be less repeatable, but the size and direction of the difference remain uncertain. Requiring three matches per side in each group left 17 and 18 people, with excesses of +1.12 and +1.24 points and intervals spanning zero.

A subset restricted to control failures from negative diffusivity gave a Skyra excess of +1.85 [0.14, 6.17]. The stricter bilateral analysis gave +1.43 [−1.74, 5.76]. This secondary finding is sensitive to which locations and people qualify. The same-run comparisons across scanners yielded +2.03 [−2.66, 4.70] and +2.53 [−0.86, 5.51] for all recoveries.

### Does matching locations improve regional agreement?

Each entry gives complete people and median absolute difference in points. The regional target required everyone, a median ≤3 points and an upper 95% limit ≤5. Independent placement uses all eligible locations from each scan. Matched placement uses jointly valid locations within the spatial matches.

| Comparison | Independent regions | Matched regions [95% interval] |
| --- | ---: | ---: |
| Prisma repeats | 38/38 · 2.07 | 38/38 · 2.36 [1.69, 3.39] |
| Skyra repeats | 37/38 · 2.14 | 37/38 · 3.44 [2.49, 4.50] |
| Between scanners, first run | 38/38 · 3.39 | 38/38 · 4.64 [2.56, 5.63] |
| Between scanners, second run | 37/38 · 2.02 | 37/38 · 3.35 [2.33, 4.82] |
| 500/1,500 baseline repeats | 6/7 · 4.29 | 5/7 · 2.41 [1.79, 6.13] |

Only Prisma met the target with either selection. On the 500/1,500 panel, comparing the same five people gave a change of −0.53 [−5.30, 1.30]. Matching reduced coverage and the apparent gain is uncertain. The recovered-location excess in this panel was +1.68 [−0.91, 5.60] across six people. Registration approximates anatomical correspondence. It cannot establish that two samples contain identical tissue.

## 2. Individual segmentation combined with the tensor fit

PIE evaluated frozen T1-based posterior substantia nigra masks on each diffusion grid. The two ON-Harmony comparisons share ten people. Each cell gives complete people and median absolute difference in points. The last column compares the two full-mask fits only in people with both measurements.

| Scanner panel | Calibrated control | Weaker penalty [95% interval] | Paired change [95% interval] |
| --- | ---: | ---: | ---: |
| First ON-Harmony comparison | 7/20 · 3.80 | 14/20 · 5.65 [4.73, 7.88] | 7 · +0.10 [−0.04, 0.97] |
| GE comparison | 8/10 · 5.03 | 8/10 · 4.98 [2.30, 8.26] | 8 · −0.04 [−0.06, −0.002] |

Five visits in the first comparison lacked usable calibration. The GE panel retained one missing acquisition and two failed placements in its denominator. The small improvement on the GE comparison did not bring it within the agreement target.

| Weaker fit with alternative anatomical selections | First comparison | GE comparison |
| --- | ---: | ---: |
| Interior of individual mask | 14 · 7.54 | 8 · 4.76 |
| Fixed 96 mm³ per side | 14 · 6.84 | 8 · 5.16 |
| Spatially matched individual locations | 13 · 6.22 | 8 · 3.69 |
| Independently placed posterior atlas | 15 · 1.77 | 8 · 5.95 |

For the same people, the atlas changed absolute error relative to the full individual mask by −1.56 [−4.18, −1.26] in the first comparison and +0.99 [−4.27, 2.68] on GE. A more repeatable location could still miss the intended anatomy. On the first panel, recovered locations had +6.40 [1.97, 8.88] points more disagreement across 11 people. Requiring three per side left six people and +3.82 [−0.21, 9.06]. No recovered matches were available for the GE comparison.

**Shared T1 at 500/1,500.** Six of seven people had the specified first T1 image. Only five of the 12 linked visits met the brain-coverage check. Two people provided complete individual-mask pairs, with median disagreement of 5.78 points. In a separately planned exploratory check, a second rigid registration accepted the same five visits. It moved centers by a median 1.06 mm and yielded 8.72 points of disagreement in the same two people. On the original placements, interior and fixed-volume selections gave 7.29 and 8.17 points respectively. This leaves the cause of poor placement unresolved. Neither registration was selected by its result.

## 3. Why scanner differences may vary

On B-Q MINDED, effective noise relative to local baseline signal was a median 1.6 percentage points higher on Skyra after averaging each person's two runs and taking paired differences [0.4, 2.7]. Effective noise includes drift and movement. First-to-last baseline displacement was 0.13 mm higher [−0.02, 0.39]. It misses movement between those two frames.

Spearman correlations relate the worse of the two scan-quality measurements to the absolute difference in independently placed regional estimates. All are descriptive.

| Contrast | People | Relative noise | Displacement | High uncertainty fraction | Signal residual | Baseline variability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prisma repeats | 38 | 0.37 | 0.39 | 0.37 | 0.36 | 0.46 |
| Skyra repeats | 37 | 0.38 | 0.44 | 0.35 | 0.44 | 0.39 |
| Between scanners, first run | 38 | 0.63 | 0.61 | 0.62 | 0.49 | 0.33 |
| Between scanners, second run | 37 | 0.17 | 0.16 | 0.16 | 0.13 | 0.18 |

The first cross-scanner result weakened substantially on repetition. Within each scanner the contrasts between high- and low-uncertainty locations also included zero. These observations do not justify an exclusion threshold or identify the cause of disagreement.

**Distortion check.** Only 41 of 152 runs had a reverse-encoded baseline on the same physical grid. Nine of the first 24 scheduled runs qualified for the correction experiment. Correlation between separate baseline frames held out of field fitting increased in eight of nine, with medians of 0.650 before and 0.873 after [FSL TOPUP](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/topup/users_guide/index.html). No participant had compatible reverse data for all four runs. The main B-Q estimates were unchanged. Image similarity alone cannot establish distortion accuracy or improved free-water agreement.

## 4. External estimator comparison

PIE compared its estimators with two configurations of [DIPY's free-water model](https://docs.dipy.org/stable/examples_built/reconstruction/reconst_fwdti.html) on identical input rows. DIPY is one independent software implementation. PIE supplies the diagnostic instrumentation and acceptance checks. An absolute reference is available only in simulation.

| Estimator | Eligible B-Q fits of 5,600 | B-Q usable visits of 152 | Usable visits at 500/1,500 of 14 | Noisy simulation cells passing of 36 | Largest absolute median bias, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| PIE calibrated control | 4,610 | 64 | 7 | 34 | 3.07 |
| PIE weaker log-tensor penalty | 5,565 | 151 | 13 | 36 | 2.66 |
| PIE uncalibrated linear loss | 4,493 | 55 | 7 | 32 | 3.88 |
| DIPY nonlinear least squares | 4,485 | 55 | 7 | 32 | 3.88 |
| DIPY with Cholesky parameterization | 4,485 | 55 | 7 | 32 | 3.88 |

Both DIPY configurations returned a number for all 5,600 B-Q samples. Before the near-singular safeguard, 4,493 and 5,565 respectively passed the initial checks. After it, both had 4,485 eligible fits. Those counts reflect PIE's study rules. On ON-Harmony, both DIPY variants yielded 9/20 and 8/10 complete individual-mask pairs. Calibration failures affect the calibrated methods only.

All five estimators passed all 18 noiseless examples. The weaker fit retained all 2,304 noisy examples. This comparison supplied the calibrated methods with the true noise scale and assumed the same two-compartment signal model used for fitting. Real tissue, motion and scanner reconstruction can violate those assumptions. The simulations do not establish clinical superiority.

## Decision

Keep the estimator optional. The largest gain is the ability to report previously rejected measurements. For a decisive test, freeze the pipeline and evaluate an untouched repeat cohort with at least 32 directions at each of 500 and 1,500 s/mm², multiple baseline images, verified reverse encoding, motion and eddy-current correction, and independent blinded posterior labels linked to the same scans. Assess anatomical placement and repeatability separately before judging the combined measurement.
