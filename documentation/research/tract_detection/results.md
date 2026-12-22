# Tract transfer, source detection and acquisition results

[Overview](README.md) · [Methods](methods.md) · [Tract protocol](plan.md) · [Weak-source protocol](weak.md) · [Pose protocol](design.md) · [Intervention protocol](ablation.md)

All 40 calibration and 60 scoring anatomies were complete for both designs and all four intervention settings. These are repeated conditions within the same cases. Unless otherwise indicated, triples give median / lower / upper 95% percentile bounds from 10,000 whole-case bootstrap resamples, seed 20261226. Intervals describe this development experiment without correction for multiple comparisons.

## Spatial transfer

| Metric, original schedule | Previous smooth estimator | With tract profiles |
| --- | ---: | ---: |
| CST gain, RMS | 0.05282 / 0.04410 / 0.05877 | 0.05185 / 0.04346 / 0.05778 |
| Peduncle gain, RMS | 0.01044 / 0.00945 / 0.01100 | 0.00034 / 0.00031 / 0.00036 |
| Mean true target gain | 0.87517 / 0.86200 / 0.88706 | 0.87476 / 0.86115 / 0.88680 |
| Target error, RMS | 0.13968 / 0.13094 / 0.16102 | 0.14000 / 0.13062 / 0.16257 |
| Noise gain, RMS | 0.30772 / 0.30410 / 0.31162 | 0.30840 / 0.30472 / 0.31240 |

The paired CST reduction was 0.001020 / 0.000930 / 0.001108. This met the prespecified positive lower bound, coverage, target and noise criteria. The peduncle is also a fitted field, so the larger reduction there cannot establish transfer. On the original schedule the peduncle and CST had nonzero support at all 600 side-by-pose evaluations. The medial lemniscus had nonzero support at only 55/600 (77/600 for the ring), with median RMS gains below 10⁻¹³ for both original estimators. Its contribution is effectively untested.

## Detecting a second source

Each entry below is the number with **both / anatomy only / scanner only / neither** detected, out of 60. The percentages denote the anatomical share of total target amplitude. A detection describes a threshold crossing. Non-detection cannot exclude a source.

| Schedule and score | Silent | Anatomy | Scanner | 10% | 25% | 50% | 75% | 90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Split | 0/2/0/58 | 0/60/0/0 | 3/0/57/0 | 3/0/57/0 | 32/0/28/0 | 60/0/0/0 | 46/14/0/0 | 4/56/0/0 |
| Original Norm | 0/2/0/58 | 1/59/0/0 | 3/0/57/0 | 3/0/57/0 | 27/0/33/0 | 60/0/0/0 | 51/9/0/0 | 5/55/0/0 |
| Original Fixed | 0/1/0/59 | 0/60/0/0 | 3/0/57/0 | 2/0/58/0 | 25/0/35/0 | 60/0/0/0 | 21/39/0/0 | 0/60/0/0 |
| Ring Split | 0/1/0/59 | 0/60/0/0 | 3/0/57/0 | 3/0/57/0 | 35/0/25/0 | 60/0/0/0 | 49/11/0/0 | 2/58/0/0 |
| Ring Norm | 0/1/0/59 | 1/59/0/0 | 3/0/57/0 | 3/0/57/0 | 34/0/26/0 | 60/0/0/0 | 56/4/0/0 | 3/57/0/0 |
| Ring Fixed | 0/1/0/59 | 0/60/0/0 | 2/0/58/0 | 2/0/58/0 | 31/0/29/0 | 60/0/0/0 | 25/35/0/0 | 0/60/0/0 |

False A and false S count people with a false detection of the specified component in either of its absence settings. Pure gives the two detection counts when each source occurs alone. Weak counts are for the minority component at 10%, 25%, 75% and 90% anatomical share, respectively.

| Schedule and score | False A | False S | Pure A/S | Weak | Missing | Decision |
| --- | ---: | ---: | --- | --- | ---: | --- |
| Original Split | 3 | 0 | 60/60 | 3/32/46/4 | 0 | Fail |
| Original Norm | 3 | 1 | 60/60 | 3/27/51/5 | 0 | Fail |
| Original Fixed | 3 | 0 | 60/60 | 2/25/21/0 | 0 | Fail |
| Ring Split | 3 | 0 | 60/60 | 3/35/49/2 | 0 | Fail |
| Ring Norm | 3 | 1 | 60/60 | 3/34/56/3 | 0 | Fail |
| Ring Fixed | 2 | 0 | 60/60 | 2/31/25/0 | 0 | Fail |

The original split score was primary. It met the pure-source and false-detection limits, but missed the 48/60 requirement at 25% and 75% and the 42/60 requirement at both extremes. The other methods also failed. The fixed cutoff was 0.03 for both components.

| Calibration setting | Split A | Split S | Norm A | Norm S |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.027916 | 0.021034 | 0.029759 | 0.020560 |
| Ring | 0.027134 | 0.020526 | 0.028365 | 0.020090 |
| No exterior | 0.018131 | 0.014045 | 0.019065 | 0.015106 |
| No noise | 0.028095 | 0.018377 | 0.028095 | 0.018377 |
| Neither | 0.016100 | 0.015113 | 0.016100 | 0.015113 |

## Acquisition at a fixed budget

Neutral alone had rank 5 and the two-pose control had rank 9. The full model needs 10. Of 16 rings, 12 met the rank and conditioning checks after deleting each pose. The four three-pose rings failed this requirement. Dashes mark undefined values.

| Poses | Tilt (degrees) | Directions per pose | Rank | Condition | Full error factor | Worst after deletion | Eligible |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | Original | 60 | 10 | 5.19563 | 0.21600 | 0.30138 | Yes |
| 3 | 10 | 100 | 10 | 11.45233 | 0.46932 | – | No |
| 3 | 15 | 100 | 10 | 7.63006 | 0.31416 | – | No |
| 3 | 20 | 100 | 10 | 5.71881 | 0.23701 | – | No |
| 3 | 25 | 100 | 10 | 4.57321 | 0.19111 | – | No |
| 4 | 10 | 75 | 10 | 11.47405 | 0.47020 | 0.69820 | Yes |
| 4 | 15 | 75 | 10 | 7.66243 | 0.31547 | 0.46707 | Yes |
| 4 | 20 | 75 | 10 | 5.76147 | 0.23873 | 0.35200 | Yes |
| 4 | 25 | 75 | 10 | 4.62554 | 0.19320 | 0.28336 | Yes |
| 5 | 10 | 60 | 10 | 11.45199 | 0.46930 | 0.58850 | Yes |
| 5 | 15 | 60 | 10 | 7.62888 | 0.31411 | 0.39313 | Yes |
| 5 | 20 | 60 | 10 | 5.71586 | 0.23689 | 0.29569 | Yes |
| 5 | 25 | 60 | 10 | 4.56711 | 0.19087 | 0.23743 | Yes |
| 6 | 10 | 50 | 10 | 11.45199 | 0.46930 | 0.54946 | Yes |
| 6 | 15 | 50 | 10 | 7.62888 | 0.31411 | 0.36735 | Yes |
| 6 | 20 | 50 | 10 | 5.71586 | 0.23689 | 0.27662 | Yes |
| 6 | 25 | 50 | 10 | 4.56711 | 0.19087 | 0.22243 | Yes |

Five and six poses at 25° tied to ten decimals. The rule selected five. Joint coefficient error averaged over the five mixtures was 0.022373 / 0.019461 / 0.025171 for the original design and 0.020011 / 0.018536 / 0.023229 for the ring. The paired reduction was 0.001147 / -0.000256 / 0.002030. The lower bound failed the positive improvement criterion. The ring changed joint detections at 10% and 90% from 3 and 4 to 3 and 2. These simulations do not justify a change in scanning practice.

## Paired human measurements

Each entry gives the median / lower / upper paired difference multiplied by 1,000. Positive means the predicted center had a higher cross-acquisition dot product. The average is taken over the six displacements within each person before estimating the median difference.

| Center minus comparator | Later visits (7/7) | Different scanners (20/20) |
| --- | ---: | ---: |
| shuffled | 53.43 / 37.16 / 76.61 | 46.31 / 31.69 / 56.85 |
| average | -39.46 / -39.88 / -18.86 | -29.77 / -34.12 / -21.89 |
| anterior | -20.06 / -32.35 / -7.16 | -34.59 / -83.51 / -17.36 |
| posterior | 4.62 / -2.12 / 27.20 | 8.70 / 0.73 / 16.89 |
| left | -62.98 / -78.53 / -39.45 | -43.88 / -57.32 / -21.41 |
| right | -56.85 / -67.29 / -37.44 | -41.95 / -50.71 / -19.81 |
| superior | 6.75 / -10.48 / 26.20 | 15.66 / 2.28 / 25.94 |
| inferior | -78.82 / -91.23 / -49.98 | -63.07 / -86.66 / -54.30 |

All 54 scans contributed. Both panels exceeded shuffled controls, and both failed the prespecified comparison with the average displacement. The inferior shift had a particularly large response in both panels. Position-dependent gain or nearby structures can influence the score. These comparisons cannot distinguish those explanations. No alternative center was selected and no pair qualified for source attribution.

## Single ex vivo control

The nearest label had Dice 0.976 against the native label. The measurement support contained 4,296 voxels and the eroded reference contained 1,003. Estimates use 60 diffusion directions and 20 baselines.

| Cerebral peduncle estimator | Cosine with interior | Relative coefficient error |
| --- | ---: | ---: |
| Nearest | 0.98987 | 28.64% |
| Fraction weighted | 0.98716 | 28.58% |
| Two regions | 0.99053 | 22.14% |

The two-region estimator passed this engineering check. There is one specimen and no independent nigral measurement.

## Follow-up interventions

These results use the original schedule and split detector. The same anatomical case, directions, target response, placement and voxel mixing are shared across rows. “No exterior” removes the angular signals from both neighboring nuclei and the CST. “Neither” removes those and additive measurement noise. Each setting was recalibrated on the same 40 cases. All primary results above stand.

| Setting | Silent | Anatomy | Scanner | 10% | 25% | 50% | 75% | 90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0/2/0/58 | 0/60/0/0 | 3/0/57/0 | 3/0/57/0 | 32/0/28/0 | 60/0/0/0 | 46/14/0/0 | 4/56/0/0 |
| No exterior | 0/0/0/60 | 2/58/0/0 | 0/0/60/0 | 1/0/59/0 | 54/0/6/0 | 60/0/0/0 | 60/0/0/0 | 19/41/0/0 |
| No noise | 0/2/0/58 | 0/60/0/0 | 3/0/57/0 | 3/0/57/0 | 34/0/26/0 | 60/0/0/0 | 54/6/0/0 | 7/53/0/0 |
| Neither | 0/0/0/60 | 0/60/0/0 | 0/0/60/0 | 7/0/53/0 | 60/0/0/0 | 60/0/0/0 | 60/0/0/0 | 10/50/0/0 |

| Setting | False A | False S | Pure A/S | Weak | Missing | Decision |
| --- | ---: | ---: | --- | --- | ---: | --- |
| Original | 3 | 0 | 60/60 | 3/32/46/4 | 0 | Fail |
| No exterior | 0 | 2 | 60/60 | 1/54/60/19 | 0 | Fail |
| No noise | 3 | 0 | 60/60 | 3/34/54/7 | 0 | Fail |
| Neither | 0 | 0 | 60/60 | 7/60/60/10 | 0 | Fail |

| Paired contrast over both 10% conditions | Mean gain (percentage points) | 95% interval |
| --- | ---: | ---: |
| No exterior minus original | 10.83 | 5.00 to 17.50 |
| No noise minus original | 2.50 | 0.00 to 5.83 |
| Neither minus original | 8.33 | 2.50 to 15.00 |
| No exterior minus no noise | 8.33 | 2.50 to 15.00 |

The direct comparison favors removing exterior signals on average under this simulation. The gain is asymmetric. Removing the exterior responses improved recovery when the scanner contribution was weak and reduced it when the anatomical contribution was weak. Interventions also change the null distributions and cutoffs, so the observed counts need not improve monotonically. Even with both removed, the attainable detection rate at the extremes was far below the registered criterion.
