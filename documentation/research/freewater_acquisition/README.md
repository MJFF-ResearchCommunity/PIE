# Free-water estimates under repeat acquisitions

[Methods and reproduction](methods.md) · [Previous scanner study](../freewater_scanners/README.md) · [Imaging studies](../README.md)

**The combined drift and magnitude-noise model failed the prespecified reliability tests.** On the main panel, it produced 64 usable scan measurements among 152 acquisitions, up from 55 with uncorrected PIE. Only two of 38 people had usable results on both repeats of both scanners. This is too little information to establish cross-scanner agreement. PIE keeps the new estimator optional. No clinical cutoff or default has changed.

The study used existing research datasets with known prior results. An analysis plan was recorded locally before new extraction and fitting. There was no external registration timestamp. The comparison of alternative diffusion weightings below was planned after the main results and is exploratory.

## Matched acquisitions

The [B-Q MINDED dataset](https://doi.org/10.5281/zenodo.6473268) supplies two runs on each of two scanners per person. Both used echo time 107 ms, repetition time 8.1 s, six unweighted references and the same nominal diffusion sampling schedule. All 152 scans reproduced prior atlas placement and checked DIPY results. The four estimators below use the same posterior nigral samples. The linear-loss PIE control differs from the earlier DIPY comparator.

| Scanner | Available scans | Uncorrected | Drift only | Noise only | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prisma | 76 | 28 | 28 | 32 | 32 |
| Skyra | 76 | 27 | 27 | 30 | 32 |

The median fitted first-to-last signal change was +0.21% on Prisma and +0.22% on Skyra. Regional baseline variability changed by less than 0.01 percentage points at the median on either scanner. The effective noise scales were 9.75% and 10.46% of regional baseline. These estimates can include movement, physiological variation and reconstruction effects.

Of 5,600 sampled voxels, the control had 4,493 acceptable fits and the combined model had 4,610. Combined rejections comprised 933 negative tissue tensors, 30 parameter-bound failures, 12 solver failures and 15 invalid inputs. Among the 88 unavailable scan estimates, 20 failed on both sides, 41 on the left only and 27 on the right only. More acceptable voxels provided limited help when each side had to meet coverage requirements independently.

The combined model placed 1,293/4,610 accepted fractions (28.0%) within 0.001 of a limit, compared with 1,031/4,493 (22.9%) for the control. The exploratory breakdown found that all these estimates were near zero. A mathematically acceptable fit can leave the fraction poorly determined.

### Agreement

Each cell gives complete people out of 38 and median absolute difference in percentage points. For the primary comparison, both runs must be available on each scanner before taking scanner means. The comparisons have different usable subsets.

| Comparison | Uncorrected | Drift only | Noise only | Combined [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| **Scanner means** | 2 · 2.35 | 2 · 2.21 | 2 · 2.76 | **2 · 2.75 [0.16, 5.34]** |
| Repeat on Prisma | 7 · 1.70 | 7 · 1.71 | 9 · 3.88 | 9 · 3.88 [1.74, 8.48] |
| Repeat on Skyra | 5 · 1.56 | 5 · 1.98 | 9 · 1.98 | 9 · 1.98 [0.71, 6.62] |
| Between scanners, run 1 | 8 · 3.92 | 8 · 3.91 | 10 · 3.66 | 10 · 3.67 [1.62, 6.57] |
| Between scanners, run 2 | 3 · 2.53 | 3 · 2.48 | 4 · 5.34 | 5 · 6.31 [1.79, 8.31] |

Every comparison required 38 usable pairs, a median of at most 3 points and an upper 95% limit of at most 5. None met all three requirements. For the two complete participants the primary mean signed difference was −2.59 points and the median change in absolute disagreement against the control was +0.40 [−0.72, 1.52]. The median of the two within-scanner absolute differences averaged per person was 1.43 points, compared with 3.48 for the corresponding between-scanner differences. The median paired excess was 2.06 [0.00, 4.12]. With two people these summaries cannot distinguish scanner effects from ordinary retest variability. The small-sample intervals are especially unstable.

| Combined model | Mean signed difference | Approximate 95% agreement limits | ICC(A,1) [95% interval] |
| --- | ---: | ---: | ---: |
| Prisma repeat | −1.59 | −11.38 to 8.21 | 0.17 [−0.62, 0.43] |
| Skyra repeat | +1.88 | −6.24 to 10.00 | 0.22 [−0.52, 0.74] |
| First runs | −0.20 | −9.61 to 9.21 | 0.22 [−0.32, 0.51] |
| Second runs | +1.09 | −11.70 to 13.87 | 0.13 [−0.81, 0.50] |

## Transfer to different protocols

The [ON-Harmony](https://openneuro.org/datasets/ds004712/versions/2.0.1) comparisons reuse the previous full T1-guided regions and corrected data. The second pair contains ten people from the first. All earlier uncorrected PIE estimates and rejection counts reproduced. This is a separate analysis with different anatomy and preprocessing.

| Ordered scanner pair | Uncorrected | Drift only | Noise only | Combined [95% interval] | Matched change vs uncorrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| NOT1ACH to NOT2ING | 9/20 · 5.02 | 7/20 · 3.63 | 7/20 · 3.80 | 7/20 · 3.80 [2.39, 6.61] | −0.03 [−0.21, 0.21], n = 7 |
| NOT4GEP to OXF4GEP | 8/10 · 5.04 | 8/10 · 5.08 | 8/10 · 4.99 | 8/10 · 5.03 [2.34, 8.33] | +0.02 [−0.09, 0.56], n = 8 |

The apparent drop from 5.02 to 3.80 points largely disappears on the same people. Five NOT2ING acquisitions had insufficient temporal coverage of the unweighted frames for the registered calibration. All five remained in the denominator. The second panel retained one incompatible reverse acquisition and two failed anatomical placements. Neither panel passed. Signed differences were +2.72 and −0.41 points, agreement limits −5.83 to 11.27 and −15.44 to 14.62, and ICC(A,1) 0.32 [−0.39, 0.69] and −0.29 [−0.92, 0.46], respectively.

### Timing sensitivity

The following changes in reference timing are model-based illustrations. Rows give the median absolute difference and interval in points followed by the mean signed difference. Assumed tissue T2 is varied while all observations and masks remain fixed.

| Tissue T2 | Scanner means, n = 2 | NOT1ACH to NOT2ING, n = 7 | NOT4GEP to OXF4GEP, n = 8 |
| --- | ---: | ---: | ---: |
| 50 ms | 1.62 [0.09, 3.15] · −1.53 | 2.45 [1.28, 4.95] · −1.04 | 8.71 [4.09, 13.07] · −4.35 |
| 70 ms | 1.84 [0.11, 3.57] · −1.73 | 3.54 [2.36, 5.02] · +1.47 | 8.24 [3.83, 12.68] · −4.06 |
| 90 ms | 1.97 [0.11, 3.82] · −1.85 | 4.00 [1.85, 6.47] · +2.89 | 7.97 [3.68, 12.46] · −3.91 |

Timing was already matched in B-Q MINDED. Re-expressing both scanners on a different scale can compress their differences even when it corrects no acquisition mismatch. The assumed T2 changes the sign of the first ON-Harmony bias. Single-echo observations cannot resolve this ambiguity.

## Predicting withheld signals

The change is combined minus uncorrected normalized root mean square error. Each voxel is compared against itself. The median change within each scan is averaged across required repeats, then summarized across people. Predictions use common acceptable voxel fits and may be available where the bilateral regional estimate fails.

| Instrument | Scans contributing / placed | Common / evaluated voxels | Median change [95% interval] |
| --- | ---: | ---: | ---: |
| Prisma | 76/76 | 2,208/2,774 | −0.00016 [−0.00023, −0.00008] |
| Skyra | 76/76 | 2,208/2,826 | −0.00018 [−0.00027, 0.00003] |
| NOT1ACH | 20/20 | 1,056/1,125 | −0.00035 [−0.00048, −0.00031] |
| NOT2ING | 15/20 | 624/868 | −0.00041 [−0.00048, −0.00027] |
| NOT4GEP | 9/9 | 467/469 | −0.00019 [−0.00031, 0.00001] |
| OXF4GEP | 8/8 | 414/414 | −0.00012 [−0.00026, 0.00000] |

All median error changes were within tolerance. NOT2ING missed the scan and participant coverage requirements. Predicting the entirely withheld b = 2,800 shell improved median paired normalized error by 0.00778 on Prisma (2,232 common fits) and 0.00700 on Skyra (2,217). This extrapolation was descriptive. Predictive accuracy does not establish the correct compartment fraction.

## Known-signal checks

| Baseline SNR | Common / simulated | Uncorrected bias → combined | Uncorrected MAE → combined |
| --- | ---: | ---: | ---: |
| 40 | 1,920/1,920 | +0.95 → −0.14 | 2.70 → 2.61 |
| 15 | 1,917/1,920 | +4.95 → −0.90 | 7.59 → 7.12 |

Bias and mean absolute error (MAE) are in percentage points. The combined estimator recovered all 60 noiseless fractions to within 0.001 and passed the noisy-signal criteria. At SNR 15, the candidate had 1,918 valid fits and the control 1,917. The largest common absolute error rose from 30.86 to 42.17 points. These simulations assume the same signal family as the model. They cannot establish accuracy on human tissue.

## Exploratory shell spacing

This **post-result simulation** held the directions, number of observations and simulated noise constant. The noise scale was supplied exactly. The alternatives are hypothetical. No volunteer was rescanned.

| Diffusion weighting pair (s/mm²) | Physical fits / 768 | Fits near limits | MAE | 95th percentile absolute error |
| --- | ---: | ---: | ---: | ---: |
| 700 and 1,200, as acquired | 760 | 69 | 9.29 | 22.51 |
| 500 and 1,500 | 768 | 35 | 6.31 | 15.18 |
| 1,000 and 2,000 | 768 | 56 | 8.64 | 22.69 |

Errors in points use 760 common simulations. The wider 500 and 1,500 spacing deserves a new test with matched repeat acquisitions. It is not a validated protocol. The next study should include independently measured noise, motion and distortion correction, and multi-echo data or external relaxation measurements before interpreting timing-adjusted fractions.
