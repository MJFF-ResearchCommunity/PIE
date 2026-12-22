# Signal quality and free-water fitting across scanners

[Methods and reproduction](methods.md) · [Earlier T1 transfer](../nigral_transfer/README.md) · [Research index](../README.md)

**Posterior nigral free water did not meet the scanner agreement requirements.** Sampling farther inside the predicted nigra improved containment within the manual masks on simulated diffusion grids. It did not make the original scanner measurements more consistent. The opt-in penalty reduced the number of nonphysical tensor fits slightly. PIE retains the previous defaults and physical validity requirements.

This is a locally preregistered follow-up using previous measurements and subjects. The [methods](methods.md) describe the sequence of registration and processing. There was no external timestamp. The additional scanner comparison uses a different instrument pair in ten of the original 20 participants. It does not provide independent participant validation.

## Signal quality on the primary scanners

All 40 full-region DIPY results reproduced, including missing estimates and exact voxel counts by rejection reason. Each row below gives scanner medians and the median within-person change, with a 95% participant bootstrap interval. A difference of medians need not equal a median of differences. Signal ratios and errors are percentages of the b0 reference. Changes in percentages are expressed in percentage points.

| Measure | NOT1ACH | NOT2ING | Paired change, n = 20 |
| --- | ---: | ---: | ---: |
| Echo time, ms | 70.44 | 97.97 | +27.53 [26.76, 27.53] |
| Repetition time, s | 10.54 | 4.36 | −6.19 [−6.22, −6.00] |
| Unweighted frames | 7 | 5 | −2 [−2, −2] |
| Baseline temporal CV, % | 6.00 | 8.94 | +3.27 [2.47, 3.95] |
| Absolute first-to-last b0 change, % | 6.12 | 9.54 | +3.27 [2.32, 4.59] |
| Relative b = 1000 signal, % | 48.21 | 47.18 | −1.78 [−3.01, 0.37] |
| Relative b = 2000 signal, % | 31.08 | 32.14 | +1.75 [−0.28, 4.08] |
| Normalized DIPY residual RMSE, % | 5.49 | 7.88 | +1.97 [1.55, 2.98] |
| Mean displacement, mm | 1.17 | 1.10 | −0.06 [−0.27, 0.09] |
| DIPY tissue tensor rejection, % | 0.00 | 18.35 | +14.90 [7.20, 20.64] |

There were no zero, negative or nonfinite samples in these regions. Higher temporal variability and larger model residuals occurred on the scanner with more invalid fits. Temporal CV does not isolate thermal noise. Scanner, sequence timing, frame count and other acquisition differences vary together. A fixed-composition illustration using the actual sequence timings produced a +1.52 point median change in apparent signal fraction [1.42, 1.57]. The assumed tissue relaxation times were not measured in these participants. No adjustment was applied.

## Sampling and possible partial volume

The independent evaluation lattice estimates how much of each selected region lies inside the **whole** manual nigra. The same 100 previously held-out Ruijin participants were used for each comparison. Medians and paired gains use percentages and percentage points respectively.

| Side | Full | Interior | Paired gain [95% interval] | Median voxels retained |
| --- | ---: | ---: | ---: | ---: |
| Left | 73.42% | 84.72% | +10.14 [9.25, 10.75] | 56.90% |
| Right | 69.19% | 84.05% | +11.65 [10.81, 12.92] | 55.88% |

Both sides passed the geometric criteria. All 100 cases retained at least 12 voxels per side. On actual NOT1ACH and NOT2ING acquisitions the median proportions retained were 41.28% and 41.08%. The median boundary-minus-interior differences in tensor rejection were 0.00 points [0.00, 1.35] and 0.00 [−7.18, 2.90]. The corresponding b0 CV differences were −0.04 [−0.93, 0.05] and −0.71 [−1.26, 0.0035]. This comparison found no consistent concentration of failures at the boundary. These data cannot identify CSF contamination, establish correct posterior labeling in vivo or reverse the earlier whole-mask result.

## Model behavior

All tensor comparisons use the same full-region positions. The single-tensor model only uses b = 0 and 1000. The free-water models also use b = 2000 and estimate a separate isotropic fraction. Negative eigenvalue counts are drawn from raw fits. The models differ in their inputs and assumptions, so these are diagnostic comparisons.

| Scanner | Voxels | WLS negative | DIPY negative | PIE linear negative | PIE penalty negative | DIPY rejected → penalty accepted | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NOT1ACH | 1,125 | 0 | 69 | 69 | 63 | 6 | 0 |
| NOT2ING | 1,160 | 34 | 280 | 275 | 264 | 16 | 3 |
| NOT4GEP | 469 | 0 | 1 | 1 | 1 | 0 | 0 |
| OXF4GEP | 414 | 0 | 0 | 0 | 0 | 0 | 0 |

NOT2ING also had eight DIPY fits without a nonlinear solution and one optimizer failure. PIE linear had 13 bound failures and three optimizer failures there. The penalty had 11 and one. All other rejections in the full regions were accounted for by the negative tensors in the table.

### Known fractions and withheld directions

The noiseless simulations recovered all 24 fractions with maximum absolute error below 0.000001. Both fits were physical on all 768 signals at each noisy level. Errors are in percentage points.

| Simulated baseline SNR | Linear bias | Penalty bias | Linear MAE | Penalty MAE | Allowed MAE increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 | +0.71 | +0.92 | 2.35 | 2.40 | 0.50 |
| 15 | +5.78 | +6.99 | 7.43 | 8.13 | 1.00 |

The penalty stayed within both tolerances but increased bias and absolute error. This simulation uses the same signal family as the model and cannot demonstrate biological accuracy.

The prediction check refit both PIE models after withholding every fifth direction within each shell. Changes are medians of within-voxel differences, then within-scanner medians. An increase above 0.005 in normalized RMSE would fail. The support column reports common physical fits under the reduced training data.

| Scanner | Scans | Common / selected voxels | Median change [95% interval] |
| --- | ---: | ---: | ---: |
| NOT1ACH | 20 | 1,055 / 1,125 | +0.000095 [−0.000092, 0.000246] |
| NOT2ING | 20 | 862 / 1,160 | +0.000047 [−0.000434, 0.000402] |
| NOT4GEP | 9 | 467 / 469 | +0.000018 [−0.000428, 0.000377] |
| OXF4GEP | 8 | 414 / 414 | +0.000040 [−0.000091, 0.000189] |

All four scanners met the predictive tolerance on available scans. This tests prediction of unseen directions. It cannot establish fraction accuracy.

## Scanner agreement

The prespecified candidate combines the penalty with interior sampling. Each panel requires every pair to be usable, median absolute difference ≤3 points and a 95% upper limit ≤5 points. Missing values remain in the denominator. Comparisons show absolute differences on available pairs in percentage points. Changes relative to full DIPY use only people with complete results under both methods. Negative changes favor the alternative. Only a comparison with all participants and a negative upper limit could establish superiority.

### NOT1ACH and NOT2ING

| Model, region | Pairs | Median [95% interval] | Matched change [95% interval], n |
| --- | ---: | ---: | ---: |
| DIPY, full | 9/20 | 5.02 [2.03, 8.25] | Reference |
| DIPY, interior | 9/20 | 6.76 [3.63, 9.87] | +1.80 [0.51, 2.08], 8 |
| PIE linear, full | 9/20 | 5.02 [2.03, 8.25] | Within 0.001 of zero including interval, 9 |
| PIE linear, interior | 9/20 | 6.76 [3.63, 9.87] | +1.80 [0.51, 2.08], 8 |
| PIE penalty, full | 9/20 | 5.29 [2.33, 8.59] | +0.27 [−0.17, 0.57], 9 |
| **PIE penalty, interior** | **9/20** | **6.93 [3.27, 10.41]** | **+1.85 [0.14, 2.40], 8** |

The candidate was available on 18 and 9 scans respectively. Among its nine complete pairs, the mean signed difference was +6.02 points, approximate 95% agreement limits −8.48 to +20.52 and ICC(A,1) 0.079 [−0.275, 0.439]. The matched change was unfavorable. The people with usable pairs differed between methods.

### NOT4GEP and OXF4GEP

One OXF4GEP visit had forward and reverse phase directions on different axes (`j-` and `i`) and 58 versus 56 slices. The release contained no compatible replacement. The visit was retained as unavailable under the original preprocessing requirements.

Both scans of another participant failed the central T1 similarity check. Repeating registration reproduced both failures. All 17 remaining visits met bilateral coverage criteria under each method.

| Model, region | Pairs | Median [95% interval] | Matched change [95% interval], n |
| --- | ---: | ---: | ---: |
| DIPY, full | 8/10 | 5.04 [2.40, 8.52] | Reference |
| DIPY, interior | 8/10 | 4.84 [1.41, 9.33] | −0.20 [−1.19, 2.33], 8 |
| PIE linear, full | 8/10 | 5.04 [2.40, 8.52] | Within 0.001 of zero including interval, 8 |
| PIE linear, interior | 8/10 | 4.84 [1.41, 9.33] | −0.20 [−1.19, 2.33], 8 |
| PIE penalty, full | 8/10 | 5.06 [2.41, 8.61] | +0.034 [0.003, 0.094], 8 |
| **PIE penalty, interior** | **8/10** | **4.87 [1.43, 9.47]** | **−0.23 [−1.49, 2.27], 8** |

Among the eight complete pairs the candidate had a mean signed difference of +0.02 points, approximate 95% limits −16.79 to +16.82 and ICC(A,1) −0.485 [−1.117, 0.406]. The ICC is the untruncated variance-component estimate. Its negative value and wide interval indicate poor evidence of reproducible individual differences. A mean difference near zero concealed considerable variation.

Timing was available for all ten pairs. Median echo times were 68.00 and 69.75 ms, while repetition times were 4.90 and 8.00 s. The illustrative relaxation calculation gave a +4.69 point paired shift [4.48, 4.89]. No causal interpretation follows from this sensitivity calculation.

| Measure | NOT4GEP, n = 9 | OXF4GEP, n = 8 | Paired change, n = 8 |
| --- | ---: | ---: | ---: |
| Unweighted frames | 6 | 6 | 0 [0, 0] |
| Baseline temporal CV, % | 5.66 | 5.68 | −0.19 [−1.75, 0.19] |
| Absolute first-to-last b0 change, % | 6.54 | 4.95 | −1.64 [−3.51, 0.40] |
| Relative b = 1000 signal, % | 47.86 | 47.99 | +0.36 [−1.58, 2.08] |
| Relative b = 2000 signal, % | 29.55 | 29.82 | +0.17 [−0.62, 0.93] |
| Normalized DIPY residual RMSE, % | 4.48 | 4.97 | +0.20 [−0.53, 0.62] |
| Mean displacement, mm | 0.72 | 0.75 | +0.06 [−0.10, 0.18] |
| DIPY tissue tensor rejection, % | 0.00 | 0.00 | 0.00 [0.00, 0.00] |

Every sampled signal was positive and finite. The interior retained median proportions of 50.98% and 43.48%. Median boundary-minus-interior tensor rejection was zero points on each scanner and the CV contrasts were +0.10 [−0.76, 0.42] and −0.54 [−1.11, 0.29] points. Nearly all tissue tensors were physically admissible, yet disagreement still exceeded the target.

## Implication

The sampling rule improved geometric containment in a controlled test. Neither a cleaner geometric selection nor a larger number of physically admissible fits establishes repeatable signal fractions. The next informative comparison would vary signal quality within a scanner while matching echo time, repetition time and direction count across scanners. Repeat acquisitions, measured noise and manual boundaries on registered images would help separate fit instability from alignment and acquisition effects. The present results do not support clinical thresholds or scanner-specific corrections.

## Data credits

- Wang F, Xiao B, Liu M, et al. [Foundation-Model-Driven Parkinson’s Disease Auto Diagnosis Challenge (PDCADxFoundation)](https://doi.org/10.5281/zenodo.15094607). Zenodo, 2025.
- Wang F, Xiao B, Liu M, et al. *Harnessing Foundation Models for Parkinson’s Disease Diagnosis from Multimodal MRI: The PDCADxFoundation Challenge and Comprehensive Dataset Analysis*. Listed by the [challenge organizers](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) as under review at Medical Image Analysis, MEDIA-D-26-04385, 2026.
- We thank the participants and teams of [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712](https://openneuro.org/datasets/ds004712/versions/2.0.1). No images, subject-level measurements or weights are distributed.
