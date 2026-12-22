# Separating anatomical and scanner coordinates

[Study overview](README.md) · [Protocol](rotation.md) · [Null diagnostic plan](ablation.md)

## Motion in the available scans

Across the two [still and movement acquisitions](https://doi.org/10.18112/openneuro.ds002087.v1.0.0), the 63 common accepted b = 2,000 directions matched by scanner index had median axis separation 0° in the scanner frame and 2.29° after correcting for the measured poses. Baseline orientations differed by 1.69°. Only the still run met the stability condition. Neither imposing a computational rotation nor a short burst of actual motion supplies a second stable acquisition.

Relative separation is the RMS difference between responses predicted by the same unit tensor in two frames, divided by the RMS anatomical prediction. The table gives the median and 10th to 90th percentiles over 1,000 synthetic tensors. It estimates design sensitivity before noise, with no disease or tissue label.

| Added rotation | Median axis gap | Relative separation |
| --- | ---: | ---: |
| 0° | 2.29° | 5.43% [4.36, 6.27] |
| 5° | 3.60° | 8.18% [5.48, 9.69] |
| 15° | 10.87° | 25.07% [13.29, 29.74] |
| 25° | 19.73° | 42.54% [21.79, 49.58] |

The 0° row uses actual motion only. Each remaining row is hypothetical. In the [Copenhagen optical data](https://doi.org/10.18112/openneuro.ds004332.v1.3.0), the common absolute pose across runs was unverified. The reference was the mean pose of the first five seconds of each nodding run. Neither with nor without prospective correction did any of ten participants reach the 15° displacement for one full second on the second-averaged traces. No trace met the 15-second stability requirement. Shorter movements or rotations relative to a separate run cannot be ruled out.

## Simulated DWI on 100 manual anatomies

Use the [Ruijin whole-nigra labels](https://doi.org/10.5281/zenodo.15094607) with a geometric posterior subdivision. Each anatomy has two new acquisitions per pose comparison, with a common neutral first acquisition, 2 mm voxels, 60 directions and reordered second gradients. The exterior has an anatomical response. At the target, the scanner effect stays on the same footprint but its angular response stays fixed to the scanner. Mixtures have equal nominal contributions. A null has no target angular response. The predicted starts include registration error. The manual start uses the true mapping, so differences against it include registration and segmentation.

Every cell lists **anatomy / scanner / unresolved** classifications out of 100. No case was missing. Each classification uses both sides. In a null, either assignment is false. In a mixture, a single assignment leaves the other contribution unrecognized.

| Pose | Placement | Anatomical target | Scanner target | Mixed target | Null |
| --- | --- | ---: | ---: | ---: | ---: |
| 0° | T1 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| 0° | T1 + QSM | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| 0° | Manual | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| 5° | T1 | 4 / 0 / 96 | 1 / 6 / 93 | 2 / 3 / 95 | 2 / 0 / 98 |
| 5° | T1 + QSM | 4 / 0 / 96 | 1 / 6 / 93 | 1 / 4 / 95 | 1 / 0 / 99 |
| 5° | Manual | 0 / 0 / 100 | 0 / 1 / 99 | 0 / 1 / 99 | 0 / 0 / 100 |
| 15° | T1 | 94 / 0 / 6 | 2 / 88 / 10 | 29 / 32 / 39 | 14 / 1 / 85 |
| 15° | T1 + QSM | 97 / 0 / 3 | 3 / 92 / 5 | 23 / 33 / 44 | 7 / 0 / 93 |
| 15° | Manual | 100 / 0 / 0 | 0 / 97 / 3 | 13 / 20 / 67 | 0 / 0 / 100 |
| 25° | T1 | 100 / 0 / 0 | 3 / 92 / 5 | 39 / 37 / 24 | 16 / 0 / 84 |
| 25° | T1 + QSM | 100 / 0 / 0 | 2 / 96 / 2 | 33 / 47 / 20 | 6 / 0 / 94 |
| 25° | Manual | 100 / 0 / 0 | 0 / 100 / 0 | 31 / 37 / 32 | 0 / 0 / 100 |

The primary comparison required at least 80 correct for each pure target, no more than five assignments for the null, at least 90 complete cases in every condition, and no assignments at zero rotation. T1 + QSM at 25° missed the null criterion. At 15° the null count was seven. The rule remained fixed.

## Paired changes from adding QSM

The overlap statistic is the manual posterior fraction averaged with predicted posterior occupancy as weights, then over scans and sides. It includes the impact of mixed voxels. Values below are percentages. Gains are medians of paired differences in percentage points with 95% bootstrap intervals. The final two columns give counts correct only with QSM / only with T1.

| Pose | T1 | T1 + QSM | Manual | Paired gain [95%] | Anatomy | Scanner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0° | 50.25 | 52.05 | 56.48 | 1.98 [1.51, 2.38] | 0 / 0 | 0 / 0 |
| 5° | 50.33 | 52.17 | 56.52 | 2.05 [1.64, 2.53] | 3 / 3 | 2 / 2 |
| 15° | 50.23 | 52.08 | 56.46 | 2.06 [1.62, 2.68] | 4 / 1 | 4 / 0 |
| 25° | 50.17 | 52.09 | 56.58 | 2.04 [1.63, 2.59] | 0 / 0 | 4 / 0 |

The median center discrepancy was 1.17 mm for T1 and 0.89 mm for T1 + QSM at all four poses. Manual placement uses the reference center. The gain in simulated anatomical overlap supports a placement improvement under the specified model. A head-following signal could still arise outside the intended tissue.

## What produced false calls in the simulation?

After recording the failure, the [paired diagnostic](ablation.md) reproduced each 25° observation, then removed either the exterior directional response or the random noise while retaining an angularly silent target. All assignments below were to anatomy. All other cases were unresolved. Each cell has a denominator of 100.

| Start | Both present | Noise alone | Exterior alone | Original calls retained with exterior alone | New calls with exterior alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 16 | 0 | 18 | 16 | 2 |
| T1 + QSM | 6 | 0 | 6 | 5 | 1 |
| Manual | 0 | 0 | 0 | 0 | 0 |

At T1 + QSM, all six original errors disappeared after removing the exterior term. With noise removed, five of those six persisted and one new case appeared. Both prespecified diagnostic criteria were met. The exterior term can therefore produce most of these false assignments on its own. Noise changed which borderline cases were selected. The original six errors still count against the primary criterion. The experiment used a synthetic neighboring band and a specific noise model. It cannot establish the source of any in vivo observation.
