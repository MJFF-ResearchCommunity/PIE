# Separation results and decision counts

[Overview](README.md) · [Methods](methods.md)

## Spatial validation

Strict refers to requiring all eight columns and local refers to the [empty-column follow-up](support.md). Prior uses the original six columns, atlas adds predicted neighboring nuclei, and smooth additionally models spatial variation outside the nigra. These tables use 60 test anatomies. Each anatomy has five poses on both sides. Leakage is the root mean square (RMS) response to a unit input over these ten measurements. Nuclei combines both squared gains before taking the root. Target is the signed mean gain and target error is RMS deviation from one. Noise gain is the RMS spatial weight norm. Entries below are medians across complete people.

| Rule | Model | Complete | Subthalamic | Red | Nuclei | Band | Target | Target error | Noise gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict | Prior | 60 | 0.0018 | 0.0254 | 0.0254 | 0.0849 | 0.8787 | 0.1371 | 0.2436 |
| Strict | Atlas | 36 | 0.0007 | 0.0203 | 0.0204 | 0.0790 | 0.8731 | 0.1409 | 0.2464 |
| Strict | Smooth | 36 | 0.0006 | 0.0087 | 0.0090 | 0.0660 | 0.8594 | 0.1528 | 0.3101 |
| Local | Prior | 60 | 0.0018 | 0.0254 | 0.0254 | 0.0849 | 0.8787 | 0.1371 | 0.2436 |
| Local | Atlas | 60 | 0.0007 | 0.0222 | 0.0222 | 0.0851 | 0.8784 | 0.1373 | 0.2441 |
| Local | Smooth | 60 | 0.0006 | 0.0100 | 0.0100 | 0.0645 | 0.8594 | 0.1528 | 0.3082 |

The strict model failed coverage. The strict paired median reduction for the two nuclei was −0.0009 [−0.0067, 0.0077] and for the band 0.0179 [0.0143, 0.0242] among 36 participants. The local rule allowed a zero subthalamic column in 27/600 test measurements. The red nucleus column was present in all 600. No previously available observation changed. The paired median reduction for the two nuclei with the atlas was −0.0013 [−0.0061, 0.0026]. The band reduction with smooth weighting was 0.0177 [0.0149, 0.0224]. The paired median is calculated within people and can differ in sign from a difference between group medians.

The predicted red nucleus profile had median spatial cosine 0.899 [0.888, 0.905] versus 0.006 after exchanging the two predicted profiles. The paired advantage was 0.893 [0.882, 0.903] using 573 side and pose comparisons in 60 people. The corresponding subthalamic values were 0.594 [0.534, 0.626], 0.002 and 0.592 [0.531, 0.623] using 398 comparisons in 59 people. Each comparison required nonempty reference and both templates. Profiles were compared per side and pose and then averaged per person.

## Joint estimation before calibration

Each cell of classification counts is ordered **silent / anatomy / scanner / mixed**. Each scene has a denominator of 60, including missing measurements. Under strict calibration only 21/40 cases were available, so no calibrated labels were issued. The initial estimator failed spatial coverage and joint recovery. The local rule passed all the joint criteria except the silent target, with six false detections against a limit of three.

| Rule | Weights | Silent target | Anatomy only | Scanner only | Equal mixture | Missing per scene |
| --- | --- | --- | --- | --- | --- | ---: |
| Strict | Prior | 50 / 10 / 0 / 0 | 0 / 60 / 0 / 0 | 0 / 0 / 48 / 12 | 0 / 0 / 0 / 60 | 0 |
| Strict | Atlas | 31 / 5 / 0 / 0 | 0 / 36 / 0 / 0 | 0 / 0 / 31 / 5 | 0 / 0 / 0 / 36 | 24 |
| Strict | Smooth | 33 / 3 / 0 / 0 | 0 / 36 / 0 / 0 | 0 / 0 / 32 / 4 | 0 / 0 / 0 / 36 | 24 |
| Local | Prior | 50 / 10 / 0 / 0 | 0 / 60 / 0 / 0 | 0 / 0 / 48 / 12 | 0 / 0 / 0 / 60 | 0 |
| Local | Atlas | 50 / 10 / 0 / 0 | 0 / 60 / 0 / 0 | 0 / 0 / 48 / 12 | 0 / 0 / 0 / 60 | 0 |
| Local | Smooth | 54 / 6 / 0 / 0 | 0 / 60 / 0 / 0 | 0 / 0 / 51 / 9 | 0 / 0 / 0 / 60 | 0 |

| Local weights | Noise alone | Split band, silent target | 75% anatomical contribution |
| --- | --- | --- | --- |
| Prior | 60 / 0 / 0 / 0 | 45 / 15 / 0 / 0 | 0 / 36 / 0 / 24 |
| Atlas | 60 / 0 / 0 / 0 | 47 / 12 / 0 / 1 | 0 / 36 / 0 / 24 |
| Smooth | 60 / 0 / 0 / 0 | 57 / 3 / 0 / 0 | 0 / 44 / 0 / 16 |

The next table shows smooth weighting with the local rule. Units are normalized signal coefficients. A and S denote recovered head-fixed and scanner-fixed amplitudes. Error combines both matrices. Reduction compares prior minus smooth error within a person. Prediction is leave-one-pose-out RMS error. The legacy decision used only the first two poses, the prior spatial weights and the earlier cosine thresholds. Legacy counts are **anatomy / scanner / unresolved**.

| Scene | A | S | Joint error [95%] | Reduction [95%] | Prediction | Legacy |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Silent | 0.0159 | 0.0089 | 0.0187 [0.0159, 0.0203] | 0.0038 [0.0029, 0.0050] | 0.0128 | 0 / 0 / 60 |
| Anatomy | 0.1058 | 0.0102 | 0.0246 [0.0232, 0.0294] | 0.0010 [-0.0010, 0.0028] | 0.0156 | 59 / 0 / 1 |
| Scanner | 0.0168 | 0.1054 | 0.0246 [0.0221, 0.0296] | 0.0019 [0.0007, 0.0026] | 0.0159 | 0 / 60 / 0 |
| Equal mixture | 0.0552 | 0.0536 | 0.0217 [0.0199, 0.0251] | 0.0018 [0.0006, 0.0036] | 0.0144 | 26 / 21 / 13 |
| Noise alone | 0.0058 | 0.0056 | 0.0081 [0.0075, 0.0085] | -0.0018 [-0.0023, -0.0013] | 0.0088 | 0 / 0 / 60 |
| Split band | 0.0136 | 0.0092 | 0.0166 [0.0146, 0.0182] | 0.0100 [0.0080, 0.0116] | 0.0124 | 4 / 0 / 56 |
| 75% anatomy | 0.0794 | 0.0285 | 0.0229 [0.0204, 0.0259] | 0.0015 [0.0004, 0.0034] | 0.0148 | 57 / 0 / 3 |

## Decisions after uncertainty calibration

Each set of counts again uses **silent / anatomy / scanner / mixed**. Accepted means exactly one compatible class. Empty and multiple sets are withheld. Covered counts all sets containing the true class, including ambiguous sets. The final column gives the fraction of accepted labels that were wrong. Each row is a repeated condition on the same 60 anatomies. Silence and the split band have zero target amplitude.

| Fixed-strength scene | Accepted labels | Accepted | Wrong | Empty | Multiple | Covered | Error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Silent | 55 / 0 / 0 / 0 | 55 | 0 | 5 | 0 | 55 | 0.0% |
| Anatomy | 0 / 56 / 0 / 0 | 56 | 0 | 4 | 0 | 56 | 0.0% |
| Scanner | 0 / 0 / 54 / 0 | 54 | 0 | 6 | 0 | 54 | 0.0% |
| Equal mixture | 0 / 0 / 0 / 56 | 56 | 0 | 4 | 0 | 56 | 0.0% |
| Noise alone | 60 / 0 / 0 / 0 | 60 | 0 | 0 | 0 | 60 | 0.0% |
| Split band | 57 / 0 / 0 / 0 | 57 | 0 | 3 | 0 | 57 | 0.0% |
| 75% anatomy | 0 / 0 / 0 / 0 | 0 | 0 | 60 | 0 | 0 | — |

The first four rows met the criteria of ≥54 covered, ≥42 accepted and ≤3 wrong in each row. The equal-mixture result depends on the narrow amplitude model. No wrong decision among accepted nominal cases is a sample observation. It does not imply zero future error.

## Varying signal strength

The [follow-up](variable.md) changed acquisition realizations, axes, noise, total strength, mixture share and exterior strength. The fixed classifier used the previously frozen point estimates. The range classifier used allowed amplitude regions and separate calibration. Both were scored on the same new observations. The first eight rows represent the four primary classes. Remaining rows test specific mixture proportions. Every mixture has two nonzero sources.

| Scene | Rule | Accepted labels | Accepted | Wrong | Empty | Multiple | Covered | Error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Silent | Fixed | 55 / 0 / 0 / 0 | 55 | 0 | 5 | 0 | 55 | 0.0% |
| Silent | Range | 54 / 0 / 0 / 0 | 54 | 0 | 6 | 0 | 54 | 0.0% |
| Anatomy | Fixed | 0 / 34 / 0 / 0 | 34 | 0 | 26 | 0 | 34 | 0.0% |
| Anatomy | Range | 0 / 56 / 0 / 0 | 56 | 0 | 4 | 0 | 56 | 0.0% |
| Scanner | Fixed | 0 / 0 / 42 / 0 | 42 | 0 | 18 | 0 | 42 | 0.0% |
| Scanner | Range | 0 / 0 / 52 / 3 | 55 | 3 | 2 | 3 | 55 | 5.5% |
| Random mixture | Fixed | 1 / 0 / 1 / 10 | 12 | 2 | 48 | 0 | 10 | 16.7% |
| Random mixture | Range | 0 / 0 / 1 / 50 | 51 | 1 | 7 | 2 | 52 | 2.0% |
| 75% anatomy | Fixed | 0 / 0 / 0 / 0 | 0 | 0 | 60 | 0 | 0 | — |
| 75% anatomy | Range | 0 / 0 / 0 / 44 | 44 | 0 | 16 | 0 | 44 | 0.0% |
| 25% anatomy | Fixed | 0 / 0 / 12 / 1 | 13 | 12 | 47 | 0 | 1 | 92.3% |
| 25% anatomy | Range | 0 / 0 / 10 / 24 | 34 | 10 | 1 | 25 | 49 | 29.4% |
| 90% anatomy | Fixed | 0 / 28 / 0 / 0 | 28 | 28 | 32 | 0 | 0 | 100.0% |
| 90% anatomy | Range | 0 / 42 / 0 / 0 | 42 | 42 | 18 | 0 | 0 | 100.0% |
| 10% anatomy | Fixed | 0 / 0 / 32 / 0 | 32 | 32 | 28 | 0 | 0 | 100.0% |
| 10% anatomy | Range | 0 / 0 / 50 / 7 | 57 | 50 | 0 | 3 | 10 | 87.7% |

The range model gained 40 correct random mixture decisions and lost none. The mixed class was covered in 52/60 cases, below 54, so the overall improvement criterion failed. Among the 51 single decisions for this class, one assigned the scanner alone. The strong imbalance tests show why error rates from a fixed design should not be transported to unknown mixtures.

Absolute amplitude errors use each case's generated strengths. Gains and losses count correct singleton decisions unique to the range and fixed classifiers respectively. The last column uses the 0.03 cutoff on both recovered amplitudes without calibration.

| Scene | A error [95%] | S error [95%] | Gained | Lost | Cutoff labels |
| --- | ---: | ---: | ---: | ---: | --- |
| Silent | 0.0170 [0.0144, 0.0179] | 0.0098 [0.0090, 0.0110] | 0 | 1 | 53 / 7 / 0 / 0 |
| Anatomy | 0.0126 [0.0100, 0.0150] | 0.0108 [0.0097, 0.0119] | 24 | 2 | 0 / 60 / 0 / 0 |
| Scanner | 0.0173 [0.0155, 0.0188] | 0.0120 [0.0109, 0.0148] | 12 | 2 | 0 / 0 / 51 / 9 |
| Random mixture | 0.0061 [0.0044, 0.0079] | 0.0052 [0.0043, 0.0073] | 40 | 0 | 0 / 5 / 6 / 49 |
| 75% anatomy | 0.0091 [0.0072, 0.0118] | 0.0027 [0.0019, 0.0035] | 44 | 0 | 0 / 36 / 0 / 24 |
| 25% anatomy | 0.0047 [0.0032, 0.0060] | 0.0087 [0.0073, 0.0110] | 23 | 0 | 0 / 0 / 31 / 29 |
| 90% anatomy | 0.0111 [0.0090, 0.0141] | 0.0037 [0.0026, 0.0052] | 0 | 0 | 0 / 60 / 0 / 0 |
| 10% anatomy | 0.0072 [0.0059, 0.0094] | 0.0107 [0.0096, 0.0134] | 7 | 0 | 0 / 0 / 50 / 10 |

## Paired human measurements

The strict atlas and smooth models lost every complete comparison. All pairs lacked at least one superior displacement and two visit pairs and three scanner pairs also lacked an anterior value. The local rule completed all 27. Prior and projected models are identical under both rules. Projected uses the two exterior angular modes from the original location. Scores are in 10⁻³ squared normalized coefficients. Differences are paired before summarizing. All four methods failed localization in both panels.

| Panel | Model | Complete | Center | Shift mean | Shuffled | Center minus shuffled [95%] | Center minus shifts [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits | Prior | 7 | 75.85 | 111.82 | 0.76 | 77.91 [51.40, 111.74] | -35.97 [-39.97, -11.86] |
| Visits | Atlas | 7 | 74.74 | 110.86 | 0.77 | 76.83 [50.74, 109.90] | -36.12 [-39.30, -11.01] |
| Visits | Smooth | 7 | 52.72 | 92.19 | 0.45 | 53.82 [37.26, 76.90] | -39.47 [-39.75, -18.34] |
| Visits | Projected | 7 | 14.37 | 15.86 | 0.23 | 13.58 [9.97, 34.33] | 6.92 [-2.94, 9.23] |
| Scanners | Prior | 20 | 60.80 | 94.17 | 0.35 | 60.04 [48.14, 81.01] | -28.34 [-31.75, -25.96] |
| Scanners | Atlas | 20 | 59.27 | 93.17 | 0.35 | 58.52 [47.00, 79.94] | -28.47 [-31.65, -26.05] |
| Scanners | Smooth | 20 | 45.11 | 79.87 | 0.48 | 46.35 [31.78, 56.93] | -29.86 [-33.86, -21.68] |
| Scanners | Projected | 20 | 8.21 | 9.86 | 0.08 | 8.46 [6.20, 12.18] | 0.05 [-2.22, 0.57] |

Smooth model, center minus each 3 mm shift in anatomical RAS. Signed left and right are physical directions on both hemispheres. Intervals are descriptive without a multiplicity adjustment. None of these offsets was used to select a new center.

| Shift | Visits [95%] | Scanners [95%] |
| --- | ---: | ---: |
| left | -63.36 [-78.71, -38.33] | -43.41 [-57.23, -21.71] |
| right | -56.72 [-66.96, -36.77] | -41.39 [-50.66, -19.87] |
| anterior | -19.91 [-32.29, -6.73] | -34.36 [-83.39, -17.04] |
| posterior | 4.91 [-2.15, 27.31] | 8.64 [0.96, 16.94] |
| inferior | -78.65 [-90.63, -49.11] | -62.37 [-86.01, -53.87] |
| superior | 6.53 [-10.73, 26.41] | 15.47 [2.01, 25.78] |
