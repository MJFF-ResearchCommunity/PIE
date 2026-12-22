# Multitissue joint estimation of nigral free-water signal

22 December 2026 · Experimental MRI methods

**The multitissue estimator passed the planned simulation checks and failed both human repeatability tests.** On 100 previously studied anatomies with newly simulated diffusion signals, the median location error fell from 1.268 to 0.451 mm relative to the earlier joint method. In human MRI the two visits differed by 4.74 percentage points and the two scanners by 5.61 points. Both exceeded the three-point limit. The estimator remains opt-in for research.

[Methods and data](methods.md) · [Simulation plan](plan.md) · [Repeat plan](repeats.md) · [Subsequent diagnostic plan](coherence.md)

## Why add a tissue component?

The [earlier estimator](../anatomical_repeats/README.md) assumed the tissue surrounding each nigra had one shared diffusion response. In simulations with a nearby fiber tract, the algorithm sometimes explained that distinct response by moving the nigral boundary. Even a correct initial outline moved.

PIE now looks for a directional pattern in voxels predicted to lie outside the nigra. When the pattern is strong enough, it sets that signal direction aside while refining the outline. It then separates the original signal into the posterior target, the remaining nigra and two surrounding components. One half of the measurements determines the weights for the other half. The extra component is inferred from measurements and has no verified anatomical identity.

## Fresh simulation results

The study used both sides of all 100 Ruijin validation anatomies and two independently perturbed acquisitions. The simulated neighboring band varied in location, shape and orientation. Its tensor orientation varied separately. The initial outlines came from T1 and quantitative susceptibility mapping (QSM). The manual reference was the posterior portion of a whole-nigra label, defined geometrically. The diffusion signals were simulated. No new people were recruited.

The joint methods allow the anatomical estimate to move. The stationary methods keep the outline fixed. The fixed sample averages at least 96 mm³ of the highest-occupancy voxels on each side. Each row shows medians over people. Lower errors are better. Center distance is in mm. The remaining errors are percentage points of modeled free-water signal fraction.

| Method | Complete / 100 | Center | Fraction | Repeat | Target | Neighbor | New target | New neighbor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multitissue joint | 100 | 0.451 | 0.997 | 1.120 | 0.436 | 0.875 | 1.254 | 1.116 |
| Multitissue stationary | 100 | 0.854 | 1.115 | 1.194 | 0.601 | 1.199 | 1.348 | 1.410 |
| Earlier joint | 100 | 1.268 | 1.358 | 1.429 | 0.836 | 1.634 | 1.636 | 1.903 |
| Earlier stationary | 100 | 0.854 | 1.119 | 1.205 | 0.589 | 1.188 | 1.344 | 1.413 |
| Fixed sample | 100 | — | 1.484 | 1.378 | 1.174 | 2.299 | 1.484 | 2.374 |

- **Fraction** measures absolute error against the known baseline fraction. **Repeat** measures the change between visits when biology was held constant.
- **Target** measures the error in recovering a five-point increase in the target. **Neighbor** measures a false target change when only neighboring tissue increased by ten points. Each uses a baseline with the same noise and placement.
- **New target** and **New neighbor** compare the second acquisition's intervention with the first acquisition's baseline. The median errors rose to 1.254 and 1.116 points with independent noise and registration. These numbers describe the more difficult comparison. The registered one-point thresholds applied to the controlled interventions.

The primary candidate passed all requirements for completeness, overall error, repeat discrepancy, response to change and improvement over the earlier models. Its median neighbor error was 0.875 points with a 95% interval of 0.763 to 1.003. The threshold applied to the median. The upper bound shows the uncertainty around that result.

### Did moving the boundary help?

Yes, when starting from the predicted T1 plus QSM outline in this simulation. Compared with multitissue estimation on a stationary outline, allowing movement reduced center error by a paired median of 0.436 mm and fraction error by 0.140 points. The extra tissue component alone gave little change in fraction error on a stationary outline. Positive reductions below favor the new joint method. Intervals are 97.5% paired bootstrap intervals.

| Comparator | People | Center reduction, mm | Fraction reduction | Repeat reduction | Neighbor reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multitissue stationary | 100 | 0.436 [0.381, 0.467] | 0.140 [0.050, 0.231] | 0.052 [0.000, 0.179] | 0.278 [0.195, 0.404] |
| Earlier joint | 100 | 0.753 [0.664, 0.849] | 0.336 [0.147, 0.557] | 0.219 [-0.010, 0.394] | 0.761 [0.568, 0.900] |
| Earlier stationary | 100 | 0.436 [0.381, 0.467] | 0.131 [0.049, 0.226] | 0.067 [-0.051, 0.183] | 0.270 [0.174, 0.383] |
| Fixed sample | 100 | — | 0.541 [0.337, 0.793] | 0.196 [0.036, 0.358] | 1.447 [1.325, 1.512] |

The fixed sample has no fitted anatomical center. Each reduction is calculated within a person before taking the median. It may differ from a subtraction of column medians.

### Additional checks

- Starting from T1 alone, the new method gave 0.587 mm center error and 1.078 points of fraction error. The human repeat tests also used T1 alone.
- With a correct manual starting outline, the new method still displaced the center by 0.254 mm, down from 1.205 mm with the earlier joint method. The stationary multitissue method maintained the exact location and had similar fraction error. An adjustment can damage a good starting position.
- On the original, previously examined simulation, joint center error fell from 1.250 to 0.435 mm and the neighbor response from 2.005 to 0.976 points.
- The new method activated the extra component in 800 of 800 baseline folds with a simulated tract. In the negative control it activated in 0 of 800, passing the prespecified screen. In that situation the rule retained the stationary three-tissue estimate. Its median neighbor error was 1.125 points. Passing this activation test does not imply that every other error met the primary threshold.

## Human repeatability

**Neither panel met the reliability target.** The target required every pair, a median bilateral absolute difference ≤3 points and the upper 95% interval limit ≤5. All previous control measurements reproduced exactly. These are the same people used in the [previous comparison](../anatomical_repeats/README.md). Each scan had its own diffusion registration. Only T1 anatomy was available for these estimates.

- **Repeat** covers seven people at two visits each with one T1 per person. Acquisitions included 15 directions at 500 and 60 at 1,500 s/mm². The echo time was 83 ms.
- **Scanner** covers 20 people scanned on two systems with separate structural scans. Each had 50 directions at 1,000 and 50 at 2,000 s/mm². The first scanner used 70.438–71.204 ms echoes and the second 89.075–98.356 ms. The fraction refers to the acquired echo. We cannot isolate a scanner effect from these protocol differences.

The absolute column measures the size of the difference between bilateral averages. Signed is the second value minus the first. Both include 95% percentile intervals. ICC(A,1) describes absolute agreement. Left and right are median absolute differences on available sides. The last column averages absolute side differences within each person before taking the median. Opposite changes on the two sides can cancel in the bilateral average.

| Panel | Method | Pairs | Absolute | Signed | ICC | Left / right | Mean of sides |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | Multitissue joint | 7/7 | 4.74 [1.30, 8.58] | -4.74 [-8.58, 0.00] | 0.41 | 2.46 / 6.96 | 4.74 |
| Repeat | Multitissue stationary | 6/7 | 6.63 [1.09, 11.04] | -6.43 [-11.04, 1.30] | -0.03 | 6.06 / 5.78 | 7.62 |
| Repeat | Earlier joint | 7/7 | 4.87 [2.96, 10.22] | -3.73 [-10.22, 2.96] | 0.05 | 2.45 / 7.46 | 4.96 |
| Repeat | Earlier stationary | 6/7 | 6.52 [1.21, 10.66] | -6.23 [-10.66, 1.50] | -0.05 | 4.90 / 4.96 | 7.30 |
| Repeat | Fixed sample | 7/7 | 5.74 [1.85, 7.75] | -5.74 [-7.75, -1.85] | 0.56 | 7.62 / 2.21 | 5.94 |
| Scanner | Multitissue joint | 16/20 | 5.61 [2.53, 22.87] | 5.09 [1.19, 22.87] | 0.17 | 8.52 / 6.33 | 7.59 |
| Scanner | Multitissue stationary | 15/20 | 9.45 [2.89, 24.87] | 6.30 [0.00, 24.87] | 0.15 | 10.31 / 7.32 | 9.45 |
| Scanner | Earlier joint | 18/20 | 8.23 [3.93, 18.33] | 6.34 [1.16, 18.33] | 0.13 | 12.41 / 8.04 | 8.75 |
| Scanner | Earlier stationary | 15/20 | 8.66 [3.02, 24.09] | 4.64 [0.00, 24.09] | 0.17 | 10.12 / 8.48 | 8.98 |
| Scanner | Fixed sample | 16/20 | 11.04 [5.74, 19.32] | 9.97 [3.47, 18.15] | -0.01 | 9.60 / 12.41 | 11.04 |

**Why the scanner median is misleading.** The new joint estimate gave a median difference of 5.61 points across 16 complete pairs. The earlier joint estimate gave 8.23 points across 18. In the 16 people with both results, the median paired reduction was −0.29 points, with a 97.5% interval from −1.86 to +2.97. This comparison cannot establish an improvement. Pair availability and the difference between a median of differences and a difference of medians both matter.

| Panel | Control | Common pairs | Median paired reduction vs control [97.5% interval] |
| --- | --- | ---: | ---: |
| Repeat | Multitissue stationary | 6 | 0.08 [-3.23, 2.95] |
| Repeat | Earlier joint | 7 | 1.38 [-1.53, 2.43] |
| Repeat | Earlier stationary | 6 | -0.30 [-3.03, 2.75] |
| Repeat | Fixed sample | 7 | -2.84 [-4.50, 6.54] |
| Scanner | Multitissue stationary | 15 | 1.99 [-2.30, 3.41] |
| Scanner | Earlier joint | 16 | -0.29 [-1.86, 2.97] |
| Scanner | Earlier stationary | 15 | -0.53 [-2.30, 2.92] |
| Scanner | Fixed sample | 15 | -0.24 [-3.11, 2.38] |

All intervals include zero. The extra component was active in every human fold. Activation indicates a detectable directional pattern under the study rule. It does not identify a specific tract. Seven of 28 repeat and seven of 71 usable scanner side estimates from the new joint method were near zero. The [methods](methods.md) report tensor failures, parameter boundaries and rejected pairs. The samples are small, lack manual posterior targets and do not establish accuracy in people.

## How selective is the detector in real scans?

We registered this exploratory control after both primary analyses. We shuffled direction order separately in every outside voxel within each diffusion strength. This preserves individual voxel values and their spread while breaking the shared directional pattern. Each observed training fold was compared with 99 shuffles.

| Panel | Original median strength | Shuffled median strength | Originals above all 99 shuffles | Shuffles that still activated |
| --- | ---: | ---: | ---: | ---: |
| Repeat | 8.44 | 4.19 | 56/56 | 5,544/5,544 |
| Scanner | 7.43 | 3.68 | 160/160 | 15,835/15,840 |

**The scans contain directional structure, but the current threshold cannot reliably distinguish it from disrupted data.** Every observed strength exceeded all of its own shuffles. Yet 21,379 of 21,384 shuffled fits also exceeded the activation threshold of 1.25. The shuffled column summarizes the median of each fold's median shuffled strength. The median within-person activation rate was 100% [95% interval 100%, 100%] in each panel. Repeated shuffles of the same data are dependent. This diagnostic cannot measure an anatomical false-positive rate.

## Implications

Modeling a directional neighbor addressed a specific source of misplacement under simulation. The simulation's clean separation between presence and absence of that signal did not carry over to the human control. The repeatability gap also remains. The next experiment should calibrate a coherence measure against within-scan shuffles on separate development data and test it on untouched, matched repeat acquisitions. Since every observed fold exceeded its shuffles, a rule that only requires that ranking would activate on the same scans and leave their measurements unchanged. Assess the estimated tissue weights, independent posterior annotations, noise and echo differences alongside detection.
