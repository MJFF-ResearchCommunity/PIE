# Joint anatomical and diffusion signal estimation

22 December 2026 · Synthetic experiments · Research use

**Joint estimation passed its prespecified simulation checks.** It reduced median center error from 0.500 to 0.266 mm and median absolute water-fraction error from 1.90 to 1.07 percentage points relative to the earlier tissue separation method. The uncertainty-aware estimator and tilted reconstruction each missed part of their decision rule. The software remains opt-in. These results do not establish accuracy in people, scanner reliability or clinical usefulness.

The [previous experiments](../spatial_signal/README.md) showed that even a modest anatomical error could undermine tissue separation. Here we allowed the measured diffusion signal to refine an approximate outline. We limited the change in location and size and split the measurements in half. Each half estimated the correction used to extract the opposite half. This prevents a measurement from choosing its own outline.

## Study design and correction

We generated a curved target and three kinds of neighboring tissue with a known signal. Each anatomy was observed at two slice positions. The **fresh panel** used 64 evaluation anatomies and 64 different calibration anatomies. The generators and scanner settings are assumptions. We use “routine” and “stress” to name two simulated conditions. Neither is a measured distribution from a hospital.

An initial run revealed a simulation error. Moving the scene left the starting anatomical estimate behind. The initial median discrepancy was 1.06 mm in the routine condition, exceeding the planned 0.50 mm. That run and its calibration were invalidated. We recorded a [correction](correction.md) before generating the fresh panel, fixed the shared geometry helper and now verify the offset for every case. We also repeated the entire protocol on the originally specified cases after correction. Both panels gave the same three decisions. Only the fresh panel determines the conclusions. The local archive preserves the invalid outputs separately.

## How to read the comparisons

- **Fraction** is absolute error in the free-water signal fraction at 90 ms echo time, in percentage points. This is a signal measurement. Its relationship to a physical volume fraction depends on the model.
- **Signal** is root mean squared error across 70 frames as a percentage of the true unweighted target signal. **Position** measures the absolute change in estimated fraction between two positions with independent noise.
- **Target** is the error in recovering a true five-point increase. **Neighbor** is the false target change when only surrounding nonfluid tissues increase by ten points. The controlled comparisons reuse noise and residual motion across states. **New target** and **New neighbor** repeat these checks with independent noise, motion and distortion. Starting anatomical errors remain shared.
- Results are medians over anatomies, with each anatomy contributing its two-position average or paired position difference. Smaller errors are better. A paired reduction need not equal a difference between group medians.

## 1. Joint estimation passed

One 2 mm isotropic stack was used per position. The fixed control used the 12 eligible voxels with highest anatomical occupancy. The previous separation method estimated tissue contributions on a 1 mm lattice. The matched control used the new spatial sampling operator with the original outline. It isolates the value of the update.

| Method | Center (mm) | Signal | Fraction | Position | Target | Neighbor | New target | New neighbor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 96 mm³ | 0.500 | 1.38 | 1.44 | 1.65 | 0.69 | 1.19 | 1.49 | 1.85 |
| Previous separation | 0.500 | 1.39 | 1.90 | 1.81 | 0.09 | 0.23 | 1.82 | 1.72 |
| Matched prior, no update | 0.500 | 1.34 | 1.75 | 1.72 | 0.12 | 0.23 | 1.80 | 1.80 |
| Joint | 0.266 | 0.99 | 1.07 | 1.37 | 0.10 | 0.22 | 1.42 | 1.43 |

The paired median reduction in absolute fraction error was **0.727 points** versus previous separation (adjusted interval 0.388 to 1.029) and **0.564 points** versus the matched control (0.209 to 1.138). Against fixed selection the reduction was 0.250 points (−0.087 to 0.656). The fixed-control margin was met, but the evidence does not establish superiority over fixed selection.

The favorable controlled response needs context. The false change attributed to neighboring tissue rose from 0.22 to 1.43 points with independent noise and movement. This comparison includes the effects of fresh acquisition errors. It cannot isolate anatomical spillover alone. Under stress, joint fraction error rose to 2.90 points and the false response with independent errors reached 2.63 points.

## 2. Calibrated uncertainty improved coverage but failed the score criterion

The robust weights account for uncertainty in anatomical position, target size and blur. A separate calibration set established how far the estimate could fall from truth relative to the modeled uncertainty. We required intervals to cover both positions in at least 58 of 64 anatomies, remain at most 12 points wide at the median and improve a score penalizing interval width and missed values. Smaller scores are better.

| Method | Fraction error | Width | Positions covered | Both positions covered | Median score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 1.07 | 4.24 | 110/128 | 46/64 | 4.48 |
| Robust, nominal interval | 1.16 | 4.71 | 112/128 | 48/64 | 4.90 |
| Robust, calibrated | 1.16 | 8.11 | 128/128 | 64/64 | 8.24 |

The calibrated intervals met the width and coverage limits. Their median score increased, so the method failed the full comparison. Under stress, the calibrated robust intervals covered both positions for 55 of 64 anatomies and widened to 14.66 points.

A [subsequent diagnostic](intervals.md) calibrated the ordinary joint estimates without changing spatial weights. These intervals covered 63 of 64 fresh anatomies at both positions with median width 6.78 points. They also covered 63 of 64 in the corrected original panel at width 7.27 points. This finding merits a new prospective comparison. It does not change the primary decisions.

## 3. Combining a tilted acquisition with reconstruction failed to beat simpler controls

These comparisons used two 2 × 2 × 3 mm acquisitions. The second view either repeated the first angle or tilted the slice plane by 45°. All designs used the same number of frames. The fixed-angle control used the same reconstruction as the candidate.

| Method | Signal | Fraction | Position | Target | Neighbor | New target | New neighbor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same-angle repeat | 0.94 | 0.98 | 0.98 | 0.12 | 0.24 | 1.21 | 1.33 |
| Tilt and ridge only | 1.79 | 1.50 | 0.97 | 1.43 | 2.33 | 1.61 | 2.18 |
| Tilt and pooled separation | 0.91 | 0.94 | 1.21 | 0.11 | 0.21 | 1.19 | 1.14 |
| Tilt and reconstruction | 0.97 | 1.06 | 1.21 | 0.10 | 0.18 | 1.31 | 1.26 |

The combined tilted estimator gave no conclusive fraction improvement over the same-angle repeat or pooled tissue separation. It also missed the adjusted fraction criterion against ridge reconstruction alone. Its paired signal error was slightly higher than the same-angle control. The particular tilt and reconstruction tested here offer insufficient evidence to justify changing acquisition practice.

## Scope

All tested methods yielded complete estimates in the two corrected panels. Both the simulator and the estimated spatial prior use the same family of anatomical shapes. The prior knows the target orientation and bend and the solver receives the simulated noise scale. Real anatomy, imperfect registration, motion within an acquisition and uncertainty in scanner calibration could all change the results. The next validation should vary anatomy beyond this shape family, re-estimate anatomical placement independently at each visit, then assess unseen expert posterior labels and real repeat acquisitions.

See [methods, paired intervals and reproducibility](methods.md) and the [original protocol](plan.md).
