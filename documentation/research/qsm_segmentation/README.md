# QSM-guided segmentation of the substantia nigra

22 December 2026 · Experimental method · Reused benchmark

**PIE drew the whole structure more accurately, but the small posterior sample still depended on where the simulated slices fell.** The two-contrast model passed the planned whole-structure test. The 2 mm placement test missed both its improvement criterion and its target of 90 passes in 100 people. The method remains opt-in. It has no established clinical accuracy or cross-scanner free-water reliability.

## What changed

The [previous method](../nigral_placement/README.md) used quantitative susceptibility mapping (QSM) to rank voxels inside a T1-derived mask. If the initial mask excluded the right tissue, ranking could never recover it. PIE now uses matched T1 and QSM to draw the boundary first. A second model uses local image features, nearby scores and adjacent slices to refine the outline. It can include tissue outside the T1 mask. Neither stage needs diffusion measurements or a neuromelanin-sensitive scan at prediction time.

We trained on 195 separate Ruijin cases and tested all 100 people in the previously examined validation set. All 100 had bilateral predictions. Prior benchmark results informed the study design. The intervals below describe this benchmark and do not account for repeated method development.

## Whole-structure agreement

Dice measures how closely two outlines overlap, from zero for no overlap to one for identical masks. The table reports the median of each person's average across sides. An individual pass also requires sufficient overlap on each side, accurate centers and at least 75% of the predicted posterior portion inside the corresponding manual whole-nigra label.

| Anatomical segmentation | Median Dice (95% interval) | Individual passes |
| --- | --- | ---: |
| Previous T1 | 0.792 (0.779–0.806) | 35/100 |
| T1 and QSM | **0.869 (0.859–0.874)** | **77/100** |
| Earlier three-contrast model including neuromelanin, descriptive | 0.855 (0.850–0.862) | 84/100 |

The median paired Dice gain over T1 was **0.076** (0.060–0.085). The new model gained 42 individual passes and lost none. It also passed both group spatial checks. Median left and right center errors were 0.56 and 0.54 mm. Median posterior containment was 85.23% and 83.56%. Median absolute volume errors were 36.89 and 40.89 mm³. In a subsequent breakdown, all 23 individual failures missed the containment criterion. None missed the Dice or center thresholds.

## Will a fixed-volume sample land inside the reference?

These are simulated grids on structural images. Each person needed at least 75% same-side whole-nigra containment on **both sides at both positions**. The first grid was centered. The second was rotated 10° with a half-voxel offset along each grid axis. Each row uses the same physical positions and the same volume rule. All 100 comparisons were complete at each spacing.

| Selection method | 2 mm passes | 2.5 mm passes | Median lowest containment at 2 mm |
| --- | ---: | ---: | ---: |
| Previous T1 mask and QSM ranking without a shift | 79 | 56 | 82.23% |
| New mask with original ranking | 87 | 62 | 83.33% |
| New mask and new ranking | **88** | **65** | **84.33%** |

At 2 mm the full method gained nine passes and lost none versus the previous method. The median paired gain in lowest containment was **0.70 percentage points** (0.00–2.07). The required lower bound was strictly positive. Sensitivity to position improved by a median 0.50 points (change −0.50, interval −1.67 to −0.27). The geometric posterior proxy changed by +0.03 points (0.00–0.97). Fifty people improved on that proxy, 37 worsened and 13 tied. A geometric split of a whole label cannot establish accuracy against an expert posterior outline.

At 2.5 mm the full method gained 16 passes and lost seven. The median paired gain was 1.14 points (0.00–1.94). Median change in position sensitivity was effectively zero (−0.40 to +0.37). The proxy change was zero (0.00–0.69). Each 2 mm sample contained 12 voxels per side (96 mm³). Each 2.5 mm sample contained seven (109.375 mm³), so effective volume also changed.

A reference-only calculation asked whether any selection from the candidates could pass. This upper bound rose from 92 to 97 people at 2 mm. Five of eight formerly impossible cases became possible and the model recovered one. At 2.5 mm the upper bound rose from 70 to 84, with 17 newly possible, three newly impossible and nine recovered. The manual answers never determine the deployed choices.

## Transfer checks

The same model used the existing anatomical transforms without local adjustment. These examples had been used in earlier studies. They provide descriptive checks only.

- **AHEAD** retained the [unresolved reference header discrepancy](../freewater_independent/README.md). The lowest bilateral Dice across participants and views increased from 0.605 to 0.666. At 2 mm all three passed under either physical header and two passed under index alignment. Thus two of three passed across all interpretations, unchanged from the previous method. The worst containment was 74.53%. At 2.5 mm one of three passed and one lacked an adequate sample. The header sensitivity analysis cannot clear the original strict geometry failure.
- **MuSus-100** represents one group atlas. Bilateral Dice increased from 0.182 to 0.339, yet minimum containment fell from 21.07% to 8.33% at 2 mm and from 19.54% to 8.00% at 2.5 mm. Even the new reference-only upper bounds were only 43.47% and 44.80%. In a subsequent diagnostic, the centers were 4.21–4.69 mm from the reference and volumes were 1.27–1.37 times the reference. Translating each prediction toward its known manual center reduced mean Dice to 0.290. A simple translation did not resolve this mismatch. These data cannot isolate errors in registration, contrast or label definition.

## Why the grid mattered

The following analyses were registered locally after the primary results. The original criteria and predictions stayed fixed. At 2 mm, 74 people passed both native and grid checks, three passed only the native check, 14 only the grid check and nine neither. Relative to mask replacement alone, reranking gained three passes and lost two. Nine of the 12 placement failures still had a theoretically adequate selection. Eleven failed only on the combined rotated and offset grid. One failed at both positions.

To separate the effects, we tested eight combinations. The in-plane offset was 1 mm along **each** in-plane axis. The slice offset was 1 mm along the third axis. Each cell gives passes out of 100, followed by median worst-side containment.

| Rotation | In-plane offset | Centered in slice direction | Shifted in slice direction |
| --- | --- | ---: | ---: |
| 0° | No | 99 (94.00%) | 84 (82.37%) |
| 0° | Yes | 100 (94.50%) | 86 (83.23%) |
| 10° | No | 100 (94.33%) | 87 (83.30%) |
| 10° | Yes | 100 (94.83%) | 88 (84.33%) |

**75 of 100** passed all eight positions. Comparing the two levels of each factor within people, the median effect on worst-side containment was −10.59 points (−11.97 to −9.72) for the slice offset, +0.58 (+0.18 to +1.12) for rotation and +0.58 (+0.08 to +1.02) for in-plane offset. Mean differences in pass rate were −13.50, +1.50 and +1.00 points respectively. The median individual pass-rate differences and intervals were all zero.

We then rescored the same 800 placements with more subpoints per voxel. This checked whether a central point falling on a boundary explained the result.

| Sampling lattice | Passed all eight | Gained / lost vs original | Paired slice effect in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| 5³, primary scoring | 75 | — | −10.59 (−11.97 to −9.72) |
| 6³ | 77 | 4 / 2 | −10.79 (−11.69 to −9.85) |
| 12³ | 77 | 4 / 2 | −10.75 (−11.68 to −9.79) |

The two finer schemes agreed exactly on unrotated grids. Their maximum absolute side-level difference on rotated grids was 1.24 points. Boundary counting changes some individual classifications. The group penalty persisted. The simulation measures overlap with discrete labels and cannot measure a scanner's slice profile or establish biological variability.

## Interpretation

The whole-mask result supports further evaluation. Most of the increase in pass count appeared with mask replacement alone. The remaining sensitivity suggests evaluating local alignment and sample stability across plausible slice offsets before relying on any single grid. QSM also contributed to the reference outlines, which can favor shared-contrast agreement. The next independent test needs paired images and blinded, side-specific posterior labels from a new source. A separate repeat-acquisition study must measure free-water reliability.

See [methods, controls and sources](methods.md) and the [original study plan](plan.md).
