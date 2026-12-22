# Continuous diffusion maps, susceptibility and head rotation

22 December 2026 · [Methods and reproduction](methods.md) · [All rotation results](rotations.md) · [Prior localization work](../nigral_origin/README.md)

**A repeatable directional pattern was present around the substantia nigra. The strongest response did not consistently fall in its predicted posterior portion.** In controlled simulations a signal from neighboring tissue could follow head rotation closely enough to be mistaken for a signal from the target. The method remains experimental. No production free-water estimates or defaults changed.

## Where did the strongest signals occur?

PIE sampled a smooth three-dimensional field around the original anatomical neighborhood. It selected the strongest repeatable pattern with one half of the diffusion directions and scored that location with the other half, then switched halves. The search used the same two acquisitions throughout. The labels entered the location check after peak selection. The original crop still supplies an approximate anatomical location.

All 54 scans from 27 participants contributed both sides. Each participant contributes four selections, two direction splits on each side. Counts describe selections. Inference uses participants. The two panels were previously studied and were kept separate.

| Prespecified 6 mm radius | [Repeat visits](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) | [Two scanners](https://openneuro.org/datasets/ds004712/versions/2.0.1) |
| --- | ---: | ---: |
| Complete participants | 7/7 | 20/20 |
| Held-out peak advantage over field mean, × 10⁻³ [95%] | 23.66 [19.29, 24.03] | 13.89 [9.45, 15.76] |
| Same statistic after shuffling directions | −0.16 [−0.84, 0.36] | 0.10 [−0.45, 1.02] |
| Separation of split-half peaks, mm | 1.18 | 4.86 |
| Peak distance from predicted posterior midpoint, mm | 4.56 | 5.46 |
| In the outer 0.5 mm | 10/28 | 49/80 |
| At least 50% predicted whole-nigra occupancy | 11/28 | 14/80 |
| At least 50% predicted posterior occupancy | 1/28 | 0/80 |
| Stable and localized | No | No |

The [primary plan](plan.md) required at least 90% completion and a positive lower interval bound for held-out advantage. Both passed. Both exceeded the maximum 20% edge rate. The scanner panel also missed the 3 mm split-half separation limit. Both missed the posterior requirements of 75% majority occupancy and median distance ≤2 mm. The evidence supports repeatable directional information in the neighborhood. It leaves open whether a weaker signal also exists inside the intended region.

### Does more room to search help?

The [wider analysis](wide.md) was planned after observing the edge counts. The new 9 mm search included the full original field. It also expanded the acquired support used for smoothing. It retained the same two nuisance patterns per split and scan.

| Wider search | Repeat visits | Two scanners |
| --- | ---: | ---: |
| Peaks beyond the original 6 mm radius | 22/28 | 71/80 |
| Original edge selections now beyond 6 mm | 9/10 | 48/49 |
| In the new outer 0.5 mm | 21/28 | 58/80 |
| Selection displacement, mm [95%] | 8.72 [2.98, 10.25] | 8.80 [5.77, 9.91] |
| At least 50% posterior occupancy | 0/28 | 0/80 |

The strongest response depends on the search domain. This argues against recentering the nigra on the strongest available diffusion response. The [full comparisons](methods.md) include the unfiltered and shuffled controls. The acquisition resolution remains unchanged.

## Can a susceptibility map guide a diffusion measurement?

A [matched 7 T ex vivo dataset](https://doi.org/10.6084/m9.figshare.28211843.v1) from [Zhu et al.](https://doi.org/10.1038/s41597-025-04932-x) supplied raw diffusion data for one specimen. It supported a [cerebral peduncle transfer test](tract.md). The available tract labels may share a processing pipeline. There was no independent manual posterior nigral reference for this comparison.

Brain Dice was 0.975. Tract Dice was 0.976 with 0.155 mm between centroids. Moving the transferred mask 3 mm reduced Dice in all six directions (right 0.592, left 0.599, anterior 0.577, posterior 0.590, superior 0.515, inferior 0.530). There were 20 baseline images and 60 distinct diffusion axes.

| Tract measurement | Voxels | Effective support | Split cosine | Split product, × 10⁻³ | Cosine vs native | Relative difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native diffusion label | 1,851 | 1,851 | 0.811 | 1.311 | Reference | Reference |
| Transferred QSM label | 1,880 | 1,880 | 0.813 | 1.270 | 0.99987 | 2.25% |
| Also weighted by susceptibility | 1,880 | 1,518 | 0.824 | 1.289 | 0.99781 | 6.63% |

The technical transfer met its criteria. Weighting by quantitative magnetic susceptibility (QSM) slightly increased agreement between direction halves while worsening agreement with the native estimate. Neither this tract nor the simulated measurements validate human nigral tissue specificity.

## Can head rotation identify tissue?

The available [human diffusion pair](https://doi.org/10.18112/openneuro.ds002087.v1.0.0) had a 1.69° baseline pose difference. The [optical motion traces](https://doi.org/10.18112/openneuro.ds004332.v1.3.0) supplied no sustained 15° displacement under the prespecified fallback reference. A stable, sufficiently rotated human comparison remains open.

In [simulations](rotation.md) on 100 real manual anatomies, adding QSM improved median paired posterior overlap by 2.04 percentage points [1.63, 2.59] at 25°. The T1 + QSM estimator correctly identified 100/100 pure anatomical and 96/100 pure scanner responses. It also chose a single frame in 80/100 mixed cases and assigned 6/100 null targets to anatomy. The null limit was five. The primary rotation test failed.

The [additional experiment](ablation.md) removed one simulated source at a time. Without the exterior angular signal, all six false assignments disappeared. With the exterior signal alone, five persisted and one new error arose. [Full counts and paired controls](rotations.md) show how the result depended on placement. Following head motion alone cannot identify which anatomical structure supplied the response.

## What evidence is still needed?

A human study needs matched structural, QSM and diffusion data, independent delineation of the target and nearby structures, stable repositioned acquisitions and reliable per-volume gradient rotation. It should test a prespecified tissue estimate against neighboring tissue controls and allow mixtures to remain unresolved. The current experiments provide no clinical threshold and no validation of a nigral free-water biomarker.
