# Separating nigral and neighboring directional signals

22 December 2026 · [Methods and reproduction](methods.md) · [Full results](results.md) · [Previous spatial study](../signal_maps/README.md)

**The new estimator reduced leakage from simulated surrounding tissue. Repeat human diffusion measurements still favored nearby positions over the estimated posterior substantia nigra.** Source estimates remain experimental. No production free-water calculation or clinical interpretation changed.

## Results by question

| Question | Evidence | Decision |
| --- | --- | --- |
| Can we exclude signals from nearby structures? | Smooth spatial weighting reduced the contribution of a simulated exterior band. Adding the two named neighboring structures alone did not reliably reduce their combined contribution. | Spatial criterion failed |
| Can the model estimate a tissue response and scanner response together? | In controlled five-pose simulations the model recovered both sources in all 60 equal mixtures. It also assigned anatomy to 6 of 60 silent targets, above the limit of 3. | Ungated source criterion failed |
| Does withholding uncertain results help? | With four fixed strengths, 221 of 240 scenarios received a single correct label and 19 were withheld. All 60 unequal mixtures were withheld. | Passed only for the fixed simulation settings after the support change |
| Does it generalize to changing strengths? | Continuous ranges improved correct mixed decisions from 10 to 50 out of 60. The true class was included in 52 sets. The required count was 54. | Variable-strength criterion failed |
| Is repeatable human signal localized to the target? | All 27 participants had usable paired analyses after the support change. Displacing the measurement by 3 mm produced a larger mean repeat score in both panels. | Human localization failed |

## The anatomical model

The [Ruijin training data](https://doi.org/10.5281/zenodo.15094607) supplied 195 eligible cases. Each hemisphere contributed a map of the red nucleus and subthalamic nucleus relative to its posterior nigral center. Spatial weights preserved the predicted target and canceled the fitted neighboring profiles. An additional term accounted for smooth residual variation in tissue outside the estimated nigra. The actual manual labels from the validation cases were used to generate and score known signals, never to choose the weights. The exterior band was synthetic.

The [first model](plan.md) required a separately measurable column for both neighbors everywhere. It failed in 19 of 40 calibration cases, leaving no usable calibration. Only 36 of 60 scoring cases could be evaluated. The [follow-up](support.md) was recorded before scoring. It allowed an exactly zero nuisance column to be omitted, since its contribution to any weighted sum is already zero. The checks for every nonzero column, the target and noise gain remained intact. This restored all 40 calibration and 60 scoring cases. An empty template describes the model's sampled field. It does not prove that a structure is absent from the actual scan.

Across 60 cases, median leakage from the exterior band fell from 0.0849 to 0.0645. The paired median reduction was 0.0177 [95% interval 0.0149, 0.0224]. The median true target gain fell from 0.879 to 0.859, where one would preserve the full response. Independent noise gain rose from 0.244 to 0.308. These tradeoffs matter even with perfect gain on the estimated boundary.

## Two rotations and uncertainty

The [joint estimator](sources.md) fits two directional response matrices, one moving with the head and one fixed to scanner axes. A single orientation provides five independent measurements for ten unknowns. Two poses and three poses about the same axis each reached rank nine. The five simulated poses around two axes reached rank ten with condition number 5.20. Redundant poses allow a separate prediction check. Recovering an anatomical component still leaves open which tissue produced it.

In the 60 scoring anatomies with fixed strengths, the uncertainty rule accepted 55 silent targets, 56 pure anatomical signals, 54 scanner effects and 56 equal mixtures. All accepted decisions were correct in this specific simulation. Each anatomy contributes four related main scenarios. The [next analysis](variable.md) reused these anatomies with fresh simulated acquisitions. At 90% anatomical contribution, the range model called 42/60 purely anatomical and withheld 18. At 10% anatomical contribution it called 50/60 purely scanner, recognized seven mixtures and withheld three. A weak second component can go undetected even when a classification is issued.

## Human specificity

The [human protocol](human.md) reused [seven repeat-visit pairs](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) and [twenty scanner pairs](https://openneuro.org/datasets/ds004712/versions/2.0.1). The primary spatial weights gave stronger repeat scores than shuffling the directions. The median center advantage over six displacements was −39.47 [−39.75, −18.34] across visits and −29.86 [−33.86, −21.68] across scanners in units of 10⁻³ squared normalized angular coefficients. Both intervals favored the displaced average. Neither dataset supported a ten-parameter source decomposition. No simulated uncertainty limit was applied to a person.

## Remaining validation

The next tissue-specific test needs independently delineated local tracts as well as nigral and neighboring nuclear labels, with matched diffusion data and independently checked registration. A sufficiently varied acquisition would also allow testing multiple anatomical and scanner components. Results here support investigation of spatial leakage and weak secondary sources. They provide no validated nigral biomarker.
