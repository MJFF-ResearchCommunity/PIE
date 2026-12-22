# White matter tracts and weak directional signals

22 December 2026 · [Methods and reproduction](methods.md) · [Full results](results.md) · [Previous study](../tissue_separation/README.md)

**Explicit tract modeling reduced simulated leakage slightly. Human repeat measurements still showed stronger agreement at nearby positions than at the estimated posterior substantia nigra.** PIE cannot yet attribute this directional signal to nigral tissue. The methods are opt-in research tools. The production free-water estimate is unchanged.

| Question | Finding | Decision |
| --- | --- | --- |
| Can PIE suppress neighboring white matter? | Across 60 scoring anatomies, the median paired reduction in gain from a separate corticospinal tract map was 0.00102 (95% bootstrap interval 0.00093 to 0.00111). Baseline median gain was 0.05282. | Passed the simulation criterion. The transfer was small. |
| Is the human signal localized? | In 7 repeat-visit and 20 cross-scanner pairs, the target beat shuffled gradients but lost to the average of six 3 mm displacements in both panels. | Failed in both panels. |
| Does fractional occupancy help in a labeled tract? | In one ex vivo cerebral peduncle, two-region separation reduced coefficient error from 28.64% for the nearest label and 28.58% for fractional averaging to 22.14%. | Passed within this specimen. The reference and estimate share voxels. |
| Can PIE detect a minor component? | Both contributions were detected in all 60 equal mixtures. With one contributing 10%, only 3/60 or 4/60 had both detected, depending on which was weaker. | Failed. A missed component could still be present. |
| Does a new rotation schedule help? | A five-pose ring lowered the theoretical error factor by 11.6% at the same gradient budget. The interval for the measured reduction in simulated error included zero. | Failed the improvement criterion. |

## What limits detection?

In a separately planned simulation, removing angular signals from neighboring tissue improved joint detection at the two 10% extremes by 10.8 percentage points on average. Removing noise alone gained 2.5 points. The difference favored removing surrounding signals (8.3 points, 95% interval 2.5 to 15.0), driven by the weak scanner component. Detection of a 10% anatomical contribution actually fell from 3/60 to 1/60 when surrounding signals were removed. With both interventions, only 7/60 and 10/60 passed. These are separately recalibrated comparisons under controlled conditions.

The intervention retained errors in the estimated target, spatial mixing and differences between poses. A changing response to the same target across poses could mimic a second source. This explanation remains to be tested. None of the simulations establishes tissue identity in humans, and the human pairs cannot separate head-fixed and scanner-fixed sources.

The [tract](plan.md), [detection](weak.md) and [acquisition](design.md) protocols were recorded locally before scoring. The [intervention protocol](ablation.md) was recorded after those findings and before scoring the interventions. Earlier results on the same anatomical cases and measured panels were known. These are development studies with local records, without independent registration or external confirmation.
