# Can structural MRI improve where PIE samples the substantia nigra?

**A second MRI contrast improved placement on an existing 100-person benchmark. It still fell short of the required 90 passes, and the improvement did not transfer consistently to external references.** All new methods remain opt-in research tools. PIE's default sampling and free-water estimation are unchanged.

The substantia nigra is small enough that moving a diffusion voxel can change what tissue it contains. We asked whether PIE could choose better voxels in the back of this structure. Quantitative susceptibility mapping (QSM) provides additional anatomical contrast. The new method uses it with T1-weighted MRI to rank the voxels available from the original T1 segmentation.

## How often did the sample land inside the manual outline?

We reused all 100 [Ruijin validation cases](https://doi.org/10.5281/zenodo.15094607). Prior benchmark outcomes were known. These are method-development results. The ranker learned from a separate set of 195 cases. We required at least 96 mm³ per side and at least 75% of the selected volume inside the **same-side whole nigra**, on both sides at both simulated grid positions. The table reports passes out of 100. Every scheduled comparison was measurable.

| Selection | 2 mm | 2.5 mm | Median of each person's lowest containment at 2 mm |
| --- | ---: | ---: | ---: |
| Existing T1 core | 52 | 36 | 75.57% |
| T1 confidence alone | 59 | 42 | 76.93% |
| T1 plus QSM, primary method | **79** | **56** | **82.23%** |
| T1 plus QSM with a shared shift, exploratory | 83 | 61 | 82.53% |

At 2 mm, adding QSM rescued 27 cases and lost no previous passes versus the core. The median within-person improvement in lowest containment was **4.43 percentage points** (95% bootstrap interval 3.67 to 5.37). The median paired change in sensitivity to grid position was effectively zero. This met the prespecified improvement criteria. T1 confidence alone gained nine and lost two, with a median change of zero (0 to 0.73), missing those criteria. The difference between two group medians can differ from the median of the paired changes.

At 2.5 mm, QSM gained 20 passes and lost none. The paired change was 4.23 points (2.51 to 5.37), with median position sensitivity decreasing by 0.54 points. T1 alone gained six and lost none, with a paired median change of zero (0 to 0). The coarser grid uses seven voxels per side (109.375 mm³) versus twelve (96 mm³) at 2 mm. Both the resolution and effective sample volume differ.

## What limits placement?

We registered two more questions after seeing the initial results.

1. **Could perfect selection fix the remaining cases?** We used the manual answer to calculate the best possible containment in the original pool. At 2 mm, even this optimistic calculation could pass only 92 people. Eight of the 21 QSM failures require changing the available voxels. For the other 13, a better ranking is theoretically possible. At 2.5 mm the ceiling was 70. The 90-person target is unreachable there by ranking alone.
2. **Does moving the predicted structure help?** A single QSM-guided displacement moved both sides together in 22 cases. The largest shift was 0.94 mm. Four more people passed at 2 mm and five more at 2.5 mm, with no lost passes. Two and four of those gains, respectively, exceeded the original pool's limits. At both resolutions the median paired change and its interval were zero. The shift failed the improvement rule.

A whole-nigra score can rise by moving toward the front. In a descriptive check, we split each manual side at its median front-to-back coordinate. Of the 22 displaced cases at 2 mm, whole-nigra containment rose in 21 and fell in one. Containment in the estimated back half rose in ten and fell in twelve. At 2.5 mm the corresponding counts were 14 higher and one lower for the whole, eight higher and seven lower for the back half. These counts use the lowest score per person. The geometric split has no independent expert confirmation.

### Did the main QSM result also hold in the back half?

After the shift analysis we registered one more exploratory comparison. We kept all the original selections fixed and used the same geometric split. The unshifted QSM results against that split were already known. The T1 comparisons were new. The table gives changes in each person's lowest overlap with the estimated back half, relative to the original T1 core. The 75% whole-structure threshold does not apply to this check.

| Resolution and method | Higher / lower / tied | Median paired change, percentage points (95% interval) |
| --- | --- | ---: |
| 2 mm, T1 confidence | 46 / 30 / 24 | 0.00 (0.00 to 1.27) |
| 2 mm, T1 plus QSM | 89 / 5 / 6 | **+4.50 (3.73 to 5.20)** |
| 2.5 mm, T1 confidence | 31 / 25 / 44 | 0.00 (0.00 to 0.00) |
| 2.5 mm, T1 plus QSM | 86 / 7 / 7 | +3.71 (2.46 to 4.46) |

This supports further study of the unshifted QSM rank. Both this estimate and the main containment score use the same whole-nigra drawing, so they share errors.

## Does the method transfer?

The two new external references are group atlases with different annotation methods. The three AHEAD participants were previously examined. Neither atlas adds individual patients. The table reports the lowest observed or expected containment over the required checks at 2 mm.

| External reference | Core | T1 confidence | T1 plus QSM | With shift | Best possible in original pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| [AHEAD](https://doi.org/10.21942/uva.14216504.v2), three people | 55.73% | 63.40% | 74.13% | 74.13% | 80.47% |
| [CIT168](https://osf.io/jkzwp/), left side, three observer averages | 54.85% | 57.69% | — | — | 70.15% |
| [MuSus-100](https://github.com/SMILE-Lab-ShanghaiTech/MuSus-100_Atlas), one multimodal atlas | 12.00% | 11.07% | 21.07% | 55.33% | 32.20% |

- **AHEAD** retained the [original grid discrepancy](../freewater_independent/README.md). At 2 mm, QSM passed three of three under either physical header and two of three when aligned by voxel index. All three automated rules therefore passed two of three across all conventions. The shift moved no one. At 2.5 mm the core, T1 confidence and QSM passed one, two and one, respectively. The theoretical limits were three and two at the two resolutions.
- **CIT168** had no matched QSM in this test. The right side comes from reflection and warping, so we scored only left reader averages. The full candidate pool scored 42.94% at 2 mm. At 2.5 mm the full, core and T1 scores were 43.48%, 53.87% and 55.51%. Even using the answers gave a minimum of only 61.71% at 2.5 mm.
- **MuSus-100** passed the global T1 alignment check (similarity 0.511, floor 0.40), yet localized the target poorly. Its 2.21 mm shift changed which voxels could be selected and surpassed the old ceiling. It still failed. At 2.5 mm the core, T1, QSM and shifted scores were 5.37%, 17.83%, 19.54% and 53.26%, with an original ceiling of 22.06%. Good global alignment alone cannot verify the local anatomy. These data cannot isolate registration error, image contrast and annotation differences.

## What remains unvalidated?

The expanded [acquisition search](sources.md) added 23,518 b-value paths. Across both rounds we checked 32,363 paths in 171 releases. We could verify **no fully sampled human 500/1,500 repeat series**. No new confirmatory free-water reliability estimate was computed. The two grid positions above are simulations on structural images.

QSM also informed several reference drawings. Agreement may reflect shared image contrast. A label for the whole structure cannot establish posterior accuracy. The priority is an independent cohort with blinded, side-specific posterior outlines on matched structural MRI, with repeat diffusion acquisitions for a separate reliability test. A future method should check local midbrain alignment and allow the starting segmentation to change before it ranks voxels. Preserve a held-out site and freeze the new method before scoring.

See [methods and reproducibility](methods.md) and [reference provenance and acquisition search](sources.md).
