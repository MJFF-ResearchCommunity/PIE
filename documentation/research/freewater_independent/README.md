# Can PIE place the sample and measure nigral free water on independent scans?

**PIE can extract signal more consistently from scans it previously struggled to process. Anatomical accuracy is still unresolved.** On 14 unused visits from known participants, the two-mask rule made all seven pairs measurable, up from one. In an independent cohort all 22 pairs were measurable under both rules. The full sample missed the manual containment target in three new anatomical cases under every coordinate interpretation tested.

The immediate decision is to retain the new checks as research tools. The clinical defaults and thresholds are unchanged. No cohort here can validate a posterior free-water estimate against independent posterior outlines and the full acquisition protocol in the same people.

[Methods and local registration](methods.md) · [Data, eligibility and acknowledgments](sources.md) · [Earlier failure analysis](../freewater_mechanisms/README.md)

## What the search found

We verified 8,845 subject b-value paths in 36 candidate OpenNeuro releases. These represent 1,012 different file contents. A search that required both diffusion strengths in the same file had missed the Hormone Health Study. Checking across separate series found repeats in 22 new participants. None of the 36 releases yielded a verified repeat panel with at least 32 distinct directions at both 500 and 1,500 s/mm², multiple true b0 images and a matched reverse acquisition.

For the anatomy question we found three people with expert drawings and two related template drawings. The labels cover the **whole** substantia nigra. A posterior sample should be inside that structure. Even complete containment cannot establish that it sits in the correct posterior subregion.

## Three people with independent manual outlines

[Alkemade and colleagues](https://doi.org/10.21942/uva.14216504.v2) supplied three 7 T scans with left and right whole-nigra delineations drawn using susceptibility contrast. We predicted locations using only the matched structural MRI. We then simulated two positions at each of two diffusion resolutions. Each side had to contain at least 96 mm³ and at least 75% of the selected volume had to fall inside the corresponding manual nigra in both positions.

**The original exact-grid comparison stopped on all three cases.** All three predicted regions were saved before loading the masks. The manual and structural MRI headers disagreed. No case could be scored under the registered exact-grid requirement. This was a reference geometry failure. It gave no estimate of accuracy.

We then registered a separate sensitivity analysis before reading mask values. The largest disagreement at an image corner was 0.3951 mm. We kept the same predictions and the same mask voxels. We compared the two scanner coordinate mappings in the NIfTI files (sform and qform) with direct voxel correspondence. The last column counts the same individuals passing under every interpretation.

| Spacing and selection | Mask sform | Mask qform | Matching indices | Pass all three |
| --- | ---: | ---: | ---: | ---: |
| 2 mm full | 0/3 | 0/3 | 0/3 | **0/3** |
| 2 mm fixed volume | 2/3 | 2/3 | 1/3 | 1/3 |
| 2 mm uncertainty-aware core | 2/3 | 2/3 | 2/3 | **2/3** |
| 2.5 mm full | 0/3 | 0/3 | 0/3 | 0/3 |
| 2.5 mm fixed volume | 1/3 | 1/3 | 2/3 | 1/3 |
| 2.5 mm uncertainty-aware core | 1/3 | 1/3 | 1/3 | 1/3 |

**All individual samples were large enough.** For the full 2 mm rule, the lowest same-side containment per person ranged from 50.4% to 69.0% over people and coordinate interpretations. The best result still fell below 75%. The 2 mm core, which concentrates voxels toward the interior of the predicted tissue, had a worst result of 55.7% across the same comparisons. For the full predicted structure the median center distance was 1.05–1.25 mm depending on coordinates. A close center can coexist with poor containment near a boundary.

No method met the required three of three. The 2 mm core is a candidate for replication. This comparison cannot establish the correct header interpretation or whether the signal originates specifically in the posterior nigra. It involved three anatomical examples, simulated voxel grids and no acquired diffusion images from those people.

## Independent repeated diffusion scans

The [Hormone Health Study](https://doi.org/10.18112/openneuro.ds005360.v1.0.1) provided the two requested diffusion strengths in separate sequences. We tested the first two scheduled visits in all 22 participants with each visit's own structural scan. Both rules covered every proposed location in **44/44 scans**, with **22/22 complete pairs**. The smallest sample on either side was 130.3 mm³, above the 96 mm³ requirement. No visits were gained or lost. This supports technical feasibility on this acquisition. The original mask already had complete coverage, so this cohort cannot demonstrate a coverage advantage.

Every visit had one measured baseline (b0), six distinct 500 directions and 16 distinct 1,500 directions. All 44 had a nonzero direction entry on that baseline. PIE set each of those direction vectors to zero while keeping the measured baseline signal. The same acquisition did not have enough data for the registered free-water model. We therefore measured three signal ratios.

| Signal ratio | Median absolute difference between visits | 95% bootstrap interval |
| --- | ---: | ---: |
| 500 divided by b0 | 2.45 points | 0.97–3.34 |
| 1,500 divided by b0 | 1.32 points | 0.86–4.12 |
| 1,500 divided by 500 | 1.69 points | 0.80–4.44 |

A difference of one point means a change of 0.01 in that ratio. These intervals describe variation in the estimated median. There was no signal pass threshold. The scans sample different menstrual phases, and acquisition scaling can differ across series. The differences can include biology as well as measurement error. There are no paired manual nigral masks here.

The first implementation stopped all 44 records at a gradient check because it required a b0 in each file. We documented the error before looking at signal outcomes, checked the measured reference across the two files, retained all original gradient checks and reran all 44 visits. See the [correction record](methods.md#corrections-and-provenance).

## Previously unused visits in seven known participants

This [second set of visits](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) tests the two-mask rule proposed after the [earlier placement investigation](../freewater_mechanisms/README.md). The rule requires two separate estimates of brain coverage and positive measured signal. It keeps all proposed sample locations fixed.

| Outcome | Original brain mask | Two masks and signal checks |
| --- | ---: | ---: |
| Supported and measurable visits | 4/14 | 14/14 |
| Complete pairs | 1/7 | 7/7 |
| Median absolute difference in free-water signal fraction | 3.37 points, one pair | 2.74 points (95% interval 1.03–3.00) |
| Withheld 1,000 shell error relative to b0 | 5.24%, one pair | 5.46% (5.23–6.12%) |

- **Coverage passed.** Ten visits were recovered and none were lost. All 803 proposed voxels had usable observations and valid fits. The two masks each covered every proposed voxel. The original mask excluded the entire sample on at least one visit.
- **Repeat agreement passed in this panel.** All seven pairs were measurable. The median was below 3 points and the upper interval bound was below 5. Visits took place between interventions, and both visits used a shared structural reference. Real biological change and shared placement can affect these differences.
- **Improvement in precision remains unproven.** Only one person was measurable under both rules. That person's change in absolute error was zero, as expected for identical sampling. The remaining six pairs add information on feasibility. Comparing the two columns' medians as a treatment effect would mix different groups of people.
- **Earlier missing anatomy.** An alternate T1 linked the two previously unmeasurable baseline scans. The original mask supported one. The two-mask rule supported both and produced two measurements. These are separate descriptive results. The earlier report retains its original denominator and conclusions.

Each scan had 15 distinct 500 directions and 60 at 1,500, seven b0 images and no verified compatible reverse acquisition. The full design requires at least 32 directions at **each** shell. A low prediction error on a withheld shell does not prove that the fitted compartments are correct.

## External manual templates

We used [Xiao et al.'s hand-drawn labels](https://doi.org/10.18112/openneuro.ds002016.v1.0.0) on two versions of the same population template. Neither counts toward the individual test. The table gives the lowest fraction of the sample inside the correct manual nigra over both sides and positions. Every rule failed. The target was 75% with at least 96 mm³ per side throughout.

| Grid and selection | Asymmetric template | Symmetric template | Smallest side volume across templates |
| --- | ---: | ---: | ---: |
| 2 mm full | 38.5% | 16.8% | 120 mm³ |
| 2 mm fixed | 45.3% | 17.0% | 96 mm³ |
| 2 mm core | 36.0% | 19.0% | 96 mm³ |
| 2.5 mm full | 36.1% | 22.8% | 93.75 mm³ |
| 2.5 mm fixed | Missing side | Missing side | 0 mm³ |
| 2.5 mm core | Missing side | Missing side | 0 mm³ |

Manual volumes, left and right, were 474 and 516 mm³ on the asymmetric template and 492 and 543 mm³ on the symmetric template. Predicted whole-structure centers differed from the manual centers by 1.76 and 2.02 mm, and 5.44 and 1.91 mm, respectively. Both rigid registrations just cleared the 0.40 similarity threshold (0.415 and 0.420). In the unshifted 2.5 mm grids the full left sample contained six voxels on each template. Fixed and core selection required seven. The missing side still fails when its opposite side can be measured. These tests cannot separate registration error from segmentation differences or differences between manual definitions.

## What would settle the question?

The most informative next comparison would measure the same repeat scans twice, once at independently drawn posterior regions and once at PIE's locations. Keep the model and signal processing fixed. Use two readers blinded to visit, diagnosis, computed fractions and model locations, retain both outlines and measure agreement between readers. Pair this with at least 32 distinct axes per shell, distributed b0s and a compatible reverse acquisition. This separates variation that remains at expert locations from variation introduced by the automatic placement step. A true cross-scanner test also needs the same participants on different scanners.

No matched independent posterior labels, fully sampled 500/1,500 repeat validation or new test of cross-scanner agreement was completed here. The [previous scanner discrepancies](../freewater_mechanisms/README.md) remain open.
