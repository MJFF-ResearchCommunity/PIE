# Can PIE measure posterior nigral free water consistently on repeat scans?

**The requested acquisition remains untested.** A search of public data found no verified human series combining the 500 and 1,500 s/mm² shells, 32 or more different directions per shell, multiple unweighted images (b0s), repeat visits, a matched reverse phase-encoding acquisition and manual substantia nigra outlines. The closest new series had seven b0s and enough directions at 1,500, but only 15 at 500. PIE returned usable bilateral measurements at both visits for **three of seven people**. All seven were required.

Two separate studies address different parts of the problem. One measures repeatability in real diffusion scans. The other uses manual anatomy to test voxel selection on simulated grids. The people in these studies are different. Neither study measures the accuracy of an individual's free-water fraction.

[Methods, registration and reproduction](methods.md) · [Previous acquired-shell study](../freewater_preprocessing/README.md) · [Literature review](../freewater_preprocessing/literature.md)

## What data were available?

The [OpenNeuro catalog](https://openneuro.org/) yielded 1,987 summaries. PIE probed 553 studies and read 621 representative b-value tables from 170 of them. Seven studies had at least one table with entries near both shell values. **No sampled table** reached 32 measurements in each band and two actual zeros. This first check counts measurements, before excluding duplicate directions. Some studies had no accessible table in the sampled paths. A study can contain other protocols.

| Resource | Relevant observations | What can be tested |
| --- | --- | --- |
| [Subramanian et al., ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) | 14 unique baseline scans, 7 b0s, 15 and 60 distinct axes. No verified matching reverse reference or manual nigral labels. | Effect of multiple reference frames on fitting. Prediction of an unused shell. |
| [San Diego, ds005664 v1.1.2](https://doi.org/10.18112/openneuro.ds005664.v1.1.2) | Previously examined repeats with a linked opposing reference. One b0 in the fitted series and 15 directions per shell. No paired manual labels verified. | Earlier evidence on joint motion and distortion correction. Excluded from the new repeat study. |
| [Ruijin PDCADxFoundation](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) | 100 previously examined validation cases with reviewed whole-nigra outlines on quantitative susceptibility maps (QSM). | How much of a proposed sample falls inside the correct anatomical structure. No measured diffusion repeats. |

## Seven new repeat pairs

[Hoy and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4312191/) found low model error with 32 directions at each of 500 and 1,500 in simulations. [Henriques and colleagues](https://samuelstjean.github.io/downloads/Henriques_et_al_2017.pdf) also studied that choice. The present acquisition is asymmetric. Extra high-shell directions cannot supply the missing low-shell measurements.

PIE used the same motion correction, atlas placement and measured diffusion signals across fits. Only the number of b0s entering the fit and the optional drift and magnitude-noise model changed. The endpoint was the absolute difference in estimated free-water **signal fraction** between visits, in percentage points. Smaller is better.

| Fit | Usable visits | Complete pairs | Median difference [95% interval], points | Physically valid voxel fits |
| --- | ---: | ---: | ---: | ---: |
| First b0 | 6/14 | 2/7 | 1.38 [0.89, 1.86] | 799/976 |
| All seven b0s | 7/14 | 3/7 | 1.51 [1.06, 3.04] | 797/976 |
| Seven with drift and noise calibration | 7/14 | 3/7 | 1.46 [0.87, 3.22] | 814/976 |

**Every fit missed the registered completeness requirement.** The intervals describe only two or three complete pairs. Comparing the medians directly mixes different participants. On the two common pairs, the median change from using all b0s was −0.095 points [−0.353, +0.164]. On three common pairs, calibration changed the error by −0.052 [−0.185, +0.183]. These differences are too uncertain to support a repeatability benefit.

**Why measurements were missing.** All 14 scans passed the initial placement checks. For each seven-reference approach, five scans fell below 80% valid voxels on both sides and two additional scans fell below it on the right alone. No scan failed solely for having fewer than three usable voxels on a side. Invalid tissue tensors were the most frequent reason for voxel rejection. The extra 17 valid fits with calibration did not restore a complete pair. A whole-brain registration check cannot exclude local misalignment.

**What improved.** PIE withheld all 15 measurements at 1,000 s/mm² from the fit. On common valid voxels across the seven participants, calibration reduced median normalized prediction error from 4.001% to 3.948%. The median paired change was −0.031 points [−0.053, −0.016]. Using seven references alone versus one gave +0.004 [−0.009, +0.011]. These comparisons include scans with some valid voxels but inadequate bilateral coverage. Better signal prediction can coexist with biased estimates of the underlying compartments.

## Manual anatomy and simulated shifts in scan position

[Ofori and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4840947/) used small manually drawn regions, with readers blinded to visit, study group and free-water values. PIE tested automated selection independent of the diffusion signal and manual mask. The manual outlines here cover the whole substantia nigra. A voxel inside the outline could still be too far anterior.

A sample qualified only if **both sides at both simulated positions** contained at least 96 mm³ each and at least 75% of the selected volume fell within the same-side manual outline. The full selection includes every voxel with at least half its volume in the predicted posterior region. The interior rule requires more predicted coverage. After that rule left too few voxels at 2 mm, a separate exploratory test selected a fixed volume from the best-covered voxels.

| Prediction inputs and simulated spacing | Full selection | Interior only | Fixed volume | Worst containment, full → fixed | Change with position, full → fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| QSM, neuromelanin MRI and T1, 2 mm | 12/100 | 0/100 | 79/100 | 68.7% → 80.4% | 7.51 → 9.88 points |
| Same three inputs, 1.5 mm | 28/100 | 37/100 | 88/100 | 71.8% → 85.0% | 3.13 → 2.99 points |
| T1 only, 2 mm | 5/100 | 0/100 | 38/100 | 62.8% → 72.5% | 5.49 → 9.48 points |
| T1 only, 1.5 mm | 6/100 | 39/100 | 52/100 | 62.5% → 76.2% | 2.76 → 3.86 points |

Worst containment is the median of each person's minimum over sides and positions. Position sensitivity is the median absolute change between positions, averaged over sides per person. At 2 mm, the three-input interior rule achieved 84.8% median worst containment but only seven voxels at the median minimum, below the required 12. The fixed-volume approach improved containment while increasing sensitivity to position at 2 mm. At 1.5 mm, the three-input result is encouraging. These grids use the original anatomical labels. They cannot reproduce the signal loss, distortion or noise of a real higher-resolution acquisition.

## What would resolve the remaining uncertainty?

Prioritize a same-participant study with two independently positioned acquisitions, balanced directions, distributed b0s, a verified opposing phase reference and blinded posterior outlines at each visit. Keep the signal model fixed while comparing manual, atlas and individual regions. If expert regions also fail, investigate acquisition and fitting before further changing placement. Report inter-reader agreement and count every planned pair. The fixed-volume method remains experimental. No clinical default or acceptance threshold changed.
