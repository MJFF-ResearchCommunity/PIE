# Spatial origin of directional diffusion contrast

22 December 2026 · [Primary plan](plan.md) · [Fixed-filter follow-up](filter.md) · [Methods and reproduction](methods.md) · [Previous angular tests](../directional_quality/README.md)

**A directional pattern learned outside the predicted substantia nigra was weaker in its predicted core in both datasets. The remaining repeatable pattern did not localize reliably to the posterior nigral outline.** These results support treating the exterior pattern as a possible contaminant. They do not identify a specific tract, establish that the signal comes from nigral tissue or rule out a nigral contribution. The free-water estimator and production settings remain unchanged.

The distinction matters because the [earlier detector](../multitissue/README.md) learned from voxels with at least 95% estimated outside tissue. It demonstrated angular structure in the surroundings. Anatomical studies have also raised concerns about nearby peduncular tissue being included in nigral imaging regions, for example [Vaillancourt et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2677508/). The current test asks how the spatial pattern changes across a T1-derived outline and whether a distinct component repeats at the expected location.

## Where does the surrounding pattern appear?

PIE learned the strongest variation with diffusion direction across exterior voxels in one acquisition. It measured the same angular pattern independently in two halves of the other acquisition, then exchanged the two scans. This high-shell quadratic representation is related to the earlier detector and targets its spatially varying signal. It does not recover an identical waveform for every earlier detection.

All 14 visits from seven people and 40 scans from 20 other people contributed both sides. At the primary diffusion weighting, the exterior, boundary and core had adequate support in 28/28 and 80/80 side acquisitions. The respective median voxel counts per side were 137.25, 35.75 and 28.50 for visits and 136.38, 36.63 and 28.50 for scanners, after averaging within each person.

**Units throughout the results below are 10⁻³ of squared baseline-normalized angular coefficients** unless otherwise stated. These are signal measures, not tissue fractions. Intervals are whole-person 95% bootstrap intervals. The core-minus-exterior comparison is paired, so its median need not equal the difference of the two displayed medians.

| Cohort and shell (s/mm²) | Outside ≤5% | Boundary 20–60% | Core ≥80% | Core minus outside [95%] |
| --- | ---: | ---: | ---: | ---: |
| Visits · 1,500 | 59.82 | 45.51 | 9.62 | −50.20 [−54.37, −44.60] |
| Scanners · 2,000 | 32.34 | 49.11 | 22.16 | −11.31 [−20.09, −0.63] |
| Visits · 500 | 31.05 | 19.74 | 7.38 | −23.16 [−27.49, −20.30] |
| Scanners · 1,000 | 38.95 | 43.01 | 12.59 | −27.14 [−30.33, −17.27] |

The percentages describe estimated whole-nigra occupancy. Attenuation passed the planned rule on both primary panels and the lower shells had the same sign. The pattern peaked at the boundary on the high-shell scanner panel. The data do not show a uniform decline at every step. The first exterior mode explained a median 61.4% and 54.5% of centered exterior angular variation, respectively.

For **all angular patterns together**, core minus exterior power was −35.27 [−41.10, −26.37] across visits and −3.52 [−14.05, +25.89] across scanners. The scanner result therefore does not establish that all direction-dependent signal weakens inside the outline. After shuffling the gradient labels, the transferred pattern had near-zero power. Core minus exterior was +0.77 [+0.13, +1.49] and −0.84 [−1.87, +0.49]. Signed products can be negative.

## Is the residual signal specific to the posterior nigra?

PIE estimated the posterior response while accounting for the remainder of the predicted nigra and smooth variation outside. It then removed the two strongest exterior angular patterns learned in one acquisition from **both** response vectors and evaluated agreement across scans. It repeated the calculation with the scans reversed. A high score means the remaining angular pattern repeats. It does not identify its source.

| Primary result | Visits, n = 7 | Scanners, n = 20 |
| --- | ---: | ---: |
| Repeat score without removal | 75.85 | 60.80 |
| After one pattern removed | 70.74 | 22.82 |
| After two removed [95%] | 14.37 [10.38, 32.47] | 8.21 [7.23, 12.15] |
| At or above 1.60 | 7/7 | 18/20 |
| Shuffled median and count | 0.23 · 0/7 | 0.08 · 1/20 |
| Mean of six displaced scores, median across people | 17.32 | 13.41 |
| Paired center advantage [95%] | +5.47 [−5.46, +8.41] | −4.20 [−6.37, −1.79] |
| Spatial criterion | Failed | Failed |

All six control outlines were displaced by 3 mm. The prescribed comparison requires the lower interval limit for center advantage to be positive in both panels. At the lower shell, center advantage was +4.71 [−2.92, +10.20] across visits and +1.59 [+0.83, +3.72] across scanners. The lower-shell analysis cannot rescue a failed primary result.

### Did moving the filter affect the comparison?

The primary analysis recomputed exterior patterns at each displacement. A separate [secondary plan](filter.md) fixed those patterns at the original outline while moving only the spatial weights. All original center scores reproduced exactly. Every person had all six comparisons.

| Paired center advantage with fixed filter | Visits [95%] | Scanners [95%] |
| --- | ---: | ---: |
| No removal | −35.97 [−39.97, −11.86] | −28.34 [−31.75, −25.96] |
| One pattern removed | +23.31 [+12.19, +32.43] | −0.42 [−2.32, +4.43] |
| Two removed | +6.92 [−2.94, +9.23] | +0.05 [−2.22, +0.57] |
| Change from moving filter, two removed | +0.83 [−0.38, +1.92] | +3.82 [+1.35, +5.09] |

Holding the filter fixed reduced the apparent scanner advantage of shifted outlines to approximately zero. Both cohorts still failed the anatomical specificity criterion. One mode favored the original position across visits alone. The [directional comparisons](methods.md) are exploratory and no shift was selected to move a mask.

## How well did the method work with a known source?

The 100 [Ruijin validation anatomies](https://doi.org/10.5281/zenodo.15094607) provided real manual boundaries. Diffusion signals were simulated. Each row counts people above the repeat threshold out of 100. Each starting anatomy had complete observations in every scene.

| Simulated source | T1, unfiltered | T1, one removed | T1, two removed | T1 + QSM, two | Manual, two |
| --- | ---: | ---: | ---: | ---: | ---: |
| No directional signal | 0 | 0 | 0 | 0 | 0 |
| One neighboring pattern only | 18 | 0 | 0 | 0 | 0 |
| Three exterior patterns only | 41 | 7 | 0 | 0 | 0 |
| Target only | 100 | 95 | 81 | 97 | 100 |
| Target and neighbor | 100 | 100 | 89 | 99 | 100 |

All simulation safeguards passed. Adding the fixed-filter location requirement retained the same counts in the last three columns. Suppressing exterior variation also lost some genuine target responses. A true tissue response aligned with a discarded direction can disappear, and an artifact that has exactly the same form as tissue would still be detected. Zero false calls in these scenarios cannot guarantee zero leakage in human scans.

## Interpretation and next test

The two human panels are reused development data. Their boundaries were predicted from T1 and [previously missed anatomical targets](../nigral_transfer/README.md). Neither provides independent manual diffusion-space labels. The head rotations were too small for the [planned scanner-versus-anatomy test](../coordinate_transfer/README.md). The simulations neither recreate all scan artifacts nor supply ground truth for these people.

A stronger test would obtain independently drawn boundaries from matched contrast-sensitive structural imaging, verify their registration to each diffusion scan and repeat the same directional measurements at deliberate, measured head rotations with varied gradient order. Prespecify adjacent tract controls and measure both loss of true signal and residual leakage. Until then the residual remains unlocalized, and these results do not validate a posterior nigral free-water fraction.
