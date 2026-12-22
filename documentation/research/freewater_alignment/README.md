# Nigral placement, motion and susceptibility correction

**A change in how PIE selects tissue improved manual-mask containment at 2 mm. Combining motion and distortion correction also improved baseline consistency on common tissue. Important reliability targets remain unmet.** These are opt-in research methods. No default estimator or clinical interpretation has changed.

[Methods and reproduction](methods.md) · [Earlier study of recovered measurements](../freewater_sources/README.md)

This study separates three questions. Where does a sample fall relative to a manually outlined structure? How consistent are repeated images? How closely does the estimated free-water fraction repeat? The panels answer different questions and must be interpreted separately. The plans were recorded locally before the corresponding comparisons. They reuse previously examined data.

## Does the selected tissue stay inside the nigra?

We tested 100 frozen T1 predictions against the [Ruijin challenge](https://doi.org/10.5281/zenodo.15094607) manual whole-nigra labels. Each side was sampled twice at different grid positions. For each person we kept the worst of those four containment percentages. The original selection ranks posterior occupancy. The new selection favors sites likely to remain within the same predicted nigra under a small positional error. Both use identical candidate voxels and sample volumes.

| Sampling grid | Original worst containment, median | New median | Within-person change [95% interval], points | People meeting all four requirements, original → new |
| --- | ---: | ---: | ---: | ---: |
| 2 mm | 72.5% | 75.6% | +4.00 [3.33, 4.87] | 38 → 52 of 100 |
| 2.5 mm | 69.0% | 71.6% | +1.77 [0.00, 2.97] | 28 → 36 of 100 |

At 2 mm, 82 people improved on their worst measurement, 16 newly met the 75% criterion at every position and two lost that status. All 100 had sufficient tissue volume. The registered improvement criterion passed. The requirement of 90 adequate people did not. At 2.5 mm, 14 people gained and six lost adequate status. The lower interval limit was zero.

Changing grid position still affected which tissue was selected. Median absolute changes in containment, averaged over sides, were 9.48 versus 9.60 points at 2 mm and 6.00 versus 4.29 at 2.5 mm. Whole-nigra containment cannot determine whether the selected tissue belongs specifically to the posterior subregion. This was a sampling simulation with real labels, without matched diffusion acquisitions.

## Does the T1 prediction land in the right place on real scans?

In [ds006072](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) six of seven people had the specified shared T1 image. All three approaches below accepted the **same five of 12 linked visits**, leaving two of seven complete pairs. The 95% brain-coverage check was unchanged. The entries below use the same two complete people and show absolute free-water repeat differences in percentage points.

| Anatomical mapping | Full posterior selection | Original fixed volume | New selection |
| --- | ---: | ---: | ---: |
| Original rigid | 5.78 | 8.17 | 5.75 |
| Local T1 refinement | 4.28 | 2.60 | 5.75 |
| Exploratory phase-axis adjustment | 5.40 | 5.81 | 5.29 |

The local T1 refinement moved the sampling map by a median 1.72 mm. Its paired median change in in-brain coverage was 0.00 points [−0.50, 10.05]. No approach restored a failed placement. Two complete pairs are insufficient to choose among these methods.

The exploratory phase-axis adjustment used local anatomical edges without a measured distortion field. In a separate check on ten people with fields from [B-Q MINDED](https://doi.org/10.5281/zenodo.6473268), three had a smaller center discrepancy and seven were unchanged. The median paired change was 0.00 mm [−0.56, 0.00]. This failed the prespecified improvement rule. The field-derived comparison shares the same T1 predictions and can only check spatial mapping.

## Did motion and distortion correction help?

Among 38 B-Q MINDED participants, ten had a same-scanner repeat pair with compatible reverse-encoded images on both runs. Four pairs were from Prisma and six from Skyra, with no participant shared between those groups. The 20 runs include two from the earlier nine-run pilot. These are within-scanner repeats acquired at 700 and 1,200 s/mm² for the fitted shells.

**Distortion.** Image correlation on frames withheld from field estimation improved in 17/20 runs, including 8/8 Prisma and 9/12 Skyra runs. Averaging both runs per person first, median correlation rose from 0.640 to 0.894. The median paired change was +0.213 [0.089, 0.274]. The overall technical criterion passed. The smallest correlation of PIE's forward correction with the FSL application of the same field was 0.9994. This checks the calculation. It cannot establish the true undistorted anatomy.

**Motion.** The primary comparison required valid measurements throughout a fixed eroded brain mask. Field-only correction provided this on 16/20 visits and the composed correction on 15/20. Six people had complete comparisons, with a median drop in baseline coefficient of variation of 1.59 points [0.93, 3.00]. The all-scan requirement failed.

A supplementary comparison, specified after finding the missing measurements, used identical valid voxels across all versions of each scan. This retained at least 99.61% of the fixed mask in every run. Adding motion correction to field correction reduced variability on 20/20 scans. Participant medians were 7.66% uncorrected, 6.58% with field correction and 4.60% with both. The paired change from adding motion correction was −1.97 points [−7.52, −0.95]. Interpolation can itself reduce variability. The original incomplete comparison remains the primary result.

### Free-water repeatability

The endpoint is the median absolute difference in bilateral posterior free-water signal fraction, in percentage points, using independent b0 atlas placement per run. The criterion requires all planned pairs, median ≤3 and upper 95% limit ≤5. Each cell gives completed pairs and median [95% interval].

| Scanner | Uncorrected | Field only | Motion and field together |
| --- | ---: | ---: | ---: |
| Prisma | 4/4 · 1.86 [0.99, 3.66] | 4/4 · 0.83 [0.30, 1.63] | 4/4 · 1.19 [0.46, 2.85] |
| Skyra | 5/6 · 4.41 [0.99, 8.92] | 6/6 · 6.70 [1.78, 12.15] | 6/6 · 2.32 [1.26, 6.21] |

Prisma met the criterion in every arm. Skyra met it in none. Adding motion correction changed absolute error relative to field correction alone by +0.32 [−0.18, 1.65] on Prisma and −4.50 [−9.43, 3.07] on Skyra. Neither interval excludes zero.

Across both groups, uncorrected and combined medians were 3.66 points in nine people and 1.43 in ten. On the same nine people, the median change was −0.80 [−2.29, 0.19]. The pooled result is descriptive. It cannot establish improvement on both scanners or agreement between scanners.

## Decision

Keep the new selection available for research at 2 mm. Retain explicit reporting of spatial coverage, physical alignment and corrected gradient checks. Avoid replacing missing reverse data with a local registration offset. A decisive study still needs independent, balanced 500/1,500 acquisitions with repeat scans, verified opposite encoding, full motion and eddy-current treatment, and blinded posterior references on the same people. The present results support separate technical improvements. They leave the end-to-end measurement unvalidated.
