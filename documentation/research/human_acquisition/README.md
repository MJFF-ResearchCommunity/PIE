# Human diffusion acquisition checks

22 December 2026 | Experimental methods

**Deliberate movement, separate noise acquisitions and matched repeats with a changed gradient sequence are different kinds of evidence.** The public data supported tests of movement and noise. They did not supply the full experiment needed to distinguish head-fixed from scanner-fixed effects in nigral free-water estimates.

[Protocol](plan.md) | [Registration control](registration.md) | [Optical follow-up](optical.md) | [Coordinate diagnostic](basis.md) | [Noise sensitivity](moment.md) | [Methods and reproduction](methods.md) | [Earlier coordinate comparison](../coordinate_transfer/README.md)

## How much did participants rotate?

The Copenhagen [clinical protocol](https://doi.org/10.18112/openneuro.ds004332.v1.3.0) included ten adults with DWI under four conditions. The original matrix-only analysis failed in all 40 scans. All 50,364 sampled 3 by 3 matrices were slightly nonorthogonal. A [separately planned follow-up](optical.md) measured the rotations from the accompanying quaternions and checked them against the rotational part of each matrix. The maximum discrepancy in angular span was 0.038 degrees. These are two exports of a single tracker.

| Prospective correction | Paired scans with larger span during nodding | Median still span | Median nodding span | Nod spans at least 15 degrees | Held contrasts at least 15 degrees |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 10/10 | 0.62° | 16.49° | 7/10 | 1/10 |
| On | 10/10 | 0.43° | 18.57° | 7/10 | 1/10 |

The rows involve the same participants. Neither still condition reached 15 degrees. The peak was 22.01 degrees across nodding scans. The shorter time window gave the same crossing counts and paired decisions. The follow-up met the movement discrimination criteria. A held contrast here requires two stable five-second intervals within a scan. This falls short of separate complete diffusion acquisitions at two poses. Optical motion can persist with prospective correction active. These data do not test how well that correction worked.

In the [Koch et al. movement study](https://doi.org/10.18112/openneuro.ds002087.v1.0.0), PIE retained 99/99 still and 98/99 motion volumes in one participant. One b = 2,000 volume exceeded the two-degree round-trip tolerance at 7.37 degrees. The accepted volume spans were 0.93 and 12.17 degrees, respectively. All ten baseline images were usable. Baseline spans were 0.29 and 5.71 degrees. Only the still run was stable. The mean baseline poses differed by 1.69 degrees. No accepted frame reached 15 degrees relative to the anchor. One excluded frame and possible within-volume motion limit that conclusion. Both runs had identical baseline positions and 94 compatible diffusion axes in the same order.

## Does a different phase or polarity give a different order?

[MASSIVE](https://www.massive-data.org/) includes 8,000 volumes in one volunteer. The [paper](https://doi.org/10.1002/mrm.26259) describes randomization across the acquisition. A randomized schedule can be reused in repeats. The question here was whether the *same* encodings appeared in a different sequence.

| Comparison in the supplied coordinate system | Same | Unmatched | Matched permutation |
| --- | ---: | ---: | ---: |
| Six pairs within each of 18 sessions | 36 | 72 | 0 |
| Six comparisons of the four full sets | 2 | 4 | 0 |

No baseline positions shifted. A gradient sign reversal was visible at aligned indices in 74 block pairs and all six full comparisons. Multiple possible matches occurred in all six pooled pairs and no block pairs. A closer look at cross-phase rows suggested two coordinate sign flips. In the secondary diagnostic each of six full comparisons had exactly one compatible coordinate transformation modulo global sign. The same solution worked within every constituent block, explaining all 108 comparisons to within 0.000002 degrees. This is an algebraic check. It does not determine the actual scanner convention or justify altering gradient files.

## Can PIE infer where scanner noise is strongest?

The reference comprised 72 separately acquired, unnormalized RF-off noise maps. No verified map-to-block key was used. We compared the pooled noise patterns over 27 patches near the image center in acquisition coordinates. These patches are not anatomical nigral labels. All 72 diffusion blocks were processed with both predictors.

| Noise reference | Odd/even rank correlation | Median relative difference | Stable reference |
| --- | ---: | ---: | --- |
| Median magnitude, planned | 0.107 | 17.14% | No |
| Second moment, follow-up | 0.548 | 20.68% | No |
| Second moment, first half versus second half | 0.273 | 2.94% | No |

The planned pooled reference had one common median across all patches. This made spatial rank correlations with predictions undefined. The second moment preserved 27 distinct levels. The region rankings still failed to reproduce across the independent subsets. Without a stable target the test cannot establish whether either method tracks the underlying spatial pattern.

| Predictor | Median reference absolute error | Second-moment absolute error | Second-moment rank correlation |
| --- | ---: | ---: | ---: |
| Local covariance spectrum | 17.70% | 14.36% | 0.587 |
| Successive baseline differences | 64.58% | 60.61% | -0.455 |

Errors are medians of absolute relative errors. Median signed errors were positive and equal to the displayed errors at this precision. The spectral predictor met the magnitude criterion but missed the ranking criterion of 0.70. Neither method passed. Spatially pooled errors do not establish a per-scan correction. No new reliability weight or clinical default was introduced.

## Which data would resolve the remaining question?

| Source | What is documented | Limitation |
| --- | --- | --- |
| [Irfanoglu et al.](https://doi.org/10.1002/mrm.27577) | One volunteer, three postures including 25° about z and 19° about z with 8° about x, 1,980 volumes, four phase encodings | Available by request. Strong choice for a geometric check. Order variation and matched RF-off scans need confirmation. |
| [Kleban et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10884544/) and [Tax et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8270891/) | Five participants with default and 18° coil positions and diffusion measurements | Use the two reports as one lead pending overlap checks. The coil angle is a prescription. Actual pose must be verified. Access is restricted. |
| [Wang et al., ISMRM 2022](https://cds.ismrm.org/protected/22MProceedings/PDFfiles/1686.html) | One volunteer at 30° left, neutral and 20° right | Single-shell, 24 directions, angle study only. No public raw download identified. |
| [EDDEN](https://doi.org/10.18112/openneuro.ds004666.v1.0.8) | Repeated complex DWI at multiple resolutions | Useful for repeat-image checks. The inspected release did not document a matched RF-off series. |
| [Signal drift and IVIM](https://doi.org/10.1007/s10334-024-01183-6) | Two acquisitions in ten people with simulated changes of order | Simulated reordering cannot establish what happens when the scanner actually changes the sequence. |

No single verified human release in this targeted search combined the three design features. A decisive experiment would repeat the same nominal direction set at each measured stable pose, vary its actual acquisition order independently of posture, and link RF-off images to individual blocks. Include reverse phase encoding, several b0 images, adequate shell sampling and independent anatomical references. Check whether anatomical and scanner-coordinate predictions separate before interpreting differences as tissue-specific free water. A pose-dependent signal could also reflect tissue orientation relative to the main field.
