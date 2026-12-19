# Independent scanner calibration study

**18 December 2026 · PIE research library · SRPBS travelling-subject MRI**

**Decision — The prespecified validation criteria were not met.** On the six eligible scanners, PIE's paired offsets reduced between-scanner variation for all seven structures relative to unadjusted volumes and for five relative to ComBat. Only 8,898 of 10,000 participant resamples yielded complete estimates. The plan required at least 9,500. Both primary confidence intervals are withheld. This study cannot establish superiority to ComBat.

## Results

Each cell in the three middle columns is the pooled within-person coefficient of variation across scanners, in percent. Lower values indicate greater consistency. Each ratio compares PIE's offsets with the corresponding alternative. Ratios below 1 favor offsets.

| Structure | Raw | PIE offsets | ComBat | PIE / raw | PIE / ComBat |
|---|---:|---:|---:|---:|---:|
| Putamen | 5.47 | 2.22 | 2.50 | 0.406 | 0.887 |
| Caudate | 4.06 | 2.61 | 2.02 | 0.642 | 1.294 |
| Thalamus | 3.71 | 1.90 | 2.44 | 0.512 | 0.779 |
| Pallidum | 5.98 | 4.63 | 4.53 | 0.774 | 1.023 |
| Hippocampus | 3.81 | 2.58 | 2.70 | 0.676 | 0.954 |
| Amygdala | 4.90 | 3.32 | 3.57 | 0.677 | 0.930 |
| Lateral ventricles | 5.46 | 3.54 | 6.42 | 0.648 | 0.552 |
| **Median of structure ratios** | | | | **0.648** | **0.930** |

The median relative reduction was 35.2% against raw volumes and 7.0% against ComBat. The largest advantage over ComBat was in the lateral ventricles. ComBat had lower variation for the caudate and pallidum. All 15 label-level ratios for preservation of between-person standard deviation were inside [0.90, 1.10], ranging from 0.9951 to 1.0086. These are point estimates.

## Why confirmation failed

The bootstrap required 9,500 usable draws. It produced 8,898 (88.98%), 602 short. The registered calculation therefore returned no intervals. Treating the 8,898 successes as the entire distribution could give misleading uncertainty estimates.

In a post-analysis diagnostic I replayed all 6,532 distinct resampling patterns with their original frequencies. The same 1,102 draws failed. In 1,101 draws the first failing fold contained at least one nonpositive or nonfinite ComBat-adjusted volume. Only the ComBat output triggered that check. The left lateral ventricle was involved in 933 draws and the right in 783, with overlap. One further draw contained just two distinct people, leaving too few for the held-out fit. The diagnostic recorded the first failing fold in each draw, so its label counts do not measure error rates in the original scans.

Instability was concentrated in small resamples. With four distinct participants, 323 of 567 draws failed. With seven, 8 of 2,120 failed. This pattern supports a new test with more independent travellers. A future protocol could separately compare with a method that preserves positive volumes, such as ComBat fitted to log volumes with a prespecified inverse transform. Keep the original comparator, sample and decision unchanged for this study.

## Data and eligibility

The [DecNef SRPBS travelling-subject archive](https://bicr-resource.atr.jp/srpbsts/) is a single 20,496,892,133-byte distribution. The December 2024 release matched the repository's MD5. All 141 T1 files matched their MRIQC index entries. The 143 session records cover 12 scanner codes across nine people. The headline acquisition count on the portal includes functional MRI. The T1 panel must be determined from the anatomical files.

The intake check compared stored voxel bytes separately from file hashes. The 141 different compressed files contained 97 distinct NIfTI voxel arrays. Nine arrays were shared across ATT and ATV. These codes had a common scanner serial in the T1 sidecars despite different models in the session table and [source publication](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000042). There was no exact voxel reuse between participant codes. The checks establish duplication in this release and cannot establish its cause.

| Scanner codes | Decision before segmentation |
|---|---|
| ATT, ATV | Excluded both because the assignment of the repeated T1 images was ambiguous. |
| UTO, YC2 | Each provided structural scans for eight of nine people. |
| KPM | Three T1 sidecars lacked device identifiers. |
| YC1 | The scanner software, station name and protocol name changed. |
| COI, HKH, HUH, KUS, KUT, SWA | Retained one T1 per participant on each of six complete scanners. |

COI and SWA used Siemens Verio, HKH used Siemens Spectra, KUS used Siemens Skyra, KUT used Siemens Trio and HUH used GE Signa HDxt. All were 3 T. HUH used an eight-channel coil, KUS and KUT used 32 channels and the others used 12. HUH had small timing differences within a single device, software version and named protocol. The intake rules treated those differences as acquisition variation. These decisions followed inspection of acquisition records and duplicate hashes, before segmentation or measurement comparisons. They are documented separately from the earlier statistical plan.

## Design and checks

- The independent unit is the traveller. The locked set contains nine people measured on six scanners, yielding 54 distinct scans. All passed the fixed PIE T1 quality checks and the head-size registration requirement. No substitutions were made.
- The study used FastSurfer 2.6.0-dev0 with CUDA, and FreeSurfer 7.4.1 Talairach tools. All 4,914 regional measurements were cross-checked against the FastSurfer statistics. All 54 estimated intracranial volumes were valid.
- Each cross-validation fold withheld one person on all six scanners. The other eight supplied the scanner offsets and ComBat fit. All 91 features entered the full-data training folds. The sample had constant sex, so that covariate was omitted by the frozen implementation. Results cannot establish performance across sexes, patient groups or unseen scanners.
- The comparison used 10,000 participant-level bootstrap draws with seed 20261218. Each draw refitted the models, withholding every copy of the test participant. Identical multiplicity patterns were computed once and reweighted. The registered success rule required both median ratios and both upper 95% bounds below 1, adequate estimability, and preservation of between-person variation on all 15 measures.
- The reusable PIE offset implementation matched the frozen reference exactly for all 810 corrected measurements across nine folds. The package passed 39 focused tests. The local registration and subsequent integrity records use Git history with local timestamps. There was no public registration or external time attestation.
- The registered panel and feature hashes were saved before inference and comparative scoring respectively. The public record contains the analysis code, aggregate results and data provenance. The restricted archive, private ledgers, scans and feature rows remain local.

## Research use

The findings support further testing of the calibration method. The scanner correction remains opt-in. The result does not establish clinical validity or justify changing the default pipeline.

Data were obtained from the DecNef Project Brain Data Repository through the Japanese Strategic Research Program for the Promotion of Brain Science, supported by AMED. See [Yamashita et al., 2019](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000042), [Tanaka et al., 2021](https://doi.org/10.1038/s41597-021-01004-8) and the [repository’s use and acknowledgement requirements](https://bicr-resource.atr.jp/srpbsts/).
