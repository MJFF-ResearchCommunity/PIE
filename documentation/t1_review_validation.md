# T1 review validation on MR-ART and two travelling panels

18 December 2026 (Eastern) · [Protocol](preregistration_t1_review.md) · [Library and evidence](t1_reliability.md) · [Exploratory extension](etiv_scanner_audit.md)

**Motion review passed in a held-out sample from the calibration protocol.** PIE correctly flagged 129 of 132 scans rated poor and correctly left 82 of 85 good scans unflagged. There was only one poor-rated scan acquired under the instruction to stay still. Evidence for naturally occurring motion remains limited.

**Estimated intracranial volume (eTIV) passed the 20-pair same-session stability test.** Median disagreement was 0.44%. There were too few natural failures to evaluate atlas warning sensitivity, and the warning missed all 20 simulated increases of 10%. Cross-scanner consistency remains a separate problem.

## Earlier evidence and design choices

PIE's prior older-adult study of PAN and the [Dallas Lifespan Brain Study](https://doi.org/10.18112/openneuro.ds004856.v1.3.0) passed all 1,051 scans through technical QC. The ten DLBS scans repeated for motion escaped the automated and outlier checks. Median regional error across six grey matter structures was 1.68 times the published reference. A cohort-based age-adjusted check of eTIV against mask volume detected only 13/24 repeat-discrepancy units. It flagged 12/834 consistent scans. Variation between people reduced sensitivity to moderate deviations within one person.

We explored native metrics and alignment on DLBS. In ten repeat pairs, just four first scans had lower edge strength. On 807 first runs, the proposed mask screen detected 8/14 isolated cases and 9/10 discordant pairs but also flagged 21/603 consistent scans (3.48%). These are development measurements. They motivated a multivariate, locally calibrated motion score and separate direct and repeat-based volume checks. The prior failed validation stands.

## Independent participants for motion review

[MR-ART, OpenNeuro ds004173](https://openneuro.org/datasets/ds004173) is new to this PIE validation. [Nárai et al.](https://doi.org/10.1038/s41597-022-01694-8) describe healthy adults scanned on one 3 T Siemens Prisma with standard, lower-motion (HM1) and higher-motion (HM2) instructions. Each image received one clinical quality score from one of two neuroradiologists blinded to instruction. Ratings were withheld until both sets of predictions were frozen.

All 436 acquired T1 files from 148 people passed the byte-count and checksum checks and yielded native measurements. The fixed split used 48 participants for calibration (96 standard and HM2 images) and 100 others for testing (294 images). We set aside 46 HM1 scans from calibration participants. All 294 test images had exactly one prediction and one rating. No reader scores entered model fitting. The native decision threshold was the 95th percentile of calibration standard scores.

| Prespecified comparison | Required | Observed |
|---|---:|---:|
| AUROC for poor vs good | ≥0.80 | 0.99679 |
| Lower 95% bound | >0.70 | 0.99215 |
| Estimable participant bootstrap draws | ≥9,500 | 10,000 |
| Poor scans referred | ≥80% | 129/132 (97.7%) |
| Good scans left unflagged | ≥90% | 82/85 (96.5%) |

The primary endpoint used 217 images. We resampled all 100 participants with all their acquisitions for each of 10,000 draws. The central percentile interval for AUROC was 0.99215 to 0.99969. An independent rank-sum computation reproduced both bounds. The interval conditions on one fitted calibration sample. It does not reflect variation from fitting a new model at another site.

| Scans referred | PIE native | MRIQC-based comparator |
|---|---:|---:|
| Good (score 1) | 3/85 | 12/85 |
| Medium (score 2, separate) | 42/77 | 43/77 |
| Poor (score 3) | 129/132 | 128/132 |
| Standard instruction | 2/100 | 12/100 |
| HM1 instruction | 74/95 | 76/95 |
| HM2 instruction | 98/99 | 95/99 |

On the same split, the fixed model trained on 13 published MRIQC metrics achieved AUROC 0.98458 (95% interval 0.97326 to 0.99369), sensitivity 97.0% and specificity 85.9%. Untrained CJV ranked images at 0.96783 (0.94330 to 0.98788). These secondary comparisons use the public MRIQC 0.16.1 measurements. They do not test MRIQC's own classifier or establish statistical superiority.

Both fitted scores ranked all 99 HM2 and all 95 HM1 images above their matched standard images, with zero ties. One-sided exact sign-test p values were 1.58 × 10⁻³⁰ and 2.52 × 10⁻²⁹ respectively. Instruction, visual quality and quantitative morphometry are distinct endpoints.

**Exploratory cross-tabulation after the primary result.** For each instruction and rating we counted native flags and total scans from the same held-out join. The poor-rated cells show how strongly the trial enriched for motion. PIE flagged none of the 20 medium-rated standard scans. A study of routine acquisitions should retain all severity grades, independently assess regional error and include scanners and populations outside this protocol.

| Instruction | Good | Medium | Poor |
|---|---:|---:|---:|
| Standard | 1/79 | 0/20 | 1/1 |
| HM1 | 0/4 | 27/41 | 47/50 |
| HM2 | 2/2 | 15/16 | 81/81 |

## Intracranial volume under deliberate motion

**The paired stability test passed.** We used the fixed 20 held-out standard and HM2 pairs. All 40 original segmentations, masks, statistics, 15 required labels, brain-volume checks and Talairach registrations completed successfully, including the automated failure detection check. No retries or substitutions were needed. The eTIV computed from each transform agreed with PIE.

| Registered outcome | Result |
|---|---:|
| Complete pairs | 20/20 |
| Median unsigned gap, larger / smaller minus 1 | 0.439% (95% interval 0.257% to 0.545%) |
| Maximum gap | 8.685% |
| Median signed change, HM2 / standard minus 1 | +0.439% |
| Pairs within 3% | 19/20 |
| Pairs above 10% | 0/20 |

The criteria required 20 complete pairs, a median gap at most 3% and no gap above 10%. An independent calculation from the singular values of the affine matrices reproduced all summaries, including the 10,000-draw paired bootstrap interval. This result applies to a small, same-session stress test. It gives no assurance that individual regional volumes are robust to motion or that intracranial estimates agree with manual outlines.

**The atlas warning is unsupported for automatic screening.** The geometry rule flagged 2/20 standard and 1/20 high-motion images. With zero observed pairs beyond 10%, sensitivity is undefined. The protocol required at least eight discordant pairs. Two of the 38 images from consistent pairs were flagged (5.26%, above the 2% allowance). The remaining flag came from the intermediate pair. Agreement is a proxy, so these counts do not identify which images were anatomically correct.

| Imposed eTIV change | Original flags | Flags after perturbation | Newly flagged |
|---|---:|---:|---:|
| −20% | 2/20 | 20/20 | 18 |
| −10% | 2/20 | 15/20 | 13 |
| +10% | 2/20 | 0/20 | 0 |
| +20% | 2/20 | 14/20 | 14 |

Each error was imposed separately on a copy of the standard scan's transform. We independently mapped the reference grid back into the original masks using explicit coordinates and reproduced all four flag counts. Increasing eTIV contracts the transformed mask. This can reduce spill before coverage drops below its cutoff. The asymmetry makes the screen unsuitable for ruling out moderate scale errors. None of the 80 synthetic perturbations contributes to the natural failure count.

## Reused scanner panels

The original SRPBS and ds000206 panels contributed different people from MR-ART. Both panels were already known to PIE, so these are secondary stress tests. Spread is the maximum eTIV divided by the minimum minus one over each person's full set of scanners. More scans provide more opportunities for extreme differences. We kept the panels separate and verified that earlier feature exports reproduced both spread summaries.

| Panel | People × scanners | Complete | Atlas flags | Within 3% | Over 10% | Median spread | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| SRPBS | 9 × 6 | 54/54 | 8/54 | 0/9 | 6/9 | 10.55% | 17.24% |
| ds000206 | 5 × 8 | 40/40 | 9/40 | 1/5 | 3/5 | 10.84% | 13.06% |

**Exploratory extension after seeing the raw summaries.** For each person, PIE estimated scanner offsets from everyone else and applied them separately to that person's measurements. Preserving each person's geometric mean follows algebraically from the balanced design. It provides no independent evidence of anatomical accuracy.

| Panel | Within-person log RMS, raw → held out | Ratio | Smaller spread | Median and maximum after | Still above 10% |
|---|---:|---:|---:|---:|---:|
| SRPBS | 0.03472 → 0.02297 | 0.6615 | 6/9 | 6.08%, 10.78% | 2/9 |
| ds000206 | 0.03597 → 0.02740 | 0.7618 | 3/5 | 7.01%, 11.46% | 1/5 |

Neither corrected panel had any participant within 3% across all scanners. The RMS reduction was 33.8% and 23.8% respectively. Zero of 9,999 independent within-person scanner permutations produced as low a ratio in each panel (one-sided p = 0.0001 with plus-one adjustment). The permutation assumes exchangeability. Acquisition order, protocol or time can mimic scanner effects. The samples are small, and these data cannot establish that the reduced variation represents more accurate measurements.

## Provenance and limits

The study used a local Git registry. The first commit `b88dbde` fixed the plan, library, input script, template digest and inventory before MR-ART image retrieval. We froze synthetic checks and scoring in `c6b072b`, then hashed predictions in `7e29c8d` before retrieving the ratings table. The earlier scanner summaries were already known at the exploratory extension `fd225e9`. Its code was fixed in `4516959`. No public registration or independent timestamp is implied. No original endpoint or threshold was changed. The cross-tabulation and scanner extension carry no adoption decision. The visit-table wrapper was added for usability after motion scoring and is covered by synthetic tests only.

PIE's defaults, prior decisions and automatic exclusions are unchanged. The sensible next tests are a blinded, prospective routine-motion sample from a distinct site and protocol, and an intracranial accuracy study with independent outlines and same-scanner repeats. Predefine both how to calibrate and how to handle new scanners. The [MRIQC unseen-site study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5612458/) illustrates why a shift in artefact type can defeat a seemingly strong detector.

Data were obtained from the DecNef Project Brain Data Repository through the Japanese Strategic Research Program for the Promotion of Brain Science, supported by AMED. See [the SRPBS repository](https://bicr-resource.atr.jp/srpbsts/), [Yamashita et al.](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000042) and [Tanaka et al.](https://doi.org/10.1038/s41597-021-01004-8). Only T1 images from the [OpenfMRI DWI Traveling Human Phantom Study, ds000206](https://legacy.openfmri.org/dataset/ds000206/) were used. See [Magnotta et al.](https://doi.org/10.1089/brain.2012.0112).
