# PIE independent imaging tests · 18 December 2026

**Two pilots passed. No method qualifies for promotion.** We processed 52 T1 scans and 16 paired FLAIR scans from three previously unused OpenNeuro studies. One T1 segmentation failed numerical quality control. FLAIR reference accuracy, scanner-calibration superiority and neuromelanin replication remain unresolved. No PPMI holdout was opened and no pipeline default changed.

The [local preregistration](preregistration_external_imaging_20261218.md) and [SDSU addition](preregistration_sdsu_20261218.md) precede image processing of their respective samples. The [run guide](external_imaging_run.md) describes the local study records and how to reproduce the open-data analyses.

## FLAIR first

**Biological pilot passed. Reference agreement remains untested.** All 16 first-session T1 and FLAIR pairs passed the automated checks. The [Spreng dataset](https://openneuro.org/datasets/ds003592) includes younger and older adults at two sites. We took a deterministic sample of two per site, sex and age-group cell, excluding participants the release flags as shared with ds000210. This study cannot estimate lesion accuracy, continuous age slopes, vascular-risk effects or clinical usefulness.

| Quantity | Original mask | Boundary rule |
| --- | ---: | ---: |
| Older > younger comparisons within site and sex | 12/16 | 13/16 |
| Stratified AUROC | 0.7500 | 0.8125 |
| One-sided exact p | 116/1296 = 0.08951 | 51/1296 = 0.03935 |
| Ithaca AUROC | 0.500 | 0.625 |
| Toronto AUROC | 1.000 | 1.000 |
| Younger median mL | 0.101 | 0.380 |
| Older median mL | 0.834 | 2.412 |
| Empty masks | 0 | 0 |

The registered decision was based on the candidate alone, requiring all 16, AUROC >0.5 and exact p ≤0.05. There were no tied comparisons. The pair comparisons share people, so the exact test permutes the assignment of two older adults among four people in each of four strata. It does not treat the pairwise comparisons as independent. The observed change of +0.0625 is one additional correctly ordered pair, entirely at Ithaca. Comparing the two p-values cannot test the difference between methods. The expansion increases estimated volume in both age groups. Without a manual reference, excess tissue and recovery of real WMH remain indistinguishable.

PIE’s [platform check](preregistration_platform_arm64.md) found three of 12 scans outside its tolerance. This companion pilot was prospectively restricted to the local ARM64 implementation. It cannot count toward the original G1 or G2. No pooled cross-platform results are reported.

**Next decisive test.** The [Emory clinical WMH release](https://zenodo.org/records/18339994) has original native scans, processed images and manual masks. Its API reported restricted access. Use the 49-case fixed split of [Wu and colleagues](https://link.springer.com/article/10.1007/s10278-025-01808-9), including 23 GE and 26 Siemens examinations. A subsequent [software preflight](imaging_external_methods.md#flair-runtime-check) matched the reference configuration. Expert-mask accuracy remains untested in this cohort. Confirm processing authorization, verify the actual grid and exclude training overlap before scoring. A custodian must separate labels from predictions. The four required lower 95% bounds are above 0.70 for candidate median Dice, 0.85 for absolute raw volume ICC(2,1), and zero for each paired difference. Require no technical failures. The earlier 110 challenge cases are excluded.

## Scanner offsets

**SPINS passed the specified temporal pilot.** The [SPINS release](https://openneuro.org/datasets/ds003011) supplied 18 first runs, three participants across three machines at two annual visits. All passed. Sidecars preserved the same model per site across years. Each year-2 scan was corrected with offsets from the other two participants in year 1 only. The statistic is a median across seven structures of corrected divided by raw pooled within-person CV, averaging left and right CV within each structure. Lower is better.

| Structure | Year 1 ratio | Year 2 raw CV | Year 2 corrected CV | Year 2 ratio |
| --- | ---: | ---: | ---: | ---: |
| Putamen | 0.231 | 2.89% | 0.99% | 0.344 |
| Caudate | 1.151 | 1.29% | 1.44% | 1.118 |
| Thalamus | 0.199 | 6.54% | 2.56% | 0.391 |
| Pallidum | 0.414 | 7.74% | 3.94% | 0.509 |
| Hippocampus | 1.250 | 2.87% | 3.43% | 1.194 |
| Amygdala | 0.493 | 5.08% | 2.02% | 0.398 |
| Lateral ventricles | 1.214 | 1.53% | 1.94% | 1.271 |

The year-2 median ratio was 0.509, equivalent to a median reduction of 49.1%. Four structures improved, exactly the minimum. The three individual median ratios were 0.446, 0.486 and 0.711. All 15 ratios of between-person SD of label means were within 0.90 to 1.10, ranging from 0.9892 to 1.0002. The year-1 descriptive median was 0.493. The same three structures worsened both years. No population-level interval, ComBat superiority claim or reuse of these fitted coefficients on other machines follows. The pilot cannot establish performance in patients.

**SDSU-TS stopped at QC.** [Hau and colleagues](https://openneuro.org/datasets/ds005664/versions/1.0.0) provided first-visit T1 images of nine travellers at two sites. We used acquisition session codes because the README reverses the vendor pairing relative to the sidecars. All 18 images processed. Both pallidum volumes were zero on one scan, confirmed in the segmentation as zero voxels for labels 13 and 52. The input contained finite voxels and eTIV was available. The failure was not an eTIV-only failure. Seventeen scans passed the complete QC rule. No substitution, deletion, imputation or refit was made. The registered ComBat comparison, permutation and deletion sensitivities are inconclusive. A QC failure is insufficient evidence about the relative performance of the corrections.

The [subsequent SRPBS analysis](srpbs_validation.md) used 54 T1 scans from nine people at six eligible scanners. Too few bootstrap draws yielded valid ComBat predictions for the registered comparison. A [separate follow-up](volume_combat_validation.md) tested a log-domain alternative.

## Neuromelanin and dopamine-transporter laterality

**No new eligible human pairs.** We did not find an accessible independent cohort with 100 eligible cases, matching Siemens 2D GRE-MT repeats and the required bilateral postcommissural putamen ioflupane SPECT ratios. The local method and decision rule are frozen. A prospective cohort-specific addendum is required before activation. The 100-person minimum is a study-design choice, not a published clinical threshold. Signed left-minus-right differences must correlate with a lower 95% bootstrap bound above zero. The first eligible MRI pairs with the nearest valid SPECT within 180 days. The reference is cerebral white matter.

- [Thomsen et al.](https://link.springer.com/article/10.1007/s00259-026-08184-8) paired MRI and SPECT on the same day. Of 35 referrals, 13 received a final PD diagnosis. Three-dimensional multi-echo MT and data available on request make this a lead for a separate feasibility protocol.
- [Tel Aviv](https://www.nature.com/articles/s41531-022-00405-9) reported 46 people with PD, 45 with DAT data, a 3D sequence and an occipital reference. Published values cannot supply the registered endpoint.
- [Lillebostad et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12479381/) used 56 Norwegian participants to train the source model. Reusing the whole cohort would compromise independence.
- [ICEBERG](https://pmc.ncbi.nlm.nih.gov/articles/PMC8634084/) used 2D turbo spin echo. [The Korean study](https://thejcn.com/DOIx.php?id=10.3988%2Fjcn.2022.0147) used PET. Neither is equivalent to this test.

## Audit

The two prospective plans were frozen at local commits 068e44c and 84757b7. Pilot scorers were frozen at e0f76a2 and the remaining scorers at 7c00c5e. No public registration occurred. The last image job ended at 09:11:17 Eastern. Aggregate analysis began at 09:11:28, after both jobs finished. There were no protocol changes after outcome review and no replacements or processing retries. There were 68 distinct source object checksums. A second implementation verified age rankings from the binary masks and SPINS ratios by geometric means. All 23 synthetic and regression checks passed. Synthetic checks validate calculations only. The separate registration history has no external time attestation. Absence of recorded prior use does not prove complete disjointness of all historical training data.
