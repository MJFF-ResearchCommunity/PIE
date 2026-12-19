# Independent clinical T1 motion and manual intracranial volume studies

[Methods and practical use](clinical_t1_methods.md) · [Motion protocol](preregistration_clinical_t1.md) · [Volume protocol](preregistration_manual_icv.md) · [Input clarification](manual_icv_input_clarification.md) · [Transport log](clinical_t1_transport.md)

## Study questions and data decisions

Earlier work on DLBS found that a successful anatomical segmentation could coexist with motion-related volume error. On MR-ART, 129/132 poor-rated scans and 3/85 good-rated scans were referred, but just one poor scan came from the standard instruction. The same-session stability of a registration-derived head-size estimate did not answer the question of anatomical accuracy. The new studies use different data and different endpoints.

| Candidate | Decision and reason |
|---|---|
| [Ma et al., 2026](https://www.nature.com/articles/s41597-026-08395-6) and [Figshare v2](https://doi.org/10.6084/m9.figshare.30978316.v2) | Selected. Routine West China Hospital acquisitions provide matched natural motion and reference scans. The 3D sample has 18 unenhanced T1 pairs and 121 contrast-enhanced pairs from 120 other people. Use the first numbered run for the repeated case. |
| [MR-ART](https://doi.org/10.1038/s41597-022-01694-8) | Previously studied. Reuse the original 48 calibration people only. No test participants join calibration. |
| [MRIQC ABIDE and DS030 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5612458/) | General quality ratings combine motion with other artefacts such as ghosting. They cannot isolate movement as directly as matched clinical pairs. |
| [MRBrainS18, DataverseNL v1](https://doi.org/10.34894/E0U32Q) | Selected. Thirty older people including patients and matched controls, expert labels for tissue, ventricles and extracerebral fluid, separate test and training panels. Use T1 only as estimator input. |
| [Nonlocal intracranial cavity extraction](https://pmc.ncbi.nlm.nih.gov/articles/PMC4195262/) and [Segmentation Validation Engine](https://loni.usc.edu/research/software?name=SVE) | Protocols differ in fluid coverage. SVE uses a remote evaluation service. We required local access to the manual labels to calculate error, bias and agreement without uploading participant derivatives. |
| [SLANT-TICV method](https://pmc.ncbi.nlm.nih.gov/articles/PMC10265747/) | A different automated method or its example output cannot serve as a manual reference. No need to treat a brain extraction mask as an intracranial outline. |

No prior analysis of these specific releases was found in the PIE validation records. We did find previous work with the Utrecht site in a different challenge. Provenance was checked separately below. Both new studies leave defaults and previous validation decisions unchanged.

## Motion in clinical scans

**Ranking passed on unenhanced T1. The source-calibrated cutoff failed.** The paired ranking endpoint asks whether the affected image looks worse than the reference image of the same patient. The operating cutoff instead decides whether an isolated image warrants review. The paired comparison removes some person-to-person variation. It does not ensure a common decision boundary across acquisition settings.

We retained the previously defined feature set and L2 classifier, applied a common centre-preserving 1 mm resampling step to both domains and recalibrated on the same 48 MR-ART pairs under the original 95th-percentile rule. The resampling step means the fitted coefficients and numerical threshold can differ from the earlier within-site model. There was no target-site training, retuning or rescaling of fitted scores. Names encode pair roles, so the input pipeline could see them. The estimator received only image features with opaque keys. Pair assignments entered scoring after the prediction digest was committed for each sequence.

The providers removed some severely degraded or unregistrable inputs before release. The published images are cropped, registered and defaced. Interpolation, contrast uptake, patient motion between acquisitions or acquisition order can influence ranking. The release's designation is a comparison against a matched repeat, and cannot establish an independent clinical rejection threshold. The objective quality-metric archive and patient-level severity table were not used.

### Primary result

All 18 noncontrast pairs were usable. PIE ranked 16 affected scans higher with no ties (88.9%, exact 95% interval 65.3% to 98.6%, one-sided exact sign p = 0.000656). The criteria required at least 80% correct order and p < 0.05. The confidence interval remains wide. The experiment was not powered to establish that population accuracy exceeds 80%.

| Frozen operating point | Result | Exact 95% interval | Required |
|---|---:|---:|---:|
| Motion sensitivity | 14/18 (77.8%) | 52.4% to 93.6% | ≥80% |
| Reference specificity | 8/18 (44.4%) | 21.5% to 69.2% | ≥90% |
| Paired ordering | 16/18 (88.9%) | 65.3% to 98.6% | ≥80% plus sign test |

The cutoff flagged ten of the 18 reference scans and missed four affected images. Overall scan AUROC was 0.7531 (95% interval 0.6481 to 0.8765, 10,000 paired draws). An independent rank-sum implementation and a separate reconstruction of the fitted scores reproduced the released counts, p value and both interval endpoints. The earlier MR-ART reader AUROC and this clinical pair AUROC use different reference definitions. The difference cannot be attributed to scanner type alone.

### Contrast-enhanced T1, secondary analysis

All 120 distinct people contributed a complete pair. No scan failed processing. The affected image ranked higher in 101/120 pairs (84.2%, exact 95% interval 76.4% to 90.2%, no ties). The descriptive one-sided sign p value was 5.38 × 10⁻¹⁵. The scan-level AUROC was 0.7624 (paired 95% interval 0.7119 to 0.8132).

| Measure | Result | Exact 95% interval |
|---|---:|---:|
| Motion sensitivity | 55/120 (45.8%) | 36.7% to 55.2% |
| Reference specificity | 98/120 (81.7%) | 73.6% to 88.1% |
| Paired ordering | 101/120 (84.2%) | 76.4% to 90.2% |

At the frozen operating point, 65 affected scans escaped review and 22 reference scans were flagged. This analysis was descriptive. There was no pooling, threshold change or selection of a preferred sequence. Acquisition groups contain different people, which prevents attributing differences solely to contrast. A separate reconstruction of the scores and independent rank-sum bootstrap verified the secondary result. All 96 source and 276 target files had distinct file and resampled voxel hashes.

The [download interruption](clinical_t1_transport.md) occurred during acquisition of the secondary group. All 276 final files passed integrity verification. Role assignments were joined only after recording the prediction digest for the relevant group.

## Manual reference agreement

We acknowledge the contribution by the UMC Utrecht for the data on ‘MR Brain Segmentation Challenge 2018 Data’ (DOI 10.34894/E0U32Q) which has been downloaded from [DataverseNL](https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/E0U32Q).

Hugo J. Kuijf, Edwin Bennink, Koen L. Vincken, Nick Weaver, Geert Jan Biessels and Max A. Viergever (2024). [MR Brain Segmentation Challenge 2018 Data](https://doi.org/10.34894/E0U32Q), version 1, DataverseNL. The 3 T sample includes people over 50 with a range of atrophy and white matter lesions.

**Independence check.** The study contained 30 unique T1 images. We compared original T1 and FLAIR data with the 30 original Utrecht image pairs available from the earlier WMH test. No exact images matched. After canonical axis alignment, none of 690 primary or 210 supplemental FLAIR comparisons reached the predeclared correlation alert of 0.995. The maxima were 0.7004 and 0.6799 respectively. Only lesion masks remained locally for the older WMH training cases. Image checks cannot exclude repeat visits by the same people, undocumented reuse elsewhere or exposure in pretraining of third-party software.

**Measurement.** A path clarification was recorded before inference because the literal pre/T1 image was on the higher resolution original grid. The aligned image specified by the protocol is pre/reg_T1. Every estimate used the full N4-corrected T1 at the released 3 mm slice spacing. We ran the original FreeSurfer SynthSeg 2.0 robust model without cropping, parcellation, QC-based selection or weight updates. The segmentation model’s soft total was checked against the sum of the component volumes including CSF. The two preliminary synthetic objects were software checks only. One produced an empty segmentation and was correctly rejected. Study predictions stayed sealed from the manual label images until the two prediction digests were recorded.

**What the reference represents.** The [official Utrecht label definitions](https://github.com/umcu-isi/mrbrains18/blob/master/evaluation.py) distinguish extracerebral fluid from ventricles and brain tissue. The primary comparison combines 1 through 9, including infarction. The sensitivity definition also includes the unspecified Other label. According to the release documentation, readers used T1 and inversion recovery to define the outer fluid boundary. The manual fluid class includes the falx and some venous sinuses. Agreement with this composite reference cannot establish accuracy against a separate inner-skull tracing. For each case the manual voxel count was multiplied by the absolute affine determinant. The soft total was retained in physical units. Hard-mask Dice used nearest-neighbour projection to the reference grid.

The main test uses the 23 designated test subjects. The seven challenge training subjects did not train PIE. We report their results separately. The combined total is descriptive. All confidence intervals are percentile intervals from 10,000 resamples of participants. Negative signed differences indicate underestimation.

**Decision. All prespecified technical criteria passed on the 23 test cases.** All 30 study images produced valid estimates. There were no exclusions or failed study predictions. Adding label 10 changed none of the reported results in any panel.

| Outcome | Primary test, 23 | Supplemental training, 7 | Combined, 30 |
|---|---:|---:|---:|
| Median absolute percentage error (95% CI) | 1.61% (1.12 to 2.26) | 0.47% (0.35 to 1.19) | 1.22% (0.84 to 1.83) |
| Mean signed percentage error (95% CI) | −0.08% (−0.92 to +0.76) | +0.44% (−0.10 to +0.94) | +0.04% (−0.64 to +0.71) |
| Lin’s concordance (95% CI) | 0.966 (0.919 to 0.984) | 0.993 (0.969 to 0.997) | 0.971 (0.938 to 0.986) |
| Estimable concordance draws | 10,000 | 10,000 | 10,000 |
| Pearson correlation | 0.966 | 0.999 | 0.971 |
| Mean difference (mL) | −1.6 | +7.0 | +0.4 |
| 95% limits of agreement (mL) | −62.2 to +59.1 | −15.1 to +29.1 | −53.8 to +54.7 |
| Within 10% of the reference | 23/23 | 7/7 | 30/30 |
| Largest absolute percentage error | 4.11% | 1.43% | 4.11% |
| Median hard-mask Dice | 0.968 | 0.970 | 0.969 |

The test required a median absolute percentage error at or below 5%, an upper confidence bound at or below 7.5%, absolute mean percentage bias at or below 3%, concordance of at least 0.90 with at least 9,500 estimable draws, and at least 90% within 10%. These are prespecified technical tolerances. The modest average bias coexists with individual differences of tens of millilitres. The narrow population and single acquisition site limit generalization. An independent computation from the volume CSV and manual voxel counts reproduced the percentage errors, median intervals, correlations, concordance and limits of agreement. We checked physical volumes using singular values of the spatial affine. A separate nearest-voxel calculation reproduced median hard-mask Dice in all three panels. Resampling with a direct population-moment calculation also reproduced the bias and concordance intervals.

## Decisions for PIE

* Keep the T1 score available for research comparisons. Do not reject scans automatically or use this cutoff for an unseen site. To study a new cutoff, collect a separate calibration set stratified by sequence, lock the threshold, then evaluate it on held-out routine scans with independent reader judgements. Both Ma panels are now seen data.
* Keep the robust SynthSeg volume available as a separate head-size measure. Test its repeatability and cross-scanner behavior on an independently selected repeat-scan sample before reconsidering the default. The current study cannot establish superiority to affine eTIV, accuracy for longitudinal change or agreement with every manual boundary convention.
* The [methods guide](clinical_t1_methods.md) describes the two opt-in interfaces, examples, references and data credits. No analysis changes pipeline defaults or earlier results. The [subsequent studies](research/t1_reliability_followup/README.md) evaluated repeatability across visits and scanners and tested a separately calibrated 2D motion threshold.

## Audit trail

Both prospective protocols were registered in local Git. The timestamps have no independent certification. No public registration was made. They are independent of the main development checkout. The identifiers below refer to that local record. This repository includes the protocols, analysis code and aggregate findings. Input files and individual results stay in the private study area.

| Local commit | Recorded event |
|---|---|
| `1e90184` | Clinical study, selection, source algorithm and download program frozen before study image retrieval |
| `f62e64d` | Intracranial volume protocol, official estimator and release digests frozen before study ZIP retrieval |
| `1f314d0` | Clinical transfer evaluation and synthetic checks frozen before inference |
| `295e141`, `2207295` | Noncontrast prediction hash before pairing, then aggregate outcome |
| `387b4ea` | Aligned input path clarified from input headers before prediction or manual mask access |
| `fec66ff` | Volume evaluator, original model runtime and synthetic checks frozen |
| `1db776d` | Seven supplemental volume estimates hashed |
| `6932965` | Clinical range-transfer recovery after a truncated response. All already complete inputs verified. No selection or model change |
| `ff624e2` | Disjoint-image check for the prior Utrecht sample recorded before manual comparison |
| `ee4faa5`, `ea56b06` | Both prediction digests and overlap record frozen, followed by manual scoring |
| `4eedbf7` | Supplemental synthetic checks after the two primary results, with both registered evaluators unchanged |
| `c2810f2` | Final clinical inventory hash recorded for 276 verified scans |
| `69dbd5e`, `4caa227` | Contrast-enhanced predictions frozen, followed by descriptive analysis |

At the time of the study, 19 synthetic tests passed, including five supplemental checks added after both primary results. A broader set of 19 PIE test modules passed 179 tests with eight warnings from existing multiprocessing and synthetic DIPY tests. No raw data, participant lists, model weights, individual measurements, credentials or fitted models accompany this report.
