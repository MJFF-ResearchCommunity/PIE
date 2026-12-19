# Draft independent tests for the three candidates

17 December 2026 · Prepared after the exploratory results · No registration or authorisation to access new data

These proposals leave PIE's frozen studies intact. Specify the dataset versions, intended use, investigators, scripts, exclusions, stopping rule and sample size before collecting outcome information. Register the final protocol externally or in a dated immutable repository. Preserve the adjudication and acquisition records locally. The numbers below are proposed design choices.

## 1. Total vascular WMH burden on FLAIR

**Claim.** The 17 December rule improves total WMH volume agreement and overlap on independent clinical FLAIR data when added to the same FastSurfer-prepared TrUE-Net seed. The primary claim concerns a group-level research covariate. Lesion counts, regional localisation and individual diagnosis are outside that claim.

**Eligibility and independence.** Seek cases with raw native FLAIR, matching T1, scanner identity and blinded expert WMH labels. Verify that every case is absent from the MICCAI challenge, development cases and all model training or tuning. If exposure cannot be ruled out, report the study as a benchmark only. Lock one scan per person and keep scanner, 2D/3D acquisition, field strength, resolution, burden and concurrent pathology in the analysis plan. Record incomplete inputs before processing. Include all eligible cases from a fixed test release. Do not expand the sample in response to a near miss.

**Reference.** Document vascular lesion definitions and the rules for non-WMH pathology with raters blinded to both methods. Use two independent raters and an adjudicator where possible. If pre-existing annotations were machine-assisted, disclose the software and risk of correlated errors. Preserve truly empty manual masks for volume agreement and false-positive-volume analyses. Report empty counts explicitly. Define overlap on reference-positive cases, with a zero when the algorithm fails. On negative cases, report any positive prediction and the false-positive volume. Include every successful pair including zeros in raw-volume ICC. Unscorable cases must appear in a separate flow table.

**Lock and mask.** Pin the weight, code and environment hashes. Run the application utility without reference access, hash the predictions, and then release the reference to the evaluator. Keep both seed and revised outputs. No threshold search, manual corrections, vendor-specific retuning or deletion of low scores. For cross-platform data first resolve the separate platform-comparability question. Count failures for each method, give complete-pair estimates and a conservative failure sensitivity.

**Decision.** Carry forward the 0.70 median Dice and 0.85 raw ICC(2,1) floors. A stringent confirmation would require both lower 95% bounds above their floors and paired 95% improvement intervals above zero. This is stricter than the archived screen. Use paired participant resampling within scanner for inference conditional on those scanners. A generalisation claim to new scanners additionally needs enough independent scanners to resample machines first. Report bias and limits in mL, volume-dependent error, lesion recall and F1, new false-positive volume near ventricles and cortex, low burden, small lesions and leave-one-scanner-out estimates. Avoid a scanner-general claim from a single pooled statistic.

**Biology.** In a disjoint cohort, preserve the G2 co-primary age and vascular-risk thresholds in PIE's original FLAIR plan, including sex, eTIV, acquisition batch, cohort and the additional age adjustment for vascular risk. The original PPMI participants remain useful for an explicitly labelled bridge, measured on the same eligible people. They cannot supply independent confirmation. Survival or prediction studies require separate validation.

## 2. Paired neuromelanin and dopamine-transporter asymmetry

Use new Siemens GRE-MT scans with the same averaging, full slab coverage and QC. Confirm left/right orientation with test images of known laterality before dealing with clinical data. Keep PD severity and treatment eligibility fixed. Record true scan intervals when available. Use the same nearest-visit rule and postcommissural putamen SBR source. Reject ambiguous matches. Independent repeats with repositioning should establish reliability of the signed difference itself. High repeatability of a bilateral mean does not imply reliable asymmetry.

Use a single primary comparison of signed left-minus-right differences across participants. Retain ties. Report ρ, its subject-level interval, site-level stability and direction concordance, with the latter descriptive. Simulate planning power under realistic ties, QC attrition and site clustering before freezing recruitment. Compare against a prespecified effect that would be useful for the target study. Do not derive this target from the 0.314 result. Preserve the separate Stage 2a and Stage 3 requirements.

## 3. Matched scanner calibration

Use a new calibration panel spanning exactly the machines, software versions and protocols intended for deployment. Keep separate test volunteers, including older adults and people with PD, with repeatability and within-person scanner-change assessments. Balance acquisition order and repeat a subset over time to estimate drift. A balanced panel is a requirement of this particular script. Missing cells would need a separately specified model.

Fit direct log offsets, ComBat and CovBat using calibration people only. Apply the frozen offsets independently to each new scan. Compare all three with raw data. Report the paired median across seven structure-specific SD ratios, each structure separately and differences between people. A lower SD could result from shrinkage. Add independent checks on diagnosis, age effects and true longitudinal trajectories. Refit the correction within bootstrap replicates when estimating training-sample uncertainty. Unseen machines require calibration before use.

## Before any freeze

Use blinded acquisition counts and synthetic data to estimate joint operating characteristics of each test, including reference error, missingness, scanner clustering and variation in disease burden. Specify the smallest clinically or scientifically useful effect and precision goal. If available data cannot support the goal, designate the study as a feasibility exercise before scoring. Link failed runs, deviations, code hashes and all prespecified results in the validation record.
