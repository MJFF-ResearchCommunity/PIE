# PIE imaging follow-up

17 December 2026 · Exploratory research · Repository baseline 898b7c0

## What merits a new study

**Prioritise independent testing of FLAIR lesion volume.** The revised boundary rule reduced the average volume shortfall from 7.94 to 1.83 mL on 110 scans. It improved overlap and absolute agreement, while individual lesion detection remained weak. A second promising result concerns calibration when the same volunteers visit all scanners. Neuromelanin asymmetry also showed a modest biological association.

| Question | New evidence | Decision |
|---|---|---|
| FLAIR lesion volume | Median Dice 0.770 and volume ICC 0.950 on 110 reused cases | Seek external manual labels and repeat the biological checks |
| Neuromelanin laterality | Left–right contrast vs DaT asymmetry, ρ 0.314 in 308 patients | Replicate on new patients |
| Diffusion free water | Putamen AUROC 0.513 in 385 prodromal participants | Do not use for classification |
| Ventricular change | Noise 1.26 times the benchmark after changing the compartment | Reject the substitution |
| Scanner calibration | Spread 0.634 times ComBat in 20 held-out travellers | Test on another matched panel |

### How to read the results

PIE’s [validation record](validation.md) documents inaccurate measurements, inadequate repeatability, weak biological associations and missing data. Those problems require different tests. A biological association cannot establish diagnostic accuracy. A technically accurate segmentation still needs validation for its intended use.

The [first plan](imaging_followup_plan.md) and [technical addendum](imaging_followup_addendum.md) were written locally and hashed before their respective new outcomes. Earlier results were already known. This is a targeted literature review and exploratory reanalysis. No independent registration, new clinical cohort or model promotion occurred.

### Scope

The analyses used data from the [Parkinson’s Progression Markers Initiative](https://www.ppmi-info.org/) (PPMI, RRID:SCR_006431), the MICCAI WMH Challenge and ON-Harmony. Only aggregates are reported. Individuals were the resampling units. Brackets denote percentile 95% intervals from 2,000 resamples unless stated otherwise. They describe uncertainty for each comparison separately. The five questions do not form a multiplicity-controlled confirmatory study. Production measures, validation flags and frozen analyses are unchanged.

## FLAIR boundaries explain much of the volume error

**Both original technical thresholds were exceeded on reused data.** The old rule had high volume correlation with manual labels (r 0.941) despite severe underestimation. A high Pearson correlation can persist when every prediction is too small. Absolute agreement exposes the scale error.

### Why test the boundary

[TrUE-Net](https://pubmed.ncbi.nlm.nih.gov/34325148/) combines three planes. PIE applies a white-matter mask and a 0.5 probability cutoff. [FSL's example](https://pages.fmrib.ox.ac.uk/fslcourse/practicals/truenet/index.html) illustrates a different threshold and calls for dataset-specific evaluation. [LOCATE](https://pmc.ncbi.nlm.nih.gov/articles/PMC6996003/) shows why a single threshold can miss heterogeneous lesions. [Independent validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11534282/) also shows greater variability at low burden. The archived outputs were binary, so the new experiment tested recovery of adjacent bright tissue. It cannot distinguish masking, preprocessing and network errors.

### What changed

Each native FLAIR mask seeded 26-connected growth within 3 mm. Added voxels had to exceed the median plus 2.5 robust standard deviations in a 4–12 mm shell around the seeds. This was one fixed research choice. The shell combines positive finite voxels across the scan. The median absolute deviation (MAD) is multiplied by 1.4826 to estimate scale. The rule can extend beyond the original white-matter mask. It cannot initiate a lesion without a seed.

| Technical outcome | Original | Revised | Paired change [95% interval] |
|---|---|---|---|
| Median Dice | 0.641 | 0.770 | +0.129 [0.091, 0.162] |
| Raw volume ICC(2,1) | 0.646 | 0.950 | +0.304 [0.192, 0.361] |
| Mean absolute volume error | 50.2% | 22.4% | −27.8 percentage points |
| Mean lesion recall | 0.446 | 0.450 | +0.005 |
| Mean lesion F1 | 0.583 | 0.589 | +0.006 |

Candidate Dice was 0.770 [0.724, 0.796] and ICC was 0.950 [0.938, 0.975]. Both exceed the 0.70 and 0.85 bars. Paired intervals preserve scanner counts. All 110 old masks reproduced their stored scores on the verified native grids. No case failed. Original and candidate marginal intervals resample people in the current row order, so historical bootstrap endpoints may differ slightly.

## Where FLAIR still fails

**The gain concerns lesion extent.** White matter hyperintensities (WMH) are bright regions on FLAIR. Of all missed reference volume, 72.6% lay within 3 mm of an existing seed. The rule recovered 53.1% of missed volume. Of the added volume scored by the challenge, 71.6% matched the reference. These are volume-weighted fractions. The average scan still had fewer than half its individual lesions detected.

| Scanner | n | Dice before → after | ICC before → after |
|---|---|---|---|
| Utrecht Philips 3 T | 30 | 0.660 → 0.746 | 0.591 → 0.948 |
| Singapore Siemens 3 T | 30 | 0.629 → 0.791 | 0.740 → 0.955 |
| Amsterdam GE 3 T | 30 | 0.670 → 0.752 | 0.809 → 0.982 |
| Amsterdam Philips PET/MR | 10 | 0.588 → 0.727 | 0.767 → 0.974 |
| Amsterdam GE 1.5 T | 10 | 0.506 → 0.686 | 0.531 → 0.881 |

The last two scanners were absent from the challenge training split. Together they reached median Dice 0.703 and ICC 0.906. The 1.5 T scanner still missed 0.70. Prior PIE results on all five were known. The exact training exposure of the distributed weights remains unverified. The revised mean of 14.70 mL versus 16.54 mL manual still had limits of agreement from −14.62 to +10.95 mL. Individual interpretation is unsafe on this evidence.

### Independent test to run next

Freeze the current rule, model hashes, preprocessing, grid checks and all exclusions. Confirm no participant or weight-training overlap. Obtain matched T1, raw FLAIR and blinded manual vascular WMH masks. The [Emory WMH collection](https://zenodo.org/records/18339994) is a candidate with managed access. Verify paired T1 coverage and annotation conventions first. No access request was submitted.

Use the [challenge metrics](https://pubmed.ncbi.nlm.nih.gov/30908194/) and report Dice, absolute ICC, bias, limits, added false positives, small-lesion sensitivity, low burden and scanner strata. Keep failures in the denominator. Prespecify handling of empty references and other pathology. Repeat G2 on newly generated outputs using the original covariates. Original age ρ 0.337 missed 0.35 and vascular risk ρ 0.067 passed. The old table cannot answer either question for new masks. Keep the T1 covariate for now.

## Neuromelanin tracks the side of dopaminergic loss

**Left–right differences agreed modestly across modalities.** A patient with lower nigral contrast on one side tended to have lower dopamine transporter binding in the putamen on that side. The analysis tests whether asymmetries covary across people. It does not measure individual side-classification accuracy.

### The original target mixed protocols

PIE obtained PD–control AUROC 0.631 on Siemens GRE-MT against a target of 0.743 from TSE-FS. [Hirose and colleagues](https://link.springer.com/article/10.1007/s00702-026-03179-z) found weak cross-protocol correlation for nigral contrast in the same patients (r 0.233). [Cho and colleagues](https://pubmed.ncbi.nlm.nih.gov/32886201/) examine heterogeneity in diagnostic performance. [Trujillo and colleagues](https://academic.oup.com/brain/article/147/2/337/7260770) describe the technical and biological work needed for biomarker use. Keep sequence, disease stage and intended use explicit.

### Paired test on previously used scans

Of 459 native rows, 458 had matching successful tables. QC removed 36, short slabs removed 2 and missing contrast removed 10. This left 410 full-coverage Siemens scans, including 344 with Parkinson’s disease. Of these, 308 had bilateral Xing postcommissural putamen binding within 180 days. The median gap was 69 days. DaT dates are recorded by month. The first day represents that month. Two represented dates followed the MRI.

| Contrast against ipsilateral binding | People | Spearman ρ [95% interval] |
|---|---|---|
| Left minus right, primary | 308 | 0.314 [0.212, 0.413] |
| Same test within 90 days | 215 | 0.304 [0.178, 0.424] |
| Left / right separately | 308 | 0.291 [0.180, 0.388] / 0.206 [0.096, 0.315] |
| Bilateral means | 308 | 0.236 [0.128, 0.344] |
| Side with lower binding | 301 | 0.198 [0.092, 0.312] |

The last row excludes seven ties. [Park and colleagues](https://thejcn.com/DOIx.php?id=10.3988%2Fjcn.2022.0147) motivate anatomical matching using high-resolution MRI and PET. Here the measures were native snceg contrast and SPECT. Verify laterality, receive-field asymmetry and slab coverage in an independent cohort. Preserve the fresh Stage 2b-R and Stage 3 exclusion lists and the separate longitudinal question. The previously reported projected ICC 0.945 came from within-session halves. A true rescan is still needed.

Stage 3 also needs careful interpretation. Its frozen upper confidence limit criterion of at least 0.633 tests compatibility with the benchmark. It cannot establish equivalence or noninferiority. That claim would require an independently justified margin and a lower bound on the performance difference.

## Diffusion needs a closer anatomical match

**Whole-putamen free water did not separate the prodromal groups.** [Burciu and colleagues](https://pubmed.ncbi.nlm.nih.gov/28899020/) studied change in posterior substantia nigra free water over time in PD. [The iRBD putamen study](https://pubmed.ncbi.nlm.nih.gov/37342973/) linked dorsoposterior putamen free water to dopaminergic imaging in idiopathic REM sleep behaviour disorder. Neither directly predicts cross-sectional performance for the whole putamen in a mixed prodromal group.

### Same participants and correction strata

Among 453 prodromal candidates, 61 failed processing or QC and seven lacked a DaT label. All 385 remaining had eligible bilateral measurements. The comparison used 146 deficient and 239 normal participants, matching 30,294 pairs within vendor and correction tier. Both methods used the same resampled people. Only two participants were Philips. The rest were Siemens.

| Test | Estimate [95% interval] |
|---|---|
| Posterior nigral AUROC | 0.483 [0.423, 0.543] |
| Whole-putamen AUROC | 0.513 [0.450, 0.572] |
| Paired difference | +0.030 [−0.046, +0.106] |
| Putamen vs percent-expected binding, ρ | −0.004 [−0.105, +0.098] |

The quality flag tests the nigral fit. A putamen mean requires only three finite voxels. Reprocessing should report putamen-specific valid fractions, verify masks against native anatomy and assess registration and partial volume. The October QC loss was selective. Reusing its sample improves comparability but preserves that selection. Do not unlock the gated SAA analysis.

### What the signal can identify

[Golub and colleagues](https://pubmed.ncbi.nlm.nih.gov/33270935/) show the specificity problem with single-shell fits. Two synthetic isotropic tissue examples with 10% and 25% water and tissue diffusivities of 0.800 and 0.6363 × 10⁻³ mm²/s give identical normalised signals at b=0 and 1000 (1 and 0.409375). At b=2000 they separate to 0.182 and 0.211. Extra shells help in this example. They do not establish model accuracy in vivo. Keep the single-shell estimate quarantined.

## Nigral tensor values can pass QC and still shift

**A numerical check recovered the pure-tissue tensor.** In PIE's original real-data test, however, posterior nigral mean diffusivity (MD) gave AUROC 0.574 [0.495, 0.652]. Agreement with manual ROI measurements was weak for fractional anisotropy (FA, ρ 0.39) and absent for MD (ρ −0.01). This is a measurement problem before it is a prediction problem.

### A controlled signal mixture

PIE fitted a tensor by weighted least squares to 60 noiseless directions at b=1000 and one b0. The fixed tissue eigenvalues were 1.1, 0.7 and 0.6 × 10⁻³ mm²/s. Water with diffusivity 3 × 10⁻³ mm²/s was added to the signal. Every fit passed physicality checks. The pure tissue result was accurate within 10⁻⁸.

| Water signal fraction | MD in 10⁻³ mm²/s | FA | Physical fit |
|---|---|---|---|
| 0% | 0.800 | 0.319 | Yes |
| 5% | 0.845 | 0.302 | Yes |
| 10% | 0.893 | 0.285 | Yes |
| 20% | 0.996 | 0.253 | Yes |

The simulation illustrates how a small region can pick up signal from neighbouring tissue. It cannot identify the cause of the PPMI failure. [Diagnostic FA evidence](https://pubmed.ncbi.nlm.nih.gov/27709279/) cautions against using nigral FA alone. [Langley and colleagues](https://pubmed.ncbi.nlm.nih.gov/34805996/) show that iron can also complicate diffusivity interpretation.

### Prioritise agreement before classification

Use the existing 40-session QSIPrep comparison to isolate preprocessing effects. Keep its own ICC(2,1) threshold of 0.75. Separately, have blinded raters delineate the same posterior compartment in native space. Compare overlap, coverage, raw bias and repeat scans before testing any new biological hypothesis. Freeze a dorsoposterior putamen definition on independent anatomy before computing its association.

One implementation detail matters. In the current DWI driver, free water is fitted inside the dilated smaller-region mask intersected with the brain. The field fw_brain_median uses only positive fitted voxels. It should be interpreted as a restricted summary. Do not infer a whole-brain age control from the field name.

## Ventricular change remains too noisy

**Including the choroid plexus produced little improvement.** Adjacent structures can exchange labels. The test added the ipsilateral choroid plexus to each lateral ventricle and kept the inferior horn separate. The resulting compartment includes tissue. It changes the anatomical quantity and cannot be described as a corrected CSF measurement.

### Replicate visits and change answer different questions

The same-scanner PPMI sample included 320 patients and prodromal participants with 747 visits. There were 106 people with at least three visits for noise and baseline-step estimates, and 316 with at least 0.75 years for annual change. Each person's straight-line residuals include biological departures from linearity. No control had repeat T1 visits in the original table.

| Endpoint | Original | Composite |
|---|---|---|
| Hemispheric noise SD | 2.673% | 2.627% |
| Bilateral minimum detectable change, 95% | 7.27% | 7.13% |
| First-visit step | +0.96% | +1.00% [−0.30, +2.23] |
| Median annual change | +3.35% | +3.18% [2.87, 3.51] |

The paired noise ratio was 0.983 [0.968, 0.998]. The small reduction could partly reflect the larger denominator. Relative to the historical 2.35% error benchmark, the ratio remained 1.261 [0.959, 1.599]. The upper bound exceeded one. The first-visit interval extended outside ±1.5%. Only the rate met the original ventricular plausibility criterion. The benchmark concerns the original anatomy.

Nine independent ON-Harmony travellers contributed 54 repeat sessions on their respective home scanners. The paired noise ratio was 0.985 [0.920, 1.058]. This small second sample did not confirm a reduction. It tests repeatability in younger adults, with no evidence about progression in PD.

### Better next experiment

[Reuter and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC3389460/) describe symmetric within-person templates that avoid privileging baseline. [Jovicich and colleagues](https://pubmed.ncbi.nlm.nih.gov/23668971/) compare longitudinal and cross-sectional processing. Prefer PIE's longitudinal pilot after obtaining control follow-ups. Compare both pipelines on identical scans, including a same-day negative control, true longitudinal change and scanner changes. A participant-specific template must never import future visits into a prospective baseline predictor.

The original hippocampus met the noise and step criteria and declined by 1.00% per year. Keep its evidence separate. A failure of the joint longitudinal criteria does not invalidate PIE’s cross-sectional T1 volumes.

## Scanner calibration using travelling participants

**The direct calibration reduced median across-scanner spread by 36.6% relative to ComBat.** Its advantage depends on observing the same people on all machines. PIE cannot infer these offsets from an ordinary unpaired cohort.

[CovBat](https://pubmed.ncbi.nlm.nih.gov/34904312/) targets covariance left by ComBat. In PIE's original PPMI experiment, the reduction in excess scanner AUROC was 0.006 (p=0.20). Here the question concerns precision within a person. [Maikusa and colleagues](https://pubmed.ncbi.nlm.nih.gov/34402132/) provide a precedent for estimating scanner effects directly in travellers. [Multicentre harmonisation evidence](https://pubmed.ncbi.nlm.nih.gov/38263181/) motivates fitting every transformation inside training folds.

### A calibration that can be used on one new scan

In each of two phases, ten adults visited all six scanners. For each held-out person, we used the other nine to estimate each scanner's average log-volume deviation from each training person's own mean. We divided the held-out volume by the resulting scanner multiplier. The test person's other visits entered evaluation only. ComBat and CovBat used 91 training features with age, sex and eTIV protected. CovBat adjusted 8–11 components.

| Spread ratio across seven structures | Median [95% interval] |
|---|---|
| Direct calibration / ComBat | 0.634 [0.565, 0.691] |
| Direct calibration / raw | 0.710 [0.651, 0.757] |
| ComBat / raw | 0.943 [0.871, 1.149] |
| CovBat / ComBat | 1.189 [1.089, 1.287] |
| CovBat / raw | 1.168 [1.042, 1.417] |

A ratio below one means less variation. The SD across people of their average values stayed at 99.8–100.03% of raw across all 15 labels after direct calibration. Balance makes preservation of log means largely mechanical. No disease effects were tested. Ventricles illustrate the risk of small-sample correction. Spread rose from 3.10% raw to 6.81% with ComBat and 8.09% with CovBat. Direct calibration gave 2.89%. Resampling was within phase on held-out results, conditional on overlapping training fits.

The [ON-Harmony dataset](https://openneuro.org/datasets/ds004712) had already been studied in PIE. It includes healthy adults aged 19–50. Replicate in older travellers and patients with a separate calibration panel, assess scanner drift and audit eTIV registration failures. Keep ComBat as the existing default.

## Validation priorities and remaining gaps

**Use the next independent sample to resolve a specific uncertainty.** This was a targeted review of primary studies, technical documentation and reviews retrieved on 17 December 2026. Search topics included WMH thresholding, cross-protocol neuromelanin contrast, side-matched dopamine measures, nigral and striatal diffusion, longitudinal templates and travelling-subject calibration. No systematic-review or exhaustive-search claim is made.

### Priority 1 · Lesion volume

Lock the 3 mm boundary rule. Use a disjoint manual reference set and an unchanged biological endpoint in a new sample. Require paired improvement and both original technical thresholds. Keep low-burden sensitivity and false positives visible. Use the prior age rule (ρ at least 0.35, lower bound above 0.18) and vascular-risk rule (lower bound above zero). Review the separate FLAIR platform comparison before interpreting cross-machine differences.

### Priority 2 · Neuromelanin and scanner effects

For neuromelanin, retain the fresh-participant exclusions and sequence-specific analyses. Repeat acquisition in different sessions to test asymmetry reliability. For scanner calibration, fix the scanner list, training travellers and assessment travellers before processing. Recalibrate after hardware or protocol changes. Preserve age and disease effects in independent data before wider adoption.

### Priority 3 · Diffusion and longitudinal MRI

Keep the two null revisions on record. For diffusion, establish regional fidelity and between-pipeline agreement before a new prodromal study. For ventricular change, obtain follow-up T1 scans of controls for the existing pilot. Avoid presenting a group annual rate as individual change.

### Other entries in the register

The earlier Ch4 failure already has a separately validated probability-weighted replacement. ScLimbic convergence remains weak. Cortical thickness was paused. The rs-fMRI workflow still needs a suitable post-fix run and protocol census. [Ciric and colleagues](https://pubmed.ncbi.nlm.nih.gov/28302591/) support evaluating residual motion and distance effects alongside reliability. Sparse SV2A and tau PET series cannot support a comparable pipeline claim. These are separate from failed numerical gates. No pending frozen study was consumed.

See the [reproduction instructions](imaging_followup_run.md), [initial designs for replication](imaging_followup_replication.md) and [subsequent pilot results](external_imaging_results.md). Only aggregate results are reported.
