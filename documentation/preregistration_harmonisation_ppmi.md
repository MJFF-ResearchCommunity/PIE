# Pre-registration: ComBat harmonisation across PPMI's own T1 scanners and protocol phases (first stage of K4)

**Status: FROZEN 2026-10-15**, before any gate statistic was computed on real data (hashes in the run log). **Run once on 2026-12-13: PASSED**, all three gates: batch AUROC after harmonisation 0.391 (logistic) and 0.516
(forest) against the 0.60 bar; the three age effects within 0.9 %; largest PD − HC d gap 0.027 against 0.10. The run was
on the ARM64 machine, after eTIV was filled there for 183 scans; both deviations were logged before the run. Every
number, and what limits the reading, is in the [run log](#run-log) and the [per-volume table](#result-pd--hc-effect-size-per-volume).

**Gate 1's chance level was measured afterwards** (13 December, a separate pre-registered analysis:
[preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md)). It is 0.375 for the
logistic classifier and 0.441 for the forest, not the 0.50 this document assumed. The scores are 0.016 and 0.074 above
it, within the 0.10 allowance. The forest still detects batch (p 0.001). The pass stands as frozen.

At the freeze no harmonisation, classifier or effect estimate had been computed on real volumes. The counts in the
Sample section come from the script's loader only (cohort, batch labels, missingness).

## Why

PIE will pool T1 volumes across the MRI CSF-SAA consortium (PPMI, ADNI, BEAT-PD, PPP, Stanford). `harmonize.combat`
has been tested on simulated data only (documentation/imaging.md, Harmonisation): it matches neuroCombat, and recovers
known site effects when sites differ in age range.

Before any cross-cohort use, it has to work across PPMI's own acquisition batches. These batches are:
- PPMI-1 (before 2020) and PPMI 2.0 (2020 on);
- three vendors;
- 1.5 T and 3 T.

PIE's T1 volumes already differ by batch: agreement with PPMI's FreeSurfer 7 runs from CCC 0.80 (GE) to 0.88
(Siemens), and from 0.82 (1.5 T) to 0.86 (3 T). PPMI is the easy case: one protocol family, one consortium, and
controls in every batch. If harmonisation fails here, it is not used on ADNI.

## Disclosure: what has already been seen

- **Batch differences in agreement:** PIE's agreement with FS7 by vendor and field strength (above).
- **Age associations:** in 1,800 scans, thalamus r −0.42, hippocampus −0.36, ventricles +0.40.
- **Normative z-scores with a 6-group site term:** controls' z SD 1.08–1.16, too many parameters for 165 controls.
- **No ComBat run on real PPMI volumes:** none known.
- **The batch counts below** (15 Oct 2026), from cohort labels, scanner tags and missingness only.

## Method

- **Features (91):** FastSurfer volumes (`fastsurfer_idps.csv`, pinned build), from each participant's earliest QC-passing, real-dated T1:
  - left and right lateral and inferior lateral ventricles, cerebellar white matter and cortex, thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens, ventral DC and cerebral white matter (26);
  - 3rd and 4th ventricles and brainstem (3);
  - the 62 DKT cortical parcel volumes.

  Not included: WM hypointensities, choroid plexus, CSF, and the ScLimbic and CAT12 measures (other pipelines, not every scan).
- **Batch:** vendor × protocol phase × field strength (`Manufacturer`, `protocol_phase`, `MagneticFieldStrength`).
  - Vendor × phase alone would mix 1.5 T and 3 T scanners within PPMI-1 batches.
  - Scanner model is reported in the confounding table, not used: only 5 models have ≥ 10 controls.
- **Minimum 10 controls per batch.** ComBat needs ≥ 2 rows per batch. With 10, every training fold of a 5-fold split keeps ≥ 8 per batch and every test fold ≥ 2. Smaller batches are excluded and counted, with their PD.
- **Harmonisation:** `harmonize.combat(df, features, "batch", ["age", "sex", "eTIV"], nonlinear=("age",), spline_df=4)`.
  - Empirical Bayes.
  - Age is a cubic B-spline: ComBat-GAM in the sense of Pomponio et al. 2020, though unpenalised.
  - Sex and FreeSurfer eTIV (validated, r 0.992 against FS7) are linear.

## Sample

Baseline T1 of every healthy control and PD participant in PIE (PPMI cohort labels). Counts on 15 Oct 2026, after
excluding scans without a batch, age, sex, eTIV or volume:

| Batch (vendor, phase, field) | HC | PD |
|---|---|---|
| GE, PPMI-1, 1.5 T | 27 | 64 |
| GE, PPMI-1, 3 T | 14 | 45 |
| GE, PPMI 2.0, 3 T | 17 | 73 |
| Philips, PPMI-1, 1.5 T | 11 | 41 |
| Philips, PPMI-1, 3 T | 12 | 17 |
| Philips, PPMI 2.0, 3 T | 11 | 77 |
| Siemens, PPMI-1, 1.5 T | 13 | 69 |
| Siemens, PPMI-1, 3 T | 86 | 243 |
| Siemens, PPMI 2.0, 3 T | 24 | 90 |
| **Used (9 batches)** | **215** | **719** |
| Excluded, < 10 HC: other vendor, PPMI 2.0, 1.5 T; GE PPMI-1 0.7 T; Siemens PPMI 2.0 1.5 T | 6 | 12 |

Exclusions before batching:
- HC: 2.
- PD: 197, of which 193 have no eTIV. These are T1s processed after the eTIV run. `run --etiv` is run before this analysis, and whatever is still excluded at the run is counted.

The controls are 61.5 ± 11.6 years old (31–83): 60.3 in PPMI-1 and 64.9 in PPMI 2.0. The age difference is why the
classifier sees covariate-residualised volumes (below).

## Gates (all three for `HARMONISATION_PPMI_T1` = pass)

| Gate | Statistic | Threshold | Source |
|---|---|---|---|
| 1. Batch removed | Macro one-vs-rest AUROC of predicting batch from harmonised volumes, out of fold; mean of 10 repeats of stratified 5-fold CV (seeds 20261015 + r) | **≤ 0.60 for both classifiers** (0.50 = chance) | Fixed at the freeze. No published standard threshold |
| 2. Age kept | Controls' age β per decade of bilateral hippocampus, thalamus and lateral ventricles (OLS with sex and eTIV), harmonised against the unharmonised within-batch estimate (batch fixed effects) | **\|β_h − β_raw\| / \|β_raw\| ≤ 0.10 for all three** | Fixed at the freeze |
| 3. No inflation | PD − HC Cohen's d per volume (OLS with age, sex, eTIV; β / residual SD), ComBat protecting diagnosis against the unharmonised within-batch estimate | **\|d_protected − d_within-batch\| ≤ 0.10 for all 91** | Fixed at the freeze. Rationale: Nygaard et al. 2016 |

**Gate 1, how the classifiers are run.** In every training fold:
1. ComBat is fitted on the training controls (no label) and applied to the held-out fold (`combat_apply`).
2. Volumes are residualised on age, age², sex and eTIV, fitted on the training rows.
3. The classifier is trained on the training rows and scored on the held-out rows.

Step 2 is there because ComBat keeps covariate effects on purpose. Without it, a classifier would detect batch from
the PPMI-1/2.0 age difference rather than the scanner. The two classifiers are fixed:
- multinomial logistic regression (L2, C = 1, standardised inputs);
- random forest (500 trees, seed as the fold seed).

**Gate 1 may fail even if ComBat works as designed.** ComBat removes each feature's location and scale, not batch
differences in covariance. Chen et al. 2022 showed that machine learning still identified scanner manufacturer after
ComBat in ADNI, and that CovBat removed it. A linear classifier on residuals cannot see covariance; the random forest
can. Requiring both is the stricter reading, chosen so that a pass supports multivariate (classifier) use. If only
the forest fails, the reading is "location and scale harmonised, covariance not". CovBat is then the next step before
any classifier pools PPMI batches or cohorts.

**Gate 3: why it is measured against a within-batch reference.** Protecting the label keeps group differences, but
when the PD share differs by batch it can overstate them. The 9 batches here run from 59 % to 88 % PD. The
unharmonised regression with batch fixed effects is the reference: it estimates the within-batch difference without
any harmonisation step.

**Reported regardless:**
- the flow, the batch × diagnosis table and the excluded batches;
- the confounding report of the label-protecting fit (`harmonize.confounding_report`): counts, PD share and covariate means per batch, Cramér's V, flagged batches;
- gate 1 per classifier: mean, minimum and maximum over the repeats, for harmonised and unharmonised volumes, plus the covariates-only AUROC (age, sex, eTIV) as the demographic floor;
- gate 2: the three βs per structure, and the pooled unharmonised β without batch terms;
- gate 3: for every volume, d within-batch, d protected and d unprotected; the median |d| of each. Unprotected d is expected to shrink toward 0 where the PD share differs by batch.

## What a pass would and would not mean

- **A pass would mean** that, for these 91 FastSurfer volumes in PPMI healthy controls:
  - PIE's spline-age ComBat removes PPMI's own scanner and protocol-phase differences, so that neither a linear nor a nonlinear classifier can tell the batch;
  - it keeps the age effects;
  - it does not inflate PD–HC differences when diagnosis is protected.

  The next stages are a public BIDS dataset, then ADNI.
- **A pass would not mean:**
  - cross-cohort harmonisation works: other scanners and populations, and labels entangled with cohort (SAA about 88 % positive in PPMI PD against about 22 % in ADNI);
  - other modalities (DWI, NM, FLAIR) are harmonised;
  - harmonised features predict better.
- **A failure** is reported with the gate that failed.
  - Gate 1 failing for the forest only points to covariance (CovBat).
  - Gate 1 failing for the logistic model, or gate 2 or 3 failing, means ComBat is not used on PIE's T1 volumes until it is understood.
  - A rerun is a new, dated pre-registration.

## Deviations policy

After the freeze, any change is logged in the run log below, with its date, before the script is run.
- A bug fix that changes no feature, batch rule, threshold, covariate or statistic is a logged deviation. The synthetic dry run must pass again and the new sha256 is recorded.
- Anything else is a new pre-registration.

The script is run once. Every number it writes is reported.

## Analysis code

`scripts/analyse_harmonisation_ppmi.py` (`venv_imaging`):
- `PYTHONPATH=. venv_imaging/bin/python scripts/analyse_harmonisation_ppmi.py --derived Imaging/derived --ppmi PPMI --out <dir>` is the real run.
- `--synthetic` is the dry run, on fully generated data: 9 batches with additive and multiplicative effects, a curved age effect, and a PD share that differs by batch.
- `tests/test_analyse_harmonisation_ppmi.py` checks it on synthetic data:
  - known batch effects are detected before harmonisation (AUROC > 0.9) and not after;
  - a batch under 10 controls is dropped;
  - all gates pass;
  - unharmonised volumes fail gate 1.

sha256 at the freeze: in the run log.

## Run log

- 2026-12-13: **gate 1's chance level measured** by a separate pre-registered analysis, frozen and run after the
  entry below ([preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md#run-log);
  1,000 permutations of the batch label among the 215 controls). Nothing in the entry below is re-run or re-judged.
  - **Chance level of gate 1's procedure:** 0.375 (logistic) and 0.441 (forest). The 0.60 bar was 0.225 and 0.159
    above chance, not 0.10.
  - **Logistic, 0.391:** 0.016 above chance (p 0.120). At chance.
  - **Forest, 0.516:** 0.074 above chance (p 0.001; above all 1,000 permutations). Within the 0.10 allowance, and a
    detected batch signal.
  - **Correction to the limits below.** They say the forest "shows no inversion". Its chance level is also under
    0.50, and it is the classifier that still finds batch.
  - **Reading:** gate 1 holds against the measured chance level. What the forest finds is either scanner differences
    that are not a per-volume shift and scale (CovBat's target), or a batch link with age, sex or eTIV that the
    linear removal leaves; the two are not separated.
- 2026-12-13: **run once: PASS (all three gates).** Clean clone at `53f3dd6`; both sha256 re-checked, as frozen; the filled table's sha256 as logged below. 56 s in a memory-capped unit on the ARM64 machine. sha256 of `harmonisation_result.json`: `e131f5623eb546b6eec7fcfe6b44f5fe3f426ef8e02d0cab76f7be1763139207`.
  - **Flow.** 2,382 participants with a T1. Usable baseline scan: 223 HC, 928 PD. Excluded for a missing batch label: 2 HC, 8 PD. In batches under 10 HC: 6 HC, 12 PD. Analysed: 215 HC and 908 PD in 9 batches.
  - **Gate 1, batch AUROC in controls: pass** (bar ≤ 0.60 for both classifiers). Mean of the 10 repeats (lowest to highest repeat):

    | Volumes | Logistic | Random forest |
    |---|---|---|
    | Unharmonised | 0.774 (0.761–0.788) | 0.752 (0.721–0.776) |
    | Harmonised | **0.391** (0.379–0.406) | **0.516** (0.501–0.539) |

    Covariates only (age, sex, eTIV; logistic): 0.581 (0.574–0.586).
  - **Gate 2, controls' age effect: pass** (bar: relative difference ≤ 0.10 for all three). β per decade, mm³:

    | Structure (left + right) | Within-batch, unharmonised | Harmonised | Pooled, unharmonised | Relative difference |
    |---|---|---|---|---|
    | Hippocampus | −252.1 | −251.3 | −245.3 | 0.003 |
    | Thalamus | −783.6 | −776.7 | −763.7 | 0.009 |
    | Lateral ventricles | +6,388.7 | +6,418.0 | +5,995.7 | 0.005 |
  - **Gate 3, PD − HC d: pass** (bar ≤ 0.10 for all 91 volumes).
    - Largest \|d protected − d within-batch\|: **0.027** (left cerebral white matter). Median 0.004; 95th percentile 0.016; none above 0.05.
    - Median \|d\|: within-batch 0.060, protected 0.058, unprotected 0.057.
    - d within-batch runs from −0.199 to +0.252 (the largest is the brainstem).
    - The mean of d protected − d within-batch is −0.003: protecting diagnosis did not push the differences up.
    - Unprotected against within-batch: largest gap 0.027 (left accumbens), median 0.005.
    - All 91 volumes: [table below](#result-pd--hc-effect-size-per-volume).
  - **Confounding report of the label-protecting fit.** Cramér's V 0.221; no batch flagged.

    | Batch | n | PD share | Mean age | Men | Mean eTIV (L) |
    |---|---|---|---|---|---|
    | GE, PPMI-1, 1.5 T | 91 | 0.703 | 60.0 | 0.637 | 1.558 |
    | GE, PPMI-1, 3 T | 59 | 0.763 | 61.3 | 0.559 | 1.616 |
    | GE, PPMI 2.0, 3 T | 90 | 0.811 | 66.5 | 0.578 | 1.600 |
    | Philips, PPMI-1, 1.5 T | 52 | 0.788 | 64.4 | 0.481 | 1.549 |
    | Philips, PPMI-1, 3 T | 29 | 0.586 | 62.4 | 0.793 | 1.477 |
    | Philips, PPMI 2.0, 3 T | 88 | 0.875 | 63.8 | 0.602 | 1.546 |
    | Siemens, PPMI-1, 1.5 T | 82 | 0.841 | 63.4 | 0.622 | 1.648 |
    | Siemens, PPMI-1, 3 T | 329 | 0.739 | 61.3 | 0.629 | 1.549 |
    | Siemens, PPMI 2.0, 3 T | 303 | 0.921 | 64.0 | 0.637 | 1.594 |
  - **Limits on the reading.**
    - **The harmonised logistic AUROC is below chance (0.391).** The gate has no lower bound, so it passes as frozen. A score under 0.5 does not mean the batch can be told: the classifier's out-of-fold guesses are wrong more often than right. The likely cause (an interpretation, not tested) is the design itself. ComBat's batch means come from each fold's training rows, so a batch's held-out rows fall on the other side of whatever the classifier learned from that batch's training rows. Small batches (11 to 17 controls) make this larger; the synthetic dry run showed it slightly (0.483). It means the 0.60 bar is easier for the logistic classifier to meet than the number suggests, and how much easier has not been measured (that needs a permutation baseline, a new analysis). The forest shows no inversion (0.516, at most 0.539 in any repeat), and in the same design unharmonised volumes score 0.75 to 0.77. **Measured later the same day** (entry above): the chance level is 0.375 for the logistic classifier and 0.441 for the forest, so the forest's 0.516 is 0.074 above chance and the sentence about the forest is corrected.
    - **eTIV is a covariate and is not harmonised.** Its batch means run from 1.477 to 1.648 L and do not follow the share of men. The 180 scans filled on 13 December have larger eTIV within sex than their batch's earlier scans (deviations entry). Gate 3 passed with them in (that batch is 92 % PD).
    - **Scanner model is not in the batch label**, as frozen. Differences between models inside a batch are not tested here.
    - **Scope:** 91 FastSurfer volumes, PPMI's nine batches; gates 1 and 2 in controls. Nothing here covers pooling with another cohort, other modalities, or prediction.
    - **Machine:** run on the ARM64 machine. The Python packages are the same pinned versions, and the synthetic dry run gives the laptop's numbers there. The run was not repeated on the laptop.
  - **Status.** `HARMONISATION_PPMI_T1` = pass. Next stages, as planned: a public BIDS dataset, then ADNI.
- 2026-12-13: **deviations, logged before the run.** No gate statistic has been computed on real volumes.
  - **Machine.** The analysis runs on the ARM64 machine (aarch64 Linux under WSL2), not on the laptop. Its environment is built from `requirements-imaging-aarch64.lock`: numpy, pandas, scipy, scikit-learn, statsmodels, neurocombat and patsy have the same pinned versions as in the x86-64 lock. On this machine the 10 synthetic tests pass, and the synthetic dry run gives the numbers logged on 15 October (logistic 1.000 → 0.483; forest 0.997 → 0.495; age relative difference 0.017; maximum \|d gap\| 0.031; all gates pass). Both sha256 are as frozen, in a clean clone.
  - **eTIV.** `run --etiv` had not been run on the laptop after the last scans were segmented. With the laptop's table, no HC and 183 PD baseline scans had no eTIV, 180 of them in the Siemens PPMI 2.0 3 T batch. Instead of `run --etiv` over the whole table on the laptop, eTIV was computed on the ARM64 machine, with the same function (`fastsurfer.talairach_etiv`), for those 183 scans only. FreeSurfer runs through an emulator there, so the step first passed its own pre-registered check ([preregistration_platform_arm64.md, check 2](preregistration_platform_arm64.md#check-2-freesurfers-etiv-step-under-emulation)): on 9 scans the largest difference from the laptop's eTIV is 5.8e-16 of the value. All 183 scans got an eTIV; `talairach_afd` rejected none. The values were written into a copy of the laptop's table, into empty cells only: 183 lines differ and every other line is identical. Later visits were not filled; the loader reads each participant's baseline row only.
  - **What the filled values look like** (eTIV, sex and scanner model only; details in the check's run log). In the Siemens PPMI 2.0 3 T batch the 180 filled PD scans have a median eTIV of 1.626 L against 1.553 L for the 99 PD scans that already had one. More of them are men (69 % against 57 %), and within sex they are still larger (men 1.671 against 1.596 L, women 1.481 against 1.462 L). Their scanner models differ (mostly Prisma_fit). The platform check rules out the machine as a cause. Scanner model is not part of the batch label, as frozen.
  - **Inputs.** The laptop's derived tables as archived on 10 December: `fastsurfer_idps.csv` of 11 November (sha256 `55afdb9222b23a60464376130dfc9524d7c2ac0ec434329e32e3be9eda8b395b`); the filled copy the analysis reads has sha256 `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459`. The archive holds no `t1_visual_qc.csv`; the number of usable baseline scans equals the freeze's (223 HC, 928 PD). The PPMI study tables are the 8 September 2026 download, read in place from the drive.
  - **Sample at the run** (loader only: cohort, batch labels, missing values). Excluded before batching: HC 2, PD 8, all for a missing batch label; none for eTIV, age, sex or a volume. Excluded batches under 10 HC: 6 HC, 12 PD (the same three batches as at the freeze). **Used: 9 batches, 215 HC, 908 PD** (719 PD at the freeze). Eight batches have the counts of the Sample table; Siemens PPMI 2.0 3 T has 24 HC and 279 PD (90 PD at the freeze). Its PD share is 92 %, so the 9 batches now run from 59 % to 92 % PD (59 % to 88 % at the freeze). The controls are 61.6 ± 11.7 years old (31–83).
- 2026-10-15: **frozen**, gates as drafted (approved). sha256: `analyse_harmonisation_ppmi.py` `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592`; `harmonize.py` `b67d0bb66da724fdf4b5fffe633b306a15a290c18e4cac8eb0bfeff8bf4f6245`.
- 2026-10-15: drafted. The synthetic dry run passed:
  - batch AUROC, logistic: 1.000 raw → 0.483 harmonised;
  - batch AUROC, forest: 0.997 → 0.495;
  - age relative difference ≤ 0.017;
  - maximum \|d gap\| 0.031.

  Batch counts were taken from the real tables (counts only).

## Result: PD − HC effect size per volume

Run of 13 December 2026. Cohen's d of PD − HC (OLS with age, sex, eTIV; β / residual SD) for each of the 91 volumes: unharmonised with
batch fixed effects (the reference), after ComBat protecting diagnosis, and after ComBat without protection. Gate 3
compares the first two.

| Volume | d within-batch | d protected | d unprotected |
|---|---|---|---|
| `vol_Left_Lateral_Ventricle` | +0.011 | -0.003 | -0.004 |
| `vol_Right_Lateral_Ventricle` | +0.065 | +0.056 | +0.055 |
| `vol_Left_Inf_Lat_Vent` | +0.016 | -0.003 | -0.006 |
| `vol_Right_Inf_Lat_Vent` | +0.072 | +0.055 | +0.050 |
| `vol_Left_Cerebellum_White_Matter` | +0.084 | +0.083 | +0.082 |
| `vol_Right_Cerebellum_White_Matter` | +0.144 | +0.136 | +0.133 |
| `vol_Left_Cerebellum_Cortex` | +0.066 | +0.067 | +0.065 |
| `vol_Right_Cerebellum_Cortex` | +0.076 | +0.078 | +0.076 |
| `vol_Left_Thalamus` | +0.138 | +0.135 | +0.131 |
| `vol_Right_Thalamus` | +0.135 | +0.142 | +0.138 |
| `vol_Left_Caudate` | -0.081 | -0.086 | -0.084 |
| `vol_Right_Caudate` | -0.056 | -0.056 | -0.055 |
| `vol_Left_Putamen` | -0.082 | -0.086 | -0.084 |
| `vol_Right_Putamen` | -0.106 | -0.107 | -0.105 |
| `vol_Left_Pallidum` | +0.142 | +0.151 | +0.149 |
| `vol_Right_Pallidum` | +0.178 | +0.187 | +0.183 |
| `vol_Left_Hippocampus` | -0.028 | -0.023 | -0.021 |
| `vol_Right_Hippocampus` | -0.017 | -0.011 | -0.008 |
| `vol_Left_Amygdala` | -0.110 | -0.107 | -0.105 |
| `vol_Right_Amygdala` | -0.081 | -0.072 | -0.070 |
| `vol_Left_Accumbens_area` | +0.144 | +0.122 | +0.117 |
| `vol_Right_Accumbens_area` | +0.119 | +0.112 | +0.107 |
| `vol_Left_VentralDC` | +0.105 | +0.108 | +0.106 |
| `vol_Right_VentralDC` | +0.112 | +0.113 | +0.109 |
| `vol_Left_Cerebral_White_Matter` | +0.070 | +0.043 | +0.042 |
| `vol_Right_Cerebral_White_Matter` | +0.050 | +0.027 | +0.027 |
| `vol_3rd_Ventricle` | -0.006 | -0.015 | -0.016 |
| `vol_4th_Ventricle` | -0.015 | -0.022 | -0.022 |
| `vol_Brain_Stem` | +0.252 | +0.244 | +0.240 |
| `vol_ctx_lh_caudalanteriorcingulate` | -0.019 | -0.019 | -0.018 |
| `vol_ctx_lh_caudalmiddlefrontal` | +0.010 | +0.003 | +0.003 |
| `vol_ctx_lh_cuneus` | +0.029 | +0.027 | +0.026 |
| `vol_ctx_lh_entorhinal` | +0.049 | +0.044 | +0.043 |
| `vol_ctx_lh_fusiform` | -0.007 | +0.003 | +0.003 |
| `vol_ctx_lh_inferiorparietal` | -0.068 | -0.078 | -0.075 |
| `vol_ctx_lh_inferiortemporal` | -0.199 | -0.203 | -0.196 |
| `vol_ctx_lh_isthmuscingulate` | +0.117 | +0.115 | +0.111 |
| `vol_ctx_lh_lateraloccipital` | -0.118 | -0.121 | -0.116 |
| `vol_ctx_lh_lateralorbitofrontal` | -0.077 | -0.078 | -0.076 |
| `vol_ctx_lh_lingual` | +0.029 | +0.028 | +0.027 |
| `vol_ctx_lh_medialorbitofrontal` | -0.188 | -0.190 | -0.186 |
| `vol_ctx_lh_middletemporal` | -0.044 | -0.047 | -0.045 |
| `vol_ctx_lh_parahippocampal` | -0.063 | -0.064 | -0.061 |
| `vol_ctx_lh_paracentral` | +0.149 | +0.147 | +0.143 |
| `vol_ctx_lh_parsopercularis` | -0.005 | -0.007 | -0.007 |
| `vol_ctx_lh_parsorbitalis` | -0.009 | -0.023 | -0.022 |
| `vol_ctx_lh_parstriangularis` | -0.021 | -0.028 | -0.028 |
| `vol_ctx_lh_pericalcarine` | +0.014 | +0.011 | +0.011 |
| `vol_ctx_lh_postcentral` | +0.062 | +0.053 | +0.051 |
| `vol_ctx_lh_posteriorcingulate` | +0.056 | +0.060 | +0.059 |
| `vol_ctx_lh_precentral` | +0.103 | +0.102 | +0.100 |
| `vol_ctx_lh_precuneus` | +0.034 | +0.035 | +0.033 |
| `vol_ctx_lh_rostralanteriorcingulate` | -0.127 | -0.132 | -0.127 |
| `vol_ctx_lh_rostralmiddlefrontal` | -0.053 | -0.058 | -0.057 |
| `vol_ctx_lh_superiorfrontal` | +0.003 | +0.002 | +0.002 |
| `vol_ctx_lh_superiorparietal` | -0.080 | -0.083 | -0.080 |
| `vol_ctx_lh_superiortemporal` | -0.057 | -0.049 | -0.047 |
| `vol_ctx_lh_supramarginal` | +0.002 | -0.000 | -0.001 |
| `vol_ctx_lh_transversetemporal` | +0.134 | +0.124 | +0.121 |
| `vol_ctx_lh_insula` | -0.047 | -0.047 | -0.045 |
| `vol_ctx_rh_caudalanteriorcingulate` | -0.043 | -0.038 | -0.037 |
| `vol_ctx_rh_caudalmiddlefrontal` | -0.053 | -0.060 | -0.059 |
| `vol_ctx_rh_cuneus` | +0.009 | +0.012 | +0.012 |
| `vol_ctx_rh_entorhinal` | -0.036 | -0.036 | -0.033 |
| `vol_ctx_rh_fusiform` | -0.090 | -0.089 | -0.086 |
| `vol_ctx_rh_inferiorparietal` | +0.017 | +0.002 | +0.002 |
| `vol_ctx_rh_inferiortemporal` | -0.139 | -0.130 | -0.124 |
| `vol_ctx_rh_isthmuscingulate` | +0.149 | +0.140 | +0.136 |
| `vol_ctx_rh_lateraloccipital` | -0.059 | -0.056 | -0.053 |
| `vol_ctx_rh_lateralorbitofrontal` | +0.022 | +0.026 | +0.025 |
| `vol_ctx_rh_lingual` | +0.018 | +0.020 | +0.020 |
| `vol_ctx_rh_medialorbitofrontal` | -0.080 | -0.080 | -0.078 |
| `vol_ctx_rh_middletemporal` | +0.011 | +0.011 | +0.011 |
| `vol_ctx_rh_parahippocampal` | -0.126 | -0.126 | -0.121 |
| `vol_ctx_rh_paracentral` | +0.075 | +0.075 | +0.072 |
| `vol_ctx_rh_parsopercularis` | -0.168 | -0.167 | -0.161 |
| `vol_ctx_rh_parsorbitalis` | +0.033 | +0.037 | +0.036 |
| `vol_ctx_rh_parstriangularis` | +0.022 | +0.024 | +0.023 |
| `vol_ctx_rh_pericalcarine` | -0.007 | -0.013 | -0.012 |
| `vol_ctx_rh_postcentral` | +0.018 | +0.012 | +0.012 |
| `vol_ctx_rh_posteriorcingulate` | +0.060 | +0.062 | +0.061 |
| `vol_ctx_rh_precentral` | +0.102 | +0.090 | +0.087 |
| `vol_ctx_rh_precuneus` | +0.066 | +0.071 | +0.068 |
| `vol_ctx_rh_rostralanteriorcingulate` | -0.168 | -0.169 | -0.163 |
| `vol_ctx_rh_rostralmiddlefrontal` | -0.051 | -0.060 | -0.059 |
| `vol_ctx_rh_superiorfrontal` | -0.031 | -0.035 | -0.034 |
| `vol_ctx_rh_superiorparietal` | -0.033 | -0.035 | -0.033 |
| `vol_ctx_rh_superiortemporal` | -0.108 | -0.110 | -0.106 |
| `vol_ctx_rh_supramarginal` | +0.009 | -0.004 | -0.005 |
| `vol_ctx_rh_transversetemporal` | +0.024 | +0.009 | +0.008 |
| `vol_ctx_rh_insula` | -0.051 | -0.043 | -0.041 |

## References

- Johnson WE, Li C, Rabinovic A. Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics* 2007;8:118–127. doi:10.1093/biostatistics/kxj037.
- Fortin J-P, et al. Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage* 2018;167:104–120. doi:10.1016/j.neuroimage.2017.11.024.
- Pomponio R, et al. Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the lifespan. *NeuroImage* 2020;208:116450. doi:10.1016/j.neuroimage.2019.116450.
- Nygaard V, Rødland EA, Hovig E. Methods that remove batch effects while retaining group differences may lead to exaggerated confidence in downstream analyses. *Biostatistics* 2016;17:29–39.
- Chen AA, et al. Mitigating site effects in covariance for machine learning in neuroimaging data. *Hum Brain Mapp* 2022;43:1179–1195.
