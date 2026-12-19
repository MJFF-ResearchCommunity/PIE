# Imaging validation: status, evidence and log

What PIE's imaging measures have been validated against, how, with what result, and what is still being validated.
Updated **18 December 2026**. Detailed methods and tables live in the module pages
([imaging.md](imaging.md), [imaging_nm_datscan.md](imaging_nm_datscan.md), [imaging_dwi.md](imaging_dwi.md),
[fmriprep.md](fmriprep.md)) and in the pre-registrations linked below. This page is the summary and the running log.
It is updated whenever a validation result or a pre-registration changes.

All numbers are aggregates, from PPMI data unless a line names another dataset. No participant-level data appear
here or in the linked pages.

## How to read it

Each measure family ends in one of five statuses:

| Status | Meaning | In the assembled table |
|---|---|---|
| **Validated** | Passed its pre-specified checks on PPMI data | Used by default |
| **Validated, with limits** | Passed, within a stated context of use (named below) | Used by default, with the limit documented |
| **Exploratory** | Failed a pre-specified check, or no fair check exists yet; the failure is reported | Exported, flagged, not used by default |
| **In validation** | A frozen test is running or waiting for data | Exported, not yet relied on |
| **Not offered** | Out of scope for now | Not exported |

The rules behind these statuses:
- **Pre-registered:** each test's question, sample rule, measure and pass rule are frozen in a dated document before the outcome is computed.
- **Run once:** a test is not repeated until it passes.
- **Every number reported:** failures stay in the record next to every attempt.
- **Fully synthetic dry runs:** dry runs of a frozen analysis use fake values and labels only.

Evidence is graded in three layers, used where they make sense:
- **technical:** repeatability, and agreement with a reference measurement;
- **biological:** known associations such as age and dopaminergic deficit;
- **clinical:** known groups or prognosis.

Manifest flags that encode a status today: `NM_VALIDATED` (False), `DWI_NIGRAL_VALIDATED` (False) and
`PET_AV133_VALIDATED` (True), all in `pie/imaging/manifest.py`. They are exported as `nm_validated`,
`dwi_nigral_validated` and `pet_av133_validated`.

## Summary (3 December 2026)

| Modality | Measure | Status | Key evidence | Next |
|---|---|---|---|---|
| T1 | Subcortical volumes (FastSurfer, pinned build) | **Validated**, in PPMI and on two open datasets outside it (13 Dec); repeatable in adults over 50 on open data (18 Dec) | vs PPMI FreeSurfer 7: r 0.81–0.96, median CCC 0.87 (1,080 scans); same-day ICC 0.97–1.00 (29 pairs). Outside PPMI (ds000245, ds005892; pre-registered): 100 of 100 scans complete; vs FreeSurfer 6 volumes produced by others, median CCC 0.875 [0.815, 0.900], r 0.77–1.00 (45 scans); age effects reproduced (n 100). Adults aged 50 to 79 scanned twice 7 to 51 days apart (PAN, 14 pairs; pre-registered, 18 Dec): six grey structures at 0.50 [0.36, 0.64] of the published FreeSurfer error, hippocampus 0.54 [0.36, 0.76]; lateral ventricles 1.04 [0.66, 1.45] (own line). 1,051 of 1,051 open scans of adults aged 21 to 97 usable (PAN, DLBS) | Visual QC ratings of flagged scans. Motion: PIE's QC and outlier flag passed all 10 DLBS scans the dataset repeated for motion, whose volumes moved 1.7 times the published error (18 Dec) |
| T1 | eTIV (FreeSurfer 7.4.1) | **Validated** | r 0.992 vs PPMI FS7 eTIV, +0.3 % (40 scans; pre-registered gate r ≥ 0.95, < 5 %). Outside PPMI: r 0.999, −0.2 % vs others' FreeSurfer 6 eTIV (45 scans, same gate) | Gross registration failures that FreeSurfer's check passes: 4 of 165 open travelling-subject scans, all Philips, 23 to 31 % off (17 Dec, exploratory). Counted in PPMI the same day (exploratory): 2 of 2,053 scans as far off, both Philips; 34 (1.7 %) over 11.5 % off brain mask volume, not confirmed as failures. All 2,871 filled the same day in a separate copy of the table (exploratory): within a person eTIV varies 1.4 % on one scanner and 2.4 % across scanners; 4 of 236 people with two scans have them over 10 % apart. A check of eTIV against brain mask volume, pre-registered on open data (18 Dec): **not supported**, it caught 13 of 24 eTIV failures (bar 80 %) with 1.4 % false flags; in DLBS (Philips) 6 % of people have eTIV over 10 % apart between waves. No QC rule for eTIV |
| T1 | Normative z-scores (age, sex, TIV) | **Validated** | Controls' out-of-fold z: mean within 0.013 of 0, SD 1.01–1.03 | — |
| T1 | [Clinical motion review](clinical_t1_validation.md#motion-in-clinical-scans) | **Exploratory**, clinical cutoffs failed | West China Hospital, 16/18 noncontrast 3D pairs ranked correctly. Sensitivity 14/18 and specificity 8/18. [Separate 2D calibration](research/t1_reliability_followup/clinical_results.md) identified 6/64 affected scans and cleared 64/64 references in new patients at the same hospital. | Retain manual review. Develop a better score and test against reader grades at another site. |
| T1 | [Robust SynthSeg intracranial volume](clinical_t1_validation.md#manual-reference-agreement) | **Exploratory**, technical criteria passed, opt-in only | MRBrainS18 test set, 23/23 complete. Median absolute error 1.61%, concordance 0.966 against composite manual labels. [ON-Harmony stability](research/t1_reliability_followup/volume_results.md), median spread 0.13% between visits (9 people) and 1.80% across three scanners (20 people). | Assess scanner offsets and downstream calibration in older clinical cohorts. |
| T1 | Basal forebrain, ScLimbic | In use; descriptive checks only | Age r −0.43 in controls; no PD–HC difference; same-day ICC 0.97 | None planned: Ch4 v2 dropped the convergence gate (ρ with Ch4 0.14, reported); 1,055 October scans still to run |
| T1 | Nucleus basalis (Ch4), CAT12.9, `julich303-1mm` | **Validated** (24 Oct), probability-weighted grey matter (`vol_ch4_*_pgm`) | IXI ≥ 50: left/right 1.04 (bar 0.9–1.2), age r −0.39 [−0.49, −0.29] (bar ≤ −0.30); same-day ICC 0.87 [0.75, 0.97] (bar 0.75). ρ with ScLimbic 0.14 in 162 PD (reported, no gate). The 13 Oct configuration (v3.1 map) failed | Convergence against manual tracing; prognosis (Ray 2018) and SAA association |
| T1 | Cortical thickness, hippocampal subfields, SynthSeg (legacy 1.5 T), medial-temporal index | Thickness **in validation** (frozen run paused 5 Dec at 232 of 473 scans); the rest not yet run | Code and synthetic tests | Agreement with PPMI's `FS7_APARC_CTH`; same-day ICC |
| DaT-SPECT | PPMI core-lab SBRs (Xing; Invicro fallback) | **Validated** (reference values) | PPMI's own endpoint; PD vs HC AUROC 0.99 | — |
| DaT-SPECT | PIE's own reconstruction (`datscan_2026_10`) | **Validated** | 1,452 of 1,459 scans pass QC. vs Xing: putamen r 0.851, CCC 0.87, deficit κ 0.80. vs Invicro: r 0.887. The two core labs agree with each other at r 0.88 | Non-PPMI reconstructed stacks |
| NM-MRI | snceg contrast ratio (`nm_primary_cr`) | **Exploratory**, 2 of 3 stages passed | Stage 1 technical: projected ICC 0.945. Stage 2b: prodromal DaT-deficient vs normal AUROC 0.693 [0.625, 0.758] (scans largely shared with an earlier analysis; see below). PD vs HC on Siemens GRE-MT: 0.631, at the published like-for-like level (0.633) | Stage 2a (longitudinal), Stage 3 (fresh HC/PD); downloads pending |
| DWI | Stripped-gradient recovery | **Validated** | 36 series rebuilt across 5 protocols; leave-one-out error ≤ 0.42°; MD r > 0.9999 | — |
| DWI | Nigral FA/MD (single-shell tensor) | **Exploratory** | Pre-registered PPMI 2.0 re-test failed: AUROC 0.574 (0.495–0.652); MD ρ −0.01 vs PPMI's hand-drawn ROIs | — |
| DWI | Single-shell free water | Quarantined | Age r +0.02; PD vs HC AUROC 0.50; ill-posed on one shell | — |
| DWI | Multi-shell posterior-SN free water (`dwisf_*`) | **Failed** (31 Oct) | Prodromal DaT-deficient vs DaT-normal AUROC 0.483 [0.418, 0.545] (146 / 239); PD vs DaT-normal prodromal 0.532 [0.476, 0.585]; ρ with SBR +0.04; age ρ +0.11 | Not used for prediction; the SAA follow-on was gated and did not run; QSIPrep agreement still pre-registered |
| FLAIR | WMH volume, TrUE-Net | **Exploratory** (both gates failed: G2 11 Nov, G1 12 Dec) | Accuracy against manual labels, 110 MICCAI 2017 test subjects: median Dice 0.641 [0.582, 0.661] against a 0.70 bar, volume ICC 0.646 [0.579, 0.782] against 0.85; volumes about half the manual ones (r 0.94). Age partial ρ 0.337 [0.288, 0.386] against a 0.35 bar (n 1,227); vascular-risk ρ 0.067 [0.014, 0.124] passed; FastSurfer's T1 WM-hypointensity volume tracks age better (0.477). Preprocessing agreement on 60 FLAIRs: Dice 0.872, volume ICC 0.984. Platform check 3 (18 Dec, pre-registered): the ARM64 machine, where G1 ran, against the x86-64 laptop on 12 PPMI FLAIRs: **failed**, 9 of 12 within 2 % (median difference 0.27 %; the other three 25.2, 21.4 and 2.6 %) | None planned. FLAIR tests run on x86-64; G1's platform caveat stands with that measured difference; the weights' training data is unconfirmed |
| FLAIR | WMH volume, threshold method | Exploratory (superseded) | Age ρ 0.18 | — |
| rs-fMRI | fMRIPrep + XCP-D connectivity | **Not yet validated** | No real-data run since the October fixes | Pre-registered plan (below) |
| PET | AV-133 striatal SBR | **Validated, with limits** | vs all three PPMI pipelines: posterior putamen r 0.92–0.97; caudate r 0.79–0.95 with a fixed offset; no partial-volume correction | Remaining scans |
| PET | SV2A, tau (PI-2620) | Not validated (planned: Not offered) | Too few scans in PPMI (18 SV2A, 23 tau) to validate a pipeline. PPMI's own SUVRs are read by `labels.suvr_labels` | Revisit if PPMI publishes its method |
| — | CT, α-synuclein PET, DPA-714, iron (QSM/SWI) | **Not offered** | PPMI's CT is 121 low-dose attenuation-correction series (58 participants, 2014–2020) from its AV-133 PET/CT and DaT SPECT/CT sessions; no diagnostic or post-DBS CT. PPMI does not acquire QSM/SWI | CT as a PET/SPECT companion under review |
| Longitudinal | Change over time from the per-visit T1 volumes | **Not validated** (16 Dec, pre-registered; one of three gates held) | 320 patients and prodromal participants with repeat scans on one scanner; no controls, because PIE holds none with a follow-up T1. **Change holds:** hippocampus −1.00 %/yr [−1.20, −0.82], lateral ventricles +3.35 %/yr [+3.00, +3.75], inside the published windows; all eight structures change in the expected direction. **Noise between visits and first-visit step:** the hippocampus meets both (noise 0.38 of the published FreeSurfer error; step −0.07 % [−0.58, +0.43], margin ±1.5 %); the lateral ventricles meet neither (noise 1.28 [0.98, 1.63]; step +0.96 % [−0.44, +2.20]). Noise between visits (MDC95, left + right): hippocampus 2.7 %, lateral ventricles 7.3 %, the other structures 2.3–5.1 %. Run on the ARM64 machine. **Healthy adults on open data** (PAN, 105 people aged 50 to 79, 2.2 years apart across a scanner software upgrade; pre-registered, 18 Dec): hippocampus −0.43 %/yr [−0.64, −0.35], lateral ventricles +4.24 %/yr [+3.74, +4.54], inside the same windows | A new pre-registration if the ventricles are to be re-tested; the controls' follow-up T1s |
| Longitudinal | Longitudinal FastSurfer stream, longitudinal ComBat | Not yet piloted | Coded and tested on synthetic data | Pilot on 100 participants: frozen, needs the controls' follow-up T1s |
| Multi-cohort | ComBat harmonisation of T1 volumes across PPMI's own scanners | **Validated within PPMI** (13 Dec, all three pre-registered gates) | 215 HC, 908 PD in 9 batches (vendor × protocol phase × field). Batch AUROC in controls 0.77 / 0.75 before, 0.39 (logistic) / 0.52 (forest) after, bar 0.60. Controls' age effects kept within 0.9 %. PD − HC d moved by at most 0.027 with diagnosis protected (bar 0.10). That design's measured chance level is 0.375 / 0.441, not 0.50: the scores are 0.016 and 0.074 above it (allowance 0.10), and the forest still detects batch (p 0.001). With all 1,123 participants (14 Dec; reported, no gate) the scores are 0.020 (logistic) and 0.093 (forest) above chance: harmonised volumes are not scanner-free for a nonlinear model. Run on the ARM64 machine | ADNI |
| Multi-cohort | CovBat (covariance harmonisation after ComBat; an option) | **Evaluated on PPMI: no benefit shown** (14 Dec, pre-registered; no harm) | The same 9 batches, all 1,123 participants, each method against its own permutation reference (500 permutations). The forest tells batch 0.093 above chance after ComBat and 0.087 after CovBat: reduction 0.006, p 0.20 (needed: above 0.03, p ≤ 0.05, a third of the excess). Controls' age effects kept within 3.6 % and PD − HC d moved by at most 0.030 (bars 0.10). ComBat stays the default. Run on the ARM64 machine | None planned; what the forest's residual signal is stays open |
| Multi-cohort | T1 input from a BIDS folder | **Validated** (13 Dec, all three pre-registered gates) | Two open Parkinson's datasets (ds000245, ds005892), PIE's own commands, no manual step: 100 of 100 participants end with volumes, QC pass and eTIV; scanner fields and cohort-neutral keys read as intended. Both are Siemens 3 T without session dates. Run on the ARM64 machine. **A dated multi-session dataset** (PAN, 234 sessions of 114 people; pre-registered, 18 Dec): 234 of 234 usable; PIE's dates, visit order and years from baseline as the dataset's session tables give them in every row. Formally **not validated**: the check against `participants.tsv`'s baseline date failed for all 114 through a time-zone fault in the test's own comparison (114 of 114 with it corrected, exploratory) | Other modalities from BIDS; a new pre-registration to claim dated sessions |
| Multi-cohort | Pooling T1 volumes across cohorts (ComBat) | **Validated on open data** (14 Dec, all four pre-registered gates) | PPMI's 9 batches with IXI's three London sites (healthy adults, two sites at 1.5 T) and the two OpenNeuro datasets: 526 HC, 971 PD in 14 batches, 4 cohorts. In controls, batch AUROC 0.87 / 0.85 before, 0.41 (logistic) / 0.54 (forest) after (bar 0.60; measured chance 0.40 / 0.48). PPMI against outside: 0.80 / 0.86 before, 0.51 / 0.55 after (bar 0.65; chance 0.49 / 0.53). Controls' age effects kept within 1.2 %. PD − HC d moved by at most 0.042 with diagnosis protected (bar 0.10); 0.121 without protecting it. The forest still detects batch (0.062 above chance, p 0.002), about as inside PPMI. Cohort is confounded with population and with the machine that computed the volumes; IXI has controls only; outside PPMI ages 50 and over. Run on the ARM64 machine | ADNI |
| Multi-cohort | Scanner effect measured in travelling subjects (the same people on six scanners) | **Validated, in its scope** (17 Dec, pre-registered; gates 1 and 2) | ON-Harmony (OpenNeuro ds004712, CC0): 20 healthy adults aged 19 to 50, eight 3 T scanners of three vendors; 165 of 165 sessions processed and usable. **Between sessions on one scanner** (nine participants, months apart): PIE's spread is 0.55 [0.45, 0.61] of FreeSurfer's on the same sessions and its error 0.35 [0.27, 0.40] of the published one (six grey structures). **Across scanners** (20 participants): 0.66 [0.61, 0.74] of FreeSurfer's; 0.80 and 0.59 in the two phases (bars 1.25). SD across scanners 1.5 to 3.9 % per structure. **Lateral ventricles** (a line of their own): within the published error, 0.79 [0.65, 0.91]. **ComBat** on held-out people: 0.87 [0.82, 0.94] of the spread after a sham (reduces), but 0.94 of the unharmonised spread at the median and above it for thalamus, putamen and lateral ventricles. eTIV: 5.5 % across scanners against 0.9 % between sessions; looked into afterwards (exploratory): four Philips scans 23 to 31 % off that FreeSurfer's check passes, 2.3 % without them. Run on the ARM64 machine | Adults over 50 and patients; a QC rule for eTIV (such failures counted in PPMI and eTIV checked across visits, 17 Dec, exploratory: see eTIV under T1); ComBat fitted on few people |
| Multi-cohort | ADNI input | Synthetic tests only | — | ADNI, once data access is in place |
| Statistics | Survival layer (interval-censored illness-death, competing risks) | **Validated** (24 Oct, positive control) | Baseline DaT predicts PD/DLB in 1,992 prodromal participants: HR 2.41 [2.09, 2.78] per SD lower (218 conversions); Cox, Fine–Gray and AFT agree (2.34–2.41) | The 2012 prodromal cohort; the MRI SAA consortium |

## How each modality was validated

### T1 structural (FastSurfer)

- **Agreement with PPMI's reference.** PIE's volumes were compared with PPMI's FreeSurfer 7.3.2 `FS7_ASEG_VOL` on 1,080 baseline scans:
  - subcortical r 0.81–0.96;
  - Lin's CCC median 0.87 (Siemens 0.88, Philips 0.82, GE 0.80; 3 T 0.86, 1.5 T 0.82);
  - PIE's volumes run larger (putamen about +240 mm³).

  White-matter hypointensities agree poorly (r 0.19), because the two methods differ.
- **Repeatability.** 29 same-day MPRAGE pairs; ICC(2,1) with 95 % minimal detectable change (MDC95):
  - putamen 0.98 (5.1–5.5 %);
  - caudate 0.99;
  - thalamus 0.98–0.99;
  - hippocampus 0.99;
  - amygdala 0.97–0.98;
  - lateral ventricles 1.00;
  - brainstem 0.98.
- **Biology.** Age associations in 1,800 scans: thalamus r −0.42, hippocampus −0.36, ventricles +0.40.
- **eTIV.** Pre-registered gate (r ≥ 0.95, mean difference < 5 %) against PPMI's FreeSurfer 7 eTIV on 40 scans: r 0.992, +0.3 %, none rejected. The registration-based TIV (r 0.81) is not used for adjustment. Across scanners eTIV is less steady than the volumes: see the travelling-subject test under Multi-cohort (SD 5.5 % across scanners, mostly from four failed registrations on Philips scanners; exploratory).
  - **eTIV against brain mask volume, counted on PPMI (17 December; exploratory, not pre-registered, counts only).**
    The check that picked out the four failed registrations in the travelling-subject scans (see Multi-cohort),
    applied to the PPMI table on the ARM64 machine. No scan was processed.
    - 2,053 of the 2,871 scans that pass QC carry an eTIV: one per participant for all but 14 people.
    - **As far off as those four** (eTIV over 20 % smaller than brain mask volume predicts): 2 scans, both
      Philips. Over 15 % smaller: 8. Over 15 % larger: 1.
    - **Beyond 3 robust SDs (11.5 %):** 34 scans (1.7 %), 25 with eTIV too small and 9 too large. Philips
      10 of 345, GE 7 of 482, Siemens 15 of 1,200, other vendors 2 of 26.
    - **By scanner model** (comparisons chosen after seeing the table): Philips Achieva 7 of 107, against
      27 of 1,946 for all other scans (odds ratio 5.0, p 0.0014). Siemens TrioTim and Verio 14 of 557,
      the other Siemens models 1 of 643. None on Siemens Prisma (265 scans), Philips Achieva dStream
      (87) or GE MR750 (45).
    - The Achieva flags sit on older software: 5 of 29 on 2.6.3, 0 of 25 on 5.3.1. PPMI has no Achieva on 5.6,
      the version that carried the failures in the travelling-subject scans, so that pattern is not tested here.
    - **Not confirmed as failures.** A mismatch can come from the mask or from atrophy as well as from eTIV.
      Where the table holds a second head-size estimate (CAT12, 249 scans), 4 scans are flagged and CAT12 agrees
      on 2.
    - **The check finds only gross errors.** Of the 14 people with two estimates, 8 changed scanner: their eTIV
      differs by over 5 % in 4 and by over 10 % in 2, and none of those scans is flagged. The 6 scanned twice on
      one scanner all agree within 5 %.
    - Median eTIV ÷ brain mask volume differs by scanner model, from 1.06 to 1.13 among models with 40 or more
      scans. The table does not tell whether that is eTIV, the mask or the people scanned.
    - 818 scans that pass QC have no eTIV: 342 participants have none, and the rest are further visits of
      the others. 1 of the 34 flagged participants has a second visit, so a participant's other visits cannot
      confirm the flags. Filled the same day: next entry.
  - **eTIV across each person's visits in PPMI (17 December; exploratory, not pre-registered).** The rule and
    the hash of the analysis script were written in the work area before any of the new values existed.
    - **Filled.** The 818 scans that passed QC without an eTIV went through PIE's eTIV step on the ARM64 machine
      (cleared there by platform check 2), from the laptop's FastSurfer archive: 818 values, no errors, none
      rejected by FreeSurfer's check, 100 minutes with four workers. They went into a separate copy of the table,
      where only those 818 cells changed; the table the earlier tests read is unchanged. All 2,871 scans
      that pass QC now carry an eTIV.
    - 2,381 participants: 2,026 with one scan, 236 with two, 119 with three or four. Of the 355 with
      two or more, 57 were scanned on more than one scanner.
    - **Steady within a person.** Spread of one scan (pooled SD, % of the mean):
      - on one scanner 1.4 % (323 groups of two or more scans of one person on one scanner;
        median group 0.5 %);
      - across scanners 2.4 % (57 people; median 1.0 %): 2.1 % when the vendor stayed the
        same (40), 3.0 % when it changed (17);
      - brain mask volume for comparison: 0.9 % on one scanner, 1.1 % across (it can shrink between visits);
      - these are separate visits: the table holds no scans of one person on the same day;
      - in the travelling-subject scans eTIV varied 0.9 % within a scanner and 5.5 % across, 2.3 %
        without the four failed registrations.
    - **People with three or four scans** (119 people, 373 scans, 355 of them Siemens): a scan's eTIV is a
      median 0.3 % from the person's own median, 90 % of scans within 1.2 %, the largest 6.7 %. Over
      5 %: 2 scans; over 10 %: none. The first scan is no different (over 5 %: 1 of 119).
    - **People with exactly two scans** (236): the two differ by a median 0.5 % on one scanner (206 people)
      and 1.7 % across scanners (30). Over 10 % apart: 2 on one scanner, both over 20 %, and 2
      across scanners. With two scans the data cannot tell which one is wrong.
    - **The check of eTIV against brain mask volume, on all 2,871.** The robust SD of the ratio is 3.3 % (3.6 %
      in the first count), so 3 SDs is 10.3 %: 63 scans (2.2 %) are beyond it, 49 with eTIV too small and
      14 too large. They are the 34 of the first count, 20 more of the earlier scans and 9 of the new ones.
      Philips 13 of 354, GE 12 of 493, Siemens 34 of 1,983, other vendors 4 of 41.
      - It catches the large jumps: 3 of the 4 pairs over 10 % apart hold a flagged scan, both pairs over
        20 % among them.
      - It also flags scans that agree with the person's other scans. Among people with three or four scans it
        flags 3, which sit a median 0.1 % from the person's own median, none over 5 %; the 2 scans over
        5 % off are not flagged.
      - Most flags cannot be checked this way: of the 34 first-count flags, 1 now has another scan,
        2.4 % apart.
    - **For PIE.** PIE's longitudinal table gives one head size per person, the median over visits. In PPMI eTIV
      holds steady across a person's visits: no one with three or more scans has one over 10 % from their own
      median. Differences over 20 %, the size of the four travelling-subject failures, appear in 2 of 236
      pairs, both with a flagged scan. The Philips scanners where those failures sat are barely in the repeat
      data (3 of the 373 scans), and 2,026 people have one scan, where nothing can absorb an error.
    - Not read: any structure volume, any change over time. No PIE code, default or QC rule changed. The filled
      copy of the table exists only on the ARM64 machine.
  - **The check, tested on open data (18 December; pre-registered, part C of
    [preregistration_open_older.md](preregistration_open_older.md)): does not support it.** PIE does not adopt it.
    - **The check:** log(eTIV ÷ brain mask volume), with an age line removed, flagged beyond 3 robust SDs.
    - **The truth:** each person's other scans. A failure is a scan more than 10 % from them.
    - **Results** on PAN (234 scans) and DLBS (807):
      - It caught 13 of 24 failures, 54 % [35, 72], against a bar of 80 %. All 24 were in DLBS.
      - It flagged 12 of 834 consistent scans, 1.4 % [0.8, 2.5], against a bar of 2 %.
    - **The failures are eTIV failures** (exploratory): 10 to 36 % off (median 16 %), while brain mask volume
      barely moves (median under 1 %). No wave of DLBS is shifted as a whole.
    - **How common:** in DLBS (Philips), 6 % of people have eTIV over 10 % apart between two waves. In PPMI the
      figure is 4 of 236 people with two scans.
    - **Why the check misses them:** it measures a scan against other people. Between people the ratio spreads
      4.7 % in DLBS (2.9 % in PAN), against 0.7 % within a person. So it catches failures over 30 % (2 of 2)
      but only a third of those between 10 and 15 % (3 of 9).
    - **A check of a visit against the same person's other visits** would be more sensitive. It is the rule this
      test used as its truth, so this test cannot validate it, and it works only where a person has several visits.
- **Normative z-scores** (`normative.crossfit_zscores`; 165 HC, 543 PD, 318 prodromal):
  - controls' out-of-fold z had mean within 0.013 of 0, SD 1.01–1.03, residual age r ≤ 0.016, and 5.0 % beyond ±2;
  - PD putamen mean z −0.08 to −0.10, beside the ENIGMA-PD d of −0.14.
- **Outside PPMI** (13 December 2026, pre-registered, all three gates passed;
  [preregistration_bids_public.md](preregistration_bids_public.md)). Two open Parkinson's datasets on OpenNeuro,
  both Siemens 3 T with defaced images: ds000245 (45 participants) and ds005892 (55).
  - **End to end:** 100 of 100 participants ended with volumes, a QC pass and an eTIV (bar 95 % in each dataset).
  - **Agreement with FreeSurfer 6 volumes produced by others** (OpenNeuro's fMRIPrep derivative of ds000245, 45 scans):
    - median CCC over 15 structures 0.875 [0.815, 0.900] (bar 0.75);
    - r 0.77 (right pallidum) to 1.00, median 0.95 (bar 0.65 for the lowest; its CI is 0.59 to 0.88);
    - three structures have a CCC under 0.75 (amygdala on both sides, right pallidum);
    - PIE's volumes run larger in 12 of 15 structures (amygdala +10 to +12 %), as against PPMI's FreeSurfer 7;
    - eTIV r 0.999, −0.2 % (bar r ≥ 0.95, under 5 %).
  - **Age** (n 100; sex, eTIV, PD and dataset removed): hippocampus −0.40 [−0.55, −0.21], thalamus −0.59
    [−0.70, −0.44], lateral ventricles +0.47 [+0.30, +0.61]. PPMI gives −0.48, −0.51 and +0.44. Each dataset alone
    shows all three; in the 37 controls alone the hippocampus CI includes 0.
  - **Limits:** one reference site and 45 scans; FreeSurfer 6, not 7; both datasets defaced; run on the ARM64 machine.
- **Open data of adults over 50** (18 December 2026; pre-registered;
  [preregistration_open_older.md](preregistration_open_older.md)).
  - **Data:** two open datasets on OpenNeuro, both CC0:
    - PAN (ds007522): 114 adults aged 50 to 79, one Siemens Skyra, 234 dated sessions;
    - DLBS (ds004856): 314 adults aged 21 to 97, Philips, two or three waves, undated.
  - **Processing:** PIE's own two commands, no manual step. 1,051 of 1,051 scans were usable (segmented, passing
    QC, carrying an eTIV). Run on the ARM64 machine.
  - **Repeat scans (B), within the published error.** 14 PAN participants were scanned twice 7 to 51 days apart.
    The rescan error, as a ratio to FreeSurfer's published error at that age (Jovicich 2013):
    - six grey structures: median 0.50 [0.36, 0.64];
    - hippocampus: 0.54 [0.36, 0.76];
    - the others: putamen 0.47, caudate 0.65, thalamus 0.39, pallidum 0.29, amygdala 0.54;
    - lateral ventricles, read on a line of their own: 1.04 [0.66, 1.45].
  - **Two-year change (A3), as expected.** 105 people, across a scanner software upgrade:
    - hippocampus −0.43 %/yr [−0.64, −0.35];
    - lateral ventricles +4.24 %/yr [+3.74, +4.54].
  - **Dated sessions (A), not validated.** PIE's dates, visit order and years from baseline matched the dataset's
    session tables in all 234 rows. The check against `participants.tsv`'s baseline date failed for all 114
    participants, because of a time-zone offset the test's own comparison did not handle. With that corrected
    (exploratory), it matches for 114 of 114.
  - **Motion** (reported, no gate). DLBS repeated 10 scans because the first had motion.
    - PIE's QC and its outlier flag passed all 10 first runs.
    - Between the first run and its repeat, the volumes moved 1.68 times the published error (six-structure median).
  - **eTIV check (C), not supported.** Detail under eTIV above.
- **Still open:**
  - visual QC ratings of every robust-z outlier plus 100 random scans, to measure the QC rule's miss rate;
  - a QC signal for motion: the 10 DLBS scans repeated for motion passed both QC and the outlier flag (18 Dec).

### Basal forebrain and nucleus basalis (Ch4)

- **ScLimbic basal forebrain** (`run --sclimbic`, whole cohort): age r −0.24 / −0.28 overall and −0.43 in controls; no PD–HC difference (d ≈ −0.04). It is PIE's basal forebrain measure while Ch4 is in validation.
- **Ch4, first version (FSL FAST grey matter in the Julich-Brain Ch4 map), 13 Oct: not validated.**
  - Grey matter was only 26 % of the map.
  - There was no age effect (controls r −0.05).
  - ρ with ScLimbic was 0.17.

  The published nucleus basalis results that link it to α-synuclein seed amplification used SPM/CAT12 modulated grey matter, so the stage was rebuilt that way.
- **Ch4, CAT12.9 r2665, 15 Oct: not validated.** Pre-registered in [preregistration_ch4_cat12.md](preregistration_ch4_cat12.md), frozen 13 Oct, run once on 504 scans (223 HC, 223 PD, 29 same-day pairs):
  - controls' age r −0.299 [−0.414, −0.174] against ≤ −0.30: fail, by 0.001;
  - ρ with ScLimbic basal forebrain 0.10 against ≥ 0.40: fail;
  - same-day ICC(2,1) 0.76 [0.52, 0.93] against ≥ 0.75: pass.

  The median volume (157 mm³) is below the literature's about 270 mm³, and the left/right ratio is 2.0 where about 1 is expected.
- **Why, found 15 Oct: the map.** The Julich-Brain v3.1 Ch4 map used here has a truncated right hemisphere:
  - **Size:** left 261 vs right 111 mm³ at p ≥ 0.5; mirror Dice 0.48.
  - **Same brains:** it comes from the same 10 brains as Zaborszky et al. 2008, whose histology is symmetric (85 vs 90 mm³).
  - **Every other release is near-symmetric**, left/right 0.99–1.14.
  - **The fix:** PIE now defaults to the v3.0.3 Ch4 map (left 252 vs right 211 mm³; mirror Dice 0.65), with CAT12 output at 1 mm (configuration `julich303-1mm`). The 13 Oct configuration stays available as `julich31-1.5mm`.
  - **Tested separately:** the new configuration had its own pre-registered test on data not used here (below).
- **Convergence diagnostics, 15 Oct.** ScLimbic's basal forebrain is highly repeatable (same-day ICC 0.97) and symmetric (left/right 0.94). Yet CAT12's whole basal forebrain, also reliable (ICC 0.96), agrees with it at only ρ 0.21 after head size, whichever head-size measure is used, and about 0.05 after age and sex too. The two methods track different person-to-person variation, so a ρ ≥ 0.40 bar against ScLimbic cannot tell a right Ch4 from a wrong one. The next test needs a different convergence check. The probability-weighted Ch4 and the neuromorphometrics basal forebrain met the age and reliability bars but not convergence (ρ 0.21–0.22). The run was resumed after an out-of-memory stop, with scheduling changes only (documented).
- **Ch4 v2, `julich303-1mm`, 24 Oct: validated** for the probability-weighted grey matter (`vol_ch4_*_pgm`).
  Pre-registered in [preregistration_ch4_v2.md](preregistration_ch4_v2.md), frozen 15 Oct and run once:
  - symmetry: median left/right 1.04 in 274 IXI adults aged ≥ 50, against 0.9–1.2: pass;
  - age: r −0.394 [−0.489, −0.288] in the same adults, against ≤ −0.30: pass;
  - same-day ICC(2,1): 0.874 [0.747, 0.966] on 29 pairs, against ≥ 0.75: pass.

  Reported without a gate:
  - ρ with ScLimbic 0.14 in 162 fresh PD;
  - the p ≥ 0.5 measure (age r −0.29, ICC 0.75) is not validated;
  - median 368 mm³;
  - the v3.0.3 map alone on the 13 Oct runs takes left/right from 2.04 to 0.99.

  Not yet tested: convergence against manual tracing, prognosis and the SAA association.
- **Software version.** CAT26 was released on 12 Oct 2026. The pre-registered test stays on CAT12.9. Moving to CAT26 would need a version-bridging comparison first (on hold).

### DaT-SPECT

- **PPMI's core-lab SBRs** are PIE's reference values (`labels.dat_sbr_table`: Xing first, Invicro where Xing never analysed a scan). PD vs HC on the lowest putamen: AUROC 0.95–0.96 with PIE's reconstruction, 0.99 with PPMI's SBRs on the same scans.
- **PIE's own reconstruction**, for scans PPMI never quantified and for other cohorts:
  - **Tuning and validation:** the October registration (brain-only template with a legacy fallback) was tuned on 240 random scans and checked on a separate, vendor-stratified validation set of 236 participants.
  - **Full cohort** (1,459 scans, 1,452 pass QC; now the default `datscan_2026_10`):
    - vs Xing (1,161 matched): putamen-min r 0.788 → 0.851, CCC 0.87, caudate 0.74–0.76, deficit κ 0.80;
    - vs Invicro (882): r 0.887, CCC 0.89, deficit κ 0.85.

    PPMI's two core labs agree with each other at 0.88.

### Neuromelanin MRI

**Attempts, in order** (all pre-registered; all results kept):

| Date | Test | Result |
|---|---|---|
| 26 Sep 2026 | Template and atlas CNR, PD vs HC, gate AUROC ≥ 0.70 with CI lower bound > 0.55 (45 + 45) | 0.58 and 0.54: failed |
| late Sep 2026 | Published Biondetti territories (106 held-out PD, 39 HC) | Sensorimotor 0.62, 8-territory model 0.67: failed |
| 26–27 Sep 2026 | Langley 2025 threshold volume (PPMI Siemens; and the authors' own release) | Not reproduced: their nigral atlas and peduncle ROI are unpublished, and PIE's substitute regions gave control volumes 1.8× theirs |
| early Oct 2026 | snceg (Lillebostad 2025) on PPMI TSE-FS | Reproduced: 0.710 vs published 0.743 |
| 12 Oct 2026 | snceg on PPMI Siemens GRE-MT, target 0.743 ([preregistration_nm_snceg.md](preregistration_nm_snceg.md)) | 0.631 [0.555, 0.707]: failed against that target |
| 12 Oct 2026 | Staged validation, Stage 1, technical ([preregistration_nm_staged_validation.md](preregistration_nm_staged_validation.md)) | Passed: primary `nms_sn_mean_cr`, projected ICC 0.945 |
| 12 Oct 2026 | Stage 2b, biological: prodromal DaT-deficient vs DaT-normal (267 participants) | Passed: AUROC 0.693 [0.625, 0.758]. Corrected 15 Oct: 224 of the 267 scans had been used by the Study 1 manuscript's NM analysis, so this was not a test on unseen scans. On 178 shared participants, Study 1's whole-nigra contrast performed alike (0.637 vs PIE 0.648) once slabs under 24 mm were excluded. The slab-coverage QC, not the measure, explains most of the gain |

**Why PD vs HC stays modest (literature review, 15 Oct 2026).**
- **The like-for-like benchmark.** The only published estimate for the same comparison (PPMI Siemens GRE-MT, newly diagnosed PD) is an AUROC of 0.633, rising to 0.755 at four years (Langley, Hwang, Huddleston & Hu, ISMRM 2023, abstract 3195). PIE's 0.631 sits at it.
- **Why the 0.743 target didn't apply.** It came from a different sequence (TSE-FS). Neuromelanin contrast ratios from different protocols correlate poorly in the same patients (r 0.23; Hirose et al. 2026, doi:10.1007/s00702-026-03179-z).
- **Why pooled accuracies are higher.** Pooled diagnostic accuracies (AUC about 0.85–0.87) come mainly from patients with longer disease (Cho et al. 2021, doi:10.1007/s00330-020-07240-7).
- **Biology.** Nigral neuromelanin loss lags striatal DaT loss at diagnosis, and PPMI required a DaT deficit to enrol PD.
- **No reference standard.** PPMI publishes no core-lab neuromelanin values, so agreement cannot be tested as it was for DaT and AV-133. The field calls for standardisation before neuromelanin MRI is used as a multisite biomarker (Trujillo et al. 2024, doi:10.1093/brain/awad300).

**Slab coverage matters more than the measure.** In prodromal participants, slabs under 24 mm through-plane (median 20 mm, almost all GE) carry no DaT signal: AUROC 0.398 against 0.634 on full-coverage slabs, for the same contrast measure. PIE's NM QC requires ≥ 24 mm, which removed 27 % of prodromal sessions.

**What is left** (Amendment 1, frozen 15 Oct before the downloads were opened, adds Stage 2b-R, codes the Stage 3 pass rule in full and excludes any participant analysed before):
- **Stage 2a:** decline in PD on follow-up scans.
- **Stage 2c:** side-matched DaT; exploratory.
- **Stage 2b-R:** Stage 2b repeated on 400 prodromal participants whose NM no analysis has used (seeded draw from 1,027 eligible).
- **Stage 3:** fresh HC and PD, from NM in no PIE download, and checked against every NM scan used before. Pass rule fixed 13 Oct, before any Stage 3 data: vendor-stratified AUROC with CI lower bound > 0.50 and CI upper bound ≥ 0.633.

If Stage 3 passes, NM becomes **validated, with limits**: Siemens GRE-MT, snceg contrast, research use at group level, not diagnosis.

### Diffusion MRI

- **Gradient recovery** (`dwi_gradients.py`, 11 Oct): 36 series with stripped gradient tags rebuilt across 5 protocols.
  - Leave-one-out direction error ≤ 0.42°; MD r > 0.9999 against intact references.
  - 16 series in four protocols with no intact reference were left alone.
- **Nigral tensor measures.**
  - vs PPMI's hand-drawn nigral ROIs (248 scans): FA ρ 0.39, MD ρ −0.01.
  - Pre-registered PPMI 2.0 re-test of posterior-nigral MD (218 PD, 82 HC; 29 Sep): AUROC 0.574 (0.495–0.652), against a gate of ≥ 0.60 with lower bound > 0.50. **Failed.**
- **Single-shell free water.** Quarantined: age r +0.02, PD vs HC 0.50. It is ill-posed on one shell.
- **Multi-shell posterior-SN free water** (`dwi --eddy --study`, PPMI 2.0 three-shell). Brain free water tracks age (r +0.49, 68 scans).
  - **Pre-registered test** ([preregistration_dwi_fw.md](preregistration_dwi_fw.md), frozen 14 Oct): prodromal DaT-deficient vs DaT-normal, as NM Stage 2b. PD vs HC is infeasible because PPMI holds three-shell DWI for only 13 controls.
  - **Freeze counts:** 275 DaT-normal, 184 DaT-deficient; power about 0.91 at AUROC 0.60.
  - **Result (31 Oct): failed.** AUROC 0.483 [0.418, 0.545] (146 deficient / 239 normal), with the point estimate on the wrong side of chance. PD vs DaT-normal prodromal 0.532 [0.476, 0.585]; ρ with putamen SBR +0.04; age ρ in DaT-normal +0.11. Every number is in the pre-registration.
  - Scope (post hoc, 31 Oct): the result is effectively Siemens-only (390 of 392 passing); TR 3.8–5.0 s is below the > 6 s the method's originators recommend; QC failures were more often DaT-deficient (34 of 61), though restoring 44 of them left the result unchanged (0.493). Left/right ρ is 0.61. Striatal free water was not tested.
  - The SAA follow-on ([preregistration_dwi_fw_saa.md](preregistration_dwi_fw_saa.md), frozen 30 Oct) was gated on this test and did not run.
- **Pre-registered** ([preregistration_dwi_qsiprep.md](preregistration_dwi_qsiprep.md), frozen 15 Oct): agreement of posterior-SN free water between PIE's preprocessing and QSIPrep 26.0.0 (40 sessions, ICC(2,1) ≥ 0.75), after the FW run.

### FLAIR white-matter hyperintensities

- **Old method:** the threshold method tracked age at only ρ 0.18. It has been superseded.
- **TrUE-Net preprocessing agreement.** TrUE-Net (`mwsc` model) on 60 PPMI FLAIRs, PIE's FastSurfer preprocessing vs TrUE-Net's own:
  - Dice median 0.872;
  - volume r 0.991, ICC 0.984;
  - FastSurfer preprocessing gives volumes about 10 % smaller.

- **Pre-registered test** ([preregistration_flair_wmh.md](preregistration_flair_wmh.md), frozen 15 Oct). Validation needs G1 and
  both parts of G2.
  - **G2, PPMI biology: failed (run once, 11 Nov).** 1,340 participants with a FLAIR, 1,227 analysed: 3 processing
    errors, 106 FLAIR QC failures, 4 without age, sex or cohort. Partial Spearman ρ, adjusted for sex, eTIV, FLAIR batch
    and cohort:
    - **G2a, age: ρ 0.337 [0.288, 0.386]. Fail** (bar ρ ≥ 0.35 with CI lower bound > 0.18; the bound passed).
    - **G2b, vascular-risk count (also adjusted for age): ρ 0.067 [0.014, 0.124], n 1,214. Pass.**
    - Reported without a gate: FastSurfer's T1-based `vol_WM_hypointensities` against age 0.477 [0.433, 0.521] in the
      same participants. TrUE-Net against age by cohort: HC 0.468 (n 138), PD 0.373 (443), prodromal 0.261 (629). 2D
      FLAIR 0.448 (432), 3D 0.256 (795). Periventricular 0.348, deep 0.160. Hypertension 0.116, diabetes 0.056,
      hyperlipidaemia −0.021, systolic BP 0.087, ever-smoking −0.007 (n 427), G2b in 3D only 0.093.
  - **G1, accuracy against manual labels on the MICCAI WMH 2017 test set: failed (run once, 12 Dec).** 110 test
    subjects, five scanners, all processed. The run was made on the ARM64 machine, logged as a deviation beforehand.
    - **Median Dice 0.641 [0.582, 0.661]. Fail** (bar ≥ 0.70).
    - **ICC(2,1) of volume 0.646 [0.579, 0.782]. Fail** (bar ≥ 0.85).
    - Reported without a gate: mean Dice 0.606, lesion recall 0.446, lesion F1 0.583, absolute volume difference
      50.2 % (published for TrUE-Net with its own preparation: 0.77, 0.74, 0.70, 20.5 %). TrUE-Net's volumes
      average 8.6 mL against 16.5 mL manual (bias −7.9 mL, limits of agreement −35.5 to +19.6), with r 0.941; on
      the log scale r 0.980 and ICC 0.854. So it ranks subjects well but segments about half the manual volume.
    - By scanner, median Dice and volume ICC: Amsterdam GE 3T 0.670 and 0.809 (n 30), Utrecht Philips 3T 0.660
      and 0.591 (30), Singapore Siemens 3T 0.629 and 0.740 (30), Amsterdam Philips PET/MR 3T 0.588 and 0.767 (10),
      Amsterdam GE 1.5T 0.506 and 0.531 (10). The two scanners absent from the challenge's training data, pooled:
      0.539 and 0.591 (20). No group reaches either bar.
    - Two subjects failed on the first pass on machine events (the laptop entered standby) and were re-attempted.
      As fixed before the re-attempt, the analysis was also run on the first-pass table with both counted as
      failures: median Dice 0.638 [0.575, 0.660], ICC 0.645 [0.579, 0.782]. Both tables fail.
    - Caveats:
      - Whether the distributed `mwsc` weights saw the test set is not confirmed. If they did, that could only have
        raised the scores.
      - The run was made on the ARM64 machine. Platform check 3 (18 December, pre-registered;
        [preregistration_platform_arm64.md](preregistration_platform_arm64.md#result-check-3)) compared that
        machine's FLAIR path with the laptop's on 12 PPMI FLAIRs, and it **failed**:
        - 9 of 12 were within 2 % of the laptop's WMH volume, 2 of them identical; the median difference was 0.27 %;
        - three differed by 25.2, 21.4 and 2.6 %, because whole lesions appeared or vanished after the FLAIR-to-T1
          registration, which agreed to about 2e-8.
      - Differences of that kind, in both directions, are unlikely to explain G1's shortfall: volumes about half
        the manual ones, and Dice 0.06 below its bar. Still, no lesion-level comparison between the machines was
        possible, so the caveat stands with that measurement.
      - FLAIR tests now run on x86-64.
  - **Consequence.** Both gates failed. TrUE-Net WMH stays **Exploratory**, and FastSurfer
    `vol_WM_hypointensities` stays PIE's vascular covariate.

### Resting-state fMRI

- **No real-data validation yet.**
- **October audit fixes.** Two fixes change outputs:
  - PPMI 2.0 scans had been run without distortion correction;
  - the repetition time was never checked.

  Earlier fMRIPrep outputs predate both.
- **Pre-registered** ([preregistration_fmri.md](preregistration_fmri.md), frozen 15 Oct):
  - end to end on 100 scans per protocol (PPMI-1 TR 2.4 s and 2.5 s; PPMI 2.0 TR ≈ 1 s and 2.5 s), with every exclusion counted; scans lost to motion are reported apart from throughput;
  - QC-FC: under 7 % of edges FDR-significant (Ciric et al. 2017), and median and distance dependence within a permutation null;
  - split-half reliability, dropping features with ICC < 0.4;
  - posterior putamen–sensorimotor coupling against DaT, reported but not a gate.
- **No PD-vs-HC gate:** PPMI resting-state group differences have not reproduced.
- **Before it runs:** a LONI fMRI census and the PPMI-1 download, and the run-step code. The fMRIPrep and XCP-D containers are installed.

### PET

- **AV-133 (VMAT2)**, validated 12 Oct 2026, following PPMI's 2014 IND method on the participant's FastSurfer regions, against all three PPMI pipelines:
  - posterior putamen r 0.92–0.97;
  - caudate r 0.79–0.95, with a fixed offset (the stated limit);
  - no partial-volume correction.
- **SV2A and tau (PI-2620): run, not validated.**
  - SV2A: PIE's values run about 0.45× PPMI's scale on 3 matched scans.
  - Tau: unfiltered 1 mm frames and real motion.
  - PPMI holds 18 SV2A and 23 tau scans in all. That is too few to validate a pipeline, and tuning on the handful of matched scans would choose the method on its outcome.
  - Use PPMI's own SUVRs (`labels.suvr_labels`).

### Longitudinal and multi-cohort

- **Longitudinal.** Per-visit runs, the longitudinal FastSurfer stream and longitudinal ComBat are coded and tested on synthetic data.
  - **Change from the per-visit volumes: run 16 December 2026, not validated**
    ([preregistration_t1_change_pervisit.md](preregistration_t1_change_pervisit.md); every number in its run log).
    - **Sample:** 320 patients and prodromal participants with repeat scans on one scanner, as planned: 316
      spanning nine months or more (median 1.2 years), 106 with three or more visits. No controls: PIE holds none
      with a follow-up T1.
    - **Gate 3, change: holds.** Median annualised change of the hippocampus −1.00 %/yr [−1.20, −0.82] (window
      −2.0 to −0.27) and of the lateral ventricles +3.35 %/yr [+3.00, +3.75] (window +0.5 to +6.0). All eight
      structures change in the expected direction with intervals excluding 0; total change grows with follow-up.
    - **Gate 1, noise between visits: fails, on the lateral ventricles.** Against the published between-session
      error of cross-sectional FreeSurfer (Jovicich 2013): median ratio over seven structures 0.36 [0.34, 0.40];
      hippocampus 0.38 [0.34, 0.42]; lateral ventricles 1.28 [0.98, 1.63] (bar: interval ending at or below 1).
    - **Gate 2, no step at the first visit: fails, on the lateral ventricles.** Hippocampus −0.07 % [−0.58, +0.43];
      lateral ventricles +0.96 % [−0.44, +2.20] (bar: interval inside ±1.5 %). A step is neither shown nor ruled
      out.
    - **Noise between visits, measured** (MDC95, left + right; this replaces the same-day figure as the noise
      floor for change): hippocampus 2.7 %, putamen 3.8 %, caudate 3.6 %, thalamus 4.2 %, pallidum 3.7 %,
      amygdala 5.1 %, lateral ventricles 7.3 %, brainstem 2.3 %. For six structures it is 0.7 to 1.4 times the
      same-day noise; for the lateral ventricles 3.8 times.
    - **Individuals:** 11 to 31 % of participants change by more than that noise over their follow-up.
    - **Reading.** The ventricles' scatter around a straight line is the failure. The test cannot say whether it
      is measurement or biology (non-linear enlargement, day-to-day variation). The hippocampus meets every
      criterion, but the test required both structures: nothing is validated. Not to be run again.
    - **Added 17 December, from the travelling-subject test.** In healthy adults aged 19 to 50 scanned months
      apart on one scanner, the same measure for the lateral ventricles is 0.79 [0.65, 0.91] of the published
      error (1.85 % against 3.02 % here). By the sentence fixed in that test's pre-registration, the excess
      here would then point to change in the patients more than to the tool. It is an indication from another
      population, not a re-test: this result stays not validated.
    - **Limits, stated in advance:** no controls, so nothing about telling disease from ageing; group change, not
      individual change; one scanner per participant; almost all Siemens 3 T.
    - **QC gap found on the way (16 December):** one scan with an empty pallidum label (0 mm³, both sides) passes
      `QC["t1"]`, which checks six key volumes (putamen, caudate, thalamus). This test left out any scan with an
      empty label among its 15 volumes. The QC rule itself was not changed here, because it selects the samples of
      tests that are frozen and not yet run. **Fixed 17 December, at the user's decision:** `QC["t1"]` now fails
      an empty label in any of those 15 volumes. On PPMI it fails that one scan and no other (2,871 → 2,870 that
      pass). Logged in the run log of the frozen longitudinal pilot, the one frozen, not-yet-run test whose script
      reads the rule.
  - **Planned pilot** (longitudinal stream; [preregistration_t1_longitudinal_pilot.md](preregistration_t1_longitudinal_pilot.md), frozen 15 October):
    100 participants with two or more visits.
    - **Zero-change control:** same-day pairs.
    - **Plausibility:** change in controls against published rates.
    - **Blocked:** PIE holds no control with a follow-up T1. Of 2,382 participants, 355 have two or more usable
      visits: 161 PD and 194 prodromal. The controls' follow-up scans (about 62 by PPMI's MRI form) are a download
      from LONI.
- **Multi-cohort.** BIDS and ADNI input, cohort-neutral keys, ComBat-GAM with a confounding report, and a BIDS-Derivatives long table are coded and tested on synthetic data. Planned real-data tests, in order:
  1. harmonisation across PPMI's own scanners and protocol phases: **run 13 December 2026, passed**
     ([preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md)).
     - **Sample:** each participant's baseline T1; 215 HC and 908 PD in 9 batches (vendor × protocol phase × field
       strength); 91 FastSurfer volumes; spline-age ComBat with sex and eTIV.
     - **Batch removed (controls):** out-of-fold batch AUROC 0.774 (logistic) and 0.752 (forest) on unharmonised
       volumes, 0.391 and 0.516 after harmonisation (bar ≤ 0.60 for both); age, sex and eTIV alone give 0.581.
     - **Age kept (controls):** the age effects of hippocampus, thalamus and lateral ventricles change by 0.3 %,
       0.9 % and 0.5 % (bar 10 %).
     - **No inflation:** with diagnosis protected, PD − HC d differs from the within-batch estimate by at most
       0.027 over the 91 volumes (bar 0.10); median 0.004.
     - **Chance level of that design, measured** ([preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md);
       1,000 permutations): 0.375 (logistic) and 0.441 (forest), not 0.50. The logistic score is at chance
       (+0.016, p 0.12). The forest's is 0.074 above chance (p 0.001): inside the 0.10 allowance, and a batch signal
       that shift-and-scale harmonisation leaves.
     - **With all 1,123 participants** (14 December, from the CovBat evaluation; reported, not a gate): batch
       AUROC after ComBat 0.510 (logistic) and 0.616 (forest) against chance levels of 0.490 and 0.523. The
       forest is 0.093 above chance (p 0.002), more than in the controls. The logistic's 0.020 is below what
       synthetic data with nothing to find gives (0.025 to 0.045) and is not read as a signal.
     - **CovBat does not remove the forest's signal**
       ([preregistration_covbat_ppmi.md](preregistration_covbat_ppmi.md); run 14 December: no benefit shown, no
       harm). After CovBat the forest is 0.087 above its chance level: a reduction of 0.006 (p 0.20), 6 % of the
       excess, where a third and at least 0.03 were required. In the controls 0.074 becomes 0.060. The age effects
       and PD − HC differences stay within the bars (3.6 % and 0.030). CovBat stays an option; ComBat stays the
       default.
     - **Limits.** Harmonised volumes are not scanner-free for a nonlinear model. What the forest finds is not
       identified: for the most part it is not a difference in variance along the pooled components (CovBat's
       target), it is not separated from covariate imbalance between batches, and with patients in the sample it
       is not separated from who was enrolled in each phase. eTIV, a covariate, is not itself harmonised (batch means
       1.48 to 1.65 L). Scanner model is not in the batch label. The test ran on the ARM64 machine, after eTIV
       was computed there for 183 scans (platform check 2). Pooling with other cohorts is test 3;
  2. public BIDS datasets: **run 13 December 2026, passed**
     ([preregistration_bids_public.md](preregistration_bids_public.md)). Two open Parkinson's datasets (ds000245 and
     ds005892, 100 participants) from their BIDS folders. It tests input and volumes on outside data, not pooling.
     - **End to end:** 45 of 45 and 55 of 55 participants complete, from PIE's two commands with no manual step;
       100 scans in 68 minutes of compute. Scanner fields were read in both layouts (one root-level sidecar;
       one sidecar per image), and the hashed participant keys are the ones `cohorts.subject_key` gives.
     - **Volumes and age effects:** under [T1 structural](#t1-structural-fastsurfer).
     - **How far a new site sits from PPMI, unharmonised** (reported, no gate). Under norms fitted on PPMI's
       controls, the controls of ds000245 (15) have a median |mean z| of 0.33 over 15 structures and those of
       ds005892 (22) 0.18; PPMI's own batches have 0.31. Thalamus is −0.6 SD in one site and +0.7 in the other.
     - **PD − control** differences are reported in the pre-registration without expectation (15 to 33 per group).
     - **Limits.** Both datasets are Siemens 3 T, single-session and undated, so the dated-session path and other
       vendors were not exercised. Only T1 was read. Pooling with PPMI is test 3;
  3. pooling across cohorts on open data: **run 14 December 2026, validated on open data (all four gates)**
     ([preregistration_pooling_open.md](preregistration_pooling_open.md)).
     - **Sample:** PPMI's nine batches pooled with IXI's three London sites (healthy adults aged 50 or more; two of
       the three sites at 1.5 T) and the two OpenNeuro datasets: 526 controls and 971 patients in 14 batches and
       four cohorts, exactly as planned. All 274 IXI scans completed PIE's T1 path, none failed.
     - **Batch removed (controls):** batch AUROC 0.865 (logistic) and 0.847 (forest) before harmonisation, 0.409
       and 0.544 after (bar 0.60). Against the measured chance levels of 0.403 and 0.482: +0.006 (p 0.26) and
       +0.062 (p 0.002; allowance 0.10).
     - **Cohort removed (controls aged 50 or more):** PPMI against outside, 0.803 and 0.855 before, 0.509 and
       0.548 after (bar 0.65). Against chance levels of 0.489 and 0.528: +0.020 each (p 0.07 and 0.20), not
       distinguishable from chance.
     - **Age kept (controls):** the age effects of hippocampus, thalamus and lateral ventricles change by 0.003 %,
       1.2 % and 1.0 % (bar 10 %).
     - **No inflation:** with diagnosis protected, PD − HC d differs from the within-batch estimate by at most
       0.042 over the 91 volumes (bar 0.10); median 0.009. Without protecting diagnosis the largest difference is
       0.121 and the median |d| is halved: control-only cohorts make the protection necessary.
     - **Norms (reported, no gate):** IXI's controls sit a median 0.24 SD from PPMI's norms before harmonisation
       and 0.04 after; the two OpenNeuro sites 0.36 → 0.07 and 0.21 → 0.05. The smallest batches keep more (up to
       0.5 SD in a site of 17, 0.9 in a batch of 11). After harmonisation the SD of z is 1.03 to 1.22 in every
       group where 1 is expected (why: the follow-up below).
     - **Limits.** The forest still tells the batch 0.062 above chance, about as inside PPMI alone: pooled volumes
       are not scanner-free for a nonlinear model. Age, sex and eTIV alone tell the batch at 0.615 and the cohort
       at 0.602: the cohorts differ in who they hold, and the test cannot separate scanner from population. PPMI's
       volumes were computed on the laptop, the outside ones on the ARM64 machine. IXI has no patients and only
       63 patients are outside PPMI. eTIV is not harmonised. Effect sizes are compared, not their uncertainty.
       Outside PPMI only ages 50 and over. The gates' final form was set on synthetic data before the freeze; the
       frozen test of 13 December passes on the pooled sample by its original gates as well.
     - **Follow-up, 17 December (exploratory, not pre-registered; the test's own sample and code, `bfe380f`).**
       - *Why the SD of z is above 1.* ComBat estimates each batch's location and scale in the training folds,
         9 to 22 controls in 11 of the 14 batches, and that estimation error lands on every held-out scan. On the
         frozen script's synthetic sample, where nothing but ComBat's model holds, the same procedure gives an SD
         of 1.19 in a batch of 11 falling to 1.05 in one of 170 (median of 20 sets, 1.14 overall); the real median,
         1.11, is no larger. With ComBat fitted on all controls (norms still out of fold) the median is 1.045. So
         PPMI's norms are not at fault: z-scores of a new scan harmonised by a model fitted on a small batch are
         about 10 to 20 % too spread, and |z| > 2 then flags 7 to 8 % of healthy scans instead of 5 %.
       - *What the forest still finds.* The signal sits in 7 of the 14 batches (per-batch p ≤ 0.03 against 100 free
         label permutations): the two GE PPMI-1 batches (AUROC 0.76 against chance 0.40 to 0.42), IXI Hammersmith
         (0.66), both OpenNeuro sets, IXI Guy's and Philips PPMI-2 3 T; the other seven are at chance. No single
         volume differs between batches after ComBat (0 of 91 at p < 0.05, for location or spread), and the
         forest's importance is spread almost evenly. What differs is how the volumes vary together: the residual
         correlation structure differs by batch at 1.23 times its permutation level (p 0.001, 1,000 permutations),
         in the same batches. CovBat, which adjusts that, brings it to 1.01 and lowers the forest's excess over its
         own chance level from 0.130 to 0.089 (no interval computed), but does not remove it (p 0.01). The rest is
         not identified. These chance levels come from free permutations; the frozen statistic and its stratified
         baseline (0.062 above chance) stand;
  4. travelling subjects: **run once 17 December 2026: validated, in its scope**
     ([preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md); every number in its run
     log). What the pooling test could not separate, measured directly: the same 20 healthy adults (aged 19 to
     50) on six 3 T scanners each (ON-Harmony, OpenNeuro ds004712, CC0; eight scanners of Philips, GE and
     Siemens), nine of them six times on one scanner. 165 of 165 sessions completed PIE's T1 path and are usable.
     No deviation.
     - **Gate 1, sessions: holds.** Between sessions on one scanner, months apart (nine participants), PIE's
       spread is 0.55 [0.45, 0.61] of FreeSurfer's on the same sessions (bar: interval ending at or below 1.25;
       0.51 and 0.58 in the two phases). Its error is 0.35 [0.27, 0.40] of the published one over the six grey
       structures and 0.38 [0.31, 0.44] for the hippocampus (bar 1).
     - **Gate 2, scanners: holds.** Across a participant's six scanners (20 participants), PIE's spread is
       0.66 [0.61, 0.74] of FreeSurfer's on the same sessions; 0.80 in phase A and 0.59 in phase B (bar 1.25 each).
     - **Spread, measured** (SD of one scan, % of the volume, left and right averaged):
       - across scanners: putamen 1.8, caudate 2.3, thalamus 2.1, pallidum 3.6, hippocampus 2.7, amygdala 3.9, lateral ventricle 3.1, brainstem 1.5;
       - between sessions on one scanner: putamen 1.1, caudate 0.8, thalamus 1.4, pallidum 1.9, hippocampus 1.1, amygdala 2.5, lateral ventricle 1.6, brainstem 0.5.
     - **Lateral ventricles, a line of their own: within the published error.** 0.79 [0.65, 0.91] of 2.35 %: an
       error of 1.85 % between sessions months apart, against 3.02 % between visits and 0.80 % on the same
       day in PPMI. By the sentence fixed in advance, the excess in PPMI (1.28) would then point to change in the
       patients more than to the tool. The interval ends close to 1, where the calibration found this line
       somewhat generous; against a young-adult figure from five people PIE stands at 1.25.
     - **Gate 3, harmonisation: reduces.** ComBat fitted on nine participants and applied to the tenth leaves
       0.87 [0.82, 0.94] of the spread a sham with shuffled scanner labels leaves. Against the unharmonised volumes it
       leaves 0.94 at the median: less for hippocampus (0.76), pallidum (0.82), amygdala (0.91) and caudate
       (0.94); more for thalamus (1.21), putamen (1.34) and lateral ventricles (2.20). The sham alone raises
       the spread (1.17 at the median): a fit on 54 scans adds scatter of its own. The result does not
       support fitting ComBat on a sample of this size and applying it to new people.
     - **Also measured, not examined further:**
       - eTIV varies 5.5 % across scanners against 0.9 % between sessions on one scanner (looked into below);
       - one GE scanner reads pallidum, hippocampus and amygdala 6 to 7 % below a participant's own mean; in
         FreeSurfer's volumes it does the same (4 to 5 %);
       - FIRST's thalamus is steadier than PIE's across scanners (PIE 1.33 [1.11, 1.58] of FIRST);
       - for the hippocampus PIE is as scanner-dependent as FreeSurfer (0.96 [0.88, 1.07]);
       - PIE's spread across scanners is 1.5 to 2.8 times its spread between sessions: between visits a
         change of scanner outweighs session noise.
     - **eTIV across scanners, looked into afterwards (exploratory, 17 December; not pre-registered):**
       - the scans agree on head size: brain mask volume varies 1.2 % across scanners and the authors' own
         head-size measure 1.9 %, against 5.5 % for eTIV;
       - four of the 120 first sessions have an eTIV 23 to 31 % off the participant's own median, three on the
         Philips Achieva and one on the Philips Ingenia. FreeSurfer's failure check passed all four;
       - without the four, eTIV varies 2.3 % across scanners. Between Siemens scanners it varies 0.5 %, between the
         two GE scanners of phase B 1.1 %, between the two Philips scanners 7.3 %;
       - dividing volumes by eTIV raises their spread across scanners from 2.7 to 6.9 % (median of seven
         structures); with the four set aside, from 2.7 to 3.2 %. PIE's longitudinal table gives one head size per
         person (the median over visits), so the exposure is between people on different scanners;
       - FreeSurfer's 3 T atlas is not a remedy: it brings the four within 1.8 % but adds offsets by vendor
         (+4.1 % Philips, −2.3 % Siemens Prisma), 4.3 % across scanners in all;
       - a check of eTIV against brain mask volume flags exactly the four here. Counted on PPMI the same day
         (eTIV under T1 above): 2 scans as far off, 34 beyond 3 robust SDs. Across PPMI participants' visits,
         filled the same day, eTIV varies 2.4 % between scanners, close to the 2.3 % here without the four.
         Not a QC rule.
     - **Limits, stated in advance:** healthy adults aged 19 to 50, so nothing on adults over 50 or on patients;
       3 T only; nine participants for gate 1; on the Siemens scanners PIE read images without the gradient
       distortion correction the authors applied before their FSL measurements (PIE's ratio to FreeSurfer there
       is 0.54, among Philips and GE 0.68); FreeSurfer's version in phase B is not documented; harmonisation in
       its easiest design (the same people on every scanner). Not to be run again.
     - **How the design came about:** drafted 16 December, revised twice on 17 December before any scan was
       processed (gate 1 became a head-to-head with FreeSurfer; the ventricles got a line of their own at the
       user's decision), calibrated on synthetic data, then frozen;
  5. ADNI, once data access is in place.

## Pre-registrations

| Document | Tests | Status (15 Oct 2026) |
|---|---|---|
| [preregistration_nm_snceg.md](preregistration_nm_snceg.md) | snceg NM, PD vs HC, Siemens GRE-MT | Frozen 11 Oct; run; failed against 0.743 (0.631) |
| [preregistration_nm_staged_validation.md](preregistration_nm_staged_validation.md) | NM staged: technical, biological, clinical | Stage 1 and 2b frozen and run (passed; 2b overlap disclosed). Stage 3 and 2b-R (Amendment 1) frozen 15 Oct, awaiting downloads. Stages 2a and 2c DRAFT |
| [preregistration_ch4_cat12.md](preregistration_ch4_cat12.md) | Nucleus basalis (Ch4), CAT12.9 | Run 15 Oct: not validated |
| [preregistration_ch4_v2.md](preregistration_ch4_v2.md) | Ch4 v2: v3.0.3 map, 1 mm, probability-weighted; IXI ≥ 50 for age; symmetry gate | Run 24 Oct: **validated** |
| [preregistration_dwi_fw.md](preregistration_dwi_fw.md) | Posterior-SN free water, prodromal DaT contrast (+ PD secondaries) | Run 31 Oct: **failed** (0.483 [0.418, 0.545]) |
| [preregistration_dwi_fw_saa.md](preregistration_dwi_fw_saa.md) | Posterior-SN free water vs CSF SAA, paper's clinical cohort | Frozen 30 Oct (Amendment 1 before the run); not run: gated on the DaT test |
| [preregistration_dwi_qsiprep.md](preregistration_dwi_qsiprep.md) | PIE vs QSIPrep free-water agreement | Frozen 15 Oct; runs after the FW run |
| [preregistration_flair_wmh.md](preregistration_flair_wmh.md) | TrUE-Net WMH accuracy (MICCAI 2017 test set) and PPMI biology | G2 run 11 Nov: **failed** (age ρ 0.337 vs 0.35; vascular passed). G1 run 12 Dec on the ARM64 machine: **failed** (median Dice 0.641 vs 0.70; volume ICC 0.646 vs 0.85). Weights caveat open; platform caveat measured by platform check 3 (failed 18 Dec; median difference 0.27 %, largest 25.2 %) |
| [preregistration_fmri.md](preregistration_fmri.md) | rs-fMRI throughput, motion (QC-FC), reliability, per protocol | Frozen 15 Oct; awaiting the PPMI-1 census and the run step |
| [preregistration_t1_surfaces.md](preregistration_t1_surfaces.md) | Cortical thickness vs PPMI FS7, repeatability, age; T1 QC vs MRIQC | Frozen 15 Oct; runs after Ch4 |
| [preregistration_t1_longitudinal_pilot.md](preregistration_t1_longitudinal_pilot.md) | Longitudinal FastSurfer stream | Frozen 15 Oct; needs control follow-up T1s (PIE holds none) |
| [preregistration_t1_change_pervisit.md](preregistration_t1_change_pervisit.md) | Change over time from the per-visit T1 volumes, in the patients and prodromal participants with repeat scans on one scanner: noise between visits against a published benchmark, no step at the first visit, annualised change of hippocampus and lateral ventricles inside published windows | Frozen and run 16 Dec on the ARM64 machine: **not validated.** Change holds (hippocampus −1.00 %/yr, lateral ventricles +3.35 %/yr, in their windows). Noise fails (lateral ventricles 1.28 [0.98, 1.63] of the benchmark; hippocampus 0.38) and so does the step (lateral ventricles +0.96 % [−0.44, +2.20] against ±1.5 %; hippocampus −0.07 % [−0.58, +0.43]). 320 participants as planned; no deviation |
| [preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md) | ComBat across PPMI's own scanners | Run 13 Dec on the ARM64 machine: **passed** (batch AUROC 0.391 / 0.516 vs 0.60; age effects within 0.9 %; largest d gap 0.027 vs 0.10). Deviations logged before the run (machine; eTIV filled there for 183 scans after platform check 2) |
| [preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md) | The chance level of that test's gate 1: 1,000 permutations of the batch label in the 215 controls, with batch effects of ComBat's own form put back | Frozen and run 13 Dec: **gate 1 holds; residual signal detected by the forest.** Chance level 0.375 (logistic) / 0.441 (forest); scores above chance by 0.016 / 0.074 (allowance 0.10); forest p 0.001. Against the labels-only reference dropped before the freeze: 0.101 / 0.130 |
| [preregistration_covbat_ppmi.md](preregistration_covbat_ppmi.md) | CovBat on the same nine batches: does it reduce what the forest still finds after ComBat, without losing the age effects or inflating PD − HC differences | Frozen and run 14 Dec on the ARM64 machine: **no benefit shown; no harm.** Forest's excess over chance, all 1,123 participants: 0.093 after ComBat, 0.087 after CovBat; reduction 0.006 (p 0.20; needed above 0.03, p ≤ 0.05 and a third of the excess). Logistic: 0.020 and 0.018. Age effects within 3.6 %, largest d gap 0.030 (bars 0.10). PD-against-HC check (reported, not a gate): within-batch AUROC 0.545 → 0.541 (logistic), 0.502 → 0.487 (forest), inside the synthetic ranges. Four outcomes were fixed in advance; drafted 13 Dec, revised 14 Dec before the freeze |
| [preregistration_bids_public.md](preregistration_bids_public.md) | T1 volumes outside PPMI: two open BIDS datasets (ds000245, ds005892) end to end; agreement with others' FreeSurfer; age effects | Frozen and run 13 Dec on the ARM64 machine: **passed** (100 of 100 complete; median CCC 0.875 vs 0.75, lowest r 0.774 vs 0.65, eTIV r 0.999 at −0.2 %; age effects −0.40, −0.59, +0.47 with CIs excluding 0) |
| [preregistration_pooling_open.md](preregistration_pooling_open.md) | Pooling T1 volumes across cohorts on open data: PPMI's nine batches with IXI's three sites and the two OpenNeuro datasets (14 batches, four cohorts). After ComBat: batch and cohort classifiers against their measured chance level, controls' age effects, PD − HC differences | Frozen and run 14 Dec on the ARM64 machine: **validated on open data** (all four gates). 526 HC, 971 PD as planned; 274 of 274 IXI scans complete. Batch AUROC 0.409 / 0.544 (bar 0.60; chance 0.403 / 0.482; forest's excess 0.062, p 0.002, detected); cohort 0.509 / 0.548 (bar 0.65; chance 0.489 / 0.528); age effects within 1.2 %; largest d gap 0.042 (bar 0.10). No deviation |
| [preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md) | T1 volumes in travelling subjects (ON-Harmony: 20 healthy adults, six 3 T scanners each, three vendors): session-to-session stability against FreeSurfer on the same sessions and against the published error; the lateral ventricles read on a line of their own; spread across scanners against FreeSurfer on the same sessions; ComBat on held-out participants against a sham | Frozen and run 17 Dec on the ARM64 machine: **validated, in its scope** (healthy adults aged 19 to 50). 165 of 165 sessions usable. Between sessions: 0.55 [0.45, 0.61] of FreeSurfer's spread, 0.35 [0.27, 0.40] of the published error. Across scanners: 0.66 [0.61, 0.74]; 0.80 / 0.59 by phase (bars 1.25). Lateral ventricles within the published error (0.79 [0.65, 0.91]). ComBat against a sham 0.87 [0.82, 0.94] (reduces); against the unharmonised volumes 0.94 at the median, above 1 for three of seven structures. No deviation |
| [preregistration_open_older.md](preregistration_open_older.md) | T1 on open data of adults over 50 (PAN ds007522, DLBS ds004856): dated multi-session BIDS input (A), two-year change (A3), repeat scans weeks apart against the published error (B), a check of eTIV against brain mask volume (C) | Frozen 17 Dec, run once on the ARM64 machine, analysed 18 Dec. 1,051 of 1,051 scans usable. A **not validated** (A1 234 of 234; A2 failed 0 of 114 on the baseline-date check through a time-zone fault in the test, 114 of 114 corrected, exploratory). A3 **as expected** (hippocampus −0.43 %/yr, ventricles +4.24 %/yr). B **within the published error** (six grey 0.50 [0.36, 0.64], hippocampus 0.54 [0.36, 0.76]). C **does not support the check** (13 of 24 caught, bar 80 %; false flags 1.4 %, bar 2 %) |
| [T1 review](preregistration_t1_review.md) | MR-ART, 100 held-out people for motion review and 20 paired eTIV checks | 18 Dec. [Motion review and same-session stability passed](t1_review_validation.md). Sensitivity for detecting large registration errors remains unknown. |
| [Repeat and cross-scanner ICV](research/t1_reliability_followup/icv_protocol.md) | Robust SynthSeg on 74 unique ON-Harmony scans | 18 Dec. [Both technical tests passed](research/t1_reliability_followup/volume_results.md). Protocol-dependent offsets remain. |
| [Clinical motion calibration](research/t1_reliability_followup/motion_protocol.md) | Noncontrast 2D T1, 80 fit, 60 calibration and 64 held-out patients. Earlier 3D data used for development. | 18 Dec. [Sensitivity failed](research/t1_reliability_followup/clinical_results.md). No threshold adopted. |
| [Clinical motion transfer](preregistration_clinical_t1.md) | Routine acquisitions with naturally occurring motion, 18 unenhanced and 120 contrast-enhanced pairs | 18 Dec. [Primary ranking passed, review cutoff failed](clinical_t1_validation.md#motion-in-clinical-scans). Contrast-enhanced analysis is descriptive. |
| [Segmentation-derived intracranial volume](preregistration_manual_icv.md) | Composite manual tissue and fluid labels in MRBrainS18 | 18 Dec. [Technical test passed](clinical_t1_validation.md#manual-reference-agreement). [Aligned T1 filename clarified before inference](manual_icv_input_clarification.md). |
| [Paired log ComBat](preregistration_volume_combat.md) | SRPBS reanalysis and separate ds000206 feasibility study | 18 Dec. [Technical and feasibility criteria passed](volume_combat_validation.md). The earlier [SRPBS comparison](srpbs_validation.md) remains inconclusive. |
| [preregistration_survival_positive_control.md](preregistration_survival_positive_control.md) | Survival layer: baseline DaT predicts phenoconversion | Run 24 Oct: **passed** (HR 2.41 [2.09, 2.78]) |
| [preregistration_platform_arm64.md](preregistration_platform_arm64.md) | Platform check: FastSurfer segmentation on the ARM64 machine against the laptop's output, 10 scans | Run 12 Dec: **passed** (lowest Dice 0.99983; largest volume difference 0.20 %). Check 2 (FreeSurfer's eTIV step under emulation, 9 scans against the laptop's eTIV) run 13 Dec: **passed** (largest difference 6e-16; bar 0.1 %). Check 3 (PIE's FLAIR WMH path, TrUE-Net with FastSurfer preparation, 12 PPMI FLAIRs against the laptop's 11 Nov run) frozen 17 Dec, run 18 Dec: **failed** (9 of 12 within the larger of 2 % and 5 voxels; median difference 0.27 %, the other three 25.2, 21.4 and 2.6 %; this machine repeated itself exactly). FLAIR tests run on x86-64. Surfaces do not run there as installed (18 Dec, observed: the corpus-callosum mesher hangs; see the log) |

A DRAFT has a fully synthetic dry run and tests but has computed nothing on real outcomes. It is frozen, with its
script hashes, before its data are processed.

## Log

Newest first.

- **2026-12-18**
  - **[T1 reliability and clinical calibration](research/t1_reliability_followup/README.md)**.
    Robust SynthSeg completed all 74 scans. Median spread was 0.13% on repeat visits and 1.80%
    across scanners. The selected Siemens protocol averaged 22.3 mL higher than Philips. The
    separately calibrated 2D motion rule missed 58 of 64 affected scans, including 39 of 45 severe
    cases. No single cutoff met both targets in the retrospective check. PIE defaults are unchanged.
  - **[External clinical T1 and manual volumes](clinical_t1_validation.md)**. The prespecified motion
    ranking passed for 16/18 noncontrast pairs. The cutoff flagged 10/18 reference scans and missed four
    affected scans. On contrast-enhanced T1, 101/120 pairs were ranked correctly but just 55/120 affected
    scans were flagged. The secondary results are descriptive. Robust SynthSeg
    passed against the manual tissue and fluid union in 23 test cases (median absolute percentage error
    1.61%, 95% CI 1.12% to 2.26%, signed mean −0.08%, concordance 0.966). See the [implementation
    guide](clinical_t1_methods.md). Both methods remain opt-in.
    We acknowledge the contribution by the UMC Utrecht for the data on ‘MR Brain Segmentation Challenge 2018 Data’
    (DOI 10.34894/E0U32Q) which has been downloaded from [DataverseNL](https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/E0U32Q).
  - **FLAIR preflight** matched the [registered deployment](preregistration_external_imaging_20261218.md)
    on native x86-64. All 13 synthetic checks passed. The comparison with expert masks
    requires a separate authorized study. This software check does not change the accuracy verdict.
  - **[SRPBS](srpbs_validation.md) and [paired log ComBat](volume_combat_validation.md)**. The original
    comparison had 8,898 usable draws out of 10,000, below the required 9,500. The follow-up passed its
    own technical and independent feasibility criteria. It did not establish superiority over paired offsets.
  - **[T1 quality and intracranial volume](t1_review_validation.md)** on MR-ART. The [opt-in motion screen](t1_reliability.md)
    passed within one acquisition protocol (129/132 poor scans flagged, 82/85 good scans unflagged).
    Same-session eTIV stability passed on 20 deliberate-motion pairs (median gap 0.44%, maximum 8.68%).
    The atlas warning missed all simulated +10% changes. No natural pair exceeded 10%, leaving detection
    sensitivity inconclusive. Median raw spread exceeded 10% in both reused travelling panels. No default changed.
  - **[Independent imaging pilots](external_imaging_results.md)** on three new OpenNeuro studies. No status changes.
    FLAIR age separation met the pilot criterion (16 people, stratified AUROC 0.8125, exact p 0.03935).
    Expert-mask accuracy remains untested on the independent cohort. Scanner offsets passed the SPINS year-2 pilot (three travellers,
    median CV ratio 0.509, four of seven structures improved). SDSU-TS stopped at 17/18 passing QC.
    Neuromelanin replication awaits an independent paired release. [Local registration](preregistration_external_imaging_20261218.md)
    and [SDSU-TS addition](preregistration_sdsu_20261218.md).
  - **Platform check 3 run once: FAILED** ([preregistration_platform_arm64.md](preregistration_platform_arm64.md#result-check-3)).
    PIE's FLAIR WMH path on the ARM64 machine, against the laptop's run, on 12 PPMI FLAIRs:
    - 9 of 12 were within the larger of 2 % and 5 voxels; 2 were identical. The median difference was 0.27 %.
    - The other three were Philips 2D +25.2 %, Siemens 2D +21.4 % and Philips 3D −2.6 %. Whole lesions appeared
      or vanished after a FLAIR-to-T1 registration that agreed to about 2e-8.
    - White-matter volume was identical in all 12, and this machine repeated itself exactly.
    - As fixed in advance, FLAIR tests run on x86-64, and G1's platform caveat stands with this measurement.
  - **Open-data test of adults over 50, run once** ([preregistration_open_older.md](preregistration_open_older.md#result-18-december-2026)):
    1,051 of 1,051 open scans usable (PAN and DLBS, ARM64 machine, 11 h 27 min).
    - **B, repeat scans, within the published error:** in 14 adults aged 50 to 79 scanned weeks apart, the six
      grey structures stand at 0.50 [0.36, 0.64] of FreeSurfer's published error and the hippocampus at 0.54
      [0.36, 0.76]; the lateral ventricles at 1.04, on their own line.
    - **A3, two-year change, as expected:** hippocampus −0.43 %/yr, ventricles +4.24 %/yr, in 105 people.
    - **A, dated sessions, not validated.** One of four date checks failed for all 114 participants. The cause is
      a time-zone offset in `participants.tsv` that the test's own comparison did not handle. PIE's dates matched
      the session tables in every row, and the failed check matches for 114 of 114 with the offset dropped
      (exploratory). The outcome stands as frozen.
    - **C, the eTIV check, does not support adoption:** it caught 13 of 24 failures against a bar of 80 %, with
      1.4 % false flags. PIE does not adopt it.
    - Reported without a gate: PIE's QC and outlier flag passed all 10 DLBS scans the dataset repeated for
      motion, whose volumes moved 1.68 times the published error.
  - **PIE's surface step does not run on the ARM64 machine as installed** (observed, not a pre-registered check;
    no surface or thickness from this machine is compared with anything). On one open scan (ds005892, for a
    demonstration), FastSurfer's corpus-callosum step, which PIE runs before `recon-surf`, hung in the Triangle
    mesher (meshpy 2025.1.1, aarch64 wheel) until PIE's one-hour limit stopped it.
    - The callosum outlines hold runs of exactly collinear points. On one saved outline, Triangle looped or
      stopped with its own internal error. Moving the points by 1e-7 mm let it finish at once, and a smooth
      outline of the same size meshed normally.
    - This pattern is consistent with Triangle's exact-arithmetic tests miscompiled for this processor. It is
      not proven.
    - A wrapper outside PIE retried only those meshes with the points moved, and `recon-surf` then finished under
      emulation in 34 minutes.
    - Check 1 already left surfaces out of what the ARM64 machine may run. Cortical thickness stays on the laptop.
- **2026-12-17**
  - **[Exploratory follow-up of failed imaging tests](imaging_followup.md)** on reused cohorts. No status changes.
    Recovering bright tissue near TrUE-Net boundaries raised median Dice from 0.641 to 0.770 and volume ICC
    from 0.646 to 0.950 (110 challenge cases). Lesion recall remained 0.450. G2 has not run for this candidate.
    In 308 PD participants, left–right snceg contrast and postcommissural putamen DaT differences correlated
    at ρ 0.314. Whole-putamen free water missed its screen (AUROC 0.513, 385 prodromal participants).
    Adding choroid plexus to lateral ventricular volume still missed the noise and first-visit checks.
    In 20 ON-Harmony travellers, direct calibration on other travellers gave 0.634 times ComBat's spread.
    These estimates need independent testing. [Initial plan](imaging_followup_plan.md) and
    [technical addendum](imaging_followup_addendum.md).
  - **Pooling follow-ups** (exploratory, not pre-registered; details under test 3 in the T1 section). The SD of
    normalised scores above 1 after pooling is the estimation error of ComBat's per-batch parameters in batches
    of 9 to 22 training controls (synthetic data with nothing else to find show the same, 1.19 at 11 falling to
    1.05 at 170), not a misfit of PPMI's norms. The forest's remaining batch signal sits in 7 of 14 batches,
    in no single volume; the batches differ in how volumes vary together (1.23 times chance, p 0.001), which
    CovBat removes, yet the forest still finds the batch above chance after CovBat (excess 0.089 against 0.130).
  - **Platform check 3 frozen: PIE's FLAIR WMH path on the ARM64 machine** ([preregistration_platform_arm64.md](preregistration_platform_arm64.md#check-3-pies-flair-white-matter-hyperintensity-path)).
    Twelve PPMI FLAIRs (two per manufacturer and 2D/3D), processed here with the function and inputs of the
    laptop's 11 November run (the laptop's FastSurfer files, the same zips), twice. Gate: TrUE-Net WMH volume
    within the larger of 2 % and 5 voxels of the laptop's, every scan (a fifth to a quarter of the same-session
    rescan limit, Guo et al. 2019). Answers the open G1 caveat about the platform. Runs once, after the open-data
    run frees the GPU.
  - **Open-data test of adults over 50 frozen** ([preregistration_open_older.md](preregistration_open_older.md)):
    PAN (OpenNeuro ds007522) and DLBS (ds004856), both CC0, downloaded today. Three outcomes: dated multi-session
    BIDS input end to end (A; the two-year change, A3, apart: it spans a scanner software upgrade); repeat scans
    7 to 51 days apart in 14 adults aged 50 to 79 against the published error (B); a check of eTIV against brain
    mask volume, tested against each person's other scans (C). Frozen before any image was processed; runs once
    on the ARM64 machine, about 13 hours.
  - **Fixed: PIE's per-visit T1 table failed on a dataset with no dated visit.** `manifest.t1_visits` stopped with
    a type error when no participant had a dated, QC-passing visit, as in DLBS (undated BIDS sessions). Found by
    the synthetic dry run of the open-data test drafted today, before any of its data was processed. Nothing
    changes where at least one visit is dated, so no PPMI result is touched. Test added.
  - **T1 QC now fails an empty label in any of the 15 reliability volumes** (`manifest.T1_NONEMPTY_VOLUMES`), not
    only in the six key volumes; at the user's decision. On PPMI it fails one scan (the empty pallidum found on
    16 December) and no other. Logged in the frozen longitudinal pilot's run log before it runs.
    - **Disclosure, checked today:** that scan is a patient's first visit and was in the PPMI sample of the
      completed harmonisation tests, which share one loader: the harmonisation test (13 Dec), its permutation
      baseline, the CovBat evaluation and the PPMI part of the pooling test. There its pallidum (0 mm³ on both
      sides) was 2 of the 91 harmonised volumes for 1 of about 1,100 participants. Those tests ran once and are not
      re-run, so their results stand as recorded. The change-over-time test (16 Dec) had already left it out.
  - **eTIV across each person's visits in PPMI (exploratory, not pre-registered)**: rule and script hash fixed
    before the values existed. Detail under eTIV in the T1 section.
    - eTIV computed for the 818 scans that pass QC and had none (ARM64 machine, PIE's eTIV step, 100
      minutes): no errors, none rejected. Written into a separate copy of the table; the table the earlier tests
      read is unchanged.
    - Within a person eTIV varies 1.4 % on one scanner and 2.4 % across scanners (brain mask volume
      0.9 and 1.1 %). Of 119 people with three or four scans, none has a scan over 10 % from
      their own median.
    - 4 of 236 people with two scans have them over 10 % apart; 3 of the 4 hold a scan the mask-volume
      check flags. On all 2,871 scans the check flags 63 (2.2 %); in people with three or four
      scans its 3 flags sit within 5 % of the person's own median, unlike a failed registration.
    - The Philips scanners of the travelling-subject failures are barely in PPMI's repeat scans (3 of 373).
  - **eTIV mismatches counted on PPMI (exploratory, not pre-registered, counts only)**, from the table on the
    ARM64 machine; no scan processed. Detail under eTIV in the T1 section.
    - 2 of 2,053 scans have an eTIV over 20 % smaller than brain mask volume predicts, as the four failed
      travelling-subject scans did. Both are Philips.
    - 34 (1.7 %) are beyond 3 robust SDs (11.5 %): Philips Achieva 7 of 107, Siemens TrioTim and Verio 14 of 557,
      none of 265 on Siemens Prisma.
    - Not confirmed as failures: PPMI's table holds one eTIV per participant for all but 14 people. CAT12's head
      size agrees on 2 of the 4 flags it can check.
    - The check misses moderate errors: 2 of 8 people who changed scanner have eTIVs over 10 % apart, unflagged.
    - Open: eTIV for the 818 scans that have none, which would show how steady eTIV is within a person. Done
      the same day: entry above.
  - **eTIV across scanners looked into (exploratory, not pre-registered)**, on the travelling-subject scans
    ([preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md), end of the run entry).
    - The spread of 5.5 % is not in the images: brain mask volume varies 1.2 % across scanners.
    - Four first sessions on the two Philips scanners have an eTIV 23 to 31 % off; FreeSurfer's check passed
      them. Without them eTIV varies 2.3 %.
    - The eTIV step repeated with FreeSurfer's 3 T atlas on copies: the four are cured, offsets by vendor appear,
      4.3 % in all. The default atlas stays.
    - Open: a QC rule for eTIV. PPMI was counted the same day (entry above).
  - **Travelling-subject test run once: validated, in its scope**
    ([preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md)). Not to be run again.
    - 165 of 165 sessions processed in one pass (1 h 43 min on the ARM64 machine) and usable. No deviation.
    - **Gate 1 holds:** between sessions PIE's spread is 0.55 [0.45, 0.61] of FreeSurfer's on the same sessions;
      error 0.35 [0.27, 0.40] of the published one over six grey structures, hippocampus 0.38 [0.31, 0.44].
    - **Gate 2 holds:** across scanners 0.66 [0.61, 0.74] of FreeSurfer's; 0.80 and 0.59 in the two phases.
    - **Lateral ventricles:** within the published error, 0.79 [0.65, 0.91].
    - **Gate 3 reads "reduces":** 0.87 [0.82, 0.94] against a sham. Against the unharmonised volumes 0.94 at the
      median, and above 1 for thalamus, putamen and lateral ventricles.
    - **Measured on the way:** eTIV varies 5.5 % across scanners against 0.9 % between sessions.
    - The scope is healthy adults aged 19 to 50. Nothing follows for adults over 50 or for patients.
  - **Travelling-subject test frozen** ([preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md));
    not run.
    - Last checks before the freeze, none on an ON-Harmony image: the real folder's shape from its metadata; PIE's
      two commands and the script's loader on a made-up two-session folder built from four open scans of another
      dataset (multi-session folders work).
    - The sha256 of the script, the tests and the modules they use are in the pre-registration's run log.
  - **Travelling-subject test revised before the freeze**
    ([preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md)); still not frozen, not run.
    - **Why:** the first draft's gate on sessions was lenient and skipped the lateral ventricles, and the authors'
      processing was partly unknown.
    - **Gate 1** now also compares PIE with FreeSurfer on the same repeat sessions (margin 1.25).
    - **The lateral ventricles** get a line of their own against the published error: within it, or not. It does
      not decide the outcome, because no reference tool measured them on these scans and a miss could not be
      assigned. A first version of the revision required them; changed the same day at the user's decision.
    - **Gate 2** must also hold in each phase: FreeSurfer is documented as 7.1.0 for phase A only, and the
      authors' table carries other label names in phase B.
    - **Found:** the shared Siemens images are not corrected for gradient distortion, and the authors corrected
      them before their own FSL measurements. PIE reads the shared images. Reported by vendor group.
    - **Not correctable with this dataset:** nine participants with repeats; healthy adults aged 19 to 50. The
      outcome is worded for that scope.
    - Recalibrated on synthetic data: 200 sets for each of 21 scenarios. 15 tests.

- **2026-12-16**
  - **Travelling-subject test drafted** ([preregistration_travelling_onharmony.md](preregistration_travelling_onharmony.md));
    not frozen, not run.
    - **Data:** ON-Harmony (OpenNeuro ds004712, CC0). The 165 T1 images, their sidecars and the root files were
      downloaded (1.52 GB of the dataset's 120 GB), each checked against the storage listing's md5, and set
      read-only. No image processed, no measurement of the authors' table read.
    - **Design:** three gates (sessions, scanners, harmonisation), drafted and calibrated on synthetic data;
      script and 12 tests in the repository.
    - **PIE's input path:** it lists all 165 undated sessions of the 20 participants apart (file names only).
      Multi-session folders are new to it; the run will be the first real use.
  - **Change over time from per-visit T1 volumes: run once. NOT VALIDATED**
    ([preregistration_t1_change_pervisit.md](preregistration_t1_change_pervisit.md); every number in its run log).
    As planned, on the ARM64 machine, at the freeze commit `df2481c`; no deviation.
    - **Gate 3, change: holds.** Hippocampus −1.00 %/yr [−1.20, −0.82]; lateral ventricles +3.35 %/yr
      [+3.00, +3.75]. All eight structures change in the expected direction.
    - **Gate 1, noise: fails.** Median ratio to the published error 0.36 and hippocampus 0.38, both holding;
      lateral ventricles 1.28 [0.98, 1.63].
    - **Gate 2, no step: fails.** Hippocampus −0.07 % [−0.58, +0.43]; lateral ventricles +0.96 % [−0.44, +2.20]
      against ±1.5 %.
    - **What it leaves:** the measured noise between visits (MDC95 2.3 to 7.3 %), which replaces the same-day
      figure as the noise floor; plausible group change in every structure, reported and not validated; an open
      question about the ventricles (measurement or non-linear biology), which this design cannot answer.
    - A dated disclosure was added to the October pilot's run log. That pilot is unchanged and still blocked.
  - **Change over time from per-visit T1 volumes: test frozen**
    ([preregistration_t1_change_pervisit.md](preregistration_t1_change_pervisit.md); hashes in its run log). Not
    run. Changes to the draft of 15 December, all before any change value was computed:
    - **Hippocampus window backed by Parkinson's data.** Mak 2015 and Foo 2017: about 1.0 to 1.4 %/yr without
      cognitive impairment, 2 %/yr and more with it. The fast end of −2.0 %/yr, first set by judgement, is kept.
    - **Checks on the real table, counts only.** The selection counted with the script; the whole analysis run on
      the real visit structure with every volume replaced by generated values (completes; every number finite; no
      gate value printed or saved).
    - **Empty-label rule.** One usable scan has an empty pallidum label and passes QC. It could not have touched a
      gate. Scans with an empty label among the 15 volumes are left out: 320 participants planned (316 for the
      change gate, 106 for the noise and step gates). The synthetic calibration gives identical output with the
      rule.
- **2026-12-15**
  - **Change over time from per-visit T1 volumes: test drafted**
    ([preregistration_t1_change_pervisit.md](preregistration_t1_change_pervisit.md)). Not frozen, not run; no
    change value has been computed.
    - **Why this test and not the October pilot:** counting repeat scans by cohort showed that PIE holds no
      control with a follow-up T1 (355 participants with repeat scans: 161 PD, 194 prodromal). The pilot's
      plausibility gates are set on controls, so it stays blocked until those scans are downloaded.
    - **Design:** three gates in 321 patients and prodromal participants scanned twice or more on one scanner:
      noise between visits against the published between-session error of cross-sectional FreeSurfer; no step at
      the first visit (±1.5 %); median annualised change of hippocampus (−2.0 to −0.27 %/yr) and lateral
      ventricles (+0.5 to +6.0 %/yr), CI excluding 0. Three outcomes fixed in advance.
    - **Calibration on synthetic data** (18 scenarios, 200 sets each) changed the design before any real value
      was read: step margin widened from ±1 % to ±1.5 % (the narrower one failed 35 % of sets with nothing wrong at
      twice the same-day noise); shortest follow-up lowered from 1.0 to 0.75 years (52 participants fall a few
      weeks short of a year); gates 1 and 2 judged on the confidence interval. Final rules: all three gates hold
      with nothing wrong up to twice the same-day noise (96 to 100 % of sets); gate 2 fails for a first-visit
      step of 1.5 % or more (99 to 100 %), gate 3 for no change (100 %), gate 1 from three times the noise (100 %).
    - **Stated limits:** no controls; group change only; one scanner per participant; almost all Siemens 3 T.
    - New: `scripts/analyse_t1_change_pervisit.py`, `tests/test_analyse_t1_change_pervisit.py` (10 tests).
- **2026-12-14**
  - **Pooling across cohorts on open data: run once. VALIDATED ON OPEN DATA**
    ([preregistration_pooling_open.md](preregistration_pooling_open.md); every number in its run log). All four
    gates hold; no deviation. The run ended at 03:51 UTC on 15 December.
    - **Processing:** IXI's 274 selected scans through PIE's two commands in one pass on the ARM64 machine (3 h):
      274 of 274 with volumes, QC pass and eTIV; no failure.
    - **Sample:** as planned. 526 controls (215 PPMI, 274 IXI, 37 OpenNeuro) and 971 patients (908 PPMI,
      63 OpenNeuro) in 14 batches.
    - **Batch (controls):** AUROC 0.865 / 0.847 before harmonisation; 0.409 (logistic) / 0.544 (forest) after
      (bar 0.60). Chance levels 0.403 / 0.482 from 500 permutations within age band and sex: excess +0.006
      (p 0.26) and +0.062 (p 0.002; allowance 0.10).
    - **Cohort (controls aged 50 or more, PPMI against outside):** 0.803 / 0.855 before; 0.509 / 0.548 after
      (bar 0.65). Chance 0.489 / 0.528: excess +0.020 each (p 0.07, 0.20).
    - **Age effects:** within 1.2 % (bar 10 %). **PD − HC:** largest gap 0.042 with diagnosis protected (bar 0.10;
      0.079 with the frozen gate's straight line for age; 0.121 without protecting diagnosis).
    - **Residual signal detected:** the forest's batch score only. It is about what the forest finds inside PPMI
      alone (0.074 in controls, 13 December).
    - **Reported, no gate:** age, sex and eTIV alone tell the batch at 0.615 and the cohort at 0.602. Under
      PPMI's norms the outside controls move from a median 0.21 to 0.36 SD away to 0.04 to 0.07; the SD of z after
      harmonisation is 1.03 to 1.22 where 1 is expected.
    - **Status:** pooling T1 volumes across cohorts with ComBat: validated on open data, with the limits in the
      [multi-cohort section](#longitudinal-and-multi-cohort) (cohort confounded with population and machine; IXI control-only; ages 50 and
      over outside PPMI; eTIV not harmonised; no ADNI). ComBat stays the default, with the outcome protected. Not
      to be re-run: a rerun is a new, dated pre-registration.
  - **Pooling across cohorts on open data: test frozen**
    ([preregistration_pooling_open.md](preregistration_pooling_open.md)). **Not run.** The design is the draft's
    (entry below, commit `cabff66`), unchanged. Hashes of the code and of every input were taken in a clean clone;
    50 tests pass there (15 new, 35 of the unchanged harmonisation and BIDS-test files); the two full dry runs on
    generated data ran the frozen script byte for byte. Next: IXI's 274 scans through PIE in one pass, then the
    analysis once.
  - **Pooling across cohorts on open data: test drafted**
    ([preregistration_pooling_open.md](preregistration_pooling_open.md)). **Not frozen and not run: no volume of an
    IXI scan has been read and no harmonisation across cohorts has been computed on real values.**
    - **Why:** every harmonisation result so far is within PPMI. ADNI is not available yet. Open data can stand in:
      IXI (healthy adults, three London sites, two of them at 1.5 T) and the two OpenNeuro Parkinson's datasets of
      13 December, pooled with PPMI's nine batches. 14 batches, four cohorts.
    - **Sample as planned** (from ages, sex, groups and file names only): 526 controls (215 PPMI, 274 IXI aged 50
      or more, 37 OpenNeuro) and 971 patients (908 PPMI, 63 OpenNeuro). Outside PPMI only participants aged 50 or
      more are used, so that every batch has a similar age range; IXI's three sites then average 63 to 68 years.
    - **Design:** the frozen test of 13 December is called unchanged on the pooled sample. Added: a classifier
      asked whether a control aged 50 or more is from PPMI or from outside; a chance level for each score from
      permutations within age band and sex, so that differences in who each cohort holds are not read as a scanner
      signal; z-scores of every batch's controls under PPMI's norms before and after harmonisation (reported).
    - **Gates:** batch scores of both classifiers at most 0.60 and cohort scores at most 0.65, each also at most
      0.10 above its chance level; the controls' three age effects within 10 %; every PD − HC d within 0.10 of
      the within-batch estimate. Three outcomes fixed in advance: validated on open data; validated for location
      and scale only (only a forest fails); not validated.
    - **Synthetic calibration changed the design before the freeze** (30 generated sets of the planned shape; no
      real value):
      - The frozen PD − HC gate fits a straight line for age. With control-only cohorts aged 50 or more beside
        PPMI's wider range it read up to 0.12 on sets where nothing is inflated (bar 0.10). With the
        harmonisation's own spline for age it reads 0.02 to 0.03, and still catches harmonisation done without
        protecting diagnosis (0.13 to 0.14).
      - Where the outside cohorts' volumes are skewed, the forest tells the batch at 0.85, but its shuffled-label
        reference scores 0.77, so "at most 0.10 above chance" alone would have passed it. Hence a fixed bar as
        well.
      - With nothing to find, the cohort forest averages 0.575 (up to 0.61): its bar is 0.65, not 0.60.
      - Final rules: 8 clean and 4 curved-age sets pass; the skewed sets come out "location and scale only".
    - **IXI's files are read by PIE:** a three-scan pilot (one per site) ended with three complete rows; no value
      of it was read. `scripts/ixi_to_bids.py` lays IXI's archive out as a BIDS folder, byte for byte, with the
      sites' vendor and field strength as IXI documents them.
    - **Limits already known:** IXI's batches hold controls only; scanner and population cannot be told apart; PPMI's
      volumes were computed on the laptop and the outside ones on the ARM64 machine.
  - **CovBat evaluation run once: no benefit shown, and no harm**
    ([preregistration_covbat_ppmi.md](preregistration_covbat_ppmi.md); frozen `c53d94d`, entry below). Does CovBat
    reduce the batch signal that a random forest still finds in PPMI's T1 volumes after ComBat? On PPMI it does
    not.
    - **Run:** clean clone at the freeze commit, all hashes as frozen; 215 HC and 908 PD in 9 batches; 500
      permutations with all participants and 1,000 with the controls; 3 h 2 min on the ARM64 machine in one go;
      no deviation.
    - **Primary sample (all 1,123), each method against its own chance level.**
      - Forest: 0.616 after ComBat (chance 0.523) and 0.623 after CovBat (chance 0.535). The excess goes from
        0.093 to 0.087: a reduction of 0.006, with p 0.20 from the paired permutations and 6 % of the excess.
        Required for "reduces": above 0.03, p at most 0.05 and at least a third. None is met.
      - Logistic: excess 0.020 and 0.018, reduction 0.003 (p 0.31). Not read as a signal: synthetic data with
        nothing to find give 0.025 to 0.045.
      - CovBat added no batch signal ("added" p 0.80 for the forest and 0.69 for the logistic).
    - **No harm.** Controls' age effects kept within 3.6 % after CovBat (hippocampus; 0.9 % at most after ComBat).
      PD − HC d moved by at most 0.030 from the within-batch estimate (ComBat 0.027). Bars 0.10.
    - **Controls (secondary, no gate):** forest's excess 0.060 after CovBat (p 0.001) beside ComBat's 0.074;
      logistic −0.009 beside 0.016. Same direction as the primary sample, and no more than synthetic sets give
      with nothing to remove.
    - **Disease check (reported, not a gate):** PD against HC within batch 0.545 → 0.541 (logistic) and
      0.502 → 0.487 (forest), both inside the ranges of sound CovBat on synthetic sets. It had little to measure:
      these volumes barely separate PD from HC once age, sex and eTIV are removed.
    - **What it means.**
      - A nonlinear model can still tell PPMI's batches apart after ComBat, with all participants as in the
        controls, and CovBat does not change that.
      - What the forest finds is therefore, for the most part, not a difference in variance along the pooled
        components. A covariance signal of that form and size was reduced in 12 of 12 synthetic sets.
      - What it is stays open: a batch difference of another kind, covariate imbalance, or, with patients in
        the sample, who was enrolled in each phase.
      - Raw scores would have misled: the forest's raw score is higher after CovBat, and so is its chance
        level.
    - **Status, as frozen for this outcome:** CovBat stays an option, "Evaluated on PPMI: no benefit shown".
      ComBat stays the default everywhere. The harmonisation status stays "Validated within PPMI" (its gates were
      on the controls). Pooling with another cohort stays untested.
  - **CovBat evaluation frozen** ([preregistration_covbat_ppmi.md](preregistration_covbat_ppmi.md)), after the
    revised design was approved. **Not run: no CovBat output and no classifier of diagnosis has been computed on
    real data.**
    - Frozen as revised (next entry): all 1,123 participants as the primary sample; 500 permutations there and
      1,000 in the controls; four outcomes fixed in advance; the disease check reported, not a gate.
    - sha256 of the script, its tests, `covbat.py`, the three imported frozen files and the three inputs are in the
      pre-registration's run log, taken in a clean clone. The imported files and the inputs are as at their own
      freezes and runs.
    - Tests in the clean clone: 28 for CovBat and 21 for the frozen harmonisation files, all pass (synthetic and
      simulated data only).
    - It runs once, on the ARM64 machine, as the pre-registration says.
  - **CovBat evaluation: draft revised before any freeze**
    ([preregistration_covbat_ppmi.md](preregistration_covbat_ppmi.md)). **Still not frozen and not run: no CovBat
    output and no classifier of diagnosis has been computed on real data.** The design was reviewed once more
    before freezing, and three things changed. All checks below are on synthetic or simulated data.
    - **The reduction now needs a p-value of its own, in both directions.** Until now "reduced" and "added batch
      signal" rested on thresholds taken from synthetic sets alone. Both methods are scored on the same permuted
      labels, so the run itself measures the reduction's noise; a one-sided p of at most 0.05 from those paired
      differences is required as well as the threshold.
      - Yesterday's calibration read again (44 sets, 8 permutations each): where CovBat can remove nothing, the
        forest's observed difference is above all 8 permuted ones in 4 of 32 sets (3.6 expected); with a covariance
        signal, in 12 of 12.
      - The whole rule with 40 permutations on 14 of those sets: the intended outcome in 14 of 14.
    - **A disease check is reported, and is not a gate.** PD against HC from held-out rows after each method,
      scored within batch so that telling batches apart cannot raise it.
      - It was written as a gate first. On synthetic sets a CovBat whose score scales were deliberately wrong by a
        typical factor of 1.8 lowered the logistic's within-batch AUROC by 0.010 (−0.021 to −0.001 over 8 sets; an
        undamaged CovBat: −0.007 to +0.003) and the forest's not at all. A check that cannot tell the two apart
        is not a gate.
      - Undamaged CovBat did not move the within-batch AUROC (at most 0.004 on average, 60 sets). One small cost
        showed in 8 further sets where PD and HC differed in how volumes vary together: the forest lost 0.010 of
        the 0.123 it had above chance.
      - Consequence: a "reduces" outcome would no longer recommend CovBat for disease models on pooled batches. It
        would say only that CovBat reduces what a forest can tell of the batch.
    - **PIE's CovBat compared with the authors' own Python script,** run unmodified on four simulated sets. The
      score step agrees to 1e-13 of a volume's SD. Two details differ and PIE keeps its own, which are those of the
      authors' R function, neuroCombat and sva:
      - the script's ComBat divides the prior variance of the batch shifts by *n*, not *n* − 1 (up to 0.002 SD);
      - the script rounds each component's variance share to 4 decimals before counting components (one component
        more or less in 1 of 4 sets; up to 0.05 SD there).

      The authors' repository states no license, so their file is not in PIE; the test that uses it runs only when
      a local copy is supplied.
    - **Stated as a limit:** with patients in the sample, a batch can differ in its scanner or in which PD patients
      that PPMI phase enrolled, and the analysis cannot separate the two.
    - **Dry run with the revised script** (one synthetic set, 30 permutations): outcome "reduces", as intended for
      that set; the batch statistics are those of the 13 December dry run.
    - **Status unchanged.** ComBat stays the default. Open before a freeze: approval of the revised design.

- **2026-12-13**
  - **Harmonisation test: prepared on the ARM64 machine, not yet run.** The frozen script and `harmonize.py` have
    their frozen hashes. The Python packages the test uses have the same pinned versions in both lock files. Its
    10 synthetic tests pass, and the fully synthetic dry run gives the numbers the laptop logged on 15 October
    (batch AUROC 1.000 → 0.483 logistic, 0.997 → 0.495 forest; age difference 0.017; largest d gap 0.031).
  - **The eTIV step the frozen procedure calls for had not been run.** Counted with the test's own loader on the
    laptop's table (cohort, batch and missing values only; no volume, slope, classifier or effect computed): 223 HC
    and 928 PD have a usable baseline scan; no HC and 183 PD lack eTIV, 180 of them in one batch (Siemens, PPMI 2.0,
    3 T), scanned 2020 to 2024. Leaving them out would lower that batch's PD share from 92 % to 80 %, which is the
    imbalance the test's third gate is about. The user chose to compute eTIV for them on the ARM64 machine first.
  - **Platform check 2 frozen** ([preregistration_platform_arm64.md](preregistration_platform_arm64.md#check-2-freesurfers-etiv-step-under-emulation))
    before the eTIV step was run on any PPMI scan there. FreeSurfer has no ARM build, so the step runs the laptop's
    x86-64 FreeSurfer through an emulator. It is run on the laptop's own input files for the 9 of check 1's ten
    scans that have a laptop eTIV, and compared with that eTIV. Pass needs every one of them within 0.1 %. A pass allows the 183 scans to be
    filled, into a copy of the laptop's table. Script `scripts/check_platform_etiv.py`, synthetic tests. Nothing
    run yet; no status changed.
  - **Platform check 2 run once: passed.** All 9 scans finished on the ARM64 machine (93 s) and FreeSurfer's own
    check accepted all 9 registrations. The largest difference from the laptop's eTIV is 5.8e-16 of the value (bar
    0.1 %): 6 of the 9 values are identical and 3 differ in the last binary digit. The transforms agree to 1e-14.
    So the eTIV step may run on the ARM64 machine for pre-registered tests, on folders segmented on the laptop,
    logged as a deviation each time. The surface stream under emulation, the ARM build of FSL, TrUE-Net,
    `eddy_cuda` and CAT12 remain unchecked. The fill of the 183 scans started after the pass.
  - **eTIV filled for the 183 scans** (24 minutes). All 183 got one; FreeSurfer's check rejected none. The values
    went into a copy of the laptop's table, empty cells only; every other line is identical to the laptop's.
    In the Siemens PPMI 2.0 3 T batch the filled scans' median eTIV is 1.626 L against 1.553 L for the 99 PD scans
    that already had one. More of the filled scans are men (69 % against 57 %), and within sex they are still
    larger (men 1.671 against 1.596 L). Their scanner models differ (mostly Prisma_fit). The platform check rules
    out the machine as a cause; a scanner-model effect on eTIV and a difference between the people scanned cannot
    be told apart here.
  - **Harmonisation test: deviations logged before the run**
    ([preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md#run-log)): the machine, the eTIV
    fill, the inputs, and the sample at the run. Used: 9 batches, 215 HC and 908 PD (719 PD at the freeze). The
    Siemens PPMI 2.0 3 T batch now has 279 PD and a PD share of 92 %. No gate statistic computed yet.
  - **Harmonisation test run once: passed, all three gates.** Frozen script and `harmonize.py` (hashes as frozen),
    clean clone, 56 s.
    - **Gate 1, batch AUROC in controls** (mean of 10 repeats; bar ≤ 0.60 for both classifiers): unharmonised
      0.774 logistic, 0.752 forest; harmonised **0.391** logistic (0.379–0.406), **0.516** forest (0.501–0.539);
      covariates only 0.581.
    - **Gate 2, controls' age effect** (bar: within 10 %): hippocampus −252.1 → −251.3 mm³ per decade (0.3 %),
      thalamus −783.6 → −776.7 (0.9 %), lateral ventricles +6,388.7 → +6,418.0 (0.5 %).
    - **Gate 3, PD − HC d with diagnosis protected** (bar: within 0.10 of the within-batch estimate for all 91
      volumes): largest gap **0.027** (left cerebral white matter), median 0.004. Median |d| 0.060 within-batch,
      0.058 protected, 0.057 unprotected.
    - **Confounding report:** Cramér's V 0.221; no batch flagged.
    - **Limits.** The harmonised logistic AUROC is below chance. That passes the gate as frozen, but it shows the
      fold-wise design works in that classifier's favour, by an amount not measured; the forest sits at chance and
      unharmonised volumes reach 0.75–0.77 in the same design. eTIV is a covariate and is not harmonised. Scanner
      model is not in the batch label. The result is for PPMI's own batches only.
    - **Status:** ComBat harmonisation of T1 volumes is validated within PPMI. Next: a public BIDS dataset, then
      ADNI.
  - **Permutation baseline for gate 1: frozen**
    ([preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md)). It measures the
    "amount not measured" above: what gate 1's exact procedure returns when the batch label carries nothing that
    ComBat does not remove.
    - **Design.** 1,000 permutations of the batch label among the 215 controls. The reference puts each batch's
      fitted shift and scale back according to the permuted label, so batch effects exist and are of ComBat's own
      form. Gate 1 is re-read as: harmonised AUROC at most 0.10 above that reference's mean, for both classifiers.
    - **Chosen on synthetic data only.** Permuting labels and leaving the volumes alone is not a fair zero: synthetic
      data that ComBat fits exactly sit 0.14 to 0.21 above it. The chosen reference sits 0.011 (logistic) and 0.015
      (forest) below such data on average, so a small p alone does not count as a detected signal.
    - **At the freeze, nothing from it had been computed on real data.**
  - **Permutation baseline run once: gate 1 holds; the forest still detects a batch signal.** Clean clone, hashes as
    frozen, one go without interruption (1 h 50 min). The 13 December values were reproduced exactly before the
    first permutation.
    - **Chance level of gate 1's procedure:** 0.375 (logistic; SD 0.013) and 0.441 (forest; SD 0.019), not 0.50.
      The 0.60 bar was 0.225 and 0.159 above chance.
    - **Logistic, 0.391:** 0.016 above chance, p 0.120. At chance; its score under 0.50 is the design.
    - **Forest, 0.516:** 0.074 above chance, p 0.001 (above all 1,000 permutations). Inside the 0.10 allowance, and
      above the 0.0506 that synthetic data with nothing to find can reach: a residual batch signal.
    - **Correction.** The limits above say the forest "sits at chance". It does not: its chance level is 0.441.
    - **Not separated:** scanner differences that are not a per-volume shift and scale, and a batch link with age,
      sex or eTIV that survives the linear removal. The linear classifier finds neither.
    - **Design controls.** Unharmonised volumes with shuffled labels score 0.498 and 0.492, so cross-validation
      itself is unbiased here. With ComBat's fitted effects put back under shuffled labels they score 0.806 and
      0.780 (observed 0.774 and 0.752).
    - **Against the reference dropped before the freeze** (labels shuffled, volumes untouched): 0.101 and 0.130 above
      it, so the gate would not hold. That reference rejects synthetic data that ComBat fits exactly (0.14 to 0.21
      above it). The verdict rests on that choice, made before any real value.
    - **Status unchanged:** validated within PPMI. PIE's defaults do not change.
  - **T1 volumes outside PPMI: test frozen** ([preregistration_bids_public.md](preregistration_bids_public.md)).
    Two open Parkinson's datasets on OpenNeuro (ds000245, 45 participants; ds005892, 55), read from their BIDS
    folders by PIE's own commands on the ARM64 machine. Three gates: at least 95 % of participants end with a
    complete row in each dataset; agreement with FreeSurfer 6 volumes produced by others for ds000245 (median CCC
    over 15 structures ≥ 0.75, lowest r ≥ 0.65, eTIV r ≥ 0.95 within 5 %); and the age effects of hippocampus,
    thalamus and lateral ventricles in the expected direction with CIs excluding 0. Pooling with PPMI is not part
    of it: one small site cannot test harmonisation. Nothing of either dataset has been processed for the test and
    no reference value has been read.
  - **BIDS sidecar inheritance fixed** (found on a toy dataset built from FreeSurfer's public sample scan, before
    the freeze). PIE read a sidecar only when it sat beside the image, so scanner fields kept once at the top of a
    dataset were lost. `index.bids_metadata` now applies every level, nearest file last; the T1 path and the
    modality copy path both use it. No PPMI result depends on it: PPMI's inputs are DICOM.
  - **T1 volumes outside PPMI: run once, passed, all three gates.** Clean clone at the freeze commit, hashes as
    frozen, no deviation. Download: 100 defaced T1w images and 45 reference files, 1.06 GB, every file matching
    its source's size and MD5. Both datasets through PIE in one pass, 68 minutes of compute, no failure.
    - **Gate 1, end to end:** 45 of 45 and 55 of 55 complete (bar 95 %).
    - **Gate 2, agreement with FreeSurfer 6 volumes produced by others (ds000245, 45 scans):** median CCC 0.875
      [0.815, 0.900] against 0.75; lowest r 0.774 (right pallidum; CI 0.590 to 0.881) against 0.65; eTIV r 0.999,
      −0.18 %, against 0.95 and 5 %. Three structures have a CCC under 0.75 (amygdala both sides, right pallidum).
    - **Gate 3, age (n 100):** hippocampus −0.397 [−0.554, −0.214], thalamus −0.586 [−0.704, −0.437], lateral
      ventricles +0.470 [+0.297, +0.613]. In the 37 controls alone the hippocampus CI includes 0.
    - **Reported, no gate:** PD − control differences; the outside controls under PPMI's norms (median |mean z|
      0.33 and 0.18; thalamus −0.6 and +0.7 SD).
    - **One difference between the pre-registration's text and its frozen script,** in a no-gate item: the norms
      were fitted on 221 PPMI controls in 10 batches, not the 215 in 9 of the harmonisation test. Logged with the result.
    - **Status:** T1 volumes validated on two open datasets outside PPMI; T1 input from BIDS validated. Pooling
      across cohorts stays untested. PIE's defaults do not change.
  - **CovBat added as an option; its evaluation on PPMI's batches drafted**
    ([preregistration_covbat_ppmi.md](preregistration_covbat_ppmi.md)). **Not frozen and not run: nothing of
    CovBat has been computed on real data.**
    - **Why:** after ComBat the forest still tells batch 0.074 above chance in the controls. CovBat also brings
      each batch's principal-component scores to the pooled mean and variance.
    - **Code:** `pie/imaging/covbat.py` (`covbat`, `covbat_apply`). The fit equals the published algorithm rebuilt
      from neuroCombat and scikit-learn to 1e-8 on simulated data; the authors' own script has not been run.
      Applying a fitted model to held-out rows is PIE's addition: the reference has no such transform, and a
      classifier needs one. 7 tests of the module, 14 of the analysis script, all synthetic.
    - **Design as drafted:** all 1,123 participants of the 13 December test; ComBat and CovBat scored in the same
      run, each against its own permutation reference (500 permutations); the measure is how much lower the forest's
      excess is after CovBat. Four outcomes fixed in advance: harm, nothing to remove, reduces the signal, no
      benefit shown. Age effects and PD − HC differences are held to the 13 December bars. The 215 controls are
      reported without a gate.
    - **Synthetic calibration** (44 sets sized like PPMI's batches; no real value): CovBat fitted inside training
      folds removed 64 % (49 to 80 %) of a covariance signal of its own form, none of a signal in the shape of the
      distributions, and changed nothing where there was nothing to remove. The rule gave the intended outcome in
      all 44 sets and no set failed the age or PD − HC bar. In the 215 controls alone a reduction cannot be told
      from noise, which is why the primary sample is all participants.
    - **Found on the way:** the reference's optional shrinkage of the scores depends on the arbitrary sign of each
      component (PIE's version does not); out of fold, the chance level after CovBat differs from the one after
      ComBat (0.514 against 0.414 for the forest in synthetic controls), so raw scores cannot be compared.
    - **The design changed four times on synthetic results before the draft;** each change is disclosed in the
      document. Open before a freeze: approval of the design, and whether to compare with the authors' own script.
    - **Status unchanged.** ComBat stays the default. The run would take about 3 hours on the ARM64 machine.

- **2026-12-12**
  - Work is now split between two machines: the x86-64 laptop keeps the CPU-only and x86-only work (the cortical
    thickness run, QSIPrep, CAT12, the containers); the ARM64 machine takes GPU steps that run natively there.
  - Platform check frozen before any comparison scan was processed
    ([preregistration_platform_arm64.md](preregistration_platform_arm64.md)): ten scans from outside the frozen
    thickness sample are segmented with FastSurfer on the ARM64 machine and compared with the laptop's label maps
    and volumes. Pass needs Dice ≥ 0.99 and volumes within 1 % for the 13 structures whose repeatability this page
    reports. Script `scripts/check_platform_segmentation.py`, synthetic tests. Nothing run yet; no status changed.
  - **Platform check run once: passed.** Ten scans (4 Siemens, 3 GE, 3 Philips; ten participants, none in the
    frozen thickness sample), 640 s on the ARM64 machine's GPU, all ten processed. Over the 130 structure-by-scan
    pairs the lowest Dice is 0.99983 (bar 0.99) and the largest volume difference 0.199 % (bar 1 %). The label
    maps differ in 1 to 7 voxels per scan out of about a million; the other 82 labels: lowest Dice 0.99965,
    largest volume difference 0.51 %. `orig.mgz` is identical in all ten; the N4-corrected `orig_nu.mgz` is not,
    and in one scan N4 ended on a slightly different field, which is where both largest volume differences sit
    (the stats volumes are partial-volume estimates read from `orig_nu.mgz`). In the other nine scans no volume
    moves by more than 0.05 %. For scale: same-day rescans move these volumes by about 5 % (95 % MDC).
    **Consequence:** the ARM64 machine may run PIE's FastSurfer segmentation and stats for pre-registered tests,
    each logging the machine as a deviation. This covers that step only: FreeSurfer under emulation, the ARM
    build of FSL, TrUE-Net, `eddy_cuda` and CAT12 are not checked. No measure's validation status changed.
  - FLAIR WMH G1 is about to run, once, on the ARM64 machine (approved by the user). The deviation is logged in
    [preregistration_flair_wmh.md](preregistration_flair_wmh.md#run-log) before any test subject is processed:
    the FastSurfer step is covered by the platform check, the FSL preparation and TrUE-Net inference are not
    (same pinned versions, never compared between the two machines). The four script hashes are unchanged. The
    question to TrUE-Net's authors about the weights' training data has not been sent, so G1 will be reported
    with that caveat. Whatever G1 shows, the measure stays Exploratory (G2 failed on 11 Nov).
  - During the G1 pass two of the first 91 subjects failed on machine events, logged in the same run log before
    any re-attempt and before any metric was read. The unattended laptop entered Windows Modern Standby and the
    Linux virtual machine was frozen from 08:59 to 14:01 UTC: one subject's stats step was killed on wake by its
    wall-clock limit. Earlier, two minutes after another standby entry, PyTorch aborted while loading on an
    internal clock assertion (`getCount is non-monotonic`), before any model or image was read. Fixed before
    going on: the table is kept as it stood after the first pass, the two subjects are re-attempted with
    `--retry-errors`, the frozen analysis runs on both tables, and G1 passes only if both meet the rule (in the
    first-pass table every failure counts as Dice 0, the frozen rule read literally).
  - **FLAIR WMH G1 failed** (run once). Median Dice 0.641 [0.582, 0.661] against a 0.70 bar and volume ICC 0.646
    [0.579, 0.782] against 0.85, on all 110 test subjects; the first-pass table gives 0.638 and 0.645, so the
    verdict does not depend on the two re-attempted subjects. TrUE-Net's volumes track the manual ones (r 0.94)
    but are about half their size, and lesion recall is 0.45. No scanner group reaches either bar. With G2
    failed on 11 Nov, both gates have failed: TrUE-Net WMH stays Exploratory and FastSurfer's T1
    WM-hypointensity volume stays the vascular covariate. Two things this run cannot settle: whether the
    weights saw test subjects (unanswered; it could only raise the scores), and whether the ARM64 machine's
    FLAIR path matches x86-64 (not compared). Numbers by scanner are in the FLAIR section above and the
    [run log](preregistration_flair_wmh.md#run-log).
  - Machine note from the run: on this laptop Windows Modern Standby freezes the Linux virtual machine, and
    Linux uptime does not count the frozen time. Long runs need the computer kept awake
    ([imaging.md](imaging.md#other-cpu-architectures-arm64-linux)).

- **2026-12-11**
  - Work moved to a second machine, which is ARM64 (aarch64 Linux under WSL2), not x86-64 as planned. No frozen run
    was resumed, no PPMI scan was processed there, and no validation status changed. The 12 transfer archives match
    their checksums.
  - Platform trial on public and synthetic data only
    ([imaging.md](imaging.md#other-cpu-architectures-arm64-linux)): the pinned Python stack and FSL 6.0.7.23 run
    natively (`eddy_cuda` on the GPU); FreeSurfer 7.4.1, published for x86-64 only, runs through the FEX-Emu
    emulator. `mri_normalize` and `mris_inflate` on FreeSurfer's sample subject were bit-identical under two
    emulators and to FreeSurfer's shipped files; the surface stream finished FreeSurfer's sample scan in 50 min (2
    threads) without error. The whole stream has not been compared with an x86-64 run of the same scan.
  - ARM64 is not a validated platform. Every result on this page was produced on x86-64; a pre-registered run on
    ARM64 would be a logged deviation and needs an equivalence check on shared scans first.
  - Added: `pie/imaging/host.py` (reports per tool whether it runs natively, emulated or not at all, and which
    shared libraries are missing; it never substitutes a tool), `requirements-imaging-aarch64.lock`,
    `scripts/setup_imaging_arm64.sh`.

- **2026-12-05**
  - Cortical thickness run paused at the user's request at 232 of 473 scans, none failed. No thickness value read.

- **2026-12-03**
  - Cortical thickness: the run, paused since 11 Nov at 58 of 473 scans (none failed), restarted with the frozen
    command. Idle folders were moved to an external drive to make room. No thickness value read.
  - FLAIR WMH G1: the 450 challenge files are downloaded (checksums verified). `mask_metrics` agrees with the
    challenge's `evaluation.py` on 60 training subjects (Dice 1.1e-16, others 0; bar 1e-6). No test subject scored.

- **2026-11-11**
  - **FLAIR WMH G2 failed** (run once): age partial ρ 0.337 [0.288, 0.386] against a 0.35 bar; vascular-risk ρ 0.067
    [0.014, 0.124] passed. TrUE-Net WMH stays Exploratory; FastSurfer's T1 WM-hypointensity volume (age ρ 0.477) stays
    the vascular covariate. G1 runner written before any challenge file was downloaded.
  - TrUE-Net PPMI cohort resumed after an 11-day pause (880 of 938). The 6 jobs in flight timed out and are re-run.
  - Cortical thickness: `select` ran as frozen (473 scans: 165 HC, 29 same-day pairs, 250 seeded baseline scans).
    The first attempt failed on a `nu.mgz` that the eTIV stage deletes. `fastsurfer.surfaces` now rebuilds it, a
    deviation logged before any thickness value existed, and the run restarted.
  - **Data integrity:** 152 of 2,922 FastSurfer subjects held another subject's `aseg.auto_noCCseg.mgz`.
    - **Cause.** A bug in FastSurfer's multi-subject `run_prediction.py` (pinned d0d7d39): the subject loop reassigns
      `aseg_name`, so each batch's later asegs were saved into its first subject's folder.
    - **Census by voxel content.** Exactly these 152; no mask differs. `orig.mgz` and the segmentation are consistent
      everywhere.
    - **Consequence.** In all 152, N4 (`orig_nu.mgz`) ran on the wrong aseg. `orig_nu` feeds the partial-volume-corrected
      stats, eTIV, TrUE-Net's FastSurfer preparation (67 participants) and `embed`/`cnn`.
    - **Fix.** `complete_segmentation` now keeps a mask or aseg only if it equals the derivation from the subject's own
      segmentation. All 152 repaired with `scripts/repair_aseg_swap.py` (old files backed up). 16 needed a second pass:
      they had never run eTIV, so they had no `mri/transforms/` folder to install into.
    - **Impact, 152 subjects, 105 measures.** r ≥ 0.9995 for every measure. The largest median absolute change is
      0.33 % (accumbens), the largest 95th percentile 0.96 %, and the largest single change 3.2 % (one inferior lateral
      ventricle). Whole-brain volumes change by less than 0.06 %. eTIV, for the 98 that had one: median 0.06 %, max
      1.4 %; no Talairach QC pass/fail flips. The 54 that never had an eTIV now have one. These changes are below
      same-day test-retest noise, so the validated T1 results are not re-run.
    - **Downstream.** `fastsurfer_idps.csv` rebuilt (old copy `fastsurfer_idps.pre_20261111.csv`). 149 repaired rows
      changed; 3 repaired subjects have no row. TrUE-Net: the 67 rows built on a repaired subject were re-run, and all
      67 processed. `embeddings*.csv`: 94 stale rows dropped from each file (backed up); the next `embed run`
      recomputes them.
    - **Ch4 in the IDP table.** The rebuild also changed 8 CAT12/Ch4 columns in 659 rows that were not repaired. The
      table had last been built on 15 Oct, before `build_idp_table` switched to the default configuration only
      (`julich303-1mm`, Ch4 v2; 9bbae26). The table now holds v2 for 249 rows instead of v1 for 472; v1 results stay
      in `stats/cat12_ch4.json`. No frozen script reads Ch4 from the table, but the manifest takes every `vol_*`
      column. Running v2 on the remaining subjects is a separate decision.
- **2026-10-31**
  - DWI multi-shell posterior-SN free water failed its pre-registered prodromal DaT test: AUROC 0.483 [0.418, 0.545]
    (146 / 239). PD vs DaT-normal prodromal 0.532. The SAA follow-on was gated and did not run.
  - Processing finished after retry passes 5 and 6; the 26–30 Oct pause cost 3 runs, which were re-run.
- **2026-10-24**
  - Survival positive control passed: baseline DaT predicts PD/DLB in 1,992 prodromal participants, HR 2.41
    [2.09, 2.78] per SD lower.
  - Ch4 v2 validated (`julich303-1mm`, probability-weighted grey matter):
    - left/right 1.04;
    - IXI ≥ 50 age r −0.394;
    - same-day ICC 0.874;
    - ρ with ScLimbic 0.14, reported.
    Every number is in the pre-registration.
  - DWI: 461 T1→MNI registrations cached before the 11 Oct seed change were correctly refused by the provenance
    check. They were set aside, and a retry pass is queued. `embed` now keeps its own `orig_nu` cache file instead of
    sharing DWI's.
- **2026-10-15**
  - Ch4 (CAT12.9) not validated: age r −0.299 (bar −0.30), ρ with ScLimbic 0.10 (bar 0.40), ICC 0.76 (passed). Every number is in the pre-registration.
  - Ch4 v2 pre-registration frozen: corrected map, 1 mm, probability-weighted primary measure, IQR ≥ 70 %, IXI controls ≥ 50 for the age gate, a symmetry gate; convergence with ScLimbic reported without a gate (option B).
  - Cause found: the Julich-Brain v3.1 Ch4 map has a truncated right hemisphere. The default is now the near-symmetric v3.0.3 map at 1 mm, not yet validated, and the old configuration is kept as an option. ScLimbic's basal forebrain is reliable (ICC 0.97), but it shares little person-to-person variation with CAT12 measures.
  - Frozen, as recommended and approved: the seven drafts below and NM Amendment 1. Changes at the freeze: fMRI scans lost to motion are reported apart from throughput, and its median and distance-dependence QC-FC gates use a permutation null only (Ciric's values are figure-only); cortical-thickness bars 0.75 (agreement) and 0.85 (repeatability) on about 470 scans. FLAIR is frozen with an open caveat: whether TrUE-Net's distributed weights saw the challenge test set. Script hashes are in each document.
  - Seven pre-registrations drafted (QSIPrep agreement, FLAIR WMH, fMRI, cortical thickness + T1 QC, longitudinal pilot, PPMI harmonisation, survival positive control), each with tests and a synthetic dry run; listed above.
  - DWI: eddy_cuda failures while FastSurfer shared the GPU overnight; failed participants re-run with the same frozen code. The PD arm (210 participants) is queued.
  - NM Stage 2b correction: 224 of its 267 scans had been used by the Study 1 manuscript's NM analysis. Disclosed in the pre-registration; the result is unchanged. Most of its margin comes from the ≥ 24 mm slab rule.
  - NM literature review. The like-for-like PPMI GRE-MT benchmark is 0.633, and PIE's 0.631 sits at it. There is no public PPMI reference standard for neuromelanin. Recorded above.
  - CAT26 noted and put on hold.
  - This page added.
- **2026-10-14**
  - DWI multi-shell free-water pre-registration frozen (prodromal DaT contrast). Run started.
  - TrUE-Net preprocessing agreement on 60 FLAIRs.
  - T1 selection and session-date fixes (regression tests added).
- **2026-10-13**
  - FAST-based Ch4 failed.
  - Ch4 rebuilt on CAT12.9 and its pre-registration frozen. Run started (504 scans).
  - NM Stage 3 pass rule fixed.
  - Tau PET frames diagnosed.
- **2026-10-12**
  - NM Stage 1 passed (ICC 0.945) and Stage 2b passed (0.693).
  - snceg GRE-MT test failed against 0.743 (0.631).
  - AV-133 validated.
  - SV2A and tau run, not validated.
  - Normative z-scores validated.
- **2026-10-11**
  - T1 same-day repeatability and agreement by vendor and field strength.
  - DaT October registration validated and made the default.
  - DWI gradient recovery (36 series).
  - snceg pre-registration frozen.
  - Audit fixes, including fMRI distortion correction and TR checks.
- **2026-09-29:** DWI nigral MD pre-registered re-test failed (0.574).
- **2026-09-26 to 27**
  - eTIV passed (r 0.992).
  - NM CNR gate failed (0.58 / 0.54).
  - Biondetti-territory re-test failed.
  - Langley threshold volume not reproduced.
- **2026-09 (early):** first real-data checks: T1 vs FS7 r 0.81–0.96; DaT PD vs HC AUROC 0.95–0.96; DWI and FLAIR checks as in [imaging.md](imaging.md#real-data-validity-checks-september-2026).
