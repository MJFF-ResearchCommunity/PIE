# Pre-registration: PIE's T1 volumes in travelling subjects (ON-Harmony: 20 adults on six 3 T scanners each)

**Status: RUN ONCE 2026-12-17. VALIDATED, in its scope** (healthy adults aged 19 to 50, eight 3 T scanners, six
grey structures).

- Between sessions PIE's spread is 0.55 [0.45, 0.61] of FreeSurfer's on the same sessions; across scanners
  0.66 [0.61, 0.74].
- The lateral ventricles are within the published error (0.79 [0.65, 0.91]).
- ComBat on held-out people leaves 0.87 [0.82, 0.94] of the spread a sham leaves, and 0.94 of the unharmonised
  spread at the median.
- Every number is in the [run log](#run-log). Not to be run again.
- Looked into afterwards (exploratory): eTIV's spread across scanners (5.5 %) comes mostly from four scans on the
  two Philips scanners whose registration is 23 to 31 % off and passes FreeSurfer's check.

Drafted 16 December, revised twice on 17 December, then frozen. At the freeze no image of the dataset had been
processed, no volume computed, and no measurement of the authors' table read. What has been seen is listed under [Disclosure](#disclosure-what-has-already-been-seen). The revision made the gates
stricter: see [What the revision changed](#what-the-revision-of-17-december-changed).

## Why

- **The pooling test left one thing open.** On 14 December PIE's volumes pooled across four cohorts passed all four
  gates ([preregistration_pooling_open.md](preregistration_pooling_open.md)). In that test every cohort differed in
  both its people and its scanners, so a scanner effect could only be inferred.
- **Travelling subjects measure it directly.** In ON-Harmony the same 20 people were scanned on six scanners each
  (eight scanners, three vendors). Any difference between a person's six scans is scanner or session, not biology.
- **Nine of them were also scanned six times on one scanner**, months apart. That gives the stability from session
  to session with nothing else changed. The change-over-time test of 16 December
  ([preregistration_t1_change_pervisit.md](preregistration_t1_change_pervisit.md)) left that open for the lateral
  ventricles.
- **The authors publish their own measurements of every session**, from FreeSurfer and FSL FIRST. PIE can be
  compared with an established tool on the same scans.

Three questions, one gate each:

1. Is PIE as stable from session to session as FreeSurfer on the same sessions, and within the error published for
   FreeSurfer?
2. Are PIE's volumes no more scanner-dependent than FreeSurfer's, on the same scans?
3. Does PIE's harmonisation (ComBat) bring a person's scans from different scanners closer together?

One more reading sits beside the gates and does not decide the outcome: are the lateral ventricles within the error
published for FreeSurfer?

## Data

**ON-Harmony**, OpenNeuro `ds004712`, version 2.0.1 (doi:10.18112/openneuro.ds004712.v2.0.1), licence CC0
(Warrington et al. 2025).

- **Downloaded 16 December 2026** from OpenNeuro's public storage: the 165 T1w images, their 165 sidecars and the
  13 files at the dataset's root. 343 files, 1.52 GB. Every file's size and md5 equal the storage listing. A sha256
  manifest of the 343 files was written (its own sha256: `9fcfec24499356174af8a99180c292442691425f8793352dca672fe67405eb87`)
  and the folder set read-only.
- **Not downloaded:** T2w and FLAIR, diffusion, functional and susceptibility images, and the defacing masks (the
  whole dataset is 120 GB).
- **Participants:** 20 healthy adults, 13 men and 7 women, aged 19 to 50 (median 26; 12 are under 30). Two phases
  of ten participants.
- **Sessions:** 165. Each participant has one session on each of six scanners (120 first sessions). Nine
  participants have five more sessions on one of their scanners (45 repeats).
- **Timing.** The shared files carry no dates. By the authors' table of delays, first sessions lie 0 to 671 days
  after the participant's first (median 72), and repeats 25 to 449 days (median 201).
- **Images:** 3D T1w at 1 mm isotropic, defaced by the authors with the UK Biobank procedure. By the papers: MPRAGE
  everywhere but the MR750 (BRAVO); the vendors' pre-scan normalisation on everywhere. The two Philips scanners
  changed software version during the study (`software_versions.csv`, sidecars).
- **Gradient distortion.** Philips and GE corrected it on the scanner. On the Siemens scanners the correction was
  off (Warrington 2023); the Prisma sidecars that carry the flag say so (`ND`, 30 of 60 sessions; the other 30 and
  the Trio's 15 carry no flag). The authors corrected the Siemens images offline before their FSL measurements
  (their pipeline code). The shared images, which PIE reads, are not corrected.

| Code | Scanner | Vendor | Phase | Participants | Of them with repeats |
|---|---|---|---|---|---|
| NOT1ACH | Achieva | Philips | A and B | 20 | 1 |
| NOT2ING | Ingenia | Philips | A and B | 20 | 1 |
| NOT3GEM | Discovery MR750 | GE | A | 10 | 0 |
| NOT4GEP | Signa Premier, Nottingham | GE | B | 10 | 1 |
| OXF1PRI | Prisma, 32-channel coil | Siemens | A and B | 20 | 2 |
| OXF2PRI | Prisma, 64-channel coil | Siemens | A and B | 20 | 2 |
| OXF3TRI | Trio | Siemens | A | 10 | 1 |
| OXF4GEP | Signa Premier, Oxford | GE | B | 10 | 1 |

**The authors' table** (`all_idps.csv`, 165 rows, one per session; all 165 pair with an image):

- FreeSurfer volumes of six grey structures on both sides (putamen, caudate, thalamus, pallidum, hippocampus,
  amygdala) and the brainstem; the same from FSL FIRST (its brainstem includes the fourth ventricle). No cell is
  empty.
- No lateral ventricle volume and no intracranial volume from FreeSurfer. (FSL's head-size scaling and total CSF are
  there; neither is used.)

**How the authors measured** (read on 17 December):

- **FSL 6.0.3** (Warrington 2023). FIRST read the T1 after gradient distortion correction on the Siemens scanners,
  cropping, defacing, brain extraction and bias correction (their pipeline code, branch `ONHarmony`).
- **FreeSurfer 7.1.0 in phase A** (Warrington 2023). The 2025 paper says phase B was processed as phase A.
- **The table suggests another FreeSurfer in phase B.** Of its 961 FreeSurfer columns, 749 are filled in both
  phases, 106 in phase A only and 106 in phase B only. The thalamus is `Left-Thalamus` in A, the name since
  FreeSurfer 7.0, and `Left-Thalamus-Proper` in B, the name up to FreeSurfer 6. The other names inspected are
  cortical labels spelt with `_and_` in A and `&` in B.
- **Not stated anywhere read:** which T1 FreeSurfer was given (defaced or not, corrected for gradient distortion or
  not), and FreeSurfer's version in phase B. The pipeline repository holds no FreeSurfer step.
- Every comparison below is within a participant, so within a phase.

## Disclosure: what has already been seen

- **From the dataset, before this draft:** the file listing; every file's size and checksum; image headers
  (matrix, voxel size); sidecar fields (vendor, model, software, coil); `participants.tsv` (age, sex, phase);
  `README`, `CHANGES`, `dataset_description.json`; the column names of the authors' tables; which cells of the
  reference columns are empty (none); the range of the delays.
- **Not seen:** any voxel analysed; any volume from PIE; any measurement value of `all_idps.csv`.
- **PIE's own listing of the folder** (file names and sidecars only): 165 sessions, 165 distinct images, 20
  participants, all undated. The earlier BIDS test had no session level, so this layout is new to PIE's input path.
- **From the 2025 paper** (read through a summary and its text): the design; that T1 measures vary less across
  scanners than diffusion or functional ones. Its numbers for T1 are in figures only and were not read.
- **Read on 17 December, for the revision:**
  - Warrington 2023, the paper on phase A: the tool versions, and four figures for subcortical volumes on phase A.
    FreeSurfer's coefficient of variation is 3.5 % between scanners and 2.1 % within a scanner; FIRST's is 3.3 % and
    1.8 % (mean or median not stated). They describe the reference tools on ten of the 20 participants and say
    nothing of PIE. They were used once: two scenarios of that size were added to the calibration;
  - the structural part of the authors' pipeline code;
  - `ImageType` in the T1 sidecars, per scanner, and `software_versions.csv` (scanner software);
  - which FreeSurfer columns of the authors' table are filled in which phase (names and counts, no values);
  - Jovicich 2009, Table 2, through a fetch agent's report of the open manuscript.
- **What is known of PIE:**
  - same-day repeats in PPMI: ICC 0.97 or more for putamen, caudate, thalamus, hippocampus, amygdala, lateral
    ventricles and brainstem;
  - noise between visits in PPMI (16 December): 0.36 of the published error for the median of seven structures,
    0.38 for the hippocampus, 1.28 for the lateral ventricles;
  - FastSurfer's authors report test-retest reliability on a par with or better than FreeSurfer's (Henschel 2020;
    from memory of the paper, not re-read for this draft).
- **So the expectation is:**
  - gate 1b holds easily; the reading for the lateral ventricles is open (1.28 of that figure in PPMI);
  - gates 1a and 2 hold, with less confidence. Nobody here has measured PIE against FreeSurfer 7 on the same
    scans, and on the Siemens scanners PIE reads images the authors corrected before measuring.

  That expectation was formed before any ON-Harmony result.

## Processing (fixed)

PIE's own two commands, from the clean clone at the freeze commit, as on 13 and 14 December:

```bash
python -m pie.imaging.run --zips <data>/ds004712 --work-dir <work>/ds004712 --workers 2 --threads 4
python -m pie.imaging.run --zips <data>/ds004712 --work-dir <work>/ds004712 --workers 4 --threads 2 --etiv
```

- **Software:** FastSurfer at the pinned commit `d0d7d39` on the GPU, conformed to 1 mm as for every PIE scan;
  FreeSurfer 7.4.1 for the eTIV step; the aarch64 lock file's Python environment.
- **One pass.** A session that fails is a failure and is counted. The only re-attempt allowed is after a machine
  event (standby, a killed unit), logged in the run log before the re-attempt.
- **No manual step,** no visual QC, no exclusion by hand.

## Method

**Usable session:** passes PIE's own T1 QC (`manifest.QC["t1"]`), has an eTIV, and all 15 volumes are above 0. Others
are left out and counted. A participant enters an analysis with four or more of their six sessions. With fewer
than 7 such participants for gate 1, or fewer than 16 for gate 2, the gate cannot be judged: the script stops and
computes nothing.

**Volumes:** the 15 of the reliability analysis: putamen, caudate, thalamus, pallidum, hippocampus, amygdala and
lateral ventricle on each side, and the brainstem.

**Spread within a person.** For a set of sessions of one participant, the variance of a volume over the sessions
divided by its squared mean. Pooled over participants (weighted by sessions − 1) and square-rooted, it is the SD of
one session in % of the volume. Left and right are averaged per structure.

- **Within a scanner:** the nine participants with repeats, their six sessions on that scanner.
- **Across scanners:** all 20 participants, their six first sessions.

**Intervals:** 95 % percentile bootstrap, 2,000 draws of participants within phase, seed 20261216.

**Reference tools.** The same statistic from the authors' FreeSurfer and FIRST volumes on the same sessions
(complete pairs), for the six grey structures. PIE's figure is divided by the reference's. Each ratio is also
computed in each phase, and with each participant left out in turn.

**Harmonisation.** As PIE ships it: `harmonize.combat` with scanner as batch, the 91 FastSurfer volumes of the
earlier tests, and age, sex and eTIV protected. Age enters linearly here, not as a spline: nine people cannot
support one.

- Within each phase, each participant in turn is left out. ComBat is fitted on the first sessions of the other
  nine (54 sessions, six scanners) and applied to the six sessions of the one left out.
- **Sham.** The same fit with the training sessions' scanner labels shuffled within each participant, ten times,
  applied to the same six sessions. See [Synthetic calibration](#synthetic-calibration-before-the-freeze) for why.
- A covariate that is constant in a training set is dropped for that fit and named in the result.

## Gates

### Gate 1: stable from session to session

Nine participants, six sessions each on one scanner, months apart. Both parts must hold.

**1a. Against FreeSurfer on the same sessions.**

- **Measure:** PIE's spread within a scanner divided by FreeSurfer's on the same sessions, median over the six grey
  structures.
- **Holds when** the 95 % interval ends at or below 1.25.
- This is the part that can fail: the same people, the same scans, a current FreeSurfer.
- Reported by phase, not required by phase: four participants have repeats in phase A and five in phase B. If 1a
  holds while the ratio in phase A, where FreeSurfer's version is known, is above 1.25, the result says so in its
  first line.

**1b. Against the published error.**

- **Measure:** the mean absolute difference between two sessions (SD of one session × 2/√π), per hemisphere, as a
  ratio to the published error of FreeSurfer's cross-sectional stream (Jovicich 2013, Table 4: hippocampus 3.26 %,
  amygdala 7.03 %, caudate 2.57 %, putamen 4.61 %, pallidum 7.44 %, thalamus 4.97 %, lateral ventricle 2.35 %).
- **Holds when** the 95 % interval of the ratio ends at or below 1 for:
  - the median over the six grey structures;
  - the hippocampus.
- **1b is a floor, not a test.** The benchmark comes from adults aged 50 to 80 and FreeSurfer 5.1, and PIE stood at
  0.36 of it in PPMI. It stays as the link to the earlier test.
- **Reported beside it, no gate:** the same error in young adults (Jovicich 2009, Table 2, left and right averaged:
  hippocampus 1.81 %, amygdala 7.13 %, caudate 0.89 %, putamen 1.95 %, pallidum 2.52 %, thalamus 1.87 %, lateral
  ventricle 1.48 %). Five adults of mean age 34 at 1.5 T, two averaged scans per session, FreeSurfer 4.0, sessions
  within a week: too few people, and too unlike these scans, to gate on.

### Gate 2: no more scanner-dependent than FreeSurfer

All 20 participants, six scanners each. Both parts must hold.

- **Measure:** PIE's spread across scanners divided by FreeSurfer's on the same sessions, median over the six grey
  structures.
- **2a.** The 95 % interval ends at or below 1.25.
- **2b.** The ratio is at or below 1.25 in each phase taken alone. FreeSurfer's version is documented for phase A
  only; a noisier FreeSurfer in one phase would make the pooled comparison easier to pass.

### Gate 3: harmonisation

All 20 participants, each harmonised by a model that never saw them.

- **Measure:** the left-out person's spread across scanners after harmonisation, divided by the same after the
  sham, median over the seven structures.
- **Reading:**
  - interval below 1: harmonisation **reduces** the scanner effect;
  - interval including 1: **no reduction shown**;
  - interval above 1: harmonisation **increases** it.

### The lateral ventricles: a line of their own

The same nine participants and sessions as gate 1.

- **Measure:** as 1b, for the lateral ventricles (published error 2.35 %).
- **Reading:**
  - the 95 % interval of the ratio ends at or below 1: **within the published error**;
  - otherwise: **not within the published error**.
- **It does not decide the outcome.** No reference tool measured the ventricles on these scans. The published
  figure comes from adults aged 50 to 80 scanned about a week apart; these participants are young and were
  scanned months apart. A miss could not be assigned to PIE or to the yardstick.

## Outcomes (fixed now)

| Gates 1 and 2 | Outcome |
|---|---|
| Both hold | **Validated, in this scope:** in healthy adults aged 19 to 50 on eight 3 T scanners, PIE's volumes of six grey structures are as stable from session to session as FreeSurfer's on the same sessions and within the published error, and no more scanner-dependent than FreeSurfer on the same scans |
| Gate 1 fails | **Not validated** for session-to-session stability. The result names the part (1a, 1b) |
| Gate 2 fails | **Not validated** for stability across scanners. The result names the part (2a, 2b) |

The outcome carries its scope. It says nothing of adults over 50 or of patients. For those PIE has its PPMI
results: same-day repeats, and the change-over-time test of 16 December (not validated, on the ventricles).

Gate 3 adds one sentence, whatever the outcome above:

- **Reduces:** ComBat brings a held-out person's scans closer together.
- **No reduction shown:** the documentation says so. It is not a failure of the volumes.
- **Increases:** the documentation warns against fitting ComBat on a sample of this size and design.

The lateral ventricles add one sentence too, whatever the outcome above:

- **Within the published error:** in healthy young adults PIE's ventricle volumes are as stable as published for
  FreeSurfer. The excess in PPMI (1.28) would then point to change in the patients more than to the tool.
- **Not within:** the documentation says so next to the PPMI result and gives the measured figure. The cause is
  not assigned.

Whatever the outcome: every number is reported, the documentation gives the measured spread across scanners per
structure, and the test is not run again.

## Reported regardless

- The flow: images, indexed, segmented, QC pass, eTIV, usable, per scanner.
- Per structure, within a scanner and across scanners: PIE's SD of one session, the 95 % minimal detectable
  change, the ratio to FreeSurfer and to FIRST, each with its interval. eTIV likewise.
- **Every gate ratio in each phase, and with each participant left out in turn** (lowest and highest).
- **PIE against FIRST,** within a scanner and across scanners. Not a gate: FastSurfer is trained to reproduce
  FreeSurfer's labels, and FIRST draws the structures differently. FIRST is the tool whose processing is known
  from code. If a gate holds against FreeSurfer while the interval of the ratio to FIRST lies wholly above 1.25,
  the result says so.
- **Across scanners by vendor group:** PIE against FreeSurfer among the Philips and GE scanners alone, and among
  the Siemens scanners alone (see gradient distortion under [Data](#data)).
- **Across scanners by age:** PIE's spread in the participants under 30 and in those of 30 or more.
- **Lateral ventricles within a scanner,** next to the PPMI figures of 16 December (between visits 3.02 %, same day
  0.80 %) and the young-adult figure above.
- The median ratio to the published error over all seven structures, the measure of the test of 16 December.
- Across scanners over within a scanner, per structure, for PIE and FreeSurfer.
- ICC across the six scanners of a phase (absolute agreement, single scan), PIE and FreeSurfer.
- Each scanner's mean offset from a participant's own mean, per structure.
- The mean absolute difference between two scanners of one vendor, and of two vendors.
- Harmonisation per structure: before, after, sham; and the SD between people after over before.

## What this test does not show

- **Older adults and patients.** The participants are healthy and aged 19 to 50. PIE's users scan people of 50 to
  85 with atrophy and larger ventricles. No design choice changes that; the outcome is worded for the ages tested.
- **A fitting benchmark for young ventricles.** The published error for the lateral ventricles comes from adults
  of mean age 63, whose ventricles are larger, scanned about a week apart. The young-adult figure beside it rests
  on five people. That is why the ventricles do not decide the outcome.
- **More than nine people for gate 1.** Nine participants have repeats and nothing in this dataset adds to them.
  The interval is over participants, so nine people make the gate harder to pass, not easier. A second dataset
  of repeat scans would be a separate test.
- **Other field strengths and countries.** Eight scanners, all 3 T, all in two English cities.
- **The same input for both tools.**
  - On the Siemens scanners PIE reads images without gradient distortion correction; the authors' FSL pipeline
    corrected them first. That counts against PIE if anything. The comparison by vendor group shows how much.
  - PIE reads defaced images. So did FIRST. For FreeSurfer it is not stated.
  - FreeSurfer's version in phase B is not documented. Gate 2 must hold in each phase for that reason. Gate 1a
    cannot be split that way (four and five participants) and is reported by phase.
- **Harmonisation as users meet it.** Here ComBat learns from nine people who were each on every scanner: the
  easiest case, and a small one. Estimating scanner effects from cohorts of different people was the pooling test.
- **Longitudinal ComBat** (`harmonize.long_combat`), surfaces, thickness, and any modality but T1.
- **Whether a difference is scanner or time.** Sessions on different scanners are up to 22 months apart. In adults
  of this age real change over that time is small next to the differences measured.

## What the revision of 17 December changed

The first draft's weak points, and what was done about each. No ON-Harmony result of PIE existed at any point.

| Weak point of the first draft | Change | What remains |
|---|---|---|
| Gate 1 was lenient: a benchmark from adults of 50 to 80 and FreeSurfer 5.1, which PIE beat by a wide margin in PPMI | New part 1a: PIE against FreeSurfer on the same sessions, margin 1.25 | 1b stays as a floor |
| The lateral ventricles, where the test of 16 December failed, had no reading | A line of their own: within the published error, or not. It does not decide the outcome (see below) | No reference tool has them; the benchmark is from older adults scanned a week apart |
| Gate 1 rests on nine participants | 1a is a paired comparison, which nine people support (calibration); every ratio is also given with each participant left out | Still nine people |
| The authors' processing was partly unknown | Read from the 2023 paper and the pipeline code: FSL 6.0.3, FIRST on defaced images, FreeSurfer 7.1.0 in phase A. Gate 2 must hold in each phase (2b) | FreeSurfer's version in phase B, and the image FreeSurfer was given |
| Found during the revision: on Siemens scanners PIE and the authors' FSL tools do not read the same image | Reported by vendor group | Only uncorrected images are shared |
| Healthy adults aged 19 to 50 | The outcome is worded for that scope; the spread is reported for under 30 and for 30 or more | No older adult or patient in the dataset |

**The ventricles, in two steps.** The first revision of 17 December required them in gate 1b. The user then asked
whether the stricter test was being set up to fail.

- For the parts measured against FreeSurfer on the same scans it is not: a PIE equal to FreeSurfer passes
  (calibration below).
- The ventricle requirement was the exception. With no reference tool on these scans a miss could not be assigned
  to PIE or to the yardstick, yet it would have decided the whole outcome, as it did on 16 December.

The user chose to give the ventricles a line of their own. Gate 1b's median is now over the six grey structures.
Both steps were taken before the freeze, with no result of PIE on these scans in existence.

## Synthetic calibration (before the freeze)

Every value generated; no ON-Harmony measurement used. The synthetic design copies the real one as counts: 20
participants, two phases, the same scanners and repeats.

**How the fake data are made.** Each tool measures a participant's true volume times (1 + a scanner offset + a
participant-by-scanner term + session noise).

- Reference tools: session noise at 0.6 of the published error; scanner offsets with SD 1.5 %; a
  participant-by-scanner term with SD 0.5 %.
- PIE: its session noise and its scanner offsets are a chosen multiple of the reference's. Both tools see the same
  offsets, as they read the same images.
- These sizes are assumptions. The gates are ratios, so they depend on the multiples, not on the sizes.
- Two scenarios use the sizes published for phase A instead (2.1 % within a scanner, 3.5 % across).
- Three scenarios test the revision: PIE's ventricles alone noisy; FreeSurfer 1.5 times noisier in phase B with
  PIE equal to phase A's FreeSurfer; the same with PIE 35 % worse than phase A's FreeSurfer.

### What the dry runs changed

- **Gate 3 got a sham.** In a first version gate 3 was "after over before". On synthetic sets with no scanner
  offsets at all it still read "reduces". Measured on 20 such sets:
  - a left-out person's spread across scanners after harmonisation was 0.956 of the spread before, and 0.956
    after the sham as well;
  - the SD between people shrank just the same, to 0.948;
  - the scale factors ComBat fitted averaged 1.11 where 1 was true, which pulls every value about 5 % towards the
    covariate model (1/√1.11 = 0.95).

  So on 54 sessions ComBat squeezes a person's six scans together, and squeezes people together equally, scanner
  effect or not. The gate now compares with a sham that has the same squeeze and no knowledge of the scanners.
  This is a property of small samples, on synthetic data; PIE's earlier tests fitted hundreds of scans per batch.

### The revised design on 200 synthetic sets per scenario

Counts out of 200 sets; bootstrap of 300 draws per set. The earlier calibrations are in the repository history:
the first draft's at `c9e9210` (16 scenarios), the first revision's at `ae30d9d` (ventricles inside gate 1b).

| Scenario (PIE against the reference tools) | 1a | 1b | Gate 1 | 2a | 2b | Gate 2 | Validated | Ventricles within the published error | Gate 3: reduces / no reduction / increases | Median ratio: 1a, 1b, 2, 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| as expected (PIE 0.8 of the reference) | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 / 0 / 0 | 0.80, 0.48, 0.81, 0.94 |
| equal to the reference | 198 | 200 | 198 | 200 | 200 | 200 | 198 | 200 | 200 / 0 / 0 | 1.00, 0.60, 1.00, 0.93 |
| PIE better (0.6) | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 199 / 1 / 0 | 0.60, 0.36, 0.62, 0.96 |
| session noise x 1.25 | 8 | 200 | 8 | 87 | 160 | 82 | 5 | 198 | 199 / 1 / 0 | 1.25, 0.75, 1.18, 0.95 |
| session noise x 1.67 (at the published error) | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 21 | 180 / 20 / 0 | 1.67, 0.99, 1.51, 0.97 |
| session noise x 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 144 / 56 / 0 | 2.00, 1.19, 1.78, 0.98 |
| scanner offsets x 1.25 | 198 | 200 | 198 | 199 | 200 | 199 | 197 | 200 | 200 / 0 / 0 | 1.00, 0.60, 1.07, 0.88 |
| scanner offsets x 1.5 | 198 | 200 | 198 | 136 | 183 | 135 | 133 | 200 | 200 / 0 / 0 | 1.00, 0.60, 1.15, 0.82 |
| scanner offsets x 2 | 198 | 200 | 198 | 0 | 13 | 0 | 0 | 200 | 200 / 0 / 0 | 1.00, 0.60, 1.31, 0.71 |
| noise and offsets x 1.25 | 8 | 199 | 8 | 6 | 61 | 6 | 0 | 198 | 200 / 0 / 0 | 1.25, 0.75, 1.25, 0.91 |
| noise and offsets x 1.5 | 0 | 94 | 0 | 0 | 0 | 0 | 0 | 109 | 200 / 0 / 0 | 1.50, 0.90, 1.49, 0.90 |
| no scanner offsets | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 3 / 187 / 10 | 0.80, 0.48, 0.81, 1.00 |
| small scanner offsets (0.5 %) | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 22 / 177 / 1 | 0.80, 0.48, 0.81, 1.00 |
| large scanner offsets (3 %) | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 / 0 / 0 | 0.80, 0.48, 0.80, 0.75 |
| offsets differ by person (no common offset) | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 4 / 190 / 6 | 0.80, 0.48, 0.89, 1.00 |
| eight sessions lost | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 197 / 3 / 0 | 0.80, 0.48, 0.81, 0.95 |
| lateral ventricles alone noisy (PIE 1.2 of the published error there) | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 0 | 200 / 0 / 0 | 0.80, 0.48, 0.81, 0.95 |
| phase B's FreeSurfer 1.5 x noisier; PIE equal to phase A's | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 / 0 / 0 | 0.77, 0.60, 0.79, 0.93 |
| phase B's FreeSurfer 1.5 x noisier; PIE 1.35 x phase A's | 188 | 184 | 173 | 200 | 8 | 8 | 6 | 189 | 200 / 0 / 0 | 1.04, 0.81, 1.06, 0.91 |
| sizes as published for phase A (2.1 % within, 3.5 % across); PIE equal | 199 | 200 | 199 | 200 | 200 | 200 | 199 | 200 | 200 / 0 / 0 | 1.00, 0.48, 1.00, 0.69 |
| sizes as published for phase A; PIE 25 % worse | 8 | 200 | 8 | 8 | 64 | 8 | 0 | 200 | 200 / 0 / 0 | 1.25, 0.60, 1.24, 0.66 |

What it shows:

- **Nothing wrong.** PIE at 0.6 or 0.8 of the reference: validated in 200 of 200 sets. Equal to the reference: 198
  of 200 (199 at the published sizes).
- **25 % worse than the reference in both noise and scanner offsets:** validated in 0 of 200, at either set of
  sizes. The first draft validated 7 of 200.
- **Noisier sessions alone.** 25 % noisier than FreeSurfer: validated in 5 of 200. In the first draft gate 1 held in
  all 200 and 86 were validated.
- **More scanner-dependent alone.** Offsets 25 % larger: validated in 197 of 200. 50 % larger (the spread across
  scanners is then 15 % larger): 133. Twice: 0. A margin of 1.25 does not see an excess of 15 %.
- **Another FreeSurfer in phase B.** With phase B's FreeSurfer 1.5 times noisier and PIE 35 % worse than phase A's,
  the pooled comparisons are fooled: 2a holds in 200 of 200 and 1a in 188. Part 2b catches it (holds in 8), and 6
  of 200 are validated. With PIE equal to phase A's FreeSurfer: validated in 200.
- **The ventricles' line follows the ventricles.** With PIE's error there at 0.6 of the published one or less, it
  reads "within" in 200 of 200. At 0.75: 198. At 0.9: 109. At 1.2: 0.
- **That line is a little generous at the boundary.** With PIE's error exactly at the published one it reads
  "within" in 21 of 200 (10 %, where 2.5 % is nominal). With nine participants the interval of a single structure
  is somewhat too narrow. Read a "within" whose interval ends close to 1 with that in mind.
- **The ventricles no longer decide.** Ventricles alone at 1.2 times the published error: validated in 200 of 200,
  with the line reading "not within" in all 200. In the first revision that scenario was validated in 0.
- **1b at the benchmark.** PIE's error equal to the published one: holds in 7 of 200.
- **Gate 3** reads "reduces" in 197 to 200 of 200 when PIE's scanner offsets are 0.9 % or more and its sessions no
  more than 25 % noisier than the reference's; in 180 and 144 with sessions 1.67 and 2 times noisier; in 22 at
  offsets of 0.4 %. With no common offset it reads "reduces" in 3 and 4 of 200 and "increases" in 10 and 6. That
  is up to 5 % of sets where 2.5 % is nominal: a lone "increases" is weak evidence.
- **Lost sessions.** Eight of 165 unusable: no change.

What the revision costs: with PIE exactly equal to the reference, 1 or 2 sets in 200 fail, on 1a. What it leaves
open: 1a alone can still be fooled by a noisier FreeSurfer in phase B (188 of 200 above).

### What the calibration does not show

- It assumes the two tools see the same scanner offsets up to a multiple. Real tools can differ scanner by scanner.
- It assumes noise of the same size on every scanner.
- It says nothing about defacing or pre-processing differences between PIE and the authors' pipeline.
- In the fake data the tools err independently from session to session. On real scans they share part of the error
  (the same motion, the same positioning), which should make the ratios steadier than here. Not tested.

## Where it runs

On the ARM64 machine (Windows 11, WSL2 Ubuntu 24.04, `~/PIE/venv_imaging`). FastSurfer's segmentation and the eTIV
step were cleared on this machine against the laptop by the pre-registered platform checks of 12 and 13 December.
Processing 165 scans takes about two hours on the GPU. Running it there is part of this plan, not a deviation.

## Deviations policy

Any change after the freeze is written here, dated, **before** it is acted on, with the reason. A change made after
a result has been seen is marked as such and the affected result is reported as exploratory.

## Analysis code

- `scripts/analyse_travelling_onharmony.py`: the loaders, the three analyses, the gates and the outcome. It refuses
  to write a second real result.
  - `--data <data> --work <work> --out <dir>`: the analysis, once;
  - `--synthetic --out <dir>`: a dry run of the whole script, loaders included, on generated files;
  - `--calibrate N --out <dir>`: the synthetic scenarios.
- `tests/test_analyse_travelling_onharmony.py`: 15 tests on generated tables.
- It imports, unchanged, the frozen `analyse_t1_change_pervisit.py` (structures, published error) and
  `analyse_harmonisation_ppmi.py` (the 91 volumes, the covariates), and `pie/imaging/harmonize.py`.

sha256 at the freeze: in the run log.

## Run log

Newest first.

### 2026-12-17: run once. VALIDATED, in its scope

Run once on the ARM64 machine, as planned. No deviation from the frozen processing or analysis.

| Gate | Result | Numbers |
|---|---|---|
| 1a. Sessions, against FreeSurfer | **holds** | Median ratio over the six grey structures 0.55 [0.45, 0.61] (bar: interval ending at or below 1.25). Phase A 0.51, phase B 0.58 |
| 1b. Sessions, against the published error | **holds** | Median over the six grey structures 0.35 [0.27, 0.40]; hippocampus 0.38 [0.31, 0.44] (bar: interval ending at or below 1) |
| 2a. Scanners, pooled | **holds** | Median ratio 0.66 [0.61, 0.74] (bar: interval ending at or below 1.25) |
| 2b. Scanners, each phase | **holds** | Phase A 0.80, phase B 0.59 (bar: 1.25 in each) |
| 3. Harmonisation | **reduces** | Spread after ComBat over spread after the sham, median over seven structures: 0.87 [0.82, 0.94] |
| Lateral ventricles (a line of their own) | **within the published error** | 0.79 [0.65, 0.91] of 2.35 % |

By the rules fixed in advance, gates 1 and 2 holding means **validated, in this scope:** in healthy adults aged
19 to 50 on eight 3 T scanners, PIE's volumes of six grey structures are as stable from session to session as
FreeSurfer's on the same sessions and within the published error, and no more scanner-dependent than FreeSurfer
on the same scans.

#### How it ran

- 17 December 2026 local time, ARM64 machine, WSL2 Ubuntu 24.04, clean clone at `bc96573`, the freeze commit. The
  11 hashes of the freeze entry were checked in that clone before the processing and again before the analysis:
  equal both times.
- **Processing:** one pass of the two commands under [Processing](#processing-fixed), as one user unit capped at
  10 GB. Started 07:14 UTC; segmentation ended 08:42 UTC with return code 0; the eTIV step ended 09:04 UTC with
  return code 0. 6,200 seconds, and the machine's uptime advanced by the same: no standby. No warning or error
  line in the log. FastSurfer 2.6.0-dev0 on the GPU (the checkout cleared by the platform check of 12 December);
  FreeSurfer 7.4.1 for the eTIV step.
- **One check added between processing and analysis.** It read the `session` column of the authors' table, and no
  other column, against the image names: 165 of 165 keys meet. No measurement was read.
- **Analysis:** one invocation of
  `scripts/analyse_travelling_onharmony.py --data <data> --work <work> --out <result>`. Exit code 0; 4 seconds;
  no message besides the result.
- Result file `travelling_result.json`, sha256
  `dd3e092debd1d7b7473a694035a6e0b9853dc3d9100c9f9dc6e5930f14ec03ca`. Set read-only.

#### Flow

Every session of the dataset is usable.

| Step | Count |
|---|---|
| T1 images in the dataset | 165 (20 participants) |
| Without age, sex or phase; session labels not read | 0; 0 |
| Indexed by PIE | 165 |
| Segmented | 165 (lines in `failures.csv`: 0) |
| Pass PIE's T1 QC | 165 |
| With an eTIV | 165 |
| All 15 volumes above 0 | 165 |
| **Usable** | **165**: 120 first sessions, 45 repeats |
| Usable per scanner | NOT1ACH 25, NOT2ING 25, NOT3GEM 10, NOT4GEP 15, OXF1PRI 30, OXF2PRI 30, OXF3TRI 15, OXF4GEP 15 |
| With a row in the authors' table; all FreeSurfer volumes; all FIRST volumes | 165; 165; 165 |
| Flagged by the robust-z screen (reported; not a criterion of this test) | 3 |

#### Gate 1: sessions on one scanner (holds)

9 participants, 54 sessions, 45 degrees of freedom. Sessions per scanner: NOT1ACH 6, NOT2ING 6, NOT4GEP 6,
OXF1PRI 12, OXF2PRI 12, OXF3TRI 6, OXF4GEP 6. Left and right averaged.

**1a, and FIRST beside it.** SD of one session, % of the volume.

| Structure | PIE: SD of one session, % | 95 % CI | FreeSurfer, % | PIE ÷ FreeSurfer | 95 % CI | FIRST, % | PIE ÷ FIRST | 95 % CI |
|---|---|---|---|---|---|---|---|---|
| Putamen | 1.13 | [0.66, 1.60] | 1.86 | 0.61 | [0.45, 0.72] | 1.60 | 0.71 | [0.45, 0.86] |
| Caudate | 0.83 | [0.71, 0.95] | 2.24 | 0.37 | [0.25, 0.58] | 1.79 | 0.47 | [0.36, 0.73] |
| Thalamus | 1.43 | [0.99, 1.87] | 2.66 | 0.54 | [0.39, 0.66] | 1.25 | 1.14 | [0.93, 1.29] |
| Pallidum | 1.87 | [1.23, 2.46] | 3.92 | 0.48 | [0.39, 0.61] | 3.03 | 0.62 | [0.47, 0.89] |
| Hippocampus | 1.09 | [0.89, 1.27] | 1.94 | 0.56 | [0.46, 0.69] | 4.33 | 0.25 | [0.17, 0.47] |
| Amygdala | 2.50 | [1.85, 3.17] | 4.15 | 0.60 | [0.45, 0.75] | 11.71 | 0.21 | [0.15, 0.37] |
| Lateral ventricle | 1.64 | [1.35, 1.90] | — | — | — | — | — | — |
| Brainstem | 0.48 | [0.38, 0.56] | 1.55 | 0.31 | [0.19, 0.64] | 2.24 | 0.21 | [0.15, 0.39] |

| Median over the six grey structures | Ratio | 95 % CI | Phase A (4 participants) | Phase B (5) | Leaving one participant out |
|---|---|---|---|---|---|
| PIE ÷ FreeSurfer (**gate 1a**) | **0.55** | **[0.45, 0.61]** | 0.51 [0.38, 0.73] | 0.58 [0.47, 0.63] | 0.51 to 0.58 |
| PIE ÷ FIRST (no gate) | 0.54 | [0.46, 0.64] | 0.61 [0.42, 0.73] | 0.54 [0.49, 0.65] | 0.51 to 0.59 |

**1b.** Mean absolute difference between two sessions, % of the volume.

| Structure | PIE: error between two sessions, % | 95 % CI | Published (Jovicich 2013), % | Ratio | 95 % CI | Published, young adults (Jovicich 2009), % | Ratio |
|---|---|---|---|---|---|---|---|
| Putamen | 1.27 | [0.75, 1.81] | 4.61 | 0.28 | [0.16, 0.39] | 1.95 | 0.65 |
| Caudate | 0.94 | [0.80, 1.07] | 2.57 | 0.37 | [0.31, 0.42] | 0.89 | 1.06 |
| Thalamus | 1.61 | [1.12, 2.12] | 4.97 | 0.32 | [0.23, 0.43] | 1.86 | 0.87 |
| Pallidum | 2.11 | [1.39, 2.78] | 7.44 | 0.28 | [0.19, 0.37] | 2.52 | 0.84 |
| Hippocampus | 1.23 | [1.01, 1.43] | 3.26 | 0.38 | [0.31, 0.44] | 1.80 | 0.68 |
| Amygdala | 2.83 | [2.08, 3.58] | 7.03 | 0.40 | [0.30, 0.51] | 7.12 | 0.40 |
| Lateral ventricle | 1.85 | [1.53, 2.14] | 2.35 | 0.79 | [0.65, 0.91] | 1.48 | 1.25 |

| Ratio to the published error (Jovicich 2013) | Value | 95 % CI | Leaving one participant out |
|---|---|---|---|
| Median over the six grey structures (**gate 1b**) | **0.35** | **[0.27, 0.40]** | 0.30 to 0.35 |
| Hippocampus (**gate 1b**) | **0.38** | **[0.31, 0.44]** | 0.35 to 0.39 |
| Median over all seven structures (the measure of 16 December; no gate) | 0.37 | [0.29, 0.41] | 0.34 to 0.38 |

#### The lateral ventricles (within the published error)

- SD of one session 1.64 % [1.35, 1.90]; error between two sessions 1.85 % [1.53, 2.14].
- Ratio to the published 2.35 %: **0.79 [0.65, 0.91]**. Leaving one participant out: 0.71 to 0.81.
- Next to PPMI (16 December): 3.02 % between visits, 0.80 % on the same day.
- Against the young-adult figure (1.48 %; five people at 1.5 T, sessions within a week): 1.25.
- The interval ends at 0.91. The calibration found this line somewhat generous close to 1: with a true ratio
  of exactly 1 it read "within" in 21 of 200 sets, and with a true ratio of 0.9 in 109 of 200.

#### Gate 2: across scanners (holds)

20 participants, 120 first sessions, 100 degrees of freedom. SD of one session across a participant's six scanners, % of
the volume. Left and right averaged.

| Structure | PIE: SD of one session, % | 95 % CI | FreeSurfer, % | PIE ÷ FreeSurfer | 95 % CI | FIRST, % | PIE ÷ FIRST | 95 % CI |
|---|---|---|---|---|---|---|---|---|
| Putamen | 1.85 | [1.63, 2.06] | 3.87 | 0.48 | [0.33, 0.75] | 2.83 | 0.65 | [0.55, 0.77] |
| Caudate | 2.30 | [2.08, 2.52] | 3.90 | 0.59 | [0.54, 0.63] | 4.58 | 0.50 | [0.35, 0.86] |
| Thalamus | 2.11 | [1.81, 2.38] | 4.08 | 0.52 | [0.44, 0.61] | 1.59 | 1.33 | [1.11, 1.58] |
| Pallidum | 3.61 | [3.34, 3.84] | 4.91 | 0.73 | [0.67, 0.83] | 3.85 | 0.94 | [0.73, 1.24] |
| Hippocampus | 2.75 | [2.49, 3.01] | 2.85 | 0.96 | [0.88, 1.07] | 5.96 | 0.46 | [0.31, 0.78] |
| Amygdala | 3.94 | [3.39, 4.47] | 5.25 | 0.75 | [0.64, 0.87] | 14.56 | 0.27 | [0.21, 0.35] |
| Lateral ventricle | 3.10 | [2.28, 3.91] | — | — | — | — | — | — |
| Brainstem | 1.55 | [1.37, 1.70] | 1.71 | 0.91 | [0.70, 1.18] | 3.31 | 0.47 | [0.35, 0.64] |

| Median over the six grey structures | Ratio | 95 % CI | Phase A (10 participants) | Phase B (10) | Leaving one participant out |
|---|---|---|---|---|---|
| PIE ÷ FreeSurfer (**gate 2a pooled, 2b by phase**) | **0.66** | **[0.61, 0.74]** | **0.80** [0.69, 0.87] | **0.59** [0.52, 0.66] | 0.65 to 0.70 |
| PIE ÷ FIRST (no gate) | 0.58 | [0.49, 0.77] | 0.84 [0.73, 1.07] | 0.47 [0.40, 0.61] | 0.56 to 0.65 |

**By vendor group** (six grey structures; a participant's scanners of that group only):

| Scanners | Participants | Sessions | PIE: median SD, % | FreeSurfer: median SD, % | Median ratio | 95 % CI |
|---|---|---|---|---|---|---|
| Philips and GE | 20 | 70 | 2.85 | 4.84 | 0.68 | [0.61, 0.79] |
| Siemens | 20 | 50 | 1.27 | 2.38 | 0.54 | [0.48, 0.61] |

**By age** (PIE's SD across scanners, %):

| Age | Participants | Putamen | Caudate | Thalamus | Pallidum | Hippocampus | Amygdala | Lateral ventricle | Brainstem | Median of seven |
|---|---|---|---|---|---|---|---|---|---|---|
| Under 30 | 12 | 1.68 | 2.12 | 1.93 | 3.66 | 2.76 | 3.54 | 3.24 | 1.44 | 2.76 |
| 30 or over | 8 | 2.07 | 2.55 | 2.34 | 3.53 | 2.73 | 4.46 | 2.86 | 1.70 | 2.73 |

#### Every measure: SD of one session and 95 % minimal detectable change

| Measure | Within a scanner: SD, % | MDC95, % | Across scanners: SD, % | MDC95, % |
|---|---|---|---|---|
| `vol_Left_Putamen` | 1.13 | 3.13 | 2.00 | 5.54 |
| `vol_Right_Putamen` | 1.13 | 3.13 | 1.69 | 4.69 |
| `vol_Left_Caudate` | 0.80 | 2.21 | 2.24 | 6.21 |
| `vol_Right_Caudate` | 0.87 | 2.42 | 2.37 | 6.56 |
| `vol_Left_Thalamus` | 1.68 | 4.66 | 1.84 | 5.10 |
| `vol_Right_Thalamus` | 1.18 | 3.27 | 2.39 | 6.62 |
| `vol_Left_Pallidum` | 1.86 | 5.16 | 3.99 | 11.07 |
| `vol_Right_Pallidum` | 1.88 | 5.20 | 3.22 | 8.92 |
| `vol_Left_Hippocampus` | 1.05 | 2.90 | 2.50 | 6.92 |
| `vol_Right_Hippocampus` | 1.14 | 3.15 | 3.00 | 8.30 |
| `vol_Left_Amygdala` | 2.56 | 7.09 | 4.09 | 11.35 |
| `vol_Right_Amygdala` | 2.45 | 6.79 | 3.78 | 10.48 |
| `vol_Left_Lateral_Ventricle` | 1.60 | 4.43 | 3.21 | 8.89 |
| `vol_Right_Lateral_Ventricle` | 1.67 | 4.64 | 2.99 | 8.28 |
| `vol_Brain_Stem` | 0.48 | 1.33 | 1.55 | 4.28 |
| `eTIV` | 0.93 | 2.57 | 5.51 | 15.28 |

#### Gate 3: harmonisation (reduces)

20 participants, 120 sessions; 20 fits and 200 sham fits; 91 volumes harmonised, none left out; no covariate dropped
in any fit. SD of one session across the left-out participant's six scanners, % of the volume.

| Structure | Before, % | After ComBat, % | After the sham, % | ComBat ÷ sham | 95 % CI | ComBat ÷ before | Sham ÷ before | SD between people, after ÷ before |
|---|---|---|---|---|---|---|---|---|
| Putamen | 1.85 | 2.47 | 2.63 | 0.94 | [0.83, 1.03] | 1.34 | 1.42 | 0.99 |
| Caudate | 2.30 | 2.17 | 2.70 | 0.80 | [0.67, 0.94] | 0.94 | 1.17 | 0.99 |
| Thalamus | 2.11 | 2.55 | 2.52 | 1.01 | [0.92, 1.09] | 1.21 | 1.19 | 0.99 |
| Pallidum | 3.61 | 2.95 | 3.84 | 0.77 | [0.72, 0.81] | 0.82 | 1.06 | 0.99 |
| Hippocampus | 2.75 | 2.09 | 2.82 | 0.74 | [0.66, 0.82] | 0.76 | 1.03 | 0.99 |
| Amygdala | 3.94 | 3.60 | 4.11 | 0.87 | [0.83, 0.94] | 0.91 | 1.05 | 0.98 |
| Lateral ventricle | 3.10 | 6.81 | 5.69 | 1.20 | [0.92, 1.50] | 2.20 | 1.84 | 0.98 |
| Brainstem | 1.55 | 2.46 | 2.23 | 1.10 | [0.91, 1.26] | 1.59 | 1.45 | 0.99 |

| Median over the seven structures | Value | 95 % CI |
|---|---|---|
| ComBat ÷ sham (**gate 3**) | **0.87** | **[0.82, 0.94]** |
| ComBat ÷ before | 0.94 | — |
| Sham ÷ before | 1.17 | — |

#### Agreement between scanners, offsets, pairs (reported)

**ICC across the six scanners of a phase** (absolute agreement, single scan):

| Structure | PIE | FreeSurfer |
|---|---|---|
| Putamen | 0.984 | 0.947 |
| Caudate | 0.966 | 0.899 |
| Thalamus | 0.955 | 0.864 |
| Pallidum | 0.903 | 0.839 |
| Hippocampus | 0.879 | 0.872 |
| Amygdala | 0.862 | 0.782 |
| Lateral ventricle | 0.992 | — |
| Brainstem | 0.987 | 0.985 |

**Each scanner's mean offset from a participant's own mean,** % of the volume, mean ± standard error. PIE:

| Scanner | Participants | Putamen | Caudate | Thalamus | Pallidum | Hippocampus | Amygdala | Lateral ventricle | Brainstem |
|---|---|---|---|---|---|---|---|---|---|
| NOT1ACH | 20 | +1.1 ± 0.2 | +0.5 ± 0.2 | −0.6 ± 0.2 | +1.0 ± 0.3 | +0.1 ± 0.3 | +0.5 ± 0.7 | +1.0 ± 0.7 | +0.2 ± 0.2 |
| NOT2ING | 20 | −1.6 ± 0.2 | −1.4 ± 0.2 | −1.6 ± 0.3 | +0.9 ± 0.4 | −0.1 ± 0.2 | +0.4 ± 0.5 | +0.3 ± 0.7 | 0.0 ± 0.2 |
| NOT3GEM | 10 | +2.3 ± 0.4 | +5.0 ± 0.4 | −1.5 ± 0.7 | −7.4 ± 0.5 | −6.3 ± 0.6 | −7.4 ± 1.0 | +2.8 ± 0.9 | −3.0 ± 0.4 |
| NOT4GEP | 10 | −1.1 ± 0.3 | −1.4 ± 0.4 | +0.1 ± 0.4 | −3.0 ± 0.5 | −1.7 ± 0.2 | −1.9 ± 0.5 | −0.7 ± 0.7 | −0.4 ± 0.2 |
| OXF1PRI | 20 | −0.1 ± 0.1 | −0.6 ± 0.1 | +0.8 ± 0.3 | +1.6 ± 0.3 | +1.6 ± 0.3 | +1.5 ± 0.5 | −1.6 ± 0.5 | +0.3 ± 0.2 |
| OXF2PRI | 20 | +0.5 ± 0.2 | −0.1 ± 0.3 | +1.2 ± 0.2 | +0.5 ± 0.2 | +1.9 ± 0.3 | +1.7 ± 0.4 | −0.5 ± 0.4 | +1.2 ± 0.2 |
| OXF3TRI | 10 | −0.7 ± 0.2 | −1.0 ± 0.3 | −0.4 ± 0.3 | +1.4 ± 0.5 | +0.9 ± 0.3 | +1.4 ± 0.5 | +0.2 ± 0.7 | −1.1 ± 0.2 |
| OXF4GEP | 10 | −0.4 ± 0.2 | +0.8 ± 0.2 | +2.3 ± 0.3 | +0.9 ± 0.3 | 0.0 ± 0.3 | −0.3 ± 0.7 | −0.7 ± 0.8 | +1.0 ± 0.2 |

FreeSurfer (the authors' volumes):

| Scanner | Participants | Putamen | Caudate | Thalamus | Pallidum | Hippocampus | Amygdala | Brainstem |
|---|---|---|---|---|---|---|---|---|
| NOT1ACH | 20 | +0.3 ± 0.9 | +0.5 ± 0.5 | +0.1 ± 0.7 | +2.6 ± 0.7 | +0.5 ± 0.3 | +1.7 ± 1.1 | +0.8 ± 0.4 |
| NOT2ING | 20 | −2.4 ± 0.7 | −1.8 ± 0.6 | +0.8 ± 0.9 | +0.5 ± 0.7 | −0.8 ± 0.3 | +1.2 ± 0.9 | −0.8 ± 0.3 |
| NOT3GEM | 10 | +2.1 ± 0.3 | +8.5 ± 0.6 | −0.1 ± 0.7 | −5.4 ± 1.1 | −4.3 ± 1.0 | −5.1 ± 1.0 | −0.6 ± 0.4 |
| NOT4GEP | 10 | 0.0 ± 0.8 | −2.5 ± 0.6 | −2.2 ± 0.9 | −1.6 ± 0.4 | +0.6 ± 0.5 | +2.5 ± 1.2 | −1.3 ± 0.3 |
| OXF1PRI | 20 | +0.7 ± 0.3 | −0.1 ± 0.4 | +0.2 ± 0.5 | −0.2 ± 0.6 | +0.9 ± 0.3 | −1.5 ± 0.6 | +0.8 ± 0.3 |
| OXF2PRI | 20 | +1.0 ± 0.5 | 0.0 ± 0.4 | +0.1 ± 0.5 | −1.3 ± 0.6 | +0.6 ± 0.4 | −0.7 ± 0.6 | +0.6 ± 0.3 |
| OXF3TRI | 10 | −0.5 ± 0.3 | −1.6 ± 0.3 | −0.6 ± 0.6 | +1.1 ± 0.8 | +0.7 ± 0.5 | +0.8 ± 0.8 | −1.0 ± 0.6 |
| OXF4GEP | 10 | −0.9 ± 1.7 | −1.6 ± 0.8 | +0.7 ± 1.1 | +2.7 ± 1.0 | +0.7 ± 0.5 | +0.6 ± 1.0 | +0.3 ± 0.4 |

**Mean absolute difference between two scanners,** % of the volume:

| Tool | Two scanners of | Pairs | Putamen | Caudate | Thalamus | Pallidum | Hippocampus | Amygdala | Lateral ventricle | Brainstem |
|---|---|---|---|---|---|---|---|---|---|---|
| PIE | one vendor | 70 | 1.65 | 1.51 | 1.78 | 2.20 | 1.40 | 2.88 | 2.11 | 1.39 |
| PIE | two vendors | 230 | 2.15 | 2.62 | 2.53 | 4.53 | 3.31 | 4.63 | 3.50 | 1.76 |
| FreeSurfer | one vendor | 70 | 2.65 | 2.41 | 3.50 | 4.17 | 1.97 | 4.74 | — | 1.91 |
| FreeSurfer | two vendors | 230 | 3.90 | 4.64 | 4.80 | 5.73 | 3.36 | 6.17 | — | 1.84 |

**Spread across scanners over spread within a scanner:**

| Structure | PIE | FreeSurfer |
|---|---|---|
| Putamen | 1.64 | 2.07 |
| Caudate | 2.76 | 1.74 |
| Thalamus | 1.48 | 1.53 |
| Pallidum | 1.93 | 1.26 |
| Hippocampus | 2.51 | 1.47 |
| Amygdala | 1.57 | 1.26 |
| Lateral ventricle | 1.89 | — |
| Brainstem | 3.22 | 1.10 |

#### Reading, by the fixed rules

- **Gates 1 and 2 hold: validated, in this scope.** In healthy adults aged 19 to 50 on eight 3 T scanners, PIE's
  volumes of six grey structures are as stable from session to session as FreeSurfer's on the same sessions and
  within the published error, and no more scanner-dependent than FreeSurfer on the same scans.
- **Gate 3: reduces.** ComBat brings a held-out person's scans closer together than a sham fit does.
- **Lateral ventricles: within the published error.** In healthy young adults PIE's ventricle volumes are as
  stable as published for FreeSurfer. The excess in PPMI (1.28) would then point to change in the patients more
  than to the tool.
- Neither conditional first-line statement applies. The ratio of gate 1a in phase A is 0.51, not above 1.25. The
  interval of the median ratio to FIRST does not lie above 1.25, within a scanner or across scanners.
- The outcome says nothing of adults over 50 or of patients. The test is not run again.

#### What the reported numbers add

These come from the numbers listed under [Reported regardless](#reported-regardless). No further analysis was run.

- **Harmonisation gains less than its reading suggests.**
  - Against the sham the spread is 0.87 [0.82, 0.94]. Against the volumes before harmonisation it is 0.94 at the
    median.
  - It is smaller than before for the hippocampus (0.76), pallidum (0.82), amygdala (0.91) and caudate (0.94).
  - It is larger than before for the thalamus (1.21), putamen (1.34), brainstem (1.59) and lateral ventricles
    (2.20).
  - The sham alone raises the spread, to 1.17 at the median and 1.84 for the ventricles: a fit on 54 scans adds
    scatter of its own. On the synthetic sets the sham had lowered it slightly (0.956). Not examined further.
  - So the result does not support fitting ComBat on a sample of this size and applying it to new people.
- **eTIV depends on the scanner.** Its SD across scanners is 5.51 % (MDC95 15.3 %), against 0.93 % between
  sessions on one scanner. The authors' table has no eTIV to compare with. It matters wherever volumes are divided by eTIV or
  adjusted for it across scanners. Looked into afterwards: see the exploratory section below.
- **One scanner stands apart.** On NOT3GEM (phase A only) PIE's mean offsets are +5.0 % for the caudate,
  −7.4 % pallidum, −6.3 % hippocampus and −7.4 % amygdala. FreeSurfer's go the same way (+8.5, −5.4, −4.3,
  −5.1 %). On the other seven scanners PIE's offsets stay within 3.0 %.
- **The thalamus against FIRST.** Across scanners FIRST's thalamus is steadier than PIE's: PIE's spread is
  1.33 [1.11, 1.58] of FIRST's. Between sessions the two are not told apart (1.14 [0.93, 1.29]). For the other
  five grey structures the ratio to FIRST is 0.21 to 0.94.
- **The hippocampus across scanners.** PIE is as scanner-dependent as FreeSurfer there (0.96 [0.88, 1.07]). Its
  advantage for the hippocampus is between sessions (0.56).
- **The scanner outweighs session noise.** For the seven structures PIE's spread across scanners is 1.5 to 2.8
  times its spread within a scanner (3.2 for the brainstem). Between two visits a change of scanner outweighs
  session noise.
- **The Siemens handicap did not show against FreeSurfer.** On the Siemens scanners, where PIE read images
  without gradient distortion correction, its median ratio to FreeSurfer is 0.54; among Philips and GE 0.68.
  Which images FreeSurfer read is not stated by the authors.
- **Young-adult figures.** PIE's error is below the young-adult published error for five of seven structures and
  above it for the caudate (1.06) and the lateral ventricles (1.25).

#### After the result (exploratory): where eTIV's spread across scanners comes from

**Not pre-registered.** Looked at on 17 December after the result, at the user's request, on the scans already
processed. Thresholds were chosen after seeing the numbers. Nothing here changes the reading above.

**The scans agree on head size; eTIV does not.** SD of one session, % (first sessions across a participant's six
scanners; repeat sessions within a scanner; SD between the 20 participants; ICC across the six scanners of a
phase):

| Measure | Across scanners | Within a scanner | Between people | ICC across scanners |
|---|---|---|---|---|
| eTIV (PIE: FreeSurfer's talairach registration, default atlas) | 5.51 | 0.93 | 10.5 | 0.79 |
| Head size in the authors' table (1 ÷ SIENAX scaling) | 1.91 | 0.52 | 11.0 | 0.96 |
| Brain mask volume (PIE, `MaskVol`) | 1.18 | 0.24 | 10.9 | 0.99 |
| Brain volume (PIE, `BrainSegVol`) | 1.28 | 0.46 | 10.5 | 0.98 |
| Brain volume in the authors' table (SIENAX, not normalised) | 1.24 | 0.50 | 10.1 | 0.99 |

A session's deviation in eTIV does not go with its deviation in brain mask volume (r 0.10) or in the authors'
head size (r 0.07). So the differences are not differences in the images' scale.

**Four scans carry most of it.** Deviation of a session's eTIV from the participant's own median over six
scanners, 120 first sessions:

- The median is 0.86 %. 25 sessions are over 3 %, 10 over 5 % and 4 over 10 %. Those four are off by 23 to 31 %.
- Three of the four are on NOT1ACH and one on NOT2ING, the two Philips scanners.
- FreeSurfer's failure check (`talairach_afd`) passed all four. Its p is 0.73 at the median in the ten
  sessions over 5 % and 0.74 in the others.
- Without the four the SD across scanners is 2.35 %; without the ten over 5 %, 1.96 %.
- Between the scanners of one vendor: Siemens 0.52 % (three scanners), GE 1.06 % (two, phase B), Philips
  7.28 % (two).
- On NOT1ACH the four sessions over 5 % are all among the 14 scanned with software 5.6.1; none is among the 6
  scanned with 5.3.0. An association in 20 sessions, not a cause.
- NOT3GEM differs in another way: 8 of its 10 sessions are over 3 %, none over 10 %. That is an offset, not a
  failure.
- It is not a fixed offset per scanner overall: a factor per scanner learned from the other participants of the
  phase leaves the SD at 5.73 % (5.51 % before).

| Scanner | Vendor, model | First sessions | Median absolute deviation, % | Over 5 % | Over 10 % | Mean deviation, % | 3 T atlas: mean deviation, % | 3 T atlas: over 5 % |
|---|---|---|---|---|---|---|---|---|
| NOT1ACH | Philips, Achieva | 20 | 2.00 | 4 | 3 | −2.4 | +4.1 | 5 |
| NOT2ING | Philips, Ingenia | 20 | 0.52 | 2 | 1 | −1.0 | +3.6 | 6 |
| NOT3GEM | GE, DISCOVERY MR750 | 10 | 3.70 | 1 | 0 | −3.8 | −3.7 | 1 |
| NOT4GEP | GE, SIGNA Premier | 10 | 0.25 | 0 | 0 | +0.4 | −0.6 | 0 |
| OXF1PRI | Siemens, Prisma | 20 | 0.45 | 1 | 0 | −0.8 | −2.3 | 3 |
| OXF2PRI | Siemens, Prisma | 20 | 0.66 | 2 | 0 | −1.0 | −2.3 | 3 |
| OXF3TRI | Siemens, TrioTim | 10 | 0.26 | 0 | 0 | +0.2 | −0.2 | 0 |
| OXF4GEP | GE, SIGNA Premier | 10 | 1.93 | 0 | 0 | +1.7 | +1.1 | 0 |

**FreeSurfer's 3 T atlas is not a remedy.** PIE registers to FreeSurfer's default atlas, as `recon-all` does
without `-3T`. The eTIV step was repeated with `--3T` on copies of three files per scan; the frozen output was
not written to. 165 of 165 registered and passed FreeSurfer's check.

- The four scans come to within 0.4 to 1.8 % of their participant's median.
- Offsets by vendor appear instead: +4.1 and +3.6 % on the Philips scanners, −2.3 % on both Siemens Prisma,
  −3.7 % on NOT3GEM. 18 sessions are over 5 % and 7 over 10 %, none over 20 %.
- SD across scanners 4.30 %, ICC 0.83. Within a scanner 0.24 %, against 0.93 % with the default atlas.
- eTIV is 3.3 % smaller at the median with that atlas. PIE's eTIV was validated against FreeSurfer 7 with the
  default atlas.

**What it does to volumes divided by head size.** Median over the seven structures of the SD of one session, %:

| Volume | Across scanners, all 120 first sessions | Across scanners, without the four | Within a scanner |
|---|---|---|---|
| Volume as it is | 2.66 | 2.71 | 1.19 |
| ÷ eTIV | 6.94 | 3.21 | 1.53 |
| ÷ eTIV from the 3 T atlas | 5.01 | 5.09 | 1.20 |
| ÷ brain mask volume | 2.50 | 2.52 | 1.11 |

- With the four scans in, dividing by eTIV makes volumes 2.6 times as scanner-dependent as leaving them alone.
- With the four set aside it costs little (2.71 to 3.21 %).
- For change within a participant, PIE's longitudinal table gives one head size per person (`tiv_subject_mm3`,
  the median eTIV over their visits), which a single failure among three or more visits does not move. The
  exposure is between people on different scanners: eTIV as a covariate, and as a protected covariate in ComBat.

**A check PIE could run with what it holds.** The log of eTIV over brain mask volume, over the 165 sessions, as
a robust z-score. Beyond 2.5, 3 or 4 robust SDs it flags four first sessions, the same four each time. That is in
healthy young adults. With atrophy the ratio varies more between people, and brain mask volume cannot stand in
for head size in patients. Counted on PPMI the same day, exploratory ([validation.md](validation.md), eTIV under
T1): 2 of 2,053 scans as far off as the four here, 34 beyond 3 robust SDs, not confirmed as failures. Filled for
every PPMI scan that passes QC, eTIV varies 2.4 % across scanners within a person, close to the 2.35 % here
without the four. Not a QC rule.

**Limits.** 20 healthy young adults, defaced images, 3 T. Four scans are few: how often this happens elsewhere
is not known, nor why the default atlas fails on them. Scripts and result files of this look are kept with the
run's work files, outside the repository.

### 2026-12-17: frozen

The user's instruction: "Freeze and run". From here on any change is a deviation, written here before it is acted on.

**Last checks before the freeze.** None touched an ON-Harmony image or measurement.

- **The real folder's shape, from its metadata:** 20 participants, ten per phase, 13 men and 7 women, all ages
  numeric. 165 session labels, all read. Every participant's six first sessions are on their phase's six scanners.
  Nine participants have repeats, each on one scanner with repeats 2 to 6: four in phase A, five in phase B.
- **PIE's two commands on a made-up folder:** four open scans of another dataset (OpenNeuro ds000245) laid out as
  two participants with two sessions each, under made-up labels. Both commands ended with return code 0 in 225
  seconds. The script's loader read the output: 4 images, 4 indexed, 4 segmented, 4 usable, labels and repeats as
  laid out, all 15 volumes, eTIV and all 91 harmonised volumes present. Multi-session folders work.
- The real data folder: 343 files, none writable. No work folder and no result folder existed.

**sha256 at the freeze** (LF, in the clean clone at `4f79bb9`; the freeze commit changes documentation only):

| File | sha256 |
|---|---|
| `scripts/analyse_travelling_onharmony.py` | `b6e7ce6b10ffe430dc1cce6279edea22869e2ee4e71d70c243d35002d5576f21` |
| `tests/test_analyse_travelling_onharmony.py` | `3d70d92221bdb25332bb85875a1e888c8c7b6410516557d8a10608dd772938c9` |
| `scripts/analyse_t1_change_pervisit.py` (imported, frozen 16 Dec) | `2060d6ec91a61f34b3fb4e90b4dff2032226348f215ac015cd1a04565f5ed232` |
| `scripts/analyse_harmonisation_ppmi.py` (imported, frozen 13 Dec) | `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592` |
| `pie/imaging/harmonize.py` | `b67d0bb66da724fdf4b5fffe633b306a15a290c18e4cac8eb0bfeff8bf4f6245` |
| `pie/imaging/manifest.py` | `2fbe5f0485253a983a4ff14d41b82b2f3ef35ab544b93deef7bf79962a09c3cf` |
| `pie/imaging/run.py` | `dbcd47482a576db506e5f2ad7f45e09159f6846bec0d2cd9426b7564423d132b` |
| `pie/imaging/index.py` | `a17cbed50304af986df8f67ccb57747e6362263f96c9aba41e9b8d01373ce18a` |
| `pie/imaging/convert.py` | `8887d21b12d7e7d7028b620658681bbd4366ebf013eb8854761354efd3b99438` |
| `pie/imaging/fastsurfer.py` | `598580d366d517cb0360f36a6420f7d2bf6f66b28f6273976c5288a0bdbbf723` |
| `pie/imaging/features.py` | `8ba9089f997ff72c35c308678b01185833305a1fb0145d5f8e34c9ffd31ed839` |

**How it will run.**

- Processing: the two commands of [Processing](#processing-fixed), from the clean clone, as one capped user unit
  (10 GB), with the environment of the run of 13 December. One pass.
- Analysis: `scripts/analyse_travelling_onharmony.py --data <data> --work <work> --out <result>`, once, after the
  hashes above are checked again in the clean clone.
- Data, work and result folders: `~/pie_validation/20261216_onharmony/{data,work,result}` on the ARM64 machine.

### 2026-12-17: revised before the freeze

- The user asked for the first draft's weak points to be corrected before a freeze.
- Read for it: Warrington 2023, the authors' pipeline code, the sidecars' `ImageType`, the dataset's
  `software_versions.csv`, the names of the FreeSurfer columns filled per phase, and Jovicich 2009 (Table 2). All
  listed under [Disclosure](#disclosure-what-has-already-been-seen).
- Changed: gate 1 gained part 1a and the lateral ventricles; gate 2 gained part 2b; four reported items were added
  (by phase, each participant left out, by vendor group, by age); the outcome carries its scope. See
  [What the revision changed](#what-the-revision-of-17-december-changed).
- 15 tests pass. Calibration re-run on the revised script: 200 sets for each of 21 scenarios (commit `ae30d9d`).
- **Later the same day:** the user asked whether the stricter test was set up to fail, and chose to give the
  lateral ventricles a line of their own. Gate 1b's median is over the six grey structures. 15 tests pass;
  calibration re-run on that script, 200 sets for each of 21 scenarios.
- Not frozen. No image processed.

### 2026-12-16: drafted

- Dataset checked for licence and size; the T1 part downloaded with the user's approval, verified and set
  read-only.
- Script and tests written; 12 tests pass; dry runs and calibration on synthetic data as above (the calibration
  ran on the script as committed with this draft).
- Counts-only checks on the real files: PIE lists 165 sessions; all 165 pair with the authors' table.
- Not frozen. No image processed.

## References

- Fortin J-P, et al. Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*
  2018;167:104–120. doi:10.1016/j.neuroimage.2017.11.024.
- Henschel L, Conjeti S, Estrada S, et al. FastSurfer: a fast and accurate deep learning based neuroimaging
  pipeline. *NeuroImage* 2020;219:117012. doi:10.1016/j.neuroimage.2020.117012.
- Johnson WE, Li C, Rabinovic A. Adjusting batch effects in microarray expression data using empirical Bayes
  methods. *Biostatistics* 2007;8:118–127. doi:10.1093/biostatistics/kxj037.
- Jovicich J, Czanner S, Han X, et al. MRI-derived measurements of human subcortical, ventricular and intracranial
  brain volumes: reliability effects of scan sessions, acquisition sequences, data analyses, scanner upgrade,
  scanner vendors and field strengths. *NeuroImage* 2009;46:177–192. doi:10.1016/j.neuroimage.2009.02.010 (Table 2).
- Jovicich J, Marizzoni M, Sala-Llonch R, et al. Brain morphometry reproducibility in multi-center 3 T MRI studies:
  a comparison of cross-sectional and longitudinal segmentations. *NeuroImage* 2013;83:472–484.
  doi:10.1016/j.neuroimage.2013.05.007 (Table 4).
- Warrington S, et al. A resource for development and comparison of multimodal brain 3 T MRI harmonisation
  approaches. *Imaging Neuroscience* 2023. doi:10.1162/imag_a_00042. Pipeline code:
  github.com/SPMIC-UoN/ON-Harmony_UKBB_pipeline, branch `ONHarmony`.
- Warrington S, Torchi A, Mougin O, et al. A multi-site, multi-modal travelling-heads resource for brain MRI
  harmonisation. *Scientific Data* 2025. doi:10.1038/s41597-025-04822-2. Data: OpenNeuro ds004712.
