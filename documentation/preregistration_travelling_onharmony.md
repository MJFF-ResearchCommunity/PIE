# Pre-registration: PIE's T1 volumes in travelling subjects (ON-Harmony: 20 adults on six 3 T scanners each)

**Status: DRAFT 2026-12-16. Not frozen. Not run.** The images are downloaded and checked. No image of the dataset
has been processed, no volume computed, and no measurement of the authors' table read. What has been seen is listed
under [Disclosure](#disclosure-what-has-already-been-seen).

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

1. Is PIE as stable from session to session as published for FreeSurfer?
2. Are PIE's volumes no more scanner-dependent than FreeSurfer's, on the same scans?
3. Does PIE's harmonisation (ComBat) bring a person's scans from different scanners closer together?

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
- **Images:** 3D T1w at 1 mm isotropic, defaced by the authors with the UK Biobank procedure. By the paper: MPRAGE
  everywhere but the MR750 (BRAVO); gradient distortion correction done on the scanner for Philips and GE and off
  for Siemens; the vendors' pre-scan normalisation on everywhere. The two Philips scanners changed software
  version during the study (sidecars).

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
- No lateral ventricles and no intracranial volume.
- The thalamus is under one FreeSurfer name in phase A and another in phase B, which suggests two FreeSurfer
  versions. Every comparison below is within a participant, so within a phase.
- The paper does not give FreeSurfer's version, nor whether the measurements were made before or after defacing.

## Disclosure: what has already been seen

- **From the dataset, before this draft:** the file listing; every file's size and checksum; image headers
  (matrix, voxel size); sidecar fields (vendor, model, software, coil); `participants.tsv` (age, sex, phase);
  `README`, `CHANGES`, `dataset_description.json`; the column names of the authors' tables; which cells of the
  reference columns are empty (none); the range of the delays.
- **Not seen:** any voxel analysed; any volume from PIE; any measurement value of `all_idps.csv`.
- **PIE's own listing of the folder** (file names and sidecars only): 165 sessions, 165 distinct images, 20
  participants, all undated. The earlier BIDS test had no session level, so this layout is new to PIE's input path.
- **From the paper** (read through a summary and its text): the design; that T1 measures vary less across
  scanners than diffusion or functional ones. Its numbers for T1 are in figures only and were not read.
- **What is known of PIE:**
  - same-day repeats in PPMI: ICC 0.97 or more for putamen, caudate, thalamus, hippocampus, amygdala, lateral
    ventricles and brainstem;
  - noise between visits in PPMI (16 December): 0.36 of the published error for the median of seven structures,
    0.38 for the hippocampus, 1.28 for the lateral ventricles;
  - FastSurfer's authors report test-retest reliability on a par with or better than FreeSurfer's (Henschel 2020;
    from memory of the paper, not re-read for this draft).
- **So the expectation is** that gates 1 and 2 hold. That expectation was formed before any ON-Harmony result.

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
(complete pairs), for the six grey structures. PIE's figure is divided by the reference's.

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

Nine participants, six sessions each on one scanner, months apart.

- **Measure:** the mean absolute difference between two sessions (SD of one session × 2/√π), per hemisphere, as a
  ratio to the published error of FreeSurfer's cross-sectional stream (Jovicich 2013, Table 4: hippocampus 3.26 %,
  amygdala 7.03 %, caudate 2.57 %, putamen 4.61 %, pallidum 7.44 %, thalamus 4.97 %, lateral ventricle 2.35 %).
- **Holds when** the 95 % interval of the ratio ends at or below 1 for:
  - the median over the seven structures;
  - the hippocampus.
- **The lateral ventricles are reported, not required.** The benchmark comes from adults of mean age 63. These
  participants are young, their ventricles small, and a percentage of a small volume is not comparable.

### Gate 2: no more scanner-dependent than FreeSurfer

All 20 participants, six scanners each.

- **Measure:** PIE's spread across scanners divided by FreeSurfer's on the same sessions, median over the six grey
  structures.
- **Holds when** the 95 % interval ends at or below 1.25.

### Gate 3: harmonisation

All 20 participants, each harmonised by a model that never saw them.

- **Measure:** the left-out person's spread across scanners after harmonisation, divided by the same after the
  sham, median over the seven structures.
- **Reading:**
  - interval below 1: harmonisation **reduces** the scanner effect;
  - interval including 1: **no reduction shown**;
  - interval above 1: harmonisation **increases** it.

## Outcomes (fixed now)

| Gates 1 and 2 | Outcome |
|---|---|
| Both hold | **Validated:** in travelling healthy adults at 3 T, PIE's T1 volumes are as stable from session to session as published for FreeSurfer, and no more scanner-dependent than FreeSurfer on the same scans |
| Gate 1 fails | **Not validated** for session-to-session stability |
| Gate 2 fails | **Not validated** for stability across scanners |

Gate 3 adds one sentence, whatever the outcome above:

- **Reduces:** ComBat brings a held-out person's scans closer together.
- **No reduction shown:** the documentation says so. It is not a failure of the volumes.
- **Increases:** the documentation warns against fitting ComBat on a sample of this size and design.

Whatever the outcome: every number is reported, the documentation gives the measured spread across scanners per
structure, and the test is not run again.

## Reported regardless

- The flow: images, indexed, segmented, QC pass, eTIV, usable, per scanner.
- Per structure, within a scanner and across scanners: PIE's SD of one session, the 95 % minimal detectable
  change, the ratio to FreeSurfer and to FIRST, each with its interval. eTIV likewise.
- **Within a scanner, PIE against FreeSurfer** (median ratio over six structures). Not a gate: nine participants.
- **Lateral ventricles within a scanner,** next to the PPMI figures of 16 December (between visits 3.02 %, same day
  0.80 %).
- Across scanners over within a scanner, per structure, for PIE and FreeSurfer.
- ICC across the six scanners of a phase (absolute agreement, single scan), PIE and FreeSurfer.
- Each scanner's mean offset from a participant's own mean, per structure.
- The mean absolute difference between two scanners of one vendor, and of two vendors.
- Harmonisation per structure: before, after, sham; and the SD between people after over before.

## What this test does not show

- **Older adults and patients.** The participants are healthy and aged 19 to 50. PIE's users scan people of 50 to
  85 with atrophy and larger ventricles.
- **Other field strengths and countries.** Eight scanners, all 3 T, all in two English cities.
- **The effect of defacing.** PIE reads defaced images. The authors' tools may have read the originals.
- **A fair fight in every respect.** The authors' pipeline has its own pre-processing, and two FreeSurfer versions
  by the look of the table. Gate 2 compares PIE as shipped with their results as published.
- **Harmonisation as users meet it.** Here ComBat learns from nine people who were each on every scanner: the
  easiest case, and a small one. Estimating scanner effects from cohorts of different people was the pooling test.
- **Longitudinal ComBat** (`harmonize.long_combat`), surfaces, thickness, and any modality but T1.
- **Whether a difference is scanner or time.** Sessions on different scanners are up to 22 months apart. In adults
  of this age real change over that time is small next to the differences measured.
- **Much about one person.** 20 participants, nine for gate 1.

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

### The final design on 200 synthetic sets per scenario

Counts out of 200 sets; bootstrap of 300 draws per set.

| Scenario (PIE against the reference tools) | Gate 1 holds | Gate 2 holds | Validated | Gate 3: reduces / no reduction / increases | Median ratio: gate 1, gate 2, gate 3 | Within a scanner against FreeSurfer, at or below 1.25 (reported) |
|---|---|---|---|---|---|---|
| as expected (PIE 0.8 of the reference) | 200 | 200 | 200 | 200 / 0 / 0 | 0.48, 0.81, 0.94 | 200 |
| equal to the reference | 200 | 200 | 200 | 200 / 0 / 0 | 0.60, 1.00, 0.93 | 198 |
| PIE better (0.6) | 200 | 200 | 200 | 199 / 1 / 0 | 0.36, 0.62, 0.96 | 200 |
| session noise x 1.25 | 200 | 86 | 86 | 199 / 1 / 0 | 0.74, 1.18, 0.95 | 8 |
| session noise x 1.67 (at the published error) | 3 | 0 | 0 | 177 / 23 / 0 | 0.99, 1.51, 0.97 | 0 |
| session noise x 2 | 0 | 0 | 0 | 150 / 50 / 0 | 1.19, 1.78, 0.97 | 0 |
| scanner offsets x 1.25 | 200 | 199 | 199 | 200 / 0 / 0 | 0.60, 1.07, 0.88 | 198 |
| scanner offsets x 1.5 | 200 | 142 | 142 | 200 / 0 / 0 | 0.60, 1.15, 0.82 | 198 |
| scanner offsets x 2 | 200 | 0 | 0 | 200 / 0 / 0 | 0.60, 1.31, 0.71 | 198 |
| noise and offsets x 1.25 | 199 | 7 | 7 | 200 / 0 / 0 | 0.75, 1.25, 0.91 | 8 |
| noise and offsets x 1.5 | 95 | 0 | 0 | 200 / 0 / 0 | 0.90, 1.49, 0.90 | 0 |
| no scanner offsets | 200 | 200 | 200 | 1 / 192 / 7 | 0.48, 0.81, 1.00 | 200 |
| small scanner offsets (0.5 %) | 200 | 200 | 200 | 23 / 177 / 0 | 0.48, 0.81, 1.00 | 200 |
| large scanner offsets (3 %) | 200 | 200 | 200 | 200 / 0 / 0 | 0.48, 0.80, 0.75 | 200 |
| offsets differ by person (no common offset) | 200 | 200 | 200 | 4 / 190 / 6 | 0.48, 0.89, 1.00 | 200 |
| eight sessions lost | 200 | 200 | 200 | 197 / 3 / 0 | 0.48, 0.81, 0.95 | 200 |

What it shows:

- **Nothing wrong.** PIE at 0.6, 0.8 or 1.0 of the reference in both noise and scanner offsets: validated in 200
  of 200 sets each.
- **Gate 2's margin means what it says.** PIE 25 % worse than the reference in both: validated in 7 of 200 (3.5 %;
  2.5 % is nominal). 50 % worse: 0.
- **Worse in one respect only.** Session noise 25 % worse: gate 2 holds in 86 of 200 (the spread across scanners
  is then 18 % worse). Scanner offsets 50 % worse: 142 of 200 (15 % worse). Twice the offsets: 0.
- **Gate 1 at the benchmark.** PIE's error equal to the published one: holds in 3 of 200 (1.5 %). Gate 1 is the
  more lenient gate: in this synthetic world the reference tools sit at 0.6 of the published error.
- **Gate 3 says "reduces" when there is something to remove.** PIE's scanner offsets at 1.2 % or more: 199 or 200
  of 200. At 0.4 %: 23 of 200. With none, or with offsets that differ from person to person: "reduces" in 1 and 4
  of 200 and "increases" in 7 and 6, the chance rate of a 95 % interval.
- **Lost sessions.** Eight of 165 unusable: no change.
- **The comparison with FreeSurfer within a scanner** (reported) would work as a gate: at or below 1.25 in 198 of
  200 sets when PIE equals the reference, in 8 of 200 when it is 25 % noisier. It stays reported for two reasons.
  Gate 2 already makes one head-to-head comparison with a pipeline whose pre-processing is not known in full. And
  it rests on nine participants.

### What the calibration does not show

- It assumes the two tools see the same scanner offsets up to a multiple. Real tools can differ scanner by scanner.
- It assumes noise of the same size on every scanner.
- It says nothing about defacing or pre-processing differences between PIE and the authors' pipeline.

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
- `tests/test_analyse_travelling_onharmony.py`: 12 tests on generated tables.
- It imports, unchanged, the frozen `analyse_t1_change_pervisit.py` (structures, published error) and
  `analyse_harmonisation_ppmi.py` (the 91 volumes, the covariates), and `pie/imaging/harmonize.py`.

sha256 at the freeze: in the run log.

## Run log

Newest first.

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
- Jovicich J, Marizzoni M, Sala-Llonch R, et al. Brain morphometry reproducibility in multi-center 3 T MRI studies:
  a comparison of cross-sectional and longitudinal segmentations. *NeuroImage* 2013;83:472–484.
  doi:10.1016/j.neuroimage.2013.05.007 (Table 4).
- Warrington S, Torchi A, Mougin O, et al. A multi-site, multi-modal travelling-heads resource for brain MRI
  harmonisation. *Scientific Data* 2025. doi:10.1038/s41597-025-04822-2. Data: OpenNeuro ds004712.
