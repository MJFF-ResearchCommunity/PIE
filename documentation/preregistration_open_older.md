# Pre-registration: PIE's T1 path on open data of adults over 50 (PAN and DLBS)

**Status: FROZEN 17 December 2026**, before any image of these datasets was processed by PIE. **Run once on the
ARM64 machine, analysed 18 December 2026; not to be re-run.** The sha256 of the frozen files are in the
[run log](#run-log).

**Outcomes** ([result](#result-18-december-2026)):

- **A: not validated.** A1 held; A2 failed on one of its four checks, through a fault in this test's own date
  comparison, not in PIE.
- **A3: as expected.**
- **B: within the published error.**
- **C: does not support the check.** PIE does not adopt it.

Three questions, each with its own outcome, answered from one processing run of two open datasets:

- **A. Dated sessions.** Does PIE, given a BIDS dataset with several dated sessions per person, end with a usable
  row for each session, with the dates, the order and the time from baseline the dataset gives?
  - **A3**, its own outcome: is the two-year change PIE measures in the expected range?
- **B. Repeat scans over 50.** Are PIE's volumes as repeatable in adults of 50 to 79, scanned twice a few weeks apart,
  as published for FreeSurfer in adults of that age?
- **C. An eTIV check.** Does a check of eTIV against brain mask volume catch the scans whose eTIV departs from the
  same person's other scans, without flagging the scans that agree?

## Why

- **A.** PIE reads BIDS folders and dates each session from the sidecar or the session's `scans.tsv`. The public
  BIDS test of 13 December used datasets with one session per person; ON-Harmony (16 December) is undated. No test
  has yet taken PIE's own commands through a dated multi-session BIDS dataset to its per-visit table
  (`manifest.t1_visits`), the table PIE's longitudinal analyses read.
- **B.** The travelling-subject test (17 December) validated session-to-session stability in adults aged 19 to 50.
  PIE's users scan people of 50 to 85. In PPMI, PIE's same-day repeats stood at 0.36 of the published error, but
  that is PIE's own reference cohort. These are independent older adults, scanned weeks apart, as in the
  published benchmark.
- **C.** On 17 December an exploration found four Philips scans in ON-Harmony whose eTIV was 23 to 31 % off while
  FreeSurfer's own check passed them. In PPMI, a robust check of eTIV against brain mask volume flagged 2.2 % of
  scans (exploratory). PIE has no QC rule for eTIV. A rule needs to be tested against a truth before it is
  adopted. Within-person agreement across visits is such a truth: head size does not change in adults.
- **DLBS is Philips throughout,** the vendor of the ON-Harmony failures.

## Data

Both datasets are on OpenNeuro under CC0 and were downloaded on 17 December 2026 from OpenNeuro's public storage
(no sign-up, no agreement). Only the participants with T1w images in two or more sessions were downloaded. Every
file's size was checked against the listing; none failed.

**PAN, the Precision Aging Network** (OpenNeuro `ds007522`, version 3.0.2, doi:10.18112/openneuro.ds007522.v3.0.2):

- **Downloaded:** 114 participants: T1w images, sidecars, `scans.tsv` and `sessions.tsv`, and the root files.
  823 files, 2.26 GB. Not downloaded: every other image, and the participants with one T1w session.
- **Participants:** 114, aged 50 to 79 at baseline (median 65.5), with no diagnosis of memory loss or dementia
  at entry. All from the Tucson site, scanned on one Siemens Skyra (one serial number). Images are defaced by the
  authors (`rec-defaced`).
- **Sessions (234 T1w):** 114 baselines (`ses-01`); 14 repeat baselines (`ses-02`), 7 to 51 days later (median 15);
  94 follow-ups (`ses-follow01`), 709 to 1,269 days after baseline (median 778); 12 repeat follow-ups
  (`ses-follow02`), 879 to 1,096 days after baseline.
- **Dates:** in each session's `scans.tsv` (`acq_time`). The authors shifted them by 1 to 15 days per person to
  protect identity, so intervals within a person hold. No sidecar carries `AcquisitionDateTime`. The date of each
  participant's first T1 equals `baseline_scan_datetime` in `participants.tsv` for all 114.
- **Software:** 109 baselines on syngo MR E11, 5 on XA30. All 94 follow-ups and the 12 repeat follow-ups on
  XA30. The README dates the upgrade from VE11 to XA30 to December 2024. Each of the 14 repeat baselines is on the
  same software as its baseline.
- **Repeat visits.** By the README, a `ses-02` means some scan of the baseline session needed correcting, and
  invalid scans were left out of the repository. Both T1s of each of the 14 were kept. None of the 28 session notes
  names the T1, MPRAGE, motion or the transmitter (counted by a script; no note was read).

**DLBS, the Dallas Lifespan Brain Study** (OpenNeuro `ds004856`, version 1.3.0, doi:10.18112/openneuro.ds004856.v1.3.0):

- **Downloaded:** 314 participants with T1w images in two or three waves: T1w images, sidecars and the root files.
  1,639 files, 5.92 GB. Not downloaded: FLAIR, functional, diffusion and PET data; participants with one wave.
- **Participants:** aged 21 to 97 at the scans (median 63). 179 have three waves, 135 two.
- **T1w images: 817.** Run 1: wave 1 314, wave 2 300, wave 3 193 (807). Run 2: 10 (one each in waves 1 and 2,
  eight in wave 3), in participants aged 62 to 83.
- **No dates.** Waves are about 4 (wave 1 to 2) and 5 (wave 2 to 3) years apart by `participants.tsv`, which gives
  the age at each wave.
- **Scanner:** Philips, by the protocol names (`MPRAGE2100SENSE`, `WIPMPRAGE2100SENSE`). The sidecars name no
  manufacturer, model, field strength or software.
- **Second runs.** By the README, some participants "had a second MPRAGE … due to motion artifacts in their first
  scan". The ten second runs are therefore not repeats of a good scan.

## Disclosure: what has already been seen

- **From the datasets, before this draft:** the file listings and sizes; `participants.tsv` (ages, baseline dates,
  wave intervals); the sidecar fields named above (counted); the PAN session tables (software and protocol check
  counted; whether the notes name the T1, motion or the transmitter counted; no note read); the READMEs' sections
  on sessions, quality and upgrades, and the DLBS MRI section.
- **Not seen:** any voxel; any PIE output on these data; any volume or eTIV.
- **What is known of PIE:**
  - PPMI same-day repeats: 0.36 of the published error (the travelling test's gate 1b, 17 December).
  - Change over time in PPMI (16 December): hippocampus −1.00 %/yr and lateral ventricles +3.35 %/yr, both inside
    the windows used here; the test failed on noise and on a first-visit step in the ventricles.
  - eTIV in PPMI across visits (17 December, exploratory): 1.4 % within a scanner, 2.4 % across; 4 of 236
    two-scan people more than 10 % apart; the unadjusted check flagged 2.2 % of scans.
  - The public BIDS test (13 December): 100 of 100 scans complete.
- **Changed while drafting, before the freeze, after reading the READMEs:**
  - B was first planned on PAN's 14 repeats and DLBS's 10 second runs together. The DLBS second runs exist
    because the first run had motion, so they are reported beside B with no gate, and B's minimum went from 15 to
    12 pairs.
  - The two-year change (A3) was first part of A's outcome. Nearly every pair spans the software upgrade, so A3
    has its own outcome and A rests on A1 and A2.
- **A bug found by the synthetic dry run.** `manifest.t1_visits` failed on a dataset in which no visit is dated
  (as DLBS). Fixed before the freeze in its own commit (`e8d6305`), with a test. The change alters nothing where
  at least one visit is dated.

## Processing (fixed)

From the clean clone at the freeze commit, on the ARM64 machine.

1. **Two views of DLBS,** folders of links (no image is changed or copied), because PIE keeps one T1 per visit and
   would otherwise choose between run 1 and run 2:

   ```bash
   python scripts/analyse_open_older.py views --data <data> --views <views>
   ```

   `ds004856_run1` holds every session's run-1 T1w; `ds004856_run2` the ten run-2 T1w. Both have the dataset's
   root files.
2. **PIE's own two commands,** for each of `<data>/ds007522`, `<views>/ds004856_run2` and `<views>/ds004856_run1`,
   in that order, as on 13, 14 and 16 December:

   ```bash
   python -m pie.imaging.run --zips <folder> --work-dir <work>/<name> --workers 2 --threads 4
   python -m pie.imaging.run --zips <folder> --work-dir <work>/<name> --workers 4 --threads 2 --etiv
   ```

- **Software:** FastSurfer at the pinned commit on the GPU, conformed to 1 mm as for every PIE scan; FreeSurfer
  7.4.1 for the eTIV step; the aarch64 lock file's Python environment.
- **One pass.** A scan that fails is a failure and is counted. The only re-attempt allowed is after a machine event
  (standby, a killed unit), logged in the run log before the re-attempt.
- **No manual step,** no visual QC, no exclusion by hand.

## Parts, measures and outcomes

**Usable scan:** passes PIE's T1 QC (`manifest.QC["t1"]` as committed on 17 December: all 15 reliability volumes
above 0, FastSurfer's brain volume check, no visual fail) and has an eTIV.

### A. Dated sessions (PAN)

- **A1. Complete:** at least 95 % of the 234 sessions end with a usable row.
- **A2. Dated as the dataset dates them.** For every row PIE writes (usable or not):
  - its scan date equals the date in the session's `scans.tsv`;
  - its visit order (`visit_index`) equals the order of those dates;
  - for participants with a QC-passing visit, its years from baseline (`years_from_bl`) equal the difference of
    those dates from the earliest QC-passing visit, within a day;
  - and each participant's first session date equals `baseline_scan_datetime` in `participants.tsv`.
  Any one row wrong fails A2.

| A1 and A2 | Outcome |
|---|---|
| Both hold | **Validated:** PIE takes a dated multi-session BIDS dataset end to end, with the dataset's dates |
| Either fails | **Not validated.** The result names the part and the rows that fail, by count |

### A3. Change over two years (PAN), its own outcome

- **Pairs:** for each participant, the first usable visit and the last usable visit at least a year later on the
  same scanner (`scanner_id`). Change per year in % of the first visit, left plus right.
- **Holds when** the median lies in the window **and** its 95 % interval excludes 0 (bootstrap over participants,
  2,000 draws, seed 20261217), for both:
  - hippocampus: **−2.0 to −0.27 %/yr**;
  - lateral ventricles: **+0.5 to +6.0 %/yr**.
- **The windows are those of the change-over-time test of 16 December** and their sources are given there: Fraser
  2015 (meta-analysis, healthy ageing: 0.98 %/yr, 95 % CI 0.27 to 1.70, at mean age 55 to under 70), Fjell 2009
  (healthy, mean age 76: hippocampus −0.84 %, ventricles +4.40 % in a year) and two Parkinson's cohorts. These
  participants are of the age those sources describe.
- Fewer than 10 pairs: not judged.
- **Outcomes:** **as expected** (both hold), **not as expected** (either fails, named), **not judged.**
- **Read with the upgrade.** Nearly every pair has its baseline on E11 and its follow-up on XA30. A step the upgrade
  causes is in the change PIE measures. As expected: PIE's change is plausible despite it. Not as expected: the
  upgrade and PIE cannot be told apart, and the result says so.

### B. Repeat scans over 50 (PAN)

- **Pairs:** each participant's baseline and repeat baseline (`ses-02`), both usable, at most 90 days apart by
  PIE's dates, aged 50 or over. 14 are possible. **Fewer than 12 usable pairs: not tested.**
- **Measure:** the absolute % difference between the two scans (relative to their mean), per hemisphere, averaged
  over left and right, then over pairs: the measure of Jovicich 2013, Table 4 (FreeSurfer's cross-sectional
  stream, eight 3 T sites, adults aged 50 to 80, sessions a mean 17 days apart): hippocampus 3.26 %, amygdala
  7.03 %, caudate 2.57 %, putamen 4.61 %, pallidum 7.44 %, thalamus 4.97 %, lateral ventricle 2.35 %. As a ratio
  to that figure.
- **Holds when** the 95 % interval of the ratio (bootstrap over pairs, 2,000 draws, seed 20261217) ends at or below
  1 for:
  - the median over the six grey structures (putamen, caudate, thalamus, pallidum, hippocampus, amygdala);
  - the hippocampus.
- **The lateral ventricles have a line of their own,** as in the travelling test, and do not decide the outcome.

| B | Outcome |
|---|---|
| Both hold | **Within the published error:** in adults aged 50 to 79, scanned twice weeks apart on one scanner, PIE's volumes of six grey structures are at least as repeatable as published for FreeSurfer at that age |
| Either fails | **Not shown within the published error.** The repeat visits were scheduled because something in the first session needed correcting; the result cannot separate that from PIE, and says so |
| Under 12 pairs | **Not tested** |

**Reported beside B, no gate: DLBS's ten second runs.** The same measure between the first run (motion) and its
repeat, with how many first runs and second runs PIE's QC fails and how many first runs PIE's outlier flag
(`t1_outlier`) marks. It shows how far PIE's volumes move when a scan with motion is replaced.

### C. An eTIV check (PAN and DLBS)

- **The check,** within each dataset over its usable scans (PAN: all sessions; DLBS: run 1 of each wave):
  y = log(eTIV / MaskVol); its residual from a Theil–Sen line on age at the scan; robust z of the residual
  (median and 1.4826 × MAD). **Flagged when |z| > 3.** Age at the scan: PAN, baseline age plus PIE's years from
  baseline; DLBS, the wave's age in `participants.tsv`.
- **The truth, from the same person's other usable scans:**
  - three or more scans: a scan is judged when the person's other scans agree within 5 % (largest over smallest).
    More than 10 % from their median: a **failure**. Within 3 %: **consistent**. Between: grey, not used;
  - two scans: more than 10 % apart: a **failed pair**, one unit, caught when either scan is flagged. Within 3 %:
    both **consistent**. Between: grey;
  - one scan: unknown.
- **C1. Sensitivity:** at least 80 % of failure units are caught. Judged when there are at least 8 units.
- **C2. False flags:** at most 2 % of consistent scans are flagged.

| C1 and C2 | Outcome |
|---|---|
| Both hold | **Supports the check.** PIE may adopt it as a flag for review (not a QC failure), in its own commit; the documentation cites this result |
| C1 or C2 fails | **Does not support the check.** Named. PIE does not adopt it |
| Under 8 failure units | **Sensitivity not tested.** C2 is reported. PIE does not adopt the check on this result |

**Reported, no gate:** the same check without the age line.

## Reported regardless

- The flow per folder: images, indexed, segmented, QC pass, usable; usable by session.
- A2: every count. A3: the change of all seven structures; how many pairs changed software; how many participants
  have a follow-up only on another scanner.
- B: per structure, the error, its ratio and interval; the median over pairs; the largest pair; the median ratio
  with each pair left out in turn (lowest, highest); the ventricles' ratio and interval; eTIV's difference between
  the repeats.
- C per dataset: the robust SD of the check, flags, the truth counts, units caught, false flags, flags whose truth is
  unknown or grey; the unadjusted check alongside.

## What this test does not show

- **Patients.** PAN's participants are adults aged 50 to 79 with no diagnosis of memory loss or dementia (its
  Healthy Minds for Life study); DLBS's first cohort excluded a Mini-Mental State score under 26 and major
  neurological disorders. Atrophy here is that of ageing.
- **Many scanners.** One Siemens Skyra for PAN; Philips at one site for DLBS. Across scanners PIE has the
  travelling test (young adults) and the pooling test.
- **A3 without the upgrade.** No PAN pair is free of it.
- **B beyond 14 pairs,** or repeats taken for no reason. The interval is over pairs, so few pairs make B harder to
  pass, not easier.
- **C's blind spot.** A scan off by the same amount in all of a person's sessions, or a wave in which every scan is
  shifted alike, is invisible to a within-person truth. C counts failures by wave and session so a shift shows.
- **Accuracy against manual labels.** Nothing here measures it.

## Synthetic calibration (before the freeze)

`calibrate --draws 50`: generated files of the real designs' shape (114 PAN participants with the planned
sessions, 314 DLBS participants with two or three waves, 14 PAN repeats, 10 DLBS second runs), run through the whole
analysis, PIE's per-visit table included. Every value is made up. Seeds 1000 to 1049, the same in every scenario.

**B by the scan-to-scan noise of a volume** (% SD of one scan, the same in every structure):

| Noise | Hippocampus ratio (median) | Six grey, median ratio (median) | B holds |
|---|---|---|---|
| 1.0 % | 0.35 | 0.24 | 100 % |
| 1.5 % | 0.52 | 0.36 | 100 % |
| 2.0 % | 0.70 | 0.48 | 78 % |
| 2.5 % | 0.88 | 0.60 | 26 % |

**C by how far a failed scan's eTIV is off** (ten failure units; between-person spread of log(eTIV / mask volume)
2.5 %, scan noise 1 % in each):

| Failure size | Sensitivity (median) | False flags (median) | C1 holds | C holds |
|---|---|---|---|---|
| 11 % | 0.89 | 0.20 % | 66 % | 66 % |
| 15 % | 1.00 | 0.20 % | 100 % | 100 % |
| 20 % | 1.00 | 0.20 % | 100 % | 100 % |
| 25 % | 1.00 | 0.20 % | 100 % | 100 % |

- **B** holds in every draw while PIE's hippocampal error is about half the published one or less, in 78 % at 0.7
  and in 26 % near 0.9. PIE stood at 0.36 in PPMI. With 14 pairs, an error near the published figure fails B.
- **C** catches every failure of 15 % or more. Of failures just over the 10 % line it catches about nine in ten, and
  C1 holds in two draws of three. With real spread larger than assumed here, the check catches less and flags
  more; C reports the spread it finds.
- **A** holds on the planned files; a single wrong date or a missing session row fails A2 or A1 (tests).

## Where it runs

On the ARM64 machine (Windows 11, WSL2 Ubuntu 24.04, `~/PIE/venv_imaging`). FastSurfer's segmentation and the eTIV
step were cleared on this machine against the laptop by the pre-registered platform checks of 12 and 13 December.
Processing 1,051 scans takes about 12 to 14 hours on the GPU, one job at a time. Running it there is part of this
plan, not a deviation.

## Deviations policy

Any change after the freeze is written here, dated, **before** it is acted on, with the reason. A change made after
a result has been seen is marked as such and the affected result is reported as exploratory.

## Analysis code

- `scripts/analyse_open_older.py`: the views, the loaders, the three parts and their outcomes. It refuses to write
  a second real result.
  - `views --data <data> --views <views>`: the DLBS views, once;
  - `analyse --data <data> --work <work> --out <dir>`: the analysis, once;
  - `analyse --synthetic --out <dir>`: a dry run of the whole analysis, loaders and PIE's per-visit table
    included, on generated files;
  - `calibrate --draws N --out <dir>`: the synthetic scenarios.
- `tests/test_analyse_open_older.py`: 13 tests on generated files.
- It imports, unchanged, the frozen `analyse_t1_change_pervisit.py` (structures, published error, windows), and
  PIE's `manifest.t1_visits`.

sha256 at the freeze: in the run log.

## Result (18 December 2026)

From `analyse` run once on the ARM64 machine, from the clean clone at `898b7c0`, all nine frozen hashes matched.
The result file's sha256 is `f283d990…` (the run log has it whole). Every number the result holds is given
here. Everything marked exploratory was computed after the result was seen.

### Flow

All 1,051 T1w images ended usable: indexed, segmented, passing QC and carrying an eTIV.

| Folder | Images | Usable |
|---|---|---|
| PAN | 234 | 234 |
| DLBS run 1 | 807 | 807 |
| DLBS run 2 | 10 | 10 |

No step failed, no re-attempt was made and there was no machine event. The run took 11 h 27 min.

### A. Dated sessions (PAN): not validated

- **A1 held:** 234 of 234 sessions usable (bar 95 %):

  | Session | Usable |
  |---|---|
  | `ses-01` | 114 of 114 |
  | `ses-02` | 14 of 14 |
  | `ses-follow01` | 94 of 94 |
  | `ses-follow02` | 12 of 12 |

- **A2 failed, on one of its four checks:**

  | Check | Held for |
  |---|---|
  | Scan date equals the session's `scans.tsv` | 234 of 234 rows |
  | Visit order as the dates give it | 234 of 234 |
  | Years from baseline within a day | 234 of 234 rows with a baseline |
  | Each participant's first session date equals `baseline_scan_datetime` in `participants.tsv` | **0 of 114** |

- **Why the fourth check failed (exploratory).** Every `baseline_scan_datetime` carries a UTC offset (`-0700`,
  Arizona time); the dates in `scans.tsv`, and so PIE's dates, carry none. The analysis read the baseline with its
  offset and compared it with PIE's date. pandas never counts a date with an offset as equal to one without, so
  every participant failed.
  - Neither the dry run nor the tests could show it: their generated files had no offset.
  - The count in the Data section, made before the freeze, compared the dates as written.
  - With the offset dropped and the local date kept, PIE's first session date equals the dataset's baseline
    date for **114 of 114** (the frozen script's loaders, unchanged; script in the work area).
- **What it means.** The outcome stays **not validated**, because the frozen rule gives it and the fault was found
  after the result was seen. The fault is in this test, not in PIE:
  - PIE's date equals the date in the dataset's own session tables in every row.
  - PIE reads each `acq_time` on its own and keeps the local date and time as written
    (`index.bids_sessions`), so a dataset with offsets in `scans.tsv` is dated the same way.
  - Claiming A would take a new pre-registration.

### A3. Change over two years (PAN): as expected

- 105 participants, a median 2.21 years apart. Every pair crossed the software upgrade (E11 to XA30), and no
  participant had a follow-up only on another scanner.

| Structure | Change per year | 95 % interval | Window |
|---|---|---|---|
| Hippocampus | −0.43 % | −0.64 to −0.35 | −2.0 to −0.27 |
| Lateral ventricles | +4.24 % | +3.74 to +4.54 | +0.5 to +6.0 |

- Both hold. The hippocampus sits at the slow end of its window: the meta-analysis behind it gives −0.98 %/yr.
- Reported: putamen −0.62, thalamus −0.58, amygdala −0.31, caudate −0.25, pallidum +0.07 %/yr.
- **Read with the upgrade:** PIE's change is plausible despite it. The upgrade's own step cannot be separated from
  ageing in these pairs.

### B. Repeat scans over 50 (PAN): within the published error

- 14 pairs.

| Structure | Error | Published | Ratio |
|---|---|---|---|
| Putamen | 2.18 % | 4.61 % | 0.47 |
| Caudate | 1.67 % | 2.57 % | 0.65 |
| Thalamus | 1.94 % | 4.97 % | 0.39 |
| Pallidum | 2.16 % | 7.44 % | 0.29 |
| Hippocampus | 1.75 % | 3.26 % | 0.54 |
| Amygdala | 3.79 % | 7.03 % | 0.54 |
| Lateral ventricles (own line) | 2.44 % | 2.35 % | 1.04 |

- **Gated, both hold:**
  - six grey structures: median ratio 0.50 [0.36, 0.64];
  - hippocampus: 0.54 [0.36, 0.76].
- **Lateral ventricles,** own line: 1.04 [0.66, 1.45], not shown within the published error.
- **Reported:**
  - With each pair left out in turn, the median ratio runs 0.43 to 0.53.
  - Median over pairs: putamen 1.69, caudate 1.13, thalamus 1.54, pallidum 1.94, hippocampus 1.49,
    amygdala 3.94, lateral ventricles 1.83 %.
  - Largest pair: putamen 6.1, caudate 4.8, thalamus 4.9, pallidum 5.1, hippocampus 5.7, amygdala 7.4,
    lateral ventricles 7.7 %.
  - eTIV between the repeats: a mean 0.87 % apart, at most 4.45 %.
- **Against the calibration and PPMI:** the hippocampus ratio, 0.54, is where the calibration put B at 100 %
  (scan noise 1.5 %). In PPMI's same-day repeats PIE stood at 0.36. These scans are weeks apart, in older adults,
  after a session that needed correcting.

**DLBS's ten second runs** (no gate): the first run, which the dataset says had motion, against its repeat.

| Structure | Error | Ratio |
|---|---|---|
| Putamen | 8.47 % | 1.84 |
| Caudate | 9.28 % | 3.61 |
| Thalamus | 5.59 % | 1.13 |
| Pallidum | 11.87 % | 1.60 |
| Hippocampus | 5.73 % | 1.76 |
| Amygdala | 7.03 % | 1.00 |
| Lateral ventricles | 2.12 % | 0.90 |

- The median over the six grey structures is 1.68. eTIV moved 0.85 %.
- **PIE flagged none of the motion scans.** Its QC failed 0 of the 10 first runs, and its outlier flag
  (`t1_outlier`) marked none of them. Its QC failed 0 of the 10 second runs.
- In these ten cases, motion that moved the volumes by about 1.7 times the published error got through PIE's QC
  unmarked.

### C. An eTIV check (PAN and DLBS): does not support the check

| | Result | 95 % interval | Bar | |
|---|---|---|---|---|
| **C1:** failures caught | 13 of 24 (54 %) | 35 to 72 % | at least 80 % | **fails** |
| **C2:** consistent scans flagged | 12 of 834 (1.4 %) | 0.8 to 2.5 % | at most 2 % | holds |

| | PAN | DLBS (run 1) |
|---|---|---|
| Usable scans (people) | 234 (114) | 807 (314) |
| Robust SD of the check, with age line / without | 2.9 / 3.1 % | 4.7 / 5.4 % |
| Flagged, with / without | 3 / 3 | 40 / 37 |
| Truth: consistent | 231 | 603 |
| Truth: grey | 2 | 106 |
| Truth: unknown | 1 | 84 |
| Truth: failed scans | 0 | 14 |
| Failure units (failed scans + failed pairs) | 0 | 24 (14 + 10) |
| Units caught, with / without | — | 13 / 12 |
| False flags, with / without | 0 / 0 | 12 / 11 |
| Flags whose truth is unknown or grey | 3 | 22 |

- **Without the age line:** 12 caught (50 %) and 11 false flags (1.3 %).
- PIE does not adopt the check.

**What the failures are (exploratory, DLBS).**

- **They are eTIV failures.** A failed scan's eTIV is 10.2 to 36.5 % from the person's other scans (median 16.1 %,
  quartiles 12.5 to 21.9). Its brain mask volume barely moves: a median −0.2 % in the caught units and −0.6 % in
  the missed ones.
- **Why the check misses them.** Its yardstick is the spread between people: 4.7 % in DLBS, against the 2.5 %
  the calibration assumed (the pre-registration warned of this). Within a person the same quantity spreads
  0.7 %. A failure of 10 to 15 % is two to three of the check's SDs.

  | Failure size | Caught |
  |---|---|
  | 10 to 15 % | 3 of 9 |
  | 15 to 20 % | 4 of 6 |
  | 20 to 30 % | 4 of 7 |
  | Over 30 % | 2 of 2 |

- **No wave-wide shift.** The blind spot named above did not occur.
  - In the same people, eTIV moved +0.23 % from wave 1 to wave 2 and +0.45 % from wave 1 to wave 3 (medians).
  - Brain mask volume moved −0.81 % and −2.01 %, as ageing predicts.
  - Failed scans by wave: 4, 4 and 6. Failed pairs: 9 in waves 1 and 2, 1 in waves 1 and 3.
- **How common.** Over 10 % apart: 18 of 300 people between waves 1 and 2, and 12 of 193 between waves 1
  and 3, about 6 % each. In PPMI, 4 of 236 people with two scans. DLBS is Philips throughout. The
  travelling-subject failures were Philips too.
- **Protocol** (sidecars, counted):
  - wave 1: `MPRAGE2100SENSE` 219 and `WIPMPRAGE2100SENSE` 95;
  - waves 2 and 3: `WIPMPRAGE2100SENSE` in all but one.
- **A within-person check** (a visit's eTIV against the same person's other visits) has a far smaller yardstick,
  but:
  - it is the rule this test used as its truth, so this test cannot validate it;
  - it applies only to people with several visits.

**Work area:** the exploratory scripts and their output are in
`~/pie_validation/20261217_open/explore` on the ARM64 machine (open data only).

## Run log

Newest first.

| Date | Step | What happened (aggregates only) |
|---|---|---|
| 2026-12-18 | **Explored after the result** | Not pre-registered, marked exploratory in the result. (1) The A2 baseline check: the value shapes of `baseline_scan_datetime` and `acq_time` counted (a UTC offset in every baseline value, none in `acq_time`); the check repeated with the offset dropped: 114 of 114. (2) What the DLBS eTIV failures are: size, brain mask volume, wave, protocol. The pre-registration says C counts failures by wave; the frozen script does not, so that count is here. No frozen file changed; the frozen result is unchanged |
| 2026-12-18 | **Analysed, once** | 07:10 UTC, from the clean clone at `898b7c0` (commits after the freeze touch no frozen file); all nine hashes matched; exit 0, nothing on stderr (run with Python warnings off). Result file sha256 `f283d990631f57791715a5bbce1433fe2615c0c5d7f6ab9038dbe1962bc36d7c`, made read-only. Outcomes: A not validated (A1 234 of 234; A2 failed, 0 of 114 on the baseline date check), A3 as expected, B within the published error, C does not support the check. [Result](#result-18-december-2026) |
| 2026-12-18 | **Processing ended** | 07:05 UTC, 11 h 27 min after the start. Every step exited 0: PAN segmentation and eTIV, then DLBS run 2, then DLBS run 1. Stats files and eTIV rows: PAN 234 and 234, run 2 10 and 10, run 1 807 and 807; no failure line in the logs. No machine event, no re-attempt |
| 2026-12-17 | **Processing started** | 19:39 UTC, unit `pie-open-older` (memory capped at 10 GB), from the clean clone at the freeze commit `3a0c37d` (no local change). **sha256 checked against the frozen list before the start, all nine as frozen:** `analyse_open_older.py` `24538174…`, its test `9a1e6530…`, `analyse_t1_change_pervisit.py` `2060d6ec…`, `pie/imaging/run.py` `dbcd4748…`, `index.py` `a17cbed5…`, `convert.py` `8887d21b…`, `fastsurfer.py` `598580d3…` (unchanged since the thickness freeze), `features.py` `8ba9089f…`, `manifest.py` `772c28b8…`. FastSurfer: the laptop's checkout (no git metadata here), one hash over its Python files `abcfa6a9d4df344d`, logged. Both test files: 28 passed in the clean clone. DLBS views: 807 run-1 and 10 run-2 links (as planned); PAN 234 T1w indexed. Order: PAN, DLBS run 2, DLBS run 1; segmentation with 2 workers, then eTIV with 4. No image had been processed before this row |
| 2026-12-17 | **Frozen** | Commit `3a0c37d`, after the synthetic calibration above. Before the freeze, from the downloaded files, only what the Data section states was read: file and session counts, session dates and intervals, ages, software versions, session notes (counted, none printed) and the READMEs. No image was processed by PIE and no volume of these datasets was computed. A synthetic dry run found a bug in PIE (`manifest.t1_visits` on a dataset with no dated visit), fixed in `e8d6305` before the freeze |

## References

- Fjell AM, Walhovd KB, Fennema-Notestine C, et al. One-year brain atrophy evident in healthy aging. *J Neurosci*
  2009;29:15223–15231. doi:10.1523/JNEUROSCI.3252-09.2009 (Table 2).
- Fraser MA, Shaw ME, Cherbuin N. A systematic review and meta-analysis of longitudinal hippocampal atrophy in
  healthy human ageing. *NeuroImage* 2015;112:364–374.
- Henschel L, Conjeti S, Estrada S, et al. FastSurfer: a fast and accurate deep learning based neuroimaging
  pipeline. *NeuroImage* 2020;219:117012. doi:10.1016/j.neuroimage.2020.117012.
- Jovicich J, Marizzoni M, Sala-Llonch R, et al. Brain morphometry reproducibility in multi-center 3 T MRI studies:
  a comparison of cross-sectional and longitudinal segmentations. *NeuroImage* 2013;83:472–484.
  doi:10.1016/j.neuroimage.2013.05.007 (Table 4).
- Park DC, et al. The Dallas Lifespan Brain Study: a comprehensive adult lifespan data set of brain and cognitive
  aging. *Scientific Data* 2025;12:846. doi:10.1038/s41597-025-04847-7. Data: OpenNeuro ds004856,
  doi:10.18112/openneuro.ds004856.v1.3.0.
- Precision Aging Network (Barnes CA, Huentelman MJ, Chen Z, et al.). Closing the gap between cognitive healthspan
  and human lifespan. Data: OpenNeuro ds007522, doi:10.18112/openneuro.ds007522.v3.0.2. Data collection and
  sharing for PAN is funded by the National Institute on Aging (U19AG065169).
