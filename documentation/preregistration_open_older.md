# Pre-registration: PIE's T1 path on open data of adults over 50 (PAN and DLBS)

**Status: FROZEN 17 December 2026**, before any image of these datasets was processed by PIE. Runs once on the
ARM64 machine. The sha256 of the frozen files are in the [run log](#run-log).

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

## Run log

Newest first.

| Date | Step | What happened (aggregates only) |
|---|---|---|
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
