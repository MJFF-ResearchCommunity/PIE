# Pre-registration: FastSurfer segmentation on the ARM64 machine against the x86-64 reference

**Status: FROZEN 12 December 2026**, before any comparison scan was segmented on the ARM64 machine and before the
selection was drawn. **Run once on 12 December 2026: PASSED** (lowest Dice 0.99983 against the 0.99 bar; largest
volume difference 0.20 % against the 1 % bar). The rule, the script and its hash are below; every number is in the
[run log](#run-log).

**Check 2 (FreeSurfer's eTIV step under emulation): FROZEN 13 December 2026**, before the eTIV step was run on any
PPMI scan on the ARM64 machine. **Run once on 13 December 2026: PASSED** (largest eTIV difference from the laptop
6e-16 against the 0.1 % bar, 9 scans). Its rule, script, hash and run log are in
[Check 2](#check-2-freesurfers-etiv-step-under-emulation) at the end of this page.

**Check 3 (PIE's FLAIR white-matter-hyperintensity path): FROZEN 17 December 2026; run once on 18 December 2026:
FAILED.**

- 9 of 12 PPMI FLAIRs were within the bar (2 % or 5 voxels of the laptop's WMH volume).
- The other three differed by 25.2 %, 21.4 % and 2.6 %. The median difference was 0.27 %.
- FLAIR tests therefore stay on x86-64.
- [Check 3](#check-3-pies-flair-white-matter-hyperintensity-path) has the detail.

## Why

Every validated T1 result in [validation.md](validation.md) was produced on one x86-64 laptop. A second machine
(ARM64 Linux under WSL2, a different GPU) runs the same pinned FastSurfer build natively
([imaging.md](imaging.md#other-cpu-architectures-arm64-linux)). Deep-learning inference can differ in the last
digits between GPUs and CPU architectures. This check measures whether that difference matters for the volumes PIE
exports, before the ARM64 machine segments any PPMI scan for a pre-registered test.

## What is compared

- **Reference:** the laptop's FastSurfer folders for the scans below, as archived on 10 December 2026: the label
  map `mri/aparc.DKTatlas+aseg.deep.mgz` and the table `stats/aseg+DKT.stats`.
- **New:** the same input files (the laptop's converted NIfTIs, so DICOM conversion is not part of the check),
  segmented on the ARM64 machine with the functions `pie.imaging.run` uses: `segment_batch`, then
  `complete_segmentation`, then `finish_stats`. FastSurfer is the laptop's own checkout (pinned commit, same
  checkpoint files); `--device cuda`; the Python environment is built from `requirements-imaging-aarch64.lock`.
- No clinical, cohort or outcome variable is read. No cortical-thickness value is read, and no participant of the
  frozen thickness sample is touched.

## Scans

Ten scans, drawn by `select` with seed 20261212 from the laptop's `fastsurfer_idps.csv`:

- one scan per participant (the lowest image ID);
- no participant of the frozen cortical-thickness sample (473 scans,
  [preregistration_t1_surfaces.md](preregistration_t1_surfaces.md));
- an input file present in the archive;
- 4 Siemens, 3 GE, 3 Philips, topped up from the remaining scans if a manufacturer has too few.

## Gate

Thirteen structures, the ones whose repeatability [validation.md](validation.md#t1-structural-fastsurfer) reports:
left and right lateral ventricle, thalamus, caudate, putamen, hippocampus and amygdala, and the brainstem. For each
structure in each scan:

- **Dice between the two label maps ≥ 0.99**, and
- **|new volume − reference volume| / reference volume ≤ 1 %**.

**Pass:** all 130 structure-by-scan pairs meet both bars, and all ten scans were segmented and compared on the same
voxel grid. A scan that fails to process on the ARM64 machine counts as a failure of the check.

Reported without a gate:

- every other label (cortical parcels, white matter, cerebellum, the small structures): lowest and median Dice,
  largest relative volume difference;
- how many of the ten label maps are identical, and the share of labelled voxels that differ;
- whether the conformed image `orig.mgz` and the bias-corrected `orig_nu.mgz` are identical.

## Why these bars

- Same-day rescans move these volumes by a 95 % minimal detectable change of about 5 % (putamen 5.1–5.5 %,
  [validation.md](validation.md#t1-structural-fastsurfer)). A 1 % bound keeps the platform's contribution to about
  one-fifth of the measure's own repeatability.
- For a structure of a few thousand voxels, Dice 0.99 allows a few dozen boundary voxels to change. Two runs of the
  same network on different GPUs are expected to differ, if at all, in isolated boundary voxels.
- The validation roadmap's container rule (identical, or within 1e-6, otherwise report the difference and its
  cause) is the model for reporting: if the maps are not identical, the difference is reported in full.

## Consequences

- **Pass:** the ARM64 machine may run PIE's FastSurfer segmentation and stats for scans in pre-registered tests.
  Each such test logs the machine as a deviation in its own pre-registration and cites this check.
- **Fail:** it is not used for that. The differences are reported. FLAIR G1, which segments its T1s with
  FastSurfer, is not run there without a new decision.
- Either way the result is reported in full, and the check is not repeated with other scans or other bars.

## What this does not cover

FreeSurfer 7.4.1 through the emulator (eTIV, surfaces, thickness), the ARM build of FSL, TrUE-Net, `eddy_cuda`
and CAT12. Each needs its own check before a pre-registered PPMI run relies on it on ARM64.

## Script

`scripts/check_platform_segmentation.py` (`select`, `run`, `compare`); synthetic tests in
`tests/test_check_platform_segmentation.py`. The selection and comparison tables hold image IDs and stay in the
work folder; only aggregates are reported.

## Run log

| Date | Step | What happened (aggregates only) |
|---|---|---|
| 2026-12-12 | **Frozen** | Rule as above, approved by the user (Dice ≥ 0.99, volumes within 1 %, the validated structures). sha256: `check_platform_segmentation.py` `9560a19ef7efd9122b10e138c66379f4d7a07d56674a5a35274fee20d75be81a`; `pie/imaging/fastsurfer.py` `598580d366d517cb0360f36a6420f7d2bf6f66b28f6273976c5288a0bdbbf723` (unchanged, as recorded in the thickness pre-registration). The laptop's tables had been read for column names and counts only: 2,872 rows in `fastsurfer_idps.csv`, 2,924 T1 inputs in the archive, 473 scans in the frozen thickness sample. The selection had not been drawn and no comparison scan had been segmented on the ARM64 machine |
| 2026-12-12 | **Run once: PASS** | **Before the run:** clean clone at the freeze commit `a0c0cfe`; both sha256 re-checked, as frozen. FastSurfer is the laptop's checkout: compared file by file with a fresh clone at the pinned commit `d0d7d39`, no file differs (the laptop's copy also holds a stray output folder, 21 files, no code); the five checkpoint files are the laptop's. Environment from `requirements-imaging-aarch64.lock` (181 packages; torch 2.7.1+cu128, torchvision 0.22.1 from PyPI); NVIDIA driver 621.14; the GPU is shared with another job. **Selection** (seed 20261212): 10 scans, 10 participants, 4 Siemens / 3 GE / 3 Philips, none in the frozen thickness sample, no top-up needed. Inputs and the laptop's reference files were extracted from the archive for these ten scans only: 10 of 10. **Run:** `run --device cuda --threads 4`, 640 s for the ten scans (segmentation, N4, stats). All ten processed; all ten compared on the same grid. **Gate, 130 structure-by-scan pairs:** lowest Dice **0.99983** (bar 0.99); largest volume difference **0.199 %** (bar 1 %): **pass**. Lowest Dice / largest volume difference by structure: lateral ventricle L 1.0 / 0.016 %, R 0.99998 / 0.003 %; thalamus L 1.0 / 0.037 %, R 0.99993 / 0.085 %; caudate L 1.0 / 0.034 %, R 1.0 / 0.056 %; putamen L 1.0 / 0.199 %, R 1.0 / 0.004 %; hippocampus L 0.99983 / 0.065 %, R 0.99989 / 0.080 %; amygdala L 1.0 / 0.017 %, R 1.0 / 0.006 %; brainstem 1.0 / 0.041 %. Dice is exactly 1 in 126 of the 130 pairs; the median volume difference is 7e-8 and one pair exceeds 0.1 %. **Reported without a gate:** the other 82 labels: lowest Dice 0.99965, median 1.0, largest volume difference 0.51 % (right accumbens). Label maps identical in 0 of 10 scans: they differ in 1 to 7 voxels per scan (median 3) of 0.94 to 1.35 million labelled voxels (share: median 2.5e-6, largest 5.8e-6). `orig.mgz` identical in 10 of 10. `orig_nu.mgz` identical in 0 of 10; largest difference 7 on its 0–255 scale. **Description added after the run (not in the frozen list):** the volumes in `aseg+DKT.stats` are partial-volume estimates read from `orig_nu.mgz`, so they move with the N4 bias correction as well as with the labels. In nine scans `orig_nu.mgz` differs in under 0.002 % of head voxels; in those nine the largest volume difference is 0.021 % for the 13 structures and 0.05 % for any label. In the tenth scan N4 ended on a slightly different field: 11.9 % of head voxels differ (mean 0.15, 99.9th percentile 3, largest 7), and both the 0.199 % and the 0.51 % above are in that scan. **Consequence:** as frozen, the ARM64 machine may run PIE's FastSurfer segmentation and stats for scans in pre-registered tests; each test logs the machine as a deviation and cites this check. Not repeated. FreeSurfer under emulation, the ARM build of FSL, TrUE-Net, `eddy_cuda` and CAT12 remain unchecked |

## Check 2: FreeSurfer's eTIV step under emulation

**Status: FROZEN 13 December 2026**, before the eTIV step was run on any PPMI scan on the ARM64 machine. **Run once
on 13 December 2026: PASSED.** Every number is in the [run log](#run-log-check-2).

### Why

The harmonisation test ([preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md)) uses eTIV
as a covariate, and its frozen procedure fills eTIV (`run --etiv`) before the analysis. On the laptop that step was
never run for the most recently segmented scans: 183 baseline PD scans the test would use have no eTIV, and 180 of
them are in one batch (Siemens, PPMI 2.0, 3 T). The user chose on 13 December to compute them on the ARM64 machine
rather than leave them out. FreeSurfer 7.4.1 has no ARM build: here it is the laptop's x86-64 build run through an
emulator, which check 1 does not cover.

### What is compared

- **Reference:** the laptop's eTIV in `fastsurfer_idps.csv` (the table of 11 November, as archived on 10 December).
- **New:** `fastsurfer.talairach_etiv`, the function `run --etiv` calls, run on the ARM64 machine on the laptop's own
  `orig.mgz`, `orig_nu.mgz` and `aparc.DKTatlas+aseg.deep.mgz` for the same scans. Using the laptop's input files
  keeps the N4 difference that check 1 reported out of this check: only the eTIV step differs.
- **Programs in the step:** FastSurfer's `recon_surf/talairach-reg.sh` (the laptop's checkout at the pinned
  commit); `neuroreg` 0.6.2, native, the same pin in both lock files; FreeSurfer 7.4.1's `mri_convert`,
  `talairach_avi`, `mri_add_xform_to_header` and `talairach_afd`, x86-64 programs under FEX-Emu 2612. The default
  atlas, as `run --etiv` uses.
- No clinical, cohort or outcome variable is read.

### Scans

Check 1's ten scans; no new selection is drawn. A scan is compared if the laptop has an eTIV for it, the laptop's
`talairach_afd` accepted its registration, and the laptop's `talairach.xfm` is at least as new as the laptop's
`orig_nu.mgz` (so the reference eTIV was computed from the input file used here). The count is in the run log.

### Gate

For every compared scan:

- the registration finishes on the ARM64 machine and `talairach_afd` accepts it, and
- **|eTIV − laptop eTIV| / laptop eTIV ≤ 0.1 %**.

**Pass:** every compared scan meets both. A scan that errors or is rejected here counts as a failure of the check.

Reported without a gate: how many eTIV values are identical; the median and largest relative difference; how many
`talairach.xfm` files are identical to the laptop's and the largest difference in any transform element; seconds per
scan.

### Why this bar

- An emulator runs the same machine code. On 11 December two FreeSurfer programs run under emulation on
  FreeSurfer's public sample scan reproduced, bit for bit, the files FreeSurfer ships for it. The expected
  difference is zero, or rounding in the one native program (`neuroreg`) carried through the registration.
- eTIV is a covariate in the harmonisation test. The scans to be filled are all PD and nearly all in one batch, so a
  platform offset in eTIV would act as an offset in one diagnosis-by-batch cell, which is what that test's third
  gate measures. A 0.1 % offset in eTIV moves a head-size-adjusted volume by about 0.1 % at most. Between people
  these volumes vary by roughly 10 %, so that is about 0.01 standard deviations, a tenth of the third gate's 0.10
  tolerance.
- For scale: PIE's eTIV differs from PPMI's FreeSurfer 7 eTIV by +0.3 % on average, and the November aseg repair
  moved eTIV by a median of 0.06 % (largest 1.4 %) ([validation.md](validation.md)).

### What a pass allows: the fill

- eTIV is computed on the ARM64 machine for every baseline HC or PD scan that the harmonisation loader selects (each
  participant's earliest QC-passing, dated T1) and that has no eTIV in the laptop's table: 183 scans on 13 December,
  all PD. Inputs are the laptop's three files per scan from the 10 December archive. Same script, same settings as
  the check (`run --workers 4`).
- A scan that stops on an error is retried once, and that is logged. A scan that `talairach_afd` rejects, or that
  still fails, stays without eTIV; the harmonisation loader excludes and counts it, as its pre-registration says.
- `fill` writes the values into a copy of the laptop's table, into empty eTIV cells only. The laptop's table is not
  modified, and every other line of the copy is checked to be identical to it.
- Reported: scans filled, rejected and failed; the median eTIV of the filled scans beside the median of the same
  batch's scans that already had one (a description; no rule depends on it).
- The harmonisation test logs all of this as deviations in its own run log before it is run.

**Fail:** eTIV is not computed on the ARM64 machine, and the harmonisation test waits for `run --etiv` on the
laptop. Either way the result is reported in full, and the check is not repeated with other scans or another bar.

### What check 2 does not cover

FreeSurfer's surface stream under emulation (cortical thickness); eTIV for folders segmented on the ARM64 machine
(its `orig_nu.mgz` is not bit-identical to the laptop's); the ARM build of FSL, TrUE-Net, `eddy_cuda` and CAT12.

### Script

`scripts/check_platform_etiv.py` (`run`, `compare`, `fill`); synthetic tests in `tests/test_check_platform_etiv.py`.
The run and comparison tables hold image IDs and stay in the work folder; only aggregates are reported.

### Run log (check 2)

| Date | Step | What happened (aggregates only) |
|---|---|---|
| 2026-12-13 | **Frozen** | Rule as above; the 0.1 % bar and the fill procedure were set before the eTIV step was run on any PPMI scan on the ARM64 machine. sha256: `check_platform_etiv.py` `c3d4b43bcd79d16155b2293917c965b19a496da81dfc7eae78eb74fed63f05d7`; `pie/imaging/fastsurfer.py` `598580d366d517cb0360f36a6420f7d2bf6f66b28f6273976c5288a0bdbbf723` (unchanged). **Known at the freeze. (1) Counts** from the harmonisation loader on the laptop's table (cohort, batch and missing values only; no volume, slope, classifier or effect): 2,872 rows, 1,870 with an eTIV; 223 HC and 928 PD have a usable baseline scan; 0 HC and 183 PD lack eTIV, 180 of them in the Siemens PPMI 2.0 3 T batch. **(2) The reference,** from the laptop's files and table only: 9 of check 1's ten scans have a laptop eTIV. For all 9 the laptop's `talairach_afd` passed, the table's eTIV equals 1948106 / det of the laptop's transform (to rounding, 1e-16), and the transform was written 34 to 35 days after `orig_nu.mgz`. So **9 scans are compared**; the tenth is not run. **(3) The step on this machine,** open scans only: FreeSurfer's sample scan on 11 December, and this script on a CC0 scan and the MNI template on 13 December (33 s a scan, both accepted). **(4) Inputs:** the three input files of the 183 scans and the laptop's transforms of the 9 check scans were extracted from the archive, none missing. 9 synthetic tests pass |
| 2026-12-13 | **Run once: PASS** | **Before the run:** clean clone at the freeze commit `3b00cb6`; both sha256 re-checked, as frozen. The first launch stopped before any program started (the unit could not execute the wrapper script: a file permission). Nothing had been processed and no transform existed, and the unit was started again through `bash`. **Run:** `run --workers 4` in a unit capped at 6 GB; 9 scans in 93 s (median 31 s a scan). All 9 finished and `talairach_afd` accepted all 9. **Gate:** largest \|eTIV − laptop eTIV\| / laptop eTIV **5.8e-16** (bar 0.1 %): **pass**. eTIV is identical in 6 of the 9 scans and differs in the last binary digit in 3; the median difference is 0. **Reported without a gate:** `talairach.xfm` byte-identical to the laptop's in 0 of 9; largest difference in any transform element 1.0e-14. **Description added after the run (not in the frozen list):** each file's comment line holds the folder path, which differs between the machines, so no pair could be byte-identical. Without the comment lines, 6 of the 9 files are identical and 3 differ in the last printed digits. **Consequence:** as frozen, eTIV is computed on the ARM64 machine for the 183 baseline PD scans; that run started at 17:08 UTC. The check is not repeated |
| 2026-12-13 | **Fill** | As frozen, after the pass: `run --workers 4` in a unit capped at 6 GB, from the clean clone at `3b00cb6` (both sha256 as frozen). 183 scans in 1,453 s (median 31 s a scan, longest 47 s). **All 183 got an eTIV:** `talairach_afd` rejected none and no scan stopped on an error, so nothing was retried. `fill` wrote 183 cells into a copy of the laptop's table: 1,870 of its 2,872 rows had an eTIV before and 2,053 after; no cell that already held a value was touched. 183 lines of the copy differ from the laptop's table and every other line is identical; the other 25 tables of the folder are byte-identical copies. sha256: laptop's table `55afdb9222b23a60464376130dfc9524d7c2ac0ec434329e32e3be9eda8b395b`, filled copy `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459`. **Description (no rule depends on it):** 180 of the 183 scans are in the Siemens PPMI 2.0 3 T batch; the other 3 have no batch label and stay outside the harmonisation test. In that batch the filled scans' median eTIV is 1.626 L (quartiles 1.497 to 1.715) against 1.538 L (1.438 to 1.624) for the 123 scans that already had one (the 99 PD among them: 1.553 L). **Description added after the fill (not in the frozen list; eTIV, sex, scan year and scanner model only, no other volume and no outcome):** 69 % of the filled scans are men against 57 % of those 99, which explains part of the gap. Within sex the filled scans are still larger: men 1.671 L (n 125) against 1.596 L (n 56), women 1.481 L (n 55) against 1.462 L (n 43). The scanner models differ: 102 of the 180 filled scans are Prisma_fit (49 Skyra, 27 Prisma, 2 TrioTim); the 99 are spread over Skyra (27), Verio (25), Prisma (20), Prisma_fit (15) and others. Both groups were scanned 2020 to 2024. Check 2 rules out the machine as a cause: the laptop would have produced these values. A scanner-model effect on eTIV and a difference between the people scanned cannot be told apart here |

## Check 3: PIE's FLAIR white-matter-hyperintensity path

**Status: FROZEN 17 December 2026**, before the scans were drawn and before any PPMI FLAIR was processed on the ARM64
machine. **Run once on 18 December 2026: FAILED** (9 of 12 scans within the bar). Not to be repeated. Every number
is in the [result](#result-check-3) and the [run log](#run-log-check-3).

### Why

FLAIR WMH G1 ran on the ARM64 machine (12 December) and G2 and the cohort run on the x86-64 laptop. The G1 result
carries the caveat that the ARM64 FLAIR path was never compared with the laptop's
([preregistration_flair_wmh.md](preregistration_flair_wmh.md#run-log)). TrUE-Net WMH volume is Exploratory, but any
later FLAIR test that runs here, or mixes values from both machines, needs this answered. Check 1 does not cover it:
the FLAIR path adds DICOM conversion, SimpleITK N4 and registration, FSL's BET, FAST and FLIRT (ARM build) and
TrUE-Net inference.

### What is compared

- **Reference:** the laptop's `flair_truenet_fs/flair_features.csv` (run of 11 November 2026: TrUE-Net 2.0.2, model
  `mwsc`, FastSurfer preparation, FSL 6.0.7.23), as archived on 10 December.
- **New:** `pie.imaging.flair.process_subject`, the function the laptop's run called, with the same arguments
  (`method="truenet"`, `prep="fastsurfer"`), run here on the same inputs:
  - the same PPMI FLAIR series: the index rows the laptop's job received (that participant's selected FLAIR rows on
    the acquisition date the reference row records; their number must equal the row's `n_series`), read from the
    same two PPMI zips. Only those series are copied out of the zips, under their own names;
  - the laptop's own FastSurfer files for the T1 (`orig.mgz`, `mask.mgz`, `orig_nu.mgz`,
    `aparc.DKTatlas+aseg.deep.mgz`), from the archive, so FastSurfer (check 1) is not part of this check.
- What differs: the CPU architecture, the GPU, and the ARM builds of FSL 6.0.7.23 and of the Python stack
  (`requirements-imaging-aarch64.lock`). The FSL and TrUE-Net versions are the laptop's. PIE's FLAIR code for PPMI
  inputs is unchanged since the laptop's run (`flair.py` last changed 13 October; the one later change to
  `batch.convert_series`, 13 December, touches only BIDS input).
- No clinical, cohort or outcome variable is read.

### Scans

Twelve participants, drawn by `select` with seed 20261217 from the reference table: two in each of six cells,
manufacturer (Siemens, GE, Philips) by FLAIR type (3D, 2D). Eligible: no error, and a reference WMH volume of at least
100 mm³ (three in four of the table), so that a relative bar means something. Toshiba (14 participants) is left out.
A third scan per cell, also drawn now, is a spare: it replaces a drawn scan only if that scan's inputs are not found
in the archive or the zips. Each scan is processed twice on the ARM64 machine, as run a and run b; the gate uses
run a.

### Gate

For each of the twelve scans:

- **|WMH volume here − reference| ≤ the larger of 2 % of the reference and 5 voxels of that scan's FLAIR grid.**

**Pass:** all twelve processed on the ARM64 machine in run a, and all twelve within the bar. A scan that fails to
process here counts as a failure. If a cell has fewer than two scans with inputs (spare included), the check is
reported as incomplete, not as a pass.

Reported without a gate:

- the relative WMH difference of every scan, by cell, and how many are identical;
- white-matter volume (`wm_mm3`), lesion count, periventricular and deep WMH volumes, the FLAIR-to-T1
  registration metric and the white-matter median intensity: identical counts and largest differences;
- whether the same series was converted to the same grid (series description, shape, voxel size);
- run b against run a: how many identical, largest relative difference (same machine, same inputs);
- the GPU, the run time per scan.

### Why this bar

- Same-session rescans move automatic WMH volumes by a coefficient of variation of 2.7–3.0 % on 3D FLAIR and
  5.2–5.7 % on 2D FLAIR (two automatic methods, six patients scanned twice on each of four scanners; Guo et al.,
  Front Neurosci 2019;13:679, doi:10.3389/fnins.2019.00679, Table 2). For a pair of scans the 95 % limit of the difference is about 2.77 × CV: about 8 % (3D) and 15 %
  (2D).
- Check 1 kept the platform within about a fifth of the measure's own rescan limit. A fifth is 1.6 % for 3D and 3 %
  for 2D. One bar of 2 % is used for both: a quarter of the 3D limit, under a seventh of the 2D one.
- TrUE-Net thresholds a probability map at 0.5: a tiny numerical difference can flip a voxel near the threshold. On
  small volumes 2 % is under one voxel, so a floor of 5 voxels applies (about 5 mm³ on a 1 mm 3D grid, about 20 mm³
  on a 2D grid of 0.9 × 0.9 × 5 mm).

### Consequences

- **Pass:** the ARM64 machine may run PIE's FLAIR path (TrUE-Net, FastSurfer preparation) for pre-registered tests,
  and the G1 caveat about the platform is answered for PPMI FLAIRs. Each such test logs the machine as a deviation and
  cites this check.
- **Fail:** FLAIR tests run on x86-64. G1 keeps its caveat, now with the measured difference.
- Either way the result is reported in full, and the check is not repeated with other scans or other bars.

### What check 3 does not cover

The `fsl_anat` preparation (PIE's default for TrUE-Net, not used by the laptop's run); FLAIRs whose T1 was segmented on
the ARM64 machine; Toshiba scans; lesion maps (the laptop kept none, so no Dice can be computed).

### Script

`scripts/check_platform_flair.py` (`select`, `run`, `compare`); synthetic tests in `tests/test_check_platform_flair.py`.
The selection, series, run and comparison tables hold participant numbers and image IDs and stay in the work folder;
only aggregates are reported.

### Result (check 3)

`compare` was run once on 18 December 2026, from the clean clone at `898b7c0`, with both frozen hashes matching.
Result file sha256 `086514af…` (whole in the run log).

**Verdict: fail.**

- The check was complete: all six cells were filled with their two drawn scans, and no spare was used.
- All 12 scans processed in run a, and each was converted from the same series to the same grid as on the laptop.
- 9 of 12 were within the bar. 2 were identical, both GE. For 3 the bar was set by the 5-voxel floor.

**WMH difference from the laptop, by cell** (smaller and larger of the two scans):

| Cell | Smaller | Larger |
|---|---|---|
| GE 2D | 0 | 0.35 % |
| GE 3D | 0 | 0.06 % |
| Philips 2D | 0.49 % | **25.2 %** |
| Philips 3D | 0.06 % | **2.6 %** |
| Siemens 2D | 0.24 % | **21.4 %** |
| Siemens 3D | 0.09 % | 0.30 % |

- The median difference was 0.27 %.
- The laptop's WMH volumes for the twelve ran from 103 to 8,857 mm³.

**The three scans outside the bar:**

| Cell | Here against the laptop | Voxels | Laptop's volume | Lesion count |
|---|---|---|---|---|
| Philips 2D | +175 mm³ (+25.2 %) | 90 | third quarter of the laptop's table | +2 |
| Siemens 2D | +22 mm³ (+21.4 %) | 6, against the floor of 5 | lowest quarter | +1 |
| Philips 3D | −59 mm³ (−2.6 %) | 59 | highest quarter | +10 |

**Reported without a gate:**

| Measure | Identical on both machines | Largest difference |
|---|---|---|
| White-matter volume | 12 of 12 | 0 |
| Lesion count | 6 of 12 | 10 lesions |
| Periventricular WMH | 3 of 12 | 155 mm³ (24.8 %) |
| Deep WMH | 5 of 12 | 20 mm³ (29.4 %) |
| FLAIR-to-T1 registration metric | 0 of 12 | 7.1e-5 (0.034 %) |
| White-matter median intensity | 2 of 12 | 0.42 % |

- **Run b against run a:** 12 of 12 identical. This machine repeats itself exactly.
- **GPU and time:** NVIDIA RTX Spark N1X (PyTorch 2.7.1, CUDA 12.8). A scan took 39 to 152 s (median 126 s); the
  two runs together took 42 min.
- **Logging gap:** the job's log line for `nvidia-smi` failed (not on the service's path), so the GPU comes from
  PyTorch's report.

**Where the difference arises** (exploratory, after the result; script and output in the work area):

- In the three scans outside the bar, the registration metric agrees with the laptop's to within about 2e-8, and
  the white-matter median intensity is identical.
- The one scan whose registration moved most (7.1e-5) is within the bar (0.49 %).
- So the divergence arises after registration, in FSL's preparation or in TrUE-Net's inference on the other GPU.
- Whole lesions appear or vanish (+2, +1 and +10 in lesion count), so this is not only single voxels near the 0.5
  threshold.
- Neither machine kept intermediate files, so the step cannot be named from these runs.

**Consequences, as fixed in advance:**

- FLAIR tests run on x86-64.
- G1 keeps its platform caveat, now with the measured difference. G1's shortfall was:
  - volumes about half the manual ones;
  - Dice 0.06 below its bar.
- The platform difference measured here:
  - moved WMH in both directions;
  - had a median of 0.27 %.
- A difference of that kind is unlikely to account for G1's shortfall. A lesion-level comparison between the
  machines was not possible, because the laptop kept no lesion maps.
- The check is not repeated with other scans or other bars.

### Run log (check 3)

| Date | Step | What happened (aggregates only) |
|---|---|---|
| 2026-12-17 | **Frozen** | Rule as above (WMH volume within the larger of 2 % and 5 voxels, every scan; twelve scans in six cells). sha256: `check_platform_flair.py` `5c5e4de108c3e0fdd416099c77e30ebe845fbc4d5b826de9f3ffccb9657b6c5d`, its test `d8546b9df9e15101cf55ed84f0c87a331ce44ce389957aeef4f8c6b2fefd5982`; `pie/imaging/flair.py` unchanged since G1 (`7ca4bc11…`). **Read before the freeze**, from the laptop's tables: column names and counts only (1,340 rows; 1,337 without error, all TrUE-Net 2.0.2 `mwsc` with the FastSurfer preparation and FSL 6.0.7.23; 510 Siemens, 475 GE, 338 Philips, 14 Toshiba; 852 3D, 485 2D), the quartiles of the WMH volume (to set the 100 mm³ eligibility floor: lower quartile 119 mm³) and the names of the two zips. The scans have not been drawn and no PPMI FLAIR has been processed on the ARM64 machine. **Synthetic dry run** (made-up tables through `select` and `compare`): it found that an empty error cell read back from CSV counted as an error; fixed before the freeze, with a test (7 tests pass). Pre-flight on the ARM64 machine: `truenet_env` passes; dcm2niix v1.0.20260724 (ARM build). The run waits for the GPU: it starts after the open-data processing run ends |
| 2026-12-17 | **Scans drawn, inputs copied** | `select` run once, from an export of the freeze commit `4687f04` (script sha256 as frozen): 1,036 of the 1,340 reference rows eligible; 12 drawn and 6 spares, three per cell in all six cells; 20 FLAIR series rows in the two zips, and every drawn scan's series count equals its reference row's `n_series`. Copied on the Windows side straight into the Linux file system: the 20 series out of the two PPMI zips under their own entry names (2,211 files; no series empty) and the 72 FastSurfer files (4 per scan for all 18) out of the laptop's archive (bsdtar, 539 s, no error). All 18 scans have complete inputs, so no spare will be used. No FLAIR has been processed. The selection table holds each drawn scan's reference WMH volume (the eligibility rule uses it); none was printed or looked at. The run starts after the open-data processing run ends (unit `chain-flair-platform` waits for it) |
| 2026-12-18 | **Run** | Started by the waiting unit when the open-data run ended: 07:07 UTC, unit `pie-flair-platform` (memory capped at 10 GB), from the clean clone pulled to `898b7c0` (no local change). Before the start, the chain checked both frozen hashes and found every input: FastSurfer files 72 of 72, zips 2 of 2. The job logged the sha256 of `check_platform_flair.py` and its test (as frozen), `flair.py` `7ca4bc11…` (unchanged since G1), `batch.py`, `convert.py`, `dwi.py`, `datscan.py` and `freesurfer.py`. FSL 6.0.7.23, truenet 2.0.2, dcm2niix v1.0.20260724, PyTorch 2.7.1 with CUDA. Run a: 12 of 12 processed, 0 errors; run b: 12 of 12, 0 errors; exit 0 at 07:49 UTC. No spare used, no machine event, no re-attempt. The `nvidia-smi` line failed (not on the service's path); the GPU is recorded from PyTorch |
| 2026-12-18 | **Compared, once** | `compare` from the clean clone at `898b7c0`, both frozen hashes matched; exit 0, nothing on stderr. Result file sha256 `086514afe8a6e6b558134c75cdf4983eebe7584fbdfd82eed617c84bdb64ddf0`, made read-only. **Verdict: fail**: 9 of 12 within the bar, largest difference 25.2 %, median 0.27 %. [Result](#result-check-3) |
| 2026-12-18 | **Explored after the result** | Not pre-registered. The scans outside the bar were described without identifiers: absolute difference in mm³ and voxels, the quarter of the laptop's table that the reference volume falls in, and the change in lesion count, registration metric and white-matter median. Nothing was re-run; the verdict is unchanged |
