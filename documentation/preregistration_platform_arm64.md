# Pre-registration: FastSurfer segmentation on the ARM64 machine against the x86-64 reference

**Status: FROZEN 12 December 2026**, before any comparison scan was segmented on the ARM64 machine and before the
selection was drawn. **Run once on 12 December 2026: PASSED** (lowest Dice 0.99983 against the 0.99 bar; largest
volume difference 0.20 % against the 1 % bar). The rule, the script and its hash are below; every number is in the
[run log](#run-log).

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
