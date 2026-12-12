# Pre-registration: FastSurfer segmentation on the ARM64 machine against the x86-64 reference

**Status: FROZEN 12 December 2026**, before any comparison scan was segmented on the ARM64 machine and before the
selection was drawn. The rule, the script and its hash are below; the result goes in the [run log](#run-log).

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
