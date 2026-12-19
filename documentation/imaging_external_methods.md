# Native WMH masks and paired scanner calibration

These are opt-in research features. Existing PIE IDP columns, clinical defaults and validation decisions are unchanged. The [independent imaging record](external_imaging_results.md) explains the limits of the pilot evidence. Frozen study code remains separate for exact reproduction. New consumers can import PIE without adding the scripts folder to their path.

For positive regional MRI volumes, see the [paired log ComBat API, diagnostics and literature review](volume_combat.md) and the [follow-up protocol](preregistration_volume_combat.md).

## FLAIR runtime check

Run the following from the PIE checkout in the imaging Python environment intended for the study.

```bash
python -m pie.imaging.wmh preflight
```

The same report is available from `pie.imaging.wmh_runtime.preflight()`. It needs no scan, licence contents or participant table. Exit 0 indicates a match to the reference profile. Exit 1 lists discrepancies. The comparison covers the reported Linux architecture and possible ARM emulation, Python and imaging package versions, expected FSL and FastSurfer tools, CUDA visibility and seven file checksums. See `wmh_runtime.REFERENCE_VERSIONS` and `REFERENCE_FILES`. The reference used native x86-64, Python 3.12, GPU FastSurfer, FSL 6.0.7.23 and TrUE-Net 2.0.2. A match checks configuration only. Output equivalence, training provenance and authorized access require separate verification.

The check uses the paths configured for PIE. Set `PIE_FASTSURFER_PYTHON`, `PIE_FASTSURFER_HOME`, `FSLDIR` and `TRUENET_PRETRAINED_MODEL_PATH` before starting Python. Make sure the temporary directory has no spaces. The checks compare the registered profile, so a mismatch flags a difference for investigation even if the alternate environment can produce exploratory results.

## Native-grid masks

```python
from pie.imaging import wmh

summary = wmh.predict(
    "scan_FLAIR.nii.gz", "new_masks", fastsurfer_dir="fastsurfer/scan"
)
```

For an already available binary prediction on the native grid, supply `seed="seed.nii.gz"` in place of `fastsurfer_dir`. The CLI is `python -m pie.imaging.wmh predict --flair scan_FLAIR.nii.gz --out new_masks --fastsurfer-dir fastsurfer/scan`. Use a fresh directory and the matching FastSurfer subject folder with verified segmentation, mask and bias-corrected T1. Outputs are `seed.nii.gz`, `candidate.nii.gz` and `summary.json` with millilitres and input hashes. A failed run may leave an incomplete output folder. A complete summary is written last.

For arrays, `wmh.grow_boundary(raw, seed, spacing_mm)` returns two boolean arrays, the expanded mask and the distance envelope. It uses a 4 to 12 mm shell of finite positive raw FLAIR intensities, a median plus 2.5 robust-SD threshold and 26-connected propagation within 3 mm of the input mask. A shell with fewer than 100 voxels or an empty seed leaves the mask unchanged. Spacing follows array axes. `wmh.native_grid` accepts axis flips or permutations and rejects shifts larger than 0.001 in affine coefficients. No interpolation is used. The candidate can expand false positives and cannot start a missed disconnected lesion.

The [registered Emory experiment](preregistration_external_imaging_20261218.md) uses its original prediction and scoring snapshots, including its original affine comparison. This package API adds stricter input checks for new callers. Do not substitute it for a registered locked executable without documenting that change prospectively.

## Preparing a travelling-subject release

For a study with a known roster, use `pie.imaging.travelling.select_travelling_t1(acquisitions, participants, identity=[...])`. Supply one row per available T1 and the full roster from the study. The scanner column must identify the actual instrument at a site. Stable instrument and protocol fields belong in the identity list. PIE takes all complete, stable scanners and selects the earliest numeric acquisition day within person and scanner. It breaks ties by basename. Eligibility never depends on a segmentation, QC score or measured volume. The result includes an exclusion reason per dropped scanner.

The [SRPBS travelling-subject release](https://bicr-resource.atr.jp/srpbsts/) has a dedicated importer for the December 2024 archive. Registration and the repository's noncommercial research, distribution and acknowledgement terms apply. Keep all archives, logs, scans, ledgers and participant tables inside the approved local environment and outside source control.

Run this in the Linux imaging environment, with a new destination inside a private existing directory.

```bash
umask 077
python -m pie.imaging.srpbs "$ARCHIVE" "$PANEL"
```

PIE checks the distributor's MD5 before decompressing any scans, records a SHA-256 digest and reads the archive without extracting arbitrary paths. It checks matching images, sidecars and sessions, then selects from actual T1 acquisitions. It reports discrepancies with the MRIQC index without using those scores to choose scans. Functional and field-map data stay in the archive. Only the selected structural images, private selection ledger and aggregate audit are retained in the destination.

SRPBS site codes identify scanner slots. Session manufacturer, model and coil plus T1 sidecar manufacturer, model, serial number and field strength must be consistent. The serial number is used for comparison only. The audit flags variation or gaps in timing, flip angle, software version and scanning sequence separately. Review these flags before any inference. A timing difference alone cannot establish a change of device. Cross-check against the [travelling study's scanner definitions](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000042). The metadata cannot prove absence of an undocumented scanner replacement. A changed release requires review, including the supplied checksum and allocation.

PIE compares uncompressed voxel payloads as well as file hashes. A shared device or a repeated array under different scanner codes makes the affected codes ambiguous. Reuse across participants stops staging. The candidate ledger is provisional until the protocol audit. A scanner spanning different software versions, sequence families or flip angles cannot provide a single calibration in this study.

Before processing, preserve the candidate SHA-256 independently from the working directory. After reviewing the audit, use `lock_srpbs_protocols` once to create `locked.json` and record the returned locked SHA-256 independently. Use the already frozen T1 batch procedure and the original 91 feature names. This example assumes the project root and its scripts directory are on the Python path.

```python
from pathlib import Path
from pie.imaging.srpbs import lock_srpbs_protocols
from pie.imaging.travelling import verify_travelling_selection, travelling_volumes
from external_sdsu_inputs import process
from external_travellers import FEATURES

panel = Path(panel_directory)
lock = lock_srpbs_protocols(panel, selection_sha256)
print(lock)
```

After recording the lock, verify the scans against the preserved digest before inference.

```python
rows = verify_travelling_selection(panel, locked_sha256, ledger="locked.json")
if not all(row["staged"].endswith("_T1w.nii.gz") for row in rows):
    raise ValueError("The batch procedure expects compressed T1 images")
process(panel, rows)
volumes = travelling_volumes(panel, locked_sha256, FEATURES, ledger="locked.json")
volumes.to_csv(panel / "features.csv", index=False, mode="x")
```

The frozen processing function takes a scan folder and a list of tags. Calling it directly reuses the GPU segmentation, volumetry and eTIV procedure without running a different cohort's download command. Use a clean subject directory for each new panel. The feature collector retains failed rows with a QC reason. Any failed scan leaves the confirmation incomplete. Never substitute a repeat after observing QC. For a complete, independently checked table, follow the [registered SRPBS scoring instructions](external_imaging_run.md#srpbs-comparison).

## Paired scanner calibration

```python
from pie.imaging.scanner_offsets import fit_scanner_offsets

fit = fit_scanner_offsets(
    travellers, ["vol_Left_Putamen", "vol_Right_Putamen"],
    subject="participant", scanner="machine_protocol"
)
corrected = fit.apply(held_out)
```

Give each distinct machine and acquisition protocol its own stable code. Fit separately inside every training fold. Use one row per training participant per scanner. The method averages each participant’s deviations from their own mean log volume, then divides new observations by the exponential of the scanner-specific shift. It requires positive, finite features. It rejects unbalanced training data, duplicate cells, unknown scanners and participant overlap. A single new scan can be transformed without any second scan of that participant. Fitted objects retain study codes for the overlap check and belong in the approved environment.

This approach reduced variation for four of seven structures in three SPINS travellers. Caudate, hippocampus and lateral ventricles worsened. The separate SDSU-TS test stopped after a segmentation failure. In the [independent SRPBS study](srpbs_validation.md), all 54 scans passed QC and offsets reduced variation relative to unadjusted measurements in all seven structures. Only 8,898 of 10,000 bootstrap draws were estimable, below the required 9,500. Superiority over ComBat remains unconfirmed. Use machine-specific calibration and report variation and preservation of anatomical differences separately.
