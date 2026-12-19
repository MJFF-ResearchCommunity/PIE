# Reproducing the exploratory imaging follow-up

These research scripts run from the PIE repository root at baseline 898b7c00d001250172081cdf48fc9a35dd987a7a plus the accompanying files. No installed defaults or original tests have been changed. The [study report](imaging_followup.md), [local plan](imaging_followup_plan.md) and [additional plan](imaging_followup_addendum.md) describe the questions. Reproduction on the same images cannot supply fresh evidence.

## Environment

The analysis used CPython 3.12.3, NumPy 2.3.5, SciPy 1.15.3, pandas 3.0.3, nibabel 5.4.2, DIPY 1.12.1, scikit-learn 1.8.0 and pytest 9.1.1. Activate the existing PIE imaging environment. Restrict numerical threads for repeatability.

```bash
export PYTHONPATH=.:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_imaging_followup.py
```

## Inputs

Use authorised local copies and an empty output directory. Never check images, masks, participant tables or log files with paths into source control.

- `G1` contains `wmh2017/test` and the original prediction folder (`G1_WORK`) with `pred` and `wmh_g1_metrics.csv` from the completed [G1 run](preregistration_flair_wmh.md). [WMH Segmentation Challenge](https://doi.org/10.34894/AECRSD), UMC Utrecht and partners, CC BY-NC 4.0. Original predictions are native binary masks before evaluation removes label 2. The binary mask used for a T1 QC gallery is unsuitable.
- `PPMI` is the study-data folder. The September 2026 release supplied demographics, participant status, genetic consensus, polygenic scores and Xing quantification and reads. Legacy Invicro SBR and visual tables were dated 18 March 2025. Some files are loaded by shared utilities without entering these tests. Obtain PPMI data through the [study](https://www.ppmi-info.org/access-data-specimens/download-data).
- `NM` is the existing nm_r1_v7 folder containing nm_features.csv and nm_native_features.csv. `DWI` is the multi-shell dwi_fw folder with the final dwi_features.csv. The input contained 708 unique people. Use the full table including unsuccessful rows.
- `T1` contains the 13 December derived_filled fastsurfer_idps.csv. Keep the same QC and optional visual rating state. `TRAVEL` is the ON-Harmony study root with `data/ds004712` and `work/ds004712`. Use the same sessions, participant metadata and baseline PIE measurements. [OpenNeuro ds004712](https://openneuro.org/datasets/ds004712) is separate from PPMI.
- `OUT` is a new folder. The scripts reject an existing result file. Retain the generated input digests with each run. The ON-Harmony T1 and scanner experiments used the same two derived tables.

## Reproduction commands

```bash
python scripts/imaging_wmh_boundary.py --data "$G1/wmh2017" --work "$G1_WORK" --out "$OUT/wmh.json"
python scripts/imaging_paired_followup.py nm --input "$NM" --ppmi "$PPMI" --out "$OUT/nm.json"
python scripts/imaging_paired_followup.py dwi --input "$DWI" --ppmi "$PPMI" --out "$OUT/dwi.json"
python scripts/imaging_paired_followup.py t1 --input "$T1" --ppmi "$PPMI" --travelling "$TRAVEL/work/ds004712" --out "$OUT/t1.json"
python scripts/imaging_scanner_followup.py --data "$TRAVEL/data" --work "$TRAVEL/work" --out "$OUT/scanners.json"
```

All result fields called `advance` refer to the decision to investigate further. No flag authorises clinical use or changes a PIE validation status. The T1 historical benchmark check in the original JSON is represented as numeric zero for false. The absolute ICC is computed on raw mL. Marginal G1 intervals use the original script's seed 20261015. Other intervals use 20261217. The paired diffusion bootstrap uses multinomial frequencies within group and stratum, so its interval for the old marker can differ slightly from the historical one.

## Application to new scans

The isolated application utility does not access reference labels. The two lines below illustrate alternative sources of the seed mask. Both outputs are local research data and must be stored with the same protections as the inputs.

```bash
python scripts/apply_wmh_boundary.py --flair "$RAW_FLAIR" --seed "$NATIVE_BINARY" --out "$NEW_MASK_DIR"
python scripts/apply_wmh_boundary.py --flair "$RAW_FLAIR" --fastsurfer "$FS_SUBJECT" --out "$OTHER_NEW_DIR"
```

The FLAIR input must be a 3D NIfTI with millimetre units and orthogonal axes. The first mode accepts only exact grid matches up to permutations and flips. Supply a genuine mwsc, FastSurfer-prepared, WM-masked, 0.5 threshold mask from that scan. It cannot verify the source of an arbitrary binary image. The second mode requires an existing FastSurfer subject folder with completed N4 preprocessing, FSL and TrUE-Net with the same mwsc weights. Set FSLDIR and TRUENET_PRETRAINED_MODEL_PATH as for PIE. Each run writes the native seed, candidate mask and volume summary in a new folder.

Check the input volumes visually for alignment, artifacts, other pathologies and missing coverage. No-seed cases remain empty. The procedure may grow into bright non-WMH tissue. No current code maps this candidate into the validated feature table. Before testing G2, create separately versioned features from regenerated masks and retain the original QC, batch and cohort covariates. Do not relabel these volumes as the old G2 method.

## Audit trail

The targeted regression selection passed 88 tests. Two dependency checks skipped in that environment then passed with the local TrUE-Net weights and the authors’ CovBat reference. The final follow-up test file passed all 10 checks, including the eight already in the regression selection. In a separate utility check, FSL and real TrUE-Net weights ran on a synthetic FLAIR formed from an open T1 scan with an existing FastSurfer segmentation. Reusing the resulting seed produced exactly the same candidate mask. Both image grids matched and all seed voxels were retained. This tests the application path only.

The experiments followed a local pre-outcome plan, then an addendum written after seeing the first four outcomes. Both use data previously studied in PIE. The addendum changes the scanner question to within-person precision in a complete travelling panel. The frozen analyses supplied reusable functions, grouping rules and benchmarks. No code in the old preregistrations was edited. The three new real-data analysis programs were checked on synthetic inputs first. Numerical precision and array ordering can change the last digits. Tests with synthetic inputs are engineering checks only.
