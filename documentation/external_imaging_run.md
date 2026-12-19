# Independent imaging studies · reproduction and activation

Read [the 18 December protocol](preregistration_external_imaging_20261218.md) and [the separate SDSU registration](preregistration_sdsu_20261218.md) first. These are research scripts. No PPMI data or production updates are needed. The open pilots use public releases. Access to restricted datasets must be obtained separately through each provider.

## Record and integrity

Run the commands from the PIE repository root. The study used baseline `f1c476c` plus the study scripts. The identifiers below refer to a separate local Git record that captured protocols, code snapshots and checksums. They are not revisions in this repository. No independent service certified their timestamps.

| Eastern time on 18 December 2026 | Local revision | Event |
| --- | --- | --- |
| 08:39:02 | 068e44c | Registered the three methods and first two open panels after metadata and file integrity checks |
| 08:39:26 | Processing log | Started the open panels with aging T1 first |
| 08:43:29 | e0f76a2 | Locked pilot scoring after four synthetic tests |
| 08:46:52 | 84757b7 | Registered SDSU before its image transfer and any outcome review |
| 08:52:25 | 7c00c5e | Locked other scorers and recorded weights after 23 automated tests |

Record protocol, code, input and weight checksums before processing. The original weight check used the FSL fsl-truenet_data 2508.0 release. The [preflight](imaging_external_methods.md#flair-runtime-check) verifies the reference configuration. File identity alone cannot establish whether training and evaluation cohorts overlap.

No earlier use of ds003592, ds003011 or ds005664 surfaced in the project files, available validation inventories or Git history checked by name and accession. A search for prior use cannot exclude every common participant or training case. Prior challenge images, PPMI including reservations, the prior Emory neuromelanin archive, ON-Harmony, PAN and DLBS were excluded. The Spreng metadata also exclude people identified as overlapping ds000210. No cross-study re-identification was attempted.

## Open panels

Use Linux, PIE's imaging environment and a writeable private scratch folder. The open pilots used Python 3.12.3, NumPy 2.3.5, pandas 3.0.3, SciPy 1.15.3, nibabel 5.4.2, PyTorch 2.7.1+cu128, FastSurfer 2.6.0-dev0 source, FSL 6.0.7.23, TrUE-Net 2.0.2, and for SDSU the FreeSurfer 7.4.1 Talairach tools via FEX. Configure `PIE_FASTSURFER_HOME`, `PIE_FASTSURFER_PYTHON`, `FASTSURFER_HOME`, `FSLDIR`, `TRUENET_PRETRAINED_MODEL_PATH`, `PIE_FREESURFER_HOME` and `PIE_FS_LICENSE` to the corresponding installations. Follow the software licences. The package includes no proprietary files or credentials. Activate the imaging Python and define `RUN` as an empty private directory. Do not overwrite a previous experiment.

```bash
set -eu
umask 077
export PYTHONPATH=.:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider tests/test_external_*.py tests/test_imaging_followup.py
mkdir -p "$RUN"
python scripts/external_open_inputs.py inventory "$RUN"
python scripts/external_sdsu_inputs.py inventory "$RUN/sdsu"
echo "707eb25ef706dba51dfe196a86969c68e43aaba2460bad258cbd23bd4344a4c1  $RUN/selection.json" | sha256sum -c -
SDHASH=eb72ee6d2d59758820d3d070628c6faa63118b593a9aa0c67f9b0cc53a67b86a
echo "$SDHASH  $RUN/sdsu/selection.json" | sha256sum -c -
python scripts/external_open_inputs.py fetch "$RUN"
python -u scripts/external_process.py "$RUN" > "$RUN/process.log" 2>&1
python -u scripts/external_sdsu_inputs.py process "$RUN/sdsu" --sha256 "$SDHASH" > "$RUN/sdsu/process.log" 2>&1
python scripts/external_pilots.py "$RUN" > "$RUN/pilots.json"
python scripts/external_travellers.py sdsu "$RUN/sdsu" > "$RUN/sdsu.json"
```

The actual jobs interleaved batches using one shared GPU lock. Serial execution above avoids resource contention. Two CPU workers per stream performed completion and statistics, with a separate two-worker pool for FLAIR using CPU TrUE-Net. Segmentation used CUDA batch size four. Mask and aseg were recomputed or checked before statistics. QC uses PIE's numerical T1 checks and all 15 reliability volumes. No external visual QC file was supplied. The script verifies mask geometry, seed containment, recorded volumes and source hashes. Technical failures remain in counts. If a command exits with a processing failure, retain logs, review the registered retry rule, and still run the appropriate scorer for attrition. Do not silently renew selection if public objects change.

The public S3 bucket is live. Fixed selection digests identify exact keys, sizes, ETags and selected metadata. The dataset_description fields for the first two panels refer to earlier versions than the currently indexed pages. The accessions and digests, rather than a claimed identity with a later snapshot, define these inputs. Each numbered tag is local to one study. No individual selection files, NIfTI data or measurements are distributed. The inventory scripts reconstruct the original order if the public objects are unchanged.

Public credits include [Spreng et al., ds003592](https://openneuro.org/datasets/ds003592), [study description](https://www.nature.com/articles/s41597-022-01231-7), [Hawco et al., SPINS ds003011](https://openneuro.org/datasets/ds003011), [SPINS paper](https://doi.org/10.1016/j.pscychresns.2018.06.004) and [Hau, Scarlett and Campos, SDSU-TS ds005664](https://openneuro.org/datasets/ds005664/versions/1.0.0). The three bucket metadata files declare CC0.

## Emory confirmation

Use the registered native x86-64 profile with verified weights. Emulation is outside this protocol. The prediction CLI refuses other reported architectures. The candidate is computed on the raw native FLAIR grid using `apply_wmh_boundary.py`. A custodian must check independence, one person per examination, split, provenance, mask coding and label generation, and document these checks before signing off on the manifest. A JSON flag alone is insufficient evidence.

Use an empty `E` folder with `scans/CASE_T1w.nii.gz`, `scans/CASE_FLAIR.nii.gz` and `manifest.json`. The latter has `release` equal to `10.5281/zenodo.18339994`, a `provenance_record` identifier, and verified Boolean fields `independent_of_pie`, `independent_of_training`, `manual_reference_verified`, `published_split_verified`, `native_inputs_verified`. Each element of the `cases` array has `case`, `vendor` (GE or Siemens), `split` (test), `t1_sha256`, `flair_sha256` and `label_sha256`. Keep `LABELS/CASE.nii.gz` concealed in a separate location. Require custodian digests of exact files. Native image and mask grids must agree directly. If preprocessed annotation geometry differs, stop and prospectively resolve it with the custodians.

```bash
python scripts/external_flair_primary.py predict "$E" "$MANIFEST_SHA"
# Preserve the predictions.json digest in an independent record before joining labels.
python scripts/external_flair_primary.py score "$E" "$MANIFEST_SHA" --labels "$LABELS" --prediction-sha256 "$PREDICTION_SHA"
```

Use the same CPU/GPU path as the reference deployment. The CLI checks inventory and output hashes. It cannot attest to physical architecture, data-use rights or independence. The synthetic regression suite tests geometry, technical failures, false-positive volume, input checks and the full 10,000-draw scorer. It cannot validate model accuracy.

## SRPBS comparison

See the [eligibility decisions and results](srpbs_validation.md) and [import and verification instructions](imaging_external_methods.md).

Use the [DecNef travelling dataset](https://bicr-resource.atr.jp/srpbsts/) after institutional registration. Freeze the nine-person common set and acquisition order from the metadata, log unstable machines, and run the same verified T1 path with eTIV. Archive selection and QC records. Export one row per retained person and scanner, with `sub`, `scanner`, `age`, `sex` coded 1 for male and 0 for female, `eTIV` in cubic millimetres, `qc_pass` as 1/0 and the 91 PIE columns in `analyse_harmonisation_ppmi.FEATURES`. Use study codes only. Stop if the registered panel is incomplete. Lock the table and check the columns against source exports.

```bash
python scripts/external_travellers.py srpbs "$PANEL_CSV" --sha256 "$PANEL_SHA"
```

The bootstrap resamples nine people with multinomial counts. A unique count vector is evaluated once and receives its observed multiplicity. Every copy of a held-out person stays out of the fit. Scanners and visits do not inflate the participant count.

## Independent neuromelanin replication

No eligible cohort has been activated. Freeze the study-specific release addendum before opening measurements, including provenance, diagnosis, sequence, eligibility, blinding and orientation checks. Use PIE v7 acquisition processing, original averaging, `nm_template syn` and `nm_native --snceg` with the pinned snceg weights. Confirm that positive asymmetry means greater left signal for each modality with a known-side control. Do not choose orientation from correlation. Use the postcommissural putamen with cerebral white matter as reference on a common scale. PET and other sequences need their own prospective studies.

Store three files in a restricted folder `N`. Use the same opaque person code and consistently shifted ISO calendar day values in both tables.

- `nm.csv` contains `person,diagnosis,manufacturer,sequence,complete,mri_day,shape,voxel_mm` and all `CHECKS` and `NM` columns in `external_neuromelanin.py`. Use PD, Siemens, 2D_GRE_MT and 1 for eligible completed scans. Record three spatial dimensions as x-separated triples. Keep all relevant visits and failures for eligibility counts.
- `spect.csv` contains `person,spect_day,valid,POSCOMMISSURAL_PUTAMEN_L_REF_CWM,POSCOMMISSURAL_PUTAMEN_R_REF_CWM`. Keep the source spelling. Establish valid=1 by blinded QC.
- `release.json` contains `study`, `addendum_commit`, both file SHA256 values under their exact file names and the verified flags listed by `load` in the script. Lock its digest and provenance record before merging the tables.

```bash
python scripts/external_neuromelanin.py "$N" "$RELEASE_SHA"
```

The scorer uses one first eligible MRI per participant and the nearest valid SPECT within 180 days. Same-day duplicates at the chosen visit are ambiguous. It rejects an unverified release, computes paired bootstrap intervals with reranking for ties, and reports the 90-day analysis. All numerical pass indicators require independent provenance review. Screen results alone cannot change PIE's validation register.
