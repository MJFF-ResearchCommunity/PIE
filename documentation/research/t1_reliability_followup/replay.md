# Reproducing the T1 follow-ups

[Protocols and history](README.md) · [Explanation of the methods](methods.md)

The [local study record](history.txt) captures the order in which protocols, inputs, code and predictions were fixed. It has no independent timestamp. The public repository includes the study scripts, tests and checksums. The original images, participant-level tables, fitted models and predictions are excluded.

## Synthetic tests and integrity checks

Use Python 3.12 with PIE’s imaging dependencies. Run the following from the repository root in a POSIX shell. The tests require no participant data or model downloads. The checksum manifest covers the two protocols, study-specific code, tests and aggregate JSON in the original analysis. Check an LF checkout because the hashes cover exact bytes.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REG="$PWD/documentation/research/t1_reliability_followup/checksums"
sha256sum -c --quiet "$REG/study.sha256"
python -m pytest -q tests/test_icv_reliability.py tests/test_motion_calibration.py \
    tests/test_calibrate_clinical_motion.py tests/test_threshold_audit.py
```

## Requirements for study replay

The remaining commands are for authorized researchers with the original inputs, including historical PIE outputs. Use new private directories outside this checkout. Exact replay requires the same input bytes, file names and derived tables. A different software version, compression setting or table serialization can change digests. If a check fails, stop and investigate. For an independent replication, specify a new study and record new checksums at each stage before proceeding. Keep the original checksums unchanged.

## Visit and scanner study

ONH is a local directory containing the original 2.0.1 T1 release under `data/ds004712`, its frozen `listing/sha256_local.txt` and the matching historical PIE outputs under `work/ds004712`. The [original ON-Harmony protocol](../../preregistration_travelling_onharmony.md) describes acquisition and the older eTIV run. Confirm all manifest entries before staging. Set VOL to the new private volume folder.

```bash
: "${ONH:?Set ONH to the approved ON-Harmony root}"
: "${VOL:?Set VOL to a new volume work directory}"
(cd "$ONH/listing" && sha256sum -c --quiet "$REG/onharmony.sha256")
(cd "$ONH/data" && sha256sum -c --quiet "$ONH/listing/sha256_local.txt")
(cd "$ONH/work/ds004712" && sha256sum -c --quiet "$REG/comparator.sha256")
python scripts/collect_icv_repeats.py prepare "$ONH" "$VOL"
(cd "$VOL" && sha256sum -c --quiet "$REG/selected.sha256")
```

Use a licensed FreeSurfer 7.4.1 installation on each worker. Set FREESURFER_HOME and FS_LICENSE before launching either worker. Worker 0 also uses SYNTH_PY pointing to its isolated TensorFlow runtime. Worker 1 uses the original FreeSurfer wrapper. Each worker needs only its private input directory with its inputs.json and the measurement software. All scans for a person stay on a single worker. If using separate systems, transfer only authorized inputs through approved storage, verify them again and return the two sealed measurement files privately to their corresponding VOL subdirectories.

```bash
(cd "$FREESURFER_HOME" && sha256sum -c --quiet "$REG/synthseg.sha256")
export TF_NUM_INTEROP_THREADS=1
TF_NUM_INTRAOP_THREADS=6 python scripts/collect_icv_repeats.py measure "$VOL/worker0" --worker 0 --python "$SYNTH_PY"
TF_NUM_INTRAOP_THREADS=12 python scripts/collect_icv_repeats.py measure "$VOL/worker1" --worker 1
python scripts/score_icv_repeats.py "$ONH" "$VOL" "$REG/volume-lock.json"
```

The first runner uses the installed Python entry point and the second the distributed shell launcher. A per-case completion file checks the source, segmentation and soft volumes on resume. Record partial outputs and inspect only infrastructure errors before retrying identical inference. Freeze the SHA-256 of roster.json and both worker measurements.json files under keys roster, worker0 and worker1 before scoring. A different operating system, software build or compressed image header can change the hashes.

## Clinical motion study

SOURCE contains the earlier private clinical archive directory and the locked T1w and T1ce prediction tables from the [original 3D study](../../clinical_t1_validation.md). To rebuild the earlier study, see the [MR-ART protocol](../../preregistration_t1_review.md) and the [3D clinical protocol](../../preregistration_clinical_t1.md). The acquisition and scoring scripts are in `scripts/`. Never use the 3D data as new test material. Set SLICES to a separate private folder on a sparse-file-capable filesystem. The directory index describes a 17 GB ZIP. The fetcher stores selected byte ranges in a sparse local archive and verifies the 2,576 reconstructed files.

```bash
: "${SOURCE:?Set SOURCE to the locked prior clinical directory}"
: "${SLICES:?Set SLICES to a new clinical work directory}"
(cd "$SOURCE" && sha256sum -c --quiet "$REG/clinical_prior.sha256")
python scripts/clinical_slice_inputs.py inventory "$SOURCE" "$SLICES"
(cd "$SLICES" && sha256sum -c --quiet "$REG/selection.sha256")
python scripts/clinical_slice_inputs.py fetch "$SOURCE" "$SLICES" --jobs 4
for phase in measure fit predict ratings score
do
    python scripts/calibrate_clinical_motion.py "$phase" "$SOURCE" "$SLICES" --lock "$REG/motion-lock.json" --jobs 2
done
```

This loop is for exact replay of a completed study. Each new study needs a separate prospective stage lock. The JSON keys selection, files, measurements, fit and predictions contain the SHA-256 of the corresponding private JSON files in SLICES. The ratings key contains 2D and 3D hashes of the two original TSVs. Record each stage before proceeding. Never open ratings or join test labels before sealing predictions. The published aggregate report contains numerical thresholds, without individual scores or fitted coefficients. Cutoff values are only interpretable together with their frozen scoring models and acquisition protocols.
