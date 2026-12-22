# Methods and reproduction

The [primary plan](plan.md) was committed to a local study history before computing the human endpoints. It has no independent timestamp. Source selection used public descriptions, raw object listings and example metadata. This is a targeted search, with public data, controlled-access leads and experimental follow-ups distinguished. No outcomes were used to change the original thresholds. Four additional records describe what was learned during analysis and when the follow-ups were specified.

## What changed in PIE

- [DWI pose](../../../pie/imaging/dwi_pose.py) separates a brief angular excursion from two held positions. The largest angle between rotations is a geodesic distance on SO(3). Five-second windows are eligible only if every second lies within two degrees of the window mean. Proper rotations are mandatory. The optional paired export reader checks handedness, singular values and quaternion norms before decomposing a near-rigid matrix.
- [DWI schedules](../../../pie/imaging/dwi_schedule.py) tests whether each observed axis can be matched without reusing an encoding. The matching graph includes shell tolerance and antipodal angular distance. Comparing directions only by index misses genuine permutations. Comparing each independently with its nearest neighbor can reuse the same direction. The separate coordinate diagnostic never rewrites input vectors.
- [DWI noise](../../../pie/imaging/dwi_noise.py) estimates local scale in native patches. The spectral estimator centers each volume over voxels and divides the median nonzero covariance eigenvalue by the median of the Marchenko-Pastur law at the effective aspect ratio. It takes a square root to return intensity units. This assumes approximately white residuals and low signal rank. See [Gavish and Donoho](https://arxiv.org/abs/1305.5870) for spectral calibration and [Veraart et al.](https://pubmed.ncbi.nlm.nih.gov/26599599/) for related diffusion noise mapping. This implementation does not perform denoising. It requires explicit RF-off provenance to compute either reference.
- The production diffusion workflow and clinical thresholds are unchanged. Drivers in `scripts` apply the library functions to these particular data.

## Controls and deviations

1. **Registration.** A known 15° physical rotation had a 3.892° error with the original two-level settings despite forward/reverse agreement. [Before the human run](registration.md), increasing sampling reduced the error to 1.891°. Refinement with sampled native voxels, dense foreground, intensity correlation and a cropped region still failed at least one of two controls. A final dense foreground mutual-information step with rotation scales based on an interior radius of one fifth of the smallest physical image dimension passed both. Errors were 0.226° for a physical grid change and 0.900° for a resampled image. These phantoms were used for development. Round-trip consistency cannot exclude common bias, signal dropout or nonrigid distortion in real scans. The new function uses fixed-to-moving physical LPS coordinates. It never replaces an unsuccessful fit with zero motion.
2. **Tracking.** The [Copenhagen release](https://doi.org/10.18112/openneuro.ds004332.v1.3.0) provides scanner end times and TracSuite logs. See [Eichhorn et al.](https://psyarxiv.com/vzh4g) and the [reference code](https://github.com/melanieganz/MoCoProject/blob/HEAD/MotionCorrectedClinicalMRProtocol/motion_estimates.py). DWI scan windows are approximate. The two analyses use 42 s and the middle 32 s of the same clock interval. Each second needs ten distinct samples covering at least 0.7 s. Gaps above 0.5 s are rejected. The primary analysis rejected matrices outside orthogonality tolerance 0.00001. The [paired analysis](optical.md) was specified after inspecting singular values and before measuring quaternion spans. These optical derivatives cannot establish per-direction raw signal quality.
3. **Signals and order.** The [Koch et al.](https://doi.org/10.1002/mrm.27893) main DWI runs have five baseline and 94 diffusion images each. The reverse-encoding baseline series were outside the pose comparison. For [Froeling et al.](https://doi.org/10.1002/mrm.26259), use the raw unsorted archive, imposed tables and raw noise images from the [MASSIVE site](https://www.massive-data.org/). The [signed permutation comparison](basis.md) followed the nominal analysis. It is a coordinate sensitivity check. Unknown linkage between the noise map stack and named DWI blocks precludes blockwise validation.
4. **Noise.** The synthetic 27-patch check gave 0.46% median relative error for the spectrum and 2.07% for baseline differences. These low-rank, independent-noise controls favor the model. In human data the median-based reference was tied. A [second-moment sensitivity analysis](moment.md) used the original predictions without recalibration. Report errors even when reference agreement fails, with no positive validation decision.

## Reproduction

Use a fresh private directory with room for the approximately 4.2 GB input selection. The two OpenNeuro releases were checked for CC0. Consult the source terms and cite the studies. No raw scans, individual measurements or motion logs are distributed here. Public inventory entries identify the source objects, sizes and digests. The instructions below use a POSIX shell with the PIE imaging environment active. Run from the project root and use LF checkouts for protocol hashes.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=/path/to/private/new-study
raw="$out/raw"
mkdir -p "$raw"
cp documentation/research/human_acquisition/{plan,registration,optical,basis,moment}.md "$out/"
python scripts/human_acquisition_inputs.py "$raw" --manifest "$out/inventory.json"
```

Use the registered `quaternions.json` manifest in the evidence archive or reconstruct it from the same inventory selection before retrieval. The companion reader checks the exact registered SHA-256 before downloading any object.

```bash
python - "$out" <<'PY'
from pathlib import Path
import json, sys
from external_open_inputs import listing, BASE
out = Path(sys.argv[1])
files = listing("ds004332")
names = [k.replace("POA.tsp", "POQ.tsp") for k in json.loads((out/"inventory.json").read_bytes())
         if k.endswith("POA.tsp")]
path = out/"quaternions.json"
if not path.exists():
    path.write_text(json.dumps({k: [BASE+k, *files[k]] for k in names}, sort_keys=True, indent=2)+"\n")
PY
python scripts/optical_pose_inputs.py "$out" "$raw"
python -m pytest -q tests/test_dwi_acquisition.py tests/test_human_acquisition.py
python scripts/validate_native_pose.py "$out" "$raw"
python scripts/validate_optical_pose.py "$out" "$raw"
python scripts/validate_optical_pose.py "$out" "$raw" --paired
python scripts/validate_massive_acquisition.py "$out" "$raw"
python scripts/validate_schedule_basis.py "$out" "$raw"
python scripts/validate_noise_moment.py "$out" "$raw"
```

Unchanged results are sealed, and a conflicting rerun in the same directory fails. Keep the `*_records.json` files private. The second-moment study requires the original prediction record byte for byte. Floating point differences in other numerical environments may trigger the lock. Investigate such discrepancies before interpreting a new analysis. A new source inventory or changed method requires separate documentation.
