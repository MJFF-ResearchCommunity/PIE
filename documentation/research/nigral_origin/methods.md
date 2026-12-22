# Directional localization methods and reproduction

[Study results](README.md) · [Primary protocol](plan.md) · [Fixed-filter protocol](filter.md)

Both protocols were recorded in a separate local version history, without independent timestamping. The primary protocol preceded the new implementation and measurements. The fixed-filter protocol followed the primary results, including the failed spatial comparison. All primary decisions are retained. The source cohorts were analyzed previously.

## Acquisition records

The [prior study](../anatomical_repeats/methods.md) describes registration, shell selection, masks, geometries and baseline checks. We thank the participants and investigators who provided these data.

- [OpenNeuro ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) provided two later visits per person, one T1 and separate diffusion registrations. Seven baseline images, 15 directions at 500 and 60 at 1,500 s/mm². Prior rigid correction was retained. There was no verified compatible reverse acquisition.
- [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1), provided two Nottingham scanners per person, each with its own T1 and diffusion scans. Five or seven baseline volumes and 50 directions each at 1,000 and 2,000 s/mm². Previously recorded corrections included opposing phase encoding, motion and gradient rotation. Echo times differed by scanner. No additional eddy-current correction was introduced.
- [Ruijin PDCADxFoundation validation data](https://doi.org/10.5281/zenodo.15094607) provided manual QSM labels of the whole nigra. These are separate individuals from the diffusion panels. Use the [frozen T1 and T1 + QSM segmentations](../qsm_segmentation/methods.md) and unmodified validation archive. No human DWI was paired with an unrelated manual mask.

## Analysis

For unit gradient **g**, fit normalized signal as a shell mean plus **g**ᵀ **C** **g**. The trace-free symmetric coefficient matrix **C** has five independent parameters. PIE represents it as nine entries with both off-diagonal copies to preserve the Frobenius metric. The fit is linear in signal. It is distinct from a log-signal diffusion tensor or an estimate of fractional anisotropy. FSL image axes are converted to physical RAS and rotated to anatomical coordinates using the frozen proper rigid transform.

For each voxel, let **u** be the leading exterior mode learned after centering within planes in the other acquisition. Estimate directional power as the product of the projections of the odd- and even-direction coefficient vectors onto **u**. Total power is their inner product. This split reduces noise bias if errors are independent between halves. Shared artifacts can affect both. Plane subtraction is confined to the training exterior. The score measures expression of the angular pattern and does not track individual voxels between scans.

The posterior fit uses least squares with six spatial predictors. They are posterior fraction, remaining ipsilateral fraction, outside fraction, and that outside fraction multiplied separately by centered x, y and z. The prior uses blurred subvoxel integration. Regional weights depend only on anatomy and acquisition geometry. The exterior response may have a spatial trend. This approximation omits abrupt local changes, variable baseline signal between tissues and nonlinear distortions.

For each scan, the estimated posterior angular vector is a weighted sum over voxel rows. The two-mode repeat score is the dot product between scans after projecting both vectors away from the same two exterior modes, averaged over the two choices of training acquisition. Those modes use uncentered exterior coefficients to include the mean directional response. This is a separate test from the plane-centered transfer analysis. One person-level observation averages the two hemispheres. The shuffled control rearranges high-shell gradient labels in common across voxels, independently per side and scan. The entire person is the resampling unit. The median of within-person differences is reported for all contrasts.

### Individual displacements in the fixed-filter analysis

Entries are median center minus displaced two-mode score and whole-person 95% interval in units of 10⁻³ of squared baseline-normalized coefficients. Positive values favor the original location. Each displacement is 3 mm in anatomical RAS. Left and right are coded relative to the hemisphere. These comparisons have no multiplicity correction and should not be used to select a new offset.

| Direction of displaced outline | Visits | Scanners |
| --- | ---: | ---: |
| Toward midline | −12.36 [−17.30, 10.28] | −4.25 [−8.39, −1.29] |
| Away from midline | 9.05 [8.79, 26.32] | 4.87 [1.49, 7.39] |
| Posterior | 11.07 [−2.86, 16.52] | 5.09 [3.32, 6.99] |
| Anterior | 5.77 [2.77, 7.23] | −5.84 [−8.58, −0.05] |
| Superior | −17.75 [−20.91, 6.34] | −6.89 [−10.99, −3.43] |
| Inferior | 9.30 [7.62, 19.79] | 5.46 [1.59, 8.44] |

### Simulated controls

The renderer uses independent Sobol samples of manual labels, two grid orientations, residual motion, smooth distortion and a synthetic neighboring band. The estimator uses the existing separate integration rule. Anterior and posterior labeling follows each side's median anatomical y coordinate. The simulated posterior occupancy comes from the manual mask. The three exterior-only responses cover the two halves of the synthetic band and the remaining exterior. Each angular response uses a randomly oriented trace-free unit matrix. The amplitudes are fixed design values, without an empirical prevalence or clinical interpretation. Errors and directions change across acquisitions. Within each acquisition every anatomical start sees the same observation for shared voxels. The previously used phantom interface still returns its original seven mixture columns.

## Reproduction

Use the PIE imaging environment with a clean output directory. The study used Python 3.12.3, NumPy 2.3.5, SciPy 1.15.3 and NiBabel 5.4.2. Preserve LF endings for protocol digests. The commands assume access to the verified inputs from the previous studies. RUIJIN contains val.zip, FROZEN contains frozen.json and the indexed prediction arrays, and VISITS contains both locked input manifests with their native neighborhoods. Generating new models or registrations may change their identities and requires separate documentation.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
mkdir -p "$OUT"
cp documentation/research/nigral_origin/{plan,filter}.md "$OUT/"
python -m pytest -q tests/test_nigral_origin.py
python scripts/validate_origin_phantom.py "$OUT" "$RUIJIN" "$FROZEN"
python scripts/validate_nigral_origin.py "$OUT" "$VISITS"
python scripts/validate_origin_filter.py "$OUT" "$RUIJIN" "$FROZEN" "$VISITS"
```

The three drivers produce aggregate files named `origin_simulation.json`, `origin_human.json` and `filter.json`. Keep individual `*_records.json` files private. The last driver requires the exact original outcome hashes. Floating-point differences can affect those hashes. Resolve any discrepancy before interpreting a rerun. No imaging data, individual records or model checkpoints are distributed here.
