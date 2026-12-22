# Methods for recovered free-water measurements

[Results](README.md) · [Tensor model](../freewater_tensor/methods.md) · [Acquisition and calibration](../freewater_acquisition/methods.md) · [Baseline panel](../freewater_reference_design/methods.md) · [Individual segmentation](../nigral_transfer/methods.md)

## Analysis record

These studies reuse known data and previously reported fits. The local record was made before the new paired analyses. It has no independent timestamp. The additional placement comparison was specified after the original placement failures were known and before calculating the alternative. There was no retraining, optimization of thresholds on repeat outcomes or change to the default estimator.

| Record on 21 December 2026, UTC | SHA-256 of plan |
| --- | --- |
| Four analyses, 16:30:53 | `44ea4a90c9d5f1c8263bfc8b589c1a8287f4a7deba709c3a440bc0d971f7a40a` |
| Physical grids and diagnostics, 16:31:34 | `6acec696b99b1971840c6daa68fe188f5dd9c91afa22fb4492b4c65780389a4f` |
| Exploratory alignment comparison, 16:40:59 | `93f8307b881f0581d9c33a451cb1a15841c9dee1dfc975204fc237a5a6b87d63` |

## Imaging panels

- [B-Q MINDED](https://doi.org/10.5281/zenodo.6473268) provides 38 participants with two Prisma and two Skyra scans each. Use the original independently placed posterior atlas in each PA series. The primary within-scanner contrasts use both repeats. Compare scanners separately within each run number. Include b0, 700 and 1,200 s/mm², omitting 2,800. Use the previous uncorrected images to isolate the change in fitting. Scanner metadata showed TE 107 ms, TR 8.1 s, acceleration 2, partial Fourier 1 and software syngo MR E11. Equal settings on those fields do not imply identical scanners.
- [OpenNeuro ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) provides two distinct baseline scans each for seven participants. Reuse rigidly corrected data and rotated gradients, seven b0 frames and 15/60 directions at 500/1,500. Keep 1,000 out of estimation and omit b = 250. Use the atlas for the primary comparison. For individual masks, use only the first specified T1, session 1, run 1, as a common anatomical source. Register separately to each scan. The protocol lacks full susceptibility and eddy-current correction.
- [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1), provides 20 NOT1ACH/NOT2ING pairs and ten overlapping NOT4GEP/OXF4GEP pairs. Use b0 and 1,000/2,000 with prior susceptibility correction, rigid motion correction and rotated gradients. No additional eddy-current correction was applied. Use each visit's own T1 prediction. Compare GE separately. Never add the two panel sizes to infer a count of distinct participants.

Preserve prior scan order, input checksums and missing visits. For each previously measured primary region compare eligible and total voxel counts exactly and mean and median fractions within 10⁻¹⁰ for the earlier calibrated control. Also verify the weaker estimator against prior outputs where available. Abort if the baseline measurements change.

## Spatial selection and agreement

Use the fixed [T1 student model](../nigral_transfer/README.md) derived from [Ruijin challenge data](https://doi.org/10.5281/zenodo.15094607). Project the posterior region onto a 4 × 4 × 4 subvoxel grid. The full mask requires at least half of each voxel in predicted posterior tissue. The interior requires at least 75% posterior and 87.5% whole-nigra occupancy. Use the same signal rows to compare a fixed volume of 96 mm³ per side, rounding up to whole voxels. The independent atlas uses the mean b0 image. None of these anatomical selections uses estimated fractions. See [scanner methods](../freewater_scanners/methods.md).

Where B-Q archives lack indices, require an exact unique match of every signal row to its own native scan over the entire series. Never use signal similarity to find a partner across scans. Align mean b0 images rigidly with six degrees of freedom. Require Dice ≥0.80 between brain masks after nearest-neighbor transformation. Within each hemisphere, match physical voxel centers only if each is the other's unique nearest neighbor within half the larger voxel diagonal. Do this before filtering on fit success. Use the observed values without interpolation. Spatial coverage is twice the count of matches divided by the sum of selected counts. Median within-scanner coverage was 73% on Prisma and 72% on Skyra. Whole-brain alignment cannot guarantee subregional alignment.

The primary voxel contrast is the within-person difference between median absolute disagreement on recovered and stable matched pairs. At least one eligible pair per group is needed. Repeat with three per side in both groups. In separate secondary contrasts, compare negative-diffusivity recoveries to stable locations and compare local SD >0.10 in either observation against all other matched pairs. Local SD is a linear approximation to signal uncertainty. No exclusion is based on this value.

For regional estimates require ≥3 valid locations and ≥80% of the selected locations on each side. For matched regions the denominator is geometrically matched locations and the numerator requires joint validity. Weight side means equally. Preserve the full planned denominator for every decision. Compare absolute differences on the intersection of complete people. Use 10,000 participant-level bootstrap samples per contrast, seed 20261221, percentile limits 2.5% and 97.5%. Require at least two people for intervals. The technical target requires every planned pair, median absolute disagreement ≤3 percentage points and upper limit ≤5. Small-sample intervals are descriptive. There is no equivalence margin for recovered versus stable locations and no adjustment for multiple exploratory comparisons.

For the exploratory baseline placement diagnostic, require reproduction of the earlier coordinates and decisions. Replace the original SimpleITK initialization and registration with ANTs rigid mutual information and intensity-moment initialization. Verify the physical map on landmarks and retain the ≥95% in-brain requirement. The comparison uses each person's same frozen T1 prediction. Median in-brain proportions on the 12 linked visits were 72.1% and 71.8%, with median distances from the b0 atlas of 7.90 and 7.87 mm. The atlas is a diagnostic reference only. The registration library reported unspecified spatial and time units on intermediate images. Physical interpretation uses the supplied spatial affines in millimeters. Time units were unused for this spatial comparison.

## Signal quality and distortion

For each visit, summarize temporal variability by the median voxelwise sample SD divided by mean b0. Divide the estimated noise scale by the median voxel mean b0. Normalize fitted signal RMSE by voxel mean b0 and take the median over accepted fits. Count the proportion with local SD >0.10. Estimate displacement by applying first-to-last b0 rigid motion to posterior sample centers and averaging displacement lengths. For scanner differences, average both repeats per participant first. For associations use the worse scan in each pair and compute Spearman correlations with absolute regional disagreement. Report overlap directly. Missing quality on either scan precludes that association.

Require opposite phase encoding, equal readout times, matching shapes and absolute affine differences ≤0.0001. Use one minus the Pearson correlation of mean opposing images in the fixed forward brain mask as a disagreement measure. In the first six scheduled people, estimate a field using the first b0 of each direction with [FSL TOPUP](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/topup/users_guide/index.html) and `b02b0_2.cnf`. Apply it separately to the last forward and second reverse b0 with Jacobian modulation. Evaluate the same mask before and after. Keep the original affine and omit ineligible pairs. This is a held-out image check only.

## Signal estimation and simulations

Use the original calibrated tensor and the log-tensor fit with shape penalty 0.5. Include PIE's uncalibrated linear-loss fit and the [DIPY nonlinear estimator](https://docs.dipy.org/stable/examples_built/reconstruction/reconst_fwdti.html) with and without Cholesky parameterization. For DIPY retain finite outputs, accepted raw solver and physical tensor diagnostics, and final eligibility separately. Require a raw minimum eigenvalue above 10⁻⁶ mm²/s in the last step. Keep the previous acceptance rules for PIE, including the log-tensor boundary check. These methods differ in both fitting and calibration. Diagnostic instrumentation uses one optimizer thread per process. A regression test compares against the uninstrumented fit.

Use two 500/1,500 schedules with 6/32/32 and 7/15/60 b0/low/high measurements. Use tissue eigenvalues (0.8, 0.8, 0.8), (1.3, 0.6, 0.5) and (1.7, 0.5, 0.2) in 10⁻³ mm²/s and free-water fractions 0.10, 0.35 and 0.70. Generate one exact observation and 64 independent magnitude-noise realizations at each of SNR 20 and 40 per combination, seed 20261223. Use the same observations across estimators and supply unit gain and known noise to the calibrated methods. Require exact error ≤0.001 points. For each noisy cell require ≥90% eligibility, absolute median bias ≤3 points and median absolute error ≤10 points. The simulation tests recovery under the assumed model. See [Hoy et al.](https://pubmed.ncbi.nlm.nih.gov/25271843/) for the acquisition rationale and [Albi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5493991/) for multisite repeatability work.

## Reproduction

The new library modules are `pie.imaging.water_geometry` for spatial matching and distortion checks, `pie.imaging.water_support` for fitting and anatomical subsets, and `pie.imaging.water_pairs` for paired comparisons. The scripts below orchestrate these functions. Use the exact panel manifests and preprocessing products from the linked studies. Set the project root as the current directory. A new output directory must be private. Some steps retrieve public source files. The source data, earlier visit records and learned weights are separate prerequisites. Use the synthetic benchmark independently if these are unavailable.

- `BQ` and `REFS` point to the B-Q collection and the directory containing the template resources. `FSLDIR` contains TOPUP and applytopup.
- `BASELINES` contains the ds006072 manifest and rigid outputs. `TENSORS` contains the earlier sensitivity records. `ACQUISITION` contains calibrated study inputs and visit records.
- `STUDENT` contains the frozen model and transfer inputs. `EARLIER` supplies the earlier paired images. `SIGNALS` supplies the scanner study's signal archives and GE visits.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
python scripts/benchmark_water_sources.py "$OUTPUT"
python scripts/prepare_water_sources.py "$OUTPUT" "$BQ" "$ACQUISITION" "$FSLDIR"
python scripts/prepare_water_anatomy.py baseline "$OUTPUT" "$BASELINES" "$REFS" "$STUDENT"
for panel in original transfer
do
  python scripts/prepare_water_anatomy.py "$panel" "$OUTPUT" "$ACQUISITION" "$REFS" "$STUDENT" \
    --signals "$SIGNALS" --earlier "$EARLIER"
done
for panel in antwerp baseline original transfer
do
  case "$panel" in
    antwerp|baseline) prior="$TENSORS" ;;
    *) prior="$ACQUISITION" ;;
  esac
  python scripts/score_water_sources.py "$OUTPUT" "$panel" "$prior"
  python scripts/validate_water_sources.py "$OUTPUT" "$panel"
done
python scripts/check_water_placement.py "$OUTPUT" "$BASELINES" "$STUDENT"
python -m pytest -q tests/test_water_geometry.py tests/test_water_support.py
```

The preparation and placement procedures check input digests. A changed manifest, scan order or incompatible archive must be investigated before a rerun. The matching and agreement summaries are written to `results_*.json`, with `benchmark.json` and `placement.json` for the two ancillary analyses. Restrict access to all intermediate imaging and visit-level products.

### Acknowledgements

We thank the B-Q MINDED, ds006072, ON-Harmony and Ruijin participants and research teams. The T1 model used the [PDCADxFoundation challenge data from Wang, Xiao, Liu and colleagues](https://doi.org/10.5281/zenodo.15094607). See the [challenge documentation](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) and the [earlier scanner study](../freewater_scanners/README.md) for acknowledgements. No participant images, individual results or learned weights are distributed here.
