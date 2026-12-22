# Measuring nigral placement and EPI correction

[Results](README.md) · [Prior spatial analyses](../freewater_sources/methods.md) · [T1 student model](../nigral_transfer/methods.md) · [Sampling and manual labels](../freewater_reference_design/methods.md) · [Signal estimation](../freewater_tensor/methods.md)

## Local registrations and scope

The first plan preceded these candidate measurements and followed earlier analyses of the same panels. The subsequent records preserve the order of exploratory work. These are local records without an independent timestamp. Times are UTC on 21 December 2026.

| Time | Record | SHA-256 |
| --- | --- | --- |
| 17:22:35 | Core placement, local T1 refinement, motion, field and known-pose checks | `990f1a684474b788b395199982b095feec33ec48c39598338f4cb05d7a98379e` |
| 17:30:01 | Exploratory phase-axis mapping after seeing the local T1 outcome, plus phantom design details | `ec9eca5464a3e34816e0eda662345daf4cf663cf52fbd54f50663a91545815ac` |
| 17:32:12 | Common valid tissue after seeing the missing baseline counts | `e474baf020446ce3289ec2c8347da4bc226ed4e236bdc6dc12e65d1e46fa5299` |
| 17:34:57 | Numerical correction after a failed identity test | `e8aa256888a101762316a8d0f256002d9f383c8519c068a10c3044d456270f79` |

All intervals are 95% bootstrap percentile intervals with 10,000 resamples of complete people, seed 20261221 reset for each contrast. Two visits, two sides, multiple grid positions and multiple voxels never contribute additional independent people. Changes are calculated per participant before taking the median. Missing visits reduce eligibility and stay in the planned denominator. Intervals with few people are descriptive. No multiple-testing inference is intended.

## Posterior sampling

`pie.imaging.nigral_placement.posterior_core` takes a frozen patch and physical mapping. The existing full selection requires at least 32 of 64 subvoxel centers inside the predicted ipsilateral posterior half. The original fixed-volume method ranks by posterior occupancy, then whole-side occupancy, distance to the side center and array order. The alternative smooths the entire predicted side with a 1 mm SD Gaussian in physical units, samples this map at the same 64 points per candidate, then ranks by mean probability, posterior occupancy and array order. It cannot expand the candidate set. Round 96 mm³ up to 12 voxels at 2 mm or seven at 2.5 mm. An undersized side fails.

Use all 100 validation cases from [Wang, Xiao, Liu and colleagues](https://doi.org/10.5281/zenodo.15094607) and the frozen T1 student predictions. Scoring uses separate whole-substantia-nigra reference labels from the multi-structure QSM reference. Compare an axis-aligned grid with a 10° rotation and half-voxel offset. Independently sample labels on a 5 × 5 × 5 lattice. Use the minimum of the four containment proportions per person. Improvement requires a positive lower bound on paired change and no decrease in adequate participants. Adequacy requires at least 75% containment everywhere and sufficient samples on both sides in both positions. The overall target is 90 of 100 at 2 mm. The 2.5 mm analysis is secondary.

## Registration in real images

Reuse the [ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) baseline panel, with rigidly aligned diffusion images, rotated gradients, seven b0 frames, 15 directions at 500 and 60 at 1,500 s/mm². Withhold the 1,000 shell and omit b = 250. Use only the specified first baseline T1. Reproduce the original placements and full-mask control estimates before comparing any changes. The same frozen student predicts the masks in all arms.

- `refine_t1` starts with the original training-template to T1 rigid map. Refine the sampling location by maximizing normalized cross-correlation of a central patch extended by 12, 12 and 14 mm on either side. The search is over whole template voxels within ±10 mm per axis. Reproject the prediction using the adjusted sampling map and the original b0-to-T1 registration. Reject insufficient T1 similarity and require 95% brain coverage on the full projected mask before sampling a subset. The primary feasibility criterion requires more accepted visits and a positive lower limit for participant-averaged coverage change.
- `pie.imaging.nigral_phase.align_phase` is a separate exploratory alternative. Around the midpoint of the two posterior centers, compare local T1 and b0 gradient directions with 1.5 mm smoothing in a 20 mm radius. Normalize each gradient by the square root of its squared magnitude plus 4% of regional mean squared magnitude. Search ±12 mm along the verified phase axis in 0.5 mm increments. Maximize mean squared dot product to allow contrast reversal. The local label translation never changes diffusion signals. Do not select using fractions, the b0 atlas or the field-derived reference.
- For the distance check on the ten [B-Q MINDED](https://doi.org/10.5281/zenodo.6473268) participants, estimate both placements on the first raw b0 and same-scanner T1. Separately register T1 to the first corrected b0. Project the continuous posterior centers back through the measured forward displacement to obtain a comparison in raw coordinates. Average side and run distances per person. Require complete data and a negative upper bound on the paired distance change. This comparison is restricted to mapping because the anatomical predictions are shared.

## Correction and quality controls

From the prior 152 runs, require both repeats on a scanner to have matching reverse frames. Verify physical grids with absolute affine tolerance 0.0001, matching readouts, opposite j and j− directions and two real reverse b0 frames. The 20 scheduled runs belong to ten distinct participants. Estimate [FSL TOPUP](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/topup/users_guide/index.html) with the first forward and first reverse b0, using `b02b0_2.cnf`. Apply the field separately to the last forward and second reverse image with Jacobian modulation. Compute masked Pearson correlation in the original forward brain mask. For the distortion criterion require an increase on at least 80% of the 20 scheduled runs, positive lower limit for change after averaging each person's two runs and a correlation of at least 0.99 with a separate trilinear forward application in every run.

`pie.imaging.epi_motion` converts Hz to phase-axis voxel displacement using the acquisition readout and direction. It multiplies intensities by the local Jacobian, one plus the phase derivative of displacement. For each selected volume estimate a six-parameter rigid transform by mutual information using provisional field-corrected images. The target is the corrected first b0. Map a target point to the moving frame, then evaluate phase displacement at that location. Sample once from the original intensities with trilinear interpolation. Rotate diffusion gradients once with the inverse physical rotation in the FSL basis. A fold or unsupported sample cannot provide a valid tissue measurement.

Combining transforms avoids another interpolation of the final image, a principle also discussed in [cross-scanner diffusion preprocessing](https://pmc.ncbi.nlm.nih.gov/articles/PMC6556555/). The model assumes a static scanner-space field and volume-wise rigid motion. It does not estimate eddy currents, slice outliers, movement-dependent fields or within-volume motion. See [Andersson and Sotiropoulos](https://pmc.ncbi.nlm.nih.gov/articles/PMC4692656/) for a more comprehensive joint approach. No comparison to a full eddy-current correction was made here.

Keep the six b0s and 25/45 directions at 700/1,200 s/mm². Exclude 2,800 and retain original acquisition indices for noise and drift calibration. Measure median voxelwise sample SD divided by mean b0 within the twice-eroded original mask. The primary implementation requires positive baseline mean and valid full-series support throughout the fixed mask. Require 20/20 and a negative upper bound on paired change from field-only to combined correction. For the supplementary check, intersect valid support and finite positive mean signal over all arms within each run, requiring ≥99% of the original mask. Keep the original primary result. The support sensitivity does not alter region selection.

Use independent posterior atlas placement for each arm with mask Dice ≥0.80. Apply the previously calibrated log-tensor model with shape strength 0.5. Require three or more valid voxels and ≥80% on each side, weighting the side means equally. Compare the median absolute difference in percentage points by scanner. The target is complete pairs, median ≤3 and upper interval ≤5. The pooled summary has no decision role. Some intermediate registration images carried unspecified NIfTI units. The acquisition affines specify spatial millimeters, verified before correction. Registration uses no time dimension.

### Numerical controls

The synthetic volume uses a smooth, analytically invertible phase-axis warp and six known movements on an oblique grid. The signal generator evaluates a continuous texture at inverse-mapped locations. It does not resample the output of the model under test. The first run failed exact identity because numerical round-off placed boundary coordinates just outside the grid. The corrected version transforms the displacement relative to identity, leaving identity exact. The unchanged rerun preserved every identity sample. Median landmark error was 0.104 mm against a 1 mm limit. Median intensity RMSE was 0.1457 raw, 0.1256 after field correction, 0.0159 with estimated poses and 0.0156 with known poses. Maximum gradient-vector discrepancy against an independent basis calculation was below 10⁻¹⁵. Synthetic results do not measure accuracy in a moving participant.

## Reproduction

Use separate private directories for imaging inputs and derived data. The [previous study](../freewater_sources/methods.md) describes the frozen inputs. `SOURCE` holds those prepared samples, fits and placement records. `BQ` holds the verified B-Q archive and reference templates. `ACQUISITION` holds the earlier ordered visits. `BASELINES` contains ds006072 and the rigid scan products. `RUIJIN` and `STUDENT` supply the validation archive, frozen T1 model and predictions. The studies depend on separately obtained source data and earlier visit records. Use FSL with TOPUP and applytopup. The phantom and unit tests run without these human inputs.

Run these commands sequentially in the PIE root. Use one job for the imaging workflows below by default to limit memory use. The result writers reject changed records in an existing output directory.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
python scripts/validate_epi_phantom.py "$OUTPUT"
python scripts/validate_nigral_core.py "$OUTPUT" "$RUIJIN" "$STUDENT"
python scripts/validate_nigral_refinement.py "$OUTPUT" "$SOURCE" "$BASELINES" "$STUDENT" --jobs 1
python scripts/prepare_water_fields.py "$OUTPUT" "$BQ" "$SOURCE" "$ACQUISITION" "$FSLDIR" --jobs 1
python scripts/measure_epi_motion.py "$OUTPUT" "$BQ" "$SOURCE" "$ACQUISITION" --jobs 1
python scripts/validate_epi_motion.py "$OUTPUT"
python scripts/measure_common_baselines.py "$OUTPUT" "$BQ" "$SOURCE" "$ACQUISITION" --jobs 1
python scripts/validate_epi_motion.py "$OUTPUT" --common
python scripts/validate_nigral_refinement.py "$OUTPUT" "$SOURCE" "$BASELINES" "$STUDENT" --phase --jobs 1
python scripts/validate_nigral_phase.py "$OUTPUT" "$BQ" "$SOURCE" "$ACQUISITION" "$STUDENT" --jobs 1
python -m pytest -q tests/test_epi_motion.py tests/test_nigral_placement.py
```

The validation commands are tied to the study inventories and exact input hashes. This includes the saved fields and motion records for the secondary comparisons. Differences in software or floating-point results can stop a replay and require reconciliation. The underlying library functions operate independently of the study manifests.

We thank the participants and contributing teams of B-Q MINDED, OpenNeuro ds006072 and the [PDCADxFoundation challenge](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html). No images, participant estimates or learned weights are included in the study documentation.
