# Acquisition, measurement and reproducibility

## Registration and samples

PIE recorded the acquisition and preprocessing plan locally at 07:14:47 UTC on 21 December 2026 before field estimation. The endpoint and control specification followed at 07:21:13 UTC after preprocessing began and before regional extraction or analysis. The record is a local version history without an independent timestamp. The primary was joint correction with the full native noise estimate. Its success required every repeat pair, median absolute disagreement of at most 3 percentage points and a 95% upper bootstrap limit of at most 5. The prior simulation motivated this experiment. There was no selection on agreement.

[Hau, Scarlett and Campos, San Diego State University Traveling Subjects, OpenNeuro ds005664 v1.1.2](https://doi.org/10.18112/openneuro.ds005664.v1.1.2) provided 15 eligible CFMRI visits in nine healthy adults. Six adults had both visits. Three without a repeat were outside the endpoint. Each retained visit has one b0, 15 directions at 500, 15 at 1,500 and 15 at 4,000 s/mm². The last shell was used only to check gradient encoding. The two selected sets of 15 directions cover essentially the same axes. This was the first PIE evaluation of the six pairs for this endpoint.

The [release table](https://github.com/OpenNeuroDatasets/ds005664/tree/1.1.2) identifies CFMRI as Siemens Prisma, while the 12 retained diffusion sidecars identify GE Discovery MR750. No scanner-specific conclusion follows. The sidecars agree on 3 T, TE 80.6 ms, TR 7 s, forward phase j, opposite phase j− and readout 55.86 ms. Each reverse reference explicitly targets its diffusion scan. Eleven scans have 2.5 mm slices and one has 2 mm slices. The main estimate includes all six pairs. A prespecified sensitivity excludes the one pair with differing thickness.

The selected 90 source objects across all 15 visits are identified by SHA-256 of the sorted path, length and ETag inventory, `0c041054ba92806f4ea99a87679ddccd811b5a9809a5de1661df8ed6e6a16210`. PIE verifies the file lengths and MD5 values. The nominal b table and the squared vector lengths encode the same weighting. The release does not explicitly specify this convention. PIE checks every vector against √(b/4000) to within 0.002 in length, checks the zero reference and normalizes the nonzero directions without changing the recorded b values. This decoder must be selected explicitly.

## Processing and inference

1. **Reverse EPI field.** Verify millimeter units, affine and grid agreement, opposing phase, positive readouts and an initial true b0. Use FSL 6.0.7.23 topup on the forward and reverse b0 with `b02b0_1.cnf`. Retain the native odd and even dimensions. Record digests of inputs and outputs. Compare pre/post Pearson correlation in the same forward b0 mask.
2. **Joint correction.** Pass the original 31 volumes and estimated field to [eddy_cpu](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/eddy/users_guide/index.html), with the mask from the mean unwarped reference pair, five iterations, linear second-level model, single-slice outlier replacement, fixed initialization and no slice-to-volume model. The reverse b0 never becomes a second fit reference. Use the returned gradients once and verify output geometry, finite intensities, volume and slice counts. RMS displacement and replaced slices are model diagnostics. Neither metric measures error against known motion.
3. **Anatomy.** Independently align the MNI152NLin2009cAsym T2 template to each branch's b0 using PIE's existing ANTs SyN registration. Define the posterior half of the combined Pauli/CIT168 substantia nigra labels 7 and 9 by the within-side median anterior–posterior coordinate in atlas space. Use nearest-neighbor label transfer. Require left–right ordering and brain-mask Dice ≥0.80. This anatomical surrogate has no manual posterior reference in the sample.
4. **Native noise.** Form a centered 125 × 31 sample matrix at each original regional voxel. In the covariance eigenvalues from smallest to largest retain the largest noise subset with spread ≤ 4√(rank/125) times its mean. Require positive full spectrum and at least two modes in every patch. The regional SD is the median of square roots of the patch estimates. Feed it to both branches, using half scale after correction as a sensitivity. The one b0 cannot identify drift. A failed estimate leaves the noise-dependent measurements unavailable.
5. **Signal.** For amplitude A, fraction f, gradient g, weighting b and tissue tensor D, predict A[(1−f) exp(−b gᵀDg) + f exp(−0.003b)]. Fit the signal or the mean of a Rician magnitude observation of that signal. Use ordinary squared residuals, free positive amplitude and 0 ≤ f ≤ 1. Record nonpositive observations, solver failures, box contacts for tissue parameters, negative tensor eigenvalues below −10⁻¹² mm²/s and deficient Jacobians. Each fitted shell must have at least 12 directions and span the six tensor components. Report near-zero fractions (≤0.001) separately. The single-reference path is explicit. Existing multi-reference callers still require at least three baselines.
6. **Agreement.** Require three acceptable voxels and at least 80% coverage independently on each side. Average side means with equal weights. Absolute differences and signed second-minus-first differences use percentage points. Resample people 10,000 times with seed 20261221 and percentile 95% intervals. Show one pair without an interval and report descriptive bias, approximate limits (mean ±1.96 SD) and absolute-agreement ICC(A,1) for at least three pairs where estimable. Use common people for matched changes. Missing visits remain in the planned denominator.

## Secondary experiments

[OpenNeuro ds008695 v1.0.1, Valladolid](https://doi.org/10.18112/openneuro.ds008695.v1.0.1) was previously studied by PIE. The preregistered secondary comparison used 11 test/retest pairs of aligned 559-volume derivatives. Check both source block orders, derivative digests and output gradients. Use supplied aligned b0 anatomy and masks for placement because the diffusion signal is already normalized. Normalize each block to its own zero mean and use 11 total reference frames with 32 directions per shell for each comparison. Baseline normalization does not create 11 independent estimates of noise. No new interpolation, noise model or repeated correction was applied. The 500/1,400 and 500/1,600 comparisons bracket the target. They cannot reconstruct 1,500 or control all between-block effects.

For numerical controls, use the first San Diego gradient schedule and change only b labels for the alternative 700/1,200 model. The controls use unit amplitude, fractions 0.1, 0.3 and 0.5, and diagonal tissue tensors (0.8, 0.8, 0.8) and (1.4, 0.6, 0.4) × 10⁻³ mm²/s. Simulate 100 matched magnitude draws per setting at b0 SNR 15 and 40, seed 20261221. Estimate the noise from separate 125-sample patches with amplitude varying from 0.9 to 1.1. Require physical noiseless recovery within 0.0001 fraction. Error summaries use accepted fits with matched changes on common fits.

## Exploratory supplements

These additions were specified locally before the respective comparisons. None changes the primary decision.

- **Denoising** was recorded after the Valladolid and initial simulation results, before inspecting raw San Diego estimates. Compare native DIPY MP-PCA with the raw fit at the original scale. In a separate 9³ simulation change the fraction from 0.1 to 0.3 in the whole cube, a central 3³ island or one central voxel. Use the anisotropic tensor, 100 matched draws per cell, seed 20261222 and known noise SD for both fits.
- **Overlapping variance** was recorded after inspecting failed raw noise estimates. Use DIPY's weighted overlapping local variance estimates with full 5³ patches and a four-voxel margin around targets. The regional median SD supplies a separate sensitivity for raw, denoised and jointly corrected signals. Denoising was tested only in native space. Neither the primary arm nor eddy received denoised volumes.
- **Initialization and sample budget** were recorded after the initial simulation and raw comparisons. Initialize from a weighted log-linear tissue fit over fractions 0 to 0.9 at 0.1 increments plus 0.95, then search within 0.09 at 0.01 increments, restricted to [0, 0.99]. Compare admissible candidates by signal SSE, then run the same unconstrained-tensor nonlinear refinement at zero noise. Compare fixed and searched starts on all original and jointly corrected visits. Simulate one versus six independent references crossed with 15 versus 32 angles per shell. Add 17 common new axes greedily separated on a 4,096-point Fibonacci hemisphere. Use matched complex noise, seed 20261223 and the same fractions, tensor shapes, SNRs and repetition counts. Only the 31-volume schedule was observed in San Diego.

## Reproduction

Use Python 3.12, NumPy 2.3.5, SciPy 1.15.3, NiBabel 5.4.2, DIPY 1.12.1, ANTsPyX 0.6.3 and FSL 6.0.7.23. Use a fresh private study directory and the imaging dependencies in PIE. The reference directory can reuse the verified Valladolid files from the earlier PIE diffusion study. For a new copy use the three indicated input groups. The native tasks require the template files and atlas, but do not use Valladolid participant data.

```bash
set -e
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${STUDY:?Specify a private study directory}" "${REFS:?Specify a reference directory}" "${FSLDIR:?Specify the FSL installation}"
mkdir -p "$STUDY" "$REFS"
python scripts/prepare_native_water.py "$STUDY" --fetch --jobs 2
python scripts/correct_native_water.py "$STUDY" --jobs 2 --threads 2
python scripts/simulate_native_water.py "$STUDY"
python scripts/validate_native_noise.py "$STUDY"
python scripts/validate_water_start.py "$STUDY" "$REFS" simulate
for stage in raw joint
do
  python scripts/measure_native_water.py "$STUDY" "$REFS" "$stage"
  python scripts/measure_overlapping_water.py "$STUDY" "$REFS" "$stage"
  python scripts/validate_water_start.py "$STUDY" "$REFS" "$stage"
done
for source in ds008695 corrected references
do
  python scripts/external_imaging_inputs.py "$REFS" "$source" --jobs 2
done
python scripts/measure_adjacent_shells.py "$REFS" "$STUDY"
```

The batch correction can be split by visit indices, with the complete output inventory sealed by joint measurement. Existing output records are checked on replay. Corrected volumes, acquisition identifiers and visit-level records stay with the input data. A changed file, mismatched input or incomplete computational run must be investigated before reporting.
