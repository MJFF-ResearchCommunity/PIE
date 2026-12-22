# Methods for the scanner follow-up

[Results and data credits](README.md) · [Earlier segmentation and transfer](../nigral_transfer/methods.md)

The acquisition list and then the analysis were recorded locally on 21 December 2026 UTC. Processing of the additional reversed phase-encoding pairs began after the acquisition record and before the analysis record. The analysis record preceded new segmentation, extraction, simulation and model fitting. Acquisition metadata and previous results were known. These records have no external timestamp. This is a secondary technical study.

## Input integrity and sampling

The primary panel comprises the 20 paired first visits to NOT1ACH and NOT2ING in [ON-Harmony 2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1). Reuse the corrected data, gradients, original T1 model, same-visit transforms and sampling grid. Require reproduction of bilateral counts, failure categories, unavailable visits and full DIPY means to within 0.000001. The second panel comprises the ten first-visit NOT4GEP and OXF4GEP pairs. All ten people also appear in the primary panel. Some raw visits were used in earlier repeat studies. The comparison of these scanners using this method was new. Each visit uses its own T1 image.

Verify object sizes, checksums, acquisition geometry, timing and directions. Require true unweighted images, opposite encoding and matching grids. Apply FSL topup, Jacobian modulation and rigid volume alignment with rotated gradients. This procedure does not include eddy-current correction. Establish the same-visit anatomical transformation independently. Sample posterior signal on the native corrected grid. The T1 segmenter receives no diffusion signal. A batch preflight added during processing records a failed reverse acquisition explicitly. It preserves its denominator and prevents incompatible data from entering correction. No missing observation is replaced.

PIE projects each side of the predicted nigra onto a 4 × 4 × 4 lattice per diffusion voxel. Posterior means posterior to the median physical anterior–posterior coordinate on that side. Full support requires ≥32 posterior samples. Interior support requires ≥48 posterior and ≥56 whole-nigra samples on the same side. Evaluate both on identical voxel fits. On each side require ≥3 physical voxels and ≥80% of selected voxels, then weight the side means equally. Keep an unavailable visit if either side fails.

For the geometric control, use the 100 previously held-out Ruijin T1 predictions and full manual masks. Reproduce the prior 2 mm, 10° oblique sampling and estimate containment on a separate 5 × 5 × 5 lattice. Each side must retain ≥3 voxels in all cases, reach median containment ≥75% and show a positive lower 95% limit on the paired gain. This measures whole-nigra containment on simulated grids. The real scanner data have no equivalent manual reference.

## Signal and tensor checks

Compute the sample SD divided by mean signal over true b0 frames per voxel, then take the median in the full region. Use positive references for ratios. Baseline CV is sensitive to motion and temporal drift as well as noise. The primary signal comparison is the paired CV difference. Report absolute first-to-last change divided by mean b0, relative shell means, nonpositive and nonfinite rates, normalized residual RMSE, timing and motion. Require three voxels per stratum to compare the boundary with the interior within a scan.

As a sensitivity calculation only, use equal proton densities and fixed fraction 0.20. Weight tissue and water separately by (1 − exp(−TR/T1)) exp(−TE/T2), using tissue and water T1 of 1.2 and 4 s and T2 of 0.07 and 1.5 s. Divide the weighted water signal by total weighted signal. These constants are illustrative. The results do not calibrate individual measurements. See the [relaxometry analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10100575/).

Compare log-WLS DTI (b = 0 and 1000 only) with the tissue tensors from DIPY free-water fitting, linear-loss PIE and penalized PIE (b = 0, 1000 and 2000 s/mm²). Count minimum raw eigenvalues below −10⁻¹² mm²/s before any correction. WLS is a diagnostic comparator. Distinguish bad inputs, failed solutions and nonphysical tensors. Check PIE amplitude and tensor bounds, fraction in [0, 1], convergence and data-only Jacobian rank. No eigenvalue clipping is used to pass a fit.

The PIE model uses one tissue tensor and isotropic diffusivity 0.003 mm²/s. The two PIE fits share normalized signals, initialization, amplitude fitting, box limits, solver and derivative. The experimental penalty adds λ‖D − tr(D)I/3‖² to squared signal residuals using the Frobenius norm and D in units of 0.001 mm²/s. Set λ = 0.5 × number of training volumes × min(0.10, full-region median b0 CV)². This heuristic is specific to this experiment. It indirectly affects fractions through the joint fit. For context see [DTI under low signal quality](https://pmc.ncbi.nlm.nih.gov/articles/PMC2583784/) and [regularized multi-shell estimation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4039075/).

## Prespecified decisions

- Hold out every fifth direction in acquisition order within each nonzero shell. Refit both PIE methods with all b0 frames. On common physical voxels calculate the paired change in withheld RMSE divided by mean b0. Take the median within scan, then across participants by scanner. Require an increase ≤0.005 on each scanner. Record available support separately.
- For known signals use the first ordered AP gradient table per scanner, baseline 1000, diagonal tensors (0.6, 0.8, 1.2) and (0.4, 0.5, 1.5) in the units above, and fractions 0.10, 0.30 and 0.50. Use the same observations per method. Simulate zero noise and 32 independent complex Gaussian magnitude draws at each of SNR 40 and 15, using one NumPy default RNG stream seeded 20261221. Estimate CV by scanner and noise level. Require noiseless absolute error ≤0.001, ≥90% valid and common noisy fits and increases in common-fit MAE ≤0.005 and ≤0.010 respectively.
- The primary method combines the penalty and interior sampling. All six method-by-region results are disclosed. Require all pairs, median absolute scanner difference ≤3 percentage points and upper 95% limit ≤5 separately in both panels. The comparison with full DIPY uses changes in absolute disagreement within common participants. Superiority requires all pairs and an upper limit below zero. Overall success requires both scanner comparisons, manual geometry, simulation and prediction to pass. No alternative can replace the prespecified candidate.
- Report differences in scanner order (second minus first), with participant bootstrap percentile intervals from 10,000 resamples, seed 20261221 reset per contrast. Require ≥2 observations for median intervals. With ≥3 complete participants calculate mean difference, approximate mean ±1.96 SD agreement limits when variable, and single-measure absolute-agreement ICC(A,1) where defined. Require ≥95% finite draws for ICC intervals. Missing pairs remain in planned denominators. Secondary contrasts are descriptive, without multiplicity adjustment.

## Running the research workflow

Use the [earlier study environment and inputs](../nigral_transfer/methods.md). Set `REFERENCE`, `PREVIOUS` and `STUDY` to the same protected directories and `FOLLOWUP` to a new private study directory. Exact replication requires the earlier frozen predictions, weights, verified raw data, transforms and visit records. These are not distributed with PIE. The scripts reject changes in the locked inputs. For another study use the library functions with a new analysis plan and inventory.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/freewater_scanner_inputs.py "$FOLLOWUP" --jobs 3
python scripts/validate_freewater_controls.py "$FOLLOWUP" "$STUDY" "$PREVIOUS" "$REFERENCE"
for p in original transfer
do
    python scripts/extract_freewater_support.py "$FOLLOWUP" "$STUDY" "$PREVIOUS" "$p"
    sha256sum "$FOLLOWUP/signals-$p.json"
done
```

Record those digests before fitting. Supply them as `ORIGINAL_SIGNALS` and `TRANSFER_SIGNALS`, then record the new visit file digests before comparison.

```bash
python scripts/measure_freewater_scanners.py "$FOLLOWUP" "$STUDY" original --lock "$ORIGINAL_SIGNALS"
python scripts/measure_freewater_scanners.py "$FOLLOWUP" "$STUDY" transfer --lock "$TRANSFER_SIGNALS"
sha256sum "$FOLLOWUP"/measured-*.json
```

Supply those last two digests as `ORIGINAL_VISITS` and `TRANSFER_VISITS`.

```bash
python scripts/validate_freewater_scanners.py "$FOLLOWUP" \
    --original-lock "$ORIGINAL_VISITS" --transfer-lock "$TRANSFER_VISITS"
```

The paired reports and decision file contain aggregate results. Keep source images, signals, transforms and visit records private. Within PIE, `project_posterior(..., occupancy=True)` returns counts in label-mask order. Pass those counts, sides, signal matrix and rotated gradients to `visit_diagnostics`. Use `paired_scanner_report` only after verifying subject identity and scanner order. DIPY diagnostics require a single fitting thread per process.
