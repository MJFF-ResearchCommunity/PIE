# Methods and reproduction for the tensor comparison

[Results](README.md) · [Research index](../README.md)

## Study sequence

Both cohorts had been analyzed before. PIE recorded a local prospective analysis plan on 21 December 2026 at 15:17:19 UTC, before fitting the new models. It specified the unpenalized log-tensor method, a stronger penalty, signal simulations, coverage, prediction and repeatability. After observing those results, a separate local specification at 15:21:43 UTC added the weaker penalty, a local noise diagnostic and simulations with fresh directions and noise. These are versioned local records without an independent registration timestamp. There was no independent human confirmation cohort.

## Tissue parameterization

[Hoy et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4312191/) motivated the balanced acquisition simulation. [Fillard et al.](https://www-sop.inria.fr/asclepios/Publications/Pierre.Fillard/Fillard.TMI.2007.pdf) describe diffusion tensor estimation using matrix logarithms. [Regularized multi-shell estimation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4039075/) provides context for stabilizing compartment fits. The implementation below uses an independent voxel-wise shape penalty. The multiplier values and decision rules are experimental choices specific to this analysis.

PIE fits S₀[(1 − f) exp(−b gᵀDg) + f exp(−0.003 b)]. The existing calibration estimates log-linear gain drift and effective noise from measured b0s in an eroded brain mask. Apply gain and the expected Rician magnitude before computing squared residuals. Retain only supported b-values and keep the full temporal schedule for calibration. Each fit estimates amplitude, fraction and six tensor coordinates. Initialization uses the voxel median reference, f = 0.2 and isotropic tissue diffusivity 0.0008 mm²/s.

Write D = 0.001 exp(H) mm²/s, where H is symmetric and exp is the matrix exponential. PIE evaluates the derivative in the eigenbasis using stable divided differences at repeated eigenvalues. Add the following term to the sum of squared residuals normalized by the squared voxel reference.

```text
(strength × effective_noise_SD / voxel_reference)² × ||H − trace(H) I/3||²_F
```

Use strengths 0, 2 and 0.5 for the unpenalized, stronger and weaker log-tensor fits. Off-diagonal terms count twice. The penalty has no explicit fraction or mean log-diffusivity term. Joint fitting can still bias both. No penalty borrows adjacent voxels or information from other visits.

Require solver convergence, finite parameters and residuals, no active amplitude or tensor box bounds and full signal Jacobian rank in both physical and log coordinates without penalty rows. Reject physical tensor entries of magnitude ≥0.010 mm²/s and minimum eigenvalues ≤10⁻⁶ mm²/s. Failed fractions remain missing. The original calibrated control uses its unchanged negative-eigenvalue tolerance. Removing its near-singular accepted solutions left 814 valid fits and seven usable scans in ds006072, and 4,602 fits and 62 scans in B-Q MINDED. Fractions ≤0.001 count as near zero. No accepted fraction reached 0.999 in either study.

For the exploratory sensitivity estimate, project the derivative of predicted magnitude with respect to f off the columns for amplitude and tissue components. Divide the effective noise scale by the norm of the remaining derivative in consistent units. Flag values above 0.10 fraction SD and keep them in the analysis. This first-order approximation assumes independent errors. It omits penalties, model mismatch, spatial correlation and bias at the parameter bounds. It is not an empirical confidence interval.

## Panels and decisions

The [baseline protocol](../freewater_reference_design/methods.md) supplies the 14 rigidly aligned visits, gradients and withheld 1,000 shell. The [scanner protocol](../freewater_acquisition/methods.md) supplies 152 frozen acquisitions from B-Q MINDED. Exclude the 2,800 shell from fitting. The validation driver verifies the manifests and per-file hashes, checks placement and compares each recomputed control against the archived counts, means and medians. A mismatch stops the comparison. The same spatial samples, b0 calibration and gradient rotations enter all estimators.

Require three or more valid voxels and ≥80% coverage on each side. Average left and right means equally. Evaluate median absolute difference in percentage points. Each contrast requires every planned person, a median ≤3 and upper 95% percentile bootstrap limit ≤5 (10,000 complete-person draws, seed 20261221). A scan missing from an average makes the average missing. For matched changes subtract each person's control error before summarizing. Descriptive intervals on very few complete people are unstable.

For the 1,000 shell, calculate RMSE per voxel over withheld directions divided by the mean measured b0. Take the median on common voxels per visit, average the two visits, then summarize and bootstrap people. The prediction guard requires all seven people and median paired deterioration ≤0.5 percentage points. Both penalties met it. The stronger fit changed error by +0.052 [−0.003, +0.099] points. Prediction is evaluated separately from bilateral coverage.

The simulation crossed two schedules (6 b0s and 32/32 directions or 7 b0s and 15/60), three fractions (0.10, 0.35 and 0.70) and three rotated tissue eigenvalue sets in 0.001 mm²/s ([0.8, 0.8, 0.8], [1.3, 0.6, 0.5] and [1.7, 0.5, 0.2]). Use unit gain and known noise. Simulate an exact example and independent Rician samples at SNR 20 and 40. Require noiseless fraction error ≤10⁻⁵. The original and fresh series use 64 and 256 noise realizations per cell with seeds 20261221 and 20261222 respectively. The latter is a sensitivity analysis on the same model family.

## Reproduce

Provide a separate output directory and the earlier verified inputs outside the repository. Set `BASELINES` to the ds006072 study directory, `TEMPLATES` to the reference template directory and `ACQUISITION` to the earlier free-water acquisition study directory containing B-Q MINDED records and frozen inputs. Use the PIE imaging environment with NumPy, SciPy, NiBabel, ANTsPy, DIPY and SimpleITK.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
python scripts/simulate_water_tensor.py "$OUTPUT"
python scripts/simulate_water_tensor.py "$OUTPUT" --fresh
python scripts/validate_water_tensor.py "$OUTPUT" baseline "$BASELINES" --refs "$TEMPLATES"
python scripts/validate_water_tensor.py "$OUTPUT" antwerp "$ACQUISITION"
python -m pytest -q tests/test_water_tensor.py tests/test_water_protocol.py tests/test_robust_water.py
```

The commands emit original and exploratory summaries separately. They reject changes to previously sealed outputs. Per-visit records stay in the private study directory. The clean replay used verified motion-corrected images for the baseline panel and previously extracted regional signals for the scanner panel. The study did not rerun upstream motion estimation or scanner acquisition.
