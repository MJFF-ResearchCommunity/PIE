# Reproducing the noise variability study

Read the [results](README.md), [primary plan](plan.md) and [secondary plan](scale.md). The primary plan predates the new measurements. The secondary plan follows the observed contrast between noise in image units and published signal-to-noise ratio (SNR). Both records are local. The design reuses data and is intended for method development.

## Measurements

- `pie.imaging.acquisition_noise.NoiseTemplate` estimates geometric mean patch scales from reference noise maps. On a new map it predicts only positions omitted from calibration. `crossfit_profiles` excludes the whole map from its template. `assess_rf_off` expects magnitude images with acquisition in the last dimension, a common grid and confirmed excitation-off provenance. Its scale is the square root of half the mean squared magnitude in each patch, assuming an effective Rayleigh model. Reconstruction and spatial correlation can change this interpretation.
- Complementary halves are defined by the parity of the sum of three patch indices. The slab sensitivity instead predicts the nine central x positions from both outside slabs. The fixed and adaptive estimates have the same held-out support. Errors are absolute deviations of prediction divided by observation from one. Comparisons count images or sessions using their median errors. Full map estimates are never available to their own predictor.
- For the block study the [MASSIVE description](https://doi.org/10.1002/mrm.26259) and the original lookup table define set number, scan order and SNR method 1. Check that scan order spans 1–8,000, that each set has one session and phase/sign combination and that the imposed b-values match with coincident baseline positions. Baseline means use a three-dimensional foreground selected by Otsu thresholding on the first b0, retaining the largest face-connected component and eroding once. This approximation differs from the authors' brain mask. The raw map comparison uses stack position only. It does not pair the records for fitting.
- `relative_signal` cancels any common positive scale. `session_predictions` accepts session-by-position matrices with a protocol code per row. For each position it estimates a multiplicative correction from the remaining sessions of the same protocol. `evaluate_sessions` compares with a reference using the same training cells. Only the reference uses a constant input proxy. A correct comparison keeps the positions ordered and does not pool protocols.
- `pie.imaging.directional_noise.directional_noise_trials` uses identical complex-noise draws across comparators, with a magnitude observation and the existing 1.25 directional threshold. The nuisance case deliberately reuses the identical coherent observation with a different physical interpretation. Its rate is copied from the same detections, with no additional independent trials. No localization or patient outcome is modeled.

## Inputs and commands

Use an isolated PIE imaging environment with the imaging dependencies, including scikit-image, and install `xlrd==2.0.2` there for the original binary spreadsheet. Run in a project root with LF protocol files. Use the [MASSIVE source](https://www.massive-data.org/) for the unsorted acquisitions, imposed gradients, noise scans and the original lookup workbook saved as `Supplemental.xls`. Use the acquired water phantom archive from [St-Jean et al.](https://doi.org/10.5281/zenodo.2483105), CC BY 4.0, as in the [earlier phantom analysis](../coordinate_transfer/noise.md). Respect the respective access terms. The plans contain the required file digests.

Obtain the prior `noise_records.json` from a private run of `scripts/validate_massive_acquisition.py` following the [acquisition study](../human_acquisition/methods.md). This step computes the unchanged spectral and baseline difference estimates. Only the three MASSIVE archives and the prior protocol and inventory files are required for that driver. The other human datasets in the previous study are outside this analysis.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
prior=/path/to/private/acquisition-study
raw="$prior/raw"
table=/path/to/Supplemental.xls
phantom=/path/to/acquired_water_phantom.zip
out=/path/to/private/noise-study
mkdir -p "$out"
cp documentation/research/noise_variability/{plan,scale}.md "$out/"
python -m pytest -q tests/test_acquisition_noise.py
python scripts/validate_noise_variation.py "$out" "$raw/noise.zip" "$phantom"
python scripts/validate_block_noise.py "$out" "$raw" "$table" "$prior/noise_records.json"
python scripts/validate_relative_noise.py "$out"
```

Files ending in `_records.json` contain private intermediate observations. Keep them outside source control. The aggregate files are `variation.json`, `screen.json`, `blocks.json` and `scale.json`. A sealed record cannot be overwritten with differing content. Exact hashing of prior numerical results may flag changes of software or floating-point implementation. Investigate a discrepancy before treating it as a reproduction.

## Verification

The initial block invocation stopped at the input check before reading the workbook. The plan labels a prior file with the word “Previous”. The driver now recognizes that label and checks the unchanged digest. The study plan, input data, criteria and analytic ordering were unchanged.

Eleven targeted controls passed. An isolated run of 84 selected test files excluding PPMI tests passed 764 tests with one runtime warning from DIPY local PCA in the pre-existing denoising test. Replaying the three study drivers with identical inputs reproduced all eight JSON files byte for byte. A separate calculation using products in place of summed logarithms verified the withheld predictions and decisions. In one descriptive reference ranking, floating-point evaluation split a numerical tie. The reference SNR rank was 0.775445 using the stored values and 0.775451 after rounding to ten decimal places. No candidate rank, error or decision depended on that tie.
