# Repeating the acquisition and free-water study

[Results](README.md) · [Previous full-region analysis](../freewater_scanners/methods.md) · [Initial diffusion comparisons](../README.md#diffusion-mri-and-free-water)

## Design and sources

The study plan was recorded locally on 21 December 2026 UTC before new signal extraction or fitting. The SHA-256 digest of the original record is `90178cc1cb1b5afa5e70356f1a1f055ad51aaf10ddc7ffceaf7a5f63dd65fc1e`. Previous outcomes and acquisition metadata were known. Neither the registration nor the separate post-result supplement carries an independent timestamp. All visit estimates were frozen before pairing. No thresholds or clinical defaults were changed.

- [B-Q MINDED](https://doi.org/10.5281/zenodo.6473268) and the [test–retest study](https://doi.org/10.3389/fnins.2025.1591169) provide 38 participants with four DKI runs each. Process all 152 PA acquisitions as delivered with the previous per-scan Pauli posterior atlas on the mean unweighted image. Keep the morphology, gradients and independent registrations unchanged. There is no new correction for motion, eddy currents or susceptibility distortion. The experiment isolates changes to the signal estimator within this processing path. Repeatability can still reflect placement error.
- [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1), provides a separate stress test. Use the previous 40 and 20 ordered first visits and the full anatomical support. The second panel overlaps the first by ten participants. Reuse verified topup and rigid correction with rotated gradients and previously frozen independent T1 placements. Check native signal correspondence and preserve failed visits.
- We thank the participants and study teams. No images, participant-level measurements, trained model weights or identifiable records are distributed. Prior geometry and data credits are in the [T1 transfer report](../nigral_transfer/README.md).

The loader verifies the original archive and member checksums, nominal b values, gradient geometry, volume order and timing. Original B-Q MINDED source headers specify millimeters and seconds. Registration emitted unit warnings for intermediate images. The original 2.5 mm spacing, 8.1 s repetition time, prior registration overlap, counts and checked DIPY means reproduced. Require identical bilateral counts and availability and a mean difference ≤0.000001. On ON-Harmony require equivalent reproduction of full-region linear-loss PIE, including fit rejection counts.

## Per-scan estimation

The unit of calibration is one visit. Use only true unweighted frames. Erode the existing brain mask by one six-connected voxel layer and require at least 1,000 voxels positive and finite throughout the reference series. Require at least four references spanning half the acquisition. The B-Q MINDED reference indices are 0, 1, 31, 61, 91 and 121. Intervening high-b frames retain their original time indices.

1. Divide each reference series by its median. At each reference frame take the median across voxels. Regress its logarithm on the frame index with intercept. For slope β, set gain at frame i to exp(β × (i − mean reference index)). Assume equal frame spacing. Reject calibration if any gain falls outside [0.75, 1.25]. This global trend is motivated by [Vos et al.](https://doi.org/10.1002/mrm.26124).
2. On each original reference series fit an amplitude times the reference gains. With k references, divide the median residual Euclidean norm across voxels by the square root of the median of a chi-square variable with k−1 degrees of freedom. Treat the result as an effective native noise SD. Movement and reconstruction artifacts can inflate it. Spatially varying, correlated or non-Rician noise can violate this approximation.
3. Use the standard two-compartment signal with fitted amplitude and fraction, a tissue tensor and isotropic diffusivity 0.003 mm²/s. Use b ≤2,050 s/mm². The control minimizes squared residuals on normalized signal. The three alternatives supply only the gain, only the effective noise scale or both. Calibration failures prevent all three alternatives. The combined method is primary. For noise-aware fits, predict the expected magnitude of the complex signal plus two independent Gaussian noise components, using scaled Bessel functions and the analytic derivative. This is a mean response fit. See [magnitude-noise bias](https://nyu-diffusionmri.github.io/DESIGNER-v2/docs/TMI/Rician-bias/) and [OBSIDIAN](https://doi.org/10.1002/mrm.28773) for background. The estimator here is specific to PIE.
4. Require positive finite input, convergence, acceptable amplitude and tensor bounds, fraction in [0,1], full data Jacobian rank and minimum raw tissue eigenvalue ≥−10⁻¹² mm²/s. Keep failures. Report the number of acceptable fits near either fraction limit (≤0.001 or ≥0.999). Require ≥3 acceptable estimates and ≥80% of selected voxels per side. Average the two side means equally.

### Inference and registration criteria

Compare the scanner means of both repeats, then each same-scanner repeat and the two corresponding cross-scanner pairs. Retain each missing measurement. Repeat differences are second minus first and scanner differences are Skyra minus Prisma or the second listed instrument minus the first. The primary panel requires complete measurements and median absolute difference ≤3 percentage points with an upper 95% limit ≤5 on all five comparisons. Prespecified superiority over the uncorrected control requires all people and a negative upper limit on the primary paired change in absolute error. For four complete runs, calculate the within-person mean absolute difference across scanners for matching repeats and compare with the mean absolute retest difference across the two scanners.

Use 10,000 participant bootstrap draws, percentile intervals, NumPy default RNG seed 20261221 reset per contrast. Never count repeated visits, sides or voxels as independent people. Require ≥2 people for median intervals. The existing agreement routine reports bias, limits (mean ±1.96 SD when variable) and ICC(A,1) at ≥3 pairs with identifiable variance as appropriate. ICC intervals require 95% finite draws. For the two-person primary result, the signed mean is separately tabulated. Report all other variants descriptively.

Withhold every fifth direction in order per fitted shell, refit both methods on remaining directions with all b0 frames and retain the original calibration time grid. In B-Q MINDED, additionally predict the entire withheld 2,800 shell from fits to b = 0, 700 and 1,200. For each voxel, divide prediction errors by mean b0. Record bias and RMSE on common acceptable fits, take the median within each visit, then average over required repeats before the participant median. The within-shell prediction requirement is ≥90% placed visits with common fits, ≥80% of eligible people providing all required repeats and median RMSE increase ≤0.005 per instrument. Extrapolation is descriptive.

Simulations use the first Prisma and first placed scanner schedules for the four ON-Harmony instruments. For each, use two diagonal tissue tensors (0.6, 0.8, 1.2) and (0.4, 0.5, 1.5) in 0.001 mm²/s, fractions 0.10, 0.30 and 0.50, amplitude 1,000 and exponential first-to-last changes of 0% and −6%. Generate separate 4,096-voxel reference sets with uniform amplitudes from 800 to 1,200. Use one noiseless and 32 magnitude-noise draws per cell at each noisy level, one RNG stream seeded 20261221. Require all candidate noiseless errors ≤0.001, ≥90% physical and common coverage per noisy level and mean absolute error increase ≤0.005 at each noisy level, with strict improvement at SNR 15. B-Q success requires agreement, prediction and simulation. Transfer requires those plus both additional agreement and prediction tests.

For timing sensitivity assume equal proton densities, T1 of 1.2 and 4 s for tissue and free water, tissue T2 of 50, 70 or 90 ms and water T2 of 1.5 s. Convert the odds of each bilateral estimate using the ratio of free-to-tissue weights at reference timing to the ratio at observed timing. The reference is TE 80 ms and TR 5 s, with weight (1 − exp(−TR/T1)) exp(−TE/T2). This [relaxation sensitivity](https://pmc.ncbi.nlm.nih.gov/articles/PMC10100575/) cannot identify compartment T2 from a single echo. It has no role in the primary decision.

## Exploratory design comparison

After the original analysis, hold the 25 and 45 encoded directions and six baseline frames fixed on the first Prisma schedule. Contrast 700/1,200 with 500/1,500 and 1,000/2,000 s/mm². [Hoy et al.](https://pubmed.ncbi.nlm.nih.gov/25271843/) motivated the wider spacing. The counts and model differ from that study. At each of six known tissue and fraction combinations, generate 128 paired draws with identical complex noise across designs, SNR 15, seed 20261222. Supply the exact scale and unit gain. The comparison ignores changes to achievable timing, motion and noise under a real protocol.

As a separate local calculation, project the fraction derivative off the amplitude and six tensor derivatives. Divide relative SD 1/15 by the remaining derivative norm. Median idealized local SD was 11.73, 7.79 and 9.60 points for those three schedules. Including the 75 additional directions at 2,800 only in this calculation gave 5.63 points, using 151 observations in total. The extra samples and assumption of a correct high-b signal model preclude direct comparison as a fixed-time protocol.

## Software and reproduction

The reusable functions are `calibrate_baselines` and `retime_fraction` in `pie.imaging.water_signal`, `fit_acquisition_water` in `robust_water`, `acquisition_water` in `water_acquisition`, `water_study` in `water_repeatability` and `fraction_sensitivity` in `water_design_qc`. Calibration accepts eroded brain samples by true b0 frame in native units and the full b-value schedule. For prediction, subset the resulting gain vector with the same indices used for signals and gradients.

Use the [prior study setup](../freewater_scanners/methods.md) and its protected `FOLLOWUP`, `STUDY` and `PREVIOUS` directories. `ANTWERP` contains the verified B-Q MINDED archive, earlier measurements and templates. `RUN` is a new private directory. Exact replay needs these earlier records. The scripts reject incompatible versions. From the PIE root run the following in a POSIX environment.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/collect_water_acquisition.py "$RUN" "$ANTWERP" antwerp
python scripts/collect_water_acquisition.py "$RUN" "$FOLLOWUP" original --transfer "$STUDY" --earlier "$PREVIOUS"
python scripts/collect_water_acquisition.py "$RUN" "$FOLLOWUP" transfer
sha256sum "$RUN"/inputs-*.json
```

Freeze those digests as `A`, `B` and `C` in antwerp, original and transfer order. Capture the visit and simulation hashes before scoring.

```bash
python scripts/measure_water_acquisition.py "$RUN" "$ANTWERP" antwerp --lock "$A"
python scripts/measure_water_acquisition.py "$RUN" "$FOLLOWUP" original --lock "$B"
python scripts/measure_water_acquisition.py "$RUN" "$FOLLOWUP" transfer --lock "$C"
(cd "$RUN" && sha256sum visits-*.json > visit-locks.sha256)
python scripts/simulate_water_acquisition.py "$RUN" --antwerp "$A" --original "$B" --transfer "$C"
sha256sum "$RUN/controls.json"
```

Use the stored controls digest as `CONTROL` and the antwerp visit digest as `VISITS`. The last command produces only the exploratory study.

```bash
python scripts/validate_water_acquisition.py "$RUN" "$ANTWERP" "$FOLLOWUP" --locks "$RUN/visit-locks.sha256" --controls "$CONTROL"
python scripts/compare_water_designs.py "$RUN" --lock "$A" --visits "$VISITS"
```

The aggregate reports contain the planned counts and failure categories. Individual measurement files and images are excluded from the public documentation.
