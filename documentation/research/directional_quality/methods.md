# Methods and reproducibility for directional quality testing

[Study results](README.md) · 22 December 2026 UTC

## Registration and scope

The time sequence below comes from a separate local version history. The plans are prospective for the corresponding new tests. The histories have no independent timestamp certification or public registry identifier. Earlier measurements on the human panels and the design of the simulation family were known. The new simulations draw fresh cases from this family. These are development experiments with reused human data.

| UTC | Local record | Event |
| --- | --- | --- |
| 04:55:44 | `d2b6ea1` | [Simulation and estimators](plan.md) and [human analysis](repeats.md) locked before implementation |
| 04:56:21 to 04:59:56 | `d2250f4` to `30cd56e` | Algorithms, challenges, validation and tests |
| 05:00:47 | `81b59d7` | [Preflight discrepancy](precision.md) documented before repair |
| 05:00:58 | `4e7db1d` | Preserve original control precision and test the call |
| 05:01:33 to 05:03:34 | `bd932b3`, `7d1bd56` | Primary human and simulated results recorded |
| 05:05:46 | `ea50980` | [Second-shell prediction](shells.md) locked after primary results |
| 05:06:04 to 05:07:10 | `3d1e298` to `b8dafdc` | Separate simulation cases, prediction, driver and tests |
| 05:07:41 | `ddbdc7b` | Secondary diagnostic results recorded |

The first run stopped at an exact control digest. A scalar conversion changed the previous joint control's arithmetic. We preserved the original baseline type and required exact agreement on both full panels. No candidate endpoint had been examined at the stop. Both previous measurement files reproduced byte for byte. The secondary experiment also required exact agreement for all 216 high-shell evidence results. Replaying the primary study after sharing the quadratic design code produced the identical five primary files.

## Rationale and inputs

[Veraart et al.](https://pubmed.ncbi.nlm.nih.gov/26599599/) estimated local noise using the covariance eigenspectrum. Our registered neighborhoods permit measurement of postprocessing residuals. Receiver noise, interpolation, tissue variation and model error can all contribute. [Andersson et al.](https://pubmed.ncbi.nlm.nih.gov/27393418/) integrated dropout detection and replacement with movement and distortion correction. [Sairanen and Andersson](https://pubmed.ncbi.nlm.nih.gov/37820862/) evaluated replacement and downweighting using angular models. These studies motivate testing local losses and separating detection from mitigation. PIE's procedure below operates on retained regional data and leaves the original correction pipeline intact.

We thank the participants and investigators in both datasets. The [input preparation and provenance](../anatomical_repeats/methods.md) and [earlier controls](../multitissue/repeats.md) define the exact panels.

- [OpenNeuro ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) provided two later visits in seven people. Each pair shares one T1, with independent diffusion registration. The analysis retained seven baselines and 15 and 60 directions at 500 and 1,500 s/mm², respectively, at TE 83 ms. Rigid correction was available. Compatible reverse encoding had not been verified.
- [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1) provided two Nottingham acquisitions for each of 20 people with separate T1 images. Each had five or seven nominal baselines and 50 directions at each of 1,000 and 2,000 s/mm². TE ranged from 70.438 to 71.204 ms on the first scanner and 89.075 to 98.356 ms on the second. Previous opposing-encoding correction, rigid correction and gradient rotation were retained. We added no eddy-current correction.

Neighborhoods comprise 7 × 7 × 5 local voxels per side on the corrected grid. Each plane is a local z index. It cannot be equated to a whole original scanner slice. Panel membership, input hashes, coordinates, gradient design, registrations, echoes and motion provenance are checked before summarizing. We make no per-direction motion attribution. Acquisition position, scanner, echo, quality and anatomy may covary.

## Directional analysis

For unit direction g, the model uses the nine entries of ggᵀ, centered over directions. This redundant representation applies the same ridge penalty under rotations and sign reversal. The intercept is unpenalized. With centered design X and n directions the smoother is H = 11ᵀ/n + X(XᵀX + 0.25 I)⁻¹Xᵀ. The error operator divides each row of I − H by 1 − Hᵢᵢ. Tests verify direct leave-one-out refits, sign and rotation invariance, explicit permutations and training isolation.

- **Quality.** Divide signal by median regional baseline. Normalize each error row to unit Euclidean length for homogeneous independent noise gain. Subtract the median within each plane. Directional scale is 1.4826 times median absolute residual over voxels. A plane median must fall below −0.08 and more than 3.5 robust standard deviations below the pooled shell median to trigger a loss flag.
- **Prediction.** Skill equals one minus held-out squared error divided by held-out intercept-only squared error. Compare with 99 jointly permuted gradient assignments, counting ties against the observation. A plus-one permutation p-value ≤0.05 and positive skill define detectable directional variation of the full-shell scale. These rankings are diagnostic. Heterogeneous variance, acquisition order, dependencies between fitted residuals and nonexchangeable errors limit formal interpretation.
- **Spatial contrast.** For each training half, use the high shell and at least 24 voxels with ≥95% prior mass outside the ipsilateral nigra. Divide by each voxel's median training baseline and subtract each plane's mean response. Require skill ≥0.05 and a lower loss than all 99 permutations (p = 0.01). Disrupted controls use a separate reassignment and a fresh reference distribution. The labels move together across voxels. This preserves spatial dependence.
- **Estimation.** The multitissue update also requires the earlier strength >1.25. Otherwise the fit retains static separation. Weighted training rescales the projected training frames by the shell median dispersion divided by frame dispersion, restricted to [0.25, 1], with flagged frames set to 0.25 and baseline amplitudes left at one. The new amplitudes affect spatial optimization only. The original observations in the other half enter the fraction fit. Nominal noise scaling, spatial limits, tissue conditioning, gain, tensor and boundary checks remain in force. The behavioral change requires an explicit quality rule.

## Measured variation and injections

Each row reports medians of within-person medians. Scale is in baseline units. Ratio is the 90th divided by 10th percentile of dispersion across directions. The correlation compares left and right dispersion vectors in each acquisition. Counts are side–acquisition observations.

| Panel and b | Scale [95%] | Ratio [95%] | Dispersion skill [95%] | Directional / sides | Left–right ρ [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visits 500 | 0.042 [0.039, 0.050] | 1.31 [1.28, 1.33] | -0.168 [-0.357, 0.059] | 4 / 28 | 0.20 [0.19, 0.34] |
| Visits 1500 | 0.041 [0.038, 0.045] | 1.43 [1.37, 1.55] | 0.126 [0.051, 0.170] | 24 / 28 | 0.27 [0.11, 0.47] |
| Scanners 1000 | 0.059 [0.052, 0.061] | 1.36 [1.35, 1.38] | -0.008 [-0.048, 0.019] | 24 / 80 | 0.41 [0.34, 0.47] |
| Scanners 2000 | 0.055 [0.052, 0.061] | 1.41 [1.40, 1.47] | 0.051 [-0.016, 0.084] | 43 / 80 | 0.26 [0.21, 0.45] |

For each side and shell, two separate copies were perturbed. One local plane in one frame lost 60% of signal. A different frame received independent Gaussian noise with SD √8 times the measured median shell dispersion in original intensity units. This approximates tripling the SD under a simple independent noise model. Success for added noise meant ranking in the highest 10% of dispersion rounded up. Before counts apply the same tests to the selected locations before injection. Flag totals and scan counts use unmodified data. No specificity estimate is available on unmodified scans.

| Panel and b | Flagged / cells | Scans affected | Injected losses found | Before | Noisy frames found | Before |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits 500 | 0 / 2100 | 0 / 14 | 28 / 28 | 0 | 28 / 28 | 1 |
| Visits 1500 | 1 / 8400 | 1 / 14 | 28 / 28 | 0 | 28 / 28 | 0 |
| Scanners 1000 | 8 / 20000 | 4 / 40 | 77 / 80 | 0 | 80 / 80 | 8 |
| Scanners 2000 | 6 / 20000 | 2 / 40 | 72 / 80 | 0 | 80 / 80 | 4 |

Spearman correlations between the recorded motion summaries and high-shell dispersion were −0.750 and −0.429 across the two visit positions and 0.002 and 0.618 across scanner positions. Correlations with high-shell flagged counts were −0.408 and undefined (constant count) for visits, 0.139 and −0.378 for scanners. The first panel uses mean rigid translation, the second the saved mean motion in mm. Samples were seven and 20 people per position. These descriptive results cannot isolate the cause of variation.

## Reliability and failures

Left and right columns are median absolute differences in points, with pair count in parentheses. Average uses the mean of the absolute side differences for each complete pair. All failed sides were tensor failures. Boundary and near-zero counts are side fits and can overlap. Near zero means fraction ≤0.00001. Capped counts record training halves reaching the spatial constraint. Static has no update. Failed fits stay missing.

| Panel and method | Left (n) | Right (n) | Average [95%] | Valid scans | Failed sides | Boundary / near zero | Capped folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits · Weighted | 2.65 (7) | 6.96 (7) | 4.76 [1.43, 8.62] | 14 / 14 | 0 | 9 / 9 | 18 / 56 |
| Visits · Evidence | 2.46 (7) | 6.96 (7) | 4.74 [1.30, 8.58] | 14 / 14 | 0 | 7 / 7 | 15 / 56 |
| Visits · Previous | 2.46 (7) | 6.96 (7) | 4.74 [1.30, 8.58] | 14 / 14 | 0 | 7 / 7 | 15 / 56 |
| Visits · Static | 4.90 (6) | 4.96 (7) | 7.30 [2.00, 10.66] | 13 / 14 | 1 | 6 / 6 | 0 / 56 |
| Scanners · Weighted | 8.65 (17) | 6.68 (16) | 7.73 [4.42, 22.47] | 35 / 40 | 9 | 6 / 6 | 65 / 160 |
| Scanners · Evidence | 8.52 (17) | 6.33 (16) | 7.59 [5.02, 22.87] | 35 / 40 | 9 | 7 / 7 | 63 / 160 |
| Scanners · Previous | 8.52 (17) | 6.33 (16) | 7.59 [5.02, 22.87] | 35 / 40 | 9 | 7 / 7 | 67 / 160 |
| Scanners · Static | 10.12 (16) | 8.48 (16) | 8.98 [4.62, 24.09] | 34 / 40 | 10 | 12 / 12 | 0 / 160 |

The following contrasts are the median paired reduction in absolute bilateral discrepancy (comparator minus weighted, percentage points). Intervals are 97.5%. Positive favors weighting. Pair counts in parentheses require both methods. Medians of paired contrasts can differ from differences of medians. Superiority required a positive lower bound and complete coverage for every comparator on both panels.

| Panel | vs evidence (n) | vs previous (n) | vs static (n) |
| --- | ---: | ---: | ---: |
| Visits | 0.000 [-0.070, 0.046] (7) | 0.000 [-0.070, 0.046] (7) | -0.293 [-3.230, 2.748] (6) |
| Scanners | 0.078 [-0.019, 0.288] (16) | 0.078 [-0.129, 0.288] (16) | -0.476 [-2.210, 2.493] (15) |

## Simulation and fraction comparisons

The [primary simulation](../../../pie/imaging/directional_phantom.py) uses 100 bent ellipsoids split into a posterior target and remainder. Initial localization is displaced by 0.5 mm. The background has a diffusion tensor and may contain a separate band with a different response. A curved boundary and integrated subvoxel fractions mix the tissues in a 2 mm grid. This is a controlled geometry with prescribed tensors. The generator deliberately reuses the same spatial family and related tensor models as the analysis. Generalization to other anatomy and acquisition physics is untested.

There are six b0s and 32 matched directions at each of 500 and 1,500 s/mm² at TE 90 ms. Real and imaginary Gaussian noise of SD 0.035 per component is added before magnitude formation. Interventions share random draws within a scene. Directional variation multiplies SD by 1 + 2 cos² θ about a random axis. Sparse loss removes 60% of signal from two local plane–frame cells per shell. Smooth loss affects one plane with up to 40% attenuation. Focal attenuation multiplies signal by 1 − 0.6 t cos² θ in the absence of a band, where t is the local occupancy of the hypothetical band.

Absolute fraction errors and paired reductions use percentage points. All methods had 100 valid cases per condition and zero boundary fits. Under combined corruption the previous and evidence-only methods reached the spatial cap in 24/200 halves each, compared with zero for weighted. Previous also reached the cap in 3/200 sparse-loss halves. All other counts were zero.

| Scene | Weighted error [95%] | vs evidence [97.5%] | vs previous [97.5%] | vs static [97.5%] |
| --- | ---: | ---: | ---: | ---: |
| Constant noise | 0.693 [0.581, 0.826] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Directional noise | 1.129 [0.873, 1.492] | 0.000 [0.000, 0.000] | 0.012 [-0.084, 0.140] | 0.000 [0.000, 0.000] |
| Sparse loss | 1.487 [1.228, 1.937] | 0.000 [0.000, 0.000] | -0.053 [-0.151, 0.071] | 0.000 [0.000, 0.000] |
| Smooth plane loss | 9.986 [9.549, 10.600] | 0.000 [0.000, 0.000] | -0.179 [-0.324, -0.017] | 0.000 [0.000, 0.000] |
| Band | 0.771 [0.580, 0.952] | 0.000 [-0.006, 0.010] | 0.000 [-0.006, 0.010] | -0.022 [-0.110, 0.063] |
| Band + noise + loss | 2.247 [1.701, 2.871] | -0.252 [-0.455, -0.039] | -0.252 [-0.455, -0.039] | -0.064 [-0.144, 0.077] |
| Focal attenuation | 2.042 [1.455, 2.226] | 0.000 [0.000, 0.000] | -0.832 [-1.298, -0.476] | 0.000 [0.000, 0.000] |

All intervals use 10,000 bootstrap draws of complete scenes or people, with seed 2026122231 reset per endpoint. Continuous paired comparisons use 97.5% percentile intervals. Other medians use 95%. Small sample sizes and missing bilateral outcomes constrain interpretation. The comparisons are reported as planned and do not select a method from the most favorable condition.

## Secondary prediction test

The [shell predictor](../../../pie/imaging/shell_prediction.py) compares low-shell squared prediction error under no contrast, unchanged contrast and contrast multiplied by low b divided by high b. It uses log intensity relative to each voxel's training baseline with a floor of 0.02, removes plane and voxel means, fits the angular model on the high shell and evaluates on the low shell's own directions. Scaling must strictly beat both alternatives and the original angular evidence must pass. Only the high shell supplies coefficients. Relative advantage equals (unchanged loss − scaled loss) / zero-model loss. A positive value alone does not guarantee that scaling beats zero. No advantage score was missing.

The second experiment used 100 additional scenes and two halves per scene. Each row comprises 200 folds and 1,015,296 voxel–frame values. High only counts the first test in isolation. Scaled wins counts the second in isolation. Both counts the intersection. Clamped values are reported separately for each condition.

| Scene | High only | Scaled wins | Both | Relative advantage [95%] | Clamped values |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant noise | 0 | 0 | 0 | 1.294 [1.281, 1.311] | 0 |
| Directional noise | 0 | 0 | 0 | 1.357 [1.322, 1.373] | 68 |
| Sparse loss | 0 | 0 | 0 | 1.302 [1.285, 1.319] | 24 |
| Smooth plane loss | 0 | 0 | 0 | 1.299 [1.287, 1.317] | 0 |
| Band | 200 | 200 | 200 | 2.418 [2.393, 2.436] | 5 |
| Band + noise + loss | 200 | 200 | 200 | 1.874 [1.842, 1.903] | 270 |
| Focal attenuation | 42 | 97 | 11 | 0.010 [0.001, 0.017] | 41 |
| b-dependent focal attenuation | 76 | 199 | 76 | 2.123 [2.103, 2.162] | 52 |
| Band + focal attenuation | 200 | 200 | 200 | 0.782 [0.700, 0.886] | 215 |

The focal condition met the relative halving criterion and missed the ≤5% absolute criterion. All other formal checks passed. The final two conditions were diagnostic. The b-dependent artifact uses exp(−0.0006 b t cos² θ). This directly mimics the assumed angular scaling. The mixed condition overlays the fixed attenuation on a tissue band. The signals in these simulations are simplified, and the model cannot identify the biological origin of a scaled response.

| Panel | Folds | High only | Scaled wins | Both | Relative advantage [95%] | Clamped / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits overall | 56 | 56 | 56 | 56 | 0.955 [0.904, 1.072] | 67 / 290925 |
| Visits first | 28 | 28 | 28 | 28 | 0.974 [0.927, 1.125] | 9 / 144450 |
| Visits second | 28 | 28 | 28 | 28 | 0.915 [0.883, 1.055] | 58 / 146475 |
| Scanners overall | 160 | 156 | 157 | 153 | 0.145 [0.127, 0.163] | 1323 / 1085000 |
| Scanners first | 80 | 80 | 80 | 80 | 0.146 [0.129, 0.194] | 756 / 547100 |
| Scanners second | 80 | 76 | 77 | 73 | 0.129 [0.098, 0.172] | 567 / 537900 |

These counts use the original scans. The visit and scanner panels differ in strength ratio, direction sets and preprocessing. Relative advantage magnitudes should be interpreted within each panel. No threshold was fitted to the measured scans and no fraction was recomputed for this secondary check.

## Reproduction

The library provides [angular checks](../../../pie/imaging/directional_quality.py), [training rules](../../../pie/imaging/directional_training.py), [artifact challenges](../../../pie/imaging/directional_observations.py), [aggregate endpoints](../../../pie/imaging/directional_evidence.py) and the [multitissue estimator](../../../pie/imaging/multitissue.py). The [primary driver](../../../scripts/validate_directional_quality.py) verifies both plan files and input locks. The [secondary driver](../../../scripts/validate_shell_prediction.py) checks the secondary plan and, for human runs, the exact primary records.

From the repository root use the imaging dependencies, a new private output path and LF line endings for the plans. The verified environment used Python 3.12.3, NumPy 2.3.5, SciPy 1.15.3 and nibabel 5.4.2. For simulation alone set OUT to an unused directory and run the following commands.

```bash
umask 077
mkdir "$OUT"
cp documentation/research/directional_quality/{plan,repeats,shells}.md "$OUT/"
export PYTHONPATH="$PWD:$PWD/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_directional_quality.py tests/test_shell_prediction.py
python scripts/validate_directional_quality.py "$OUT" --simulation
python scripts/validate_shell_prediction.py "$OUT" --simulation
```

Human runs also require authorized frozen derivatives. VISITS contains the [registered neighborhoods](../anatomical_repeats/methods.md), LATER the later rigid records, TRANSFER the paired scanner controls and corrections, and ORIGINAL the original scanner motion archive. Use the same OUT for these two commands. Keep record files private. The aggregate JSON files contain the summarized results. Different numerical environments may stop at the exact reproduction checks.

```bash
python scripts/validate_directional_quality.py "$OUT" --inputs "$VISITS" "$LATER" "$TRANSFER" "$ORIGINAL"
python scripts/validate_shell_prediction.py "$OUT" --inputs "$VISITS"
```
