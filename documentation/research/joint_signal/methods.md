# Study methods and full comparisons

## Sequence and scope

The commitments below belong to a separate local research archive on 22 December 2026 UTC. They record local ordering without an independently certified timestamp. The prior [regional simulation](../spatial_signal/README.md) was known. The corrected original cases are a transparency check because the initial, invalid run had exposed part of that panel.

| UTC | Record | Event |
| --- | --- | --- |
| 04:01:28 | `186d812` | [Initial plan](plan.md) before implementation |
| 04:05:30–04:05:35 | `a06ab9c`, `5dae29d` | Invalid partial comparison and calibration |
| 04:06:10 | `575560f` | [Correction and fresh panel](correction.md) before repair or fresh results |
| 04:06:40 | `e5b707a` | Translation fix, offset guards and panel checks |
| 04:07:12 | `a442e4f` | Fresh robust calibration sealed before evaluation |
| 04:08:04 | `5bd7cf9` | [Interval diagnostic](intervals.md) after seeing the primary uncertainty result |
| 04:08:19 | `002ee41` | Corrected original robust calibration sealed before its evaluation |
| 04:09:16 | `81cabab` | Ordinary joint diagnostic cutoffs locked before interval rescoring |

The translation error affected only the new nonzero-center setup. The corrected center is the input scene center plus the drawn displacement. Regression tests reproduce the previous zero-center calculation and translate a separate scene without changing the displacement. An early attempt to evaluate uncertainty passed two file digests together. The integrity guard stopped it before any uncertainty evaluation. Each retained calibration now includes its panel and its own observations' digest.

## Sampling and inference

- The [experiment](../../../pie/imaging/joint_experiment.py) extends the [previous phantom](../../../pie/imaging/regional_phantom.py) with a common translation within ±1 mm on each axis. Case streams use seed 2026122201. The initial center errors are 0.5 mm in routine and 1 mm in stress. The generator integrates 256 Sobol samples over a rectangular voxel with blur. Routine and stress use Gaussian SDs of 0.45 and 0.70 mm with per-quadrature noise SDs of 0.035 and 0.065. Other heterogeneity and distortion parameters follow the [previous specification](../spatial_signal/plan.md).
- The [joint estimator](../../../pie/imaging/regional_joint.py) uses a callback for four anatomical labels. Its independent integration uses 128 scrambled Halton samples with fixed seed 2026122210 and assumed blur SD 0.45 mm. The matched control uses the same fractions without adjustment. The older control uses the preceding 1 mm lattice and assumed 0.35 mm blur. The fixed occupancy control uses 64 estimated subpoints per candidate and 96 mm³ total volume. All estimators target one synthetic posterior region.
- Each half of the measurements contains three baseline frames and 16 directions at each of 500 and 1,500 s/mm². The training half supplies initial tissue responses by least squares. We project the residual and spatial derivatives away from the fitted tissue design, estimate one penalized update in position and size, then recompute the fractions and solve on the other half. We cap translation at 1.25 mm and common radius change at 10%. Center error is the norm of the mean fitted offset from the true anatomical center before residual scanner perturbations. The extraction step cannot see true parameters or intervention labels.
- [Uncertainty-aware weights](../../../pie/imaging/region_uncertainty.py) impose unit target response and zero modeled neighbor response. They penalize measurement variance plus covariance from shared translations, dilation and blur uncertainty. The spatial derivatives use the initial geometry with responses estimated from the training half. The regional solver propagates a root mean square noise scale over the two folds. Nominal intervals use 1.96 times local SD. Calibrated intervals use the 62nd smallest worst-position standardized error among 64 separate calibration anatomies. All endpoints are clipped to the feasible fraction range.
- [Multi-view estimation](../../../pie/imaging/tissue_reconstruction.py) stacks view-specific updated tissue fractions with a shared residual field defined on a 1 mm lattice. We minimize squared errors with penalty 0.012 times the squared residual field norm. The reported estimate adds the target mean residual to the common tissue response. A linear solve gives this functional without constructing a complete image per frame. A unit test checks agreement with direct reconstruction. The controls remove the tilt, the residual field or the tissue model separately. The equal observation counts are a simulation budget only.
- The [regional solver](../../../pie/imaging/regional_relaxometry.py) fits the full 70-frame signal at TE 90 ms. Weight design and tensor checks reject unstable solutions, and boundary estimates are counted. The estimated fraction is a signal quantity under the assumed model.

## Loss comparisons

The [scoring code](../../../pie/imaging/joint_evidence.py) computes losses within each anatomy across both positions. The table reports paired median reductions, control minus candidate. Positive values favor the candidate. Center is measured in mm, fraction in percentage points, signal as percentage of unit target baseline and score in interval score units. The score is the worse of two position scores, each defined as width plus 40 times the distance outside the interval in points.

We resampled 64 anatomies with replacement 10,000 times, resetting seed 2026122211 per contrast. A positive lower bound of the 98⅓% interval was required for the prespecified improvements. The fixed-control and robust fraction comparisons instead used a 0.5 point median tolerance. The [plan](plan.md) defines the common availability, position and controlled-change checks. All prespecified checks for a family had to pass. The two arrays of observations per anatomy and the perturbation states do not increase the sample size.

| Panel | Candidate | Control | Outcome | Reduction | 95% interval | 98⅓% interval |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Fresh | Joint | Matched prior, no update | center | 0.234 | 0.207 to 0.256 | 0.200 to 0.258 |
| Fresh | Joint | Matched prior, no update | fraction | 0.564 | 0.250 to 1.057 | 0.209 to 1.138 |
| Fresh | Joint | Previous separation | fraction | 0.727 | 0.394 to 0.953 | 0.388 to 1.029 |
| Fresh | Joint | Fixed 96 mm³ | fraction | 0.250 | -0.014 to 0.534 | -0.087 to 0.656 |
| Fresh | Robust, calibrated | Joint | fraction | -0.066 | -0.130 to -0.006 | -0.151 to 0.011 |
| Fresh | Robust, calibrated | Joint | score | -3.777 | -3.855 to -3.703 | -3.898 to -3.640 |
| Fresh | Tilt and reconstruction | Same-angle repeat | fraction | 0.070 | -0.163 to 0.164 | -0.183 to 0.181 |
| Fresh | Tilt and reconstruction | Tilt and pooled separation | fraction | -0.020 | -0.157 to 0.044 | -0.166 to 0.073 |
| Fresh | Tilt and reconstruction | Tilt and ridge only | fraction | 0.626 | 0.089 to 1.569 | -0.039 to 1.977 |
| Fresh | Tilt and reconstruction | Same-angle repeat | signal | -0.027 | -0.050 to -0.018 | -0.057 to -0.016 |
| Corrected | Joint | Matched prior, no update | center | 0.254 | 0.224 to 0.266 | 0.222 to 0.276 |
| Corrected | Joint | Matched prior, no update | fraction | 0.331 | 0.266 to 0.607 | 0.227 to 0.681 |
| Corrected | Joint | Previous separation | fraction | 0.375 | 0.161 to 0.689 | 0.142 to 0.807 |
| Corrected | Joint | Fixed 96 mm³ | fraction | 0.291 | -0.004 to 0.598 | -0.065 to 0.640 |
| Corrected | Robust, calibrated | Joint | fraction | -0.098 | -0.177 to -0.047 | -0.184 to -0.036 |
| Corrected | Robust, calibrated | Joint | score | -1.865 | -1.934 to -1.781 | -1.948 to -1.764 |
| Corrected | Tilt and reconstruction | Same-angle repeat | fraction | 0.023 | -0.145 to 0.139 | -0.161 to 0.153 |
| Corrected | Tilt and reconstruction | Tilt and pooled separation | fraction | 0.013 | -0.085 to 0.078 | -0.119 to 0.118 |
| Corrected | Tilt and reconstruction | Tilt and ridge only | fraction | 1.003 | 0.636 to 1.356 | 0.582 to 1.466 |
| Corrected | Tilt and reconstruction | Same-angle repeat | signal | -0.015 | -0.021 to -0.005 | -0.025 to -0.001 |

The adjusted tilt comparison against ridge alone was positive on the corrected original panel and inconclusive on the fresh one. Neither panel showed all required improvements.

## Sensitivity to imaging conditions

“Complete” counts anatomies with both positions and all five states. “Caps” counts bounded spatial updates among 1,280 fold updates for single stacks or 2,560 for paired views. “Bounds” counts regional signal fits at a bound among 640. Bias is the median signed fraction error over both baseline positions. Center is in mm. The other error columns are in percentage points, as defined in [the study summary](README.md). The stress comparisons are descriptive.

| Panel | Condition | Candidate | Complete | Caps | Bounds | Bias | Center | Fraction | Position | Target | Neighbor | New target | New neighbor |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | routine | Joint | 64 | 0 | 0 | 0.17 | 0.27 | 1.07 | 1.37 | 0.10 | 0.22 | 1.42 | 1.43 |
| Fresh | routine | Robust, calibrated | 64 | 0 | 0 | 0.30 | 0.27 | 1.16 | 1.54 | 0.11 | 0.24 | 1.44 | 1.40 |
| Fresh | routine | Tilt and reconstruction | 64 | 2 | 0 | 0.67 | 0.24 | 1.06 | 1.21 | 0.10 | 0.18 | 1.31 | 1.26 |
| Fresh | stress | Joint | 64 | 230 | 0 | 2.55 | 0.54 | 2.90 | 1.90 | 0.28 | 0.52 | 2.88 | 2.63 |
| Fresh | stress | Robust, calibrated | 64 | 230 | 0 | 2.56 | 0.54 | 3.13 | 2.08 | 0.29 | 0.55 | 3.02 | 2.57 |
| Fresh | stress | Tilt and reconstruction | 64 | 548 | 0 | 2.87 | 0.47 | 3.14 | 2.40 | 0.29 | 0.52 | 2.36 | 2.22 |
| Corrected | routine | Joint | 64 | 0 | 0 | 0.48 | 0.25 | 1.06 | 1.29 | 0.11 | 0.24 | 1.39 | 1.49 |
| Corrected | routine | Robust, calibrated | 64 | 0 | 0 | 0.75 | 0.25 | 1.18 | 1.19 | 0.10 | 0.23 | 1.39 | 1.44 |
| Corrected | routine | Tilt and reconstruction | 64 | 0 | 0 | 0.51 | 0.22 | 0.98 | 1.00 | 0.12 | 0.18 | 1.24 | 1.16 |
| Corrected | stress | Joint | 64 | 280 | 0 | 2.34 | 0.58 | 2.87 | 2.47 | 0.29 | 0.61 | 2.96 | 2.65 |
| Corrected | stress | Robust, calibrated | 64 | 280 | 0 | 2.57 | 0.58 | 2.94 | 2.49 | 0.30 | 0.57 | 3.02 | 2.93 |
| Corrected | stress | Tilt and reconstruction | 64 | 565 | 0 | 2.59 | 0.47 | 2.92 | 2.12 | 0.31 | 0.46 | 2.30 | 2.37 |

## Separating calibration from the weighting method

This [exploratory calculation](../../../scripts/diagnose_joint_intervals.py) uses the same calibration anatomy IDs but derives a separate multiplier for ordinary joint fits. The fresh panel multipliers were 3.134 for ordinary and 3.375 for robust estimates. The corrected original multipliers were 3.369 and 2.582. Only the routine calibration sets determined these values. Stress performance tests transfer of the fixed cutoffs to a changed distribution.

| Panel | Condition | Interval | Positions of 128 | Both of 64 | Median width | Median score | Mean score |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | routine | Joint calibrated | 127 | 63 | 6.78 | 6.89 | 7.04 |
| Fresh | routine | Joint nominal | 110 | 46 | 4.24 | 4.48 | 11.24 |
| Fresh | routine | Robust calibrated | 128 | 64 | 8.11 | 8.24 | 8.22 |
| Fresh | routine | Robust nominal | 112 | 48 | 4.71 | 4.90 | 10.37 |
| Fresh | stress | Joint calibrated | 114 | 52 | 12.83 | 13.50 | 24.60 |
| Fresh | stress | Joint nominal | 81 | 29 | 8.03 | 26.65 | 53.59 |
| Fresh | stress | Robust calibrated | 118 | 55 | 14.66 | 15.22 | 22.89 |
| Fresh | stress | Robust nominal | 82 | 30 | 8.51 | 29.07 | 56.14 |
| Corrected | routine | Joint calibrated | 127 | 63 | 7.27 | 7.34 | 7.48 |
| Corrected | routine | Joint nominal | 110 | 48 | 4.23 | 4.46 | 10.80 |
| Corrected | routine | Robust calibrated | 123 | 60 | 6.16 | 6.25 | 7.15 |
| Corrected | routine | Robust nominal | 111 | 49 | 4.68 | 4.90 | 10.19 |
| Corrected | stress | Joint calibrated | 119 | 55 | 13.68 | 14.41 | 21.57 |
| Corrected | stress | Joint nominal | 90 | 32 | 7.98 | 10.39 | 48.68 |
| Corrected | stress | Robust calibrated | 107 | 45 | 10.95 | 12.26 | 31.63 |
| Corrected | stress | Robust nominal | 89 | 32 | 8.31 | 10.28 | 48.95 |

The median score can downplay infrequent large misses. The mean score gives these misses greater influence. In both panels calibration of the ordinary estimator reduced mean routine score while increasing median score. Robust weights after calibration gave wider routine intervals on the fresh panel and narrower ones on the corrected original panel. The data give no consistent evidence of a width advantage. These exploratory comparisons cannot overturn the original decision.

Differences below are first minus second. Width is in percentage points. Positive values indicate a smaller mean for the second method. Parentheses give paired 95% bootstrap intervals.

| Panel | Condition | Comparison | Mean worse-position score | Mean two-position width |
| --- | --- | --- | ---: | ---: |
| Fresh | routine | Joint calibrated vs robust calibrated | -1.18 (-1.35 to -0.90) | -1.28 (-1.32 to -1.24) |
| Fresh | routine | Joint nominal vs joint calibrated | 4.19 (0.97 to 7.68) | -2.55 (-2.58 to -2.51) |
| Fresh | stress | Joint calibrated vs robust calibrated | 1.72 (-0.96 to 4.67) | -1.74 (-1.82 to -1.67) |
| Fresh | stress | Joint nominal vs joint calibrated | 28.99 (19.85 to 38.26) | -4.76 (-4.84 to -4.67) |
| Corrected | routine | Joint calibrated vs robust calibrated | 0.33 (-0.74 to 1.08) | 1.16 (1.12 to 1.20) |
| Corrected | routine | Joint nominal vs joint calibrated | 3.32 (0.13 to 6.99) | -3.05 (-3.10 to -3.00) |
| Corrected | stress | Joint calibrated vs robust calibrated | -10.06 (-16.37 to -4.52) | 2.67 (2.59 to 2.76) |
| Corrected | stress | Joint nominal vs joint calibrated | 27.11 (17.53 to 37.31) | -5.72 (-5.85 to -5.59) |

## Running the study

Use a fresh output directory and the imaging environment from the [previous study](../spatial_signal/methods.md). The runs used Python 3.12.3, NumPy 2.3.5 and SciPy 1.15.3. Keep the original LF plan files unchanged. Each stage checks its plan and refuses different outputs at an existing destination. The commands below reproduce both corrected panels without human inputs.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=joint-signal
mkdir -p "$out/release/registration"
cp documentation/research/joint_signal/{plan,correction,intervals}.md "$out/release/registration/"
python -m pytest -q tests/test_joint_signal.py tests/test_regional_signal.py
for panel in primary original
do
  python scripts/simulate_joint_signal.py "$out" joint --panel "$panel"
  python scripts/simulate_joint_signal.py "$out" calibration --panel "$panel"
  lock=$(sha256sum "$out/$panel/calibration.json" | cut -d' ' -f1)
  python scripts/simulate_joint_signal.py "$out" robust --panel "$panel" --calibration-digest "$lock"
  python scripts/simulate_joint_signal.py "$out" combined --panel "$panel"
done
python scripts/diagnose_joint_intervals.py "$out" --locks
python scripts/diagnose_joint_intervals.py "$out"
```

A clean source run regenerated all 20 retained output files byte for byte. A separate NumPy calculation from the saved predictions verified group membership, starting offsets, coverage, calibration, paired errors, confidence intervals and decisions. These checks reproduce the computation within a common simulator. A new anatomical model and genuine cross-scanner repeat data are still needed.
