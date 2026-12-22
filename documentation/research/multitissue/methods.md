# Multitissue methods and reproducibility

[Results](README.md) · [Simulation preregistration](plan.md) · [Repeat preregistration](repeats.md)

## Scope and chronology

We used a separate local Git archive to record both plans before implementation. This establishes a local sequence without public registration or independent timestamping. Dates below are 22 December 2026 UTC. The [earlier result](../anatomical_repeats/README.md) was known. No participants were added or removed.

| UTC | Local record | Content |
| --- | --- | --- |
| 04:38:56 | `12c48f0` | Model, panels, endpoints and decision rules |
| 04:39:44 | `8ae9470` | Directional separation and projected anatomical update |
| 04:40:44 | `00200cb` | Comparator integration and varied tract generator |
| 04:42:05 | `326e620` | Endpoint code and control checks |
| 04:43:01 | `39d29c8` | Known-answer and data isolation tests |
| 04:43:42 | `3f849da` | Aggregate repeat results |
| 04:46:24 | `36d2ac4` | Fresh, negative control and previous benchmark results |
| 04:46:59 | `ba4440f` | Exploratory shuffle plan after both primary panels |
| 04:47:47 | `0b5d340` | Directional controls and tests |
| 04:49:41 | `865edee` | Exploratory shuffle results |

## Estimating neighboring tissue

The [estimator](../../../pie/imaging/multitissue.py) receives a 245-row voxel-by-frame matrix, the b values, and a predicted physical mixture design. The three starting columns are posterior target, remainder of the same nigra and surroundings. The [mapping](../../../pie/imaging/posterior_map.py) averages 128 scrambled Halton samples per voxel with 0.45 mm assumed Gaussian blur. The posterior proxy uses anatomy below the side's median anterior coordinate in the original physical space. At least 24 voxels must have ≥95% predicted surroundings. There is no manual tract map or anatomical class assignment for the two inferred surrounding components.

1. Stably sort frames into nominal shells and alternate them between two folds. Use one half to learn the correction and weights applied to the other half. Repeat in reverse and restore frame order. On measured scans use 3.5% of the training half's local median b0 as a working noise scale. This scale differs from the full-series baseline scale retained for earlier controls. Registration and initial support use the same frozen preprocessing across methods. Cross-fitting applies to the new response estimation and spatial update.
2. Subtract each voxel's within-shell mean for each nonzero shell. Stack the remaining directional signals. Across outside voxels, remove the column means and extract the leading right singular vector. The singular value divided by the working noise SD and the sum of the square roots of the matrix dimensions must exceed 1.25. This rule is a heuristic. Below threshold we use the static three-column model in that fold and count the inactive decision. An invalid or ill-conditioned fit remains a failure.
3. Project every voxel's directional readings onto that vector. Regress the full training waveform on those scores in the outside voxels. Normalize the regression slope to unit length. For a unit slope vector `u` and a training matrix `Y`, use `Y − (Y u) uᵀ` in the [anatomical update](../../../pie/imaging/regional_joint.py). This removes one nuisance direction during localization. The existing update profiles out the remaining three tissue responses and takes one regularized linearized step. Translation is capped at 1.25 mm and common dilation at 10%. Stationary multitissue skips the step.
4. Rescale each score using the outside 5th and 95th percentiles. Estimate target and remainder scores from the eight voxels of highest predicted occupancy in each portion. Subtract the predicted contributions of these portions from the rescaled score. Bound the residual between zero and the surrounding mass. This is one latent column of the design. The other is the unused surrounding mass. Reversing the arbitrary singular vector sign exchanges their roles. The first two columns stay intact and the four sum to one at each voxel. This is a mixture approximation. Mixed high-occupancy anchors and multiple fiber orientations can bias it.
5. Use ordinary least squares on the resulting spatial design to extract the opposite half's target signal from its original intensities. Reject condition numbers above 50 and target weight norms above one. The single-echo [regional fit](../../../pie/imaging/regional_relaxometry.py) retains the existing signal, rank and physical tensor checks. No echo extrapolation or change to routine PIE processing is involved.

## Simulation inputs

Wang, Xiao, Liu and colleagues’ [Ruijin PDCADxFoundation challenge](https://doi.org/10.5281/zenodo.15094607) supplied the 100 previously studied validation anatomies. T1 and T1 plus QSM predictions were frozen in the [segmentation study](../qsm_segmentation/methods.md) after training on 195 separate cases. The manual labels are whole-nigra annotations, with nearby nuclei labeled as well. The scorer defines the posterior portion geometrically. The [simulator](../../../pie/imaging/anatomical_phantom.py) uses the actual irregular outlines, a separate 256-point Sobol integration and an artificial tract within otherwise unlabelled locations. This is a synthetic signal experiment using real anatomy.

- Both sides and two positions per person use six b0s and 32 directions each at 500 and 1,500 s/mm², with 2 mm voxels, a 90 ms echo, 0.45 mm Gaussian blur and magnitude noise SD 0.035 per quadrature. The two local sides share acquisition geometry and target fraction with separate noise streams. Each predicted start includes 0.7 mm additional registration error. The exact manual start omits that error. Each visit has independent phase, orientation, 0.2 mm displacement and a sinusoidal warp with 0.2 mm amplitude.
- The [new generator](../../../pie/imaging/multitissue_experiment.py) varies boundary and tensor orientation independently with case and side and holds them across visits. Two independent proper rotations set the axes of the boundary and the orientation of the tract response. For local coordinates u and h along the first and third boundary axes, the mask uses `h < offset + amplitude × sin(0.55 u + phase)`. Offsets are uniform within ±1.5 mm and amplitudes from 0.8 to 2.4 mm. The negative control substitutes the adjacent non-tract tissue curves for the tract curves in exactly the same scene.
- The original panel reproduces the [previous anatomy experiment](../anatomical_repeats/methods.md) including its full control record hash. For all panels, the five arms share samples within each location. The two intervention comparisons reuse the same noise within a visit. Independent comparisons instead use intervention at the second visit and baseline at the first.

## Repeat cohorts and measurement failures

We thank the participants and investigators of [OpenNeuro ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) and [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1). The [input workflow](../anatomical_repeats/methods.md) records anatomical eligibility, repeated and scanner-specific acquisitions and the checks on independently registered baseline images. The seven later-visit pairs used rigid motion correction. The 20 Nottingham scanner pairs also used the earlier opposing-phase correction. No repeat was aligned to its partner. Native echo times and gradients were preserved. Each visit required valid fits on both sides. All failures in this table arose from the physical tensor check.

| Panel | Method | Valid visits | Failed sides | Boundary fits | Near zero | Active folds | Spatial caps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | Multitissue joint | 14 | 0 | 7 | 7 | 56/56 | 15 |
| Repeat | Multitissue stationary | 13 | 1 | 6 | 6 | 56/56 | 0 |
| Repeat | Earlier joint | 14 | 0 | 7 | — | — | 27 |
| Repeat | Earlier stationary | 13 | 1 | 6 | — | — | 0 |
| Repeat | Fixed sample | 14 | 0 | 0 | — | — | 0 |
| Scanner | Multitissue joint | 35 | 9 | 7 | 7 | 160/160 | 67 |
| Scanner | Multitissue stationary | 34 | 10 | 10 | 10 | 160/160 | 0 |
| Scanner | Earlier joint | 37 | 6 | 9 | — | — | 66 |
| Scanner | Earlier stationary | 34 | 10 | 12 | — | — | 0 |
| Scanner | Fixed sample | 35 | 7 | 0 | — | — | 0 |

A boundary fit reached a signal model parameter limit. Near zero denotes a fraction ≤0.00001. Spatial caps count training halves that reached a translation or dilation limit, including estimates whose eventual tensor fit was rejected. Activation and near-zero counts are shown for the new methods. There were 56 possible half-scan updates on repeats and 160 across scanners for each moving method.

## Uncertainty

The [scorer](../../../pie/imaging/multitissue_evidence.py) reports medians over people. It uses 10,000 percentile bootstrap draws, seed 2026122231 reset per endpoint. Each draw resamples people with replacement and retains the measurements contributing to that endpoint. We use 95% intervals for descriptive medians and 97.5% intervals for paired contrasts. These are per-comparison intervals. They do not correct for the full history of method development. Each matched comparison uses the intersection of valid people. Missingness also enters the separate availability rules. ICC is descriptive.

## Secondary simulation tables

Values use the same definitions as the [primary table](README.md). Fresh denotes the newly varied geometry and signals on known anatomies. Reused denotes the previous challenge. No tract means no distinct tract response. The manual start is an analysis control. The two stationary methods both keep their initial anatomical center.

| Panel | Start | Method | Complete / 100 | Center | Fraction | Repeat | Target | Neighbor | New target | New neighbor |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | T1 | Multitissue joint | 100 | 0.587 | 1.078 | 1.166 | 0.527 | 0.957 | 1.347 | 1.279 |
| Fresh | T1 | Multitissue stationary | 100 | 1.141 | 1.239 | 1.231 | 0.826 | 1.611 | 1.513 | 1.619 |
| Fresh | T1 | Earlier joint | 100 | 1.386 | 1.366 | 1.330 | 0.910 | 1.907 | 1.667 | 1.905 |
| Fresh | T1 | Earlier stationary | 100 | 1.141 | 1.294 | 1.263 | 0.801 | 1.585 | 1.569 | 1.597 |
| Fresh | Manual | Multitissue joint | 100 | 0.254 | 0.917 | 1.127 | 0.193 | 0.239 | 1.203 | 1.186 |
| Fresh | Manual | Multitissue stationary | 100 | 0.000 | 0.913 | 1.149 | 0.049 | 0.094 | 1.159 | 1.172 |
| Fresh | Manual | Earlier joint | 100 | 1.205 | 1.139 | 1.373 | 0.520 | 1.119 | 1.623 | 1.443 |
| Fresh | Manual | Earlier stationary | 100 | 0.000 | 0.900 | 1.129 | 0.054 | 0.092 | 1.141 | 1.137 |
| Reused | T1 + QSM | Multitissue joint | 100 | 0.435 | 0.922 | 0.931 | 0.544 | 0.976 | 1.161 | 1.339 |
| Reused | T1 + QSM | Multitissue stationary | 100 | 0.902 | 1.022 | 1.097 | 0.660 | 1.269 | 1.283 | 1.559 |
| Reused | T1 + QSM | Earlier joint | 100 | 1.250 | 1.287 | 1.064 | 0.868 | 2.005 | 1.585 | 2.125 |
| Reused | T1 + QSM | Earlier stationary | 100 | 0.902 | 1.047 | 1.123 | 0.657 | 1.251 | 1.268 | 1.567 |
| Reused | T1 | Multitissue joint | 100 | 0.585 | 1.000 | 1.023 | 0.613 | 1.066 | 1.141 | 1.470 |
| Reused | T1 | Multitissue stationary | 100 | 1.163 | 1.199 | 1.125 | 0.814 | 1.573 | 1.422 | 1.895 |
| Reused | T1 | Earlier joint | 100 | 1.450 | 1.288 | 1.229 | 0.964 | 2.088 | 1.602 | 2.143 |
| Reused | T1 | Earlier stationary | 100 | 1.163 | 1.218 | 1.171 | 0.795 | 1.548 | 1.482 | 1.853 |
| Reused | Manual | Multitissue joint | 100 | 0.245 | 0.927 | 0.990 | 0.292 | 0.366 | 1.022 | 1.046 |
| Reused | Manual | Multitissue stationary | 100 | 0.000 | 0.839 | 0.998 | 0.045 | 0.085 | 0.981 | 0.919 |
| Reused | Manual | Earlier joint | 100 | 1.204 | 1.026 | 1.179 | 0.538 | 1.295 | 1.330 | 1.351 |
| Reused | Manual | Earlier stationary | 100 | 0.000 | 0.843 | 0.966 | 0.046 | 0.086 | 0.958 | 0.943 |
| No tract | T1 + QSM | Multitissue joint | 100 | 0.854 | 1.058 | 1.184 | 0.541 | 1.125 | 1.302 | 1.358 |
| No tract | T1 + QSM | Multitissue stationary | 100 | 0.854 | 1.058 | 1.184 | 0.541 | 1.125 | 1.302 | 1.358 |
| No tract | T1 + QSM | Earlier joint | 100 | 0.470 | 1.024 | 1.120 | 0.481 | 0.935 | 1.335 | 1.215 |
| No tract | T1 + QSM | Earlier stationary | 100 | 0.854 | 1.058 | 1.184 | 0.541 | 1.125 | 1.302 | 1.358 |

Each row below describes the new moving multitissue model. The baseline state supplies 800 training folds. All three states together supply 2,400 folds and 1,200 regional fits per start. Baseline activation and caps describe training folds. Boundary fits count all states.

| Panel | Start | Baseline active | Baseline caps | Caps in all states | Boundary fits |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh | T1 + QSM | 800/800 | 17 | 74 | 0 |
| Fresh | T1 | 800/800 | 56 | 211 | 0 |
| Fresh | Manual | 800/800 | 0 | 0 | 0 |
| Reused | T1 + QSM | 800/800 | 33 | 121 | 0 |
| Reused | T1 | 800/800 | 94 | 326 | 0 |
| Reused | Manual | 800/800 | 0 | 0 | 0 |
| No tract | T1 + QSM | 0/800 | 0 | 0 | 0 |

## Directional control

The [coherence diagnostic](../../../pie/imaging/multitissue_coherence.py) checks every training fold against the saved activation and strength, including scans with a rejected tensor fit. It applies independent random permutations within each outside voxel and nonzero shell, then repeats centering across voxels and the same singular-value statistic. Seed 2026122241 specifies distinct streams for panel, visit, side and fold. The same noise denominator is used for the original and its 99 controls. The median of the 99 strengths is first computed per training fold. The person-level activation percentage uses eight folds per person. The [registered protocol](coherence.md) specifies a descriptive check only.

## Reproduction

Use the earlier authorized Ruijin archive, frozen anatomical predictions and [independently registered visit inputs](../anatomical_repeats/methods.md). The script uses their published study digests and checks the three earlier arms against frozen control hashes. A changed case order, map, gradient, registered input or control record invalidates the comparison. The simulation plan and repeat plan must be present before running either primary analysis. Preserve LF line endings.

From the PIE root, use a new private directory for `out`. Set `ruijin`, `qsm` and `repeats` to the original reference, QSM prediction and previous anatomical repeat study directories. The input directories are separate from the public repository. No images, participant measurements, weights or transforms are distributed here.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$out"
cp documentation/research/multitissue/{plan,repeats,coherence}.md "$out/"
python -m pytest -q tests/test_multitissue.py tests/test_multitissue_coherence.py tests/test_anatomical_repeats.py
python scripts/validate_multitissue.py "$out" --repeats "$repeats" --ruijin "$ruijin" --frozen "$qsm"
python scripts/diagnose_multitissue.py "$out" "$repeats"
```

The [primary driver](../../../scripts/validate_multitissue.py) also accepts just the repeat inputs or just the two simulation inputs. The [diagnostic driver](../../../scripts/diagnose_multitissue.py) requires the locked repeat records from the primary analysis. The clean reproduction regenerated the diffusion simulations and reran all five analyses from the same frozen per-scan inputs. It did not train new segmenters or re-estimate the original registrations.
