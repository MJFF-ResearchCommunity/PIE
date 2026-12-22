# Study details and reproduction

[Results](README.md) · [Anatomical protocol](plan.md) · [Repeat protocol](repeats.md) · [Exploratory protocol](mechanism.md)

## Local registration and data separation

The local archive records the following sequence on 22 December 2026 UTC. These are local Git records without an independent timestamp or public registration. All three cohorts had been examined previously. The directions of the current results were unknown at the two primary commitments.

| Time UTC | Record | Event |
| --- | --- | --- |
| 04:19:39 | `d004516` | Both primary plans before implementation |
| 04:21:18 | `5f27fe0` | Physical projection and input preparation |
| 04:23:19–04:25:30 | `4e87cc6`, `b53ca39` | Estimators, simulations, scoring and tests |
| 04:26:14 | `3c3d7fc` | Frozen manifests and repeat driver before measuring outcomes |
| 04:26:54–04:27:30 | `24f9578`, `5a3c84c` | Human and simulation aggregate results |
| 04:27:54 | `365cfa5` | Diagnostic plan after both primary results |
| 04:28:38–04:29:05 | `a26603b`, `eecebd2` | Tissue intervention, correction diagnostics and tests |
| 04:30:27 | `fe5d8db` | Diagnostic results |

The earlier [simplified phantom](../joint_signal/README.md) used four modeled tissues with known shape family. Here the estimator sees a raster of one predicted nigra at a time and separates posterior, remaining ipsilateral and surrounding tissue. The simulation deliberately gives the surroundings multiple signal types. Several factors changed together between studies. The within-study intervention isolates two of them.

## Data and acknowledgments

- Wang, Xiao, Liu and colleagues’ [Ruijin PDCADxFoundation challenge](https://doi.org/10.5281/zenodo.15094607) provided the manually labeled anatomical images. The [previous segmentation study](../qsm_segmentation/methods.md) trained on 195 separate cases. We used the same 100 validation cases and frozen T1 and T1 plus QSM predictions in their locked order. Each manual label map supplied both irregular nigral outlines and nearby annotated nuclei. Only the reference control received a manual outline as input.
- We thank the participants and investigators of [OpenNeuro ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0). We used the two distinct later sessions per person in the [earlier roster](../freewater_independent/methods.md). Each person contributed one T1 and two independent diffusion-to-T1 registrations. The structural segmentation was held in common. Each acquisition used seven b0s, 15 measurements at 500 and 60 at 1,500 s/mm² at 83 ms. We omitted 250 and 1,000 from fitting. Motion was corrected by rigid transformations. No verified compatible reverse scan was available.
- We thank the participants and investigators of [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1). We used both Nottingham scanners for the 20 participants in the [prior transfer study](../nigral_transfer/methods.md), in the original scanner order. Each acquisition had a separate T1, 5 or 7 nominal baselines and 50 measurements per shell at 1,000 and 2,000 s/mm². Echo times ranged from 70.438 to 71.204 ms on the first scanner and 89.075 to 98.356 ms on the second. Previously checked opposing-encoding correction, rigid motion correction and gradient rotation were retained. No eddy-current correction was added.

## Physical mapping and fitting

[Input preparation](../../../scripts/prepare_joint_repeats.py) uses saved transformations from independently processed scans. It checks source inventories, gradients, corrected images and frozen registration records. It reconstructs each T1 prediction using the locked model. The saved diffusion baseline maps and one T1 fit per person reproduce all earlier posterior voxels and region signal rows in the later visits. The scanner panel uses each saved T1 fit and verifies the original bilateral centers after projection. Each panel has distinct source digests and distinct composed spatial mappings for every visit. The 14 later scans meet the previous dual anatomical coverage rule. All 40 scanner scans meet the initial brain coverage rule. Older voxelwise tensor success was not an eligibility requirement for this new regional estimator.

The [anatomical sampler](../../../pie/imaging/posterior_map.py) preserves physical left and right and defines the posterior region on the original anatomical grid. It uses labels 12 and 11 respectively and the part strictly below the side's median RAS y coordinate. It maps diffusion RAS through the inverse anatomical adjustment and the fitted diffusion-to-anatomy transform. Dilation is about the initial predicted posterior centroid. Concentrating on that posterior region is a convention. The manual maps define the whole structure.

Each side uses 245 native diffusion voxels in a 7 × 7 × 5 box around the nearest grid center. Separate and joint methods use 128 Halton samples per voxel with assumed Gaussian blur SD 0.45 mm. Separation requires condition number ≤50 and noise gain ≤1. The fixed control uses the unblurred 4³ sampling rule and chooses the smallest integer number of voxels covering 96 mm³ from those at least half occupied. A deficient field or unstable fit remains a failure.

The [comparison code](../../../pie/imaging/nigral_joint.py) stably sorts nominal shells and alternates frames into two halves, then restores acquisition order. Each half estimates the regularized translation and dilation used to extract the opposite half. As in the [earlier analysis](../joint_signal/methods.md), the maximum translation is 1.25 mm and maximum absolute dilation is 10%. The working noise SD in human data is 3.5% of the median of the local baseline readings. This common scale and the earlier baseline registration use baseline data from the scan. Splitting the response estimates does not make the entire preprocessing independent across folds.

The [single-echo solver](../../../pie/imaging/regional_relaxometry.py) estimates a signal fraction at the recorded echo, preserving the tensor eigenvalue, rank and convergence checks. It does not estimate T2 or extrapolate to a common echo. The original multi-echo API and its 90 ms reference remain available. Negative or zero extracted signal, failed optimizations and unphysical tensors produce explicit failures. Boundary estimates remain in the analysis.

## Simulated measurements

The [renderer](../../../pie/imaging/anatomical_phantom.py) integrates manual voxels by inverse affine mapping and nearest voxel lookup. It uses a separate 256-point scrambled Sobol rule. A 2 mm isotropic grid has independent phase and orientation per visit. A 0.7 mm displacement applies to predicted starts. The two sides share scan geometry but have separate noise streams. Left and right are separate local signal experiments, each with one target and its own surrounding tissues. The target fraction is shared within person. The estimated boxes share identical observations at overlapping coordinates for the same side. Only the renderer, reference control and scorer see manual labels.

Routine responses come from the [regional phantom](../../../pie/imaging/regional_phantom.py) with anatomy index 10,000 plus the zero-based case number. There are six b0s, 32 directions per shell, 500 and 1,500 s/mm², TE 90 ms and magnitude noise with SD 0.035 in each quadrature. Tissue tensors vary by ±6% across two halves. The remaining nigra and adjacent labeled nuclei receive neighboring tissue signals. Some unlabelled voxels receive a synthetic curved tract response. There is no explicit pure CSF compartment in this experiment. The band is generated from position relative to the target, without an expert tract annotation. A scan-level residual displacement and sinusoidal warp perturb the nominal voxel footprint. Center error compares the mean corrected center with the manual posterior centroid before those residuals.

[Scoring](../../../pie/imaging/anatomical_evidence.py) keeps one observation per person for each endpoint. Bootstrap intervals use 10,000 draws, seed 2026122231 reset for each statistic. The medians use available people for the relevant endpoint. Paired reductions use the same people for both arms. Missing observations still count against the availability requirements. Neither the earlier development process nor model bias is captured by the bootstrap.

## Diagnostic details

Each simulated arm attempted 1,200 fits for each anatomical start. Joint estimation reached a spatial bound in 2,088 of 2,400 half-scan adjustments with T1 plus QSM, 2,100 with T1 and 1,751 with a manual start. No simulated fit hit a signal parameter boundary. Three fixed manual-start attempts lacked sufficient volume.

The exploratory rerun varied only the tissue response curves. The table gives paired median reductions in joint loss with 95% intervals, original minus simplified. The retained variation column describes the remaining components. Positive numbers mean the error decreased when the omitted component was removed.

| Start | Variation retained | Center, mm | Fraction, points | Neighbor, points |
| --- | --- | ---: | ---: | ---: |
| T1 + QSM | Tract only | -0.005 [-0.012, 0.000] | -0.052 [-0.068, -0.019] | -0.010 [-0.030, 0.010] |
| T1 + QSM | Variation only | 0.773 [0.690, 0.830] | 0.276 [0.186, 0.412] | 0.931 [0.812, 1.046] |
| T1 + QSM | Neither | 0.867 [0.839, 0.926] | 0.293 [0.148, 0.442] | 1.086 [0.982, 1.195] |
| Manual | Tract only | 0.000 [-0.001, 0.000] | -0.003 [-0.035, 0.037] | -0.008 [-0.021, 0.007] |
| Manual | Variation only | 0.885 [0.847, 0.926] | 0.101 [0.038, 0.223] | 1.011 [0.967, 1.087] |
| Manual | Neither | 0.991 [0.969, 1.004] | 0.106 [0.017, 0.205] | 1.124 [1.064, 1.186] |

The human panels included these model checks. A fold can meet both caps. Fold disagreement is the median distance between the two learned translations, measured over side-visits. Agreement between halves does not establish correct anatomy.

| Panel | Joint side fits | Near zero / one | Translation cap | Size cap | Either cap | Fold disagreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | 28/28 | 7 / 0 | 23/56 | 4/56 | 27/56 | 0.220 mm |
| Scanner | 74/80 | 9 / 0 | 29/160 | 43/160 | 66/160 | 0.221 mm |

All rejected human fits failed the physical tensor check. In the repeat panel, separation lost one side and the other methods lost none. The scanner panel lost 6, 10 and 7 sides for joint, separate and fixed respectively. The three methods returned 14, 13 and 14 complete visits in the repeat panel and 37, 34 and 35 visits in the scanner panel. Counted boundary fits for separate and fixed were 6 and 0 for repeats and 12 and 0 for scanners. The near-zero counts above use a fraction threshold of 0.00001. We kept them visible because a fit that repeatedly reaches zero can have a small repeat difference.

## Reproducing the analyses

Use the PIE imaging environment and the verified outputs described above. The local study used Python 3.12, NumPy, SciPy, pandas, NiBabel, PyTorch and SimpleITK. The frozen source digests and model hashes identify the exact inputs. Re-estimating a transform or retraining a model may require a new record. Keep prior study directories, images, model weights, per-visit records and transforms outside the repository. No scans or participant estimates are distributed with this report.

From the repository root set the variables below to authorized local study directories. Use a new private directory for the output. Preserve LF line endings on the registration files. The anatomical driver verifies the Ruijin archive and previous segmentation inventory. The repeat driver requires the transfer, original Nottingham correction, later-visit, original schedule and baseline structural archives in that order.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export ANTS_RANDOM_SEED=20261219 CUDA_VISIBLE_DEVICES=""
mkdir -p "$out"
cp documentation/research/anatomical_repeats/{plan,repeats,mechanism}.md "$out/"
python scripts/prepare_joint_repeats.py "$out" "$transfer" "$nottingham" "$later" "$baseline" "$anatomy"
python scripts/validate_joint_repeats.py "$out" --visits "$out" --audit
python scripts/simulate_anatomical_repeats.py "$out" "$ruijin" "$qsm" --factorial
python scripts/validate_joint_repeats.py "$out"
python -m pytest -q tests/test_anatomical_repeats.py tests/test_joint_signal.py tests/test_regional_signal.py
```

Omit `--audit` and `--factorial` for just the primary analyses. The primary run preceded the diagnostic code. Replaying both diagnostics checks that the original outcomes are preserved. A separate clean source copy replayed both panels from frozen local measurements and regenerated the simulations from anatomical labels. It did not refit the earlier registrations or retrain the segmentation models.
