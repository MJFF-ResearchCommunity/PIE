# Anatomical and scanner source estimation

[Overview](README.md) · [Tables](results.md)

## Study sequence and interpretation

The [anatomical plan](plan.md), [source plan](sources.md) and [human plan](human.md) were recorded in a separate local version history before the new measurements. This was a local preregistration without third-party timestamping. The [support change](support.md) followed the 40-case calibration failure, before scoring the remaining 60 cases. The [variable-strength challenge](variable.md) followed the fixed-strength results. All original decisions are retained. The two follow-ups are development analyses. Repeated use of these source anatomies limits generalization.

The training and validation records come from [Ruijin PDCADxFoundation](https://doi.org/10.5281/zenodo.15094607). The [label definitions](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/) identify the subthalamic nucleus, substantia nigra and red nucleus. The posterior portion is a geometric subdivision of the whole nigral label. The data provide real anatomy. The DWI, imposed poses, local exterior band and source strengths in this experiment are simulated. Frozen segmentation inputs and predictions are described in the [earlier QSM study](../qsm_segmentation/methods.md).

## Estimators

- [Anatomical separation](../../../pie/imaging/anatomical_separation.py) builds training-only neighboring profiles. Template coordinates are lateral, anterior and superior in millimeters. The earlier posterior model used an estimated nigral fraction, the remaining nigral fraction and an affine outside field. Two separate profiles for adjacent nuclei are added, each scaled by estimated outside fraction.
- For spatial design X and covariance C, minimize wᵀCw under Xᵀw = (1, 0, …, 0). The smooth model uses a spatial Gaussian covariance with an independent noise term, whitened by Cholesky factorization. Rank, gain and constraint checks apply before signal extraction. The resulting weights can be negative. The calculation is related to regional [partial-volume correction](https://pubmed.ncbi.nlm.nih.gov/12468524/). Its assumptions are specific to this study. A good match to a population profile need not cancel an individual's response.
- [Joint estimation](../../../pie/imaging/mixed_frames.py) represents symmetric trace-free coefficients in five orthonormal coordinates. The predicted scanner-frame coefficient for pose R is R A Rᵀ + S. A and S are independently estimated angular responses. A component invariant under all relative rotations can be transferred between A and S without changing the observations. This explains the rank deficiency of the single-axis controls. All transformations are active head-to-scanner rotations in physical RAS. The full and leave-one-out fits reject designs with insufficient rank or condition number above 20. Signal amplitudes are the square root of the bilateral mean squared Frobenius norms. They do not estimate compartment volume fractions.
- [Controlled sources](../../../pie/imaging/separation_phantom.py) use the known labels at 256 distorted samples per voxel, distinct from the estimator's 128-point integration. Two neighboring nuclei and a curved band outside the manual labels have their own anatomical responses. The local scanner term follows the same footprint as the target while its direction stays fixed to scanner axes. This is a stringent constructed artifact. Actual artifacts may behave differently.
- The uncertainty rule uses [split conformal calibration](https://arxiv.org/abs/2107.07511) separately for each known class. The calibration score is distance to the nominal amplitude pair under the maximum norm. The [continuous extension](../../../pie/imaging/amplitude_range.py) uses Euclidean distance to a point, axis segment or convex region instead. Each radius is order statistic 37 of 40. Calibration and test assignments use a fixed seeded permutation of subject indices. The structure of the support revision and subsequent challenge was informed by prior results. Coverage here is empirical. No guarantee is claimed under dependence, changed acquisition physics or a different distribution of mixture proportions.

| Class | Fixed radius after support revision | Continuous radius on new draws |
| --- | ---: | ---: |
| Silent | 0.035923 | 0.035686 |
| Anatomy | 0.024704 | 0.019086 |
| Scanner | 0.035762 | 0.034653 |
| Mixed | 0.014232 | 0.001724 |

For both rules a singleton is an issued decision. Every other set is withheld. The range model allows total nonzero amplitudes between 0.08 and 0.16 and mixed anatomical shares from 25% through 75%. A single-source decision cannot exclude a much weaker second component. The 90/10 stress cases quantify that risk.

## Measured data

[ds006072](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) supplies two later visits with one T1 per participant. [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2) supplies two Nottingham scanner acquisitions with separate T1 images from [ds004712](https://openneuro.org/datasets/ds004712/versions/2.0.1). We thank the participants and investigators who made these data available. The [previous methods](../nigral_origin/methods.md) describe acquisition differences, native voxel correspondence, corrections and gradient reorientation. Each side, both scans and all six shifts were required. Spatial weights were calculated in the native rigid frame with the atlas sampled in registered anatomical coordinates. The Gaussian kernel uses rotation-invariant distances. The original two-mode comparator held its exterior angular basis fixed under displacement. Each effect combines the two sides before summarizing people. A distant position can also differ in signal strength or noise gain. Neither scanner attribution nor a specific neighboring tract can be inferred from this comparison.

Reported intervals use 10,000 whole-person bootstrap medians with seed 20261226. They do not account for model development, repeated source selection or multiple comparisons. The visit panel is particularly small.

## Reproduction

Use PIE's imaging dependencies and a new private output directory. The tested environment used Python 3.12.3, NumPy 2.3.5, SciPy 1.15.3 and NiBabel 5.4.2. RUIJIN contains the pinned train.zip and val.zip. FROZEN contains the verified QSM segmentation manifest and arrays. VISITS contains the two [native visit inventories](../anatomical_repeats/methods.md) with archived neighborhoods. Preserve LF endings for the plans. Run from the repository root.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
mkdir -p "$OUT"
cp documentation/research/tissue_separation/{plan,sources,human,support,variable}.md "$OUT/"
python -m pytest -q tests/test_tissue_separation.py
python scripts/train_neighbor_atlas.py "$OUT" "$RUIJIN"
python scripts/validate_tissue_separation.py "$OUT" "$RUIJIN" "$FROZEN" calibrate
python scripts/validate_tissue_separation.py "$OUT" "$RUIJIN" "$FROZEN" support
python scripts/validate_tissue_separation.py "$OUT" "$RUIJIN" "$FROZEN" test
python scripts/validate_separation_pairs.py "$OUT" "$VISITS"
python scripts/validate_amplitude_range.py "$OUT" "$RUIJIN" "$FROZEN" calibrate
python scripts/validate_amplitude_range.py "$OUT" "$RUIJIN" "$FROZEN" test
```

The drivers check the protocol, input and calibration hashes before dependent analyses. Investigate any floating-point, environment or inventory differences before interpreting a rerun. The strict, local, human and variable outcomes are respectively in `separation.json`, `support.json`, `human.json` and `variable.json`. Keep the atlas array, training images, predictions and all individual `*_records.json` files private. The current comparison is opt-in research functionality.
