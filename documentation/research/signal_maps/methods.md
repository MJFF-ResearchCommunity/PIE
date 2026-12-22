# Continuous diffusion mapping and controls

[Results](README.md) · [Rotation outcomes](rotations.md)

The analyses are research diagnostics. The source panels and earlier regional results were already known. Each protocol was recorded in a local version history before its own new outcomes. The history has no independent timestamp. The first panel uses repeated visits and the second uses repeated scanning on two scanners. Neither is a new independent test of the trained segmentation.

## Mapping

The [primary protocol](plan.md) uses [ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) at 1,500 s/mm² with 60 directions and [ON-Harmony](https://openneuro.org/datasets/ds004712/versions/2.0.1) at 2,000 s/mm² with 50 directions. See the [acquisition and processing record](../nigral_origin/methods.md) and [ON-Harmony article](https://doi.org/10.1038/s41597-025-04822-2). A shared T1 supports both visits. Each scanner has a separate T1. The first panel lacks a verified reverse acquisition. Scanner echo times differ. We thank the volunteers and the teams who released the data.

1. Verify the native neighborhoods and their transforms, then extend them from the original corrected images. Work in physical anatomical RAS coordinates. The anchor is the average of the two crop centers. The posterior reference is separately defined by the predicted centers. The crop location carries anatomical information. No voxel membership enters the search or the filter.
2. Normalize by each voxel’s median baseline. Split each high shell by acquisition index. Fit angular coefficients separately to each half. Use trace-free symmetric quadratic functions of the gradient axis. The two leading uncentered coefficient patterns from a 7–9 mm annulus define nuisance modes for each scan and split.
3. At each location, average the native coefficient vectors with a renormalized 1.25 mm Gaussian truncated at 4 mm. Reject extrapolation. For each scan's nuisance basis remove its two modes from **both** vectors, compute their dot product, then average over the two bases. Retain an unfiltered version and a shuffled-direction comparison. Half-millimeter spacing samples a smooth field. It adds no resolution to the acquired measurements.
4. Select each split's maximum independently. Evaluate the other split there. Compare with the held-out spatial mean and with the posterior reference. Only after selection, sample predicted occupancy in both acquisitions and average them. Even the held-out score uses the same paired visits. Split-half selection checks direction dependence within this design, with no third scan for external validation.
5. Average over sides and directions of transfer within each participant. Calculate medians and 95% percentile intervals over 10,000 whole-participant resamples, resetting seed 20261226 for each endpoint. Counts use all four selections per person and are descriptive. Their positions are correlated. The small visit panel has particularly uncertain interval estimates.

The [9 mm sensitivity analysis](wide.md) was specified after examining the 6 mm result. It increased padding from two to four acquired voxels per face. Native interior values were checked for equality. The original calibration annulus now overlaps the search region. The smoothing operator gains access to additional observations near the former boundary. The sensitivity comparison therefore changes both the domain and the available smoothing support. It cannot show that a single maximum physically moved.

### Held-out evidence and controls

Units for the held-out peak minus sphere mean are 10⁻³ of squared normalized angular coefficients. The edge is the outer 0.5 mm. Distance is from the estimated posterior midpoint. Whole and posterior counts require at least half estimated occupancy. Outside requires at most 5% whole occupancy. These are separate counts with overlapping definitions.

| Radius | Panel | Filter | Difference [95%] | Peak separation, mm | Distance, mm | Edge | Whole | Posterior | Outside |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 mm | Visits | Two modes | 23.66 [19.29, 24.03] | 1.18 | 4.56 | 10/28 | 11/28 | 1/28 | 2/28 |
| 6 mm | Visits | None | 160.86 [128.29, 184.17] | 2.92 | 5.41 | 14/28 | 3/28 | 3/28 | 2/28 |
| 6 mm | Visits | Shuffled | -0.16 [-0.84, 0.36] | 6.60 | 5.24 | 15/28 | 7/28 | 2/28 | 11/28 |
| 6 mm | Scanners | Two modes | 13.89 [9.45, 15.76] | 4.86 | 5.46 | 49/80 | 14/80 | 0/80 | 22/80 |
| 6 mm | Scanners | None | 139.42 [122.82, 163.56] | 1.65 | 5.26 | 44/80 | 12/80 | 0/80 | 9/80 |
| 6 mm | Scanners | Shuffled | 0.10 [-0.45, 1.02] | 5.65 | 5.05 | 37/80 | 20/80 | 5/80 | 22/80 |
| 9 mm | Visits | Two modes | 29.73 [24.29, 33.79] | 3.79 | 8.46 | 21/28 | 1/28 | 0/28 | 17/28 |
| 9 mm | Visits | None | 202.88 [178.40, 217.53] | 1.19 | 7.05 | 8/28 | 2/28 | 2/28 | 13/28 |
| 9 mm | Visits | Shuffled | -0.84 [-1.46, 0.61] | 9.42 | 7.74 | 13/28 | 5/28 | 1/28 | 12/28 |
| 9 mm | Scanners | Two modes | 25.61 [17.35, 28.34] | 5.55 | 8.52 | 58/80 | 3/80 | 0/80 | 66/80 |
| 9 mm | Scanners | None | 176.65 [149.50, 187.84] | 1.39 | 6.30 | 25/80 | 10/80 | 0/80 | 21/80 |
| 9 mm | Scanners | Shuffled | 0.29 [-0.24, 0.70] | 9.03 | 6.70 | 28/80 | 17/80 | 3/80 | 40/80 |

At 6 mm the median within-person peak advantage over the estimated posterior midpoint was 17.77 [13.49, 23.98] across visits and 13.94 [9.99, 17.81] across scanners in the same units. Median signed displacements in mm (outward, anterior, superior) were (−1.00, 2.50, 3.26) and (−0.15, 1.76, 0.88). None of the twelve rows met the stability rule. No location was chosen to replace the intended target.

## Susceptibility and pose

The [transfer protocol](tract.md) describes the released cerebral peduncle labels and susceptibility weighting. [Zhu et al.](https://doi.org/10.1038/s41597-025-04932-x) released the [7 T ex vivo dataset](https://doi.org/10.6084/m9.figshare.28211843.v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study computes resampled masks and angular summaries. The tract labels can share processing lineage. Their name and reported hemisphere differ, so no laterality inference is made. No free-water fit was attempted on DW-SSFP.

The [rotation plan](rotation.md) uses [Koch et al.](https://doi.org/10.18112/openneuro.ds002087.v1.0.0) and [paired optical traces](https://doi.org/10.18112/openneuro.ds004332.v1.3.0) for feasibility. See the [motion archive](../human_acquisition/README.md). The simulations use 100 [Ruijin PDCADxFoundation validation anatomies](https://doi.org/10.5281/zenodo.15094607) and [frozen segmentations](../qsm_segmentation/methods.md). Manual labels outline the whole nigra. Each posterior half is derived geometrically. The [exterior and noise diagnostic](ablation.md) follows the original null failure. The [full table](rotations.md) includes the negative results.

## Reproduction

Use the PIE imaging dependencies with verified archived inputs and a private empty output directory. Preserve LF endings for all plans. COORD is the [coordinate study](../coordinate_transfer/methods.md) output. VISITS holds the original locked neighborhoods, LATER and SCHEDULE the raw visit series and schedule, TRANSFER and ORIGINAL the two scanner correction archives. MOTION holds the prior verified movement files and records. RUIJIN contains val.zip. FROZEN contains the frozen prediction manifest and arrays. EXO is a new private directory for the selected Figshare members.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
mkdir -p "$OUT"
cp documentation/research/signal_maps/{plan,wide,tract,rotation,ablation}.md "$OUT/"
python -m pytest -q tests/test_signal_map.py
python scripts/validate_signal_maps.py "$OUT" "$COORD" "$VISITS" "$LATER" "$SCHEDULE" "$TRANSFER" "$ORIGINAL"
python scripts/validate_signal_maps.py "$OUT" "$COORD" "$VISITS" "$LATER" "$SCHEDULE" "$TRANSFER" "$ORIGINAL" --wide
python scripts/collect_qsm_tract.py "$EXO"
python scripts/validate_qsm_tract.py "$OUT" "$EXO"
python scripts/validate_head_rotation.py "$OUT" "$MOTION" "$RUIJIN" "$FROZEN"
python scripts/validate_rotation_sources.py "$OUT" "$RUIJIN" "$FROZEN"
```

The aggregate outputs are `maps.json`, `wide.json`, `tract.json`, `rotation.json` and `ablation.json`. Keep maps, images, manifests, predictions and individual records private. Secondary analyses verify exact primary output hashes. A floating-point or input discrepancy can prevent replay. Investigate such differences before interpreting new results.
