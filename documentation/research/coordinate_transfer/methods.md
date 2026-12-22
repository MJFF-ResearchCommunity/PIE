# Physical coordinate transfer in diffusion MRI

[Results](README.md) · [Controlled experiments](plan.md) · [Observational tests](repeats.md) · [Acquired noise reference](noise.md)

## Research question and timing

Can an angular pattern in the neighborhood around the substantia nigra be better predicted in a second scan using anatomical direction, scanner direction or position within the acquisition? This work concerns the origin of local contrast. It does not assign a histological label to that contrast or validate a posterior free-water estimate.

A separate local version history records sequence. It has no external timestamp certification. The [previous study](../directional_quality/README.md) and the human scans were known. The new hypotheses, tests and thresholds were recorded before measuring their endpoints. All dates below are 22 December 2026 UTC.

| Time | Local revision | Stage |
| --- | --- | --- |
| 05:34:18 | `656720c` | Rotation, order, independent channels and human designs locked |
| 05:35:06 | `41ba0ce` | Rigid reconstruction and verification implemented before replay |
| 05:35:56 to 05:41:59 | `6a6899e` to `b77e043` | Coordinate models, interventions, correspondence, driver and tests |
| 05:44:50 | `62a18ef` | Supplementary noise plan after inspecting metadata and the published protocol, before evaluating intensities |
| 05:45:31 to 05:45:52 | `7a8a6e8`, `484ab3c` | Independent reference analysis and calibration tests |

## Geometry

FSL direction vectors are image-relative. We normalize the NIfTI spatial columns to unit length and flip the first direction axis for positive determinant in accordance with the [BIDS diffusion convention](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#diffusion-imaging-data). We check head-first supine position, DICOM in-plane axes against NIfTI geometry, and original and corrected gradient order. We use physical RAS axes as a scanner-frame proxy, conditional on these metadata. Vendor gradient-field nonlinearity and calibration are outside this test.

[Leemans and Jones](https://pubmed.ncbi.nlm.nih.gov/19319973/) motivate rotating gradients during motion correction. PIE keeps the original acquisition vectors for the scanner model and uses the already corrected vectors for the anatomical model. The anatomical rotation carries the diffusion reference into common anatomical coordinates. It does not correct motion a second time. The angle of the relative registration uses arccos of half the trace minus one-half. This is a pose estimate and contains registration error. [A study of orientation relative to B₀](https://pmc.ncbi.nlm.nih.gov/articles/PMC10884544/) found orientation-related changes in diffusion measurements. A true tissue response need not be invariant to rotation relative to the static field.

For a pair, transform both native 7 × 7 × 5 voxel boxes into the common anatomical frame. Center a 2 mm lattice on the midpoint of the transformed box centers. Interpolate signal and predicted outside occupancy trilinearly within both fields. Require ≥95% predicted outside occupancy in each scan, ≥24 shared locations and positive baseline. No signal optimization enters correspondence. Average left and right scores equally within each person. Missing sides prevent a paired classification.

## Scoring

Divide every location's high-shell measurements by its median b0. Remove spatial and angular means within each acquisition. The outcome is the pattern of deviations across space and direction. It does not measure a uniform shift or absolute signal.

The two direction models use all nine products of each unit direction's components. Center product columns in each acquisition. This represents the same quadratic under sign changes and common coordinate rotations. The time model uses position within the high shell, with a centered linear term and sine and cosine terms for one and two cycles. It cannot represent every type of temporal artifact. Each training regression includes a free intercept and ridge penalty 0.25 on the remaining coefficients. We center predictions over destination directions. The two scans exchange training and test roles. Each method predicts the same unweighted target. Skill equals one minus total squared error divided by total squared contrast, summed over both directions of transfer. Zero corresponds to predicting no spatial angular contrast. Negative values indicate worse predictions.

The top model needs skill ≥0.05 and a lead ≥0.02 over the strongest alternative, including zero. Otherwise it returns unresolved. Without a pose change or within-scan rotation, the two angular models are equivalent up to a common rotation, even with a changed order. A small margin can coexist with accurate predictions. Reordering can separate time and direction effects without distinguishing the two physical frames.

## Controlled interventions

The [simulator](../../../pie/imaging/pose_phantom.py) varies orientation, axis of rotation, spatial band position and noise for 100 paired scenes. The band occupies part of a 12 × 10 lattice. It changes signal relative to a background of 0.34. The angular response is exp(−1.5 × (0.38 + 1.12 cos² θ)), where θ is relative to a fixed axis in the generating frame. The competing artifact shares exactly the same spatial footprint and initial directional response. The time response is a sinusoid with amplitude 0.19. The mixed condition averages both angular responses equally. Six baselines and 32 b1500 frames use independent Gaussian noise with SD 0.035 per quadrature before magnitude formation. Matched interventions reuse noise draws. Simulation assumes exact spatial correspondence. The time pattern lies within the fitted family. Both simplify prediction.

The added challenge uses random per-frame rotations of five degrees per mm of simulated shift. Shifts are 0.02–0.35 mm plus 0.65–1.85 mm in seven frames per scan. Attenuation increases quadratically to a maximum of 60% at 1.5 mm. The noise multiplier is 1 + 2 cos² θ around a separate random axis. A noise-only channel has 128 independent real samples per frame. Displacement measurements add Gaussian error of SD 0.06 mm with a zero floor. This is a controlled signal perturbation. It does not model slice motion or a full image reconstruction.

All corrupted comparisons use the same images. The pristine condition is a separate matched benchmark. Corrected models know the simulated rotation. Noise weights are squared median-to-frame scale ratios clipped to [0.05, 1]. Motion weights are 1 / (1 + (shift / 0.5 mm)²). Combined weights multiply both. Only the training fit receives these weights. The method makes no replacement of test data. Different weight magnitudes also change the effective influence of the fixed regularization penalty.

## Observational inputs

We thank the participants and investigators of both studies. The [existing input workflow](../anatomical_repeats/methods.md) documents the structural model, registration, coverage and gradient handling.

- [OpenNeuro ds006072 v1.2.0](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) contributed two later acquisitions per person for seven people. The scans share a T1 and have separate rigid diffusion mappings. The model uses 60 b1500 frames at TE 83 ms. The original 97-frame rigid workflow excluded b250. The smaller retained neighborhoods also exclude b1000.
- [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712 v2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1) contributed pairs from two Nottingham scanners for 20 people with independent anatomical and diffusion mappings. We use 50 b2000 frames per scan. Echo times differed by scanner. Opposing-encoding and rigid corrections were retained. Scanner, registration, sequence and direction differences are confounded.

For the first panel PIE reconstructs the original fixed-to-moving SimpleITK transform for every retained frame. It checks each reoriented gradient and both stored motion summaries. The reported rotation uses the matrix angle, while replay checks the previous maximum Euler norm. Translation is the norm of displacement at the rotation center relative to the baseline reference. It is not a frame-to-frame displacement or independent optical tracking. In both panels the acute separation of each original and rotated axis is a lower bound on motion rotation. It is insensitive to rotation around that axis. For the scanner pairs only this bound is available.

At each direction the target spread is the two-side mean of the [previous residual scales](../directional_quality/methods.md). Raw magnitude spread uses the eight outer 10% corner boxes, excluding zero voxels. Require at least 100 positive samples, at least half positive and positive MAD. For an independent baseline proxy, difference successive registered b0 measurements, subtract the spatial median of each difference, multiply median absolute residual by 1.4826/√2 and divide by local median baseline. These measures include reconstruction effects. Correlations across directions require 20 valid positions and nonconstant inputs. Reduce available scan correlations to one median per person. Summaries use 10,000 whole-scene or whole-person bootstrap draws with seed 2026122231 for descriptive 95% intervals. No direction or voxel serves as a person.

## Independent reference measurements

We used [St-Jean, De Luca, Tax, Viergever and Leemans, acquired water phantom](https://doi.org/10.5281/zenodo.2483105), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PIE derived summary measurements from the NIfTI files. No source images are redistributed. The [study protocol](https://arxiv.org/abs/1906.12121) describes a 3T Philips liquid phantom under three SENSE and three multiband settings. Six noise maps per protocol were acquired with RF and gradients disabled. The nine settings are repeated configurations on one phantom and scanner. They do not represent independent people or scanner platforms.

For magnitude data under a Rayleigh assumption the median is √(2 ln 2) times the quadrature noise SD. The [reference module](../../../pie/imaging/noise_reference.py) converts the central 7 × 7 × 5 box's pooled median using this relationship. It also evaluates noise at the corners. The human corner MAD is converted to comparable units by solving for the MAD of a unit Rayleigh distribution. Repeated baseline differences estimate scale separately in the central box. The absolute comparison assumes comparable NIfTI scaling and a suitable magnitude model. The reference measures protocol-level noise without gradients. It gives no per-direction gold standard or evidence about tissue identity.

### Image-derived quality measures

Correlations are within-scan Spearman associations with directional residual dispersion. The table reports medians across people after combining available scan correlations within each person. Missing values include constant channels. Frame bounds are in degrees. Corner magnitudes depend on scanner scaling and are used only within acquisition.

| Panel | Measure | Median [95%] | Valid scans | ρ with residuals [95%] |
| --- | ---: | ---: | ---: | ---: |
| Visits | Rotation (°) | 0.466 [0.434, 0.524] | 14 | -0.154 [-0.244, 0.073] |
| Visits | Image corners | — | 9 | -0.004 [-0.150, 0.134] |
| Visits | Rotation bound (°) | 0.385 [0.347, 0.404] | 14 | -0.072 [-0.164, 0.025] |
| Visits | Translation (mm) | 0.895 [0.712, 0.979] | 14 | -0.496 [-0.593, -0.434] |
| Scanners | Image corners | — | 0 | — [—, —] |
| Scanners | Rotation bound (°) | 0.641 [0.521, 0.851] | 40 | -0.005 [-0.108, 0.050] |

All 840 high-shell visit frames met the corner availability rule. The scale varied enough to calculate the correlation in nine scans, with estimates represented in 5 people. None of the 2,000 high-shell scanner frames met the rule. A constant proxy cannot rank frames. Median within-person baseline fluctuation relative to baseline was 0.052 [0.052, 0.056] across visits and 0.083 [0.071, 0.088] across scanners. Across people, correlations of this measure with high-shell dispersion were 0.679 and 0.286 for the two visit positions, and 0.474 and 0.051 across the scanner positions.

Changes below are paired differences from unweighted anatomical prediction. They use identical outcomes. The first table uses the primary boxes. The second uses the [separate coverage analysis](coverage.md). No imputation was used.

| Panel | Measure | Pairs | Change in anatomical skill [95%] |
| --- | ---: | ---: | ---: |
| Visits | Both | 1 | -0.00542 [—, —] |
| Visits | Translation | 1 | -0.00522 [—, —] |
| Visits | Image corners | 1 | 0.00125 [—, —] |
| Scanners | Image corners | 0 | Unavailable |

| Panel | Measure | Pairs | Change in anatomical skill [95%] |
| --- | ---: | ---: | ---: |
| Visits | Both | 7 | -0.00869 [-0.01064, -0.00559] |
| Visits | Translation | 7 | -0.00559 [-0.01064, -0.00344] |
| Visits | Image corners | 7 | -0.00046 [-0.00155, 0.00000] |
| Scanners | Image corners | 0 | Unavailable |

### Measured water phantom

Values are in scaled image units except ratios and counts. Missing is the number of unusable diffusion frames for the corner method. Even the reference corners did not meet the positive-sample requirement. A supplementary inspection found positive corners in at most 0.022% of samples pooled over all 45 image frames of any setting. The study does not establish how those values came to be zero.

| MB | SENSE | Reference center | Reference corners | Corner estimate | Baseline estimate | Corner / center | Baseline / center | Missing / 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 1 | 930.26 | — | — | 1427.29 | — | 1.53 | 40 |
| Off | 2 | 1331.15 | — | — | 1701.96 | — | 1.28 | 40 |
| Off | 3 | 1414.96 | — | — | 1240.48 | — | 0.88 | 40 |
| 2 | 1 | 828.95 | — | — | 2374.09 | — | 2.86 | 40 |
| 2 | 2 | 1440.00 | — | — | 1963.90 | — | 1.36 | 40 |
| 2 | 3 | 1766.36 | — | — | 1806.70 | — | 1.02 | 40 |
| 3 | 1 | 820.66 | — | — | 1678.78 | — | 2.05 | 40 |
| 3 | 2 | 1455.25 | — | — | 1786.19 | — | 1.23 | 40 |
| 3 | 3 | 1442.14 | — | — | 2212.74 | — | 1.53 | 40 |

The [separately registered split](coverage.md) compares maps 1, 3 and 5 against 2, 4 and 6. All six noise frames per setting were distinct in the full images and the central boxes. Only 16 to 28 distinct intensity levels occurred in a setting's central box across all six frames. Tied median estimates should not be read as exact measurement agreement.

| MB | SENSE | Odd maps | Even maps | Absolute difference / even |
| --- | ---: | ---: | ---: | ---: |
| Off | 1 | 930.26 | 814.00 | 14.3% |
| Off | 2 | 1331.15 | 1331.15 | 0.0% |
| Off | 3 | 1617.04 | 1414.96 | 14.3% |
| 2 | 1 | 994.72 | 828.95 | 20.0% |
| 2 | 2 | 1440.00 | 1440.00 | 0.0% |
| 2 | 3 | 1766.36 | 1766.36 | 0.0% |
| 3 | 1 | 1025.79 | 820.66 | 25.0% |
| 3 | 2 | 1455.25 | 1455.25 | 0.0% |
| 3 | 3 | 1442.14 | 1442.14 | 0.0% |

## Additional study history

- At 05:50:15 UTC, `7952ecc` locked the recovered trace manifest before applying it to human outcomes. The complete trace was recovered once from raw images. Its component errors were checked against the original processing. The clean study replay used this same verified input. PIE gained opt-in trace retention after replay started. The original recovery procedure and the new capture option have a direct equivalence test.
- At 05:50:44 and 05:51:20 UTC, `afc20f9` and `54e0e88` recorded primary results. The original signal, physical coverage and pose rules remain unchanged.
- At 05:51:58 UTC, `ff53688` registered the coverage and split-reference follow-up. At 05:53:14 UTC, `2498d0a` implemented the extension. The 11 × 11 × 9 windows still use the same integrated probabilities with 0.45 mm blur, and each common point must lie within both 10 mm radii. The [extension](../../../pie/imaging/extended_sampling.py) verifies all central measurements before including additional physical voxels. The analysis used the original prespecified quality channels. At 05:54:11 UTC, `f030b5f` recorded the results. The findings remain conditional on the larger anatomical surroundings.

## Running the study

PIE now supports `dwi.preprocess(ds, record_motion=True)`. The returned `motion_trace` is an ordered tuple of rigid transforms including baseline frames. Use each transform with the same retained volume ordering and native geometry. The default is off. Treat the trace as private acquisition data. [Physical predictions](../../../pie/imaging/coordinate_transfer.py) and [matched observations](../../../pie/imaging/coordinate_observations.py) operate independently of the downstream free-water fit.

Run from the PIE root in the imaging environment using a new private OUT directory. Keep LF line endings for the registration files. The study was tested with Python 3.12.3, NumPy 2.3.5, SciPy 1.15.3, nibabel 5.4.2 and SimpleITK 2.5.5.

```bash
umask 077
mkdir "$OUT"
cp documentation/research/coordinate_transfer/{plan,repeats,noise}.md "$OUT/"
export PYTHONPATH="$PWD:$PWD/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
python -m pytest -q tests/test_coordinate_transfer.py tests/test_noise_reference.py
python scripts/validate_coordinate_transfer.py "$OUT" --simulation
python scripts/validate_noise_reference.py "$OUT" "$PHANTOM"
```

PHANTOM refers to the public acquired_water_phantom.zip, integrity checked against SHA-256 `a1a13f5d1aae063ceb5639e8e94b14a5fca267b1be9244c0d220e08fa2ac4264`. The second branch below requires the original authorized derivatives. VISITS contains the locked anatomical repeat neighborhoods. LATER contains later raw scans and rigid controls. SCHEDULE contains the original visit schedule and source manifest. TRANSFER and ORIGINAL are the extension and initial Nottingham correction archives. Keep the traces, manifests and per-case records private.

```bash
python scripts/recover_coordinate_motion.py "$OUT" "$LATER" "$SCHEDULE"
python scripts/validate_coordinate_transfer.py "$OUT" --inputs "$VISITS" "$LATER" "$SCHEDULE" "$TRANSFER" "$ORIGINAL"
```

All three analyses have separate aggregate files. The simulation produces pose.json, the phantom produces reference.json and the observational tests produce observed.json. The drivers check plans and refuse to overwrite a different sealed result.

With both core branches complete, run the coverage and split comparison in the same directory. It additionally checks the original corrected image and outcome digests.

```bash
python scripts/validate_coordinate_coverage.py "$OUT" "$PHANTOM" "$VISITS" "$LATER" "$SCHEDULE" "$TRANSFER" "$ORIGINAL"
```

This yields coverage.json and split.json. The original primary outcomes remain in place.
