# Head rotation, scanner coordinates and acquisition order in diffusion MRI

22 December 2026 · Experimental MRI methods

**Rotating the simulated head separated several sources of directional contrast. The human data did not contain the pose differences needed to validate that separation.** After a separate expansion of the sampled area, anatomy predicted the second scan best for 4/7 visit pairs and 5/20 scanner pairs under the decision rule. The other 18 pairs were unresolved. The largest estimated pose change was 11.49°. No pair reached the prespecified 15° subset.

[Methods and reproduction](methods.md) · [Simulations](plan.md) · [Human design](repeats.md) · [Noise reference](noise.md) · [Coverage follow-up](coverage.md) · [Complete simulation results](simulations.md)

## What is being tested?

PIE compares predictions of **spatial contrast in the surroundings** of the substantia nigra across two acquisitions. The anatomical model uses directions relative to the head. The scanner model uses directions relative to the scanner. The order model uses position in the high-shell acquisition sequence. Each model learns on one scan and predicts the other. No subject-level threshold is learned on these panels.

The anatomical and scanner models can reproduce the same pattern if the head stays in the same position. Changing acquisition order alone leaves that ambiguity. A pose change makes the predictions diverge. The test requires prediction skill ≥0.05 and a lead ≥0.02. Otherwise it reports unresolved. A model preference does not prove tissue identity. This study makes no new free-water fraction or clinical reliability claim.

## Controlled rotation and order

Each entry counts scenes out of 100. The first three model columns count correct assignments. Unresolved counts for the blank and mixture indicate how often the rule declined to assign a single source. The mixture has equal contributions and no single correct label.

| Pose | Order | Anatomy | Scanner | Time drift | Blank unresolved | Mixture unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0° | Same | 0 | 0 | 100 | 100 | 100 |
| 0° | Changed | 0 | 0 | 100 | 100 | 100 |
| 5° | Same | 2 | 3 | 100 | 100 | 100 |
| 5° | Changed | 4 | 2 | 100 | 100 | 100 |
| 15° | Same | 94 | 94 | 100 | 100 | 100 |
| 15° | Changed | 95 | 95 | 100 | 100 | 100 |
| 30° | Same | 96 | 95 | 100 | 100 | 90 |
| 30° | Changed | 97 | 96 | 100 | 100 | 84 |
| 60° | Same | 100 | 99 | 100 | 100 | 68 |
| 60° | Changed | 100 | 100 | 100 | 100 | 57 |

All registered intervention checks passed, including the primary 60° reordered condition and both zero-rotation controls. The 60° setting is a simulation stress test. It is not an acquisition recommendation. Reordering added little to the already easy synthetic drift task. Performance at 5° was poor for distinguishing the two physical sources. The model assigned a single source to 43 of the 100 mixed cases under the primary condition, even though both sources contributed.

## Human acquisitions

Seven people had two visits with a common T1. Twenty others had two scanners with independent anatomical inputs. Each study had been analyzed previously. Pose is inferred from the registrations. The two schedule columns show median differences of direction axes at corresponding high-shell positions, with 95% intervals and numbers of pairs exceeding 1° in parentheses. All angle units are degrees. Sample counts use complete pairs only.

| Panel | Pose [95%] | Range | ≥15° | Samples per side [95%] | FSL separation [95%] | Physical separation [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits | 4.10 [2.13, 5.50] | 1.71 to 7.95 | 0 | 24.5 [—, —] | 0.02 [0.02, 0.02] (0) | 4.25 [2.75, 5.66] (7) |
| Scanners | 4.75 [3.29, 5.84] | 1.63 to 11.49 | 0 | 31.8 [28.5, 35.0] | 4.18 [3.02, 6.38] (18) | 0.00 [0.00, 0.00] (0) |

Image-relative vectors were closely matched across visits, even though the corresponding physical directions differed. The scanner pairs showed the converse. The scanner directions were essentially unchanged at matching positions even where the image axes differed. No deliberately randomized human order comparison was available.

### Original test

The 7 × 7 × 5 native neighborhoods left fewer than 24 eligible common locations on 12/14 visit sides and 32/40 scanner sides. No failures were silently removed. Both sides were mandatory. A, S, T and U below denote anatomy, scanner, time order and unresolved. Skills are medians with whole-person 95% intervals. A dash indicates an unavailable estimate. Paired margins can differ from differences of medians.

| Panel | Pairs | Votes A / S / T / U | Anatomy [95%] | Scanner [95%] | Time [95%] | A minus S [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits | 1 / 7 | 1 / 0 / 0 / 0 | 0.788 [—, —] | 0.735 [—, —] | 0.063 [—, —] | 0.0524 [—, —] |
| Scanners | 2 / 20 | 0 / 0 / 0 / 2 | 0.539 [0.534, 0.543] | 0.529 [0.523, 0.535] | 0.013 [0.011, 0.015] | 0.0096 [-0.0008, 0.0200] |

### Prespecified follow-up on a larger field

After seeing the coverage shortfall, we locked a separate follow-up. We added two measured voxels on every face, limited shared points to 10 mm from each original center and kept the original ≥95% predicted outside occupancy and ≥24 sample requirements. All 108 original side blocks reproduced their native signals, central indices and integrated occupancy exactly.

| Panel | Pairs | Votes A / S / T / U | Anatomy [95%] | Scanner [95%] | Time [95%] | A minus S [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visits | 7 / 7 | 4 / 0 / 0 / 3 | 0.745 [0.733, 0.797] | 0.745 [0.694, 0.793] | 0.072 [0.067, 0.079] | 0.0225 [0.0034, 0.0270] |
| Scanners | 20 / 20 | 5 / 0 / 0 / 15 | 0.464 [0.382, 0.539] | 0.452 [0.381, 0.513] | 0.021 [0.008, 0.029] | 0.0071 [0.0052, 0.0180] |

Both panels exceeded the 90% coverage requirement. The median number of matched locations per side rose to 250.5 [245.0, 261.0] across visits and 257.3 [243.3, 267.0] across scanners. The larger field includes different surrounding tissue. Better coverage does not validate the original small neighborhood. Neither panel met the required five complete pairs with a pose difference ≥15°. The positive descriptive margins do not satisfy that rule.

## Noise and motion

In controlled scenes, independent measurements tracked the injected noise (median Spearman ρ 0.974 [0.972, 0.975]) and movement (0.925 [0.920, 0.928]). Both measurements together increased anatomical prediction skill by 0.0073 [0.0064, 0.0083] relative to correcting rotations alone. The assignment count was 98/100 under either method. Noise weighting alone had the largest observed benefit. Motion weighting alone reduced skill. No weighting policy was selected after comparison.

| Challenge | Votes A / S / T / U | Anatomy [95%] | Paired change [95%] |
| --- | ---: | ---: | ---: |
| Pristine | 100 / 0 / 0 / 0 | 0.759 [0.757, 0.760] | 0.334 [0.328, 0.338] |
| Ignore rotation | 98 / 0 / 0 / 2 | 0.423 [0.417, 0.431] | -0.001 [-0.003, 0.000] |
| Rotations only | 98 / 0 / 0 / 2 | 0.426 [0.420, 0.430] | Reference |
| Add noise weights | 98 / 0 / 0 / 2 | 0.436 [0.433, 0.441] | 0.012 [0.011, 0.012] |
| Add motion weights | 99 / 0 / 0 / 1 | 0.419 [0.414, 0.424] | -0.009 [-0.010, -0.008] |
| Both weights | 98 / 0 / 0 / 2 | 0.433 [0.427, 0.438] | 0.007 [0.006, 0.008] |

**On the human panels**, all 1,358 reconstructed volume transforms on the later visits matched the saved rotation and translation checks. The maximum absolute rotated-gradient component difference was 2.23 × 10⁻¹⁶ or less. The mean translation and maximum Euler summary differences were zero. Across the other 40 acquisitions, the available angle is only a lower bound. The [quality tables](methods.md) show weak or inconsistent relationships between most auxiliary channels and residuals. Translation and dispersion were negatively associated across directions in the visit panel. This does not establish that motion improves a scan.

In the expanded human sample the combined weights reduced prediction skill by 0.00869 points across visits. The image corners were unusable for all 2,000 scanner high-shell frames. PIE recorded these comparisons as missing. The simulation gain did not generalize to these human measurements.

## Dedicated noise scans

We tested nine acquisition settings on a separate measured water phantom with six dedicated noise frames per setting. Neither image-derived proxy passed the planned calibration test. The corners were unusable in all 360 diffusion frames. Baseline differences were available in all nine settings but ranked them poorly (ρ 0.25) and had 36.4% median absolute relative error against the central reference. The required thresholds were ≥0.70 and ≤20%.

In a separately planned split, two groups of three dedicated noise maps agreed better (ρ 0.883). The median relative discrepancy was zero because five settings had tied estimates. The other four differed by 14.3% to 25.0%. Intensities were coarsely quantized. This passes the split consistency test and leaves absolute accuracy and human per-direction calibration open.

## Implications

PIE can now preserve full per-volume transformations during rigid preprocessing, compare physical coordinate hypotheses and check external noise measurements. All remain research tools. The default preprocessing, free-water estimator and thresholds are unchanged.

The next useful human study would independently vary pose and direction order while retaining matched acquisition parameters, independent noise measurements and per-volume tracking. Use enough physical coverage to support both scans and independent anatomical annotations to test tissue identity. Include mixed sources and assess free-water accuracy and repeatability separately before changing a measurement policy.
