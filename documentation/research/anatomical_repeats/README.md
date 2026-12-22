# Joint estimation with anatomical outlines and repeat MRI

22 December 2026 · Research use

**Joint estimation failed the anatomical simulation and both human repeatability tests.** Moving the outline in response to diffusion measurements sometimes made the fraction look stable while moving the sample away from the correct location. For the primary T1 plus quantitative susceptibility mapping (QSM) simulation, center error increased from 0.90 to 1.25 mm. Changing only the neighbors produced a 2.01 percentage point false change inside the target. The limit was one point.

In people, the joint method produced all seven repeat pairs and 18 of 20 scanner pairs. Median differences of **4.87 and 8.23 points** both exceeded the three-point limit. The methods remain opt-in. No clinical defaults changed.

[Methods, data and reproduction](methods.md) · [Anatomical plan](plan.md) · [Repeat plan](repeats.md) · [Subsequent diagnostic plan](mechanism.md)

## What changed since the first simulation?

The [initial experiment](../joint_signal/README.md) generated a smooth shape and told the estimator how it curved. Here we used irregular shapes from 100 manual whole-nigra outlines. We simulated the diffusion signals, neighboring structures, registration error, noise and two distinct scan positions. Each predicted outline came from anatomical MRI. The simulation defined its target as the posterior portion of a manual outline. No reader drew that specific subregion.

The **fixed** method averages the highest-occupancy voxels covering 96 mm³ per side. **Separate** models how much of each voxel belongs to the target, the rest of that nigra and the surroundings, while keeping the outline still. **Joint** uses the same mixture model and lets one half of the diffusion frames adjust the outline for the other half. We also supplied the true starting outline as a diagnostic control.

## Does the measurement follow the correct tissue?

All errors are medians of person-level averages. Center error is in mm. The other errors are percentage points of the modeled free-water signal fraction. Smaller is better. Complete cases require both sides, both visits and all three signal states. The fixed sample has no estimated anatomical center.

- **Fraction** compares the baseline estimate with known truth. **Repeat** compares visits when nothing biological changed.
- **Target** measures the error in recovering a five-point increase inside the target. **Neighbor** measures a spurious change when only the surrounding tissues increased by ten points. These interventions share noise and position with their own baseline.
- **New target** and **New neighbor** compare the intervention at the second visit with the first baseline. They include independent noise, position and registration error.

| Start | Method | Complete / 100 | Center | Fraction | Repeat | Target | Neighbor | New target | New neighbor |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 + QSM | Fixed | 100 | — | 1.44 | 1.27 | 1.23 | 2.40 | 1.64 | 2.50 |
| T1 + QSM | Separate | 100 | 0.90 | 1.05 | 1.12 | 0.66 | 1.25 | 1.27 | 1.57 |
| T1 + QSM | Joint | 100 | 1.25 | 1.29 | 1.06 | 0.87 | 2.01 | 1.59 | 2.12 |
| T1 | Fixed | 100 | — | 1.83 | 1.53 | 1.47 | 2.88 | 1.71 | 3.02 |
| T1 | Separate | 100 | 1.16 | 1.22 | 1.17 | 0.79 | 1.55 | 1.48 | 1.85 |
| T1 | Joint | 100 | 1.45 | 1.29 | 1.23 | 0.96 | 2.09 | 1.60 | 2.14 |
| Manual | Fixed | 99 | — | 1.21 | 1.16 | 0.82 | 1.60 | 1.24 | 1.84 |
| Manual | Separate | 100 | 0.00 | 0.84 | 0.97 | 0.05 | 0.09 | 0.96 | 0.94 |
| Manual | Joint | 100 | 1.20 | 1.03 | 1.18 | 0.54 | 1.29 | 1.33 | 1.35 |

The primary joint fit passed availability, absolute fraction error, repeat discrepancy, controlled target response and the comparison with the fixed sample. It missed both improvement requirements against separation and the neighbor limit. The fixed reference sample was too small in one manual-start case at one position. All three simulated states at that position were unavailable on that side.

The table below shows paired median reductions in error, control minus joint, with 97.5% intervals. Positive values favor the joint adjustment. All comparisons include 100 people except the manual fixed comparison (99).

| Start | Center vs separate, mm | Fraction vs separate | Fraction vs fixed |
| --- | ---: | ---: | ---: |
| T1 + QSM | -0.42 [-0.50, -0.25] | -0.11 [-0.33, 0.01] | 0.31 [0.14, 0.45] |
| T1 | -0.37 [-0.50, -0.25] | -0.14 [-0.25, -0.01] | 0.41 [0.32, 0.66] |
| Manual | -1.20 [-1.23, -1.16] | -0.07 [-0.21, 0.01] | 0.24 [0.08, 0.37] |

## Do independently registered human scans agree?

These are previously studied participants. The repeat study used a single anatomical T1 per person with a different registration for each visit. The scanner study used separate anatomical scans and registrations for each scanner. Each scan was processed independently of its partner. Neither panel has the matching QSM predictions, manual posterior outlines or known water fraction needed to check absolute accuracy. These are T1-only repeatability tests.

The repeat panel used 15 directions at 500 and 60 at 1,500 s/mm². The scanner panel used 50 at 1,000 and 50 at 2,000. Echo times differed between scanners. The values refer to the echo actually acquired in each scan. A scanner difference can therefore reflect protocol differences.

The decision required all pairs, a median absolute difference ≤3 points and an upper 95% limit ≤5 points. No method passed. The first two difference columns use bilateral averages with equal weight on both sides. Signed change is second minus first. ICC(A,1) describes absolute agreement. The last two columns show median absolute differences for each available side and the median of the within-person mean absolute side differences. This last calculation prevents opposite changes from canceling.

| Panel | Method | Pairs | Absolute [95% interval] | Signed [95% interval] | ICC | Left / right | Mean of sides |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | Fixed | 7/7 | 5.74 [1.85, 7.75] | -5.74 [-7.75, -1.85] | 0.56 | 7.62 / 2.21 | 5.94 |
| Repeat | Separate | 6/7 | 6.52 [1.21, 10.66] | -6.23 [-10.66, 1.50] | -0.05 | 4.90 / 4.96 | 7.30 |
| Repeat | Joint | 7/7 | 4.87 [2.96, 10.22] | -3.73 [-10.22, 2.96] | 0.05 | 2.45 / 7.46 | 4.96 |
| Scanner | Fixed | 16/20 | 11.04 [5.74, 19.32] | 9.97 [3.47, 18.15] | -0.01 | 9.60 / 12.41 | 11.04 |
| Scanner | Separate | 15/20 | 8.66 [3.02, 24.09] | 4.64 [0.00, 24.09] | 0.17 | 10.12 / 8.48 | 8.98 |
| Scanner | Joint | 18/20 | 8.23 [3.93, 18.33] | 6.34 [1.16, 18.33] | 0.13 | 12.41 / 8.04 | 8.75 |

Joint estimation gave the smallest group median in both panels. The matched comparisons below show why those results do not establish an improvement. The sets of complete pairs differ. Even in the same people, subtracting two medians can give a different result from taking the median of the individual differences. **All four intervals include zero.**

| Panel | Comparator | Matched people | Paired reduction in absolute difference [97.5% interval] |
| --- | --- | ---: | ---: |
| Repeat | Separate | 6 | -0.75 [-2.19, 1.23] |
| Repeat | Fixed | 7 | -2.69 [-4.48, 4.11] |
| Scanner | Separate | 15 | 0.00 [-2.41, 3.24] |
| Scanner | Fixed | 16 | 0.41 [-2.40, 3.26] |

## Why did the outline move?

We registered this diagnostic after seeing the results. In the simulation the surrounding tissue includes a curved, fiber-like band with a distinct directional signal. The model treats the surroundings as one tissue. We removed that signal difference while holding the anatomy, noise and positions constant. Separately, we removed smaller changes in diffusion properties within each tissue. The original condition reproduced exactly. The table identifies which sources of variation remained.

| Start | Variation retained | Joint center, mm | Joint fraction | Joint neighbor | Separate center, mm | Separate fraction | Separate neighbor |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 + QSM | Both | 1.25 | 1.29 | 2.01 | 0.90 | 1.05 | 1.25 |
| T1 + QSM | Tract only | 1.28 | 1.26 | 2.01 | 0.90 | 1.02 | 1.25 |
| T1 + QSM | Variation only | 0.50 | 0.91 | 0.96 | 0.90 | 1.00 | 1.16 |
| T1 + QSM | Neither | 0.37 | 0.91 | 0.81 | 0.90 | 1.01 | 1.16 |
| Manual | Both | 1.20 | 1.03 | 1.29 | 0.00 | 0.84 | 0.09 |
| Manual | Tract only | 1.21 | 1.04 | 1.29 | 0.00 | 0.80 | 0.09 |
| Manual | Variation only | 0.29 | 0.88 | 0.25 | 0.00 | 0.86 | 0.07 |
| Manual | Neither | 0.20 | 0.89 | 0.14 | 0.00 | 0.81 | 0.07 |

With the T1 plus QSM start, removing the distinct tract response reduced joint center error from 1.250 to 0.505 mm. The median paired reduction was 0.773 mm [0.690, 0.830]. The false neighbor response fell from 2.01 to 0.96 points. With an exact manual start, center error fell from 1.20 to 0.29 mm. Keeping the tract and removing only the smaller changes left the large displacements in place. This demonstrates a failure mode of this simulator and estimator combination. It does not identify the cause of discrepancies in people.

**Next test.** Keep the anatomical boundary fixed as a control and model the nearby directional signal separately. Test whether the estimated response stays specific to the target on new anatomies before allowing movement. Independent human validation still needs separately acquired anatomical inputs at both visits, blinded expert posterior annotations and matched diffusion protocols. The results here do not support routine use.
