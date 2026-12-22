# Recovering a regional diffusion signal from mixed voxels

22 December 2026 · Synthetic study · Research use

**None of four approaches passed all prespecified checks.** Tissue separation best preserved a change confined to the target. It also produced larger errors in the absolute water fraction than the fixed-volume control. Tilting the second acquisition improved the reconstructed diffusion signal without establishing improvement in the estimated water fraction. These findings support further testing with known ground truth. They provide no evidence of patient accuracy or cross-scanner repeatability. PIE's default methods are unchanged.

## What was measured

We simulated 48 curved regions representing one posterior nigral target each. Each target appeared at two slice positions in three conditions. The generator mixed the target with surrounding tissue, an adjacent tract and a fluid-rich region. For each design we kept the underlying anatomy and noise draws paired while imposing either a five-point rise in target free-water signal fraction or a ten-point rise in the two neighboring nonfluid tissue fractions. A successful method should detect the first change and ignore the second.

Results below use the middle noise and alignment condition, called **routine** in the [protocol](plan.md). Its parameters are simulation assumptions. All 48 anatomies had complete results for every method, including both positions and all three signal states. We report medians of within-anatomy results. Smaller errors are better.

- **Signal** is root mean squared error across the diffusion measurements, as a percentage of the unweighted target signal at 90 ms.
- **FW90** is absolute error in the target free-water signal fraction at echo time 90 ms, in percentage points. **FW0** measures the extrapolated signal fraction at zero echo time. Neither fraction directly measures physical water volume.
- **Position** is the absolute difference in FW90 estimates after a half-slice shift with independent noise. **Target** measures the absolute error in recovering the five-point increase. **Neighbor** measures the spurious change when only neighboring tissue changes. All three are in percentage points. The target and neighbor comparisons share noise across the two states, so they isolate response under controlled conditions.

## 1. Tissue separation and Backus–Gilbert

A single 2 mm isotropic acquisition contained six unweighted frames and 32 directions each at 500 and 1,500 s/mm². The fixed control used PIE's occupancy ranking on one synthetic region, without a learned QSM score. The fractional control weighted measurements by estimated target contribution. Tissue separation estimated four regional signals jointly. Backus–Gilbert combined readings to approximate one specified footprint with nonnegative weights and a penalty on noise amplification.

| Spatial method | Signal (%) | FW90 | Position | Target | Neighbor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 96 mm³ | 1.35 | 1.11 | 1.19 | 0.67 | 1.19 |
| Fractional weighting | 2.44 | 2.35 | 1.09 | 1.99 | 3.25 |
| Tissue separation | 1.38 | 2.03 | 1.54 | 0.13 | 0.26 |
| Backus–Gilbert | 1.99 | 2.32 | 1.16 | 1.57 | 2.64 |

**Tissue separation** reduced the false response to a neighbor-only change from 1.19 to 0.26 points. Its error in tracking the target change was 0.13 points. Yet its absolute FW90 error was 2.03 points compared with 1.11 for fixed selection. A stable offset can cancel when subtracting two measurements. Accurate change detection in this setting cannot establish accurate absolute values.

**Backus–Gilbert** improved signal and FW90 errors relative to simple fractional weighting. It fell short against the fixed control and missed the target and neighbor response limits. It assigned a median 30.95% of the effective weight to surrounding tissue, versus 13.6% for fixed selection. Its effective sample size was about 28 independent readings versus 12 for the control. Broader averaging lowered the estimated noise but increased contamination. This result applies to the registered nonnegative formulation and penalty.

## 2. Tilted acquisition and super-resolution

Each view used 2 × 2 × 3 mm voxels. We estimated the target average of a regularized reconstruction on a 1 mm lattice. The paired designs used the same number of observations, encodings and noise level. The single view is descriptive. Frame counts cannot establish actual scan time.

| Acquisition | Signal (%) | FW90 | Position | Target | Neighbor |
| --- | ---: | ---: | ---: | ---: | ---: |
| One view | 2.40 | 1.98 | 1.02 | 1.97 | 3.20 |
| Same view twice | 2.11 | 1.96 | 0.87 | 1.70 | 2.95 |
| Half-slice shift | 1.79 | 1.77 | 0.91 | 1.38 | 2.29 |
| 45° tilt around x | 1.80 | 1.91 | 1.05 | 1.44 | 2.40 |
| −45° tilt around y | 1.81 | 1.81 | 1.00 | 1.43 | 2.42 |

The primary tilted view reduced signal error by a paired median **0.380 percentage points** (adjusted interval 0.328 to 0.422). Its estimated FW90 improvement was **0.078 points** (−0.185 to 0.311). Neighbor contamination exceeded the one-point limit. The half-slice shift was promising for signal recovery but was a secondary comparison. Digitally resampling a single view supplied no independent rows. The largest discrepancy after accounting for the duplication was below 3 × 10⁻¹⁵.

## 3. Diffusion and relaxation

Here the primary outcome is FW0. Both protocols used two 2 mm stacks and the same tissue separation method. Fixed echoes used nominal relaxation times to extrapolate. Variable echoes estimated both decay rates. Target-only controls remove anatomical mixing and have lower input noise.

| Echo times | FW0 | FW90 | Position | Target | Neighbor |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90/90 ms | 1.13 | 1.71 | 1.38 | 0.11 | 0.27 |
| 65/115 ms | 1.68 | 1.75 | 1.22 | 0.12 | 0.27 |
| Target only, 90/90 ms | 0.93 | 0.68 | 0.88 | 0.01 | 0.00 |
| Target only, 65/115 ms | 0.69 | 0.60 | 0.79 | 0.01 | 0.00 |

The variable-echo protocol failed the FW0 improvement criterion. In routine mixtures, 54 of 288 fits reached a parameter boundary across all three states. All 54 involved the water relaxation time, with 23 at 180 ms and 31 at 3,000 ms. All were retained. Two echo times left substantial uncertainty in that parameter. Variable echoes performed better in favorable simulations. Their advantage did not persist across conditions.

## 4. What drove the error?

A [separately registered diagnostic](diagnostic.md) followed the primary results. It held residual movement, distortion, blur mismatch and tissue heterogeneity fixed. We removed the imposed anatomical displacement and radius perturbation together or changed how noise entered the observation. All 576 original routine baseline measurements matched the earlier estimates within 10⁻⁸.

For separation, correcting the anatomical estimate reduced median absolute FW90 error from **2.026 to 1.265 points**. The paired median reduction was 0.598 points (ordinary 95% interval 0.173 to 1.234). Using a signed real channel instead of magnitude with the original anatomy gave a small, uncertain paired reduction of 0.043 points (−0.027 to 0.203). Removing additive noise from that real channel reduced error by 0.401 points (0.069 to 0.644). These effects need not add. The true position and shape were available only for this simulation control.

Noise-only uncertainty estimates missed substantial error. For tissue separation the nominal 95% FW90 interval included the true value in only 52 of 96 routine position measurements. Any future uncertainty model should include uncertainty in anatomical placement, the spatial response and the assumed tissue model.

## Implications

Keep the fixed-volume estimator as a comparator. Prioritize improved estimates of anatomy and local spatial response for tissue separation, with uncertainty that reflects possible misalignment. Test whether the observed resistance to neighboring changes survives independent noise and registration across visits. Test new acquisition designs on untouched simulations before assigning scanner time. The [earlier QSM study](../qsm_segmentation/README.md) still requires independent posterior outlines and real repeat acquisitions.

See [methods, estimates and reproduction](methods.md) for all conditions, paired intervals, assumptions and references.
