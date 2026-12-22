# Simulation methods and numerical results

## Design and provenance

The [main plan](plan.md) was committed to a separate local research archive on 22 December 2026 at 03:40:24 UTC (record `eadf0ff`) before implementation and simulation. The [follow-up](diagnostic.md) was recorded at 03:46:52 UTC (`258790b`) after the primary summaries and before its own measurements. These records document local ordering without an independent timestamp. Both studies use entirely synthetic observations. Earlier outcomes influenced the design. No parameters were optimized on the panel.

The [generator](../../../pie/imaging/regional_phantom.py) uses independent case streams from NumPy seed 2026122201. It creates a bent ellipsoid with a random three-axis rotation up to 25° and a quadratic bend of 0.35–1.15 mm. Two equal-volume halves have opposing changes in diffusivity. The remaining space contains a tract, a background and a fluid-rich neighbor. Their reference signal fractions at 90 ms are 0.06, 0.11 and 0.87. Unitless amplitudes at that echo are 1.06, 0.92 and 1.42. The target amplitude is one. Each tissue has an anisotropic or isotropic tensor, plus a fast isotropic component of diffusivity 0.003 mm²/s. Compartments decay exponentially with echo time.

Every stack contains 245 spatial samples and 70 frames. Physical diffusion directions on a Fibonacci hemisphere are repeated across shells and scans. Moving the slice plane leaves those directions unchanged in anatomical coordinates. Each sample integrates 256 scrambled Sobol points over a box with Gaussian blur. There is a residual translation per stack and a sinusoidal spatial displacement in one axis. For each original and perturbed state, the generator adds the same independent Gaussian draws in real and imaginary channels and reports magnitude. Different positions and repeated stacks have independent draws. Alternative protocols share random numbers. The model omits subject-specific coils, physiological noise, detailed pulse profiles, intra-stack motion, full distortion physics and spatially correlated reconstruction errors.

The estimator sees a separate, discretized geometry. It uses a 31³ lattice at 1 mm spacing, centered 4³ subpoints in each voxel, trilinear interpolation and separable three-tap kernels matched to an assumed Gaussian blur SD of 0.35 mm. In the routine condition the estimated anatomy is displaced by 0.5 mm, radius errors are up to 4%, residual translation and distortion each reach 0.20 mm, and target-half diffusivities differ from the central tensor by ±6%. The [plan](plan.md) lists the remaining conditions. A lattice pitch specifies the representation. It does not establish achieved image resolution.

## Algorithms

- [Spatial estimators](../../../pie/imaging/regional_signal.py) use geometry alone for weights. Single-target fixed selection requires at least 32 of 64 estimated subpoints inside the region. It ranks by occupancy, then distance to the candidate centroid and index. A unit test verifies agreement with PIE's bilateral selector when whole and posterior votes agree. It is a control for a synthetic posterior region with no anterior extension or trained QSM score.
- For separation, multiply the observation operator by four estimated tissue masks. Solve ordinary least squares for each encoding using the same target row of the pseudoinverse. Refuse condition number above 50, rank loss or Euclidean weight norm above one. Signed weights can subtract contamination, so a response near one cannot be interpreted as percent purity. A regional signal that varies across each tissue class violates this model.
- For Backus–Gilbert, minimize squared footprint mismatch averaged over the six specified displacements plus 0.012 times squared weight norm. The target is uniform over each estimated region. The simplex constraint enforces nonnegative weights with sum one. An accelerated projected iteration checks convergence using the unaccelerated residual at tolerance 10⁻¹². A small numerical test initially reached the iteration limit. Acceleration resolved it before simulation without changing the planned objective or tolerance.
- For the tilted acquisitions, reconstruct an unpenalized intercept plus a regularized high-resolution field. The squared residual loss has a 0.012 ridge penalty on the field. Compute only the requested regional average using an equivalent dual solve. A numerical test compares this to the explicit high-resolution solution. The digital control appends interpolated in-field readings to the original and applies a left inverse to account for redundancy. This is a mathematical consistency check.
- [Regional fitting](../../../pie/imaging/regional_relaxometry.py) estimates a tensor, amplitude and fast signal fraction at 90 ms using bounded nonlinear least squares with analytic derivatives. Echo variation adds separate fitted decay rates. Single-echo extrapolation fixes tissue and water T2 at 75 and 700 ms. The noiseless reference is the mean target signal, with a known 90 ms fraction and known extrapolation. A regional fit can differ from a mean of voxel-level fits. Magnitude noise bias remains possible. We reject invalid input, failed convergence, nonphysical tensors or deficient Jacobian rank. Boundary fits remain in the results.

## Paired reductions

The [analysis](../../../pie/imaging/regional_evidence.py) computes the mean of two absolute position errors per anatomy, then takes the median of paired control loss minus candidate loss. A positive number favors the candidate. Differences of group medians need not equal paired reductions. Values are percentage points of target baseline for signal and percentage points of signal fraction for FW90 and FW0. Each interval resamples the 48 anatomies 10,000 times, resetting seed 2026122202 per contrast. The 98.75% intervals adjust for four comparison families. Improvement requires every applicable lower bound above zero, except for the echo FW90 margin specified in the plan. All methods also face completeness, stability and intervention checks.

| Routine comparison | Outcome | Reduction | 95% interval | 98.75% interval |
| --- | --- | ---: | ---: | ---: |
| Backus–Gilbert vs Fixed 96 mm³ | Signal | -0.599 | -0.715 to -0.492 | -0.760 to -0.456 |
| Backus–Gilbert vs Fixed 96 mm³ | FW90 | -0.962 | -1.666 to -0.364 | -1.852 to -0.236 |
| Backus–Gilbert vs Fractional weighting | Signal | 0.403 | 0.382 to 0.446 | 0.374 to 0.450 |
| Backus–Gilbert vs Fractional weighting | FW90 | 0.502 | 0.271 to 0.767 | 0.154 to 0.978 |
| Tissue separation vs Fixed 96 mm³ | Signal | 0.077 | -0.100 to 0.187 | -0.180 to 0.209 |
| Tissue separation vs Fixed 96 mm³ | FW90 | -0.604 | -1.129 to -0.267 | -1.237 to -0.186 |
| Tissue separation vs Fractional weighting | Signal | 1.147 | 1.003 to 1.283 | 0.969 to 1.357 |
| Tissue separation vs Fractional weighting | FW90 | 0.538 | -0.331 to 1.379 | -0.477 to 1.501 |
| 45° tilt around x vs Same view twice | Signal | 0.380 | 0.339 to 0.418 | 0.328 to 0.422 |
| 45° tilt around x vs Same view twice | FW90 | 0.078 | -0.144 to 0.259 | -0.185 to 0.311 |
| 65/115 ms vs 90/90 ms | FW0 | -0.226 | -0.750 to 0.177 | -0.954 to 0.264 |
| 65/115 ms vs 90/90 ms | FW90 | 0.048 | -0.077 to 0.129 | -0.093 to 0.156 |

## Error under changes in image quality

The three settings vary several parameters together. Their contrasts cannot isolate a single source of error. The first nine rows give FW90 error and the four echo rows give FW0 error. Comparisons across acquisition families may involve different voxel volumes, estimators and numbers of frames.

| Method | Favorable | Routine | Stress |
| --- | ---: | ---: | ---: |
| Fixed 96 mm³ | 0.59 | 1.11 | 3.09 |
| Fractional weighting | 1.83 | 2.35 | 4.55 |
| Tissue separation | 0.50 | 2.03 | 4.76 |
| Backus–Gilbert | 1.61 | 2.32 | 4.74 |
| One view | 1.77 | 1.98 | 4.31 |
| Same view twice | 1.83 | 1.96 | 3.22 |
| Half-slice shift | 1.36 | 1.77 | 3.56 |
| 45° tilt around x | 1.48 | 1.91 | 3.22 |
| −45° tilt around y | 1.53 | 1.81 | 3.06 |
| 90/90 ms | 1.09 | 1.13 | 2.73 |
| 65/115 ms | 0.31 | 1.68 | 3.79 |
| Target only, 90/90 ms | 1.06 | 0.93 | 0.97 |
| Target only, 65/115 ms | 0.25 | 0.69 | 1.38 |

The physical fixed selection reached 75% target containment in 96/96, 96/96 and 32/96 individual position measurements, respectively. The two positions per anatomy are paired. This is a single synthetic region. No earlier bilateral or clinical adequacy decision is revisited.

## Uncertainty and fit boundaries

Local SDs use the independent input noise SD, spatial weight norm and the pseudoinverse of the regional signal Jacobian. FW0 uses first-order propagation through the extrapolation. The interval is the point estimate ±1.96 local SDs. These intervals omit anatomical uncertainty, nonlinearity at bounds and model mismatch. Bias is the median signed estimate minus truth. Bias and SD are percentage points. As above, echo rows report FW0 and other rows FW90. Coverage uses the 96 original-state measurements. No intervals were unavailable. Boundary counts include both interventions.

| Routine method | Bias | Median SD | Truth inside interval | Fits at bounds |
| --- | ---: | ---: | ---: | ---: |
| Fixed 96 mm³ | 0.18 | 1.14 | 78/96 | 0/288 |
| Fractional weighting | 1.56 | 0.64 | 26/96 | 0/288 |
| Tissue separation | 0.85 | 1.07 | 52/96 | 0/288 |
| Backus–Gilbert | 0.83 | 0.74 | 35/96 | 0/288 |
| One view | 1.70 | 0.84 | 33/96 | 0/288 |
| Same view twice | 0.77 | 0.65 | 31/96 | 0/288 |
| Half-slice shift | 1.67 | 0.76 | 37/96 | 0/288 |
| 45° tilt around x | 1.32 | 0.75 | 34/96 | 0/288 |
| −45° tilt around y | 1.21 | 0.75 | 35/96 | 0/288 |
| 90/90 ms | -0.28 | 0.36 | 30/96 | 0/288 |
| 65/115 ms | 1.16 | 0.90 | 56/96 | 54/288 |
| Target only, 90/90 ms | -0.56 | 0.38 | 36/96 | 0/288 |
| Target only, 65/115 ms | 0.26 | 0.94 | 91/96 | 12/288 |

## Matched diagnostics

The [separate diagnostic](../../../scripts/diagnose_regional_signal.py) reused the routine scanner parameters, random draws and original signal state. The second anatomical estimate uses correct geometry parameters while still discretizing and approximating spatial response. “Real” refers to a phase-preserving linear measurement with additive Gaussian noise. It assumes access to a channel that cannot generally be recovered from a magnitude image. “Clean” omits read noise while retaining anatomical heterogeneity and scanner errors. All measurements were available. Differences are specific to this simulator.

| Method | Original magnitude | Corrected geometry, magnitude | Original real | Original clean | Corrected geometry, real | Corrected geometry, clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Backus–Gilbert | 2.32 | 1.63 | 1.96 | 1.74 | 1.78 | 1.66 |
| Fixed 96 mm³ | 1.11 | 1.16 | 1.05 | 0.77 | 1.13 | 0.63 |
| 90/90 ms | 1.13 | 1.04 | 1.12 | 0.96 | 1.00 | 1.00 |
| Fractional weighting | 2.35 | 2.22 | 2.39 | 1.82 | 2.20 | 2.03 |
| Tissue separation | 2.03 | 1.27 | 2.09 | 1.56 | 1.25 | 0.78 |
| 65/115 ms | 1.68 | 1.39 | 1.45 | 1.32 | 1.08 | 0.89 |

The echo results above are FW0 errors. The other rows show FW90. The diagnostic archive includes ordinary paired 95% intervals, counts and individual synthetic measurements. Geometry correction relies on simulator parameters that would be unknown in practice. No part of the follow-up selects a replacement method.

## Prior work

- [Spatial regression for cortical layers](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0212493) and [MR-guided PET correction](https://pmc.ncbi.nlm.nih.gov/articles/PMC3261055/) informed the regional mixture design.
- [Microwave radiometry footprint matching](https://www.mdpi.com/2072-4292/15/20/5047) motivated the constrained Backus–Gilbert estimator.
- [Orthogonal diffusion acquisitions](https://pmc.ncbi.nlm.nih.gov/articles/PMC3448812/) and [super-resolution of diffusion parameters](https://pubmed.ncbi.nlm.nih.gov/25613283/) motivate the acquisition controls. The implementation is a linear regional reconstruction. The [ROVER-dMRI preprint](https://pubmed.ncbi.nlm.nih.gov/42856214/) describes a different, many-view architecture.
- [Combined diffusion and relaxation measurements](https://doi.org/10.1002/hbm.26725) and [signal fraction dependence on relaxation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10100575/) motivated the echo comparison. Their findings cannot establish suitability for the posterior substantia nigra.

## Reproduction

Run from the PIE root using the imaging environment. The simulation itself requires no external data. The study recorded Python 3.12.3, NumPy 2.3.5, SciPy 1.15.3 and nibabel 5.4.2. Use the original plan bytes with LF line endings. Committed study inputs are digest-checked. The diagnostic requires the six original result digests. Other numerical environments may differ at floating-point precision. Use a fresh directory for any new protocol.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=regional-simulation
mkdir -p "$out/release/registration"
cp documentation/research/spatial_signal/{plan,diagnostic}.md "$out/release/registration/"
python -m pytest -q tests/test_regional_signal.py
python scripts/simulate_regional_signal.py "$out" spatial
python scripts/simulate_regional_signal.py "$out" rotation
python scripts/simulate_regional_signal.py "$out" echo
python scripts/diagnose_regional_signal.py "$out"
```

The original and clean-source runs generated eight identical JSON files. A separate calculation from those synthetic records reproduced the main comparisons, confidence intervals and diagnostic counts. See [findings and limitations](README.md).
