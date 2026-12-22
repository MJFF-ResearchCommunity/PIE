# Prospective simulation protocol for recovering a regional diffusion signal

22 December 2026 UTC. Local registration before implementation, simulation or scoring. The earlier QSM geometry results and literature review informed this design. This is an engineering screen using synthetic observations only. No comparison here can certify human accuracy, establish a biological volume fraction or replace clinical repeat scans. No tuning on this panel. Run the spatial analysis first, then the two acquisition comparisons. Preserve all methods regardless of the earlier outcomes.

## Inputs and experimental units

Use 48 independent generated anatomies, indexed 0 through 47. Use NumPy default_rng with streams derived from seed 2026122201 and case index, separating anatomy, acquisitions and noise. No training. Cross each anatomy with all three conditions and two initial sampling positions (random subvoxel phase followed by a half-slice shift, independent read noise). Reuse the anatomy and contrasts across conditions. Positions, acquisitions and signal changes are paired observations within an anatomy. Do not count them as extra people.

Simulate a single posterior region, a curved, oblique ellipsoid with semiaxes drawn uniformly from 4.6–5.4, 3.2–3.8 and 2.25–2.75 mm. Split at the local long-axis midpoint for heterogeneous signal. Include an adjacent tract, other tissue and a fluid-rich neighbor. Generate observations from continuous geometry with at least 256 deterministic low-discrepancy points per voxel, a rectangular slice and Gaussian blur. Fit on a separate 1 mm lattice using 4³ integration and trilinear interpolation. Never supply true mixture coefficients, noise realizations, tissue responses, true decay constants or held-out measurements to the estimators. Use geometry alone for spatial weighting.

Each stack has 7 × 7 × 5 local voxels. Use 6 unweighted references and 32 common physical directions at each of 500 and 1,500 s/mm². Gradients are fixed in object space, independent of slice orientation. Generate six tensor elements and a fast isotropic component at 0.003 mm²/s. At 90 ms the target mean unweighted amplitude is one. Draw its free-water signal fraction uniformly from 0.08–0.30. Tissue T2 is 55–95 ms and water T2 is 300–1,100 ms. Simulate independent complex Gaussian noise and retain magnitude. Report signal error against the noise-free volume-weighted target curve. The two target halves have equal volume. Test unchanged anatomy, a target fraction change of +0.05 and independently a +0.10 change in adjacent nonfluid tissue fractions. Pair noise for controlled changes to isolate response. This is different from a noisy longitudinal pair.

| Condition | Noise SD per quadrature | Anatomical displacement magnitude | Actual Gaussian SD | Model SD |
| --- | ---: | ---: | ---: | ---: |
| Favorable | 0.012 | 0 | 0.35 mm | 0.35 mm |
| Routine simulation, primary | 0.035 | 0.5 mm | 0.45 mm | 0.35 mm |
| Stress | 0.065 | 1 mm | 0.70 mm | 0.35 mm |

These are assumed test settings. In the latter two conditions perturb estimated radii by up to 4% and 9%, add residual stack displacement and a smooth spatial warp up to 0.20 and 0.55 mm each, and introduce regional heterogeneity. Vary target diffusivity in opposite directions by 6% and 15% across the two halves. Use separate, frozen render and analysis functions. Log exact parameterization and seeds with source before running. Test small limiting cases separately.

## Spatial methods

Use a single 2 mm isotropic stack at TE 90 ms. Compare the following on identical observations.

1. A single-region implementation of PIE's fixed-volume occupancy ranking, at least half occupancy, 96 mm³, 12 voxels or fail. Use 4³ estimated subpoints for eligibility and distance for ties. This is the occupancy control without a trained QSM score.
2. Average using normalized positive estimated target fractions across the neighborhood.
3. Tissue-signal separation by ordinary least squares over the four estimated region fractions for every encoding. Reject rank loss, condition number above 50 or target noise gain above one. Signed coefficients are allowed.
4. Backus–Gilbert footprint matching. Fit nonnegative unit-sum weights to the normalized estimated regional footprint with squared Euclidean error plus 0.012 times squared weight norm. Average over target translations ±0.4 mm on each axis. Estimate leakage into other regions, cancellation, effective sample size and noise sensitivity. Use no manual truth in selection.

Use a common regional two-compartment tensor fit after extraction, analytic signal derivatives and physical checks. Compare each of 3 and 4 to both 1 and 2. Report why any method fails. Report same-side 75% geometric coverage descriptively only for the physical fixed selection. The earlier bilateral 90/100 placement gate cannot apply to a single simulated side or to signed weights.

## Acquisition methods

Rotational super-resolution uses two 2 × 2 × 3 mm acquisitions, 70 frames each at TE 90 ms. Compare a true repeat at the same geometry, a half-slice translated second acquisition, a second stack tilted +45° about x (primary), and −45° about y (sensitivity). Match number of observations, gradient encodings and noise. A 1 mm latent field is reconstructed with a constant unpenalized and ridge penalty 0.012 on deviations. Compute the exact regional functional of that reconstruction in dual form. Validate against explicit reconstruction on a small test. Include the first view alone and a digital resampling control using the first data and operator only. Check whether digital resampling adds independent rows. A source-space estimate using the original rows and accounting for redundancy must remain unchanged. The primary contrast is x tilt versus same-orientation repeat. No claim of perfect resolution or matched scanner overhead.

Diffusion-relaxometry uses two 2 mm stacks at the same geometry and 70 encodings each. Compare TE 90/90 ms with TE 65/115 ms. Equal frame counts, no assumption of equal echo-dependent signal or identical hardware constraints. Hold spatial separation fixed to method 3 regardless of its result. Jointly fit tissue and water decay with the diffusion parameters for the two echoes. For fixed TE report the direct fraction at 90 ms and extrapolate to zero using nominal T2 values 75/700 ms. For multiple echoes use the fitted T2 values (allowed 30–160 and 180–3000 ms). Compare both to the true TE-zero signal fraction as the primary echo endpoint. Report 90 ms recovery separately. Include an ideal target-only pair with independent noise of SD divided by √12 as a diagnostic of signal modeling without anatomical contamination. Record boundary fits and distinguish the TE-zero signal fraction from a physical volume fraction.

## Frozen evaluation

For each position use percentage points for absolute fraction error and percent of unit target baseline for signal RMSE across all 70 frames at 90 ms. For the two-echo fit use its predicted 90 ms curve and compare fixed-TE and variable-TE model predictions symmetrically. Average the two errors within each anatomy. Charge a failed required estimate 100 points for the relevant loss and retain all 48 anatomies. Report complete-pair errors separately. Treat nonfinite, nonpositive regional input, failed optimizer, rank-deficient signal Jacobian, nonpositive tissue eigenvalues or implausible tissue diffusivity above 0.003 mm²/s as failed fraction fits. Keep physically allowed boundary solutions and report them. No substitution.

Main comparison statistic is the median paired loss reduction in the routine condition. Use a percentile bootstrap over anatomies, 10,000 draws, resetting seed 2026122202 per endpoint. Report ordinary two-sided 95% intervals. For the four primary decisions also require a positive lower 0.625th percentile (two-sided 98.75% intervals, Bonferroni for four candidate families). All required conditions within a family must hold. These intervals quantify variation over the simulated population only.

- For each spatial candidate require a positive adjusted lower bound on both signal and 90 ms fraction improvement against each control. For x tilt require both against repeated geometry. For variable echo require adjusted evidence for TE-zero fraction improvement against fixed echo and a median increase in 90 ms absolute fraction error no larger than 0.5 points.
- For each candidate also require all three signal states and both positions to yield valid estimates in at least 46 of 48 routine anatomies. Require median absolute within-anatomy change across positions ≤3 points, median absolute response error to a true five-point increase ≤1.5 points and median absolute response to the neighbor-only change ≤1 point, all at 90 ms. Use mean absolute response errors across positions, and penalize unavailable pairs as above.
- Report signed bias, uncertainty coverage of approximate local 95% intervals from independent-noise propagation, median predicted SD and counts of unavailable intervals. Intervals address measurement noise only. Coverage, alternate tilt, translation, other conditions and ideal signals are descriptive. Do not use a secondary finding to rescue a failed primary decision.

## Provenance

Base revision 4ec19553559bf13e4eae2b06f9dbc5f28f40492a with the preceding study's verified cumulative patch, SHA-256 ebc142101a507d014a1b360d0314bd6269f7e6a05a89b4dda037438389dae4b5. No raw images, prior fitted models or subject-level measurements are used.
