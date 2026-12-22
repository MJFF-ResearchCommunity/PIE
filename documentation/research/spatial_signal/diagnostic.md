# Exploratory attribution of regional estimation errors

22 December 2026 UTC. Registered after the primary experiments, before the crossed comparisons below. All primary decisions remain fixed. The routine tissue separation recovered interventions better than fixed selection, yet had higher absolute fraction error. Variable echo estimation reached a parameter boundary in 54 of 288 routine measurements. This follow-up investigates simulated mechanisms only.

Reuse the 48 routine anatomies and both positions with exactly the same scanner geometry, 0.45 mm blur, fixed 0.35 mm model blur, movement, distortion, spatial heterogeneity, and noise draws. Cross estimated anatomy (routine displacement and radius perturbation versus removing both using generating geometry parameters only) with readout (noise free, real channel with additive Gaussian noise, or the original magnitude measurement with both noisy channels). Accurate geometry is a diagnostic upper-information control. Retain the estimated sampling operator in every comparison. Never use true voxel fractions for the inverse. Real-channel data assume ideal phase information and cannot be recovered from magnitude images alone. These alternatives are counterfactual controls, not corrective processing.

Use the original, unchanged signal state. Assess fixed selection, fractional weights, tissue separation and Backus–Gilbert at TE 90 ms. Compare fixed versus variable echoes for the tissue separation arm. Exclude the rotation experiment and ideal target-only arm here. For every routine magnitude measurement with the original geometry estimate, require agreement within 1e−8 with its original fitted fractions and signal error, and the same acceptance status. Retain failures with the original 100-point loss rule. No changes to region, fitting, regularization or thresholds.

Report the median within-anatomy two-position absolute errors (90 ms for spatial, TE zero for echo), number of rejected and boundary fits and paired reductions with ordinary 95% intervals using the original bootstrap recipe. For each method compare original magnitude to improved geometry with the same noise, original magnitude to the real channel with the same anatomy and real channel to noise free with the same anatomy. Differences need not add. Attribute no effect to an isolated physical cause outside this model. No new pass decision. Also tabulate the bound reached by each routine multiple-echo fit in the original three signal states using the solver's rate coordinates.

7dc2f3b24de4ffdeabfba8335db6fa4b82d43afd112eb4ed8cc816da955b910b  spatial.json
fad54729e553e2f06a1c7789ed7701271fb113d8b987f213ffdccdad0fbb9f2f  spatial_records.json
3407bc17fbf2b606262ea12537c53e2136e7b1596e663c48e52293627890237f  rotation.json
6dcb5606b74e1c35c10958d60495a75f46306e6876606df0b5e4fd6793de6c99  rotation_records.json
962abdf7fff41ecebc942b6a5db6e7297dd4aaa1b91eeec917a8c788c62fd1cc  echo.json
d2aa2d2afcb51fb1598ebae6641bf9f33b78984ada44a3da90dea526a3539cca  echo_records.json
