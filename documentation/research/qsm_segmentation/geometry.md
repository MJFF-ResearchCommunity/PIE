# Exploratory grid geometry sensitivity analysis

22 December 2026 UTC. Registered after the main analysis and the failure counts showing that eleven failures occurred only at the combined second position at 2 mm. No geometry-specific follow-up results yet. This test is descriptive and cannot replace the original endpoints. All 100 Ruijin cases are required.

Use the locked two-stage model with the original development samples. Refit deterministically. Reproduce every saved new anatomical mask, both existing 2 mm grids and both sets of QSM-selected voxels exactly. Keep the same physical center, shape, rank, 12 voxels per side, 64-point candidate rule and 125-point same-side manual scoring. Only change the simulated grid geometry. Cross 0° or 10° rotation about the superior axis, centered or +0.5 voxels in both in-plane axes together and centered or +0.5 voxels along the slice axis. Express offsets in each rotated grid's own axes. Save all eight selections before opening any additional reference values. Verify exact recovery of the original two results.

Report bilateral passes at 75%, coverage and median worst-side containment per cell, plus people passing all eight. Insufficient selections fail. For each person compare the mean of the four worst-side values with each factor enabled versus disabled. Report median paired differences and percentile 95% intervals with the previous 10,000 draws and seed 20261221. Report analogous differences in average bilateral pass rates in percentage points. Show position-by-position counts, including the most demanding combinations, without selecting a new grid or optimizing any method. Treat the two in-plane offsets as a joint factor. The 2 mm slice samples share spacing with the original model grid. No real repeated acquisition or scanner effect is inferred.
dff88a528fa5079759a2c8954e03056c52192b51e7eb7b600b62a151dac1c8cd  frozen.json
ce3a0f122a2337dd232042d1809ff65926966eaa93d28a1044cf035a15f7b85a  development.json
6caf518bcd7a2ef9854602f1716373e83ad92a30d164e403317a571582d1ed19  sampling_records.json
d0a1f4ba01d46e6af0747d2a88f9b802e2406ef902928f35ccfedd07b7fd4058  diagnostics.json
