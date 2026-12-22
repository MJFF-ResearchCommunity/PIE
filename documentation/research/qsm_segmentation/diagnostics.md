# Descriptive assessment of the remaining failures

22 December 2026 UTC, after seeing all primary scores. Whole-nigra Dice improved but 12 posterior selections still failed at 2 mm and MuSus placement worsened. Lock before computing the following additional diagnostics. This is an exploratory analysis of frozen predictions and has no effect on the decisions, method or cutoffs.

1. Count native cases failing each existing criterion on either side. Cross-tabulate native success and 2 mm placement. On 2 and 2.5 mm grids report cases failing only the centered grid, only the offset grid or both. Count how many failures could have passed with reference-optimal ranking in the new candidate set. Describe the transitions between mask replacement alone and the full method.
2. For each external image, side and header convention use the fixed transform to map anatomical predictions onto the complete native manual grid. Compute physical distance between predicted and manual centroids, signed difference in RAS anterior coordinate (predicted minus manual), predicted/manual voxel count ratio and Dice. As a diagnostic only, subtract the difference between predicted and manual centroids rounded to the nearest reference-grid step on each axis independently for each side. Recount Dice, retaining the full original point counts even if translated points fall outside the field. No searching or optimization. This counterfactual uses manual truth, is never a predictor and cannot demonstrate feasibility of recovering such a shift from an image. Return only aggregate metrics on the atlas and minima, medians and maxima across Amsterdam sides and views. Do not apply any shift to choices or change any original result. Agreement of the recalculated unshifted Dice with the first analysis is required.
dff88a528fa5079759a2c8954e03056c52192b51e7eb7b600b62a151dac1c8cd  frozen.json
8b3055a2622894adb531ce4050281389da3152cd80acec7c88a67d5a8aae1133  native.json
a3063cac0938f25e42959a83780804d1759b1c3db7088ef3e273aafd5301ea3d  native_records.json
9323a7f73758adfe8504dba8313d3c49f5706d4f0f22304a093d7b066d378479  sampling.json
6caf518bcd7a2ef9854602f1716373e83ad92a30d164e403317a571582d1ed19  sampling_records.json
618b77dc7d818b525891ebb3be2e03054c0f6a5562c71e9b246be1f541ef266f  ahead.json
4876582f24c90fa7d5aceb561934004d09f965459891587280f58af5a013d03b  ahead_records.json
6d2ade44f1eee5df826a0bf1eb35115b2c2adbcead6fd5920cd7266dee58e24f  musus.json
812c46ab0a21cded137ade2db6802d3713aa24013b55713e4a067e64b237236a  musus_records.json
