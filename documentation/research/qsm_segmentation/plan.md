# Prospective local protocol for two-contrast nigral segmentation

22 December 2026 UTC. Freeze before generating training features, new masks or outcomes. Reused method-development panels only. The previous T1, three-contrast and QSM ranking results, including the 79 of 100 at 2 mm, known candidate ceilings, three Amsterdam examples and MuSus failure are known. The new method must require only matched QSM and T1 MRI at inference. No neuromelanin contrast, subject labels, diagnosis, diffusion values, displacement correction or manual adjustments. Do not change any defaults. No post hoc model selection.

## Frozen development method

Retain the same 195 deduplicated Ruijin training records and the saved 1,280 samples per record, in original order. Verify the previous SHA-256 locks and development IDs. Exclude the 100 validation people throughout model fitting. Use PIE's T1 and QSM intensity normalization, 80 × 48 × 16 LAS crop and the existing voxel ranker. Fit five versions of that ranker on four folds each, holding out one fold by zero-based case index modulo five. Generate each training case's first-stage field only with the model that omitted that case. Fit the deployed first stage on all 195 as before. Do not use T1 segmentation outputs to train the second stage.

Add local context to PIE's 17 intensity, gradient and position features. Include the first-stage field itself and Gaussian means at 0.75, 1.5 and 3 mm, each with the residual and physical gradient magnitude. Include Gaussian means at 1 and 2 mm within each axial slice and average of the two adjacent slices of the 1 mm in-plane mean, with zero outside. Sample without replacement up to 512 foreground voxels, 1,024 remaining voxels within 3 mm and 512 more distant voxels per case. Weight each stratum by its size divided by sampled count, double foreground weight then normalize all weights to mean one. Fit one histogram gradient boosting binary classifier, 120 iterations, 23 leaves, rate 0.075, L2 penalty 1, no early stopping. Seed sampling and new classifier with 20261222, keep earlier first-stage seed. Threshold second-stage scores at 0.5, retaining the largest 26-connected region per anatomical half. Components may extend beyond the previous mask. Never fill a missing side with another method.

## Paired segmentation test

Freeze all predictions and sampling decisions before reading new evaluation label values. Primary endpoint is the participant mean of left and right whole-mask Dice versus the full original manual masks, including voxels outside the crop. Compare with the previous T1 mask used for QSM ranking. Improvement requires all 100 predictions bilateral, median Dice ≥0.70 with lower 95% limit ≥0.65 and a strictly positive lower limit on the median paired gain. Separately preserve the historical spatial checks for each side (median posterior containment in the whole reference ≥75% and median centroid distance ≤2.5 mm). Count individual passes requiring each side Dice ≥0.60, distance ≤2.5 mm and native posterior containment ≥75%. Retain absent sides as Dice and containment zero, failed checks and missing distances. Describe absolute volume errors. Include the original frozen three-contrast predictions as a descriptive comparator on Ruijin only.

## Fixed-volume placement

The decision on placement follows the segmentation comparison. Compare new versus prior **unshifted QSM-assisted** choices at 2 mm. Regenerate posterior candidates from each new mask on the original saved grids, strictly behind the median physical anterior coordinate of that side, ≥32 of 64 subpoints. Rank by the unchanged 0.65 mm smoothed integration rule using 75% new segmentation score and 25% original voxel QSM rank. Also isolate the effect of changing only the mask by keeping exactly the earlier ranking field (75% original QSM rank and 25% frozen T1 confidence). Keep this comparator descriptive. No changes to projection or grid to rescue failures.

Require ceil(96 mm³ / voxel volume) on each side and ≥75% same-side whole-manual containment at both centered and 10° rotated half-voxel-offset positions. Score using the same 125 points per selected voxel. Missing and undersized samples fail. For each person take the least containment over sides and positions. Require 100 paired results, positive lower 95% bound for the median paired change, more newly passing than newly failing people, and median paired increase in sensitivity to position ≤1 percentage point. Sensitivity is mean over sides of absolute difference across positions. Report adequacy ≥90/100 separately. Check the geometric posterior proxy strictly behind the median native RAS anterior coordinate per reference side. Require lower paired bound ≥0 on that proxy for a favorable posterior interpretation. This is not expert posterior delineation.

Secondary analyses repeat at 2.5 mm. Compute the same reference-only ceiling on new candidates and recovery of the previously impossible cases. Never feed a reference-derived selection into the model. Use 10,000 percentile bootstrap draws over people with seed 20261221 reset per endpoint, including paired changes. Report incomplete comparisons. Use no inference on atlas examples.

## Transfer

Apply the identical model and frozen T1 transforms to all three AHEAD cases and one MuSus-100 atlas. Preserve strict header failures and score all three Amsterdam conventions as sensitivity checks, requiring success under all. Use prior MuSus whole-nigra code unions. Measure lowest whole and proxy containment and pass counts on both grids. Describe whole segmentation overlap against native labels by nearest-neighbor projection of model predictions into the reference frame with the full manual denominator. No local realignment. No CIT168 without matching QSM. No independently acquired PSP or Eve analysis until rights, data definition, model digest and a separate prospective plan are in place. Do not infer free-water reliability or clinical accuracy.

## SHA-256 input commitments
4452f83716649b12e12c4e5743427f6e3f6811959cc4817e57f46bb86adc52b8  student.pt
3c107834db88601f21fea534c1a93fcda8f7942fbeea9266f8b2d8aabfdececf  student-predictions.npz
f617e5ab33d72de66457289da8ad768ed17610f8ff6bc36b2686d832fcdc129e  train.zip
1cb1b86730883ef20648ca3463816b3b3a56c3beddac72eb006f349eed2415ea  val.zip
0b9c3675b2500353421a1a1b76965682e2e3b69f4cfa5888b4e1c1669d10bc7c  ahead_predictions.json
779f070e644749a6e7d4799c4d73db3ee68565557da7d155753b317b097a1f80  headers_records.json
2c933df1c0da56913b331ddb973186fb3dfaaf862856a0fc9cb5e68085700e05  predictions.npz
d3e2c8657b2d9f1f55a945cbbd56bbad21345c842d73576d597f43c32f486775  net.pt
10fd2f5bb8b35d9416b31bce9ce08bd0a61da8c7baa6cd3ed68b311d6bc90691  training.json
fa2bbeb6bfe113b7a95ce935abb207debd5fa3b8695a15014f4cf9e6e16c6a7c  choices.json
282626463621151ee5ddca7f4a25154669ec4c1d145a7e907296903fae143593  ahead_choices.json
6da05b65b331b80ac7af455e68a03fd492cf8dad7ec577dd0a65e241a936b4d7  musus_selection.json
7025e93988158fc7eb388cdf42c29e62efb3e32ec85cce4e383347d358f305b4  limits_ruijin_records.json
3471259c6f9c92763ece7ea380574d488c4506f6333a0cfe5aca5431c83a8b51  limits_ahead_records.json
52f9eb133f28d0a28979b612107f993c65ea3feaf87ee3cfd906f9e838fecc1c  limits_musus_records.json
2e0a867c3d9b2dc400238ff869c91a1c484c576c8b0681a141b21a7b7c73e709  posterior_records.json
1dd1aa6b70e8f202722e3e028259e013502d6e561dcb9963330e4efe10884d45  ruijin_records.json
aa7b2e073f2e5892f35fbeddf5ec0c8e7ab13f86b99009eb1a880fb63c2d9b35  ahead_records.json
47981e6a716ca953f851c3666c40ffd66f23e313c9c7ef2262bc8236bda99296  musus.json
