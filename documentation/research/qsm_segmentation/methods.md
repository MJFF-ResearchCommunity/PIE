# Study design and reproduction

## Registration and sequence

The records below belong to a separate local study archive on 22 December 2026. The timestamps document local ordering without independent time certification. Each analysis plan precedes its own new measurements. The three later plans address observations from the earlier analyses. They are exploratory and leave the original criteria intact.

| UTC | Archive record | Scope |
| --- | --- | --- |
| 02:25:32 | `926ebce` | [Paired test](plan.md) before generating new training features and predictions |
| 02:32:24 | `2c5b7f1` | Locked 100 Ruijin, three AHEAD and one MuSus-100 prediction sets before scoring |
| 02:34:05 | `0218040` | [Failure analysis](diagnostics.md) after seeing main scores |
| 02:36:28 | `61bcfcd` | [Grid factors](geometry.md) after locating the offset failures |
| 02:39:12 | `7ed4d35` | [Subvoxel integration](integration.md) after observing sensitivity to the slice offset |

The prediction manifest has SHA-256 `dff88a528fa5079759a2c8954e03056c52192b51e7eb7b600b62a151dac1c8cd`. The original plans include input commitments. Matching study archives, versioned inputs and participant permissions are required to reproduce the reported numbers.

## Design

The [segmentation module](../../../pie/imaging/qsm_segmentation.py) uses two histogram gradient boosting models. Prior work on [auto-context for structural segmentation](https://pubmed.ncbi.nlm.nih.gov/23769921/) motivated using the first model's local scores to inform the second. [AGSeg](https://pubmed.ncbi.nlm.nih.gov/39022266/) illustrates QSM-guided basal ganglia segmentation with a different architecture and input pair. The specific two-stage method and operating points here were chosen for this study.

1. Use the [previous study's](../nigral_placement/methods.md) 195 development images. Reproduce all 1,280 sampled rows per person and verify the participant order. Hold out entire participants across five folds. Only predictions from a first stage that omitted the person enter that person's second-stage training rows. Refit the deployed first stage on the entire development set.
2. Add neighborhood, gradient and slice features to the original 17 voxel features, for 30 columns. Sample disjoint foreground, near-background and distant-background strata. The final training matrix has 399,360 rows, including 99,840 positive examples. Weight by inverse sampling fraction and double the foreground cost. Model scores serve as decision and ranking values. No probability calibration is claimed.
3. For matched, registered T1 and QSM images use `segment_registered_qsm`. It checks the expected grid and normalizes each input. `segment_qsm` accepts the normalized 80 × 48 × 16 LAS patches directly. Both require fitted models. The largest 26-connected component above or at 0.5 in each anatomical half gives the segmentation. A missing side stays absent. The expected millimeter grid and a common affine cannot establish successful local registration.
4. `project_qsm` uses the same physical posterior and sampling-volume rules as the previous comparison. It ranks eligible voxels using 75% second-stage score and 25% first-stage score. The mask-only control retains the earlier 75% first-stage and 25% T1 confidence combination on the same candidates. Neither branch uses the reference to adjust position. No previously explored shift is applied.

## Outcomes

[Evaluation functions](../../../pie/imaging/qsm_evidence.py) use the complete manual labels including voxels outside the predicted crop. For the whole-mask comparison, require 100 complete bilateral results, median bilateral Dice ≥0.70, lower 95% bound ≥0.65 and lower bound on paired gain above zero. Separately require per-side median posterior containment ≥75% and center distance ≤2.5 mm. The individual rule requires Dice ≥0.60 and both spatial thresholds on each side.

The planned placement comparison uses each person's minimum across the two sides and two positions. Improvement requires 100 pairs, lower 95% bound of paired improvement above zero, more gains than losses in pass status and a median increase in position sensitivity of at most one percentage point. Position sensitivity is the average across sides of the absolute difference between positions. A separate adequacy target is 90 passes. A favorable posterior interpretation also requires a nonnegative lower bound for the proxy change. The proxy restricts each reference side to points strictly behind its median RAS anterior coordinate. Insufficient volume fails the placement check.

All reported intervals are percentile intervals with 10,000 participant bootstrap draws, seed 20261221 reset per endpoint. Changes are computed within person before taking the median. No statistical inference uses the three AHEAD examples or the group atlas. The exploratory grid analysis averages the four worst-side outcomes at each level of a factor within each participant before differencing. All eight choices were locked before scoring, including exact agreement with the two original grids. A subsequent sensitivity check used the same discrete manual labels, counted out-of-field points as misses and changed only the integration density.

## Materials and scope

- Wang, Xiao, Liu and colleagues' [Ruijin PDCADxFoundation challenge](https://doi.org/10.5281/zenodo.15094607) provided the training and reused evaluation partitions. Manual codes 12 and 11 represent left and right. The stored three-contrast model serves as a descriptive comparison only.
- Anneke Alkemade, Martijn J. Mulder, Anne Trutti and Birte Forstmann, [AHEAD manual delineations, version 2](https://doi.org/10.21942/uva.14216504.v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the earlier resampled structural scans and measured derived overlap under sform, qform and index mapping. Success required all three views. They represent the same three people.
- Chenyu He, Xiaojun Guan, Weimin Zhang, Jun Li, Chunlei Liu, Hongjiang Wei, Xiaojun Xu and Yuyao Zhang, [MuSus-100](https://doi.org/10.1007/s00429-022-02547-1). The [atlas release](https://github.com/SMILE-Lab-ShanghaiTech/MuSus-100_Atlas/tree/e564cdb9a61df41ee08086d77c1049588eaa8b6d) excludes commercial or business use. This research comparison combines atlas labels 162 and 164 on the left and 161 and 163 on the right. It uses a single labeled template. No images, labels or fitted models are redistributed.
- CIT168 lacked matching QSM for this comparison. No PSP or Eve references contributed to model development or scoring. New external data require separate eligibility, rights, reference definitions and study plans.

## Running the study

Use the original study inputs with `ruijin` pointing to the reference study, `student` to the T1 transfer study, `alignment` to the independent AHEAD study, and `previous` to the preceding nigral placement study. Set `out` to a fresh study directory. The drivers check study-specific digests and require the matching inputs. The academic research flag acknowledges the scope of the atlas use and grants no access rights. Run from the PIE root with the imaging dependencies installed. The validated environment used Python 3.12.3, NumPy 2.3.5, SciPy 1.15.3, scikit-learn 1.8.0 and nibabel 5.4.2.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out/release/registration"
cp documentation/research/qsm_segmentation/{plan,diagnostics,geometry,integration}.md "$out/release/registration/"
python scripts/prepare_qsm_segmentation.py "$out" "$ruijin" "$student" "$previous"
python scripts/predict_qsm_segmentation.py "$out" "$ruijin" "$student" "$alignment" "$previous" --academic-research
python scripts/validate_qsm_segmentation.py "$out" "$ruijin" "$alignment" "$previous" --academic-research
python scripts/diagnose_qsm_segmentation.py "$out" "$alignment" "$previous" --academic-research
python scripts/validate_qsm_geometry.py "$out" "$ruijin" "$previous"
python scripts/validate_qsm_integration.py "$out" "$ruijin"
python -m pytest -q tests/test_qsm_segmentation.py
```

The geometry run refits the models from stored training examples, reproduces the original anatomical masks and verifies the original choices. Its `--replay` option scores the saved eight-position decisions. A clean source replay reproduced all 13 outcome and record digests. Separate calculations checked the source files, input hashes, frozen decisions, pass counts and paired intervals. Replaying the analysis does not repeat raw MRI preparation or the original registrations.

See [results and interpretation](README.md).
