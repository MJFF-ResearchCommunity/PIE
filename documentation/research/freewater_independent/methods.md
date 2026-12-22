# Protocols, measurements and reproduction

## What was fixed before measurement

Four local Git protocols on 21 December 2026 specify the participants, templates, exclusions, anatomical rules, fitting, comparisons and decisions. Times are UTC from the local log. They have no external time certification. Previous study results and release metadata were known. The new images and outcomes were unseen when their respective plans were recorded. The [earlier failure analysis](../freewater_mechanisms/README.md) motivated the two-mask rule. No thresholds or model weights were learned from these tests.

| Protocol | UTC | Local record | SHA-256 of protocol text |
| --- | --- | --- | --- |
| Eligibility, later visits and anatomical recovery | 21:04:46 | `1578092` | `5b935bdb24f1b6035444a34f6652fe8ac6c822bb5f4761198bf0699e4570ac3b` |
| External reference challenge | 21:07:50 | `c04d3c7` | `83c9711179001029f0e79d0411688d8ea4f8b69410d2dd9677ede1b284ea29d7` |
| Hormone Health Study (HHS) | 21:10:39 | `3b69f06` | `0e16103ccd444f8a94af09f657cf6493e83ec2b60b532b34b769c3b7bceb9fc9` |
| AHEAD individual anatomy | 21:26:08 | `2fda665` | `007ea902e3907c4061d6a7a219b180b7f13944f3464765c4d9a82953563a01c1` |

AHEAD was identified in a separate release after the first three registrations. Its protocol followed the later-visit analysis and preceded the first AHEAD archive download. An input-format note at 21:28:36 UTC (`45a14fe`) specified the exact T1 and mask suffixes after inspecting the first archive's filename list. No individual image or label values informed this decision.

The independent acquisition target requires two visits or documented repositioning, verified original gradients, at least 32 distinct axes at each of 500 and 1,500 ±50 s/mm², full tensor rank, at least two true b0 measurements and a linked reverse acquisition with consistent readout. Six b0 measurements spanning at least half the acquisition are preferred. Antipodal axes within 0.5° count together. No summing directions across sequences. Independent posterior accuracy requires individually drawn, blinded bilateral posterior labels on matched images. A whole-nigra label measures containment only. See the [source assessment](sources.md) for exclusions.

## Common processing

Use the frozen [T1 model](../nigral_transfer/README.md) and its original registration method. T1, the structural scan, supplies the proposed locations. Each diffusion visit has a separate rigid map from its b0 reference to T1. Preserve every proposed posterior voxel and each motion-rotated gradient. Use rigid correction only in these two cohorts. This leaves residual susceptibility distortion, eddy currents, within-volume motion and possible interpolation effects.

Compare two decisions at identical locations. The original decision requires at least 95% of the whole sample within PIE's median/Otsu b0 brain mask. The alternative requires at least 95% coverage by **each** of two masks, FSL BET on b0 at 0.30 and robust BET on T1 at 0.50 mapped to b0. Every b0, 500 and 1,500 observation in the proposed region must also be finite and positive. Keep whole-region and side-specific fractions. A gain is a visit accepted only by the two-mask rule. A loss is the converse. Neither rule moves a voxel. An accepted sample can still miss the nigra.

## Independent repeated signals

Use all 22 HHS participants and the first two numbered visits per person, with each visit's own T1 and linear diffusion runs 1 and 3. No substitution of visit 3. Require unique images, matched shape, physical orientation, voxel dimensions, echo and repetition times, phase direction and readout time. The physical resampler respects origin offsets. Verify gradient counts, units and directions. Set any finite, arbitrary vector on a true b0 to zero and count the change. Exclude b100 and all spherical acquisitions. Align each retained diffusion frame directly to the single measured b0 and rotate its vector once.

Full technical feasibility requires 44/44 visits supported without a loss and at least 96 mm³ on each side on both visits for all 22 people. Volume is voxel count times the absolute determinant of the spatial affine. Keep an undersized sample in the coverage and signal comparisons. Record every technical failure in the planned denominator. At dual-supported visits compute each voxel's 500/b0, 1,500/b0 and 1,500/500 using shell means. Take the median for each side and weight sides equally. Summarize absolute between-visit differences times 100 across complete people. These are descriptive percentage points of signal ratios. Series scaling, physiology and positioning can affect them. No free-water fitting, cross-run calibration or pass criterion for signal differences.

## New visits in known participants

Use the earliest two distinct numerically ordered Between sessions with the b1500 protocol for each of seven original ds006072 participants. Check image and gradient hashes of repeated filenames, session metadata and overlap with previous baseline images. Omit acute, baseline, post-study and replication records from the new panel. Reuse the first-session rec-NDNORM run 1 T1 per person. If absent, use anatomical1 run 01. Run a separate descriptive check of two baseline scans whose T1 had previously been unlinked. Preserve the previous report.

Each scan has seven b0s, 15 directions at 500, 60 at 1,500 and 15 at 1,000. Skip six 250 frames while preserving acquisition indices. The available opposite-encoding sidecars lack the required linkage and matching reconstruction. Use the [calibrated log tensor](../freewater_tensor/README.md) with shape strength 0.5, eroded whole-brain references and the original b0 timing. Withhold the full 1,000 shell from fitting and eligibility. For a measurable bilateral mean require ≥3 and ≥80% valid fits per side. Average the two side means equally. For withheld prediction use root mean square error across withheld directions divided by voxel mean b0, then the visit median among valid voxels, the mean of both visits and finally the median over complete people. This tests signal prediction at another shell.

Technical success requires at least four gains, zero losses and 14/14 supported. Agreement requires all seven pairs, median absolute difference ≤3 percentage points and upper 95% limit ≤5. Improvement additionally requires the upper limit on paired change in absolute error to be below zero. Compute change on people complete under both rules. Because the rule changes eligibility only, estimates at common visits should be identical. Report agreement separately from eligibility. Intervening exposures and true biological changes may contribute to differences. A shared structural scan can increase apparent agreement.

For both repeat studies bootstrap people with replacement, 10,000 draws, resetting NumPy's default generator to seed 20261221 for each endpoint. Report the median over complete pairs and percentile limits at 2.5% and 97.5% when at least two people are available. Intervals are descriptive and can be unstable in small samples. Missing pairs block full success.

## Individual anatomical test

Use all three [Alkemade et al. examples](https://doi.org/10.21942/uva.14216504.v2) from AHEAD in numerical order. The manual reference for this structure was delineated on quantitative susceptibility maps. This study supplies a brain-extracted T1-weighted image from the same 7 T acquisition. Use that image at native resolution without smoothing or rescaling the grid. Standard T1 intensity normalization and frozen alignment apply. Do not use the susceptibility image for model inference. Use only the known archive members and verify the archive digests.

Freeze all three automated selections and any registration failures before reading the manual values. Require matching physical grids within 0.0001 mm, one positive binary foreground value per side, no overlap and correct physical left/right order. Retain the native masks without interpolation. Use the virtual grids and criteria below. The primary test is the full sample at 2 mm. The two smaller selection rules at 2 mm and all three rules at 2.5 mm are secondary. Require success on every person. Keep anatomical input, alignment, missing-side and reference failures in the three-person denominator. Report undefined measurements separately. The three cases illustrate methods in a release with manual annotations and do not support population intervals.

### Header discrepancy and subsequent sensitivity

The initial comparison reported a grid failure before manual foreground values were read. The three T1 predictions had already been saved, with selection manifest SHA-256 `0b9c3675b2500353421a1a1b76965682e2e3b69f4cfa5888b4e1c1669d10bc7c`. After inspecting only the headers, we registered the conditional comparison at 21:56:44 UTC (`7b153f8`, protocol SHA-256 `a2919d5ce045265e2dd07fffc6cfb7f4a46098375450411caf9cccdd151ad67b`). Keep the strict result unchanged. The analysis is secondary because the observed geometry informed the choice of interpretations.

Require a common 3D shape, physical millimeters, scanner codes on both NIfTI mappings, and consistent orientation and handedness. T1 and the susceptibility contrast must agree in sform. Both manual sides must agree in each header type. Check all eight voxel-center corners. Each mapping must displace every corner by at most 1 mm from the T1 sform. For the unchanged masks use (1) manual sform in the scanner frame, (2) manual qform in that frame and (3) direct index correspondence to T1. The third case is a sensitivity assumption motivated by a shared acquisition. The source does not resolve which mapping best describes the drawing. Never optimize the alignment using the reference or score. Recompute same-side containment, physical volume and center distance. Count an individual as robustly passing only if both sides at both positions pass in all three interpretations. No change to the three-person criterion.

## Template challenge and common scoring

Use the two 0.5 mm ICBM2009b T1 templates and matching labels from Xiao and colleagues. Verify source checksums, read compression by file signature and preserve native physical coordinates. Apply Gaussian smoothing at 0.5 voxel SD to T1 and sample every second voxel from the original origin. Require the original rigid alignment with central correlation ≥0.40. Save and hash both predictions before importing either set of hand-drawn labels. Check integer annotations, physical side order and agreement of the original T1 and annotation grids. Keep the drawings at their native resolution. Use code 3 on the left and 4 on the right.

Test 2.0 and 2.5 mm isotropic virtual grids, each unshifted and also rotated 10° around the superior axis with half-voxel offsets. Compare the full posterior sample, fixed 96 mm³ selection and same-volume core that accounts for 1 mm spatial uncertainty. Round required voxel counts up. Integrate 125 regularly spaced points per selected voxel in physical space. Count only membership in the manual nigra on the corresponding side. Points outside the reference count against containment. A rule passes at a resolution on a template only if both sides at both positions have ≥96 mm³ and ≥75% containment. Absent sides and failed registrations fail. Report side-specific whole-structure center distances as context. The two templates share a source population, so there is no participant-level interval.

## Corrections and provenance

- **Split gradient checks.** The first HHS run rejected 44/44 at protocol validation. The high series intentionally lacks a b0, and the code required one in each file. The initial stop occurred before access to signal endpoints. At 21:27:35 UTC (`f1cbee0`), during the first run, a correction was logged. The corrected code requires matching frame counts in each series, checks the full original gradient tables jointly, including b100, and checks the selected and rotated vectors again. It still requires exactly one measured b0 in the low series and zero in the high series. All 20 then-current focused tests passed before repeating the full panel. The archive retains the first attempt. It is excluded from biological interpretation.
- **One-sided diagnostics.** The initial template analysis left both proportions unavailable for a position missing one side. At 21:33:54 UTC (`5bd642b`), after reviewing the templates and before the AHEAD measurements, we documented a reporting correction. It reports the available side, leaves the missing side and worst bilateral containment undefined and retains the failed decision. The archived comparison checks all originally defined values and the four added entries.
- **Acquisition screen.** The extended screen was an additional search for eligible data. It did not alter the registered analyses. File hashes, input checks, version history and the original and corrected reports are retained with the research record. No raw images or individual outcomes are needed to read the aggregate results.

## Reproduction

Run from the PIE root with the imaging environment, FSL BET and its dependencies. Set `FSLDIR` and use single-threaded numerical libraries. Use a new private `OUT` directory. `MODEL` is the verified student directory, `BASELINES` the [baseline acquisition study](../freewater_reference_design/README.md) directory and `STRUCTURAL` the [linked baseline study](../freewater_sources/README.md) directory. HHS, individual anatomy and template evaluation can run without the two baseline directories. The b-value audit can run independently. The scripts require the recorded source listings. Stop and review changed releases.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT"
python scripts/verify_split_dwi.py "$OUT"
python scripts/verify_split_dwi.py "$OUT" --extended
python scripts/prepare_later_dwi.py "$OUT" "$BASELINES" "$STRUCTURAL"
python scripts/validate_later_dwi.py "$OUT" "$BASELINES" "$STRUCTURAL" "$MODEL" "$FSLDIR"
python scripts/validate_manual_templates.py "$OUT" "$MODEL"
python scripts/validate_sparse_dwi.py "$OUT" "$MODEL" "$FSLDIR"
python scripts/validate_ahead_nigra.py "$OUT" "$MODEL"
python scripts/validate_ahead_nigra.py "$OUT" "$MODEL" --headers
python -m pytest -q tests/test_nigral_manual.py tests/test_sparse_dwi.py
```

The header sensitivity command requires the exact recorded prediction manifest and strict result. It rereads the matched source headers and labels. The four primary validation commands accept `--replay` to recompute summaries from saved, hash-checked samples or predictions. Replay does not repeat motion estimation, image registration or model inference. The manual replay reads the released label volumes again. The HHS driver resumes from visit checkpoints in the original study directory. Keep input images, weights, records and arrays private. The aggregate outputs are `screen.json`, `extended.json`, `later.json`, `atlas.json`, `hhs.json`, `ahead.json` and `headers.json`.
