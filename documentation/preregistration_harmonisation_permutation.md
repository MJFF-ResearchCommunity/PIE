# Pre-registration: the chance level of gate 1 of the PPMI harmonisation test (permutation baseline)

**Status: FROZEN 2026-12-13**, before any permuted-label statistic was computed on real data (hashes in the
[run log](#run-log)). **Run once on 2026-12-13: gate 1 holds against the procedure's measured chance level, and the
forest still detects a batch signal smaller than the allowance.** The chance level is 0.375 for the logistic
classifier and 0.441 for the forest, not 0.50. The scores are 0.016 (logistic) and 0.074 (forest) above it, against
the allowance of 0.10. Every number is in the [run log](#run-log).

This is a new, dated analysis that follows the harmonisation test
([preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md), run once on 13 December 2026: passed).
It does not re-run that test and it does not change its result.

## Why

Gate 1 of the harmonisation test asked whether a classifier can still tell the scanner batch of a healthy control
from the harmonised volumes. The bar was an out-of-fold AUROC of at most 0.60, written as "0.10 above chance",
with chance taken to be 0.50.

The result was 0.391 for the logistic classifier (0.379 to 0.406 over the 10 repeats) and 0.516 for the random
forest. A score of 0.391 is not chance: a classifier with no information scores about 0.50, and this one was below
it in every repeat. So the procedure's own chance level is not 0.50, and the bar was 0.10 above a level that was
assumed, not measured. The run log of the test records this as a limit: the design favours the logistic classifier
"by an unmeasured amount".

This analysis measures that amount. It asks what the exact gate 1 procedure returns when the batch label carries
nothing that ComBat does not remove, and re-reads the gate against that level.

## Disclosure: what is already known

- **The 13 December result, all of it.** Batch AUROC in controls: unharmonised 0.774 (logistic) and 0.752 (forest);
  harmonised 0.391 and 0.516; covariates only 0.581. Gates 2 and 3 and every other number in that run log.
- **The synthetic dry run of the test** (15 October; repeated on the ARM64 machine in December): harmonised 0.483 and 0.495.
- **Dry runs of this script, on fully synthetic data only** (13 December; the generator is `synthetic()` of the
  frozen test script: no real value, label or identifier). They are reported in
  [What the synthetic runs showed](#what-the-synthetic-runs-showed), because the choice of reference below rests on them.
- **A change of design made before the freeze, on those synthetic results.** The first draft judged the gate against
  two reference worlds and needed both. The synthetic dry run showed that one of them (labels permuted, volumes left
  alone) rejects data that are harmonised perfectly by construction. It is now reported and not used for the verdict.
- **Nothing from this script has been computed on real data:** no permuted label, no statistic under either world, and
  not the full-sample ComBat fit of the controls that the model world starts from.

## Sample

The controls of the 13 December run, loaded by the frozen test script's own loader from the same inputs:

- 215 healthy controls in 9 batches (vendor × protocol phase × field strength), their earliest usable T1;
- 91 FastSurfer volumes; age, sex and eTIV as covariates;
- the filled volume table of 13 December (sha256 `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459`) and
  the same PPMI study tables.

PD participants take no part: gate 1 used controls only.

## Method

**Statistic.** Gate 1's own, for each of four configurations (harmonised or unharmonised volumes; logistic or
forest): the mean over the same 10 repeats (seeds 20261015 + r) of `batch_auroc` from the frozen
`scripts/analyse_harmonisation_ppmi.py`. That function is imported and not changed. In each fold it fits ComBat on
the training controls, applies it to the held-out controls, removes age, age², sex and eTIV with coefficients from
the training rows, trains the classifier and scores the held-out rows.

**Check before any permutation.** The four observed values are recomputed and must equal the 13 December run's to
within 1e-6. If they do not, the script stops and no permutation is run.

**Permutations.** 1,000. Permutation *i* shuffles the batch labels among the 215 controls with
`numpy.random.default_rng(20261213 + i)`, so every batch keeps its size. Each permutation is scored in two worlds:

- **Model world (the reference).**
  1. ComBat is fitted once on all 215 controls with their true labels (the frozen call: spline for age, sex, eTIV,
     empirical Bayes). This gives harmonised volumes and each batch's fitted shift and scale.
  2. The labels are permuted.
  3. Each control's harmonised volumes get the fitted shift and scale of its *new* batch put back. Written out, for a
     control now labelled batch *b*: volume = grand mean + covariate part + SD × (√δ_b × z + γ_b), where z is its
     harmonised, standardised residual and γ_b, δ_b are the fitted effects.
  4. Gate 1's statistic is computed on these volumes with the permuted labels.

  In this world there are batch effects of the size ComBat found in the data, they follow the label, and they are
  exactly of the form ComBat removes. Whatever else distinguished the real batches has been cut loose from the label.
  A check runs first: putting the effects back under the *true* labels must return the original volumes (largest
  relative error at most 1e-9), else the script stops.
- **Labels world (reported, not the reference).** The labels are permuted and the volumes are left as they are.
  Nothing follows the label, but the real scanner effects stay in the data as differences between participants that
  the label no longer explains.

**Why the model world is the reference.** Gate 1's question is whether batch can be told *after ComBat has removed
what it models*. The fair zero for that question is a data set in which batch effects exist and ComBat's model of
them is complete. The labels world is a different situation: ComBat is handed labels that explain nothing, in data
whose spread is inflated by scanner effects it can no longer see. On synthetic data built to be harmonised perfectly,
the labels world sits far below the observed value (next section), so judged against it a perfect harmonisation
would fail.

**Worked out per configuration, for each world:**

- the null mean, SD, median, 2.5th and 97.5th percentiles, lowest and highest value;
- **excess** = observed − null mean;
- one-sided p = (1 + number of null values ≥ observed) / 1,001, and the same for ≤.

Also reported: the difference between the two worlds' means, and the seconds per permutation.

## What the synthetic runs showed

All of this is synthetic: the generator of the frozen test script, with batch shifts and scales of ComBat's own form
by construction, so a correct reference should put the observed value at about its own mean.

**Dry run at full settings** (the generator's default set: 221 synthetic controls in 8 batches; 10 repeats;
16 permutations):

| Volumes, classifier | Observed | Model world: mean (SD) | Excess | Labels world: mean (SD) | Excess |
|---|---|---|---|---|---|
| Harmonised, logistic | 0.483 | 0.466 (0.012) | +0.018 | 0.275 (0.012) | +0.209 |
| Harmonised, forest | 0.495 | 0.484 (0.016) | +0.010 | 0.337 (0.022) | +0.157 |
| Unharmonised, logistic | 1.000 | 1.000 (0.000) | 0.000 | 0.493 (0.025) | +0.506 |
| Unharmonised, forest | 0.997 | 0.996 (0.001) | +0.001 | 0.479 (0.032) | +0.518 |

- The observed values equal the test's own synthetic dry run exactly (difference 0 in all four).
- Putting the effects back under the true labels reproduces the volumes (largest relative error 6e-14).
- The run was made twice, with forked and with freshly started worker processes: every value identical.
- 105 s per permutation with 16 at a time, so 1,000 take about 1 h 50 min on this machine.

**Calibration** (10 more synthetic sets, generator seeds 1001 to 1010; harmonised volumes; 10 repeats;
8 permutations each). Observed minus each world's mean:

| Classifier | Observed: mean (range) | Excess over the model world: mean (SD; range) | Excess over the labels world: mean (SD; range) |
|---|---|---|---|
| Logistic | 0.466 (0.442 to 0.492) | +0.011 (0.010; −0.007 to +0.026) | +0.191 (0.014; +0.170 to +0.214) |
| Forest | 0.498 (0.470 to 0.538) | +0.015 (0.014; −0.003 to +0.051) | +0.156 (0.018; +0.136 to +0.197) |

What this settles, before any real value:

- **The labels world is not a fair zero.** Data that ComBat's model fits exactly sit 0.14 to 0.21 above it. Against
  it, a perfect harmonisation would miss the 0.10 allowance every time.
- **The model world is close to a fair zero, and slightly low.** The observed value sits +0.011 (logistic) and +0.015
  (forest) above it on average, when by construction there is nothing to find. The largest excess in the 10 sets
  was 0.0255 (logistic) and 0.0506 (forest).
  - That bias is small against the allowance, and it works against the gate (it makes the excess larger).
  - It is about one SD of the null, so the permutation p on its own is too liberal. The observed value was above
    all 8 of its permutations in 6 of the 10 sets for the logistic classifier and 3 of 10 for the forest; about 1 in
    10 is expected from an exact test. The "detected" rule below therefore asks for more than a small p.
  - Its causes are not separated. Two are known: the generator gives some batches an older mean age and an age
    effect of a shape the procedure does not remove exactly (a real, small batch-linked signal that permutation
    removes); and the construction puts back effects that empirical Bayes has shrunk.
- **How well this carries to the real data is not known.** The synthetic batch effects are far larger than the real
  ones (unharmonised AUROC 1.00 against 0.77).

## Pre-specified reading

The verdict uses the harmonised volumes and the model world only.

| Outcome | Condition | Wording |
|---|---|---|
| **Holds, no residual signal** | Excess ≤ 0.10 for both classifiers, and neither meets the "detected" rule | Gate 1 holds against the procedure's measured chance level; no batch signal beyond ComBat's model is detected |
| **Holds, residual signal detected** | Excess ≤ 0.10 for both classifiers, and at least one meets the "detected" rule | Gate 1 holds; that classifier still finds a batch signal, smaller than the allowance |
| **Does not hold** | Excess > 0.10 for either classifier | Against the measured chance level, batch is still told from the harmonised volumes by more than the allowance |

- **The allowance, 0.10,** is the frozen gate's own: 0.60 against a chance level of 0.50.
- **"Detected" rule,** for one classifier: p ≤ 0.05 (one-sided, upper) **and** an excess above the largest seen in
  the 10 synthetic calibration sets, where there was nothing to find: 0.0255 for the logistic classifier, 0.0506 for
  the forest. No correction for two classifiers: each is read on its own.
- **No correction of the verdict for the calibration bias.** Subtracting it would make the bar easier. If the gate
  does not hold with an excess between 0.10 and 0.10 plus that classifier's mean calibration bias (0.111 logistic,
  0.115 forest), the report says so in the same sentence.
- **A negative excess** (observed below the reference) counts as within the allowance. It is reported with its
  lower-tail p.

**What the excess contains.** Permuting the labels cuts three things loose at once, so the excess is their sum:

1. scanner differences that are not a per-volume shift and scale (for example differences in how volumes co-vary);
2. any link between batch and age, sex or eTIV that survives the linear removal inside the procedure (in the real
   data the covariates alone give an AUROC of 0.581; in the permuted data they give nothing);
3. a small bias of the construction itself, measured on synthetic data above.

It is therefore an upper estimate of the scanner signal left after ComBat, not a pure one.

**Unharmonised volumes** are design controls and do not enter the verdict:

- labels world: the mean should be near 0.50. Outside 0.45 to 0.55 is reported as a bias of the cross-validation
  design itself on these batch sizes.
- model world: the mean is set beside the observed 0.774 and 0.752. It shows how much of the real batch separability
  ComBat's fitted effects account for.

## Consequences

- **Holds (either wording).** The harmonisation status in [validation.md](validation.md) stays "Validated within
  PPMI". The limit "by an unmeasured amount" is replaced by the measured numbers. If a residual signal is detected
  by the forest only, the note adds that it is the kind a covariance method (CovBat) addresses; nothing changes in
  PIE's defaults.
- **Does not hold.** The 13 December pass stands as frozen: a gate is not re-judged after its run. The summary status
  in validation.md is qualified: harmonisation equalises means and variances and keeps biology (gates 2 and 3), but
  batch remains detectable from the harmonised volumes beyond the allowance, with the classifier and the excess
  named. PIE's documentation then says that harmonised volumes are not to be treated as scanner-free by a
  multivariate model, and a CovBat evaluation becomes the next harmonisation step, under its own pre-registration.
- **Either way.** Gates 2 and 3 are not touched. No other result is re-read. Every number is reported.

## What this analysis does not do

- It does not test harmonisation across cohorts, only PPMI's own batches, as before.
- It does not separate items 1 and 2 of "what the excess contains".
- It does not use PD participants.
- It says nothing about classifiers other than the two that gate 1 used.

## Deviations policy

Anything that departs from this document is logged in the run log before it is acted on. The analysis is run once.
A rerun with other settings is a new dated pre-registration.

The 1,000 permutations are written to a table as they finish. Each one is fixed by its index, so if the run is
interrupted (this machine sleeps when its lid closes), it is restarted and continues from the table; the
interruption is logged, and no finished value can change. The result file is written only when all 1,000 are done.

## Where it runs

On the ARM64 machine, in the aarch64 Python environment of `requirements-imaging-aarch64.lock` (the same package
versions as the x86-64 lock), from a clean clone, in a memory-capped unit. The 13 December run was on this machine,
and the check before any permutation requires its numbers to be reproduced.

## Analysis code

- `scripts/analyse_harmonisation_permutation.py` (this analysis; `--synthetic` and `--calibrate` read nothing real);
- `tests/test_analyse_harmonisation_permutation.py` (synthetic only);
- imported unchanged: `scripts/analyse_harmonisation_ppmi.py`, `pie/imaging/harmonize.py`.

sha256 at the freeze: in the run log.

## Run log

- 2026-12-13: **run once: gate 1 holds; a residual signal is detected by the forest.** Clean clone at `25d932e`; all
  five sha256 re-checked, as frozen. One go, no interruption: 6,584 s of compute (1 h 50 min) in a memory-capped unit
  on the ARM64 machine, 16 worker processes, 103 s per permutation (median; 84 to 124). sha256 of
  `permutation_result.json`: `a9c3dd4ed4327299573c88fc65188bd63eba2fa18b04a79dd681f01460e115d0`; of `permutations.csv`:
  `670bd9db567098a630c5132b70dae428c8a920adb89496e0056dd52449ef31a8`.
  - **Checks before the permutations.**
    - The four observed values equal the 13 December run's (largest difference 0).
    - Putting the fitted effects back under the true labels reproduces the volumes (largest relative error 2.4e-15).
    - 215 controls in 9 batches (86, 27, 24, 17, 14, 13, 12, 11 and 11 controls).
  - **Model world, the reference** (1,000 permutations):

    | Volumes, classifier | Observed | Null mean (SD) | 2.5th to 97.5th percentile | Lowest to highest | Excess | p (upper) | p (lower) |
    |---|---|---|---|---|---|---|---|
    | Harmonised, logistic | 0.391 | 0.375 (0.013) | 0.350 to 0.402 | 0.335 to 0.430 | **+0.016** | 0.120 | 0.881 |
    | Harmonised, forest | 0.516 | 0.441 (0.019) | 0.404 to 0.478 | 0.383 to 0.506 | **+0.074** | 0.001 | 1.000 |
    | Unharmonised, logistic | 0.774 | 0.806 (0.022) | 0.764 to 0.851 | 0.729 to 0.869 | −0.033 | 0.933 | 0.068 |
    | Unharmonised, forest | 0.752 | 0.780 (0.021) | 0.738 to 0.819 | 0.688 to 0.847 | −0.028 | 0.911 | 0.090 |
  - **Labels world, reported and not the reference** (the same 1,000 permutations):

    | Volumes, classifier | Observed | Null mean (SD) | 2.5th to 97.5th percentile | Lowest to highest | Excess | p (upper) | p (lower) |
    |---|---|---|---|---|---|---|---|
    | Harmonised, logistic | 0.391 | 0.290 (0.015) | 0.260 to 0.320 | 0.229 to 0.342 | +0.101 | 0.001 | 1.000 |
    | Harmonised, forest | 0.516 | 0.386 (0.021) | 0.342 to 0.426 | 0.326 to 0.446 | +0.130 | 0.001 | 1.000 |
    | Unharmonised, logistic | 0.774 | 0.498 (0.029) | 0.445 to 0.558 | 0.409 to 0.615 | +0.276 | 0.001 | 1.000 |
    | Unharmonised, forest | 0.752 | 0.492 (0.029) | 0.436 to 0.546 | 0.408 to 0.591 | +0.260 | 0.001 | 1.000 |

    The model world's mean is above the labels world's by 0.085 (logistic) and 0.056 (forest).
  - **Reading, as frozen** (harmonised volumes, model world):
    - **Logistic:** excess +0.016, within the allowance of 0.10. p 0.120 (119 of the 1,000 null values are at or above
      the observed) and the excess is under 0.0255: no residual signal.
    - **Forest:** excess +0.074, within the allowance. p 0.001 (no null value reaches the observed; the highest is
      0.506) and the excess is above 0.0506: a residual signal is detected.
    - **Outcome: holds, residual signal detected.**
  - **What it shows.**
    - **The procedure's chance level is below 0.50 for both classifiers:** 0.375 (logistic) and 0.441 (forest). Every
      null value of the logistic classifier and 99.8 % of the forest's are under 0.50. Gate 1's 0.60 bar was
      therefore 0.225 and 0.159 above chance, not 0.10. Set 0.10 above the measured level, the bar is 0.475
      (logistic) and 0.541 (forest); the scores were 0.391 and 0.516.
    - **The logistic score is the chance level.** It is 0.016 above the reference's mean, inside the reference's
      spread, and inside what synthetic data with nothing to find gives. Its score under 0.50 comes from the design,
      as the test's run log supposed.
    - **The forest score is not chance.** It is 0.074 above its reference: 3.9 SDs of the null, and about three
      quarters of the allowance. With the forest's mean calibration bias (0.015) taken off, about 0.06 remains. The
      test's run log said the forest "shows no inversion"; that read 0.516 against 0.50. Against its own chance
      level the forest is the classifier that still finds batch.
    - **What the forest finds is not separated** (a limit stated before the run). It is either scanner differences
      that are not a per-volume shift and scale, or a link between batch and age, sex or eTIV that survives the
      linear removal, or both. The logistic classifier, which is linear, does not find it.
  - **Design controls** (unharmonised volumes; not part of the verdict).
    - Labels world: 0.498 (logistic) and 0.492 (forest), inside 0.45 to 0.55. Cross-validation on these batch sizes is
      not biased by itself. The shift below 0.50 comes from fitting ComBat inside the folds.
    - Model world: 0.806 and 0.780, against the observed 0.774 and 0.752. ComBat's fitted shifts and scales, put back
      under shuffled labels, separate the batches at least as well as the real batches are separated (the observed
      is 0.03 lower; lower-tail p 0.068 and 0.090).
  - **Against the reference that was dropped before the freeze.** In the labels world the excess is +0.101 (logistic)
    and +0.130 (forest). Judged against it, the gate would not hold for either classifier. That reference was set
    aside on synthetic data, where data that ComBat fits exactly sit 0.14 to 0.21 above it; the real excesses are
    smaller than those. So the verdict rests on the choice of reference. The choice was made, with its reason,
    before any real value was computed.
  - **Monte Carlo error.** Standard error of the model world's mean: 0.0004 (logistic), 0.0006 (forest). First and
    last 500 permutations: 0.374 and 0.376 (logistic), 0.441 and 0.442 (forest).
  - **Consequences, as frozen.**
    - The harmonisation status stays "Validated within PPMI".
    - The limit "by an unmeasured amount" is replaced by these numbers in validation.md, imaging.md and the test's
      run log.
    - The residual signal is found by the forest only. It is the kind a covariance method (CovBat, not in PIE)
      addresses. Nothing changes in PIE's defaults.
- 2026-12-13: **frozen.** No permuted-label statistic, and nothing else from this script, has been computed on
  real data. sha256 (files with LF line endings, as in the repository):

  | File | sha256 | Note |
  |---|---|---|
  | `scripts/analyse_harmonisation_permutation.py` | `02eebaf3c7f25558bb431d4b496d0e8f57eab1ea532716c18af63540de8dcc0e` | this analysis |
  | `tests/test_analyse_harmonisation_permutation.py` | `9669fa7e0fbcd0fc675a328066883c3efc29a9ee80acfafc621fb0debe22170e` | its tests: 11, synthetic only, all pass |
  | `scripts/analyse_harmonisation_ppmi.py` | `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592` | imported; unchanged since its freeze on 15 October |
  | `pie/imaging/harmonize.py` | `b67d0bb66da724fdf4b5fffe633b306a15a290c18e4cac8eb0bfeff8bf4f6245` | imported; unchanged since 15 October |
  | filled volume table of 13 December (private, on the ARM64 machine) | `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459` | input |
  | `harmonisation_result.json` of the 13 December run (private) | `e131f5623eb546b6eec7fcfe6b44f5fe3f426ef8e02d0cab76f7be1763139207` | the values to reproduce |

  Settings: 1,000 permutations (seeds 20261213 + i), 10 repeats (seeds 20261015 + r), 16 worker processes, one thread
  each; allowance 0.10; "detected" rule p ≤ 0.05 and excess above 0.0255 (logistic) or 0.0506 (forest).
