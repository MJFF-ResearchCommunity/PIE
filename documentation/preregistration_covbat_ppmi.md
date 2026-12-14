# Pre-registration: CovBat across PPMI's own T1 batches (does it reduce the batch signal that ComBat leaves?)

**Status: DRAFT, 13 December 2026. Not frozen and not run.** CovBat has not been applied to any real volume. The
design was changed on synthetic data while this draft was written
([Disclosure](#disclosure-what-is-already-known)). It needs approval before the freeze, and the
[open items](#before-the-freeze) are settled first.

This is a new analysis. It follows the harmonisation test
([preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md), run 13 December 2026: passed) and
the permutation baseline of its gate 1
([preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md), run 13 December 2026).
It re-runs neither and changes neither result.

## Why

ComBat gives every volume the same mean and variance in every acquisition batch. On PPMI's nine T1 batches it passed
its test. The permutation baseline then measured what is left: in the 215 controls a random forest still tells the
batch 0.074 above the procedure's chance level (p 0.001), inside the 0.10 allowance. The logistic classifier is at
chance (+0.016).

A forest can use how volumes vary together; a linear classifier cannot, and ComBat does not change it. CovBat
(Chen et al. 2022) is the published extension that does. Both earlier documents named a CovBat evaluation as the
next harmonisation step before a classifier pools batches or cohorts.

Two questions:

1. **Benefit.** Does CovBat reduce the batch signal that a forest finds after ComBat?
2. **Harm.** Does it keep what ComBat kept: the linear classifier at chance, the controls' age effects, and PD − HC
   differences that are not inflated?

The earlier result does not say that the forest's signal is covariance. It is the sum of three things: scanner
differences that are not a per-volume shift and scale, any link between batch and age, sex or eTIV that the linear
removal leaves, and a small bias of the reference. CovBat can act only on the first, and only on part of it (next
section). "No benefit" would therefore not show that CovBat is broken, and the reading below has four outcomes, not
pass and fail.

## What CovBat does, and what PIE's version adds

`pie/imaging/covbat.py` (new on 13 December 2026; simulated data only so far):

1. ComBat as PIE runs it (`harmonize.combat`: a spline for age, sex and eTIV protected, empirical Bayes).
2. The residuals (harmonised volume minus grand mean and covariate effects) are centred and scaled per volume, and
   their principal components are computed on all fitted rows.
3. For the leading components that together hold more than 95 % of the variance, each batch's scores are shifted and
   scaled to the pooled mean and variance: a ComBat of the scores with no covariates and no empirical Bayes.
4. The residuals are rebuilt from the adjusted scores, and the grand mean and covariate effects are added back.

- **Settings, fixed here:** the reference implementation's defaults: 95 % of the variance, no shrinkage of the
  scores. PIE's `score_eb=True` option is not used.
- **Checked against the published algorithm** put together from independent parts (neuroCombat 0.2.12 for both ComBat
  steps, scikit-learn for the components, in the order of the authors' script): equal to 1e-8 on simulated data, at
  95 % and at 60 % of the variance. The authors' own script has not been run ([open item](#before-the-freeze)).
- **What PIE adds: a fitted model can be applied to new rows.** The reference fits its components and its score step
  on every row it is given and has no transform for held-out rows. `covbat_apply` harmonises a new row with the
  fitted ComBat model, projects it on the fitted components, and adjusts it with its batch's fitted score mean and
  variance. Gate 1's design needs this, because harmonisation is fitted inside each training fold. This use of
  CovBat is PIE's own and is what this analysis tests.
- **A difference from the reference, in an option not used here.** The reference's optional empirical Bayes on the
  scores takes its prior mean from the average score shift over components. A component's sign is arbitrary, so
  that result changes with the sign convention. PIE's `score_eb` shrinks the shifts towards 0 instead.

**The published evaluation** (Chen et al. 2022, read in full on 13 December 2026; sections in brackets):

- 62 cortical thickness values of 505 ADNI participants in 64 sites; 37 components held 95 % of the variance [2.1,
  3.1].
- A random forest told Siemens from the other manufacturers with a median AUC of 0.89 on unharmonised values, 0.66
  after ComBat and 0.46 after CovBat, over 100 random halves [3.2, 3.5].
- The harmonised data were made once [3.1] and the halves were drawn afterwards [3.2]; the paper does not say so in
  one sentence. Its appendix A2 re-estimates the covariate effects on the training half only and reports 0.54
  after CovBat. Neither is a model fitted on one half and applied to the other.
- A score of 0.46 where harmonisation has seen every row fits what the permutation baseline found here: the chance
  level of such a design is not 0.50.
- The authors advise caution with small samples and many features, where CovBat raised site detection in their
  simulations, and against too many components [2.10, 2.11, 4]. They recommend 90 to 95 % of the variance [4].
- Where site covariance does not lie along the pooled components, their simulations show a reduction, not a
  removal [2.6, 2.9, 4].

Limits known before any data:

- **Only along the pooled components.** CovBat equalises the variance of each pooled component's scores. Where two
  batches differ in a direction that falls between components, it changes nothing.
- **One mean and one variance per batch and component, without shrinkage.** In a training fold the smallest batch
  has 23 participants in the primary sample and 8 in the controls, and 95 % of the variance takes several dozen
  components.
- **Covariance only.** A batch that changes the shape of a volume's distribution is not modelled. Nor is a covariate
  effect that the model's terms do not capture, a limit Chen et al. state.

## Disclosure: what is already known

- **Every number of the 13 December runs:** the harmonisation test, its permutation baseline and the public BIDS
  test, as in their run logs.
- **Not computed on real data:** any CovBat output; any batch classifier on HC and PD together (the frozen gate 1
  used controls only); the principal components of the real residuals or their spectrum; anything else from this
  script.
- **Synthetic runs made while drafting** (the generator described below: no real value, label or identifier). They
  are reported in [What the synthetic runs showed](#what-the-synthetic-runs-showed), because the design rests on
  them. They changed it four times:
  1. **The first design used the controls only, with the gate "the forest's excess after CovBat is at most 0.037",
     half of ComBat's 0.074.** Early synthetic sets, scored against a twin set without the effect, suggested that
     fold-wise CovBat removes about half of a covariance signal of its own form, so that gate looked like a coin
     toss in the best case. The later calibration is kinder to it (it would have passed in 8 of 10 sets with a
     covariance signal, 0 of 10 with a signal that is not covariance, and 10 of 10 with nothing to find), but the
     design had changed by then, and the new one separates all sets. That number is still reported for PPMI.
  2. **The primary sample became all analysed participants** (215 HC and 908 PD). In 215 controls the expected
     reduction is about twice its own spread between synthetic sets; with all participants it is about four times.
  3. **The gate became the reduction measured in one run** (ComBat's excess minus CovBat's, each against its own
     chance level), judged against the range of that reduction in synthetic sets where CovBat has nothing it can
     remove.
  4. **Diagnosis was first removed before the classifier in the primary sample, then not** (reason under
     [Method](#method)). The synthetic calibration reported below was run after this change.
- **The generator was sized to published aggregates.** Its batches have the analysed sample's sizes. Its batch
  shifts and scales were set so that the unharmonised batch AUROC in controls is near the published 0.77 and 0.75.
  Its covariance effect was set so that ComBat leaves the forest about 0.07 in controls. No other real number went
  in.
- **CovBat's settings were compared on synthetic data** (95 %, 80 % and 50 % of the variance; with and without
  shrinkage of the scores). None removed clearly more than the reference's default, which is kept.

## Sample

The participants of the 13 December run, loaded by the frozen test's own loader from the same inputs (the filled
volume table, sha256 `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459`, and the same PPMI study
tables): each participant's earliest usable T1; 91 FastSurfer volumes; age, sex and eTIV.

| Batch (vendor, phase, field) | HC | PD | All |
|---|---|---|---|
| GE, PPMI-1, 1.5 T | 27 | 64 | 91 |
| GE, PPMI-1, 3 T | 14 | 45 | 59 |
| GE, PPMI 2.0, 3 T | 17 | 73 | 90 |
| Philips, PPMI-1, 1.5 T | 11 | 41 | 52 |
| Philips, PPMI-1, 3 T | 12 | 17 | 29 |
| Philips, PPMI 2.0, 3 T | 11 | 77 | 88 |
| Siemens, PPMI-1, 1.5 T | 13 | 69 | 82 |
| Siemens, PPMI-1, 3 T | 86 | 243 | 329 |
| Siemens, PPMI 2.0, 3 T | 24 | 279 | 303 |
| **Total** | **215** | **908** | **1,123** |

- **Primary sample: all 1,123.** A classifier that pools batches is trained on patients as well as controls, the
  batches are larger, and the synthetic runs show the question can be answered there.
- **Secondary sample: the 215 controls,** the sample in which ComBat's 0.074 was measured. Reported, no gate.

The counts are those of the 13 December run log. The script stops if ComBat's numbers of that run do not come back
(below), so a different sample cannot pass unnoticed.

## Method

**Statistic.** Gate 1's of the frozen test, with the harmonisation step swapped: the out-of-fold macro one-vs-rest
AUROC of predicting batch, mean of 10 repeats of stratified 5-fold cross-validation (seeds 20261015 + r). In every
training fold the method (ComBat or CovBat) is fitted on the training rows without any label and applied to the
held-out rows; age, age², sex and eTIV are removed with coefficients from the training rows, by the frozen test's
own function; the classifier (the same multinomial logistic regression and 500-tree random forest) is trained and
scores the held-out rows.

- With ComBat this is the frozen function's value exactly, in both samples (checked in the tests).
- **Diagnosis is not removed** when HC and PD are together, although the PD share runs from 59 % to 92 % by batch.
  Both methods are fitted without diagnosis, so they equalise the batch means whatever the PD share. Removing
  diagnosis afterwards would put a batch offset back (seen on synthetic data: it raised the logistic score by 0.013).
  What diagnosis can still contribute is the shape of each batch's mixture of HC and PD, and the permutations keep
  that: see below.

**Chance level and excess.** As in the permutation baseline, each method is read against its own model world:

1. the method is fitted once on the whole sample with the true labels;
2. the batch labels are permuted (permutation *i* is the baseline's own for the controls; with HC and PD together
   the labels are permuted within diagnosis, same seeds, so every batch keeps its HC and PD counts);
3. each participant's harmonised volumes get the fitted effects of the *new* batch put back: for CovBat the shift
   and scale of every adjusted component's scores, then ComBat's shift and scale of every volume;
4. the statistic is computed on these volumes with the permuted labels.

The **excess** is the observed statistic minus the mean of the permutations. In that world batch effects exist, they
follow the label, and they are exactly of the form the method removes.

- Primary sample: 500 permutations, both methods.
- Controls: 1,000 permutations, CovBat only (ComBat's are the baseline's). The labels-only world of the baseline is
  computed too and reported; it is not a reference, for the reason given there.

**Reduction.** ComBat's excess minus CovBat's, per classifier, in the primary sample. The forest's reduction is the
measure of benefit. The **share removed** is the forest's reduction divided by ComBat's forest excess.

**Checks before anything new.** The script stops, and nothing of CovBat is computed, unless:

- ComBat's numbers of 13 December come back to within 1e-6: the two harmonised AUROCs in controls, the three age
  effects, and the largest PD − HC gap, read from that run's `harmonisation_result.json` (sha256 `e131f562…9207`,
  as in the baseline's run log);
- the permutation baseline's result file is the one of its run log (`permutation_result.json`, sha256
  `a9c3dd4e…15d0`; ComBat's excess 0.016 and 0.074);
- putting the fitted effects back under the true labels returns the original volumes (largest relative error at
  most 1e-9), for both methods and both samples.

**Gates 2 and 3,** the frozen test's own regressions and thresholds, with CovBat in place of ComBat:

- **Age kept:** the controls' age effect per decade of hippocampus, thalamus and lateral ventricles (left + right)
  after CovBat, against the unharmonised within-batch estimate: relative difference at most 0.10 for all three.
- **No inflation:** PD − HC Cohen's d per volume with diagnosis protected, against the unharmonised within-batch
  estimate: absolute difference at most 0.10 for all 91.

**Reported regardless:**

- the flow and the batch counts of both samples; the three checks;
- every observed statistic (mean, lowest and highest repeat) for both methods, both classifiers, both samples;
- every permutation summary: mean, SD, 2.5th and 97.5th percentiles, lowest and highest, excess, both one-sided p;
- the reduction and the share removed; in the controls, CovBat's excess beside ComBat's 0.016 and 0.074, and
  whether the forest's is at most 0.037 (the first design's gate; not a gate here);
- gates 2 and 3 for both methods side by side, and CovBat's PD − HC d for every volume;
- how many components were adjusted (full fits and every training fold) and the variance share of the first ten;
- what the score step does to rows it was not fitted on: per volume, the correlation of held-out values after
  CovBat with those after ComBat, and the ratio of their variances, in both samples;
- the seconds per permutation.

## What the synthetic runs showed

All of this is synthetic. The generator is the frozen test's (9 batches, a shift and scale per batch and volume, a
curved age effect, sex, eTIV, a small PD effect) with three changes: the batches have exactly the sizes of the
table above; the volumes vary together (shared components with an assumed spectrum, the variance of component *k*
proportional to 1/*k*; not measured from any data); and the shifts and scales are smaller, sized as disclosed. Three
kinds of set:

- **none:** nothing beyond a shift and scale per volume. ComBat's model is complete.
- **scores:** CovBat's own form. Each batch has its own strength for each of the 10 leading shared components.
- **shape:** not covariance. Each batch skews each volume's distribution by its own amount.

The last two were sized to leave the forest about 0.07 in controls after ComBat, as in PPMI; the calibration
measures 0.061.

### The calibration: the analysis on sets whose truth is known

For each set, the statistic and its permutation reference were computed as in the run, for both methods, with 8
permutations and 3 repeats in place of 500 and 10. Its numbers are therefore noisier than the run's. Seeds 1001
onwards.

**All participants (1,123 per set), forest:**

| Kind | Sets | Excess after ComBat | Excess after CovBat | Reduction | Outcome by the rule below |
|---|---|---|---|---|---|
| none | 20 | +0.009 (−0.014 to +0.027) | +0.006 (−0.011 to +0.025) | +0.003 (−0.008 to +0.018) | nothing to remove: 20 of 20 |
| scores | 12 | +0.127 (+0.084 to +0.177) | +0.047 (+0.021 to +0.091) | +0.081 (+0.058 to +0.126) | reduces: 12 of 12 |
| shape | 12 | +0.129 (+0.103 to +0.147) | +0.129 (+0.102 to +0.144) | 0.000 (−0.009 to +0.014) | no benefit shown: 12 of 12 |

Mean and range over sets. The p ≤ 0.05 condition could not be applied with 8 permutations; the outcomes above use
the other conditions.

- **A covariance signal of CovBat's own form is reduced, not removed.** CovBat fitted inside training folds took
  away 64 % of the forest's excess on average (49 % to 80 % over the 12 sets). What stays after CovBat (+0.047) is
  itself above anything in the sets with nothing to find.
- **A batch signal that is not covariance is left as it is,** neither reduced nor raised.
- **With nothing to remove, CovBat changes nothing measurable.**
- **The logistic classifier: no reduction and no increase in any kind.** Its reduction is −0.003 (none), 0.000
  (scores) and −0.003 (shape); the lowest in any of the 44 sets is −0.020.
- **The logistic reference is not exact with all participants.** With nothing to find, the logistic score is 0.034
  above its chance level after ComBat (0.025 to 0.045 over 20 sets) and 0.036 after CovBat. A logistic excess of
  that size in the run is therefore not a signal. The reduction is a difference of two such numbers and is free of
  it. The forest's reference is about 0.01 low: in 10 of the 20 sets with nothing to find the forest's score was
  above all 8 permutations. So the p-value alone does not guard the "signal after ComBat" condition; the floor does.
- **Raw scores cannot be compared between the methods.** With nothing to find, the chance levels with all
  participants are 0.510 (logistic) and 0.496 (forest) for ComBat, and 0.512 and 0.518 for CovBat.

**Controls only (215 per set), forest:**

| Kind | Sets | Excess after ComBat | Excess after CovBat | Reduction |
|---|---|---|---|---|
| none | 10 | +0.020 (−0.001 to +0.035) | +0.013 (−0.018 to +0.030) | +0.007 (−0.019 to +0.041) |
| scores | 10 | +0.061 (+0.021 to +0.088) | +0.023 (−0.005 to +0.046) | +0.038 (+0.004 to +0.071) |
| shape | 10 | +0.061 (+0.031 to +0.082) | +0.058 (+0.042 to +0.085) | +0.003 (−0.016 to +0.033) |

- **The controls cannot decide the question.** The reduction with a covariance signal (+0.004 to +0.071) overlaps
  the reduction with nothing to remove (−0.019 to +0.041). Its mean is about twice its spread; with all
  participants it is about four times.
- **In the controls the chance levels differ widely between the methods:** 0.346 (logistic) and 0.414 (forest) for
  ComBat, 0.406 and 0.514 for CovBat, with nothing to find. The logistic's reduction is about +0.02 in all three
  kinds, so there it reflects the two references, not the data.
- **These sets are sized like PPMI's result:** ComBat leaves the forest 0.061 in the controls for both kinds of
  signal (PPMI: 0.074).

### Earlier exploratory runs (superseded by the calibration)

These used the first design: scores compared between a set and its twin without the extra effect, not against a
permutation reference. They are listed because they moved the design.

- **Sizing.** With the generator as sized, the unharmonised batch AUROC in controls is 0.782 (logistic) and 0.730
  (forest); PPMI's is 0.774 and 0.752. CovBat adjusts 57 or 58 of the 91 components.
- **A covariance difference between components** (batch-specific mixing of neighbouring components) is nearly
  invisible to the forest after ComBat (+0.007 to +0.010 over a range of strengths), and CovBat does not lower it.
  It was dropped as a comparison signal for that reason; "shape" took its place.
- **CovBat's settings** (6 sets, covariance signal, controls): the forest's signal against the twin was 0.073 after
  ComBat; after CovBat 0.038 (95 %), 0.033 (80 %), 0.037 (50 %); with shrinkage of the scores 0.051, 0.037 and
  0.046. Its spread between sets is about 0.03, so none is clearly better than the default.
- **Controls against all participants** (16 sets, against the twin; diagnosis was still removed in this run): paired
  reduction 0.036 (SD 0.017) in the controls and 0.054 (SD 0.014) with all participants. This is the "about half"
  of the disclosure; against each method's own reference the calibration gives 64 %.

### Gates 2 and 3 on the same sets

No set fails either gate, for either method (44 calibration sets; bars 0.10).

| | Largest age difference | Largest PD − HC gap |
|---|---|---|
| ComBat | 0.053 | 0.057 |
| CovBat | 0.080 | 0.072 |

CovBat moves both a little more than ComBat where there is a covariance signal (mean largest gap 0.049 against
0.041) and not otherwise (0.035 against 0.037). These synthetic sets are harsher on gate 3 than PPMI was: ComBat's
largest gap there was 0.027.

### Dry run

One synthetic set (kind scores, seed 1; 215 HC and 908 PD) through the script as it will run, with 30 permutations
per sample in place of 500 and 1,000; 10 repeats, 15 workers, 852 s.

- **Outcome: reduces the residual batch signal.** Every p is 0.032, the smallest that 30 permutations can give.
- **All participants, forest:** ComBat 0.616 (chance 0.499, excess +0.117); CovBat 0.577 (chance 0.550, excess
  +0.027); reduction +0.090, 77 % of ComBat's excess.
- **All participants, logistic:** ComBat 0.550 (chance 0.517, excess +0.033); CovBat 0.552 (chance 0.519, excess
  +0.032); reduction +0.001.
- **Gates 2 and 3 after CovBat:** largest age difference 0.041 (ComBat 0.015); largest PD − HC gap 0.085 (ComBat
  0.067), the largest gap in any synthetic set so far.
- **Controls:** CovBat's excess +0.062 (logistic) and +0.063 (forest); against labels-only permutations +0.158 and
  +0.092. The forest's is no lower than what ComBat leaves in such sets (0.061 on average), although the primary
  sample shows a clear reduction in the same data. The two samples can disagree; the reading provides for it.
- **Components adjusted:** 57 (controls), 66 (HC and PD, diagnosis protected); 54 or 55 in the controls' training
  folds, 65 or 66 with all participants. The first holds 15.8 % of the variance.
- **Rows the score step was not fitted on:** with all participants their values correlate 0.985 with ComBat's
  (median over volumes; lowest 0.971) and have the same variance (ratio 1.008; 0.983 to 1.035). In the controls
  the correlation is 0.973 (lowest 0.962) and the variance is 9 % higher (4 % to 18 %): the price of one mean and
  one variance per batch and component from as few as 8 rows.
- **Checks:** putting the effects back returns the volumes to 2e-12. The two checks against the 13 December result
  files apply to the real run only; the tests cover them.

## Pre-specified reading

From the primary sample (model worlds) and gates 2 and 3. The thresholds come from the synthetic sets above and are
fixed in the script.

| Outcome | Condition |
|---|---|
| **Harm** | Gate 2 or gate 3 fails; or for either classifier the reduction is below −0.03 (CovBat added batch signal) |
| **Nothing to remove** | No harm, and the forest's excess after ComBat is not a signal: its one-sided p is above 0.05, or the excess is at most 0.04 |
| **Reduces the residual batch signal** | No harm, a signal after ComBat, and the forest's reduction is above 0.03 **and** at least a third of ComBat's excess |
| **No benefit shown** | No harm, a signal after ComBat, and the reduction does not meet both conditions |

Where the three numbers come from (all participants, synthetic):

- **0.04, a signal after ComBat:** with nothing to find, the forest's excess after ComBat reached 0.027 (20 sets;
  mean 0.009, SD 0.011). With a signal sized like PPMI's it was at least 0.084.
- **+0.03, a reduction:** where CovBat had nothing it could remove (none and shape, 32 sets) the forest's reduction
  reached 0.018. With a covariance signal of CovBat's own form it was at least 0.058.
- **−0.03, added signal:** the lowest reduction in any of the 44 sets, either classifier, was −0.020.
- **A third:** with a covariance signal of CovBat's own form the share removed was 49 % to 80 %. A signal of which
  CovBat removes less than a third is mostly something else, and is not worth a second harmonisation step.
- The thresholds are round numbers between what was seen with and without an effect, not percentiles: 20, 12 and
  12 sets cannot give an error rate. No set fell between them.
- **No correction for two classifiers or for two conditions.** Each condition is read as written.
- **The controls do not enter the outcome.** Their numbers are set beside the primary ones. If the two samples
  disagree in direction (CovBat lowers the forest's excess in one and raises it in the other), the report says so
  in the same sentence as the outcome.
- **CovBat's own remaining excess is reported with the outcome,** with its p. "Reduces" does not mean "removes".

## Consequences

- **Reduces the residual batch signal.** CovBat's status in [validation.md](validation.md) becomes "Validated
  within PPMI: reduces what a forest can tell, does not remove it", with the share removed and the remaining
  excess. [imaging.md](imaging.md) recommends it, fitted inside each training fold, for multivariate models that
  pool PPMI's batches. ComBat stays the default for comparisons of single volumes: there CovBat adds nothing that
  gates 2 and 3 measure.
- **No benefit shown.** CovBat stays an option, with the status "Evaluated on PPMI: no benefit shown" and the
  numbers. ComBat stays the default everywhere. The forest's signal is then less likely to be covariance along the
  pooled components; the documentation keeps saying that harmonised volumes are not scanner-free for a nonlinear
  model.
- **Nothing to remove.** With all participants the forest finds no batch signal after ComBat. CovBat stays an
  option without a real-data result on benefit. The note on the forest's residual signal in validation.md is
  qualified: found in the controls, not with all participants.
- **Harm.** imaging.md and the module say that CovBat is not to be used at these batch sizes, with the gate that
  failed. The option stays in PIE, marked "Not recommended: failed on PPMI".
- **Either way:**
  - ComBat's numbers in the primary sample are new. They are reported as measured, beside the same numbers from
    the synthetic sets with nothing to find (excess 0.025 to 0.045 for the logistic classifier, −0.014 to +0.027
    for the forest), and go into the harmonisation row of validation.md. They are not a gate: the 13 December pass
    stands as frozen, on the controls.
  - PIE's defaults change only as written above. Pooling with another cohort stays untested.
  - A rerun with other settings is a new dated pre-registration.

## What this analysis does not do

- **It does not test CovBat as published.** The published use fits everything on the whole sample. This tests the
  fold-wise use that a classifier needs.
- **It does not say what the forest's signal is.** A reduction shows that part of it is covariance along the pooled
  components. No benefit would point to a signal of another kind, or to a covariance part much smaller than the
  one simulated: a signal of CovBat's own form and of PPMI's size was reduced in 12 of 12 synthetic sets.
- **It does not test whether harmonised volumes predict better.** Predicting age or sex from held-out rows would not
  be a clean check: both methods use the held-out rows' own age and sex to harmonise them.
- **It is not an independent sample.** The participants are those of the 13 December test, whose ComBat results are
  known.
- **It does not cover** pooling with another cohort, other modalities, other settings of CovBat, or classifiers
  other than the two of gate 1.

## Deviations policy

Anything that departs from this document after the freeze is logged in the run log before it is acted on. The
analysis is run once; the script refuses to write a second result. A rerun with other settings is a new dated
pre-registration.

The permutations are written to a table as they finish. Each one is fixed by its index, so an interrupted run is
restarted and continues from the table; the interruption is logged and no finished value can change.

## Where it runs, and how long

On the ARM64 machine, in the aarch64 Python environment of `requirements-imaging-aarch64.lock`, from a clean clone,
in a memory-capped unit. The 13 December runs were on this machine, and the first check requires their numbers.

From the dry run: 222 s per permutation with all participants and 53 s with the controls (medians, 15 workers),
after about 4 minutes for the observed statistics. With 16 workers that is about 1.9 hours for the 500
permutations of the primary sample and 0.9 hours for the 1,000 of the controls: **about 3 hours.** A 12 GB memory
cap was enough.

## Analysis code

- `scripts/analyse_covbat_ppmi.py` (this analysis; `--synthetic` and `--calibrate` read nothing real);
- `tests/test_analyse_covbat_ppmi.py` (14 tests, synthetic only);
- `pie/imaging/covbat.py` and `tests/test_covbat.py` (7 tests, simulated data);
- imported unchanged: `scripts/analyse_harmonisation_ppmi.py`, `scripts/analyse_harmonisation_permutation.py`,
  `pie/imaging/harmonize.py`.

sha256 at the freeze: in the run log.

## Before the freeze

1. **Approval of this design,** in particular: the primary sample (all participants, not the controls of the frozen
   gate 1), the four outcomes, and "at least a third".
2. **The authors' own script.** PIE's CovBat was checked against the published algorithm rebuilt from neuroCombat
   and scikit-learn, not against the authors' file, which is a single script (not a package) that does not run on
   the pandas version here. Either it is fetched and compared on simulated data, or the limit is stated at the
   freeze.
3. **The hashes** of the script, its tests, `covbat.py`, the three imported files and the two input result files,
   taken in a clean clone.

## Run log

- 2026-12-13: **drafted.** No real value computed. On synthetic data:
  - PIE's CovBat equals the published algorithm rebuilt from independent parts (1e-8); 7 tests of the module and
    14 of the script pass.
  - Calibration, 74 synthetic sets (44 with all participants, 30 with controls only): the reading gives the
    intended outcome in all 44 primary sets; no set fails gate 2 or 3.
  - Dry run (kind scores, seed 1, 30 permutations per sample, 852 s): batch AUROC after ComBat 0.550 (logistic) and
    0.616 (forest), after CovBat 0.552 and 0.577; forest excess +0.117 and +0.027, reduction +0.090; age difference
    0.041; largest d gap 0.085; outcome "reduces the residual batch signal".
  - The design changed four times on synthetic results before this draft
    ([Disclosure](#disclosure-what-is-already-known)).
  - Synthetic outputs: `~/pie_validation/20261214_covbat/` on the ARM64 machine (`synthetic/cal1`,
    `synthetic/dry_run`, `logs/`).

## References

- Chen AA, Beer JC, Tustison NJ, Cook PA, Shinohara RT, Shou H; ADNI. Mitigating site effects in covariance for
  machine learning in neuroimaging data. *Hum Brain Mapp* 2022;43:1179–1195. doi:10.1002/hbm.25688. Reference
  implementation: github.com/andy1764/CovBat_Harmonization.
- Johnson WE, Li C, Rabinovic A. Adjusting batch effects in microarray expression data using empirical Bayes methods.
  *Biostatistics* 2007;8:118–127. doi:10.1093/biostatistics/kxj037.
- Fortin J-P, et al. Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*
  2018;167:104–120. doi:10.1016/j.neuroimage.2017.11.024.
- Pomponio R, et al. Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the
  lifespan. *NeuroImage* 2020;208:116450. doi:10.1016/j.neuroimage.2019.116450.
