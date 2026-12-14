# Pre-registration: CovBat across PPMI's own T1 batches (does it reduce the batch signal that ComBat leaves?)

**Status: RUN ONCE 14 December 2026: NO BENEFIT SHOWN, and no harm.** With all 1,123 participants the forest tells
PPMI's batches apart 0.093 above its chance level after ComBat and 0.087 after CovBat: a reduction of 0.006 (p 0.20;
needed: above 0.03, p at most 0.05 and a third of the excess). Both biology gates hold after CovBat. Every number
is in the [run log](#run-log). ComBat stays the default; CovBat stays an option.

**Frozen 14 December 2026** (`c53d94d`; drafted 13 December, revised 14 December; design approved 14 December),
before CovBat was applied to any real volume and before any classifier of diagnosis was run on real data. The
design was changed on synthetic data while the draft was written and again in the revision
([Disclosure](#disclosure-what-is-already-known)). The text below the status is as frozen; only the run log and
the [table of effect sizes](#effect-sizes-for-every-volume-run-of-14-december-2026) were added after the run.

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

With patients in the sample there is a fourth source: **who was enrolled.** A batch is a vendor, a field strength
and a PPMI phase, and the PD patients of one phase need not resemble those of another. A classifier can tell batches
apart from that, and a method that lowers it has not removed a scanner effect. The primary sample cannot separate
the two ([What this analysis does not do](#what-this-analysis-does-not-do)).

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
  95 % and at 60 % of the variance.
- **Checked against the authors' own Python script** on 14 December 2026 (`Python/covbat.py` of their repository,
  13,377 bytes, sha256 `ef596d4a…ea18`), on simulated data: the module's test data and three synthetic sets of
  PPMI's size. The file was run as it is; the one pandas call it uses that pandas 2 removed was supplied from
  outside.
  - **The score step is the same.** Given the same first ComBat and the same number of components, PIE's values
    equal the script's to 1e-13 of a volume's SD.
  - **The first ComBat differs in one divisor.** The script carries its own ComBat, which takes the prior variance
    of the batch shifts with divisor *n*; PIE, neuroCombat and sva use *n* − 1. The harmonised values differ by up
    to 0.002 SD. With that divisor changed, PIE's ComBat equals the script's to 1e-14. PIE keeps *n* − 1.
  - **The components are counted differently.** The script rounds each component's share of the variance to 4
    decimals before it sums them. The authors' R function does not, and PIE follows the R function. In 1 of the 4
    sets the two counts differed by one component (68 and 67), and values then differed by up to 0.05 SD.
  - With both details set as the script has them, PIE's whole function equals the script's to 1e-9
    (`tests/test_covbat.py`; the test runs when a local copy of the script is supplied, and is skipped otherwise:
    the authors' repository states no license, so the file is not kept in PIE).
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
  used controls only); any classifier of diagnosis; the principal components of the real residuals or their
  spectrum; anything else from this script.
- **Synthetic runs made while drafting** (the generator described below: no real value, label or identifier). They
  are reported in [What the synthetic runs showed](#what-the-synthetic-runs-showed), because the design rests on
  them. They changed it four times on 13 December and twice more in the revision of 14 December (5 and 6):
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
  5. **The reduction got a p-value of its own** (14 December). Until then the thresholds for "reduced" and for
     "added batch signal" rested only on how much the reduction varied between synthetic sets. Both methods are
     scored on the same permuted labels, so the run itself gives the reduction's noise level; a one-sided p from
     those paired differences is now required on both sides, and the thresholds stay as floors. The calibration
     already on disk was read again for this before any new run
     ([Paired differences](#the-reductions-own-p-value-paired-differences)).
  6. **A disease check was added, first as a gate, then as a reported number** (14 December). The harm gates look
     at single volumes; the benefit is measured with a classifier. The check scores PD against HC from held-out
     rows after each method. On synthetic sets it could not tell a deliberately damaged CovBat from a sound one, so
     it is not a gate, and the consequence of a good outcome was reworded to claim less
     ([The disease check on synthetic sets](#the-disease-check-on-synthetic-sets)).
- **The generator was sized to published aggregates.** Its batches have the analysed sample's sizes. Its batch
  shifts and scales were set so that the unharmonised batch AUROC in controls is near the published 0.77 and 0.75.
  Its covariance effect was set so that ComBat leaves the forest about 0.07 in controls. No other real number went
  in.
- **CovBat's settings were compared on synthetic data** (95 %, 80 % and 50 % of the variance; with and without
  shrinkage of the scores). None removed clearly more than the reference's default, which is kept.
- **The synthetic PD effect for the disease check is an assumption.** The generator's own PD effect (every volume
  0.15 SD lower) lets a linear classifier separate PD from HC far better than T1 volumes are known to (within-batch
  AUROC 0.89). The disease check was therefore also studied with a third of that effect (AUROC 0.61). Neither
  number comes from PPMI: no classifier of diagnosis has been run on the real volumes.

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

**The reduction's own p-value.** Permutation *i* gives both methods the same permuted labels, so each permutation
yields a paired difference: ComBat's statistic minus CovBat's. The reduction is the observed difference minus the
mean of the 500 permuted differences, which is the same number as above. Two one-sided p-values are read from the
permuted differences, with the usual +1 in numerator and denominator:

- **lowered:** the share of permuted differences at least as high as the observed one;
- **added:** the share at least as low.

The spread of the permuted differences is the data's own noise level for the reduction. It replaces nothing: the
thresholds from the synthetic sets stay, and the p-value is required as well
([Pre-specified reading](#pre-specified-reading)).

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

**The disease check (reported, not a gate).** PD against HC from held-out rows of the primary sample, after each
method. Everything is as in the batch statistic, and only the target changes: gate 1's folds and seeds, the method
fitted on the training rows without diagnosis and applied to the held-out rows, the same covariate removal, the
same two classifiers. Mean of the 10 repeats, per method and classifier:

- **within batch:** of all pairs of one HC and one PD participant from the same batch (33,592 pairs), the share
  that the classifier's score orders correctly. No pair crosses batches, so a classifier cannot raise this number by
  telling batches apart;
- **over all rows:** the plain AUROC. The PD share differs by batch, so a classifier that can tell batches apart
  raises it without knowing anything about the disease;
- **CovBat's minus ComBat's,** for both.

It is not a gate because it cannot fail for the right reason: on synthetic sets a CovBat whose score step was
deliberately wrong was not told from a sound one
([The disease check on synthetic sets](#the-disease-check-on-synthetic-sets)). It is reported so that the outcome
is not read as a statement about disease models.

**Reported regardless:**

- the flow and the batch counts of both samples; the three checks;
- every observed statistic (mean, lowest and highest repeat) for both methods, both classifiers, both samples;
- every permutation summary: mean, SD, 2.5th and 97.5th percentiles, lowest and highest, excess, both one-sided p;
- the reduction for both classifiers, each with the mean and SD of its paired permuted differences and both
  p-values; the share removed (forest); in the controls, CovBat's excess beside ComBat's 0.016 and 0.074, and
  whether the forest's is at most 0.037 (the first design's gate; not a gate here);
- the disease check: every number above, with the lowest and highest repeat;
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

### The reduction's own p-value: paired differences

Added on 14 December. First the calibration above was read again, with nothing new run: in each set the observed
difference (ComBat's statistic minus CovBat's) was placed among its 8 permuted differences. Where CovBat can remove
nothing, an observed difference above all 8 should happen in 1 set of 9.

**All participants:**

| Kind | Sets | Forest: SD of the permuted differences within a set | Forest: SD of the reduction between sets | Forest: observed above all 8 | Forest: below all 8 | Logistic: above / below all 8 |
|---|---|---|---|---|---|---|
| none | 20 | 0.008 | 0.008 | 2 | 0 | 1 / 1 |
| shape | 12 | 0.007 | 0.007 | 2 | 1 | 0 / 0 |
| scores | 12 | 0.012 | 0.019 | 12 | 0 | 1 / 1 |

- **The permutations measure the right noise.** Where CovBat can remove nothing (none and shape), the permuted
  differences inside one set spread as much as the reduction does between sets (0.008 and 0.007 in both columns).
- **Where CovBat can remove nothing, the paired p behaves as it should.** Forest: above all 8 in 4 of 32 sets
  (3.6 expected), below all 8 in 1. Logistic: above in 1, below in 1.
- **With a covariance signal of CovBat's own form the forest's difference is above all 8 in 12 of 12 sets,** by
  4 to 13 times the SD of the permuted differences.
- **In the controls the logistic's paired p is not usable:** the observed difference is above all 8 in 4 of 10 sets
  (none), 5 (scores) and 6 (shape), the same with and without anything to remove. The two methods' references
  differ there, as said above. The controls are not gated.

Then the whole reading was run with enough permutations for its p-values to apply (40 permutations, 3 repeats).
The 14 sets are the first 6, 4 and 4 of the calibration above, and their first 8 permutations are the same numbers
(checked: no difference):

| Kind | Sets | Forest excess after ComBat | Its p ≤ 0.05 | Forest reduction | SD of the permuted differences | "Lowered" p ≤ 0.05 | "Added" p ≤ 0.05, forest / logistic | Outcome |
|---|---|---|---|---|---|---|---|---|
| none | 6 | +0.008 (+0.003 to +0.021) | 1 of 6 | +0.007 (+0.002 to +0.013) | 0.008 | 0 of 6 | 0 / 0 | nothing to remove: 6 of 6 |
| scores | 4 | +0.133 (+0.089 to +0.175) | 4 of 4 | +0.090 (+0.061 to +0.128) | 0.010 | 4 of 4 | 0 / 1 | reduces: 4 of 4 |
| shape | 4 | +0.137 (+0.131 to +0.144) | 4 of 4 | +0.005 (−0.005 to +0.017) | 0.009 | 1 of 4 | 0 / 0 | no benefit shown: 4 of 4 |

With 40 permutations the smallest possible p is 0.024.

- **The reading gives the intended outcome in 14 of 14 sets,** with every condition applied by the script. Gates 2
  and 3 hold in all 14.
- **Each kind of p-value was significant once where its threshold said no, and the threshold decided:**
  - with nothing to find, the forest's excess after ComBat had p 0.024 in one set, at an excess of 0.021 (the floor
    is 0.04);
  - with a signal that is not covariance, the "lowered" p was 0.049 in one set, at a reduction of 0.017 (the
    threshold is 0.03);
  - with a covariance signal, the logistic's "added" p was 0.024 in one set, at a reduction of −0.017 (the
    threshold is −0.03).
- **The "lowered" p alone would be somewhat liberal for the forest.** Where CovBat could remove nothing (10 sets)
  the forest's reduction averaged +0.006, and it was above zero in all 6 sets of kind none (excess +0.008 after
  ComBat, 0.000 after CovBat). The p-value therefore does not replace the threshold. What it adds is protection if
  PPMI is noisier than the synthetic sets.
- **The logistic's excess is not a signal,** as the calibration above found: with nothing to find it was +0.031
  after ComBat and +0.034 after CovBat, with p ≤ 0.05 in 6 of 6 sets for both. The reading does not use it.
- **Share removed with a covariance signal:** 68 % (57 % to 73 %).

### The disease check on synthetic sets

Added on 14 December. All participants, 10 repeats as in the run; no permutations are needed. The generator's PD
effect was cut to a third (every volume 0.05 SD lower in PD), which puts the logistic classifier's within-batch
AUROC at 0.61. That level is an assumption ([Disclosure](#disclosure-what-is-already-known)). The forest finds
almost nothing in such a diffuse effect (0.52).

**CovBat as it is,** CovBat's AUROC minus ComBat's, mean and range over sets:

| Kind | Sets | Within batch, logistic | Within batch, forest | All rows, logistic | All rows, forest |
|---|---|---|---|---|---|
| none | 12 | −0.001 (−0.004 to +0.002) | 0.000 (−0.007 to +0.010) | −0.002 (−0.006 to +0.002) | +0.004 (−0.004 to +0.011) |
| scores | 12 | −0.001 (−0.007 to +0.003) | −0.003 (−0.014 to +0.008) | −0.002 (−0.007 to +0.004) | +0.002 (−0.014 to +0.017) |
| shape | 12 | −0.001 (−0.004 to +0.001) | −0.001 (−0.009 to +0.004) | −0.002 (−0.006 to +0.002) | +0.004 (0.000 to +0.010) |
| none, full PD effect | 8 | 0.000 (−0.003 to +0.002) | −0.001 (−0.003 to +0.004) | 0.000 (−0.003 to +0.003) | +0.001 (−0.004 to +0.005) |
| scores, full PD effect | 8 | −0.001 (−0.002 to +0.002) | −0.001 (−0.018 to +0.009) | 0.000 (−0.004 to +0.003) | +0.001 (−0.014 to +0.017) |
| shape, full PD effect | 8 | 0.000 (−0.003 to +0.002) | −0.004 (−0.014 to +0.004) | 0.000 (−0.003 to +0.003) | 0.000 (−0.006 to +0.006) |

"Full PD effect" is the generator's own (0.15 SD): the within-batch AUROC is then 0.89 (logistic) and 0.67 to 0.68
(forest). The last two rows were added after the dry run below, whose set is of that kind.

**A CovBat damaged on purpose** (kind none, 8 sets each). Before the fitted model is used, the score variance of
every batch and component is multiplied by a random factor, so that the score SDs are wrong by a typical factor of
1.35 or of 1.8:

| Damage (typical factor on the score SD) | Within batch, logistic | Within batch, forest | All rows, forest |
|---|---|---|---|
| none (the first row above) | −0.001 (−0.004 to +0.002) | 0.000 (−0.007 to +0.010) | +0.004 (−0.004 to +0.011) |
| 1.35 | −0.004 (−0.008 to +0.002) | +0.003 (−0.005 to +0.009) | +0.017 (+0.010 to +0.023) |
| 1.8 | −0.010 (−0.021 to −0.001) | +0.002 (−0.011 to +0.016) | +0.037 (+0.024 to +0.047) |

**A PD effect in covariance** (kind none, 8 sets): PD rows vary 35 % more than HC rows along the 10 leading shared
components, on top of the small shift. The forest can use that (within batch 0.62). After CovBat its within-batch
AUROC is 0.010 lower (−0.018 to +0.002) and the logistic's is unchanged (−0.001).

- **The check cannot serve as a gate.** Score SDs wrong by a factor of 1.8 lower the logistic's within-batch AUROC
  by 0.010, with a range that overlaps the range of CovBat as it is (down to −0.007). The forest, the classifier in
  which the benefit is measured, does not respond within batch at all.
- **CovBat as it is does not move the within-batch AUROC** in the 60 sets of the first table: at most 0.004 on
  average, for either classifier, whether or not there is batch signal for it to remove.
- **One cost is visible, and small.** Where PD and HC differ in how volumes vary together and the PD share differs
  by batch, CovBat scales the PD-heavy batches down and the forest loses about a twelfth of what it had above
  chance (0.010 of 0.123). Most single sets are inside the range of sets with no such effect, so the run could not
  show it.
- **The all-rows AUROC is where damage shows.** A damaged CovBat makes batches distinguishable, and because the PD
  share differs by batch the forest's all-rows AUROC rises (+0.017 and +0.037) while the within-batch one does
  not. With CovBat as it is the difference is +0.002 on average (−0.014 to +0.017).
- **Ranges used when the run is reported** (CovBat as it is: the 60 sets of the first table and the dry run's
  set): within batch −0.007 to +0.003 (logistic) and −0.018 to +0.010 (forest); all rows −0.007 to +0.004
  (logistic) and −0.017 to +0.017 (forest). A difference outside its range is named as such in the report. It
  changes no outcome. The ranges are a guide, not a limit: the dry run's set itself fell just below what the 60
  sets had given for the forest over all rows (−0.017 against −0.014).
- **Gates 2 and 3 on these 68 sets:** none fails for either method. Largest age difference after CovBat 0.080,
  largest PD − HC gap 0.072 (ComBat: 0.044 and 0.057).

An earlier probe (4 sets per condition, 3 repeats) gave the same picture and decided the change from gate to
reported number before this calibration was run.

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

One synthetic set (kind scores, seed 1, the generator's full PD effect; 215 HC and 908 PD) through the revised
script as it will run, with 30 permutations per sample in place of 500 and 1,000; 10 repeats, 15 workers, 964 s.
Run on 14 December. The batch statistics are those of the 13 December dry run to the last digit shown: the revision
did not change them. The reduction's p-values and the disease check are new.

- **Outcome: reduces the residual batch signal.** Every p of an excess is 0.032, the smallest that 30 permutations
  can give.
- **All participants, forest:** ComBat 0.616 (chance 0.499, excess +0.117); CovBat 0.577 (chance 0.550, excess
  +0.027); reduction +0.090, 77 % of ComBat's excess. The permuted differences have SD 0.0085, so the reduction is
  about 10 times its noise: "lowered" p 0.032, "added" p 1.000.
- **All participants, logistic:** ComBat 0.550 (chance 0.517, excess +0.033); CovBat 0.552 (chance 0.519, excess
  +0.032); reduction +0.001. Permuted differences SD 0.006; "lowered" p 0.48, "added" p 0.55.
- **Disease check, within batch:** logistic 0.897 after ComBat and 0.893 after CovBat (−0.003; repeats −0.005 to
  0.000); forest 0.651 and 0.639 (−0.012; repeats −0.042 to +0.010). Both differences are inside their ranges.
- **Disease check, over all rows:** logistic 0.887 and 0.881 (−0.006); forest 0.654 and 0.637 (−0.017). The
  forest's is just below anything the calibration sets gave (−0.014), and in a report it would be named as such.
- **Is that fall systematic? No.** Eight more sets of the same kind were run because of it. For the forest they
  gave −0.001 on average within batch (−0.018 to +0.009) and +0.001 over all rows (−0.014 to +0.017). The dry run's
  set is at the edge of that spread.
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
| **Harm** | Gate 2 or gate 3 fails; or CovBat added batch signal: for either classifier the reduction is below −0.03 **and** its "added" p is at most 0.05 |
| **Nothing to remove** | No harm, and the forest's excess after ComBat is not a signal: its one-sided p is above 0.05, or the excess is at most 0.04 |
| **Reduces the residual batch signal** | No harm, a signal after ComBat, and the forest's reduction is above 0.03, its "lowered" p is at most 0.05, **and** it is at least a third of ComBat's excess |
| **No benefit shown** | No harm, a signal after ComBat, and the reduction does not meet all three conditions |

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
- **Why the p-values as well.** The two ±0.03 thresholds assume that the reduction is as noisy in PPMI as in the
  synthetic sets (SD 0.008 between sets, with an assumed covariance structure). The paired permuted differences
  measure that noise in the run itself. If it is larger than assumed, the p-value is the stricter condition; if it
  is as assumed, the threshold is.
- **The same on both sides.** A fall and a rise of the batch signal need the same evidence. A reduction above 0.03
  whose "lowered" p is above 0.05 is "no benefit shown". A reduction below −0.03 whose "added" p is above 0.05 is
  not harm: it is reported with its p in the same sentence as the outcome.
- **No correction for two classifiers or for several conditions.** Each condition is read as written.
- **The disease check does not enter the outcome.** Its within-batch difference is reported beside the outcome for
  both classifiers, with the range that sound CovBat gave in synthetic sets
  ([below](#the-disease-check-on-synthetic-sets)), and is called "lower after CovBat" only outside that range.
- **The controls do not enter the outcome.** Their numbers are set beside the primary ones. If the two samples
  disagree in direction (CovBat lowers the forest's excess in one and raises it in the other), the report says so
  in the same sentence as the outcome.
- **CovBat's own remaining excess is reported with the outcome,** with its p. "Reduces" does not mean "removes".

## Consequences

- **Reduces the residual batch signal.** CovBat's status in [validation.md](validation.md) becomes "Validated
  within PPMI for one thing: it reduces what a forest can tell of the batch, and does not remove it", with the
  share removed and the remaining excess. [imaging.md](imaging.md) then says:
  - CovBat, fitted inside each training fold, is the option to use where a nonlinear model must not be able to tell
    PPMI's batches apart;
  - whether a disease model trained on pooled batches is better or worse for it has not been tested: the disease
    check's numbers are quoted, with the statement that the check could not detect a damaged CovBat on synthetic
    data;
  - the reduction may be of scanner differences or of differences in who was enrolled, and this analysis cannot
    say which.

  ComBat stays the default for comparisons of single volumes: there CovBat adds nothing that gates 2 and 3 measure.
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
- **It does not separate scanner from enrolment.** In the primary sample a batch can differ from another in its
  scanner or in which PD patients that PPMI phase enrolled. The permutations keep every batch's HC and PD counts,
  so the share of patients is part of the chance level; which patients they are is not. A reduction is therefore a
  reduction of batch signal of either origin. The controls are free of this and are reported beside the outcome,
  but they are too few to decide.
- **It does not test whether a disease model is better for CovBat.** The disease check is reported, and on synthetic
  data it could not tell a damaged CovBat from a sound one. The reason is in the method: within one batch, CovBat's
  step is a change of scale along fixed directions, which can be undone, so whatever separates PD from HC inside a
  batch is still there afterwards. What CovBat can change is how well one model fits all batches at once, and the
  check sees that only weakly. Predicting age or sex from held-out rows would not be a clean check either: both
  methods use the held-out rows' own age and sex to harmonise them.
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

From the dry run: 217 s per permutation with all participants and 52 s with the controls (medians, 15 workers),
after about 7 minutes for the observed statistics and the disease check. With 16 workers that is about 1.9 hours
for the 500 permutations of the primary sample and 0.9 hours for the 1,000 of the controls: **about 3 hours.** A
12 GB memory cap was enough.

## Analysis code

- `scripts/analyse_covbat_ppmi.py` (this analysis; `--synthetic` and `--calibrate` read nothing real);
- `tests/test_analyse_covbat_ppmi.py` (20 tests, synthetic only);
- `pie/imaging/covbat.py` and `tests/test_covbat.py` (8 tests, simulated data; the one against the authors' script
  needs a local copy of it);
- imported unchanged: `scripts/analyse_harmonisation_ppmi.py`, `scripts/analyse_harmonisation_permutation.py`,
  `pie/imaging/harmonize.py`.

sha256 at the freeze: in the run log.

## Before the freeze

All three items were settled on 14 December, before the freeze:

1. **Approval of this design,** given on 14 December for the design as revised, in particular:
   - the primary sample (all participants, not the controls of the frozen gate 1);
   - the four outcomes, "at least a third", and a p-value required on both sides of the reduction;
   - the disease check as a reported number, not a gate, and the weaker wording that follows a good outcome.
2. **The hashes** of the script, its tests, `covbat.py`, the three imported files and the two input result files,
   taken in a clean clone: in the [run log](#run-log).
3. **The comparison with the authors' own script**
   ([above](#what-covbat-does-and-what-pies-version-adds)).

## Run log

- 2026-12-14: **run once: no benefit shown; no harm.** Clean clone at `c53d94d`; the seven code hashes and the
  three input hashes re-checked at launch, as frozen. One go, no interruption: 10,909 s of compute (3 h 2 min) in a
  unit capped at 8 GiB on the ARM64 machine, 16 worker processes, peak memory 3.7 GiB. Deviations: none. sha256 of
  `covbat_result.json`: `74eef8f3e79a0ce039ba03660c5da3f4ba084c02d56fbff2d569487daffe054e`; of
  `covbat_permutations_all.csv`: `2b75aaaa765f79f955a448330fa0e1da6c542cfd0eb98cd1f53079c26d3e3547`; of
  `covbat_permutations_controls.csv`: `c3503c214a96c7d98c3f712070bde9d5b723394c02eb5c5cf4eea03d4f930f4e`.
  - **Flow,** as on 13 December. 2,382 participants with a T1. Usable baseline scan: 223 HC, 928 PD. Excluded for a
    missing batch label: 2 HC, 8 PD. In batches under 10 HC: 6 HC, 12 PD. Analysed: 215 HC and 908 PD in 9 batches,
    with the counts per batch of the [Sample](#sample) table in both samples.
  - **Checks before anything new,** all met.
    - ComBat's six numbers of 13 December came back (largest difference 0).
    - The baseline file is the one meant (ComBat's excess 0.016 and 0.074).
    - Putting the fitted effects back under the true labels returns the volumes: largest relative error 9e-13 with
      all participants (both methods) and 2e-15 in the controls (CovBat).
  - **Primary sample, all 1,123 participants; each method against its own model world** (500 permutations).
    Observed: mean of the 10 repeats, with the lowest and highest repeat.

    | Method, classifier | Observed | Null mean (SD) | 2.5th to 97.5th percentile | Lowest to highest | Excess | p (upper) | p (lower) |
    |---|---|---|---|---|---|---|---|
    | ComBat, logistic | 0.510 (0.505 to 0.513) | 0.490 (0.006) | 0.477 to 0.501 | 0.473 to 0.508 | +0.020 | 0.002 | 1.000 |
    | ComBat, forest | 0.616 (0.603 to 0.629) | 0.523 (0.010) | 0.505 to 0.544 | 0.492 to 0.556 | **+0.093** | 0.002 | 1.000 |
    | CovBat, logistic | 0.496 (0.487 to 0.502) | 0.478 (0.006) | 0.466 to 0.489 | 0.460 to 0.493 | +0.018 | 0.002 | 1.000 |
    | CovBat, forest | 0.623 (0.608 to 0.632) | 0.535 (0.009) | 0.517 to 0.554 | 0.511 to 0.560 | **+0.087** | 0.002 | 1.000 |

    No permuted value reaches its observed one in any row; 0.002 is the smallest p that 500 permutations can give.
  - **The reduction and its paired permuted differences** (ComBat's statistic minus CovBat's, same permuted
    labels).

    | Classifier | Observed difference | Permuted differences: mean (SD) | 2.5th to 97.5th percentile | Lowest to highest | Reduction | "Lowered" p | "Added" p |
    |---|---|---|---|---|---|---|---|
    | Logistic | +0.014 | +0.012 (0.005) | +0.001 to +0.022 | −0.002 to +0.027 | +0.003 | 0.309 | 0.693 |
    | Forest | −0.007 | −0.013 (0.007) | −0.026 to +0.001 | −0.032 to +0.011 | **+0.006** | 0.204 | 0.798 |

    - Of the 500 permuted differences, 154 (logistic) and 101 (forest) are at or above the observed one, and 346
      and 399 at or below.
    - **Share of the forest's excess removed: 6 %.**
  - **Reading, as frozen.**
    - **Harm: no.** Gates 2 and 3 hold (below). No batch signal was added: neither reduction is below −0.03.
    - **A signal after ComBat: yes.** The forest's excess is +0.093, above the 0.04 floor, with p 0.002.
    - **Reduced: no.** The forest's reduction is +0.006. None of the three conditions is met: it is not above
      0.03, its "lowered" p is 0.204, and it is 6 % of ComBat's excess, not a third.
    - **Outcome: no benefit shown.**
    - Reported with the outcome, as the reading requires:
      - CovBat's own remaining excess for the forest is +0.087 (p 0.002).
      - The disease check's within-batch differences are −0.003 (logistic) and −0.015 (forest), both inside the
        ranges that sound CovBat gave on synthetic sets.
      - The controls do not disagree in direction: there the forest's excess is 0.074 after ComBat and 0.060
        after CovBat.
  - **Secondary sample, the 215 controls; CovBat only** (1,000 permutations; no gate). Observed after ComBat: 0.391
    (0.379 to 0.406) and 0.516 (0.501 to 0.539), the 13 December values.

    | World, classifier | Observed | Null mean (SD) | 2.5th to 97.5th percentile | Lowest to highest | Excess | p (upper) | p (lower) |
    |---|---|---|---|---|---|---|---|
    | Model, logistic | 0.388 (0.368 to 0.410) | 0.398 (0.014) | 0.372 to 0.425 | 0.359 to 0.452 | −0.009 | 0.739 | 0.262 |
    | Model, forest | 0.577 (0.534 to 0.626) | 0.517 (0.017) | 0.484 to 0.553 | 0.464 to 0.573 | +0.060 | 0.001 | 1.000 |
    | Labels only, logistic | 0.388 | 0.332 (0.018) | 0.299 to 0.368 | 0.274 to 0.386 | +0.056 | 0.001 | 1.000 |
    | Labels only, forest | 0.577 | 0.508 (0.018) | 0.472 to 0.544 | 0.456 to 0.562 | +0.069 | 0.001 | 1.000 |

    - Beside ComBat's 0.016 (logistic) and 0.074 (forest): CovBat's −0.009 and +0.060.
    - The forest's excess is not at most 0.037 (the first design's gate; not a gate here).
    - The difference for the forest, 0.014, has no p-value of its own (paired differences are computed in the
      primary sample only) and is inside what synthetic control sets gave with nothing to remove (−0.019 to
      +0.041).
    - The labels-only world is reported and is not a reference, as in the baseline.
  - **Gates 2 and 3,** both methods side by side. ComBat's column is the 13 December result.

    | | Within batch, unharmonised | ComBat | CovBat | Bar |
    |---|---|---|---|---|
    | Age effect per decade, hippocampus (mm³) | −252.1 | −251.3 | −261.1 | |
    | relative difference | | 0.003 | **0.036** | 0.10 |
    | Age effect per decade, thalamus (mm³) | −783.6 | −776.7 | −784.0 | |
    | relative difference | | 0.009 | 0.001 | 0.10 |
    | Age effect per decade, lateral ventricles (mm³) | +6,388.7 | +6,418.0 | +6,420.0 | |
    | relative difference | | 0.005 | 0.005 | 0.10 |
    | PD − HC d, largest absolute difference from the within-batch estimate | | 0.027 (left cerebral white matter) | **0.030** (right precentral cortex) | 0.10 |
    | median absolute difference | | 0.004 | 0.006 | |
    | 95th percentile | | 0.016 | 0.014 | |
    | mean signed difference | | −0.003 | −0.004 | |
    | Median absolute d, diagnosis protected | 0.060 | 0.058 | 0.060 | |
    | Median absolute d, diagnosis not protected | | 0.057 | 0.056 | |

    - **Both gates hold after CovBat.** The hippocampal age effect moves by 3.6 % (0.3 % after ComBat); the other
      two as after ComBat.
    - CovBat's d differs from the within-batch estimate by −0.030 to +0.011 over the 91 volumes, and by more than
      0.05 in none ([every volume](#effect-sizes-for-every-volume-run-of-14-december-2026)).
  - **The disease check (reported, not a gate):** PD against HC from held-out rows, all 1,123 participants. Mean of
    the 10 repeats, with the lowest and highest repeat.

    | | Within batch | Over all rows |
    |---|---|---|
    | ComBat, logistic | 0.545 (0.534 to 0.558) | 0.543 (0.537 to 0.555) |
    | CovBat, logistic | 0.541 (0.532 to 0.556) | 0.540 (0.534 to 0.551) |
    | CovBat − ComBat, logistic | −0.003 (−0.007 to +0.001) | −0.003 (−0.006 to 0.000) |
    | ComBat, forest | 0.502 (0.480 to 0.518) | 0.526 (0.513 to 0.537) |
    | CovBat, forest | 0.487 (0.475 to 0.506) | 0.513 (0.502 to 0.525) |
    | CovBat − ComBat, forest | −0.015 (−0.031 to +0.007) | −0.013 (−0.029 to +0.005) |

    - All four differences are inside the ranges of sound CovBat on synthetic sets (within batch −0.007 to +0.003
      and −0.018 to +0.010; all rows −0.007 to +0.004 and −0.017 to +0.017). None is named "lower after CovBat".
    - **The check had little to measure.** From these volumes, with age, sex and eTIV removed, the classifiers
      barely tell PD from HC: 0.545 (logistic) and 0.502 (forest) within batch after ComBat. The synthetic sets
      assumed 0.61 or 0.89 for the logistic classifier, an assumption disclosed before the freeze; the real level is
      below both. The forest's difference is near the low end of its range and leaves it at 0.487, under 0.50.
  - **Components adjusted:** 53 (controls) and 61 (HC and PD, diagnosis protected) in the full fits; 50 to 52
    (median 51) in the controls' training folds and 61 or 62 with all participants. Variance share of the first
    ten (HC and PD): 19.3 %, 8.6 %, 5.5 %, 4.7 %, 3.7 %, 3.2 %, 3.1 %, 2.9 %, 2.4 %, 2.2 %.
  - **Rows the score step was not fitted on.**
    - All participants: their values correlate 0.996 with ComBat's (median over volumes; lowest 0.993, left
      cerebral white matter) and have the same variance (ratio 1.010; 0.990 to 1.026).
    - Controls: correlation 0.980 (lowest 0.969, left cerebral white matter); variance 6 % higher (3 % to 11 %).
  - **Seconds per permutation** (median; 16 workers): 218 with all participants (178 to 243) and 56 with the
    controls (47 to 64).
  - **What it shows.**
    - **The forest's batch signal after ComBat is there with all participants, and it is larger: 0.093 above
      chance** (controls: 0.074). Synthetic sets with nothing to find gave −0.014 to +0.027; sets with a signal
      sized like PPMI's gave 0.084 or more.
    - **CovBat does not remove it.** The reduction, 0.006, is smaller than the SD of its own permutation noise
      (0.007) and inside what synthetic sets gave where CovBat had nothing it could remove (up to 0.018). A
      covariance signal of CovBat's own form and of this size was reduced by 0.058 or more in 12 of 12 synthetic
      sets.
    - **So what the forest finds is, for the most part, not a difference between batches in variance along the
      pooled components.** It is a signal of another kind, or holds a covariance part much smaller than the one
      simulated. Which kind, this analysis does not say; and with patients in the sample it does not separate the
      scanner from who was enrolled in each phase.
    - **Raw scores would have misled.** After CovBat the forest's raw score is higher (0.623 against 0.616 with all
      participants; 0.577 against 0.516 in the controls), and so is its chance level (0.535 against 0.523; 0.517
      against 0.441). Read without the references, CovBat would look harmful; against them it changes nothing.
    - **The logistic classifier's excess is not read as a signal.** It is +0.020 after ComBat and +0.018 after
      CovBat, below the 0.025 to 0.045 that synthetic sets gave with nothing to find. Its p of 0.002 is what those
      sets gave too (p at most 0.05 in 6 of 6): the logistic reference is not exact with all participants, as
      stated before the freeze.
    - **No harm.** The age effects and the PD − HC differences are kept within the bars. CovBat moves them a
      little more than ComBat does (largest age difference 3.6 % against 0.9 %; largest d difference 0.030
      against 0.027).
    - **The disease check cannot add to this.** It was reported, not gated, because it could not detect a damaged
      CovBat on synthetic data; on PPMI there is also almost no disease signal in these volumes for a classifier
      to lose.
  - **Computed after the run from its own tables** (not pre-specified; nothing here enters the reading).
    - Monte Carlo error. Standard error of the null means: 0.0003 to 0.0004 with all participants, 0.0004 to
      0.0006 in the controls. First and last half of the permutations: ComBat 0.4895 and 0.4897 (logistic), 0.5229
      and 0.5229 (forest); CovBat 0.4777 and 0.4782, 0.5351 and 0.5358; paired differences +0.0118 and +0.0114
      (logistic), −0.0122 and −0.0129 (forest); controls 0.3975 and 0.3978 (logistic), 0.5164 and 0.5178 (forest).
    - The two methods' permuted values correlate 0.58 (logistic) and 0.76 (forest), which is why the paired
      difference is less noisy than either excess.
    - CovBat's d minus ComBat's d over the 91 volumes: −0.019 to +0.023, median absolute 0.005; the two sets of d
      correlate 0.996.
    - The run's log holds 13 warnings, all of one kind (pandas, about how a table was built); none concerns a
      fit.
  - **Consequences, as frozen for this outcome.**
    - CovBat stays an option in PIE, with the status "Evaluated on PPMI: no benefit shown". ComBat stays the
      default everywhere.
    - The forest's residual signal is less likely to be covariance along the pooled components. The
      documentation keeps saying that harmonised volumes are not scanner-free for a nonlinear model, now with the
      numbers for all participants.
    - ComBat's numbers in the primary sample (logistic 0.510, excess +0.020; forest 0.616, excess +0.093) go into
      the harmonisation row of validation.md. They are not a gate: the 13 December pass stands as frozen, on the
      controls.
    - Pooling with another cohort stays untested. A rerun with other settings is a new dated pre-registration.
- 2026-12-14: **frozen.** The design was approved the same day. No CovBat output, no classifier of diagnosis and
  nothing else from this script has been computed on real data. sha256 (files with LF line endings, as in the
  repository), taken in a clean clone at `d57d588`, the commit of the revision below:

  | File | sha256 | Note |
  |---|---|---|
  | `scripts/analyse_covbat_ppmi.py` | `e3ee3cde0fa0de9aa62fdaa33021f701c518c88c97c78a2aecf552f720ba6bc0` | this analysis |
  | `tests/test_analyse_covbat_ppmi.py` | `8440e6aeff92f4608928d0414865feb77c82625ee4b4a53c77b631c3ec17b7d0` | its tests: 20, synthetic only, all pass |
  | `pie/imaging/covbat.py` | `b5f332bb4871f5b425dc9d0e0e7afebfb837fe569dea933a687a1222086d662d` | the method; unchanged since 13 December |
  | `tests/test_covbat.py` | `7e2f8293bfb6328b16ac5d1f88e9baa132474870c9620bc39240af2d8d3e2867` | 8 tests, simulated data, all pass (with a local copy of the authors' script) |
  | `scripts/analyse_harmonisation_ppmi.py` | `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592` | imported; unchanged since its freeze on 15 October |
  | `scripts/analyse_harmonisation_permutation.py` | `02eebaf3c7f25558bb431d4b496d0e8f57eab1ea532716c18af63540de8dcc0e` | imported; unchanged since its freeze on 13 December |
  | `pie/imaging/harmonize.py` | `b67d0bb66da724fdf4b5fffe633b306a15a290c18e4cac8eb0bfeff8bf4f6245` | imported; unchanged since 15 October |
  | filled volume table of 13 December (private, on the ARM64 machine) | `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459` | input |
  | `harmonisation_result.json` of the 13 December run (private) | `e131f5623eb546b6eec7fcfe6b44f5fe3f426ef8e02d0cab76f7be1763139207` | ComBat's values to reproduce |
  | `permutation_result.json` of the 13 December run (private) | `a9c3dd4ed4327299573c88fc65188bd63eba2fa18b04a79dd681f01460e115d0` | ComBat's excess in the controls |
  | `requirements-imaging-aarch64.lock` | `2c48f76d4c0f06aba871df482eac8c4a918ee20a3fe6187f24eb8ce66a7145dc` | the environment |

  - **Settings:** 500 permutations with all participants and 1,000 with the controls (seeds 20261213 + i);
    10 repeats (seeds 20261015 + r); 16 worker processes, one thread each. Thresholds as in the script: a signal
    after ComBat above 0.04, a reduction outside ±0.03, a share of at least a third, p at most 0.05; gates 2 and 3
    at 0.10.
  - **Environment,** read from the one that will run it and equal to the lock file's: Python 3.12.3 on aarch64,
    numpy 2.3.5, pandas 3.0.3, scipy 1.15.3, scikit-learn 1.8.0, neuroCombat 0.2.12.
  - **Tests in the clean clone:** the 28 above and the 21 of the three imported files; all pass.
  - **Memory,** measured before the freeze on one synthetic set with 16 workers (32 permutations per sample; reads
    nothing real; 988 s): peak 3.5 GiB, with 5.3 GiB or more still free beside the machine's other workload. The
    run's unit is capped at 8 GiB, not the 12 GB of the dry run, so that it cannot crowd that workload. The
    synthetic pass was made from the clean clone and gave the dry run's numbers for the same set (outcome
    "reduces"; forest reduction +0.090).
  - **It runs once,** on the ARM64 machine, from the clean clone at the commit of this freeze. Its outputs stay on
    that machine.
- 2026-12-14: **draft revised; not frozen.** No real value computed: no CovBat output, no classifier of diagnosis.
  - Changes: a paired-permutation p-value for the reduction, required on both sides; a disease check, reported
    and not a gate; the comparison with the authors' own script; scanner against enrolment stated as a limit; the
    consequence of a "reduces" outcome reworded to claim less.
  - Authors' script (`Python/covbat.py`, sha256 `ef596d4a…ea18`, kept outside PIE) against PIE on four simulated
    sets: score step equal to 1e-13 SD; the two known details as described above.
  - Calibration of 13 December read again for the paired differences (44 + 30 sets; nothing new run).
  - New synthetic sets, all participants:
    - the disease check on 68 sets (10 repeats, no permutations), and on 8 of them with a CovBat damaged on
      purpose at two strengths;
    - the whole reading with 40 permutations on 14 sets: the intended outcome in 14 of 14.
  - Dry run with the revised script (kind scores, seed 1, 30 permutations per sample, 964 s): the batch statistics
    of the 13 December dry run unchanged; reduction +0.090 with "lowered" p 0.032 (forest) and +0.001 with p 0.48
    (logistic); PD against HC within batch 0.897 → 0.893 (logistic) and 0.651 → 0.639 (forest); outcome "reduces
    the residual batch signal".
  - The design changed twice more on synthetic results (5 and 6 of the
    [Disclosure](#disclosure-what-is-already-known)).
  - Tests: 8 of the module (one needs a local copy of the authors' script) and 20 of the script pass.
  - Synthetic outputs: `~/pie_validation/20261214_covbat/` on the ARM64 machine (`synthetic/cal2`,
    `synthetic/dry_run2`, `synthetic/probe`, `logs/`).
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

## Effect sizes for every volume (run of 14 December 2026)

PD − HC Cohen's d for each of the 91 volumes, from the run of 14 December 2026: the within-batch estimate on
unharmonised volumes (the reference of gate 3), after ComBat and after CovBat with diagnosis protected, and
CovBat's difference from the reference (bar 0.10 in absolute value). 215 HC and 908 PD. Group statistics only.

| Volume | Within batch, unharmonised | ComBat, diagnosis protected | CovBat, diagnosis protected | CovBat − within batch |
|---|---|---|---|---|
| Left Lateral Ventricle | +0.011 | −0.003 | −0.004 | −0.015 |
| Right Lateral Ventricle | +0.065 | +0.056 | +0.056 | −0.009 |
| Left Inf Lat Vent | +0.016 | −0.003 | +0.001 | −0.015 |
| Right Inf Lat Vent | +0.072 | +0.055 | +0.059 | −0.012 |
| Left Cerebellum White Matter | +0.084 | +0.083 | +0.091 | +0.007 |
| Right Cerebellum White Matter | +0.144 | +0.136 | +0.145 | 0.000 |
| Left Cerebellum Cortex | +0.066 | +0.067 | +0.073 | +0.007 |
| Right Cerebellum Cortex | +0.076 | +0.078 | +0.083 | +0.007 |
| Left Thalamus | +0.138 | +0.135 | +0.138 | 0.000 |
| Right Thalamus | +0.135 | +0.142 | +0.142 | +0.006 |
| Left Caudate | −0.081 | −0.086 | −0.094 | −0.013 |
| Right Caudate | −0.056 | −0.056 | −0.063 | −0.007 |
| Left Putamen | −0.082 | −0.086 | −0.095 | −0.013 |
| Right Putamen | −0.106 | −0.107 | −0.117 | −0.011 |
| Left Pallidum | +0.142 | +0.151 | +0.134 | −0.008 |
| Right Pallidum | +0.178 | +0.187 | +0.171 | −0.007 |
| Left Hippocampus | −0.028 | −0.023 | −0.018 | +0.010 |
| Right Hippocampus | −0.017 | −0.011 | −0.009 | +0.007 |
| Left Amygdala | −0.110 | −0.107 | −0.117 | −0.006 |
| Right Amygdala | −0.081 | −0.072 | −0.085 | −0.003 |
| Left Accumbens area | +0.144 | +0.122 | +0.130 | −0.014 |
| Right Accumbens area | +0.119 | +0.112 | +0.113 | −0.006 |
| Left VentralDC | +0.105 | +0.108 | +0.107 | +0.002 |
| Right VentralDC | +0.112 | +0.113 | +0.113 | +0.001 |
| Left Cerebral White Matter | +0.070 | +0.043 | +0.065 | −0.005 |
| Right Cerebral White Matter | +0.050 | +0.027 | +0.049 | 0.000 |
| 3rd Ventricle | −0.006 | −0.015 | −0.010 | −0.004 |
| 4th Ventricle | −0.015 | −0.022 | −0.022 | −0.006 |
| Brain Stem | +0.252 | +0.244 | +0.250 | −0.002 |
| ctx lh caudalanteriorcingulate | −0.019 | −0.019 | −0.025 | −0.006 |
| ctx lh caudalmiddlefrontal | +0.010 | +0.003 | +0.004 | −0.006 |
| ctx lh cuneus | +0.029 | +0.027 | +0.019 | −0.010 |
| ctx lh entorhinal | +0.049 | +0.044 | +0.047 | −0.003 |
| ctx lh fusiform | −0.007 | +0.003 | −0.003 | +0.004 |
| ctx lh inferiorparietal | −0.068 | −0.078 | −0.069 | −0.001 |
| ctx lh inferiortemporal | −0.199 | −0.203 | −0.207 | −0.008 |
| ctx lh isthmuscingulate | +0.117 | +0.115 | +0.113 | −0.004 |
| ctx lh lateraloccipital | −0.118 | −0.121 | −0.125 | −0.007 |
| ctx lh lateralorbitofrontal | −0.077 | −0.078 | −0.074 | +0.003 |
| ctx lh lingual | +0.029 | +0.028 | +0.023 | −0.006 |
| ctx lh medialorbitofrontal | −0.188 | −0.190 | −0.184 | +0.004 |
| ctx lh middletemporal | −0.044 | −0.047 | −0.042 | +0.002 |
| ctx lh parahippocampal | −0.063 | −0.064 | −0.060 | +0.004 |
| ctx lh paracentral | +0.149 | +0.147 | +0.137 | −0.012 |
| ctx lh parsopercularis | −0.005 | −0.007 | −0.008 | −0.003 |
| ctx lh parsorbitalis | −0.009 | −0.023 | −0.007 | +0.002 |
| ctx lh parstriangularis | −0.021 | −0.028 | −0.036 | −0.014 |
| ctx lh pericalcarine | +0.014 | +0.011 | +0.009 | −0.005 |
| ctx lh postcentral | +0.062 | +0.053 | +0.050 | −0.012 |
| ctx lh posteriorcingulate | +0.056 | +0.060 | +0.058 | +0.001 |
| ctx lh precentral | +0.103 | +0.102 | +0.083 | −0.020 |
| ctx lh precuneus | +0.034 | +0.035 | +0.032 | −0.002 |
| ctx lh rostralanteriorcingulate | −0.127 | −0.132 | −0.138 | −0.010 |
| ctx lh rostralmiddlefrontal | −0.053 | −0.058 | −0.056 | −0.003 |
| ctx lh superiorfrontal | +0.003 | +0.002 | −0.008 | −0.011 |
| ctx lh superiorparietal | −0.080 | −0.083 | −0.090 | −0.010 |
| ctx lh superiortemporal | −0.057 | −0.049 | −0.050 | +0.007 |
| ctx lh supramarginal | +0.002 | 0.000 | +0.001 | −0.001 |
| ctx lh transversetemporal | +0.134 | +0.124 | +0.128 | −0.006 |
| ctx lh insula | −0.047 | −0.047 | −0.052 | −0.004 |
| ctx rh caudalanteriorcingulate | −0.043 | −0.038 | −0.049 | −0.006 |
| ctx rh caudalmiddlefrontal | −0.053 | −0.060 | −0.064 | −0.011 |
| ctx rh cuneus | +0.009 | +0.012 | +0.005 | −0.004 |
| ctx rh entorhinal | −0.036 | −0.036 | −0.042 | −0.006 |
| ctx rh fusiform | −0.090 | −0.089 | −0.086 | +0.004 |
| ctx rh inferiorparietal | +0.017 | +0.002 | +0.014 | −0.003 |
| ctx rh inferiortemporal | −0.139 | −0.130 | −0.138 | 0.000 |
| ctx rh isthmuscingulate | +0.149 | +0.140 | +0.144 | −0.005 |
| ctx rh lateraloccipital | −0.059 | −0.056 | −0.059 | −0.001 |
| ctx rh lateralorbitofrontal | +0.022 | +0.026 | +0.029 | +0.007 |
| ctx rh lingual | +0.018 | +0.020 | +0.011 | −0.007 |
| ctx rh medialorbitofrontal | −0.080 | −0.080 | −0.083 | −0.004 |
| ctx rh middletemporal | +0.011 | +0.011 | +0.012 | +0.002 |
| ctx rh parahippocampal | −0.126 | −0.126 | −0.135 | −0.009 |
| ctx rh paracentral | +0.075 | +0.075 | +0.067 | −0.009 |
| ctx rh parsopercularis | −0.168 | −0.167 | −0.162 | +0.006 |
| ctx rh parsorbitalis | +0.033 | +0.037 | +0.044 | +0.011 |
| ctx rh parstriangularis | +0.022 | +0.024 | +0.018 | −0.004 |
| ctx rh pericalcarine | −0.007 | −0.013 | −0.018 | −0.010 |
| ctx rh postcentral | +0.018 | +0.012 | +0.007 | −0.011 |
| ctx rh posteriorcingulate | +0.060 | +0.062 | +0.064 | +0.004 |
| ctx rh precentral | +0.102 | +0.090 | +0.072 | −0.030 |
| ctx rh precuneus | +0.066 | +0.071 | +0.064 | −0.002 |
| ctx rh rostralanteriorcingulate | −0.168 | −0.169 | −0.179 | −0.010 |
| ctx rh rostralmiddlefrontal | −0.051 | −0.060 | −0.062 | −0.011 |
| ctx rh superiorfrontal | −0.031 | −0.035 | −0.040 | −0.009 |
| ctx rh superiorparietal | −0.033 | −0.035 | −0.042 | −0.009 |
| ctx rh superiortemporal | −0.108 | −0.110 | −0.110 | −0.002 |
| ctx rh supramarginal | +0.009 | −0.004 | −0.003 | −0.012 |
| ctx rh transversetemporal | +0.024 | +0.009 | +0.017 | −0.007 |
| ctx rh insula | −0.051 | −0.043 | −0.046 | +0.005 |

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
