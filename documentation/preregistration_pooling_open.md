# Pre-registration: pooling T1 volumes across cohorts, on open data (IXI and two OpenNeuro datasets with PPMI)

**Status: RUN ONCE 2026-12-14. VALIDATED ON OPEN DATA: all four gates hold** (every number in the
[run log](#run-log)). A residual batch signal is detected for the random forest, inside the bar and the allowance.
Frozen 2026-12-14, before any volume of an IXI scan was read and before any harmonisation across cohorts was
computed on real values. Not to be run again: a rerun is a new, dated pre-registration. What had been seen before
the freeze is listed under [Disclosure](#disclosure-what-has-already-been-seen).

## Why

PIE is meant to pool T1 volumes across the MRI CSF-SAA consortium (PPMI, ADNI, BEAT-PD, PPP, Stanford). So far:

- **Within PPMI** the spline-age ComBat of `harmonize.combat` passed its pre-registered test across PPMI's nine
  acquisition batches (13 December, [preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md)).
- **Outside PPMI** PIE's volumes hold up on two open datasets (13 December,
  [preregistration_bids_public.md](preregistration_bids_public.md)), but that test did not harmonise anything.
- **Pooling across cohorts is untested.** ADNI needs a data use agreement that is not in place.

This test uses open data as the stand-in. IXI is a public set of healthy adults scanned at three London sites on
three different systems, two of them 1.5 T; the two OpenNeuro Parkinson's datasets of 13 December add two more sites
with patients. Pooled with PPMI's nine batches that gives 14 batches in four cohorts.

It is a harder case than PPMI's own batches: other protocols, an earlier decade, other populations, cohorts with
controls only, and no shared acquisition standard. It asks the same three questions as the PPMI test, plus one:

1. **After harmonisation, can a classifier still tell which batch a control comes from?**
2. **Can it tell a PPMI control from an outside control?** (new)
3. **Are the controls' age effects kept?**
4. **Are PD − HC differences left as they are within batches?**

## Disclosure: what has already been seen

- **PPMI:** every result of 13 and 14 December on the same 215 controls and 908 patients (batch classifiers before
  and after ComBat, their chance levels, CovBat, age effects, PD − HC differences).
- **ds000245 and ds005892:** their volumes were computed on 13 December. Seen: agreement with others' FreeSurfer,
  age effects, PD − control differences in four structures per dataset, and their controls' z-scores under norms
  fitted on PPMI's controls **without harmonisation** (median |mean z| 0.33 and 0.18 over 15 structures; thalamus
  −0.6 and +0.7 SD). No harmonisation that includes them has been computed.
- **IXI:** in October, CAT12 measures of the nucleus basalis in the 274 participants aged 50 or more (age
  correlation, left/right ratio, by site; [preregistration_ch4_v2.md](preregistration_ch4_v2.md)). No FastSurfer
  output of an IXI scan existed before 14 December.
- **A pilot of three IXI scans** (14 December, before the freeze): the first participant the sample rule selects at
  each site, through PIE's two commands, to learn whether IXI's files are read at all. Looked at, as counts and
  flags only: 3 of 3 indexed, segmented, QC-passed and with an eTIV; no failure line; the scanner fields PIE
  read; that this script's loader returns three complete rows in three batches (247 s of compute). **No volume
  and no eTIV value was read or compared.** The three are processed again with everyone else in the run.
- **Counts in the Sample section** come from ages, sex, group labels and file names only.
- **Synthetic data:** the calibration and dry runs described under
  [Synthetic calibration](#synthetic-calibration-before-the-freeze). Every value and label in them is generated.

## Sample

| Cohort | Batches | Controls | PD | Source |
|---|---|---|---|---|
| PPMI | 9 (vendor × protocol phase × field strength) | 215 | 908 | The sample of the 13 December test, by its own loader, from the same table |
| IXI | 3: Guy's Hospital (Philips 1.5 T), Hammersmith Hospital (Philips 3 T), Institute of Psychiatry (GE 1.5 T) | 170, 87, 17 | 0 | `IXI-T1.tar` and the demographics sheet (brain-development.org, CC BY-SA 3.0) |
| ds000245 | 1 (Siemens Verio 3 T) | 15 | 30 | OpenNeuro, CC0; PIE's output of 13 December |
| ds005892 | 1 (Siemens TrioTim 3 T) | 22 | 33 | OpenNeuro, CC0; PIE's output of 13 December |
| **Planned** | **14** | **526** | **971** | |

Rules, fixed now:

- **PPMI: unchanged.** Each participant's earliest QC-passing, real-dated T1; healthy controls and PD; the nine
  batches with at least 10 controls. Its 31 controls under 50 stay.
- **Outside PPMI: participants aged 50 or more**, with a recorded sex, a group (control or PD) and a complete row
  from PIE: a segmentation passing `QC["t1"]`, a FreeSurfer eTIV and all 91 volumes.
  - **Why 50.** The gates were written for batches of similar age: the classifiers see volumes adjusted for age
    with a quadratic, and the age gate compares linear slopes. IXI runs from 20 to 86 years and PPMI's controls
    are 61.6 ± 11.7 (31 to 83). At 50 or more, IXI's three sites average 63.5, 62.8 and 67.5 years. The same bar
    was used for IXI in October. All 100 participants of the two OpenNeuro datasets are 52 or older.
  - **IXI's sheet** lists some participants twice; the first row counts, as in October. Of 581 participants with
    a T1, 563 have an age and a sex, and 274 of those are 50 or older.
- **Batches:** PPMI's label as on 13 December; `IXI|Guys`, `IXI|HH`, `IXI|IOP`; `ds000245`; `ds005892`.
- **At least 10 controls per batch**, as on 13 December. A smaller batch is excluded with its patients and counted.
- **Whatever PIE completes is the sample.** No scan is excluded by hand. If IXI loses scans to QC, the counts
  above shrink and are reported; nothing else changes.

## Processing of IXI (fixed)

IXI ships NIfTI files, not BIDS. `scripts/ixi_to_bids.py` checks the archive's sha256 (the one recorded on
15 October), copies the selected participants' images byte for byte into a BIDS folder, and writes a sidecar with
the site's vendor and field strength as IXI documents them, and `participants.tsv`. Then PIE's own two commands,
as on 13 December, at the freeze commit:

```bash
python scripts/ixi_to_bids.py --tar IXI-T1.tar --demographics IXI.csv --out <data>/ixi
python -m pie.imaging.run --zips <data>/ixi --work-dir <work>/ixi --workers 2 --threads 4
python -m pie.imaging.run --zips <data>/ixi --work-dir <work>/ixi --workers 4 --threads 2 --etiv
```

- **`IXI.csv`** is the first sheet of `IXI.xls` written out cell by cell, because the run environment has no reader
  for the old Excel format. Both files' sha256 are in the freeze entry.
- **Software:** FastSurfer at the pinned commit `d0d7d39` on the GPU, conformed to 1 mm as for every PIE scan;
  FreeSurfer 7.4.1 for the eTIV step; the aarch64 lock file's Python environment.
- **One pass.** A scan that fails is a failure and is counted. The only re-attempt allowed is after a machine
  event (standby, a killed unit), logged in the run log before the re-attempt.
- **ds000245 and ds005892 are not processed again:** their tables of 13 December are read (sha256 in the freeze
  entry).

## Method

Everything of 13 December is kept: the 91 FastSurfer volumes, `harmonize.combat(df, features, "batch", ["age",
"sex", "eTIV"])` with age as a cubic B-spline, the two fixed classifiers (multinomial logistic regression;
random forest, 500 trees), 10 repeats of stratified 5-fold cross-validation with seeds 20261015 + r.

**The frozen test, as it is.** `scripts/analyse_harmonisation_ppmi.py` is imported unchanged and its `analyse` is
called on the pooled sample. That gives gate 2 and the batch scores of gate 1. This script's own fold loop
must reproduce those batch scores before any permutation starts, or it stops.

**Gate 3, with the harmonisation's age term** (changed before the freeze, on synthetic data only). The frozen gate
compares two regressions per volume: within batch on the volumes as they are, and without batch terms on the
volumes harmonised with diagnosis protected. Both fit a straight line for age. That did no harm within PPMI, where
every batch holds patients and controls of similar ages. Here the control-only cohorts are aged 50 or more, so
the pooled controls and the pooled patients differ in age make-up; what a straight line misses of the age effect
then lands on the group term of the regression without batch terms, and the gap grows although nothing was
inflated ([synthetic check](#synthetic-calibration-before-the-freeze)). In this test both regressions use the
harmonisation's own age term (cubic B-spline, 4 df). The rows, sex and eTIV, the definition of d, the statistic
(largest absolute gap over the 91 volumes) and the bar (0.10) are the frozen gate's. The frozen gate's own number
is reported beside it and decides nothing.

**Gate 1c, the cohort.** In the same folds, after the same in-fold ComBat (by batch) and the same adjustment for
age, age², sex and eTIV, a second classifier of each kind is trained to tell PPMI's controls from the outside
controls. Its out-of-fold AUROC is averaged over the same 10 repeats.

- **These classifiers are trained and scored on controls aged 50 or more**, the age range every cohort has (495 of
  the 526 planned). Only PPMI has younger controls; telling one of those from an outside control is telling
  age. The younger controls stay in everything else: the ComBat fits, the age adjustment, gate 1, gate 2, gate 3.

**The chance level.** On 13 December the fold-wise procedure turned out to score below 0.50 when there is nothing to
find, so each score is read against its own reference
([preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md)), built the same way:

1. ComBat is fitted once on all analysed controls.
2. The batch labels are permuted.
3. Each batch's fitted shift and scale is put back according to the permuted label, and the cohort follows the
   label. The data then hold batch effects of realistic size, of exactly the form ComBat removes, and nothing else
   that follows the label.
4. The four scores are computed as on the real data.

One thing differs from 13 December, because the cohorts differ in who they hold (IXI's selected participants are
38 % male against 59 % of PPMI's controls, and only PPMI has controls under 50):

- **Reference (gates):** labels are permuted **within age band and sex** (under 50, 50 to 59, 60 to 69, 70 or
  more; 8 strata), 500 permutations, seeds 20261214 + i. Age and sex differences between batches therefore stay
  in the reference, and a classifier that reads a trace of age from the volumes is not counted as a batch signal.
- **Reported:** labels permuted freely, as on 13 December, 200 permutations with the same seeds.

**Norms across cohorts (reported, no gate).** In the folds of the first repeat, a normative model (age, age², sex,
eTIV; the 15 structures of the BIDS test) is fitted on the training fold's PPMI controls and scores every held-out
control, once on the volumes as they are and once after in-fold ComBat. Per batch and cohort: the median and
largest |mean z| over the 15 structures and the median SD of z. With n controls, a batch that fits the norms
perfectly still shows a median |mean z| of about 0.67 / √n.

## Gates

| Gate | Statistic | Threshold |
|---|---|---|
| 1. Batch removed (controls) | Macro one-vs-rest AUROC of predicting the batch from harmonised volumes, out of fold, mean of 10 repeats | **≤ 0.60, and ≤ 0.10 above the reference mean, for both classifiers** |
| 1c. Cohort removed (controls aged 50 or more) | AUROC of telling PPMI from outside, same folds and steps | **≤ 0.65, and ≤ 0.10 above the reference mean, for both classifiers** |
| 2. Age kept (controls) | Age β per decade of bilateral hippocampus, thalamus and lateral ventricles, harmonised, against the unharmonised within-batch estimate | **relative difference ≤ 0.10 for all three** |
| 3. Group differences kept | PD − HC Cohen's d per volume with diagnosis protected, against the unharmonised within-batch estimate; age as a spline in both | **\|difference\| ≤ 0.10 for all 91** |

- **Why both conditions for gates 1 and 1c.** The 0.10 allowance is the frozen test's bar of 0.60 counted from the
  measured chance level instead of an assumed 0.50.
  - The chance level can lie below 0.50 (0.375 and 0.441 on 13 December). A fixed bar alone is then too lenient.
  - It can also lie far above 0.50. On synthetic sets where the outside cohorts' volumes are skewed, the forest
    scores about 0.75 in the reference itself, because imperfectly removed batch effects are easy to read in
    heavy-tailed data. The allowance alone would then pass a forest that tells the batch at 0.85
    ([synthetic calibration](#synthetic-calibration-before-the-freeze)). A high chance level earns no room above
    the bar.
- **The two bars.** 0.60 for the batch scores is the frozen test's. The cohort scores get 0.65: on synthetic sets
  with nothing to find they average 0.53 (logistic) and 0.575 (forest), not 0.50, and reach 0.61; the in-fold
  fit leaves a small trace of its own in data with many small batches. At 0.60 one clean set in eight would fail.
- **The frozen test's own gate 3** (straight line for age) is reported and decides nothing here.
- **Gate 3** uses the patients of PPMI and of the two OpenNeuro datasets (971 planned) and the controls of all 14
  batches. IXI's batches hold controls only, the situation of a consortium cohort without patients.

## Outcomes (fixed now)

| Outcome | Rule | What PIE's documents will say |
|---|---|---|
| **Validated on open data** | All four gates hold | T1 volumes harmonised with spline-age ComBat pooled across four cohorts and 14 batches: batch and cohort scores inside the bar and the allowance, age effects and PD − HC differences kept. Limits as listed below |
| **Validated for location and scale only** | The only scores above the bar or the allowance are random-forest scores (batch, cohort or both); gates 2 and 3 hold | Pooled volumes may serve group comparisons with the outcome protected, normative z-scores and linear models. A nonlinear model can tell the cohort, so a classifier trained on pooled cohorts needs a cohort-aware evaluation (for example leave-one-cohort-out) |
| **Not validated** | A logistic score above the bar or the allowance, or gate 2 or gate 3 fails | ComBat is not used to pool PIE's volumes across cohorts until the failure is understood. The failing gate is named. PPMI's own result of 13 December stands |

A residual signal is called **detected** for a score with one-sided p ≤ 0.05 against the reference and an excess
above 0.03 (cohort forest: 0.05), more than any clean synthetic set gave. That is reported with every outcome and
changes none of them.

No threshold, sample rule, feature list or classifier changes after the freeze. A rerun is a new, dated
pre-registration: the script refuses to write a second result. ComBat stays PIE's default on every outcome.

## Reported regardless

- **The flow, as counts:** per dataset and batch, participants with a T1, complete rows, the age rule, controls and
  patients used; IXI's failures.
- **Every score** unharmonised and harmonised, with its lowest and highest repeat; the logistic scores from age,
  sex and eTIV alone.
- **Both references** for each of the four scores: mean, SD, 2.5th to 97.5th percentile, the excess, the one-sided p.
- **The frozen test's full output:** the three age βs per structure, the PD − HC d of every volume (within batch,
  protected, unprotected; straight line for age), the confounding report (counts, PD share and covariate means
  per batch, flagged batches).
- **Gate 3 per volume:** the two d values with the spline age term, the largest and the median gap.
- **Norms across cohorts**, per batch and cohort, before and after harmonisation.
- **Run times** and anything that went wrong.

## What this test does not show

- **ADNI, or a cohort whose label is entangled with cohort** (SAA is positive in about 88 % of PPMI's PD and about
  22 % of ADNI). Here diagnosis is the label, and IXI simply has no patients.
- **Scanner against population.** IXI's volunteers were scanned in London in the mid-2000s. ComBat removes any
  difference between a batch's controls and the pool, whether it comes from the scanner or from who was scanned,
  and this test cannot tell the two apart.
- **Machine against cohort.** PPMI's volumes were computed on the x86-64 laptop, the outside volumes on the ARM64
  machine. The platform check found differences of at most 0.2 %, far below a site effect, but machine and cohort
  are not separated here.
- **Patients outside PPMI** number 63, in two sites. Gate 3 is mostly a test of what control-only cohorts do to
  PPMI's own PD − HC differences. It compares effect sizes, not their uncertainty: p-values from pooled data
  harmonised with the outcome protected can still be too small (Nygaard 2016).
- **eTIV** is a covariate and is not harmonised. The reference keeps each batch's make-up by age band and sex, not
  by eTIV: where volumes do not follow eTIV on a straight line, a difference in eTIV between cohorts leaves a
  trace that counts as signal here.
- **Ages under 50** outside PPMI, other modalities, change over time, cortical thickness.

## Synthetic calibration (before the freeze)

Everything in this section is generated data of the planned shape: 14 batches in four cohorts, 526 controls and
971 patients, IXI without patients, outside participants aged 50 or more and PPMI's from 30. Every batch has a
shift and a scale in every volume, larger outside PPMI; patients differ from controls by 0.15 SD in every volume.

| Kind of set | What is in it | What the test should say |
|---|---|---|
| Clean | Nothing but what ComBat models | Validated |
| Skewed | Outside PPMI the noise of every volume is skewed: a difference of shape, which ComBat leaves | Location and scale only |
| Curved | A strongly curved age effect and nothing else | Validated: there is nothing of the scanner to find |

### What it changed in the design

1. **Gate 3's age term.** With the frozen gate's straight line for age the largest gap was 0.048 to 0.078 on eight
   clean sets and 0.102 to 0.116 on four curved sets: a fail where nothing is inflated. The group coefficient of
   the regression without batch terms moved, the residual SD did not. With the harmonisation's spline in both
   regressions the largest gap is 0.020 to 0.034 on all sixteen sets. The revised gate still sees a real
   distortion: ComBat fitted without protecting diagnosis gives 0.13 to 0.14 on four sets (the control-only
   cohorts pull the group difference from 0.15 to 0.085 SD).
2. **A bar beside the allowance.** In the skewed sets the forest tells the batch at 0.85 and the cohort at 1.00.
   Its reference scores 0.77 and 0.73, so the excess over chance is 0.085 for the batch, inside the allowance.
   The reference deals the skewed rows out to every label, and in heavy-tailed data the small errors of an in-fold
   fit are easy for a forest to read (within the truly skewed rows it told the shuffled cohort label at 0.87).
3. **Cohort classifiers on controls aged 50 or more.** Decided on principle, since only PPMI has younger controls.
   On the curved sets it made little difference: the cohort forest's excess was 0.015 on average with all
   controls and 0.023 with those aged 50 or more.
4. **The cohort bar at 0.65 and the cohort forest's detection floor at 0.05,** from the clean sets below.

### The final design on synthetic sets

Twelve permutations per reference and set; the chance level of a set is therefore known to about ±0.01.

| Kind (sets) | Score | Observed, mean (range) | Chance, mean | Excess, mean (range) | Excess, labels permuted freely |
|---|---|---|---|---|---|
| Clean (8) | Batch, logistic | 0.458 (0.454 to 0.463) | 0.456 | +0.003 (−0.002 to +0.007) | +0.002 |
| | Batch, forest | 0.490 (0.477 to 0.504) | 0.480 | +0.010 (−0.004 to +0.021) | +0.014 |
| | Cohort, logistic | 0.532 (0.506 to 0.560) | 0.523 | +0.009 (+0.001 to +0.025) | +0.002 |
| | Cohort, forest | 0.575 (0.547 to 0.612) | 0.559 | +0.015 (−0.018 to +0.045) | +0.035 |
| Curved (4) | Batch, logistic | 0.457 (0.452 to 0.461) | 0.455 | +0.002 (−0.000 to +0.004) | +0.001 |
| | Batch, forest | 0.490 (0.488 to 0.492) | 0.484 | +0.006 (+0.004 to +0.008) | +0.013 |
| | Cohort, logistic | 0.530 (0.512 to 0.557) | 0.519 | +0.011 (+0.002 to +0.020) | +0.001 |
| | Cohort, forest | 0.574 (0.549 to 0.602) | 0.552 | +0.023 (−0.001 to +0.050) | +0.035 |
| Skewed (2) | Batch, logistic | 0.454 (0.453 to 0.456) | 0.460 | −0.005 | −0.004 |
| | Batch, forest | 0.851 (0.850 to 0.852) | 0.766 | +0.085 (+0.083 to +0.087) | +0.087 |
| | Cohort, logistic | 0.522 (0.516 to 0.528) | 0.516 | +0.007 (+0.004 to +0.009) | −0.010 |
| | Cohort, forest | 0.999 (0.998 to 1.000) | 0.733 | +0.266 (+0.262 to +0.270) | +0.253 |

- **Gates 1 and 1c:** every clean and curved set is inside both bars and the allowance. Every skewed set fails
  both forests on the bar and passes both logistic scores.
- **The reference within age band and sex** tracks the cohort forest better than free permutation where age leaves
  a trace (curved sets: +0.023 against +0.035) and on clean sets (+0.015 against +0.035).
- **Gate 2:** the largest relative difference of an age effect over the sixteen sets of the first pass is 0.028
  (bar 0.10).
- **Detection floors:** the largest excess on a clean set is 0.007, 0.021, 0.025 and 0.045 for the four scores;
  the floors are 0.03, 0.03, 0.03 and 0.05.

### Full dry runs of the script

Seed 1, the whole script as frozen, 24 permutations per reference (so no p below 0.04). Scores are unharmonised →
harmonised, with the chance level and the excess in brackets.

| | Clean set | Skewed set |
|---|---|---|
| Batch, logistic | 1.000 → 0.467 (0.462; +0.005) | 1.000 → 0.463 (0.459; +0.004) |
| Batch, forest | 0.998 → 0.501 (0.482; +0.019) | 0.998 → 0.849 (0.755; +0.094) |
| Cohort, logistic | 0.989 → 0.549 (0.540; +0.009) | 0.987 → 0.558 (0.537; +0.021) |
| Cohort, forest | 0.997 → 0.513 (0.548; −0.035) | 1.000 → 0.999 (0.737; +0.262) |
| Age effects, largest relative difference | 0.016 | 0.013 |
| PD − HC, largest gap (with the frozen gate's straight line) | 0.024 (0.056) | 0.023 (0.051) |
| Outcome | Validated | Validated for location and scale only |

These numbers describe the generator, nothing else.

### What the calibration does not show

- The generator is simple: independent noise per volume, the same shift and scale structure everywhere. Real
  volumes are correlated and real batch effects are not drawn from one distribution.
- Eight clean sets cannot give a false-alarm rate. They show that the bars and floors are not inside the range
  of sets with nothing to find.
- A first pass (16 sets) ran with the cohort classifiers on all controls; its batch scores are identical to the
  ones above, as they must be.

## Where it runs

On the ARM64 machine (Surface, WSL2 Ubuntu 24.04 aarch64), as part of this pre-registration:

- FastSurfer segmentation there agrees with the laptop (platform check 1, 12 December).
- The eTIV step there reproduces the laptop's eTIV on folders the laptop segmented (platform check 2, 13 December).
  On folders segmented there it agreed with others' FreeSurfer 6 eTIV at r 0.999, −0.2 % (BIDS test, 13 December).

## Deviations policy

Any departure from this document is written in the run log before the step it concerns, with its reason. A scan
re-attempted after a machine event is named there first. A bug fix that changes no rule, threshold or statistic is a
logged deviation with new hashes and a new synthetic dry run. Anything else is a new pre-registration.

## Analysis code

- `scripts/ixi_to_bids.py`: IXI's archive as a BIDS folder. `tests/test_ixi_to_bids.py`: 4 tests on a fake archive.
- `scripts/analyse_pooling_open.py`: the pooled sample, the four scores, both references, the reading, the norms
  (`--synthetic` for the dry run, `--calibrate` for the synthetic sets). `tests/test_analyse_pooling_open.py`:
  11 tests on synthetic data, among them that the fold loop gives the frozen batch statistic exactly, that the
  cohort classifiers see only controls aged 50 or more, that the reference keeps each stratum's labels, each
  outcome of the reading, and gate 3's age term.
- Imported unchanged: `scripts/analyse_harmonisation_ppmi.py`, `scripts/analyse_harmonisation_permutation.py`,
  `scripts/analyse_bids_public.py` (its loader of PIE's work folders), `pie/imaging/harmonize.py`,
  `pie/imaging/normative.py`.

## Run log

Newest first.

### 2026-12-14: run once. VALIDATED ON OPEN DATA

**Outcome: validated on open data.** All four gates hold. A residual batch signal is detected for the random
forest, inside the bar and the allowance. Times below are UTC; the run ended at 03:51 UTC on 15 December
(the evening of 14 December local time).

| Gate | Result | Bar | Holds |
|---|---|---|---|
| 1. Batch, logistic | 0.409; chance 0.403; excess +0.006 (p 0.26) | ≤ 0.60 and ≤ 0.10 above chance | Yes |
| 1. Batch, forest | 0.544; chance 0.482; excess +0.062 (p 0.002) | ≤ 0.60 and ≤ 0.10 above chance | Yes; signal detected |
| 1c. Cohort, logistic | 0.509; chance 0.489; excess +0.020 (p 0.072) | ≤ 0.65 and ≤ 0.10 above chance | Yes |
| 1c. Cohort, forest | 0.548; chance 0.528; excess +0.020 (p 0.20) | ≤ 0.65 and ≤ 0.10 above chance | Yes |
| 2. Controls' age effects | Largest relative difference 1.2 % (thalamus) | ≤ 10 % | Yes |
| 3. PD − HC, diagnosis protected | Largest gap 0.042 (left cerebral white matter); median 0.009 | ≤ 0.10 | Yes |

#### How it ran

- **Code and inputs:** the clean clone at `bfe380f`, no changed file; every sha256 of the freeze entry re-checked
  before the processing run and again before the analysis, all equal.
- **Processing of IXI** (capped unit, one pass, no restart), 23:39:02 to 02:38:03:
  - archive copied from the drive (72 s); BIDS folder built: 581 T1 files in the archive, 563 with age and sex,
    274 selected (Guy's 170, Hammersmith 87, Institute of Psychiatry 17), as planned;
  - segmentation 23:40:19 to 02:03:00 (2 workers, 4 threads; 31 s a scan), exit code 0;
  - eTIV 02:03:00 to 02:38:03 (4 workers), exit code 0;
  - 274 of 274 scans end with volumes, QC pass and eTIV; no failure line.
- **Analysis** (capped unit, 16 worker processes, once), 02:39:16 to 03:51:02, exit code 0. Median time of one
  permutation 87 s (within age band and sex) and 89 s (free).
- **Checks inside the script:** the batch scores of this script equal the frozen test's to 0.0; the round trip of
  the model world reproduces the harmonised volumes to 2 × 10⁻¹⁵.
- **Deviations:** none.
- **Clocks:** the processing script counts its compute seconds on the system's uptime clock (9,938 s for PIE's two
  commands); the wall clock gives 10,664 s. The two clocks differ by about 7 % in every log of the day on this
  machine. Not investigated; the times here are wall-clock.
- **Layout of the numbers:** the tables below were laid out from `pooling_result.json` by a private script written
  after the freeze. It computes nothing except the "gap" column (the difference of two reported d values).

| Output (private) | sha256 |
|---|---|
| IXI: `fastsurfer_idps.csv` | `0cf047a809143a85d159eef040640033e681bcb29f84ef22ba9d321acbbcfb69` |
| IXI: `sessions.csv` | `7ad5ae57414fb2ca4485cb5a05f651ac2e53453f638ab613dbe7a16d34c98b45` |
| IXI: `index.csv` | `76b77a98d37a59b9579c8b91bd0d4d3aaa945993b864394a243f5b185b36e184` |
| IXI: `participants.tsv` (built from the sheet) | `de4c9bad6496bd6d056259daf5a409c52082b33ba99f6e72e4a6a6abea89c51a` |
| `pooling_result.json` | `0a16987c8215f9e7373ad29e53127fd3db264f47bb3eebcc194087fac3391390` |
| `permutations_strata.csv` | `9b76d5343ad3bb915caae6f90adb940d1abfcd1039ff4cf3dcc8b07a5a580be9` |
| `permutations_free.csv` | `24aadeef73db0880569478b59907d2ee7bfbc342145dd84f02b28114b7ae8833` |

#### Sample

The planned sample, exactly: 526 controls and 971 patients in 14 batches.

- **PPMI,** as on 13 December: 2,382 participants with a T1; 928 PD and 223 HC with a usable baseline; 8 PD and
  2 HC lack a batch field, a covariate or a volume; 6 HC sit in a batch with fewer than 10 controls (one batch,
  dropped) and 12 PD in batches without enough controls. Used: 215 HC, 908 PD in 9 batches.
- **Outside PPMI:**

| Step | ds000245 | ds005892 | IXI |
|---|---|---|---|
| Participants listed | 45 | 55 | 274 |
| With a T1 | 45 | 55 | 274 |
| Indexed by PIE | 45 | 55 | 274 |
| Segmented | 45 | 55 | 274 |
| Failures | 0 | 0 | 0 |
| QC pass | 45 | 55 | 274 |
| With eTIV | 45 | 55 | 274 |
| Complete row | 45 | 55 | 274 |
| Robust-z outliers (flag only) | 0 | 1 | 0 |
| Without age or sex | 0 | 0 | 0 |
| Complete, with group, age and sex | 45 | 55 | 274 |
| Aged 50 or more | 45 | 55 | 274 |
| With all 91 volumes | 45 | 55 | 274 |
| Used: controls / patients | 15 / 30 | 22 / 33 | 274 / 0 |

- **Cohort score:** 495 controls aged 50 or more (PPMI 184, IXI 274, ds000245 15, ds005892 22).
- **Permutation strata** (age band × sex): eight, of 13 to 121 controls.
- **Batches.** Age, sex and eTIV are means over all participants of the batch. Batch against diagnosis:
  Cramér's V 0.67; the three IXI batches are flagged as single-label, as expected. In PPMI's batches patients are
  59 % to 92 %.

| Batch | Controls | Patients | Mean age | Share male | Mean eTIV (L) |
|---|---|---|---|---|---|
| GE / PPMI1 / 1.5T | 27 | 64 | 60.0 | 0.64 | 1.558 |
| GE / PPMI1 / 3.0T | 14 | 45 | 61.3 | 0.56 | 1.616 |
| GE / PPMI2 / 3.0T | 17 | 73 | 66.5 | 0.58 | 1.600 |
| IXI / Guys | 170 | 0 | 63.5 | 0.39 | 1.515 |
| IXI / HH | 87 | 0 | 62.8 | 0.39 | 1.485 |
| IXI / IOP | 17 | 0 | 67.5 | 0.18 | 1.429 |
| PHILIPS / PPMI1 / 1.5T | 11 | 41 | 64.4 | 0.48 | 1.549 |
| PHILIPS / PPMI1 / 3.0T | 12 | 17 | 62.4 | 0.79 | 1.477 |
| PHILIPS / PPMI2 / 3.0T | 11 | 77 | 63.8 | 0.60 | 1.546 |
| SIEMENS / PPMI1 / 1.5T | 13 | 69 | 63.4 | 0.62 | 1.648 |
| SIEMENS / PPMI1 / 3.0T | 86 | 243 | 61.3 | 0.63 | 1.549 |
| SIEMENS / PPMI2 / 3.0T | 24 | 279 | 64.0 | 0.64 | 1.594 |
| ds000245 | 15 | 30 | 66.2 | 0.44 | 1.437 |
| ds005892 | 22 | 33 | 68.9 | 0.53 | 1.527 |

#### Gates 1 and 1c: can a classifier tell the batch or the cohort?

AUROC in controls, out of fold, 10 repeats of 5 folds. "Chance" is the reference with labels permuted within age
band and sex (500 permutations); the last three columns give the reference with labels permuted freely (200).

| Score | Unharmonised | Age, sex and eTIV alone | Harmonised, mean (lowest to highest repeat) | Chance, mean (2.5 to 97.5 %) | Excess | p | Free: chance (2.5 to 97.5 %) | Excess | p |
|---|---|---|---|---|---|---|---|---|---|
| Batch, logistic | 0.865 (0.857 to 0.874) | 0.615 (0.607 to 0.624) | 0.409 (0.398 to 0.420) | 0.403 (0.384 to 0.422) | +0.006 | 0.26 | 0.403 (0.383 to 0.423) | +0.006 | 0.32 |
| Batch, forest | 0.847 (0.831 to 0.862) | not computed | 0.544 (0.527 to 0.568) | 0.482 (0.457 to 0.510) | +0.062 | 0.002 | 0.479 (0.458 to 0.503) | +0.065 | 0.005 |
| Cohort, logistic | 0.803 (0.790 to 0.826) | 0.602 (0.585 to 0.616) | 0.509 (0.498 to 0.531) | 0.489 (0.459 to 0.518) | +0.020 | 0.072 | 0.510 (0.479 to 0.537) | −0.001 | 0.55 |
| Cohort, forest | 0.855 (0.850 to 0.863) | not computed | 0.548 (0.515 to 0.575) | 0.528 (0.486 to 0.570) | +0.020 | 0.20 | 0.521 (0.475 to 0.564) | +0.028 | 0.13 |

| Reference | Score | SD | Median | Lowest | Highest | p, lower tail |
|---|---|---|---|---|---|---|
| Within age band and sex | Batch, logistic | 0.010 | 0.403 | 0.374 | 0.434 | 0.74 |
| | Batch, forest | 0.014 | 0.482 | 0.448 | 0.523 | 1.00 |
| | Cohort, logistic | 0.014 | 0.489 | 0.448 | 0.547 | 0.93 |
| | Cohort, forest | 0.022 | 0.530 | 0.469 | 0.603 | 0.80 |
| Free | Batch, logistic | 0.010 | 0.403 | 0.374 | 0.432 | 0.69 |
| | Batch, forest | 0.012 | 0.479 | 0.444 | 0.511 | 1.00 |
| | Cohort, logistic | 0.015 | 0.512 | 0.465 | 0.547 | 0.46 |
| | Cohort, forest | 0.023 | 0.520 | 0.450 | 0.591 | 0.88 |

- **Batch:** before harmonisation both classifiers tell the batch (0.87 and 0.85). After it the logistic is at its
  chance level. The forest is 0.062 above its own: no permutation of 500 reached it (p 0.002), so the signal is
  real, and it is inside the allowance. Inside PPMI alone the forest's excess was 0.074 (13 December, controls).
- **Cohort:** before harmonisation a PPMI control is told from an outside control at 0.80 and 0.86. After it
  neither classifier is distinguishable from chance (+0.020 each; p 0.07 and 0.20; detection floors 0.03 and 0.05).
- **Age, sex and eTIV alone** tell the batch at 0.615 and the cohort at 0.602: the cohorts differ in who they
  hold, apart from any scanner.
- **Residual signal detected:** batch forest only.

#### Gate 2: the controls' age effects

| Structure | β per decade (mm³), within batch, unharmonised | Harmonised | Pooled, unharmonised | Relative difference |
|---|---|---|---|---|
| Hippocampus | −340.8 | −340.8 | −328.5 | 0.00003 |
| Thalamus | −818.6 | −809.0 | −773.7 | 0.012 |
| Lateral ventricle | +7,119.3 | +7,049.6 | +6,836.0 | 0.010 |

#### Gate 3: PD − HC differences

- **With the harmonisation's age term** (`bs(age, df=4)`; the gate): the largest gap between the d of harmonised
  volumes (diagnosis protected) and the within-batch d is 0.042, at left cerebral white matter (+0.097 within
  batch, +0.054 harmonised). No gap is above 0.05 and 5 of 91 are above 0.03, four of them white-matter volumes.
  Median gap 0.009. Median |d| 0.077 within batch, 0.073 harmonised.
- **With the frozen gate's straight line for age** (reported): largest gap 0.079, the same volume; under the bar
  as well. Median |d| 0.071 within batch, 0.072 protected.
- **Without protecting diagnosis** (reported; straight line): the largest gap is 0.121 and the median |d| falls
  from 0.071 to 0.038. With control-only cohorts in the pool, ComBat fitted without the diagnosis term removes
  about half of the group difference.

Every volume (Cohen's d, PD − HC; the first three columns are the gate):

| Volume | Within batch | Harmonised, diagnosis protected | Gap | Straight line: within batch | Protected | Unprotected |
|---|---|---|---|---|---|---|
| Left_Lateral_Ventricle | +0.080 | +0.073 | −0.007 | +0.044 | +0.072 | +0.039 |
| Right_Lateral_Ventricle | +0.126 | +0.116 | −0.010 | +0.086 | +0.114 | +0.064 |
| Left_Inf_Lat_Vent | +0.107 | +0.098 | −0.009 | +0.056 | +0.091 | +0.045 |
| Right_Inf_Lat_Vent | +0.136 | +0.126 | −0.010 | +0.087 | +0.115 | +0.058 |
| Left_Cerebellum_White_Matter | +0.080 | +0.048 | −0.031 | +0.105 | +0.052 | +0.018 |
| Right_Cerebellum_White_Matter | +0.120 | +0.079 | −0.041 | +0.143 | +0.080 | +0.030 |
| Left_Cerebellum_Cortex | +0.057 | +0.047 | −0.010 | +0.061 | +0.044 | +0.021 |
| Right_Cerebellum_Cortex | +0.068 | +0.055 | −0.013 | +0.067 | +0.049 | +0.021 |
| Left_Thalamus | +0.123 | +0.099 | −0.024 | +0.136 | +0.101 | +0.050 |
| Right_Thalamus | +0.135 | +0.136 | +0.001 | +0.156 | +0.143 | +0.087 |
| Left_Caudate | −0.094 | −0.097 | −0.003 | −0.110 | −0.096 | −0.058 |
| Right_Caudate | −0.066 | −0.071 | −0.005 | −0.086 | −0.072 | −0.045 |
| Left_Putamen | −0.074 | −0.075 | −0.001 | −0.071 | −0.068 | −0.038 |
| Right_Putamen | −0.079 | −0.078 | +0.001 | −0.085 | −0.073 | −0.041 |
| Left_Pallidum | +0.154 | +0.146 | −0.008 | +0.169 | +0.150 | +0.088 |
| Right_Pallidum | +0.206 | +0.187 | −0.018 | +0.215 | +0.191 | +0.106 |
| Left_Hippocampus | −0.093 | −0.107 | −0.015 | −0.043 | −0.104 | −0.067 |
| Right_Hippocampus | −0.086 | −0.098 | −0.012 | −0.024 | −0.088 | −0.053 |
| Left_Amygdala | −0.145 | −0.130 | +0.015 | −0.110 | −0.128 | −0.069 |
| Right_Amygdala | −0.096 | −0.089 | +0.007 | −0.069 | −0.087 | −0.047 |
| Left_Accumbens_area | +0.114 | +0.116 | +0.003 | +0.129 | +0.117 | +0.070 |
| Right_Accumbens_area | +0.068 | +0.059 | −0.009 | +0.081 | +0.065 | +0.038 |
| Left_VentralDC | +0.082 | +0.063 | −0.019 | +0.084 | +0.061 | +0.028 |
| Right_VentralDC | +0.098 | +0.073 | −0.025 | +0.102 | +0.072 | +0.031 |
| Left_Cerebral_White_Matter | +0.097 | +0.054 | −0.042 | +0.139 | +0.059 | +0.018 |
| Right_Cerebral_White_Matter | +0.083 | +0.044 | −0.039 | +0.125 | +0.050 | +0.013 |
| 3rd_Ventricle | +0.065 | +0.060 | −0.005 | +0.029 | +0.056 | +0.030 |
| 4th_Ventricle | +0.009 | +0.001 | −0.008 | −0.004 | −0.002 | −0.006 |
| Brain_Stem | +0.210 | +0.203 | −0.007 | +0.228 | +0.208 | +0.123 |
| ctx_lh_caudalanteriorcingulate | −0.043 | −0.051 | −0.009 | −0.037 | −0.049 | −0.031 |
| ctx_lh_caudalmiddlefrontal | −0.026 | −0.039 | −0.014 | −0.024 | −0.038 | −0.028 |
| ctx_lh_cuneus | −0.046 | −0.038 | +0.008 | −0.033 | −0.039 | −0.018 |
| ctx_lh_entorhinal | +0.012 | +0.008 | −0.004 | +0.028 | +0.006 | +0.001 |
| ctx_lh_fusiform | −0.046 | −0.030 | +0.016 | −0.045 | −0.031 | −0.011 |
| ctx_lh_inferiorparietal | −0.096 | −0.108 | −0.012 | −0.095 | −0.105 | −0.066 |
| ctx_lh_inferiortemporal | −0.179 | −0.181 | −0.003 | −0.172 | −0.188 | −0.116 |
| ctx_lh_isthmuscingulate | +0.095 | +0.107 | +0.012 | +0.104 | +0.108 | +0.070 |
| ctx_lh_lateraloccipital | −0.165 | −0.167 | −0.003 | −0.151 | −0.168 | −0.100 |
| ctx_lh_lateralorbitofrontal | −0.094 | −0.092 | +0.002 | −0.091 | −0.095 | −0.056 |
| ctx_lh_lingual | −0.038 | −0.013 | +0.025 | −0.017 | −0.011 | +0.007 |
| ctx_lh_medialorbitofrontal | −0.200 | −0.201 | −0.001 | −0.204 | −0.201 | −0.118 |
| ctx_lh_middletemporal | −0.077 | −0.083 | −0.006 | −0.069 | −0.081 | −0.050 |
| ctx_lh_parahippocampal | −0.106 | −0.102 | +0.003 | −0.095 | −0.109 | −0.065 |
| ctx_lh_paracentral | +0.145 | +0.155 | +0.010 | +0.153 | +0.156 | +0.099 |
| ctx_lh_parsopercularis | −0.007 | −0.007 | −0.000 | +0.005 | −0.009 | −0.005 |
| ctx_lh_parsorbitalis | −0.037 | −0.050 | −0.013 | −0.028 | −0.052 | −0.037 |
| ctx_lh_parstriangularis | −0.016 | −0.026 | −0.010 | −0.025 | −0.025 | −0.018 |
| ctx_lh_pericalcarine | −0.034 | −0.026 | +0.008 | −0.029 | −0.030 | −0.014 |
| ctx_lh_postcentral | −0.003 | −0.004 | −0.001 | +0.010 | +0.001 | +0.004 |
| ctx_lh_posteriorcingulate | +0.029 | +0.041 | +0.012 | +0.046 | +0.046 | +0.036 |
| ctx_lh_precentral | +0.038 | +0.044 | +0.006 | +0.051 | +0.048 | +0.034 |
| ctx_lh_precuneus | +0.008 | +0.020 | +0.012 | +0.015 | +0.020 | +0.019 |
| ctx_lh_rostralanteriorcingulate | −0.138 | −0.140 | −0.002 | −0.134 | −0.137 | −0.079 |
| ctx_lh_rostralmiddlefrontal | −0.063 | −0.078 | −0.015 | −0.071 | −0.077 | −0.051 |
| ctx_lh_superiorfrontal | −0.010 | −0.014 | −0.004 | −0.003 | −0.009 | −0.004 |
| ctx_lh_superiorparietal | −0.084 | −0.086 | −0.002 | −0.078 | −0.085 | −0.050 |
| ctx_lh_superiortemporal | −0.081 | −0.075 | +0.006 | −0.074 | −0.077 | −0.043 |
| ctx_lh_supramarginal | +0.008 | −0.003 | −0.011 | +0.005 | −0.007 | −0.011 |
| ctx_lh_transversetemporal | +0.087 | +0.084 | −0.003 | +0.105 | +0.090 | +0.055 |
| ctx_lh_insula | −0.045 | −0.032 | +0.013 | −0.040 | −0.026 | −0.006 |
| ctx_rh_caudalanteriorcingulate | −0.045 | −0.044 | +0.001 | −0.045 | −0.051 | −0.032 |
| ctx_rh_caudalmiddlefrontal | −0.049 | −0.063 | −0.014 | −0.041 | −0.063 | −0.043 |
| ctx_rh_cuneus | −0.088 | −0.074 | +0.014 | −0.073 | −0.070 | −0.032 |
| ctx_rh_entorhinal | −0.029 | −0.017 | +0.012 | −0.002 | −0.009 | +0.003 |
| ctx_rh_fusiform | −0.105 | −0.089 | +0.017 | −0.094 | −0.089 | −0.044 |
| ctx_rh_inferiorparietal | +0.013 | +0.001 | −0.012 | +0.023 | +0.000 | −0.005 |
| ctx_rh_inferiortemporal | −0.137 | −0.137 | +0.001 | −0.128 | −0.134 | −0.077 |
| ctx_rh_isthmuscingulate | +0.133 | +0.147 | +0.014 | +0.159 | +0.154 | +0.101 |
| ctx_rh_lateraloccipital | −0.107 | −0.111 | −0.003 | −0.078 | −0.110 | −0.066 |
| ctx_rh_lateralorbitofrontal | +0.003 | +0.000 | −0.002 | −0.002 | −0.002 | −0.003 |
| ctx_rh_lingual | −0.027 | +0.006 | +0.033 | −0.008 | +0.006 | +0.020 |
| ctx_rh_medialorbitofrontal | −0.090 | −0.083 | +0.007 | −0.099 | −0.087 | −0.048 |
| ctx_rh_middletemporal | −0.049 | −0.051 | −0.002 | −0.040 | −0.051 | −0.030 |
| ctx_rh_parahippocampal | −0.161 | −0.148 | +0.013 | −0.148 | −0.150 | −0.083 |
| ctx_rh_paracentral | +0.065 | +0.083 | +0.018 | +0.063 | +0.083 | +0.058 |
| ctx_rh_parsopercularis | −0.195 | −0.196 | −0.001 | −0.190 | −0.197 | −0.117 |
| ctx_rh_parsorbitalis | +0.028 | +0.021 | −0.007 | +0.024 | +0.011 | −0.001 |
| ctx_rh_parstriangularis | −0.023 | −0.029 | −0.006 | −0.026 | −0.028 | −0.018 |
| ctx_rh_pericalcarine | −0.043 | −0.029 | +0.014 | −0.036 | −0.036 | −0.017 |
| ctx_rh_postcentral | −0.033 | −0.033 | +0.000 | −0.019 | −0.029 | −0.015 |
| ctx_rh_posteriorcingulate | +0.015 | +0.023 | +0.008 | +0.038 | +0.029 | +0.024 |
| ctx_rh_precentral | +0.075 | +0.074 | −0.001 | +0.084 | +0.076 | +0.046 |
| ctx_rh_precuneus | +0.066 | +0.083 | +0.017 | +0.074 | +0.084 | +0.058 |
| ctx_rh_rostralanteriorcingulate | −0.171 | −0.173 | −0.002 | −0.158 | −0.171 | −0.102 |
| ctx_rh_rostralmiddlefrontal | −0.096 | −0.113 | −0.016 | −0.095 | −0.112 | −0.073 |
| ctx_rh_superiorfrontal | −0.047 | −0.058 | −0.011 | −0.045 | −0.054 | −0.035 |
| ctx_rh_superiorparietal | −0.036 | −0.040 | −0.004 | −0.033 | −0.037 | −0.021 |
| ctx_rh_superiortemporal | −0.135 | −0.134 | +0.002 | −0.138 | −0.137 | −0.081 |
| ctx_rh_supramarginal | −0.001 | −0.015 | −0.014 | −0.003 | −0.015 | −0.014 |
| ctx_rh_transversetemporal | −0.019 | −0.019 | +0.000 | −0.014 | −0.019 | −0.010 |
| ctx_rh_insula | −0.038 | −0.022 | +0.016 | −0.030 | −0.016 | +0.001 |

#### Norms across cohorts (reported, no gate)

z-scores of each group's controls under norms fitted on PPMI's training controls, 15 structures. "Median abs
mean z" is the median over the structures of the group's absolute mean z; 0 is a group that sits on PPMI's norms.

| Group | Controls | Unharmonised: median abs mean z | Largest | Median SD of z | Harmonised: median abs mean z | Largest | Median SD of z |
|---|---|---|---|---|---|---|---|
| IXI | 274 | 0.235 | 0.455 | 0.924 | 0.037 | 0.125 | 1.070 |
| PPMI | 215 | 0.007 | 0.025 | 1.020 | 0.012 | 0.049 | 1.075 |
| ds000245 | 15 | 0.355 | 0.671 | 0.773 | 0.067 | 0.352 | 1.087 |
| ds005892 | 22 | 0.213 | 0.714 | 0.916 | 0.051 | 0.168 | 1.119 |
| GE / PPMI1 / 1.5T | 27 | 0.361 | 0.929 | 1.064 | 0.056 | 0.196 | 1.106 |
| GE / PPMI1 / 3.0T | 14 | 0.234 | 0.836 | 1.063 | 0.179 | 0.371 | 1.100 |
| GE / PPMI2 / 3.0T | 17 | 0.270 | 0.759 | 0.969 | 0.099 | 0.209 | 1.124 |
| IXI / Guys | 170 | 0.220 | 0.527 | 0.853 | 0.035 | 0.103 | 1.049 |
| IXI / HH | 87 | 0.215 | 0.755 | 0.910 | 0.064 | 0.158 | 1.093 |
| IXI / IOP | 17 | 0.596 | 2.430 | 1.036 | 0.130 | 0.485 | 1.221 |
| PHILIPS / PPMI1 / 1.5T | 11 | 0.444 | 0.902 | 0.806 | 0.060 | 0.321 | 1.122 |
| PHILIPS / PPMI1 / 3.0T | 12 | 0.364 | 0.846 | 1.142 | 0.094 | 0.328 | 1.225 |
| PHILIPS / PPMI2 / 3.0T | 11 | 0.343 | 0.823 | 0.883 | 0.185 | 0.911 | 1.202 |
| SIEMENS / PPMI1 / 1.5T | 13 | 0.273 | 0.688 | 0.866 | 0.104 | 0.358 | 1.033 |
| SIEMENS / PPMI1 / 3.0T | 86 | 0.109 | 0.342 | 0.909 | 0.016 | 0.058 | 1.050 |
| SIEMENS / PPMI2 / 3.0T | 24 | 0.460 | 0.752 | 0.990 | 0.060 | 0.138 | 1.119 |

Mean z per structure, unharmonised → harmonised:

| Structure | IXI | PPMI | ds000245 | ds005892 | GE / PPMI1 / 1.5T | GE / PPMI1 / 3.0T | GE / PPMI2 / 3.0T | IXI / Guys | IXI / HH | IXI / IOP | PHILIPS / PPMI1 / 1.5T | PHILIPS / PPMI1 / 3.0T | PHILIPS / PPMI2 / 3.0T | SIEMENS / PPMI1 / 1.5T | SIEMENS / PPMI1 / 3.0T | SIEMENS / PPMI2 / 3.0T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Left_Putamen | −0.300 → −0.001 | −0.000 → +0.006 | +0.024 → −0.088 | −0.213 → −0.076 | −0.361 → +0.037 | −0.125 → +0.161 | −0.155 → +0.032 | −0.317 → +0.007 | −0.209 → +0.007 | −0.596 → −0.115 | −0.342 → −0.060 | −0.053 → −0.094 | −0.419 → −0.256 | −0.353 → −0.109 | +0.137 → +0.011 | +0.663 → +0.109 |
| Right_Putamen | −0.332 → +0.005 | +0.007 → +0.012 | +0.220 → −0.028 | −0.181 → −0.024 | −0.332 → +0.056 | +0.069 → +0.225 | −0.132 → +0.036 | −0.356 → +0.008 | −0.274 → +0.008 | −0.390 → −0.037 | −0.444 → −0.085 | −0.219 → −0.151 | −0.404 → −0.204 | −0.273 → −0.064 | +0.107 → −0.002 | +0.752 → +0.138 |
| Left_Caudate | −0.347 → +0.025 | −0.007 → +0.001 | +0.213 → +0.014 | +0.310 → +0.068 | −0.723 → −0.035 | +0.048 → +0.256 | +0.144 → +0.101 | −0.347 → +0.030 | −0.492 → +0.000 | +0.395 → +0.099 | −0.136 → +0.022 | −0.028 → −0.034 | −0.385 → −0.204 | −0.498 → −0.187 | +0.146 → −0.007 | +0.618 → +0.054 |
| Right_Caudate | −0.199 → +0.037 | −0.004 → −0.001 | +0.244 → +0.006 | +0.056 → +0.040 | −0.749 → −0.069 | −0.327 → +0.127 | +0.142 → +0.126 | −0.220 → +0.046 | −0.215 → +0.017 | +0.100 → +0.055 | −0.024 → +0.033 | +0.108 → +0.015 | −0.143 → −0.114 | −0.488 → −0.196 | +0.137 → −0.013 | +0.696 → +0.087 |
| Left_Pallidum | +0.039 → +0.125 | +0.011 → +0.015 | +0.399 → −0.025 | −0.434 → −0.034 | −0.929 → −0.131 | +0.031 → +0.224 | −0.654 → −0.118 | −0.110 → +0.103 | −0.011 → +0.097 | +1.785 → +0.485 | −0.666 → −0.178 | +0.364 → +0.068 | −0.084 → −0.047 | −0.131 → −0.054 | +0.342 → +0.058 | +0.594 → +0.123 |
| Right_Pallidum | +0.285 → +0.123 | +0.014 → +0.014 | +0.355 → −0.013 | −0.078 → −0.043 | −0.630 → −0.065 | +0.836 → +0.371 | −0.759 → −0.209 | +0.065 → +0.097 | +0.298 → +0.103 | +2.430 → +0.481 | −0.745 → −0.231 | +0.543 → +0.117 | +0.108 → +0.020 | +0.207 → +0.044 | +0.092 → +0.031 | +0.460 → +0.036 |
| Left_Thalamus | +0.288 → +0.111 | −0.003 → −0.013 | −0.654 → −0.205 | +0.714 → +0.099 | +0.085 → +0.130 | +0.418 → +0.193 | +0.418 → +0.079 | +0.018 → +0.085 | +0.755 → +0.158 | +0.602 → +0.130 | −0.897 → −0.321 | −0.549 → −0.304 | −0.248 → −0.223 | +0.026 → −0.104 | +0.016 → +0.024 | +0.068 → −0.060 |
| Right_Thalamus | −0.235 → +0.034 | +0.002 → −0.005 | −0.548 → −0.150 | +0.650 → +0.168 | −0.284 → +0.051 | +0.064 → +0.079 | +0.314 → +0.110 | −0.347 → +0.012 | −0.065 → +0.069 | +0.019 → +0.080 | −0.902 → −0.266 | −0.846 → −0.328 | −0.502 → −0.216 | −0.021 → −0.051 | +0.239 → +0.035 | +0.294 → +0.060 |
| Left_Hippocampus | +0.083 → +0.051 | +0.003 → +0.007 | +0.128 → −0.067 | −0.178 → −0.112 | −0.347 → +0.042 | +0.047 → +0.201 | −0.159 → −0.051 | −0.122 → +0.043 | +0.366 → +0.070 | +0.687 → +0.041 | −0.726 → −0.235 | +0.413 → +0.047 | +0.273 → +0.006 | +0.114 → +0.075 | +0.076 → +0.017 | +0.169 → −0.086 |
| Right_Hippocampus | +0.029 → +0.025 | +0.006 → +0.012 | +0.364 → −0.029 | −0.216 → −0.092 | −0.363 → +0.029 | +0.010 → +0.179 | −0.164 → −0.006 | −0.173 → +0.018 | +0.302 → +0.043 | +0.657 → +0.001 | −0.620 → −0.184 | +0.269 → −0.034 | +0.478 → +0.152 | +0.138 → +0.062 | +0.046 → +0.009 | +0.265 → −0.057 |
| Left_Amygdala | −0.455 → −0.005 | +0.008 → +0.018 | −0.023 → −0.053 | −0.308 → −0.104 | −0.754 → −0.053 | −0.371 → +0.076 | −0.270 → −0.099 | −0.527 → −0.011 | −0.136 → +0.059 | −1.370 → −0.280 | −0.465 → −0.028 | +0.402 → +0.130 | +0.343 → +0.142 | −0.654 → −0.266 | +0.278 → +0.046 | +0.541 → +0.105 |
| Right_Amygdala | −0.260 → +0.020 | +0.009 → +0.018 | −0.053 → −0.119 | −0.027 → −0.037 | −0.622 → −0.022 | +0.239 → +0.234 | −0.301 → −0.086 | −0.377 → +0.011 | +0.058 → +0.075 | −0.717 → −0.172 | −0.278 → +0.015 | +0.826 → +0.251 | +0.333 → +0.115 | −0.536 → −0.223 | +0.055 → +0.004 | +0.511 → +0.033 |
| Left_Lateral_Ventricle | −0.188 → +0.054 | +0.021 → +0.049 | +0.549 → +0.189 | −0.044 → −0.001 | +0.182 → +0.196 | −0.448 → −0.017 | −0.594 → −0.139 | −0.235 → +0.035 | −0.212 → +0.062 | +0.408 → +0.213 | +0.082 → +0.054 | +0.265 → +0.159 | +0.823 → +0.911 | −0.688 → −0.358 | +0.109 → +0.014 | +0.102 → −0.053 |
| Right_Lateral_Ventricle | −0.067 → +0.092 | +0.025 → +0.046 | +0.399 → +0.104 | −0.087 → −0.051 | +0.151 → +0.184 | −0.234 → +0.070 | −0.625 → −0.166 | −0.086 → +0.091 | −0.104 → +0.079 | +0.320 → +0.162 | +0.139 → +0.050 | +0.160 → +0.063 | +0.654 → +0.780 | −0.518 → −0.248 | +0.098 → +0.016 | +0.121 → −0.053 |
| Brain_Stem | −0.020 → +0.056 | +0.004 → +0.005 | −0.671 → −0.352 | +0.356 → −0.005 | −0.188 → +0.088 | −0.649 → +0.042 | −0.268 → −0.048 | −0.097 → +0.071 | +0.226 → +0.064 | −0.517 → −0.133 | −0.209 → −0.041 | +0.466 → +0.011 | −0.116 → −0.185 | +0.089 → +0.090 | +0.157 → +0.018 | +0.118 → −0.060 |

- **Offsets shrink:** IXI's controls sit a median 0.24 SD from PPMI's norms before harmonisation (largest 0.46)
  and 0.04 after (largest 0.13); ds000245 0.36 → 0.07; ds005892 0.21 → 0.05.
- **Small batches keep more.** IXI's smallest site (17 controls) goes from 2.43 SD at its worst structure (right
  pallidum) to at most 0.49. In one PPMI batch of 11 controls the left lateral ventricle is not brought closer
  (0.82 → 0.91).
- **The spread of z is too wide after harmonisation:** the median SD of z is 1.03 to 1.22 in every group (PPMI as
  a whole 1.075, against 1.020 unharmonised). The harmonisation here is fitted in the training folds and applied to
  held-out controls; whether that accounts for it was not examined.

#### Reading

- **What holds.** With spline-age ComBat and diagnosis protected, PIE's 91 T1 volumes from PPMI, IXI's three
  sites and the two OpenNeuro datasets can be pooled: a linear classifier cannot tell batch or cohort, the
  controls' age effects are kept within 1.2 %, and PD − HC differences move by at most 0.042.
- **The outcome does not rest on the changes made on synthetic data before the freeze.** The frozen test's three
  original gates hold on the pooled sample as they stand (batch scores 0.409 and 0.544 against 0.60; age effects;
  straight-line PD − HC gap 0.079 against 0.10), and both cohort scores are under 0.60 as well as under 0.65.
- **Pooled volumes are not scanner-free for a nonlinear model.** The forest still tells the batch 0.062 above
  chance, about as inside PPMI alone. What it finds is not identified.
- **Protect the outcome.** The unprotected fit fails the same comparison (0.121).
- **Limits,** as listed under [What this test does not show](#what-this-test-does-not-show): cohort is
  confounded with population and with the machine the volumes were computed on; IXI has no patients; 63 patients
  outside PPMI; eTIV is not harmonised (batch means 1.43 to 1.65 L); effect sizes are compared, not their
  uncertainty; ages 50 and over outside PPMI; no ADNI.
- **Status:** T1 volumes, pooling across cohorts with ComBat: validated on open data. ComBat stays the default.
  A rerun is a new, dated pre-registration.

### 2026-12-14: frozen

Frozen with the commit that adds this entry. No volume of an IXI scan has been read, and no harmonisation that
includes an outside dataset has been computed on real values. The draft, with the code, is commit `cabff66`.

**sha256 (LF line endings, as git stores them), taken in a clean clone at `cabff66`:**

| File | sha256 |
|---|---|
| `scripts/analyse_pooling_open.py` | `8f00611ad061c1314c998f6c19697cc16df79c6bd15fb8959a0868f1f1686f68` |
| `tests/test_analyse_pooling_open.py` | `1bc3c49b41d6404b39fe42ff3c0405ab0ea7b8758538199c7ae6f18c4ecfa591` |
| `scripts/ixi_to_bids.py` | `1650973fa7bdac681766d8e85ea1a72a7de9a76a5fa76a4531ccdf4af15af903` |
| `tests/test_ixi_to_bids.py` | `a94549ae4689bed277d891d61c3121055bfadca5cc80024333746c0cdff82d67` |
| `scripts/analyse_harmonisation_ppmi.py` (unchanged) | `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592` |
| `scripts/analyse_harmonisation_permutation.py` (unchanged) | `02eebaf3c7f25558bb431d4b496d0e8f57eab1ea532716c18af63540de8dcc0e` |
| `scripts/analyse_bids_public.py` (unchanged) | `d8a7dff1cd281cbaaab3a9c226b66d3fc7b6ab25c89bd6de2f20deffb74a1655` |
| `pie/imaging/harmonize.py` (unchanged) | `b67d0bb66da724fdf4b5fffe633b306a15a290c18e4cac8eb0bfeff8bf4f6245` |
| `pie/imaging/normative.py` (unchanged) | `fc4c22920b4203bf6acd0e172d302d71761d128bbc81cfd3a9e9564236e4bb18` |
| `pie/imaging/run.py` (unchanged) | `dbcd47482a576db506e5f2ad7f45e09159f6846bec0d2cd9426b7564423d132b` |
| `pie/imaging/index.py` (unchanged) | `a17cbed50304af986df8f67ccb57747e6362263f96c9aba41e9b8d01373ce18a` |
| `pie/imaging/convert.py` (unchanged) | `8887d21b12d7e7d7028b620658681bbd4366ebf013eb8854761354efd3b99438` |
| `pie/imaging/fastsurfer.py` (unchanged) | `598580d366d517cb0360f36a6420f7d2bf6f66b28f6273976c5288a0bdbbf723` |
| `pie/imaging/features.py` (unchanged) | `8ba9089f997ff72c35c308678b01185833305a1fb0145d5f8e34c9ffd31ed839` |
| `pie/imaging/manifest.py` (unchanged) | `2fbe5f0485253a983a4ff14d41b82b2f3ef35ab544b93deef7bf79962a09c3cf` |
| `pie/imaging/cohorts.py` (unchanged) | `ad9eec38ca17cec3be071a2e7e69984db3d0c58057dac3c5d09dd606c030d135` |
| `requirements-imaging-aarch64.lock` | `2c48f76d4c0f06aba871df482eac8c4a918ee20a3fe6187f24eb8ce66a7145dc` |

**Inputs:**

| Input | sha256 |
|---|---|
| `IXI-T1.tar` (4,840,816,640 bytes; read again today, equal to the 15 October record) | `56bbe911fbe967f7d1b830a552995263bdba281e0a6eb78e62f1c38d88a946a9` |
| `IXI.xls` (equal to the 15 October record) | `8880c4417d8c22f9489439f1b8977b1003ed7908be0294e44462aa71c2a3e78f` |
| `IXI.csv` (its first sheet, written out today) | `b18c055f4b62f4b7b8906a89883352f6e94157436b4a8500462fa1f76257855f` |
| PPMI: `fastsurfer_idps.csv`, the filled copy of 13 December | `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459` |
| ds000245: `fastsurfer_idps.csv` of 13 December | `f411d8e9180566483edd546ea96a9f5e422306552fd838c9ef27df97ccdf3eaa` |
| ds000245: `sessions.csv` | `821a28c8fd98e01efa559618050b4c6277117c7d9ac542731a9b294820a72301` |
| ds000245: `participants.tsv` | `7db0fc14c4c5882dcdd5cba307ff52d7ae30bff447b10c713ea40a4edd2d454e` |
| ds005892: `fastsurfer_idps.csv` of 13 December | `d9ebcce76f8903aa172a9c62b55fa24f8b16e9ea3d53a1e4748c7057eb613e08` |
| ds005892: `sessions.csv` | `31c8f4165815ea8d88a9992e65121bc79f39058a730af005ab2556e8f65eb14b` |
| ds005892: `participants.tsv` | `e82591daf4bfc74264e0b3bf261299563523bc2570e0abefda3454247c0fc8ff` |

PPMI's study tables are read from the drive as on 13 and 14 December.

**Environment:** the ARM64 machine; Python 3.12 from `requirements-imaging-aarch64.lock` (numpy 2.3.5, pandas 3.0.3,
scikit-learn 1.8.0, torch 2.7.1+cu128); FastSurfer from the laptop's checkout of `d0d7d39`; FreeSurfer 7.4.1 under
FEX-Emu.

**Checks before the freeze (no volume of an IXI scan, no pooled real value):**

- **Tests in the clean clone:** the 15 tests of the two new scripts and 35 of the unchanged harmonisation and
  BIDS-test files pass.
- **Dry runs:** the two [full dry runs](#full-dry-runs-of-the-script) ran the script with the sha256 above, byte for
  byte.
- **Calibration:** its second pass ran the version just before the bars and floors were set (sha256
  `b38490818e5a077d…`). The two versions differ only in the reading of the scores (the bars, the cohort forest's
  floor, comments), which the calibration does not use.
- **Sex is coded alike** (1 = male) by PPMI's loader, the loader of the outside datasets and `ixi_to_bids.py`.
- **Pilot:** as [disclosed](#disclosure-what-has-already-been-seen).

**Next:** the BIDS folder from the archive, PIE's two commands in one pass, then `analyse_pooling_open.py` once
with 16 worker processes.

## References

- IXI dataset: https://brain-development.org/ixi-dataset/ (CC BY-SA 3.0).
- Pomponio R, et al. Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the
  lifespan. *NeuroImage* 2020;208:116450.
- Nygaard V, Rødland EA, Hovig E. Methods that remove batch effects while retaining group differences may lead to
  exaggerated confidence in downstream analyses. *Biostatistics* 2016;17:29–39.
- Yoneyama N, et al. (ds000245) and Kemp AS, et al. (ds005892): see
  [preregistration_bids_public.md](preregistration_bids_public.md).
