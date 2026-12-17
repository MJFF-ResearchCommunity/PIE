# Pre-registration: change over time in PIE's per-visit T1 volumes (PPMI patients and prodromal participants)

**Status: FROZEN 2026-12-16. Not run.** Frozen before any difference between two visits of a participant was
computed from PIE's T1 volumes: no annualised change, no residual, no first-visit step. Only counts of visits, dates,
cohorts and scanners had been read (listed under [Sample](#sample)), and the checks listed under
[Disclosure](#disclosure-what-has-already-been-seen). Hashes and environment are in the [run log](#run-log). From
here the design changes only through a dated entry under [Deviations policy](#deviations-policy). It runs once.

## Why

PIE writes one row per T1 visit, and `manifest.t1_visits` hands them to the user with the years since the first
visit. Anyone who subtracts two rows is using those volumes to measure change. What is known about that use:

- **Same day:** 29 same-day pairs give the noise at zero time (ICC 0.97 to 1.00, MDC95 2 to 6 %).
- **Over a year or more: nothing.** No change over time has been computed from PIE's volumes.
- **FastSurfer's longitudinal stream** has a pilot frozen since 15 October
  ([preregistration_t1_longitudinal_pilot.md](preregistration_t1_longitudinal_pilot.md)). It cannot run: its
  plausibility gates are set on controls, and PIE holds **no control with a follow-up T1**. That needs a download
  from LONI (about 62 controls by PPMI's MRI form).

This test asks what can be asked from the table that already exists, in the participants who do have repeat scans:
patients and prodromal participants. Three questions:

1. **Is the measurement noise between visits a year or more apart as small as published for a per-visit pipeline?**
2. **Does the first visit sit on the line of the later visits**, or is there a jump at time zero?
3. **Do the volumes change in the direction and at about the rate the literature gives?**

### How it differs from the October pilot

| | This test | October pilot (frozen, not run) |
|---|---|---|
| Volumes | the per-visit (cross-sectional) rows PIE already wrote | FastSurfer's longitudinal stream, to be computed |
| Participants | PD and prodromal: everyone with repeat scans on one scanner | 40 HC, 30 PD, 30 prodromal |
| Needs | nothing new | controls' follow-up T1s from LONI |
| Image processing | none | about 300 longitudinal runs |

The October pilot is not changed, not run and not replaced by this test. When this test is run, a dated line goes
into that pilot's run log: change in patients and prodromal participants from the per-visit volumes will then have
been seen.

## Disclosure: what has already been seen

- **Same-day repeatability** (29 pairs, October; listed in the October pilot's disclosure): ICC 0.97–1.00; MDC95
  putamen 5.1–5.5 %, caudate 3.7–4.6 %, thalamus 2.3–3.9 %, hippocampus 2.7–3.2 %, amygdala 5.7–6.2 %, lateral
  ventricles 1.7–2.4 %, brainstem 4.3 %. The synthetic data of the calibration take their noise level from these
  figures. The pallidum's is not in that list; the synthetic data assume a value between the caudate's and the
  putamen's.
- **First visits:** the baseline volumes of these participants entered the earlier T1 tests (PD against controls,
  agreement with PPMI's FreeSurfer, harmonisation, norms). Cross-sectional age associations are known (thalamus
  r −0.42, hippocampus −0.36, ventricles +0.40).
- **Counts**, from dates, QC flags, cohort labels and scanner fields: everything under [Sample](#sample).
- **Not seen:** any volume of a follow-up visit set against another visit of the same participant on another day.
  The October pilot's disclosure said the same on 15 October; nothing has been computed since.
- **Published numbers** read on 15 and 16 December to set the bars: under [Gates](#gates) and
  [References](#references).
- **Checks on the real table before the freeze (16 December), counts only:**
  - The selection was run with the analysis script and counted ([Sample](#sample)).
  - The whole analysis was run once on the real visit structure (participants, dates, cohort, scanner) with
    **every volume replaced by generated values** and generated same-day pairs. Printed: that it completed, the
    counts per gate, and that every number in the result is finite. No gate value was printed or saved.
  - One usable scan has an **empty pallidum label** (0 mm³, both sides) and passes PIE's QC, which checks six key
    volumes. It is the first of a patient's two visits. It could not have touched a gate (the pallidum is not gated
    in gate 3, and the participant has two visits), but it would have distorted the reported pallidum figures. A
    rule was added before the freeze: all 15 volumes above 0 ([Sample](#sample)). PIE's QC rule is not changed
    here; the gap is noted in [validation.md](validation.md).

## Sample

**Inputs** (already computed; no image is processed):

- `fastsurfer_idps.csv`: one row per T1 visit, 2,872 rows, 2,382 participants. The copy used is the one on the ARM64
  machine in which eTIV was filled on 13 December; this test does not use eTIV.
- `fastsurfer_idps.pre_20261011.csv`: the table of before 11 October, in which both scans of a same-day pair were
  rows. Used only to put the same-day noise beside the between-visit noise (reported, no gate).
- PPMI's study files, for the cohort label.

The sha256 of both tables is in the freeze entry of the [run log](#run-log).

**Selection** (fixed; every step is counted in the result):

1. Rows that pass PIE's T1 QC (`QC["t1"]`) and have a real date: 2,867.
2. All 15 volumes present: 2,867. All 15 above 0: 2,866. An empty label (0 mm³) is a failed segmentation of that
   structure, as PIE's QC already holds for its six key volumes. One row per participant and day: 2,866.
3. Cohort Parkinson's disease or prodromal. Controls have no second visit; other cohorts are left out.
4. Visits on the scanner of the participant's first visit (`scanner_id`: the device serial number, else the station
   name, else vendor and model). Visits on another scanner are reported apart.
5. Participants left with two or more visits.

**Planned sample** (counted with the analysis script's own selection; counts only):

| | PD | Prodromal | Total |
|---|---|---|---|
| Two or more usable visits | 160 | 194 | 354 |
| Two or more visits on the first visit's scanner | 145 | 175 | 320 |
| of those, spanning 0.75 years or more (**gate 3**) | 142 | 174 | **316** |
| Three or more visits on the first visit's scanner (**gates 1 and 2**) | 66 | 40 | **106** |
| A visit on another scanner (reported apart) | | | 57 |
| Controls with two or more visits | | | **0** |

- **Span** of the 316: median 1.19 years, quartiles 1.04 to 2.01, longest 4.27. By span: 177 under 1.25 years, 116
  from 1.25 to 2.25, 23 longer.
- **Visits** on one scanner: 214 participants with two, 105 with three, 1 with four. The noise estimate has 107
  degrees of freedom.
- **Age at the first scan** (counted on 15 December on the 355 with two or more usable visits, before the
  empty-label rule): PD 63.6 ± 9.6 years, prodromal 67.7 ± 6.1.
- **Scanners** (first scans of the same 355): Siemens 343, Philips 5, GE 1, other 6; 3 T 343, 1.5 T 6. First scans
  date mostly from 2021 to 2023.
- **Same-day pairs:** 29 (27 prodromal, 2 PD).

**Stopping rule.** If the selection gives fewer than 40 participants for gates 1 and 2, or fewer than 100 for gate
3, the script stops and nothing is judged.

**No other exclusion.** No outlier is removed. A scan that passes PIE's QC and is poorly segmented counts as noise,
because that is what a user would get.

## Method

**Measures.** The 15 volumes of the reliability analysis: putamen, caudate, thalamus, pallidum, hippocampus,
amygdala and lateral ventricle, left and right, and the brainstem. In mm³, not divided by head size: the comparison
is within a person. Gate 1 uses each hemisphere, as the published table does. Gates 2 and 3 use left + right.

**Time.** Years since the participant's first visit in the analysis.

### 1. Noise between visits

For each participant with three or more visits, a straight line is fitted through each volume over time. What is
left over is the noise:

- per participant, the residual sum of squares, in % of their own mean volume;
- pooled over participants: SD of one scan = √(Σ residual sums of squares / Σ (visits − 2));
- put in the unit of the published table, the mean absolute difference between two sessions as % of their mean:
  2/√π × SD (1.128 × SD), then averaged over left and right;
- divided by the published figure for the same structure.

**Benchmark:** Jovicich et al. 2013, Table 4, cross-sectional FreeSurfer, average over eight 3 T sites. Forty
healthy adults of mean age 63, two sessions a mean 17 days apart:

| Hippocampus | Amygdala | Caudate | Putamen | Pallidum | Thalamus | Lateral ventricle |
|---|---|---|---|---|---|---|
| 3.26 % | 7.03 % | 2.57 % | 4.61 % | 7.44 % | 4.97 % | 2.35 % |

Why this benchmark: cross-sectional FreeSurfer is the established per-visit method, and this is its published error
between sessions in people of the same age range. PIE's visits are a year or more apart, which is harder: real
change that is not a straight line, scanner drift and software updates all land in the residual. So the residual
overstates the measurement noise, and "no larger than the benchmark" is a bar set against PIE.

Disclosed: PIE's **same-day** noise in these units is about a quarter to two thirds of the benchmark (hippocampus
0.37, lateral ventricles 0.36, caudate highest at 0.66). So the gate holds if the noise between visits is up to
about twice the same-day noise, and fails from about three times.

Confidence intervals: 2,000 bootstrap resamples of participants.

### 2. The first visit against the later ones

For each participant with three or more visits, a straight line is fitted through the visits **after the first**.
The step is the first visit's volume minus what that line gives at the first visit's time, in % of the
participant's mean volume.

- Group value: the weighted mean of the steps. The weight is the inverse of the variance factor of that
  extrapolation, 1 + 1/m + (t₀ − mean t)² / Σ(t − mean t)², with m later visits at times t.
- CI: 2,000 bootstrap resamples of participants.

A step away from zero means the first visit is off the line: more head motion in a first scan, or a protocol or
software change after baseline. It would bias every change measured from the first visit. Change that speeds up
strongly over time also reads as a step; the test cannot tell the two apart, and both count against the gate.

### 3. Annualised change

For each participant whose visits on one scanner span 0.75 years or more: the slope of the straight line through
all their visits, in % of their own mean volume per year. The group value is the median, with a bootstrap 95 % CI
(2,000 resamples).

The 0.75-year minimum keeps annual visits that fall a few weeks short of a year (52 of the 320 participants span
0.75 to 1.0 years; 4 span less and are left out).

## Gates

| Gate | Measure | Holds when | Structures |
|---|---|---|---|
| **1. Noise** | noise between visits ÷ the published error | the 95 % CI ends **at or below 1** | the median over the seven structures; hippocampus; lateral ventricles |
| **2. No step** | mean first-visit step, left + right | the 95 % CI lies **inside ±1.5 %** of the volume | hippocampus; lateral ventricles |
| **3. Change** | median annualised change, left + right | the median lies in the window **and** the 95 % CI excludes 0 | hippocampus **−2.0 to −0.27 %/yr**; lateral ventricles **+0.5 to +6.0 %/yr** |

**Why these two structures.** They are the two with the best-documented change in ageing and in Parkinson's, they
move in opposite directions (so a global scaling error cannot pass both), and their noise is low. The other six are
reported.

**Hippocampus window.**

- Fraser et al. 2015, meta-analysis of healthy ageing: 0.98 %/yr loss (95 % CI 0.27 to 1.70) in studies of mean age
  55 to under 70; 1.12 %/yr (0.86 to 1.38) at 70 and over.
- Fjell et al. 2009: 0.84 % in one year in healthy adults of mean age 76.
- In Parkinson's (read 16 December, before the freeze; both FreeSurfer, 3 T, two scans about 18 months apart):
  - Mak et al. 2015, Table 2, change over 18 months, left and right: −1.5 % and −1.7 % with normal cognition
    (66 patients, mean age 63); −3.2 % and −5.3 % with mild cognitive impairment (39, mean age 69); −0.8 % and
    −1.7 % in 37 controls. Per year (my division by the scan interval): about −1.0 and −1.1 %; −2.1 and −3.5 %;
    −0.5 and −1.0 %.
  - Foo et al. 2017, Table 2, change over a mean 1.3 years, left and right: −1.87 % and −1.45 % in 42 patients who
    stayed cognitively normal; −2.63 % and −1.70 % in 12 who developed mild cognitive impairment. Per year (my
    division): about −1.4 and −1.1 %; −2.0 and −1.3 %.
- The slow end, −0.27, is Fraser's lower bound, as in the October pilot.
- The fast end, −2.0, was first set by judgement at about twice the healthy rate. The two Parkinson's studies
  support it: patients without cognitive impairment lose about 1.0 to 1.4 % a year, and 2 % a year and more is
  what patients with mild cognitive impairment lose. A median beyond −2.0 in this sample, most of which is early
  or prodromal, would not be plausible. The window was not changed.

**Ventricle window.**

- Fjell et al. 2009: +4.40 % in one year in healthy adults of mean age 76.
- Mak et al. 2017, Parkinson's, 18 months: +2.1 % (SD 4.3) with normal cognition (mean age 63), +6.9 % (SD 5.2)
  with mild cognitive impairment (mean age 69). Per year: about +1.4 % and +4.6 %.
- The window spans those. The slow end leaves room for a median below the mean (ventricular change is skewed);
  the fast end sits above the rate of healthy 76-year-olds.

**Step margin.** ±1.5 % is the smallest step this sample can rule out reliably: with no step and noise between
visits of twice the same-day noise, the gate holds in 96 % of synthetic sets. A margin of ±1 % held in only 65 %
(see [Synthetic calibration](#synthetic-calibration-before-the-freeze)). For the hippocampus 1.5 % is as much as a
year and a half of expected change, so this gate rules out a gross artefact, not a small one. The estimate and its
CI are reported.

## Outcomes (fixed now)

| Gates | Outcome | What the documentation then says |
|---|---|---|
| All three hold | **Validated for group-level change** | Group change in hippocampus and lateral ventricles from per-visit volumes is validated in patients and prodromal participants on one scanner, with the limits below |
| 2 and 3 hold, 1 fails | **Validated for group-level change, noisier than the published benchmark** | As above, with the measured noise and the failed bar stated beside it |
| 2 or 3 fails | **Not validated** | Change from per-visit volumes is not validated; the failed gate is named |

Whatever the outcome:

- the statement that the same-day MDC95 is the noise floor for change is replaced by the measured figure between
  visits;
- every number is reported;
- the test is not run again. A rerun is a new, dated pre-registration.

## Reported regardless

No gate on any of these.

- **All eight structures:** noise between visits with its CI, its ratio to the benchmark and to the same-day
  noise, and the noise without the most deviant 5 % of participants; MDC95 between visits beside the same-day
  MDC95, for each of the 15 volumes and each left + right sum.
- **First-visit step** for all eight, weighted mean with CI and the unweighted median.
- **Annualised change** for all eight: median, CI, mean and SD, beside Fjell's one-year figures in healthy adults.
- **By cohort:** the same for PD and for prodromal participants, and the difference of their medians with a CI.
- **By span:** total change and the spread of annualised change in three bands of follow-up.
- **A second view of the step:** the intercept of % change since the first visit against years, over every later
  visit. It also moves when participants followed for longer change at another rate, which is why it is not the gate.
- **Individuals:** the share of participants whose total change exceeds the MDC95 between visits.
- **Sample sizes:** participants per group needed to detect a 25 % slowing of the mean annualised change (two-sided
  5 %, 80 % power), from the measured mean and SD.
- **Scanner changes:** annualised change in the 57 participants with a visit on another scanner, and its spread
  beside the same-scanner spread.
- **Flow:** every count from the table's rows to each gate's participants.

## What this test does not show

- **Nothing about controls.** PIE has no control with a follow-up scan. The test cannot show that PIE separates
  disease from ageing in the rate of change, and the healthy-ageing rates are used here on people who are not
  healthy controls. That is an approximation.
- **Plausible is not accurate.** The windows are wide. A bias of half a percent per year in the hippocampus would
  pass.
- **A small first-visit offset is not ruled out.** The gate rules out 1.5 % and more.
- **Groups, not individuals.** At one to two years most individual changes are expected to lie inside the noise.
  The share beyond it is reported.
- **One scanner per participant.** Change across a scanner change is reported, not validated. "Same scanner" is the
  same device: software updates are not tracked and add to the noise.
- **One setting.** Almost all Siemens 3 T, first scans mostly from 2021 to 2023, follow-up mostly one to two years.
- **A straight line through three visits** cannot separate real curvature from noise or from a step. Both errors
  count against PIE.
- **Not the longitudinal stream**, not longitudinal ComBat, not cortical thickness, not any other modality.

## Synthetic calibration (before the freeze)

Every value and label generated; nothing from a participant. The synthetic sets have the planned shape: 161 and 194
participants in two groups, two to four visits about one to two years apart, a scanner change in about one in six,
29 same-day pairs. The set of the dry run gives 103 participants for gates 1 and 2 and 309 for gate 3 (planned: 106
and 316). Known truth: hippocampus about −1.0 %/yr, lateral ventricles about +2.7 %/yr (skewed), noise at the same-day
level, change in a straight line.

### What it changed in the design

- **Step margin.** The first version asked for the CI inside ±1 %. With no step and twice the same-day noise it
  held in 65 % of sets: too often a failure with nothing wrong. Widened to ±1.5 %.
- **Shortest span.** The first version asked for one year. Counts showed 52 participants a few weeks short of it.
  Lowered to 0.75 years.
- **Gates 1 and 2 on the CI**, not on the point estimate, so that an imprecise estimate cannot pass by luck.

Added on 16 December from the checks on the real table, not from the calibration: the **empty-label rule** (all 15
volumes above 0; see [Disclosure](#disclosure-what-has-already-been-seen)). The synthetic data have no empty label,
so the calibration below gives the same numbers with and without the rule (checked: identical output).

### The final design on synthetic sets

200 sets per row (bootstrap 300 resamples per set; the real run uses 2,000). Script sha256 `2060d6ec…` (the
version with the empty-label rule; run 16 December).

| Synthetic truth | Gate 1 holds | Gate 2 holds | Gate 3 holds | Validated | Validated, noisier | Not validated |
|---|---|---|---|---|---|---|
| As planned | 100 % | 100 % | 100 % | 200 | 0 | 0 |
| Noise × 1.5 | 100 % | 100 % | 100 % | 200 | 0 | 0 |
| Noise × 2 | 100 % | 96 % | 100 % | 193 | 0 | 7 |
| Noise × 2.5 | 43 % | 84 % | 100 % | 77 | 92 | 31 |
| Noise × 3 | 0 % | 56 % | 100 % | 0 | 111 | 89 |
| Noise × 4 | 0 % | 15 % | 99 % | 0 | 30 | 170 |
| First visit +1 % | 100 % | 71 % | 100 % | 143 | 0 | 57 |
| First visit +1.5 % | 100 % | 1 % | 61 % | 0 | 0 | 200 |
| First visit +2 % | 100 % | 0 % | 0 % | 0 | 0 | 200 |
| First visit −2 % | 100 % | 0 % | 0 % | 0 | 0 | 200 |
| First visit +3 % | 100 % | 0 % | 0 % | 0 | 0 | 200 |
| Noise × 2 and first visit +2 % | 100 % | 0 % | 4 % | 0 | 0 | 200 |
| Change speeding up 5 % a year | 100 % | 100 % | 100 % | 200 | 0 | 0 |
| Noise × 2, speeding up 5 % a year | 100 % | 97 % | 100 % | 195 | 0 | 5 |
| Change speeding up 20 % a year | 100 % | 78 % | 100 % | 156 | 0 | 44 |
| No change at all | 100 % | 100 % | 0 % | 0 | 0 | 200 |
| Half the change | 100 % | 100 % | 100 % | 200 | 0 | 0 |
| Twice the change | 100 % | 100 % | 57 % | 114 | 0 | 86 |

Reading:

- With nothing wrong the test passes, up to twice the same-day noise.
- Gate 2 fails for a first-visit step of 1.5 % or more, and gate 3 for no change.
- From three times the same-day noise gate 1 fails in every set. The outcome is then "validated, noisier" or
  "not validated", depending on whether the step can still be bounded.
- A step of 1 % is inside the margin and mostly passes: the gate does not claim to exclude it.
- Half the expected change still passes: such rates are inside the published range.
- Twice the expected change sits on the fast edges of the windows.
- Change that speeds up by 20 % a year fails in a fifth of sets, through gate 2. Published rates rise far more
  slowly with age (ventricles: about 1.4 %/yr at 63 with Parkinson's, 4.4 %/yr at 76 in health).

### Full dry run of the script

One synthetic set through the whole script (seed 1): noise ratio 0.36 (hippocampus 1.22 % against 3.26, ventricles
0.79 % against 2.35); step −0.25 % [−0.57, +0.09] and +0.01 % [−0.19, +0.22]; change −1.05 %/yr [−1.13, −0.92] and
+2.78 %/yr [+2.33, +3.07]; all gates hold. These are synthetic numbers.

### What the calibration does not show

The synthetic noise is normal, independent between visits and between hemispheres, and the same in everyone. Real
errors have heavier tails, left and right errors are correlated, and scanners get software updates. The calibration
shows that the rules do what they are meant to under its assumptions. It does not predict the result.

## Where it runs

On the ARM64 machine (Windows 11, WSL2 Ubuntu 24.04, `~/PIE/venv_imaging`), from the tables listed under
[Sample](#sample). The analysis is arithmetic on a table (NumPy and pandas): no segmentation, no registration, no
GPU. It takes under a minute. Running it there is part of this plan, not a deviation.

## Deviations policy

Any change after the freeze is written here, dated, **before** it is acted on, with the reason. A change made after
a result has been seen is marked as such and the affected result is reported as exploratory.

## Analysis code

- `scripts/analyse_t1_change_pervisit.py`: selection, the three analyses, the gates and the outcome. It refuses to
  write a second real result.
- `tests/test_analyse_t1_change_pervisit.py`: 10 tests on synthetic data (known change recovered; noise in the
  published unit; fourfold noise, a first-visit offset and no change each fail their gate; scanner-change visits
  stay out of the gates; exact lines give zero noise and zero step; exclusions counted, an empty label among them;
  too few participants stops the run; a second real result is refused).

```
PYTHONPATH=. python scripts/analyse_t1_change_pervisit.py --derived <derived> --ppmi <study_data> --out <dir>
```

The sha256 of both files, taken in a clean LF clone, is in the freeze entry of the [run log](#run-log).

## Run log

Newest first.

### 2026-12-16: frozen

Drafted 15 December (`df26a0c`); final draft 16 December (`10868c4`: Parkinson's hippocampus rates read for the
window, which was kept; the empty-label rule; counts taken with the script). Frozen at the commit that adds this
entry. Nothing below was computed on real volumes.

**Code**, sha256 in a clean LF clone at `10868c4` (the freeze commit changes documentation only):

| File | sha256 |
|---|---|
| `scripts/analyse_t1_change_pervisit.py` | `2060d6ec91a61f34b3fb4e90b4dff2032226348f215ac015cd1a04565f5ed232` |
| `tests/test_analyse_t1_change_pervisit.py` | `99077513fa2d3694c78750e972cddda01eca135368569e852ecb2a6bf5f7a028` |
| `pie/imaging/manifest.py` (`t1_visits`, `QC`) | `2fbe5f0485253a983a4ff14d41b82b2f3ef35ab544b93deef7bf79962a09c3cf` |
| `pie/imaging/labels.py` (`covariates`) | `bdcbca65807518f7a38abf78de199ff60925eeec5af2c51ca0a1e889d4dcf5ed` |

**Inputs**, sha256:

| File | sha256 |
|---|---|
| `fastsurfer_idps.csv` (the copy with eTIV filled, 13 December) | `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459` |
| `fastsurfer_idps.pre_20261011.csv` | `fea097fc1eb643eea7ad669826adb1ea549bc18476baefb394eb548069a3387f` |
| `Participant_Status_08Sep2026.csv` (the cohort label; the only column of PPMI's study files this test uses) | `d95deab30ae667de3d7d804423e94c571dc56076406eaa9424b0379f1f0512f6` |
| `Demographics_08Sep2026.csv` (opened by `covariates`, not used) | `1ac42719371feb2f2084fc3bf922e3b2da2d88c2bb9e0fdda417d9a3b1c1453f` |
| `iu_genetic_consensus_20251025_08Sep2026.csv` (opened, not used) | `2b919de0cf2d0838502daf49c7ace04cd2c6582abc804e4088f83666caf188d2` |
| `Polygenic_Risk_Scores_08Sep2026.csv` (opened, not used) | `31c07b45b4a2190213db289cdc7074e2ba24491172a378c245eeae1fdbe3261f` |

There is no `t1_visual_qc.csv` in the derived folder: no scan is failed by a visual rating.

**Environment:** ARM64 machine (aarch64), WSL2 Ubuntu 24.04, Python 3.12.3, NumPy 2.3.5, pandas 3.0.3. Seed 20261215;
2,000 bootstrap resamples.

**Tests** in the clean clone at `10868c4`: 12 passed (the 10 of this test and the 2 of the October pilot's script,
which is unchanged).

**Order from here:** this entry is committed and pushed; the clean clone is updated; the hashes are taken again and
must be equal; the script is run once with the command under [Analysis code](#analysis-code); every number goes
into this log.

## References

- Fjell AM, Walhovd KB, Fennema-Notestine C, et al. One-year brain atrophy evident in healthy aging. *J Neurosci*
  2009;29:15223–15231. doi:10.1523/JNEUROSCI.3252-09.2009 (Table 2).
- Foo H, Mak E, Chander RJ, et al. Associations of hippocampal subfields in the progression of cognitive decline
  related to Parkinson's disease. *NeuroImage Clin* 2017;14:37–42. doi:10.1016/j.nicl.2016.12.008 (Table 2).
- Fraser MA, Shaw ME, Cherbuin N. A systematic review and meta-analysis of longitudinal hippocampal atrophy in
  healthy human ageing. *NeuroImage* 2015;112:364–374.
- Jovicich J, Marizzoni M, Sala-Llonch R, et al. Brain morphometry reproducibility in multi-center 3 T MRI studies:
  a comparison of cross-sectional and longitudinal segmentations. *NeuroImage* 2013;83:472–484.
  doi:10.1016/j.neuroimage.2013.05.007 (Table 4).
- Mak E, Su L, Williams GB, et al. Baseline and longitudinal grey matter changes in newly diagnosed Parkinson's
  disease: ICICLE-PD study. *Brain* 2015;138:2974–2986. doi:10.1093/brain/awv211 (Table 2).
- Mak E, Su L, Williams GB, et al. Longitudinal whole-brain atrophy and ventricular enlargement in nondemented
  Parkinson's disease. *Neurobiol Aging* 2017;55:78–90.
