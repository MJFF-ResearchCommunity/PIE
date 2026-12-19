# Positive regional volumes in travelling MRI studies

PIE offers an opt-in calibration method for new people on previously calibrated scanners. The existing raw ComBat, longitudinal ComBat and unshrunk paired offset interfaces are unchanged. Use the [study protocol](preregistration_volume_combat.md) to interpret the evidence. No model is selected automatically.

See the [validation results](volume_combat_validation.md) for a breakdown of the negative predictions, the SRPBS reanalysis and the independent five-person feasibility check.

## Using the library

```python
from pie.imaging.volume_combat import fit_volume_combat

fit = fit_volume_combat(
    train, volume_columns, mode="paired_location",
    scanner="machine_protocol", subject="participant",
)
adjusted = fit.apply(held_out)
```

Supply separate pandas data frames. Train on a complete panel with one observation per person per scanner. One test row is sufficient. Use stable, consistently encoded participant identifiers across all splits. Give each instrument and acquisition protocol a distinct key. Fit anew inside every fold with the entire test person removed. Keep model objects private because they contain training participant codes. Use the same units, segmentation procedure, feature set and column names at application time.

| Mode | What enters training | At prediction |
|---|---|---|
| `paired_location` | Complete scanner panel and person effects on log volumes | Subtract a scanner shift from each log volume |
| `location` | Scanner and optional numeric linear covariates on log volumes | Subtract a scanner shift from each log volume |
| `location_scale` | Same design with a fitted residual variance correction | Supply all nonconstant protected covariates for centring and rescaling |

Fit multiple strictly positive features together. A change of features changes the estimated prior. No pseudocount is supplied. Nonpositive inputs, degenerate residuals, unknown scanners, participant overlap and numerical range errors stop the transformation. Reject any accidental reuse of the same person under different IDs when assembling the data. The library can only check the IDs supplied.

For the ordinary modes, pass `covariates=["age", "sex", "eTIV"]` for simple numeric predictors when appropriate. Never include a predicted outcome. Check `fit.dropped_constants` and `fit.outside_training_range(held_out)`. The range check flags individual marginal violations among fitted covariates. It cannot establish joint support or generalizability. Exponentiating a measurement is a unit conversion from log space. It does not yield a conditional arithmetic mean estimator.

### Estimation in the paired mode

For each feature, take the natural log and subtract the training person's mean across scanners. Average the differences over people to obtain one shift per scanner. Compute a pooled feature SD as the square root of the mean squared residual after both person and scanner effects. Divide each shift by this SD. For each scanner, compute the across-feature mean *b* and sample variance *t²* of these standardized shifts *g*. Replace *g* by *(t²g + b)/(t² + 1)* and multiply by the same SD. The resulting log shift depends only on the training panel. This equals the training adjustment in a balanced mean-only log ComBat fit with fixed participant indicators. The implementation uses a closed form to avoid introducing indicators for unseen people.

### Investigating an existing ComBat fit

```python
from pie.imaging.combat_diagnostics import combat_terms

terms = combat_terms(raw_prediction_model, held_out)
negative = terms.adjusted < 0
after_rescaling = negative & (terms.after_location > 0)
```

The arrays follow the observation order and the fitted feature order. This identity explains the original prediction. Removing the second step algebraically does not refit the empirical Bayes prior for a mean-only model. Never export the individual arrays. The aggregate replay is in `scripts/diagnose_combat_srpbs.py`.

## What the literature supports

This focused methods review covers empirical Bayes adjustment, use on structural MRI, repeated measures, nonnegative outcomes, leakage and tests of biological preservation. The choice for PIE is specific to strictly positive volumes in a fully crossed travelling cohort. These sources do not validate this particular combination of estimators.

### Why a real-valued adjustment can yield an impossible volume

[Johnson, Li and Rabinovic](https://pubmed.ncbi.nlm.nih.gov/16632515/) developed ComBat to stabilize batch adjustments by sharing information across many features. [Fortin et al.](https://pubmed.ncbi.nlm.nih.gov/29155184/) showed how it can remove scanner effects from cortical thickness while retaining age associations. The standard model shifts and rescales residuals on the measurement scale. Its output can cross zero even when the input, fitted centre and residual scale are all valid. Shrinking a scanner parameter toward a common prior does not impose a lower bound on the adjusted observation.

Let **y** be a held-out measurement, **c** its fitted covariate-adjusted centre, **a** the scanner location correction in volume units and **m** the inverse square root of the estimated variance factor. Define **s = y − a**. The output is **c + m(s − c)**. For a positive centre and m > 1, a positive s below **c(1 − 1/m)** becomes negative. For example, c = 100, s = 40 and m = 2 yield −20. The calculation is algebraically valid. It is incompatible with a strictly positive measurement. Very low fitted centres can also cause trouble when m < 1.

A log transform changes the working scale. Subtracting a fitted log shift corresponds to dividing by a positive factor. It respects a strictly positive domain if the result can be represented numerically. Clipping or dropping failed outputs would change the spread used for evaluation. A log transform alone says little about residual normality, the plausibility of a large extrapolation or the arithmetic-scale mean. In [a structural connectome comparison](https://doi.org/10.1002/hbm.70256), log transformation still left distributional violations for over 60% of edges. That is a caution from a different MRI phenotype. Zeros require a separate model or an acquisition failure decision.

### Why use a mean-only correction

[Zhang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6044013/) described a mean-only ComBat alternative, useful when differences in variance do not require correction. The study also gives examples where mean-only adjustment was insufficient. Here the reason for testing it is the small number of independent people informing each scanner's variance. A shift-only model deliberately leaves any genuine residual scale effect untreated. The paired and ordinary forms use the parametric convention implemented in [neuroCombat](https://github.com/Jfortin1/neuroCombat/blob/master/neuroCombat/neuroCombat.py#L321-L330), with unit weight and variance in the posterior mean for mean-only adjustments. PIE tests the result against neuroCombat 0.2.12.

Repeated scans improve the precision of *contrasts* but leave very little independent information about the population. In a nine-person bootstrap fit some people are repeated several times. Forty-eight training rows can represent substantially fewer than eight distinct people. Estimates of both biological regression slopes and scanner scales can then be fragile. Empirical Bayes pooling across the 91 correlated regional measurements cannot create new independent travellers.

### Why use travelling people as their own controls

[Maikusa et al.](https://doi.org/10.1002/hbm.25615) compared 56 structural scans of 20 people under three procedures. Their travelling-subject GLM and ComBat variants removed more measurement bias than ordinary ComBat. At least six participants were needed in one comparison with similar acquisition parameters. [Treit et al.](https://doi.org/10.3389/fneur.2022.826564) found that required numbers varied by region and that site correction made little difference to the age trajectories in their setting. Neither estimate is a universal sample-size rule. Five external travellers give a useful stress test with limited precision.

A complete crossed panel allows a scanner shift to be estimated from deviations around each training person's mean. Fixed differences in anatomy cancel from the training contrasts. This does not remove visit order, hardware drift or real within-person changes correlated with scanner. [Beer et al.](https://doi.org/10.1016/j.neuroimage.2020.117129) model within-person correlation in longitudinal ComBat. Longitudinal inference with real time trends is a different problem from calibrating one new scan of a previously unseen person. PIE estimates scanner shifts using only training people and applies those shifts without estimating a test-person effect.

### Why raw data and preservation checks matter

[Richter et al.](https://doi.org/10.1016/j.ynirp.2022.100136) studied 73 travellers and found little scanner effect for their structural measures. Harmonization could hide biological effects in some regions even though it helped diffusion measures. This motivates a raw baseline and a simulation with no scanner shift. [Marzi et al.](https://pubmed.ncbi.nlm.nih.gov/38263181/) showed why fitting the harmonizer before splitting data can inflate performance. The unit of separation here is a whole participant, including every bootstrap copy.

Checking the between-person SD helps detect severe compression or inflation. It cannot tell whether the same individuals keep their ranks, age and sex effects survive, or disease associations remain unbiased. [ComBatLS](https://doi.org/10.1002/hbm.70197) explicitly models covariate effects on dispersion. [CovBat](https://doi.org/10.1002/hbm.25688) addresses scanner effects in feature covariance. Neither question can be resolved by a marginal SD test. A [review of harmonization metrics](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257347/) also emphasizes evaluating preservation of the information needed by the downstream task. A distinct clinical study would need prespecified tests on relevant outcomes, a population with suitable overlap and enough independent participants for both fitting and validation.
