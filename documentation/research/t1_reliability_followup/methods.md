# Using the T1 stability and motion review interfaces

[Volume plan](icv_protocol.md) · [Motion plan](motion_protocol.md) · [Log](README.md)

## Intracranial volume

The original Utrecht analysis compared one anatomical estimate against a composite of manual tissue, lesion and fluid labels. This study follows the same [FreeSurfer SynthSeg 2.0 robust](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg) estimate across sessions. Different measurement questions call for separate checks. A method could return almost the same incorrect value on every scan. A small average error against a manual reference could also conceal large individual differences between visits.

Use `pie.imaging.intracranial.run_synthseg_icv` on the original full T1. This runs the installed program, preserves the hard segmentation, checks for a nonempty mask and verifies that the exported soft volume agrees with the sum of the non-background structures. The default head-size variable in PIE remains unchanged. For the model background see [Billot et al.](https://doi.org/10.1073/pnas.2216399120).

```python
from pie.imaging.icv_reliability import volume_stability

# Rows are subjects. Each column is a visit or scanner. Values are in mm³.
visits = volume_stability(synthseg[["first", "last"]],
                          comparator=etiv[["first", "last"]])
systems = ["philips", "siemens", "ge"]
travellers = volume_stability(synthseg[systems], comparator=etiv[systems],
                              strata=phase_by_subject)
```

Prepare the visit and travel tables from a locked roster. The two examples assume tables restricted to the people in that comparison. In a combined cohort, select the repeat roster explicitly. Never restrict the roster according to the observed error. Labels, unique participant keys and complete positive values are required. The comparator is optional. It must contain exactly the same people and ordered columns. The phase variable is an indexed pandas Series. Each draw samples people within each phase, keeping every condition from a person together.

The primary statistic is the median across people of the individual range divided by the arithmetic mean, expressed as a percentage. With two visits this equals the absolute difference divided by their midpoint. It has a different interpretation with three systems, since a wider range is expected when more measurements are inspected. Directional shifts use the later column minus the earlier column. The limits in mL are the mean paired difference plus or minus 1.96 sample standard deviations. They describe differences between measurements. A bootstrap interval describes uncertainty about a statistic. A negative comparator contrast means SynthSeg had less spread within people.

[Previous MRI reliability work](https://pmc.ncbi.nlm.nih.gov/articles/PMC2866077/) distinguishes acquisition and scanner changes. Following the distinction between consistency and agreement in [Koo and Li](https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/), the secondary ICC uses a two-way single-measure absolute agreement calculation. It includes systematic column shifts. It depends on between-person heterogeneity. Here, the visit columns mean first and last on each person’s repeat scanner. The vendor columns are specific acquisitions with different GE hardware by phase. They cannot support a ranking of manufacturers. The panel is small, relatively young and includes delays between visits. None of these tests measures the ability to detect change from disease.

## A threshold tied to an acquisition protocol

Motion-sensitive features depend on field of view, interpolation, contrast and resolution. [Evidence on gradient, entropy and image-quality metrics](https://link.springer.com/article/10.1007/s10334-025-01266-y) motivates measuring several complementary properties while fixing preprocessing. In the earlier 3D study the score often put the two images in the correct order despite many incorrect single-image referrals. A threshold selected on another protocol can retain the ranking while changing the flag rate substantially.

Use `calibrate_review` for a fixed, independently trained, higher-is-worse score. Give it one independently sampled reference acquisition per person and an explicit protocol identifier that includes the score version. Keep participant identifiers stable across splits. The routine cannot resolve two different IDs belonging to one person.

```python
from pie.imaging.motion_calibration import calibrate_review

domain = "site/protocol/score-version"
rule = calibrate_review(reference_scores, calibration_ids,
                        protocol=domain, fitted_people=training_ids)
flags = rule.apply(new_scores, new_ids, protocol=domain)
```

The routine checks participant overlap, calibration uniqueness and protocol identity. The [Neyman-Pearson rule](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) uses a binomial tail to select an order statistic. For 60 independent reference scores with target specificity 0.90 and violation tolerance 0.05, the threshold is the 59th smallest. Only larger values are flagged. There is no eligible order statistic with fewer than 29 independent references. There is no guarantee of sensitivity. A hospital that selects only patients who needed repeat scans may have a different reference distribution from unselected practice. This procedure does not remove that limitation.

### New two-dimensional acquisitions

The clinical release provides selected slices. It omits intervening anatomy in some series. Reconstructing an artificial 3D T1 would introduce signal unrelated to motion. Use `slice_set_features` for a single acquisition of one person. Apply it independently to the paired acquisition. This interface rejects a full 3D volume.

1. Read a 2D image or a single in-plane slice with a singleton third dimension. Verify in-plane geometry, finite intensities and usable tissue. Use no through-plane spacing.
2. Within a centered ellipse, scale by the 0.5th and 99.5th percentiles and clip to the unit interval. Erode the central region above 0.12 by two pixels to reduce edge contamination. This is a signal mask, with no tissue labels.
3. Extract 14 in-plane summaries including gradient concentration and tails, directional energy ratio, entropy, fine-to-coarse gradient ratio, smoothing residual, Laplacian magnitude, local variation and short-lag directional changes. Smoothing uses 1.5 mm. Use the median and interquartile range across the supplied slices for 28 inputs. The feature set is axis-symmetric. Noise, registration, slice selection and static anatomical differences can still influence it.
4. Fit the scaler and logistic regression on the specified fitting people only. Set a separate threshold on the independent calibration references. Both steps keep their person keys privately to reject reuse. Do not pass role, file identifiers, ratings, pairing or demographics in the feature frame.

```python
from pie.imaging.motion_calibration import slice_set_features, fit_slice_review

features, private_voxel_digests = slice_set_features(slice_paths)
# Assemble one feature row per acquisition, with no patient or role columns.
model = fit_slice_review(fitting_features, fitting_ids, roles, protocol=domain)
cutoff = model.calibrate(calibration_reference_features, calibration_ids)
scores = model.score(test_features, test_ids, protocol=domain)
review = cutoff.apply(scores, test_ids, protocol=domain)
```

Use identifiers in the same row order as the feature arrays. A one-slice acquisition has zero interquartile range. The research program rejects repeated slice content. The rating analysis uses the worst available level per acquisition. The chance of observing a high maximum can increase with the number of selected slices. The ratings are supplied by the same source and have no role in fitting or threshold selection.

### Previously evaluated three-dimensional acquisitions

The former 3D scores use the MR-ART calibration and [whole-volume transfer pipeline](../../clinical_t1_methods.md). The 2D classifier does not process 3D images. The 3D analysis estimates what changes when the threshold alone is recalibrated within each sequence. Dependence from the earlier study precludes treating it as external confirmation. The exploratory noncontrast folds share reference people. No pooled cutoff or cross-sequence deployment is supported.

## Data credits

* Shaun Warrington and colleagues. [ON-Harmony, version 2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1), [study description](https://www.nature.com/articles/s41597-025-04822-2), CC0. PIE selected the stated subset and computed raw intracranial volume estimates and agreement statistics.
* Kehang Ma, Ronghui Gao, Chunchao Xia, Qiyong Gong and Huaiqiang Sun. [Clinical brain motion MRI, Figshare v2](https://doi.org/10.6084/m9.figshare.30978316.v2), [study description](https://www.nature.com/articles/s41597-026-08395-6), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PIE selected pairs, derived features, fitted and calibrated the specified rules, and summarized the ratings. The original 3D scores used [Nárai et al., MR-ART](https://doi.org/10.1038/s41597-022-01694-8).
