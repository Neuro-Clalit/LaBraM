# Healthy-scale brain age: measurement on five folds and read-outs on stored features

Branch `healthy-anchored-age`, 13 Dec 2026. Follow-up to `docs/healthy_anchored_brain_age.md`, whose
fold-0 run did not give dementia a larger gap than the plain model. Three proposals were run, none of
them with a new training run:

1. measure the gap on the out-of-fold recordings of all five fold models instead of one test split, against
   a smooth healthy curve and against patients of the same age (Section 2);
2. fit an age read-out that takes the diagnosis labels as inputs, with the age distribution balanced over
   the diagnoses, and set the labels to "healthy" (Section 3);
3. fit the age scale on the healthy reference only, as a regression and as a trajectory without shrinkage
   towards the mean age (Section 3).

**Result.**

* **Measurement (Section 2).** On 95,505 out-of-fold recordings the plain model `P4F_LN_L1` already gives
  dementia and stroke a positive gap. At the same age and sex, Harvard recordings with dementia are
  predicted 1.39 years [+1.09, +1.68] older than recordings of patients with a headache or a sleep
  disorder, and recordings with stroke 1.56 years [+1.30, +1.81] older. The fold-0 test split was too small
  to show it. The effect is about a fifth of the spread of healthy people of the same age, other diagnoses
  have it too, it is largest before 60 and absent above 80.
* **Label inputs set to "healthy" (Section 3).** No gain: −0.02 [−0.03, −0.01] for dementia in units of the
  healthy spread, and −0.01 [−0.03, −0.00] with the ages balanced over the diagnoses.
* **A scale fitted on healthy recordings only (Section 3).** No gain as a regression (−0.02 for dementia,
  +0.01 for stroke). A healthy trajectory removes the pull towards the mean age (slope of the reference gap
  +0.01 instead of −0.15 years per year on Harvard) but is 0.95 years less accurate on healthy recordings
  and separates patients from headache or sleep patients no better.
* **Why.** All age read-outs measure the same quantity (correlation 0.92 to 0.97 with the plain model's
  gap). The same features separate dementia by 0.66 of the healthy spread when read for the diagnosis
  instead of the age, three times the 0.21 of the age gap: most of what marks dementia in the EEG is not
  "looking older".
* **Decision (Section 4).** The plain model stays the brain-age model, and the gap of a group is measured
  as in Section 2 from now on. Label injection, a healthy-only scale and a wider reference are not pursued,
  and a further anchored training run is not recommended. Reporting a diagnosis score next to the age gap
  is left for a decision.

## 1. Aim and the three proposals

The aim is unchanged: a brain age on the scale of healthy people, so that a pathology that looks like
ageing in the EEG gives a positive gap. Section 6 of `docs/healthy_anchored_brain_age.md` left three
questions open, and each proposal answers one of them.

* **Was the measurement too weak?** The fold-0 test split holds 475 reference recordings and a few hundred
  recordings with dementia, so the interval of the dementia gap was 2 to 3 years wide. Each of the five
  `P4F_LN_L1` fold models has predictions for its own validation fold, about 19,000 recordings it did not
  train on. Together they cover 95,505 recordings (proposal 1).
* **Does a label input used as an age prior hide the gap?** The cascade run used "dementia" as information
  that the patient is old (`docs/status_cascade.md`, Section 6.3). If every age band has the same share of
  each diagnosis, a label carries no information about the age, and setting it to "healthy" can only
  remove what the label says about the EEG (proposal 2).
* **Does a scale fitted on healthy people only read pathology as age?** The anchored run answered this with
  a retrained encoder, which also lost accuracy. Here the encoder of the plain model is kept and only the
  last step, from the pooled recording feature to the age, is fitted again (proposal 3).

Three conditions were set before the runs. A method passes when

1. the gaps of dementia and of stroke exceed the gap of patients of the same age with headache or a sleep
   disorder, with an interval that excludes 0, on the out-of-fold recordings;
2. its age is within 0.2 years of the plain model's MAE on the healthy reference recordings;
3. the calendar-age prediction of the plain model is unchanged.

Condition 3 holds by construction for everything in this document: the plain model stays as it is, and a
read-out is a second output computed from its pooled feature.

## 2. Measurement on the out-of-fold recordings (proposal 1)

### 2.1 Recordings

Fold $k$ of the five-fold study is the validation fold of fold model $k$; the model trained on the other
four folds. Every recording of the cross-validation pool is therefore predicted once by a model that did
not train on it (`labram/eval/fm_compare.py::cv_validation`). The epoch of each fold model was chosen on
its validation fold, which favours its MAE there slightly but not a difference between groups of
recordings. The pool has 95,505 adult recordings of
65,985 people (Harvard 52,258, Temple 13,727); the test split of 7,612 recordings is not part of it. The
out-of-fold MAE is 6.38 years for `P4F_LN_L1` ("P4F", the plain model), 6.43 for REVE and 6.15 for the mean
of the two models of a fold ("P4F + REVE").

The reference classes are those of Eq. (2.1) of `docs/healthy_anchored_brain_age.md`: **healthy
reference** = normal report and no diagnosis group, **outside** = abnormal report or at least one
diagnosis group, **unknown** = no report and no diagnosis group. Table 2.1 counts them and Table 2.2 gives
the reference recordings per age band.

### Table 2.1. Out-of-fold recordings by reference class

Recordings (people) of the five validation folds, adults.

| source | healthy reference | outside | unknown | all |
|---|---:|---:|---:|---:|
| Harvard | 2,815 (2,688) | 42,346 (33,068) | 19,306 (16,888) | 64,467 (52,258) |
| Temple | 10,439 (5,593) | 18,141 (8,955) | 2,458 (703) | 31,038 (13,727) |

### Table 2.2. Healthy reference recordings per age band

Out-of-fold recordings and people of the healthy reference.

| age | Harvard recordings | Harvard people | Temple recordings | Temple people |
|---|---:|---:|---:|---:|
| 18–29 | 883 | 835 | 1,877 | 1,112 |
| 30–39 | 414 | 397 | 1,512 | 888 |
| 40–49 | 341 | 330 | 1,904 | 1,160 |
| 50–59 | 375 | 367 | 2,167 | 1,212 |
| 60–69 | 377 | 363 | 1,577 | 818 |
| 70–79 | 286 | 273 | 978 | 485 |
| 80+ | 139 | 136 | 424 | 260 |

### 2.2 Two ways to compare a group with people of the same age

The gap of recording $i$ with predicted age $\hat a_i$ and calendar age $a_i$ (years) is

$$g_i = \hat a_i - a_i . \tag{2.1}$$

Every model of this project predicts old people too young and young people too old, so a group's mean gap
says more about its age than about its brain. Section 6 of the anchored-head document compared a group
with the reference recordings of the same 10-year band. That leaves an error when the group is older than
the reference inside a band: above 70 the Harvard recordings with dementia are 78.7 years old on average
and the reference recordings 77.3, and the reference gap falls by 0.45 years per year of age there. Two
comparisons without that error are used here.

**Against a healthy curve.** For each source $s$ (Harvard, Temple) a smooth curve of the gap over age and
sex is fitted by least squares on the reference recordings of that source:

$$c_s(a, m) = \beta_{s0} + \sum_{j=1}^{3} \beta_{sj}\, N_j(a) + \beta_{s4}\, m + \beta_{s5}\, m\, N_1(a) , \tag{2.2}$$

where $m$ is 1 for men and 0 for women (0.5 when the sex is not recorded), $N_1(a) = (a - 50)/20$ and
$N_2, N_3$ are the two further terms of a natural cubic spline with knots at 30, 45, 60 and 75 years, so
the curve is linear below 30 and above 75
(`labram/eval/healthy_scale.py::natural_spline`, `curve_design`). The gap of a group $G$ of recordings of
source $s$ against the curve, and the same in units of the spread of healthy people, are

$$\Delta_G = \frac{1}{\lvert G\rvert} \sum_{i \in G} \bigl(g_i - c_s(a_i, m_i)\bigr), \qquad
d_G = \frac{\Delta_G}{\sigma_s} , \tag{2.3}$$

where $\sigma_s$ is the standard deviation of $g_i - c_s(a_i, m_i)$ over the reference recordings of the
source (`curve_adjusted_gap`). $\Delta_G$ is in years; $d_G$ has no unit and can be compared between age
scales with a different spread.

**Against another group at the same age.** For a group $T$ and a comparison group $C$,

$$D_{T,C} = \frac{\sum_h n_{T,h}\,\bigl(\bar g_{T,h} - \bar g_{C,h}\bigr)}{\sum_h n_{T,h}} , \tag{2.4}$$

where $h$ runs over the cells of source, sex and age in whole years that hold at least one recording of
each group, $n_{T,h}$ is the number of recordings of $T$ in the cell and $\bar g_{T,h}$, $\bar g_{C,h}$
are the mean gaps of the two groups in it (`matched_contrast`). The comparison needs no healthy curve. In
every row of Table 2.5 all recordings of $T$ are in a cell with a comparison recording.

All intervals are 95 % intervals from 1,000 bootstrap samples of people; the curve of Eq. (2.2) is fitted
again in every sample, and the two groups of Eq. (2.4) are resampled together. Cells with fewer than 10
recordings or 10 people are not shown.

### 2.3 Results

Table 2.3 gives the gap of every Harvard group for the plain model, Table 2.4 the two target groups per
age range, Table 2.5 the comparisons at the same age for the three models, and Table 2.6 the Temple
groups. Figure 2.1 shows Tables 2.3 and 2.4 and Figure 2.2 shows Table 2.5.

### Table 2.3. Gap per group within Harvard, plain model, out of fold

"gap": mean of Eq. (2.1); "against bands": the comparison with the reference recordings of the same
10-year band (Eq. (4.1) of the anchored-head document); "against the curve": $\Delta_G$ of Eq. (2.3) with
its 95 % interval; $d$: $d_G$ of Eq. (2.3), with $\sigma = 6.68$ years. Years. A recording can be in
several groups.

| group | recordings | people | mean age | gap | against bands | against the curve | $d$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| healthy reference | 2,815 | 2,688 | 45.0 | +0.40 | 0 | 0 |  |
| all outside the reference | 42,346 | 33,068 | 54.4 | −0.28 | +0.61 [+0.33, +0.90] | +0.70 [+0.38, +1.00] | +0.10 |
| no report, no diagnosis | 19,306 | 16,888 | 54.4 | −0.21 | +0.76 [+0.48, +1.06] | +0.90 [+0.59, +1.23] | +0.14 |
| — with a health record | 13,303 | 11,383 | 53.5 | −0.10 |  | +0.89 [+0.57, +1.23] | +0.13 |
| — without a health record | 6,003 | 5,505 | 56.1 | −0.47 |  | +0.93 [+0.56, +1.30] | +0.14 |
| stroke | 6,626 | 4,815 | 65.2 | −1.11 | +1.51 [+1.10, +1.95] | +1.69 [+1.26, +2.14] | +0.25 |
| multiple sclerosis | 835 | 659 | 51.4 | +1.48 | +1.52 [+0.85, +2.18] | +1.55 [+0.89, +2.23] | +0.23 |
| dementia | 4,473 | 3,206 | 72.1 | −3.14 | +0.91 [+0.42, +1.50] | +1.46 [+0.93, +2.01] | +0.22 |
| movement disorders | 8,454 | 6,170 | 58.6 | −0.28 | +1.24 [+0.90, +1.60] | +1.28 [+0.91, +1.65] | +0.19 |
| depression | 11,676 | 8,753 | 55.4 | +0.07 | +0.98 [+0.66, +1.32] | +1.03 [+0.69, +1.41] | +0.15 |
| tumours | 3,712 | 2,722 | 57.4 | −0.26 | +0.93 [+0.52, +1.34] | +0.92 [+0.49, +1.34] | +0.14 |
| other diagnosis | 2,905 | 2,230 | 52.7 | −0.10 | +0.78 [+0.42, +1.20] | +0.87 [+0.48, +1.28] | +0.13 |
| electrographic seizure | 4,658 | 4,210 | 54.2 | −0.12 | +0.75 [+0.38, +1.11] | +0.86 [+0.48, +1.23] | +0.13 |
| headache disorders | 16,173 | 12,152 | 53.8 | −0.18 | +0.53 [+0.24, +0.85] | +0.63 [+0.28, +0.95] | +0.09 |
| sleep disorders | 12,951 | 9,841 | 57.5 | −0.64 | +0.61 [+0.30, +0.95] | +0.61 [+0.26, +0.96] | +0.09 |
| epilepsy | 20,576 | 14,417 | 50.0 | +0.30 | +0.47 [+0.19, +0.77] | +0.51 [+0.21, +0.79] | +0.08 |
| clinical seizure | 20,671 | 14,500 | 50.0 | +0.30 | +0.47 [+0.19, +0.77] | +0.51 [+0.21, +0.79] | +0.08 |

### Table 2.4. Dementia and stroke per age range, Harvard, plain model

Columns as Table 2.3.

| group | age | recordings | people | gap | against the curve | $d$ |
|---|---|---:|---:|---:|---:|---:|
| dementia | 18–59 | 580 | 377 | +3.43 | +2.62 [+1.61, +3.47] | +0.39 |
| dementia | 60–69 | 995 | 724 | −0.42 | +1.21 [+0.46, +1.95] | +0.18 |
| dementia | 70–79 | 1,631 | 1,269 | −3.25 | +1.81 [+1.13, +2.43] | +0.27 |
| dementia | 80+ | 1,267 | 1,025 | −8.16 | +0.68 [−0.32, +1.70] | +0.10 |
| stroke | 18–59 | 1,992 | 1,451 | +3.99 | +2.87 [+2.26, +3.42] | +0.43 |
| stroke | 60–69 | 1,760 | 1,288 | −0.17 | +1.33 [+0.68, +2.00] | +0.20 |
| stroke | 70–79 | 1,816 | 1,432 | −3.42 | +1.47 [+0.85, +2.07] | +0.22 |
| stroke | 80+ | 1,058 | 845 | −8.30 | +0.48 [−0.54, +1.52] | +0.07 |

### Table 2.5. Comparison at the same age, sex and source, Harvard

$D_{T,C}$ of Eq. (2.4) with its 95 % interval (years) for the three out-of-fold models. "headache or
sleep": recordings with a headache or a sleep disorder and neither dementia nor stroke; "any other
patient": recordings outside the reference with neither dementia nor stroke; "unknown": no report and no
diagnosis.

| group $T$ | comparison group $C$ | recordings | comparison recordings | P4F | REVE | P4F + REVE |
|---|---|---:|---:|---:|---:|---:|
| dementia | headache or sleep | 4,473 | 16,434 | +1.39 [+1.09, +1.68] | +1.47 [+1.16, +1.77] | +1.43 [+1.14, +1.70] |
| dementia | any other patient | 4,473 | 32,449 | +1.24 [+0.96, +1.51] | +1.27 [+0.98, +1.54] | +1.25 [+0.98, +1.51] |
| dementia | healthy reference | 4,473 | 2,815 | +1.37 [+0.84, +1.95] | +1.40 [+0.88, +1.99] | +1.39 [+0.89, +1.94] |
| dementia | unknown | 4,473 | 19,267 | +0.59 [+0.33, +0.87] | +0.39 [+0.10, +0.68] | +0.49 [+0.23, +0.75] |
| stroke | headache or sleep | 6,626 | 16,434 | +1.56 [+1.30, +1.81] | +1.75 [+1.48, +1.98] | +1.65 [+1.40, +1.89] |
| stroke | any other patient | 6,626 | 32,449 | +1.39 [+1.15, +1.62] | +1.52 [+1.28, +1.75] | +1.45 [+1.23, +1.67] |
| stroke | healthy reference | 6,626 | 2,815 | +1.69 [+1.25, +2.14] | +1.81 [+1.38, +2.25] | +1.75 [+1.32, +2.17] |
| stroke | unknown | 6,626 | 19,267 | +0.72 [+0.49, +0.97] | +0.68 [+0.43, +0.92] | +0.70 [+0.47, +0.93] |
| dementia without stroke | headache or sleep | 3,270 | 16,434 | +1.19 [+0.85, +1.50] | +1.24 [+0.91, +1.55] | +1.22 [+0.90, +1.51] |
| dementia without stroke | healthy reference | 3,270 | 2,815 | +1.18 [+0.65, +1.77] | +1.19 [+0.67, +1.83] | +1.19 [+0.68, +1.78] |
| stroke without dementia | headache or sleep | 5,423 | 16,434 | +1.48 [+1.22, +1.74] | +1.67 [+1.39, +1.93] | +1.57 [+1.32, +1.81] |
| stroke without dementia | healthy reference | 5,423 | 2,815 | +1.64 [+1.21, +2.09] | +1.78 [+1.34, +2.22] | +1.71 [+1.29, +2.16] |
| headache or sleep | healthy reference | 16,434 | 2,815 | +0.26 [−0.08, +0.57] | +0.23 [−0.10, +0.54] | +0.25 [−0.08, +0.55] |
| unknown | healthy reference | 19,267 | 2,815 | +0.90 [+0.58, +1.20] | +1.01 [+0.70, +1.34] | +0.95 [+0.64, +1.26] |
| unknown | headache or sleep | 19,267 | 16,434 | +0.60 [+0.44, +0.76] | +0.74 [+0.59, +0.90] | +0.67 [+0.52, +0.82] |

### Table 2.6. Gap per group within Temple, plain model, out of fold

Columns as Table 2.3, $\sigma = 7.76$ years. Temple codes traumatic brain injury, substance use and
bipolar disorder, which Harvard's extract does not; its dementia group is small.

| group | recordings | people | mean age | gap | against the curve | $d$ |
|---|---:|---:|---:|---:|---:|---:|
| all outside the reference | 18,141 | 8,955 | 54.4 | +0.17 | +1.71 [+1.36, +2.04] | +0.22 |
| no report, no diagnosis | 2,458 | 703 | 52.4 | +0.37 | +1.32 [+0.47, +2.13] | +0.17 |
| traumatic brain injury | 364 | 189 | 46.7 | +3.69 | +3.50 [+1.56, +5.40] | +0.45 |
| substance use | 1,204 | 679 | 47.2 | +3.18 | +2.48 [+1.51, +3.37] | +0.32 |
| stroke | 1,121 | 496 | 63.1 | −1.68 | +2.24 [+1.28, +3.26] | +0.29 |
| dementia | 82 | 47 | 75.1 | −6.30 | +2.20 [−0.34, +4.65] | +0.28 |
| bipolar disorder | 314 | 223 | 44.7 | +2.65 | +1.61 [+0.52, +2.79] | +0.21 |
| epilepsy | 846 | 287 | 50.5 | +0.08 | +0.59 [−0.73, +2.00] | +0.08 |
| clinical seizure | 2,228 | 1,042 | 48.1 | +0.45 | +0.44 [−0.22, +1.14] | +0.06 |

### Figure 2.1. Gap against the healthy curve, Harvard, plain model

$\Delta_G$ of Eq. (2.3) with its 95 % interval, out-of-fold recordings of the plain model (years).
(a) The groups of Table 2.3. (b) Dementia and stroke per age range (Table 2.4).

![Figure 2.1](figures/healthy_scale/fig_2_1_groups.png)

### Figure 2.2. Dementia and stroke against other groups of the same age

$D_{T,C}$ of Eq. (2.4) with its 95 % interval, Harvard, plain model (years); the comparison groups of
Table 2.5. (a) All recordings with the diagnosis. (b) Recordings with dementia and no stroke, and with
stroke and no dementia.

![Figure 2.2](figures/healthy_scale/fig_2_2_contrasts.png)

### 2.4 Reading

**The plain model already meets condition 1.** At the same age and sex, Harvard recordings with dementia
are predicted 1.39 years [+1.09, +1.68] older than recordings of patients with a headache or a sleep
disorder, and recordings with stroke 1.56 years [+1.30, +1.81] older (Table 2.5, Figure 2.2(a)). The
difference holds against any other patient and against the healthy reference, without the other of the
two diagnoses (Figure 2.2(b)), and for REVE and the mean of the two encoders. Against the healthy curve
the gaps are +1.46 years for dementia and +1.69 for stroke (Table 2.3, Figure 2.1(a)).

**The fold-0 test split could not show it.** There the plain model's dementia gap was +1.16 years with an
interval of [−0.27, +2.50] (Table 6.1 of the anchored-head document), 2.8 years wide; out of fold the
interval is 1.1 years wide against the curve and 0.6 years against headache and sleep patients. The
comparison by 10-year bands also understates dementia, +0.91 against +1.46 years, because of the age
difference inside the oldest band (Section 2.2); for every other group the two agree within 0.2 years
(Table 2.3).

**The effect is small and it is not specific to dementia.** In units of the spread of healthy people it is
0.22 for dementia and 0.25 for stroke (Table 2.3): about one fifth to one quarter of a standard deviation.
Multiple sclerosis (+1.55 years) and movement disorders (+1.28) are as high, and every Harvard patient
group is above the reference. On Temple, traumatic brain injury (+3.50), substance use (+2.48) and
stroke (+2.24) are the highest (Table 2.6).

**The effect is largest in the young and absent above 80.** Dementia before 60 has +2.62 years and stroke
before 60 +2.87; above 80 neither interval excludes 0 (Table 2.4, Figure 2.1(b)). Above 80 the reference
is thin (139 Harvard recordings, Table 2.2), the curve is a straight line continued from 75, and the model
predicts these recordings 8 years too young on average, so differences between people are compressed.

**Recordings without a report are not a healthy reference.** The 19,306 Harvard recordings with no report
and no diagnosis are predicted 0.90 years [+0.58, +1.20] older than reference recordings of the same age,
with or without a health record (Tables 2.3 and 2.5), and 0.60 years older than headache and sleep
patients. Adding them to the reference would move its zero by most of a year, so the reference stays as
it is. Patients with a headache or a sleep disorder are close to the reference (+0.26 years
[−0.08, +0.57]) and almost six times as many, which is why they serve as the comparison group.

## 3. Read-outs on stored features (proposals 2 and 3)

### 3.1 Features

A bag model predicts the age of a recording from one vector: the attention pool's output over the window
vectors, $z_i \in \mathbb{R}^{264}$ for `P4F_LN_L1` (200 values of the class token and 64 of the projected
window features), which the linear head turns into the age. `scripts/pooled_features.py` writes $z_i$ and
the model's own prediction for every recording of each fold model's validation fold and of the test split,
i.e. only for recordings the model did not train on. Fold model 0 fits the scored sample of its training
recordings to 3.6 years and its validation recordings to 6.4, so a read-out fitted on training features
would be fitted on memorised ones. The features of the five fold models are not comparable with each
other; every read-out is therefore fitted per fold model. Table 3.1 lists the five sets; the script's own
predictions reproduce the logged errors.

### Table 3.1. Pooled features per fold model

Recordings with features per fold model and the MAE of the model's own prediction on them (years), equal
to the logged values; "healthy reference": reference recordings of the validation fold. The predictions
differ from the ones the run saved by 0.005 to 0.006 years on average (largest difference 0.11 years),
which is the rounding of the saved values.

| fold model | validation recordings | healthy reference | validation MAE | test recordings | test MAE |
|---|---:|---:|---:|---:|---:|
| 0 | 19,071 | 2,544 | 6.379 | 7,612 | 5.867 |
| 1 | 18,907 | 2,716 | 6.435 | 7,612 | 5.894 |
| 2 | 19,339 | 2,691 | 6.389 | 7,612 | 5.919 |
| 3 | 19,054 | 2,704 | 6.291 | 7,612 | 5.932 |
| 4 | 19,134 | 2,599 | 6.414 | 7,612 | 5.935 |

### 3.2 Read-outs

With $\tilde z_i$ the features standardised on the fit sample and $h_i = 1$ for a Harvard recording, a
ridge read-out of the age is

$$\hat a^{R}_i = b + w^\top \tilde z_i + \gamma\, h_i, \qquad
(b, w, \gamma, \theta) = \arg\min \sum_{i \in F} \omega_i \bigl(a_i - b - w^\top \tilde z_i - \gamma h_i - \theta^\top q_i\bigr)^2
+ \lambda \Bigl(\sum_{i \in F} \omega_i\Bigr) \lVert w \rVert^2 , \tag{3.1}$$

where $F$ is the fit sample, $\omega_i$ a recording weight and $q_i$ a vector of further inputs that are
part of the fit and set to zero at prediction (`labram/eval/healthy_scale.py::fit_readout`,
`apply_readout`). The read-outs differ in $F$, $\omega$ and $q$ (Table 3.2):

* **refit**: all recordings, $\omega_i = 1$, no $q$. It is the control: the plain model's head fitted again
  on out-of-fold features, so a difference between another read-out and the plain model that the refit
  shares comes from refitting, not from the idea.
* **labels as inputs** (proposal 2 without the weights): all recordings, and

$$q_i = \bigl(u_i,\ q_{i1}, \dots, q_{i,17},\ \mathbb{1}[u_i \text{ unknown}],\ \mathbb{1}[\text{no health record}]\bigr) , \tag{3.2}$$

  the report status, the 17 diagnosis groups (an unknown label counts as 0) and two flags. The prediction
  with $q = 0$ is the age "as if the report were normal and no diagnosis were known": the label injection
  of the cascade head, with the known labels as its inputs.
* **labels as inputs, age-balanced** (proposal 2): the same with weights $\omega$ under which, inside each
  source, every age band $b$ (18–29, 30–39, …, 70–79, 80+) has the same share of each label $k$ (abnormal
  report and each diagnosis group with at least 30 recordings):

$$\frac{\sum_{i \in b} \omega_i\, q_{ik}}{\sum_{i \in b} \omega_i} = \bar q_k \quad \text{for every band } b , \tag{3.3}$$

  with $\bar q_k$ the label's share in the source, found by re-weighting one label after the other
  50 times, the weights kept within $[0.1, 10]$ and scaled to mean 1 (`balance_weights`). Under these
  weights a label says nothing about the age, so the coefficients $\theta$ cannot act as an age prior.
* **healthy reference only** (proposal 3): $F$ = the healthy reference recordings, no $q$. The scale is
  fitted on healthy people only; patients are read with it.
* **healthy reference, own source**: the same without $h$, fitted separately on the Harvard and on the
  Temple reference recordings, since four fifths of the reference are Temple's.

The penalty $\lambda$ is chosen from 0.001, 0.01, 0.1, 1, 10 on a fifth of the people of the fit sample
(lowest mean absolute error, with the label inputs where the read-out has them) and the read-out is then
fitted on the whole fit sample
(`scripts/healthy_scale_report.py::fit_best`).

A ridge read-out is a regression, so it pulls its prediction towards the mean age of its fit sample. The
**healthy trajectory** (proposal 3) avoids that by modelling the features given the age instead of the age
given the features. With $y_i$ the projection of $z_i$ onto the first 32 principal directions of the
reference recordings and $a' = (a - 50)/20$,

$$y_i = c_{s(i)} + m_1 a'_i + m_2 a'^2_i + e_i, \qquad e_i \sim N(0, S) , \tag{3.4}$$

with one constant $c_s$ per source, fitted by least squares on the reference recordings; $S$ is the
residual covariance plus 0.1 times its mean variance on the diagonal (`HealthyTrajectory`). The age of a
recording on the trajectory and its distance from it are

$$\hat a^{T}_i = \arg\min_{a \in \{0, 0.25, \dots, 119.75\}} \delta_i(a), \qquad
\delta_i(a) = \bigl(y_i - c_{s(i)} - m_1 a' - m_2 a'^2\bigr)^\top S^{-1} \bigl(y_i - c_{s(i)} - m_1 a' - m_2 a'^2\bigr) , \tag{3.5}$$

$$D^2_i = \tfrac{1}{32} \min_a \delta_i(a) . \tag{3.6}$$

$\hat a^{T}$ is the age at which a healthy person's features would be closest to the recording's: no mean
age enters it. $D^2$ measures what is unusual about the recording in directions that healthy ageing does
not explain. On fold 0, 8 to 64 directions and 0.01 to 1 for the added variance gave an MAE of 7.2 to 7.5
years and a slope of the reference gap near −0.04; the values were not tuned further.

As a measure of how much the features know about a diagnosis at all, a **diagnosis score** is fitted for
dementia and for stroke: the ridge regression of Eq. (3.1) with the label ($1$ or $0$, recordings with a
known label) in place of the age, $\lambda = 0.1$, and with the age terms and the sex of Eq. (2.2) and the
source as the inputs $q$ that are left out at prediction:

$$s^{(k)}_i = b_k + w_k^\top \tilde z_i . \tag{3.7}$$

It is what the features say about the diagnosis beyond age, sex and source, and the upper end of what any
linear read-out of these features, an age or not, can show for that diagnosis.

Every recording of a validation fold gets its read-outs out of sample: the people of the fold are dealt
into five parts, and each part is predicted with read-outs fitted on the other four
(`fold_readouts`, `cross_fit`). The out-of-fold table then holds 95,505 recordings, each read with a
read-out that saw neither its recording nor its person, on features of a model that did not train on it.
A fit uses four fifths of one validation fold: about 15,300 recordings, of which about 2,100 are reference
recordings (450 of Harvard, 1,670 of Temple).
For the test split the read-outs are fitted on a fold model's whole validation fold and applied to its
test features; the five values per recording are averaged.

### Table 3.2. Read-outs

| read-out | fit sample | weights | inputs set to zero | equation |
|---|---|---|---|---|
| plain model | (the trained head) | | | |
| refit, all recordings | all | 1 | none | (3.1) |
| labels as inputs | all | 1 | labels | (3.1), (3.2) |
| labels as inputs, age-balanced | all | age-balanced | labels | (3.1)–(3.3) |
| healthy reference only | reference | 1 | none | (3.1) |
| healthy reference, own source | reference of the source | 1 | none | (3.1) |
| healthy trajectory | reference | | | (3.4), (3.5) |
| distance from the trajectory | reference | | | (3.6) |
| diagnosis score | known label | 1 | age, sex, source | (3.7) |

### 3.3 Comparison between age scales

A read-out without shrinkage has larger gaps for everyone, so years are not comparable between read-outs.
Four quantities are reported. The slope of the reference gap on the age,

$$\text{slope} = \frac{\sum_{i \in R} (a_i - \bar a)(g_i - \bar g)}{\sum_{i \in R} (a_i - \bar a)^2} , \tag{3.8}$$

over the reference recordings $R$ of a source, is 0 for a scale without pull towards the mean age. The
contrast of Eq. (2.4) in units of the spread of healthy people on that scale, and its difference to the
plain model's, are

$$D^{\text{std}}_{T,C} = \frac{D_{T,C}}{\sigma_s} , \tag{3.9}$$

$$\Delta D^{\text{std}}_{T,C} = D^{\text{std}}_{T,C}(\text{read-out}) - D^{\text{std}}_{T,C}(\text{plain}) , \tag{3.10}$$

with $\sigma_s$ of Eq. (2.3) for the read-out in question. The interval of Eq. (3.10) is paired: Eq. (2.4)
is applied to $g^{\text{read-out}}_i / \sigma^{\text{read-out}}_s - g^{\text{plain}}_i / \sigma^{\text{plain}}_s$
per recording, the $\sigma$ held at their estimates (`standardised_contrasts`). For the distance and the
diagnosis scores the value itself takes the place of the gap.

How far a read-out is the plain model's gap under another name is measured by a correlation. For read-out
$k$ and source $s$,

$$r_k = \operatorname{corr}_{i \in s}\bigl(e^{(k)}_i,\ e^{\text{plain}}_i\bigr), \qquad
e^{(k)}_i = v^{(k)}_i - p^{(k)}_s(a_i) , \tag{3.11}$$

where $v^{(k)}_i$ is the gap of the read-out (the value itself for the distance and the diagnosis scores)
and $p^{(k)}_s$ a least-squares cubic polynomial of the age over all recordings of the source
(`scripts/healthy_scale_report.py::gap_correlation`).

### 3.4 Results

Tables 3.3 and 3.4 give the accuracy of each read-out as an age, Tables 3.5 and 3.6 the contrasts of
dementia and stroke, Table 3.7 the age ranges, Table 3.8 what the scores separate, Table 3.9 the
correlations of Eq. (3.11) and Table 3.10 the test split. Figure 3.1 shows Table 3.5 and Figure 3.2 shows
Table 3.3. In all of them the plain model's values come from the predictions written with the features;
they differ from the saved predictions behind Section 2 by 0.005 years on average, so a value can differ
from Tables 2.3 to 2.5 by 0.01.

### Table 3.3. Accuracy as an age on the healthy reference, out of fold

Healthy reference recordings of the five validation folds. "MAE": mean absolute error (years); "mean gap":
mean of Eq. (2.1); "slope": Eq. (3.8), years per year; "MAE − plain": paired difference to the plain model
with its 95 % interval (bootstrap over people). Condition 2 asks for at most +0.2 years.

| read-out | source | recordings | MAE | mean gap | slope | MAE − plain |
|---|---|---:|---:|---:|---:|---:|
| plain model | Harvard | 2,815 | 5.21 | +0.40 | −0.146 |  |
| plain model | Temple | 10,439 | 6.51 | −0.17 | −0.241 |  |
| plain model | both | 13,254 | 6.23 | −0.05 | −0.215 |  |
| refit, all recordings | Harvard | 2,815 | 5.39 | +0.67 | −0.145 | +0.18 [+0.12, +0.24] |
| refit, all recordings | Temple | 10,439 | 6.49 | −0.21 | −0.243 | −0.03 [−0.08, +0.03] |
| refit, all recordings | both | 13,254 | 6.25 | −0.03 | −0.217 | +0.02 [−0.03, +0.06] |
| labels as inputs | Harvard | 2,815 | 5.45 | +0.75 | −0.159 | +0.24 [+0.18, +0.31] |
| labels as inputs | Temple | 10,439 | 6.49 | −0.06 | −0.255 | −0.02 [−0.07, +0.04] |
| labels as inputs | both | 13,254 | 6.27 | +0.11 | −0.229 | +0.04 [−0.01, +0.09] |
| labels as inputs, age-balanced | Harvard | 2,815 | 5.62 | +1.53 | −0.155 | +0.42 [+0.34, +0.50] |
| labels as inputs, age-balanced | Temple | 10,439 | 6.53 | +0.44 | −0.253 | +0.02 [−0.03, +0.08] |
| labels as inputs, age-balanced | both | 13,254 | 6.34 | +0.67 | −0.227 | +0.11 [+0.06, +0.16] |
| healthy reference only | Harvard | 2,815 | 5.56 | −0.00 | −0.180 | +0.35 [+0.28, +0.42] |
| healthy reference only | Temple | 10,439 | 6.63 | +0.01 | −0.263 | +0.12 [+0.05, +0.18] |
| healthy reference only | both | 13,254 | 6.40 | +0.01 | −0.239 | +0.17 [+0.11, +0.23] |
| healthy reference, own source | Harvard | 2,815 | 5.44 | +0.01 | −0.150 | +0.23 [+0.15, +0.31] |
| healthy reference, own source | Temple | 10,439 | 6.71 | +0.01 | −0.277 | +0.20 [+0.12, +0.27] |
| healthy reference, own source | both | 13,254 | 6.44 | +0.01 | −0.241 | +0.20 [+0.15, +0.27] |
| healthy trajectory | Harvard | 2,815 | 6.27 | −0.07 | +0.013 | +1.06 [+0.92, +1.18] |
| healthy trajectory | Temple | 10,439 | 7.44 | +0.79 | −0.075 | +0.92 [+0.82, +1.04] |
| healthy trajectory | both | 13,254 | 7.19 | +0.60 | −0.050 | +0.95 [+0.86, +1.05] |

### Table 3.4. Accuracy as an age on all out-of-fold recordings

All 95,505 recordings (65,985 people); columns as Table 3.3, the slope over all recordings.

| read-out | MAE | MAE − plain | slope |
|---|---:|---:|---:|
| plain model | 6.38 |  | −0.202 |
| refit, all recordings | 6.38 | +0.00 [−0.01, +0.02] | −0.206 |
| labels as inputs | 6.42 | +0.03 [+0.02, +0.05] | −0.220 |
| labels as inputs, age-balanced | 6.46 | +0.08 [+0.07, +0.10] | −0.218 |
| healthy reference only | 6.62 | +0.24 [+0.22, +0.26] | −0.241 |
| healthy reference, own source | 6.67 | +0.29 [+0.26, +0.31] | −0.223 |
| healthy trajectory | 7.37 | +0.98 [+0.95, +1.02] | −0.039 |

### Table 3.5. Dementia and stroke against headache or sleep patients of the same age, out of fold

Harvard; 4,473 recordings with dementia and 6,626 with stroke against 16,434 recordings of
patients with a headache or a sleep disorder and neither of the two diagnoses. "contrast": $D_{T,C}$ of
Eq. (2.4) (years; empty for a read-out that is not an age); "in units of $\sigma$": Eq. (3.9); "against the
plain model": Eq. (3.10). 95 % intervals. The diagnosis score of a row is the score of that row's
diagnosis, Eq. (3.7).

| group | read-out | contrast (years) | in units of $\sigma$ | against the plain model |
|---|---|---:|---:|---:|
| dementia | plain model | +1.39 [+1.09, +1.68] | +0.21 [+0.16, +0.25] |  |
| dementia | refit, all recordings | +1.39 [+1.10, +1.69] | +0.20 [+0.16, +0.25] | −0.00 [−0.02, +0.01] |
| dementia | labels as inputs | +1.27 [+0.99, +1.56] | +0.19 [+0.15, +0.23] | −0.02 [−0.03, −0.01] |
| dementia | labels as inputs, age-balanced | +1.33 [+1.04, +1.63] | +0.19 [+0.15, +0.24] | −0.01 [−0.03, −0.00] |
| dementia | healthy reference only | +1.27 [+0.98, +1.56] | +0.19 [+0.15, +0.24] | −0.02 [−0.03, −0.00] |
| dementia | healthy reference, own source | +1.21 [+0.90, +1.51] | +0.17 [+0.13, +0.22] | −0.03 [−0.05, −0.01] |
| dementia | healthy trajectory | +1.79 [+1.42, +2.16] | +0.21 [+0.17, +0.26] | +0.01 [−0.01, +0.02] |
| dementia | distance from the trajectory |  | +0.08 [+0.03, +0.13] | −0.13 [−0.20, −0.05] |
| dementia | diagnosis score |  | +0.66 [+0.59, +0.74] | +0.46 [+0.39, +0.52] |
| stroke | plain model | +1.56 [+1.30, +1.81] | +0.23 [+0.20, +0.27] |  |
| stroke | refit, all recordings | +1.60 [+1.34, +1.84] | +0.24 [+0.20, +0.27] | +0.00 [−0.01, +0.01] |
| stroke | labels as inputs | +1.53 [+1.28, +1.77] | +0.23 [+0.19, +0.26] | −0.01 [−0.02, +0.00] |
| stroke | labels as inputs, age-balanced | +1.59 [+1.33, +1.83] | +0.23 [+0.19, +0.27] | −0.00 [−0.01, +0.01] |
| stroke | healthy reference only | +1.59 [+1.33, +1.83] | +0.24 [+0.20, +0.28] | +0.01 [−0.01, +0.02] |
| stroke | healthy reference, own source | +1.38 [+1.12, +1.64] | +0.20 [+0.16, +0.24] | −0.03 [−0.05, −0.02] |
| stroke | healthy trajectory | +2.06 [+1.76, +2.38] | +0.25 [+0.21, +0.28] | +0.01 [+0.00, +0.03] |
| stroke | distance from the trajectory |  | +0.14 [+0.10, +0.18] | −0.09 [−0.15, −0.03] |
| stroke | diagnosis score |  | +0.58 [+0.53, +0.64] | +0.35 [+0.29, +0.41] |

### Table 3.6. Dementia and stroke against the healthy reference at the same age, out of fold

As Table 3.5 with the 2,815 Harvard reference recordings as the comparison group.

| group | read-out | contrast (years) | in units of $\sigma$ | against the plain model |
|---|---|---:|---:|---:|
| dementia | plain model | +1.37 [+0.84, +1.95] | +0.21 [+0.13, +0.29] |  |
| dementia | refit, all recordings | +1.41 [+0.89, +1.93] | +0.21 [+0.13, +0.28] | +0.00 [−0.02, +0.02] |
| dementia | labels as inputs | +1.29 [+0.80, +1.81] | +0.19 [+0.12, +0.27] | −0.01 [−0.04, +0.01] |
| dementia | labels as inputs, age-balanced | +1.31 [+0.81, +1.84] | +0.19 [+0.12, +0.27] | −0.01 [−0.04, +0.01] |
| dementia | healthy reference only | +1.38 [+0.90, +1.91] | +0.21 [+0.14, +0.29] | +0.00 [−0.03, +0.03] |
| dementia | healthy reference, own source | +1.14 [+0.58, +1.76] | +0.17 [+0.08, +0.26] | −0.04 [−0.07, −0.01] |
| dementia | healthy trajectory | +2.03 [+1.37, +2.81] | +0.24 [+0.16, +0.34] | +0.04 [+0.01, +0.07] |
| dementia | distance from the trajectory |  | +0.20 [+0.09, +0.29] | −0.01 [−0.16, +0.12] |
| dementia | diagnosis score |  | +0.59 [+0.48, +0.71] | +0.38 [+0.26, +0.50] |
| stroke | plain model | +1.69 [+1.24, +2.14] | +0.25 [+0.19, +0.32] |  |
| stroke | refit, all recordings | +1.75 [+1.30, +2.18] | +0.26 [+0.19, +0.32] | +0.00 [−0.01, +0.02] |
| stroke | labels as inputs | +1.67 [+1.23, +2.10] | +0.25 [+0.18, +0.31] | −0.00 [−0.02, +0.01] |
| stroke | labels as inputs, age-balanced | +1.73 [+1.28, +2.15] | +0.25 [+0.19, +0.31] | −0.00 [−0.02, +0.02] |
| stroke | healthy reference only | +1.85 [+1.43, +2.27] | +0.28 [+0.22, +0.34] | +0.03 [+0.00, +0.05] |
| stroke | healthy reference, own source | +1.45 [+0.99, +1.91] | +0.21 [+0.14, +0.28] | −0.04 [−0.07, −0.02] |
| stroke | healthy trajectory | +2.48 [+1.91, +3.06] | +0.30 [+0.23, +0.37] | +0.04 [+0.02, +0.06] |
| stroke | distance from the trajectory |  | +0.30 [+0.22, +0.37] | +0.05 [−0.06, +0.15] |
| stroke | diagnosis score |  | +0.89 [+0.80, +0.97] | +0.63 [+0.55, +0.72] |

### Table 3.7. Dementia and stroke per age range: plain model, trajectory and diagnosis score

Harvard, out of fold. $\Delta_G$ of Eq. (2.3) with its 95 % interval (years) and $d_G$ for the plain model
and the healthy trajectory, and $d_G$ of the row's diagnosis score with its interval ($\sigma$ held at its
estimate). The difference between two columns has no interval of its own here; the paired differences
over all ages are in Tables 3.5 and 3.6.

| group | age | recordings | plain model (years) | plain model ($d$) | trajectory (years) | trajectory ($d$) | diagnosis score ($d$) |
|---|---|---:|---:|---:|---:|---:|---:|
| dementia | 18–59 | 580 | +2.62 [+1.61, +3.47] | +0.39 | +3.32 [+2.06, +4.45] | +0.40 | +0.61 [+0.47, +0.75] |
| dementia | 60–69 | 995 | +1.21 [+0.46, +1.95] | +0.18 | +2.35 [+1.39, +3.36] | +0.28 | +0.71 [+0.58, +0.84] |
| dementia | 70–79 | 1,631 | +1.81 [+1.13, +2.43] | +0.27 | +2.82 [+2.00, +3.64] | +0.34 | +0.64 [+0.50, +0.78] |
| dementia | 80+ | 1,267 | +0.67 [−0.32, +1.70] | +0.10 | +0.62 [−0.65, +1.88] | +0.07 | +0.49 [+0.28, +0.71] |
| stroke | 18–59 | 1,992 | +2.87 [+2.26, +3.42] | +0.43 | +3.47 [+2.71, +4.11] | +0.42 | +1.11 [+1.02, +1.20] |
| stroke | 60–69 | 1,760 | +1.33 [+0.68, +2.00] | +0.20 | +2.66 [+1.81, +3.54] | +0.32 | +1.05 [+0.95, +1.18] |
| stroke | 70–79 | 1,816 | +1.47 [+0.85, +2.07] | +0.22 | +2.54 [+1.77, +3.30] | +0.30 | +0.78 [+0.66, +0.90] |
| stroke | 80+ | 1,058 | +0.48 [−0.55, +1.52] | +0.07 | +0.41 [−0.88, +1.70] | +0.05 | +0.39 [+0.18, +0.60] |

### Table 3.8. What the distance and the diagnosis scores separate

Harvard, out of fold; Eq. (3.9) with its 95 % interval for the plain model's gap, the distance of Eq. (3.6)
and the two scores of Eq. (3.7), for recordings with one of the two diagnoses and not the other, and for
headache or sleep patients against the healthy reference.

| group | comparison group | recordings | plain model's gap | distance | dementia score | stroke score |
|---|---|---:|---:|---:|---:|---:|
| dementia without stroke | headache or sleep | 3,270 | +0.18 [+0.13, +0.22] | +0.09 [+0.03, +0.15] | +0.68 [+0.60, +0.75] | +0.19 [+0.13, +0.26] |
| stroke without dementia | headache or sleep | 5,423 | +0.22 [+0.18, +0.26] | +0.16 [+0.12, +0.20] | +0.14 [+0.09, +0.19] | +0.59 [+0.53, +0.64] |
| dementia without stroke | healthy reference | 3,270 | +0.18 [+0.10, +0.27] | +0.21 [+0.11, +0.31] | +0.60 [+0.49, +0.73] | +0.45 [+0.34, +0.55] |
| stroke without dementia | healthy reference | 5,423 | +0.25 [+0.18, +0.31] | +0.33 [+0.26, +0.40] | +0.15 [+0.08, +0.23] | +0.91 [+0.83, +1.00] |
| headache or sleep | healthy reference | 16,434 | +0.04 [−0.01, +0.09] | +0.19 [+0.14, +0.24] | +0.04 [−0.01, +0.09] | +0.29 [+0.24, +0.34] |

### Table 3.9. Correlation with the plain model's gap

$r_k$ of Eq. (3.11), out-of-fold recordings (Harvard 64,467, Temple 31,038).

| read-out | Harvard | Temple |
|---|---:|---:|
| refit, all recordings | 0.97 | 0.96 |
| labels as inputs | 0.97 | 0.96 |
| labels as inputs, age-balanced | 0.96 | 0.96 |
| healthy reference only | 0.95 | 0.94 |
| healthy reference, own source | 0.94 | 0.92 |
| healthy trajectory | 0.95 | 0.95 |
| distance from the trajectory | 0.05 | 0.04 |
| dementia score | 0.29 | 0.10 |
| stroke score | 0.28 | 0.25 |

### Table 3.10. Test split

7,610 adult recordings of 6,133 people (two recordings of people under 18 are left out); every read-out is
the mean over the five fold models, so the plain model is here the five-fold ensemble (MAE 5.77 years).
"reference MAE − plain": as Table 3.3 on the 475 reference recordings of both sources; the other columns
as Table 3.5 (Harvard, 517 recordings with dementia, 737 with stroke, 1,780 of headache or sleep
patients).

| read-out | reference MAE − plain | dementia, units of $\sigma$ | against plain | stroke, units of $\sigma$ | against plain |
|---|---:|---:|---:|---:|---:|
| plain model |  | +0.33 [+0.18, +0.48] |  | +0.23 [+0.12, +0.34] |  |
| refit, all recordings | +0.08 [−0.01, +0.17] | +0.30 [+0.15, +0.46] | −0.03 [−0.06, −0.00] | +0.21 [+0.11, +0.32] | −0.01 [−0.03, +0.01] |
| labels as inputs | +0.09 [−0.00, +0.19] | +0.29 [+0.14, +0.44] | −0.04 [−0.07, −0.02] | +0.20 [+0.10, +0.31] | −0.02 [−0.04, +0.00] |
| labels as inputs, age-balanced | +0.21 [+0.07, +0.34] | +0.29 [+0.15, +0.44] | −0.04 [−0.07, −0.01] | +0.21 [+0.11, +0.32] | −0.01 [−0.04, +0.01] |
| healthy reference only | +0.13 [+0.02, +0.25] | +0.29 [+0.14, +0.44] | −0.04 [−0.08, −0.01] | +0.22 [+0.11, +0.33] | −0.01 [−0.03, +0.02] |
| healthy reference, own source | +0.07 [−0.05, +0.19] | +0.30 [+0.15, +0.46] | −0.03 [−0.06, +0.00] | +0.21 [+0.10, +0.32] | −0.02 [−0.04, +0.00] |
| healthy trajectory | +0.80 [+0.53, +1.08] | +0.35 [+0.19, +0.49] | +0.01 [−0.02, +0.04] | +0.27 [+0.16, +0.38] | +0.04 [+0.02, +0.06] |
| distance from the trajectory |  | +0.06 [−0.07, +0.22] | −0.27 [−0.49, −0.03] | +0.16 [+0.06, +0.29] | −0.06 [−0.22, +0.11] |
| dementia score |  | +0.93 [+0.68, +1.19] | +0.60 [+0.37, +0.83] | +0.34 [+0.15, +0.51] | +0.12 [−0.06, +0.27] |
| stroke score |  | +0.33 [+0.14, +0.55] | −0.00 [−0.20, +0.20] | +0.81 [+0.66, +0.98] | +0.59 [+0.43, +0.76] |

### Figure 3.1. Dementia and stroke per read-out

Harvard, out of fold, 95 % intervals. (a) The contrast to headache or sleep patients of the same age in
units of the spread of healthy people, Eq. (3.9), for every read-out, the distance and the row's own
diagnosis score (Table 3.5). (b) The difference of each age read-out to the plain model, Eq. (3.10).

![Figure 3.1](figures/healthy_scale/fig_3_1_readouts.png)

### Figure 3.2. The read-outs as ages on the healthy reference

Out-of-fold reference recordings per source (Table 3.3). (a) Slope of the gap on the age, Eq. (3.8); 0 means
no pull towards the mean age. (b) Mean absolute error (years).

![Figure 3.2](figures/healthy_scale/fig_3_2_scale.png)

### 3.5 Reading

**Label inputs set to "healthy" do not raise the gap (proposal 2).** With the labels as inputs, dementia is
0.19 $\sigma$ above headache or sleep patients against 0.21 for the plain model, a difference of −0.02
[−0.03, −0.01], and stroke is unchanged (−0.01 [−0.02, +0.00]; Table 3.5, Figure 3.1(b)). With the ages
balanced over the diagnoses the differences are −0.01 [−0.03, −0.00] and −0.00 [−0.01, +0.01]: a label that
carries no information about the age still adds nothing. The balanced read-out has a mean gap of +0.67
years on the reference, against −0.05 for the plain model, and is 0.42 years less accurate on the Harvard
reference (Table 3.3).

**A scale fitted on healthy people only does not raise it either (proposal 3).** The read-out fitted on
the reference recordings gives dementia −0.02 [−0.03, −0.00] and stroke +0.01 [−0.01, +0.02] against the
plain model (Table 3.5); against the healthy reference stroke gains 0.03 [+0.00, +0.05] and dementia
nothing (Table 3.6). It is 0.17 years [+0.11, +0.23] less accurate than the plain model on the reference
and 0.35 years on Harvard's (Table 3.3). The control fitted on all recordings loses 0.18 years on the
Harvard reference as well, so about half of that is the price of fitting on one validation fold instead of
the training set. Fitted per source the read-out is worse in both respects: a fit then has about 450
Harvard reference recordings for 264 features.

**The healthy trajectory removes the pull towards the mean age and costs one year of accuracy.** The
slope of the reference gap on the age is +0.013 years per year on Harvard and −0.075 on Temple, against
−0.146 and −0.241 for the plain model (Table 3.3, Figure 3.2(a)). In years its contrasts are larger, +1.79
against +1.39 for dementia and +2.06 against +1.56 for stroke, but healthy people spread more on it as
well ($\sigma$ = 8.34 against 6.68 years on Harvard). In units of $\sigma$ the contrast to headache or sleep
patients is the same (+0.01 [−0.01, +0.02] and +0.01 [+0.00, +0.03]) and the contrast to the healthy
reference is 0.04 higher for both diagnoses (Table 3.6). In Table 3.7 that gain lies between 60 and 79
years; above 80 the trajectory shows no more than the plain model. Its MAE on the reference is 0.95 years
[+0.86, +1.05] higher (Figure 3.2(b)), far outside condition 2.

**All age read-outs measure the same quantity.** Their gaps correlate 0.92 to 0.97 with the plain model's
gap (Table 3.9). Whichever recordings the scale is fitted on, with or without label inputs, as a
regression or as a trajectory, a recording that looks old on one scale looks old on the others.

**The features know more about the diagnosis than an age shows.** The dementia score separates dementia
from headache or sleep patients of the same age by 0.66 $\sigma$ [+0.59, +0.74], three times the 0.21 of
the age gap, and the stroke score separates stroke by 0.58 against 0.23 (Table 3.5, Figure 3.1(a)). The
scores are specific: the dementia score is 0.68 for dementia without stroke and 0.14 for stroke without
dementia, the stroke score 0.59 and 0.19 the other way round (Table 3.8). They correlate 0.29 and 0.28
with the plain model's gap on Harvard (Table 3.9), so most of what marks these diagnoses in the EEG is
not "looking older". Above 80, where the age gap shows nothing, the dementia score still separates
dementia from the reference by 0.49 [+0.28, +0.71] (Table 3.7). The stroke score also puts headache or
sleep patients 0.29 above the reference (Table 3.8): part of it marks a patient, not a stroke.

**The distance from the trajectory is not a measure of these diagnoses.** It is 0.08 for dementia and 0.14
for stroke against headache or sleep patients, and headache or sleep patients are themselves 0.19 above
the reference (Tables 3.5 and 3.8). It does not correlate with the gap (0.05, Table 3.9).

**The test split agrees.** For the five-fold ensemble dementia is 0.33 $\sigma$ [+0.18, +0.48] above
headache or sleep patients (2.34 years [+1.26, +3.41]) and stroke 0.23 [+0.12, +0.34]. No read-out is
above the plain model for dementia with an interval that excludes 0; the trajectory is 0.04
[+0.02, +0.06] above it for stroke; the diagnosis scores reach 0.93 and 0.81 (Table 3.10). The intervals
are about three times as wide as out of fold.

## 4. Verdict and decision

Table 4.1 sets every read-out against the three conditions of Section 1; Section 4.1 reads the results
against the aim and Section 4.2 lists what is decided and what is left open.

### Table 4.1. The proposals against the three conditions

Harvard, out of fold. "condition 1": dementia / stroke against headache or sleep patients of the same age
in units of $\sigma$ (Table 3.5); every interval excludes 0. "more than the plain model": Eq. (3.10) for
dementia / stroke; \* marks an interval that excludes 0 at two decimals. "condition 2": MAE on the healthy
reference minus the plain model's (years; both sources, and Harvard alone in brackets; Table 3.3).
Condition 3 holds for every row (Section 1).

| proposal | read-out | condition 1 | more than the plain model | condition 2 (≤ +0.2) | verdict |
|---|---|---:|---:|---:|---|
| 1 | plain model, measured as in Section 2 | 0.21 / 0.23 | | | adopted as the measurement |
| 2 | labels as inputs | 0.19 / 0.23 | −0.02\* / −0.01 | +0.04 (+0.24) | not pursued |
| 2 | labels as inputs, age-balanced | 0.19 / 0.23 | −0.01 / −0.00 | +0.11 (+0.42) | not pursued |
| 3 | healthy reference only | 0.19 / 0.24 | −0.02 / +0.01 | +0.17 (+0.35) | not pursued |
| 3 | healthy reference, own source | 0.17 / 0.20 | −0.03\* / −0.03\* | +0.20 (+0.23) | not pursued |
| 3 | healthy trajectory | 0.21 / 0.25 | +0.01 / +0.01 | +0.95 (+1.06) | not as the age; kept as a scale without age bias |

### 4.1 What the results say about the aim

* **A positive gap for dementia and stroke under a healthy reference exists already.** It needed a larger
  sample and a comparison at the same age to be seen (Section 2.4), not another model.
* **Fitting the age scale on healthy people does not change it.** The anchored-head document started from
  the idea that training on the calendar age of patients trains their gap towards zero. The read-out fitted
  on healthy recordings only gives the same gap as the plain model (correlation 0.95, contrasts within
  0.02 $\sigma$). Two limits apply: the read-outs are linear and each is fitted on about 2,100 reference
  recordings, and they keep the plain model's encoder. An encoder trained under the healthy-only loss is
  the fold-0 run `P4FA_LN_L1`, which gave the same answer with a loss of accuracy.
* **The gap is small because dementia is mostly not "older".** The age gap shows 0.2 $\sigma$ of the
  diagnosis; a read-out of the same features aimed at the diagnosis shows three times as much for dementia
  and two and a half times for stroke. No choice of fit sample, labels or weights moves the age gap,
  because every age read-out is an estimate of the same direction of the features. A training objective
  that asked for a larger gap in dementia would have to pull information that is not about age into the
  age output; the result would be a dementia score in units of years, not a brain age.
* **Above 80 the age gap of neither diagnosis differs from the reference**, for the plain model and for
  the trajectory alike (Tables 2.4 and 3.7), while the dementia score still does.

### 4.2 Decision

1. The plain model (`P4F_LN_L1` and the ensembles of the reports) stays the brain-age model.
2. A brain-age gap of a group is from now on measured as in Section 2: on out-of-fold predictions, against
   the healthy curve of Eq. (2.2) and against patients of the same age, Eq. (2.4)
   (`labram/eval/healthy_scale.py`, `scripts/healthy_scale_report.py measure`).
3. Label injection (proposal 2) and a healthy-only read-out (proposal 3) are not pursued.
4. The reference is not widened by the recordings without a report (proposal 4 of the list): they are 0.90
   years above the reference at the same age (Table 2.5).
5. A new anchored training run without the label prior (proposal 5 of the list, about 15 hours of GPU per
   fold) is not recommended and was not started: both of its ingredients were tested here on the same
   features and neither moved the gap.
6. Not started, for a decision: report a diagnosis score next to the age gap, as a second number per
   recording. The score of Eq. (3.7) is a linear fit on one validation fold; the status head of the cascade
   runs (`docs/status_cascade.md`, Section 6) is a trained output of the same kind. It would be judged with
   the same comparison at the same age as in Table 3.5.

## 5. Reproduction

Table 5.1 lists the commands in the order they were run and Table 5.2 the files of this document.

### Table 5.1. Commands

From the repository root, with `PYTHONPATH=.`.

| step | command | time |
|---|---|---|
| Section 2 tables | `python scripts/healthy_scale_report.py measure --out docs/data/healthy_scale` | minutes, CPU |
| pooled features | `python scripts/pooled_features.py --out /data/runs/heedb/healthy_scale/features --data-path <cohort view> --cv-split <cv_split.json> --run P4F_f0=<fold-0 folder> … --run P4F_f4=<fold-4 folder>` | 9 min per fold model, GPU |
| Section 3 tables | `python scripts/healthy_scale_report.py readouts --out docs/data/healthy_scale --features /data/runs/heedb/healthy_scale/features --work /data/runs/heedb/healthy_scale` | 7 min, CPU |
| figures | `python scripts/healthy_scale_figures.py` | seconds |
| tests | `pytest tests/test_healthy_scale.py` | seconds |

The cohort view is `/data/runs/heedb/mil_features/cohort_view_compact`, the fold partition
`/data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/cv_split.json`, and the fold folders are
`/data/runs/heedb/feature_candidates/runs/P4F_LN_L1` (fold 0) and `…/P4F_LN_L1_f1` to `…/P4F_LN_L1_f4`.
`pooled_features.py` compares its predictions with the ones the run saved and stops when they differ by
more than 0.02 years on average.

### Table 5.2. Files

| file | content |
|---|---|
| `labram/eval/healthy_scale.py` | Eqs. (2.2)–(2.4), (3.1), (3.3)–(3.6): healthy curve, curve-adjusted gap, comparison at the same age, balance weights, ridge read-out, cross-fitting by person, healthy trajectory |
| `scripts/pooled_features.py` | pooled recording features and predictions of a bag run for chosen splits |
| `scripts/healthy_scale_report.py` | `measure` (Section 2), `readouts` (Section 3), `correlation` (Table 3.9 alone) |
| `scripts/healthy_scale_figures.py` | Figures 2.1, 2.2, 3.1, 3.2 into `docs/figures/healthy_scale/` |
| `tests/test_healthy_scale.py` | tests of the above on synthetic data |
| `docs/data/healthy_scale/groups.csv`, `contrasts.csv`, `reference_support.csv` | Tables 2.2–2.6 |
| `docs/data/healthy_scale/readout_scale.csv`, `readout_groups.csv`, `readout_contrasts.csv`, `readout_correlation.csv` | Tables 3.3–3.9 |
| `docs/data/healthy_scale/readout_*_test.csv` | Table 3.10 |
| `/data/runs/heedb/healthy_scale/` (outside git) | pooled features, per-recording read-outs (`readouts_oof.parquet`, `readouts_test.parquet`), logs |

All tables hold aggregates; a cell with fewer than 10 recordings or 10 people is left out.
