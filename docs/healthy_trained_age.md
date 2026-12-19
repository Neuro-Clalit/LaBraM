# Brain age trained on healthy-like recordings only

Branch `healthy-trained-age`, 15 Dec 2026. The code and the run definition were written without data or
GPU; Section 6 lists the checks on the real cohort that preceded the run. Fold 0 was trained on 14 and
15 Dec; Section 7 has the result. A control run on the same number of training recordings drawn from all
of them followed on 15 Dec; Section 8 has it.

Result of fold 0 (one run per model; 26,681 held-out adult recordings). P4F = `P4F_LN_L1`, trained on
every recording; P4FH = trained on healthy-like recordings only; P4FR = the control, trained on a random
draw of the same size:

- Age error: P4FH is 0.53 years worse than P4F (MAE 6.76 against 6.23 years, [+0.47, +0.58]), on every
  subset. The control is 0.47 years worse than P4F, so the loss comes from the smaller training set. At the
  same size the healthy-like training set gives the same error on healthy-like recordings
  (−0.02 [−0.11, +0.07]) and 0.11 years more on all others.
- Dementia: no change, whatever the model trains on. Against other patients of the same age and sex the gap
  is +1.97 (P4F), +1.92 (P4FR) and +1.97 years (P4FH), for models that trained on all, a third and none of
  the recordings with dementia.
- Stroke: the gap against other patients rises from +1.52 (P4F) to +1.84 (P4FR) and +2.01 years (P4FH). Of
  the +0.49 years, +0.32 [+0.11, +0.53] come from the smaller training set and +0.17 [−0.05, +0.39] from the
  healthy-like population.
- A shift that is not specific: within Harvard the healthy-like population moves every recording without a
  normal report up by about 0.4 years against the healthy reference, including the recordings without a
  report that the model trained on. Abnormal reports do not move against them (+0.00 [−0.15, +0.16]).
- Decision: not adopted, no further folds (Sections 7.7 and 8.8).

## 1. Question

The calendar-age models are trained on every recording, patients included. A model that sees patients
with their calendar age can learn to read a pathology as "this is how a person of that age looks here",
which removes the gap it should show. The run of this page trains the same model on recordings without
a known pathology and then scores it on everyone: does a positive age gap appear in the diagnosis groups,
and is it larger than the gap the all-recordings model shows on the same recordings?

## 2. Training population

A training recording $r$ with report status $a_{r,1}$ (1 = abnormal, 0 = normal, unknown where there is no
report) and diagnosis groups $a_{r,k}$, $k = 2..C$, of `multitask_targets_v2.npz` is kept when

$$a_{r,1} \neq 1 \quad\text{and}\quad a_{r,k} \neq 1 \ \text{ for every group } k \notin A, \tag{2.1}$$

with $A$ = {headache disorders}. Unknown labels count as not positive, so the set holds three kinds of
recordings: normal report without a diagnosis, no report without a diagnosis (including people without a
health record), and headache as the only diagnosis with a report that is normal or missing. Every
recording with an abnormal report or with any other diagnosis group is left out
(`labram/data/window_selection.py::healthy_like_stems`).

The rule applies to the training split only. The validation fold and the test split keep every recording,
so the patients are scored by a model that never trained on a patient. The age targets are z-scored with
the mean and standard deviation of the kept training recordings; every script that rebuilds the run's data
gets the same set and statistics, because the rule is part of the window selection
(`data.train_filter_targets`, `data.train_filter_allow`).

Size: the rule keeps 29,194 of the 76,434 training recordings of fold 0 (38.2 %; 21,476 of 52,788
people). Table 2.1 gives the parts and Table 2.2 the age bands. Three points follow from the counts:

- Only 11,252 kept recordings (39 %) have a normal report. 11,076 (38 %) are Harvard recordings without a
  report whose patient has a health record without a diagnosis group other than headache, and 6,866 (24 %)
  have neither a report nor a health record, so nothing is known about them.
- Harvard's part is 85 % recordings without a report (15,977 of 18,765); Temple's is 81 % normal reports.
- The kept set is not much younger than the full one (mean age 51.6 against 53.5 years; 6,274 recordings
  at 70 or older, 2,278 at 80 or older). Most of the old recordings are Harvard's without a report: at 70
  or older 1,573 kept recordings have a normal report.

### Table 2.1. Training recordings of fold 0 that the rule keeps

Counted on the cohort from the fold partition and `multitask_targets_v2.npz`; the run's log gives the same
total ("Train filter ... kept"). Health record = the diagnosis groups are known (not NaN). Headache is the
only diagnosis in 1,092 of the kept recordings, all Harvard's.

| Source | Report | Health record | Recordings | People | Mean age (years) |
|---|---|---|---:|---:|---:|
| Harvard | normal | yes | 2,759 | 2,639 | 44.5 |
| Harvard | normal | no | 29 | 27 | 47.8 |
| Harvard | none | yes | 11,076 | 9,510 | 53.3 |
| Harvard | none | no | 4,901 | 4,474 | 56.5 |
| Temple | normal | yes | 8,412 | 4,448 | 49.0 |
| Temple | normal | no | 52 | 46 | 46.6 |
| Temple | none | no | 1,965 | 565 | 51.5 |
| Both | | | 29,194 | 21,476 | 51.6 |

### Table 2.2. Kept training recordings per age band

All = the training recordings of fold 0 (what `P4F_LN_L1` trained on); kept = those of Eq. (2.1).

| Age band | Harvard, all | Harvard, kept | Share | Temple, all | Temple, kept | Share |
|---|---:|---:|---:|---:|---:|---:|
| 18–29 | 8,657 | 3,676 | 0.42 | 3,357 | 1,745 | 0.52 |
| 30–39 | 5,526 | 2,023 | 0.37 | 2,860 | 1,437 | 0.50 |
| 40–49 | 5,857 | 2,170 | 0.37 | 4,137 | 1,937 | 0.47 |
| 50–59 | 8,123 | 2,734 | 0.34 | 5,532 | 2,208 | 0.40 |
| 60–69 | 9,916 | 3,320 | 0.33 | 4,648 | 1,670 | 0.36 |
| 70–79 | 8,628 | 2,994 | 0.35 | 2,839 | 1,002 | 0.35 |
| 80+ | 4,797 | 1,848 | 0.39 | 1,557 | 430 | 0.28 |
| All | 51,504 | 18,765 | 0.36 | 24,930 | 10,429 | 0.42 |

## 3. Run

Table 3.1 defines the job.

### Table 3.1. Job

| Job | Recipe | Difference to `P4F_LN_L1` |
|---|---|---|
| `P4FH_LN_L1` | `P4F_LN_L1`, fold 0 of the P4 split | `data.train_filter_targets=multitask_targets_v2.npz`, `data.train_filter_allow=["headache_disorders"]` |

The schedule counts minutes per recording, so an epoch is shorter in proportion to the training set.

```bash
# SageMaker
ONLY=P4FH_LN_L1 FOLD=0 SPOT=false scripts/mil_runs/submit_grid.sh
# then fetch the finished job and write the report
JOB=<job name> scripts/mil_runs/run_local_p4_healthy.sh
# or train on the local GPU and write the report
scripts/mil_runs/run_local_p4_healthy.sh
```

## 4. Evaluation

`scripts/healthy_trained_report.py` compares the run with `P4F_LN_L1` of the same fold on the same held-out
recordings (validation fold, about 19,000; test split, 7,612), from the predictions both training runs
saved. Adults only. The epoch of each run is the one with the lowest validation MAE on the healthy-like
recordings of Eq. (2.1).

The gap of recording $r$ is $g_r = \hat y_r - y_r$. Per source (Harvard, Temple) and group $G$ the report
gives the mean gap as predicted and the gap against the healthy curve $c_s$ of the source, Eq. (2.3) of
`docs/healthy_scale_followup.md`:

$$\mathrm{adj}(G) = \frac{1}{|G|}\sum_{r \in G}\big(g_r - c_s(\text{age}_r, \text{sex}_r)\big), \tag{4.1}$$

where $c_s$ is fitted on the healthy reference recordings (normal report, no diagnosis) of the source that
the model did not train on, and $d(G) = \mathrm{adj}(G) / \sigma_s$ with $\sigma_s$ the spread of
$g_r - c_s$ among them. The same adjusted mean is computed for the difference of the two models'
predictions on the same recordings,

$$\Delta(G) = \frac{1}{|G|}\sum_{r \in G}\big(\hat y_r^{H} - \hat y_r^{P} - c_s^{\Delta}(\text{age}_r, \text{sex}_r)\big), \tag{4.2}$$

which has a much narrower interval than the difference of two separate gaps. Intervals are 95 % from 1,000
bootstrap resamples of people; small cells are suppressed. Table 4.1 lists the files the report writes.

### Table 4.1. Output files

Written to `<fold folder>/healthy_trained_report/`, one set per split.

| File | Content |
|---|---|
| `mae_<split>.csv` | age MAE and mean gap of both models for: all, healthy-like and its three parts, outside, abnormal report; paired MAE difference |
| `groups_<split>.csv` | gap, Eq. (4.1) and $d$ per source and group for both models, and Eq. (4.2) (`model` = `P4FH_LN_L1 - P4F_LN_L1`) |
| `contrasts_<split>.csv` | dementia / stroke against other groups at the same source, sex and whole-year age, both models |
| `bands_<split>.csv` | mean gap per age band among healthy-like and other recordings, both models |

## 5. What to read from it, and what can go wrong

- A gap exists for a group if Eq. (4.1) is above 0 with an interval that excludes 0. The all-recordings
  model already shows this for dementia (+1.46 years) and stroke (+1.69) within Harvard on the five-fold
  measurement. The new run answers the question only if Eq. (4.2) is above 0 for these groups and near 0
  for headache and for recordings without a report.
- Compare in units of the healthy spread ($d$) as well as in years. A model trained on a third of the data
  will be noisier, and a larger gap in years with a larger $\sigma_s$ is no better separation.
- Age range. The kept training set covers the old ages (Table 2.2: 2,278 recordings at 80 or older), but
  mostly through Harvard recordings without a report. If the run pulls old people further towards the
  middle of the age range, the raw gap of old groups goes down, as it did for the healthy-scale output of
  the anchored run. `bands_<split>.csv` shows this; Eq. (4.1) corrects for it at the ages the reference
  covers.
- Fewer updates. The schedule counts epochs, and an epoch of this run has 38 % of the updates of a P4F
  epoch, so the run differs from `P4F_LN_L1` in two things at once: who it trains on and how much it
  trains. A lower accuracy alone does not separate the two; a control trained on a random 38 % of all
  recordings would. No such control is run here.
- Source. The healthy reference is 79 % Temple, and recordings without a report are mostly Harvard's. The
  tables are per source for this reason.
- Recordings without a report are not all healthy: on the five-fold measurement they lie 0.90 years above
  the reference at the same age. They are in the training set at the user's choice; a run with `allow` and
  the unknown recordings removed would be the stricter variant.
- Earlier evidence against a large effect: a linear read-out fitted on reference recordings only, on the
  all-recordings model's features, did not raise the dementia / stroke contrast. That test kept the
  encoder; this run retrains it.

## 6. Checks on the cohort before the run

The code of this branch was written and tested on synthetic data only. Before the fold-0 run it was checked
on the server with the cohort (14 Dec 2026, commit `23e8dae`):

- Tests: the whole suite passes (1,573 passed, 5 skipped).
- Recipe: the configuration the local launcher composes differs from the saved configuration of the
  reference run (`P4F_LN_L1` fold 0) only in the two filter options, the names, the paths (container to
  local) and the list of extra test sets (TDBRAIN is not scored during a local run).
- Training set: a count made independently of the training code, from the fold partition and the target
  file, gives 29,194 of 76,434 recordings (Table 2.1); the run logs the same number. Every training
  recording is listed in the target file.
- Validation and test: unchanged. The run scores 19,071 validation recordings and 7,612 test recordings,
  the same sets as the reference run, and its validation metrics list the abnormal-report groups.
- Target statistics: refitted on the kept training samples, mean 51.81 and standard deviation 19.85 years.
- Short run: 60 people per fold, one epoch per phase (window, attention only, joint). All three phases
  train on 138 of 382 recordings, the number counted independently for that partition, and the report
  writes its four tables for the validation fold and the test split.
- Report: for the reference model it reproduces known numbers. Its MAE on the 7,610 adults of the test
  split is 5.86 years (5.867 on all 7,612 in the run's own log), and its epoch is the one the run selected.

No defect was found, and no code was changed.

## 7. Fold-0 result

Both models are scored on the same held-out recordings: the validation fold of fold 0 (19,071 adult
recordings) and the test split (7,610), together 26,681 recordings of 19,330 people. Neither model trained
on them; the validation fold selected each run's epoch. The two sets share no person, so the tables of this
section use them together with one healthy curve per source, and Table 7.8 gives the main numbers per set.
Table 7.1 describes the run and Table 7.11 lists the files behind every table.
P4F = `P4F_LN_L1` (trained on every recording, epoch 15). P4FH = `P4FH_LN_L1` (trained on the healthy-like
recordings of Eq. (2.1), epoch 13; the same epoch whether it is chosen on all validation recordings or on
the healthy-like ones). Intervals are 95 % from 1,000 bootstrap resamples of people.

There is one run per model. A difference between two runs also contains rerun noise, which an interval over
people does not cover: two runs of one recipe differed by up to 0.18 years per age group
(`docs/age_gap_penalty_results.md`).

### Table 7.1. Run

| | |
|---|---|
| Job | `P4FH_LN_L1`, fold 0, commit `23e8dae` |
| Where | local GPU (A10G), unit `labram-p4fh-ln-l1-f0`, 14 Dec 2026 23:00 UTC to 15 Dec 05:27 UTC |
| Training time | 6 h 23 min (22 min per window epoch, 11 min per joint epoch, about 6.5 min of evaluation per epoch) |
| Folder | `/data/runs/heedb/healthy_trained/P4FH_LN_L1/cv/fold_0` |
| Updates | 3,649 per window epoch, against 9,554 for `P4F_LN_L1` |
| Reference | `P4F_LN_L1` fold 0, `/data/runs/heedb/feature_candidates/runs/P4F_LN_L1` (test MAE 5.867 years) |

### 7.1 Training

### Table 7.2. Age error per epoch

MAE in years per recording, as the training loop logged it: validation fold (19,071 recordings), test split
(7,612) and a fixed sample of each run's own training recordings, scored like validation (first 5 minutes,
no augmentation). – = not logged.

| Epoch | Phase | Validation, P4F | Validation, P4FH | Test, P4F | Test, P4FH | Training sample, P4F | Training sample, P4FH |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | window | 9.02 | 9.82 | 8.94 | 9.79 | – | – |
| 1 | window | 8.56 | 9.26 | 8.48 | 9.17 | – | – |
| 2 | window | 7.79 | 8.90 | 7.58 | 8.84 | – | – |
| 3 | window | – | 8.48 | – | 8.33 | – | 6.82 |
| 4 | window | 8.04 | 8.66 | 7.86 | 8.59 | – | – |
| 5 | window | 7.73 | 7.97 | 7.54 | 7.67 | – | – |
| 6 | window | 7.41 | 8.23 | 7.13 | 8.08 | – | – |
| 7 | window | 7.76 | 7.96 | 7.66 | 7.73 | 5.93 | 5.52 |
| 8 | attention only | 6.83 | 7.27 | 6.50 | 6.88 | – | – |
| 9 | joint | 6.62 | 7.14 | 6.15 | 6.72 | – | – |
| 10 | joint | 6.55 | 7.28 | 6.03 | 6.80 | – | – |
| 11 | joint | 6.51 | 7.12 | 5.98 | 6.64 | 4.05 | 4.11 |
| 12 | joint | 6.41 | 6.97 | 5.92 | 6.48 | – | – |
| 13 | joint | 6.48 | 6.89 | 5.95 | 6.42 | – | – |
| 14 | joint | 6.38 | 6.96 | 5.87 | 6.47 | – | – |
| 15 | joint | 6.38 | 6.92 | 5.87 | 6.44 | 3.59 | 3.39 |
| 16 | joint | 6.38 | 6.91 | 5.87 | 6.41 | 3.58 | 3.37 |

Table 7.2 reads as follows.

- Comparison: P4FH is behind P4F at every epoch, by 0.2 to 1.1 years on validation in the window phase and
  by 0.4 to 0.7 years in the bag phase; at the selected epochs 6.89 against 6.38 years.
- Headroom: none. The validation MAE of the last five epochs is 6.97, 6.89, 6.96, 6.92 and 6.91 years, and
  the last epoch is not the best.
- Memorisation: on its training sample P4FH reaches 3.37 years, 3.54 years below its validation MAE (51 %
  of it). For P4F the distance is 2.80 years (44 %). Both models memorise training recordings, the one with
  fewer recordings more.
- Selection: the selected epoch has a test MAE of 6.42 years; the lowest test MAE of any epoch is 6.41.

### 7.2 Age error

With $\hat y_r^m$ the predicted age of recording $r$ by model $m$ and $y_r$ the age, Table 7.3 gives the
MAE, the mean of $\lvert \hat y_r^m - y_r \rvert$, the mean gap $g_r^m = \hat y_r^m - y_r$ and the paired
difference of the absolute errors, P4FH minus P4F (`healthy_trained_report.mae_table`).

### Table 7.3. Age error on the held-out recordings

Validation fold and test split together, adults. Healthy-like = the rule of Eq. (2.1) applied to held-out
recordings; outside = every other recording. Years.

| Source | Subset | Recordings | Mean age | MAE, P4F | MAE, P4FH | Difference | Gap, P4F | Gap, P4FH |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Both | all | 26,681 | 53.5 | 6.23 | 6.76 | +0.53 [+0.47, +0.58] | −0.06 | −0.09 |
| Both | healthy-like (as trained) | 9,943 | 51.6 | 5.97 | 6.46 | +0.49 [+0.40, +0.58] | −0.10 | −0.17 |
| Both | – normal report, no diagnosis | 3,019 | 47.1 | 6.05 | 6.42 | +0.37 [+0.20, +0.54] | +0.13 | +0.17 |
| Both | – no report, no diagnosis | 6,500 | 54.1 | 6.04 | 6.58 | +0.54 [+0.44, +0.65] | −0.20 | −0.33 |
| Both | – allowed diagnosis only | 424 | 45.0 | 4.50 | 5.04 | +0.54 [+0.28, +0.83] | −0.03 | −0.25 |
| Both | outside (not trained on) | 16,738 | 54.6 | 6.38 | 6.93 | +0.55 [+0.48, +0.62] | −0.03 | −0.04 |
| Both | – abnormal report | 9,696 | 57.5 | 7.03 | 7.57 | +0.54 [+0.43, +0.66] | −0.06 | +0.07 |
| Harvard | all | 20,301 | 53.9 | 5.89 | 6.44 | +0.55 [+0.50, +0.60] | −0.10 | −0.28 |
| Harvard | healthy-like (as trained) | 7,334 | 52.5 | 5.74 | 6.26 | +0.52 [+0.44, +0.60] | −0.06 | −0.24 |
| Harvard | – normal report, no diagnosis | 903 | 45.9 | 5.43 | 5.88 | +0.45 [+0.23, +0.67] | +0.40 | −0.19 |
| Harvard | – no report, no diagnosis | 6,007 | 54.0 | 5.88 | 6.40 | +0.52 [+0.43, +0.62] | −0.13 | −0.25 |
| Harvard | – allowed diagnosis only | 424 | 45.0 | 4.50 | 5.04 | +0.54 [+0.28, +0.83] | −0.03 | −0.25 |
| Harvard | outside (not trained on) | 12,967 | 54.8 | 5.97 | 6.54 | +0.57 [+0.50, +0.65] | −0.12 | −0.31 |
| Harvard | – abnormal report | 6,253 | 58.8 | 6.52 | 7.10 | +0.58 [+0.48, +0.68] | −0.19 | −0.30 |
| Temple | all | 6,380 | 52.1 | 7.32 | 7.77 | +0.45 [+0.28, +0.61] | +0.08 | +0.52 |
| Temple | healthy-like (as trained) | 2,609 | 49.2 | 6.62 | 7.03 | +0.41 [+0.18, +0.66] | −0.19 | +0.02 |
| Temple | – normal report, no diagnosis | 2,116 | 47.6 | 6.31 | 6.65 | +0.34 [+0.12, +0.58] | +0.02 | +0.33 |
| Temple | – no report, no diagnosis | 493 | 56.0 | 7.95 | 8.67 | +0.72 [−0.01, +1.45] | −1.08 | −1.32 |
| Temple | outside (not trained on) | 3,771 | 54.1 | 7.81 | 8.28 | +0.47 [+0.26, +0.69] | +0.27 | +0.86 |
| Temple | – abnormal report | 3,443 | 55.1 | 7.95 | 8.41 | +0.47 [+0.21, +0.69] | +0.17 | +0.75 |

P4FH is 0.53 years less accurate over all recordings and on every subset of Table 7.3. That includes the
kind of recording it was trained on (healthy-like: +0.49 years) and the recordings with a normal report
and no diagnosis (+0.37 years). Training on healthy-like recordings alone does not give a better model of
healthy people. On the healthy research cohort LEMON (214 recordings, scored during training) the MAE at
the selected epoch is 5.41 years against 4.95 for P4F, and on the Temple test recordings 6.36 against 6.03
(from the logs, without intervals).

### 7.3 Gap per group

### Table 7.4. Gap per group, Harvard

Validation fold and test split together. Gap = mean $g_r^m$; adjusted = Eq. (4.1), the gap against the
healthy curve of the model; $d$ = adjusted / $\sigma_s$; paired difference = Eq. (4.2), P4FH minus P4F on
the same recordings. Years. The healthy reference (normal report, health record without a diagnosis) is 0
by construction; $\sigma_s$ is 7.03 years for P4F and 7.24 for P4FH.

| Group | Recordings | Mean age | Gap, P4F | Gap, P4FH | Adjusted, P4F | Adjusted, P4FH | d, P4F | d, P4FH | Paired difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| healthy reference | 903 | 45.9 | +0.40 | −0.19 | 0 (reference) | 0 (reference) | – | – | 0 (reference) |
| no report, health record without a diagnosis | 4,234 | 53.6 | −0.12 | −0.21 | +0.69 [+0.12, +1.26] | +1.35 [+0.76, +1.96] | +0.10 | +0.19 | +0.66 [+0.39, +0.96] |
| no report, no health record | 1,773 | 55.0 | −0.16 | −0.35 | +0.85 [+0.18, +1.44] | +1.46 [+0.73, +2.10] | +0.12 | +0.20 | +0.61 [+0.29, +0.95] |
| headache disorders | 4,943 | 54.0 | +0.09 | −0.07 | +0.81 [+0.24, +1.43] | +1.42 [+0.80, +2.07] | +0.12 | +0.20 | +0.60 [+0.33, +0.89] |
| sleep disorders | 4,076 | 57.8 | −0.37 | −0.63 | +0.77 [+0.19, +1.35] | +1.37 [+0.74, +2.02] | +0.11 | +0.19 | +0.60 [+0.29, +0.91] |
| epilepsy | 6,448 | 50.1 | +0.43 | +0.35 | +0.52 [+0.01, +1.06] | +1.12 [+0.54, +1.69] | +0.07 | +0.15 | +0.60 [+0.34, +0.88] |
| depression | 3,652 | 55.7 | +0.32 | +0.22 | +1.25 [+0.65, +1.88] | +1.94 [+1.28, +2.63] | +0.18 | +0.27 | +0.69 [+0.38, +1.00] |
| movement and cerebellar disorders | 2,775 | 58.6 | +0.03 | −0.09 | +1.37 [+0.72, +2.01] | +2.13 [+1.43, +2.88] | +0.19 | +0.29 | +0.76 [+0.43, +1.12] |
| intracranial and spinal tumours | 1,099 | 57.7 | −0.03 | −0.28 | +1.13 [+0.41, +1.95] | +1.71 [+0.89, +2.60] | +0.16 | +0.24 | +0.58 [+0.17, +0.98] |
| stroke | 2,096 | 64.9 | −0.67 | −0.64 | +1.78 [+1.03, +2.53] | +2.83 [+2.01, +3.70] | +0.25 | +0.39 | +1.06 [+0.63, +1.44] |
| dementia | 1,495 | 72.3 | −2.29 | −2.99 | +2.02 [+1.06, +2.99] | +2.48 [+1.49, +3.52] | +0.29 | +0.34 | +0.46 [−0.12, +1.02] |
| all outside the reference (report abnormal or a diagnosis) | 13,391 | 54.5 | −0.12 | −0.31 | +0.71 [+0.17, +1.25] | +1.30 [+0.73, +1.92] | +0.10 | +0.18 | +0.59 [+0.32, +0.87] |

### Table 7.5. Dementia and stroke per age range, Harvard

Columns as Table 7.4.

| Group | Recordings | Mean age | Gap, P4F | Gap, P4FH | Adjusted, P4F | Adjusted, P4FH | d, P4F | d, P4FH | Paired difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dementia 18-59 | 203 | 51.8 | +4.32 | +4.55 | +3.33 [+1.73, +4.99] | +4.30 [+2.34, +6.22] | +0.47 | +0.59 | +0.97 [−0.05, +1.89] |
| dementia 60-69 | 314 | 65.2 | +0.13 | −0.20 | +1.66 [+0.32, +3.07] | +2.43 [+0.96, +3.91] | +0.24 | +0.34 | +0.77 [+0.03, +1.58] |
| dementia 70-79 | 531 | 74.5 | −1.81 | −2.85 | +2.79 [+1.72, +3.90] | +3.00 [+1.84, +4.25] | +0.40 | +0.41 | +0.21 [−0.41, +0.84] |
| dementia 80+ | 447 | 84.0 | −7.55 | −8.53 | +0.76 [−1.16, +2.52] | +1.07 [−0.67, +2.82] | +0.11 | +0.15 | +0.31 [−0.65, +1.37] |
| stroke 18-59 | 647 | 47.3 | +4.07 | +4.79 | +2.75 [+1.68, +3.86] | +4.07 [+2.86, +5.27] | +0.39 | +0.56 | +1.31 [+0.73, +1.80] |
| stroke 60-69 | 553 | 64.8 | +0.48 | +0.77 | +1.88 [+0.82, +2.99] | +3.26 [+2.06, +4.47] | +0.27 | +0.45 | +1.38 [+0.73, +2.07] |
| stroke 70-79 | 575 | 74.2 | −3.12 | −3.65 | +1.36 [+0.26, +2.48] | +2.09 [+0.92, +3.28] | +0.19 | +0.29 | +0.73 [+0.08, +1.32] |
| stroke 80+ | 321 | 84.1 | −7.84 | −8.59 | +0.37 [−1.56, +2.13] | +0.94 [−0.89, +2.68] | +0.05 | +0.13 | +0.56 [−0.43, +1.59] |

### Table 7.6. Gap by report status and diagnosis

Columns as Table 7.4. A diagnosis = at least one positive diagnosis group; no diagnosis includes people
without a health record. Cells under 30 recordings are left out.

| Source | Group | Recordings | Mean age | Gap, P4F | Gap, P4FH | Adjusted, P4F | Adjusted, P4FH | d, P4F | d, P4FH | Paired difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Harvard | normal report, no diagnosis | 903 | 45.9 | +0.40 | −0.19 | 0 (reference) | 0 (reference) | – | – | 0 (reference) |
| Harvard | normal report, a diagnosis | 3,247 | 48.8 | −0.19 | −0.64 | −0.29 [−0.86, +0.26] | −0.09 [−0.71, +0.49] | −0.04 | −0.01 | +0.20 [−0.06, +0.49] |
| Harvard | abnormal report, no diagnosis | 1,180 | 59.3 | −0.25 | −0.53 | +1.47 [+0.69, +2.21] | +2.07 [+1.22, +2.95] | +0.21 | +0.29 | +0.61 [+0.17, +1.06] |
| Harvard | abnormal report, a diagnosis | 5,073 | 58.7 | −0.17 | −0.25 | +1.38 [+0.81, +1.99] | +2.17 [+1.52, +2.86] | +0.20 | +0.30 | +0.80 [+0.46, +1.11] |
| Harvard | no report, no diagnosis | 6,007 | 54.0 | −0.13 | −0.25 | +0.73 [+0.18, +1.27] | +1.38 [+0.78, +1.94] | +0.10 | +0.19 | +0.65 [+0.37, +0.94] |
| Harvard | no report, a diagnosis | 3,891 | 52.2 | +0.06 | −0.03 | +0.45 [−0.11, +1.03] | +1.09 [+0.49, +1.69] | +0.06 | +0.15 | +0.64 [+0.36, +0.94] |
| Temple | normal report, no diagnosis | 2,116 | 47.6 | +0.02 | +0.33 | 0 (reference) | 0 (reference) | – | – | 0 (reference) |
| Temple | normal report, a diagnosis | 328 | 43.5 | +1.24 | +2.00 | +0.18 [−1.10, +1.41] | +0.58 [−0.82, +1.93] | +0.02 | +0.07 | +0.40 [−0.25, +1.14] |
| Temple | abnormal report, no diagnosis | 2,787 | 55.5 | −0.05 | +0.53 | +1.63 [+0.75, +2.47] | +1.97 [+1.06, +2.79] | +0.21 | +0.24 | +0.34 [−0.09, +0.73] |
| Temple | abnormal report, a diagnosis | 656 | 53.2 | +1.12 | +1.69 | +2.36 [+0.65, +4.02] | +2.64 [+0.86, +4.43] | +0.30 | +0.32 | +0.28 [−0.45, +1.02] |
| Temple | no report, no diagnosis | 493 | 56.0 | −1.08 | −1.32 | +0.92 [−0.71, +2.34] | +0.51 [−1.03, +2.09] | +0.12 | +0.06 | −0.41 [−1.32, +0.56] |

Tables 7.4 to 7.6 show three things.

- Every group outside the reference moves up against it. Within Harvard the paired difference is +0.58 to
  +0.76 years for every diagnosis group but two, and +0.61 to +0.66 for the recordings without a report,
  which are a kind the model trained on (Table 7.4). Headache, the allowed diagnosis, moves by +0.60.
- The two target groups are the exceptions, in opposite directions. Stroke moves by +1.06 years
  [+0.63, +1.44], more than the others. Dementia moves by +0.46 [−0.12, +1.02], less than the others, with
  an interval that includes 0. No age range of dementia stands out against the general +0.6 (Table 7.5);
  for stroke the patients under 70 do (+1.31 and +1.38).
- The general shift follows the report, not the diagnosis (Table 7.6). Harvard recordings with a normal
  report and a diagnosis stay with the reference (+0.20 [−0.06, +0.49]); recordings with an abnormal report
  move by +0.61 and +0.80, and recordings without a report by +0.65 and +0.64, with or without a
  diagnosis. Within Temple the same differences are +0.28 to +0.40 for the reported groups and −0.41 for
  the recordings without a report, all with intervals that include 0. Temple's stroke group (226
  recordings) does not move (−0.00 [−1.05, +0.99]); it has fewer than 30 recordings with dementia.

### 7.4 Dementia and stroke against other patients

The gap against healthy people mixes the general shift with what is specific to a diagnosis. The matched
contrast $D_{T,C}[v]$ of Eq. (2.4) of `docs/healthy_scale_followup.md` separates them: the mean of a value
$v_r$ over the target recordings $T$ minus its mean over the contrast recordings $C$ of the same source, sex
and age in whole years. Table 7.7 gives it for the gap of each model in years, $D_{T,C}[g^m]$, for the
gap in units of the model's healthy spread, $D_{T,C}[g^m / \sigma_s^m]$, and for the paired differences
of the two models,

$$D^{\sigma}_{T,C} = D_{T,C}\!\left[\frac{g^{H}}{\sigma_s^{H}} - \frac{g^{P}}{\sigma_s^{P}}\right], \tag{7.1}$$

$$D^{\Delta}_{T,C} = D_{T,C}\!\left[\hat y^{H} - \hat y^{P}\right], \tag{7.2}$$

where $H$ is P4FH, $P$ is P4F and $\sigma_s^m$ is the spread of Eq. (4.1). Eq. (7.2) equals the difference
of the two models' contrasts in years and has a paired interval
(`scripts/healthy_trained_tables.py::extra_contrasts`).

### Table 7.7. Dementia and stroke against other groups of the same age and sex

Validation fold and test split together. Covered = share of the target recordings with a contrast recording
of the same source, sex and age. Headache or sleep = patients with one of these diagnoses and neither
dementia nor stroke; any other patient = outside the reference, without dementia or stroke. Temple rows
with fewer than 100 target recordings are left out.

| Source | Target | Against | Target recordings | Covered | Years, P4F | Years, P4FH | Years, paired (7.2) | σ units, P4F | σ units, P4FH | σ units, paired (7.1) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Harvard | dementia | headache or sleep | 1,495 | 1.00 | +2.16 [+1.57, +2.74] | +2.07 [+1.43, +2.68] | −0.09 [−0.42, +0.25] | +0.31 | +0.29 | −0.02 [−0.07, +0.03] |
| Harvard | dementia | any other patient | 1,495 | 1.00 | +1.97 [+1.46, +2.50] | +1.97 [+1.38, +2.54] | −0.01 [−0.28, +0.27] | +0.28 | +0.27 | −0.01 [−0.05, +0.03] |
| Harvard | dementia | reference | 1,495 | 0.99 | +1.56 [+0.70, +2.63] | +2.11 [+1.21, +3.33] | +0.55 [+0.04, +1.16] | +0.22 | +0.29 | +0.07 [−0.00, +0.15] |
| Harvard | dementia, no stroke | headache or sleep | 1,090 | 1.00 | +1.97 [+1.35, +2.60] | +1.69 [+1.02, +2.41] | −0.28 [−0.61, +0.09] | +0.28 | +0.23 | −0.05 [−0.09, +0.00] |
| Harvard | dementia, no stroke | any other patient | 1,090 | 1.00 | +1.79 [+1.22, +2.34] | +1.58 [+0.95, +2.23] | −0.21 [−0.50, +0.07] | +0.26 | +0.22 | −0.04 [−0.08, +0.00] |
| Harvard | stroke | headache or sleep | 2,096 | 1.00 | +1.74 [+1.28, +2.22] | +2.21 [+1.72, +2.72] | +0.47 [+0.20, +0.73] | +0.25 | +0.30 | +0.06 [+0.02, +0.10] |
| Harvard | stroke | any other patient | 2,096 | 1.00 | +1.52 [+1.12, +1.93] | +2.01 [+1.55, +2.49] | +0.49 [+0.24, +0.72] | +0.22 | +0.28 | +0.06 [+0.03, +0.09] |
| Harvard | stroke | reference | 2,096 | 0.99 | +1.52 [+0.82, +2.36] | +2.60 [+1.81, +3.54] | +1.08 [+0.65, +1.52] | +0.22 | +0.36 | +0.14 [+0.08, +0.20] |
| Harvard | stroke, no dementia | headache or sleep | 1,691 | 1.00 | +1.51 [+1.06, +2.03] | +1.99 [+1.46, +2.59] | +0.48 [+0.20, +0.77] | +0.22 | +0.28 | +0.06 [+0.02, +0.10] |
| Harvard | stroke, no dementia | any other patient | 1,691 | 1.00 | +1.29 [+0.87, +1.76] | +1.77 [+1.29, +2.31] | +0.48 [+0.21, +0.74] | +0.18 | +0.25 | +0.06 [+0.02, +0.10] |
| Harvard | headache or sleep | reference | 5,018 | 1.00 | +0.21 [−0.34, +0.81] | +0.82 [+0.21, +1.48] | +0.61 [+0.29, +0.92] | +0.03 | +0.11 | +0.08 [+0.04, +0.13] |
| Temple | stroke | any other patient | 226 | 1.00 | −1.75 [−3.93, +0.39] | −1.81 [−4.31, +0.69] | −0.06 [−1.38, +1.29] | −0.22 | −0.22 | −0.00 [−0.17, +0.16] |
| Temple | stroke | reference | 226 | 0.99 | +0.70 [−2.70, +4.97] | +0.87 [−2.87, +5.22] | +0.18 [−1.22, +1.28] | +0.09 | +0.11 | +0.02 [−0.15, +0.16] |
| Temple | stroke, no dementia | any other patient | 213 | 1.00 | −1.66 [−3.99, +0.66] | −1.81 [−4.62, +0.73] | −0.15 [−1.49, +1.20] | −0.21 | −0.22 | −0.01 [−0.18, +0.16] |

### Table 7.8. Paired differences per held-out set, Harvard

P4FH minus P4F in years: Eq. (7.2) for the contrasts and Eq. (4.2) for the gap against the healthy curve.
The validation fold has 569 Harvard reference recordings and the test split 334.

| Target | Against | Validation fold | Test split | Both |
|---|---|---:|---:|---:|
| dementia | headache or sleep | −0.09 [−0.50, +0.34] | −0.15 [−0.84, +0.51] | −0.09 [−0.42, +0.25] |
| dementia | any other patient | +0.01 [−0.36, +0.40] | +0.01 [−0.49, +0.47] | −0.01 [−0.28, +0.27] |
| stroke | headache or sleep | +0.42 [+0.11, +0.77] | +0.50 [−0.01, +0.99] | +0.47 [+0.20, +0.73] |
| stroke | any other patient | +0.50 [+0.21, +0.81] | +0.50 [+0.11, +0.88] | +0.49 [+0.24, +0.72] |
| headache or sleep | reference | +0.35 [−0.03, +0.73] | +1.08 [+0.59, +1.66] | +0.61 [+0.29, +0.92] |
| headache disorders | healthy curve (4.2) | +0.38 [+0.02, +0.78] | +1.04 [+0.53, +1.54] | +0.60 [+0.33, +0.89] |
| unknown, health record | healthy curve (4.2) | +0.47 [+0.10, +0.86] | +1.04 [+0.54, +1.51] | +0.66 [+0.39, +0.96] |
| stroke | healthy curve (4.2) | +0.82 [+0.34, +1.40] | +1.49 [+0.78, +2.17] | +1.06 [+0.63, +1.44] |
| dementia | healthy curve (4.2) | +0.14 [−0.58, +0.95] | +1.05 [+0.19, +1.86] | +0.46 [−0.12, +1.02] |

- Dementia: no change. Against other patients of the same age and sex the gap is +1.97 years for both
  models (Eq. (7.2): −0.01 [−0.28, +0.27]), and against headache or sleep patients +2.16 and +2.07
  (−0.09 [−0.42, +0.25]). In units of the healthy spread it is 0.28 against 0.27. The two held-out sets
  agree (Table 7.8).
- Stroke: a small gain. Against other patients the gap rises from +1.52 to +2.01 years
  (+0.49 [+0.24, +0.72]), which is 0.06 of the healthy spread [0.03, 0.09] by Eq. (7.1). The validation fold and the
  test split give +0.50 each. Within Temple the contrast does not move (−0.06 [−1.38, +1.29]; 226
  recordings).
- The general shift is the least certain number. Against the reference it is +0.4 years on the validation
  fold and +1.0 on the test split (Table 7.8), because it rests on the few hundred reference recordings of
  each set. The contrasts between patient groups do not depend on them.

### 7.5 Age range

Among the reference recordings of source $s$ the slope of the gap on the age is the least-squares $b_s^m$ of

$$g_r^m = a_s^m + b_s^m\,\text{age}_r + \varepsilon_r, \tag{7.3}$$

in years per year (`scripts/healthy_trained_tables.py::slope_table`); 0 means no pull towards the middle of
the age range.

### Table 7.9. Slope and spread of the gap among the healthy reference

Validation fold and test split together. Spread = standard deviation of $g_r^m$; MAE in years.

| Source | Model | Reference recordings | Slope (7.3) | Mean gap | Spread of the gap | MAE |
|---|---|---:|---:|---:|---:|---:|
| Harvard | P4F | 903 | −0.139 | +0.40 | 7.69 | 5.43 |
| Harvard | P4FH | 903 | −0.162 | −0.19 | 8.04 | 5.88 |
| Temple | P4F | 2,116 | −0.208 | +0.02 | 8.79 | 6.31 |
| Temple | P4FH | 2,116 | −0.220 | +0.33 | 9.15 | 6.65 |

### Table 7.10. Mean gap per age band

Validation fold and test split together; mean $g_r^m$ in years among healthy-like and other recordings. Each
cell has at least 138 recordings.

| Age band | Harvard healthy-like, P4F | P4FH | Harvard outside, P4F | P4FH | Temple healthy-like, P4F | P4FH | Temple outside, P4F | P4FH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 18–29 | +2.84 | +3.13 | +3.58 | +3.96 | +4.52 | +5.08 | +8.00 | +9.56 |
| 30–39 | +2.15 | +2.13 | +2.48 | +2.73 | +2.30 | +2.62 | +6.00 | +6.87 |
| 40–49 | +2.11 | +2.14 | +2.56 | +2.43 | +1.50 | +1.81 | +3.72 | +4.48 |
| 50–59 | +1.61 | +1.49 | +1.51 | +1.45 | +0.75 | +1.31 | +0.60 | +1.26 |
| 60–69 | −0.24 | −0.42 | −0.56 | −0.67 | −3.63 | −3.49 | −1.60 | −0.95 |
| 70–79 | −3.44 | −4.04 | −3.27 | −3.97 | −6.69 | −6.82 | −5.85 | −6.03 |
| 80+ | −8.19 | −9.26 | −8.23 | −9.35 | −11.26 | −13.57 | −12.80 | −13.41 |

P4FH pulls ages further towards the middle of the range (Table 7.9: the slope of Eq. (7.3) is −0.162
against −0.139 within Harvard), and its gaps are more negative from 70 years on (Table 7.10: −9.3 against −8.2 years at 80 or
older within Harvard, −13.6 against −11.3 among Temple's healthy-like recordings). The kept training set
covers these ages (Table 2.2), so the pull does not come from missing old people; a less accurate model
pulls more (Section 8.6 splits the pull with the control). It is the reason why the gap of dementia as predicted falls from −2.29 to −2.99 years
(Table 7.4), although its gap against healthy people of the same age does not fall.

### 7.6 Reading

Section 5 set the criterion before the run: the paired difference of Eq. (4.2) above 0 for dementia and
stroke, and near 0 for headache and for recordings without a report.

- Dementia does not meet it. The difference is +0.46 years with an interval that includes 0, below the
  +0.60 of headache, and against other patients of the same age it is −0.01. A model that never trained on
  a patient with dementia shows the same dementia gap as the model that trained on all of them: about
  +2 years against healthy people of the same age and sex, 0.3 of the healthy spread.
- Stroke meets the first half only. Its difference is above 0, but headache and the recordings without a
  report move by +0.6 as well. What is specific to stroke is +0.5 years against other patients, 0.06 of the
  healthy spread. It is above the rerun noise named at the top of this section, but it is one run on one
  fold, and Temple does not show it (226 recordings, wide interval).
- The general shift is not the effect the run was built for. It applies to recordings without a report,
  which the model trained on, as much as to patients, and it follows the report status. What causes it
  was not looked into.
- The cost is 0.53 years of age error on everyone, healthy people included, and a stronger pull of old ages
  towards the middle.
- Two things changed together: the training population and the amount of training (38 % of the recordings
  and of the updates). The loss of accuracy fits the smaller amount; this run alone cannot say how much of
  any difference comes from the population. The control of Section 8 separates the two.

### 7.7 Decision

`P4FH_LN_L1` is not adopted, and folds 1 to 4 are not started. Leaving the patients out of training does
not create a dementia gap beyond the one the all-recordings model already has. This is the same outcome as
for the status cascade, the healthy anchor and the read-outs of `docs/healthy_scale_followup.md`.

Listed as open on 15 Dec:

- A control run on a random 38 % of all training recordings, to say whether the stroke gain and the general
  shift come from the population or from the smaller training set. It was run the same day (Section 8).
- The stricter variant with normal reports only: 11,252 training recordings, of which 2,788 are Harvard's.
  It would lose more accuracy, and nothing in this run suggests that dementia would move.
- The steps left open in `docs/healthy_scale_followup.md`: a diagnosis score next to the age gap, and the
  check against dementia severity on the AHEPA cohort. The check was run on 15 Dec, see Section 8.8.

### Table 7.11. Files

`scripts/healthy_trained_tables.py` rebuilds every table of this section from the two runs' saved
predictions and logs:

```bash
python scripts/healthy_trained_tables.py \
  --run P4FH_LN_L1=/data/runs/heedb/healthy_trained/P4FH_LN_L1/cv/fold_0 \
  --reference P4F_LN_L1=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 \
  --pool --out docs/data/healthy_trained --markdown tables.md
```

Files in `docs/data/healthy_trained/`; `<set>` is `val`, `test` or `pooled` (both together). Aggregates
only, with cells under 10 recordings or 10 people left out.

| File | Content | Table |
|---|---|---|
| `epochs.csv` | MAE per epoch of both runs | 7.2 |
| `mae_<set>.csv` | MAE, mean gap and paired MAE difference per subset | 7.3 |
| `groups_<set>.csv` | gap, Eq. (4.1), $d$ and Eq. (4.2) per source and group | 7.4, 7.5, 7.8 |
| `report_status_<set>.csv` | the same by report status and diagnosis | 7.6 |
| `contrasts_std_<set>.csv` | matched contrasts in years and in units of the healthy spread, Eq. (7.1) | 7.7 |
| `contrasts_diff_<set>.csv` | Eq. (7.2) | 7.7, 7.8 |
| `slopes_<set>.csv` | Eq. (7.3), spread and MAE among the reference | 7.9 |
| `bands_<set>.csv` | mean gap per age band | 7.10 |

## 8. Control: the same number of training recordings, drawn from all of them

P4FH differs from P4F in two ways: it trains on healthy-like recordings only, and it trains on 38 % of the
recordings. The control run of this section separates the two. P4FR = `P4FR_LN_L1` is the recipe of P4FH on
as many training recordings, drawn at random from all training recordings of the fold, patients included
(Eq. (8.1)). Sections 8.1 to 8.6 give the design and the numbers, Section 8.7 the reading and Section 8.8
the decision. Table 8.2 describes the run and Table 8.13 lists the files behind every table. The held-out
recordings, the intervals and the caveat on rerun noise are those of Section 7.

### 8.1 Design

Let $T_{s,b}$ be the training recordings of fold 0 of source $s$ (Harvard, Temple) in age band $b$
(18–29, 30–39, …, 70–79, 80+) and $K$ the healthy-like set of Eq. (2.1). The control set $R$ holds, for every
source and age band,

$$\lvert R \cap T_{s,b} \rvert = \lvert K \cap T_{s,b} \rvert, \tag{8.1}$$

recordings drawn at random without replacement from $T_{s,b}$, without looking at report or diagnosis
(`scripts/healthy_trained_control.py::draw_matched`, seed 0). $R$ has the size of $K$ (29,194 recordings),
its split between the sources and its age distribution, so Table 2.2 holds for both sets. 11,330 recordings
are in both. The draw is written as a file for `data.train_filter_targets` with one class that marks the
training recordings left out, so the train filter of Section 2 trains on $R$ and no training code changes.
The configuration of P4FR differs from that of P4FH in this file, the empty list of allowed groups, the
names and the paths.

For any quantity $q$ computed per model on the same held-out recordings (the absolute error, the gap
against the healthy curve of Eq. (4.1), a matched contrast), the difference between P4FH ($H$) and P4F ($P$)
splits into two paired differences,

$$q^{H} - q^{P} = \underbrace{\left(q^{R} - q^{P}\right)}_{\text{amount}} + \underbrace{\left(q^{H} - q^{R}\right)}_{\text{population}}, \tag{8.2}$$

each with its own interval over people (`scripts/healthy_trained_control_tables.py`). Amount is the effect of
training on 38 % of the recordings with the same mix of people. Population is the effect of who is in the
training set at the same number of recordings and updates. Amount also means fewer patients: P4FR trains on
37 % of the recordings with a diagnosis that P4F trains on (Table 8.1), so the amount part cannot say
whether a change comes from fewer recordings or from fewer patients.

### Table 8.1. Training sets of the three models

Training recordings of fold 0. Another diagnosis = at least one diagnosis group other than headache. The
random draw holds 1,246 recordings with dementia and 2,165 with stroke, against 3,555 and 6,163 among all
training recordings and none in the healthy-like set (both sources together).

| Training set | Source | Recordings | Normal report | Abnormal report | No report | Another diagnosis | Mean age | SD of age |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all training recordings (P4F) | Harvard | 51,504 | 10,312 | 15,733 | 25,459 | 29,518 | 54.0 | 19.8 |
| all training recordings (P4F) | Temple | 24,930 | 9,819 | 13,146 | 1,965 | 4,034 | 52.4 | 17.5 |
| all training recordings (P4F) | Both | 76,434 | 20,131 | 28,879 | 27,424 | 33,552 | 53.5 | 19.1 |
| healthy-like (P4FH) | Harvard | 18,765 | 2,788 | 0 | 15,977 | 0 | 52.8 | 20.6 |
| healthy-like (P4FH) | Temple | 10,429 | 8,464 | 0 | 1,965 | 0 | 49.4 | 17.3 |
| healthy-like (P4FH) | Both | 29,194 | 11,252 | 0 | 17,942 | 0 | 51.6 | 19.5 |
| random draw (P4FR) | Harvard | 18,765 | 3,785 | 5,693 | 9,287 | 10,692 | 52.9 | 20.4 |
| random draw (P4FR) | Temple | 10,429 | 4,231 | 5,402 | 796 | 1,776 | 49.5 | 17.3 |
| random draw (P4FR) | Both | 29,194 | 8,016 | 11,095 | 10,083 | 12,468 | 51.7 | 19.4 |

### Table 8.2. Run

| | |
|---|---|
| Job | `P4FR_LN_L1`, fold 0, commit `bb0201c` |
| Where | local GPU (A10G), unit `labram-p4fr-ln-l1-f0`, 15 Dec 2026 10:20 UTC to 16:48 UTC |
| Training time | 6 h 23 min, the same as P4FH (22 min per window epoch, 11 min per joint epoch) |
| Folder | `/data/runs/heedb/healthy_trained/P4FR_LN_L1/cv/fold_0` |
| Training set | `/data/runs/heedb/healthy_trained/control/train_control_fold0_seed0.npz`; the run logs 29,194 of 76,434 training recordings kept |
| Updates | 3,649 per window epoch, the same as P4FH |
| Target statistics | mean 51.85 and standard deviation 19.67 years (P4FH: 51.81 and 19.85) |

### 8.2 Training

### Table 8.3. Age error per epoch

MAE in years per recording as the training loops logged it, as Table 7.2: validation fold, test split and a
fixed sample of each run's own training recordings. – = not logged.

| Epoch | Phase | Validation, P4F | Validation, P4FR | Validation, P4FH | Test, P4F | Test, P4FR | Test, P4FH | Training sample, P4F | Training sample, P4FR | Training sample, P4FH |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | window | 9.02 | 9.59 | 9.82 | 8.94 | 9.55 | 9.79 | – | – | – |
| 1 | window | 8.56 | 9.27 | 9.26 | 8.48 | 9.21 | 9.17 | – | – | – |
| 2 | window | 7.79 | 8.45 | 8.90 | 7.58 | 8.38 | 8.84 | – | – | – |
| 3 | window | – | 8.34 | 8.48 | – | 8.17 | 8.33 | – | 7.32 | 6.82 |
| 4 | window | 8.04 | 8.17 | 8.66 | 7.86 | 8.01 | 8.59 | – | – | – |
| 5 | window | 7.73 | 8.08 | 7.97 | 7.54 | 7.90 | 7.67 | – | – | – |
| 6 | window | 7.41 | 8.11 | 8.23 | 7.13 | 7.89 | 8.08 | – | – | – |
| 7 | window | 7.76 | 8.08 | 7.96 | 7.66 | 7.86 | 7.73 | 5.93 | 6.11 | 5.52 |
| 8 | attention only | 6.83 | 7.25 | 7.27 | 6.50 | 6.83 | 6.88 | – | – | – |
| 9 | joint | 6.62 | 7.08 | 7.14 | 6.15 | 6.61 | 6.72 | – | – | – |
| 10 | joint | 6.55 | 6.95 | 7.28 | 6.03 | 6.52 | 6.80 | – | – | – |
| 11 | joint | 6.51 | 6.98 | 7.12 | 5.98 | 6.49 | 6.64 | 4.05 | 4.34 | 4.11 |
| 12 | joint | 6.41 | 6.91 | 6.97 | 5.92 | 6.37 | 6.48 | – | – | – |
| 13 | joint | 6.48 | 6.96 | 6.89 | 5.95 | 6.39 | 6.42 | – | – | – |
| 14 | joint | 6.38 | 6.89 | 6.96 | 5.87 | 6.32 | 6.47 | – | – | – |
| 15 | joint | 6.38 | 6.86 | 6.92 | 5.87 | 6.30 | 6.44 | 3.59 | 3.76 | 3.39 |
| 16 | joint | 6.38 | 6.87 | 6.91 | 5.87 | 6.30 | 6.41 | 3.58 | 3.76 | 3.37 |

Table 8.3 reads as follows.

- Comparison: P4FR and P4FH end at the same error. At the selected epochs (15 for P4FR, 13 for P4FH; for
  both the same epoch whether it is chosen on all validation recordings or on the healthy-like ones) the
  validation MAE is 6.86 against 6.89 years and the test MAE 6.30 against 6.42. Both are about half a year
  behind P4F (6.38 and 5.87).
- Headroom: none. The validation MAE of the last five epochs of P4FR is 6.91, 6.96, 6.89, 6.86 and 6.87
  years.
- Memorisation: on its training sample P4FR reaches 3.76 years, 3.10 years below its validation MAE (45 %
  of it); P4F 2.80 years (44 %) and P4FH 3.54 years (51 %). The training sample of P4FH holds healthy-like
  recordings only, which every model predicts with a lower error (Table 8.4), so its larger distance is not
  a sign of more memorisation.
- Selection: the selected epoch has a test MAE of 6.30 years, the lowest of any epoch.
- Other sets, from the logs and without intervals: on LEMON the MAE at the selected epoch is 4.95 (P4F), 5.27
  (P4FR) and 5.41 years (P4FH), on the Temple test recordings 6.03, 6.54 and 6.36.

### 8.3 Age error

### Table 8.4. Age error and its two parts

Validation fold and test split together, adults; subsets as Table 7.3. Amount, population and total are
the paired differences of the absolute error of Eq. (8.2), in years.

| Source | Subset | Recordings | MAE, P4F | MAE, P4FR | MAE, P4FH | Amount, P4FR − P4F | Population, P4FH − P4FR | Total, P4FH − P4F |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Both | all | 26,681 | 6.23 | 6.70 | 6.76 | +0.47 [+0.41, +0.52] | +0.06 [+0.00, +0.12] | +0.53 [+0.47, +0.58] |
| Both | healthy-like (as trained) | 9,943 | 5.97 | 6.49 | 6.46 | +0.51 [+0.43, +0.60] | −0.02 [−0.11, +0.07] | +0.49 [+0.40, +0.58] |
| Both | – normal report, no diagnosis | 3,019 | 6.05 | 6.48 | 6.42 | +0.43 [+0.26, +0.60] | −0.06 [−0.22, +0.11] | +0.37 [+0.20, +0.54] |
| Both | – no report, no diagnosis | 6,500 | 6.04 | 6.59 | 6.58 | +0.55 [+0.46, +0.65] | −0.01 [−0.11, +0.10] | +0.54 [+0.44, +0.65] |
| Both | – allowed diagnosis only | 424 | 4.50 | 5.06 | 5.04 | +0.56 [+0.33, +0.80] | −0.02 [−0.29, +0.26] | +0.54 [+0.28, +0.83] |
| Both | outside (not trained on) | 16,738 | 6.38 | 6.82 | 6.93 | +0.44 [+0.37, +0.51] | +0.11 [+0.03, +0.19] | +0.55 [+0.48, +0.62] |
| Both | – abnormal report | 9,696 | 7.03 | 7.44 | 7.57 | +0.41 [+0.29, +0.52] | +0.13 [+0.01, +0.26] | +0.54 [+0.43, +0.66] |
| Harvard | all | 20,301 | 5.89 | 6.38 | 6.44 | +0.50 [+0.45, +0.54] | +0.06 [+0.01, +0.11] | +0.55 [+0.50, +0.60] |
| Harvard | healthy-like (as trained) | 7,334 | 5.74 | 6.28 | 6.26 | +0.54 [+0.46, +0.62] | −0.02 [−0.11, +0.06] | +0.52 [+0.44, +0.60] |
| Harvard | – normal report, no diagnosis | 903 | 5.43 | 6.02 | 5.88 | +0.59 [+0.39, +0.80] | −0.14 [−0.35, +0.07] | +0.45 [+0.23, +0.67] |
| Harvard | – no report, no diagnosis | 6,007 | 5.88 | 6.41 | 6.40 | +0.53 [+0.44, +0.62] | −0.01 [−0.10, +0.09] | +0.52 [+0.43, +0.62] |
| Harvard | – allowed diagnosis only | 424 | 4.50 | 5.06 | 5.04 | +0.56 [+0.33, +0.80] | −0.02 [−0.29, +0.26] | +0.54 [+0.28, +0.83] |
| Harvard | outside (not trained on) | 12,967 | 5.97 | 6.44 | 6.54 | +0.47 [+0.40, +0.54] | +0.10 [+0.03, +0.17] | +0.57 [+0.50, +0.65] |
| Harvard | – abnormal report | 6,253 | 6.52 | 6.98 | 7.10 | +0.46 [+0.35, +0.56] | +0.12 [+0.01, +0.23] | +0.58 [+0.48, +0.68] |
| Temple | all | 6,380 | 7.32 | 7.70 | 7.77 | +0.38 [+0.21, +0.55] | +0.07 [−0.11, +0.25] | +0.45 [+0.28, +0.61] |
| Temple | healthy-like (as trained) | 2,609 | 6.62 | 7.06 | 7.03 | +0.44 [+0.22, +0.67] | −0.03 [−0.24, +0.20] | +0.41 [+0.18, +0.66] |
| Temple | – normal report, no diagnosis | 2,116 | 6.31 | 6.67 | 6.65 | +0.36 [+0.15, +0.57] | −0.02 [−0.24, +0.22] | +0.34 [+0.12, +0.58] |
| Temple | – no report, no diagnosis | 493 | 7.95 | 8.73 | 8.67 | +0.78 [+0.14, +1.42] | −0.06 [−0.76, +0.62] | +0.72 [−0.01, +1.45] |
| Temple | outside (not trained on) | 3,771 | 7.81 | 8.14 | 8.28 | +0.34 [+0.13, +0.58] | +0.13 [−0.12, +0.39] | +0.47 [+0.26, +0.69] |
| Temple | – abnormal report | 3,443 | 7.95 | 8.27 | 8.41 | +0.32 [+0.08, +0.58] | +0.15 [−0.16, +0.43] | +0.47 [+0.21, +0.69] |

The smaller training set explains the loss of accuracy: 0.47 of the 0.53 years over all recordings, and
0.32 to 0.78 years on every subset (Table 8.4). The training population adds 0.06 years [+0.00, +0.12] over
all recordings. On healthy-like recordings the
two models with 29,194 training recordings are equal (−0.02 [−0.11, +0.07]); on the recordings outside,
which P4FH never trained on, P4FH is 0.11 years worse [+0.03, +0.19]. Training on healthy-like recordings
alone does not give a better model of healthy people than training on the same number of recordings of
everyone.

### 8.4 Gap per group

### Table 8.5. Gap per group, Harvard

Validation fold and test split together. Adjusted = Eq. (4.1), the gap against the healthy curve of the
model, in years; the three last columns are the parts of its paired difference, Eq. (8.2) applied to
Eq. (4.2). The spread $\sigma_s$ of the healthy reference is 7.03 years for P4F, 7.62 for P4FR and 7.24
for P4FH.

| Group | Recordings | Adjusted, P4F | Adjusted, P4FR | Adjusted, P4FH | Amount | Population | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| healthy reference | 903 | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) |
| no report, health record without a diagnosis | 4,234 | +0.69 | +0.93 | +1.35 | +0.25 [−0.04, +0.55] | +0.42 [+0.14, +0.69] | +0.66 [+0.39, +0.96] |
| no report, no health record | 1,773 | +0.85 | +0.89 | +1.46 | +0.04 [−0.29, +0.40] | +0.56 [+0.23, +0.88] | +0.61 [+0.29, +0.95] |
| headache disorders | 4,943 | +0.81 | +0.98 | +1.42 | +0.17 [−0.11, +0.44] | +0.43 [+0.16, +0.73] | +0.60 [+0.33, +0.89] |
| sleep disorders | 4,076 | +0.77 | +0.96 | +1.37 | +0.20 [−0.11, +0.51] | +0.41 [+0.12, +0.71] | +0.60 [+0.29, +0.91] |
| epilepsy | 6,448 | +0.52 | +0.68 | +1.12 | +0.16 [−0.09, +0.41] | +0.44 [+0.19, +0.69] | +0.60 [+0.34, +0.88] |
| depression | 3,652 | +1.25 | +1.49 | +1.94 | +0.24 [−0.06, +0.55] | +0.45 [+0.15, +0.76] | +0.69 [+0.38, +1.00] |
| movement and cerebellar disorders | 2,775 | +1.37 | +1.75 | +2.13 | +0.39 [+0.05, +0.73] | +0.38 [+0.05, +0.69] | +0.76 [+0.43, +1.12] |
| intracranial and spinal tumours | 1,099 | +1.13 | +1.33 | +1.71 | +0.20 [−0.21, +0.57] | +0.38 [−0.02, +0.80] | +0.58 [+0.17, +0.98] |
| stroke | 2,096 | +1.78 | +2.31 | +2.83 | +0.53 [+0.11, +0.98] | +0.53 [+0.12, +0.90] | +1.06 [+0.63, +1.44] |
| dementia | 1,495 | +2.02 | +2.19 | +2.48 | +0.17 [−0.39, +0.79] | +0.29 [−0.18, +0.81] | +0.46 [−0.12, +1.02] |
| all outside the reference (report abnormal or a diagnosis) | 13,391 | +0.71 | +0.90 | +1.30 | +0.19 [−0.08, +0.47] | +0.40 [+0.15, +0.66] | +0.59 [+0.32, +0.87] |

### Table 8.6. Gap by report status and diagnosis

Columns as Table 8.5, groups as Table 7.6.

| Source | Group | Recordings | Adjusted, P4F | Adjusted, P4FR | Adjusted, P4FH | Amount | Population | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Harvard | normal report, no diagnosis | 903 | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) |
| Harvard | normal report, a diagnosis | 3,247 | −0.29 | −0.29 | −0.09 | −0.00 [−0.24, +0.26] | +0.20 [−0.05, +0.47] | +0.20 [−0.06, +0.49] |
| Harvard | abnormal report, no diagnosis | 1,180 | +1.47 | +1.69 | +2.07 | +0.22 [−0.21, +0.64] | +0.39 [−0.04, +0.80] | +0.61 [+0.17, +1.06] |
| Harvard | abnormal report, a diagnosis | 5,073 | +1.38 | +1.69 | +2.17 | +0.31 [−0.01, +0.64] | +0.48 [+0.18, +0.81] | +0.80 [+0.46, +1.11] |
| Harvard | no report, no diagnosis | 6,007 | +0.73 | +0.92 | +1.38 | +0.19 [−0.10, +0.50] | +0.46 [+0.20, +0.73] | +0.65 [+0.37, +0.94] |
| Harvard | no report, a diagnosis | 3,891 | +0.45 | +0.64 | +1.09 | +0.19 [−0.07, +0.46] | +0.45 [+0.18, +0.75] | +0.64 [+0.36, +0.94] |
| Temple | normal report, no diagnosis | 2,116 | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) | 0 (reference) |
| Temple | normal report, a diagnosis | 328 | +0.18 | +0.57 | +0.58 | +0.39 [−0.38, +1.17] | +0.01 [−0.65, +0.76] | +0.40 [−0.25, +1.14] |
| Temple | abnormal report, no diagnosis | 2,787 | +1.63 | +1.64 | +1.97 | +0.01 [−0.43, +0.43] | +0.33 [−0.15, +0.76] | +0.34 [−0.09, +0.73] |
| Temple | abnormal report, a diagnosis | 656 | +2.36 | +2.57 | +2.64 | +0.21 [−0.50, +0.89] | +0.08 [−0.75, +1.01] | +0.28 [−0.45, +1.02] |
| Temple | no report, no diagnosis | 493 | +0.92 | +1.58 | +0.51 | +0.65 [−0.20, +1.42] | −1.06 [−2.00, −0.08] | −0.41 [−1.32, +0.56] |

Tables 8.5 and 8.6 split the general shift of Section 7.3.

- Most of it comes from the population. For all Harvard recordings outside the reference the population
  part is +0.40 years [+0.15, +0.66] and the amount part +0.19 [−0.08, +0.47]. Every group of Table 8.5
  has a population part of +0.38 to +0.56 years, except dementia (+0.29 [−0.18, +0.81]).
- It still follows the report and not the diagnosis (Table 8.6): +0.20 [−0.05, +0.47] for Harvard
  recordings with a normal report and a diagnosis, +0.39 to +0.48 for recordings with an abnormal report or
  without a report. The recordings without a report and without a diagnosis, which P4FH trained on, move
  as much as the recordings with an abnormal report, which it never saw (+0.46 against +0.39 and +0.48).
- Stroke has equal parts: +0.53 from the amount and +0.53 from the population. The second is inside the
  range of the other groups (+0.38 to +0.56), so against the healthy curve the population does nothing
  that is specific to stroke.
- Within Temple no group moves with the population, apart from the recordings without a report, which move
  down (−1.06 [−2.00, −0.08]; 493 recordings).

### 8.5 Dementia and stroke against other patients, and report groups against each other

Table 8.7 gives the matched contrasts of Section 7.4 for the three models and the two parts of Eq. (7.2),
and Table 8.8 gives them for the target recordings below 70 and from 70 on. Table 8.9 applies the same
contrast to report-status groups: with $T$ and $C$ two of the groups normal report, abnormal report and no
report,

$$D^{\text{pop}}_{T,C} = D_{T,C}\!\left[\hat y^{H} - \hat y^{R}\right], \qquad D^{\text{amount}}_{T,C} = D_{T,C}\!\left[\hat y^{R} - \hat y^{P}\right], \tag{8.3}$$

the mean paired difference of the predictions over the recordings of $T$ minus that over the recordings of
$C$ of the same source, sex and age in whole years
(`scripts/healthy_trained_control_tables.py::status_contrasts`). It does not use the healthy reference.

### Table 8.7. Dementia and stroke against other groups of the same age and sex

Validation fold and test split together; rows and groups as Table 7.7. Years = $D_{T,C}[g^m]$ of each
model; amount, population and total = Eq. (8.2) applied to Eq. (7.2); the last column is Eq. (7.1) between
P4FH and P4FR, in units of the healthy spread.

| Source | Target | Against | Target recordings | Years, P4F | Years, P4FR | Years, P4FH | Amount | Population | Total | Population, σ units |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Harvard | dementia | headache or sleep | 1,495 | +2.16 | +2.17 | +2.07 | +0.01 [−0.31, +0.29] | −0.09 [−0.42, +0.24] | −0.09 [−0.42, +0.25] | +0.00 [−0.04, +0.05] |
| Harvard | dementia | any other patient | 1,495 | +1.97 | +1.92 | +1.97 | −0.05 [−0.31, +0.22] | +0.05 [−0.22, +0.31] | −0.01 [−0.28, +0.27] | +0.02 [−0.02, +0.05] |
| Harvard | dementia | reference | 1,495 | +1.56 | +1.82 | +2.11 | +0.25 [−0.36, +0.84] | +0.30 [−0.16, +0.86] | +0.55 [+0.04, +1.16] | +0.05 [−0.01, +0.13] |
| Harvard | dementia, no stroke | any other patient | 1,090 | +1.79 | +1.56 | +1.58 | −0.23 [−0.51, +0.05] | +0.02 [−0.26, +0.34] | −0.21 [−0.50, +0.07] | +0.01 [−0.02, +0.06] |
| Harvard | stroke | headache or sleep | 2,096 | +1.74 | +2.12 | +2.21 | +0.38 [+0.15, +0.62] | +0.09 [−0.18, +0.34] | +0.47 [+0.20, +0.73] | +0.03 [−0.01, +0.06] |
| Harvard | stroke | any other patient | 2,096 | +1.52 | +1.84 | +2.01 | +0.32 [+0.11, +0.53] | +0.17 [−0.05, +0.39] | +0.49 [+0.24, +0.72] | +0.04 [+0.01, +0.07] |
| Harvard | stroke | reference | 2,096 | +1.52 | +2.10 | +2.60 | +0.58 [+0.18, +1.00] | +0.50 [+0.11, +0.93] | +1.08 [+0.65, +1.52] | +0.08 [+0.03, +0.14] |
| Harvard | stroke, no dementia | any other patient | 1,691 | +1.29 | +1.59 | +1.77 | +0.30 [+0.06, +0.52] | +0.18 [−0.07, +0.42] | +0.48 [+0.21, +0.74] | +0.04 [+0.00, +0.07] |
| Harvard | headache or sleep | reference | 5,018 | +0.21 | +0.32 | +0.82 | +0.11 [−0.17, +0.38] | +0.50 [+0.20, +0.80] | +0.61 [+0.29, +0.92] | +0.07 [+0.03, +0.11] |
| Temple | stroke | any other patient | 226 | −1.75 | −0.79 | −1.81 | +0.96 [−0.46, +2.23] | −1.02 [−2.39, +0.60] | −0.06 [−1.38, +1.29] | −0.12 [−0.29, +0.08] |
| Temple | stroke | reference | 226 | +0.70 | +1.60 | +0.87 | +0.90 [−0.41, +2.14] | −0.72 [−2.45, +0.68] | +0.18 [−1.22, +1.28] | −0.09 [−0.30, +0.08] |
| Temple | stroke, no dementia | any other patient | 213 | −1.66 | −0.99 | −1.81 | +0.67 [−0.69, +1.86] | −0.82 [−2.23, +0.83] | −0.15 [−1.49, +1.20] | −0.10 [−0.27, +0.10] |

### Table 8.8. Dementia and stroke against other patients, below 70 and from 70 on

Target recordings of each age range against any other patient of the same source, sex and age; columns as
Table 8.7 with the interval of each model (`healthy_trained_control_tables.py::age_range_contrasts`).

| Source | Target | Target recordings | Years, P4F | Years, P4FR | Years, P4FH | Amount | Population | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Harvard | dementia 18–69 | 517 | +1.91 [+0.97, +2.94] | +1.57 [+0.53, +2.65] | +1.94 [+0.92, +2.98] | −0.34 [−0.81, +0.11] | +0.37 [−0.08, +0.85] | +0.03 [−0.49, +0.55] |
| Harvard | dementia 70+ | 978 | +2.00 [+1.41, +2.56] | +2.10 [+1.49, +2.75] | +1.98 [+1.34, +2.66] | +0.10 [−0.19, +0.41] | −0.12 [−0.43, +0.19] | −0.02 [−0.35, +0.30] |
| Harvard | stroke 18–69 | 1,200 | +1.96 [+1.40, +2.59] | +2.26 [+1.61, +2.96] | +2.58 [+1.92, +3.23] | +0.30 [−0.02, +0.59] | +0.32 [+0.01, +0.63] | +0.62 [+0.25, +0.95] |
| Harvard | stroke 70+ | 896 | +0.93 [+0.36, +1.50] | +1.28 [+0.63, +1.92] | +1.25 [+0.61, +1.88] | +0.35 [+0.04, +0.66] | −0.03 [−0.37, +0.28] | +0.32 [−0.02, +0.64] |
| Temple | stroke 18–69 | 135 | −2.23 [−5.22, +0.91] | −2.16 [−5.79, +1.24] | −2.54 [−5.86, +0.80] | +0.07 [−1.50, +1.48] | −0.38 [−1.77, +1.32] | −0.31 [−1.93, +1.26] |

### Table 8.9. Report-status groups against each other

Validation fold and test split together. Years = the matched contrast of the gap of each model; amount,
population and total = Eq. (8.3).

| Source | Target | Against | Target recordings | Contrast recordings | Years, P4F | Years, P4FR | Years, P4FH | Amount | Population | Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Harvard | abnormal report | normal report | 6,253 | 4,150 | +1.55 [+1.20, +1.88] | +1.94 [+1.57, +2.30] | +2.16 [+1.79, +2.52] | +0.40 [+0.22, +0.58] | +0.22 [+0.04, +0.40] | +0.62 [+0.43, +0.81] |
| Harvard | no report | normal report | 9,887 | 4,150 | +0.83 [+0.56, +1.11] | +1.07 [+0.79, +1.38] | +1.33 [+1.03, +1.65] | +0.24 [+0.11, +0.38] | +0.26 [+0.12, +0.40] | +0.50 [+0.35, +0.66] |
| Harvard | abnormal report | no report | 6,253 | 9,887 | +0.63 [+0.38, +0.91] | +0.72 [+0.42, +1.02] | +0.72 [+0.43, +1.00] | +0.08 [−0.06, +0.22] | +0.00 [−0.15, +0.16] | +0.09 [−0.08, +0.23] |
| Temple | abnormal report | normal report | 3,429 | 2,444 | +1.83 [+0.98, +2.69] | +1.79 [+0.86, +2.69] | +2.16 [+1.28, +3.01] | −0.04 [−0.47, +0.34] | +0.37 [−0.08, +0.80] | +0.33 [−0.10, +0.68] |
| Temple | no report | normal report | 493 | 2,444 | +0.68 [−1.20, +2.34] | +1.31 [−0.48, +3.18] | +0.20 [−1.56, +2.05] | +0.63 [−0.17, +1.61] | −1.11 [−2.14, −0.01] | −0.48 [−1.37, +0.59] |
| Temple | abnormal report | no report | 3,429 | 493 | +2.01 [+0.41, +3.52] | +1.23 [−0.61, +2.79] | +1.79 [+0.11, +3.24] | −0.78 [−1.73, +0.14] | +0.56 [−0.38, +1.46] | −0.22 [−1.31, +0.71] |

### Table 8.10. Population part per held-out set

P4FH minus P4FR in years, Harvard except for the MAE rows: the paired MAE difference, Eq. (7.2), Eq. (4.2)
and Eq. (8.3).

| Quantity | Against | Validation fold | Test split | Both |
|---|---|---:|---:|---:|
| MAE, all recordings | both sources | +0.03 [−0.04, +0.10] | +0.13 [+0.04, +0.21] | +0.06 [+0.00, +0.12] |
| MAE, healthy-like | both sources | −0.03 [−0.13, +0.07] | −0.02 [−0.16, +0.13] | −0.02 [−0.11, +0.07] |
| MAE, outside | both sources | +0.07 [−0.03, +0.17] | +0.21 [+0.10, +0.32] | +0.11 [+0.03, +0.19] |
| dementia | any other patient | +0.00 [−0.32, +0.34] | +0.05 [−0.47, +0.56] | +0.05 [−0.22, +0.31] |
| dementia | healthy curve (4.2) | +0.25 [−0.36, +0.91] | +0.28 [−0.61, +1.12] | +0.29 [−0.18, +0.81] |
| stroke | any other patient | +0.15 [−0.15, +0.46] | +0.21 [−0.17, +0.60] | +0.17 [−0.05, +0.39] |
| stroke | healthy curve (4.2) | +0.51 [+0.03, +1.01] | +0.49 [−0.24, +1.21] | +0.53 [+0.12, +0.90] |
| all outside the reference | healthy curve (4.2) | +0.41 [+0.10, +0.74] | +0.34 [−0.15, +0.85] | +0.40 [+0.15, +0.66] |
| abnormal report | normal report (8.3) | +0.13 [−0.11, +0.37] | +0.35 [+0.01, +0.68] | +0.22 [+0.04, +0.40] |
| no report | normal report (8.3) | +0.19 [+0.01, +0.37] | +0.35 [+0.08, +0.61] | +0.26 [+0.12, +0.40] |
| abnormal report | no report (8.3) | −0.03 [−0.23, +0.16] | +0.07 [−0.18, +0.33] | +0.00 [−0.15, +0.16] |

- Dementia: neither part moves it. Against other patients of the same age and sex the gap is +1.97, +1.92
  and +1.97 years for models that trained on 3,555, 1,246 and no recordings with dementia (Table 8.7). The
  population part is +0.05 [−0.22, +0.31]. Below 70 it is +0.37 [−0.08, +0.85], from 70 on −0.12
  [−0.43, +0.19] (Table 8.8).
- Stroke: two thirds of the gain of Section 7.4 come from the smaller training set. Against other patients
  the gap is +1.52, +1.84 and +2.01 years; the amount part is +0.32 [+0.11, +0.53] and the population part
  +0.17 [−0.05, +0.39], which is 0.04 of the healthy spread [0.01, 0.07]. The population part sits below 70
  (+0.32 [+0.01, +0.63]) and is absent from 70 on (−0.03 [−0.37, +0.28]). Within Temple no part differs
  from 0 (226 recordings).
- Abnormal against normal reports: both parts widen the gap within Harvard, the amount more (+0.40
  [+0.22, +0.58]) than the population (+0.22 [+0.04, +0.40]). Within Temple the population part is +0.37
  [−0.08, +0.80] and the amount part −0.04 (Table 8.9).
- The population part is not about abnormal recordings. Recordings without a report move against normal
  reports as much as abnormal reports do (+0.26 against +0.22), and abnormal reports do not move against
  recordings without a report (+0.00 [−0.15, +0.16]). What P4FH changes within Harvard is the place of the
  recordings with a normal report, a quarter of a year below all others.
- The two held-out sets agree. Every population part of Table 8.10 has the same sign on both, except the
  contrast of abnormal reports against no report, which is near 0 on both (−0.03 and +0.07). The contrasts
  against other patients have intervals that include 0 on each set.

### 8.6 Age range and level

### Table 8.11. Slope and spread of the gap among the healthy reference

Validation fold and test split together; columns as Table 7.9.

| Source | Model | Reference recordings | Slope (7.3) | Mean gap | Spread of the gap | MAE |
|---|---|---:|---:|---:|---:|---:|
| Harvard | P4F | 903 | −0.139 | +0.40 | 7.69 | 5.43 |
| Harvard | P4FR | 903 | −0.148 | −0.17 | 8.26 | 6.02 |
| Harvard | P4FH | 903 | −0.162 | −0.19 | 8.04 | 5.88 |
| Temple | P4F | 2,116 | −0.208 | +0.02 | 8.79 | 6.31 |
| Temple | P4FR | 2,116 | −0.224 | −1.00 | 9.04 | 6.67 |
| Temple | P4FH | 2,116 | −0.220 | +0.33 | 9.15 | 6.65 |

### Table 8.12. Mean gap per epoch on the validation fold

Mean $g_r^m$ in years over the adult recordings of the validation fold (12,963 of Harvard, 6,108 of Temple)
at the joint epochs (`healthy_trained_control_tables.py::level_table`). P4F saved its predictions at the
selected epoch only.

| Epoch | Harvard, P4F | Harvard, P4FR | Harvard, P4FH | Temple, P4F | Temple, P4FR | Temple, P4FH |
|---|---:|---:|---:|---:|---:|---:|
| 9 | – | +0.30 | −0.18 | – | +0.36 | +1.19 |
| 10 | – | +0.24 | −1.97 | – | −0.16 | −1.31 |
| 11 | – | −0.78 | −0.78 | – | −0.66 | −0.13 |
| 12 | – | −0.14 | +0.07 | – | −0.35 | +1.29 |
| 13 | – | −0.51 | −0.34 | – | −0.55 | +0.54 |
| 14 | – | −0.48 | −0.69 | – | −0.87 | +0.11 |
| 15 | −0.15 | −0.60 | −0.77 | +0.08 | −0.88 | +0.21 |
| 16 | – | −0.56 | −0.46 | – | −0.84 | +0.43 |

- Pull towards the middle: the slope of Eq. (7.3) within Harvard is −0.139 (P4F), −0.148 (P4FR) and −0.162
  (P4FH), so both parts add to it (Table 8.11). Among Harvard's healthy-like recordings of 80 or older the
  mean gap is −8.2, −9.0 and −9.3 years (`bands_pooled.csv`). Within Temple the slope changes with the
  amount only (−0.208, −0.224, −0.220).
- Level: at the selected epochs P4FH predicts Temple recordings 1.4 years older than P4FR (mean gap +0.52
  against −0.89 years over both held-out sets; `decomposition_mae_pooled.csv`), normal and abnormal reports
  alike, and Harvard recordings 0.3 years older. Table 8.12 shows why this is not read as an effect of the
  population: the level of one run moves by up to 2.5 years from one epoch to the next, and P4F and P4FR,
  which train on the same mix of people, differ by 1.0 years within Temple. At the last three epochs P4FH
  is 1.0 to 1.3 years above P4FR within Temple and within 0.2 years of it within Harvard. The gaps against
  the healthy curve and the matched contrasts do not depend on the level.

### 8.7 Reading

- The loss of accuracy of P4FH is the price of fewer training recordings (0.47 of 0.53 years). Whom the
  model trains on changes the error by 0.06 years, and by nothing on healthy-like recordings.
- Dementia does not depend on the training population. Three models that trained on all, on a third and on
  none of the recordings with dementia show the same gap of about +2 years against other patients of the
  same age. The calendar-age model does not learn the dementia gap away by seeing patients with their
  calendar age, and leaving them out does not enlarge it. The idea of Section 1 does not hold for dementia.
- Stroke depends on it a little. The gap rises with every step that removes stroke recordings from training
  (6,163, 2,165, none: +1.52, +1.84, +2.01 years), which is the direction of Section 1. The step that
  belongs to the population alone is +0.17 years [−0.05, +0.39]. It sits in the patients below 70
  (+0.32 [+0.01, +0.63]) and is of the size of the rerun noise (up to 0.18 years per age group).
- The general shift of Section 7.3 is an effect of the population, but not of the kind the run was built
  for: abnormal-report recordings do not move against the no-report recordings P4FH trained on. It is a
  shift of a quarter of a year between recordings with a normal report and all others.
- A model with less training shows larger gaps. The amount part widens the gap of abnormal against normal
  reports within Harvard by +0.40 years and that of stroke by +0.32. Divided by the healthy spread of each
  model the abnormal-report gap is 0.22 (P4F), 0.25 (P4FR) and 0.30 (P4FH), so part of the rise in years is
  the larger error of the smaller models.
- Within Harvard, where the groups are large enough to tell, every effect of the population is about half
  a year or less (the largest is +0.56 years, Table 8.5) and below 0.1 of the healthy spread. The dementia
  gap of +2 years is 0.3 of the spread in all three models.

### 8.8 Decision

The control confirms the decision of Section 7.7: `P4FH_LN_L1` is not adopted and no further fold is
started. Training on healthy-like recordings is not a way to a larger dementia gap: who is in the training
set does not move it, and it moves no Harvard group by more than about half a year. Cost of the control:
6.4 h on the local GPU.

Open for a decision, none started:

- The stricter variant with normal reports only (11,252 training recordings). After the control there is
  less reason for it: it would lose more accuracy through its size, and the population part for dementia is
  0.
- The steps left open in `docs/healthy_scale_followup.md`: a diagnosis score next to the age gap, and the
  check against dementia severity on the AHEPA cohort. The check was run on 15 Dec
  (`docs/ahepa_severity_check.md`, inference only): on AHEPA the healthy-trained model does not change the
  Alzheimer's gap against the clinic's controls either (−0.3 years [−2.0, +1.4] against its control), the
  gap does not follow the MMSE score inside the patients, and the cohort is too small to rule a relation
  out. The diagnosis score was tried there on 16 Dec (Section 4 of that document): the pathology head of
  the status-cascade models separates the patients from the controls better than the age gap, and its
  dementia output accounts for the whole gap difference.

### Table 8.13. Files

The control set, the three comparisons and their split:

```bash
python scripts/healthy_trained_control.py --fold 0 \
  --cv-split /data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/cv_split.json \
  --out /data/runs/heedb/healthy_trained/control/train_control_fold0_seed0.npz
NAME=P4FR_LN_L1 FILTER=/data/runs/heedb/healthy_trained/control/train_control_fold0_seed0.npz ALLOW='[]' \
  REF=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 scripts/mil_runs/run_local_p4_healthy.sh
H=/data/runs/heedb/healthy_trained; P=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1; D=docs/data/healthy_trained
python scripts/healthy_trained_tables.py --pool --out $D/vs_control \
  --run P4FH_LN_L1=$H/P4FH_LN_L1/cv/fold_0 --reference P4FR_LN_L1=$H/P4FR_LN_L1/cv/fold_0
python scripts/healthy_trained_tables.py --pool --out $D/control_vs_all \
  --run P4FR_LN_L1=$H/P4FR_LN_L1/cv/fold_0 --reference P4F_LN_L1=$P
python scripts/healthy_trained_control_tables.py --out $D/control \
  --healthy P4FH_LN_L1=$H/P4FH_LN_L1/cv/fold_0 --control P4FR_LN_L1=$H/P4FR_LN_L1/cv/fold_0 \
  --reference P4F_LN_L1=$P --total $D --population $D/vs_control --amount $D/control_vs_all
```

Files in `docs/data/healthy_trained/`; `<set>` is `val`, `test` or `pooled`. Aggregates only, with cells
under 10 recordings or 10 people left out. The counts of Table 8.1 are written next to the control set,
outside git (`train_control_fold0_seed0_population.csv`).

| File | Content | Table |
|---|---|---|
| `vs_control/`, `control_vs_all/` | the files of Table 7.11 for P4FH against P4FR and for P4FR against P4F | – |
| `control/epochs.csv` | MAE per epoch of the three runs | 8.3 |
| `control/decomposition_mae_<set>.csv` | MAE of the three models and the parts of Eq. (8.2) per subset | 8.4, 8.10 |
| `control/decomposition_groups_<set>.csv` | Eq. (4.1) of the three models and the parts of Eq. (4.2) per group | 8.5, 8.10 |
| `control/decomposition_report_status_<set>.csv` | the same by report status and diagnosis | 8.6 |
| `control/decomposition_contrasts_<set>.csv` | matched contrasts of the three models, the parts of Eq. (7.2), Eq. (7.1) between P4FH and P4FR | 8.7, 8.10 |
| `control/age_contrasts_<set>.csv` | dementia and stroke against other patients below 70 and from 70 on | 8.8 |
| `control/status_contrasts_<set>.csv` | Eq. (8.3) | 8.9, 8.10 |
| `control/slopes_<set>.csv`, `control/bands_<set>.csv` | Eq. (7.3), spread and MAE among the reference; mean gap per age band | 8.11 |
| `control/levels.csv` | mean gap per source and epoch on the validation fold | 8.12 |
