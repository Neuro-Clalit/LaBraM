# Brain age trained on healthy-like recordings only

Branch `healthy-trained-age`, 15 Dec 2026. The code and the run definition were written without data or
GPU; Section 6 lists the checks on the real cohort that preceded the run. Fold 0 was trained on 14 and
15 Dec; Section 7 has the result.

Result of fold 0 (one run; 26,681 held-out adult recordings, compared with `P4F_LN_L1` of the same fold):

- Age error: the healthy-trained model is 0.53 years worse (MAE 6.76 against 6.23 years,
  [+0.47, +0.58]), on every subset, including recordings with a normal report and no diagnosis (+0.37).
- Dementia: no change. Against other patients of the same age and sex its gap is +1.97 years for both
  models (difference −0.01 [−0.28, +0.27]). Against healthy people it is +2.02 and +2.48 years (difference
  +0.46 [−0.12, +1.02]), less than the +0.60 by which headache patients move.
- Stroke: a small gain of +0.49 years [+0.24, +0.72] against other patients, 0.06 of the healthy spread,
  the same on the validation fold and on the test split; not seen within Temple, where the interval is wide.
- A shift that is not specific: within Harvard every recording without a normal report moves up by 0.6 to
  0.8 years against the healthy reference, including the recordings without a report that the model
  trained on.
- Decision: not adopted, no further folds (Section 7.7).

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
                       min    sum
family  subset                   
harvard healthy-like   696   7334
        outside       1242  12967
temple  healthy-like   138   2609
        outside        284   3771

P4FH pulls ages further towards the middle of the range (Table 7.9: the slope of Eq. (7.3) is −0.162
against −0.139 within Harvard), and its gaps are more negative from 70 years on (Table 7.10: −9.3 against −8.2 years at 80 or
older within Harvard, −13.6 against −11.3 among Temple's healthy-like recordings). The kept training set
covers these ages (Table 2.2), so the pull does not come from missing old people; a less accurate model
pulls more. It is the reason why the gap of dementia as predicted falls from −2.29 to −2.99 years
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
  and of the updates). The loss of accuracy fits the smaller amount; without a control on a random 38 % of
  all recordings the run cannot say how much of any difference comes from the population.

### 7.7 Decision

`P4FH_LN_L1` is not adopted, and folds 1 to 4 are not started. Leaving the patients out of training does
not create a dementia gap beyond the one the all-recordings model already has. This is the same outcome as
for the status cascade, the healthy anchor and the read-outs of `docs/healthy_scale_followup.md`.

Open for a decision, none started:

- A control run on a random 38 % of all training recordings (about 6.5 h on the local GPU). It would say
  whether the stroke gain and the general shift come from the population or from the smaller training set.
- The stricter variant with normal reports only: 11,252 training recordings, of which 2,788 are Harvard's.
  It would lose more accuracy, and nothing in this run suggests that dementia would move.
- The steps left open in `docs/healthy_scale_followup.md`: a diagnosis score next to the age gap, and the
  check against dementia severity on the AHEPA cohort.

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
