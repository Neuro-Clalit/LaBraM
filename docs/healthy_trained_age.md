# Brain age trained on healthy-like recordings only

Branch `healthy-trained-age`, 15 Dec 2026. The code and the run definition were written without data or
GPU; Section 6 lists the checks on the real cohort that preceded the run, and Section 7 the fold-0 run.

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
bootstrap resamples of people; small cells are suppressed.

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

## 7. Fold-0 run

### Table 7.1. Run

| | |
|---|---|
| Job | `P4FH_LN_L1`, fold 0, commit `23e8dae` |
| Where | local GPU (A10G), unit `labram-p4fh-ln-l1-f0`, started 14 Dec 2026 23:00 UTC |
| Folder | `/data/runs/heedb/healthy_trained/P4FH_LN_L1/cv/fold_0` |
| Updates | 3,649 per window epoch, against 9,554 for `P4F_LN_L1` |
| Reference | `P4F_LN_L1` fold 0, `/data/runs/heedb/feature_candidates/runs/P4F_LN_L1` (test MAE 5.867 years) |

The run is in training; the result will be written here when the report of Section 4 is out.
