# Brain age trained on healthy-like recordings only

Branch `healthy-trained-age`, 15 Dec 2026. Code and the run definition only: the run has not been trained,
so this page has no results.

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

Size: in the whole cohort 13,729 recordings are healthy reference and 23,892 have no report and no
diagnosis, of 103,117; the headache-only recordings come on top. The training split of fold 0 will hold
about a third of P4F's 76,434 recordings. The exact number is in the run's log ("Train filter ... kept").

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
- Age range. Healthy-like recordings are younger than the patients, with few above 80. If the run pulls old
  people further towards the middle of the age range, the raw gap of old groups goes down, as it did for the
  healthy-scale output of the anchored run. `bands_<split>.csv` shows this; Eq. (4.1) corrects for it at
  the ages the reference covers.
- Source. The healthy reference is 79 % Temple, and recordings without a report are mostly Harvard's. The
  tables are per source for this reason.
- Recordings without a report are not all healthy: on the five-fold measurement they lie 0.90 years above
  the reference at the same age. They are in the training set at the user's choice; a run with `allow` and
  the unknown recordings removed would be the stricter variant.
- Earlier evidence against a large effect: a linear read-out fitted on reference recordings only, on the
  all-recordings model's features, did not raise the dementia / stroke contrast. That test kept the
  encoder; this run retrains it.
