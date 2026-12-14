# Healthy-anchored brain age (HABA)

Branch `healthy-anchored-age`, 13 Dec 2026. The fold-0 run `P4FA_LN_L1` finished on 13 Dec (Table 3.2).
Result (Section 6): the method as run does not do what was asked. The healthy-scale age $B$ gives dementia
an adjusted gap of +1.9 years on test, but that is not larger than what the plain model `P4F_LN_L1` gives for
the same recordings (difference +0.8 years [−0.4, +1.9]), on the validation fold it is smaller, and the
contrast groups rise by the same amount. $B$ is 1.4 years less accurate than the plain model on healthy
recordings, and the calendar-age prediction is 0.5 years worse. The run is not continued on other folds.
Sections 1 to 5 give the method, the experiment, the planned evaluation and the checks before the run.

Follow-up of 13 Dec 2026, `docs/healthy_scale_followup.md`: measured on the out-of-fold recordings of all
five fold models and against patients of the same age, the plain model does give dementia and stroke a
positive gap (+1.39 and +1.56 years against headache or sleep patients within Harvard); label inputs set to
"healthy" and an age scale fitted on healthy recordings only, both tested as read-outs of the plain
model's stored features, do not raise it. On 14 Dec the same document adds two further checks without
training (its Sections 5 to 7): an age axis fitted on the change within a person separates dementia less
than the plain model, the predicted age of people with dementia does not rise faster within a person, and
stricter definitions of the dementia group (Alzheimer's code, anti-dementia drug) give the same gap as the
label. A training run for a larger gap is not recommended.

## 1. Aim

Every age model of this project is trained to predict the calendar age of every recording, patients
included. A patient with dementia who is 70 years old is then a training example of "this is what 70
looks like", so the model is pushed to give that EEG the age 70, and the brain-age gap of patients is
trained towards zero. What remains of the gap is what the model fails to fit.

Healthy-anchored brain age (short name **HABA**) changes which recordings define the age scale:

* the age scale is fitted on the **healthy reference** only (recordings with a normal report and no
  diagnosis);
* every other recording still trains the encoder and still gets an accurate calendar-age prediction, but
  through a separate correction term that the healthy scale does not see;
* at evaluation the status "normal, no diagnosis" is injected for every recording. The output is then the
  age on the healthy scale, and its difference from the calendar age is the brain-age gap. For a pathology
  that looks like ageing in the EEG (dementia, stroke) the expected gap is positive.

In code it is one option of the cascade head of `docs/status_cascade.md`:
`model.multitask_head.anchor=true` (`labram/layers/mlp_head.py::CascadeMultiTaskHead`). The job is
`P4FA_LN_L1` in `scripts/mil_runs/submit_grid.sh`.

## 2. Method

### 2.1 The healthy reference

Each recording $i$ has a report status $u_i$ (1 = abnormal, 0 = normal, unknown without a report) and 17
diagnosis-group labels $q_{ik}$ (1, 0 or unknown), the targets of `multitask_targets_v2.npz`. The gate
class $r_i$ = "outside the healthy reference" is

$$r_i = \begin{cases}
1 & u_i = 1 \ \text{or}\ q_{ik} = 1 \text{ for some group } k \\
0 & u_i = 0 \ \text{and no}\ q_{ik} = 1 \\
\text{unknown} & \text{otherwise (no report and no positive group).}
\end{cases} \tag{2.1}$$

An unknown diagnosis group does not count as positive, the rule `scripts/age_by_pathology.py` already
uses for "healthy". `dataset_maker/make_multitask_targets.py --reference-class` appends $r$ to the target
file as the class `reference/outside` (`reference_class`), which gives `multitask_targets_v3.npz` with
$C = 19$ classes. Table 2.1 counts the three values in the cohort and Table 2.2 in the parts of fold 0.

### Table 2.1. Recordings by reference class, cohort `tuh_heedb_v1`

Number of recordings; "reference" is $r = 0$, "outside" $r = 1$ (Eq. (2.1)).

| source | reference | outside | unknown | all |
|---|---:|---:|---:|---:|
| Harvard | 3,149 | 47,222 | 21,434 | 71,805 |
| Temple | 10,580 | 18,274 | 2,458 | 31,312 |
| all | 13,729 | 65,496 | 23,892 | 103,117 |

### Table 2.2. Recordings by reference class in fold 0

Training part = folds 1–4, validation = fold 0, test = the held-out test split, as for every P4 run.

| part | source | reference | outside | unknown | all |
|---|---|---:|---:|---:|---:|
| training | Harvard | 2,246 | 33,831 | 15,427 | 51,504 |
| training | Temple | 8,464 | 14,501 | 1,965 | 24,930 |
| validation | Harvard | 569 | 8,515 | 3,879 | 12,963 |
| validation | Temple | 1,975 | 3,640 | 493 | 6,108 |
| test | Harvard | 334 | 4,876 | 2,128 | 7,338 |
| test | Temple | 141 | 133 | 0 | 274 |

The reference is 14 % of the training recordings (10,710 of 76,434) and 79 % of it is from Temple.
Table 2.3 gives its age distribution: every 10-year band has at least 266 Harvard and 1,174 Temple
training recordings.

### Table 2.3. Reference recordings of the fold-0 training part by age band

| source | 18–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70+ |
|---|---:|---:|---:|---:|---:|---:|
| Harvard | 703 | 343 | 266 | 305 | 293 | 336 |
| Temple | 1,478 | 1,218 | 1,595 | 1,723 | 1,276 | 1,174 |

### 2.2 The head

The head reads the feature $z \in \mathbb{R}^{264}$ (class token joined with the projected window
features; one window in the window phase, the attention-pooled recording in the bag phase) and has the
layers of the cascade head. The status head is unchanged, now with $C = 19$ outputs:

$$\ell = W_2\,\mathrm{GELU}(W_1 z + b_1) + b_2 \in \mathbb{R}^{C}, \qquad p = \sigma(\ell). \tag{2.2}$$

The two terms of the cascade head's age output get separate roles. The linear layer is the **brain age on
the healthy scale**,

$$b(z) = w^\top z + c, \tag{2.3}$$

and the status term is the **correction** from that scale to the calendar age,

$$d(z, s) = v^\top \mathrm{GELU}\!\big(U\,[\,z;\ E \tilde s + e_0\,] + u_0\big) + v_0, \tag{2.4}$$

with 64 hidden units, $E \in \mathbb{R}^{16 \times C}$, and $v$, $v_0$ zero at the start. $s$ is the status
vector of the cascade head (the predicted probabilities $\mathrm{sg}(p)$, or the known labels for half of
the training samples, teacher forcing 0.5), and $\tilde s$ is $s$ with the gate entry set to zero, so the
correction depends on the status and the diagnosis groups but not on the gate. The age output, in z-scored
units, is

$$\hat y = b(z) + g \cdot d(z, s), \tag{2.5}$$

where the gate $g \in [0, 1]$ says how far the recording is outside the reference:

$$g_i = \begin{cases}
r_i & \text{training, } r_i \text{ known} \\
\text{a draw from } \mathrm{Bernoulli}(p_{i,\mathrm{gate}}) & \text{training, } r_i \text{ unknown} \\
p_{i,\mathrm{gate}} & \text{evaluation} \\
\text{the gate entry of the injected status} & \text{under an intervention.}
\end{cases} \tag{2.6}$$

$p_{i,\mathrm{gate}}$ is the predicted probability of the class `reference/outside`. $g$ never carries a
gradient (`CascadeMultiTaskHead.gate`).

### 2.3 The loss

With the z-scored target $y_i = (a_i - \mu)/\sigma$ ($a_i$ = calendar age in years; $\mu = 53.54$,
$\sigma = 19.26$ y on fold 0) and the Huber loss $\rho$ of every P4 run ($\delta = 1$), the age term of a
sample is $\rho(\hat y_i - y_i)$ as before. What changes is where its gradient goes. The head computes

$$\hat y = \mathrm{sg}(b) + (1 - g)\,\big(b - \mathrm{sg}(b)\big) + g\,d, \tag{2.7}$$

which has the value of Eq. (2.5), passes the gradient to $b$ (and through $b$ to the feature) with weight
$1 - g$, and to $d$ with weight $g$ ($\mathrm{sg}$ = stop-gradient). For the three kinds of recording this
is

$$\mathcal{L}^{\mathrm{age}}_i = \begin{cases}
\rho\big(b(z_i) - y_i\big) & r_i = 0 \\
\rho\big(\mathrm{sg}(b(z_i)) + d(z_i, s_i) - y_i\big) & r_i = 1 \\
(1 - p)\,\rho\big(b(z_i) - y_i\big) + p\,\rho\big(\mathrm{sg}(b(z_i)) + d(z_i, s_i) - y_i\big) & r_i \text{ unknown}
\end{cases} \tag{2.8}$$

with $p = p_{i,\mathrm{gate}}$; the third line holds in expectation over the draw of Eq. (2.6).
So a reference recording trains $b$ and leaves $d$ alone; a recording outside the reference cannot pull $b$
towards its calendar age, it trains $d$ on top of the value of $b$; a recording of unknown status is treated
as one or the other with the predicted probability. The encoder is trained by all of them: by the reference
through $b$, by the others through $d$, by all through the status head.

Under mixup (on, as in P4) the gate label is blended like every target, $g = \lambda r_i + (1 - \lambda) r_j$,
and Eq. (2.7) applies with that value.

The total loss is the cascade's,

$$\mathcal{L} = \mathcal{L}^{\mathrm{age}} + 0.5\,\mathcal{L}^{\mathrm{status}} + 0.5\,\mathcal{L}^{\mathrm{groups}}, \tag{2.9}$$

with the binary cross-entropy of the report status and the class-balanced cross-entropy over the classes
with a positive in the batch (`present_class_bce_with_logits`), unknown labels skipped. The gate class is
one more class of $\mathcal{L}^{\mathrm{groups}}$ (18 instead of 17). The terms P4 adds in the bag phase
(0.5 × the per-window loss, 0.01 × the attention entropy) are unchanged.

### 2.4 What the model gives at evaluation

$$\hat a_i = \mu + \sigma\,\big(b(z_i) + p_{i,\mathrm{gate}}\; d(z_i, p_i)\big) \qquad \text{calendar-age prediction} \tag{2.10}$$

$$B_i = \mu + \sigma\, b(z_i) \qquad \text{brain age on the healthy scale} \tag{2.11}$$

$$G_i = B_i - a_i \qquad \text{brain-age gap} \tag{2.12}$$

$\hat a$ uses no label; it is the output that validation, model selection and every logged MAE score.
$B$ is what the head returns with the status "normal, no diagnosis" injected (`head.intervene(0.0)`, the
scenario `normal` of `scripts/status_counterfactual.py`).

### 2.5 What is not in this run

Two further steps were proposed with the method and are left out, so that this run tests the gradient
routing alone:

* constraints on the gap among reference recordings (zero mean per source, no correlation with age);
* a one-sided term for diagnoses that are listed in advance as age-associated (calendar age as a lower
  bound of the brain age for dementia and stroke). It encodes the expected result in the loss, so it needs
  a decision before it is used.

## 3. Experiment

One run on fold 0, on the split of the best model's fold, as every first experiment. Table 3.1 lists the
runs it is compared with; each differs from the next in one respect.

### Table 3.1. Runs compared

| run | head | targets | what it adds |
|---|---|---|---|
| `P4F_LN_L1` | linear | none | the reference: P4 + window features, test MAE 5.867 y on fold 0 |
| `P4FCT_LN_L1` | cascade, teacher forcing 0.5 | `multitask_targets_v2.npz` | status + 17 groups feed the age head (finished 13 Dec: test MAE 5.87 years, `docs/status_cascade.md` Section 6) |
| `P4FA_LN_L1` | the same + `anchor=true` | `multitask_targets_v3.npz` | the gate class and the gradient routing of Eq. (2.7) |

The composed configuration of `P4FA_LN_L1` differs from that of `P4FCT_LN_L1` in two fields,
`model.multitask_head.anchor` and `data.multitask_targets` (checked with the configuration dump used for
the cascade runs). No layer is added: the anchored head has the parameters of the cascade head with one
more class.

```bash
# the targets (once; local cohort, linked into the compact view, copied to the cohort's S3 folder)
python -m dataset_maker.make_multitask_targets /data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1 \
    --reference-class multitask_targets_v2.npz --name multitask_targets_v3.npz
# the run
ONLY=P4FA_LN_L1 FOLD=0 SPOT=false WORKERS=24 INSTANCE=ml.g5.8xlarge scripts/mil_runs/submit_grid.sh
# when it has finished: fetch the fold folder and run the evaluation of Section 4
JOB=<job> NAME=P4FA_LN_L1 TARGETS=multitask_targets_v3.npz \
    REF=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 scripts/mil_runs/run_local_p4_status.sh
```

### Table 3.2. The run

| run | where | job | started (UTC) | code |
|---|---|---|---|---|
| `P4FA_LN_L1` fold 0 | SageMaker, `ml.g5.8xlarge`, on demand, 24 workers | `labram-mil-p4fa-ln-l1-f0-fold-0-2026-12-12-22-05-09-804` | 12 Dec 22:05 | `10868e5` |

`ml.g5.8xlarge` because the account allows one `ml.g5.4xlarge` training instance and `P4FCT_LN_L1` held it;
the GPU is the same A10G. The training ended on 13 Dec 12:34 UTC after 14.3 h and the job on 13 Dec 15:25:
it stayed in the state "Uploading" for 2.8 h, as the `P4FCT_LN_L1` job did, and 17.3 h were billed. The fold
folder was fetched to `/data/runs/heedb/status_cascade/P4FA_LN_L1/cv/fold_0` and scored there (Section 4).

## 4. Evaluation

`scripts/status_counterfactual.py` scores the finished run on the validation fold and the test split. It
runs the encoder and the attention pool once per recording and then only the head, in float32, with the
status input as predicted (`factual`, Eq. (2.10)), set to "normal, no diagnosis" (`normal`, Eq. (2.11)),
and the other scenarios of `docs/status_cascade.md`, which for an anchored head set the gate to 1.

The gap of a group is compared with the healthy reference of the same age, because a regression model
predicts the young too old and the old too young in every group. With the 10-year age bands $k$ of
Table 2.3, $\mathcal{R}_k$ = the reference recordings ($r = 0$) of the split in band $k$ and
$\mathcal{S}$ = a group of recordings (a diagnosis group, or all recordings outside the reference):

$$\bar G^{\mathrm{ref}}_k = \frac{1}{|\mathcal{R}_k|} \sum_{j \in \mathcal{R}_k} G_j, \qquad
G^{\mathrm{adj}}(\mathcal{S}) = \frac{1}{|\mathcal{S}'|} \sum_{i \in \mathcal{S}'} \big(G_i - \bar G^{\mathrm{ref}}_{k(i)}\big). \tag{4.1}$$

$\mathcal{S}'$ leaves out the recordings in a band with fewer than 10 reference recordings (the share kept
is reported as `covered`). The 95 % interval resamples subjects 1,000 times, the group and the reference
together (`brain_age_gap`). The same two numbers are computed for the calendar-age prediction $\hat a$ and
for the predictions of `P4F_LN_L1` on the same recordings, so the table shows what the healthy scale
changes. Within a source selection (all, Harvard, Temple) the reference is that source's. Cells under 10
recordings or 10 subjects are not reported.

### Table 4.1. Output files of the evaluation

In `<fold folder>/status_sim/`.

| file | content |
|---|---|
| `<split>_status_simulation.parquet` | per recording: age, the prediction of every scenario (`pred_normal` = $B$, `pred_factual` = $\hat a$), predicted probabilities and labels of the 19 classes |
| `<split>_brain_age_gap.csv` | per source and group (reference / outside / unknown, reference per age band, each diagnosis group, each group per age band): n, MAE and mean gap of $B$, $\hat a$ and the reference run, and $G^{\mathrm{adj}}$ with its interval (Eq. (4.1)) |
| `<split>_status_shift.csv` | change in predicted age of each scenario against `factual`, per group |
| `<split>_vs_reference.json` | paired MAE of $\hat a$ against `P4F_LN_L1` |
| `class_metrics.csv` | ROC-AUC and PR-AUC of every class, the gate class included |

`scripts/haba_report.py --run NAME=<fold folder> --compare NAME=<fold folder>[:<simulation folder>] ...
--reference NAME=<folder> --out <dir>` joins these files of the anchored run, the cascade runs and the
reference run into the tables of Section 6 (`docs/data/healthy_anchored/`).

### 4.1 What will be read from it

1. **The main question.** $G^{\mathrm{adj}}$ of $B$ for dementia (518 test recordings) and stroke (738),
   within Harvard, where nearly all of them are. The method does what was asked if the gap is positive with
   an interval that excludes 0 and larger than the gap of `P4F_LN_L1` for the same recordings and the same
   adjustment. Epilepsy, headache and sleep disorders are the contrast: no ageing-like gap is expected.
2. **The healthy scale itself.** MAE of $B$ on the 475 reference recordings of the test split against the
   MAE of `P4F_LN_L1` on the same recordings, and the mean gap of the reference per age band. A scale that
   is much worse on the healthy than the plain model is not a usable scale.
3. **The cost in calendar-age accuracy.** Paired test MAE of $\hat a$ against `P4F_LN_L1` and
   `P4FCT_LN_L1`, with the subject-bootstrap interval. No gain is expected; the run is not a candidate for
   the best calendar-age model.
4. **The status head.** ROC-AUC of the report status against E2P (0.874 on test) and of the gate class.
5. **Rerun noise.** Two runs of the same recipe differ by up to 0.18 y per age group
   (`docs/age_gap_penalty_results.md`), so a difference between `P4FA_LN_L1` and `P4FCT_LN_L1` below that is
   not read as an effect.

### 4.2 Known risks

* Models trained on non-pathological recordings alone have given the opposite of the hoped sign. The two
  statements that follow are from the papers' PubMed records. Gemein et al. 2024
  ([doi:10.1162/imag_a_00210](https://doi.org/10.1162/imag_a_00210)) trained a network on the
  non-pathological Temple recordings and found that it under-estimated the age of the pathological
  subjects, and that the gap separated pathological from non-pathological recordings far worse than a
  direct classifier (61 % against 86 % balanced accuracy). Gemein et al. 2026
  ([doi:10.1002/trc2.70302](https://doi.org/10.1002/trc2.70302)) report that such models under-predict the
  age in mild cognitive impairment and dementia. HABA differs from those models in that the encoder is
  trained on all recordings and only the linear scale is fitted on the reference, but a negative gap for
  dementia is a possible result of this run.
* "Normal report and no coded diagnosis" is not "healthy": these are people referred for a clinical EEG.
* The reference is mostly Temple, the dementia and stroke recordings almost all Harvard. A gap must be read
  within a source; the Harvard reference of the test split has 334 recordings, so the per-band reference
  means of Eq. (4.1) are noisy there.
* Mixup blends reference and outside recordings; the blended sample trains $b$ with weight $1 - g$, so the
  separation of the two roles is exact only without it.
* Nothing constrains $b$ on recordings outside the reference except what it learned on the reference
  (Section 2.5).

## 5. Checks before the run

* Unit tests of the head (`tests/test_status_cascade.py`, 24 tests with those of the cascade): the output is
  $b + g\,d$; the gradient of the age output reaches the linear layer with weight $1 - g$ and the correction
  with weight $g$ (for $g$ = 0, 1 and 0.25); unknown gates are drawn at the predicted rate in training and
  are the probability at evaluation; `intervene(0.0)` returns $b$; the gate class is found by name; the
  target file gets the class of Eq. (2.1); the gate class is scored as `reference_outside_*` and stays out
  of `pathology_macro_*`; Eq. (4.1) recovers a planted gap of 4 years under a planted age bias.
* The P4 schedule end to end on synthetic data with the anchored head, and the simulation on its
  checkpoint: `pred_normal` equals the linear layer on the pooled feature.
* A run on the cohort with 60 subjects per fold and one epoch per phase (window, attention-only, joint),
  next to the running local training: all three phases train, validation and test report
  `reference_outside_*`, and the simulation on the 7,612 test recordings gives `pred_label` = `pred_normal`
  for every reference recording, and a gap table with 55 to 119 reference recordings per age band. The
  numbers of that model mean nothing (MAE about 15 y).
* The full test suite on CPU: 1,546 passed, 7 skipped.
* The SageMaker dry run, and the configuration difference of Table 3.1.
* The submitted job in its first minutes: target normalisation 53.54 / 19.26 y and 9,554 steps per window
  epoch as the cascade runs, 0.37 s per step.

## 6. Results of the fold-0 run (13 Dec 2026)

The run is scored at its epoch with the lowest validation MAE, the last one (16), on the validation fold
(19,071 recordings) and the held-out test split (7,612 recordings of 6,135 people). The simulation's
calendar-age MAE on test (6.376 years) equals the one the training loop logged. Intervals are 95 % intervals
from 1,000 bootstrap resamples of people. `scripts/haba_report.py` writes the tables into
`docs/data/healthy_anchored/`: `gap_<split>.csv` (Tables 6.1, 6.3, 6.5), `gap_diff_<split>.csv` (Table 6.2),
`reference_scale.csv` (Table 6.4), `paired_mae.csv` (Table 6.6), `epochs.csv` (Table 6.7) and `class_auc.csv`
(Table 6.8); `scripts/haba_figures.py` draws Figures 6.1 and 6.2 from them
(`docs/figures/healthy_anchored/`). The cascade run `P4FCT_LN_L1` was re-tabled with the same gap table (`--report-only` into
`<fold folder>/status_sim_gap/`), so the three models are compared on the same recordings. One fold and one
run per model: differences below the rerun noise of 0.18 years per age group are not read (Section 4.1).

### 6.1 The main question: the gap under the healthy status

The comparison of two predictions on the same recordings uses the difference of their adjusted gaps. Eq.
(4.1) is linear in the prediction, so for predictions $A$ and $C$ and a group $\mathcal{S}$

$$\Delta G^{\mathrm{adj}}_{A,C}(\mathcal{S}) = G^{\mathrm{adj}}_A(\mathcal{S}) - G^{\mathrm{adj}}_C(\mathcal{S})
= \frac{1}{|\mathcal{S}'|} \sum_{i \in \mathcal{S}'} \Big( (A_i - C_i) - \overline{(A - C)}^{\,\mathrm{ref}}_{k(i)} \Big), \tag{6.1}$$

in years, where the bar is the mean of $A - C$ over the reference recordings of age band $k$
(`gap_differences`). Its interval resamples people, group and reference together. It is much narrower than
the interval of either gap, because the noise of the small Harvard reference (334 test recordings) is
common to both predictions.

The result has three parts (Figure 6.1).

1. **Dementia.** On test the healthy-scale age $B$ gives dementia an adjusted gap of +1.92 years
   [+0.30, +3.62] within Harvard (Table 6.1). The plain model gives the same recordings +1.16
   [−0.27, +2.50], and the difference of Eq. (6.1) is +0.76 [−0.38, +1.94], which includes 0 (Table 6.2,
   Figure 6.1(b)). On
   the validation fold, with twice as many dementia recordings, the gap of $B$ is +1.21 [−0.28, +2.58]
   against +1.67 [+0.33, +2.97] for the plain model: the difference is −0.45 [−1.39, +0.53], and $B$ is
   0.72 years [0.04, 1.42] below the run's own calendar-age prediction (Tables 6.2, 6.3). The two sets do
   not agree in sign, so no gain for dementia is shown.
2. **No specificity.** On test every group outside the reference rises by about the same amount under
   $B$: epilepsy +0.77, headache +0.68, sleep disorders +0.80, all recordings outside the reference +0.78
   [+0.20, +1.40], and recordings with no report and no diagnosis +0.90 [+0.34, +1.51] (Table 6.2,
   Figure 6.1(b)). The
   contrast groups were expected not to move. On the validation fold none of these differences excludes 0.
   What $B$ changes is the level of everyone outside the reference, not the place of dementia among them.
3. **Stroke.** The gap of $B$ is +2.93 [+1.49, +4.24] on test and +2.25 [+1.05, +3.39] on validation,
   above the plain model by +1.33 [+0.41, +2.23] and +0.60 [−0.10, +1.34]. Most of this is not the
   healthy scale: the run's calendar-age prediction $\hat a$ already has +2.33 and +2.39, which is above
   the plain model by +0.73 [+0.13, +1.36] and +0.74 [+0.20, +1.32], and the difference between $B$ and
   $\hat a$ includes 0 on both sets. The `normal` scenario of the cascade run, which has no anchor, is
   above the plain model by +0.64 [+0.08, +1.21] on test and +0.36 [−0.09, +0.77] on validation. So the
   larger stroke gap comes with the diagnosis head, with or without the anchor.

The raw gap of $B$, before the adjustment of Eq. (4.1), is negative for both groups: −4.8 years for dementia
and −2.0 for stroke on test (Table 6.1). $B$ alone does not show an older brain in dementia. The positive
numbers come from the comparison with healthy recordings of the same age, and that comparison gives a
positive gap for the plain model as well.

#### Figure 6.1. Adjusted gap under the healthy status and its change against the plain model

Harvard recordings, eight of the groups of Tables 6.1 to 6.3; points are means in years, bars the 95 %
intervals over people. (a) $G^{\mathrm{adj}}$ of Eq. (4.1) on the test split for the plain model and for the
healthy-scale age $B$, against the 334 Harvard reference recordings of the same age band. (b) The paired
difference of Eq. (6.1), $B$ minus the plain model, on the test split (filled) and the validation fold
(open).

![Figure 6.1](figures/healthy_anchored/fig_6_1_gap.png)

#### Table 6.1. Adjusted gap within Harvard, test split

Recordings of the Harvard test split with the diagnosis, and the two groups outside the reference. `raw gap
of B` = mean of $B$ minus age, Eq. (2.12). The other columns are $G^{\mathrm{adj}}$ of Eq. (4.1) in years
with its interval, against the 334 Harvard reference recordings of the same age band: for the plain model,
for the anchored run's calendar-age prediction $\hat a$ (Eq. (2.10)) and healthy-scale age $B$ (Eq. (2.11)),
and for the `normal` scenario of the cascade run. All age bands have a reference (`covered` = 1).

| group | n | mean age | raw gap of $B$ | `P4F_LN_L1` | $\hat a$ | $B$ | `P4FCT_LN_L1` `normal` |
|---|---:|---:|---:|---|---|---|---|
| dementia | 517 | 72.3 | −4.78 | +1.16 [−0.27, +2.50] | +1.55 [+0.10, +2.95] | +1.92 [+0.30, +3.62] | +1.54 [+0.00, +2.92] |
| stroke | 737 | 65.2 | −2.04 | +1.59 [+0.46, +2.68] | +2.33 [+1.06, +3.41] | +2.93 [+1.49, +4.24] | +2.23 [+1.04, +3.36] |
| epilepsy | 2,355 | 49.8 | +0.19 | +0.93 [+0.02, +1.76] | +1.44 [+0.51, +2.34] | +1.70 [+0.68, +2.69] | +1.23 [+0.31, +2.09] |
| headache disorders | 1,781 | 53.9 | −0.68 | +1.00 [+0.07, +1.93] | +1.47 [+0.48, +2.43] | +1.68 [+0.64, +2.76] | +1.30 [+0.42, +2.18] |
| sleep disorders | 1,405 | 58.0 | −1.38 | +1.18 [+0.20, +2.15] | +1.62 [+0.65, +2.60] | +1.98 [+0.92, +3.10] | +1.44 [+0.44, +2.37] |
| depression | 1,348 | 55.6 | −0.47 | +1.45 [+0.47, +2.34] | +1.90 [+0.85, +2.87] | +2.27 [+1.16, +3.34] | +1.72 [+0.76, +2.66] |
| clinical seizure | 2,364 | 49.8 | +0.20 | +0.96 [+0.06, +1.79] | +1.47 [+0.54, +2.37] | +1.72 [+0.69, +2.71] | +1.24 [+0.33, +2.09] |
| electrographic seizure | 495 | 53.9 | +0.29 | +1.70 [+0.50, +2.91] | +2.36 [+1.15, +3.53] | +2.71 [+1.43, +4.02] | +1.82 [+0.60, +2.98] |
| movement and cerebellar disorders | 1,023 | 59.0 | −1.22 | +1.44 [+0.39, +2.50] | +2.26 [+1.16, +3.40] | +2.32 [+1.19, +3.51] | +1.83 [+0.75, +2.88] |
| intracranial and spinal tumours | 414 | 57.1 | −0.57 | +1.39 [+0.02, +2.51] | +2.04 [+0.62, +3.31] | +2.47 [+0.94, +3.81] | +1.92 [+0.57, +3.06] |
| other | 350 | 55.0 | −1.11 | +0.59 [−0.71, +1.83] | +1.10 [−0.35, +2.39] | +1.74 [+0.30, +3.06] | +1.11 [−0.19, +2.26] |
| multiple sclerosis | 99 | 55.9 | +0.75 | +3.30 [+1.11, +5.47] | +3.50 [+1.31, +5.54] | +3.56 [+0.86, +5.93] | +3.37 [+1.17, +5.26] |
| all outside the reference | 4,876 | 54.5 | −0.86 | +0.92 [+0.03, +1.73] | +1.37 [+0.46, +2.21] | +1.70 [+0.71, +2.65] | +1.13 [+0.26, +1.96] |
| no report, no diagnosis | 2,128 | 54.2 | −1.13 | +0.43 [−0.49, +1.28] | +0.91 [−0.02, +1.74] | +1.32 [+0.30, +2.30] | +0.61 [−0.31, +1.47] |

#### Table 6.2. Change of the adjusted gap between two predictions, Harvard

Eq. (6.1) in years with its interval: the healthy-scale age $B$ against the plain model, and against the
run's own calendar-age prediction $\hat a$, on the test split and the validation fold.

| group | n test | $B$ − `P4F_LN_L1`, test | $B$ − $\hat a$, test | n val | $B$ − `P4F_LN_L1`, val | $B$ − $\hat a$, val |
|---|---:|---|---|---:|---|---|
| dementia | 517 | +0.76 [−0.38, +1.94] | +0.37 [−0.60, +1.31] | 978 | −0.45 [−1.39, +0.53] | −0.72 [−1.42, −0.04] |
| stroke | 737 | +1.33 [+0.41, +2.23] | +0.60 [−0.11, +1.37] | 1,359 | +0.60 [−0.10, +1.34] | −0.14 [−0.67, +0.40] |
| epilepsy | 2,355 | +0.77 [+0.23, +1.36] | +0.27 [−0.20, +0.74] | 4,093 | +0.33 [−0.13, +0.81] | −0.02 [−0.35, +0.35] |
| headache disorders | 1,781 | +0.68 [+0.08, +1.37] | +0.21 [−0.29, +0.69] | 3,162 | +0.24 [−0.30, +0.76] | −0.01 [−0.38, +0.37] |
| sleep disorders | 1,405 | +0.80 [+0.11, +1.56] | +0.36 [−0.17, +0.93] | 2,671 | +0.23 [−0.33, +0.79] | −0.03 [−0.42, +0.41] |
| depression | 1,348 | +0.82 [+0.16, +1.52] | +0.37 [−0.15, +0.94] | 2,304 | +0.43 [−0.08, +0.97] | +0.19 [−0.19, +0.63] |
| all outside the reference | 4,876 | +0.78 [+0.20, +1.40] | +0.33 [−0.13, +0.83] | 8,515 | +0.32 [−0.17, +0.80] | +0.05 [−0.28, +0.41] |
| no report, no diagnosis | 2,128 | +0.90 [+0.34, +1.51] | +0.41 [−0.07, +0.90] | 3,879 | +0.35 [−0.17, +0.86] | +0.22 [−0.13, +0.62] |

#### Table 6.3. Adjusted gap within Harvard, validation fold

As Table 6.1, on the validation fold (569 Harvard reference recordings).

| group | n | mean age | raw gap of $B$ | `P4F_LN_L1` | $\hat a$ | $B$ | `P4FCT_LN_L1` `normal` |
|---|---:|---:|---:|---|---|---|---|
| dementia | 978 | 72.4 | −5.57 | +1.67 [+0.33, +2.97] | +1.93 [+0.53, +3.22] | +1.21 [−0.28, +2.58] | +1.73 [+0.33, +3.05] |
| stroke | 1,359 | 64.8 | −2.32 | +1.66 [+0.62, +2.68] | +2.39 [+1.26, +3.46] | +2.25 [+1.05, +3.39] | +2.02 [+0.92, +3.05] |
| epilepsy | 4,093 | 50.2 | −0.38 | +0.23 [−0.46, +0.86] | +0.58 [−0.15, +1.26] | +0.56 [−0.27, +1.31] | +0.51 [−0.20, +1.15] |
| headache disorders | 3,162 | 54.0 | −1.06 | +0.40 [−0.35, +1.07] | +0.65 [−0.13, +1.39] | +0.64 [−0.18, +1.41] | +0.60 [−0.12, +1.28] |
| sleep disorders | 2,671 | 57.7 | −1.89 | +0.45 [−0.33, +1.21] | +0.71 [−0.17, +1.58] | +0.68 [−0.25, +1.53] | +0.63 [−0.18, +1.39] |
| depression | 2,304 | 55.7 | −0.81 | +0.90 [+0.13, +1.63] | +1.15 [+0.32, +1.98] | +1.34 [+0.42, +2.20] | +1.09 [+0.28, +1.84] |
| all outside the reference | 8,515 | 54.4 | −1.27 | +0.42 [−0.30, +1.09] | +0.68 [−0.05, +1.38] | +0.73 [−0.07, +1.48] | +0.59 [−0.12, +1.24] |
| no report, no diagnosis | 3,879 | 53.9 | −0.98 | +0.66 [−0.10, +1.37] | +0.80 [+0.00, +1.57] | +1.01 [+0.16, +1.79] | +0.73 [−0.05, +1.44] |

### 6.2 The healthy scale on healthy recordings

$B$ is a worse age estimate than the plain model on the recordings it was fitted for. On the 475 reference
recordings of the test split its MAE is 6.53 years against 5.15, a difference of +1.38 [+1.01, +1.76]; on
the 2,544 of the validation fold +0.90 [+0.65, +1.19] (Table 6.4). Section 4.1 named this as the condition
for a usable scale, and it is not met.

The reason is visible per age band (Table 6.5, Figure 6.2(a)). $B$ compresses the age range more than the plain model:
healthy people of 70 and over are predicted 9.0 years too young on test and 9.7 on validation, against 4.9
and 7.6. The linear layer behind $B$ sees only the reference recordings, 10,710 of 76,434 in training, of
which 1,510 are 70 or older (Table 2.3). For a group with a mean age of 72 this decides the raw gap.

#### Table 6.4. Age MAE on the reference recordings

MAE in years on the healthy reference recordings of each split and source, and the paired difference of the
absolute errors to the plain model with its interval.

| split | source | n | `P4F_LN_L1` | `P4FCT_LN_L1` | $\hat a$ | $B$ | $\hat a$ − `P4F_LN_L1` | $B$ − `P4F_LN_L1` |
|---|---|---:|---:|---:|---:|---:|---|---|
| test | all | 475 | 5.15 | 5.15 | 5.75 | 6.53 | +0.59 [+0.31, +0.87] | +1.38 [+1.01, +1.76] |
| test | Harvard | 334 | 5.41 | 5.50 | 6.04 | 6.94 | +0.63 [+0.29, +1.00] | +1.53 [+1.03, +2.05] |
| test | Temple | 141 | 4.54 | 4.30 | 5.05 | 5.57 | +0.52 [+0.03, +1.02] | +1.04 [+0.48, +1.60] |
| val | all | 2,544 | 6.22 | 6.14 | 6.71 | 7.12 | +0.50 [+0.27, +0.71] | +0.90 [+0.65, +1.19] |
| val | Harvard | 569 | 5.44 | 5.46 | 6.04 | 6.85 | +0.60 [+0.32, +0.89] | +1.42 [+1.00, +1.83] |
| val | Temple | 1,975 | 6.44 | 6.34 | 6.91 | 7.20 | +0.47 [+0.18, +0.75] | +0.76 [+0.45, +1.07] |

#### Table 6.5. Mean gap of the reference recordings per age band

Mean of prediction minus age in years over the reference recordings of both sources: $\bar G^{\mathrm{ref}}_k$
of Eq. (4.1) for $B$, and the same mean for the other two predictions.

| split | age band | n | `P4F_LN_L1` | $\hat a$ | $B$ |
|---|---|---:|---:|---:|---:|
| test | 18–29 | 119 | +3.21 | +3.87 | +3.75 |
| test | 30–39 | 95 | +1.48 | +1.47 | +1.16 |
| test | 40–49 | 55 | −1.15 | −0.52 | −0.08 |
| test | 50–59 | 75 | +0.68 | −0.29 | −0.91 |
| test | 60–69 | 65 | −2.18 | −3.48 | −4.15 |
| test | 70+ | 66 | −4.92 | −5.69 | −9.02 |
| val | 18–29 | 579 | +3.76 | +4.77 | +5.37 |
| val | 30–39 | 365 | +2.12 | +2.79 | +2.88 |
| val | 40–49 | 384 | +1.40 | +1.10 | +0.79 |
| val | 50–59 | 514 | +1.07 | +0.18 | +0.09 |
| val | 60–69 | 385 | −3.35 | −3.35 | −4.26 |
| val | 70+ | 317 | −7.56 | −8.75 | −9.66 |

#### Figure 6.2. The healthy scale per age band, and the calendar-age error per epoch

(a) Mean of prediction minus age in years over the reference recordings of the test split per 10-year age
band (475 recordings, 55 to 119 per band; the test rows of Table 6.5), for the plain model, the anchored
run's calendar-age prediction $\hat a$ and its healthy-scale age $B$. (b) Recording MAE in years on the
validation fold after each epoch, as logged, for the plain model, the cascade run and the anchored run
(Table 6.7; the plain model's log has no entry for epoch 3).

![Figure 6.2](figures/healthy_anchored/fig_6_2_scale.png)

### 6.3 Calendar-age accuracy

The calendar-age prediction of the anchored run is 0.51 years worse than the plain model on test
[+0.42, +0.60] and 0.51 worse than the cascade run [+0.43, +0.59], in every subset (Table 6.6). The run
fits the training recordings worse too: 4.90 years on the fixed training sample at the last epoch, against
4.07 for the cascade run and 3.58 for the plain model (Table 6.7, Figure 6.2(b)). So this is under-fitting,
not memorising. With the anchor, recordings outside the reference train the calendar age only through the
correction branch, whose last layer starts at zero, and the run is behind from the first epoch on. The
last epoch improves the validation MAE by 0.006 years at the end of the cosine schedule. A longer schedule
might close part of the difference; that was not tested.

#### Table 6.6. Paired calendar-age MAE

MAE in years of each model on the same recordings, and the difference of the absolute errors, `P4FA_LN_L1`
minus the other model, with its interval (Eq. (3.2) of `docs/status_cascade.md`).

| split | subset | n | `P4F_LN_L1` | `P4FCT_LN_L1` | `P4FA_LN_L1` | Δ to `P4F_LN_L1` | Δ to `P4FCT_LN_L1` |
|---|---|---:|---:|---:|---:|---|---|
| test | all | 7,612 | 5.87 | 5.87 | 6.38 | +0.51 [+0.42, +0.60] | +0.51 [+0.43, +0.59] |
| test | Harvard | 7,338 | 5.86 | 5.86 | 6.36 | +0.50 [+0.40, +0.59] | +0.50 [+0.42, +0.58] |
| test | Temple | 274 | 6.03 | 6.03 | 6.89 | +0.86 [+0.41, +1.34] | +0.86 [+0.49, +1.26] |
| test | normal report | 1,667 | 5.51 | 5.50 | 6.02 | +0.51 [+0.35, +0.67] | +0.52 [+0.37, +0.67] |
| test | abnormal report | 2,378 | 6.52 | 6.50 | 7.01 | +0.49 [+0.33, +0.67] | +0.51 [+0.35, +0.68] |
| test | no report | 3,567 | 5.60 | 5.62 | 6.12 | +0.52 [+0.39, +0.66] | +0.51 [+0.39, +0.63] |
| val | all | 19,071 | 6.38 | 6.35 | 6.87 | +0.49 [+0.41, +0.57] | +0.52 [+0.45, +0.60] |
| val | Harvard | 12,963 | 5.90 | 5.89 | 6.41 | +0.50 [+0.43, +0.57] | +0.52 [+0.46, +0.57] |
| val | Temple | 6,108 | 7.39 | 7.32 | 7.85 | +0.47 [+0.26, +0.67] | +0.53 [+0.35, +0.72] |
| val | normal report | 4,927 | 5.81 | 5.80 | 6.34 | +0.52 [+0.39, +0.66] | +0.53 [+0.41, +0.65] |
| val | abnormal report | 7,320 | 7.20 | 7.15 | 7.68 | +0.48 [+0.33, +0.64] | +0.53 [+0.40, +0.66] |
| val | no report | 6,824 | 5.91 | 5.88 | 6.39 | +0.48 [+0.38, +0.58] | +0.51 [+0.40, +0.60] |

#### Table 6.7. Age MAE per epoch

Recording MAE in years as logged, validation fold / test split, and the MAE on the fixed sample of training
recordings scored like the validation fold (every fourth epoch and the last).

| epoch | phase | `P4F_LN_L1` val / test | `P4FCT_LN_L1` val / test | `P4FA_LN_L1` val / test | `P4F_LN_L1` train | `P4FCT_LN_L1` train | `P4FA_LN_L1` train |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | window | 9.02 / 8.94 | 9.04 / 9.06 | 9.53 / 9.53 | – | – | – |
| 4 | window | 8.04 / 7.86 | 7.93 / 7.78 | 8.79 / 8.75 | – | – | – |
| 7 | window | 7.76 / 7.66 | 7.34 / 7.18 | 8.17 / 8.02 | 5.93 | 5.60 | 6.87 |
| 8 | attention only | 6.83 / 6.50 | 6.72 / 6.41 | 7.67 / 7.41 | – | – | – |
| 11 | joint | 6.51 / 5.98 | 6.52 / 6.03 | 7.13 / 6.64 | 4.05 | 4.56 | 5.70 |
| 15 | joint | 6.38 / 5.87 | 6.35 / 5.88 | 6.88 / 6.39 | 3.59 | 4.08 | 4.92 |
| 16 | joint | 6.38 / 5.87 | 6.35 / 5.87 | 6.87 / 6.38 | 3.58 | 4.07 | 4.90 |

### 6.4 Status head and gate

The anchor does not change the status head: report-status ROC-AUC 0.883 on test against 0.886 for the
cascade run and 0.875 for E2P (Table 6.8). The gate class, outside the reference against inside, has a
ROC-AUC of 0.822 on test, 0.763 within Harvard. Within Harvard the gate is therefore a weak separator, and
at evaluation $\hat a$ mixes the two branches for most recordings. The correction branch uses a diagnosis
as the cascade's age head does (`docs/status_cascade.md`, Section 6.3): with the known labels as input the
prediction for dementia rises by 2.7 years and that for multiple sclerosis falls by 2.3.

#### Table 6.8. ROC-AUC of the report status and the gate class

`known` = recordings with a known label for the class, `positive` = abnormal report, or outside the
reference. E2P and the cascade run have no gate class.

| split | source | class | known | positive | E2P | `P4FCT_LN_L1` | `P4FA_LN_L1` |
|---|---|---|---:|---:|---:|---:|---:|
| test | all | report status abnormal | 4,045 | 2,378 | 0.875 | 0.886 | 0.883 |
| test | all | gate (outside the reference) | 5,484 | 5,009 | – | – | 0.822 |
| test | Harvard | report status abnormal | 3,771 | 2,253 | 0.873 | 0.882 | 0.879 |
| test | Harvard | gate (outside the reference) | 5,210 | 4,876 | – | – | 0.763 |
| test | Temple | report status abnormal | 274 | 125 | 0.886 | 0.924 | 0.927 |
| test | Temple | gate (outside the reference) | 274 | 133 | – | – | 0.888 |
| val | all | report status abnormal | 12,247 | 7,320 | 0.840 | 0.842 | 0.840 |
| val | all | gate (outside the reference) | 14,699 | 12,155 | – | – | 0.810 |
| val | Harvard | report status abnormal | 6,632 | 4,000 | 0.876 | 0.884 | 0.884 |
| val | Harvard | gate (outside the reference) | 9,084 | 8,515 | – | – | 0.759 |
| val | Temple | report status abnormal | 5,615 | 3,320 | 0.811 | 0.796 | 0.794 |
| val | Temple | gate (outside the reference) | 5,615 | 3,640 | – | – | 0.766 |

### 6.5 Reading

Three things explain the result. They are readings of the tables, not tested separately.

* The encoder is shared and is trained on every recording for the calendar age. $B$ is a linear read-out of
  the same features, fitted on a seventh of the recordings. Nothing in this run tells it what a
  pathological recording would look like on a healthy scale, so it extrapolates as the plain model does,
  with more noise and more compression at the old end.
* The adjustment against healthy recordings of the same age (Eq. (4.1)) is what produces a positive gap for
  dementia and stroke, and it does so for the plain model: +1.2 and +1.6 years on test, +1.7 and +1.7 on
  validation (Tables 6.1, 6.3). The reports' estimates with the ensembles and more recordings are of the
  same sign and larger (dementia about +2.9, stroke about +2.5 years).
* Within one test split the Harvard reference is small (334 recordings, 54 of them 70 or older), so the
  absolute gaps have intervals 2 to 3 years wide. Only the paired differences of Eq. (6.1) are precise
  enough to compare models.

### 6.6 Decision

- **Main question (Section 4.1, point 1): not met.** The gap of $B$ for dementia is positive on test but
  not larger than the plain model's on the same recordings, smaller on validation, and not specific.
- **Healthy scale (point 2): not met.** $B$ is 0.9 to 1.4 years worse than the plain model on healthy
  recordings.
- **Cost (point 3):** 0.5 years of calendar-age MAE.
- **Status head (point 4):** unchanged.
- `P4FA_LN_L1` is not run on folds 1–4. The setting stays in the code, off by default.
- The two steps left out of this run (Section 2.5) are not started. The constraints among reference
  recordings would act on the compression of $B$ (Section 6.2), not on the missing specificity. The
  one-sided term for dementia and stroke would produce the positive gap by construction, so its result
  could not be read as a finding.
- For a brain-age gap that is positive in dementia and stroke, the working definition remains the plain
  calendar-age model with the gap taken against healthy recordings of the same age: Eq. (4.1) here, the
  reference-fitted correction of the reports on the ensembles.
