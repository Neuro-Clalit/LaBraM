# Healthy-anchored brain age (HABA)

Branch `healthy-anchored-age`, 12 Dec 2026. The fold-0 run `P4FA_LN_L1` was submitted on 12 Dec 2026
(Table 3.2) and has not finished, so this page has no results: it gives the method, the experiment, the
evaluation that will be run on it and the checks done before the run.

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

`ml.g5.8xlarge` because the account allows one `ml.g5.4xlarge` training instance and `P4FCT_LN_L1` holds it;
the GPU is the same A10G. Expected length about 17 h, as the P4F folds.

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
