# Status cascade: a pathology head that feeds the age head

Branch `status-cascade-head`, 13 Dec 2026. The code was checked on the cohort (Section 5) and both fold-0 runs
finished on 13 Dec. Result (Section 6): both runs have the age error of the reference `P4F_LN_L1` (test MAE
5.86 and 5.87 years against 5.87) and a status head at least as good as E2P's, so the decision rule of
Section 4 is met without a gain in age error. The simulation shows that the age head uses the status as
information about the patient's age (the run with teacher forcing predicts 3.3 years older when told
"dementia"), which is the opposite of the discount Section 3 expected, so the `normal` scenario is not an
estimate of the brain age without the pathology. Folds 1–4 are not started.

## 1. Model

The run is P4 with the handcrafted window features (`P4F_LN_L1` of `scripts/mil_runs/submit_grid.sh`:
8 window epochs, 1 attention-only epoch, 8 joint bag epochs; `docs/window_features.md`) with one change,
the head. P4F predicts the age from the pooled recording feature $z \in \mathbb{R}^{264}$ (class token,
200 values, joined with the projected window features, 64 values) with one linear layer. The cascade head
(`labram/layers/mlp_head.py::CascadeMultiTaskHead`, `model.multitask_head.cascade=true`) has two parts.

The status head predicts $C = 18$ classes, the report status (abnormal = 1) and the 17 diagnosis groups of
`multitask_targets_v2.npz`:

$$\ell = W_2\,\mathrm{GELU}(W_1 z + b_1) + b_2 \in \mathbb{R}^{C}, \qquad p = \sigma(\ell). \tag{1.1}$$

The age head reads the feature and the status vector $s$:

$$\hat y = w^\top z + b \;+\; v^\top \mathrm{GELU}\!\big(U\,[\,z;\ E s + c\,] + d\big) + g, \tag{1.2}$$

with $E \in \mathbb{R}^{16 \times C}$ and 64 hidden units. $v$ and $g$ start at zero, so at the first step the
age output is P4F's linear head $w^\top z + b$. The second term is everything the status adds, and it depends
on the recording through $z$, so the effect of the status can differ between recordings.

What $s$ is:

$$s = \begin{cases} \mathrm{sg}(p) & \text{evaluation, and training without teacher forcing} \\
m \odot a + (1-m) \odot \mathrm{sg}(p) & \text{training with teacher forcing} \\
s^{\ast} & \text{simulation (Section 3)} \end{cases} \tag{1.3}$$

$\mathrm{sg}$ is stop-gradient (`detach_status=true`): the age loss does not change the status head, so $p$
stays a probability. $a$ is the known label vector; $m_k = 1$ for a recording drawn with probability
`teacher_forcing` when label $k$ is known, else 0.

## 2. Loss and training

The loss is the multi-task loss already used by E2P (`MultiTaskAgeCriterion`), at window level in the window
epochs and at recording level in the bag epochs:

$$L = L_\text{age}(\hat y, y) + 0.5\,\mathrm{BCE}(\ell_1, a_1) + 0.5\,\overline{\mathrm{BCE}}_\text{groups}(\ell_{2:C}, a_{2:C}). \tag{2.1}$$

Unknown labels are skipped. The group term averages over the groups that have a positive in the batch
(`loss.pathology_reduction=present`). The best epoch is selected on the validation age MAE, as in P4F.
Bag evaluation now also reports the status and group ROC-AUC per recording (`abnormal_*`, `pathology_*`).

### Table 2.1. Jobs

Both jobs are `P4F_LN_L1` on fold 0 plus the options of `CASC` in `submit_grid.sh`. With the window
features the head is built for the class token and then widened to $z$ (`CascadeMultiTaskHead.widened`),
as the linear head is.

| Job | Status input of the age head in training | Extra option |
|---|---|---|
| `P4FC_LN_L1` | predicted probabilities | none |
| `P4FCT_LN_L1` | known labels for half the recordings, predicted for the rest | `model.multitask_head.teacher_forcing=0.5` |

`P4FC_LN_L1` is the design as specified. In it the status vector is a function of the same feature $z$ the age
head already reads, so it carries no information the age head could not get from $z$; how much the trained
head relies on it is not determined by the task. In `P4FCT_LN_L1` the known label carries information that $z$
does not (the status head's ROC-AUC was 0.87 on Harvard in E2P), so the age head has a reason to use it,
and a hard 0 or 1 in the simulation is a value it was trained on.

## 3. Simulation

`scripts/status_counterfactual.py` keeps each recording's pooled feature $z$ fixed and evaluates Eq. (1.2)
with $s$ replaced (`head.intervene(...)`):

### Table 3.1. Scenarios

| Scenario | Status vector $s^{\ast}$ |
|---|---|
| `factual` | predicted $p$ (the model as scored) |
| `label` | known labels, predicted where unknown |
| `normal` | all zeros |
| `abnormal` | status 1, groups as predicted |
| `<group>` | status 1, that group 1, other groups 0 |

The reported quantity per recording $r$ and scenario $c$ is the shift

$$\Delta_r^{c} = \hat y_r(s^{c}) - \hat y_r(p_r), \tag{3.1}$$

and per group of recordings its mean with a 95 % bootstrap interval over subjects, next to the usual gap
$\hat y_r - y_r$. Groups: report status, status by age band, each diagnosis group, each per source dataset.
Cells under 10 recordings or 10 subjects are suppressed. Every scenario, `factual` included, is computed in
32-bit floats from the pooled feature: the model runs in mixed precision, where the head output has a step
of about 0.02 years, the size of a small shift.

Reading $\Delta^\text{normal}$ for abnormal recordings: the age loss fits the chronological age, so a head
that knows a recording is abnormal can discount the part of an "old-looking" EEG it attributes to the
pathology. Telling it the recording is normal removes that discount. A positive mean
$\Delta^\text{normal}$ in abnormal recordings is the size of that discount in years. This was the expectation
before the runs. The trained heads do the opposite (Section 6.3): $\Delta^\text{normal}$ is negative in
abnormal recordings, because the head uses a diagnosis as information about the patient's age.

Limits. The shift measures how the trained age head uses its status input. The feature $z$ is not changed,
so this is not the EEG the patient would have without the pathology. A shift near zero in `P4FC_LN_L1` can
mean either no status effect or that the head read the status from $z$ directly; `P4FCT_LN_L1` and the
`label` scenario separate the two.

The script also writes the two comparisons the decision of Section 4 needs. The first is the age error
against the reference model, the `P4F_LN_L1` model of the same fold, on the $n$ recordings both scored
(`paired_mae`):

$$\Delta_\text{MAE} = \frac{1}{n}\sum_{r}\Big(\lvert \hat y_r(p_r) - y_r\rvert - \lvert \hat y_r^\text{ref} - y_r\rvert\Big),
\qquad \hat y_r^\text{ref} = \sum_{k} \alpha_{rk}\,\hat y_{rk}^\text{ref}, \tag{3.2}$$

in years, with a 95 % interval from 1,000 bootstrap resamples of subjects. $\hat y_r^\text{ref}$ is rebuilt
from the reference run's saved attention weights $\alpha_{rk}$ and window predictions $\hat y_{rk}^\text{ref}$
at its best validation epoch (`reference_predictions`; for a linear head this is the run's recording
prediction). The second is the status head as a classifier. For class $k$, over the recordings of a split
and source dataset whose label $a_{rk}$ is known (`class_metrics`, the code of
`scripts/multitask_per_class_table.py`):

$$\mathrm{AUC}_k = \Pr\big(p_{ik} > p_{jk} \,\big|\, a_{ik} = 1,\ a_{jk} = 0\big) + \tfrac12 \Pr\big(p_{ik} = p_{jk} \,\big|\, a_{ik} = 1,\ a_{jk} = 0\big),
\tag{3.3}$$

$$\Delta\mathrm{AUC}_k = \mathrm{AUC}_k - \mathrm{AUC}_k^\text{E2P}. \tag{3.4}$$

$\mathrm{AUC}_k^\text{E2P}$ is E2P's value in `docs/data/e2p_per_class.csv` (`--class-reference`). The test split
is the same 7,612 recordings for E2P and for every fold model, so Eq. (3.4) compares like with like on test;
the validation rows do not (E2P's validation split against fold 0). E2P's probability of a recording is the
mean of its window probabilities; the cascade's comes from the pooled recording feature. A class with one
label value in a cell, or a Harvard cell under 10 positives, has no row.

### Table 3.2. Output files

Files of `scripts/status_counterfactual.py` in `<fold folder>/status_sim/`.

| File | Content |
|---|---|
| `<split>_status_simulation.parquet` | one row per recording: the age prediction of every scenario of Table 3.1 (years), the predicted probabilities, the known labels, age, subject, source |
| `<split>_status_shift.csv` | per group of recordings: mean shift of Eq. (3.1) per scenario with its interval, the gap, the MAE per scenario |
| `<split>_vs_reference.json` | Eq. (3.2) against the reference run |
| `class_metrics.csv` | Eq. (3.3) and PR-AUC per split, source dataset and class |
| `class_metrics_vs_reference.csv` | Eq. (3.4) per split, source dataset and class |

`scripts/status_cascade_report.py --run NAME=<fold folder> ... --reference NAME=<folder> --out <dir>` joins these
files of several runs into the tables of Section 6 (`docs/data/status_cascade/`).

## 4. How to run

```bash
# SageMaker, fold 0 (both jobs; about 17 h each on ml.g5.4xlarge, as P4F_LN_L1)
ONLY="P4FC_LN_L1 P4FCT_LN_L1" FOLD=0 SPOT=false scripts/mil_runs/submit_grid.sh
# or the local GPU, then the simulation and the paired age MAE against the P4F_LN_L1 fold model (REF)
REF=<P4F_LN_L1 fold-0 folder> scripts/mil_runs/run_local_p4_status.sh
NAME=P4FCT_LN_L1 REF=... scripts/mil_runs/run_local_p4_status.sh model.multitask_head.teacher_forcing=0.5
# a finished SageMaker job: fetch its fold folder, then the simulation (AWS_PROFILE=mfa)
JOB=<job name> NAME=P4FCT_LN_L1 REF=... scripts/mil_runs/run_local_p4_status.sh
# simulation of a finished run
python scripts/status_counterfactual.py --run <fold folder> --cv-fold --data-path <cohort> \
  --splits val test --out <fold folder>/status_sim --reference-run <P4F_LN_L1 fold folder> \
  --class-reference docs/data/e2p_per_class.csv
# the external test cohorts (age only; the class targets' names come from the training cohort)
EVAL_ARGS="--train-data-path /data/runs/heedb/mil_features/cohort_view_compact" \
  scripts/mil_runs/eval_p4_features.sh <fold folder> P4FC_LN_L1_f0 P4F_LN_L1_f0
```

The outputs are those of Table 3.2. The P4F_LN_L1 fold-0 folder is
`/data/runs/heedb/feature_candidates/runs/P4F_LN_L1`; its `analysis/` needs the validation and test
bag weights of its best epoch (15), both in the job's checkpoint folder in S3.

Decision after fold 0: the remaining folds are worth running if the age MAE is not worse than P4F_LN_L1's on test
(interval including 0 or below) and the status ROC-AUC is near E2P's.

## 5. Checks on the cohort and the two runs (12–13 Dec 2026)

The branch was written without access to the data. On the GPU server, before any long run:

- Tests: the whole suite passes (1,535 passed, 7 skipped).
- Recipe: the `P4F_LN_L1` job composed today from `submit_grid.sh` equals the saved configuration of the
  reference run (fold 0, 22 Nov) except container paths and loader workers. `P4FC_LN_L1` differs from it only
  in `model.head_type`, `model.multitask_head.{cascade, shared_dims, age_dims, abnormal_dims}`,
  `data.multitask_targets` and `loss.pathology_reduction`; `P4FCT_LN_L1` adds `teacher_forcing=0.5`.
- Short run: 300 subjects of the training folds, one epoch per phase (window, attention only, joint), teacher
  forcing 0.5, then the simulation. All three phases train and the bag evaluation reports the status and
  group metrics. The simulation's `factual` MAE on the 7,612 test recordings equals the MAE the training loop
  logged for the same checkpoint (14.67 years for this barely trained model), and the status ROC-AUC equals
  the logged one (0.691). The reference join of Eq. (3.2) finds all 7,612 test recordings, and the
  reference's rebuilt MAE is 5.867 years on test and 6.379 on its validation fold.
- Scoring a cascade checkpoint on an external cohort (LEMON) works with `--train-data-path`.
- One defect, fixed: the scenarios were computed in half precision, so every shift was a multiple of about
  0.02 years (8 distinct values over the test split; 2,626 after the fix).

In the SageMaker jobs the external test sets of the age configuration (LEMON, TDBRAIN) are not scored during
training: they carry no class targets and the run skips them with a warning. They are scored afterwards
(Section 4). The two runs of Table 5.1 were started after these checks.

### Table 5.1. Fold-0 runs

Both runs use commit `b9bc3fa`, fold 0 of the P4 split, and the reference `P4F_LN_L1` fold 0 (test MAE 5.867
years). Both finished on 13 Dec without a restart. The SageMaker job stayed in the state "Uploading" for
2.8 h after its training had ended, and that time is billed.

| Job | Where | Started (UTC) | Name | Finished (UTC) | Duration |
|---|---|---|---|---|---|
| `P4FC_LN_L1` | local A10G, 10 workers | 12 Dec 16:29 | unit `labram-p4fc-ln-l1-f0`, folder `/data/runs/heedb/status_cascade/P4FC_LN_L1/cv/fold_0` | 13 Dec 06:52, simulation 07:04 | 14.4 h |
| `P4FCT_LN_L1` | SageMaker `ml.g5.4xlarge`, on demand, 24 workers | 12 Dec 16:29 | `labram-mil-p4fct-ln-l1-f0-fold-0-2026-12-12-16-29-20-942`; fetched to `/data/runs/heedb/status_cascade/P4FCT_LN_L1/cv/fold_0` | training 13 Dec 07:08, job 09:58, simulation 10:09 | 14.5 h training, 17.4 h billed |

## 6. Results of the fold-0 runs (13 Dec 2026)

All numbers are of fold 0: its validation fold (19,071 recordings) and the held-out test split (7,612
recordings of 6,135 people). Each run is scored at the epoch with the lowest validation MAE, which is the
last epoch (16) for both cascade runs and epoch 15 for the reference. Intervals are 95 % intervals from 1,000
bootstrap resamples of people. The tables are written by `scripts/status_cascade_report.py` into
`docs/data/status_cascade/`: `epochs.csv` (Table 6.1), `paired_mae.csv` (Table 6.2), `status_head.csv`
(Table 6.3), `class_auc_test.csv` (Table 6.4), `shift_test.csv` and `shift_val.csv` (Tables 6.5–6.7) and
`label_gain.csv` (Table 6.8). The external cohorts were not scored.

### 6.1 Age error

Neither run differs from the reference. On test the paired difference of Eq. (3.2) is −0.00 years
[−0.07, +0.06] for `P4FC_LN_L1` and −0.00 [−0.07, +0.07] for `P4FCT_LN_L1`, and no subset of Table 6.2 has an
interval that excludes 0. The two cascade runs do not differ from each other either (+0.00 [−0.05, +0.06]).
The curves of Table 6.1 run together from the attention-only epoch on.

#### Table 6.1. Age MAE per epoch

Recording MAE in years as logged by the training loop, validation fold / test split, for selected epochs of
the P4 schedule. The three `train` columns give the MAE on the fixed sample of training recordings that is
scored like the validation fold (`train_eval`, every fourth epoch and the last). C = `P4FC_LN_L1`,
CT = `P4FCT_LN_L1`.

| epoch | phase | P4F_LN_L1 val / test | C val / test | CT val / test | P4F_LN_L1 train | C train | CT train |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | window | 9.02 / 8.94 | 9.06 / 9.06 | 9.04 / 9.06 | – | – | – |
| 4 | window | 8.04 / 7.86 | 7.97 / 7.81 | 7.93 / 7.78 | – | – | – |
| 7 | window | 7.76 / 7.66 | 7.83 / 7.73 | 7.34 / 7.18 | 5.93 | 6.04 | 5.60 |
| 8 | attention only | 6.83 / 6.50 | 6.93 / 6.58 | 6.72 / 6.41 | – | – | – |
| 11 | joint | 6.51 / 5.98 | 6.53 / 6.02 | 6.52 / 6.03 | 4.05 | 4.54 | 4.56 |
| 15 | joint | 6.38 / 5.87 | 6.34 / 5.87 | 6.35 / 5.88 | 3.59 | 3.99 | 4.08 |
| 16 | joint | 6.38 / 5.87 | 6.34 / 5.86 | 6.35 / 5.87 | 3.58 | 3.98 | 4.07 |

#### Table 6.2. Paired age MAE against the reference

MAE in years of each model on the same recordings and the difference of Eq. (3.2), cascade run minus
`P4F_LN_L1`, with its interval; a negative value favours the cascade run. The last column is the same
difference between the two cascade runs (`P4FCT_LN_L1` minus `P4FC_LN_L1`).

| split | subset | n | P4F_LN_L1 | P4FC_LN_L1 | Δ P4FC − P4F | P4FCT_LN_L1 | Δ P4FCT − P4F | Δ P4FCT − P4FC |
|---|---|---:|---:|---:|---|---:|---|---|
| test | all | 7,612 | 5.87 | 5.86 | −0.00 [−0.07, +0.06] | 5.87 | −0.00 [−0.07, +0.07] | +0.00 [−0.05, +0.06] |
| test | Harvard | 7,338 | 5.86 | 5.85 | −0.01 [−0.09, +0.05] | 5.86 | −0.00 [−0.07, +0.07] | +0.01 [−0.04, +0.06] |
| test | Temple | 274 | 6.03 | 6.19 | +0.16 [−0.20, +0.51] | 6.03 | −0.01 [−0.44, +0.39] | −0.17 [−0.46, +0.13] |
| test | normal report | 1,667 | 5.51 | 5.51 | +0.00 [−0.11, +0.12] | 5.50 | −0.01 [−0.13, +0.11] | −0.01 [−0.09, +0.07] |
| test | abnormal report | 2,378 | 6.52 | 6.53 | +0.01 [−0.13, +0.17] | 6.50 | −0.02 [−0.16, +0.13] | −0.03 [−0.14, +0.06] |
| test | no report | 3,567 | 5.60 | 5.58 | −0.02 [−0.11, +0.08] | 5.62 | +0.01 [−0.08, +0.11] | +0.03 [−0.04, +0.11] |
| val | all | 19,071 | 6.38 | 6.34 | −0.04 [−0.10, +0.02] | 6.35 | −0.03 [−0.09, +0.03] | +0.01 [−0.04, +0.06] |
| val | Harvard | 12,963 | 5.90 | 5.90 | −0.00 [−0.06, +0.05] | 5.89 | −0.01 [−0.07, +0.04] | −0.01 [−0.05, +0.03] |
| val | Temple | 6,108 | 7.39 | 7.27 | −0.11 [−0.26, +0.04] | 7.32 | −0.06 [−0.20, +0.10] | +0.05 [−0.08, +0.18] |
| val | normal report | 4,927 | 5.81 | 5.78 | −0.04 [−0.14, +0.07] | 5.80 | −0.01 [−0.12, +0.10] | +0.03 [−0.06, +0.11] |
| val | abnormal report | 7,320 | 7.20 | 7.11 | −0.09 [−0.20, +0.03] | 7.15 | −0.05 [−0.15, +0.07] | +0.04 [−0.04, +0.13] |
| val | no report | 6,824 | 5.91 | 5.92 | +0.01 [−0.06, +0.09] | 5.88 | −0.02 [−0.10, +0.06] | −0.04 [−0.11, +0.03] |

### 6.2 Status head

On the test split the status head of both runs has a higher ROC-AUC than E2P's, overall and in each source
(Table 6.3), and a higher ROC-AUC in every diagnosis group, by 0.01 to 0.07 (Table 6.4). These differences
have no interval. On the validation fold the status ROC-AUC equals E2P's overall (0.839 and 0.842 against
0.840) and is lower on Temple; that comparison is across different recordings (Section 3), so the test rows
are the ones to read. Teacher forcing does not change the status head.

#### Table 6.3. Status ROC-AUC per source

ROC-AUC of the normal / abnormal output, Eq. (3.3), on the recordings with a report verdict. `known` = recordings
with a verdict, `abnormal` = those with an abnormal one. The E2P column is the value Eq. (3.4) subtracts.

| split | source | known | abnormal | E2P | P4FC_LN_L1 | P4FCT_LN_L1 |
|---|---|---:|---:|---:|---:|---:|
| test | all | 4,045 | 2,378 | 0.875 | 0.884 | 0.886 |
| test | Harvard | 3,771 | 2,253 | 0.873 | 0.880 | 0.882 |
| test | Temple | 274 | 125 | 0.886 | 0.923 | 0.924 |
| val | all | 12,247 | 7,320 | 0.840 | 0.839 | 0.842 |
| val | Harvard | 6,632 | 4,000 | 0.876 | 0.887 | 0.884 |
| val | Temple | 5,615 | 3,320 | 0.811 | 0.789 | 0.796 |

#### Table 6.4. ROC-AUC per class on the test split

Eq. (3.3) per class over both sources. `known` = recordings whose label for the class is known, `positive` =
those with the diagnosis. Two diagnosis groups with fewer than 20 positive test recordings are left out.

| class | known | positive | E2P | P4FC_LN_L1 | P4FCT_LN_L1 |
|---|---:|---:|---:|---:|---:|
| status abnormal | 4,045 | 2,378 | 0.875 | 0.884 | 0.886 |
| clinical seizure | 6,924 | 2,364 | 0.680 | 0.702 | 0.700 |
| electrographic seizure | 6,924 | 495 | 0.686 | 0.722 | 0.721 |
| epilepsy | 6,924 | 2,355 | 0.680 | 0.703 | 0.702 |
| stroke | 6,924 | 738 | 0.736 | 0.754 | 0.760 |
| depression | 6,924 | 1,348 | 0.617 | 0.653 | 0.643 |
| dementia | 6,924 | 518 | 0.794 | 0.834 | 0.830 |
| multiple sclerosis | 6,924 | 99 | 0.608 | 0.680 | 0.648 |
| other | 6,924 | 350 | 0.619 | 0.649 | 0.649 |
| headache disorders | 6,656 | 1,781 | 0.610 | 0.628 | 0.625 |
| sleep disorders | 6,656 | 1,405 | 0.635 | 0.656 | 0.658 |
| intracranial and spinal tumours | 6,656 | 414 | 0.776 | 0.795 | 0.793 |
| movement and cerebellar disorders | 6,656 | 1,023 | 0.646 | 0.664 | 0.667 |

### 6.3 Simulation

The shifts of Eq. (3.1) do not show the discount that Section 3 expected. They show a head that uses the
status as information about how old the patient is.

`P4FCT_LN_L1` was trained on hard status values for half of its samples, so every scenario is a value it
has seen. Told that a recording has dementia, it predicts 3.34 years older [3.06, 3.64]; stroke +1.15;
multiple sclerosis −1.26; clinical seizure −0.67 (Table 6.6, column "own group"). Over the 12 groups this
shift follows the group's mean age (Pearson correlation 0.85): a diagnosis of the old raises the predicted
age, a diagnosis of the young lowers it. Told that a recording is normal, the head predicts younger, by 0.58
years in recordings with an abnormal report and 0.33 in those with a normal one (Table 6.5). The discount
reading expected a positive shift there. The validation fold gives the same picture (dementia +3.40 for its
own scenario and +2.27 with the known labels, stroke +1.20 and +0.81).

The likely reason is the age bias. Predictions of old people are too low: the dementia group, with a mean
age of 72, has a gap of −1.4 years (Table 6.6, column "gap"). A diagnosis that mostly occurs in old people
lets the head correct part of that. The head has no reason to separate "this patient is old" from "this
brain looks older than the patient is", because its loss scores only the calendar age. For the same reason
the `normal` scenario is not an estimate of the brain age without the pathology: for dementia it lowers the
prediction by 0.74 years, away from a positive gap.

`P4FC_LN_L1` never saw hard values. Its `abnormal` scenario changes nothing (−0.01 years), so its age head
does not read the status entry. Its `normal` scenario, all inputs zero, moves the prediction by an amount
that depends on age and not on the report: +1.0 years at 18–29 and −1.5 at 70+ for normal reports, +1.1 and
−1.1 for abnormal ones (Table 6.5). The predicted group probabilities carry age information, and removing
them pulls every prediction towards the middle of the age range. The own-group scenarios of this run are
off the values it was trained on and are all slightly negative (Table 6.7); they are not read further.

With the known labels as input (scenario `label`), `P4FCT_LN_L1` has a lower age error than as scored,

$$\Delta_\text{MAE}^\text{label} = \frac{1}{n}\sum_{r}\Big(\lvert \hat y_r(s_r^\text{label}) - y_r\rvert - \lvert \hat y_r(p_r) - y_r\rvert\Big), \tag{6.1}$$

in years, where $s_r^\text{label}$ is the known labels of recording $r$ with the predicted probability where
a label is unknown (Table 3.1): −0.06 years [−0.09, −0.02] on test and −0.05 [−0.07, −0.03] on validation
(Table 6.8). This uses the report and the diagnoses at prediction time, so it is a different use of the model
and not a gain over the reference. `P4FC_LN_L1` gets slightly worse with labels (+0.03 [+0.02, +0.05]).

#### Table 6.5. Shift by report status and age band, test split

Mean shift of Eq. (3.1) in years with its interval, per scenario of Table 3.1. `abnormal` of `P4FC_LN_L1` is
between −0.04 and +0.01 in every row and has no column.

| group | n | P4FC `normal` | P4FC `label` | P4FCT `normal` | P4FCT `abnormal` | P4FCT `label` |
|---|---:|---|---|---|---:|---|
| all recordings | 7,612 | −0.27 [−0.30, −0.24] | −0.01 [−0.03, +0.01] | −0.41 [−0.43, −0.39] | +0.21 | −0.10 [−0.14, −0.06] |
| normal report | 1,667 | −0.20 [−0.25, −0.15] | +0.01 [−0.03, +0.04] | −0.33 [−0.37, −0.28] | +0.36 | −0.26 [−0.36, −0.17] |
| abnormal report | 2,378 | −0.41 [−0.46, −0.36] | +0.01 [−0.02, +0.04] | −0.58 [−0.62, −0.54] | +0.12 | −0.04 [−0.12, +0.05] |
| no report | 3,567 | −0.21 [−0.25, −0.18] | −0.03 [−0.05, −0.01] | −0.33 [−0.36, −0.30] | +0.20 | −0.06 [−0.11, −0.02] |
| normal report, 18–29 | 389 | +1.00 [+0.94, +1.05] | −0.03 [−0.09, +0.04] | +0.07 [−0.03, +0.16] | +0.05 | −0.27 [−0.51, −0.07] |
| abnormal report, 18–29 | 283 | +1.14 [+1.06, +1.23] | −0.14 [−0.23, −0.04] | +0.12 [+0.02, +0.21] | +0.02 | −0.22 [−0.38, −0.06] |
| normal report, 30–39 | 248 | +0.51 [+0.43, +0.58] | +0.09 [+0.04, +0.14] | −0.06 [−0.13, +0.02] | +0.39 | −0.12 [−0.32, +0.06] |
| abnormal report, 30–39 | 177 | +0.60 [+0.51, +0.69] | −0.02 [−0.08, +0.04] | −0.25 [−0.39, −0.13] | +0.13 | −0.12 [−0.29, +0.06] |
| normal report, 40–49 | 203 | −0.03 [−0.13, +0.06] | +0.05 [−0.01, +0.09] | −0.32 [−0.41, −0.24] | +0.52 | −0.23 [−0.45, −0.02] |
| abnormal report, 40–49 | 230 | +0.02 [−0.06, +0.09] | +0.06 [+0.02, +0.10] | −0.58 [−0.71, −0.46] | +0.22 | +0.04 [−0.18, +0.26] |
| normal report, 50–59 | 282 | −0.57 [−0.64, −0.51] | +0.01 [−0.04, +0.08] | −0.54 [−0.64, −0.44] | +0.52 | −0.27 [−0.49, −0.06] |
| abnormal report, 50–59 | 345 | −0.34 [−0.41, −0.28] | +0.02 [−0.02, +0.07] | −0.71 [−0.82, −0.60] | +0.15 | −0.04 [−0.20, +0.13] |
| normal report, 60–69 | 261 | −1.00 [−1.07, −0.94] | +0.01 [−0.07, +0.11] | −0.59 [−0.68, −0.51] | +0.49 | −0.51 [−0.74, −0.32] |
| abnormal report, 60–69 | 519 | −0.72 [−0.78, −0.66] | +0.06 [+0.01, +0.12] | −0.71 [−0.79, −0.63] | +0.13 | −0.10 [−0.31, +0.12] |
| normal report, 70+ | 284 | −1.46 [−1.55, −1.39] | −0.04 [−0.17, +0.08] | −0.65 [−0.78, −0.54] | +0.34 | −0.15 [−0.42, +0.16] |
| abnormal report, 70+ | 822 | −1.11 [−1.16, −1.05] | +0.02 [−0.06, +0.10] | −0.75 [−0.82, −0.68] | +0.09 | +0.06 [−0.09, +0.23] |

#### Table 6.6. Shift per diagnosis group, `P4FCT_LN_L1`, test split

Recordings with the diagnosis, both sources (nearly all dementia and stroke recordings are Harvard's). `gap` = mean of prediction minus age as scored, in years; the other columns are the mean shift
of Eq. (3.1) with its interval: `normal`, `label` (the known labels) and the group's own scenario of
Table 3.1. Rows are ordered by the last column. Every row has at least 73 people.

| diagnosis group | n | mean age | gap | `normal` | `label` | own group |
|---|---:|---:|---:|---|---|---|
| dementia | 518 | 72.3 | −1.43 | −0.74 [−0.84, −0.65] | +2.05 [+1.72, +2.35] | +3.34 [+3.06, +3.64] |
| stroke | 738 | 65.1 | −0.07 | −0.60 [−0.68, −0.54] | +0.51 [+0.29, +0.73] | +1.15 [+1.02, +1.28] |
| sleep disorders | 1,405 | 58.0 | −0.10 | −0.46 [−0.51, −0.42] | +0.20 [+0.08, +0.32] | +0.65 [+0.58, +0.73] |
| intracranial and spinal tumours | 414 | 57.1 | +0.54 | −0.44 [−0.52, −0.37] | −0.19 [−0.37, +0.01] | +0.38 [+0.29, +0.46] |
| movement and cerebellar disorders | 1,023 | 59.0 | +0.28 | −0.54 [−0.60, −0.48] | −0.03 [−0.20, +0.13] | +0.36 [+0.32, +0.42] |
| electrographic seizure | 495 | 53.9 | +1.16 | −0.66 [−0.77, −0.54] | +0.02 [−0.15, +0.18] | +0.32 [+0.26, +0.37] |
| epilepsy | 2,355 | 49.8 | +0.73 | −0.30 [−0.34, −0.26] | −0.69 [−0.78, −0.60] | +0.02 [−0.01, +0.04] |
| headache disorders | 1,781 | 53.9 | +0.40 | −0.43 [−0.47, −0.38] | −0.21 [−0.32, −0.08] | +0.01 [−0.02, +0.05] |
| depression | 1,348 | 55.6 | +0.57 | −0.48 [−0.53, −0.43] | −0.26 [−0.41, −0.09] | −0.28 [−0.34, −0.22] |
| other | 350 | 55.0 | +0.13 | −0.43 [−0.54, −0.32] | −0.36 [−0.68, −0.02] | −0.54 [−0.69, −0.39] |
| clinical seizure | 2,364 | 49.8 | +0.74 | −0.30 [−0.34, −0.26] | −0.69 [−0.78, −0.60] | −0.67 [−0.71, −0.62] |
| multiple sclerosis | 99 | 55.9 | +1.97 | −0.46 [−0.62, −0.29] | −1.72 [−2.22, −1.16] | −1.26 [−1.65, −0.87] |

#### Table 6.7. Shift per diagnosis group, `P4FC_LN_L1`, test split

Columns and row order as Table 6.6.

| diagnosis group | n | mean age | gap | `normal` | `label` | own group |
|---|---:|---:|---:|---|---|---|
| dementia | 518 | 72.3 | −1.44 | −1.16 [−1.23, −1.09] | +0.93 [+0.83, +1.04] | −0.15 [−0.18, −0.12] |
| stroke | 738 | 65.1 | −0.26 | −0.76 [−0.84, −0.69] | +0.44 [+0.36, +0.53] | −0.35 [−0.40, −0.31] |
| sleep disorders | 1,405 | 58.0 | −0.15 | −0.55 [−0.61, −0.49] | +0.18 [+0.13, +0.24] | −0.48 [−0.53, −0.44] |
| intracranial and spinal tumours | 414 | 57.1 | +0.39 | −0.46 [−0.56, −0.35] | +0.07 [−0.01, +0.14] | −0.42 [−0.51, −0.34] |
| movement and cerebellar disorders | 1,023 | 59.0 | +0.17 | −0.57 [−0.65, −0.49] | +0.29 [+0.22, +0.36] | −0.46 [−0.52, −0.40] |
| electrographic seizure | 495 | 53.9 | +1.16 | −0.30 [−0.40, −0.21] | +0.11 [+0.04, +0.18] | −0.12 [−0.17, −0.08] |
| epilepsy | 2,355 | 49.8 | +0.69 | −0.14 [−0.20, −0.09] | +0.13 [+0.10, +0.17] | −0.10 [−0.15, −0.06] |
| headache disorders | 1,781 | 53.9 | +0.33 | −0.32 [−0.38, −0.27] | +0.11 [+0.07, +0.16] | −0.32 [−0.36, −0.27] |
| depression | 1,348 | 55.6 | +0.61 | −0.42 [−0.49, −0.36] | +0.31 [+0.25, +0.38] | −0.17 [−0.20, −0.14] |
| other | 350 | 55.0 | +0.03 | −0.43 [−0.58, −0.26] | +0.44 [+0.27, +0.63] | −0.24 [−0.32, −0.17] |
| clinical seizure | 2,364 | 49.8 | +0.72 | −0.14 [−0.20, −0.09] | +0.13 [+0.10, +0.17] | −0.12 [−0.16, −0.07] |
| multiple sclerosis | 99 | 55.9 | +1.77 | −0.45 [−0.67, −0.25] | +0.35 [+0.05, +0.71] | −0.39 [−0.56, −0.22] |

#### Table 6.8. Age MAE with the known labels as input

MAE in years as scored (`factual`) and with the known labels as the status input (`label`), and the
difference of Eq. (6.1) with its interval; negative = the labels help. Diagnosis rows are the recordings
with that diagnosis.

| split | subset | n | P4FC factual | P4FC `label` | Δ P4FC | P4FCT factual | P4FCT `label` | Δ P4FCT |
|---|---|---:|---:|---:|---|---:|---:|---|
| test | all | 7,612 | 5.86 | 5.89 | +0.03 [+0.02, +0.05] | 5.87 | 5.81 | −0.06 [−0.09, −0.02] |
| test | normal report | 1,667 | 5.51 | 5.53 | +0.02 [−0.01, +0.05] | 5.50 | 5.38 | −0.12 [−0.21, −0.03] |
| test | abnormal report | 2,378 | 6.53 | 6.57 | +0.04 [+0.02, +0.07] | 6.50 | 6.44 | −0.05 [−0.13, +0.01] |
| test | no report | 3,567 | 5.58 | 5.61 | +0.03 [+0.01, +0.05] | 5.62 | 5.59 | −0.03 [−0.06, +0.01] |
| test | dementia | 518 | 6.41 | 6.31 | −0.10 [−0.22, +0.02] | 6.45 | 6.26 | −0.19 [−0.52, +0.11] |
| test | stroke | 738 | 6.42 | 6.45 | +0.03 [−0.04, +0.09] | 6.33 | 6.28 | −0.05 [−0.24, +0.12] |
| test | depression | 1,348 | 6.28 | 6.29 | +0.02 [−0.04, +0.07] | 6.27 | 6.07 | −0.20 [−0.34, −0.07] |
| test | headache disorders | 1,781 | 5.92 | 5.95 | +0.03 [−0.00, +0.07] | 5.84 | 5.74 | −0.11 [−0.20, −0.01] |
| test | multiple sclerosis | 99 | 6.20 | 6.32 | +0.11 [−0.04, +0.26] | 6.05 | 5.72 | −0.33 [−1.05, +0.40] |
| val | all | 19,071 | 6.34 | 6.36 | +0.02 [+0.01, +0.03] | 6.35 | 6.29 | −0.05 [−0.07, −0.03] |
| val | normal report | 4,927 | 5.78 | 5.80 | +0.02 [+0.01, +0.04] | 5.80 | 5.73 | −0.07 [−0.12, −0.03] |
| val | abnormal report | 7,320 | 7.11 | 7.12 | +0.01 [−0.00, +0.03] | 7.15 | 7.07 | −0.08 [−0.12, −0.05] |
| val | no report | 6,824 | 5.92 | 5.94 | +0.02 [+0.01, +0.04] | 5.88 | 5.87 | −0.01 [−0.04, +0.01] |
| val | dementia | 1,000 | 6.19 | 6.09 | −0.10 [−0.19, −0.02] | 6.17 | 5.74 | −0.42 [−0.64, −0.18] |
| val | stroke | 1,584 | 6.81 | 6.84 | +0.02 [−0.02, +0.08] | 6.96 | 6.75 | −0.21 [−0.34, −0.09] |
| val | depression | 2,338 | 5.94 | 5.99 | +0.05 [+0.01, +0.09] | 5.93 | 5.80 | −0.13 [−0.23, −0.02] |
| val | headache disorders | 3,162 | 5.90 | 5.94 | +0.04 [+0.01, +0.07] | 5.89 | 5.84 | −0.05 [−0.13, +0.03] |
| val | multiple sclerosis | 187 | 7.07 | 7.15 | +0.07 [+0.01, +0.15] | 6.88 | 6.72 | −0.16 [−0.57, +0.26] |

### 6.4 Training curves and cost

Neither run would gain from more epochs. The last epoch improves the validation MAE by 0.005 years in both
runs, at the end of the cosine schedule, and `scripts/overfit_report.py` estimates no remaining gain. The
validation and test curves agree (rank correlation 1.0 over the epochs; the epoch chosen on validation is
also the best on test), so the selection can be trusted.

All three runs fit the training recordings far better than the validation fold. With the running training
MAE of the last epoch, $\mathrm{MAE}_\text{train}$, the report's measure is

$$G = \frac{\mathrm{MAE}_\text{val} - \mathrm{MAE}_\text{train}}{\mathrm{MAE}_\text{val}}, \tag{6.2}$$

which is 42 % for `P4F_LN_L1` (3.73 against 6.38 years) and 35 % for both cascade runs (4.13 and 4.14 against
6.34 and 6.35). The `train` columns of Table 6.1 show the same on the fixed training sample: the cascade runs
fit it 0.4 to 0.5 years worse than the reference and reach the same validation error. The class losses act
as a mild regulariser that does not carry over to new people.

Cost: `P4FC_LN_L1` took 14.4 h on the local GPU. `P4FCT_LN_L1` trained for 14.5 h on `ml.g5.4xlarge` and was
billed 17.4 h, because the job stayed in "Uploading" for 2.8 h after the training had ended. The cause of
that phase was not looked into.

### 6.5 Decision

- The decision rule of Section 4 is met by both runs: the age MAE on test is not worse than the reference's
  (intervals include 0), and the status ROC-AUC is at or above E2P's.
- There is no gain in age error. What the cascade adds is a status and diagnosis output in the same model
  that is at least as good as the separate E2P model's, and for `P4FCT_LN_L1` a lower age error when the
  report and diagnoses are given as input (−0.06 years on test).
- The simulation does not give a brain age without the pathology. The age head reads a diagnosis as a hint
  about the patient's age, so the `normal` scenario lowers the prediction for dementia and stroke instead of
  exposing a positive gap. The healthy-anchored variant (`docs/healthy_anchored_brain_age.md` on branch
  `healthy-anchored-age`, job `P4FA_LN_L1`) was built for that question and is in training.
- Folds 1–4 are not started. For the age error alone they are not worth their cost (four jobs of about 17 h
  each, expected gain 0). They would be worth running only if the combined age and status model is wanted
  as an ensemble member, and that is better decided after the `P4FA_LN_L1` result.
- First check of the pathology head outside the hospital data (16 Dec, inference only;
  `docs/ahepa_severity_check.md`, Section 4). On the AHEPA memory-clinic cohort (36 patients with
  Alzheimer's disease, 23 with frontotemporal dementia, 29 controls) the abnormal-report output of the two
  runs separates patients from controls with an area under the ROC curve of 0.85 and 0.84 and the dementia
  output with 0.74 and 0.76, against 0.70 and 0.67 for the runs' own age gap. Dementia is the only
  diagnosis group that is clearly raised in these patients. Neither output follows the patients' MMSE
  score. `scripts/eval_age_by_cohort.py --class-probs` returns the class probabilities per recording.
