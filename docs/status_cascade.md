# Status cascade: a pathology head that feeds the age head

Branch `status-cascade-head`, 12 Dec 2026. No run has finished, so this page has no results. The code was
checked on the cohort and both fold-0 runs were started on 12 Dec (Section 5).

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
$\Delta^\text{normal}$ in abnormal recordings is the size of that discount in years.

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

## 5. Checks on the cohort and runs started (12 Dec 2026)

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
years). Duration is that of `P4F_LN_L1` on the same hardware.

| Job | Where | Started (UTC) | Name | Expected duration |
|---|---|---|---|---|
| `P4FC_LN_L1` | local A10G, 10 workers | 12 Dec 16:29 | unit `labram-p4fc-ln-l1-f0`, folder `/data/runs/heedb/status_cascade/P4FC_LN_L1/cv/fold_0` | about 23 h, then the simulation |
| `P4FCT_LN_L1` | SageMaker `ml.g5.4xlarge`, on demand, 24 workers | 12 Dec 16:29 | `labram-mil-p4fct-ln-l1-f0-fold-0-2026-12-12-16-29-20-942` | about 17 h; simulation with `JOB=` (Section 4) |
