# Status cascade: a pathology head that feeds the age head

Branch `status-cascade-head`, 12 Dec 2026. Code only: no run has finished, so this page has no results.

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
Cells under 10 recordings or 10 subjects are suppressed.

Reading $\Delta^\text{normal}$ for abnormal recordings: the age loss fits the chronological age, so a head
that knows a recording is abnormal can discount the part of an "old-looking" EEG it attributes to the
pathology. Telling it the recording is normal removes that discount. A positive mean
$\Delta^\text{normal}$ in abnormal recordings is the size of that discount in years.

Limits. The shift measures how the trained age head uses its status input. The feature $z$ is not changed,
so this is not the EEG the patient would have without the pathology. A shift near zero in `P4FC_LN_L1` can
mean either no status effect or that the head read the status from $z$ directly; `P4FCT_LN_L1` and the
`label` scenario separate the two.

## 4. How to run

```bash
# SageMaker, fold 0 (both jobs; about 17 h each on ml.g5.4xlarge, as P4F_LN_L1)
ONLY="P4FC_LN_L1 P4FCT_LN_L1" FOLD=0 SPOT=false scripts/mil_runs/submit_grid.sh
# or the local GPU, then the simulation and the paired age MAE against the P4F_LN_L1 fold model (REF)
REF=<P4F_LN_L1 fold-0 folder> scripts/mil_runs/run_local_p4_status.sh
NAME=P4FCT_LN_L1 REF=... scripts/mil_runs/run_local_p4_status.sh model.multitask_head.teacher_forcing=0.5
# simulation of a finished run
python scripts/status_counterfactual.py --run <fold folder> --cv-fold --data-path <cohort> \
  --splits val test --out <fold folder>/status_sim --reference-run <P4F_LN_L1 fold folder>
```

Outputs per split in `status_sim/`: `<split>_status_simulation.parquet` (one row per recording),
`<split>_status_shift.csv` (the group table), `<split>_vs_reference.json` (age MAE against P4F_LN_L1).

Decision after fold 0: the remaining folds are worth running if the age MAE is not worse than P4F_LN_L1's on test
(interval including 0 or below) and the status ROC-AUC is near E2P's.
