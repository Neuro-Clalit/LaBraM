# Age–gap covariance penalty on P4 (fold 0)

**[PDF version](age_gap_penalty_results.pdf)**

**Question.** The brain-age models predict old people too young: the P4 fold-0 model is 6.3 years too
low on average for the test recordings of people of 70 and over, and their MAE (7.2 years) is the
highest of any age group. Does a loss term that penalises the covariance between age and the
prediction error during training (`mil.age_gap_weight`) reduce that error without harming the rest?

**Answer.** No. With the penalty the test MAE is 0.02 years lower than in a control run that differs
only by the penalty (6.04 against 6.06, Table 4.2). The over-70s gain 0.29 years, and the people of
50–69 lose 0.16–0.19 years (Table 4.3, Figure 4.1(b)). TDBRAIN is 0.02 years worse. A fixed curve
applied to the control's predictions reproduces the penalty run within 0.04 years in every age group of
the test split (Table 4.6): the penalty re-scales the output and adds no information about age. The
decision rule of the plan is not met (Section 6), and the line is closed.

Code: `labram/losses/regression.py::AgeGapCovariancePenalty`, `labram/train/train_mil.py`
(`_age_gap_penalty`, `train_one_epoch_bags`), `scripts/mil_runs/run_local_age_gap.sh` (the two runs),
`scripts/age_gap_penalty_check.py` (Section 3.1), `scripts/age_gap_compare.py` and
`scripts/age_gap_report.py` (Section 4). Tables in `docs/data/age_gap_penalty/`.

## 1. Measures

A unit $i$ is one recording with real age $\mathrm{age}_i$ and predicted age $\widehat{\mathrm{age}}_i$,
both in years. For TDBRAIN and Dortmund a unit is one session, and its prediction is the mean over the
session's files, as in the technical report. Only adults (18 and over) are scored. The error (the
brain-age gap) of a unit is

$$ g_i = \widehat{\mathrm{age}}_i - \mathrm{age}_i \tag{1.1} $$

For a set of $n$ units the tables give the mean absolute value and the mean of the errors of Eq. (1.1), in
years:

$$ \mathrm{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert g_i \rvert \tag{1.2} $$

$$ \mathrm{bias} = \frac{1}{n} \sum_{i=1}^{n} g_i \tag{1.3} $$

The change of a model A against a model B on the same units is

$$ \Delta = \frac{1}{n} \sum_{i=1}^{n} \left( \lvert g_i^{\mathrm{A}} \rvert - \lvert g_i^{\mathrm{B}} \rvert \right) \tag{1.4} $$

A negative $\Delta$ means that A has the lower MAE. Its 95 % interval is the 2.5th to 97.5th percentile
of Eq. (1.4) over 2,000 resamples of the people of the set, with all units of a person drawn together
(`labram/eval/fm_compare.py::paired_delta`). The interval covers the choice of test people. It does not
cover the difference between two training runs of the same recipe (Section 4.2).

The slope of the error on age is the least-squares slope $\beta$ of

$$ g_i = \alpha + \beta \, \mathrm{age}_i + \varepsilon_i \tag{1.5} $$

in years per year (`fm_compare.bias_fit`). A model without age bias has $\beta = 0$. A negative slope
means that the predictions are compressed towards the middle of the age range. The change of the slope
between two models has an interval from the same resamples of people
(`scripts/age_gap_compare.py::slope_change`).

## 2. The penalty

A model trained on a squared or Huber error predicts the expected age given the EEG. Its error then
falls with the real age (Eq. (1.5) with $\beta < 0$) whenever the EEG does not determine the age
exactly. According to PubMed, Treder et al. (2021, [doi:10.3389/fpsyt.2021.615754](https://doi.org/10.3389/fpsyt.2021.615754))
remove this correlation during training by a constraint that has a closed-form solution for linear,
ridge and kernel ridge regression. The penalty here is the same idea as a soft term in the stochastic
training of a network.

Training uses the z-scored age $y$ (training-split mean and standard deviation) and the model output
$\hat{y}$ in the same units. For the $B = 32$ recordings of one training step, with $e_j = \hat{y}_j - y_j$,
the batch covariance is

$$ c_B = \frac{1}{B} \sum_{j=1}^{B} \left( y_j - \bar{y} \right) \left( e_j - \bar{e} \right) \tag{2.1} $$

where $\bar{y}$ and $\bar{e}$ are the batch means and $y_j$ is the target after mixup. One batch is too
small to estimate the covariance: its sampling noise is as large as the covariance itself. The penalty
therefore uses a running mean of Eq. (2.1) over steps $t$ with momentum $\mu = 0.99$ (about 100 steps, 3,200
recordings), corrected for its start at zero:

$$ m_t = \mu \, m_{t-1} + (1 - \mu) \, c_{B,t}, \qquad c_t = \frac{m_t}{1 - \mu^{t}} \tag{2.2} $$

The term added to the loss of step $t$ is

$$ P_t = \lambda \left( c_t^{2} + 2 \, c_t \left( c_{B,t} - \operatorname{sg}(c_{B,t}) \right) \right) \tag{2.3} $$

where $\lambda$ is `mil.age_gap_weight` and $\operatorname{sg}$ stops the gradient. The value of Eq. (2.3) is
$\lambda c_t^2$, and its gradient is $2 \lambda c_t \nabla c_{B,t}$: each step contributes the gradient of
the squared covariance at the running value. With a target of unit variance, $c_t$ is the slope of the
error on the target in z units. The loss of a step is

$$ L_t = L_t^{\mathrm{P4}} + P_t \tag{2.4} $$

where $L^{\mathrm{P4}}$ is the unchanged bag loss of P4 (Huber loss on the recording prediction, entropy
term of the attention, per-window age loss with weight 0.5). The penalty acts only in the bag epochs in
which the encoder is trained. At $\lambda = 0$ the running covariance is still computed and logged
(`train_age_gap_cov`), so the control reports it too.

## 3. Design

### 3.1 Head-only check before the run

Before a training run, the weight was chosen on the cached window vectors of the P4 fold-0 model
(`scripts/age_gap_penalty_check.py`). The encoder is frozen, and only the attention pool and the linear
head are retrained with the fold model's bag settings plus the penalty (Eq. (2.4)). This is the part of
the model that can stretch the predictions. The fit set is 20,000 training recordings of the fold, the
epoch is chosen on 2,000 of 5,000 validation recordings, and the predictions of three seeds are averaged. Table 3.1 gives one row
per weight and Table 3.2 the change per age group.

### Table 3.1. Head-only check: one row per weight

Running covariance: $c_t$ of Eq. (2.2) at the chosen epoch (z units, mean of three seeds). Slope: Eq.
(1.5) in years per year. MAE: Eq. (1.2) in years, on 5,000 validation recordings and on the 7,610
adult test recordings. Recalibrated: after the linear recalibration of Eq. (4.1) fitted on those
validation recordings.

| Weight | Running covariance | Slope, validation | Slope, test | MAE, validation | MAE, test | MAE, test, recalibrated |
|---|---|---|---|---|---|---|
| 0 | −0.090 | −0.198 | −0.173 | 6.511 | 6.034 | 6.060 |
| 0.5 | −0.046 | −0.181 | −0.157 | 6.516 | 6.016 | 6.065 |
| 1 | −0.033 | −0.179 | −0.153 | 6.523 | 6.017 | 6.057 |
| 2 | −0.020 | −0.167 | −0.141 | 6.542 | 6.036 | 6.059 |
| 5 | −0.009 | −0.164 | −0.139 | 6.547 | 6.053 | 6.069 |
| 20 | −0.005 | −0.171 | −0.146 | 6.981 | 6.545 | 6.493 |

### Table 3.2. Head-only check: change of the test MAE per age group against weight 0

The 7,610 adult test recordings (group sizes in Table 4.3). MAE at weight 0 (Eq. (1.2), years) and
the change at weights 0.5 to 5 (Eq. (1.4), years, with its 95 % interval over people). Weight 20, where
the fit breaks down (Table 3.1), is in `docs/data/age_gap_penalty/head_check.csv`.

| Ages | MAE at 0 | Δ at 0.5 | Δ at 1 | Δ at 2 | Δ at 5 |
|---|---|---|---|---|---|
| all | 6.03 | −0.02 [−0.03, −0.00] | −0.02 [−0.03, −0.00] | +0.00 [−0.02, +0.02] | +0.02 [−0.00, +0.04] |
| 18–29 | 4.30 | −0.13 [−0.15, −0.11] | −0.11 [−0.14, −0.08] | −0.13 [−0.19, −0.07] | −0.13 [−0.20, −0.07] |
| 30–39 | 6.23 | −0.00 [−0.03, +0.03] | +0.03 [+0.00, +0.06] | +0.12 [+0.08, +0.17] | +0.03 [−0.04, +0.10] |
| 40–49 | 6.78 | +0.05 [+0.02, +0.08] | +0.02 [−0.01, +0.05] | +0.10 [+0.06, +0.14] | +0.08 [+0.02, +0.14] |
| 50–59 | 5.96 | +0.18 [+0.16, +0.20] | +0.15 [+0.12, +0.17] | +0.22 [+0.19, +0.25] | +0.27 [+0.23, +0.31] |
| 60–69 | 5.65 | +0.21 [+0.19, +0.24] | +0.25 [+0.22, +0.28] | +0.30 [+0.27, +0.33] | +0.35 [+0.32, +0.38] |
| 70+ | 7.05 | −0.28 [−0.31, −0.25] | −0.30 [−0.34, −0.26] | −0.37 [−0.42, −0.33] | −0.32 [−0.37, −0.28] |

What Tables 3.1 and 3.2 show:

- The penalty lowers the training covariance as intended, from −0.09 to −0.03 at weight 1.
- The slope on the test split moves by 0.02 years per year at weight 1 (−0.173 to −0.153).
- The test MAE does not move: −0.02 years at weights 0.5 and 1, nothing at 2 and 5, and +0.51 at 20,
  where the fit breaks down.
- Every weight helps the over-70s by 0.3 years and costs the people of 50–69 by 0.15–0.35 years.

Weight 1 was taken for the training run: the largest gain at 70 and over without a net loss. The open
question for the run was whether the encoder, trained with the penalty, gives the over-70s their gain
without the loss at 50–69. The head alone cannot.

### 3.2 The training runs: a controlled continuation

Two runs of the same recipe differ by rerun noise. To isolate the penalty, both runs continue the
finished P4 fold-0 run from its saved checkpoint of epoch 9, the first bag epoch with a trained encoder,
for the remaining seven epochs (`scripts/mil_runs/run_local_age_gap.sh`, Table 3.3). They share the
checkpoint (weights, optimiser state, schedule position), the seed, the code (commit `ee6f97d`) and the
machine (one A10G). The only difference is $\lambda$.

### Table 3.3. The runs

Fold 0 of the shared five-fold split of the Temple + Harvard cohort (train 76,434, validation 19,071,
test 7,612 recordings). P4 recipe: 8 window epochs (0–7), 1 attention-only bag epoch (8), 8 bag epochs
with a trained encoder (9–16).

| Run | Name | Epochs trained here | $\lambda$ | Where |
|---|---|---|---|---|
| P4 | `P4_L1` fold 0 | 0–16 | – | SageMaker, November 2026 |
| Control | `P4AG0_L1` | 10–16, from P4's epoch-9 checkpoint | 0 | local A10G |
| Penalty | `P4AG1_L1` | 10–16, from P4's epoch-9 checkpoint | 1 | local A10G |

Each run is scored at its epoch of lowest validation MAE on the test split (first five minutes after
60-second trims) and on the five external cohorts with the settings of the report's fold models
(`scripts/mil_runs/eval_p4_features.sh`).

## 4. Result

### 4.1 Training

### Table 4.1. The three runs at their selected epoch

Validation and test MAE as logged in training (Eq. (1.2), years, all ages). Training recordings MAE: a
fixed sample of 2,000 training recordings scored like validation. Training covariance: the epoch mean of
$c_t$ (Eq. (2.2), z units) in the last epoch; P4 was trained before it was logged.

| Run | Selected epoch | Validation MAE | Test MAE | Training recordings MAE | Training covariance, last epoch |
|---|---|---|---|---|---|
| P4 | 15 | 6.59 | 6.06 | 3.72 | – |
| Control | 15 | 6.58 | 6.07 | 3.70 | −0.078 |
| Penalty | 15 | 6.58 | 6.05 | 3.68 | −0.035 |

### Figure 4.1. Learning curves and the change per age group

(a) Validation (solid) and test (dashed) MAE per epoch, years, for the original P4 run, the control
and the penalty run from the shared checkpoint of epoch 9. (b) Change of the MAE per age group
(Eq. (1.4), years, 95 % interval over people): the penalty run against the control on the adult test
split (7,610 recordings) and on the four pooled external cohorts TDBRAIN, LEMON, Dortmund and SRM (2,295
units), and the control against the original P4 run on the test split.

![Figure 4.1](figures/age_gap_penalty/fold0_result.png)

What Table 4.1 and Figure 4.1(a) show:

- The penalty works on the training batches: the covariance is −0.035 against −0.078 without it.
- The curves of the two continuations lie on each other. Both select epoch 15, with a validation MAE of
  6.58 years.
- Both continuations have a worse first epoch than the original run (6.78–6.79 against 6.69 years on
  validation at epoch 10) and meet it again by epoch 12. A continuation is therefore not an exact
  replay of the original run, which is why the penalty is compared with the control and not with P4.

### 4.2 Per set

### Table 4.2. MAE per set

Units, people, MAE of the three runs (Eq. (1.2), years) and two changes (Eq. (1.4) with its 95 %
interval): the penalty against the control, and the control against the original P4 run.

| Set | n | People | P4 | Control | Penalty | Δ penalty − control | Δ control − P4 |
|---|---|---|---|---|---|---|---|
| Temple, all | 272 | 249 | 6.15 | 6.18 | 6.16 | −0.02 [−0.07, +0.03] | +0.03 [−0.10, +0.15] |
| Temple, normal report | 149 | 147 | 4.65 | 4.71 | 4.71 | −0.00 [−0.05, +0.04] | +0.06 [−0.03, +0.17] |
| Temple, abnormal report | 123 | 102 | 7.97 | 7.95 | 7.91 | −0.04 [−0.14, +0.05] | −0.02 [−0.24, +0.22] |
| Harvard, all | 7,338 | 5,884 | 6.05 | 6.06 | 6.04 | −0.02 [−0.03, −0.01] | +0.01 [−0.01, +0.03] |
| Harvard, normal report | 1,518 | 1,413 | 5.71 | 5.73 | 5.71 | −0.02 [−0.04, +0.00] | +0.01 [−0.03, +0.05] |
| Harvard, abnormal report | 2,253 | 1,818 | 6.62 | 6.66 | 6.65 | −0.02 [−0.04, +0.01] | +0.04 [−0.00, +0.09] |
| Harvard, no report | 3,567 | 2,976 | 5.82 | 5.82 | 5.79 | −0.03 [−0.04, −0.01] | −0.01 [−0.04, +0.02] |
| Test, all | 7,610 | 6,133 | 6.05 | 6.06 | 6.04 | −0.02 [−0.03, −0.01] | +0.01 [−0.01, +0.03] |
| TDBRAIN | 1,113 | 1,062 | 5.00 | 5.03 | 5.05 | +0.02 [+0.00, +0.04] | +0.03 [−0.02, +0.08] |
| TDBRAIN, healthy controls | 179 | 179 | 4.93 | 4.96 | 4.98 | +0.02 [−0.02, +0.07] | +0.02 [−0.10, +0.15] |
| TDBRAIN, patients | 934 | 883 | 5.01 | 5.04 | 5.06 | +0.02 [−0.00, +0.04] | +0.03 [−0.02, +0.08] |
| LEMON | 214 | 214 | 4.73 | 4.69 | 4.67 | −0.01 [−0.05, +0.02] | −0.05 [−0.13, +0.04] |
| Dortmund | 816 | 608 | 4.59 | 4.65 | 4.66 | +0.01 [−0.01, +0.03] | +0.07 [+0.01, +0.11] |
| SRM | 152 | 110 | 5.01 | 5.10 | 5.12 | +0.02 [−0.02, +0.06] | +0.09 [−0.07, +0.27] |
| CHBP | 250 | 250 | 7.45 | 7.49 | 7.52 | +0.03 [−0.02, +0.09] | +0.04 [−0.18, +0.27] |

What Table 4.2 shows:

- **Test split.** The penalty run is 0.02 years better than the control ([−0.03, −0.01]). All of it is
  on Harvard; Temple is level.
- **External cohorts.** TDBRAIN is 0.02 years worse; its interval, [+0.004, +0.038], just excludes 0.
  LEMON, Dortmund, SRM and CHBP are level, three of them with a positive sign.
- **Size.** Both effects are 0.02 years, a third of a percent of the MAE.
- **Rerun noise.** The control differs from the original P4 run by −0.05 to +0.09 years per set, and on
  Dortmund the interval excludes 0 (+0.07). The interval of Eq. (1.4) does not contain this noise, so a
  difference of this size between two separate runs is not evidence of an effect.

### 4.3 Per age group

### Table 4.3. MAE per age group

Adult test split and the four pooled external cohorts (TDBRAIN, LEMON, Dortmund, SRM). Units, people,
MAE of the control and the penalty run (Eq. (1.2), years) and the two changes of Table 4.2 (Eq. (1.4)).

| Set | Ages | n | People | Control | Penalty | Δ penalty − control | Δ control − P4 |
|---|---|---|---|---|---|---|---|
| Test split | 18–29 | 1,246 | 1,050 | 4.22 | 4.22 | −0.00 [−0.02, +0.01] | −0.03 [−0.07, +0.01] |
| Test split | 30–39 | 846 | 725 | 6.17 | 6.07 | −0.09 [−0.11, −0.07] | +0.00 [−0.05, +0.05] |
| Test split | 40–49 | 899 | 738 | 6.87 | 6.88 | +0.01 [−0.01, +0.03] | +0.13 [+0.06, +0.20] |
| Test split | 50–59 | 1,212 | 1,025 | 6.04 | 6.21 | +0.16 [+0.14, +0.18] | +0.14 [+0.08, +0.19] |
| Test split | 60–69 | 1,456 | 1,185 | 5.79 | 5.98 | +0.19 [+0.16, +0.21] | +0.13 [+0.08, +0.18] |
| Test split | 70+ | 1,951 | 1,591 | 7.04 | 6.75 | −0.29 [−0.32, −0.26] | −0.18 [−0.22, −0.14] |
| Test split | all | 7,610 | 6,133 | 6.06 | 6.04 | −0.02 [−0.03, −0.01] | +0.01 [−0.01, +0.03] |
| External cohorts | 18–29 | 554 | 536 | 3.05 | 3.05 | −0.00 [−0.02, +0.02] | −0.11 [−0.16, −0.07] |
| External cohorts | 30–39 | 413 | 379 | 4.72 | 4.63 | −0.09 [−0.11, −0.07] | +0.02 [−0.06, +0.10] |
| External cohorts | 40–49 | 403 | 369 | 5.73 | 5.75 | +0.02 [−0.01, +0.04] | +0.12 [+0.04, +0.20] |
| External cohorts | 50–59 | 459 | 418 | 5.22 | 5.34 | +0.12 [+0.10, +0.14] | +0.17 [+0.10, +0.25] |
| External cohorts | 60–69 | 331 | 297 | 5.86 | 5.93 | +0.07 [+0.03, +0.10] | +0.09 [+0.01, +0.17] |
| External cohorts | 70+ | 135 | 118 | 6.61 | 6.48 | −0.13 [−0.21, −0.04] | −0.11 [−0.25, +0.03] |
| External cohorts | all | 2,295 | 1,994 | 4.87 | 4.88 | +0.01 [+0.00, +0.02] | +0.04 [+0.01, +0.07] |

### Table 4.4. Mean signed error per age group

The sets of Table 4.3. Mean signed error (Eq. (1.3), years; negative = predicted too young) of the three
runs, and the difference between the penalty run and the control.

| Set | Ages | P4 | Control | Penalty | Penalty − control |
|---|---|---|---|---|---|
| Test split | 18–29 | 3.25 | 3.17 | 3.26 | +0.09 |
| Test split | 30–39 | 2.67 | 2.56 | 2.48 | −0.08 |
| Test split | 40–49 | 2.39 | 2.31 | 2.18 | −0.13 |
| Test split | 50–59 | 1.56 | 1.66 | 1.69 | +0.03 |
| Test split | 60–69 | −0.81 | −0.64 | −0.34 | +0.30 |
| Test split | 70+ | −6.27 | −5.98 | −5.41 | +0.57 |
| Test split | all | −0.40 | −0.32 | −0.12 | +0.20 |
| External cohorts | 18–29 | 1.49 | 1.22 | 1.37 | +0.15 |
| External cohorts | 30–39 | 0.35 | −0.17 | −0.19 | −0.03 |
| External cohorts | 40–49 | −0.21 | −0.63 | −0.78 | −0.14 |
| External cohorts | 50–59 | −1.70 | −2.03 | −2.09 | −0.07 |
| External cohorts | 60–69 | −3.40 | −3.48 | −3.35 | +0.14 |
| External cohorts | 70+ | −5.79 | −5.57 | −5.20 | +0.37 |
| External cohorts | all | −0.79 | −1.08 | −1.05 | +0.03 |

What Tables 4.3 and 4.4 and Figure 4.1(b) show:

- **Over 70.** The penalty helps: −0.29 years on the test split and −0.13 on the external cohorts
  (Table 4.3). The mean signed error moves from −6.0 to −5.4 years (Table 4.4), so nine tenths of the
  under-prediction remain.
- **50–69.** The penalty costs 0.16 and 0.19 years on the test split and 0.12 and 0.07 on the external
  cohorts. Their mean signed error on the test split hardly changes (+1.66 to +1.69 and −0.64 to −0.34
  years, Table 4.4). Their MAE rises all the same, which fits a stretch that spreads the predictions
  further apart: the fitted curve of Section 4.4 has a slope above 1 for predictions over 40 years.
- **Net.** The gain of the 1,951 test recordings over 70 and the loss of the 2,668 between 50 and 69
  cancel to −0.02 years.
- **The full run repeats the head-only check.** Table 3.2 gave −0.30, +0.15 and +0.25 years for the
  three oldest groups at weight 1; the run gives −0.29, +0.16 and +0.19. Training the encoder with the
  penalty adds nothing to what the head alone does.
- **Rerun noise per age group.** The control against the original P4 run differs by −0.18 to +0.14
  years per age group, with the same sign pattern (grey points of Figure 4.1(b)). The distribution of
  the error over age groups is thus not stable between two runs of the same recipe, and the penalty's
  shifts are one to two times that size.

### Table 4.5. Slope of the error on age per set

Slope $\beta$ of Eq. (1.5), years per year, for the three runs, and the change penalty − control with
its 95 % interval over people.

| Set | P4 | Control | Penalty | Change penalty − control |
|---|---|---|---|---|
| Temple, all | −0.208 | −0.205 | −0.196 | +0.009 [+0.007, +0.011] |
| Temple, normal report | −0.160 | −0.159 | −0.153 | +0.005 [+0.002, +0.008] |
| Temple, abnormal report | −0.349 | −0.344 | −0.332 | +0.012 [+0.008, +0.016] |
| Harvard, all | −0.178 | −0.170 | −0.160 | +0.011 [+0.010, +0.011] |
| Harvard, normal report | −0.165 | −0.158 | −0.150 | +0.008 [+0.007, +0.009] |
| Harvard, abnormal report | −0.227 | −0.219 | −0.207 | +0.012 [+0.011, +0.013] |
| Harvard, no report | −0.165 | −0.158 | −0.148 | +0.010 [+0.009, +0.011] |
| Test, all | −0.179 | −0.171 | −0.161 | +0.011 [+0.010, +0.011] |
| TDBRAIN | −0.104 | −0.098 | −0.097 | +0.001 [−0.000, +0.002] |
| TDBRAIN, healthy controls | −0.112 | −0.109 | −0.108 | +0.000 [−0.004, +0.004] |
| TDBRAIN, patients | −0.103 | −0.095 | −0.094 | +0.001 [−0.000, +0.003] |
| LEMON | −0.168 | −0.162 | −0.161 | +0.002 [+0.000, +0.004] |
| Dortmund | −0.150 | −0.141 | −0.140 | +0.001 [−0.000, +0.002] |
| SRM | −0.147 | −0.142 | −0.143 | −0.001 [−0.005, +0.003] |
| CHBP | −0.428 | −0.428 | −0.436 | −0.008 [−0.013, −0.003] |

Table 4.5 shows how little of the age bias the penalty removes. On the test split the slope moves from
−0.171 to −0.161 years per year, 6 % of it. On the external cohorts, whose people are mostly under 70,
it does not move.

### 4.4 Is the penalty more than a remapping of the control's output?

The validation predictions of the two runs correlate at 0.9998. If the penalty only re-scales the
output, the same result is available from the control without training. Two fits on the validation
fold test this (19,071 recordings, each run at its selected epoch). The linear recalibration of a run is

$$ \widehat{\mathrm{age}}^{\,\mathrm{rc}}_i = a + b \, \widehat{\mathrm{age}}_i, \qquad (a, b) = \arg\min_{a, b} \sum_{j \in \mathrm{val}} \left( \mathrm{age}_j - a - b \, \widehat{\mathrm{age}}_j \right)^2 \tag{4.1} $$

and the mapping of the control onto the penalty run is a cubic $q$ that uses no ages:

$$ \widehat{\mathrm{age}}^{\,\mathrm{map}}_i = q\!\left( \widehat{\mathrm{age}}^{\,\mathrm{control}}_i \right), \qquad q = \arg\min_{q \in \mathcal{P}_3} \sum_{j \in \mathrm{val}} \left( \widehat{\mathrm{age}}^{\,\mathrm{penalty}}_j - q\!\left( \widehat{\mathrm{age}}^{\,\mathrm{control}}_j \right) \right)^2 \tag{4.2} $$

where $\mathcal{P}_3$ are the polynomials of degree 3 (`scripts/age_gap_compare.py::recalibration`,
`mapping`). Table 4.6 gives the penalty run against the control after each fit and Table 4.7 the fits.

### Table 4.6. The penalty run against the recalibrated and the mapped control

Changes of the MAE (Eq. (1.4), years, 95 % interval over people). Column 2: both runs as predicted.
Column 3: the penalty run as predicted against the recalibrated control (Eq. (4.1)). Column 4: both
runs recalibrated, each with its own fit. Column 5: the penalty run against the mapped control
(Eq. (4.2)).

| Set | Δ penalty − control | Δ penalty − control, recalibrated | Δ both recalibrated | Δ penalty − control, mapped |
|---|---|---|---|---|
| Test, all | −0.02 [−0.03, −0.01] | −0.05 [−0.07, −0.03] | +0.00 [−0.01, +0.01] | −0.01 [−0.01, −0.00] |
| Test, 18–29 | −0.00 [−0.02, +0.01] | −0.38 [−0.42, −0.35] | +0.12 [+0.10, +0.14] | −0.01 [−0.02, +0.01] |
| Test, 30–39 | −0.09 [−0.11, −0.07] | −0.06 [−0.11, −0.01] | −0.16 [−0.18, −0.14] | −0.04 [−0.06, −0.02] |
| Test, 40–49 | +0.01 [−0.01, +0.03] | +0.04 [−0.00, +0.08] | −0.09 [−0.12, −0.07] | −0.03 [−0.05, −0.02] |
| Test, 50–59 | +0.16 [+0.14, +0.18] | +0.23 [+0.20, +0.25] | +0.04 [+0.02, +0.06] | +0.02 [+0.00, +0.04] |
| Test, 60–69 | +0.19 [+0.16, +0.21] | +0.30 [+0.27, +0.32] | +0.12 [+0.10, +0.13] | +0.02 [+0.01, +0.03] |
| Test, 70+ | −0.29 [−0.32, −0.26] | −0.31 [−0.34, −0.27] | −0.07 [−0.09, −0.05] | −0.02 [−0.04, −0.01] |
| Four external cohorts, all | +0.01 [+0.00, +0.02] | +0.06 [+0.04, +0.09] | +0.03 [+0.01, +0.04] | +0.00 [−0.01, +0.01] |
| Four external cohorts, 70+ | −0.13 [−0.21, −0.04] | −0.08 [−0.18, +0.02] | +0.07 [+0.02, +0.11] | +0.05 [+0.01, +0.08] |
| TDBRAIN | +0.02 [+0.00, +0.04] | +0.08 [+0.05, +0.12] | +0.02 [−0.00, +0.04] | −0.01 [−0.02, +0.01] |
| LEMON | −0.01 [−0.05, +0.02] | −0.10 [−0.18, −0.02] | +0.06 [+0.02, +0.10] | +0.03 [+0.01, +0.05] |
| Dortmund | +0.01 [−0.01, +0.03] | +0.07 [+0.03, +0.12] | +0.03 [+0.01, +0.05] | +0.00 [−0.01, +0.01] |
| SRM | +0.02 [−0.02, +0.06] | +0.11 [+0.01, +0.22] | +0.02 [−0.04, +0.07] | −0.01 [−0.05, +0.03] |
| CHBP | +0.03 [−0.02, +0.09] | −0.08 [−0.16, −0.00] | +0.03 [−0.03, +0.09] | +0.06 [+0.01, +0.12] |

### Table 4.7. The fits on the validation fold

The fitted line of Eq. (4.1) for each run with the validation MAE before and after it (years), and the
cubic of Eq. (4.2) in the control's prediction $p$ (years).

| Fit | Form | Validation MAE before | Validation MAE after |
|---|---|---|---|
| Recalibration, control | age = 1.32 + 0.981 · prediction | 6.58 | 6.60 |
| Recalibration, penalty | age = 1.80 + 0.968 · prediction | 6.58 | 6.61 |
| Mapping control → penalty | 2.05 + 0.874 p + 0.00209 p² − 0.000009 p³ | – | – |

The mapping shifts a prediction of 20, 40, 60 and 80 years by +0.31, −0.19, +0.13 and +0.85 years.
The two runs' validation predictions differ by 0.47 years (root mean square) as predicted and by 0.32
after the mapping.

What Tables 4.6 and 4.7 show:

- **The mapped control is the penalty run.** After the mapping the two differ by at most 0.04 years in
  every age group of the test split, where they differed by up to 0.29 as predicted. On the over-70s
  0.02 of the 0.29 years remain. The penalty's effect is a fixed curve on the output, mainly a stretch
  of the predictions above 60 years.
- **Against a linear recalibration** the penalty run is 0.05 years better on the test split, 0.08 to
  0.10 years better on CHBP and LEMON, and 0.07 to 0.11 years worse on TDBRAIN, Dortmund and SRM. The
  recalibration itself does not help: it does not lower the validation MAE (6.58 to 6.60 years; it
  minimises the squared error) and raises the control's test MAE from 6.06 to 6.09 years.
- **With both runs recalibrated** the test MAE is the same (+0.00 [−0.01, +0.01]).

## 5. The five checks of a run

### Table 5.1. Learning-curve diagnostics

From `scripts/overfit_report.py` on each run's per-epoch log (17 epochs; for the continuations the first
ten rows are P4's). Gap: validation MAE minus the running training MAE of the last epoch, in years and as
a share of the validation MAE. Test MAE: at the selected epoch. Regret: that test MAE minus the lowest
test MAE of any epoch. $\rho$: Spearman correlation of the validation and test MAE over the epochs. Headroom: the
validation gain still to come if the last improvements keep shrinking at their ratio $r$,
$d_{\mathrm{last}} \, r / (1 - r)$ years.

| Run | Selected epoch | Validation MAE | Test MAE | Regret | $\rho$ | Gap | Gap, % of validation | Headroom |
|---|---|---|---|---|---|---|---|---|
| P4 | 15 | 6.59 | 6.06 | 0.00 | 0.99 | 2.77 | 42 | 0.02 |
| Control | 15 | 6.58 | 6.07 | 0.00 | 1.00 | 2.77 | 42 | 0.01 |
| Penalty | 15 | 6.58 | 6.05 | 0.00 | 0.99 | 2.70 | 41 | 0.01 |

- **Headroom.** None. All three runs reach their best validation MAE one epoch before the end of the
  cosine schedule, and the estimated remaining gain is 0.01–0.02 years (Table 5.1). A longer run would
  not change the result.
- **Comparison.** Section 4: −0.02 years on the test split, +0.02 on TDBRAIN, a shift of error from
  the over-70s to the people of 50–69, reproduced by a fixed curve on the control's output.
- **Over-fitting.** Unchanged. The gap between training and validation is 41–42 % of the validation MAE
  in all three runs, and the sampled training recordings are fitted to 3.7 years (Table 4.1). This is
  the known state of the P4 bag recipe, and the penalty does not touch it.
- **Selection.** Sound. The epoch of the lowest validation MAE is the epoch of the lowest test MAE in
  every run (regret 0.00, $\rho \ge 0.99$).
- **Cost.** Each continuation took 3 h 53 min on the local A10G (seven epochs of 33.5 min training
  plus evaluation) and about 10 min of scoring: 8 GPU-hours in total, no cloud cost.

## 6. Decision

The plan's rule for this run had three conditions, and a fourth was added before the comparison
(Table 6.1).

### Table 6.1. The decision rule

The four conditions with the result of the penalty run against the control (changes of Eq. (1.4), years,
95 % interval over people).

| Condition | Result | Met |
|---|---|---|
| Test split: interval of penalty − control excludes 0 | −0.02 [−0.03, −0.01] | yes |
| No external cohort worse | TDBRAIN +0.02 [+0.004, +0.038]; four cohorts pooled +0.01 [+0.002, +0.025] | no |
| The over-70s better | −0.29 on test, −0.13 on the external cohorts | yes |
| Better than the control after a linear recalibration | −0.05 on test; +0.07 to +0.11 on TDBRAIN, Dortmund, SRM | mixed |

**The penalty is not adopted, and no further weight is run.** The reasons, in order of weight:

- **Size.** The gain is 0.02 years on the test split, and the same size is lost on TDBRAIN (Table 6.1).
- **A trade, not an improvement.** The over-70s gain 0.29 years and the people of 50–69 lose 0.16–0.19
  (Table 4.3). Other weights move along the same trade (Table 3.2).
- **No training needed.** A fixed curve on the control's output gives the same predictions (Table 4.6),
  and the age-bias corrections of the reports already apply such curves after training.

What this says about the over-70s (an interpretation, not tested here): their under-prediction of 5 to
6 years is not a property of the loss. The model has too little information to place these recordings,
so it predicts towards the middle, and any stretch of the output that moves the over-70s up also moves
up the people of 50–69 whose EEG looks the same to the model. Lowering that error needs more
information about ageing after 70 in the input or the training data, not a different loss.

## 7. Where in the code

### Table 7.1. Code map

Each step of this document and the code that implements it. The commands under Table 7.1 rebuild the
tables and the figure.

| Step | Equations | Code |
|---|---|---|
| Penalty | (2.1)–(2.3) | `labram/losses/regression.py`, class `AgeGapCovariancePenalty` |
| Penalty in the bag loss, logging | (2.4) | `labram/train/train_mil.py::_age_gap_penalty`, `train_one_epoch_bags` |
| Options `mil.age_gap_weight`, `mil.age_gap_momentum` | – | `labram/configs/train_config.py::MILConfig` |
| Head-only check | Tables 3.1, 3.2 | `scripts/age_gap_penalty_check.py` |
| The two continuations and their scoring | Table 3.3 | `scripts/mil_runs/run_local_age_gap.sh`, `scripts/mil_runs/eval_p4_features.sh` |
| MAE, changes, intervals | (1.2)–(1.4) | `labram/eval/fm_compare.py::compare`, `paired_delta` |
| Slope and its change | (1.5) | `fm_compare.bias_fit`, `scripts/age_gap_compare.py::slope_change` |
| Recalibration, mapping | (4.1), (4.2) | `scripts/age_gap_compare.py::recalibration`, `mapping` |
| Tables and Figure 4.1 | – | `scripts/age_gap_report.py` |
| Learning-curve diagnostics | Table 5.1 | `scripts/overfit_report.py`, `labram/eval/overfit.py` |
| Tests | – | `tests/test_age_gap_penalty.py`, `tests/test_age_gap_compare.py` |

Rebuild commands (Table 7.1):

```bash
R=/data/runs/heedb
PYTHONPATH=$PWD .venv/bin/python scripts/age_gap_compare.py --fold 0 \
    --penalty $R/age_gap/P4AG1_L1/cv/fold_0 --control $R/age_gap/P4AG0_L1/cv/fold_0 \
    --out docs/data/age_gap_penalty/fold0
PYTHONPATH=$PWD .venv/bin/python scripts/age_gap_report.py --fold 0 \
    --log "P4=$R/mil_phased_cv/P4_L1/fold_0/cv/fold_0/log.txt" \
    --log "control=$R/age_gap/P4AG0_L1/cv/fold_0/log.txt" \
    --log "penalty=$R/age_gap/P4AG1_L1/cv/fold_0/log.txt"
```

## References

Treder MS, Shock JP, Stein DJ, du Plessis S, Seedat S, Tsvetanov KA. Correlation constraints for
regression models: controlling bias in brain age prediction. *Frontiers in Psychiatry* 2021;12:615754.
[doi:10.3389/fpsyt.2021.615754](https://doi.org/10.3389/fpsyt.2021.615754) (retrieved from PubMed).
