# Does the brain-age gap grow with the severity of a diagnosed dementia? A check on the AHEPA clinic cohort

Branch `healthy-trained-age`, 15 Dec 2026; Section 4, the scores of the pathology head, was added on 16 Dec.
Analysis and inference only: no model was trained, tuned or selected for it. It is the step left open in
Section 7 of `docs/healthy_scale_followup.md` and Section 8.8 of `docs/healthy_trained_age.md`.

**Question.** In the hospital data a dementia code gives a gap of 2 to 3 years, and no training variant has
raised it. The AHEPA memory-clinic cohort has clinically diagnosed patients, controls from the same clinic
and a cognitive score (MMSE) for everyone. If the gap measures how far the disease has gone, it should be
larger in patients with a lower score.

**Result** (P4Fens + REVEens, the report's best model, unless another model is named):

- **Patients look older than the clinic's controls.** At the same age and sex, Alzheimer's disease
  +6.2 years [+1.5, +10.9] and frontotemporal dementia +4.7 years [−0.8, +10.3]. All seven models agree in
  direction and size (Table 3.2).
- **Inside the patients the gap does not follow the score.** −0.20 years per MMSE point lost
  [−1.07, +0.67], partial correlation −0.08 (Tables 3.3 and 3.4). The estimate is negative in every model,
  which is the opposite of the expected direction, and every interval includes 0.
- **The cohort is too small to decide.** With 59 patients it could have shown a slope of 1.2 years per point
  or more. If the whole group gap grew in proportion to the points lost, the slope would be +0.5 years per
  point; that value and 0 are both inside the interval (Table 3.7). So the check finds no sign of a relation
  to severity and cannot rule one out.
- **Training on healthy-like recordings changes nothing here either.** Against its control of the same
  size, the healthy-trained model moves the Alzheimer's gap by −0.3 years [−2.0, +1.4] (Table 3.8).
- **Classical EEG slowing behaves the same way.** The theta / alpha ratio is 1.2 standard deviations higher
  in Alzheimer's disease than in the controls and does not follow the score inside the patients either
  (partial correlation +0.03; Table 3.9). The gap is unrelated to these slowing measures (Table 3.11).

- **The pathology head separates the patients better than the age gap, and it is not graded either**
  (Section 4, added 16 Dec). Two fold-0 models have a pathology head next to the age head. Its
  abnormal-report score separates patients from controls with an area under the ROC curve of 0.85 and 0.84,
  its dementia score with 0.74 and 0.76, the age gap with 0.67 to 0.71 (Table 4.1). With the dementia score
  held fixed, the patients' age gap is no longer distinguishable from the controls' (Table 4.7). Neither
  score follows the MMSE score, and for both a growth in proportion to the points lost is rejected
  (Table 4.5).

**Decision.** The plain model stays as it is; no training run follows from this check. Of the two
inference-only steps proposed in Section 6, the first is done (Section 4); the second, a larger dementia
cohort, is not started.

## 1. Cohort and models

AHEPA (OpenNeuro ds004504, CC0) holds one eyes-closed recording per person from one memory clinic, on one
device: 36 patients with Alzheimer's disease, 23 with frontotemporal dementia and 29 controls
(`docs/open_cohorts_onboarding.md`). Every person has an MMSE score between 0 and 30; every control has 30
(Table 1.1). The cohort is open, so single recordings may be shown.

The cohort is test-only. No model has seen it in training or selection. Seven models are compared
(Table 1.2).

### Table 1.1. The groups (`cohort.csv`)

People, men, age in years, MMSE score, and the two severity tiers of Eq. (2.7).

| group | people | men | age, mean (SD) | MMSE, mean (SD) | MMSE range | MMSE ≥ 21 | MMSE ≤ 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| controls | 29 | 18 | 67.9 (5.4) | 30.0 (0.0) | 30–30 | – | – |
| Alzheimer's | 36 | 12 | 66.4 (7.9) | 17.8 (4.5) | 4–23 | 8 | 28 |
| frontotemporal | 23 | 14 | 63.7 (8.2) | 22.2 (2.6) | 18–27 | 15 | 8 |
| all patients | 59 | 26 | 65.3 (8.1) | 19.5 (4.4) | 4–27 | 23 | 36 |

The scores are bunched: 33 of the 36 patients with Alzheimer's disease lie between 14 and 23, and 3 lie
below 10. The frontotemporal group is milder (18 to 27).

### Table 1.2. The models

All were scored with `scripts/eval_age_by_cohort.py` on every 10 s window after the usual 60 s at each end
(about 68 windows per recording); each fold model's output is converted to years with the target
statistics of its own run, and an ensemble is the mean of its fold models.

| name | model | fold models |
|---|---|---:|
| P4ens | LaBraM with the P4 recipe; the model of the first check in `docs/open_cohorts_onboarding.md` | 5 |
| P4Fens | LaBraM with the handcrafted window features (`P4F_LN_L1`) | 5 |
| REVEens | REVE (`RV5_L1`) | 5 |
| P4Fens + REVEens | mean of the ten fold models above; the report's best model and the primary model here | 10 |
| P4F fold 0 | `P4F_LN_L1` fold 0, trained on all 76,434 training recordings of the fold | 1 |
| P4FR fold 0 | the same recipe on a random draw of 29,194 of them (`docs/healthy_trained_age.md` Section 8) | 1 |
| P4FH fold 0 | the same recipe on the 29,194 healthy-like training recordings (Section 7 there) | 1 |

P4ens was scored on 17 Nov; the other models on 15 Dec with the same settings
(`scripts/external_runs/ahepa_severity.sh score`). Section 4 adds two fold-0 models with a pathology head,
scored on 16 Dec in the same way.

## 2. Method

`scripts/ahepa_severity.py`. For recording $r$ of a person aged $a_r$ and model $M$ the gap is

$$ g_r = \hat y_r^{M} - a_r \tag{2.1} $$

in years. $x_r$ is 1 for a patient, $m_r$ is 1 for a man, $f_r$ is 1 for frontotemporal dementia, and
$s_r = 30 - \text{MMSE}_r$ is the number of points lost (0 for every control). $\bar a$ is the mean age of
the recordings in the fit.

**A group against the controls** (`group_gap`; Eq. (7.1) of `docs/open_cohorts_onboarding.md`). On a
patient group and the 29 controls,

$$ g_r = b_0 + b_1 x_r + b_2 (a_r - \bar a) + b_3 m_r + \varepsilon_r \tag{2.2} $$

$b_1$ is how much older the group looks than the controls at the same age and sex.

**The slope on severity** (`severity_slope`). On the patients of one group, or on all 59 with the group
term $c_4 f_r$,

$$ g_r = c_0 + c_1 s_r + c_2 (a_r - \bar a) + c_3 m_r + c_4 f_r + \varepsilon_r \tag{2.3} $$

$c_1$ is the change of the gap in years per MMSE point lost. A gap that grows with severity has $c_1 > 0$.
The partial correlation is the correlation of the two residuals after a least-squares fit on the other
terms of Eq. (2.3), written $e(\cdot)$:

$$ r = \operatorname{corr}\big(e(g),\ e(s)\big), \qquad \rho = \operatorname{corr}\big(e(\operatorname{rank} g),\ e(\operatorname{rank} s)\big) \tag{2.4} $$

**What the cohort could have shown.** With the standard error $\operatorname{SE}(c_1)$ and $\nu$ degrees of
freedom, the smallest true slope that a two-sided 5 % test finds with 80 % power is

$$ c_1^{\text{det}} = \big(t_{0.975,\nu} + t_{0.80,\nu}\big)\,\operatorname{SE}(c_1) \tag{2.5} $$

and the smallest partial correlation, for $n$ people and $k$ terms besides the intercept,

$$ r^{\text{det}} = \tanh\!\left(\frac{z_{0.975} + z_{0.80}}{\sqrt{n - k - 3}}\right) \tag{2.6} $$

**Two tiers** (`tier_gaps`). With $u_r = 1$ for a patient with an MMSE of 21 or more (milder) and
$v_r = 1$ for a patient with 20 or less (more severe), on the patients and the controls,

$$ g_r = d_0 + d_1 u_r + d_2 v_r + d_3 (a_r - \bar a) + d_4 m_r + \varepsilon_r \tag{2.7} $$

The tables give $d_1$, $d_2$ and $d_2 - d_1$. The boundary is the usual one between mild and moderate
dementia; the three people below 10 are in the lower tier.

**A step or a slope** (`step_or_slope`). On all 88 people,

$$ g_r = b_0 + b_1 x_r + c_1 x_r s_r + b_2 (a_r - \bar a) + b_3 m_r + \varepsilon_r \tag{2.8} $$

$b_1$ is the patients' gap extrapolated to an MMSE of 30, $c_1$ the slope. Two simple readings of a group
gap are a step at the diagnosis ($c_1 = 0$) and a gap in proportion to the points lost ($b_1 = 0$). Under
the second the slope would be

$$ c_1^{\text{prop}} = \frac{b_1^{(2.2)}}{\bar s} \tag{2.9} $$

with $b_1^{(2.2)}$ the gap of all patients from Eq. (2.2) and $\bar s = 10.5$ their mean number of points
lost.

**Two models on the same people** (`paired_*.csv`). For models $A$ and $B$ the outcome $g_r$ of
Eqs. (2.2), (2.3), (2.7) and (2.8) is replaced by

$$ \delta_r = \hat y_r^{A} - \hat y_r^{B} \tag{2.10} $$

The age cancels, and because every estimate is linear in the outcome, the result equals the difference of
the two models' estimates, with an interval that uses the pairing.

**EEG slowing** (`slowing_markers`). From the windows the models read, after the common average reference
the models apply, with $S_c(f)$ the Welch spectrum of channel $c$ (2 s Hann segments, half overlap) and
$C = 19$ channels, the power of band $b$ is

$$ P_b = \frac{1}{C} \sum_{c} \sum_{f \in b} S_c(f)\,\Delta f \tag{2.11} $$

for delta 1–4 Hz, theta 4–8 Hz, alpha 8–13 Hz and beta 13–30 Hz. Three measures:

$$ q_1 = \ln \frac{P_\theta}{P_\alpha}, \qquad q_2 = \ln \frac{P_\delta + P_\theta}{P_\alpha + P_\beta} \tag{2.12} $$

$$ q_3 = \frac{\sum_{4 \le f < 13} f\,\bar S(f)}{\sum_{4 \le f < 13} \bar S(f)}, \qquad \bar S(f) = \frac{1}{C}\sum_c S_c(f) \tag{2.13} $$

$q_3$ is the centre frequency in Hz; slowing raises $q_1$ and $q_2$ and lowers $q_3$. Each is reported in
units of the controls' standard deviation,

$$ z_r = \frac{q_r - \operatorname{mean}_{\text{controls}}(q)}{\operatorname{sd}_{\text{controls}}(q)} \tag{2.14} $$

and takes the place of $g_r$ in Eqs. (2.2), (2.3), (2.7) and (2.8). The gap of the primary model is put on
the same scale with Eq. (2.14) for comparison.

**Estimation.** Ordinary least squares; standard errors are heteroscedasticity-robust (HC3); every interval
is a 95 % interval from the t distribution with $\nu = n - p$ degrees of freedom ($p$ fitted terms). The
first check used 1.96 instead of the t quantile, so its intervals for P4ens are slightly narrower.

**What was fixed before looking at the gaps.** The primary analysis is Eq. (2.3) on all patients with
P4Fens + REVEens. The tier boundary was chosen from the scores alone. $q_1$ is the slowing measure named in
advance; $q_2$ and $q_3$ were added as variants of it. There is no correction for the number of
comparisons: the tables hold about 150 intervals, so a few exclude 0 by chance.

## 3. Results

### 3.1 The models on this cohort

Every model predicts every group of this cohort too young, the controls by 9 to 10 years (Table 3.1). The
onboarding doc discusses this and concludes that the cohort is not an accuracy benchmark; only comparisons
inside the cohort are read here.

### Table 3.1. Error and mean gap per group (`levels.csv`)

MAE and mean of the gap of Eq. (2.1), in years.

| model | MAE controls | MAE Alzheimer's | MAE frontotemporal | mean gap controls | mean gap Alzheimer's | mean gap frontotemporal |
|---|---:|---:|---:|---:|---:|---:|
| P4ens | 11.94 | 12.15 | 8.87 | −9.55 | −2.06 | −1.24 |
| P4Fens | 10.57 | 11.38 | 8.00 | −8.77 | −1.85 | −1.06 |
| REVEens | 11.56 | 10.68 | 7.98 | −9.69 | −1.56 | −1.33 |
| P4Fens + REVEens | 11.07 | 11.03 | 7.83 | −9.23 | −1.70 | −1.19 |
| P4F fold 0 | 10.37 | 11.25 | 7.83 | −8.48 | −1.69 | −0.99 |
| P4FR fold 0 | 11.77 | 13.46 | 9.06 | −9.51 | −3.51 | −1.57 |
| P4FH fold 0 | 10.33 | 11.33 | 7.89 | −8.58 | −3.05 | −0.74 |

The gap varies widely from person to person: its standard deviation for P4Fens + REVEens is 9.4 years in
the controls, 13.3 in Alzheimer's disease and 11.0 in frontotemporal dementia (`levels.csv`).

### 3.2 Patients against the controls

Patients with Alzheimer's disease look 4 to 7 years older than the controls in every model, and those with
frontotemporal dementia 4 to 5 years (Table 3.2, Figure 3.1(a)). For Alzheimer's disease the interval
excludes 0 in the four ensembles and in P4F fold 0. For frontotemporal dementia it includes 0 in every
model. The P4ens row repeats the first check.

On the scale of Eq. (2.14) the Alzheimer's gap of the primary model is 0.66 standard deviations of the
controls [+0.16, +1.16] (Table 3.9): a shift of the group, far smaller than the spread between people.

### Table 3.2. Gap of a patient group against the controls (`group_gap.csv`)

$b_1$ of Eq. (2.2) in years with its interval and p; 36 / 23 / 59 patients against 29 controls.

| model | Alzheimer's − controls | p | frontotemporal − controls | p | all patients − controls | p |
|---|---:|---:|---:|---:|---:|---:|
| P4ens | +6.31 [+0.87, +11.75] | 0.024 | +4.78 [−1.39, +10.95] | 0.13 | +5.36 [+0.61, +10.10] | 0.027 |
| P4Fens | +5.51 [+0.60, +10.43] | 0.029 | +4.25 [−1.70, +10.21] | 0.16 | +4.81 [+0.45, +9.18] | 0.031 |
| REVEens | +6.92 [+2.15, +11.69] | 0.005 | +5.18 [−0.32, +10.69] | 0.064 | +5.87 [+1.69, +10.04] | 0.006 |
| P4Fens + REVEens | +6.22 [+1.53, +10.91] | 0.010 | +4.72 [−0.82, +10.25] | 0.093 | +5.34 [+1.19, +9.50] | 0.012 |
| P4F fold 0 | +5.67 [+0.75, +10.58] | 0.025 | +3.99 [−1.90, +9.88] | 0.18 | +4.78 [+0.43, +9.12] | 0.032 |
| P4FR fold 0 | +4.44 [−1.36, +10.25] | 0.13 | +4.61 [−2.41, +11.63] | 0.19 | +4.16 [−0.96, +9.29] | 0.11 |
| P4FH fold 0 | +4.13 [−1.16, +9.42] | 0.12 | +4.35 [−1.85, +10.55] | 0.17 | +4.01 [−0.59, +8.61] | 0.087 |

### Figure 3.1. Group gap and severity slope per model

(a) $b_1$ of Eq. (2.2) for Alzheimer's disease and frontotemporal dementia against the controls, in years.
(b) $c_1$ of Eq. (2.3), the change of the gap per MMSE point lost, for all patients and each group. Points
are estimates, lines 95 % intervals; 88 people.

![Figure 3.1](figures/ahepa_severity/gap_and_slope_per_model.png)

### 3.3 Severity inside the patients

The gap does not rise with the points lost (Table 3.3, Figure 3.1(b), Figure 3.2(a)). For all patients the
slope is between −0.40 and −0.11 years per point in the seven models, and every interval includes 0. The
partial correlations are between −0.15 and −0.04 (Table 3.4). Within Alzheimer's disease the slope is
negative in every model and within frontotemporal dementia positive in every model; no interval excludes 0.

The result does not depend on the three people below an MMSE of 10 or on the adjustment (Table 3.5).

The intervals are wide. For all patients the primary model's interval reaches from −1.07 to +0.67 years
per point, and Eq. (2.5) gives 1.24 years per point as the smallest slope the cohort would have found with
80 % power (a partial correlation of 0.37; 0.46 for the 36 patients with Alzheimer's disease and 0.58 for
the 23 with frontotemporal dementia).

### Table 3.3. Change of the gap per MMSE point lost (`severity_slope.csv`)

$c_1$ of Eq. (2.3) in years per point with its interval. Positive = the gap grows with severity.

| model | Alzheimer's (n = 36) | frontotemporal (n = 23) | all patients (n = 59) |
|---|---:|---:|---:|
| P4ens | −0.29 [−1.44, +0.87] | +0.69 [−1.10, +2.49] | −0.13 [−1.23, +0.98] |
| P4Fens | −0.20 [−1.24, +0.83] | +0.55 [−1.26, +2.36] | −0.11 [−1.09, +0.87] |
| REVEens | −0.56 [−1.26, +0.14] | +0.72 [−1.37, +2.80] | −0.29 [−1.09, +0.50] |
| P4Fens + REVEens | −0.38 [−1.21, +0.45] | +0.63 [−1.21, +2.48] | −0.20 [−1.07, +0.67] |
| P4F fold 0 | −0.25 [−1.38, +0.88] | +0.62 [−1.22, +2.46] | −0.12 [−1.17, +0.93] |
| P4FR fold 0 | −0.25 [−1.48, +0.98] | +0.42 [−1.71, +2.55] | −0.12 [−1.24, +1.00] |
| P4FH fold 0 | −0.51 [−1.47, +0.44] | +0.19 [−1.47, +1.85] | −0.40 [−1.30, +0.50] |

### Table 3.4. Partial correlations and what the cohort could detect (`severity_slope.csv`)

$r$ and $\rho$ of Eq. (2.4) per patient group; p of $c_1$ for all patients; detectable slope of Eq. (2.5)
for all patients in years per point.

| model | r Alzheimer's | ρ Alzheimer's | r frontotemporal | ρ frontotemporal | r all patients | ρ all patients | p (slope, all patients) | detectable slope, all patients |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P4ens | −0.12 | −0.10 | +0.17 | +0.26 | −0.05 | +0.02 | 0.82 | 1.57 |
| P4Fens | −0.09 | −0.12 | +0.13 | +0.19 | −0.04 | −0.02 | 0.83 | 1.40 |
| REVEens | −0.26 | −0.22 | +0.19 | +0.23 | −0.12 | −0.04 | 0.47 | 1.13 |
| P4Fens + REVEens | −0.18 | −0.17 | +0.16 | +0.28 | −0.08 | −0.00 | 0.65 | 1.24 |
| P4F fold 0 | −0.11 | −0.11 | +0.15 | +0.22 | −0.05 | +0.01 | 0.82 | 1.49 |
| P4FR fold 0 | −0.09 | −0.12 | +0.09 | −0.05 | −0.04 | −0.07 | 0.83 | 1.60 |
| P4FH fold 0 | −0.21 | −0.22 | +0.05 | +0.03 | −0.15 | −0.13 | 0.38 | 1.28 |

### Table 3.5. The primary slope under two changes of the analysis (`sensitivity.csv`)

P4Fens + REVEens, all patients. Columns as Tables 3.3 and 3.4; detectable r from Eq. (2.6).

| variant | people | slope per point lost | p | partial r | partial ρ | detectable slope | detectable r |
|---|---:|---:|---:|---:|---:|---:|---:|
| as Eq. (2.3) | 59 | −0.20 [−1.07, +0.67] | 0.65 | −0.08 | −0.00 | 1.24 | 0.37 |
| without the people below an MMSE of 10 | 56 | −0.16 [−1.26, +0.95] | 0.78 | −0.05 | +0.01 | 1.57 | 0.38 |
| without age, sex and group | 59 | +0.07 [−1.01, +1.15] | 0.89 | +0.03 | +0.11 | 1.54 | 0.36 |

### Figure 3.2. Gap and theta / alpha ratio against the MMSE score

(a) Gap of P4Fens + REVEens, Eq. (2.1), in years. (b) Theta / alpha ratio $q_1$ of Eq. (2.12) in standard
deviations of the controls, Eq. (2.14). One point per person (88), shifted sideways by up to 0.3 points so
that equal scores do not hide each other. The solid line is the fit of Eq. (2.3) inside the patients at
their mean age, sex and group; the dashed line is the mean of the controls.

![Figure 3.2](figures/ahepa_severity/gap_against_mmse.png)

### 3.4 Milder and more severe patients

Both tiers are estimated above the controls, and they do not differ from each other (Table 3.6). For the primary
model the more severe tier is +1.3 years [−4.3, +6.8] above the milder one. Inside Alzheimer's disease the
order is reversed, −2.8 years [−11.0, +5.4], with only 8 patients in the milder tier.

### Table 3.6. Tiers against the controls (`tiers.csv`)

$d_1$, $d_2$ and $d_2 - d_1$ of Eq. (2.7) in years. All patients: 23 milder and 36 more severe; Alzheimer's
disease: 8 and 28.

| model | patients | milder − controls | more severe − controls | more severe − milder |
|---|---:|---:|---:|---:|
| P4ens | all patients | +4.39 [−1.64, +10.42] | +6.11 [+0.70, +11.52] | +1.72 [−4.50, +7.95] |
| P4ens | Alzheimer's | +8.00 [−0.38, +16.38] | +5.74 [−0.64, +12.12] | −2.26 [−12.05, +7.53] |
| P4Fens | all patients | +4.26 [−1.49, +10.01] | +5.25 [+0.37, +10.12] | +0.99 [−4.84, +6.82] |
| P4Fens | Alzheimer's | +7.23 [−0.41, +14.88] | +4.94 [−0.73, +10.61] | −2.30 [−11.04, +6.45] |
| REVEens | all patients | +5.02 [−0.28, +10.31] | +6.53 [+1.68, +11.38] | +1.51 [−4.08, +7.11] |
| REVEens | Alzheimer's | +9.37 [+2.85, +15.89] | +6.10 [+0.52, +11.67] | −3.27 [−11.09, +4.55] |
| P4Fens + REVEens | all patients | +4.64 [−0.77, +10.05] | +5.89 [+1.19, +10.58] | +1.25 [−4.29, +6.80] |
| P4Fens + REVEens | Alzheimer's | +8.30 [+1.28, +15.32] | +5.52 [+0.08, +10.95] | −2.78 [−10.95, +5.39] |
| P4F fold 0 | all patients | +3.93 [−1.74, +9.59] | +5.44 [+0.49, +10.38] | +1.51 [−4.39, +7.41] |
| P4F fold 0 | Alzheimer's | +7.16 [−0.25, +14.58] | +5.16 [−0.59, +10.92] | −2.00 [−10.68, +6.68] |
| P4FR fold 0 | all patients | +3.63 [−3.19, +10.44] | +4.58 [−1.08, +10.24] | +0.95 [−5.90, +7.81] |
| P4FR fold 0 | Alzheimer's | +6.45 [−3.65, +16.54] | +3.77 [−2.81, +10.36] | −2.68 [−13.89, +8.54] |
| P4FH fold 0 | all patients | +4.33 [−1.57, +10.23] | +3.76 [−1.38, +8.89] | −0.57 [−6.46, +5.31] |
| P4FH fold 0 | Alzheimer's | +6.23 [−2.25, +14.71] | +3.43 [−2.61, +9.47] | −2.80 [−12.35, +6.76] |

### 3.5 A step or a slope

In the joint model of Eq. (2.8) the data cannot tell the two readings apart (Table 3.7). For the primary
model the slope is +0.01 years per point [−0.85, +0.87]; both 0 (a step) and the proportional slope of
Eq. (2.9), +0.51, are inside. The patients' gap extrapolated to an MMSE of 30 is +5.3 years
[−4.3, +14.9], which includes 0 as well. This holds for every model.

To find a slope of +0.5 years per point with 80 % power, about 350 patients with the same spread of scores
and gaps would be needed (59 patients × (1.24 / 0.51)²).

### Table 3.7. Step at the diagnosis and slope on the points lost (`step_or_slope.csv`)

$b_1$ and $c_1$ of Eq. (2.8) with intervals, the proportional slope of Eq. (2.9), and whether it lies
inside the interval of $c_1$. Years, and years per point.

| model | patients at an MMSE of 30 − controls | slope per point lost | slope if proportional | inside |
|---|---:|---:|---:|---:|
| P4ens | +4.64 [−6.73, +16.00] | +0.07 [−0.99, +1.13] | +0.51 | yes |
| P4Fens | +4.17 [−6.27, +14.61] | +0.06 [−0.88, +1.01] | +0.46 | yes |
| REVEens | +6.39 [−2.73, +15.51] | −0.05 [−0.86, +0.76] | +0.56 | yes |
| P4Fens + REVEens | +5.28 [−4.32, +14.88] | +0.01 [−0.85, +0.87] | +0.51 | yes |
| P4F fold 0 | +4.14 [−6.66, +14.94] | +0.06 [−0.95, +1.07] | +0.45 | yes |
| P4FR fold 0 | +4.35 [−7.51, +16.20] | −0.02 [−1.07, +1.03] | +0.40 | yes |
| P4FH fold 0 | +6.49 [−3.59, +16.57] | −0.24 [−1.12, +0.64] | +0.38 | yes |

### 3.6 Healthy-only training, and the encoder

The healthy-trained model P4FH, its random-draw control P4FR and P4F separate the population of the
training set from its size (`docs/healthy_trained_age.md` Eq. (8.2)). On AHEPA none of the three
differences moves the patients' gap (Table 3.8): who is in the training set changes the Alzheimer's gap by
−0.3 years [−2.0, +1.4], and the smaller training set by −1.2 years [−3.3, +0.9]. Nothing points to a
larger dementia gap from healthy-only training, in agreement with the Harvard result (+0.05 years
[−0.22, +0.31] there).

One of the 20 intervals of Table 3.8 excludes 0: against P4F, the healthy-trained model places the more
severe tier 2.1 years lower relative to the milder one [−4.1, −0.1]. That is the opposite of a gap that
grows with severity, and one such interval in 20 is expected by chance. The joint model of Eq. (2.8)
shows the same for this pair, a slope of −0.30 years per point [−0.58, −0.03]
(`paired_step_or_slope.csv`).

REVE and LaBraM do not differ in any of the quantities.

### Table 3.8. Differences between two models on the same people (`paired_*.csv`)

Eq. (2.10) in Eq. (2.2) (three columns), Eq. (2.3) for all patients, and $d_2 - d_1$ of Eq. (2.7) for all
patients. Years, and years per point.

| difference of two models | Alzheimer's − controls | frontotemporal − controls | all patients − controls | slope per point lost, all patients | more severe − milder |
|---|---:|---:|---:|---:|---:|
| healthy-like − random draw (population) | −0.31 [−1.98, +1.36] | −0.26 [−2.34, +1.81] | −0.16 [−1.62, +1.31] | −0.28 [−0.71, +0.15] | −1.53 [−3.48, +0.43] |
| random draw − all recordings (amount) | −1.22 [−3.30, +0.86] | +0.62 [−1.78, +3.02] | −0.61 [−2.31, +1.08] | −0.00 [−0.32, +0.32] | −0.56 [−3.37, +2.25] |
| healthy-like − all recordings (total) | −1.54 [−3.08, +0.01] | +0.36 [−1.63, +2.35] | −0.77 [−2.13, +0.59] | −0.28 [−0.62, +0.06] | −2.09 [−4.12, −0.05] |
| REVEens − P4Fens (encoder) | +1.41 [−1.01, +3.83] | +0.93 [−2.09, +3.95] | +1.06 [−0.92, +3.03] | −0.18 [−0.61, +0.24] | +0.53 [−2.23, +3.29] |

### 3.7 EEG slowing as a comparison

A null result on the gap could mean that the gap misses severity, or that these recordings do not carry it.
Three classical slowing measures were computed from the same windows to tell (Eqs. (2.11)–(2.13)).

They separate patients from controls more clearly than the gap does: the theta / alpha ratio is 1.23
standard deviations higher in Alzheimer's disease [+0.66, +1.80] and the centre frequency of Eq. (2.13) 1.14 lower,
against 0.66 for the gap (Table 3.9). Inside the patients none of them follows the score: the partial
correlations are between −0.03 and +0.09, and the more severe tier does not differ from the milder one
(Table 3.9, Figure 3.2(b)). For the theta / alpha ratio the joint model even excludes the proportional
reading: the slope is +0.03 standard deviations per point [−0.03, +0.09] against +0.10 expected, with a
step of +0.80 [+0.02, +1.58] at an MMSE of 30 (Table 3.10). In this cohort slowing is present with the
diagnosis and is not graded by the score.

The gap is not a slowing measure in disguise: inside the controls and inside the patients its partial
correlation with each of the three is between −0.21 and +0.16, with no p below 0.25 (Table 3.11). The
onboarding doc had listed a relation between the controls' gap and their alpha peak frequency as a lead
(partial Spearman −0.41); the centre frequency used here is a different measure and does not show it.

### Table 3.9. Slowing measures and the gap on one scale (`marker_*.csv`)

Eqs. (2.2), (2.3), (2.4) and (2.7) with the standardised measure of Eq. (2.14) as the outcome: group
difference in standard deviations of the controls, slope in standard deviations per point, partial $r$,
and $d_2 - d_1$. Last row: the gap of the primary model on the same scale.

| measure | Alzheimer's − controls | frontotemporal − controls | slope per point lost, all patients | r all patients | p | r Alzheimer's | r frontotemporal | more severe − milder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ln(theta / alpha) | +1.23 [+0.66, +1.80] | +0.91 [+0.30, +1.52] | +0.007 [−0.062, +0.076] | +0.03 | 0.83 | −0.03 | +0.14 | +0.31 [−0.22, +0.84] |
| ln((delta + theta) / (alpha + beta)) | +0.60 [+0.07, +1.12] | +0.43 [−0.14, +1.00] | +0.020 [−0.052, +0.091] | +0.09 | 0.58 | +0.08 | +0.02 | +0.29 [−0.15, +0.72] |
| centre frequency, 4–13 Hz | −1.14 [−1.71, −0.57] | −0.69 [−1.26, −0.12] | −0.009 [−0.082, +0.065] | −0.03 | 0.81 | −0.00 | −0.09 | −0.37 [−0.90, +0.16] |
| brain-age gap, P4Fens + REVEens | +0.66 [+0.16, +1.16] | +0.50 [−0.09, +1.09] | −0.021 [−0.113, +0.071] | −0.08 | 0.65 | −0.18 | +0.16 | +0.13 [−0.45, +0.72] |

### Table 3.10. Step and slope for the slowing measures (`marker_step_or_slope.csv`)

As Table 3.7, in standard deviations of the controls.

| measure | patients at an MMSE of 30 − controls | slope per point lost | slope if proportional | inside |
|---|---:|---:|---:|---:|
| ln(theta / alpha) | +0.80 [+0.02, +1.58] | +0.027 [−0.034, +0.089] | +0.102 | no |
| ln((delta + theta) / (alpha + beta)) | +0.23 [−0.53, +0.99] | +0.027 [−0.036, +0.090] | +0.048 | yes |
| centre frequency, 4–13 Hz | −0.63 [−1.42, +0.17] | −0.031 [−0.098, +0.036] | −0.090 | yes |
| brain-age gap, P4Fens + REVEens | +0.56 [−0.46, +1.58] | +0.001 [−0.091, +0.092] | +0.054 | yes |

### Table 3.11. Partial correlation of the gap with the slowing measures (`gap_marker.csv`)

Correlation of the residuals of the gap and of the measure after a fit on age and sex (and the patient
group, for the patients), with p in brackets; 29 controls, 59 patients.

| model | ln(theta / alpha), controls | ln(theta / alpha), patients | ln((delta + theta) / (alpha + beta)), controls | ln((delta + theta) / (alpha + beta)), patients | centre frequency, 4–13 Hz, controls | centre frequency, 4–13 Hz, patients |
|---|---:|---:|---:|---:|---:|---:|
| P4ens | −0.13 (0.52) | +0.09 (0.53) | −0.11 (0.59) | −0.02 (0.89) | +0.04 (0.86) | −0.08 (0.58) |
| P4Fens | −0.15 (0.45) | +0.08 (0.58) | −0.19 (0.34) | −0.02 (0.87) | +0.06 (0.78) | −0.07 (0.63) |
| REVEens | −0.20 (0.32) | +0.16 (0.25) | −0.15 (0.44) | +0.03 (0.83) | +0.10 (0.63) | −0.12 (0.37) |
| P4Fens + REVEens | −0.18 (0.38) | +0.12 (0.38) | −0.18 (0.38) | +0.00 (0.99) | +0.08 (0.70) | −0.10 (0.48) |
| P4F fold 0 | −0.12 (0.55) | +0.04 (0.79) | −0.15 (0.46) | −0.06 (0.68) | +0.03 (0.89) | −0.03 (0.85) |
| P4FR fold 0 | −0.13 (0.52) | +0.09 (0.50) | −0.19 (0.33) | +0.01 (0.94) | +0.01 (0.95) | −0.10 (0.48) |
| P4FH fold 0 | −0.05 (0.81) | +0.02 (0.90) | −0.21 (0.30) | −0.11 (0.40) | −0.05 (0.82) | −0.01 (0.94) |

## 4. The diagnosis score of the pathology head

Added on 16 Dec, inference only. Two fold-0 models have a pathology head next to the age head, the status
cascade runs `P4FC_LN_L1` and `P4FCT_LN_L1` (`docs/status_cascade.md`). For every recording the head gives
the probability of an abnormal EEG report and of 17 diagnosis groups, one of them dementia. The two runs
share the design of that head (the age loss does not reach it in either), so the second serves as a repeat
of the first. On the Harvard test split the dementia output separates recordings with a dementia code from
the other recordings with a known health record with a ROC area of 0.83 in both runs, and the report output
has 0.88 and 0.89 (`docs/data/status_cascade/class_auc_test.csv`).

Both runs were scored on AHEPA as the other models (`scripts/eval_age_by_cohort.py --class-probs`, which
now also returns the class probabilities of a recording-level model). The head has never seen this cohort
and nothing was fitted on it.

### 4.1 Method

For class $c$ (abnormal report, dementia) the head gives recording $r$ a probability $p_r^c$: the sigmoid
of its output for that class, computed once per recording from all windows, which the model pools itself.
The diagnosis score is the logit of that probability, in units of the controls' standard deviation as in
Eq. (2.14):

$$ \ell_r^c = \ln \frac{p_r^c}{1 - p_r^c} \tag{4.1} $$

$$ z_r^c = \frac{\ell_r^c - \operatorname{mean}_{\text{controls}}(\ell^c)}{\operatorname{sd}_{\text{controls}}(\ell^c)} \tag{4.2} $$

How well a measure $v$ separates a patient group $P$ from the controls $C$ is the area under the ROC curve,
the share of patient–control pairs in which the patient has the higher value, ties counted half
(`auc`):

$$ A = \frac{1}{n_P\,n_C} \sum_{i \in P} \sum_{j \in C} \Big( \mathbb{1}[v_i > v_j] + \tfrac12\,\mathbb{1}[v_i = v_j] \Big) \tag{4.3} $$

Its interval is the 2.5 to 97.5 percentile range over 2,000 resamples of the people of each group
(`auc_ci`); for the difference of two measures' areas both are computed on the same resampled people
(`auc_difference`). 0.5 is chance.

The scores take the place of the gap in Eqs. (2.2), (2.3), (2.7) and (2.8). To see what one measure adds to
another, Eq. (2.2) is fitted with the other measure $w$ held fixed (`group_gap(..., given=)`), with one
such term per measure when two are held fixed:

$$ v_r = b_0 + b_1 x_r + b_2 (a_r - \bar a) + b_3 m_r + b_4 w_r + \varepsilon_r \tag{4.4} $$

$x_r$, $a_r$ and $m_r$ are the group indicator, age and sex of Eq. (2.2), and $w_r$ is in standard
deviations of the controls. $b_1$ is then the patients' difference from controls of the same age and sex
and the same $w$.

### 4.2 Separation of patients and controls

The abnormal-report score separates the patients from the controls best: an area of 0.85 and 0.84 for all
patients in the two runs, and 0.88 and 0.87 for Alzheimer's disease (Table 4.1, Figure 4.1). The dementia
score reaches 0.74 and 0.76, the theta / alpha ratio 0.78 and the age gap 0.67 to 0.71.

On the same people the abnormal-report score is better than the age gap of its own model, by 0.15 and 0.16
for all patients and 0.22 and 0.23 for Alzheimer's disease; the intervals exclude 0 (Table 4.2). The
dementia score is not shown to be better than the gap (+0.04 and +0.09, intervals include 0), and neither
score is shown to be better than the theta / alpha ratio. For frontotemporal dementia all measures lie
between 0.72 and 0.78 and none differs from another.

The head is specific in one respect: of its 17 diagnosis groups dementia is the only one that is clearly
raised in these patients (Table 4.3). Stroke follows with 0.63 and 0.58. Several groups are rated less
likely in the patients than in the controls, most clearly anxiety, brain injury, bipolar disorder, substance
use and multiple sclerosis; why was not looked into. The dementia probability itself stays small: on average
0.03 in the controls and 0.08 to 0.09 in the patient groups. On the Harvard test split 518 of the 6,924
recordings with a known health record (7 %) have a dementia code, so the head has learned a low base rate.
It ranks people; it does not diagnose them.

### Table 4.1. Area under the ROC curve per measure (`score_auc.csv`)

$A$ of Eq. (4.3) with its interval, for 36 / 23 / 59 patients against 29 controls. Age gap: Eq. (2.1);
theta / alpha ratio: Eq. (2.12); scores: Eq. (4.1).

| measure | Alzheimer's against controls | frontotemporal against controls | all patients against controls |
|---|---:|---:|---:|
| age gap, P4Fens + REVEens | 0.68 [0.55, 0.81] | 0.75 [0.61, 0.88] | 0.71 [0.59, 0.81] |
| age gap, P4FC fold 0 | 0.67 [0.53, 0.80] | 0.74 [0.60, 0.88] | 0.70 [0.58, 0.80] |
| age gap, P4FCT fold 0 | 0.64 [0.50, 0.78] | 0.73 [0.59, 0.87] | 0.67 [0.55, 0.78] |
| ln(theta / alpha) | 0.80 [0.68, 0.90] | 0.76 [0.63, 0.88] | 0.78 [0.67, 0.88] |
| dementia score, P4FC fold 0 | 0.75 [0.63, 0.86] | 0.72 [0.57, 0.85] | 0.74 [0.62, 0.84] |
| dementia score, P4FCT fold 0 | 0.76 [0.64, 0.87] | 0.77 [0.63, 0.88] | 0.76 [0.65, 0.86] |
| abnormal-report score, P4FC fold 0 | 0.88 [0.79, 0.96] | 0.78 [0.64, 0.91] | 0.85 [0.75, 0.92] |
| abnormal-report score, P4FCT fold 0 | 0.87 [0.78, 0.95] | 0.78 [0.64, 0.91] | 0.84 [0.74, 0.91] |

### Table 4.2. Difference between two measures' areas on the same people (`score_auc_difference.csv`)

First minus second measure, Eq. (4.3), with a paired bootstrap interval.

| difference of two areas | Alzheimer's against controls | frontotemporal against controls | all patients against controls |
|---|---:|---:|---:|
| abnormal-report score − own age gap, P4FC fold 0 | +0.22 [+0.06, +0.37] | +0.04 [−0.17, +0.24] | +0.15 [+0.01, +0.29] |
| dementia score − own age gap, P4FC fold 0 | +0.08 [−0.05, +0.21] | −0.02 [−0.16, +0.11] | +0.04 [−0.06, +0.14] |
| abnormal-report score − dementia score, P4FC fold 0 | +0.13 [−0.01, +0.28] | +0.06 [−0.14, +0.26] | +0.11 [−0.04, +0.25] |
| abnormal-report score − ln(theta / alpha), P4FC fold 0 | +0.09 [−0.00, +0.17] | +0.02 [−0.11, +0.15] | +0.06 [−0.03, +0.16] |
| dementia score − ln(theta / alpha), P4FC fold 0 | −0.05 [−0.21, +0.11] | −0.04 [−0.23, +0.16] | −0.05 [−0.20, +0.10] |
| abnormal-report score − own age gap, P4FCT fold 0 | +0.23 [+0.07, +0.39] | +0.06 [−0.16, +0.26] | +0.16 [+0.02, +0.31] |
| dementia score − own age gap, P4FCT fold 0 | +0.12 [−0.01, +0.25] | +0.04 [−0.12, +0.19] | +0.09 [−0.02, +0.19] |
| abnormal-report score − dementia score, P4FCT fold 0 | +0.11 [−0.04, +0.26] | +0.02 [−0.18, +0.22] | +0.07 [−0.07, +0.22] |
| abnormal-report score − ln(theta / alpha), P4FCT fold 0 | +0.07 [−0.01, +0.15] | +0.02 [−0.12, +0.15] | +0.05 [−0.04, +0.14] |
| dementia score − ln(theta / alpha), P4FCT fold 0 | −0.04 [−0.20, +0.12] | +0.00 [−0.17, +0.18] | −0.02 [−0.17, +0.12] |

### Figure 4.1. Area under the ROC curve per measure

$A$ of Eq. (4.3) for Alzheimer's disease and for frontotemporal dementia against the 29 controls; points are
estimates, lines 95 % intervals. The vertical line marks chance.

![Figure 4.1](figures/ahepa_severity/auc_per_measure.png)

### Table 4.3. Every class of the pathology head (`score_classes.csv`)

Per run: mean probability in the controls / Alzheimer's disease / frontotemporal dementia, and $A$ of
Eq. (4.3) for all patients against the controls. Sorted by the first run's area.

| class | mean probability, P4FC fold 0 | area, P4FC fold 0 | mean probability, P4FCT fold 0 | area, P4FCT fold 0 |
|---|---:|---:|---:|---:|
| status abnormal | 0.17 / 0.67 / 0.53 | 0.85 [0.75, 0.92] | 0.15 / 0.68 / 0.52 | 0.84 [0.74, 0.91] |
| dementia | 0.03 / 0.09 / 0.08 | 0.74 [0.62, 0.84] | 0.03 / 0.09 / 0.09 | 0.76 [0.65, 0.86] |
| stroke | 0.05 / 0.07 / 0.08 | 0.63 [0.51, 0.75] | 0.06 / 0.07 / 0.08 | 0.58 [0.46, 0.71] |
| electrographic seizure | 0.04 / 0.05 / 0.05 | 0.54 [0.42, 0.67] | 0.05 / 0.04 / 0.06 | 0.50 [0.37, 0.63] |
| other | 0.02 / 0.03 / 0.04 | 0.52 [0.40, 0.64] | 0.02 / 0.03 / 0.04 | 0.51 [0.39, 0.63] |
| movement and cerebellar disorders | 0.11 / 0.11 / 0.13 | 0.49 [0.38, 0.61] | 0.11 / 0.09 / 0.13 | 0.44 [0.33, 0.56] |
| depression | 0.10 / 0.08 / 0.13 | 0.44 [0.32, 0.56] | 0.09 / 0.08 / 0.12 | 0.44 [0.32, 0.56] |
| epilepsy | 0.11 / 0.09 / 0.12 | 0.43 [0.31, 0.55] | 0.10 / 0.07 / 0.10 | 0.39 [0.27, 0.51] |
| headache disorders | 0.19 / 0.16 / 0.20 | 0.41 [0.30, 0.53] | 0.19 / 0.14 / 0.18 | 0.37 [0.25, 0.49] |
| clinical seizure | 0.14 / 0.11 / 0.13 | 0.40 [0.29, 0.52] | 0.12 / 0.08 / 0.12 | 0.32 [0.21, 0.43] |
| schizophrenia | 0.10 / 0.09 / 0.07 | 0.39 [0.27, 0.51] | 0.09 / 0.11 / 0.09 | 0.50 [0.38, 0.63] |
| intracranial and spinal tumors | 0.07 / 0.03 / 0.05 | 0.35 [0.23, 0.47] | 0.07 / 0.03 / 0.06 | 0.35 [0.23, 0.46] |
| sleep disorders | 0.21 / 0.16 / 0.19 | 0.33 [0.22, 0.45] | 0.21 / 0.14 / 0.20 | 0.31 [0.20, 0.42] |
| ms | 0.03 / 0.02 / 0.02 | 0.28 [0.19, 0.39] | 0.03 / 0.01 / 0.02 | 0.29 [0.18, 0.40] |
| substance | 0.23 / 0.13 / 0.19 | 0.28 [0.17, 0.39] | 0.21 / 0.15 / 0.15 | 0.39 [0.27, 0.52] |
| bipolar | 0.14 / 0.07 / 0.09 | 0.25 [0.15, 0.37] | 0.20 / 0.08 / 0.12 | 0.20 [0.11, 0.31] |
| tbi | 0.19 / 0.10 / 0.12 | 0.21 [0.13, 0.31] | 0.20 / 0.09 / 0.10 | 0.20 [0.12, 0.30] |
| anxiety | 0.29 / 0.13 / 0.16 | 0.17 [0.10, 0.26] | 0.26 / 0.15 / 0.16 | 0.28 [0.17, 0.40] |

### 4.3 Relation to the MMSE score

Neither score follows the MMSE score inside the patients (Table 4.4, Figure 4.2). The slopes are between
−0.02 and +0.02 standard deviations per point lost, the partial correlations between −0.07 and +0.03, and
the more severe tier does not differ from the milder one.

Unlike the age gap, the scores are precise enough for the joint model of Eq. (2.8) to decide between the
two readings (Table 4.5). For all four scores the slope expected under a proportional growth lies outside
the interval of the slope, and the step at an MMSE of 30 is positive: +1.06 [+0.15, +1.97] and
+1.14 [+0.18, +2.11] standard deviations for the dementia score. In this cohort the head's outputs are
raised with the diagnosis and do not rise further with the points lost. The smallest slope the cohort could
have found is 0.10 standard deviations per point for the dementia score and 0.17 for the abnormal-report
score (Eq. (2.5), `score_severity_slope.csv`).

### Table 4.4. The scores against the controls and against severity (`score_group_gap.csv`, `score_severity_slope.csv`, `score_tiers.csv`)

As Table 3.9: Eqs. (2.2), (2.3), (2.4) and (2.7) with the score of Eq. (4.2) as the outcome, in standard
deviations of the controls and standard deviations per point.

| score | Alzheimer's − controls | frontotemporal − controls | slope per point lost, all patients | r all patients | p | r Alzheimer's | r frontotemporal | more severe − milder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| abnormal-report score, P4FC fold 0 | +2.40 [+1.58, +3.23] | +1.74 [+0.70, +2.78] | +0.015 [−0.103, +0.133] | +0.03 | 0.80 | +0.03 | +0.07 | +0.50 [−0.59, +1.58] |
| dementia score, P4FC fold 0 | +1.11 [+0.56, +1.67] | +0.89 [+0.26, +1.53] | −0.021 [−0.092, +0.050] | −0.07 | 0.55 | −0.03 | −0.11 | −0.29 [−0.96, +0.38] |
| abnormal-report score, P4FCT fold 0 | +2.50 [+1.62, +3.37] | +1.86 [+0.77, +2.95] | −0.005 [−0.129, +0.120] | −0.01 | 0.94 | −0.02 | +0.06 | +0.48 [−0.66, +1.61] |
| dementia score, P4FCT fold 0 | +1.20 [+0.61, +1.78] | +1.14 [+0.51, +1.77] | −0.006 [−0.081, +0.068] | −0.02 | 0.87 | +0.05 | −0.20 | −0.11 [−0.82, +0.60] |

### Table 4.5. Step and slope for the scores (`score_step_or_slope.csv`)

As Table 3.7, in standard deviations of the controls.

| score | patients at an MMSE of 30 − controls | slope per point lost | slope if proportional | inside |
|---|---:|---:|---:|---:|
| abnormal-report score, P4FC fold 0 | +1.54 [+0.28, +2.81] | +0.057 [−0.040, +0.154] | +0.202 | no |
| dementia score, P4FC fold 0 | +1.06 [+0.15, +1.97] | −0.003 [−0.068, +0.061] | +0.098 | no |
| abnormal-report score, P4FCT fold 0 | +1.83 [+0.50, +3.16] | +0.041 [−0.064, +0.146] | +0.214 | no |
| dementia score, P4FCT fold 0 | +1.14 [+0.18, +2.11] | +0.002 [−0.072, +0.075] | +0.110 | no |

### Figure 4.2. The two scores against the MMSE score

(a) Abnormal-report score and (b) dementia score of P4FC fold 0, Eq. (4.2), in standard deviations of the
controls. Points, lines and sideways shift as in Figure 3.2; 88 people.

![Figure 4.2](figures/ahepa_severity/scores_against_mmse.png)

### 4.4 What the two scores read

The abnormal-report score goes with slowing. Its partial correlation with the theta / alpha ratio is +0.41
and +0.33 inside the controls and +0.79 and +0.78 inside the patients, and it is unrelated to the age gap
(Table 4.6). With the theta / alpha ratio held fixed its difference between patients and controls falls by
more than half and stays positive (from +2.13 to +0.91 and from +2.25 to +1.02 standard deviations;
Table 4.7): it reads slowing and something beyond this one ratio.

The dementia score goes with apparent age. At a given age, the people the head rates as dementia-like are
those the age head rates as old: the partial correlation with the model's own age gap is +0.80 and +0.67
inside the controls and +0.44 inside the patients, and it is unrelated to the theta / alpha ratio
(Table 4.6). In these two models the age head is given the pathology head's probabilities, so such a
relation could come from that wiring. It does not: the same holds for the age gap of P4Fens + REVEens,
which has no pathology head (+0.79 and +0.71 inside the controls, +0.40 inside the patients).

The two are not equivalent, though (Table 4.7). With the dementia score held fixed, the patients' age gap
is no longer distinguishable from the controls': +0.7 years [−3.1, +4.5] and −0.2 years [−4.4, +4.0], from
+5.5 and +5.0 for the models' own gaps, and +1.1 and +0.8 years, from +5.3, for the gap of
P4Fens + REVEens. With the age gap held fixed, two thirds to three quarters of the dementia score's
difference remain (+0.68 and +0.88 standard deviations, intervals exclude 0). The dementia score holds what
the age gap says about these patients and more; beyond the score, the gap no longer separates the groups.

### Table 4.6. Partial correlation of the scores with the age gap and with slowing (`score_relations.csv`)

Correlation of the residuals of the score, Eq. (4.1), and of the other measure after a fit on age and sex
(and the patient group, for the patients), with p in brackets; 29 controls, 59 patients. Own age gap: the
gap of the model the score comes from; P4Fens + REVEens has no pathology head.

| score | own age gap, controls | own age gap, patients | age gap of P4Fens + REVEens, controls | age gap of P4Fens + REVEens, patients | ln(theta / alpha), controls | ln(theta / alpha), patients |
|---|---:|---:|---:|---:|---:|---:|
| abnormal-report score, P4FC fold 0 | −0.10 (0.63) | +0.16 (0.22) | −0.14 (0.48) | +0.22 (0.10) | +0.41 (0.036) | +0.79 (< 0.001) |
| dementia score, P4FC fold 0 | +0.80 (< 0.001) | +0.44 (< 0.001) | +0.79 (< 0.001) | +0.40 (0.002) | +0.01 (0.98) | +0.10 (0.46) |
| abnormal-report score, P4FCT fold 0 | −0.06 (0.76) | +0.07 (0.58) | −0.12 (0.54) | +0.16 (0.24) | +0.33 (0.091) | +0.78 (< 0.001) |
| dementia score, P4FCT fold 0 | +0.67 (< 0.001) | +0.44 (< 0.001) | +0.71 (< 0.001) | +0.40 (0.002) | +0.03 (0.89) | +0.18 (0.18) |

### Table 4.7. Patients against controls with another measure held fixed (`score_adjusted.csv`)

$b_1$ of Eq. (4.4) for all 59 patients against the 29 controls; "–" = Eq. (2.2). Scores and held-fixed
measures in standard deviations of the controls, the age gap in years. The last five rows take the age gap
of P4Fens + REVEens as the outcome and hold a score of either run fixed.

| measure | held fixed | all patients − controls | p |
|---|---:|---:|---:|
| abnormal-report score, P4FC fold 0 (SD) | – | +2.13 [+1.44, +2.81] | < 0.001 |
| abnormal-report score, P4FC fold 0 (SD) | own age gap | +1.99 [+1.27, +2.71] | < 0.001 |
| abnormal-report score, P4FC fold 0 (SD) | ln(theta / alpha) | +0.91 [+0.26, +1.56] | 0.007 |
| abnormal-report score, P4FC fold 0 (SD) | own age gap + ln(theta / alpha) | +0.75 [+0.15, +1.35] | 0.015 |
| dementia score, P4FC fold 0 (SD) | – | +1.03 [+0.55, +1.51] | < 0.001 |
| dementia score, P4FC fold 0 (SD) | own age gap | +0.68 [+0.32, +1.05] | < 0.001 |
| dementia score, P4FC fold 0 (SD) | ln(theta / alpha) | +0.94 [+0.42, +1.46] | < 0.001 |
| dementia score, P4FC fold 0 (SD) | own age gap + ln(theta / alpha) | +0.58 [+0.20, +0.96] | 0.003 |
| age gap, P4FC fold 0 (years) | – | +5.45 [+1.21, +9.70] | 0.012 |
| age gap, P4FC fold 0 (years) | abnormal-report score | +3.78 [−1.04, +8.61] | 0.12 |
| age gap, P4FC fold 0 (years) | dementia score | +0.72 [−3.08, +4.51] | 0.71 |
| abnormal-report score, P4FCT fold 0 (SD) | – | +2.25 [+1.52, +2.97] | < 0.001 |
| abnormal-report score, P4FCT fold 0 (SD) | own age gap | +2.20 [+1.45, +2.94] | < 0.001 |
| abnormal-report score, P4FCT fold 0 (SD) | ln(theta / alpha) | +1.02 [+0.31, +1.73] | 0.005 |
| abnormal-report score, P4FCT fold 0 (SD) | own age gap + ln(theta / alpha) | +0.93 [+0.24, +1.63] | 0.009 |
| dementia score, P4FCT fold 0 (SD) | – | +1.16 [+0.67, +1.65] | < 0.001 |
| dementia score, P4FCT fold 0 (SD) | own age gap | +0.88 [+0.48, +1.28] | < 0.001 |
| dementia score, P4FCT fold 0 (SD) | ln(theta / alpha) | +1.01 [+0.43, +1.58] | < 0.001 |
| dementia score, P4FCT fold 0 (SD) | own age gap + ln(theta / alpha) | +0.70 [+0.25, +1.14] | 0.003 |
| age gap, P4FCT fold 0 (years) | – | +5.02 [+0.50, +9.53] | 0.030 |
| age gap, P4FCT fold 0 (years) | abnormal-report score | +4.22 [−0.80, +9.25] | 0.098 |
| age gap, P4FCT fold 0 (years) | dementia score | −0.16 [−4.36, +4.03] | 0.94 |
| age gap of P4Fens + REVEens (years) | – | +5.34 [+1.19, +9.50] | 0.012 |
| age gap of P4Fens + REVEens (years) | abnormal-report score, P4FC fold 0 | +3.23 [−1.59, +8.05] | 0.19 |
| age gap of P4Fens + REVEens (years) | dementia score, P4FC fold 0 | +1.06 [−3.06, +5.17] | 0.61 |
| age gap of P4Fens + REVEens (years) | abnormal-report score, P4FCT fold 0 | +3.81 [−1.01, +8.63] | 0.12 |
| age gap of P4Fens + REVEens (years) | dementia score, P4FCT fold 0 | +0.78 [−3.36, +4.91] | 0.71 |

## 5. Reading

What the check shows:

1. **A dementia gap exists when the comparison is clean.** With a clinical diagnosis and controls from the
   same clinic, device and protocol, the plain models put Alzheimer's disease 5 to 7 years above the
   controls. The hospital data give 2 to 3 years for a dementia code against other patients. The size of
   the gap follows from who is compared with whom. None of the training variants tried so far (label
   injection, a healthy-anchored scale, healthy-only training) produced a larger one.
2. **It is a group shift.** The gap separates the groups by about two thirds of the controls' spread, and
   single people scatter by 9 to 13 years around their group. A simple spectral ratio separates the groups
   about twice as well.
3. **No grading by the score is visible, and none can be excluded.** The estimate is slightly negative;
   the interval allows anything between about −1 and +0.7 years per point, which contains the proportional
   reading. The same is true for the tiers.
4. **The recordings themselves show little grading.** Slowing is clearly present in the patients and is not
   related to their score. Part of the reason may be the cohort: 52 of the 59 patients score between 14
   and 24, a single MMSE score is a coarse measure of the disease stage, and there are 59 patients.
5. **A diagnosis output reads these patients better than the age gap.** The abnormal-report score of the
   pathology head separates them from the controls better than the same model's age gap (Table 4.2); it
   reads slowing and something beyond the theta / alpha ratio. The dementia score separates them about as
   well as that ratio. It accounts for the whole difference in age gap between patients and controls, while
   the gap accounts for a quarter to a third of the score's difference (Table 4.7).
6. **The dementia output and the age gap are close relatives.** At a given age, the people the head rates
   as dementia-like are the people the age models rate as old, in the healthy controls too (partial
   correlation 0.7 to 0.8; Table 4.6). This fits the finding on the hospital data that an age head treats a
   dementia code as information about age (`docs/status_cascade.md`, Section 6).
7. **No read-out is graded by the MMSE score here.** This holds for the gap, the slowing measures and both
   scores. For the scores the cohort is large enough to reject a growth in proportion to the points lost
   (Table 4.5): they say whether a person is a patient, not how far the disease has gone.

What it does not show:

- It does not show that the gap is unrelated to disease stage. A cohort of this size cannot.
- It does not validate the gap in absolute terms. Every group is predicted too young here, so "healthy =
  gap of zero" does not hold in this cohort; only the difference between its groups is interpretable.
- The patients and controls may differ in more than the disease (alertness, medication). A comparison
  inside one clinic removes the recording chain, not these.
- An area of 0.85 against the healthy controls of one clinic is not a diagnostic accuracy. The
  abnormal-report score cannot tell a dementia from another cause of an abnormal EEG, and the dementia
  probability stays below 0.1 on average in the patients.
- The two models with a pathology head share recipe, training fold and head design. They are a repeat of
  each other, not independent evidence, and no ensemble or other model with a pathology head was scored.

## 6. Decision and next steps

- **No training run follows.** Nothing here supports another variant of training for a larger dementia
  gap, and the healthy-trained model stays not adopted.
- **The severity question stays open for lack of data, not for lack of a model.** Deciding it needs
  roughly 350 patients with a severity score, or a cohort with ordered stages.

- **For a pathology read-out, the pathology head goes next to the age gap.** On this cohort the head's
  scores hold what the gap says about the patients and more (Section 4). This is the first test of the
  "diagnosis score next to the age gap" left open in `docs/healthy_scale_followup.md`, and it supports it.
  It rests on one cohort of 88 people and two fold-0 models.

Done:

1. **The diagnosis score on AHEPA** (16 Dec, Section 4, inference only). The scores separate the patients
   better than the gap and are not graded by the MMSE score.

Proposed, not started:

2. **A larger dementia cohort with severity information.** Two candidates, both found on PubMed and not yet
   checked for access terms or recording details: the BrainLat dataset, 780 participants with Alzheimer's
   disease, behavioural-variant frontotemporal dementia and other diseases and 250 controls, with cognitive
   assessments and resting EEG (Prado et al. 2023,
   [doi:10.1038/s41597-023-02806-8](https://doi.org/10.1038/s41597-023-02806-8)), and CAUEEG, a hospital
   EEG dataset with the ordered labels normal, mild cognitive impairment and dementia (Kim et al. 2023,
   [doi:10.1016/j.neuroimage.2023.120054](https://doi.org/10.1016/j.neuroimage.2023.120054)). Either would
   go through the onboarding steps of the `onboard-eeg-dataset` skill as a test-only cohort.

## 7. Reproduction

Table 7.1 lists the files.

```bash
scripts/external_runs/ahepa_severity.sh score     # ten fold models + P4FR / P4FH, then the two models with a
                                                  # pathology head (--class-probs); about 3 min on the GPU
scripts/external_runs/ahepa_severity.sh tables    # scripts/ahepa_severity.py: tables, figures, tables.md
pytest tests/test_ahepa_severity.py               # the estimators on a synthetic cohort with a planted slope
pytest tests/test_external_eval.py -k class_probabilities   # class probabilities of a recording-level model
```

### Table 7.1. Files

| file | content |
|---|---|
| `scripts/ahepa_severity.py` | Eqs. (2.1)–(2.14) and (4.1)–(4.4), the tables and the four figures |
| `scripts/eval_age_by_cohort.py --class-probs` | the class probabilities of a multi-task model per recording, for window and recording-level models |
| `scripts/external_runs/ahepa_severity.sh` | scoring and the analysis in one runner |
| `tests/test_ahepa_severity.py` | planted slope, step, model difference and score separation are recovered; band powers; Eq. (4.3); the command line |
| `docs/data/external_eval/ahepa/severity/*.csv` | one file per table, named in the table headings (`score_*.csv` = Section 4); `tables.md` = the tables as shown here |
| `docs/figures/ahepa_severity/*.png` | Figures 3.1, 3.2, 4.1 and 4.2 |
| `/data/runs/heedb/external_eval/ahepa_severity_models.json` | predictions of every model per recording (outside git) |
| `/data/runs/heedb/external_eval/ahepa_all_status.json` | age predictions and class probabilities of the two models with a pathology head (outside git) |
