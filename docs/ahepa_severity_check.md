# Does the brain-age gap grow with the severity of a diagnosed dementia? A check on the AHEPA clinic cohort

Branch `healthy-trained-age`, 15 Dec 2026. Analysis and inference only: no model was trained, tuned or
selected for it. It is the step left open in Section 7 of `docs/healthy_scale_followup.md` and Section 8.8
of `docs/healthy_trained_age.md`.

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

**Decision.** The plain model stays as it is; no training run follows from this check. Two inference-only
steps are proposed in Section 5, none started.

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
(`scripts/external_runs/ahepa_severity.sh score`).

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

## 4. Reading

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

What it does not show:

- It does not show that the gap is unrelated to disease stage. A cohort of this size cannot.
- It does not validate the gap in absolute terms. Every group is predicted too young here, so "healthy =
  gap of zero" does not hold in this cohort; only the difference between its groups is interpretable.
- The patients and controls may differ in more than the disease (alertness, medication). A comparison
  inside one clinic removes the recording chain, not these.

## 5. Decision and next steps

- **No training run follows.** Nothing here supports another variant of training for a larger dementia
  gap, and the healthy-trained model stays not adopted.
- **The severity question stays open for lack of data, not for lack of a model.** Deciding it needs
  roughly 350 patients with a severity score, or a cohort with ordered stages.

Proposed, none started:

1. **The diagnosis score on AHEPA.** The status head of the multi-task models gives a dementia probability
   per recording. Scoring it on AHEPA (inference only) would say whether an EEG diagnosis score separates
   these patients better than the gap and whether it is graded by MMSE. It is the first test of the
   "diagnosis score next to the age gap" left open in `docs/healthy_scale_followup.md`.
2. **A larger dementia cohort with severity information.** Two candidates, both found on PubMed and not yet
   checked for access terms or recording details: the BrainLat dataset, 780 participants with Alzheimer's
   disease, behavioural-variant frontotemporal dementia and other diseases and 250 controls, with cognitive
   assessments and resting EEG (Prado et al. 2023,
   [doi:10.1038/s41597-023-02806-8](https://doi.org/10.1038/s41597-023-02806-8)), and CAUEEG, a hospital
   EEG dataset with the ordered labels normal, mild cognitive impairment and dementia (Kim et al. 2023,
   [doi:10.1016/j.neuroimage.2023.120054](https://doi.org/10.1016/j.neuroimage.2023.120054)). Either would
   go through the onboarding steps of the `onboard-eeg-dataset` skill as a test-only cohort.

## 6. Reproduction

Table 6.1 lists the files.

```bash
scripts/external_runs/ahepa_severity.sh score     # ten fold models + P4FR / P4FH on AHEPA, about 2 min on the GPU
scripts/external_runs/ahepa_severity.sh tables    # scripts/ahepa_severity.py: tables, figures, tables.md
pytest tests/test_ahepa_severity.py               # the estimators on a synthetic cohort with a planted slope
```

### Table 6.1. Files

| file | content |
|---|---|
| `scripts/ahepa_severity.py` | Eqs. (2.1)–(2.14), the tables and the two figures |
| `scripts/external_runs/ahepa_severity.sh` | scoring and the analysis in one runner |
| `tests/test_ahepa_severity.py` | planted slope, step and model difference are recovered; band powers; the command line |
| `docs/data/external_eval/ahepa/severity/*.csv` | one file per table, named in the table headings; `tables.md` = the tables as shown here |
| `docs/figures/ahepa_severity/*.png` | Figures 3.1 and 3.2 |
| `/data/runs/heedb/external_eval/ahepa_severity_models.json` | predictions of every model per recording (outside git) |
