# P4F ablations on fold 0: pretrained weights, frozen encoder, attention, age-bias correction and rejection

Interactive version (dashboard, Tables 1–8): https://claude.ai/artifact/SJmE52BMS3rGuGrsN8drwV.
Aggregates in `docs/data/p4f_ablation/` (Section 8); runs of 17–19 Dec 2026.

The question: how much of P4F_LN_L1 (the best single LaBraM model: P4's phased attention-MIL recipe
plus the handcrafted window features with a layer-normalised feature part, `docs/window_features.md`)
comes from the pretrained LaBraM weights, and how much from fine-tuning the encoder? Two one-change
ablations on fold 0 of the same cross-validation split, against P4F_LN_L1 fold 0 (Section 1), scored
in the reports' units (Section 2), with the attention over windows (Section 4) and, for P4F_L1 /
P4F_LN_L1 and the 5-fold P4Fens, the reports' quadratic age-bias correction and confidence-based
rejection (Section 6).

## 1. Runs

### Table 1.1. Configurations

All runs: P4 recipe (`PHASED4` of `scripts/mil_runs/submit_grid.sh`: 8 window epochs, epoch 8 =
attention pool only with encoder and head frozen, 8 joint bag epochs; 17 epochs, lr 2.8e-4, warm-up 3),
fold 0 of `/data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/cv_split.json` (md5 identical in every run),
best epoch selected on validation MAE. *From scratch* (`P4F_LN_SCR_L1`, local launcher
`scripts/mil_runs/run_local_p4f_ablation.sh`, `ABL=scratch`) starts from random weights
(`finetune_checkpoint.finetune=` empty) and turns layer-wise LR decay off (1.0), otherwise the lower
random blocks would train at under 1 % of the learning rate. *Frozen encoder* (`P4F_LN_FRZ_L1`,
SageMaker job `labram-mil-p4f-ln-frz-l1-f0-fold-0-2026-12-17-20-00-55-975`, entry in `submit_grid.sh`)
keeps labram-base fixed, including the final norm feeding the class token, and trains only
`model.trainable_prefixes=["head.","mil.","window_feat."]`: 292,297 of 6,112,233 weights (head 265,
feature projection 257,984, attention pool 34,048). Hours = training time; val / test MAE = as logged at
the best epoch (all ages, per recording; Section 3 uses the report units).

| Run | Start weights | Encoder | Feature norm | Layer decay | Trained weights | Hardware | Hours | Best epoch | Val MAE | Test MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P4F_L1 | labram-base | all layers | none | 0.65 | 6.1 M (all) | local A10G | 14.4 | 15 | 6.39 | 5.91 |
| P4F_LN_L1 (reference) | labram-base | all layers | layer norm | 0.65 | 6.1 M (all) | SageMaker ml.g5.2xlarge, spot | 22.3 | 15 | 6.38 | 5.87 |
| P4F_LN_SCR_L1 | random (no LaBraM weights) | all layers | layer norm | 1.0 (off) | 6.1 M (all) | local A10G | 13.7 | 16 | 6.96 | 6.44 |
| P4F_LN_FRZ_L1 | labram-base | frozen: only head, pool, feature projection train | layer norm | 0.65 | 0.29 M of 6.1 M | SageMaker ml.g5.4xlarge | 14.3 | 16 | 7.44 | 6.97 |

## 2. Metrics and units

Adults only. One unit per recording on the hospital test split (Harvard + Temple), one per session
(mean of its files' predictions) on TDBRAIN and Dortmund, one per recording on LEMON, SRM, CHBP
(`scripts/tech_report_fm_tables.py::sessions`). For unit $u$ with real age $y_u$ and prediction
$\hat y_u$ (years), over a set $S$ of $n$ units:

$$ \mathrm{MAE}(S) = \frac{1}{n}\sum_{u \in S} \lvert \hat y_u - y_u \rvert \tag{2.1} $$

$$ \Delta_{A,B}(S) = \frac{1}{n}\sum_{u\in S}\left(\lvert \hat y^{A}_u - y_u\rvert - \lvert \hat y^{B}_u - y_u\rvert\right) \tag{2.2} $$

$$ \bar g(S) = \frac{1}{n}\sum_{u\in S} (\hat y_u - y_u) \tag{2.3} $$

Eq. (2.2) is the paired change of model $A$ against $B$ on the same units (positive = $A$ worse), with
a 95 % interval from 2,000 bootstrap resamples of people (`labram/eval/fm_compare.py::compare`, via
`scripts/feature_pair_compare.py`); Eq. (2.3) is the mean signed error. Sets below 30 units or 10
people are suppressed (`fm_compare.MIN_N`, `MIN_SUBJECTS`). One run per configuration: reruns of the
same recipe differ by up to 0.1–0.2 y per group (`docs/age_gap_penalty_results.md`), so small
differences are noise even when an interval excludes 0.

## 3. Results by set

### Table 3.1. MAE by set and report group

MAE, Eq. (2.1), years. *P4* = P4_L1 fold 0 (no window features); *P4, equal weights* = that model
with its learned attention replaced by equal weights (mean of its window predictions; same encoder and
head, not retrained). Bold: the row's lowest MAE and every MAE within 0.10 y of it.

| Set | Units | People | P4 | P4, equal weights | P4F_L1 | P4F_LN_L1 | From scratch | Frozen encoder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Test split, all | 7,610 | 6,133 | 6.05 | 6.67 | **5.91** | **5.86** | 6.44 | 6.97 |
| Harvard, all | 7,338 | 5,884 | 6.05 | 6.68 | **5.91** | **5.86** | 6.43 | 6.96 |
| &nbsp;&nbsp;normal report | 1,518 | 1,413 | **5.71** | 6.72 | **5.71** | **5.61** | 6.36 | 6.77 |
| &nbsp;&nbsp;abnormal report | 2,253 | 1,818 | 6.62 | 7.32 | **6.52** | **6.44** | 6.86 | 7.30 |
| &nbsp;&nbsp;no report | 3,567 | 2,976 | 5.82 | 6.26 | **5.61** | **5.60** | 6.20 | 6.83 |
| Temple, all | 272 | 249 | 6.15 | 6.27 | **5.86** | **5.89** | 6.56 | 7.03 |
| &nbsp;&nbsp;normal report | 149 | 147 | 4.65 | 4.75 | **4.51** | **4.47** | 5.45 | 5.61 |
| &nbsp;&nbsp;abnormal report | 123 | 102 | 7.97 | 8.11 | **7.49** | 7.61 | 7.91 | 8.74 |
| TDBRAIN (adults) | 1,113 | 1,062 | 5.00 | 4.99 | **4.79** | **4.77** | 5.82 | 6.15 |
| &nbsp;&nbsp;healthy controls | 179 | 179 | 4.93 | 4.95 | 5.12 | **4.77** | 6.13 | 6.60 |
| &nbsp;&nbsp;patients | 934 | 883 | 5.01 | 4.99 | **4.73** | **4.77** | 5.76 | 6.07 |
| LEMON | 214 | 214 | **4.73** | 5.18 | **4.65** | 4.81 | 6.69 | 7.03 |
| Dortmund | 816 | 608 | 4.59 | 4.61 | **4.46** | **4.53** | 5.39 | 5.98 |
| SRM | 152 | 110 | 5.01 | 4.91 | **4.71** | 4.96 | 6.44 | 7.38 |
| CHBP | 250 | 250 | 7.45 | 7.48 | 7.73 | **7.34** | 10.75 | 11.24 |

### Table 3.2. Paired change against P4F_LN_L1

$\Delta$, Eq. (2.2), years, against P4F_LN_L1 (last column: from scratch against frozen), with the
95 % interval over people.

| Set | P4 | P4F_L1 | From scratch | Frozen | Scratch − frozen |
|---|---:|---:|---:|---:|---:|
| Test split, all | +0.19 [+0.12, +0.25] | +0.05 [−0.01, +0.10] | +0.58 [+0.48, +0.68] | +1.10 [+0.98, +1.22] | −0.53 [−0.60, −0.45] |
| Harvard, all | +0.18 [+0.12, +0.26] | +0.05 [−0.00, +0.11] | +0.57 [+0.48, +0.67] | +1.10 [+0.98, +1.22] | −0.53 [−0.61, −0.45] |
| &nbsp;&nbsp;normal report | +0.11 [−0.01, +0.23] | +0.10 [+0.01, +0.19] | +0.75 [+0.56, +0.95] | +1.16 [+0.92, +1.40] | −0.41 [−0.56, −0.26] |
| &nbsp;&nbsp;abnormal report | +0.18 [+0.04, +0.33] | +0.08 [−0.05, +0.21] | +0.42 [+0.21, +0.62] | +0.86 [+0.62, +1.09] | −0.44 [−0.59, −0.29] |
| &nbsp;&nbsp;no report | +0.22 [+0.12, +0.32] | +0.01 [−0.06, +0.09] | +0.60 [+0.45, +0.74] | +1.23 [+1.06, +1.41] | −0.63 [−0.75, −0.52] |
| Temple, all | +0.26 [−0.11, +0.61] | −0.04 [−0.31, +0.22] | +0.67 [+0.12, +1.18] | +1.14 [+0.58, +1.68] | −0.47 [−0.83, −0.12] |
| &nbsp;&nbsp;normal report | +0.18 [−0.20, +0.57] | +0.04 [−0.26, +0.33] | +0.97 [+0.43, +1.51] | +1.14 [+0.52, +1.74] | −0.17 [−0.52, +0.20] |
| &nbsp;&nbsp;abnormal report | +0.36 [−0.27, +0.98] | −0.12 [−0.60, +0.32] | +0.30 [−0.70, +1.30] | +1.13 [+0.19, +2.09] | −0.83 [−1.45, −0.25] |
| TDBRAIN (adults) | +0.23 [+0.08, +0.38] | +0.02 [−0.10, +0.14] | +1.05 [+0.79, +1.30] | +1.38 [+1.09, +1.65] | −0.33 [−0.48, −0.19] |
| &nbsp;&nbsp;healthy controls | +0.16 [−0.23, +0.57] | +0.35 [−0.01, +0.69] | +1.36 [+0.74, +2.01] | +1.83 [+1.10, +2.55] | −0.47 [−0.85, −0.09] |
| &nbsp;&nbsp;patients | +0.24 [+0.08, +0.41] | −0.04 [−0.16, +0.08] | +0.99 [+0.71, +1.28] | +1.29 [+1.01, +1.60] | −0.31 [−0.46, −0.15] |
| LEMON | −0.08 [−0.47, +0.32] | −0.16 [−0.44, +0.09] | +1.88 [+1.34, +2.47] | +2.22 [+1.65, +2.87] | −0.34 [−0.63, −0.04] |
| Dortmund | +0.05 [−0.13, +0.23] | −0.07 [−0.19, +0.04] | +0.86 [+0.61, +1.10] | +1.45 [+1.14, +1.75] | −0.59 [−0.76, −0.42] |
| SRM | +0.05 [−0.57, +0.69] | −0.25 [−0.70, +0.19] | +1.48 [+0.48, +2.48] | +2.42 [+1.34, +3.51] | −0.93 [−1.50, −0.39] |
| CHBP | +0.11 [−0.46, +0.71] | +0.39 [−0.29, +1.06] | +3.41 [+2.32, +4.45] | +3.90 [+2.83, +4.90] | −0.49 [−1.15, +0.15] |

Training without the LaBraM weights costs +0.58 y on the test split (Table 3.2), +0.9 to +3.4 y on
the external cohorts (CHBP most); freezing the encoder costs +1.10 y on test and +1.4 to +3.9 y
externally, so from scratch beats frozen on every set (−0.53 y on test). Both ablations are also worse
than P4 without features on every set except Temple's 123 abnormal reports (from scratch −0.06 y
against P4): the pretrained weights and fine-tuning each matter more than the features. The layer norm on the features (P4F_L1 vs P4F_LN_L1) is level (+0.05 y on test).

## 4. Attention over windows

The attention pool scores each window's vector $h_k$ (class token, 200 values, joined to the 64
projected features), $s_k = w^{\top}\tanh(V h_k)$, $\alpha_k = \operatorname{softmax}_k(s_k)$, and
predicts from $z=\sum_k \alpha_k h_k$ (`mil.pool=gated mil.gated=false mil.score_input=h`, 128
hidden units, entropy regulariser 0.01). Per recording $r$ with $n_r = 30$ evaluation windows
(first 5 min after 60 s trims), window predictions $p_k$ and window errors $e_k = \lvert p_k - y_r\rvert$:

$$ n_{\mathrm{eff}} = \Big(\sum_k \alpha_k^2\Big)^{-1}, \qquad H = -\frac{\sum_k \alpha_k \log \alpha_k}{\log n_r} \tag{4.1} $$

$$ \mathrm{Gain} = \mathrm{MAE}_{\text{equal}} - \mathrm{MAE}_{\text{weighted}}, \quad \hat y^{\text{equal}}_r = \frac{1}{n_r}\sum_k p_k, \quad \hat y^{\text{weighted}}_r = \frac{\sum_k \alpha_k p_k}{\sum_k \alpha_k} \tag{4.2} $$

$$ \rho_r = \operatorname{Spearman}_k(\alpha_k, e_k) \tag{4.3} $$

### Table 4.1. What the attention learned

Test split at each run's best epoch, from the saved per-window weights (`analysis/test_bag_weights_epoch<best>.parquet`,
7,612 recordings, all ages). $n_{\mathrm{eff}}$, $H$ (Eq. 4.1), $n\cdot\max\alpha$, $\rho$ (Eq. 4.3)
and the SD of the window predictions are medians over recordings; *ρ < 0* = share of recordings with
$\rho_r<0$ (attention on the more accurate windows); MAEs and Gain from Eq. (4.2).

| Run | Epoch | n_eff (of 30) | H | n·max α | MAE weighted | MAE equal | Gain | ρ(α, error) | ρ < 0, % | SD windows, y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P4F_L1 | 15 | 25.2 | 0.967 | 1.94 | 5.91 | 6.54 | 0.63 | −0.17 | 62 | 6.75 |
| P4F_LN_L1 (reference) | 15 | 25.3 | 0.968 | 1.89 | 5.87 | 6.50 | 0.63 | −0.15 | 60 | 6.62 |
| P4F_LN_SCR_L1 | 16 | 23.5 | 0.954 | 2.17 | 6.44 | 7.53 | 1.09 | −0.24 | 63 | 7.11 |
| P4F_LN_FRZ_L1 | 16 | 24.0 | 0.957 | 2.06 | 6.97 | 8.13 | 1.16 | −0.25 | 65 | 6.92 |

The attention stays broad (24–25 of 30 effective windows) but is worth 0.63 y in the reference and
about 1.1 y in the ablations, whose windows disagree more. Replacing P4's learned weights with equal
weights costs +0.62 y on test (Table 3.1, *P4, equal weights*), almost all on Harvard (+0.63; normal
reports +1.00), +0.12 on Temple, +0.44 on LEMON and is level elsewhere.

## 5. Learning curves

### Table 5.1. Validation MAE at selected epochs

Validation MAE (years) per epoch, from each run's `log.txt`; every epoch and the test and
training-sample MAE in `docs/data/p4f_ablation/curves.csv`. Epochs 0–7 window phase, 8 pool only,
9–16 joint bag phase. P4F_LN_L1 has no epoch 3 (spot interruption). *P4, equal weights* from P4's
saved per-window validation predictions (to epoch 14).

| Epoch | Phase | P4F_LN_L1 | P4F_L1 | From scratch | Frozen | P4 | P4, equal weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | window | 9.02 | 9.17 | 9.51 | 9.53 | 9.52 | 9.57 |
| 4 | window | 8.04 | 7.55 | 9.09 | 9.14 | 8.67 | 8.71 |
| 7 | window | 7.76 | 7.61 | 8.57 | 9.09 | 7.69 | 7.68 |
| 8 | pool only | 6.83 | 6.87 | 7.57 | 8.20 | 7.05 | 7.68 |
| 9 | joint | 6.62 | 6.77 | 7.41 | 8.36 | 6.71 | 7.15 |
| 12 | joint | 6.41 | 6.41 | 7.06 | 7.77 | 6.65 | 7.15 |
| 15 | joint | 6.38 | 6.39 | 6.97 | 7.47 | 6.59 | — |
| 16 | joint | 6.38 | 6.40 | 6.96 | 7.44 | 6.60 | — |

Both ablations had their best validation epoch at the last epoch, with last gains of 0.01–0.03 y at
an annealed learning rate: no meaningful headroom.

## 6. Quadratic age-bias correction and rejection by confidence

**Quadratic correction** (the reports' quad-norm, Gemein et al.; `fm_compare.gemein`,
`bias_curve`): with $g = \hat y - y$ the gap,

$$ (q_2,q_1,q_0) = \arg\min \sum_{v \in \mathcal{F}} \big(g_v - q_2 y_v^2 - q_1 y_v - q_0\big)^2, \qquad \hat y^{\text{corr}}_u = \hat y_u - (q_2 y_u^2 + q_1 y_u + q_0) \tag{6.1} $$

($\mathtt{np.polyfit}$, degree 2), applied per recording before sessions are averaged. The fit set
$\mathcal F$ = the normal-report recordings (all ages) of the validation predictions: for a fold-0
model its own validation fold (4,927 recordings); for P4Fens the five validation folds, each scored
by the fold model that held it out (25,058; this reproduces the reports' quad-norm column for
P4Fens exactly). The curves subtract +3.5 / +2.9 / +3.7 y at age 20, +1.4 / +1.5 / +1.5 at 45 and
−4.1 / −4.1 / −4.6 at 70 (P4F_L1 / P4F_LN_L1 / P4Fens; `bias_reject_fit.csv`, `bias_reject_ens_fit.csv`).

**Rejection** (`scripts/confidence_thresholds.py`): with $a_k = \alpha_k/\sum_j \alpha_j$,

$$ s_r = \sqrt{\textstyle\sum_k a_k (p_k - \hat y_r)^2}, \qquad \text{reject } r \iff s_r > \theta \tag{6.2} $$

$$ \theta = \arg\min_{t:\ \lvert\{v: s_v \le t\}\rvert \ge 0.83\,N_{\text{val}}} \mathrm{MAE}\{v \in \text{val}: s_v \le t\} \tag{6.3} $$

over the adult validation recordings ($N_{\text{val}}$; `choose_theta`), then applied unchanged to test
and external data. P4Fens uses the mean of the five fold models' $s_r$, $\theta$ fitted on the pooled
out-of-fold validation recordings (95,014) with each fold model's own $s_r$. $\theta$ = 7.40 / 7.37 /
7.30 y, keeping 83 % of validation. A session is kept when at least one of its files is. *Kept* =
kept share of the units. Each model rejects its own recordings, so rejection columns are MAEs on
different, smaller sets. Both = Eq. (6.1) on the units kept by Eq. (6.2).

### Table 6.1. P4F_L1 and P4F_LN_L1 by age band

MAE, Eq. (2.1), of the fold-0 models; the hospital test split and the four external cohorts
TDBRAIN, LEMON, Dortmund, SRM pooled (`tech_report_fm_tables.band_sets`). Bold as in Table 3.1, over
the eight MAE columns.

|  | Units | As pred. P4F | As pred. P4F_LN | Quad P4F | Quad P4F_LN | Reject P4F | Reject P4F_LN | Both P4F | Both P4F_LN | Kept % P4F | Kept % P4F_LN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Hospital test split (Temple + Harvard)* |  |  |  |  |  |  |  |  |  |  |  |
| 18–29 | 1,246 | 4.39 | 4.28 | 3.88 | 4.10 | 3.61 | **3.39** | **3.32** | 3.44 | 91 | 90 |
| 30–39 | 846 | 5.94 | 6.03 | 5.97 | 6.06 | **5.44** | 5.60 | 5.83 | 5.99 | 81 | 79 |
| 40–49 | 899 | 6.46 | 6.62 | 6.25 | 6.38 | 6.28 | 6.55 | **6.08** | 6.32 | 74 | 72 |
| 50–59 | 1,212 | **5.96** | **5.93** | 6.05 | **6.00** | **5.93** | **6.02** | 6.05 | 6.11 | 73 | 73 |
| 60–69 | 1,456 | 5.76 | 5.70 | 6.09 | 6.05 | **5.47** | **5.44** | 6.07 | 6.02 | 81 | 82 |
| 70+ | 1,951 | 6.70 | 6.53 | 5.30 | 5.19 | 6.16 | 6.04 | 5.18 | **5.06** | 88 | 90 |
| all ages | 7,610 | 5.91 | 5.86 | 5.52 | 5.54 | 5.47 | 5.45 | **5.30** | **5.33** | 82 | 82 |
| *External cohorts pooled (TDBRAIN, LEMON, Dortmund, SRM)* |  |  |  |  |  |  |  |  |  |  |  |
| 18–29 | 554 | 3.47 | 3.62 | 3.27 | 3.42 | **3.18** | 3.27 | **3.16** | **3.22** | 97 | 97 |
| 30–39 | 413 | **4.51** | 4.72 | 4.91 | 4.92 | **4.49** | 4.63 | 5.00 | 5.06 | 97 | 96 |
| 40–49 | 403 | **5.28** | **5.31** | **5.36** | **5.27** | 5.44 | 5.44 | 5.54 | 5.46 | 95 | 94 |
| 50–59 | 459 | **4.72** | **4.68** | **4.67** | **4.64** | 4.79 | 4.81 | 4.76 | 4.78 | 96 | 96 |
| 60–69 | 331 | 5.21 | 5.17 | **4.58** | 4.71 | 4.99 | 5.09 | **4.50** | 4.77 | 97 | 96 |
| 70+ | 135 | 6.54 | 6.22 | **4.93** | 4.98 | 6.22 | 6.00 | **4.86** | 4.97 | 95 | 95 |
| all ages | 2,295 | 4.66 | 4.70 | **4.50** | **4.54** | **4.57** | 4.62 | **4.52** | **4.58** | 96 | 96 |

### Table 6.2. P4F_L1 and P4F_LN_L1 by set

As Table 6.1, with the sets of Table 3.1.

|  | Units | As pred. P4F | As pred. P4F_LN | Quad P4F | Quad P4F_LN | Reject P4F | Reject P4F_LN | Both P4F | Both P4F_LN | Kept % P4F | Kept % P4F_LN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Hospital test split* |  |  |  |  |  |  |  |  |  |  |  |
| Test split, all | 7,610 | 5.91 | 5.86 | 5.52 | 5.54 | 5.47 | 5.45 | **5.30** | **5.33** | 82 | 82 |
| Harvard, all | 7,338 | 5.91 | 5.86 | 5.53 | 5.55 | 5.46 | 5.45 | **5.30** | **5.34** | 82 | 82 |
| &nbsp;&nbsp;normal report | 1,518 | 5.71 | 5.61 | 5.28 | 5.28 | 5.26 | 5.22 | **5.04** | **5.10** | 82 | 81 |
| &nbsp;&nbsp;abnormal report | 2,253 | 6.52 | 6.44 | 6.07 | 6.08 | 6.04 | 5.93 | **5.83** | **5.81** | 81 | 81 |
| &nbsp;&nbsp;no report | 3,567 | 5.61 | 5.60 | 5.29 | 5.33 | 5.19 | 5.25 | **5.08** | **5.15** | 83 | 83 |
| Temple, all | 272 | 5.86 | 5.89 | 5.41 | 5.27 | 5.65 | 5.51 | 5.25 | **4.99** | 90 | 92 |
| &nbsp;&nbsp;normal report | 149 | 4.51 | 4.47 | 4.42 | **4.26** | 4.50 | 4.52 | 4.43 | **4.30** | 95 | 96 |
| &nbsp;&nbsp;abnormal report | 123 | 7.49 | 7.61 | 6.61 | 6.50 | 7.19 | 6.83 | 6.36 | **5.91** | 85 | 87 |
| *External cohorts* |  |  |  |  |  |  |  |  |  |  |  |
| TDBRAIN (adults) | 1,113 | **4.79** | **4.77** | **4.81** | **4.77** | **4.75** | **4.75** | 4.87 | 4.88 | 97 | 97 |
| &nbsp;&nbsp;healthy controls | 179 | 5.12 | **4.77** | 5.13 | 4.83 | 4.97 | **4.71** | 5.20 | 4.96 | 95 | 95 |
| &nbsp;&nbsp;patients | 934 | **4.73** | **4.77** | **4.75** | **4.76** | **4.71** | **4.76** | **4.81** | 4.86 | 97 | 97 |
| LEMON | 214 | 4.65 | 4.81 | 4.02 | 4.24 | 4.12 | 4.11 | **3.73** | **3.80** | 91 | 87 |
| Dortmund | 816 | 4.46 | 4.54 | **4.16** | **4.21** | 4.44 | 4.59 | **4.21** | 4.33 | 99 | 100 |
| SRM | 152 | 4.71 | 4.96 | 4.71 | 5.04 | **4.49** | **4.45** | 4.65 | 4.75 | 85 | 81 |
| CHBP | 250 | 7.73 | 7.34 | 7.78 | **6.97** | 7.51 | 7.51 | 7.75 | 7.42 | 80 | 72 |

### Table 6.3. P4Fens by age band

The 5-fold P4F_LN_L1 ensemble (mean of the fold models, the reports' P4Fens), scored on the test split
and the external cohorts only.

|  | Units | As predicted | Quadratic | Rejection | Both | Kept, % |
|---|---:|---:|---:|---:|---:|---:|
| *Hospital test split (Temple + Harvard)* |  |  |  |  |  |  |
| 18–29 | 1,246 | 4.35 | 4.00 | **3.54** | **3.45** | 91 |
| 30–39 | 846 | 5.76 | 5.79 | **5.18** | 5.64 | 80 |
| 40–49 | 899 | 6.33 | **6.13** | 6.25 | **6.08** | 73 |
| 50–59 | 1,212 | **5.65** | 5.77 | **5.75** | 5.92 | 73 |
| 60–69 | 1,456 | 5.48 | 5.93 | **5.27** | 5.97 | 83 |
| 70+ | 1,951 | 6.71 | **5.19** | 6.27 | **5.09** | 91 |
| all ages | 7,610 | 5.77 | 5.41 | 5.40 | **5.24** | 83 |
| *External cohorts pooled (TDBRAIN, LEMON, Dortmund, SRM)* |  |  |  |  |  |  |
| 18–29 | 554 | 3.56 | 3.42 | **3.26** | **3.25** | 98 |
| 30–39 | 413 | **4.39** | 4.87 | **4.36** | 5.00 | 97 |
| 40–49 | 403 | **5.12** | **5.20** | 5.37 | 5.46 | 95 |
| 50–59 | 459 | **4.62** | **4.52** | **4.61** | **4.57** | 97 |
| 60–69 | 331 | 5.12 | **4.45** | 4.92 | **4.45** | 96 |
| 70+ | 135 | 6.59 | 4.53 | 6.22 | **4.36** | 96 |
| all ages | 2,295 | 4.60 | **4.43** | **4.51** | **4.45** | 96 |

### Table 6.4. P4Fens by set

|  | Units | As predicted | Quadratic | Rejection | Both | Kept, % |
|---|---:|---:|---:|---:|---:|---:|
| *Hospital test split* |  |  |  |  |  |  |
| Test split, all | 7,610 | 5.77 | 5.41 | 5.40 | **5.24** | 83 |
| Harvard, all | 7,338 | 5.76 | 5.42 | 5.39 | **5.25** | 83 |
| &nbsp;&nbsp;normal report | 1,518 | 5.56 | 5.18 | 5.15 | **5.01** | 82 |
| &nbsp;&nbsp;abnormal report | 2,253 | 6.34 | 5.96 | 5.93 | **5.76** | 82 |
| &nbsp;&nbsp;no report | 3,567 | 5.48 | 5.18 | 5.15 | **5.04** | 84 |
| Temple, all | 272 | 5.85 | 5.11 | 5.63 | **4.96** | 92 |
| &nbsp;&nbsp;normal report | 149 | 4.38 | **4.08** | 4.42 | **4.12** | 95 |
| &nbsp;&nbsp;abnormal report | 123 | 7.64 | 6.36 | 7.22 | **6.05** | 88 |
| *External cohorts* |  |  |  |  |  |  |
| TDBRAIN (adults) | 1,113 | **4.68** | 4.75 | **4.63** | 4.79 | 97 |
| &nbsp;&nbsp;healthy controls | 179 | 4.86 | 4.97 | **4.54** | 4.79 | 96 |
| &nbsp;&nbsp;patients | 934 | **4.64** | **4.71** | **4.65** | 4.79 | 97 |
| LEMON | 214 | 4.77 | 3.98 | 4.16 | **3.66** | 91 |
| Dortmund | 816 | 4.42 | **4.03** | 4.44 | 4.14 | 100 |
| SRM | 152 | 4.70 | 4.82 | **4.40** | 4.70 | 84 |
| CHBP | 250 | 7.61 | 6.97 | 7.48 | **6.77** | 75 |

The two fold-0 models stay within about 0.1–0.3 y of each other under every condition (Tables 6.1,
6.2). On the hospital test split, correction and rejection add up: P4Fens 5.77 → 5.41 (quad) /
5.40 (reject, 83 % kept) / 5.24 (both) (Table 6.4). The correction gains sit at the age extremes
(70+: 6.70 → 5.19, Table 6.3) and cost 0.1–0.5 y at 50–69. Fitted on normal reports only, it leaves
patients their clinical gap: the test-split mean signed error, Eq. (2.3), rises from −0.14 to +1.30 y
for P4Fens (+2.37 y in Harvard abnormal reports; `bias_ENS_*` columns of the CSVs). Rejection removes
17–18 % on the test split, most at 40–59 (73 % kept), but only 3–4 % of the pooled external cohorts, 15–28 % on SRM and CHBP; externally it helps only
SRM clearly (P4Fens 4.70 → 4.40). On the external cohorts the
correction helps LEMON (P4Fens 4.77 → 3.98), Dortmund (4.42 → 4.03) and CHBP (7.61 → 6.97), and is level or
slightly worse on TDBRAIN and SRM, and it over-corrects the healthy 30–39-year-olds (pooled: 4.39 → 4.87).

## 7. Conclusions

1. The pretrained LaBraM weights are worth about 0.6 y on the test split and 0.9–3.4 y on external cohorts;
   fine-tuning the encoder is worth about 1.1 y on test and more externally. Neither the features nor
   the attention replace them; both ablations are worse than P4 without features on almost every set.
2. The layer norm on the features is level with no norm (P4F_L1 vs P4F_LN_L1), also after correction
   and rejection.
3. The learned attention over windows is worth about 0.6 y (P4 equal-weights control, P4F gain), more
   when the windows disagree.
4. Quad-norm plus rejection by window spread lowers P4Fens's test MAE from 5.77 to 5.24 y at 83 %
   coverage; the correction alone adds a +1.3 y mean bias on the patient-heavy test split, and
   rejection removes few external recordings and helps only SRM clearly.

## 8. Files and reproduction

`docs/data/p4f_ablation/` (aggregates only; per-recording predictions stay on the server under
`/data/runs/heedb/p4f_ablation/`, `/data/runs/heedb/feature_candidates/runs/P4F_LN_L1*`,
`/data/runs/heedb/mil_features/P4F_L1/`):

* `runs.csv` (Table 1.1), `ablation_by_group.csv` (Tables 3.1, 3.2: MAE and $\Delta$ with interval and
  verdict per set; built with `scripts/feature_pair_compare.py --run NAME=<eval dir> --contrast "A:B"`),
  `attention.csv` (Table 4.1), `curves.csv` (Table 5.1, all epochs, val / test / train sample);
* `bias_reject_bands.csv`, `bias_reject_sets.csv` (Tables 6.1, 6.2; `scripts/p4f_bias_reject.py`),
  `bias_reject_ens_bands.csv`, `bias_reject_ens_sets.csv` (Tables 6.3, 6.4;
  `scripts/p4f_bias_reject_ens.py`), the fitted curves and thresholds in `bias_reject_fit.csv`,
  `bias_reject_ens_fit.csv`. Columns `<model>_<condition>` = MAE, `bias_<model>_<condition>` = Eq. (2.3),
  `kept_<model>` = kept share; condition `none` / `quad` / `reject` / `quadrej`.

Runs: `scripts/mil_runs/run_local_p4f_ablation.sh` (`ABL=scratch` local, `ABL=frozen` the same
locally), `ONLY=P4F_LN_FRZ_L1 FOLD=0 SPOT=false WORKERS=24 scripts/mil_runs/submit_grid.sh`
(on-demand ml.g5.4xlarge); scoring with `scripts/mil_runs/eval_p4_features.sh`.
