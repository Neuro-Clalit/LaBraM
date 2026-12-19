# Recording-level brain age from routine clinical EEG: attention pooling over a pre-trained encoder, handcrafted window features and zero-shot evaluation on four external cohorts

Technical report, working draft of 2026-12-19, written as the basis of a journal paper. Section 2 gives the main results, Sections 3 and 4 the data and the method, Section 5 the ablation studies and Section 6 further analyses; Section 8 states where every number comes from.

## Abstract

**Background.** The age predicted from a person's EEG, and its deviation from the chronological age (the brain-age gap), is studied as a marker of brain health. Published EEG brain-age models are trained and tested within single cohorts of a few hundred to a few thousand recordings and rarely transfer to other recording sites.

**Methods.** We fine-tune a pre-trained EEG encoder, LaBraM, for age regression on 103,117 routine clinical recordings of 71,656 adult patients from two hospital corpora, Temple (TUH) and Harvard (HEEDB). A recording is a bag of 10 s windows: an attention pool weights the windows into one recording-level prediction, and 4,028 handcrafted spectral, covariance and connectivity features of every window are joined to the encoder's window embedding (the model P4F). The five fold models of a subject-grouped cross-validation form an ensemble. A label-free confidence, from the spread of the window predictions and the disagreement of the fold models, allows selective prediction. Two other pre-trained encoders, REVE and CBraMod, are compared in the same pipeline.

**Results.** On held-out patients of the two corpora the P4F ensemble reaches a mean absolute error (MAE) of 5.77 years ($R^2 = 0.85$). Applied without any adaptation to four external cohorts of healthy volunteers and psychiatric outpatients it reaches 4.42 to 4.77 years ($R^2$ 0.80 to 0.91), below the best published result on Temple's normal recordings (4.38 against 6.60 years), TDBRAIN (4.68 against 4.95), LEMON (4.77 against 7.75, a model trained on LEMON) and the Dortmund Vital Study (4.42 against 7.69, the one zero-shot comparison). In ablations, the recording-level objective, the ensemble and the window features lower the in-domain MAE by 0.91, 0.15 and 0.17 years; on one fold, a layer norm on the projected features is worth 0.12 years, five further feature families at most 0.10 years and nothing beyond the layer norm, and training the encoder from scratch or freezing it costs 0.58 and 1.10 years. A REVE ensemble trained the same way is 0.13 years better in-domain and no better on any external cohort; the mean of both ensembles gains 0.21 years in-domain. Rejecting the 20 % least confident recordings lowers the error by 0.2 to 0.5 years on the external cohorts. In out-of-fold predictions for Harvard's patients, at the same age and sex, stroke looks 2.4 years and dementia 1.9 years older than a healthy reference group, and recordings with an abnormal EEG report 1.7 years older than those with a normal report; in a five-year follow-up a person's gap is stable (r = 0.78).

**Conclusions.** A recording-level objective on large clinical corpora gives brain-age estimates that transfer zero-shot to research cohorts recorded with other systems and in other populations. Fixed handcrafted features of each window add a small gain on top of a fine-tuned encoder; a second encoder adds more as an ensemble member than as a replacement.

## 1. Introduction

The brain age of a person is the age that a model predicts from a measurement of the brain; its difference from the chronological age, the brain-age gap, is studied as a summary marker of brain health [[1](#ref-1), [2](#ref-2)]. Structural MRI dominates the field. EEG is cheaper, part of routine clinical care and records brain function directly. In sleep EEG, patients with neurological or psychiatric disease show a mean excess brain age of about 4 years [[3](#ref-3)]. For resting and routine EEG, models are trained and tested within one cohort of a few hundred to a few thousand recordings [[4](#ref-4), [5](#ref-5), [6](#ref-6), [7](#ref-7), [8](#ref-8)]. Whether they transfer to other sites is rarely tested, and where it is, they degrade: networks trained on four datasets did not reach state-of-the-art accuracy on a fifth [[9](#ref-9)], a model trained on Temple reaches 7.7 to 9.9 years on external cohorts [[10](#ref-10)], and a Riemannian model needs an unsupervised re-centring of the target cohort to transfer [[11](#ref-11)].

EEG foundation models pre-train a transformer encoder on thousands of hours of unlabelled EEG and are then fine-tuned per task: LaBraM [[12](#ref-12)] by masked prediction of vector-quantised spectral codes in the manner of BEiT v2 [[13](#ref-13)], CBraMod [[14](#ref-14)] with attention separated across channels and time, and REVE [[15](#ref-15)] with the electrode positions encoded, so that any montage is accepted; LaBraM++ [[16](#ref-16)] revises LaBraM's input. As published, LaBraM is fine-tuned on single 10 s windows with a per-window loss (Section 1.1). Brain age, however, is a property of a recording, and a clinical use needs to know when a prediction can be trusted.

This report asks how far a recording-level fine-tuning of such encoders on large clinical corpora carries: how accurate it is on held-out hospital patients and, without any adaptation, on external cohorts recorded with other systems and in other populations; what each design choice contributes; where the prediction fails and why; and whether the brain-age gap it yields separates clinical groups.

### 1.1. Starting point: the LaBraM recipe and its limits

LaBraM [[12](#ref-12)] pre-trains a transformer encoder on unlabelled EEG in two steps. A neural tokenizer learns a vector-quantised codebook by reconstructing the Fourier amplitude and phase of 1 s patches. The encoder then learns by masked modelling to predict the codes of masked patches, in the manner of BEiT v2 [[13](#ref-13)]. For a downstream task the encoder is fine-tuned with a linear head. The published recipe for the Temple abnormal corpus (TUAB), as shipped in our repository (`finetune_tuab_paper.json`), is: the base model (12 blocks, width 200, 10 heads, 5.8 M parameters), 10 s windows of 23 channels at 200 Hz cut into 1 s patches, AdamW [[17](#ref-17)] with learning rate $5 \times 10^{-4}$, batch 64, 50 epochs, layer-wise learning-rate decay 0.65, weight decay 0.05, mean pooling of the patch tokens and a binary cross-entropy loss. The unit of training and of evaluation is the 10 s window.

For brain age this recipe has four limits. (i) Age is a property of the recording, but the loss and the metric are per window. (ii) The shipped TUAB split shares 16 subjects between train and validation. (iii) TUAB has about 2,100 training recordings, and a model of this size memorises them (Section 5). (iv) The input is used as recorded, in whatever reference the amplifier used. Table 1 sets the recipe against what this work does instead.

**Table 1.** The classical LaBraM fine-tuning recipe and this work.

| aspect | classical LaBraM (TUAB) | this work |
|---|---|---|
| target | normal / abnormal, per window | age in years, per recording, z-scored |
| training data | TUAB, about 2,100 recordings | Temple + Harvard, 84,891 training recordings (95,505 with validation, in five cross-validation folds) |
| split | shipped split (16 subjects shared) | patient-level, seeded; 5-fold subject-grouped CV |
| line removal | 50 Hz notch | spectrum interpolation at 50 and 60 Hz |
| input | as recorded, 23 channels | common average reference, 19 channels, missing channels left out |
| training unit | one 10 s window | a bag of eight windows of one recording |
| readout | mean of patch tokens, linear head | class token of each window, attention pooling over windows, linear head |
| handcrafted features | none | 4,028 fixed values per window, projected to 64 and joined to the class token (P4F, Section 4.4) |
| loss | binary cross-entropy | Huber on the z-scored age, plus attention-entropy, per-window and retention terms |
| schedule | 50 epochs, one phase | 17 epochs in three phases (window, attention only, joint) |
| prediction | one model, per window | mean of the five fold models, per recording |
| confidence | none | window spread, fold disagreement, learned score |
| evaluation | TUAB test, window accuracy | six cohorts, MAE per recording with a subject bootstrap |

### 1.2. Contributions

- **A recording-level brain-age model trained on 84,891 clinical recordings** (Section 4): attention pooling over 10 s windows, i.e. multiple-instance learning [[18](#ref-18)], trained in one phased run from the pre-trained encoder; handcrafted spectral, covariance and connectivity features of every window joined to the encoder's window embedding; and the five fold models of a subject-grouped cross-validation as an ensemble [[19](#ref-19)].
- **A zero-shot evaluation on four external cohorts** besides held-out hospital patients, with intervals that resample people, and a comparison with every published result that we found (Section 2). The P4F ensemble is below the best published MAE on all five test sets with a published result.
- **Ablations from the classical recipe to the final model** (Section 5): data, objective, training recipe, ensemble, window features and their configuration, and evaluation window, each with its measured effect; and a comparison of the encoder with two other pre-trained EEG encoders, REVE and CBraMod, in the same pipeline (Section 5.5).
- **A label-free per-recording confidence** for selective prediction (Section 6.2).
- **Clinical analyses of the brain-age gap**: diagnosis groups in two hospital corpora (Section 6.1), patients against controls in three clinic cohorts (Section 6.4) and a five-year follow-up (Section 6.5).

Section 2 gives the main results. Sections 3 and 4 describe the data and the method, Section 5 the ablation studies, and Section 6 the further analyses of clinical groups, confidence, age bias, clinic cohorts and the follow-up. Section 7 discusses the results, their relation to published work and their limits; Section 9 holds technical details and the full tables.

## 2. Main results

This section sets the report's model, the P4F ensemble, against the published state of the art (Section 2.2) and gives its accuracy and that of its predecessor P4 on the six test cohorts (Section 2.3). Section 2.1 introduces the models as far as needed to read the results; Section 4 defines them, Section 5 measures what each part contributes, and Section 2.4 lists the further findings.

### 2.1. The approach in brief

Figure 1 recalls LaBraM's pre-training and Figure 2 shows what this work adds after it. Every recording, training or test, goes through one preprocessing pipeline and is cut into 10 s windows of the 19 channels of the 10–20 system (Section 3.2). The pre-trained encoder maps each window to its class token; P4F joins 4,028 handcrafted features of the window to it (Section 4.4); an attention pool weights the windows of a recording, and a linear head predicts one age per recording (Section 4.3). Training is one run of 17 epochs from the pre-trained weights, in a window phase, an attention-only phase and a joint phase (Table 11). The five fold models of a subject-grouped cross-validation form an ensemble (Section 4.5). Two models are named throughout: **P4**, the LaBraM encoder with attention pooling, and **P4F**, P4 with the window features, the report's model. Unless a section says otherwise, a result is that of the **P4F ensemble**, the mean of its five fold models. Every model is trained on Temple and Harvard only (84,891 training recordings, Table 7). The four external cohorts are scored zero-shot: nothing is fitted, tuned, selected or calibrated on them (Sections 3.4 and 4.8). Section 5.4 varies P4F's configuration, and Section 5.5 replaces its encoder by two other pre-trained EEG encoders, REVE [[15](#ref-15)] and CBraMod [[14](#ref-14)].

![**Figure 1.** LaBraM pre-training, the original figure of Jiang et al. [[12](#ref-12)] (`labram.png` of the authors' repository, MIT licence), reused as published and not retrained here. Top: the neural tokenizer learns a codebook by reconstructing the Fourier amplitude and phase of each 1 s patch. Bottom: the encoder (temporal encoder, temporal and spatial embedding, transformer blocks) learns by predicting the codes of masked patches.](fig_labram_original.png)

![**Figure 2.** This work, drawn in the visual language of Figure 1, with the tensor shape after each step for one recording (red). Top row, the encoder: the preprocessed recording (Eqs. (1)–(4)) gives a bag of $K = 8$ random 10 s windows in training and all scored windows at test; each window is re-referenced, scaled and cut into 19 × 10 patches of 200 samples (Eq. (5)); the temporal encoder (three 1-D convolutions, kernel 15 with stride 8, then 3 and 3, 8 filters, group norm, GELU) turns every patch into a 200-d token, giving 190 tokens; a class token and the channel (spatial) and time embeddings are added; 12 transformer blocks follow. The token view on the right shows the 191 output tokens: in every block the class token [CLS] attends to all 190 patch tokens (gold arcs), so it summarises the whole window; the class token $c_i \in \mathbb{R}^{200}$ is read from [CLS] alone, after the final layer norm, and the patch tokens are not pooled (`model.use_mean_pooling = false`). Second row, the window features of P4F: 4,028 fixed handcrafted values are computed from the same window (Eqs. (12)–(18)), standardised, projected by a trained layer to 64 values $e_i$ and joined to the class token, $h_i = [c_i; e_i] \in \mathbb{R}^{264}$ (Eq. (19)); P4 has no such row and uses $h_i = c_i$. Third row: attention pooling (Eq. (10)) weights the $K$ window vectors, the head $g$ maps the pooled vector to one age per recording and fold model, and the five fold models give the ensemble age (Eq. (20)) and its uncertainty (Eq. (22)). Green, grey and blue boxes: LaBraM's components with its pre-trained weights, fine-tuned; orange: this work. E2L uses the same encoder and head without the attention pooling: the mean of its window predictions, Eq. (9). `scripts/tech_report_figures.py`.](fig_pipeline.png)

### 2.2. Comparison with the published state of the art

Table 2 sets the report's model, the P4F ensemble, against the best published result on each test cohort, and Figure 3 against every published result that we found; Table 52 lists those results with their methods and protocols, and Section 7.2 discusses how the approaches differ.

**Table 2.** The P4F ensemble against the best published result per cohort. Published: the lowest MAE of a paper with a method description (Table 52). `ours is`: in-domain (trained on other patients of the corpus) or zero-shot (the cohort was never used). Ours: the P4F ensemble as predicted, without an age-bias correction; adults, units as in Table 3; MAE in years with a 95 % bootstrap interval over people, and $R^2$. Last column: our MAE minus the published one, in years; negative = ours is lower. `scripts/tech_report_fm_tables.py`.

| cohort | ours is | best published MAE | study and its protocol | ours, MAE [95 % interval] | ours, $R^2$ | ours minus published |
|---|---|---|---|---|---|---|
| Temple, normal report | in-domain | 6.60 | Gemein et al. [[5](#ref-5)]: trained on TUAB normal recordings | 4.38 [3.78, 4.99] | 0.88 | −2.22 |
| Temple, abnormal report | in-domain | 12.85 | Gemein et al. [[5](#ref-5)]: model trained on TUAB normal recordings | 7.64 [6.52, 8.83] | 0.65 | −5.21 |
| Harvard | in-domain | – | none found | 5.76 [5.64, 5.90] | 0.85 | – |
| TDBRAIN | zero-shot | 4.95 | Hu et al. [[7](#ref-7)]: protocol for TDBRAIN not stated, ages 5–89 | 4.68 [4.44, 4.93] | 0.85 | −0.27 |
| LEMON | zero-shot | 7.75 | Engemann et al. [[4](#ref-4)]: 10-fold cross-validation inside LEMON, i.e. out-of-fold predictions of models trained on the other 90 % of LEMON | 4.77 [4.26, 5.32] | 0.91 | −2.98 |
| Dortmund | zero-shot | 7.69 | Hajhassani et al. [[10](#ref-10)]: zero-shot, one prediction per person | 4.42 [4.15, 4.71] | 0.85 | −3.27 |
| SRM | zero-shot | – | none found | 4.70 [4.06, 5.38] | 0.80 | – |

![**Figure 3.** The P4F ensemble, as predicted, against the published results of Table 52, per cohort: (a) MAE in years, with the 95 % interval of ours; (b) $R^2$. The marker of a published result gives its protocol: trained on the cohort, zero-shot, protocol not stated, or conference abstract only. A study without an MAE or without an $R^2$ is missing from that panel. `scripts/tech_report_final_figures.py`.](fig_sota.png)

What Table 2 and Figure 3 show. Ours is lower in all five rows with a published result: Temple's normal reports (4.38 against 6.60 years), Temple's abnormal reports (7.64 against 12.85; that model was trained on normal recordings only), LEMON (4.77 against 7.75, a model trained on LEMON), Dortmund (4.42 against 7.69, the one like-for-like zero-shot comparison) and TDBRAIN (4.68 against 4.95). In each of the five the published MAE lies above the upper end of our 95 % interval. The published LEMON result is a cross-validation result inside the cohort: each prediction comes from a model trained on the other 90 % of the cohort's people and their ages, so it is out of fold but not an external test, while ours never saw a LEMON age. For Harvard and SRM we found no published age result. Our $R^2$ is 0.80 to 0.91 on the cohorts with a full age range (0.65 on Temple's abnormal reports), against 0.59 to 0.81 for the published models with a method description (Figure 3(b)). The corrected values of Table 34 are lower still but use the true age and are not comparable with a published MAE. The published numbers come from other subsets, age ranges and protocols (Section 7.2), so the differences of Table 2 are indicative and not paired tests.

### 2.3. Accuracy of the final model on six cohorts

Table 3 gives the accuracy of the P4F ensemble on every cohort and subset, next to its predecessor, the P4 ensemble, with the paired difference of the two. Figure 4 shows the same per cohort with intervals, the window model E2L and the published results, and Figure 5 the predicted against the true age. The development models that led to P4 are compared in Section 5.2, the window features in Sections 5.3 and 5.4 and other encoders in Section 5.5.

What Table 3 shows:

- **The P4F ensemble.** It has the lowest MAE in 12 of the 14 rows; P4 leads on Temple's abnormal reports and on LEMON, both within the interval of the difference. In-domain it reaches 5.77 years ($R^2 = 0.85$); zero-shot 4.42 to 4.77 years on TDBRAIN, LEMON, Dortmund and SRM ($R^2$ 0.80 to 0.91).
- **What the window features add (P4F against P4).** 0.17 years in-domain (5.94 → 5.77, Δ −0.17 [−0.22, −0.12]): on Harvard −0.18 [−0.23, −0.13], significant in each report group, on Temple −0.01 [−0.28, +0.24]. On TDBRAIN 0.24 years (4.92 → 4.68, Δ −0.24 [−0.36, −0.12]), all of it in the patients. LEMON (+0.10), Dortmund (−0.11) and SRM (−0.14) are level, every interval including 0.
- **One caveat of the features.** Used without an age-bias correction, P4F predicts the healthy research cohorts 1.1 to 1.5 years older than P4, so their adults of 18 to 29 years, already predicted too old, are 0.7 to 1.2 years worse (Figure 5(d)–(f)). After a correction the same age group is better with the features (Section 5.3).

**Table 3.** The final model: MAE in years and, in brackets, $R^2$, by cohort and subset. Adults; `n`: recordings (TDBRAIN and Dortmund: sessions); the first 5 minutes of a recording in-domain, every window externally; subsets by EEG report (Temple, Harvard) or clinical group (TDBRAIN); the research cohorts hold healthy volunteers only. $R^2$ uses each row's own mean age. P4F ensemble: MAE with its 95 % bootstrap interval over people, $R^2$, and the paired difference to the P4 ensemble with its interval. Bold: the lower MAE of the row. The best published results are in Table 2. The P4 column can differ from Table 16 by 0.01 years in-domain (one fold model enters with another saved epoch, Section 5.3). `scripts/tech_report_fm_tables.py`.

| cohort | subset | n | P4 ens. | P4F ens., MAE [95 % interval] | P4F ens., $R^2$ | P4F minus P4 [95 % interval] |
|---|---|---|---|---|---|---|
| Temple, in-domain | all | 272 | 5.87 (0.81) | **5.85** [5.23, 6.55] | 0.81 | −0.01 [−0.28, +0.24] |
|  | normal report | 149 | 4.53 (0.87) | **4.38** [3.78, 4.99] | 0.88 | −0.15 [−0.43, +0.14] |
|  | abnormal report | 123 | **7.49** (0.67) | 7.64 [6.52, 8.83] | 0.65 | +0.15 [−0.32, +0.59] |
| Harvard, in-domain | all | 7,338 | 5.94 (0.84) | **5.76** [5.64, 5.90] | 0.85 | −0.18 [−0.23, −0.13] |
|  | normal report | 1,518 | 5.70 (0.84) | **5.56** [5.30, 5.85] | 0.85 | −0.13 [−0.22, −0.04] |
|  | abnormal report | 2,253 | 6.49 (0.80) | **6.34** [6.10, 6.61] | 0.80 | −0.15 [−0.24, −0.05] |
|  | no report | 3,567 | 5.70 (0.85) | **5.48** [5.31, 5.67] | 0.86 | −0.21 [−0.28, −0.14] |
| Temple + Harvard | all | 7,610 | 5.94 (0.84) | **5.77** [5.64, 5.90] | 0.85 | −0.17 [−0.22, −0.12] |
| TDBRAIN, zero-shot (sessions) | all | 1,113 | 4.92 (0.83) | **4.68** [4.44, 4.93] | 0.85 | −0.24 [−0.36, −0.12] |
|  | healthy controls | 179 | 4.96 (0.82) | **4.86** [4.20, 5.64] | 0.84 | −0.10 [−0.40, +0.19] |
|  | patients | 934 | 4.92 (0.83) | **4.65** [4.38, 4.92] | 0.84 | −0.27 [−0.40, −0.15] |
| LEMON, zero-shot | all, healthy | 214 | **4.67** (0.90) | 4.77 [4.26, 5.32] | 0.91 | +0.10 [−0.23, +0.42] |
| Dortmund, zero-shot (sessions) | all, healthy | 816 | 4.53 (0.85) | **4.42** [4.15, 4.71] | 0.85 | −0.11 [−0.26, +0.04] |
| SRM, zero-shot | all, healthy | 152 | 4.84 (0.79) | **4.70** [4.06, 5.38] | 0.80 | −0.14 [−0.64, +0.33] |

![**Figure 4.** MAE per cohort of the window model E2L, the P4 ensemble and the P4F ensemble of Table 3, with 95 % intervals (bootstrap over people). Hatched bars: published MAE, yellow for a model trained on that cohort and pink for a zero-shot model. Temple: the 6.60 and 12.85 years of Gemein et al. [[5](#ref-5)] for normal and abnormal recordings, weighted by their 150 and 126 test recordings; TDBRAIN: Khayretdinova et al. [[6](#ref-6)] and Hajhassani et al. [[10](#ref-10)]; LEMON: Engemann et al. [[4](#ref-4)]; LEMON zero-shot and Dortmund: Hajhassani et al. Not drawn: 4.95 years on TDBRAIN [[7](#ref-7)], whose protocol for TDBRAIN is not stated. Under each cohort: the MAE of predicting its mean age. `scripts/tech_report_final_figures.py`.](fig_final_mae.png)

Figure 5 shows the compression towards the mean age that both ensembles share. In the youngest age bin they predict 1.5 to 4.1 years too old in every cohort; adults of 70 to 74 years are predicted 3 to 6 years too young, and Harvard patients of 85 to 89 years about 11 years too young. At most ages the two curves lie within about 1 year of each other. They differ for the youngest healthy adults: with the features the youngest adults of LEMON, Dortmund and SRM are predicted 1.5 to 2.1 years older (Dortmund, 20 to 24 years: +3.9 against +2.4 years). Section 6.3 measures the compression and its corrections.

![**Figure 5.** Predicted against true age per cohort for the P4 and the P4F ensembles of Table 3: mean prediction per age bin, (a) Temple, (b) Harvard, (c) TDBRAIN, (d) LEMON, a young and an old group with no bin of enough participants between 35 and 60 years, (e) Dortmund, (f) SRM. Bins of 5 years, of 10 years for Temple and SRM; a bin needs 30 units of 10 people (10 units in the open cohorts LEMON and Dortmund). Band: ± 1 standard deviation of the predictions of the P4F ensemble in the bin. Dotted: identity. `scripts/tech_report_final_figures.py`; numbers in `docs/data/external_eval/tech_report/fm_encoders/binned.csv`.](fig_final_pred_vs_age.png)

Dortmund and SRM, two research cohorts of healthy volunteers with exact ages, land at the level of TDBRAIN and LEMON. Dortmund is the strongest test of the four: 608 people spread evenly over 20 to 70 years, recorded on a research amplifier. It is predicted as well as healthy Temple recordings of the same ages (P4 ensemble 4.53 against 4.54 years) and better than healthy Harvard ones (5.54), with recordings of the training domain weighted to Dortmund's age distribution (`docs/dortmund_onboarding.md` Table 13.4). SRM, the smallest cohort, has the widest intervals (about ±0.66 years for the P4F ensemble).

### 2.4. Further findings at a glance

- **Every design step adds.** From the window model's 7.00 years on the Temple and Harvard test split, the recording-level objective gives 6.09, the ensemble of five fold models 5.94 and the window features 5.77 years (Table 15, Section 5).
- **Configuration of P4F.** On fold 0, the layer norm of the projected features is worth 0.12 years in-domain; of five further feature families, learned filter-bank covariances and complexity measures gain 0.10 and 0.07 years on the model without the layer norm, but none beats the layer norm; a randomly initialised encoder costs 0.58 years and a frozen pre-trained one 1.10 years (Section 5.4).
- **Other encoders.** In the same pipeline, a REVE ensemble is 0.13 years better than the P4F ensemble in-domain and no better on any external cohort; the mean of the two ensembles gains 0.21 years in-domain and loses on none. CBraMod is worse than LaBraM everywhere (Section 5.5).
- **Confidence.** Rejecting the 20 % least confident recordings by the combined score lowers the MAE of the P4F ensemble on every cohort, by 0.6 to 0.7 years in-domain and 0.2 to 0.5 years on the external cohorts. Thresholds fixed on validation keep 80 to 93 % of a cohort (Section 6.2).
- **Age bias.** The model compresses its predictions toward the mean age (slope 0.79 to 0.88). Of the corrections that remove the age trend of the gap, a quadratic fitted on normal-report recordings transfers best to the external cohorts (Section 6.3).
- **Clinical groups.** In Harvard's out-of-fold predictions every diagnosis group looks 0.6 to 2.4 years older than a healthy reference group, and the gap goes with an abnormal EEG report, not with the diagnosis; in TDBRAIN no psychiatric indication differs from the healthy controls (Section 6.1). Inside clinic cohorts, Alzheimer's disease looks about 5.5 and Parkinson's disease about 2.3 years older than the controls of the same clinic (Section 6.4).
- **Follow-up and state.** In Dortmund the predicted age of the same 208 people rises by 4.1 years over 5.2 years and a person's gap is stable (r = 0.78), while a 2-hour task block makes the same person look 1.5 to 1.7 years older (Section 6.5).

## 3. Data

The models are trained on two hospital corpora and tested on the held-out patients of those corpora and on four external cohorts. Every recording, training or test, goes through one conversion pipeline (Section 3.2). Patients are split once into training, validation and test, and the cross-validation runs inside the training and validation patients only (Section 3.3). Section 3.5 compares all cohorts on demographics and label-free signal features.

### 3.1. Training corpora

**Temple (TUH).** The Temple University Hospital EEG corpus [[20](#ref-20)] holds routine clinical EEG of Temple University Hospital, Philadelphia. We use its releases TUEG v2.0.2 (70,830 recordings of 14,987 patients) and TUAB v3.0.1, obtained from the Neural Engineering Data Consortium under a data use agreement. The age is read from the EDF header; its value 999, the redaction of ages of 90 and over, is excluded. The EEG report verdict (normal or abnormal) comes from the TUAB folders and from the consortium's clinical metadata sheet. The training cohort `all_both_v3_anymiss` keeps every readable recording of at least 5 minutes, aged 18 to 89, with the 19 channels of the 10–20 system (A1, A2, T1 and T2 may be missing). It keeps at most 10 training or validation recordings per patient, and removes every recording of a patient of the TUAB evaluation split from training and validation: 31,312 recordings of 13,978 patients.

**Harvard (HEEDB).** The Harvard Electroencephalography Database v4.1 [[21](#ref-21)], obtained through the Brain Data Science Platform under a credentialed data use agreement, holds clinical EEG of four hospital sites (S0001, S0002, I0002 and I0003) as BIDS EDF files. We use the routine sessions (task `EEG`; continuous ICU recordings are excluded) of adults aged 18 to 89: 71,805 recordings of 57,678 patients. The age is the patient's age at the visit; the report verdict comes from the database's report findings and is missing for half of the recordings. Many files of two sites hold long all-zero stretches; those windows are removed at conversion (Table 6), a median of 118 windows (20 minutes) per recording.

**Table 4.** The two training corpora as used (`tuh_heedb_v1`). Percentages of recordings; age in years, mean ± standard deviation.

| | Temple (TUH) | Harvard (HEEDB) |
|---|---|---|
| source, access | TUEG v2.0.2 + TUAB v3.0.1, NEDC, data use agreement | HEEDB v4.1, BDSP, credentialed data use agreement |
| hospitals | Temple University Hospital | 4 sites (S0001 33,508; S0002 25,154; I0002 11,541; I0003 1,602 recordings; Table 5) |
| recordings / patients | 31,312 / 13,978 | 71,805 / 57,678 |
| 10 s windows after conversion | 6.08 M | 16.25 M |
| age | 52.3 ± 17.5 | 54.0 ± 19.8 |
| men | 48.7 % | 48.4 % |
| report normal / abnormal / none | 39.2 / 53.0 / 7.8 % | 20.1 / 30.6 / 49.3 % |
| recording length, median | 20 min | 30 min (after removing flat windows) |
| native sampling rate | 250 Hz (57 %), 256 Hz (31 %), 1000 Hz (7 %), 400 Hz (3 %) | 200 Hz (68 %), 256 Hz (21 %), 512 Hz (11 %) |
| channels besides the 19 of the 10–20 system | A1/A2 in 94 %, T1/T2 in 79 % | A1/A2 in 30 %, T1/T2 never |
| montage / reference as recorded | average-referenced (TCP-AR, 72 %) or linked ears (TCP-LE, 28 %) | as exported by each site |

**Table 5.** The four Harvard sites as used (`tuh_heedb_v1`, adult routine sessions). BDSP site codes; percentages of the site's recordings. `flat windows`: median number of 10 s windows removed per recording as flat (Table 6). Test MAE: P4 ensemble on the site's held-out test recordings.

| | S0001 | S0002 | I0002 | I0003 |
|---|---|---|---|---|
| institution | not named in the release (BDSP site codes only) | | | |
| recordings / patients | 33,508 / 26,827 | 25,154 / 20,093 | 11,541 / 9,940 | 1,602 / 1,280 |
| age, mean ± SD (range) | 54.8 ± 19.9 (18–89) | 54.7 ± 18.8 (18–89) | 54.6 ± 19.1 (18–89) | 20.0 ± 2.8 (18–44): a mostly paediatric site, young adults only |
| men | 52 % | 45 % | 45 % | 50 % |
| report normal / abnormal / none | 32 / 43 / 25 % | 13 / 28 / 59 % | 3 / 3 / 94 % | 18 / 17 / 65 % |
| recording length, median | 39 min | 26 min | 41 min | 37 min |
| native sampling rate | 200 Hz 74 %, 512 Hz 19 %, 256 Hz 7 % | 200 Hz 91 %, 256 Hz 9 % | 256 Hz 81 %, 200 Hz 11 %, 512 Hz 8 % | 256 Hz 66 %, 512 Hz 26 %, 200 Hz 7 % |
| A1 / A2 recorded | 22 % | 9 % | 92 % | 76 % |
| flat windows removed, median (share of recordings with any) | 122 (98 %) | 146 (99 %) | 7 (79 %) | 9 (83 %) |
| test recordings, P4 test MAE | 3,475, 6.37 years | 2,599, 5.58 years | 1,118, 5.77 years | 146, 3.42 years |

The two large sites, S0001 and S0002, hold 82 % of the Harvard recordings and almost all of its report verdicts; their files are mostly sampled at 200 Hz, rarely carry ear electrodes, and hold long all-zero stretches that the conversion removes. I0002 records at 256 Hz with ear electrodes and has almost no verdicts. I0003 contributes only young adults, which is also why its test error is lowest: a narrow range of young ages is the easiest part of the age range (Table 17). The recording dates in the release are shifted for de-identification and are not reported.

### 3.2. Preprocessing

One pipeline converts every corpus, training or test, into the same format (`dataset_maker/make_TUH_npy.py`, `make_TUH_npy.preprocess_raw`; the external cohorts through a per-corpus reader in `dataset_maker/make_external_npy.py`). Only reading the file and naming the channels differ between corpora; filtering, line removal, resampling, units and windows are the same, and the same steps run at test time (Table 6).

**Table 6.** The conversion and input pipeline, in order.

| step | what is done | where |
|---|---|---|
| read | EDF (Temple), BIDS EDF with `channels.tsv` (Harvard), the native format of each external corpus | `make_TUH_npy.py`, `make_external_npy.py` |
| channels | the 23 TUH channels in one fixed order (19 of the 10–20 system, A1, A2, T1, T2); 10-10 names mapped (T7/T8/P7/P8 → T3/T4/T5/T6); a missing channel is stored as zeros and flagged in `channel_mask` | `labram/data/tuh_metadata.py::channel_map` |
| band-pass | 0.1–75 Hz, zero-phase FIR, Eq. (1) | `preprocess_raw` |
| line removal | spectrum interpolation at 50 and 60 Hz, Eq. (2) | `labram/data/line_removal.py` |
| resample, units | 200 Hz, µV, stored as float16, one file per recording, Eq. (3) | `preprocess_raw` |
| flat windows (Harvard) | a 10 s window is removed when at least half of the present channels have a standard deviation below 0.5 µV, Eq. (4) | `make_TUH_npy.py --drop-flat-std 0.5` |
| windows | non-overlapping 10 s windows (2,000 samples) | `labram/data/tuh_datasets.py` |
| training sample | 60 s trimmed at each end; 5 minutes per recording drawn per epoch (window model) or bags of 8 windows (attention models) | `data.trim_*`, `labram/data/bags.py` |
| model input | common average reference over the present 10–20 channels; A1, A2, T1, T2 and missing channels are left out of the token sequence; values / 100; 1 s patches, Eq. (5) | `NeuralTransformer._embed_inputs` (LaBraM++ input) |
| target | age z-scored with the training mean and standard deviation (53.52 and 19.29 years), Eq. (6) | `TUABAgeNpyLoader` |

The steps in formulas, for a channel $c$ recorded at the native rate $f_s$ (250–1,000 Hz in these corpora) as $u_c(t)$ in the recorded reference (Temple, Harvard and most external cohorts keep it; corpora whose reference electrode is one of the 23 channels are re-referenced to their average first). The band-pass is MNE's default zero-phase FIR filter [[22](#ref-22)] (a symmetric Hamming-windowed sinc, so its phase is linear and its delay is compensated: no phase distortion):

$$ v_c = h_{\mathrm{bp}} * u_c, \qquad V_c(f) = \lvert H_{\mathrm{bp}}(f) \rvert\, U_c(f), \qquad \lvert H_{\mathrm{bp}}(f)\rvert \approx \begin{cases} 1, & 0.1 \le f \le 75\ \mathrm{Hz} \\ 0, & f \le 0\ \text{or}\ f \ge 93.75\ \mathrm{Hz} \end{cases} \tag{1} $$

with transition bands of 0.1 Hz at the low edge and 18.75 Hz at the high edge (MNE's automatic widths, $\min(\max(f/4,\,2),\,f)$ at the low edge and $\min(\max(f/4,\,2),\,f_s/2-f)$ at the high edge; −6 dB at 0.05 and 84.4 Hz) and a filter 33 s long. Mains interference is removed by spectrum interpolation [[23](#ref-23)] rather than a notch filter: with $V_c(f,\tau)$ the short-time Fourier transform (10 s Hann windows, 50 % overlap), every bin within $\pm 1.5$ Hz of the line frequency $f_0$ keeps its phase and gets the power of the 3 Hz on either side,

$$ \tilde V_c(f,\tau) = \sqrt{\frac{\operatorname{median}_{f' \in F_{f_0}} \lvert V_c(f',\tau)\rvert^2}{\ln 2}}\; e^{\,i \arg V_c(f,\tau)} \quad \text{for } \lvert f - f_0 \rvert \le 1.5, \qquad F_{f_0} = \{ f' : 1.5 < \lvert f' - f_0 \rvert \le 4.5 \} \tag{2} $$

applied at $f_0 = 50$ and at $f_0 = 60$ Hz for every corpus, then inverted. The power of a bin of noise-like EEG is exponentially distributed, whose median is $\ln 2$ times its mean, so Eq. (2) restores the mean level of the neighbourhood; where there is no line the bins keep about their own level, so, unlike a notch filter, it cuts no hole into the spectrum (Figure 6(d)) and one recipe fits 50 Hz and 60 Hz countries alike. The signal is then resampled to 200 Hz (FFT resampling, MNE's `resample`), stored in µV and cut into non-overlapping windows of $T = 2{,}000$ samples:

$$ x_{r,i}[c, t] = \tilde v_c\!\left(\tfrac{2000\,i + t}{200\ \mathrm{Hz}}\right), \qquad t = 0, \dots, 1999, \quad i = 0, \dots, \lfloor N_r / 2000 \rfloor - 1 \tag{3} $$

where $N_r$ is the recording's length in samples at 200 Hz and a remainder shorter than 10 s is dropped. In Harvard, where many recordings contain stretches with the amplifier disconnected, a window is removed when at least half of its present channels $P_r$ are flat:

$$ x_{r,i}\ \text{dropped} \;\Leftrightarrow\; \frac{1}{\lvert P_r \rvert} \sum_{c \in P_r} \mathbb{1}\!\left[\operatorname{sd}_t\, x_{r,i}[c,t] < 0.5\ \mu\mathrm{V}\right] \ge \frac{1}{2} \tag{4} $$

No further cleaning is applied: no artifact rejection, no independent component analysis, no per-recording amplitude normalisation. At the model input (Section 4.1) each window is re-referenced to the average of its present channels of the 10–20 system, $S_r$ (A1, A2, T1 and T2 left out), and scaled by $1/100$ (the scaling of LaBraM's pre-training, so that typical amplitudes are of order 1), then cut into ten patches of 1 s:

$$ \tilde x_{r,i}[c,t] = \frac{1}{100} \Big( x_{r,i}[c,t] - \frac{1}{\lvert S_r \rvert} \sum_{c' \in S_r} x_{r,i}[c',t] \Big), \qquad p_{r,i,c,k} = \tilde x_{r,i}[c,\ 200k : 200(k+1)], \quad k = 0, \dots, 9 \tag{5} $$

Each patch $p_{r,i,c,k} \in \mathbb{R}^{200}$ is one token of the encoder, with a channel and a time embedding. Figure 6 follows one recording through these steps.

![**Figure 6.** The preprocessing on one recording, the same 10 s of a Dortmund participant (eyes closed, 19 channels, recorded at 1,000 Hz against FCz; open data, CC0). (a) As read (DC offset removed by the reader). (b) After the band-pass, Eq. (1), line removal at 50 and 60 Hz, Eq. (2), and resampling to 200 Hz, Eq. (3). (c) Welch power spectrum of O1 (4 s segments, the whole recording) after each step: the band-pass removes the power above 75 Hz and the 100 Hz harmonic, line removal the 50 Hz line, and resampling leaves 0–100 Hz. (d) The same around 50 Hz (10 s segments): a notch filter (MNE `notch_filter`, the published TUAB recipe) cuts a hole of three orders of magnitude into the spectrum, spectrum interpolation brings the line down to the level of its neighbours; shaded: the ±1.5 Hz band of Eq. (2). (e) The model input of Eq. (5): the window after the common average reference, with the ten 1 s patches that become the encoder's tokens. 8 of 19 channels; traces 75 µV apart and clipped at ±71 µV for display (the stored signal is not clipped). `scripts/tech_report_figures.py`.](fig_preprocessing.png)

### 3.3. Data splits and cross-validation

**One patient split.** Each corpus is split by patient, never by recording (Table 7). Temple keeps the official TUAB evaluation split as its test set (274 recordings), and every other recording of those patients is removed from training. The remaining Temple patients are split into training and a seeded validation share; the patient split is shared by every Temple cohort of this project, so a model can be scored on another cohort's validation set without leakage (`dataset_maker/tueg_patient_split.py`). Harvard draws 10 % test and 10 % validation patients by a hash of the BDSP patient identifier, which is the same for a patient seen at several sites. No patient is in two splits of either corpus, and no patient identifier is shared between the corpora (`dataset_maker/make_joint_cohort.py` checks both).

**Table 7.** Splits of the training cohort `tuh_heedb_v1`. Recordings, patients, 10 s windows (millions) and mean age in years; report verdict as a percentage of the recordings.

| corpus | split | recordings | patients | windows | age, mean | normal / abnormal report |
|---|---|---|---|---|---|---|
| Temple | train | 27,616 | 12,194 | 5.33 M | 52.4 | 38.8 / 53.6 % |
| Temple | validation | 3,422 | 1,533 | 0.71 M | 52.1 | 40.6 / 49.0 % |
| Temple | test (TUAB evaluation) | 274 | 251 | 0.04 M | 50.4 | 54.4 / 45.6 % |
| Harvard | train | 57,275 | 46,010 | 12.95 M | 53.9 | 20.0 / 30.6 % |
| Harvard | validation | 7,192 | 5,841 | 1.64 M | 54.1 | 20.8 / 30.3 % |
| Harvard | test | 7,338 | 5,827 | 1.66 M | 54.1 | 20.7 / 30.7 % |
| both | train / validation / test | 84,891 / 10,614 / 7,612 | 58,204 / 7,374 / 6,078 | 18.29 / 2.35 / 1.69 M | | |

**Cross-validation.** The ensembles of Section 4.5 pool the training and validation patients of both corpora (95,505 recordings) and divide them into five folds by patient, seeded, about 13,200 patient groups and 1.9 M windows per fold; Temple and Harvard patients are mixed in every fold. Fold model $k$ trains on the four other folds and selects its epoch on fold $k$. The test split of Table 7 is the same for every fold model and is never seen in training or selection. The folds group Harvard recordings by the site-specific subject identifier, not the cross-site patient identifier: 326 of the 51,851 Harvard training and validation patients (0.6 %, 880 recordings) were seen at two sites and fall into two folds. They can therefore be in a fold model's training and validation data at once. This touches the selection of the epoch and the out-of-fold numbers of Table 26 slightly, not the test results; later runs should group by the patient identifier.

### 3.4. Test cohorts

Table 8 lists the six cohorts and Table 9 where each comes from, who was recorded and which recordings this report scores. The four external cohorts are converted with the same pipeline and are never used for training, model selection or calibration, and none of them is in the pre-training data of the LaBraM encoder (Section 9.4). Results are for adults (18 years or older): the training data has almost no younger patients. Test sets that are too small for a stable estimate are left out of this report: the adults of the developmental cohort MIPDB [[24](#ref-24)] were scored as well, but with 31 recordings the 95 % interval of the MAE is more than 4 years wide. Four further cohorts were scored and rejected as age benchmarks: NMT [[25](#ref-25)], released band-limited, and three clinic cohorts of dementia and Parkinson's disease [[26](#ref-26), [27](#ref-27), [28](#ref-28)] whose healthy controls are predicted 7 to 11 years too young; the clinic cohorts serve only for comparisons of patients and controls inside a cohort (Section 6.4). Section 9.2 lists every cohort that was scored, with the rejected ones and the reason, and Section 9.3 gives the full table of each cohort.

**Table 8.** Test cohorts (adults). Temple and Harvard are the held-out test split of the training cohort; the others are external.

| cohort | role | n (subjects) | age, mean | population | recording |
|---|---|---|---|---|---|
| Temple (TUH) [[20](#ref-20)] | in-domain test | 272 recordings (249) | 50.7 | hospital, routine EEG; 149 normal and 123 abnormal reports | about 20 min |
| Harvard (HEEDB) [[21](#ref-21)] | in-domain test | 7,338 recordings (5,884) | 54.1 | hospital, routine EEG; 1,518 normal, 2,253 abnormal, 3,567 without verdict | about 30 min |
| TDBRAIN [[29](#ref-29)] | zero-shot | 1,113 sessions (1,062) | 45.2 | psychiatric outpatients (MDD, ADHD, OCD, memory complaints) and 179 healthy controls | 2 min eyes closed + 2 min eyes open |
| LEMON [[30](#ref-30)] | zero-shot | 214 recordings (214) | 39.2 | healthy volunteers, 20–80 years, ages in 5-year bins | 16 min, eyes closed / open |
| Dortmund Vital Study [[31](#ref-31), [32](#ref-32)] | zero-shot | 816 sessions (608) | 46.1 | healthy volunteers, 20–70 years, exact ages; 208 recorded again after about 5 years | four 3-min runs per session: eyes closed and open, before and after a 2-hour block of cognitive tasks |
| SRM [[33](#ref-33)] | zero-shot | 152 recordings (110) | 38.8 | healthy volunteers, adults to 71 years; 42 with a second session | 4 min eyes closed |

**Table 9.** Source, recruitment and selection of the test cohorts. Criteria as published by each data release or study protocol; `selection`: what this report scores (adults, 18 years or older, in every cohort).

| cohort | source | who was recorded: recruitment and criteria | recording system | selection in this report |
|---|---|---|---|---|
| Temple | Temple University Hospital, Philadelphia, USA; TUH EEG Corpus, TUAB v3.0.1 release [[20](#ref-20)] | patients referred for a routine clinical EEG (in- and outpatients, any indication); every session of the TUAB evaluation set is labelled normal or abnormal from the neurologist's report | clinical EEG systems, 250–1,000 Hz, average or linked-ears montage (Table 4) | the official TUAB evaluation split, a patient-disjoint test set: 272 of its 274 recordings |
| Harvard | four hospital sites of the Brain Data Science Platform (BDSP), USA; HEEDB v4.1 [[21](#ref-21)]; institutions are not named per site (Table 5) | patients referred for a routine clinical EEG, adults 18–89; continuous, intensive-care, epilepsy-monitoring and operating-room recordings excluded; report verdict from the BDSP report findings where the site provides one | clinical EEG systems, 200–512 Hz, as exported by each site (Table 4) | 10 % of the patients, drawn by a hash of the cross-site patient identifier: 7,338 recordings |
| TDBRAIN | Brainclinics, Nijmegen, the Netherlands; one site, recorded 2001–2021; release 3.1 [[29](#ref-29)] | psychiatric outpatients referred to the clinic for assessment or treatment, with a DSM-5 diagnosis or a referral indication (major depression, ADHD, OCD, subjective memory complaints and smaller groups), and healthy controls | 26 channels (Compumedics Quik-Cap or ANT Waveguard), 500 Hz, DC to 100 Hz, averaged-mastoid reference | the 2-min eyes-closed and eyes-open rest files of every adult session (4 sessions have the eyes-closed file only): 1,113 sessions of 1,062 people; a session's prediction is the mean of its files |
| LEMON | Max Planck Institute for Human Cognitive and Brain Sciences, Leipzig, Germany [[30](#ref-30)] | volunteers from the Leipzig area in a young (20–40) and an old (55–80) group, screened healthy: no neurological, psychiatric or cardiovascular disease, cancer or drug use (the same people have MRI); public ages in 5-year bins | BrainAmp (Brain Products), 61 channels, 2,500 Hz, FCz reference | 214 of 215 recordings (one is 80 s long) |
| Dortmund | Leibniz Research Centre for Working Environment and Human Factors (IfADo), Dortmund, Germany; Dortmund Vital Study, NCT05155397 [[31](#ref-31), [32](#ref-32)] | working-age adults 20–70, recruited from local companies, public institutions and advertisements in newspapers and other media; excluded: neurological disease (dementia, Parkinson's, stroke), cardiovascular, oncological, eye, psychiatric and affective disease, head injury, surgery or implants, psychotropic drugs and neuroleptics, limited mobility | BrainAmp DC, actiCAP 64 channels, 1,000 Hz, FCz reference | every session: 816 sessions of 608 people, 208 of them recorded again after about 5 years; a session's prediction is the mean of its four runs |
| SRM | Department of Psychology, University of Oslo, Norway; healthy control group of the Stimulus-Selective Response Modulation project [[33](#ref-33)] | healthy adults 17–71 with cognitive testing at the first session; 42 recorded again 2–13 months later | BioSemi ActiveTwo, 64 channels, 1,024 Hz, unfiltered, released average-referenced | 152 of 153 recordings (one participant is 17) |

The two hospital cohorts record patients as they come to the clinic, with their medication, drowsiness and artifacts, and TDBRAIN psychiatric outpatients under a fixed research protocol; LEMON, Dortmund and SRM screen out disease and record alert, seated volunteers in a laboratory. Table 10 and Figure 7 show how this difference appears in the signal.

### 3.5. Dataset analytics

Table 10 and Figure 7 compare the six cohorts on who was recorded and on what the models see. The signal features are computed per recording on the model input (19 channels, common average reference, µV at 200 Hz; first 5 minutes after the cohort's trims), per 10 s window and then as the median over windows (`scripts/domain_shift_analysis.py`, `scripts/dataset_analytics.py`). For Temple and Harvard they come from validation recordings with a normal report aged 18 to 68 (1,198 and 1,233 recordings), a label-free reference of the training domain; for Dortmund they are per run. Signal features are medians over recordings.

**Table 10.** Demographics and signal features of the report cohorts; units as in Table 8. Age in years, mean ± standard deviation; `men` and `healthy` in % (healthy: normal EEG report for Temple and Harvard, healthy volunteer or control otherwise). Signal features are medians over recordings (Figure 7 shows their spread): `SD`, the median channel standard deviation in µV; `artifact`, the share of windows with a channel standard deviation above 100 µV, %; `delta` and `alpha`, relative power of 1–4 and 8–13 Hz in the 1–45 Hz band, %; `45–70`, absolute power at 45–70 Hz in µV²/Hz; `exp.`, the slope of the aperiodic 1/f fit over 2–40 Hz. Per-cohort interquartile ranges: `docs/data/external_eval/tech_report/dataset_analytics.csv`.

| cohort | age | men | healthy | SD | artifact | delta | alpha | 45–70 | exp. |
|---|---|---|---|---|---|---|---|---|---|
| Temple | 50.7 ± 17.9 | 46 | 55 | 9.7 | 3 | 40 | 17 | 0.033 | 1.29 |
| Harvard | 54.1 ± 19.8 | 49 | 21 | 12.3 | 17 | 46 | 16 | 0.029 | 1.36 |
| TDBRAIN | 45.2 ± 15.9 | 49 | 16 | 9.0 | 0 | 32 | 23 | 0.039 | 1.24 |
| LEMON | 39.2 ± 20.3 | 63 | 100 | 8.8 | 0 | 41 | 19 | 0.033 | 1.32 |
| Dortmund | 46.1 ± 14.7 | 38 | 100 | 10.2 | 0 | 38 | 18 | 0.050 | 1.20 |
| SRM | 38.8 ± 13.5 | 38 | 100 | 13.1 | 0 | 33 | 32 | 0.040 | 1.28 |

![**Figure 7.** Dataset analytics of the report cohorts: (a) age of the scored adults, (b) median channel standard deviation, (c) relative alpha power, (d) absolute power at 45–70 Hz (log scales in (b) and (d)). Boxes: interquartile range and median; whiskers: 5th and 95th percentiles; no single recordings are drawn. Signal features as in Table 10.](fig_dataset_analytics.png)

What Table 10 and Figure 7 show:

- **Ages differ by design.** The hospital cohorts are the oldest (median about 50 to 57 years) and widest; SRM is the youngest (38.8 ± 13.5 years). LEMON is two groups, 20–35 and 55–77 years (Figure 7(a)).
- **Hospital and research recordings differ in artifacts and amplitude.** A median 17 % of a Harvard recording's windows hold a channel above 100 µV (Temple 3 %), against almost none in the research cohorts. Harvard also has the largest amplitude (12.3 µV) and the most slow-wave power (relative delta 46 %), as expected for clinical EEG with drowsiness.
- **The research cohorts are alert and alpha-rich.** Relative alpha is 18 to 32 % in TDBRAIN, LEMON, Dortmund and SRM against 16 to 17 % in the hospital references. The models still score these cohorts at or below their in-domain error (Table 16), so an alert state alone does not shift the predicted age much.
- **Amplitude and band are within one range.** The median channel standard deviation of every external cohort (8.8 to 13.1 µV) lies within 1 µV of the range of Temple and Harvard (9.7 to 12.3 µV), and every cohort keeps power above 45 Hz (0.03 to 0.05 µV²/Hz), as the training data do. No external cohort is outside the training range on amplitude or band.

## 4. Method

Figures 1 and 2 (Section 2.1) show the whole pipeline. The encoder and its pre-training are LaBraM's [[12](#ref-12)] and are reused unchanged; everything after the pre-trained weights is ours: one preprocessing for every cohort, the common average reference, the handcrafted window features, the recording-level objective with attention pooling over 10 s windows, the cross-validation ensemble, the average with a second encoder and the confidence. Sections 4.1 to 4.5 define the models, Section 4.6 the confidence, Section 4.7 the age-bias corrections, Section 4.8 the models compared and the evaluation protocol, and Section 4.9 the window-level diagnostics and the group comparisons.

### 4.1. Input and encoder

A recording $r$ is a set of windows $x_{r,i} \in \mathbb{R}^{C \times T}$ with $T = 2000$ samples (10 s at 200 Hz) and the $C \le 19$ channels of the 10–20 system that the recording has. Each window is re-referenced to the common average and scaled, Eq. (5), the input variant of LaBraM++ [[16](#ref-16)] without its per-patch z-scoring. Missing channels are left out of the token sequence. The LaBraM base encoder $f_\theta$ maps a window to its class token after the final layer norm, $c_{r,i} = f_\theta(x_{r,i}) \in \mathbb{R}^{200}$ (LaBraM's fine-tuning default, the mean of the patch tokens, gave about the same accuracy in a direct comparison on TUAB: test MAE 8.24 against 8.30 years, validation 7.90 against 7.77, `docs/age_overfitting_experiments.md` Table 10.2). The window embedding $h_{r,i}$ that the pool and the head read is the class token itself, $h_{r,i} = c_{r,i}$, for E2L, P3 and P4, and the class token joined with 64 values computed from handcrafted features of the window, $h_{r,i} \in \mathbb{R}^{264}$, for P4F (Section 4.4, Eq. (19)). A linear head $g$ maps an embedding to a scalar.

### 4.2. Window model (E2L)

The target is the age $y_r$ z-scored with the training mean and standard deviation ($\mu = 53.52$, $\sigma = 19.29$ years):

$$ z_r = \frac{y_r - \mu}{\sigma}, \qquad \hat z_{r,i} = g(h_{r,i}) \tag{6} $$

The loss is the Huber loss [[34](#ref-34)] with $\delta = 1$ between each window's prediction and its recording's target:

$$ \ell_\delta(u) = \begin{cases} \frac{1}{2} u^2, & \lvert u \rvert \le \delta \\ \delta \big(\lvert u \rvert - \frac{1}{2}\delta\big), & \text{otherwise} \end{cases} \tag{7} $$

Training uses mixup [[35](#ref-35)] on inputs and targets, Eq. (8), with one $\lambda$ per batch:

$$ \tilde x = \lambda x_a + (1-\lambda)\,x_b, \qquad \tilde z = \lambda z_a + (1-\lambda)\,z_b, \qquad \lambda \sim \mathrm{Beta}(0.4,\,0.4) \tag{8} $$

The recording's age is the de-normalised mean over its $n$ windows:

$$ \hat y_r = \mu + \sigma \, \frac{1}{n} \sum_{i=1}^{n} \hat z_{r,i} \tag{9} $$

E2L is trained for 16 epochs with AdamW [[17](#ref-17)] (weight decay 0.05, layer-wise decay 0.65, cosine schedule with 4 warm-up epochs; batch 512 at learning rate $4 \times 10^{-4}$ for the first six epochs, then batch 256 at $2.8 \times 10^{-4}$), on 5 minutes of every recording per epoch. It is the window-level baseline of this report.

### 4.3. Attention pooling over windows (P3, P4, P4F)

A bag is $K = 8$ windows of one recording. An attention pool [[18](#ref-18)] weights the window embeddings, and the head predicts from the pooled embedding:

$$ \alpha_i = \operatorname{softmax}_i \big( \mathbf{w}^\top \tanh(\mathbf{V} h_{r,i}) \big), \qquad \hat z_r = g\Big( \sum_{i=1}^{K} \alpha_i \, h_{r,i} \Big) \tag{10} $$

with $\mathbf{V} \in \mathbb{R}^{128 \times d}$ and $\mathbf{w} \in \mathbb{R}^{128}$, where $d$ is the length of the window embedding: 200 for P3 and P4, 264 for P4F. The loss of a bag is

$$ \mathcal{L}_r = \ell_\delta(\hat z_r - z_r) + \lambda_H \big( \log K - H(\alpha) \big) + \lambda_w \, \frac{1}{K} \sum_{i=1}^{K} \ell_\delta\big( g(h_{r,i}) - z_r \big) + \lambda_{ret} \, \frac{1}{200\,K} \sum_{i=1}^{K} \lVert h_{r,i} - h_{r,i}^{ref} \rVert_2^2 \tag{11} $$

The first term is the recording-level Huber loss. The second, with $H(\alpha) = -\sum_i \alpha_i \log \alpha_i$ and $\lambda_H = 0.01$, keeps the attention from collapsing onto one window. The third is a per-window loss through the same head. The fourth is a retention term: it keeps the window embeddings close to those of a frozen copy $f^{ref}$ of the encoder taken at the end of the window phase. At test time a recording is one bag of all its scored windows.

Figure 8 shows the pooling on one recording of an external cohort. Window predictions spread over about 25 years within the recording; the attention weights vary about sixfold (0.37 to 2.14), and the lowest weights go to windows far from the pooled answer, among them a large movement artifact (Figure 8(e)). The highest-weighted window is ordinary resting EEG but not the most accurate one (Figure 8(d)): attention mainly removes bad windows, as Section 6.2 measures over whole cohorts. Here that moves the prediction from 67.5 (plain mean of the windows) to 69.8 years, for a true age in the 70–75 bin.

![**Figure 8.** Attention pooling over the windows of one recording: LEMON participant aged 70–75, 98 windows of 10 s after the 60 s trims, P4F ensemble ($p_i$ and $w_i$ of Eq. (28)). (a) Window predictions over time, coloured and sized by the relative attention weight $w_i$ (1 = uniform); lines: the true age (bin midpoint), the attention-pooled prediction of Eq. (20) and the plain mean of the windows. (b) The weight per window. (c) Weight against the window's deviation from the pooled prediction, Eq. (29). (d), (e) The EEG of the highest- and the lowest-weighted window, 12 of 19 channels after the common average reference, traces 80 µV apart and clipped at ±40 µV. The recording was chosen to illustrate the mechanism; over all LEMON recordings attention improves on the plain mean by 0.5 years (Section 6.2). `scripts/tech_report_figures.py`.](fig_attention_example.png)

Training is one run of 17 epochs from the pre-trained encoder, in three phases (Table 11). The two recipes differ in the schedule and in the regulariser of the joint phase: P3 restarts the learning rate and uses retention; P4 keeps one cosine schedule and adds the per-window loss.

**Table 11.** The phased recipes. Batches are 32 recordings × 8 windows; peak learning rate $2.8 \times 10^{-4}$; the pool and the head use a 5 times higher learning rate from the attention-only phase on.

| phase | what trains | P3 | P4 |
|---|---|---|---|
| window | encoder and head, window loss of Eq. (7) | epochs 0–9, own cosine schedule ending near 0 | epochs 0–7 |
| attention only | the pool; encoder and head frozen | epoch 10, warm-up to $10^{-4}$ | epoch 8 |
| joint | pool, encoder and head, Eq. (11) | epochs 11–16, cosine from $10^{-4}$; $\lambda_{ret} = 0.1$, $\lambda_w = 0$ | epochs 9–16 on one cosine over all 17 epochs; $\lambda_w = 0.5$, $\lambda_{ret} = 0$; every recording drawn twice per epoch |

### 4.4. Window features (P4F)

**Why.** The encoder reads the raw signal in 1 s patches and has to find every regularity from the age labels alone. Several properties of the resting EEG are known to change with age and can be computed directly. The alpha rhythm slows [[36](#ref-36)]. The aperiodic (1/f) part of the spectrum flattens [[37](#ref-37)]. The covariance of band-limited signals between channels, read in the Riemannian tangent space [[38](#ref-38)], is the strongest classical predictor of age from EEG and MEG [[39](#ref-39), [4](#ref-4)]. Given to the encoder as extra tokens, such features made a model memorise its training recordings (+0.76 years, Section 5). P4F joins them to the window embedding after the encoder instead, so that the attention pool and the head read both. Table 12 lists the 4,028 features of a window, Figure 9 shows them on one window, and Eqs. (12) to (19) define them (`labram/layers/window_features.py`; every feature with its formula and example figures in `docs/window_features.md`).

**Table 12.** The handcrafted features of one 10 s window of 19 channels. `values`: number of values and, in brackets, their share of the 4,028. `ρ with age`: median over the block's features of the absolute Spearman correlation between a feature and age, one value per person, 604 Dortmund participants. `weight`: the block's share of the squared weights of the trained projection $\mathbf{W}$ of Eq. (19), mean of the five fold models (they differ by at most 0.9 percentage points). `scripts/tech_report_feature_figures.py`; numbers in `docs/data/external_eval/tech_report/window_features.csv`.

| block | values | what it describes | ρ with age | weight |
|---|---|---|---|---|
| spectral summary | 323 (8.0 %) | 17 per channel: power of five bands (absolute and relative), two band ratios, spectral edge, spectral entropy, peak alpha frequency, 1/f exponent and offset; Eqs. (13), (14) | 0.20 | 3.6 % |
| spectrum in 1 Hz bins | 836 (20.8 %) | 44 per channel: log power from 1 to 45 Hz; Eq. (15) | 0.08 | 12.5 % |
| time domain | 133 (3.3 %) | 7 per channel: variance, line length, skewness, kurtosis, Hjorth mobility and complexity, zero crossings | 0.17 | 3.0 % |
| band covariances | 1,026 (25.5 %) | 171 per band, six bands: how the power of a band is distributed over the scalp, in the tangent space; Eqs. (16), (17) | 0.07 | 48.1 % |
| connectivity | 1,710 (42.5 %) | 171 pairs of channels in five bands, two measures: coherence and imaginary coherence; Eq. (18) | 0.05 | 32.8 % |
| all | 4,028 | | | 100 % |

![**Figure 9.** The feature space on one 10 s window of a Dortmund participant (person A, 20 years, eyes closed). (a) Power spectrum of channel O1 with the five bands, the 1/f line of Eq. (14), the peak alpha frequency and the 95 % spectral edge; for comparison the spectrum of a window of person B, 70 years. (b) Log power in 1 Hz bins, Eq. (15), for the 19 channels. (c) Covariance of the channels in the alpha band and (d) its tangent-space matrix in the 18-dimensional basis, Eqs. (16) and (17). (e) Imaginary coherence and (f) coherence of every pair of channels in the alpha band, Eq. (18). (g) The 4,028 standardised values of the window, Eq. (19), by feature block. `scripts/tech_report_feature_figures.py`.](fig_window_features.png)

**Spectral estimate.** The features are computed inside the model from the window as served, in µV, after an average reference over the channels present and before any scaling of the encoder. Welch's method [[40](#ref-40)] cuts the 10 s window into $M = 9$ segments of 2 s with 50 % overlap. With $U_{j,m}(f)$ the Fourier transform of the mean-removed, Hann-tapered segment $m$ of channel $j$, the cross-spectrum of channels $j$ and $l$ and the power spectrum of channel $j$ are

$$ S_{jl}(f) = \frac{2}{f_s \, M \sum_n w(n)^2} \sum_{m=1}^{M} U_{j,m}(f) \, U_{l,m}(f)^{*}, \qquad P_j(f) = S_{jj}(f) \tag{12} $$

with $f_s = 200$ Hz, the taper $w$, $^{*}$ the complex conjugate, and the 88 frequencies $f = 1, 1.5, \ldots, 44.5$ Hz ($\Delta f = 0.5$ Hz). All features except the seven time-domain ones are functions of $S$.

**Spectrum of each channel (323 + 836 values).** The power of channel $j$ in band $b$ and its share of the power between 1 and 45 Hz are

$$ B_j(b) = \Delta f \sum_{f \in b} P_j(f), \qquad \mathrm{rel}_j(b) = \frac{B_j(b)}{\Delta f \sum_{f} P_j(f)} \tag{13} $$

for delta (1–4 Hz), theta (4–8), alpha (8–13), beta (13–30) and gamma (30–45). The model receives $\log_{10} B_j(b)$ and $\mathrm{rel}_j(b)$ of the five bands, the log ratios theta / alpha and (delta + theta) / (alpha + beta), the frequency below which 95 % of the power lies (spectral edge), the entropy of the normalised spectrum, the peak alpha frequency (the frequency of the largest $P_j(f)$ between 6 and 14 Hz), and the two coefficients of a straight line fitted by least squares to the spectrum in log-log coordinates:

$$ \log_{10} P_j(f) \approx a_j - \chi_j \log_{10} f, \qquad f \in [2, 40] \setminus [7, 14] \ \mathrm{Hz} \tag{14} $$

$\chi_j$ is the 1/f exponent and $a_j$ the offset; the alpha range is left out so that the alpha peak does not tilt the line. These are 17 values per channel (Figure 9(a)). The spectrum itself follows at a finer resolution, as the log power of 44 bins of 1 Hz (Figure 9(b)):

$$ \mathrm{bin}_j(q) = \log_{10} \Big( \Delta f \sum_{q \le f < q+1} P_j(f) \Big), \qquad q = 1, \ldots, 44 \tag{15} $$

**Time domain (133 values).** Seven statistics of each channel's signal between 1 and 45 Hz: the log variance, the log line length (mean absolute difference of consecutive samples), skewness, excess kurtosis, the Hjorth mobility and complexity [[41](#ref-41)] and the zero-crossing rate.

**Band covariances (1,026 values).** For six bands $b$ (the five above, with beta split at 20 Hz) the covariance matrix between the channels is the real part of the cross-spectrum summed over the band. After the average reference it has rank 18, so it is projected onto an orthonormal basis $\mathbf{Q} \in \mathbb{R}^{19 \times 18}$ of the space orthogonal to the constant vector, and shrunk towards the identity $\mathbf{I}$:

$$ \Sigma_b = \Delta f \sum_{f \in b} \mathrm{Re}\, \mathbf{S}(f), \qquad \hat\Sigma_b = (1-\gamma)\, \mathbf{Q}^\top \Sigma_b \mathbf{Q} + \gamma \, \frac{\mathrm{tr}(\mathbf{Q}^\top \Sigma_b \mathbf{Q})}{18} \, \mathbf{I} \tag{16} $$

with $\gamma = 10^{-3}$. Covariance matrices lie on a curved manifold, on which differences of matrix entries are not distances. The tangent-space map [[38](#ref-38)] whitens each matrix by a reference $\mathbf{R}_b$ and takes the matrix logarithm:

$$ \Theta_b = \log \big( \mathbf{R}_b^{-1/2} \, \hat\Sigma_b \, \mathbf{R}_b^{-1/2} \big) \tag{17} $$

$\mathbf{R}_b$ is the Riemannian mean of the band's matrices over 4,000 training windows. $\Theta_b$ is symmetric, and zero for a window equal to the reference. Its diagonal and its upper triangle times $\sqrt{2}$ are the 171 features of the band (Figure 9(c), (d)). A linear model on these values can express the log power of any spatial pattern of sources, which is why they suit regression on EEG power [[39](#ref-39)].

**Connectivity (1,710 values).** For the 171 pairs of channels and the five bands, two summaries of the coherency $\kappa_{jl}(f) = S_{jl}(f) / \sqrt{P_j(f) P_l(f)}$ over the $n_b$ frequencies of the band:

$$ \mathrm{iCOH}_{jl}(b) = \Big\lvert \frac{1}{n_b} \sum_{f \in b} \mathrm{Im}\, \kappa_{jl}(f) \Big\rvert, \qquad \mathrm{MSC}_{jl}(b) = \frac{1}{n_b} \sum_{f \in b} \lvert \kappa_{jl}(f) \rvert^2 \tag{18} $$

The magnitude-squared coherence MSC measures any linear coupling of two channels, volume conduction included. The imaginary coherence iCOH responds only to coupling with a time lag, which volume conduction cannot produce [[42](#ref-42)] (Figure 9(e), (f)).

**Standardisation, projection and join.** Each of the 4,028 raw values $u_q$ is standardised with its mean $m_q$ and standard deviation $s_q$ over 12,800 training windows and clipped (Figure 9(g)). One trained linear layer maps the standardised vector $\mathbf{v}_i$ of window $i$ to 64 values, which are layer-normalised (LN) and joined to the class token $c_i$:

$$ v_q = \operatorname{clip}\Big( \frac{u_q - m_q}{s_q},\ -6,\ 6 \Big), \qquad e_i = \mathrm{LN}\big( \mathbf{W} \mathbf{v}_i + \mathbf{w}_0 \big) \in \mathbb{R}^{64}, \qquad h_i = [\, c_i \, ; \, e_i \,] \in \mathbb{R}^{264} \tag{19} $$

with $\mathbf{W} \in \mathbb{R}^{64 \times 4028}$ (257,856 parameters) and dropout of 0.1 on $e_i$ in training. The joined vector $h_i$ takes the place of the class token in Eqs. (10) and (11). The features therefore act in three places: in the attention score, which decides which windows count ($\mathbf{V} \in \mathbb{R}^{128 \times 264}$), in the pooled vector, and in the head (264 → 1). The statistics $m_q$, $s_q$ and the references $\mathbf{R}_b$ are fitted once on training windows before the first epoch, stored in the checkpoint and never refitted: an external cohort is scored with the training statistics. Refitting them on the scored cohort was tested and made every cohort worse (`docs/window_features.md`, Section 12). Everything up to $v_q$ is fixed; the projection is the only new trained part.

**Training and cost.** The recipe is P4's (Table 11), unchanged. In the window phase the encoder, the projection and the head train per window; with mixup the features are computed from the mixed signal. The attention-only phase trains the pool alone. In the joint phase the projection trains with the pool and the head at the 5 times higher learning rate. P4F has 6.1 M parameters against 5.8 M for P4 and takes about 17 hours per fold on one A10G GPU against 12.8, because the features are computed for every window in every epoch. Its five fold models reach 6.29 to 6.43 years on their validation folds (mean 6.38) against about 6.6 for P4 (Figure 10), and 5.87 to 5.94 years on the test split against 6.05 to 6.12, as logged in training.

### 4.5. Cross-validation ensembles

The training and validation patients are divided into five folds, no patient in two folds. Fold model $k$ validates on fold $k$, which selects its best epoch, and trains on the other four. The test split is the same for every fold and is never seen. The ensemble prediction is the mean of the five fold models [[19](#ref-19)]:

$$ \hat y_r = \frac{1}{5} \sum_{k=1}^{5} \hat y_{r,k} \tag{20} $$

P4 and P4F are trained on the same five folds. The P4F ensemble, the model of this report, has 5 models and 30.6 M parameters. Every fold model trained on four of the five folds, so the ensembles are scored on the test split and the external cohorts only; a fold model's own validation fold gives out-of-fold predictions for the training and validation patients (Sections 6.1 and 9.5).

### 4.6. Confidence and selective prediction

For fold model $k$, with window predictions $p_i = \mu_k + \sigma_k \, g(h_{r,i})$ and attention weights $\alpha_i$, the within-recording spread and the standard error of the pooled prediction are

$$ s_{r,k} = \sqrt{ \sum_i \alpha_i \, (p_i - \hat y_{r,k})^2 }, \qquad e_{r,k} = s_{r,k} \sqrt{ \sum_i \alpha_i^2 } \tag{21} $$

The disagreement of the fold models and a combined uncertainty are

$$ d_r = \operatorname{sd}_k\big( \hat y_{r,k} \big), \qquad u_r = \sqrt{ \frac{1}{5}\sum_{k} e_{r,k}^2 + d_r^2 } \tag{22} $$

We compare three rejection scores: **spread**, the fold mean of $s_{r,k}$ (for the single model E2L, the plain standard deviation of its window predictions); **total**, $u_r$; and **learned**, a gradient-boosted regressor of the absolute error on the window scores and the predicted age, fitted on each fold model's own validation fold and rank-averaged with $d_r$. None uses the age of a scored recording. In selective prediction [[43](#ref-43)] the fraction $1 - c$ of a cohort with the highest score gets no prediction, and the risk at coverage $c$ is the MAE of the rest:

$$ \mathrm{MAE}(c) = \frac{1}{\lvert S_c \rvert} \sum_{r \in S_c} \lvert \hat y_r - y_r \rvert, \qquad S_c = \{\, r : \text{score}_r \le q_c \,\} \tag{23} $$

In Eq. (23) $q_c$ is the $c$-quantile of the score in the cohort.

### 4.7. Age-bias correction

Brain-age models predict toward the mean age: the gap $\hat y - y$ falls with age [[44](#ref-44)]. On validation recordings with a normal EEG report we fit by least squares

$$ \hat y \approx a\,y + b, \qquad y \approx c\,\hat y + d, \qquad \hat y - y \approx c_0 + c_1 y + c_2 y^2 \tag{24} $$

With the three fits of Eq. (24) we compare four corrections. Two need no true age and give a new age estimate, the inversion of Cole et al. [[1](#ref-1)] and a recalibration:

$$ \hat y^{cole} = \frac{\hat y - b}{a}, \qquad \hat y^{recal} = c\,\hat y + d \tag{25} $$

Two remove the age trend of the gap using the true age [[45](#ref-45), [46](#ref-46)], linearly or quadratically as in Gemein et al. [[5](#ref-5)]:

$$ \hat y^{lin} = \hat y - \big( (a-1)\,y + b \big), \qquad \hat y^{quad} = \hat y - \big( c_0 + c_1 y + c_2 y^2 \big) \tag{26} $$

Eq. (26) gives a corrected gap for group comparisons, not a deployable age estimate. Section 9.1 gives the fit, the fitted coefficients and the consequences of using the true age.

### 4.8. Models compared and evaluation protocol

**Models and datasets.** Table 13 summarises every model of this report: how it was trained and how it turns window predictions into one age. Table 14 summarises what is done for each dataset: which windows are scored, what the scoring unit is, which subsets are reported, and which corrections and rejection rules are available. Three rules hold for every table. (i) All models are trained on the training split of Temple + Harvard only (`tuh_heedb_v1`, 84,891 recordings, Table 7) and select their epoch on validation recordings; no test cohort is used to fit, tune, select or calibrate a model. One analysis uses the true age of test recordings by design and says so: the lin-all gap correction of Tables 34 and 35, a common practice that is fitted on the scored recordings themselves (cross-fitted by person in-domain, Section 9.5). (ii) The accuracy tables score the raw prediction, without any age-bias correction and without rejection. (iii) The corrections of Tables 32, 33 and 40 are fitted on the normal-report adult validation recordings of the training cohort (Eq. (37), Section 9.1) and applied unchanged to every test cohort and subset; those of Tables 34 and 35 on out-of-fold recordings of the training cohort, or by cross-fitting (Section 9.5). A rejection threshold is the cohort's own 80 % score quantile (Tables 28 and 42 to 47) or a threshold fixed on validation (Table 29).

**Table 13.** The models compared. Training data, input preprocessing and target are those of Tables 6 and 7 for every model; the rows differ in initialisation, schedule, pooling of the windows and ensembling. GPU hours on one A10G. The configuration variants of P4F are in Section 5.4 (Table 18), the models with other encoders in Section 5.5 (Table 21).

| model | initialisation and schedule | pooling of the windows | ensemble and selection | cost | rejection score |
|---|---|---|---|---|---|
| E2L, window model (Section 4.2) | LaBraM base checkpoint; 16 epochs (4 warm-up), batch 512 at lr $4 \times 10^{-4}$ for epochs 1–6, then batch 256 at $2.8 \times 10^{-4}$; 5 minutes of every recording per epoch; Huber loss on the z-scored age, mixup | plain mean of the window predictions, Eq. (9) | one model, epoch 11 selected on validation | 26.6 h | spread of the window predictions |
| L1, two-step attention | E2L's epoch-11 checkpoint plus 4 bag epochs: bags of 8 windows, 32 recordings per step, lr $10^{-4}$, encoder frozen in the first bag epoch, pool and head at 5 × the lr | attention pool, Eq. (10) | one model, epoch selected on validation | +1.1 h | none (windows not saved for every cohort) |
| W4, two-step gated attention | as L1 | gated attention pool (tanh and sigmoid branches) [[18](#ref-18)] | as L1 | +1.1 h | none |
| P3 ensemble (Section 4.3) | LaBraM base checkpoint; one run of 17 epochs in three phases (window, attention only, joint), learning rate restarted for the joint phase, retention term 0.1 (Table 11) | attention pool, Eq. (10) | 5 fold models of a patient-grouped cross-validation (Section 3.3), each selecting its epoch on its own validation fold; prediction = mean of the five, Eq. (20) | 12.5 h per fold | spread, total (Eq. (22)), learned |
| P4 ensemble, the predecessor of P4F | as P3, but one cosine schedule over all 17 epochs, per-window loss 0.5 in the joint phase, every recording drawn twice per epoch (Table 11) | attention pool, Eq. (10) | as P3 | 12.8 h per fold | spread, total, learned |
| **P4F ensemble, the model of this report** (Section 4.4) | as P4, with the window features: 4,028 fixed values per window, standardised and projected to 64 by a trained layer, Eq. (19) | attention pool on the joined 264-d window vector, Eq. (10) | as P3 | 17 h per fold | spread, total, learned |

**Table 14.** What is applied to each dataset. `windows`: which 10 s windows of a recording are scored; `unit`: what one prediction and one error refer to; `subsets`: the groups reported separately (Tables 3, 16, 25 and 32). Every dataset is scored by the six models of Tables 16 and 17 with the raw prediction, and with the four corrections of Eqs. (25) and (26) fitted on the training cohort's validation recordings; the ensembles also with the 20 % rejection.

| dataset | role | windows | unit | subsets | specific to the dataset |
|---|---|---|---|---|---|
| Temple | in-domain test (TUAB evaluation split, adults) | first 5 minutes after a 60 s trim at each end (the training protocol) | recording | normal / abnormal report | patients never in training or validation (Section 3.3) |
| Harvard | in-domain test (held-out patients) | as Temple | recording | normal / abnormal / no report | half of the recordings have no report verdict |
| TDBRAIN | zero-shot | every window, no trim (2-minute files) | session: mean of its eyes-closed and eyes-open file | healthy controls / patients | aggregates only (data use agreement) |
| LEMON | zero-shot | every window after a 60 s trim at each end | recording | all healthy | ages known only as 5-year bins (midpoint used) |
| Dortmund | zero-shot, kept test-only | every window, no trim (3-minute runs) | session: mean of its four runs | all healthy | 208 people recorded twice (Section 6.5) |
| SRM | zero-shot | every window, no trim (4-minute files) | recording | all healthy | the smallest report cohort |

**Metrics.** For a group of $N$ recordings we report the MAE, the mean gap (bias), the Pearson correlation $r$ of $\hat y$ and $y$, and

$$ \mathrm{MAE} = \frac{1}{N} \sum_r \lvert \hat y_r - y_r \rvert, \qquad R^2 = 1 - \frac{\sum_r (\hat y_r - y_r)^2}{\sum_r (y_r - \bar y)^2} \tag{27} $$

with $\bar y$ the group's own mean age, so that $R^2 \le 0$ means no better than predicting that mean. Intervals are 95 % percentile intervals over 2,000 bootstrap resamples of subjects. In-domain cohorts are scored on the first 5 minutes after the trim, the training protocol; external cohorts on every window. A TDBRAIN or Dortmund session is the mean of the predictions of its runs. Section 5.6 scores every cohort on one fixed window instead.

### 4.9. Window-level diagnostics and group comparisons

To see what the confidence measures at the level of a window, we compare, for window $i$ of a recording with $n$ scored windows, its error with three label-free quantities of the ensemble:

$$ p_i = \frac{1}{5}\sum_k p_{ik}, \qquad e_i = \lvert p_i - y_r \rvert, \qquad w_i = \frac{n}{5}\sum_k \alpha_{ik} \tag{28} $$

$$ d_i = \lvert p_i - \hat y_r \rvert, \qquad s_i = \operatorname{sd}_k\big( p_{ik} \big) \tag{29} $$

$e_i$ is the window error, $w_i$ the relative attention weight (1 is the uniform weight), $d_i$ the deviation of the window from the recording's prediction (its share of the spread of Eq. (21)) and $s_i$ the disagreement of the fold models on the window.

A clinical group $G$ is compared with a reference group through the gap $g_r = \hat y_r - y_r$. With $x_r = 1$ for the recordings of $G$ and 0 for the reference, we fit

$$ g_r = \beta\,x_r + c_{b(r)} + \gamma_1\,y_r + \gamma_2\,m_r + \varepsilon_r \tag{30} $$

where $c_b$ is one intercept per 5-year age band, $m_r$ is 1 for men, and the standard error of $\beta$ is clustered by patient. $\beta$ is how much older the group looks at the same age and sex. The age terms take the place of the corrections of Eq. (26), as recommended when the gap is compared between groups [[46](#ref-46)]. The same model with $\lvert g_r \rvert$ on the left gives the group's extra absolute error. P-values over several groups are adjusted for the false discovery rate [[47](#ref-47)].

## 5. Ablation studies

This section measures what each choice contributes: the steps from the classical recipe to the final model (Section 5.1), the training recipe and the development models (Section 5.2), the window features (Section 5.3), the configuration of P4F (Section 5.4), other pre-trained encoders (Section 5.5) and the evaluation window (Section 5.6). Effects are differences of the MAE in years; paired differences come with 95 % intervals over people.

### 5.1. From the classical recipe to the final model

Table 15 collects the steps from the classical recipe to the present models, each with its measured effect. Early steps were measured on the TUAB test set (274 recordings), later ones on the test split of `tuh_heedb_v1` (7,612 recordings).

**Table 15.** Ablations. MAE in years; "n.s." means within the run-to-run noise (seed standard deviation 0.14 years on TUAB).

| change | measured on | MAE before → after |
|---|---|---|
| common average reference at the input | TUAB test | 8.91 → 8.30 |
| pre-trained encoder instead of training from scratch | TUAB test | 9.42 → 8.30 |
| more data: TUAB (2,145 recordings) → full Temple (about 20,000) → Temple + Harvard | TUAB test | 8.23 → 7.26 → 6.70 |
| longer training on Temple + Harvard (8 → 16 epochs, E2L) | Temple + Harvard test | 7.25 → 7.00 |
| 60 Hz line removal for Temple (US mains) | TUAB test | −0.23 |
| recording-level loss with attention pooling (two-step, from E2L) | Temple + Harvard test | 7.00 → 6.09 |
| one phased run from the pre-trained encoder (P3, P4) instead of two steps | Temple + Harvard test | 6.09 → 6.11 / 6.09 (5-fold mean), at 12.5 vs 27.7 GPU hours |
| 5-fold ensemble instead of one fold model | Temple + Harvard test | P3 6.11 → 5.98; P4 6.09 → 5.94 |
| handcrafted window features joined to the class token (P4F, Section 4.4), 5-fold ensemble | Temple + Harvard test | 5.94 → 5.77 |
| layer norm of the projected window features (P4F, fold-0 model, Section 5.4) | Temple + Harvard test | 5.99 → 5.86 |
| pre-trained instead of randomly initialised encoder (P4F, fold-0 model, Section 5.4) | Temple + Harvard test | 6.44 → 5.86 |
| fine-tuned instead of frozen pre-trained encoder (P4F, fold-0 model, Section 5.4) | Temple + Harvard test | 6.97 → 5.86 |
| scoring every window instead of the first 5 minutes | Temple + Harvard test | 6.09 → 5.46 (two-step model) |

What the ablations show:

- **Data and the training objective matter most.** Going from 2,145 to about 85,000 training recordings is worth 1.5 years on the same test set, and the recording-level objective another 0.9 years. In a controlled comparison from the pre-trained encoder at equal budget, the window model reaches 7.64, a bag with mean pooling 6.98 and a bag with attention 6.69: about 70 % of the gain comes from the recording-level loss and 30 % from attention.
- **Where handcrafted features enter decides whether they help.** As extra tokens of the encoder, classical features made a TUAB model memorise (+0.76 years). Joined to the window embedding after the encoder (P4F, Section 4.4), they lower the test MAE of every fold model by 0.16 to 0.19 years and of the ensemble by 0.17 years.
- **The small corpus is memorised.** On TUAB alone the training MAE falls from 7.2 to 1.2 years while the validation MAE stays at 7.8. Of 51 changes tested on TUAB, 7 improved, 7 hurt and 37 were within noise.
- **What did not help:** an L1 loss (+0.41), longer windows of 30 s (+0.44), low-rank adaptation of the encoder (+0.99), classical features as extra tokens (+0.76), other heads, a multi-task normal / abnormal head, window-quality rejection and artifact-aware pooling (all n.s.); on the present models, a penalty on the covariance between age and prediction error in the bag loss (−0.02 years in-domain against a control run, `docs/age_gap_penalty_results.md`) and auxiliary reconstruction and quantisation losses from LaBraM's tokenizer (0.19 to 0.23 years worse, `docs/codebook_aux_p4_results.md`). Dropout of 0.1 in the encoder made the model collapse. Mixup alone is not significant on TUAB and is kept as a regulariser.
- **Longer bag training does not help.** 20 joint epochs tie 4; only the retention term lowered the gap between training and validation error.

### 5.2. Training recipe and development models

Figure 10 follows the three one-run recipes through their training, as the mean and standard deviation over the five fold models of each recipe (`docs/data/mil_phased_cv/cv_curves.csv`). In the window phase (blue background) the encoder and head learn per window and the validation error falls from about 9.5 to 7.5 years. The attention-only phase (yellow), one or two epochs in which only the new attention pool trains, gives the largest single step: the validation error drops by 0.6 to 0.7 years (P3 7.52 to 6.95, P4 7.73 to 7.07). The joint phase (purple) adds another 0.4 to 0.5 years and flattens from about epoch 13. The training-sample error keeps falling to the end (P4 3.63 years) while validation and test stay flat, so the gap between them, the over-fitting, grows with the number of joint epochs: 1.57 years for P1 (4 joint epochs), 2.33 for P3 and 2.96 for P4, with almost the same final validation error (6.59 to 6.60) and test error (6.09 to 6.16 per fold model). The five fold models agree closely: at the last epoch their standard deviation is 0.06 to 0.07 years on validation and 0.01 to 0.03 on test.

![**Figure 10.** Cross-validation of the one-run recipes over epochs: recording MAE in years, mean over the five fold models with the sample standard deviation as error bar, for (a) P1 (10 window, 2 attention-only, 4 joint epochs), (b) P3 and (c) P4 (Table 11). Train-eval: a fixed sample of 500 training recordings per dataset, scored every 4 epochs like validation; validation: each fold model's own validation fold; test: the held-out test split. Background: the training phase. Training on Temple + Harvard; first 5 minutes of every scored recording. `scripts/tech_report_figures.py`.](fig_cv_curves.png)

Figure 11 compares the three recipes epoch by epoch. P4, whose attention-only phase comes two epochs earlier, is significantly better than P3 at epochs 8 and 9 on validation and LEMON (and also at 6, 11 and 12 on test), and better than P1 through most of training; from about epoch 13 the three recipes converge to the same validation and test error.

![**Figure 11.** The three one-run recipes compared over epochs: (a) validation MAE (each fold model's own fold), (b) test MAE (held out), (c) LEMON MAE (zero-shot), fold mean ± standard deviation, in years. Dotted lines: the first attention-only epoch of each recipe. Stars: epochs at which P4 differs from P3 or from P1, $p < 0.05$ in a two-sided Welch $t$-test computed from the two recipes' fold means, standard deviations and $n = 5$ (it measures the spread between fold models, not the sampling of the test recordings). `scripts/tech_report_figures.py`.](fig_cv_compare.png)

Figure 12 splits the test curves of Figure 11(b) by data cohort. The order of the recipes is the same in every cohort: P4 leads from its earlier attention phase (epoch 8) to about epoch 12, P1 trails until its joint phase, and at the last epoch the three recipes are within 0.07 to 0.15 years of each other in every cohort. No difference between P4 and P3 is significant after epoch 13 in any cohort (after epoch 12 over all test recordings); P1 stays about 0.1 years behind on the Harvard normal and no-report recordings, small but consistent across its fold models (significant up to its last epoch). The abnormal-report recordings carry the largest fold-to-fold spread (Temple ±0.3 years at the end), the Harvard cohorts the smallest.

![**Figure 12.** Held-out test MAE per data cohort over epochs, the three one-run recipes (fold mean ± standard deviation): (a) Temple, normal report (149 recordings), (b) Temple, abnormal report (125), (c) Harvard, normal report (1,518), (d) Harvard, abnormal report (2,253), (e) Harvard, no report (3,567), (f) LEMON, zero-shot (214). Dotted lines and stars as in Figure 11.](fig_cv_cohorts.png)

**Development models.** Table 16 gives the models that led from the window model to P4F, in the protocol of Table 3; its subsets are discussed in Section 6.1. The two-step attention models L1 and W4 are close to the ensembles in-domain and best on LEMON (4.51 years for W4) and, before the features, on Temple's normal recordings (4.41 for L1), but on TDBRAIN and SRM they are no better than the window model, while the ensembles stay ahead there: training in one run with five fold models is what makes the attention models robust outside the training data. The ensembles improve on the window model on every cohort; the P4F ensemble by 1.26 years on Harvard and 0.31 to 0.64 years on the external cohorts. P4 is better than P3 on Harvard, TDBRAIN, LEMON and Dortmund and P3 on Temple's abnormal reports and SRM; P4, the recipe with the lower validation error, is the base of P4F. The P4F ensemble has the lowest MAE in 12 of the 14 rows; P3 leads on Temple's abnormal reports and W4 on LEMON.

**Table 16.** The development models: MAE in years and, in brackets, $R^2$, by cohort and subset. Adults; `n`: recordings (TDBRAIN and Dortmund: sessions); subsets by EEG report (Temple, Harvard) or clinical group (TDBRAIN); the research cohorts hold healthy volunteers only. $R^2$ uses each row's own mean age, so it is low for subsets with a narrow age range. Models: the window model E2L; two attention models trained in two steps from E2L's checkpoint (4 bag epochs, `docs/mil_stage1_results.md`), L1 with the attention pool of Eq. (10) and W4 with a gated attention pool [[18](#ref-18)]; the one-run attention ensembles P3 and P4 (Section 4); and the report's model, the P4F ensemble (Section 4.4). Bold: the best model of the row (ties bold). 95 % intervals are in Tables 42 to 47, those of the P4F ensemble also in Table 3.

| cohort | subset | n | E2L | L1 | W4 | P3 ens. | P4 ens. | P4F ens. |
|---|---|---|---|---|---|---|---|---|
| Temple, in-domain | all | 272 | 6.40 (0.78) | 6.01 (0.79) | 6.05 (0.79) | 5.87 (0.81) | 5.87 (0.81) | **5.85** (0.81) |
|  | normal report | 149 | 4.91 (0.85) | 4.41 (0.88) | 4.45 (0.88) | 4.61 (0.87) | 4.52 (0.87) | **4.38** (0.88) |
|  | abnormal report | 123 | 8.21 (0.62) | 7.94 (0.62) | 7.98 (0.61) | **7.39** (0.67) | 7.50 (0.67) | 7.64 (0.65) |
| Harvard, in-domain | all | 7,338 | 7.02 (0.79) | 6.09 (0.83) | 6.10 (0.83) | 5.98 (0.84) | 5.94 (0.84) | **5.76** (0.85) |
|  | normal report | 1,518 | 7.12 (0.78) | 5.71 (0.83) | 5.72 (0.83) | 5.73 (0.84) | 5.69 (0.84) | **5.56** (0.85) |
|  | abnormal report | 2,253 | 7.56 (0.75) | 6.79 (0.78) | 6.77 (0.78) | 6.52 (0.80) | 6.49 (0.80) | **6.34** (0.80) |
|  | no report | 3,567 | 6.64 (0.81) | 5.80 (0.84) | 5.83 (0.84) | 5.74 (0.85) | 5.70 (0.85) | **5.48** (0.86) |
| TDBRAIN, zero-shot | all | 1,113 | 5.32 (0.80) | 5.35 (0.80) | 5.34 (0.80) | 5.14 (0.82) | 4.92 (0.83) | **4.68** (0.85) |
|  | healthy controls | 179 | 5.28 (0.81) | 5.40 (0.78) | 5.57 (0.76) | 5.15 (0.81) | 4.96 (0.82) | **4.86** (0.84) |
|  | patients | 934 | 5.33 (0.80) | 5.34 (0.80) | 5.29 (0.80) | 5.14 (0.81) | 4.92 (0.83) | **4.65** (0.84) |
| LEMON, zero-shot | all, healthy | 214 | 5.20 (0.88) | 4.56 (0.91) | **4.51** (0.91) | 4.70 (0.90) | 4.67 (0.90) | 4.77 (0.91) |
| Dortmund, zero-shot | all, healthy | 816 | 5.01 (0.81) | 4.87 (0.82) | 4.92 (0.82) | 4.72 (0.83) | 4.53 (0.85) | **4.42** (0.85) |
| SRM, zero-shot | all, healthy | 152 | 5.01 (0.77) | 5.23 (0.74) | 5.23 (0.74) | 4.75 (0.79) | 4.84 (0.79) | **4.70** (0.80) |

Table 17 splits the error of the development models by age group.

**Table 17.** MAE in years and, in brackets, the mean gap (bias) by age group and model, raw predictions. In-domain: the Temple and Harvard test recordings; external: the four zero-shot cohorts of volunteers and outpatients pooled (TDBRAIN and Dortmund as sessions). Models as in Table 16. Bold: the best model of the row. Per-cohort values: `docs/data/external_eval/tech_report/age_groups.csv`.

| set | age | n | E2L | L1 | W4 | P3 ens. | P4 ens. | P4F ens. |
|---|---|---|---|---|---|---|---|---|
| Temple + Harvard | 18–29 | 1,246 | 7.43 (+7.2) | 4.39 (+3.2) | 4.42 (+3.4) | **4.25** (+3.2) | 4.32 (+3.5) | 4.35 (+3.6) |
|  | 30–39 | 846 | 6.24 (+4.7) | 6.03 (+2.6) | 5.95 (+2.6) | 5.98 (+2.5) | 5.98 (+2.8) | **5.76** (+2.7) |
|  | 40–49 | 899 | 6.35 (+2.8) | 6.64 (+2.2) | 6.67 (+2.2) | 6.64 (+2.2) | 6.57 (+2.5) | **6.33** (+2.3) |
|  | 50–59 | 1,212 | **5.54** (+0.7) | 6.12 (+1.5) | 6.15 (+1.5) | 6.07 (+1.7) | 5.91 (+1.7) | 5.65 (+1.5) |
|  | 60–69 | 1,456 | 5.73 (−2.6) | 6.04 (−0.6) | 6.06 (−0.6) | 5.93 (−0.4) | 5.64 (−0.6) | **5.48** (−0.6) |
|  | 70+ | 1,951 | 9.20 (−8.8) | 6.94 (−5.3) | 6.96 (−5.3) | 6.75 (−5.2) | 6.90 (−5.8) | **6.70** (−5.6) |
|  | all | 7,610 | 7.00 (−0.6) | 6.08 (−0.1) | 6.10 (−0.1) | 5.98 (−0.1) | 5.94 (−0.1) | **5.77** (−0.1) |
| TDBRAIN, LEMON, Dortmund, SRM | 18–29 | 554 | 3.39 (+2.0) | 3.19 (+0.4) | 3.10 (+0.6) | **3.02** (+0.7) | 3.09 (+1.5) | 3.56 (+2.4) |
|  | 30–39 | 413 | 4.47 (−0.0) | 5.20 (−0.3) | 4.97 (−0.7) | 4.71 (−0.5) | 4.57 (+0.2) | **4.39** (+0.9) |
|  | 40–49 | 403 | 5.58 (−0.9) | 5.92 (−0.2) | 5.98 (−0.8) | 5.68 (−0.6) | 5.42 (−0.2) | **5.12** (+0.4) |
|  | 50–59 | 459 | 5.61 (−3.3) | 5.48 (−1.6) | 5.72 (−2.3) | 5.38 (−2.0) | 5.03 (−1.9) | **4.62** (−1.4) |
|  | 60–69 | 331 | 6.61 (−5.1) | 6.05 (−2.6) | 6.05 (−3.1) | 6.08 (−3.5) | 5.71 (−3.7) | **5.12** (−3.2) |
|  | 70+ | 135 | 8.50 (−8.0) | **6.53** (−4.7) | 6.70 (−5.0) | 6.73 (−5.3) | 6.86 (−6.0) | 6.59 (−5.9) |
|  | all | 2,295 | 5.18 (−1.6) | 5.10 (−1.0) | 5.10 (−1.3) | 4.92 (−1.2) | 4.75 (−0.9) | **4.60** (−0.3) |

**Age groups (Table 17).** Every model over-predicts the young and under-predicts the old. The window model E2L does so most: +7.2 years at 18–29 and −8.8 years from 70 in-domain. The attention models halve the young offset (+3.2 to +3.6 years) and reduce the old one to −5.2 to −5.8 years, which is where most of their gain over E2L comes from. Near the middle of the training age distribution, 40–59 years, E2L is as good as or better than the attention models in-domain, because the error of a compressed model is smallest near the mean. The two-step attention models L1 and W4 are within 0.1 years of each other in every age group. The window features (P4F against P4) lower the in-domain error in every age group from 30 years on (by 0.16 to 0.26 years) and the external error from 30 years on (by 0.18 to 0.59 years); at 18–29 they are level in-domain and 0.47 years worse externally, because P4F predicts the young healthy adults older (mean gap +2.4 against +1.5 years; Section 5.3).

### 5.3. Window features

Section 4.4 defines the window features and P4F. In the protocol of Table 3 the **P4F ensemble** (the mean of its five fold models, Eq. (20)) has 5.77 years in-domain against 5.94 for the P4 ensemble (Δ −0.17 [−0.22, −0.12]; Harvard −0.18 [−0.23, −0.13], Temple −0.01 [−0.28, +0.24]) and 4.68 against 4.92 on TDBRAIN (−0.24 [−0.36, −0.12]); LEMON (+0.10), Dortmund (−0.11 [−0.26, +0.04]) and SRM (−0.14) are level, every interval including 0. Every fold model gains 0.16 to 0.19 years on the test split. One caveat concerns uncorrected predictions. With the features the model predicts the healthy research cohorts 1.1 to 1.5 years older (mean gap on LEMON −0.8 → +0.7, Dortmund −1.1 → −0.0, SRM −1.1 → +0.2 years), so the MAE of their adults of 18 to 29 years, already predicted too old, rises: LEMON +0.78 [+0.39, +1.16], Dortmund +0.71 [+0.40, +1.00], SRM +1.23 [+0.46, +2.18]; over the four cohorts of volunteers and outpatients 3.09 → 3.56 years. After the linear age-bias correction (lin-all, Section 6.3) the same age group is better with the features (−0.62 [−0.79, −0.46] over the four cohorts), and from 40 to 69 years these cohorts gain 0.30 to 0.59 years with the features as predicted. The numbers are in `docs/data/external_eval/tech_report/fm_encoders/` (`F.csv`, `Fcorr.csv`, `Fyoung.csv`), the full comparison in `docs/window_features.md` (Section 14). The P4 values quoted here can differ from Table 16 by 0.01 years in-domain: the fold-3 model enters the test split with epoch 15, whose test predictions were saved, instead of its best epoch 16 (both score 6.12 years on test).

**What the model uses.** Figure 13 relates the features to age and to what the trained model does with them. Single features follow age only weakly. Across the 604 Dortmund participants the posterior peak alpha frequency falls with age (Spearman ρ = −0.21, Figure 13(a)) and the 1/f exponent falls, a flatter spectrum (ρ = −0.34, Figure 13(b)); the median absolute correlation of a block's features with age is 0.05 to 0.20 (Figure 13(c), Table 12). The trained projection does not follow that order (Figure 13(d)). The band covariances, a quarter of the values with a median correlation of 0.07, hold 48 % of its squared weight in every fold model (47.8 to 48.6 %), and connectivity holds 33 %. The per-channel summaries that follow age most, the spectral and the time-domain block, hold 7 % together. Our reading, which no run has tested: the model takes from the features mainly what the class token does not already hold, the spatial pattern of band power and coupling, and not the spectrum of single channels, which a network reading 1 s patches can learn itself. Two diagnostics on a fold-0 model (the variant without the layer norm, 600 test recordings; `docs/window_features.md`, Section 10.2) show how the features are used. In the head the feature part is small: its contribution to a window's prediction has a standard deviation of 3.8 years over windows against 15.7 years for the class-token part. In the attention score it is almost as large as the class-token part (root mean square 1.73 against 1.99), so the features act mostly on which windows count. Replacing the features by their training mean costs that model 1.06 years.

![**Figure 13.** The features and age, and what the trained model reads. (a) Peak alpha frequency, mean of the posterior channels, and (b) 1/f exponent, mean of the 19 channels, against age: one point per Dortmund participant (604 people), with the Spearman correlation. (c) Absolute Spearman correlation with age of every feature, by block: box = interquartile range, line = median. (d) Share of the squared weights of the trained projection $\mathbf{W}$ of Eq. (19) per block: mean of the five P4F fold models, with the range over the folds; diamonds: the block's share of the 4,028 values. `scripts/tech_report_feature_figures.py`.](fig_window_features_use.png)

### 5.4. Configuration of P4F on one fold

Which parts of P4F matter, and could other features replace or add to the window features? Each run of this section changes one part of P4F and is trained once on fold 0, with the split, schedule (Table 11), seed and test split of P4F's own fold-0 model, the reference. The runs are single fold models, not ensembles, scored in the protocol of Table 3 (`scripts/p4f_ablation_report.py`; numbers in `docs/data/external_eval/tech_report/p4f_ablation/`). Table 18 lists them with their training log, Table 19 gives the paired change of the MAE per set, Figure 14 the training curves and Table 20 what the attention pool does.

The runs fall into three groups. **Ablations of P4F**: P4, without the window features; noLN, P4F without the layer norm of Eq. (19). **Further features**, each added to noLN, the configuration they were first tested on: learned filter-bank covariances (GREEN [[48](#ref-48)]: Gaussian band filters with trained centre and width, the band covariances reduced by a trained bilinear map and taken to the log domain, trained with the model); microstates (MS [[49](#ref-49)]: every sample of the 2–20 Hz signal fitted to five scalp maps learned on training windows, with their coverage, duration, occurrence, transitions and explained variance, 36 values); amplitude-envelope correlation (AEC [[50](#ref-50)]: orthogonalised, of the 171 channel pairs in five bands, 855 values); complexity (CPLX: per channel the Higuchi, Katz and Petrosian fractal dimension, the DFA exponent of the signal and the permutation entropy, 114 values); slow dynamics (SLOW: one vector per recording from its first 5 minutes, per channel the DFA exponent of the theta, alpha and beta envelope, burst rate and duration and the envelope's coefficient of variation, 228 values, projected to 16 and joined to every window of the recording); and ALL, the five together. REC combines what the first round suggested: the layer norm kept, only the 1 Hz bins, band covariances and connectivity of Table 12 (3,572 of the 4,028 values), and GREEN. **The encoder**: SCR, P4F with a randomly initialised encoder (no layer decay, as for training from scratch); FRZ, P4F with the pre-trained encoder frozen, so that only the head, the attention pool and the feature projection train (0.29 M of 6.1 M parameters).

**Table 18.** The configuration runs on fold 0. Validation: the fold-0 validation fold at the best epoch; test: the test split at that epoch, as logged in training (7,612 recordings, two under 18); training sample: 500 training recordings per dataset at the last epoch. MAE in years. The extra features (GREEN to ALL) are added to noLN.

| run | change against P4F | best epoch | validation | test | training sample |
|---|---|---|---|---|---|
| P4F | the reference: the fold-0 model of the P4F ensemble | 15 | 6.38 | 5.87 | 3.58 |
| P4 | no window features | 15 | 6.59 | 6.06 | 3.71 |
| noLN | no layer norm in Eq. (19) | 15 | 6.42 | 5.99 | 3.59 |
| noLN + GREEN | learned filter-bank covariances | 15 | 6.40 | 5.89 | 3.57 |
| noLN + MS | microstates, 36 values | 14 | 6.44 | 5.97 | 4.09 |
| noLN + AEC | amplitude-envelope correlation, 855 values | 15 | 6.41 | 5.96 | 3.63 |
| noLN + CPLX | complexity, 114 values | 15 | 6.39 | 5.92 | 3.61 |
| noLN + SLOW | slow dynamics per recording, 228 values | 14 | 6.42 | 5.98 | 3.61 |
| noLN + ALL | the five above together | 15 | 6.39 | 5.93 | 3.62 |
| REC | 1 Hz bins, covariances and connectivity only, plus GREEN, layer norm kept | 15 | 6.37 | 5.86 | 3.53 |
| SCR | encoder randomly initialised | 16 | 6.96 | 6.44 | 5.52 |
| FRZ | pre-trained encoder frozen | 16 | 7.44 | 6.97 | 6.79 |

![**Figure 14.** Training of the configuration runs on fold 0: recording MAE in years per epoch on (a) the validation fold and (b) the held-out test split, for P4, noLN, P4F (`P4F_LN`), SCR and FRZ. Background: the training phase (window, attention only, joint; Table 11). `scripts/p4f_ablation_report.py`.](fig_p4f_ablation_curves.png)

**Table 19.** Change of the MAE against P4F's fold-0 model, in years, with the 95 % paired bootstrap interval over people (2,000 draws), in the protocol of Table 3: adults, Temple and Harvard on their first 5 minutes (7,610 recordings), the external cohorts on every window, TDBRAIN and Dortmund as sessions. MAE of P4F's fold-0 model: 5.86 in-domain, 4.77 on TDBRAIN, 4.81 on LEMON, 4.53 on Dortmund, 4.96 on SRM and 4.70 on the four external cohorts pooled (2,295 units). Single cohorts: the change, with * where the interval excludes 0. Last column: the change of the five extra features against noLN, the configuration they were added to (in-domain, with its interval; `sets_vs_noLN.csv`). Positive = worse than the reference.

| run | Temple + Harvard | TDBRAIN | LEMON | Dortmund | SRM | external, pooled | against noLN, Temple + Harvard |
|---|---|---|---|---|---|---|---|
| P4 | +0.19 [+0.12, +0.26] | +0.23* | −0.08 | +0.05 | +0.05 | +0.12 [+0.01, +0.24] | |
| noLN | +0.12 [+0.07, +0.18] | +0.04 | −0.05 | −0.03 | −0.33 | −0.02 [−0.10, +0.06] | |
| noLN + GREEN | +0.02 [−0.03, +0.07] | −0.01 | −0.41* | −0.10 | −0.14 | −0.09 [−0.17, −0.01] | −0.10 [−0.16, −0.05] |
| noLN + MS | +0.10 [+0.05, +0.16] | +0.11 | +0.25 | −0.10 | −0.27 | +0.03 [−0.05, +0.11] | −0.02 [−0.07, +0.03] |
| noLN + AEC | +0.09 [+0.03, +0.14] | +0.10 | −0.15 | −0.04 | −0.17 | +0.01 [−0.07, +0.09] | −0.04 [−0.09, +0.01] |
| noLN + CPLX | +0.05 [−0.00, +0.11] | +0.01 | −0.25 | −0.07 | −0.52* | −0.08 [−0.16, +0.01] | −0.07 [−0.12, −0.02] |
| noLN + SLOW | +0.11 [+0.05, +0.16] | +0.09 | +0.00 | −0.05 | +0.01 | +0.03 [−0.06, +0.12] | −0.01 [−0.06, +0.04] |
| noLN + ALL | +0.06 [+0.00, +0.12] | −0.01 | −0.28 | −0.10 | −0.15 | −0.08 [−0.16, +0.01] | −0.06 [−0.11, −0.01] |
| REC | −0.00 [−0.05, +0.05] | +0.10 | +0.19 | −0.11 | +0.28 | +0.05 [−0.04, +0.13] | |
| SCR | +0.58 [+0.48, +0.68] | +1.05* | +1.88* | +0.86* | +1.48* | +1.09 [+0.92, +1.26] | |
| FRZ | +1.10 [+0.99, +1.23] | +1.38* | +2.22* | +1.45* | +2.42* | +1.55 [+1.36, +1.76] | |

What Tables 18 and 19 and Figure 14 show:

- **The window features and their layer norm both count.** Without the features the fold-0 model is 0.19 years worse in-domain ([+0.12, +0.26]) and 0.12 years worse on the external cohorts pooled ([+0.01, +0.24]), the gain of the ensemble (0.17 years, Table 3) on one fold. Without the layer norm of Eq. (19) it is 0.12 years worse in-domain ([+0.07, +0.18], Harvard +0.13) and level externally (−0.02). The layer norm puts the 64 projected feature values on a fixed scale next to the class token, whatever the spread of the standardised features in a cohort. On the test split both differences appear in the attention-only phase and hold to the last epoch; on the validation fold the layer norm's lead is smaller (6.38 against 6.42 years at the best epoch; Figure 14).
- **No further feature family adds to P4F.** Added to noLN, the learned filter-bank covariances gain 0.10 years in-domain ([−0.16, −0.05]) and the complexity block 0.07 ([−0.12, −0.02]); microstates, amplitude-envelope correlation and slow dynamics are level, and all five together gain 0.06. None reaches P4F with its layer norm (GREEN +0.02 [−0.03, +0.07] against it), and REC, which keeps the layer norm and adds GREEN, is level with P4F in-domain (−0.00 [−0.05, +0.05]) and on the external cohorts pooled (+0.05 [−0.04, +0.13]). Single cohorts move by more: GREEN is 0.41 years better on LEMON ([−0.69, −0.13]) and CPLX 0.52 on SRM ([−0.99, −0.04]), but REC, MS and GREEN are 0.32 to 0.47 years worse on TDBRAIN's 179 healthy controls (`sets.csv`) and MS 0.30 worse on LEMON than noLN; with one fold model per configuration, these shifts on cohorts of 150 to 200 people are not a basis for a choice. P4F is kept as it is.
- **The pre-trained encoder is worth more outside the training data.** A randomly initialised encoder costs 0.58 years in-domain ([+0.48, +0.68]) and 1.09 years on the external cohorts ([+0.92, +1.26]), 0.9 to 1.9 years on each; 84,891 training recordings do not replace pre-training. Freezing the pre-trained encoder costs 1.10 years in-domain and 1.55 externally: fine-tuning it is worth more than its initialisation. Both runs under-fit rather than over-fit: their training-sample error at the last epoch is 5.52 and 6.79 years against 3.58 for P4F (Table 18), and their validation error still falls slowly at the last epoch (Figure 14).

**Caveat.** Each configuration was trained once. A rerun of the same configuration from the same checkpoint differed by up to 0.07 years on Dortmund with an interval over people excluding 0 (`docs/age_gap_penalty_results.md`), so an interval of Table 19 covers the sampling of people, not the run-to-run noise. Differences of 0.1 years or less are within that noise; the layer norm (0.12), the features (0.19) and the encoder (0.58 and 1.10) are larger.

**What the attention pool does.** For a recording with $n$ scored windows and attention weights $\alpha_i$ (Eq. (10), $\sum_i \alpha_i = 1$), window predictions $p_i$ and true age $y$, we measure how many windows the pool uses, how much it favours single windows, and whether it favours the accurate ones:

$$ n_{\mathrm{eff}} / n = \frac{1}{n \sum_i \alpha_i^2}, \qquad w_{\max} = n \max_i \alpha_i, \qquad \rho_r = \operatorname{Spearman}_i\big( \alpha_i,\ \lvert p_i - y \rvert \big) \tag{31} $$

$n_{\mathrm{eff}}/n$ is 1 when every window has the same weight and $1/n$ when one window has all of it; $w_{\max}$ is the largest weight relative to the uniform $1/n$; $\rho_r < 0$ means that windows with more weight have a smaller error. Table 20 gives the medians over the test recordings and the MAE of the attention-pooled prediction against the plain mean of the window predictions.

**Table 20.** The attention pool of the fold-0 models on the Temple and Harvard test split (7,612 recordings, median 30 windows each, the first 5 minutes). Medians over recordings of $n_{\mathrm{eff}}/n$, $w_{\max}$ and $\rho_r$ of Eq. (31); share of recordings with $\rho_r < 0$; MAE in years of the attention-pooled prediction and of the plain mean of the window predictions; window SD: median standard deviation of the window predictions within a recording, in years. `attention.csv`.

| run | $n_{\mathrm{eff}}/n$ | $w_{\max}$ | median $\rho_r$ | share $\rho_r < 0$ | MAE, attention | MAE, plain mean | window SD |
|---|---|---|---|---|---|---|---|
| P4 | 0.84 | 1.95 | −0.15 | 0.60 | 6.06 | 6.67 | 6.88 |
| P4F | 0.82 | 2.03 | −0.14 | 0.60 | 5.87 | 6.50 | 6.94 |
| noLN | 0.82 | 2.07 | −0.17 | 0.63 | 5.99 | 6.62 | 6.97 |
| noLN + GREEN | 0.82 | 2.07 | −0.17 | 0.62 | 5.89 | 6.53 | 7.01 |
| noLN + ALL | 0.82 | 2.09 | −0.17 | 0.62 | 5.93 | 6.59 | 6.86 |
| REC | 0.84 | 1.94 | −0.18 | 0.63 | 5.87 | 6.54 | 6.80 |
| SCR | 0.76 | 2.41 | −0.24 | 0.63 | 6.44 | 7.54 | 7.42 |
| FRZ | 0.78 | 2.29 | −0.25 | 0.65 | 6.97 | 8.14 | 7.24 |

The pool spreads its weight: P4F keeps an effective 82 % of the windows, and its largest weight is about twice the uniform one. Within a recording, windows with more weight tend to have a smaller error (median $\rho_r = -0.14$, negative in 60 % of the recordings), and pooling by attention instead of the plain mean lowers the MAE by 0.64 years (6.50 → 5.87; P4 0.62). The features change none of this: every feature variant lies at 0.81 to 0.84 and −0.14 to −0.18 (all runs in `attention.csv`). The weaker the encoder, the more the pool does: with a random or a frozen encoder the window predictions spread more (window SD 7.2 to 7.4 years), the pool concentrates on fewer windows (0.76 and 0.78), its weights follow the window error more closely (−0.24 and −0.25), and it gains 1.09 and 1.16 years over the plain mean.

### 5.5. Other pre-trained encoders: REVE and CBraMod

LaBraM is one of several pre-trained EEG encoders. To see how much of the result is the encoder, we replaced it by two others in the pipeline of Section 4, with the same input (Table 6), attention pooling (Eq. (10)), head, schedule of 17 epochs in three phases (Table 11), folds and test split: CBraMod [[14](#ref-14)], a transformer whose attention runs separately across channels and across time, pre-trained on the Temple corpus, and REVE [[15](#ref-15)], an encoder of 69 million parameters pre-trained on over 60,000 hours of EEG from 92 datasets, which encodes the electrode positions and so accepts any montage. Table 21 lists the three and the development runs on fold 0 that chose each recipe. The LaBraM model of the comparison is P4F, the report's model (Section 4.4). All numbers of this section come from the comparison in `docs/fm_encoder_summary.md` (notebook and PDF in `notebooks/`, run log in `docs/fm_encoder_onboarding.md`), re-scored here in the protocol of Table 16 by `scripts/tech_report_fm_tables.py` (Tables 22 and 23; the numbers behind them in `docs/data/external_eval/tech_report/fm_encoders/`).

**Pre-training overlap.** CBraMod's pre-training corpus (TUEG) contains the Temple recordings, test split included, and REVE's contains Temple, TDBRAIN and SRM. These encoders saw those signals without any age, in self-supervised pre-training, so their scores on them are not zero-shot in the strict sense of Section 9.4. Harvard, LEMON and Dortmund are clean for all three encoders, and the comparison below decides on them.

**Table 21.** The three encoders, their fine-tuning and the development runs on fold 0. Parameters of the whole model (encoder, readout, pool and head). Validation and test MAE in years of the fold-0 model at its best validation epoch, as logged in training (the test split here includes two recordings under 18). Training time per fold and inference speed on one A10G GPU, inference in 10 s windows of 19 channels per second.

| | LaBraM (P4) | CBraMod | REVE |
|---|---|---|---|
| encoder | LaBraM-base [[12](#ref-12)] | CBraMod [[14](#ref-14)] | REVE-base [[15](#ref-15)] |
| parameters | 5.8 M | 12.5 M | 69.3 M |
| pre-training data | about 2,500 h, 16 sources (about 20 datasets) | about 9,000 h, TUEG | over 60,000 h, 92 datasets |
| input normalisation | none | 0.3 Hz high-pass, ±100 µV clip | z-score per window |
| fold 0 with the P4 recipe | 6.59 / 6.06 | 8.56 / 8.19 | over-fitted, stopped after epoch 5 (7.87 / 7.57); with stochastic depth 0.1: 6.55 / 5.94; only the last 6 of 22 layers trained: 7.17 / 6.63 |
| recipe kept | P4 (Table 11) | the authors' settings: every encoder layer at learning rate $10^{-4}$ without layer decay, head $5 \times 10^{-4}$, gradient clipping at 1, all 190 tokens of a window read out by one linear layer instead of their mean, no mixup | the authors' protocol: only the head trains in epoch 0, then every layer at $10^{-4}$ (head $5 \times 10^{-4}$), gradient clipping at 2, REVE's pre-trained attention readout, noise on the electrode positions, mixup $\alpha = 1$ |
| fold 0 with the recipe kept | 6.59 / 6.06 | 7.18 / 6.72 | 6.43 / 5.81 |
| folds trained | 5 | 1 | 5 |
| training time per fold | 12.8 h | about 13 h | about 39 h |
| inference, windows per second | 2,726 | 3,329 | 820 |

The recipe matters as much as the encoder. With the P4 recipe REVE memorised its training recordings within three epochs (5.5 years on the training sample against 7.7 on validation), and CBraMod fitted slowly (8.3 years on the training sample); their authors' settings gained 1.5 years on test for CBraMod and 0.1 to 0.8 years for REVE against its P4-recipe variants. REVE was then trained on all five folds. CBraMod, worse than LaBraM on every set on fold 0, was not trained further. REVE is trained without the window features: the one REVE run with them, on fold 0, trained worse than REVE alone (validation 9.6 years after 7 of 17 epochs against 7.6 to 8.6 for REVE alone) and was stopped (`docs/window_features.md`, Section 8.4).

The **REVE ensemble** is the mean of its five fold models, as Eq. (20). With $\hat y^{P4F}_r$ and $\hat y^{REVE}_r$ the means of Eq. (20) over the five P4F and the five REVE fold models, the **P4F + REVE ensemble** is their mean at equal weight:

$$ \hat y^{P4F+REVE}_r = \tfrac{1}{2}\big( \hat y^{P4F}_r + \hat y^{REVE}_r \big) \tag{32} $$

(`labram/eval/fm_compare.py::_add_cv`). It has 10 models, 376.9 M parameters, about 280 GPU hours of training and about 120 windows per second at inference, against 30.6 M, 85 hours and about 440 for the P4F ensemble. A learned weight between the LaBraM and the REVE ensemble, fitted for the P4 ensemble on out-of-fold validation recordings, came out at 0.42 for LaBraM and changed the test MAE by −0.02 years, so the weights are kept equal (`docs/data/fm_encoders/ensemble_weights/`).

**Table 22.** The P4F, REVE and P4F + REVE ensembles by cohort and subset, in the protocol of Table 16 (adults; first 5 minutes in-domain, every window externally; TDBRAIN and Dortmund as sessions). MAE in years and, in brackets, $R^2$; Δ = MAE minus that of the P4F ensemble on the same units, with its 95 % paired bootstrap interval over people. Bold: the lowest MAE of the row (ties bold).

| cohort | subset | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |
|---|---|---|---|---|---|---|---|
| Temple, in-domain | all | 272 | 5.85 (0.81) | 6.12 (0.80) | **5.79** (0.81) | +0.27 [−0.20, +0.72] | −0.06 [−0.31, +0.18] |
|  | normal report | 149 | 4.38 (0.88) | 4.66 (0.86) | **4.35** (0.88) | +0.28 [−0.17, +0.76] | −0.02 [−0.26, +0.22] |
|  | abnormal report | 123 | 7.64 (0.65) | 7.90 (0.65) | **7.54** (0.67) | +0.25 [−0.54, +1.07] | −0.10 [−0.54, +0.34] |
| Harvard, in-domain | all | 7,338 | 5.76 (0.85) | 5.62 (0.85) | **5.55** (0.86) | −0.14 [−0.22, −0.08] | −0.22 [−0.26, −0.18] |
|  | normal report | 1,518 | 5.56 (0.85) | 5.41 (0.85) | **5.36** (0.86) | −0.16 [−0.30, −0.01] | −0.20 [−0.28, −0.13] |
|  | abnormal report | 2,253 | 6.34 (0.80) | 6.18 (0.81) | **6.11** (0.82) | −0.16 [−0.31, −0.02] | −0.24 [−0.32, −0.16] |
|  | no report | 3,567 | 5.48 (0.86) | 5.36 (0.86) | **5.27** (0.87) | −0.13 [−0.23, −0.02] | −0.21 [−0.27, −0.16] |
| Temple + Harvard | all | 7,610 | 5.77 (0.85) | 5.64 (0.85) | **5.55** (0.86) | −0.13 [−0.20, −0.05] | −0.21 [−0.25, −0.17] |
| TDBRAIN, zero-shot (sessions) | all | 1,113 | 4.68 (0.85) | 4.88 (0.83) | **4.58** (0.85) | +0.20 [+0.02, +0.37] | −0.10 [−0.19, −0.00] |
|  | healthy controls | 179 | 4.86 (0.84) | 5.04 (0.82) | **4.71** (0.84) | +0.17 [−0.32, +0.67] | −0.15 [−0.42, +0.12] |
|  | patients | 934 | 4.65 (0.84) | 4.85 (0.83) | **4.56** (0.85) | +0.20 [+0.02, +0.37] | −0.09 [−0.19, +0.01] |
| LEMON, zero-shot | all, healthy | 214 | 4.77 (0.91) | 4.95 (0.89) | **4.68** (0.91) | +0.18 [−0.20, +0.57] | −0.10 [−0.29, +0.12] |
| Dortmund, zero-shot (sessions) | all, healthy | 816 | 4.42 (0.85) | 4.63 (0.84) | **4.38** (0.86) | +0.21 [+0.00, +0.42] | −0.04 [−0.15, +0.07] |
| SRM, zero-shot | all, healthy | 152 | 4.70 (0.80) | 5.19 (0.74) | **4.52** (0.80) | +0.49 [−0.18, +1.16] | −0.18 [−0.58, +0.22] |

What Table 22 shows:

- **REVE ensemble against P4F.** It is better on the Harvard test recordings in every report group (−0.13 to −0.16 years, intervals excluding 0) and level on Temple (+0.27 [−0.20, +0.72]). On no external cohort is it better: LEMON +0.18 and SRM +0.49 have intervals including 0, and per session it is behind on TDBRAIN (+0.20 [+0.02, +0.37]) and on Dortmund (+0.21 [+0.00, +0.42]; the lower bound is +0.002). The rule fixed before the runs (better on Harvard, not worse on LEMON and Dortmund; `docs/fm_encoder_summary.md` Section 2) is defined per file. Per file the REVE ensemble passes it (Dortmund +0.10 [−0.08, +0.29], TDBRAIN +0.05 [−0.11, +0.21]); per session it fails on Dortmund by the narrowest margin. So the REVE ensemble is no clear replacement for LaBraM with window features. Against the P4 ensemble it was: −0.32 [−0.39, −0.25] on Harvard, level on every external cohort.
- **Single REVE models do not replace single P4F models.** On the Harvard test recordings each is level with the P4F model of its fold (−0.02 to −0.08 years, every interval including 0), and per file it is worse on LEMON in two folds (+0.46 each) and on Dortmund in four (+0.27 to +0.45). REVE gains more from averaging its five fold models: 0.17 years on the test split from the fold-0 model to the ensemble, against 0.10 for P4F.
- **P4F + REVE ensemble.** It has the lowest MAE of the three in every row of Table 22: 5.55 years in-domain, Δ −0.21 [−0.25, −0.17] against P4F and −0.08 [−0.12, −0.05] against REVE. Against P4F it is better in every Harvard report group (−0.20 to −0.24) and on TDBRAIN (4.58, −0.10 [−0.19, −0.00]) and level on Temple, LEMON (−0.10), Dortmund (−0.04) and SRM (−0.18). Against the REVE ensemble it is better on Temple (−0.33 [−0.56, −0.10]) and on every external cohort (TDBRAIN −0.29, LEMON −0.27, Dortmund −0.25, SRM −0.67, every interval excluding 0). Of all models of Tables 16 and 22 it has the lowest MAE on Temple, Harvard, TDBRAIN, Dortmund and SRM; W4 stays the best on LEMON (4.51). It is the most accurate model of this report, at 12 times the parameters and 3.3 times the training cost of the P4F ensemble.
- **Cross-validation.** On the training cohort, each fold model scored on its own validation fold (95,505 recordings of 65,985 people), the P4F models have 6.38 years and the REVE models 6.43 (Δ +0.05 [+0.02, +0.09]): the two are level on Harvard (+0.02 [−0.01, +0.05]), and REVE is worse on Temple (+0.12 [+0.03, +0.20]). The mean of the P4F and the REVE model of a fold has 6.15 years (−0.23 [−0.25, −0.21] against P4F) and gains 0.21 to 0.36 years in every report group of both sources.
- **Where the encoders differ.** On the test split the gaps of the P4F and the REVE ensemble correlate at 0.90 and their absolute errors at 0.82: they fail on largely the same recordings, with the same age bias. On the four external cohorts they agree less (0.82 and 0.68, per file; `fm_encoders/agreement.csv`), which is where averaging them gains most over the REVE ensemble. The window features did not bring LaBraM closer to REVE: the correlations on the test split are those of the P4 ensemble.
- **CBraMod** (fold 0, against the P4F model of fold 0 in the same protocol) is worse on every set: +0.85 [+0.75, +0.96] years on the test split, +0.68 on TDBRAIN, +0.40 on Dortmund, +0.33 on LEMON (interval including 0) and +1.24 on SRM.

**Table 23.** The three ensembles by age group: MAE in years and, in brackets, the mean gap; Δ against the P4F ensemble with its 95 % paired bootstrap interval over people. Sets and age groups as in Table 17 (the four external cohorts of volunteers and outpatients pooled, TDBRAIN and Dortmund as sessions). Bold: the lowest MAE of the row.

| set | age | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |
|---|---|---|---|---|---|---|---|
| Temple + Harvard | 18–29 | 1,246 | 4.35 (+3.6) | 4.27 (+3.6) | **4.24** (+3.6) | −0.08 [−0.23, +0.07] | −0.11 [−0.18, −0.03] |
|  | 30–39 | 846 | 5.76 (+2.7) | 5.65 (+3.1) | **5.55** (+2.9) | −0.10 [−0.33, +0.13] | −0.20 [−0.32, −0.08] |
|  | 40–49 | 899 | 6.33 (+2.3) | **5.87** (+2.6) | 5.90 (+2.4) | −0.46 [−0.69, −0.22] | −0.42 [−0.55, −0.29] |
|  | 50–59 | 1,212 | 5.65 (+1.5) | 5.55 (+1.6) | **5.41** (+1.6) | −0.11 [−0.29, +0.09] | −0.25 [−0.35, −0.14] |
|  | 60–69 | 1,456 | 5.48 (−0.6) | 5.18 (−0.5) | **5.10** (−0.5) | −0.30 [−0.48, −0.13] | −0.38 [−0.46, −0.28] |
|  | 70+ | 1,951 | 6.70 (−5.6) | 6.80 (−5.7) | **6.66** (−5.6) | +0.10 [−0.07, +0.25] | −0.05 [−0.13, +0.03] |
|  | all | 7,610 | 5.77 (−0.1) | 5.64 (−0.1) | **5.55** (−0.1) | −0.13 [−0.20, −0.05] | −0.21 [−0.25, −0.17] |
| TDBRAIN, LEMON, Dortmund, SRM | 18–29 | 554 | **3.56** (+2.4) | 3.78 (+2.7) | 3.59 (+2.6) | +0.22 [+0.00, +0.44] | +0.03 [−0.08, +0.15] |
|  | 30–39 | 413 | 4.39 (+0.9) | 4.64 (+1.6) | **4.30** (+1.2) | +0.25 [−0.02, +0.53] | −0.09 [−0.23, +0.06] |
|  | 40–49 | 403 | 5.12 (+0.4) | 5.18 (+0.8) | **4.93** (+0.6) | +0.07 [−0.23, +0.36] | −0.18 [−0.35, −0.02] |
|  | 50–59 | 459 | 4.62 (−1.4) | 4.33 (−1.4) | **4.20** (−1.4) | −0.28 [−0.57, −0.01] | −0.41 [−0.58, −0.26] |
|  | 60–69 | 331 | **5.12** (−3.2) | 5.61 (−4.1) | 5.13 (−3.6) | +0.49 [+0.16, +0.84] | +0.01 [−0.18, +0.20] |
|  | 70+ | 135 | **6.59** (−5.9) | 8.22 (−7.8) | 7.28 (−6.8) | +1.63 [+1.11, +2.18] | +0.69 [+0.41, +0.99] |
|  | all | 2,295 | 4.60 (−0.3) | 4.82 (−0.3) | **4.51** (−0.3) | +0.22 [+0.09, +0.34] | −0.08 [−0.15, −0.01] |

In-domain the REVE ensemble is better at 40–49 (−0.46) and 60–69 (−0.30) and level in the other age groups, with the same mean gap per age group as P4F (Table 23); the P4F + REVE ensemble is better in every group up to 69 years (−0.11 to −0.42) and level from 70. On the external cohorts REVE compresses the age range more than LaBraM: its mean gap is +2.7 years at 18–29 (P4F +2.4) and −7.8 years from 70 (P4F −5.9). It loses 0.49 years at 60–69 and 1.63 from 70 (and 0.22 at 18–29, with an interval that ends at 0) and gains 0.28 at 50–59; over all ages it is 0.22 years behind P4F ([+0.09, +0.34]). The P4F + REVE ensemble is better at 40–49 (−0.18) and 50–59 (−0.41), level from 18 to 39 and at 60–69, and worse from 70 (+0.69 [+0.41, +0.99]); over all ages it gains 0.08 years ([−0.15, −0.01]).

### 5.6. Evaluation window

The main tables score the in-domain cohorts on their first 5 minutes, the training protocol, and the external cohorts on every window. Here every cohort is scored under one window (`scripts/report_protocol.py`, `docs/data/external_eval/tech_report/protocol_*.csv`).

**Evaluation window.** The windows that start in the first $m$ minutes of a recording form the set $W_m$. Fold model $k$'s prediction from them is

$$ \hat y_{r,k}^{(m)} = \frac{\sum_{i \in W_m} \alpha_i \, p_i}{\sum_{i \in W_m} \alpha_i} \tag{33} $$

with $p_i$ and $\alpha_i$ the window predictions and attention weights saved when every window was scored. Eq. (33) is exact, not an approximation: the softmax of Eq. (10) renormalises over the kept windows, and the head is linear, so $g\big(\sum_i \alpha_i h_{r,i}\big) = \sum_i \alpha_i\, g(h_{r,i})$ when $\sum_i \alpha_i = 1$. It reproduces the stored predictions to within 0.01 years. For E2L the weights are uniform. The in-domain ensembles were saved for the first 5 minutes only; E2L was also scored on every window in-domain.

**Table 24.** MAE in years by evaluation window: the first 2 or 5 minutes, or every window (`all`). In-domain: after the 60 s trims. "—": not saved. TDBRAIN, Dortmund and SRM runs are at most 5 minutes long, so their 5-minute window holds every window.

| cohort | E2L, 2 min | E2L, 5 min | E2L, all | P4, 2 min | P4, 5 min | P4, all | P4F, 2 min | P4F, 5 min | P4F, all |
|---|---|---|---|---|---|---|---|---|---|
| Temple | 6.33 | 6.40 | 6.35 | 5.96 | 5.87 | — | 5.90 | 5.85 | — |
| Harvard | 8.32 | 7.02 | 6.12 | 6.61 | 5.94 | — | 6.45 | 5.76 | — |
| TDBRAIN | 5.32 | 5.32 | 5.32 | 4.92 | 4.92 | 4.92 | 4.68 | 4.68 | 4.68 |
| LEMON | 5.33 | 5.22 | 5.20 | 4.85 | 4.80 | 4.67 | 4.96 | 4.90 | 4.77 |
| Dortmund | 5.00 | 5.01 | 5.01 | 4.52 | 4.53 | 4.53 | 4.45 | 4.42 | 4.42 |
| SRM | 5.12 | 5.01 | 5.01 | 4.80 | 4.84 | 4.84 | 4.87 | 4.70 | 4.70 |

What Table 24 shows:

- **The main tables slightly favour LEMON, the one long external recording.** Scored on the first 5 minutes, as in-domain, the P4F ensemble gives 4.90 instead of 4.77 years on LEMON (P4 4.80 instead of 4.67); the three short cohorts do not change.
- **The in-domain numbers are conservative.** Every window of a Harvard recording (about 30 minutes) takes E2L from 7.02 to 6.12 years, far more than the 0.02 to 0.13 years LEMON gains.
- **Two minutes are too few in-domain:** 6.45 instead of 5.76 years on Harvard (P4F).

A fixed protocol of the first 5 minutes changes no external MAE of Table 16 by more than 0.13 years and keeps the order of the models on every cohort; it is the rule we propose for a paper.

## 6. Further analyses

This section analyses what the brain-age prediction shows beyond its accuracy: report status and pathology groups (Section 6.1), confidence and selective prediction (Section 6.2), the age bias and its correction (Section 6.3), patients against controls inside clinic cohorts (Section 6.4), and the Dortmund follow-up (Section 6.5). Every analysis uses the P4F ensemble, or its five fold models where out-of-fold predictions are needed; the window model E2L and the P4 ensemble are given next to it where they differ. Tables 13 and 14 list the models and what is applied to each dataset.

### 6.1. Report status and pathology groups

**Table 25.** P4F ensemble, MAE in years. Temple and Harvard: EEG report normal or abnormal. TDBRAIN: healthy controls or any indication.

| cohort | healthy / normal report | pathological / abnormal report |
|---|---|---|
| Temple | 4.38 (n = 149, mean age 44.6) | 7.64 (n = 123, mean age 58.0) |
| Harvard | 5.56 (n = 1,518, mean age 48.8) | 6.34 (n = 2,253, mean age 58.8) |
| TDBRAIN | 4.86 (n = 179, mean age 40.3) | 4.65 (n = 934, mean age 46.2) |
| Dortmund | 4.42 (n = 816 sessions, mean age 46.1) | no patients |
| SRM | 4.70 (n = 152, mean age 38.8) | no patients |

An abnormal EEG report costs accuracy (and those patients are about 10 years older), while a psychiatric indication does not. In TDBRAIN the brain-age gap of major depression (n = 351), ADHD (116), OCD (54) and subjective memory complaints (89) does not differ from that of the healthy controls (179) after adjusting for age, age squared and sex: every adjusted difference is at most about 1 year (largest: OCD, −1.0 with the P4F ensemble) and $\lvert t \rvert < 1.3$, with E2L, the P4 and the P4F ensemble (`docs/data/external_eval/tech_report/tdbrain/`). With these group sizes a difference of about 1.7 years would have been detected for depression (80 % power).

For the diagnosis groups of the two hospital cohorts we use Eq. (30). The reference is a normal EEG report and a health record with none of the groups. Temple's groups come from the corpus's clinical sheet and Harvard's from the ICD-10 codes of the patient's record; a patient can be in several. The Temple test split is too small for this (272 recordings), so the table uses out-of-fold predictions: each P4F fold model on its own validation fold, which it did not train on (64,467 Harvard and 31,038 Temple recordings of adults; one model per recording, no ensemble).

**Table 26.** Brain age per diagnosis group, out-of-fold predictions of the P4F fold models. MAE in years; adjusted gap $\beta$ of Eq. (30) in years with a 95 % interval, for all recordings of the group and for those with a normal and with an abnormal EEG report. Groups overlap. `scripts/pathology_brain_age.py`, `docs/data/external_eval/tech_report/pathology_brain_age.csv`.

| cohort, group | recordings | mean age | MAE | adjusted gap | gap, normal report | gap, abnormal report |
|---|---|---|---|---|---|---|
| Harvard, reference | 2,782 | 45.0 | 5.19 | | | |
| Harvard, stroke | 6,626 | 65.2 | 6.55 | +2.4 [2.0, 2.8] | +0.8 [0.3, 1.4] | +2.9 [2.4, 3.4] |
| Harvard, dementia | 4,473 | 72.1 | 6.61 | +1.9 [1.4, 2.4] | +0.2 [−0.4, 0.9] | +2.2 [1.6, 2.8] |
| Harvard, multiple sclerosis | 835 | 51.4 | 6.40 | +1.6 [0.9, 2.3] | +0.3 [−0.8, 1.4] | +2.7 [1.6, 3.8] |
| Harvard, movement disorders | 8,454 | 58.6 | 6.27 | +1.6 [1.3, 2.0] | +0.5 [0.0, 0.9] | +2.5 [2.0, 2.9] |
| Harvard, CNS tumours | 3,712 | 57.4 | 6.33 | +1.2 [0.7, 1.6] | −0.2 [−0.8, 0.5] | +1.5 [1.0, 2.0] |
| Harvard, depression | 11,676 | 55.4 | 5.96 | +1.2 [0.9, 1.5] | +0.3 [−0.1, 0.7] | +2.0 [1.6, 2.3] |
| Harvard, electrographic seizures | 4,658 | 54.2 | 6.43 | +1.1 [0.7, 1.4] | +0.2 [−0.3, 0.6] | +1.6 [1.1, 2.0] |
| Harvard, sleep disorders | 12,951 | 57.5 | 5.93 | +0.8 [0.5, 1.1] | −0.2 [−0.6, 0.2] | +1.9 [1.5, 2.3] |
| Harvard, headache and migraine | 16,173 | 53.8 | 5.81 | +0.8 [0.5, 1.1] | −0.2 [−0.5, 0.2] | +1.7 [1.4, 2.1] |
| Harvard, epilepsy | 20,576 | 50.0 | 5.72 | +0.6 [0.3, 0.9] | +0.1 [−0.2, 0.5] | +1.2 [0.8, 1.5] |
| Temple, reference | 10,374 | 48.7 | 6.51 | | | |
| Temple, traumatic brain injury | 364 | 46.7 | 8.99 | +3.5 [1.5, 5.4] | +3.6 [0.7, 6.5] | +3.4 [1.0, 5.9] |
| Temple, substance use | 1,204 | 47.2 | 7.58 | +2.6 [1.6, 3.5] | +1.5 [0.5, 2.4] | +3.0 [1.7, 4.2] |
| Temple, stroke | 1,121 | 63.1 | 8.35 | +2.4 [1.4, 3.4] | +1.3 [−0.4, 3.1] | +2.6 [1.5, 3.8] |
| Temple, bipolar disorder | 314 | 44.7 | 6.02 | +1.6 [0.4, 2.7] | +0.6 [−0.9, 2.2] | +2.2 [0.7, 3.8] |
| Temple, clinical seizures | 2,228 | 48.1 | 6.72 | +0.5 [−0.2, 1.2] | −1.0 [−1.9, −0.2] | +1.6 [0.6, 2.5] |
| Temple, epilepsy | 846 | 50.5 | 7.39 | +0.8 [−0.5, 2.0] | −0.9 [−2.7, 0.9] | +1.8 [0.2, 3.4] |

![**Figure 15.** Adjusted brain-age gap of each diagnosis group against the reference, Eq. (30), with 95 % intervals; out-of-fold predictions of the P4F fold models, (a) Temple and (b) Harvard. Filled markers: false discovery rate below 0.05. Recordings per group in brackets. `scripts/pathology_brain_age.py`.](fig_pathology_gap.png)

Three results stand out (Table 26, Figure 15).

- **Accuracy is close to uniform across diagnoses.** The MAE per Harvard group is 5.7 to 6.6 years against 5.2 for the reference, and most of that is age: at the same age and sex the extra absolute error is 0.4 to 1.2 years. An abnormal report costs about 1 year of absolute error in both cohorts.
- **Every Harvard diagnosis group looks older than the reference,** from 0.6 years for epilepsy to 2.4 years for stroke; all are significant after the false-discovery adjustment. The held-out test split with the P4F ensemble gives the same order (stroke +2.4 [1.3, 3.6], dementia +3.0 [1.5, 4.5], epilepsy +0.7 [−0.2, 1.6] years). In Temple, traumatic brain injury (+3.5), substance use (+2.6), stroke (+2.4) and bipolar disorder (+1.6) are significant.
- **The gap goes with the abnormal EEG, not with the diagnosis.** A patient with a diagnosis and a normal EEG report is within 0.8 years of the reference in every Harvard group of Table 26; with an abnormal report the same group looks 1.2 to 2.9 years older. An abnormal against a normal report gives +1.7 years [1.4, 2.0] on Harvard and +2.2 [1.8, 2.5] on Temple. Temple's traumatic brain injury and substance use are the exceptions: they look older also with a normal report (+3.6 and +1.5 years).

Two cautions. The estimate averages over the ages of a group, and the gap of most groups shrinks with age (Table 27), because the compression of the predictions limits how much older an old patient can look. And Harvard's diagnoses are codes anywhere in the patient's record, not the reason for the EEG.

Published work points the same way with other signals. In sleep EEG, patients with neurological or psychiatric disease had a mean excess brain age of 4 years [[3](#ref-3)], and structural MRI shows apparent brain ageing in several brain disorders [[2](#ref-2)]. For routine EEG, Gemein et al. [[5](#ref-5)] report a lower gap in pathological than in non-pathological TUAB recordings (the age is under-estimated by 5 against 1 years) with a model trained on normal recordings only. Our raw difference between abnormal and normal reports is between −0.9 and +0.3 years depending on the model and cohort, and it becomes about +2 years once age is adjusted for, so the sign of this comparison depends on how the age bias is treated.

**Test split and age groups.** On the Harvard test split the regression of Eq. (30) gives the same picture for every model: dementia +3.0, +3.0 and +3.3 years, stroke +2.4, +2.5 and +3.0, and an abnormal EEG report +1.7, +2.0 and +2.7 for the P4F ensemble, the P4 ensemble and E2L, every interval excluding 0. For the age dependence, Table 27 and Figure 16 use the out-of-fold recordings of the training cohort (64,467 Harvard and 31,038 Temple recordings), each scored by the P4F fold model that held it out, after quad-ref cross-fitted by person, so that 0 is a recording without a coded pathology of the same age and source (Eq. (45)).

**Table 27.** Mean gap after quad-ref in years, P4F fold models, by group and age group; out of fold. n and age (mean, years) are of the group at all ages. All ages: the mean gap ± the half-width of its 95 % interval (clustered by person); age groups: the mean gap only (their standard errors and the number of people in `docs/data/external_eval/tech_report/fm_encoders/pathology_p4f.csv`). Bold: the interval lies above 0. Cells with fewer than 30 recordings or 10 people are left out (–). Groups come from the health records (ICD-10 codes for Harvard, the NEDC clinical sheet for Temple) and overlap; Temple alone codes traumatic brain injury and substance use. `scripts/tech_report_fm_tables.py`.

| source | group | n | age | all ages | 18–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70+ |
|---|---|---|---|---|---|---|---|---|---|---|
| Harvard | healthy reference | 2,782 | 45 | −0.7 ± 0.3 | +0.0 | −1.1 | −1.8 | −0.6 | −0.6 | −0.7 |
|  | normal report | 12,944 | 48 | −0.9 ± 0.1 | +0.2 | −1.3 | −1.9 | −1.3 | −0.9 | −0.8 |
|  | abnormal report | 19,733 | 58 | **+0.6 ± 0.1** | **+1.8** | **+0.7** | **+0.9** | **+0.8** | **+0.9** | −0.2 |
|  | epilepsy | 20,576 | 50 | −0.2 ± 0.1 | **+0.6** | −0.9 | −0.8 | −0.4 | +0.0 | −0.4 |
|  | depression | 11,676 | 55 | **+0.2 ± 0.2** | **+1.4** | −0.6 | −0.2 | −0.2 | **+0.6** | +0.2 |
|  | movement disorders | 8,454 | 59 | **+0.5 ± 0.2** | **+2.6** | +0.6 | +0.3 | +0.4 | **+0.5** | +0.0 |
|  | stroke | 6,626 | 65 | **+0.9 ± 0.2** | **+4.8** | **+2.5** | **+2.1** | **+1.2** | **+0.9** | **+0.3** |
|  | dementia | 4,473 | 72 | **+0.7 ± 0.2** | – | **+3.9** | +1.5 | **+1.5** | **+0.8** | **+0.5** |
| Temple | healthy reference | 10,374 | 49 | −0.3 ± 0.3 | −0.5 | −1.0 | −1.0 | +0.1 | **+0.6** | +0.2 |
|  | abnormal report | 16,466 | 55 | **+1.9 ± 0.2** | **+2.9** | **+2.2** | **+2.3** | **+1.7** | **+1.8** | **+1.1** |
|  | epilepsy | 846 | 50 | +0.5 ± 1.3 | −0.3 | +2.4 | −0.1 | −3.6 | **+3.6** | +0.6 |
|  | traumatic brain injury | 364 | 47 | **+3.4 ± 2.0** | **+10.0** | +3.5 | −0.4 | +0.7 | **+3.4** | +0.0 |
|  | substance use | 1,204 | 47 | **+2.3 ± 0.9** | **+4.3** | **+2.6** | +2.0 | +1.1 | **+2.6** | +2.7 |
|  | stroke | 1,121 | 63 | **+2.4 ± 0.9** | **+8.8** | **+5.0** | **+3.4** | **+2.1** | **+2.8** | +1.1 |

![**Figure 16.** Mean gap after quad-ref per age group of selected Harvard groups, out of fold, P4F fold models, with 95 % intervals (clustered by person). Points at the group's mean age in each age group. Grey dashed line and band: the healthy reference group. Cells with fewer than 30 recordings or 10 people are left out. (a) Abnormal EEG report; (b) to (h) pathology groups in decreasing order of mean age: dementia, stroke, movement disorders, sleep disorders, CNS tumours, depression and multiple sclerosis. Recordings in brackets. `scripts/tech_report_fm_tables.py`.](fig_pathology_bands.png)

What Table 27 and Figure 16 show:

- **Stroke looks older at every age, the more so the younger the patient**: on Harvard +4.8 ± 1.6 years at 18–29, +2.1 at 40–49 and +0.3 from 70; on Temple +8.8 ± 4.8 at 18–29.
- **Traumatic brain injury and substance use** look older on Temple (+3.4 and +2.3 years over all ages; brain injury +10.0 at 18–29, substance use above 0 in three of the six age groups).
- **Dementia** is above 0 from 50 on (+1.5 at 50–59, +0.5 from 70). **Epilepsy** does not look older (Harvard −0.2 over all ages), apart from young adults (+0.6 at 18–29).
- **An abnormal EEG report** adds 0.6 years on Harvard and 1.9 on Temple, most in the young (+1.8 and +2.9 at 18–29).
- Single recordings of every group spread over about ±10 years around these means, so the gap separates groups, not individuals.

### 6.2. Confidence and selective prediction

**Table 28.** P4F ensemble, MAE in years of the 80 % most confident recordings of each cohort, by rejection score, and the MAE an oracle would reach by rejecting the largest true errors.

| score | Temple | Harvard | TDBRAIN | LEMON | Dortmund | SRM |
|---|---|---|---|---|---|---|
| no rejection | 5.85 | 5.76 | 4.68 | 4.77 | 4.42 | 4.70 |
| spread, Eq. (21) | 5.52 | 5.36 | 4.31 | **4.05** | 4.17 | **4.31** |
| total, Eq. (22) | 5.18 | 5.16 | **4.27** | 4.26 | **4.15** | 4.51 |
| learned | **5.05** | **5.14** | 4.30 | 4.21 | 4.26 | 4.35 |
| oracle | 3.73 | 3.71 | 3.08 | 3.17 | 3.00 | 3.14 |

![**Figure 17.** Risk–coverage curves of the P4F ensemble: MAE of the kept recordings against the share kept, per cohort, for several scores. `neff` is an attention-only score (the effective share of windows attended), `pred_age` rejects the oldest predictions, `random` is no information and `oracle` rejects by the true error.](fig_rejection_curves.png)

Rejection by the combined or the learned score lowers the MAE on every cohort, by 0.6 to 0.8 years on Temple and Harvard and by 0.2 to 0.5 years on the external cohorts (Table 28, Figure 17). The combined score is never significantly worse than the spread and is significantly better on Temple (−0.67 to −0.03 years) and Harvard (−0.28 to −0.13 years; paired bootstrap), because the disagreement of the fold models sees errors that are shared by all windows of a recording. Scores built from the attention weights alone are weak: the effective share of attended windows has a rank correlation of at most 0.24 in absolute value with the recording error. Two cautions apply. The scores were compared on the test cohorts, so the choice among them is not independent of these data. And part of every score is age: within deciles of the predicted age, the combined score keeps 69 to 78 % of its gain on Temple, Harvard and TDBRAIN, about 40 % on Dortmund and SRM and 16 % on LEMON. The combined score recovers 12 to 32 % of what the oracle would (12 % on SRM and 19 % on Dortmund, where the errors are small and even). On Dortmund the rejected sessions are the older ones, not the outliers: their mean age is 51 to 54 years against 44 to 45 for the kept ones.

**Rejection thresholds fixed on validation.** For a score with a single-model form, the threshold is the 80 % quantile over the validation recordings $V_k$ of each fold model $k$, on its own validation fold (adults, first 5 minutes; for the P4F ensemble 95,014 recordings of the five fold models):

$$ \tau = Q_{0.8}\big\{\, c_{v,k} : v \in V_k,\ k \,\big\}, \qquad \text{keep } r \Leftrightarrow \frac{1}{K}\sum_{k} c_{r,k} \le \tau \tag{34} $$

$c$ is the spread of Eq. (21), or the learned score: the predicted absolute error of the gradient-boosted regressor of Section 4.6, without the rank average with $d_r$. On validation each fold model's recordings are predicted by a regressor fitted on the other fold models' validation folds, so the threshold is not set on fitted values. The combined score of Eq. (22) has no validation form, because on validation every recording is seen by one fold model only. The thresholds for the P4F ensemble are 7.02 years (spread) and 5.85 years (learned). On validation, keeping 80 % lowers the MAE from 6.39 to 6.02 and 5.83 years.

**Table 29.** P4F ensemble, first 5 minutes: MAE in years of the kept units, with the share kept, under each rule of Eq. (34) and under the cohort's own 80 % quantile of the same score.

| rule | Temple | Harvard | TDBRAIN | LEMON | Dortmund | SRM |
|---|---|---|---|---|---|---|
| no rejection | 5.85 | 5.76 | 4.68 | 4.90 | 4.42 | 4.70 |
| spread, cohort quantile | 5.54 (80 %) | 5.36 (80 %) | 4.31 (80 %) | 4.08 (80 %) | 4.17 (80 %) | 4.29 (80 %) |
| spread, validation threshold | 5.64 (90 %) | 5.36 (80 %) | 4.53 (92 %) | 4.39 (91 %) | 4.33 (93 %) | 4.29 (81 %) |
| learned, cohort quantile | 5.51 (80 %) | 5.13 (80 %) | 4.48 (80 %) | 4.12 (80 %) | 4.27 (80 %) | 4.46 (80 %) |
| learned, validation threshold | 5.46 (84 %) | 5.13 (80 %) | 4.57 (88 %) | 4.37 (87 %) | 4.35 (89 %) | 4.46 (83 %) |

What Table 29 shows:

- **The thresholds transfer within the domain.** Harvard, whose test patients are exchangeable with the validation patients, keeps 80 % under both scores, as intended; Temple keeps 84 to 90 %.
- **The external cohorts of volunteers and outpatients keep more, 81 to 93 %,** and the MAE of the kept units is 0.00 to 0.31 years above that of the cohort-quantile rule, which rejects more: cleaner recordings are less uncertain, and a fixed threshold says so.
- **The scores are no check of a cohort.** They measure the disagreement of windows and of fold models, not the distance of a recording from the training data, so they do not replace the cohort-level checks of amplitude and spectrum of Section 3.

**Inside the recording.** Figures 18 and 19 relate the error of single windows to the quantities of Eqs. (28) and (29) for the P4F ensemble.

![**Figure 18.** Window error against the attention weight, P4F ensemble. (a) Mean window error per decile of the relative attention weight. (b) The same inside the recording: the window's error minus the mean window error of its recording, per decile of the window's attention rank in the recording. Binned means.](window_error_vs_attention.png)

![**Figure 19.** Window error (a) per decile of the window's deviation from the recording's prediction and (b) per decile of the disagreement of the fold models on the window, P4F ensemble. Binned means.](window_error_vs_spread.png)

- **Attention removes bad windows more than it selects good ones.** The windows with the lowest weight are much worse than the rest (Harvard: 16 years at a tenth of the uniform weight against 6 to 7 near it; LEMON: 11 years at 0.6), but above the median weight the error is flat, and in Temple, TDBRAIN, Dortmund and SRM the highest-weight windows are worse again, by 0.5 to 1.1 years above their recording's mean (Figure 18(b)).
- **On the three short research recordings the weight carries almost no information about the window.** Inside a recording its rank correlation with the window error has a median of −0.00 to +0.06 on TDBRAIN, Dortmund and SRM (−0.05 on Temple), against −0.20 on Harvard and −0.47 on LEMON, and attention pooling is only 0.02 to 0.07 years better than the plain mean of the window predictions there (5.13 against 5.15 years per TDBRAIN file, 5.01 against 5.07 per Dortmund run, 4.70 against 4.77 on SRM). Where it works it is worth 0.14 years on Temple, 0.72 on Harvard and 0.54 on LEMON.
- **Deviation from the recording's prediction is the strongest window signal.** Inside a recording its rank correlation with the window error is 0.24 to 0.48, and the error grows from 4 to 6 years for the tenth of the windows closest to the recording's prediction to 11 to 19 years for the most deviant tenth. This is what makes the spread usable, and it favours robust pooling over more attention capacity.
- **Fold disagreement is a recording-level signal.** Over all windows it follows the error (rank correlation 0.14 to 0.34), but inside a recording it does not (median between −0.00 and +0.03 on five of the six cohorts, 0.17 on LEMON): the fold models disagree on whole recordings, which is the part the combined score adds to the spread.

Figures 20 and 21 show where in a whole recording the attention is placed. Figure 20 draws the EEG itself, with each 10 s window's background coloured by its attention weight: green where the model relies on the window more than average, red where it relies on it less. In the well-predicted recording (Figure 20(a), (b)) the two red windows at 490–510 s hold a movement artifact on every channel (weights 0.50 and 0.36), while windows of calm resting EEG sit near the uniform weight; the calm windows there predict 60 to 66 years for a person of 60 to 65, the two artifact windows 56 and 59. In the badly predicted recording (Figure 20(c), (d)) the red windows again hold artifacts, here eye movements and large frontal deflections, and the green windows are calm. Attention therefore finds the clean signal in both recordings. The difference is what the clean signal says: in the weak case even the most trusted windows read 32 to 38 years for a person of 20 to 25.

Figure 21 shows the same for three recordings as a map over the five fold models. In the good case (Figure 21(a)) the window predictions scatter on both sides of the true age (71 % above it, for a prediction 3 years too old), and the artifact at minute 8 is a column of near-zero weight in all five fold models. In the two bad cases (Figure 21(b), (c)) every window errs in the same direction as the final answer, 100 % of them too old or too young. The fold models agree on the weights about equally in all three recordings (mean correlation of their weight maps 0.62 to 0.72), but no weighting of uniformly biased windows can reach the true age: attention-pooled and plain-mean predictions differ by about 1 year at most. The error of such a recording lies in what every window looks like to the encoder, not in which windows are chosen, which is why the spread and fold-disagreement scores of Section 4.6, not the attention weights, flag uncertain recordings.

![**Figure 20.** Attention on the EEG, P4F ensemble, two LEMON participants: (a), (b) a good prediction (aged 60–65, predicted 65.5), (c), (d) a weak one predicted too old (aged 20–25, predicted 38.9). (a), (c) The whole scored recording (after the 60 s trims), 6 channels; (b), (d) the 90 s in the box, 8 channels, with each window's prediction (fold mean) and relative attention weight $w$ above it. Background: the window's mean relative attention weight over the five fold models (Eq. (28); 1 = uniform, red below, green above). Display only: common average reference, 0.5 Hz high-pass, traces clipped. `scripts/tech_report_figures.py`.](fig_attention_on_eeg.png)

![**Figure 21.** Attention over whole recordings as a map over the fold models, P4F ensemble, three LEMON participants: (a) a good prediction (aged 60–65, predicted 65.5), (b) a weak one predicted too old (aged 20–25, predicted 38.9), (c) a weak one predicted too young (aged 65–70, predicted 49.1). For each, top: the relative attention weight $w$ of every 10 s window (1 = uniform; colour scale shared) for each of the five fold models and their mean; middle: the window predictions (fold means, coloured by the mean weight), the true age (bin midpoint), the attention-pooled prediction of Eq. (20) and the plain mean of the windows. Red markers: windows whose median channel standard deviation after the common average reference exceeds 100 µV (artifacts). Recordings after the 60 s trims. Chosen to illustrate the extremes: the median absolute error on LEMON is 3.7 years. `scripts/tech_report_figures.py`.](fig_attention_heatmaps.png)

**Window trimming by attention weight.** Rejection sets whole recordings aside; trimming keeps every recording and drops, inside it, the windows the attention pool trusts least. With $w_{ik} = n\,\alpha_{ik}$ the relative weight of window $i$ for fold model $k$ (Eq. (28) before averaging over the fold models; 1 = uniform), each fold model keeps the windows at or above a threshold $\tau$, at least its most confident window, and re-pools them (the attention rule of `scripts/confidence_thresholds.py`, `docs/external_eval_results.md` Section 7, here applied to the cross-validation ensemble):

$$ \mathcal{K}_k(\tau) = \{\, i : w_{ik} \ge \tau \,\} \cup \{\arg\max_i w_{ik}\}, \qquad \hat y_{r,k}(\tau) = \frac{\sum_{i \in \mathcal{K}_k(\tau)} \alpha_{ik}\, p_{ik}}{\sum_{i \in \mathcal{K}_k(\tau)} \alpha_{ik}}, \qquad \tau_q = Q_q\big( w \text{ on validation} \big) \tag{35} $$

Eq. (35) is exact for the softmax pool followed by the linear head, so no model is re-run. The three thresholds are fixed once, without labels, as the 10th, 25th and 50th percentiles of $w$ over the validation windows of the fold models (each on its own validation fold at its best epoch; adults, first 5 minutes): **low** $\tau = 0.51$, **medium** $\tau = 0.80$, **high** $\tau = 1.00$ (every window weighted below uniform is dropped). A fourth threshold is the one `confidence_thresholds.py` would choose: the value of a grid of $\tau$ (0 to 2 in steps of 0.05, 0 = no trimming) with the lowest validation MAE, **selected** $\tau = 0.50$ (validation labels, but no test data; the earlier window-trimming analysis chose 0.35 to 0.55 for six older attention models, `docs/external_eval_results.md` Table 7.1). No threshold is computed on a test cohort. The ensemble is the mean of the trimmed fold models. Validation is scored per fold model (each recording by the one model it was held out from), the test cohorts by the five-model ensemble, both on the protocol of Table 14. Table 30 gives the MAE, Table 31 how much is trimmed, and Figure 22 shows the thresholds, one recording and the effect per cohort (`scripts/window_trimming.py`).

**Table 30.** Window trimming by attention weight, P4F, thresholds fixed on validation: MAE in years and, in brackets, the change against no trimming; `*`: the 95 % paired bootstrap interval of the change (resampling people) excludes 0. Validation: single fold models on their own validation folds (Temple and Harvard, adults, first 5 minutes); test: the ensemble. `plain mean`: the mean of all window predictions, without attention.

| cohort | units | no trimming | low | medium | high | selected on validation | plain mean |
|---|---|---|---|---|---|---|---|
| Temple validation | 30,989 | 7.30 [7.16, 7.44] | 7.30 (+0.01*) | 7.38 (+0.09*) | 7.66 (+0.36*) | 7.30 (+0.01*) | 7.33 (+0.03*) |
| Harvard validation | 64,025 | 5.95 [5.91, 6.00] | 5.93 (−0.02*) | 5.95 (0.00) | 6.07 (+0.12*) | 5.93 (−0.02*) | 6.67 (+0.72*) |
| Temple test | 272 | 5.85 [5.23, 6.55] | 5.84 (−0.01) | 5.77 (−0.08) | 5.92 (+0.06) | 5.84 (−0.01) | 6.00 (+0.14*) |
| Harvard test | 7,338 | 5.76 [5.64, 5.90] | 5.74 (−0.02*) | 5.72 (−0.04*) | 5.79 (+0.02) | 5.74 (−0.02*) | 6.48 (+0.72*) |
| TDBRAIN | 1,113 | 4.68 [4.44, 4.93] | 4.67 (−0.01*) | 4.71 (+0.03) | 4.97 (+0.29*) | 4.67 (−0.01*) | 4.73 (+0.05*) |
| LEMON | 214 | 4.77 [4.26, 5.32] | 4.71 (−0.06*) | 4.37 (−0.41*) | 4.06 (−0.72*) | 4.72 (−0.06*) | 5.31 (+0.54*) |
| Dortmund | 816 | 4.42 [4.15, 4.71] | 4.41 (−0.01*) | 4.36 (−0.06*) | 4.48 (+0.06) | 4.41 (−0.01*) | 4.55 (+0.13*) |
| SRM | 152 | 4.70 [4.06, 5.38] | 4.70 (0.00) | 4.85 (+0.15) | 5.16 (+0.46*) | 4.70 (0.00) | 4.77 (+0.07) |

**Table 31.** Share of the windows trimmed at each threshold and, in brackets, the share of units whose prediction changes by more than 0.05 years.

| cohort | low | medium | high | selected on validation |
|---|---|---|---|---|
| Temple validation | 3 % (29 %) | 22 % (89 %) | 55 % (98 %) | 3 % (27 %) |
| Harvard validation | 14 % (70 %) | 27 % (93 %) | 47 % (98 %) | 14 % (69 %) |
| Temple test | 2 % (38 %) | 20 % (94 %) | 54 % (100 %) | 2 % (34 %) |
| Harvard test | 14 % (75 %) | 27 % (95 %) | 48 % (98 %) | 13 % (74 %) |
| TDBRAIN | 1 % (21 %) | 15 % (92 %) | 52 % (99 %) | 1 % (18 %) |
| LEMON | 3 % (51 %) | 23 % (97 %) | 52 % (100 %) | 3 % (46 %) |
| Dortmund | 1 % (27 %) | 18 % (94 %) | 53 % (99 %) | 1 % (24 %) |
| SRM | 3 % (45 %) | 22 % (95 %) | 53 % (100 %) | 3 % (42 %) |

![**Figure 22.** Window trimming by attention weight, P4F. (a) Distribution of the relative attention weight $w$ per window on validation (black; the thresholds are its 10th, 25th and 50th percentiles) and on three test cohorts. (b) One LEMON recording (the recording of Figure 8): the relative weight of each 10 s window, mean of the five fold models, coloured by the level at which it is trimmed, with the ensemble prediction at each level. (c) Share of windows trimmed per cohort. (d) Change of the MAE against no trimming with 95 % paired bootstrap intervals; grey: the plain mean of the windows instead of attention.](fig_window_trimming.png)

- **On validation, trimming does not help.** Low trimming changes the MAE by at most 0.02 years in either direction; medium and high make it worse, by up to 0.36 years in Temple and 0.12 in Harvard. The threshold selected on validation, $\tau = 0.50$, drops 1 to 3 % of the windows (13 to 14 % in Harvard, where a group of windows gets almost no weight, Figure 22(a)) and changes the test MAE by at most 0.06 years, as does low trimming.
- **The attention pool has already done the work.** The windows below the low threshold carry little weight in the pool, so dropping them hardly moves the prediction; dropping windows of ordinary weight (medium, high) throws away information. The pool itself matters where windows are bad: the plain mean is 0.72 years worse in Harvard (validation and test), 0.54 on LEMON and 0.14 in the Temple test, and 0.03 to 0.13 years worse on Temple validation, TDBRAIN, Dortmund and SRM (Figure 18: on the last three the weight carries little information about the window).
- **LEMON is the exception, and it does not transfer.** High trimming lowers LEMON's MAE from 4.77 to 4.06 years [−0.97, −0.44], but raises it on TDBRAIN (+0.29) and most on SRM (+0.46). Trimming makes the external cohorts' predictions younger (high: the bias falls by 0.2 to 1.2 years). LEMON, which the P4F ensemble predicts 0.71 years too old, gains partly from that shift (bias +0.05 after high trimming); SRM, predicted almost without bias, loses by it (bias +0.15 → −1.01 years).
- **Recommendation.** Keep the attention-pooled prediction without trimming; to discard unreliable data, set whole recordings aside by the combined or the learned score (Table 28), which lower the MAE on every cohort.

### 6.3. Age bias and its correction

**Table 32.** P4F ensemble under each correction, by cohort and subset: MAE in years / slope of the prediction on age (1 = no compression). Every correction is fitted once on normal-report validation recordings (Section 9.1) and applied unchanged to every subset. For the two corrections that use the true age the first number is the mean absolute corrected gap, not an accuracy.

| cohort | subset | n | none | Cole inversion, Eq. (25) | recalibration, Eq. (25) | linear gap, Eq. (26) | quadratic gap, Eq. (26) |
|---|---|---|---|---|---|---|---|
| Temple | all | 272 | 5.85 / 0.79 | 6.60 / 0.98 | 5.85 / 0.79 | 5.32 / 0.98 | 5.11 / 1.00 |
|  | normal report | 149 | 4.38 / 0.84 | 5.21 / 1.04 | 4.38 / 0.84 | 4.20 / 1.03 | 4.08 / 1.03 |
|  | abnormal report | 123 | 7.64 / 0.66 | 8.29 / 0.82 | 7.63 / 0.66 | 6.68 / 0.86 | 6.36 / 0.91 |
| Harvard | all | 7,338 | 5.76 / 0.83 | 6.81 / 1.03 | 5.77 / 0.83 | 5.49 / 1.03 | 5.42 / 1.04 |
|  | normal report | 1,518 | 5.56 / 0.83 | 6.59 / 1.04 | 5.57 / 0.83 | 5.31 / 1.03 | 5.18 / 1.03 |
|  | abnormal report | 2,253 | 6.34 / 0.79 | 7.44 / 0.98 | 6.35 / 0.79 | 5.99 / 0.99 | 5.96 / 1.01 |
|  | no report | 3,567 | 5.48 / 0.85 | 6.51 / 1.05 | 5.49 / 0.84 | 5.25 / 1.04 | 5.18 / 1.06 |
| TDBRAIN | all | 1,113 | 4.68 / 0.88 | 5.98 / 1.09 | 4.67 / 0.88 | 4.82 / 1.07 | 4.75 / 1.05 |
|  | healthy controls | 179 | 4.86 / 0.85 | 6.36 / 1.06 | 4.86 / 0.85 | 5.12 / 1.05 | 4.97 / 1.02 |
|  | patients | 934 | 4.65 / 0.88 | 5.91 / 1.09 | 4.63 / 0.88 | 4.76 / 1.07 | 4.71 / 1.06 |
| LEMON | all, healthy | 214 | 4.77 / 0.82 | 5.10 / 1.02 | 4.81 / 0.82 | 4.11 / 1.02 | 3.98 / 1.00 |
| Dortmund | all, healthy | 816 | 4.42 / 0.83 | 5.03 / 1.03 | 4.42 / 0.83 | 4.05 / 1.03 | 4.03 / 1.00 |
| SRM | all, healthy | 152 | 4.70 / 0.84 | 5.90 / 1.04 | 4.71 / 0.83 | 4.76 / 1.03 | 4.82 / 0.98 |

**Table 33.** P4F ensemble by age group: MAE in years and, in brackets, the mean gap, without correction, with the corrections of Eqs. (25) and (26) fitted on validation, and after rejecting the 20 % least confident units of each cohort by the total score of Eq. (22) (threshold over the whole cohort; in brackets the share of the age group that is kept). Quadratic gap: mean absolute corrected gap, uses the true age. Sets as in Table 17.

| set | age | n | none | Cole inversion | recalibration | quadratic gap | 20 % rejected: MAE (kept) |
|---|---|---|---|---|---|---|---|
| Temple + Harvard, all | 18–29 | 1,246 | 4.35 (+3.6) | 5.56 (−1.5) | 4.43 (+3.7) | 4.00 (−0.1) | 3.36 (92 %) |
|  | 30–39 | 846 | 5.76 (+2.7) | 7.16 (+0.1) | 5.77 (+2.8) | 5.79 (−0.3) | 4.97 (82 %) |
|  | 40–49 | 899 | 6.33 (+2.3) | 7.73 (+2.2) | 6.33 (+2.4) | 6.13 (+0.8) | 5.99 (74 %) |
|  | 50–59 | 1,212 | 5.65 (+1.5) | 7.49 (+3.6) | 5.65 (+1.6) | 5.77 (+1.9) | 5.55 (74 %) |
|  | 60–69 | 1,456 | 5.48 (−0.6) | 7.50 (+3.4) | 5.46 (−0.5) | 5.94 (+2.4) | 5.22 (75 %) |
|  | 70+ | 1,951 | 6.70 (−5.6) | 6.08 (+0.4) | 6.67 (−5.5) | 5.19 (+1.9) | 5.91 (82 %) |
|  | all | 7,610 | 5.77 (−0.1) | 6.80 (+1.3) | 5.77 (−0.0) | 5.41 (+1.3) | 5.16 (80 %) |
| Temple + Harvard, normal report | 18–29 | 389 | 4.43 (+3.6) | 5.77 (−1.5) | 4.51 (+3.8) | 4.11 (−0.0) | 3.62 (95 %) |
|  | 30–39 | 248 | 4.95 (+1.9) | 6.21 (−0.8) | 4.96 (+2.0) | 5.06 (−1.0) | 4.66 (91 %) |
|  | 40–49 | 203 | 5.80 (+0.9) | 7.11 (+0.5) | 5.80 (+1.0) | 5.70 (−0.6) | 5.80 (88 %) |
|  | 50–59 | 282 | 5.44 (+0.8) | 7.12 (+2.7) | 5.44 (+0.9) | 5.56 (+1.2) | 5.24 (85 %) |
|  | 60–69 | 261 | 5.63 (−1.6) | 7.02 (+1.9) | 5.61 (−1.6) | 5.58 (+1.2) | 5.17 (85 %) |
|  | 70+ | 284 | 6.93 (−6.1) | 6.02 (−0.4) | 6.89 (−6.0) | 5.03 (+1.2) | 6.61 (86 %) |
|  | all | 1,667 | 5.46 (+0.1) | 6.47 (+0.3) | 5.47 (+0.2) | 5.08 (+0.4) | 5.03 (89 %) |
| Temple + Harvard, abnormal report | 18–29 | 283 | 5.63 (+4.9) | 6.55 (+0.2) | 5.71 (+5.0) | 4.95 (+1.3) | 3.83 (85 %) |
|  | 30–39 | 177 | 7.24 (+4.4) | 8.29 (+2.3) | 7.27 (+4.6) | 6.61 (+1.5) | 6.44 (64 %) |
|  | 40–49 | 230 | 7.98 (+5.0) | 9.69 (+5.6) | 8.01 (+5.1) | 7.46 (+3.5) | 7.35 (61 %) |
|  | 50–59 | 345 | 6.09 (+1.9) | 8.07 (+4.2) | 6.10 (+2.0) | 6.20 (+2.5) | 6.30 (61 %) |
|  | 60–69 | 519 | 5.60 (−0.2) | 7.84 (+3.9) | 5.59 (−0.2) | 6.21 (+2.8) | 5.35 (70 %) |
|  | 70+ | 822 | 6.71 (−5.2) | 6.54 (+0.8) | 6.68 (−5.2) | 5.55 (+2.2) | 5.88 (80 %) |
|  | all | 2,376 | 6.41 (−0.2) | 7.48 (+2.5) | 6.41 (−0.1) | 5.98 (+2.3) | 5.69 (72 %) |
| TDBRAIN, LEMON, Dortmund, SRM | 18–29 | 554 | 3.56 (+2.4) | 4.72 (−2.7) | 3.63 (+2.6) | 3.42 (−1.2) | 3.13 (94 %) |
|  | 30–39 | 413 | 4.39 (+0.9) | 5.92 (−2.1) | 4.39 (+1.0) | 4.87 (−2.0) | 4.17 (85 %) |
|  | 40–49 | 403 | 5.12 (+0.4) | 6.35 (−0.1) | 5.11 (+0.5) | 5.20 (−1.1) | 5.12 (75 %) |
|  | 50–59 | 459 | 4.62 (−1.4) | 5.50 (−0.0) | 4.58 (−1.3) | 4.52 (−1.0) | 4.30 (72 %) |
|  | 60–69 | 331 | 5.12 (−3.2) | 5.59 (+0.0) | 5.08 (−3.1) | 4.45 (−0.3) | 4.92 (72 %) |
|  | 70+ | 135 | 6.59 (−5.9) | 5.57 (−1.0) | 6.55 (−5.8) | 4.53 (+0.0) | 5.93 (67 %) |
|  | all | 2,295 | 4.60 (−0.3) | 5.56 (−1.1) | 4.60 (−0.2) | 4.43 (−1.1) | 4.24 (80 %) |

![**Figure 23.** Predicted against true age per cohort for the P4F ensemble under each correction (means per 5-year age bin). Solid: corrections that need no true age. Dashed: corrections that use it. The raw curve lies under the recalibration curve.](pred_vs_age_corrections.png)

Figure 23 shows the predictions against age under each correction. The ensemble compresses less than the window model: in-domain slopes are 0.79 to 0.83 against 0.70 to 0.72 for E2L. A correction fitted on validation data transfers to the external cohorts (slope 0.98 to 1.09 after correction). Removing the bias without the true age costs accuracy: Cole inversion raises the MAE by 0.3 to 1.3 years, because it scales the prediction noise by $1/a$, and recalibration changes nothing. The raw prediction is therefore the best age estimate, and the corrections serve the analysis of the gap. After correction, recordings with an abnormal report look 1.7 to 3.0 years older than those with a normal report in Temple and Harvard ($p \le 0.006$; 1.7 to 4.2 years with E2L and the P4 ensemble, $p \le 0.002$); before correction the difference is hidden by the age confound. In TDBRAIN the corrected difference between patients and controls is 0.5 to 1.1 years and not significant ($p \ge 0.10$).

What Tables 32 and 33 add:

- **Normal against abnormal (Table 32).** The abnormal subsets are compressed more than the normal ones (slope 0.66 against 0.84 in Temple, 0.79 against 0.83 in Harvard). A correction fitted on normal-report validation recordings brings the normal subsets to a slope of 1.03 to 1.04 and leaves Temple's abnormal subset under-corrected (0.82 to 0.91). The gap corrections lower the mean absolute corrected gap most in the abnormal subsets (Temple 7.64 to 6.36 years with the quadratic form), because those patients are older and so carry more of the age trend. In TDBRAIN, controls and patients behave alike under every correction.
- **Corrections by age (Table 33).** Cole inversion removes the age trend of the bias (from 70: −5.6 to +0.4 years in-domain) but raises the MAE by 1.2 to 2.0 years in every in-domain age group below 70 (0.5 to 1.5 years externally); it helps only the oldest group. Recalibration changes neither MAE nor bias. The quadratic gap correction flattens the bias at every age but, being a residual, is not an accuracy.
- **Rejection by age (Table 33).** The 20 % that are set aside are not spread evenly over age: 92 to 94 % of the 18–29-year-olds are kept, against 72 to 75 % of the 40–69-year-olds, in-domain and externally. Among abnormal-report recordings only 61 to 70 % of the 30–69-year-olds are kept. The kept MAE falls in most age groups, most for the young (in-domain 4.35 to 3.36 years at 18–29), but not in all (abnormal reports at 50–59: 6.09 to 6.30). Rejection also changes the age and report mix of the kept recordings, which a group comparison must account for.

**Other fit sets.** The quadratic gap of Tables 32 and 33 is the fit called quad-norm below: the quadratic of Eq. (37) fitted on the out-of-fold recordings with a normal EEG report of both sources (25,058 recordings of the five fold models), the fit set of Gemein et al. [[5](#ref-5)] and of Section 9.1. We compare it with three other fits of the gap on age (Eqs. (42) to (44), Section 9.5), each applied as Eq. (38) or (39):

- **quad-norm-H**: the same on Harvard's normal reports only (12,944);
- **quad-ref**: the same, per source, on the out-of-fold recordings without a coded pathology (healthy reference, no EEG report, headache or migraine and nothing else; 36,692); the external cohorts with one curve on both sources' sets;
- **lin-all**: the usual linear correction [[45](#ref-45), [44](#ref-44)] fitted on all adult test recordings, whatever their report, cross-fitted by person, and applied unchanged to the external cohorts.

As in Section 9.1, every corrected MAE uses the true age: it is the mean absolute corrected gap, which measures how well a model ranks people of the same age, not an accuracy.

**Table 34.** P4F ensemble: MAE in years without correction and mean absolute corrected gap under each fit; units and n as in Table 3. Bold: the lowest value of the row.

| cohort | subset | none | lin-all | quad-norm | quad-norm-H | quad-ref |
|---|---|---|---|---|---|---|
| Temple, in-domain | all | 5.85 | 5.39 | **5.11** | 5.12 | 5.34 |
|  | normal report | 4.38 | 4.33 | 4.08 | **4.01** | 4.42 |
|  | abnormal report | 7.64 | 6.66 | **6.36** | 6.47 | 6.44 |
| Harvard, in-domain | all | 5.76 | 5.38 | 5.42 | 5.25 | **5.15** |
|  | normal report | 5.56 | 5.31 | 5.18 | **5.06** | 5.08 |
|  | abnormal report | 6.34 | 5.78 | 5.96 | 5.76 | **5.55** |
|  | no report | 5.48 | 5.16 | 5.18 | 5.00 | **4.93** |
| Temple + Harvard | all | 5.77 | 5.38 | 5.41 | 5.24 | **5.16** |
| TDBRAIN, zero-shot (sessions) | all | 4.68 | 4.97 | 4.75 | **4.65** | 4.92 |
|  | healthy controls | 4.86 | 5.34 | 4.97 | **4.88** | 5.16 |
|  | patients | 4.65 | 4.90 | 4.71 | **4.61** | 4.88 |
| LEMON, zero-shot | all, healthy | 4.77 | 4.24 | 3.98 | **3.97** | 4.04 |
| Dortmund, zero-shot (sessions) | all, healthy | 4.42 | 4.16 | 4.03 | **4.02** | 4.17 |
| SRM, zero-shot | all, healthy | 4.70 | 4.96 | 4.82 | **4.70** | 5.00 |

**Table 35.** P4F ensemble by age group under each fit: MAE in years (mean absolute corrected gap for the corrections) and, in brackets, the mean gap. Sets as in Table 33. Bold: the lowest value of the row.

| set | age | n | none | lin-all | quad-norm | quad-norm-H | quad-ref |
|---|---|---|---|---|---|---|---|
| Temple + Harvard | 18–29 | 1,246 | 4.35 (+3.6) | 4.65 (−1.5) | 4.00 (−0.1) | **3.84** (+0.6) | 3.91 (+0.5) |
|  | 30–39 | 846 | 5.76 (+2.7) | 5.85 (−0.5) | 5.79 (−0.3) | **5.73** (+0.2) | 5.89 (−0.8) |
|  | 40–49 | 899 | 6.33 (+2.3) | 6.14 (+0.9) | **6.13** (+0.8) | 6.14 (+0.9) | 6.15 (−0.4) |
|  | 50–59 | 1,212 | 5.65 (+1.5) | 5.73 (+1.8) | 5.77 (+1.9) | 5.72 (+1.7) | **5.52** (+0.3) |
|  | 60–69 | 1,456 | **5.48** (−0.6) | 5.66 (+1.4) | 5.94 (+2.4) | 5.75 (+1.8) | 5.50 (+0.5) |
|  | 70+ | 1,951 | 6.70 (−5.6) | 4.88 (−1.4) | 5.19 (+1.9) | 4.84 (+0.5) | **4.70** (+0.1) |
|  | all | 7,610 | 5.77 (−0.1) | 5.38 (−0.0) | 5.41 (+1.3) | 5.24 (+1.0) | **5.16** (+0.1) |
| TDBRAIN, LEMON, Dortmund, SRM | 18–29 | 554 | 3.56 (+2.4) | 3.98 (−2.5) | 3.42 (−1.2) | **3.25** (−0.6) | 3.47 (−1.3) |
|  | 30–39 | 413 | **4.39** (+0.9) | 4.97 (−2.3) | 4.87 (−2.0) | 4.72 (−1.6) | 5.10 (−2.6) |
|  | 40–49 | 403 | **5.12** (+0.4) | 5.18 (−0.9) | 5.20 (−1.1) | 5.18 (−0.9) | 5.39 (−2.0) |
|  | 50–59 | 459 | 4.62 (−1.4) | 4.55 (−1.1) | **4.52** (−1.0) | 4.56 (−1.2) | 4.77 (−2.1) |
|  | 60–69 | 331 | 5.12 (−3.2) | 4.55 (−1.3) | **4.45** (−0.3) | 4.48 (−0.9) | 4.54 (−1.5) |
|  | 70+ | 135 | 6.59 (−5.9) | 4.78 (−2.4) | 4.53 (+0.0) | **4.51** (−1.0) | 4.52 (−1.0) |
|  | all | 2,295 | 4.60 (−0.3) | 4.61 (−1.7) | 4.43 (−1.1) | **4.37** (−1.0) | 4.58 (−1.8) |

What Tables 34 and 35 show:

- **A line fitted on all hospital recordings transfers only in part.** lin-all lowers the in-domain MAE about as much as quad-norm (5.77 → 5.38 against 5.41). Externally it lowers the MAE on LEMON (4.77 → 4.24) and Dortmund (4.42 → 4.16) but raises it on TDBRAIN (4.68 → 4.97) and SRM (4.70 → 4.96). Its line contains the clinical gap of the patients, so healthy external adults are left below it (Table 35: −2.5 years at 18–29, −1.7 over all ages). The curves fitted on normal reports leave less (−1.0 to −1.1 over all ages) and give a lower MAE than lin-all on every external cohort, which supports the choice of Section 9.1.
- **The features help after every correction.** After each of the four fits the P4F ensemble has a lower corrected MAE than the P4 ensemble on the test split (−0.11 to −0.14 years) and on every external cohort (−0.32 to −0.84 years; every interval excludes 0). The hospital line hurts P4 more (SRM 4.84 → 5.80 against 4.70 → 4.96 for P4F): P4 predicts healthy young adults closer to their age before correction (3.09 against 3.56 years at 18–29, Section 5.3), so the line over-corrects them more.
- **Which fit.** quad-norm-H gives the lowest corrected MAE on Temple's normal reports (4.01), on every external cohort (TDBRAIN 4.65, LEMON 3.97, Dortmund 4.02, SRM 4.70) and over all external ages (4.37); quad-ref the lowest on Harvard (5.15), whose recordings without a report make up most of its fit set, but it is above quad-norm-H on every external cohort, and on TDBRAIN and SRM above the uncorrected MAE (4.92 against 4.68, 5.00 against 4.70): a hospital recording without a coded pathology looks older than a healthy volunteer. On TDBRAIN and SRM no fit improves on the uncorrected prediction by more than 0.03 years.
- **Which ages.** The corrections differ mainly below 40 and above 60 years (Table 35). From 70 every correction lowers the MAE by 1.5 to 2.1 years. Among healthy external adults of 30 to 49, whom the ensemble predicts within about a year of their age, no correction improves on none (4.39 → 4.72 to 5.10 years at 30–39, 5.12 → 5.18 to 5.39 at 40–49), because every hospital curve leaves them 0.9 to 2.6 years below zero. At 18–29 the three curves fitted without the patients' clinical gap improve on no correction (3.25 to 3.47 against 3.56 years); lin-all does not (3.98).

### 6.4. Patients against controls inside a clinic cohort

Three open clinic cohorts hold patients and healthy controls recorded in the same place: AHEPA [[26](#ref-26)] (36 Alzheimer's disease, 23 frontotemporal dementia, 29 controls; eyes closed, clinical Nihon Kohden system), Iowa [[27](#ref-27)] (100 Parkinson's disease, 49 controls; eyes open, 2 to 6 minutes) and Tel Aviv [[28](#ref-28)] (116 Parkinson's disease, 28 controls; eyes open, about 4 minutes). They fail as age benchmarks (Table 41): their controls, 61 to 71 years old on average, are predicted 6 to 10 years too young by the P4F ensemble (about 5 years more than the under-prediction of hospital recordings at the same ages, Table 33), and a gain or a band limit is not visible in their spectra (`docs/open_cohorts_onboarding.md` Section 6). Inside one cohort, patients and controls share the recording chain, the protocol and the recruitment, so a difference between them removes a shift common to both groups. We fit Eq. (30) with one linear age term in place of the age bands and heteroscedasticity-robust (HC3) standard errors, one recording per person (`scripts/clinical_cohort_gap.py`); the pooled Parkinson's estimate is the inverse-variance weighted mean of the two cohorts.

**Table 36.** Adjusted gap of each patient group against the controls of its own cohort: $\beta$ of Eq. (30) in years with a 95 % interval, and p.

| cohort, group | patients / controls | E2L | P4 ensemble | P4F ensemble |
|---|---|---|---|---|
| AHEPA, Alzheimer's disease | 36 / 29 | +6.4 [1.1, 11.6], 0.02 | +6.3 [1.0, 11.6], 0.02 | +5.5 [0.7, 10.3], 0.03 |
| AHEPA, frontotemporal dementia | 23 / 29 | +5.3 [−0.8, 11.4], 0.09 | +4.8 [−1.2, 10.8], 0.13 | +4.3 [−1.6, 10.1], 0.16 |
| AHEPA, both | 59 / 29 | +5.6 [1.0, 10.3], 0.02 | +5.4 [0.7, 10.0], 0.03 | +4.8 [0.5, 9.1], 0.03 |
| Iowa, Parkinson's disease | 100 / 49 | +3.7 [−0.0, 7.5], 0.05 | +3.0 [−0.4, 6.5], 0.09 | +2.7 [−0.8, 6.3], 0.14 |
| Tel Aviv, Parkinson's disease | 116 / 28 | +2.8 [−0.3, 5.9], 0.08 | +2.6 [−0.6, 5.8], 0.11 | +2.1 [−0.9, 5.0], 0.17 |
| Parkinson's disease, both cohorts pooled | 216 / 77 | +3.2 [0.8, 5.6] | +2.8 [0.5, 5.2] | +2.3 [0.1, 4.6] |

What Table 36 shows:

- **Dementia patients look about 5 years older than the controls of the same clinic,** Alzheimer's disease 5.5 years with the P4F ensemble (p = 0.03); the direction and size are the same with all three models, and the interval is wide (1 to 10 years).
- **Parkinson's disease: 2 to 3 years, the same in two independent cohorts.** Neither cohort alone is significant; pooled, the interval excludes 0 with every model (+2.3 years [0.1, 4.6] for the P4F ensemble).
- **The direction agrees with the hospital records of Table 26** (Harvard dementia +1.9 and movement disorders +1.6 years). The clinic estimates are larger, as expected for diagnosed, symptomatic patients (mean MMSE 18 and 22) against a diagnosis code anywhere in a hospital record.
- **The gap does not track severity inside a group:** its partial correlation, given age, with MMSE, MoCA, UPDRS, levodopa dose or disease duration is between −0.09 and +0.10 (P4F ensemble; all p > 0.3).
- **A third hospital does not confirm the abnormal-report gap.** NMT [[25](#ref-25)], routine clinical EEG released band-limited and rescaled, is no age benchmark (Table 41; P4F MAE 17.9 years). Inside it the 145 adults with an abnormal report have a gap 3.1 years [1.8, 4.5] above that of the 1,217 with a normal report at the same age and sex with the P4 ensemble, but +0.8 [−0.2, 1.8] with the P4F ensemble and −0.8 [−1.9, 0.3] with E2L, against +1.7 to +2.6 years in Temple and Harvard after the gap corrections of Section 6.3. On a cohort this far outside the training range of amplitude and band the contrast depends on the model.

Cautions. The groups are small, each estimate rests on one cohort's 28 to 49 controls, and the models are outside their reliable range on these cohorts: a contrast inside a cohort removes a shift common to both groups, not one that interacts with the disease. Medication is not controlled (the Parkinson's patients take levodopa). Nothing here is a diagnostic claim.

### 6.5. The same people five years later, and the state of a session: Dortmund

208 of the Dortmund participants were recorded again about 5 years later with the same setup, and every session holds four runs of the same person: eyes closed and eyes open, before and after a 2-hour block of cognitive tasks. With session predictions $\hat y_1, \hat y_2$ and ages $y_1, y_2$, the change of the prediction is $\Delta \hat y = \hat y_2 - \hat y_1$ against the elapsed time $\Delta y = y_2 - y_1$; for two run types of one session the paired difference of their predictions is defined the same way. The stability of the gap $g_j = \hat y_j - y_j$ is its Pearson correlation between the sessions and the intraclass correlation ICC(2,1) for absolute agreement.

**Table 37.** Paired differences of the predicted age in years, mean with a 95 % bootstrap interval over people. Follow-up: 208 people, mean elapsed time 5.17 years; within a session: 815 sessions.

| contrast | E2L | P4 ensemble | P4F ensemble |
|---|---|---|---|
| session 2 − session 1 (5.17 years apart) | +4.34 [3.78, 4.87] | +4.32 [3.79, 4.85] | +4.14 [3.61, 4.67] |
| share of people predicted older at session 2 | 90 % | 89 % | 86 % |
| after − before the task block, eyes closed | +1.61 [1.31, 1.88] | +1.47 [1.14, 1.79] | +1.48 [1.18, 1.78] |
| after − before the task block, eyes open | +2.20 [1.91, 2.48] | +1.72 [1.40, 2.01] | +1.75 [1.45, 2.03] |
| eyes open − eyes closed, before the tasks | −0.15 [−0.53, 0.23] | −0.12 [−0.54, 0.28] | +0.23 [−0.15, 0.61] |
| eyes open − eyes closed, after the tasks | +0.45 [0.13, 0.77] | +0.14 [−0.23, 0.49] | +0.50 [0.14, 0.83] |

![**Figure 24.** Dortmund, P4F ensemble, 208 people with two sessions. (a) Predicted age at session 2 against session 1; dotted: identity. (b) Distribution of the change of the predicted age, with its mean (+4.1 years) and the mean elapsed time (5.2 years).](dortmund_longitudinal.png)

What Table 37 and Figure 24 show:

- **The models see people age.** The predicted age rises by 4.1 years over 5.2 years, and 86 % of the participants are predicted older at the second session. The shortfall is the compression: the cross-sectional slope of the P4F prediction on age is 0.83 in Dortmund (Table 32), which predicts $0.83 \times 5.17 = 4.3$ years, so the change over time agrees with the cross-sectional relation.
- **The gap is a property of the person.** Whoever looks older than their age at the first session still does 5 years later (P4F ensemble r = 0.78, ICC 0.77; E2L 0.79 and 0.78), almost as much as two parts of one visit 2 hours apart (r = 0.82). Gemein et al. [[5](#ref-5)] found the same for repeated clinical recordings and read it as a trait.
- **A single person's change is noisy.** The standard deviation of $\Delta \hat y$ is 3.8 years: the cohort ages visibly, but one person's 5-year change is within the noise of two 12-minute sessions.
- **The state of the session moves the prediction.** After the 2-hour task block people look 1.5 to 1.7 years older with the P4F ensemble (1.5 to 2.2 years with every model). Eyes open against eyes closed moves the predicted age by at most half a year (P4F +0.2 before and +0.5 after the tasks), although the two conditions differ strongly in alpha power, which supports pooling them as done for TDBRAIN.

The state shift is as large as many of the clinical effects of Tables 26 and 36, so a group comparison must fix the point of the session at which the EEG is recorded. Two cautions: the elapsed time is a difference of calendar years, known to ±1 year per person, and a drift of the hardware over the 5 years would add to $\Delta \hat y$ and cannot be told apart from ageing here.

## 7. Discussion

### 7.1. Principal findings

**Scale and the recording-level objective carry most of the accuracy.** Going from about 2,000 to about 85,000 training recordings is worth 1.5 years on the same test set, and the recording-level objective with attention pooling another 0.9 years; the ensemble and the window features add 0.15 and 0.17 years (Table 15). The P4F ensemble predicts the four external cohorts of volunteers and outpatients with a lower error (4.4 to 4.8 years) than the held-out hospital patients (5.77 years). The hospital recordings are older, more often abnormal and full of artifacts, while the research cohorts are alert, nearly artifact-free and younger, and young adults are the easiest part of the age range (Tables 10 and 17).

**Fixed features help a fine-tuned encoder, and pre-training helps most outside the training data.** On one fold the window features are worth 0.19 years in-domain and their layer norm 0.12; five further feature families add nothing beyond the layer norm (Section 5.4). A randomly initialised or a frozen encoder costs 0.58 and 1.10 years in-domain and about twice that on the external cohorts, so neither the 85,000 training recordings nor the features replace a pre-trained encoder that is fine-tuned.

**Zero-shot transfer holds inside the training range of the recording chain.** Four external cohorts, recorded with research amplifiers in three countries, are predicted at or below the in-domain error. All four lie inside the amplitude and band range of the training recordings (Section 3). Whether a cohort outside that range transfers is not established here; deciding it needs a cohort-level comparison of amplitude and spectrum with the training data, since the per-recording confidence measures disagreement, not distance from the training data (Section 6.2).

**A second encoder helps as an ensemble member, not as a replacement.** REVE, 12 times larger than LaBraM and pre-trained on 24 times more EEG, is better than P4F on the Harvard test recordings only and level with it or behind on every external cohort; averaged with it, it lowers the MAE on every set, significantly in-domain and on TDBRAIN, because the errors of the two encoders differ most outside the training domain (Section 5.5). This mean is the most accurate model of the report, at 12 times the parameters and 3.3 times the training cost of the P4F ensemble.

**The brain-age gap follows the EEG, not the diagnosis code.** Diagnosis groups look older mainly when their EEG is abnormal, the same gaps appear with E2L, the P4 and the P4F ensemble, and a 2-hour task block shifts the prediction as much as many clinical effects (Sections 6.1 and 6.5). The gap separates groups, not individuals: single recordings of every group spread over about ±10 years around the group means.

### 7.2. Relation to published work

How our approach differs from the studies of Table 52:

- **Benchmark models** [[4](#ref-4)] and the TUAB network of Gemein et al. [[5](#ref-5)] are trained within one cohort of a few hundred to a few thousand recordings, on cropped windows, with features or convolutional networks. We start from a self-supervised foundation encoder and train on about 95,000 hospital recordings, with a recording-level objective. The handcrafted features of the benchmark (band powers, covariances in the tangent space) are close to our window features; there they are the whole model, here they are joined to a fine-tuned encoder (Section 4.4). Gemein et al. train on normal recordings only, which makes their abnormal error large by design; we train on all recordings and report both groups.
- **TDBRAIN studies** [[6](#ref-6), [7](#ref-7), [8](#ref-8)] train on TDBRAIN itself and include children, whose ages widen the range and raise $R^2$. Our model never saw a TDBRAIN recording, in pre-training or fine-tuning (Section 9.4), and is scored on adults.
- **Dortmund.** The one paper with a method description, Hajhassani et al. [[10](#ref-10)], applies a model trained on Temple without adaptation, as we do, and is the like-for-like comparison: 7.69 years with one prediction per person, against 4.42 years for the P4F ensemble with one per session. A conference abstract [[51](#ref-51)] reports 2.24 years with training and testing inside the cohort; it does not say whether a person's four runs stay in one fold, and with 3-minute runs of the same person in training and test folds a within-cohort MAE can be low for that reason alone, so it is not used as the reference. No age result on SRM was found.
- **Cross-dataset studies.** Tveitstøl et al. [[9](#ref-9)] train convolutional networks on four EEG datasets and test on a fifth, TDBRAIN and LEMON among them, and conclude that their models did not reach state-of-the-art performance across datasets. Hajhassani et al. [[10](#ref-10)] train on Temple and test zero-shot with automated artifact removal; Mellot et al. [[11](#ref-11)] need an unsupervised re-centring of the target cohort to transfer from TUAB to LEMON. Bikki and Zeng [[52](#ref-52)] report an $R^2$ of 0.83 for a compact network applied zero-shot to TDBRAIN; only their abstract was available to us. We apply no alignment and no artifact removal to the target cohort.
- **Confidence.** None of these studies reports a per-recording confidence or selective prediction.
- **Psychiatric brain-age gap.** Structural MRI finds a small gap in major depression, +1.08 years (Cohen's d = 0.14) in the ENIGMA consortium [[53](#ref-53)]. Our EEG result in TDBRAIN, no gap and a detectable difference of about 1.7 years, is compatible with an effect of that size.

Three cautions for these comparisons. The published studies use other subsets, age ranges and releases of the cohorts (for TDBRAIN the 2022 release, ours is release 3.1). LEMON's public ages are 5-year bins, which adds about 1.25 years to our MAE there. The term zero-shot is justified for the external cohorts: none of them is among the 16 pre-training sources of the LaBraM encoder, and our fine-tuning used Temple and Harvard only (Section 9.4); for the REVE encoder of Section 5.5, Temple, TDBRAIN and SRM are among its pre-training sources.

### 7.3. Limitations

- **Old age and children.** Predictions are compressed toward the mean: the P4F ensemble under-predicts external adults of 70 and over by 5.9 years and hospital patients of that age by 5.6 (Table 33). Children are outside the training range and are over-predicted by 10 years or more (measured on a developmental cohort that is not part of this report).
- **Recording chain.** The four external cohorts lie inside the training range of amplitude and band. On a cohort released band-limited to about 1–35 Hz and rescaled, NMT, every model collapses (P4F MAE 17.9 years, Table 41), and the per-recording confidence does not flag such a cohort as a whole (Section 6.2). Transfer to recording chains outside the training range is not established.
- **Elderly controls of the clinic cohorts.** The healthy controls of AHEPA, Iowa and Tel Aviv are predicted 6 to 10 years too young, about 5 years more than recordings of the training domain at the same ages, and the cause has not been found (population and state, eyes-open protocol and device are all possible). Healthy elderly volunteers of Dortmund do not show it.
- **State of the recording.** In Dortmund the same person looks 1.5 to 1.7 years older after a 2-hour task block (Section 6.5). Recordings made at different points of a session, or after different activities, are not comparable at the level of the clinical effects.
- **Selection on test data.** The three rejection scores were chosen after comparing nine on the test cohorts, and the early ablations of Table 15 were selected on the TUAB test set. The rejection threshold of the main tables is the cohort's own score quantile, so it needs a batch of unlabelled recordings; thresholds fixed on validation (Section 6.2) keep 80 to 93 % of a cohort at a similar error, but the total score has no validation counterpart.
- **Cross-validation groups.** The folds group Harvard recordings by the site-specific subject identifier; 326 patients seen at two sites (0.6 % of the Harvard training and validation patients) fall into two folds (Section 3.3). The test split is grouped by patient and is not affected.
- **Single runs.** E2L and each fold model are one seed, and each configuration of Section 5.4 was trained once on fold 0. Differences between recipes below about 0.2 years (P3 against P4 in-domain) are within the fold-to-fold spread, and configuration differences of 0.1 years or less are within the rerun noise (Section 5.4).
- **Labels.** "Normal" and "abnormal" are EEG report verdicts, available for half of the Harvard recordings; TDBRAIN has indications but no EEG reports and no medication record. Harvard diagnoses are ICD-10 codes of the whole patient record and overlap (2.9 groups per diagnosed recording), so the rows of Table 26 are not independent effects, and they come from single fold models, not the ensemble.
- **Window features.** No model was trained with a feature block left out, so the weight shares of Table 12 show what the trained projection reads, not what each block is worth. The feature statistics come from the training windows; on the healthy research cohorts the features shift the uncorrected prediction 1.1 to 1.5 years older (Section 5.3), which the age-bias corrections remove (Section 6.3).
- **Encoder comparison.** REVE and CBraMod were fine-tuned with their authors' recipes and LaBraM with P4, so each row of Table 21 compares an encoder together with its recipe; CBraMod was trained on one fold only. Only LaBraM has the window features: the one REVE run with them trained worse than REVE alone and was stopped, so Section 5.5 compares LaBraM with features against REVE without. The P4F + REVE ensemble has ten members against five, and no control with ten LaBraM models has been run.
- **Data governance.** Harvard and TDBRAIN are under data use agreements without redistribution. Only aggregates are reported.

### 7.4. Planned work

- Fix the protocol before a paper: the validation-fixed thresholds of Section 6.2 as the rejection rule, the first 5 minutes of every recording as the evaluation window, a fixed point of the session (resting EEG before any task block), and three seeds for the final recipe.
- Test the transfer beyond the training range of the recording chain: a label-free comparison of a new cohort's amplitude and spectrum with the training range, and cohorts recorded with other amplifiers and bands, with band limits and gain augmentation in training if they fail.
- Group the cross-validation folds by the cross-site patient identifier (Section 3.3) and retrain the ensemble.
- For the window features: P4F with one feature block left out at a time (Table 12), to measure what each block is worth; the learned filter-bank covariances and the complexity block, which gained over noLN on fold 0, on all five folds with the layer norm.
- Reduce the old-age compression in training by age-balanced sampling. A loss term did not do it: a penalty on the covariance between age and prediction error (P4, fold 0, against a control run) lowered the MAE of the over-70s by 0.29 years, raised that of the 50 to 69 year olds by 0.16 to 0.19 and gained 0.02 years overall, which a fixed curve applied to the control's predictions reproduces (`docs/age_gap_penalty_results.md`).
- A dedicated abnormal / pathology head trained with the age head, to separate "older-looking" from "abnormal"; Table 26 says that the abnormal EEG, not the diagnosis, carries the gap.
- Robust pooling of the window predictions (median or trimming by the deviation of Eq. (29)), since attention adds little on TDBRAIN, Dortmund and SRM.
- Find the cause of the offset of the elderly clinic controls (Section 6.4), with forward tests on training recordings made eyes-open-only and short, and the clinics' raw exports.
- Add the TDBRAIN replication subjects and a paediatric cohort, to extend the test to the blinded diagnoses and to children.
- For the encoders (Section 5.5): an ensemble-size control (five more LaBraM seeds against the ten-model P4F + REVE ensemble), REVE with the window features (a first run failed; the untested fix is to hold the features back while REVE's encoder is frozen in the first epoch), and which parts of REVE's protocol carry its gain (head-only first epoch, noise on the electrode positions, mixup $\alpha = 1$).
- Adopt the quadratic correction fitted on Harvard's out-of-fold normal reports (quad-norm-H, Table 34) as the report's correction, fitted on a cohort's own controls where it has enough, and repeat Tables 32, 33 and 40 with it.
- The adjusted gaps of Eq. (30) on the out-of-fold predictions of every training-cohort recording (Table 27 gives the unadjusted gap per age group), for more power than the 7,338 Harvard test recordings.
- Study the brain-age gap against clinical covariates in Harvard (diagnosis codes, medication), with the bias corrections of Section 4.7, and the Dortmund gap against the study's cognitive and lifestyle measures [[32](#ref-32)], using its stability over 5 years.

### 7.5. Conclusion

Fine-tuned with a recording-level objective and handcrafted window features on about 95,000 routine clinical recordings in five cross-validation folds, an ensemble of a pre-trained EEG encoder predicts age with an MAE of 5.77 years on held-out hospital patients and of 4.4 to 4.8 years on four external cohorts that it never saw, below every published result on those cohorts. The prediction comes with a label-free confidence, and its gap separates clinical groups and is stable in a person over five years. A second pre-trained encoder lowers the error further as an ensemble member. A fixed evaluation protocol, three seeds and a test on recording chains outside the training range are the steps before a paper (Section 7.4).

## 8. Data, code and ethics

**Data.** Temple (TUH EEG Corpus, TUEG and TUAB) is available from the Neural Engineering Data Consortium under a data use agreement [[20](#ref-20)], Harvard (HEEDB v4.1) from the Brain Data Science Platform under a credentialed data use agreement [[21](#ref-21)], and TDBRAIN from Brainclinics under a data use agreement [[29](#ref-29)]. LEMON [[30](#ref-30)], the Dortmund Vital Study (OpenNeuro ds005385) [[31](#ref-31)], SRM [[33](#ref-33)] and the clinic cohorts AHEPA, Iowa, Tel Aviv and NMT [[26](#ref-26), [27](#ref-27), [28](#ref-28), [25](#ref-25)] are publicly released by their authors. The data use agreements of Harvard and TDBRAIN forbid redistribution: this report gives aggregates only, and cells with few people are suppressed.

**Ethics.** The work uses only de-identified recordings released for research under the terms of each release; no new data were recorded.

**Code and provenance.** Every number of this report comes from the project's result files (`docs/data/external_eval/tech_report/`, built by `scripts/external_runs/tech_report.sh`; per-cohort details in `docs/data/external_eval/<cohort>/`) or its result notes (`docs/`); published numbers are quoted from the cited papers. The captions name the script behind each table and figure. The models are implemented in PyTorch on the LaBraM code base [[12](#ref-12)], and every training run used one NVIDIA A10G GPU (24 GB).

## 9. Appendix: technical details and full tables

The appendix gives the details behind several parts of the report: the two age-bias corrections that use the true age (Section 9.1), every test dataset that was scored, with the ones rejected and why (Section 9.2), the full performance table of each test cohort (Section 9.3), the pre-training data of the encoders against the test cohorts (Section 9.4), the ensembles, corrections and group gaps of the encoder comparison (Section 9.5), the configuration settings of the models (Section 9.6), the patients with more than one recording (Section 9.7) and the published results in detail (Section 9.8).

### 9.1. Linear and quadratic gap correction (uses the true age)

**What is corrected.** The brain-age gap of recording $r$ is $\delta_r = \hat y_r - y_r$. A regression model shrinks its predictions toward the mean age of its training data, so on healthy people the prediction follows the age with a slope $a < 1$ and the gap falls with age:

$$ \hat y = a\,y + b + \varepsilon \quad \Rightarrow \quad \delta = (a - 1)\,y + b + \varepsilon, \qquad y^{*} = \frac{b}{1 - a} \tag{36} $$

Below the age $y^{*}$ the model over-predicts on average, above it the model under-predicts. Two groups of different ages therefore have different mean gaps even when their brains do not differ, and a raw gap cannot be compared between them.

**Fit.** The trend is estimated once per model by ordinary least squares on a reference set $V$: the adult validation recordings of the training cohort with a normal EEG report (`labram/eval/age_analysis.py::fit_bias_correction`). For E2L these are its validation predictions; for an ensemble, the predictions of the fold models on their own validation folds, pooled (four of the five fold models for P3, three for P4, all five for P4F). No recording of a scored cohort enters the fit, and the same coefficients are applied to every cohort and subset.

$$ (a,\,b) = \arg\min \sum_{v \in V} \big( \hat y_v - a\,y_v - b \big)^2, \qquad (c_0,\,c_1,\,c_2) = \arg\min \sum_{v \in V} \big( \delta_v - c_0 - c_1 y_v - c_2 y_v^2 \big)^2 \tag{37} $$

**Correction.** The expected gap of a normal recording of the same age is subtracted from the gap. The linear form [[45](#ref-45), [46](#ref-46)] and the quadratic form of Gemein et al. [[5](#ref-5)] are

$$ \delta_r^{lin} = \delta_r - \big( (a - 1)\,y_r + b \big), \qquad \hat y_r^{lin} = y_r + \delta_r^{lin} \tag{38} $$

$$ \delta_r^{quad} = \delta_r - \big( c_0 + c_1 y_r + c_2 y_r^2 \big), \qquad \hat y_r^{quad} = y_r + \delta_r^{quad} \tag{39} $$

These are Eq. (26) written for the gap. The corrected gap is a residual: how much older or younger the recording looks than a normal-report recording of the same age. Its mean over the reference set is 0 by construction.

**Table 38.** Fitted coefficients of Eq. (37) per model. $n$: reference recordings; $y^{*}$ of Eq. (36) in years.

| model | n | a | b | $y^{*}$ | $c_0$ | $c_1$ | $c_2$ |
|---|---|---|---|---|---|---|---|
| E2L | 2,881 | 0.746 | 11.90 | 46.8 | 7.64 | −0.054 | −0.00204 |
| P3 ensemble | 20,030 | 0.813 | 8.86 | 47.3 | 2.02 | 0.135 | −0.00327 |
| P4 ensemble | 15,157 | 0.793 | 9.89 | 47.7 | 2.75 | 0.129 | −0.00339 |
| P4F ensemble | 25,058 | 0.806 | 9.25 | 47.6 | 2.67 | 0.116 | −0.00314 |

**Table 39.** Expected gap of a normal-report recording at four ages, in years, from the coefficients of Table 38: the amount that Eqs. (38) and (39) subtract.

| model | form | age 20 | age 40 | age 60 | age 80 |
|---|---|---|---|---|---|
| E2L | linear | +6.8 | +1.7 | −3.4 | −8.5 |
|  | quadratic | +5.7 | +2.2 | −2.9 | −9.7 |
| P3 ensemble | linear | +5.1 | +1.4 | −2.4 | −6.1 |
|  | quadratic | +3.4 | +2.2 | −1.6 | −8.1 |
| P4 ensemble | linear | +5.7 | +1.6 | −2.5 | −6.7 |
|  | quadratic | +4.0 | +2.5 | −1.7 | −8.7 |
| P4F ensemble | linear | +5.4 | +1.5 | −2.4 | −6.3 |
|  | quadratic | +3.7 | +2.3 | −1.7 | −8.2 |

Table 39 shows the size of the effect: a normal 80-year-old is predicted 6 to 10 years too young and a normal 20-year-old 3 to 7 years too old, by a model whose overall bias is below 1 year. The quadratic term is negative for every model: the under-prediction grows faster in old age than a line allows, which is why the quadratic form leaves the smaller residual on the hospital cohorts.

**Why these two corrections need the true age, and what follows.** Eqs. (38) and (39) evaluate the trend at the true age $y_r$. Three consequences:

- They are not predictors. With the true age unknown they cannot be computed, so they cannot be used to estimate an age. Cole inversion and recalibration, Eq. (25), are the forms that need no age, and they cost accuracy (Table 32).
- Their "MAE" is the mean absolute corrected gap, not an accuracy. It is lower than the raw MAE on most cohorts because the age trend has been removed with the help of the label, and it must not be compared with a published MAE.
- The slope of the corrected prediction on age changes by a fixed amount. With $s$ the raw slope inside a cohort,

$$ s^{lin} = s + (1 - a) \tag{40} $$

By Eq. (40) the correction gives slope 1 only where the cohort is compressed as much as the reference set ($s = a$). For the P4F ensemble $1 - a = 0.19$: Temple goes from 0.79 to 0.98, TDBRAIN from 0.88 to 1.07 (over-corrected) and Temple's abnormal-report subset from 0.66 to 0.86 (under-corrected), the values of Table 32.

**Use.** The corrected gap serves group comparisons. For two groups $A$ and $B$ of one cohort,

$$ \Delta_{A-B} = \frac{1}{\lvert A \rvert} \sum_{r \in A} \delta_r^{corr} - \frac{1}{\lvert B \rvert} \sum_{r \in B} \delta_r^{corr} \tag{41} $$

The difference of Eq. (41) is tested with Welch's t-test. Subtracting a fixed function of age from the gap is equivalent to using age as a covariate with coefficients fixed on the reference set, so it does not leak the group labels of the scored cohort.

**Table 40.** P4F ensemble, gap before and after the two corrections, by cohort and subset: mean gap in years / mean absolute gap in years / Pearson r of the gap with age (0 = no age trend left). Subsets: normal EEG report or healthy controls; abnormal report or patients.

| cohort | subset | n | raw | linear gap, Eq. (38) | quadratic gap, Eq. (39) |
|---|---|---|---|---|---|
| Temple | all | 272 | −0.5 / 5.85 / −0.48 | +0.1 / 5.32 / −0.04 | 0.0 / 5.11 / 0.01 |
|  | normal / healthy | 149 | −0.4 / 4.38 / −0.46 | −1.0 / 4.20 / 0.11 | −1.1 / 4.08 / 0.10 |
|  | abnormal / patients | 123 | −0.6 / 7.64 / −0.57 | +1.4 / 6.68 / −0.29 | +1.5 / 6.36 / −0.19 |
| Harvard | all | 7,338 | −0.1 / 5.76 / −0.43 | +1.1 / 5.49 / 0.07 | +1.3 / 5.42 / 0.12 |
|  | normal / healthy | 1,518 | +0.1 / 5.56 / −0.43 | +0.4 / 5.31 / 0.08 | +0.5 / 5.18 / 0.08 |
|  | abnormal / patients | 2,253 | −0.2 / 6.34 / −0.47 | +2.0 / 5.99 / −0.04 | +2.4 / 5.96 / 0.03 |
|  | no report | 3,567 | −0.2 / 5.48 / −0.41 | +0.9 / 5.25 / 0.12 | +1.1 / 5.18 / 0.16 |
| TDBRAIN | all | 1,113 | −0.7 / 4.68 / −0.31 | −1.2 / 4.82 / 0.19 | −1.4 / 4.75 / 0.14 |
|  | normal / healthy | 179 | −0.5 / 4.86 / −0.36 | −1.9 / 5.12 / 0.13 | −1.8 / 4.97 / 0.05 |
|  | abnormal / patients | 934 | −0.8 / 4.65 / −0.30 | −1.0 / 4.76 / 0.20 | −1.3 / 4.71 / 0.15 |
| LEMON | all | 214 | +0.7 / 4.77 / −0.58 | −0.9 / 4.11 / 0.07 | −0.4 / 3.98 / 0.01 |
| Dortmund | all (sessions) | 816 | 0.0 / 4.42 / −0.44 | −0.3 / 4.05 / 0.08 | −0.7 / 4.03 / 0.01 |
| SRM | all | 152 | +0.1 / 4.70 / −0.36 | −1.6 / 4.76 / 0.07 | −1.7 / 4.82 / −0.05 |

Three things can be read from Table 40. First, the correction removes the trend where the model works: in the normal-report subsets of Temple and Harvard the correlation of the gap with age goes from −0.46 and −0.43 to +0.08 to +0.11. Second, it uncovers a group difference that the raw gap hides. Abnormal-report recordings are 10 to 13 years older than normal-report ones (58.0 against 44.6 years in Temple, 58.8 against 48.8 in Harvard), so their raw mean gaps are about equal (−0.6 against −0.4, −0.2 against +0.1), while after the linear correction they look 2.4 years older in Temple and 1.7 in Harvard (2.6 and 1.9 with the quadratic form). TDBRAIN patients and controls differ by 0.9 and 0.5 years, not significant. Third, the correction is one function of age and repairs nothing else: on TDBRAIN and SRM, which are less compressed than the reference set, it raises the mean absolute gap (TDBRAIN 4.68 to 4.82 years, SRM 4.70 to 4.76) and adds an offset of −1.2 and −1.6 years.

### 9.2. Test datasets: used and rejected

Twelve cohorts were converted with the training pipeline and scored. Cohorts were rejected as age benchmarks for three kinds of reason: (i) too few adult units for a stable estimate, (ii) a released signal whose band or scale differs from the training data in a way no model variant corrects, and (iii) healthy or normal-report subjects predicted with a cohort-wide offset of unknown cause. Table 41 lists every cohort with its status. Only adults are scored in every cohort: the training data has almost no patients under 18, and children are over-predicted by 10 years or more.

**Table 41.** Every scored cohort and its status. n: adult units (recordings, or sessions for TDBRAIN and Dortmund). MAE: P4F ensemble, years, all adults. The numbers of the rejected cohorts are given as the evidence for the rejection, not as results.

| cohort | n | age, mean | MAE | status | reason |
|---|---|---|---|---|---|
| Temple (TUH) | 272 | 50.7 | 5.85 | used (Table 44) | held-out patients of the training corpus |
| Harvard (HEEDB) | 7,338 | 54.1 | 5.76 | used (Table 45) | held-out patients of the training corpus |
| TDBRAIN | 1,113 | 45.2 | 4.68 | used (Table 42) | external, zero-shot |
| LEMON | 214 | 39.2 | 4.77 | used (Table 43) | external, zero-shot; ages public as 5-year bins |
| Dortmund Vital Study | 816 | 46.1 | 4.42 | used (Table 46) | external, zero-shot; exact ages, 208 people with a 5-year follow-up (Section 6.5); kept test-only |
| SRM | 152 | 38.8 | 4.70 | used (Table 47) | external, zero-shot; the smallest cohort of the report |
| NMT | 1,362 | 38.0 | 17.93 | rejected as an age benchmark | released band-limited to about 1–35 Hz with an undocumented amplitude scale; bias +14.2 years, $R^2 = -0.57$; kept for the normal / abnormal contrast inside the cohort (Section 6.4) |
| AHEPA | 88 | 66.2 | 10.23 | rejected as an age benchmark | the 29 controls are predicted 8.8 years too young, cause unknown; fewer than 100 units; kept for the patient / control contrast (Table 36) |
| Iowa Parkinson's | 149 | 69.3 | 10.64 | rejected as an age benchmark | the 49 controls are predicted 10.3 years too young, cause unknown; kept for the patient / control contrast (Table 36) |
| Tel Aviv Parkinson's | 144 | 65.1 | 7.86 | rejected as an age benchmark | the 28 controls are predicted 5.9 years too young, cause unknown; kept for the patient / control contrast (Table 36) |
| MIPDB, adults | 31 | 27.5 | 7.58 | rejected | too few: the 95 % interval of the MAE is more than 4 years wide (5.75–9.87); every model predicts these young adults 5 to 10 years too old, and predicting their mean age gives 5.85 (`mipdb_models.csv`) |
| HBN, adults | — | — | — | rejected | a paediatric study whose adults span only 18–22 years; kept out of every report |

The three elderly disease cohorts share one failure: their healthy controls, 61 to 71 years old on average, are predicted 6 to 10 years too young, more than the age compression of Table 39 explains at that age (about −2 to −4 years). The cause has not been found, so the cohorts cannot measure accuracy; the difference between patients and controls of one cohort is not affected by a cohort-wide offset and remains usable (Section 6.4). NMT fails for a known reason, the band limit of the release: the same 1–35 Hz limit applied to Temple and Harvard recordings takes E2L from 5.3 to 12.6 years. The public datasets that were surveyed but not downloaded are listed in the project notes (`docs/tdbrain_onboarding.md`, Section 23).

### 9.3. Main performance tables per test cohort

Tables 42 to 47 give, for each of the six cohorts of this report, E2L, the P4 and the P4F ensemble with and without rejection of the 20 % least confident units (Section 4.6; the three scores are spread, total and learned). The 20 % are set aside in the whole cohort and the kept units are then split by subset. MAE in years with a 95 % interval over 2,000 bootstrap resamples of subjects; $R^2$ and r of Eq. (27); bias is the mean gap in years; subset cells are MAE with $R^2$ in brackets. E2L is a single model and has only the spread score. The MAE of predicting the cohort's mean age is given in each caption as the reference. Published results on the same cohorts are in Table 52.

**Table 42.** TDBRAIN, adults, zero-shot: 1,113 sessions of 1,062 subjects, mean age 45.2 years; healthy controls 179 sessions (40.3 years), patients 934 (46.2 years). Predicting the mean age: 13.35 years.

| model | rejected | MAE, all [95 %] | $R^2$ / r | bias | healthy, MAE ($R^2$) | pathological, MAE ($R^2$) |
|---|---|---|---|---|---|---|
| E2L | none | 5.32 [5.04, 5.60] | 0.80 / 0.90 | −1.5 | 5.28 (0.81) | 5.33 (0.80) |
|  | 20 %, spread | 5.02 [4.72, 5.31] | 0.83 / 0.92 | −1.5 | 4.49 (0.85) | 5.12 (0.82) |
| P4 ensemble | none | 4.92 [4.68, 5.19] | 0.83 / 0.91 | −0.8 | 4.96 (0.82) | 4.92 (0.83) |
|  | 20 %, spread | 4.54 [4.27, 4.81] | 0.86 / 0.93 | −0.7 | 4.32 (0.87) | 4.58 (0.86) |
|  | 20 %, total | 4.53 [4.26, 4.81] | 0.86 / 0.93 | −0.8 | 4.24 (0.86) | 4.58 (0.86) |
|  | 20 %, learned | 4.57 [4.30, 4.85] | 0.86 / 0.93 | −0.8 | 4.43 (0.84) | 4.60 (0.86) |
| P4F ensemble | none | 4.68 [4.44, 4.93] | 0.85 / 0.92 | −0.7 | 4.86 (0.84) | 4.65 (0.84) |
|  | 20 %, spread | 4.31 [4.06, 4.59] | 0.88 / 0.94 | −0.6 | 4.36 (0.86) | 4.30 (0.88) |
|  | 20 %, total | 4.27 [4.03, 4.55] | 0.87 / 0.93 | −0.7 | 4.37 (0.85) | 4.25 (0.87) |
|  | 20 %, learned | 4.29 [4.05, 4.56] | 0.87 / 0.93 | −0.5 | 4.43 (0.85) | 4.27 (0.87) |

**Table 43.** LEMON, adults, zero-shot: 214 subjects, mean age 39.2 years, all healthy volunteers. Predicting the mean age: 18.60 years.

| model | rejected | MAE, all [95 %] | $R^2$ / r | bias |
|---|---|---|---|---|
| E2L | none | 5.20 [4.60, 5.84] | 0.88 / 0.95 | −0.8 |
|  | 20 %, spread | 4.37 [3.81, 4.93] | 0.90 / 0.96 | −0.5 |
| P4 ensemble | none | 4.67 [4.11, 5.24] | 0.90 / 0.95 | −0.8 |
|  | 20 %, spread | 3.79 [3.28, 4.30] | 0.93 / 0.97 | −0.7 |
|  | 20 %, total | 3.80 [3.32, 4.30] | 0.93 / 0.96 | −0.4 |
|  | 20 %, learned | 3.81 [3.32, 4.34] | 0.92 / 0.96 | −0.4 |
| P4F ensemble | none | 4.77 [4.26, 5.32] | 0.91 / 0.96 | +0.7 |
|  | 20 %, spread | 4.05 [3.59, 4.54] | 0.93 / 0.97 | +0.6 |
|  | 20 %, total | 4.26 [3.70, 4.79] | 0.91 / 0.96 | +0.8 |
|  | 20 %, learned | 4.21 [3.70, 4.73] | 0.91 / 0.96 | +0.6 |

**Table 44.** Temple (TUH), adults, in-domain test: 272 recordings of 249 patients, mean age 50.7 years; normal EEG report 149 recordings (44.6 years), abnormal report 123 (58.0 years). Predicting the mean age: 14.83 years.

| model | rejected | MAE, all [95 %] | $R^2$ / r | bias | normal report, MAE ($R^2$) | abnormal report, MAE ($R^2$) |
|---|---|---|---|---|---|---|
| E2L | none | 6.40 [5.75, 7.09] | 0.78 / 0.89 | −0.8 | 4.91 (0.85) | 8.21 (0.62) |
|  | 20 %, spread | 5.87 [5.23, 6.54] | 0.83 / 0.92 | −1.1 | 4.88 (0.85) | 7.25 (0.70) |
| P4 ensemble | none | 5.87 [5.25, 6.54] | 0.81 / 0.90 | −0.4 | 4.52 (0.87) | 7.50 (0.67) |
|  | 20 %, spread | 5.69 [5.02, 6.42] | 0.84 / 0.92 | −0.6 | 4.62 (0.87) | 7.26 (0.72) |
|  | 20 %, total | 5.07 [4.44, 5.69] | 0.87 / 0.93 | −0.8 | 4.40 (0.87) | 6.32 (0.78) |
|  | 20 %, learned | 5.11 [4.52, 5.68] | 0.86 / 0.93 | −0.7 | 4.46 (0.87) | 6.22 (0.78) |
| P4F ensemble | none | 5.85 [5.23, 6.55] | 0.81 / 0.90 | −0.5 | 4.38 (0.88) | 7.64 (0.65) |
|  | 20 %, spread | 5.54 [4.89, 6.27] | 0.84 / 0.92 | −1.1 | 4.48 (0.87) | 7.07 (0.70) |
|  | 20 %, total | 5.18 [4.53, 5.88] | 0.85 / 0.92 | −0.5 | 4.35 (0.87) | 6.74 (0.74) |
|  | 20 %, learned | 5.05 [4.44, 5.66] | 0.87 / 0.93 | −1.0 | 4.33 (0.87) | 6.46 (0.78) |

**Table 45.** Harvard (HEEDB), adults, in-domain test: 7,338 recordings of 5,884 patients, mean age 54.1 years; normal EEG report 1,518 recordings (48.8 years), abnormal 2,253 (58.8 years), no report 3,567 (53.3 years). Predicting the mean age: 16.94 years.

| model | rejected | MAE, all [95 %] | $R^2$ / r | bias | normal, MAE ($R^2$) | abnormal, MAE ($R^2$) | no report, MAE ($R^2$) |
|---|---|---|---|---|---|---|---|
| E2L | none | 7.02 [6.88, 7.16] | 0.79 / 0.90 | −0.6 | 7.12 (0.78) | 7.56 (0.75) | 6.64 (0.81) |
|  | 20 %, spread | 6.76 [6.60, 6.93] | 0.77 / 0.88 | −1.2 | 6.71 (0.75) | 7.33 (0.69) | 6.45 (0.81) |
| P4 ensemble | none | 5.94 [5.82, 6.07] | 0.84 / 0.92 | −0.1 | 5.69 (0.84) | 6.49 (0.80) | 5.70 (0.85) |
|  | 20 %, spread | 5.56 [5.42, 5.71] | 0.87 / 0.93 | −0.2 | 5.27 (0.87) | 6.09 (0.83) | 5.36 (0.88) |
|  | 20 %, total | 5.32 [5.19, 5.45] | 0.88 / 0.94 | −0.2 | 5.23 (0.87) | 5.75 (0.85) | 5.11 (0.89) |
|  | 20 %, learned | 5.34 [5.20, 5.47] | 0.88 / 0.94 | −0.3 | 5.18 (0.88) | 5.77 (0.86) | 5.15 (0.89) |
| P4F ensemble | none | 5.76 [5.64, 5.90] | 0.85 / 0.92 | −0.1 | 5.56 (0.85) | 6.34 (0.80) | 5.48 (0.86) |
|  | 20 %, spread | 5.36 [5.23, 5.50] | 0.88 / 0.94 | −0.1 | 5.14 (0.88) | 5.89 (0.84) | 5.13 (0.89) |
|  | 20 %, total | 5.16 [5.03, 5.29] | 0.89 / 0.94 | −0.1 | 5.10 (0.88) | 5.64 (0.86) | 4.91 (0.90) |
|  | 20 %, learned | 5.14 [5.01, 5.27] | 0.89 / 0.94 | −0.1 | 5.09 (0.88) | 5.67 (0.86) | 4.85 (0.90) |

**Table 46.** Dortmund Vital Study, adults, zero-shot: 816 sessions of 608 people (four 3-minute runs each), mean age 46.1 years, all healthy volunteers. Predicting the mean age: 12.74 years.

| model | rejected | MAE, all [95 %] | $R^2$ / r | bias |
|---|---|---|---|---|
| E2L | none | 5.01 [4.70, 5.36] | 0.81 / 0.91 | −2.1 |
|  | 20 %, spread | 4.71 [4.40, 5.02] | 0.84 / 0.93 | −1.8 |
| P4 ensemble | none | 4.53 [4.25, 4.82] | 0.85 / 0.92 | −1.1 |
|  | 20 %, spread | 4.24 [3.97, 4.54] | 0.87 / 0.94 | −0.9 |
|  | 20 %, total | 4.32 [4.03, 4.63] | 0.87 / 0.93 | −1.0 |
|  | 20 %, learned | 4.32 [4.03, 4.62] | 0.86 / 0.93 | −0.9 |
| P4F ensemble | none | 4.42 [4.15, 4.71] | 0.85 / 0.92 | 0.0 |
|  | 20 %, spread | 4.17 [3.90, 4.46] | 0.88 / 0.94 | +0.2 |
|  | 20 %, total | 4.15 [3.88, 4.44] | 0.87 / 0.94 | 0.0 |
|  | 20 %, learned | 4.26 [3.97, 4.54] | 0.87 / 0.93 | +0.1 |

**Table 47.** SRM, adults, zero-shot: 152 recordings of 110 people, mean age 38.8 years, all healthy volunteers. Predicting the mean age: 11.27 years.

| model | rejected | MAE, all [95 %] | $R^2$ / r | bias |
|---|---|---|---|---|
| E2L | none | 5.01 [4.37, 5.70] | 0.77 / 0.88 | −0.1 |
|  | 20 %, spread | 4.66 [3.99, 5.38] | 0.82 / 0.91 | −0.2 |
| P4 ensemble | none | 4.84 [4.23, 5.50] | 0.79 / 0.89 | −1.0 |
|  | 20 %, spread | 4.60 [3.89, 5.35] | 0.82 / 0.91 | −1.3 |
|  | 20 %, total | 4.60 [3.95, 5.30] | 0.81 / 0.91 | −1.0 |
|  | 20 %, learned | 4.39 [3.70, 5.07] | 0.81 / 0.91 | −1.0 |
| P4F ensemble | none | 4.70 [4.06, 5.38] | 0.80 / 0.89 | +0.1 |
|  | 20 %, spread | 4.29 [3.61, 4.98] | 0.84 / 0.92 | 0.0 |
|  | 20 %, total | 4.46 [3.75, 5.28] | 0.82 / 0.91 | 0.0 |
|  | 20 %, learned | 4.38 [3.72, 5.19] | 0.82 / 0.90 | −0.1 |

What the six tables show together:

- **Accuracy without rejection.** The P4F ensemble reaches 4.42 to 4.77 years zero-shot on LEMON, TDBRAIN, Dortmund and SRM and 5.76 to 5.85 years on the held-out hospital recordings, 26 to 42 % of the error of predicting the mean age, and is below the P4 ensemble on every cohort but LEMON (4.77 against 4.67).
- **Healthy against pathological.** In Temple an abnormal report raises the MAE from 4.38 to 7.64 years, in Harvard from 5.56 to 6.34; Harvard recordings without a report behave like the normal ones (5.48). In TDBRAIN patients and controls are predicted equally well (4.65 against 4.86).
- **Rejection.** Setting aside 20 % lowers the MAE of the P4F ensemble by 0.4 years on TDBRAIN, 0.5 on LEMON, 0.3 on Dortmund, 0.2 on SRM, 0.7 on Temple and 0.6 on Harvard with the total score; no score is best on every cohort.

### 9.4. Pre-training data and the zero-shot claim

**Pre-training data.** The LaBraM encoder was pre-trained on 2,534.78 hours from 16 sources, listed in Appendix D of its paper [[12](#ref-12)]: BCI Competition IV-1, Emobrain, Grasp and Lift, Inria BCI Challenge, EEG Motor Movement/Imagery, Raw EEG Data (Trujillo 2020), Resting State EEG Data (Trujillo et al. 2017, 22 subjects), the SEED series, the Siena Scalp EEG Database, the SPIS Resting State Dataset, Target versus Non-Target, the four Temple subsets TUAR, TUEP, TUSZ and TUSL, and the authors' own recordings. Table 48 checks each test cohort.

**Table 48.** Test cohorts in the pre-training data of the LaBraM encoder. Self-supervised: the encoder saw the signals without any age label.

| cohort | in LaBraM's pre-training | consequence |
|---|---|---|
| Temple | partly: 127 of the 272 test recordings are in TUSZ, TUEP, TUAR or TUSL | no measurable advantage (below) |
| Harvard | no | |
| TDBRAIN, LEMON, Dortmund, SRM | no | zero-shot in the strict sense |
| AHEPA, Iowa, Tel Aviv, NMT | no | |

The 127 Temple recordings seen in pre-training are not predicted better: MAE 6.10 against 5.64 years for the other 145 (P4F ensemble); they are older (52.2 against 49.3 years) and more often abnormal (58 against 34 %). With age, age squared and the report as covariates, their extra absolute error is −0.23 years [−1.44, 1.00] (P4F), −0.34 [−1.53, 0.87] (P4) and +0.15 [−1.06, 1.36] (E2L), intervals from 2,000 bootstrap resamples of patients. Other EEG foundation models were pre-trained on some of our cohorts (REVE on Temple, TDBRAIN, SRM and NMT, CBraMod on Temple, LEAD on Dortmund and the Iowa set; `docs/tdbrain_onboarding.md` Table 41.2, `docs/fm_encoder_onboarding.md`), so the zero-shot status holds for the LaBraM checkpoint only and is flagged for the REVE and CBraMod models of Section 5.5.

### 9.5. Encoder comparison: ensembles, out-of-fold corrections and gaps per age group

**Ensembles.** The P4F + REVE ensemble is the mean of the P4F and the REVE ensemble, Eq. (32) (Section 5.5). Every member trained on four of the five folds, so the ensembles are scored on the test split and the external cohorts only; on the training cohort each fold model is scored on its own validation fold, and $\tfrac{1}{2}(\hat y^{P4F}_{r,k} + \hat y^{REVE}_{r,k})$ is the out-of-fold counterpart of Eq. (32) for fold $k$. The P4 ensemble without the window features enters Section 5.5 only as the reference for what the features add.

**Fits on out-of-fold recordings.** quad-norm, quad-norm-H and quad-ref fit the quadratic of Eq. (37) on a set $F$ of out-of-fold recordings, with $\delta_j$ the gap of the fold model that held recording $j$ out (for an ensemble, of its own fold models; for the P4F + REVE ensemble, of the mean of the two models of that fold):

$$ (c_0,\,c_1,\,c_2) = \arg\min \sum_{j \in F} \big( \delta_j - c_0 - c_1 y_j - c_2 y_j^2 \big)^2 \tag{42} $$

and correct every scored recording with Eq. (39) (`fm_compare.py::gemein`, `reference_from_oof`). $F$ holds, for quad-norm, the recordings with a normal EEG report of both sources (25,058 recordings of 18,487 people, 12,944 of them Harvard, 12,114 Temple); for quad-norm-H, the Harvard ones only; for quad-ref, per source $s$,

$$ F_{\mathrm{ref},s} = \{\, j \in s : j \in R \cup U \cup H,\ j \notin P \,\} \tag{43} $$

where $R$ is the healthy reference group (normal EEG report and a health record without any pathology group), $U$ the recordings without an EEG report, $H$ those with headache or migraine, and $P$ the union of the other pathology groups (`fm_compare.py::reference_fit_set`; 23,860 Harvard and 12,832 Temple recordings). A test recording is corrected with the curve of its own source; the external cohorts with one curve fitted on both sources' sets. Its zero is a hospital recording without a coded pathology of the same age, which lies above healthy volunteers (Tables 34 and 35).

**lin-all.** The common practice fits the line of Eq. (37) on the scored recordings themselves, whatever their report. The adult test split $T$ is dealt by person into five parts $T_k$, and a recording of $T_k$ is corrected with Eq. (38) using

$$ (a,\,b) = \arg\min \sum_{t \in T \setminus T_k} \big( \hat y_t - a\,y_t - b \big)^2 \tag{44} $$

so that no recording corrects itself; the external cohorts use the fit on all of $T$ (`fm_compare.py::corrected`).

**Gap per group and age group.** On the out-of-fold recordings, quad-ref is applied cross-fitted by person within each source (each fifth of the people corrected with the curve of Eq. (42) fitted on the fit-set recordings of the others, `fm_compare.py::reference_corrected`). The gap of group $G$ in age group $b$ is

$$ \bar\delta_{G,b} = \frac{1}{n_{G,b}} \sum_{r \in G,\ y_r \in b} \delta^{quad}_r \tag{45} $$

with a standard error clustered by person (CR1) and the 95 % interval $\pm 1.96$ times it (`fm_compare.py::group_band_gap`). Unlike Eq. (30) it is not adjusted for sex, and a recording can be in several groups.

### 9.6. Configuration settings of the models

Table 49 lists the configuration settings of the six models side by side, read from the configuration files saved with each run; the full list of fields on which they differ is in `docs/data/external_eval/tech_report/config_comparison.csv` (`scripts/report_config_table.py`). Every model shares the rest: the LaBraM base encoder (12 blocks, width 200) with a class-token readout, a linear head and drop-path 0.1; the 19 channels of the 10–20 system (A1, A2, T1, T2 dropped) with a common average reference, in 10 s windows; AdamW with weight decay 0.05 and layer-wise learning-rate decay 0.65; the Huber loss ($\delta = 1$) on the z-scored age with mixup ($\alpha = 0.4$); 60 s trimmed at each end of a recording, and validation on its first 5 minutes.

**Table 49.** Configuration settings on which the models differ. Learning rates are peak values of a cosine schedule with linear warm-up; `bag` = 8 windows of one recording; `pool + head lr` = learning-rate multiplier of the attention pool and the head.

| setting | E2L | L1 | W4 | P3 | P4 | P4F |
|---|---|---|---|---|---|---|
| initial weights | LaBraM base | E2L, epoch 11 | E2L, epoch 11 | LaBraM base | LaBraM base | LaBraM base |
| extra input processing | none | none | none | none | none | 4,028 handcrafted features per window (Section 4.4), standardised, projected to 64 values, layer norm, dropout 0.1 |
| epochs (warm-up) | 16 (4) | 4 (1) | 4 (1) | 17 (3) | 17 (3) | 17 (3) |
| batch | 512 windows (epochs 1–6), then 256 | 32 bags | 32 bags | window phase 256 windows, then 32 bags | as P3 | as P3 |
| peak lr | $4 \times 10^{-4}$, then $2.8 \times 10^{-4}$ | $10^{-4}$ | $10^{-4}$ | $2.8 \times 10^{-4}$; bag phase restarts at $10^{-4}$ | $2.8 \times 10^{-4}$, one schedule | as P4 |
| training sample per recording and epoch | 5 minutes | 1 bag | 1 bag | window phase 4 draws of 8 windows, then 1 bag | as P3, then 2 bags | as P4 |
| phases (epochs) | windows only | bags only | bags only | window 0–9, attention only 10, joint 11–16 | window 0–7, attention only 8, joint 9–16 | as P4 |
| encoder frozen | – | first epoch | first epoch | attention-only epoch (head frozen too) | as P3 | as P3 |
| pool, pool + head lr | mean of windows | attention, × 5 | gated attention, × 5 | attention, × 5 | attention, × 5 | attention, × 5 |
| extra loss terms | – | attention entropy 0.01 | attention entropy 0.01 | entropy 0.01, retention 0.1 | entropy 0.01, per-window 0.5 | as P4 |
| cross-validation | – | – | – | 5 folds, test held out | 5 folds, test held out | 5 folds, test held out |
| selection | early stopping on validation (patience 5): epoch 11 | best validation epoch | best validation epoch | each fold's best epoch on its own validation fold | as P3 | as P3 |

### 9.7. Patients with more than one recording

A patient can contribute several recordings: Temple keeps up to 10 per patient in training, Harvard has repeat visits (Table 50). Two questions follow. How far apart in age are a patient's recordings, which matters because all recordings of a patient share one split and one cross-validation fold (Section 3.3)? And does the predicted age move with the age difference between them, a within-person check of what the cross-sectional evaluation measures across people (Table 51, Figure 25)? `scripts/repeat_recordings_analysis.py`; aggregates only.

**Table 50.** Patients with more than one recording in the training cohort `tuh_heedb_v1` (all splits). Age span: the age at a patient's last recording minus the age at the first, in whole years.

| | Temple | Harvard |
|---|---|---|
| patients with ≥ 2 recordings | 5,225 of 13,978 (37 %) | 9,780 of 57,678 (17 %) |
| their recordings | 22,559 (72 % of all) | 23,907 (33 % of all) |
| recordings per such patient, median (90th percentile; maximum) | 3 (10; 10, the cap of the cohort) | 2 (3; 12) |
| all recordings of one visit | 18 % | 2 % |
| age span, mean / median / 90th percentile (years) | 2.2 / 0 / 8 | 2.4 / 1 / 7 |
| age span 0 / ≤ 1 / ≥ 5 / ≥ 10 years | 55 % / 67 % / 18 % / 7 % | 38 % / 58 % / 19 % / 5 % |
| share of patients with ≥ 2 recordings: train / validation / test | 38 % / 39 % / 7 % | 17 % / 16 % / 17 % |
| age span inconsistent with the recording years (> 2 years off) / two sexes | 144 / 19 patients | not checkable (no recording year) |

**Table 51.** Patients recorded at different ages in a scored set: the change of the predicted age between the youngest and the oldest recording, $\Delta\hat y$, against the age difference $\Delta y$. `slope`: least-squares slope of $\Delta\hat y$ on $\Delta y$ through the origin (1 = the model follows ageing fully; the cross-sectional slopes of the P4F ensemble in Table 32 are 0.79 to 0.88); `older`: share of patients predicted older at the later recording (P4F ensemble). In-domain sets: first 5 minutes; external: every window.

| set | patients | mean $\Delta y$ | E2L: mean $\Delta\hat y$ / slope | P4 ensemble: mean $\Delta\hat y$ / slope | P4F ensemble: mean $\Delta\hat y$ / slope | older |
|---|---|---|---|---|---|---|
| Harvard, test patients | 615 | 3.9 | +2.4 / 0.67 | +3.0 / 0.78 | +3.1 / 0.80 | 67 % |
| Dortmund (sessions) | 208 | 5.2 | +4.3 / 0.83 | +4.3 / 0.83 | +4.1 / 0.80 | 86 % |
| TDBRAIN (sessions) | 40 | 1.7 | −0.7 / −0.57 | −0.2 / −0.46 | +0.0 / −0.57 | 50 % |
| SRM | 42 | 0.7 | +0.5 / 1.12 | +1.0 / 1.58 | +0.7 / 1.33 | 52 % |
| Temple, test patients | 14 | 2.4 | +5.2 / 0.02 | +5.7 / 0.11 | +6.1 / 0.24 | 64 % |

![**Figure 25.** Patients with more than one recording. (a) Recordings per patient (share of patients, log scale; Temple is capped at 10 per patient). (b) Age span between a patient's first and last recording, patients with at least 2 recordings (20 = 20 or more). (c) Temple and (d) Harvard: patients with at least 2 recordings by the number of EEGs (the first and its follow-ups) and the age span they cover, all splits; in brackets the row and column totals; colour on a log scale; cells with 1 to 4 patients shown as <5 (data use agreements). Temple's cohort keeps at most 10 recordings per patient, so its 10+ column is exactly 10. (e) P4F ensemble and (f) E2L: mean change of the predicted age per band of the age difference between a patient's youngest and oldest recording (bands of 1, 2–3, 4–6, 7–10 and 11 or more years, at least 10 patients each), with 95 % intervals; dotted: identity. Harvard: held-out test patients; TDBRAIN, Dortmund, SRM: repeat sessions.](fig_repeat_recordings.png)

What Tables 50 and 51 and Figure 25 show:

- **Repeat recordings are common, but mostly close in age.** 37 % of Temple and 17 % of Harvard patients have two or more recordings, holding 72 % and 33 % of the recordings. The median age span is 0 years in Temple, where 18 % of such patients have all recordings in one visit, and 1 year in Harvard; 18 to 19 % of them span 5 years or more.
- **How many follow-up EEGs, over how many years (Figure 25(c), (d)).** Most repeat patients have one follow-up: 2,390 of 5,225 in Temple and 7,119 of 9,780 in Harvard have exactly 2 EEGs. Harvard rarely goes beyond 5 (163 patients with 6 or more), while 947 Temple patients reach the cohort's cap of 10, 568 of them within the same year of age (likely repeat sessions of one admission). Long follow-up with several EEGs is the smaller group: 823 Temple and 1,093 Harvard patients have at least 3 EEGs spanning 4 years or more, and 1,136 and 2,396 have at least 2 EEGs spanning 4 years or more. This is the material for a longitudinal model of brain-age change; the check below uses only the test patients.
- **Temple's test split has few repeat patients** (7 % against 38 % in training), because it is TUAB's evaluation split; only 14 of its patients have recordings of different ages, too few for Table 51.
- **The models follow ageing within a person.** For the 615 Harvard test patients recorded at different ages (mean 3.9 years apart) the P4F ensemble's prediction rises by 0.80 years per year, about its cross-sectional slope (0.83 on Harvard, Table 32); the P4 ensemble's by 0.78 and E2L's by 0.67. Dortmund, where 208 people were recorded about 5 years apart, gives 0.80 (Section 6.5). With intervals of 1 to 2 years (TDBRAIN, SRM) the change is within the noise of single sessions (Figure 25(e), (f)).
- **A data-quality flag in Temple:** for 144 patients with repeat recordings the age span differs by more than 2 years from the span of their recording years, and 19 appear with two sexes, which points to header errors or reused subject codes. They are 0.5 % of the Temple recordings and stay in the cohort.

**Repeat EEGs in the test cohorts.** Figure 26 counts the EEGs per person in the six test cohorts as they are scored (adults; a session is the unit where a session has several files: TDBRAIN's eyes-closed and eyes-open files, Dortmund's four runs). LEMON has one EEG per person. The two hospital test sets have repeat recordings like their training data: 18 of the 249 Temple test patients (at most 4 recordings) and 1,010 of the 5,827 Harvard test patients (708 with two, 302 with three to twelve), typically 1 year apart, in Harvard up to 7 years for 90 % of them (Harvard patients counted by the cross-site patient identifier, which joins a patient's site-specific subject codes: 5,827 patients against the 5,884 codes of Table 8). Among the volunteer cohorts, Dortmund has the long follow-up (208 of 608 people, a second session 4 to 8 years later, median 5), SRM a short one (42 of 110, 2 to 13 months), and TDBRAIN a few repeat sessions of patients (47 of 1,062, median 1.1 years). Every unit is scored and counted on its own in the accuracy tables, and the 95 % intervals resample people, not units, so a person's repeat EEGs do not narrow them; those recorded at different ages are the people of the within-person check in Table 51.

![**Figure 26.** EEGs per person in the test cohorts, as scored (adults). (a) Share of people with 1, 2, or 3 or more EEGs; in the labels the unit and the number of people in each group (groups of 1 to 4 people shown as <5, data use agreements). (b) Time between a person's first and last EEG, people with at least 2: box = interquartile range, line = median, whiskers = 10th and 90th percentiles, from the age difference (whole years in Temple, Harvard and Dortmund; to the month or day in SRM and TDBRAIN). `scripts/repeat_recordings_analysis.py`; counts in `docs/data/external_eval/tech_report/repeat_recordings_test_cohorts.csv`.](fig_test_repeat.png)

### 9.8. Published results in detail

**Table 52.** Published EEG brain-age results on the test cohorts, and ours. "within" = trained and tested on the cohort with cross-validation; "zero-shot" = trained elsewhere and applied unchanged. MAE in years, as predicted (no age-bias correction). Ours: adults, units as in Table 3; the P4F ensemble is the report's model (Section 2.3), the P4 ensemble its predecessor without the window features. The P4F + REVE ensemble of Section 5.5 is not listed: its REVE encoder saw Temple, TDBRAIN and SRM without ages in its pre-training.

| cohort | study | method | protocol | MAE | $R^2$ |
|---|---|---|---|---|---|
| TUAB | Gemein et al. [[5](#ref-5)] | temporal convolutional network trained on normal recordings | within (train / eval) | 6.60 normal, 12.85 abnormal | not reported |
| TUAB | ours, P4 ensemble | Section 4 | in-domain, Temple test | 4.53 normal, 7.49 abnormal | 0.87, 0.67 |
| TUAB | ours, P4F ensemble | Sections 4, 4.4 | in-domain, Temple test | 4.38 normal, 7.64 abnormal | 0.88, 0.65 |
| TDBRAIN | Khayretdinova et al. [[6](#ref-6)] | deep convolutional network on raw EEG | within, ages 5–88 | 5.96 | 0.81 |
| TDBRAIN | Hu et al. [[7](#ref-7)] | oscillatory features, sparse group lasso | protocol not stated for TDBRAIN, ages 5–89 | 4.95 | not reported |
| TDBRAIN | Bomatter et al. [[8](#ref-8)] | wavelet covariances, Riemannian / ridge models | within, ages 5–89 | not reported | about 0.8 |
| TDBRAIN | Hajhassani et al. [[10](#ref-10)] | CNN-transformer with artifact removal, trained on Temple | zero-shot, healthy 20–90 | 8.36 | 0.59 |
| TDBRAIN | ours, P4 ensemble | Section 4 | zero-shot, adults 18–88 | 4.92 | 0.83 |
| TDBRAIN | ours, P4F ensemble | Sections 4, 4.4 | zero-shot, adults 18–88 | 4.68 | 0.85 |
| LEMON | Engemann et al. [[4](#ref-4)] | Deep4Net (best of the benchmark) | within | 7.75 | 0.69 |
| LEMON | Mellot et al. [[11](#ref-11)] | Riemannian model, without / with re-centring | trained on TUAB normals | not reported | 0.26 / 0.44 |
| LEMON | Hajhassani et al. [[10](#ref-10)] | as above | zero-shot | 9.91 | 0.63 |
| LEMON | ours, P4 ensemble | Section 4 | zero-shot | 4.67 | 0.90 |
| LEMON | ours, P4F ensemble | Sections 4, 4.4 | zero-shot | 4.77 | 0.91 |
| Dortmund | Hajhassani et al. [[10](#ref-10)] | shallow filter-bank network with signal-quality-guided artifact removal, trained on Temple | zero-shot, one prediction per person (runs averaged), median of 50 seeds | 7.69 | 0.59 |
| Dortmund | Azami and Zandbagleh [[51](#ref-51)] | hybrid deep network (CNN, bidirectional LSTM, attention) on periodic and aperiodic power spectra | within, 10-fold CV, eyes open + closed; conference abstract without a method description, not used as the reference | 2.24 | 0.91 |
| Dortmund | ours, P4 ensemble | Section 4 | zero-shot, sessions, 20–70 years | 4.53 | 0.85 |
| Dortmund | ours, P4F ensemble | Sections 4, 4.4 | zero-shot, sessions, 20–70 years | 4.42 | 0.85 |
| SRM | none found | | | | |
| SRM | ours, P4 ensemble | Section 4 | zero-shot | 4.84 | 0.79 |
| SRM | ours, P4F ensemble | Sections 4, 4.4 | zero-shot | 4.70 | 0.80 |

## References

<a id="ref-1"></a>[1] J. H. Cole, S. J. Ritchie, M. E. Bastin, M. C. Valdés Hernández, S. Muñoz Maniega, N. Royle, et al. [Brain age predicts mortality](https://pmc.ncbi.nlm.nih.gov/articles/PMC5984097/). Molecular Psychiatry 23(5):1385–1392, 2018. doi:[10.1038/mp.2017.62](https://doi.org/10.1038/mp.2017.62). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC5984097/).

<a id="ref-2"></a>[2] Tobias Kaufmann, Dennis van der Meer, Nhat Trung Doan, Emanuel Schwarz, Martina J. Lund, et al. [Common brain disorders are associated with heritable patterns of apparent aging of the brain](https://pmc.ncbi.nlm.nih.gov/articles/PMC6823048/). Nature Neuroscience 22(10):1617–1623, 2019. doi:[10.1038/s41593-019-0471-7](https://doi.org/10.1038/s41593-019-0471-7). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6823048/).

<a id="ref-3"></a>[3] Haoqi Sun, Luis Paixao, Jefferson T. Oliva, Balaji Goparaju, Diego Z. Carvalho, Kicky G. van Leeuwen, Oluwaseun Akeju, Robert J. Thomas, Sydney S. Cash, Matt T. Bianchi, M. Brandon Westover. [Brain age from the electroencephalogram of sleep](https://pmc.ncbi.nlm.nih.gov/articles/PMC6478501/). Neurobiology of Aging 74:112–120, 2019. doi:[10.1016/j.neurobiolaging.2018.10.016](https://doi.org/10.1016/j.neurobiolaging.2018.10.016). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6478501/).

<a id="ref-4"></a>[4] Denis A. Engemann, Apolline Mellot, Richard Höchenberger, Hubert Banville, David Sabbagh, Lukas Gemein, Tonio Ball, Alexandre Gramfort. [A reusable benchmark of brain-age prediction from M/EEG resting-state signals](https://doi.org/10.1016/j.neuroimage.2022.119521). NeuroImage 262:119521, 2022. doi:[10.1016/j.neuroimage.2022.119521](https://doi.org/10.1016/j.neuroimage.2022.119521). Full text: [doi.org](https://doi.org/10.1016/j.neuroimage.2022.119521).

<a id="ref-5"></a>[5] Lukas A. W. Gemein, Robin T. Schirrmeister, Joschka Boedecker, Tonio Ball. [Brain age revisited: Investigating the state vs. trait hypotheses of EEG-derived brain-age dynamics with deep learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC12301897/). Imaging Neuroscience 2, 2024. doi:[10.1162/imag_a_00210](https://doi.org/10.1162/imag_a_00210). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC12301897/).

<a id="ref-6"></a>[6] Mariam Khayretdinova, Alexey Shovkun, Vladislav Degtyarev, Andrey Kiryasov, Polina Pshonkovskaya, Ilya Zakharov. [Predicting age from resting-state scalp EEG signals with deep convolutional neural networks on TD-brain dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC9764861/). Frontiers in Aging Neuroscience 14:1019869, 2022. doi:[10.3389/fnagi.2022.1019869](https://doi.org/10.3389/fnagi.2022.1019869). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC9764861/).

<a id="ref-7"></a>[7] Shiang Hu, Xue Xiang, Xiaolong Huang, Yan Lu, Xulai Zhang, Dezhong Yao, Pedro A. Valdes-Sosa. [Lifespan brain age prediction based on multiple EEG oscillatory features and sparse group lasso](https://pmc.ncbi.nlm.nih.gov/articles/PMC12321796/). Frontiers in Aging Neuroscience 17:1559067, 2025. doi:[10.3389/fnagi.2025.1559067](https://doi.org/10.3389/fnagi.2025.1559067). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC12321796/).

<a id="ref-8"></a>[8] Philipp Bomatter, Joseph Paillard, Pilar Garces, Jörg Hipp, Denis-Alexander Engemann. [Machine learning of brain-specific biomarkers from EEG](https://pmc.ncbi.nlm.nih.gov/articles/PMC11347073/). EBioMedicine 106:105259, 2024. doi:[10.1016/j.ebiom.2024.105259](https://doi.org/10.1016/j.ebiom.2024.105259). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC11347073/).

<a id="ref-9"></a>[9] Thomas Tveitstøl, Mats Tveter, Christoffer Hatlestad-Hall, Hugo L. Hammer, Denis A. Engemann, Ira R. J. Hebold Haraldsen. [Assessing the Robustness of Deep Learning Based Brain Age Prediction Models Across Multiple EEG Datasets](https://www.biorxiv.org/content/10.1101/2025.05.20.655022). IEEE Transactions on Biomedical Engineering 73(7):2582–2601, 2026. doi:[10.1109/TBME.2025.3639477](https://doi.org/10.1109/TBME.2025.3639477). Full text: [biorxiv.org](https://www.biorxiv.org/content/10.1101/2025.05.20.655022).

<a id="ref-10"></a>[10] Davoud Hajhassani, Paul-Adrien Graignic, Bruno Aristimunha, Apolline Mellot, Tom Mariani, Clément Nober, Bruna J. Lopes, Léo Burgund, Lionel Kusch, Thomas Semah, Arnault H. Caillet. [Automated Artifact Removal in EEG Age Prediction: A systematic comparison](https://arxiv.org/abs/2609.31195). 2026. arXiv:2609.31195 (preprint). Full text: [arxiv.org](https://arxiv.org/abs/2609.31195).

<a id="ref-11"></a>[11] Apolline Mellot, Antoine Collas, Pedro L. C. Rodrigues, Denis Engemann, Alexandre Gramfort. [Harmonizing and aligning M/EEG datasets with covariance-based techniques to enhance predictive regression modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007539/). Imaging Neuroscience 1, 2023. doi:[10.1162/imag_a_00040](https://doi.org/10.1162/imag_a_00040). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007539/).

<a id="ref-12"></a>[12] Wei-Bang Jiang, Li-Ming Zhao, Bao-Liang Lu. [Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI](https://arxiv.org/abs/2405.18765). The Twelfth International Conference on Learning Representations (ICLR), 2024. arXiv:2405.18765. Full text: [arxiv.org](https://arxiv.org/abs/2405.18765).

<a id="ref-13"></a>[13] Zhiliang Peng, Li Dong, Hangbo Bao, Qixiang Ye, Furu Wei. [BEiT v2: Masked Image Modeling with Vector-Quantized Visual Tokenizers](https://arxiv.org/abs/2208.06366). 2022. arXiv:2208.06366. Full text: [arxiv.org](https://arxiv.org/abs/2208.06366).

<a id="ref-14"></a>[14] Jiquan Wang, Sha Zhao, Zhiling Luo, Yangxuan Zhou, Haiteng Jiang, Shijian Li, Tao Li, Gang Pan. [CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding](https://arxiv.org/abs/2412.07236). The Thirteenth International Conference on Learning Representations (ICLR), 2025. arXiv:2412.07236. Full text: [arxiv.org](https://arxiv.org/abs/2412.07236).

<a id="ref-15"></a>[15] Yassine El Ouahidi, Jonathan Lys, Philipp Thölke, Nicolas Farrugia, Bastien Pasdeloup, Vincent Gripon, Karim Jerbi, Giulia Lioi. [REVE: A Foundation Model for EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects](https://arxiv.org/abs/2510.21585). 2025. arXiv:2510.21585 (preprint). Full text: [arxiv.org](https://arxiv.org/abs/2510.21585).

<a id="ref-16"></a>[16] Konstantinos Barmpas, Na Lee, Yannis Panagakis, Dimitrios A. Adamos, Nikolaos Laskaris, Stefanos Zafeiriou. [Advancing Brainwave Modeling with a Codebook-Based Foundation Model](https://arxiv.org/abs/2505.16724). 2025. arXiv:2505.16724 (introduces LaBraM++). Full text: [arxiv.org](https://arxiv.org/abs/2505.16724).

<a id="ref-17"></a>[17] Ilya Loshchilov, Frank Hutter. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). International Conference on Learning Representations (ICLR), 2019. arXiv:1711.05101. Full text: [arxiv.org](https://arxiv.org/abs/1711.05101).

<a id="ref-18"></a>[18] Maximilian Ilse, Jakub M. Tomczak, Max Welling. [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712). Proceedings of the 35th International Conference on Machine Learning (ICML), 2018. arXiv:1802.04712. Full text: [arxiv.org](https://arxiv.org/abs/1802.04712).

<a id="ref-19"></a>[19] Balaji Lakshminarayanan, Alexander Pritzel, Charles Blundell. [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474). Advances in Neural Information Processing Systems (NIPS), 2017. arXiv:1612.01474. Full text: [arxiv.org](https://arxiv.org/abs/1612.01474).

<a id="ref-20"></a>[20] Iyad Obeid, Joseph Picone. [The Temple University Hospital EEG Data Corpus](https://pmc.ncbi.nlm.nih.gov/articles/PMC4865520/). Frontiers in Neuroscience 10:196, 2016. doi:[10.3389/fnins.2016.00196](https://doi.org/10.3389/fnins.2016.00196). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC4865520/).

<a id="ref-21"></a>[21] Chenxi Sun, Jin Jing, Niels Turley, Callison Alcott, et al., M. Brandon Westover. [Harvard Electroencephalography Database: A comprehensive clinical electroencephalographic resource from four Boston hospitals](https://pmc.ncbi.nlm.nih.gov/articles/PMC12455399/). Epilepsia 66(9):3411–3425, 2025. doi:[10.1111/epi.18487](https://doi.org/10.1111/epi.18487). Data set used: HEEDB version 4.1, Brain Data Science Platform (BDSP), credentialed access. Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC12455399/).

<a id="ref-22"></a>[22] Alexandre Gramfort, Martin Luessi, Eric Larson, Denis A. Engemann, Daniel Strohmeier, Christian Brodbeck, Roman Goj, Mainak Jas, Teon Brooks, Lauri Parkkonen, Matti H\"am\"al\"ainen. [MEG and EEG data analysis with MNE-Python](https://pmc.ncbi.nlm.nih.gov/articles/PMC3872725/). Frontiers in Neuroscience 7:267, 2013. doi:[10.3389/fnins.2013.00267](https://doi.org/10.3389/fnins.2013.00267). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC3872725/).

<a id="ref-23"></a>[23] Sabine Leske, Sarang S. Dalal. [Reducing power line noise in EEG and MEG data via spectrum interpolation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6456018/). NeuroImage 189:763–776, 2019. doi:[10.1016/j.neuroimage.2019.01.026](https://doi.org/10.1016/j.neuroimage.2019.01.026). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6456018/).

<a id="ref-24"></a>[24] Nicolas Langer, Erica J. Ho, Lindsay M. Alexander, Helen Y. Xu, Renee K. Jozanovic, Simon Henin, et al. [A resource for assessing information processing in the developing brain using EEG and eye tracking](https://pmc.ncbi.nlm.nih.gov/articles/PMC5387929/). Scientific Data 4:170040, 2017. doi:[10.1038/sdata.2017.40](https://doi.org/10.1038/sdata.2017.40). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC5387929/).

<a id="ref-25"></a>[25] Hassan Aqeel Khan, et al. [The NMT scalp EEG dataset](https://doi.org/10.5281/zenodo.21629135). Zenodo, 2022. doi:[10.5281/zenodo.21629135](https://doi.org/10.5281/zenodo.21629135). Full text: [doi.org](https://doi.org/10.5281/zenodo.21629135).

<a id="ref-26"></a>[26] Andreas Miltiadous, Katerina D. Tzimourta, Theodora Afrantou, et al., Alexandros T. Tzallas. [A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal dementia and healthy subjects from routine EEG](https://doi.org/10.3390/data8060095). Data 8(6):95, 2023. doi:[10.3390/data8060095](https://doi.org/10.3390/data8060095). Full text: [doi.org](https://doi.org/10.3390/data8060095).

<a id="ref-27"></a>[27] Arun Singh, Rachel Cole, Arturo Espinoza, Jim Cavanagh, Nandakumar Narayanan. [Rest eyes open](https://doi.org/10.18112/openneuro.ds004584.v1.0.0). OpenNeuro ds004584, version 1.0.0, 2023. doi:[10.18112/openneuro.ds004584.v1.0.0](https://doi.org/10.18112/openneuro.ds004584.v1.0.0). Full text: [doi.org](https://doi.org/10.18112/openneuro.ds004584.v1.0.0).

<a id="ref-28"></a>[28] Zoya Katzir, Daniel Vered, Inbal Maidan. [PD-EEG: resting-state and walking EEG in Parkinson's disease](https://doi.org/10.18112/openneuro.ds007526.v1.0.2). OpenNeuro ds007526, version 1.0.2, 2026. doi:[10.18112/openneuro.ds007526.v1.0.2](https://doi.org/10.18112/openneuro.ds007526.v1.0.2). Full text: [doi.org](https://doi.org/10.18112/openneuro.ds007526.v1.0.2).

<a id="ref-29"></a>[29] Hanneke van Dijk, Guido van Wingen, Damiaan Denys, Sebastian Olbrich, Rosalinde van Ruth, Martijn Arns. [The two decades brainclinics research archive for insights in neurophysiology (TDBRAIN) database](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198070/). Scientific Data 9(1):333, 2022. doi:[10.1038/s41597-022-01409-z](https://doi.org/10.1038/s41597-022-01409-z). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198070/).

<a id="ref-30"></a>[30] Anahit Babayan, Miray Erbey, Deniz Kumral, Janis D. Reinelt, Andrea M. F. Reiter, Josefin Röbbig, et al. [A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults](https://pmc.ncbi.nlm.nih.gov/articles/PMC6371893/). Scientific Data 6:180308, 2019. doi:[10.1038/sdata.2018.308](https://doi.org/10.1038/sdata.2018.308). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6371893/).

<a id="ref-31"></a>[31] Edmund Wascher, Daniel Schneider, Patrick D. Gajewski, Stephan Getzmann. [Resting-state EEG data before and after cognitive activity across the adult lifespan and a 5-year follow-up](https://doi.org/10.18112/openneuro.ds005385.v1.0.3). OpenNeuro ds005385, version 1.0.3, 2025. doi:[10.18112/openneuro.ds005385.v1.0.3](https://doi.org/10.18112/openneuro.ds005385.v1.0.3). Full text: [doi.org](https://doi.org/10.18112/openneuro.ds005385.v1.0.3).

<a id="ref-32"></a>[32] Patrick D. Gajewski, Stephan Getzmann, Peter Bröde, et al., Edmund Wascher. [Impact of biological and lifestyle factors on cognitive aging and work ability in the Dortmund Vital Study: protocol of an interdisciplinary, cross-sectional, and longitudinal study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8961345/). JMIR Research Protocols 11(3):e32352, 2022. doi:[10.2196/32352](https://doi.org/10.2196/32352). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC8961345/).

<a id="ref-33"></a>[33] Christoffer Hatlestad-Hall, Trine Waage Rygvold, Stein Andersson. [SRM resting-state EEG](https://doi.org/10.18112/openneuro.ds003775.v1.0.0). OpenNeuro ds003775, version 1.0.0, 2021. doi:[10.18112/openneuro.ds003775.v1.0.0](https://doi.org/10.18112/openneuro.ds003775.v1.0.0). Full text: [doi.org](https://doi.org/10.18112/openneuro.ds003775.v1.0.0).

<a id="ref-34"></a>[34] Peter J. Huber. [Robust Estimation of a Location Parameter](https://projecteuclid.org/euclid.aoms/1177703732). The Annals of Mathematical Statistics 35(1):73–101, 1964. doi:[10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732). Full text: [projecteuclid.org](https://projecteuclid.org/euclid.aoms/1177703732).

<a id="ref-35"></a>[35] Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz. [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412). 2017. arXiv:1710.09412. Full text: [arxiv.org](https://arxiv.org/abs/1710.09412).

<a id="ref-36"></a>[36] Wolfgang Klimesch. [EEG Alpha and Theta Oscillations Reflect Cognitive and Memory Performance: A Review and Analysis](https://doi.org/10.1016/S0165-0173(98)00056-3). Brain Research Reviews 29(2--3):169–195, 1999. doi:[10.1016/S0165-0173(98)00056-3](https://doi.org/10.1016/S0165-0173(98)00056-3). Full text: [doi.org](https://doi.org/10.1016/S0165-0173(98)00056-3).

<a id="ref-37"></a>[37] Bradley Voytek, Mark A. Kramer, John Case, Kyle Q. Lepage, Zechari R. Tempesta, Robert T. Knight, Adam Gazzaley. [Age-Related Changes in 1/f Neural Electrophysiological Noise](https://pmc.ncbi.nlm.nih.gov/articles/PMC4579381/). The Journal of Neuroscience 35(38):13257–13265, 2015. doi:[10.1523/JNEUROSCI.2332-14.2015](https://doi.org/10.1523/JNEUROSCI.2332-14.2015). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC4579381/).

<a id="ref-38"></a>[38] Alexandre Barachant, Stéphane Bonnet, Marco Congedo, Christian Jutten. [Multiclass Brain-Computer Interface Classification by Riemannian Geometry](https://doi.org/10.1109/TBME.2011.2172210). IEEE Transactions on Biomedical Engineering 59(4):920–928, 2012. doi:[10.1109/TBME.2011.2172210](https://doi.org/10.1109/TBME.2011.2172210). Full text: [doi.org](https://doi.org/10.1109/TBME.2011.2172210).

<a id="ref-39"></a>[39] David Sabbagh, Pierre Ablin, Gaël Varoquaux, Alexandre Gramfort, Denis A. Engemann. [Predictive Regression Modeling with MEG/EEG: From Source Power to Signals and Cognitive States](https://doi.org/10.1016/j.neuroimage.2020.116893). NeuroImage 222:116893, 2020. doi:[10.1016/j.neuroimage.2020.116893](https://doi.org/10.1016/j.neuroimage.2020.116893). Full text: [doi.org](https://doi.org/10.1016/j.neuroimage.2020.116893).

<a id="ref-40"></a>[40] Peter D. Welch. [The Use of Fast Fourier Transform for the Estimation of Power Spectra: A Method Based on Time Averaging Over Short, Modified Periodograms](https://doi.org/10.1109/TAU.1967.1161901). IEEE Transactions on Audio and Electroacoustics 15(2):70–73, 1967. doi:[10.1109/TAU.1967.1161901](https://doi.org/10.1109/TAU.1967.1161901). Full text: [doi.org](https://doi.org/10.1109/TAU.1967.1161901).

<a id="ref-41"></a>[41] Bo Hjorth. [EEG Analysis Based on Time Domain Properties](https://doi.org/10.1016/0013-4694(70)90143-4). Electroencephalography and Clinical Neurophysiology 29(3):306–310, 1970. doi:[10.1016/0013-4694(70)90143-4](https://doi.org/10.1016/0013-4694(70)90143-4). Full text: [doi.org](https://doi.org/10.1016/0013-4694(70)90143-4).

<a id="ref-42"></a>[42] Guido Nolte, Ou Bai, Lewis Wheaton, Zoltan Mari, Sherry Vorbach, Mark Hallett. [Identifying True Brain Interaction from EEG Data Using the Imaginary Part of Coherency](https://doi.org/10.1016/j.clinph.2004.04.029). Clinical Neurophysiology 115(10):2292–2307, 2004. doi:[10.1016/j.clinph.2004.04.029](https://doi.org/10.1016/j.clinph.2004.04.029). Full text: [doi.org](https://doi.org/10.1016/j.clinph.2004.04.029).

<a id="ref-43"></a>[43] Yonatan Geifman, Ran El-Yaniv. [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500). 2017. arXiv:1705.08500. Full text: [arxiv.org](https://arxiv.org/abs/1705.08500).

<a id="ref-44"></a>[44] Stephen M. Smith, Diego Vidaurre, Fidel Alfaro-Almagro, Thomas E. Nichols, Karla L. Miller. [Estimation of brain age delta from brain imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC6711452/). NeuroImage 200:528–539, 2019. doi:[10.1016/j.neuroimage.2019.06.017](https://doi.org/10.1016/j.neuroimage.2019.06.017). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6711452/).

<a id="ref-45"></a>[45] Iman Beheshti, Scott Nugent, Olivier Potvin, Simon Duchesne. [Bias-adjustment in neuroimaging-based brain age frameworks: A robust scheme](https://pmc.ncbi.nlm.nih.gov/articles/PMC6861562/). NeuroImage: Clinical 24:102063, 2019. doi:[10.1016/j.nicl.2019.102063](https://doi.org/10.1016/j.nicl.2019.102063). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6861562/).

<a id="ref-46"></a>[46] Ann-Marie G. de Lange, James H. Cole. [Commentary: Correction procedures in brain-age prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC7049655/). NeuroImage: Clinical 26:102229, 2020. doi:[10.1016/j.nicl.2020.102229](https://doi.org/10.1016/j.nicl.2020.102229). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC7049655/).

<a id="ref-47"></a>[47] Yoav Benjamini, Yosef Hochberg. [Controlling the false discovery rate: a practical and powerful approach to multiple testing](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). Journal of the Royal Statistical Society: Series B 57(1):289–300, 1995. doi:[10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). Full text: [doi.org](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).

<a id="ref-48"></a>[48] Joseph Paillard, Jörg F. Hipp, Denis A. Engemann. [GREEN: A lightweight architecture using learnable wavelets and Riemannian geometry for biomarker exploration with EEG signals](https://doi.org/10.1016/j.patter.2025.101182). Patterns 6(3):101182, 2025. doi:[10.1016/j.patter.2025.101182](https://doi.org/10.1016/j.patter.2025.101182). Full text: [doi.org](https://doi.org/10.1016/j.patter.2025.101182).

<a id="ref-49"></a>[49] Christoph M. Michel, Thomas Koenig. [EEG microstates as a tool for studying the temporal dynamics of whole-brain neuronal networks: A review](https://doi.org/10.1016/j.neuroimage.2017.11.062). NeuroImage 180:577–593, 2018. doi:[10.1016/j.neuroimage.2017.11.062](https://doi.org/10.1016/j.neuroimage.2017.11.062). Full text: [doi.org](https://doi.org/10.1016/j.neuroimage.2017.11.062).

<a id="ref-50"></a>[50] Joerg F. Hipp, David J. Hawellek, Maurizio Corbetta, Markus Siegel, Andreas K. Engel. [Large-scale cortical correlation structure of spontaneous oscillatory activity](https://doi.org/10.1038/nn.3101). Nature Neuroscience 15(6):884–890, 2012. doi:[10.1038/nn.3101](https://doi.org/10.1038/nn.3101). Full text: [doi.org](https://doi.org/10.1038/nn.3101).

<a id="ref-51"></a>[51] Hamed Azami, Ahmad Zandbagleh. [Age Prediction with Resting-State EEG: An Explainable Hybrid Deep Learning Framework Using Periodic and Aperiodic Features Across Eyes-Open and Eyes-Closed Conditions](https://pmc.ncbi.nlm.nih.gov/articles/PMC12782802/pdf/ALZ-21-e106423.pdf). Alzheimer's & Dementia 21:e106423, 2025. doi:[10.1002/alz70856_106423](https://doi.org/10.1002/alz70856_106423). Conference abstract (supplement) on the Dortmund Vital Study; only the abstract was read. Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC12782802/pdf/ALZ-21-e106423.pdf).

<a id="ref-52"></a>[52] Taha Bikki, Hong Zeng. [Cross-Dataset Generalization of Compact Deep Learning Models for EEG-Based Brain-Age Prediction](https://doi.org/10.1145/3816325.3843614). Proceedings of the 2026 2nd International Conference on Big Data and Intelligent Medicine, pp. 108–115, 2026. doi:[10.1145/3816325.3843614](https://doi.org/10.1145/3816325.3843614). only the abstract was read. Full text: [doi.org](https://doi.org/10.1145/3816325.3843614).

<a id="ref-53"></a>[53] Laura K. M. Han, Richard Dinga, Tim Hahn, Christopher R. K. Ching, Lisa T. Eyler, Lyubomir Aftanas, et al. [Brain aging in major depressive disorder: results from the ENIGMA major depressive disorder working group](https://pmc.ncbi.nlm.nih.gov/articles/PMC8589647/). Molecular Psychiatry 26(9):5124–5139, 2021. doi:[10.1038/s41380-020-0754-0](https://doi.org/10.1038/s41380-020-0754-0). Full text: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC8589647/).
