#!/usr/bin/env bash
# Technical report (docs/tech_report/): the result tables and figures over the seven report cohorts,
# then LaTeX + Markdown + PDF from the one source. Needs the predictions and saved windows written by
# tdbrain.sh, dortmund.sh and open_cohorts.sh.
#
# Report cohorts: Temple and Harvard (held-out test split of tuh_heedb_v1, first 5 minutes), and the
# zero-shot cohorts TDBRAIN, LEMON, Dortmund, SRM and CHBP (every window). Left out of the report
# (onboard-eeg-dataset skill, "Which cohorts may appear in a final report"): MIPDB adults (31, too
# few), NMT (band-limited release), AHEPA / Iowa / Tel Aviv PD (controls offset; contrasts only, in
# Section 6.5 from their gap_by_group.csv), HBN (paediatric study).
#
#   step tables   : cohort table, rejection scores, bias corrections, window confidence -> CSVs in
#                   docs/data/external_eval/tech_report/, figures next to the report
#   step protocol : fixed evaluation window and validation-fixed rejection thresholds (Sections 5.5, 6.2)
#   step models   : the development models per cohort and age group (E2L, L1, W4, P3, P4)
#   step final    : the final models (P4F = P4 + window features, REVE, P4F + REVE): Tables 2, 4, 20, 21,
#                   25, 32, 33 (paste tables.md into the source), the feature figures (Figures 9, 13), MAE
#                   bars with the published results (Figure 4), predicted against true age (Figure 5) and
#                   the comparison with published work (Figure 3); needs step models (model_table.csv)
#   step band     : band-limited window models on every cohort (Table 37, Figure 25) and CHBP on the
#                   published benchmark's folds (Table 3)
#   step build    : LaTeX + Markdown + PDF (scripts/build_tech_report.py)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-/opt/pytorch/bin/python}
OUT=/data/runs/heedb/external_eval; E=/data/datasets/EEG-public; C=/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1
R=/data/runs/heedb/mil_phased_cv; T=docs/tech_report; D=docs/data/external_eval/tech_report
step=${1:-all}
mkdir -p $D

# validation windows of the fold models (each on its own validation fold, at its best epoch): the
# learned rejection score and the bias corrections are fitted on these only
V3=$(for k in 0 1 2 3; do printf "%s," $R/P3_L1/fold_$k/cv/fold_$k/analysis/val_bag_weights_epoch16.parquet; done | sed 's/,$//')
V4=$R/P4_L1/fold_1/cv/fold_1/analysis/val_bag_weights_epoch13.parquet,$R/P4_L1/fold_2/cv/fold_2/analysis/val_bag_weights_epoch15.parquet,$R/P4_L1/fold_4/cv/fold_4/analysis/val_bag_weights_epoch15.parquet
SETS=(--set temple:$C:$OUT/own_5min_models.json:$OUT/windows/own_5min_models:temple
      --set harvard:$C:$OUT/own_5min_models.json:$OUT/windows/own_5min_models:harvard
      --set tdbrain:$E/TDBRAIN/cohorts/tdbrain_v1:$OUT/tdbrain_all_models.json:$OUT/windows/tdbrain_all
      --set lemon:$E/LEMON/cohorts/lemon_v1:$OUT/lemon_all_models.json:$OUT/windows/lemon_all_models
      --set dortmund:$E/DORTMUND/cohorts/dortmund_v1:$OUT/dortmund_all_models.json:$OUT/windows/dortmund_all
      --set srm:$E/SRM/cohorts/srm_v1:$OUT/srm_all_models.json:$OUT/windows/srm_all
      --set chbp:$E/CHBP/cohorts/chbp_v1:$OUT/chbp_all_models.json:$OUT/windows/chbp_all_models)

if [[ $step == tables || $step == all ]]; then
  # Tables 23, 26 and 44-50: all / healthy / pathological, without and with the three rejection scores
  $PY scripts/external_cohort_table.py "${SETS[@]}" --val-windows P4ens=$V4 --val-windows P3ens=$V3 \
    --models E2L P3ens P4ens --out $D/external_cohort_table.csv
  # Table 26, Figure 16
  $PY scripts/rejection_scores.py "${SETS[@]}" --val-windows P4ens=$V4 --val-windows P3ens=$V3 \
    --models P4ens --fit-on temple harvard --out $D/rejection_scores.csv --figure $T/fig_rejection_curves.png
  # Tables 30 and 40-42, Figure 22
  $PY scripts/bias_correction_cohorts.py "${SETS[@]}" --models E2L P3ens P4ens \
    --val E2L=$OUT/own_all_val_E2L.json --val-windows P4ens=$V4 --val-windows P3ens=$V3 \
    --val-meta $C/age_metadata.json --out $D/bias_correction.csv --by-group $D/bias_correction_by_group.csv --fig-dir $T
  rm -f $T/pred_vs_age_models.png                                   # the report shows the final models (step final)
  # Figures 17 and 18
  $PY scripts/window_confidence_figures.py "${SETS[@]}" --model P4ens --out $D/window_confidence.csv --fig-dir $T
  rm -f $T/recording_error_vs_confidence.png                        # not used in the report
  # Section 6.2 (Tables 28 and 29, Figure 21): window trimming by attention weight, thresholds = validation
  # quantiles of the relative weight
  $PY scripts/window_trimming.py "${SETS[@]}" --val-windows $V4 --val-cohort $C --out-dir $D \
    --figure $T/fig_window_trimming.png --example lemon:sub-032490_lemon-rs
  $PY scripts/chbp_variant_bars.py --out $T/fig_chbp_fixes.png      # CHBP corrections (docs/chbp_domain_shift.md)
  # Figure 6: the preprocessing step by step on one Dortmund recording (CC0); Figures 1 and 2: the original
  # LaBraM figure and our pipeline; Figure 8: attention pooling on one LEMON recording; Figures 19 and 20:
  # attention on the EEG and over whole recordings (open licence; scored after the 60 s trims, so slot i is
  # window i + 6 of the file); Figures 10-12: the cross-validation curves
  $PY scripts/tech_report_figures.py --out-dir $T --windows $OUT/windows/lemon_all_models \
    --preproc-edf $E/DORTMUND/raw/ds005385/sub-001/ses-1/eeg/sub-001_ses-1_task-EyesClosed_acq-pre_eeg.edf \
    --cohort $E/LEMON/cohorts/lemon_v1 --recording sub-032490_lemon-rs --trim-windows 6 \
    --cv-curves docs/data/mil_phased_cv/cv_curves.csv \
    --eeg-cases "sub-032465_lemon-rs=good prediction" "sub-032446_lemon-rs=weak prediction, too old" \
    --heatmap-cases "sub-032465_lemon-rs=good prediction" "sub-032446_lemon-rs=weak prediction, too old" \
                    "sub-032303_lemon-rs=weak prediction, too young"
fi

if [[ $step == protocol || $step == all ]]; then
  # in-domain every-window predictions exist for E2L only (own_all_w); the ensembles were saved for 5 minutes
  EVERY=(--set temple_every:$C:$OUT/own_all_w.json:$OUT/windows/own_all_w:temple
         --set harvard_every:$C:$OUT/own_all_w.json:$OUT/windows/own_all_w:harvard)
  # Sections 5.5 and 6.2 (Tables 22 and 27): every cohort on the first 5 minutes and on every window (exact re-pooling of the saved
  # windows), and rejection with thresholds fixed on validation instead of the cohort's own quantile
  $PY scripts/report_protocol.py "${SETS[@]}" "${EVERY[@]}" --models E2L P3ens P4ens --val-windows P4ens=$V4 \
    --val-windows P3ens=$V3 --out-dir $D
fi

if [[ $step == models || $step == all ]]; then
  # Table 17 (+ two-step attention models L1 / W4) and Tables 18 and 31 (age groups, corrections, rejection).
  # L1 / W4: two-step ABMIL from E2L (docs/mil_stage1_results.md); in-domain first 5 minutes (own_5min_w),
  # external every window; TDBRAIN / Dortmund / SRM scored for this table into *_all_l1w4.json.
  RUNS2=(--run W4=/data/runs/heedb/mil_sagemaker/artifacts/w4/finetune --run L1=/data/runs/heedb/mil_local/L1_abmil_20261109_022309_458)
  for c in tdbrain:TDBRAIN/cohorts/tdbrain_v1 dortmund:DORTMUND/cohorts/dortmund_v1 srm:SRM/cohorts/srm_v1; do
    [[ -f $OUT/${c%%:*}_all_l1w4.json ]] || $PY scripts/eval_age_by_cohort.py --data-path $E/${c#*:} --splits test \
      --pred-stats 53.52 19.29 --stage-dir none --eval-minutes 0 --trim-start-sec 0 --trim-end-sec 0 "${RUNS2[@]}" \
      --out $OUT/${c%%:*}_all_l1w4.json > $OUT/${c%%:*}_all_l1w4.log 2>&1
  done
  MSETS=(--set temple:$C:$OUT/own_5min_w.json,$OUT/own_5min_models.json:$OUT/windows/own_5min_models:temple
         --set harvard:$C:$OUT/own_5min_w.json,$OUT/own_5min_models.json:$OUT/windows/own_5min_models:harvard
         --set tdbrain:$E/TDBRAIN/cohorts/tdbrain_v1:$OUT/tdbrain_all_l1w4.json,$OUT/tdbrain_all_models.json:$OUT/windows/tdbrain_all
         --set lemon:$E/LEMON/cohorts/lemon_v1:$OUT/lemon_all.json,$OUT/lemon_all_models.json:$OUT/windows/lemon_all_models
         --set dortmund:$E/DORTMUND/cohorts/dortmund_v1:$OUT/dortmund_all_l1w4.json,$OUT/dortmund_all_models.json:$OUT/windows/dortmund_all
         --set srm:$E/SRM/cohorts/srm_v1:$OUT/srm_all_l1w4.json,$OUT/srm_all_models.json:$OUT/windows/srm_all
         --set chbp:$E/CHBP/cohorts/chbp_v1:$OUT/chbp_all.json,$OUT/chbp_all_models.json:$OUT/windows/chbp_all_models)
  TSETS=(); for s in "${MSETS[@]}"; do [[ $s == --set ]] && TSETS+=(--set) || TSETS+=("$(echo "$s" | awk -F: '{print $1":"$2":"$3 ($5 ? ":"$5 : "")}')"); done
  # Table 52: every configuration field on which the models differ (run_config.yaml of each run)
  $PY scripts/report_config_table.py --run E2L=/data/runs/heedb/e2l/finetune_20261104_215141_883 \
    --run L1=/data/runs/heedb/mil_local/L1_abmil_20261109_022309_458 --run W4=/data/runs/heedb/mil_sagemaker/artifacts/w4/finetune \
    --run P3=$R/P3_L1/fold_0/cv/fold_0 --run P4=$R/P4_L1/fold_0/cv/fold_0 \
    --run robust=/data/runs/chbp_fix/e2l_robust_full_20261112_175034_869 --out $D/config_comparison.csv
  $PY scripts/report_model_table.py "${TSETS[@]}" --models E2L L1 W4 P3ens P4ens --out $D/model_table.csv
  $PY scripts/report_age_groups.py "${MSETS[@]}" --models E2L L1 W4 P3ens P4ens \
    --val E2L=$OUT/own_all_val_E2L.json --val L1=$OUT/own_all_val_L1.json --val W4=$OUT/own_all_val_W4.json \
    --val-windows P4ens=$V4 --val-windows P3ens=$V3 --val-meta $C/age_metadata.json --out $D/age_groups.csv
fi

if [[ $step == final || $step == all ]]; then
  # Tables 2, 4, 20, 21, 25, 32, 33 and their CSVs (main.csv, binned.csv, ...): the P4, P4F, REVE and P4F + REVE ensembles in the
  # report's protocol, from the saved predictions of labram/eval/fm_compare.py (about 1 min)
  $PY scripts/tech_report_fm_tables.py --out $D/fm_encoders
  # Figures 3, 4 and 5 from those CSVs and the development models' table
  $PY scripts/tech_report_final_figures.py --tables $D/fm_encoders --model-table $D/model_table.csv --out-dir $T
  # Figures 9 and 13: the feature space on one Dortmund window (CC0), the features against age and the weight of
  # the trained projection per feature block in the five P4F fold models (GPU if there is one)
  F=/data/runs/heedb/feature_candidates/runs
  $PY scripts/tech_report_feature_figures.py --runs $F/P4F_LN_L1 $F/P4F_LN_L1_f1 $F/P4F_LN_L1_f2 $F/P4F_LN_L1_f3 $F/P4F_LN_L1_f4 \
    --cohort $E/DORTMUND/cohorts/dortmund_v1 --out-dir $T --numbers $D/window_features.csv
fi

if [[ $step == band || $step == all ]]; then
  # Section 6.4: the band-limited and augmented window models on every report cohort (Table 37, Figure 25)
  scripts/external_runs/band_limited_models.sh all
  # Section 2.2: CHBP on the ten folds of the published benchmark, zero-shot and calibrated out of fold (Table 3);
  # the ensembles' CHBP predictions come from labram/eval/fm_compare.py
  $PY -c "import labram.eval.fm_compare as fc; x = fc.external(); \
fc.ensemble_json(x[x.cohort == 'chbp'], '$OUT/chbp_all_report_ensembles.json', [fc.P4ENS, fc.P4FENS, fc.REVEENS, fc.BOTHF])"
  $PY scripts/chbp_sota_table.py --meta $E/CHBP/cohorts/chbp_v1/age_metadata.json \
    --published-dir docs/data/external_eval/chbp/published_engemann2022 \
    --pred "P4F + REVE ensemble (best model)|zero-shot|$OUT/chbp_all_report_ensembles.json:Both" \
    --pred "P4F ensemble|zero-shot|$OUT/chbp_all_report_ensembles.json:P4Fens" \
    --pred "REVE ensemble|zero-shot|$OUT/chbp_all_report_ensembles.json:REVEens" \
    --pred "P4 ensemble|zero-shot|$OUT/chbp_all_report_ensembles.json:P4ens" \
    --pred "E2L|zero-shot|$OUT/chbp_all_e2l_family.json:E2L" \
    --pred "device-robust E2L|zero-shot|$OUT/chbp_all_e2l_family.json:E2LrobF" \
    --pred "P4F + REVE ensemble + recalibration|out-of-fold, 2 parameters fitted on the other 9 CHBP folds|$OUT/chbp_all_report_ensembles.json:Both|recal" \
    --pred "P4 ensemble + recalibration|out-of-fold, 2 parameters|$OUT/chbp_all_report_ensembles.json:P4ens|recal" \
    --pred "device-robust E2L + recalibration|out-of-fold, 2 parameters|$OUT/chbp_all_e2l_family.json:E2LrobF|recal" \
    --out $D/chbp_benchmark_folds.csv
fi

if [[ $step == build || $step == all ]]; then
  $PY scripts/build_tech_report.py
fi
