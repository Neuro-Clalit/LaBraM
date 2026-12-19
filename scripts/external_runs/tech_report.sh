#!/usr/bin/env bash
# Technical report (docs/tech_report/): the result tables and figures over the six report cohorts,
# then LaTeX + Markdown + PDF from the one source. Needs the predictions and saved windows written by
# tdbrain.sh, dortmund.sh, open_cohorts.sh and mil_runs/eval_feature_folds.sh.
#
# Report cohorts: Temple and Harvard (held-out test split of tuh_heedb_v1, first 5 minutes), and the
# zero-shot cohorts TDBRAIN, LEMON, Dortmund and SRM (every window). The report's model is the P4F
# ensemble (five P4F_LN_L1 fold models); REVE appears only in the comparison of foundation models.
# Left out of the report (onboard-eeg-dataset skill, "Which cohorts may appear in a final report"):
# CHBP (the user's decision of 19 Dec 2026), MIPDB adults (31, too few), NMT (band-limited release),
# AHEPA / Iowa / Tel Aviv PD (controls offset; contrasts only, from their gap_by_group.csv), HBN
# (paediatric study).
#
#   step p4f      : merge the P4F fold scores into *_p4fmodels.json and *_p4f window folders
#   step tables   : cohort table, rejection scores, bias corrections, window confidence, pathology,
#                   TDBRAIN and Dortmund analyses -> CSVs in docs/data/external_eval/tech_report/,
#                   figures next to the report
#   step protocol : fixed evaluation window and validation-fixed rejection thresholds
#   step models   : the development models per cohort and age group (E2L, L1, W4, P3, P4, P4F)
#   step ablation : configuration ablations of P4F on fold 0 (feature sets, layer norm, from scratch,
#                   frozen encoder): per-set differences, training curves, attention statistics
#   step final    : the final models (P4 and P4F ensembles; REVE and P4F + REVE for the encoder
#                   comparison): Tables 2, 3, 22, 23, 27, 34, 35 (paste tables.md into the source), the
#                   feature figures, MAE bars with the published results, predicted against true age and
#                   the comparison with published work; needs step models (model_table.csv)
#   step build    : LaTeX + Markdown + PDF (scripts/build_tech_report.py)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-/opt/pytorch/bin/python}
OUT=/data/runs/heedb/external_eval; E=/data/datasets/EEG-public; C=/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1
R=/data/runs/heedb/mil_phased_cv; T=docs/tech_report; D=docs/data/external_eval/tech_report
step=${1:-all}
mkdir -p $D

# The report's model is the P4F ensemble (P4F_LN_L1, five fold models); its predecessors E2L and the P4 ensemble
# are scored next to it. Step p4f merges the P4F fold scores (scripts/mil_runs/eval_feature_folds.sh) into the
# *_p4fmodels.json files and *_p4f window folders used below; the original *_models.json files stay as they are.
F=/data/runs/heedb/feature_candidates/runs
P4F_RUNS=($F/P4F_LN_L1 $F/P4F_LN_L1_f1 $F/P4F_LN_L1_f2 $F/P4F_LN_L1_f3 $F/P4F_LN_L1_f4)
if [[ $step == p4f || $step == all ]]; then
  for spec in own:own_5min_models.json:own_5min_models tdbrain:tdbrain_all_models.json:tdbrain_all \
              lemon:lemon_all_models.json:lemon_all_models dortmund:dortmund_all_models.json:dortmund_all \
              srm:srm_all_models.json:srm_all; do
    IFS=: read key js wd <<< "$spec"
    $PY scripts/ensemble_predictions.py --eval $OUT/$js $(for r in "${P4F_RUNS[@]}"; do echo $r/eval/$key.json; done) \
      --ensemble "P4Fens=P4F_LN_L1*" --out $OUT/${js%_models.json}_p4fmodels.json
    mkdir -p $OUT/windows/${wd}_p4f
    ln -sfn $OUT/windows/$wd/*.parquet $OUT/windows/${wd}_p4f/
    for r in "${P4F_RUNS[@]}"; do ln -sfn $r/eval/windows/$key/$(basename $r)_test.parquet $OUT/windows/${wd}_p4f/; done
  done
fi

# validation windows of the fold models (each on its own validation fold, at its best epoch): the
# learned rejection score and the bias corrections are fitted on these only
V3=$(for k in 0 1 2 3; do printf "%s," $R/P3_L1/fold_$k/cv/fold_$k/analysis/val_bag_weights_epoch16.parquet; done | sed 's/,$//')
V4=$R/P4_L1/fold_1/cv/fold_1/analysis/val_bag_weights_epoch13.parquet,$R/P4_L1/fold_2/cv/fold_2/analysis/val_bag_weights_epoch15.parquet,$R/P4_L1/fold_4/cv/fold_4/analysis/val_bag_weights_epoch15.parquet
V4F=$F/P4F_LN_L1/analysis/val_bag_weights_epoch15.parquet$(for k in 1 2 3 4; do printf ",%s" $F/P4F_LN_L1_f$k/analysis/val_bag_weights_epoch16.parquet; done)
SETS=(--set temple:$C:$OUT/own_5min_p4fmodels.json:$OUT/windows/own_5min_models_p4f:temple
      --set harvard:$C:$OUT/own_5min_p4fmodels.json:$OUT/windows/own_5min_models_p4f:harvard
      --set tdbrain:$E/TDBRAIN/cohorts/tdbrain_v1:$OUT/tdbrain_all_p4fmodels.json:$OUT/windows/tdbrain_all_p4f
      --set lemon:$E/LEMON/cohorts/lemon_v1:$OUT/lemon_all_p4fmodels.json:$OUT/windows/lemon_all_models_p4f
      --set dortmund:$E/DORTMUND/cohorts/dortmund_v1:$OUT/dortmund_all_p4fmodels.json:$OUT/windows/dortmund_all_p4f
      --set srm:$E/SRM/cohorts/srm_v1:$OUT/srm_all_p4fmodels.json:$OUT/windows/srm_all_p4f)
VALW=(--val-windows P4Fens=$V4F --val-windows P4ens=$V4)

if [[ $step == tables || $step == all ]]; then
  # Tables 25 and 42-47: all / healthy / pathological, without and with the three rejection scores
  $PY scripts/external_cohort_table.py "${SETS[@]}" "${VALW[@]}" --models E2L P4ens P4Fens --out $D/external_cohort_table.csv
  # Table 28, Figure 17
  $PY scripts/rejection_scores.py "${SETS[@]}" "${VALW[@]}" --models P4Fens --fit-on temple harvard \
    --out $D/rejection_scores.csv --figure $T/fig_rejection_curves.png
  # Tables 32 and 38-40, Figure 23
  $PY scripts/bias_correction_cohorts.py "${SETS[@]}" --models E2L P4ens P4Fens \
    --val E2L=$OUT/own_all_val_E2L.json "${VALW[@]}" \
    --val-meta $C/age_metadata.json --out $D/bias_correction.csv --by-group $D/bias_correction_by_group.csv --fig-dir $T
  rm -f $T/pred_vs_age_models.png                                   # the report shows the final models (step final)
  # Figures 18 and 19
  $PY scripts/window_confidence_figures.py "${SETS[@]}" --model P4Fens --out $D/window_confidence.csv --fig-dir $T
  rm -f $T/recording_error_vs_confidence.png                        # not used in the report
  # Tables 30 and 31, Figure 22: window trimming by attention weight, thresholds = validation quantiles of the
  # relative weight
  $PY scripts/window_trimming.py "${SETS[@]}" --model P4Fens --val-windows $V4F --val-cohort $C --out-dir $D \
    --figure $T/fig_window_trimming.png --example lemon:sub-032490_lemon-rs
  # Figure 6: the preprocessing step by step on one Dortmund recording (CC0); Figure 2: our pipeline (Figure 1 =
  # the original LaBraM figure); Figure 8: attention pooling on one LEMON recording; Figures 20 and 21: attention
  # on the EEG and over whole recordings (open licence; scored after the 60 s trims, so slot i is window i + 6 of
  # the file), P4F fold models; Figures 10-12: the cross-validation curves
  $PY scripts/tech_report_figures.py --out-dir $T --windows $OUT/windows/lemon_all_models_p4f \
    --model-glob 'P4F_LN_L1*_test.parquet' --model-name 'P4F ensemble' \
    --preproc-edf $E/DORTMUND/raw/ds005385/sub-001/ses-1/eeg/sub-001_ses-1_task-EyesClosed_acq-pre_eeg.edf \
    --cohort $E/LEMON/cohorts/lemon_v1 --recording sub-032490_lemon-rs --trim-windows 6 \
    --cv-curves docs/data/mil_phased_cv/cv_curves.csv \
    --eeg-cases "sub-032465_lemon-rs=good prediction" "sub-032446_lemon-rs=weak prediction, too old" \
    --heatmap-cases "sub-032465_lemon-rs=good prediction" "sub-032446_lemon-rs=weak prediction, too old" \
                    "sub-032303_lemon-rs=weak prediction, too young"
  # Section 6.1: brain age per pathology group, out-of-fold predictions of the five P4F fold models (Table 26,
  # Figure 15) and the test split
  $PY scripts/pathology_brain_age.py --cohort $C --test-eval $OUT/own_5min_p4fmodels.json --models E2L P4ens P4Fens \
    --oof P4F=$V4F --out $D/pathology_brain_age.csv --figure $T/fig_pathology_gap.png \
    --figure-panels oof:P4F:temple oof:P4F:harvard
  # Section 6.1: TDBRAIN indication gaps; Section 6.5: Dortmund follow-up and state (Table 37, Figure 24)
  mkdir -p $D/tdbrain $D/dortmund
  $PY scripts/tdbrain_brain_age.py --eval $OUT/tdbrain_all_p4fmodels.json --cohort $E/TDBRAIN/cohorts/tdbrain_v1 \
    --models E2L P4ens P4Fens --val E2L=$OUT/own_all_val_E2L.json --windows $OUT/windows/tdbrain_all_p4f --reject 0.2 \
    --val-meta $C/age_metadata.json --out-dir $D/tdbrain
  $PY scripts/dortmund_brain_age.py --eval $OUT/dortmund_all_p4fmodels.json --cohort $E/DORTMUND/cohorts/dortmund_v1 \
    --windows $OUT/windows/dortmund_all_p4f --models E2L P4ens P4Fens --out-dir $D/dortmund --fig-dir $T
  rm -f $T/dortmund_pred_vs_age.png                                 # not used in the report (Figure 5 shows it)
fi

if [[ $step == protocol || $step == all ]]; then
  # in-domain every-window predictions exist for E2L only (own_all_w); the ensembles were saved for 5 minutes
  EVERY=(--set temple_every:$C:$OUT/own_all_w.json:$OUT/windows/own_all_w:temple
         --set harvard_every:$C:$OUT/own_all_w.json:$OUT/windows/own_all_w:harvard)
  # Sections 5.6 and 6.2 (Tables 24 and 29): every cohort on the first 5 minutes and on every window (exact re-pooling of the saved
  # windows), and rejection with thresholds fixed on validation instead of the cohort's own quantile
  $PY scripts/report_protocol.py "${SETS[@]}" "${EVERY[@]}" --models E2L P4ens P4Fens "${VALW[@]}" --out-dir $D
fi

if [[ $step == models || $step == all ]]; then
  # Table 16 (+ two-step attention models L1 / W4) and Tables 17 and 33 (age groups, corrections, rejection).
  # L1 / W4: two-step ABMIL from E2L (docs/mil_stage1_results.md); in-domain first 5 minutes (own_5min_w),
  # external every window; TDBRAIN / Dortmund / SRM scored for this table into *_all_l1w4.json.
  RUNS2=(--run W4=/data/runs/heedb/mil_sagemaker/artifacts/w4/finetune --run L1=/data/runs/heedb/mil_local/L1_abmil_20261109_022309_458)
  for c in tdbrain:TDBRAIN/cohorts/tdbrain_v1 dortmund:DORTMUND/cohorts/dortmund_v1 srm:SRM/cohorts/srm_v1; do
    [[ -f $OUT/${c%%:*}_all_l1w4.json ]] || $PY scripts/eval_age_by_cohort.py --data-path $E/${c#*:} --splits test \
      --pred-stats 53.52 19.29 --stage-dir none --eval-minutes 0 --trim-start-sec 0 --trim-end-sec 0 "${RUNS2[@]}" \
      --out $OUT/${c%%:*}_all_l1w4.json > $OUT/${c%%:*}_all_l1w4.log 2>&1
  done
  MSETS=(--set temple:$C:$OUT/own_5min_w.json,$OUT/own_5min_p4fmodels.json:$OUT/windows/own_5min_models_p4f:temple
         --set harvard:$C:$OUT/own_5min_w.json,$OUT/own_5min_p4fmodels.json:$OUT/windows/own_5min_models_p4f:harvard
         --set tdbrain:$E/TDBRAIN/cohorts/tdbrain_v1:$OUT/tdbrain_all_l1w4.json,$OUT/tdbrain_all_p4fmodels.json:$OUT/windows/tdbrain_all_p4f
         --set lemon:$E/LEMON/cohorts/lemon_v1:$OUT/lemon_all.json,$OUT/lemon_all_p4fmodels.json:$OUT/windows/lemon_all_models_p4f
         --set dortmund:$E/DORTMUND/cohorts/dortmund_v1:$OUT/dortmund_all_l1w4.json,$OUT/dortmund_all_p4fmodels.json:$OUT/windows/dortmund_all_p4f
         --set srm:$E/SRM/cohorts/srm_v1:$OUT/srm_all_l1w4.json,$OUT/srm_all_p4fmodels.json:$OUT/windows/srm_all_p4f)
  TSETS=(); for s in "${MSETS[@]}"; do [[ $s == --set ]] && TSETS+=(--set) || TSETS+=("$(echo "$s" | awk -F: '{print $1":"$2":"$3 ($5 ? ":"$5 : "")}')"); done
  # Table 49: every configuration field on which the models differ (run_config.yaml of each run)
  $PY scripts/report_config_table.py --run E2L=/data/runs/heedb/e2l/finetune_20261104_215141_883 \
    --run L1=/data/runs/heedb/mil_local/L1_abmil_20261109_022309_458 --run W4=/data/runs/heedb/mil_sagemaker/artifacts/w4/finetune \
    --run P3=$R/P3_L1/fold_0/cv/fold_0 --run P4=$R/P4_L1/fold_0/cv/fold_0 --run P4F=$F/P4F_LN_L1 \
    --out $D/config_comparison.csv
  $PY scripts/report_model_table.py "${TSETS[@]}" --models E2L L1 W4 P3ens P4ens P4Fens --out $D/model_table.csv
  $PY scripts/report_age_groups.py "${MSETS[@]}" --models E2L L1 W4 P3ens P4ens P4Fens \
    --val E2L=$OUT/own_all_val_E2L.json --val L1=$OUT/own_all_val_L1.json --val W4=$OUT/own_all_val_W4.json \
    "${VALW[@]}" --val-windows P3ens=$V3 --val-meta $C/age_metadata.json --out $D/age_groups.csv
fi

if [[ $step == ablation || $step == all ]]; then
  # Section 5.4: configuration ablations of P4F_LN_L1 on fold 0 (Tables 18-20, Figure 14). P4 fold 0 is read from
  # the report's scores of the P4 fold models through a folder in the layout of the other runs.
  A=/data/runs/heedb/p4f_ablation; V=$A/P4_L1_f0_view
  mkdir -p $V/eval/windows/own
  for key in own tdbrain lemon dortmund srm; do
    src=$OUT/own_5min_models.json; [[ $key == own ]] || src=$OUT/${key}_all_p34.json
    $PY -c "import json,sys; d=json.load(open('$src')); json.dump({'P4_L1_f0': d['P4_L1_f0']}, open('$V/eval/$key.json','w'))"
  done
  ln -sfn $OUT/windows/own_5min_models/P4_L1_f0_test.parquet $V/eval/windows/own/
  ln -sfn $R/P4_L1/fold_0/cv/fold_0/log.txt $V/log.txt
  $PY scripts/p4f_ablation_report.py --ref P4F_LN --run P4=$V --run P4F_LN=$F/P4F_LN_L1 --run P4F_noLN=$F/P4F_L1 \
    --run REC=$F/P4F_REC_L1 --run GREEN=$F/P4F_GREEN_L1 --run MS=$F/P4F_MS_L1 --run AEC=$F/P4F_AEC_L1 \
    --run CPLX=$F/P4F_CPLX_L1 --run SLOW=$F/P4F_SLOW_L1 --run ALL=$F/P4F_ALL_L1 \
    --run SCR=$A/P4F_LN_SCR_L1 --run FRZ=$A/P4F_LN_FRZ_L1 --curves P4 P4F_noLN P4F_LN SCR FRZ \
    --out $D/p4f_ablation --figure $T/fig_p4f_ablation_curves.png
  # Table 19: the further feature sets against the configuration they were added to (P4F without the layer norm)
  $PY scripts/p4f_ablation_report.py --ref P4F_noLN --run P4F_noLN=$F/P4F_L1 --run GREEN=$F/P4F_GREEN_L1 \
    --run MS=$F/P4F_MS_L1 --run AEC=$F/P4F_AEC_L1 --run CPLX=$F/P4F_CPLX_L1 --run SLOW=$F/P4F_SLOW_L1 \
    --run ALL=$F/P4F_ALL_L1 --out $A/vs_noLN
  cp $A/vs_noLN/sets.csv $D/p4f_ablation/sets_vs_noLN.csv
fi

if [[ $step == final || $step == all ]]; then
  # Tables 2, 3, 22, 23, 27, 34, 35 and their CSVs (main.csv, binned.csv, ...): the P4 and P4F ensembles, and REVE and
  # P4F + REVE for the encoder comparison, in the report's protocol, from the saved predictions of
  # labram/eval/fm_compare.py (about 1 min)
  $PY scripts/tech_report_fm_tables.py --out $D/fm_encoders
  # Figures 3, 4 and 5 from those CSVs and the development models' table
  $PY scripts/tech_report_final_figures.py --tables $D/fm_encoders --model-table $D/model_table.csv --out-dir $T
  # Figures 9 and 13: the feature space on one Dortmund window (CC0), the features against age and the weight of
  # the trained projection per feature block in the five P4F fold models (GPU if there is one)
  F=/data/runs/heedb/feature_candidates/runs
  $PY scripts/tech_report_feature_figures.py --runs $F/P4F_LN_L1 $F/P4F_LN_L1_f1 $F/P4F_LN_L1_f2 $F/P4F_LN_L1_f3 $F/P4F_LN_L1_f4 \
    --cohort $E/DORTMUND/cohorts/dortmund_v1 --out-dir $T --numbers $D/window_features.csv
fi


if [[ $step == build || $step == all ]]; then
  $PY scripts/build_tech_report.py
fi
