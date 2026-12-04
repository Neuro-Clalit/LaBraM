#!/usr/bin/env bash
# Technical report (docs/tech_report/): the result tables and figures over the seven report cohorts,
# then LaTeX + Markdown + PDF from the one source. Needs the predictions and saved windows written by
# tdbrain.sh, dortmund.sh and open_cohorts.sh.
#
# Report cohorts: Temple and Harvard (held-out test split of tuh_heedb_v1, first 5 minutes), and the
# zero-shot cohorts TDBRAIN, LEMON, Dortmund, SRM and CHBP (every window). Left out of the report
# (onboard-eeg-dataset skill, "Which cohorts may appear in a final report"): MIPDB adults (31, too
# few), NMT (band-limited release), AHEPA / Iowa / Tel Aviv PD (controls offset; contrasts only, in
# Section 6.6 from their gap_by_group.csv), HBN (paediatric study).
#
#   step tables   : cohort table, rejection scores, bias corrections, window confidence -> CSVs in
#                   docs/data/external_eval/tech_report/, figures next to the report
#   step protocol : fixed evaluation window and validation-fixed rejection thresholds (Section 10.4)
#   step fm       : Section 6.8 and Table 39 (REVE / CBraMod, the P4 + REVE ensemble), Figure 13's P4 + REVE
#                   bars; needs the REVE windows of fm_external.sh score (WINDOWS=, see scripts/tech_report_fm_tables.py)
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
  # Tables 5, 6, 18-24: all / healthy / pathological, without and with the three rejection scores
  $PY scripts/external_cohort_table.py "${SETS[@]}" --val-windows P4ens=$V4 --val-windows P3ens=$V3 \
    --models E2L P3ens P4ens --out $D/external_cohort_table.csv
  $PY scripts/external_cohort_bars.py --table $D/external_cohort_table.csv $(ls $D/fm_encoders/cohort_table.csv 2>/dev/null) \
    --reject-score --out $T/fig_cohort_mae.png
  # Table 8, Figure 4
  $PY scripts/rejection_scores.py "${SETS[@]}" --val-windows P4ens=$V4 --val-windows P3ens=$V3 \
    --models P4ens --fit-on temple harvard --out $D/rejection_scores.csv --figure $T/fig_rejection_curves.png
  # Tables 9, 14-16, Figures 2 and 7
  $PY scripts/bias_correction_cohorts.py "${SETS[@]}" --models E2L P3ens P4ens \
    --val E2L=$OUT/own_all_val_E2L.json --val-windows P4ens=$V4 --val-windows P3ens=$V3 \
    --val-meta $C/age_metadata.json --out $D/bias_correction.csv --by-group $D/bias_correction_by_group.csv --fig-dir $T
  # Figures 5 and 6
  $PY scripts/window_confidence_figures.py "${SETS[@]}" --model P4ens --out $D/window_confidence.csv --fig-dir $T
  rm -f $T/recording_error_vs_confidence.png                        # not used in the report
  # Section 6.3: window trimming by attention weight, thresholds = validation quantiles of the relative weight
  $PY scripts/window_trimming.py "${SETS[@]}" --val-windows $V4 --val-cohort $C --out-dir $D \
    --figure $T/fig_window_trimming.png --example lemon:sub-032490_lemon-rs
  $PY scripts/chbp_variant_bars.py --out $T/fig_chbp_fixes.png      # CHBP corrections (docs/chbp_domain_shift.md)
  # Figure 1: the preprocessing step by step on one Dortmund recording (CC0); Figures 4-8: the original LaBraM figure and our pipeline, attention
  # pooling on one LEMON recording, attention on the EEG and over whole recordings (open licence; scored after
  # the 60 s trims, so slot i is window i + 6 of the file)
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
  # Section 10.4: every cohort on the first 5 minutes and on every window (exact re-pooling of the saved
  # windows), and rejection with thresholds fixed on validation instead of the cohort's own quantile
  $PY scripts/report_protocol.py "${SETS[@]}" "${EVERY[@]}" --models E2L P3ens P4ens --val-windows P4ens=$V4 \
    --val-windows P3ens=$V3 --out-dir $D
fi

if [[ $step == models || $step == all ]]; then
  # Table 9 (+ two-step attention models L1 / W4) and Tables 13-15 (age groups, corrections, rejection).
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
  # Table 16: every configuration field on which the models differ (run_config.yaml of each run)
  $PY scripts/report_config_table.py --run E2L=/data/runs/heedb/e2l/finetune_20261104_215141_883 \
    --run L1=/data/runs/heedb/mil_local/L1_abmil_20261109_022309_458 --run W4=/data/runs/heedb/mil_sagemaker/artifacts/w4/finetune \
    --run P3=$R/P3_L1/fold_0/cv/fold_0 --run P4=$R/P4_L1/fold_0/cv/fold_0 \
    --run robust=/data/runs/chbp_fix/e2l_robust_full_20261112_175034_869 --out $D/config_comparison.csv
  $PY scripts/report_model_table.py "${TSETS[@]}" --models E2L L1 W4 P3ens P4ens --out $D/model_table.csv
  $PY scripts/report_age_groups.py "${MSETS[@]}" --models E2L L1 W4 P3ens P4ens \
    --val E2L=$OUT/own_all_val_E2L.json --val L1=$OUT/own_all_val_L1.json --val W4=$OUT/own_all_val_W4.json \
    --val-windows P4ens=$V4 --val-windows P3ens=$V3 --val-meta $C/age_metadata.json --out $D/age_groups.csv
fi

if [[ $step == fm || $step == all ]]; then
  # the REVE fold models (RV5_L1) next to the P4 ones: one evaluation JSON + window folder per report set holding
  # P4ens, REVEens and P4REVEens (the 10 fold models), scored, rejected and drawn as the P4 ensemble is above
  FM=/data/runs/heedb/fm_encoders/report_eval; FMR=/data/runs/heedb/fm_encoders
  $PY scripts/tech_report_fm_tables.py prepare --report-eval $FM
  FSETS=(--set temple:$C:$FM/own_models.json:$FM/windows/own:temple --set harvard:$C:$FM/own_models.json:$FM/windows/own:harvard)
  for c in tdbrain:TDBRAIN lemon:LEMON dortmund:DORTMUND srm:SRM chbp:CHBP; do
    FSETS+=(--set ${c%%:*}:$E/${c#*:}/cohorts/${c%%:*}_v1:$FM/${c%%:*}_models.json:$FM/windows/${c%%:*})
  done
  # validation windows of the REVE fold models (each on its own validation fold, at its best epoch)
  VR=$FMR/heedb_mil_RV5_L1_fold0_local_cv5/fold_0/analysis/val_bag_weights_epoch10.parquet,$FMR/heedb_mil_RV5_L1_fold1_local_cv5/fold_1/analysis/val_bag_weights_epoch13.parquet,$FMR/RV5_L1_fold2_sm/fold_2/analysis/val_bag_weights_epoch11.parquet,$FMR/RV5_L1_fold3_sm/fold_3/analysis/val_bag_weights_epoch11.parquet,$FMR/heedb_mil_RV5_L1_fold4_local_cv5/fold_4/analysis/val_bag_weights_epoch13.parquet
  VAL=(--val-windows P4ens=$V4 --val-windows REVEens=$VR --val-windows P4REVEens=$V4,$VR)
  mkdir -p $D/fm_encoders
  $PY scripts/external_cohort_table.py "${FSETS[@]}" "${VAL[@]}" --models P4ens REVEens P4REVEens \
    --out $D/fm_encoders/cohort_table.csv
  $PY scripts/rejection_scores.py "${FSETS[@]}" "${VAL[@]}" --models P4ens REVEens P4REVEens --fit-on temple harvard \
    --out $D/fm_encoders/rejection_scores.csv
  $PY scripts/external_cohort_bars.py --table $D/external_cohort_table.csv $D/fm_encoders/cohort_table.csv \
    --reject-score --out $T/fig_cohort_mae.png
  $PY scripts/tech_report_fm_tables.py --out $D/fm_encoders
fi

if [[ $step == build || $step == all ]]; then
  $PY scripts/build_tech_report.py
fi
