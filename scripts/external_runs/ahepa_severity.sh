#!/usr/bin/env bash
# Does the brain-age gap grow with the severity of a diagnosed dementia? (docs/ahepa_severity_check.md)
#
# AHEPA (OpenNeuro ds004504, CC0): 36 patients with Alzheimer's disease, 23 with frontotemporal dementia and
# 29 controls of one memory clinic, each with an MMSE score. Test-only: nothing here fits, tunes or selects a
# model; the fine-tuned models are scored as they are and the analysis reads their predictions.
#
#   scripts/external_runs/ahepa_severity.sh score    # the report's fold models and the healthy-trained trio on AHEPA
#   scripts/external_runs/ahepa_severity.sh tables   # scripts/ahepa_severity.py: tables, figure, Markdown
#   scripts/external_runs/ahepa_severity.sh          # both
#
# score adds to the models open_cohorts.sh already scored there (E2L, device-robust E2L, P3 / P4 folds):
#   P4F_LN_L1_f0..4   the five feature-model folds (P4Fens)        RV5_L1_f0..4   the five REVE folds (REVEens)
#   P4FR_LN_L1_f0 / P4FH_LN_L1_f0   fold 0 trained on a random 38 % / on healthy-like recordings only
#   P4FC_LN_L1_f0 / P4FCT_LN_L1_f0  the two fold-0 models with a pathology head (status cascade), scored with
#                   --class-probs: the head's probability of an abnormal report and of each diagnosis group
# with the settings of open_cohorts.sh for this cohort: every window after the 60 s trims, predictions
# de-normalised with the target statistics each run logged. About 3 min on the local GPU.
set -euo pipefail
{   # parsed as a whole before anything runs
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
COHORT=${COHORT:-/data/datasets/EEG-public/AHEPA/cohorts/ahepa_v1}
OUT=${OUT:-/data/runs/heedb/external_eval}
F=/data/runs/heedb/feature_candidates/runs; R=/data/runs/heedb/fm_encoders; H=/data/runs/heedb/healthy_trained
C=/data/runs/heedb/status_cascade; TRAIN=${TRAIN:-/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1}
D=${D:-docs/data/external_eval/ahepa/severity}
step=${1:-all}

if [[ $step == score || $step == all ]]; then
  score() {   # <tag> --run NAME=DIR ...
    local tag=$1; shift
    [[ -f $OUT/ahepa_all_$tag.json ]] && return
    $PY scripts/eval_age_by_cohort.py --data-path "$COHORT" --splits test --stage-dir none --eval-minutes 0 \
      --pred-stats-from-log --num-workers "${WORKERS:-6}" "$@" --out "$OUT/ahepa_all_$tag.json" > "$OUT/ahepa_all_$tag.log" 2>&1
    echo "$tag scored"
  }
  score p4f --run P4F_LN_L1_f0=$F/P4F_LN_L1 --run P4F_LN_L1_f1=$F/P4F_LN_L1_f1 --run P4F_LN_L1_f2=$F/P4F_LN_L1_f2 \
    --run P4F_LN_L1_f3=$F/P4F_LN_L1_f3 --run P4F_LN_L1_f4=$F/P4F_LN_L1_f4
  score healthy --run P4FR_LN_L1_f0=$H/P4FR_LN_L1/cv/fold_0 --run P4FH_LN_L1_f0=$H/P4FH_LN_L1/cv/fold_0
  score rv5 --run RV5_L1_f0=$R/heedb_mil_RV5_L1_fold0_local_cv5/fold_0 --run RV5_L1_f1=$R/heedb_mil_RV5_L1_fold1_local_cv5/fold_1 \
    --run RV5_L1_f2=$R/RV5_L1_fold2_sm/fold_2 --run RV5_L1_f3=$R/RV5_L1_fold3_sm/fold_3 \
    --run RV5_L1_f4=$R/heedb_mil_RV5_L1_fold4_local_cv5/fold_4
  # the class names of the pathology head come from the training cohort's targets file
  score status --class-probs --train-data-path "$TRAIN" --run P4FC_LN_L1_f0=$C/P4FC_LN_L1/cv/fold_0 \
    --run P4FCT_LN_L1_f0=$C/P4FCT_LN_L1/cv/fold_0
  # the report's ensembles; the mean of the ten fold models equals the mean of the two ensembles
  $PY scripts/ensemble_predictions.py --eval "$OUT/ahepa_all_models.json" "$OUT/ahepa_all_p4f.json" \
    "$OUT/ahepa_all_healthy.json" "$OUT/ahepa_all_rv5.json" --ensemble "P4Fens=P4F_LN_L1_f*" \
    --ensemble "REVEens=RV5_L1_f*" --ensemble "P4Fens+REVEens=[PR][4V][F5]_*L1_f*" --out "$OUT/ahepa_severity_models.json"
fi

if [[ $step == tables || $step == all ]]; then
  $PY scripts/ahepa_severity.py --cohort "$COHORT" --eval "$OUT/ahepa_severity_models.json" --out "$D" \
    --class-probs "$OUT/ahepa_all_status.json" \
    --figure docs/figures/ahepa_severity/gap_against_mmse.png --markdown "$D/tables.md"
fi
exit
}
