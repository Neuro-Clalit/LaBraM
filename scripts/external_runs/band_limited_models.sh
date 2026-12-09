#!/usr/bin/env bash
# The band-limited window models of the CHBP study (docs/chbp_domain_shift.md, Section 10) on every report
# cohort, in the report's protocol, next to E2L trained on the raw input (tech report Section 6.5):
#   E2Lband  = E2L recipe, model input band-limited to 1-45 Hz (labram_plus.band_hz), amplitude kept
#   E2Laug   = E2L recipe, raw input, training-only random gain and band-edge (low- / high-pass) augmentation
#   E2LrobF  = E2L recipe, 1-45 Hz + every window scaled to a fixed amplitude (device-robust; already scored)
# In-domain: first 5 minutes of the test split; external cohorts: every window, with the trims each cohort
# is scored with elsewhere (none for the 2-4 minute recordings of TDBRAIN, Dortmund and SRM).
#   step score : predictions -> /data/runs/heedb/external_eval/<cohort>_*_bandaug.json (GPU, about 30 min)
#   step table : the per-cohort table and paired differences against E2L, and its figure
#                (scripts/band_limited_table.py; tech report Section 6.5)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-/opt/pytorch/bin/python}
OUT=/data/runs/heedb/external_eval; E=/data/datasets/EEG-public; C=/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1
SM=/data/runs/chbp_fix/sm
step=${1:-all}
RUNS=(--run E2Lband=$SM/band/finetune --run E2Laug=$SM/augment/finetune)
COMMON=(--splits test --stage-dir none --pred-stats 53.52 19.29)
NOTRIM=(--trim-start-sec 0 --trim-end-sec 0)

if [[ $step == score || $step == all ]]; then
  score() { local out=$1; shift; [[ -f $out ]] || $PY scripts/eval_age_by_cohort.py "$@" "${COMMON[@]}" "${RUNS[@]}" \
    --out $out > ${out%.json}.log 2>&1; }
  score $OUT/own_5min_bandaug.json --data-path $C --eval-minutes 5
  score $OUT/tdbrain_all_bandaug.json --data-path $E/TDBRAIN/cohorts/tdbrain_v1 --eval-minutes 0 "${NOTRIM[@]}"
  score $OUT/dortmund_all_bandaug.json --data-path $E/DORTMUND/cohorts/dortmund_v1 --eval-minutes 0 "${NOTRIM[@]}"
  score $OUT/srm_all_bandaug.json --data-path $E/SRM/cohorts/srm_v1 --eval-minutes 0 "${NOTRIM[@]}"
  score $OUT/lemon_all_bandaug.json --data-path $E/LEMON/cohorts/lemon_v1 --eval-minutes 0
  score $OUT/chbp_all_bandaug.json --data-path $E/CHBP/cohorts/chbp_v1 --eval-minutes 0
fi

if [[ $step == table || $step == all ]]; then
  $PY scripts/band_limited_table.py \
    --set temple:$C:$OUT/own_5min_models.json,$OUT/own_5min_e2lrobf.json,$OUT/own_5min_bandaug.json:temple \
    --set harvard:$C:$OUT/own_5min_models.json,$OUT/own_5min_e2lrobf.json,$OUT/own_5min_bandaug.json:harvard \
    --set tdbrain:$E/TDBRAIN/cohorts/tdbrain_v1:$OUT/tdbrain_all.json,$OUT/tdbrain_all_bandaug.json \
    --set lemon:$E/LEMON/cohorts/lemon_v1:$OUT/lemon_all_e2l_family.json,$OUT/lemon_all_bandaug.json \
    --set dortmund:$E/DORTMUND/cohorts/dortmund_v1:$OUT/dortmund_all.json,$OUT/dortmund_all_bandaug.json \
    --set srm:$E/SRM/cohorts/srm_v1:$OUT/srm_all.json,$OUT/srm_all_bandaug.json \
    --set chbp:$E/CHBP/cohorts/chbp_v1:$OUT/chbp_all_e2l_family.json,$OUT/chbp_all_bandaug.json \
    --models E2L E2Lband E2Laug E2LrobF --reference E2L --out-dir docs/data/external_eval/tech_report/band_limited \
    --label "E2L=E2L, raw input" --label "E2Lband=band 1–45 Hz" --label "E2Laug=gain and filter augmentation" \
    --label "E2LrobF=band 1–45 Hz + amplitude normalisation" --figure docs/tech_report/fig_band_limited.png
fi
