#!/bin/bash
# The cross-validation folds of one feature job (submit_grid.sh, e.g. ONLY=P4F_LN_L1 FOLD=k): fetch each
# finished SageMaker fold, score it on every test cohort (eval_p4_features.sh, against the P4 model of the
# same fold), then compare the fold models and their ensemble with the P4 / REVE fold models and
# ensembles (feature_pair_compare.py: the ensemble against P4ens, and averaged with REVEens against
# P4ens + REVEens), and repeat the two ensemble comparisons after the reports' age-bias corrections
# (feature_bias_compare.py; needs all five folds and each fold's validation predictions at its best
# epoch, <fold folder>/analysis/val_bag_weights_epochNN.parquet, fetched with the fold).
#
#   scripts/mil_runs/eval_feature_folds.sh <job tag> <fold>=<SageMaker job name | run folder> ...
#   e.g. AWS_PROFILE=mfa scripts/mil_runs/eval_feature_folds.sh P4F_LN_L1 \
#          0=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 \
#          1=labram-mil-p4f-ln-l1-f1-fold-1-2026-... 2=... 3=... 4=...
#
# A fold given as an existing folder is used as it is (and not scored again if its eval/ is complete);
# a job name is fetched to $CAND_ROOT/<job tag>_f<fold>. A job that has not completed is left out with
# a message, so the script can be rerun as folds finish. Scoring needs the GPU. Tables go to
# $OUT (default docs/data/window_features/<job tag>_cv; aggregates only). For a fold given as a
# folder, train_state.json and analysis/val_bag_weights_epoch<best>.parquet must already be in it
# (both are in the job's checkpoint S3 folder under cv/fold_<k>/).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONPATH=.
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
ROOT=${CAND_ROOT:-/data/runs/heedb/feature_candidates/runs}
fetch() {   # <folder> <job> <fold>: run_config.yaml, log.txt and checkpoint-best.pth from the job's checkpoint S3 folder
  local dir=$1 job=$2 k=$3
  [[ -f $dir/checkpoint-best.pth ]] && grep -q "Age target normalization" "$dir/log/run.log" 2>/dev/null && return
  local status; status=$(aws sagemaker describe-training-job --training-job-name "$job" --query TrainingJobStatus --output text)
  if [[ $status != Completed ]]; then echo "fold $k: $job is $status, left out" >&2; return 1; fi
  mkdir -p "$dir/log"
  local ck; ck=$(aws sagemaker describe-training-job --training-job-name "$job" --query CheckpointConfig.S3Uri --output text)
  for f in checkpoint-best.pth log.txt run_config.yaml log/run.log fold_metrics.json; do
    aws s3 cp --only-show-errors "${ck%/}/cv/fold_$k/$f" "$dir/$f" || [[ $f == fold_metrics.json ]]
  done
  # the job's run.log in S3 can lack the start-up lines; the target normalisation (needed by
  # --pred-stats-from-log) is then taken from the job's CloudWatch log
  if ! grep -q "Age target normalization" "$dir/log/run.log"; then
    local stream; stream=$(aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs \
      --log-stream-name-prefix "$job" --query 'logStreams[0].logStreamName' --output text)
    aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$stream" \
      --start-from-head --limit 2000 --query 'events[].message' --output text | tr '\t' '\n' \
      | grep -m1 "Age target normalization" >> "$dir/log/run.log" || true   # grep -m1 closes the pipe early
  fi
}
oof() {     # <folder>: path of the fold's validation predictions at its best epoch, if they are there
  local dir=$1 e
  [[ -f $dir/train_state.json ]] || return 1
  e=$($PY -c "import json, sys; print('%02d' % json.load(open(sys.argv[1]))['best_epoch'])" "$dir/train_state.json")
  [[ -f $dir/analysis/val_bag_weights_epoch$e.parquet ]] && echo "$dir/analysis/val_bag_weights_epoch$e.parquet"
}
fetch_oof() {   # <folder> <job> <fold>: train_state.json and the best epoch's validation predictions
  local dir=$1 job=$2 k=$3 ck e
  oof "$dir" > /dev/null && return
  ck=$(aws sagemaker describe-training-job --training-job-name "$job" --query CheckpointConfig.S3Uri --output text)
  mkdir -p "$dir/analysis"
  aws s3 cp --only-show-errors "${ck%/}/cv/fold_$k/train_state.json" "$dir/train_state.json"
  e=$($PY -c "import json, sys; print('%02d' % json.load(open(sys.argv[1]))['best_epoch'])" "$dir/train_state.json")
  aws s3 cp --only-show-errors "${ck%/}/cv/fold_$k/analysis/val_bag_weights_epoch$e.parquet" "$dir/analysis/"
}
TAG=$1; shift
RUNS=(); NAMES=(); OOF=()
for spec in "$@"; do
  k=${spec%%=*}; src=${spec#*=}; name=${TAG}_f$k
  if [[ -d $src ]]; then dir=$src; else dir=$ROOT/$name; fetch "$dir" "$src" "$k" || continue; fetch_oof "$dir" "$src" "$k" || true; fi
  if [[ ! -f $dir/eval/srm.json ]]; then     # srm is the last cohort eval_p4_features.sh scores
    EVAL_OUT=$dir/eval bash scripts/mil_runs/eval_p4_features.sh "$dir" "$name" "P4_L1_f$k" || true
  fi
  if [[ ! -f $dir/eval/srm.json ]]; then echo "fold $k: scoring incomplete in $dir/eval, left out" >&2; continue; fi
  RUNS+=(--run "$name@$k=$dir/eval"); NAMES+=("$name")
  if f=$(oof "$dir"); then OOF+=(--oof "$name=$f"); else echo "fold $k: no best-epoch validation predictions in $dir/analysis" >&2; fi
done
if [[ ${#NAMES[@]} -eq 0 ]]; then echo "no fold to compare" >&2; exit 1; fi
ENS=$(IFS=,; echo "${NAMES[*]}")
OUT=${OUT:-docs/data/window_features/${TAG}_cv}
$PY scripts/feature_pair_compare.py "${RUNS[@]}" --ensemble "${TAG}ens=$ENS" --out "$OUT"
if [[ ${#NAMES[@]} -eq 5 && ${#OOF[@]} -eq 10 ]]; then      # every fold, each with its out-of-fold predictions
  $PY scripts/feature_bias_compare.py "${RUNS[@]}" "${OOF[@]}" --ensemble "${TAG}ens=$ENS" --out "$OUT"
else
  echo "age-bias corrections (feature_bias_compare.py) skipped: they need all five folds with their validation predictions" >&2
fi
