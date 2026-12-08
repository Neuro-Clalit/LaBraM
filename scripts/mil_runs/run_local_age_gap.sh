#!/bin/bash
# Age-gap covariance penalty (mil.age_gap_weight) on the P4 fold model, as a controlled continuation:
# the fold's finished P4 run (P4_L1, scripts/mil_runs/submit_grid.sh) is continued from its saved
# checkpoint of epoch FROM (default 9, the first trained-encoder bag epoch) for its remaining epochs,
# once per weight. Weight 0 is the control: the same continuation without the penalty, so a run with a
# weight and the control differ only by the penalty (same checkpoint, optimiser state, schedule, seed,
# code and machine). Everything else is the fold's own saved recipe (run_config.yaml).
#
#   scripts/mil_runs/run_local_age_gap.sh 1 0            # weight 1, then the control, fold 0
#   FOLD=2 scripts/mil_runs/run_local_age_gap.sh 0.5
#
# A run is NAME = P4AG<weight>_L1 in $OUT_ROOT/<NAME>/cv/fold_<FOLD>: the copied checkpoint, the P4 run's
# log rows up to epoch FROM (so the curves are complete), then the run's own files. A run that was
# interrupted continues from its last epoch when the script is called again; a finished one is skipped.
# Each run is then scored on every test cohort (eval_p4_features.sh). As for every long local run,
# start it as its own systemd unit (header of run_local_fm.sh):
#   systemd-run --user --unit=labram-p4ag-f0 --collect --working-directory=$PWD /bin/bash -c \
#     'scripts/mil_runs/run_local_age_gap.sh 1 0 >> /data/runs/heedb/age_gap/P4AG_fold0.log 2>&1'
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONPATH=.
FOLD=${FOLD:-0}; FROM=${FROM:-9}
DATA=${DATA:-/data/runs/heedb/mil_features/cohort_view_compact}           # see run_local_p4_features.sh
BASE=${BASE:-/data/runs/heedb/mil_phased_cv/P4_L1/fold_$FOLD/cv}           # the finished P4 fold run
OUT_ROOT=${OUT_ROOT:-/data/runs/heedb/age_gap}
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
[[ $# -ge 1 ]] || { echo "usage: $0 <weight> [<weight> ...]" >&2; exit 1; }
for W in "$@"; do
  NAME=P4AG${W}_L1
  DIR=$OUT_ROOT/$NAME/cv/fold_$FOLD
  if [[ ! -f $DIR/checkpoint-final.pth ]]; then
    if [[ ! -d $DIR ]]; then
      mkdir -p "$DIR"
      cp "$BASE/fold_$FOLD/checkpoint-$FROM.pth" "$DIR/"
      head -n $((FROM + 1)) "$BASE/fold_$FOLD/log.txt" > "$DIR/log.txt"
    fi
    $PY -m labram.runs.finetune_cv --config "$BASE/fold_$FOLD/run_config.yaml" --set \
      data.data_path="$DATA" data.stage_dir=off data.num_workers="${WORKERS:-10}" \
      finetune_checkpoint.finetune=/data/code/LaBraM/checkpoints/labram-base.pth \
      cross_validation.split_json="$BASE/cv_split.json" cross_validation.base_dir="$OUT_ROOT/$NAME/cv" \
      cross_validation.fold="$FOLD" output.output_dir="$DIR" output.log_dir="$DIR/log" output.auto_resume=true \
      'evaluation.test_sets=["temple","lemon=/data/datasets/EEG-public/LEMON/cohorts/lemon_v1"]' \
      mil.age_gap_weight="$W" sagemaker.enabled=false sagemaker.resume_checkpoint_s3_uri= \
      distributed.nproc_per_node=1 \
      clearml.project_name=LaBraM/heedb_mil clearml.task_name="heedb_mil_${NAME}_fold${FOLD}" \
      "clearml.tags=[\"heedb\",\"mil\",\"${NAME}\",\"age_gap\",\"local\"]"
  fi
  bash scripts/mil_runs/eval_p4_features.sh "$DIR" "${NAME}_f$FOLD"
done
