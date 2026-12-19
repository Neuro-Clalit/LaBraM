#!/bin/bash
# P4F_LN_L1 trained on healthy-like recordings only (docs/healthy_trained_age.md): the phased attention
# model with the handcrafted window features on one CV fold, where the TRAINING split keeps a recording
# only when its report is not abnormal and it has no diagnosis group except headache (recordings without
# a report or without a health record stay). Everything else is the fold's own saved recipe; the
# validation fold and the test split keep every recording. Runs on the local GPU, then writes the age
# gap per pathology group of this run and of the P4F_LN_L1 model of the same fold (REF) on the same
# held-out recordings (scripts/healthy_trained_report.py).
#
#   REF=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 scripts/mil_runs/run_local_p4_healthy.sh   # fold 0
#   JOB=<SageMaker job> REF=... scripts/mil_runs/run_local_p4_healthy.sh    # fetch a finished job, then the report
#   REPORT_ONLY=1 REF=... scripts/mil_runs/run_local_p4_healthy.sh          # the report of a finished run again
#
# The control of Section 8 of the doc, the same number of training recordings drawn at random from all of
# them (scripts/healthy_trained_control.py writes the filter file):
#   NAME=P4FR_LN_L1 FILTER=/data/runs/heedb/healthy_trained/control/train_control_fold0_seed0.npz ALLOW='[]' \
#     REF=... scripts/mil_runs/run_local_p4_healthy.sh
#
# The training split is about a third of P4F's, so the run is shorter. Started from a Claude Code
# session, it must be its own systemd unit (header of run_local_fm.sh):
#   systemd-run --user --unit=labram-p4fh-ln-l1-f0 --collect --working-directory=$PWD /bin/bash -c \
#     'REF=... scripts/mil_runs/run_local_p4_healthy.sh >> /data/runs/heedb/healthy_trained/P4FH_LN_L1_fold0.log 2>&1'
set -euo pipefail
{   # parsed as a whole before anything runs (an edit of this file during the run cannot break the report step)
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONPATH=.
NAME=${NAME:-P4FH_LN_L1}; FOLD=${FOLD:-0}
# DATA: the local view of the compact cohort (header of run_local_p4_features.sh). It also needs the
# labels the filter reads:  ln -s <local tuh_heedb_v1>/$TARGETS $DATA/
DATA=${DATA:-/data/runs/heedb/mil_features/cohort_view_compact}
COHORT=${COHORT:-/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1}          # cohort.parquet + targets, for the report
TARGETS=${TARGETS:-multitask_targets_v2.npz}                             # the labels: the train filter's default file and the report's groups
FILTER=${FILTER:-$TARGETS}                                               # the file the train filter reads: a name inside DATA or an absolute path
ALLOW=${ALLOW:-[\"headache_disorders\"]}                                  # diagnosis groups the train filter allows
BASE=${BASE:-/data/runs/heedb/mil_phased_cv/P4_L1/fold_$FOLD/cv}          # the P4 fold model whose recipe and split are used
REF=${REF:-$([[ ${FOLD:-0} == 0 ]] && echo /data/runs/heedb/feature_candidates/runs/P4F_LN_L1 || true)}   # the P4F_LN_L1 folder of this fold (analysis/*_bag_weights_*)
OUT=${OUT:-/data/runs/heedb/healthy_trained/$NAME}
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
RUN=$OUT/cv/fold_$FOLD
[[ -n $REF ]] || { echo "set REF to the P4F_LN_L1 folder of fold $FOLD" >&2; exit 1; }
if [[ -n "${JOB:-}" ]]; then
  status=$(aws sagemaker describe-training-job --training-job-name "$JOB" --query TrainingJobStatus --output text)
  [[ $status == Completed ]] || { echo "$JOB is $status: nothing fetched" >&2; exit 1; }
  ck=$(aws sagemaker describe-training-job --training-job-name "$JOB" --query CheckpointConfig.S3Uri --output text)
  mkdir -p $RUN
  aws s3 sync --only-show-errors "${ck%/}/cv/fold_$FOLD/" $RUN/ --exclude "checkpoint*" --include "checkpoint-best.pth"
  REPORT_ONLY=1
fi
if [[ -z "${REPORT_ONLY:-}" ]]; then
  filter_file=$FILTER; [[ $filter_file == /* ]] || filter_file=$DATA/$filter_file
  [[ -f $filter_file ]] || { echo "no $filter_file (see the header)" >&2; exit 1; }
  $PY -m labram.runs.finetune_cv --config $BASE/fold_$FOLD/run_config.yaml --set \
    data.data_path=$DATA data.stage_dir=off data.num_workers=${WORKERS:-10} \
    finetune_checkpoint.finetune=/data/code/LaBraM/checkpoints/labram-base.pth \
    cross_validation.split_json=$BASE/cv_split.json cross_validation.base_dir=$OUT/cv cross_validation.fold=$FOLD \
    output.output_dir=$RUN output.log_dir=$RUN/log output.auto_resume=true \
    'evaluation.test_sets=["temple","lemon=/data/datasets/EEG-public/LEMON/cohorts/lemon_v1"]' \
    mil.window_features=handcrafted mil.feature_dim=64 mil.feature_dropout=0.1 mil.feature_norm=layernorm \
    data.train_filter_targets=$FILTER "data.train_filter_allow=$ALLOW" \
    sagemaker.enabled=false distributed.nproc_per_node=1 \
    clearml.project_name=LaBraM/heedb_mil clearml.task_name=heedb_mil_${NAME}_fold${FOLD} \
    "clearml.tags=[\"heedb\",\"mil\",\"${NAME}\",\"healthy_trained\",\"local\"]" "$@"
fi
# Age gap per pathology group, this run against P4F_LN_L1, on the validation fold and the test split.
$PY scripts/healthy_trained_report.py --run $NAME=$RUN --reference P4F_LN_L1=$REF \
  --cohort $COHORT --targets $TARGETS --out $RUN/healthy_trained_report | tee $RUN/healthy_trained_report.log
exit
}
