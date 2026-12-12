#!/bin/bash
# Two heads in a cascade on P4 + window features (docs/status_cascade.md): P4F_LN_L1 (the phased
# attention model with the handcrafted window features, layer-normalised) on one CV fold, with a
# status + diagnosis-group head whose probabilities are an input of the age head. Everything else is
# the fold's own saved recipe (run_config.yaml of the P4 fold model + the feature options, as
# run_local_p4_features.sh): same fold partition, same held-out test split, same schedule. Runs on
# the local GPU, then runs the status simulation on the fold's validation recordings and the test
# split (scripts/status_counterfactual.py) and, with REF, compares the age MAE with the P4F_LN_L1
# model of the same fold on the same recordings.
#
#   REF=<P4F_LN_L1 fold-0 folder> scripts/mil_runs/run_local_p4_status.sh       # P4FC_LN_L1, fold 0
#   NAME=P4FCT_LN_L1 REF=... scripts/mil_runs/run_local_p4_status.sh model.multitask_head.teacher_forcing=0.5
#   SIM_ONLY=1 REF=... scripts/mil_runs/run_local_p4_status.sh                  # the simulation of a finished run again
#   JOB=<SageMaker job name> NAME=P4FCT_LN_L1 REF=... scripts/mil_runs/run_local_p4_status.sh
#     # a finished submit_grid.sh job (ONLY="P4FC_LN_L1 P4FCT_LN_L1"): fetch its fold folder from the
#     # job's checkpoint S3 folder into $OUT/cv/fold_$FOLD, then the simulation only (AWS_PROFILE=mfa)
#   NAME=P4FA_LN_L1 TARGETS=multitask_targets_v3.npz REF=... scripts/mil_runs/run_local_p4_status.sh \
#     model.multitask_head.teacher_forcing=0.5 model.multitask_head.anchor=true
#     # healthy-anchored brain age (docs/healthy_anchored_brain_age.md); with JOB=<job> the same fetch
#
# About as long as P4F on one A10G. Started from a Claude Code session, it must be its own
# systemd unit (header of run_local_fm.sh):
#   systemd-run --user --unit=labram-p4fc-ln-l1-f0 --collect --working-directory=$PWD /bin/bash -c \
#     'scripts/mil_runs/run_local_p4_status.sh >> /data/runs/heedb/status_cascade/P4FC_LN_L1_fold0.log 2>&1'
set -euo pipefail
{   # the whole script is parsed before anything runs: bash otherwise reads a script as it goes, so an
    # edit or a git checkout of this file during the day-long training would break the simulation step
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONPATH=.
NAME=${NAME:-P4FC_LN_L1}; FOLD=${FOLD:-0}
# DATA: the local view of the compact cohort (header of run_local_p4_features.sh). It also needs the
# class targets:  ln -s <local tuh_heedb_v1>/$TARGETS $DATA/
DATA=${DATA:-/data/runs/heedb/mil_features/cohort_view_compact}
TARGETS=${TARGETS:-multitask_targets_v2.npz}                              # v3 = v2 + the class reference/outside
BASE=${BASE:-/data/runs/heedb/mil_phased_cv/P4_L1/fold_$FOLD/cv}          # the P4 fold model whose recipe and split are used
REF=${REF:-}                                                              # the P4F_LN_L1 folder of this fold (analysis/*_bag_weights_*)
OUT=${OUT:-/data/runs/heedb/status_cascade/$NAME}
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
RUN=$OUT/cv/fold_$FOLD
[[ -f $DATA/$TARGETS ]] || { echo "no $DATA/$TARGETS (see the header)" >&2; exit 1; }
if [[ -n "${JOB:-}" ]]; then
  # A SageMaker job of submit_grid.sh: its checkpoint folder holds cv/fold_<k>/ as a local run writes it.
  status=$(aws sagemaker describe-training-job --training-job-name "$JOB" --query TrainingJobStatus --output text)
  [[ $status == Completed ]] || { echo "$JOB is $status: nothing fetched" >&2; exit 1; }
  ck=$(aws sagemaker describe-training-job --training-job-name "$JOB" --query CheckpointConfig.S3Uri --output text)
  mkdir -p $RUN
  aws s3 sync --only-show-errors "${ck%/}/cv/fold_$FOLD/" $RUN/ --exclude "checkpoint*" --include "checkpoint-best.pth"
  SIM_ONLY=1
fi
if [[ -z "${SIM_ONLY:-}" ]]; then
  # the external test cohorts carry no class targets: only the run's own test split is scored in training
  $PY -m labram.runs.finetune_cv --config $BASE/fold_$FOLD/run_config.yaml --set \
    data.data_path=$DATA data.stage_dir=off data.num_workers=${WORKERS:-10} \
    finetune_checkpoint.finetune=/data/code/LaBraM/checkpoints/labram-base.pth \
    cross_validation.split_json=$BASE/cv_split.json cross_validation.base_dir=$OUT/cv cross_validation.fold=$FOLD \
    output.output_dir=$RUN output.log_dir=$RUN/log output.auto_resume=true \
    'evaluation.test_sets=["temple"]' \
    mil.window_features=handcrafted mil.feature_dim=64 mil.feature_dropout=0.1 mil.feature_norm=layernorm \
    model.head_type=multitask data.multitask_targets=$TARGETS \
    model.multitask_head.cascade=true 'model.multitask_head.shared_dims=[]' 'model.multitask_head.age_dims=[64]' \
    'model.multitask_head.abnormal_dims=[128]' model.multitask_head.status_embed_dim=16 \
    loss.abnormal_weight=0.5 loss.pathology_weight=0.5 loss.pathology_reduction=present \
    sagemaker.enabled=false distributed.nproc_per_node=1 \
    clearml.project_name=LaBraM/heedb_mil clearml.task_name=heedb_mil_${NAME}_fold${FOLD} \
    "clearml.tags=[\"heedb\",\"mil\",\"${NAME}\",\"status_cascade\",\"local\"]" "$@"
fi
# Simulation: every recording's age prediction with the status input as predicted, as labelled,
# set to normal, to abnormal and to each diagnosis group.
$PY scripts/status_counterfactual.py --run $RUN --cv-fold --data-path $DATA --stage-dir none \
  --splits val test --num-workers ${WORKERS:-8} --out $RUN/status_sim \
  --class-reference docs/data/e2p_per_class.csv \
  ${REF:+--reference-run $REF} | tee $RUN/status_sim.log         # with REF: + age MAE against P4F_LN_L1
exit
}
