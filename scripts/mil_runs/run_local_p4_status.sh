#!/bin/bash
# P4 with two heads in a cascade (docs/status_cascade.md): the phased attention model (P4_L1,
# scripts/mil_runs/submit_grid.sh) on one CV fold, with a status + diagnosis-group head whose
# probabilities are an input of the age head. Everything else is the fold's own saved recipe
# (run_config.yaml of the P4 fold model): same fold partition, same held-out test split, same
# schedule. Runs on the local GPU, then runs the status simulation on the fold's validation
# recordings and the test split (scripts/status_counterfactual.py) and compares the age MAE with
# the P4 fold model on the same recordings.
#
#   scripts/mil_runs/run_local_p4_status.sh                    # P4C_L1, fold 0: predicted status only
#   NAME=P4CT_L1 scripts/mil_runs/run_local_p4_status.sh model.multitask_head.teacher_forcing=0.5
#   SIM_ONLY=1 scripts/mil_runs/run_local_p4_status.sh         # the simulation of a finished run again
#
# About as long as P4 on one A10G. Started from a Claude Code session, it must be its own
# systemd unit (header of run_local_fm.sh):
#   systemd-run --user --unit=labram-p4c-l1-f0 --collect --working-directory=$PWD /bin/bash -c \
#     'scripts/mil_runs/run_local_p4_status.sh >> /data/runs/heedb/status_cascade/P4C_L1_fold0.log 2>&1'
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONPATH=.
NAME=${NAME:-P4C_L1}; FOLD=${FOLD:-0}
# DATA: the local view of the compact cohort (header of run_local_p4_features.sh). It also needs the
# class targets:  ln -s <local tuh_heedb_v1>/multitask_targets_v2.npz $DATA/
DATA=${DATA:-/data/runs/heedb/mil_features/cohort_view_compact}
BASE=${BASE:-/data/runs/heedb/mil_phased_cv/P4_L1/fold_$FOLD/cv}          # the P4 fold model this run is compared with
OUT=${OUT:-/data/runs/heedb/status_cascade/$NAME}
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
RUN=$OUT/cv/fold_$FOLD
[[ -f $DATA/multitask_targets_v2.npz ]] || { echo "no $DATA/multitask_targets_v2.npz (see the header)" >&2; exit 1; }
if [[ -z "${SIM_ONLY:-}" ]]; then
  # the external test cohorts carry no class targets: only the run's own test split is scored in training
  $PY -m labram.runs.finetune_cv --config $BASE/fold_$FOLD/run_config.yaml --set \
    data.data_path=$DATA data.stage_dir=off data.num_workers=${WORKERS:-10} \
    finetune_checkpoint.finetune=/data/code/LaBraM/checkpoints/labram-base.pth \
    cross_validation.split_json=$BASE/cv_split.json cross_validation.base_dir=$OUT/cv cross_validation.fold=$FOLD \
    output.output_dir=$RUN output.log_dir=$RUN/log output.auto_resume=true \
    'evaluation.test_sets=["temple"]' \
    model.head_type=multitask data.multitask_targets=multitask_targets_v2.npz \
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
  --reference-run $BASE/fold_$FOLD | tee $RUN/status_sim.log      # + age MAE against the P4 fold model
