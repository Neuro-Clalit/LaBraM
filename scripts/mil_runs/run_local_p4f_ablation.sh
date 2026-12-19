#!/bin/bash
# Ablations of the best LaBraM model, P4F_LN_L1 (P4 + handcrafted window features, layer-normalised
# feature part; scripts/mil_runs/submit_grid.sh), on the local GPU: the fold-0 job's own saved
# configuration (its run_config.yaml) with one change, so the split, schedule, bags, features and
# evaluation are those of the model it is compared with. Only what differs between the training
# container and this machine is overridden (data, split, weight and test-set paths, output folder,
# ClearML task). Then scores every test cohort (eval_p4_features.sh).
#
#   ABL=scratch scripts/mil_runs/run_local_p4f_ablation.sh   # P4F_LN_SCR_L1: no LaBraM weights
#   ABL=frozen  scripts/mil_runs/run_local_p4f_ablation.sh   # P4F_LN_FRZ_L1: encoder frozen (SageMaker
#                                                            # job of the same name in submit_grid.sh)
#
#   scratch: the encoder starts from random weights (finetune_checkpoint.finetune empty) and, as the
#            earlier from-scratch run S2 (docs/age_regression.md), without layer-wise LR decay
#            (optimizer.layer_decay=1.0): 0.65^13 would leave the lower random blocks at <1 % of the
#            LR, i.e. untrained, which would measure the decay rather than the pretraining.
#   frozen:  labram-base weights, only the age head, the attention pool and the feature projection
#            train (model.trainable_prefixes; 0.29 M of 6.1 M weights; the encoder's final norm, which
#            feeds the class token to the head, stays at its pretrained values).
#
# As every long local run, start it as its own systemd unit (header of run_local_fm.sh):
#   systemd-run --user --unit=labram-p4f-scr-f0 --collect --working-directory=$PWD --setenv=ABL=scratch \
#     /bin/bash -c 'scripts/mil_runs/run_local_p4f_ablation.sh >> /data/runs/heedb/p4f_ablation/P4F_LN_SCR_L1_fold0.log 2>&1'
# Continue after an interruption with the same command plus output.auto_resume=true (already on).
{
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONPATH=.
PY=${PY:-/data/code/LaBraM/.venv/bin/python}
ABL=${ABL:?scratch | frozen}
FOLD=0
REFCFG=${REFCFG:-/data/runs/heedb/feature_candidates/runs/P4F_LN_L1/run_config.yaml}   # fold-0 job's config
SPLIT=${SPLIT:-/data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/cv_split.json}           # = the job's cv_split.json
DATA=${DATA:-/data/runs/heedb/mil_features/cohort_view_compact}   # local view of the compact cohort the job read
E=/data/datasets/EEG-public
case $ABL in
  scratch) NAME=P4F_LN_SCR_L1; CHANGE=(finetune_checkpoint.finetune= optimizer.layer_decay=1.0) ;;
  frozen)  NAME=P4F_LN_FRZ_L1
           CHANGE=(finetune_checkpoint.finetune=/data/code/LaBraM/checkpoints/labram-base.pth
                   'model.trainable_prefixes=["head.","mil.","window_feat."]') ;;
  *) echo "ABL: scratch | frozen" >&2; exit 1 ;;
esac
OUT=${OUT:-/data/runs/heedb/p4f_ablation/$NAME}
$PY -m labram.runs.finetune_cv --config "$REFCFG" --set \
  data.data_path=$DATA data.stage_dir=off data.num_workers=${WORKERS:-10} \
  cross_validation.split_json=$SPLIT cross_validation.base_dir=$OUT/cv cross_validation.fold=$FOLD \
  output.output_dir=$OUT/cv/fold_$FOLD output.log_dir=$OUT/cv/fold_$FOLD/log output.auto_resume=true \
  "evaluation.test_sets=[\"temple\",\"lemon=$E/LEMON/cohorts/lemon_v1\",\"tdbrain=$E/TDBRAIN/cohorts/tdbrain_v1?trim_start_sec=0&trim_end_sec=0&eval_minutes=0&age_min=18\"]" \
  sagemaker.enabled=false sagemaker.resume_checkpoint_s3_uri= distributed.nproc_per_node=1 \
  clearml.enabled=true clearml.project_name=LaBraM/heedb_mil clearml.task_name=heedb_mil_${NAME}_fold${FOLD}_local \
  "clearml.tags=[\"heedb\",\"mil\",\"${NAME}\",\"window_features\",\"ablation\",\"local\"]" \
  "${CHANGE[@]}" "$@"
bash scripts/mil_runs/eval_p4_features.sh $OUT/cv/fold_$FOLD ${NAME}_f$FOLD
exit
}
