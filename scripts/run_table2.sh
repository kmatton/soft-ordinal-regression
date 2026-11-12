#!/bin/bash
# Training runs behind Table 2 (and Tables 3-4, Figures 3-5 and 7-9) of the paper:
# 9 methods x 5 test folds x 3 seeds = 135 runs of 1000 epochs each (several GPU-hours per run on a 12 GB GPU).
#
# Environment variables:
#   PVH_DATA_DIR   directory with the image folders Normal/ Mild/ Moderate/ Severe/   (required)
#   LAUNCHER       basic (default: runs sequentially on this machine) or ray_cluster (hydra-ray-launcher)
#   SEEDS, EPOCHS, WANDB_PROJECT, WANDB_MODE   (defaults: 0,1,2 / 1000 / soft-ordinal-regression / online)
#
# Run names follow the original experiments (mc-hard = CE, mc-soft = CE-Soft, ordinal-hard = OR-CNN,
# ordinal-soft = OR-Soft, ordinal-coral-* = CORAL(-Soft), ordinal-hard-corn-gn = CORN, sord-* = SORD-AE/SE).
set -e
cd "$(dirname "$0")/.."
FOLDS='test_set_list.json,test_set_list_fold_1.json,test_set_list_fold_2.json,test_set_list_fold_3.json,test_set_list_fold_4.json'
COMMON="-m hydra/launcher=${LAUNCHER:-basic} seed=${SEEDS:-0,1,2} dataset.test_id_file=$FOLDS experiment.do_test=true experiment.max_epochs=${EPOCHS:-1000} wandb_project=${WANDB_PROJECT:-soft-ordinal-regression} wandb_mode=${WANDB_MODE:-online}"
PY="python src/run_experiment.py"

# multi-class baselines
$PY -cn default_config experiment.name=mc-hard dataset.soft_labels=false $COMMON
$PY -cn default_config experiment.name=mc-soft dataset.soft_labels=true $COMMON
$PY -cn default_config experiment.name=sord-absolute dataset.sord_labels=true dataset.sord_dist_metric=absolute $COMMON
$PY -cn default_config experiment.name=sord-squared dataset.sord_labels=true dataset.sord_dist_metric=squared $COMMON

# ordinal regression: OR-CNN, OR-Soft (proposed), CORAL, CORAL-Soft
$PY -cn default_config_ordinal experiment.name=ordinal-hard dataset.soft_labels=false $COMMON
$PY -cn default_config_ordinal experiment.name=ordinal-soft dataset.soft_labels=true $COMMON
$PY -cn default_config_ordinal experiment.name=ordinal-coral-hard dataset.soft_labels=false model.coral=true $COMMON
$PY -cn default_config_ordinal experiment.name=ordinal-coral-soft dataset.soft_labels=true model.coral=true $COMMON

# CORN (global normalisation of the task losses, "gn")
$PY -cn default_config_ordinal_CORN experiment.name=ordinal-hard-corn-gn dataset.soft_labels=false loss.criterion.normalize_per_task=false $COMMON
