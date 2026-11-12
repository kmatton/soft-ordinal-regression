#!/bin/bash
# Quick end-to-end check of the paper code: one fold, one seed, a few epochs, no wandb. Takes a few minutes on a GPU.
# Outputs go to outputs/<date>/<time>/ (hydra run dir): predictions/*.csv, summary.json, splits.json, saved_models/.
set -e
cd "$(dirname "$0")/.."
python src/run_experiment.py -cn default_config_ordinal experiment.name=smoke-ordinal-soft dataset.soft_labels=true \
    seed=0 experiment.max_epochs=${EPOCHS:-3} experiment.do_test=true wandb_mode=disabled dataset.num_workers=${NUM_WORKERS:-4} \
    experiment.model_select_metrics='[MAE_soft]' "$@"
