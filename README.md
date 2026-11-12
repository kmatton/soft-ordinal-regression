# Classifying Phonotrauma Severity from Vocal Fold Images with Soft Ordinal Regression
Official implementation of [Classifying Phonotrauma Severity from Vocal Fold Images with Soft Ordinal Regression](https://arxiv.org/abs/2511.09702), accepted at ML4H 2025.

Katie Matton, Purvaja Balaji, Hamzeh Ghasemzadeh, Jameson C. Cooper, Daryush D. Mehta, Jarrad H. Van Stan, Robert E. Hillman, Rosalind Picard, John Guttag, S. Mazdak Abulnaga

## Overview

To run the code, you will first need to install the dependencies in the ``requirements.txt`` file. We used Python 3.12 and PyTorch 2.2.1 with CUDA 12.1.

The task is to predict the severity of phonotrauma (Normal, Mild, Moderate, or Severe) from a single image of the vocal folds. Each image was rated by several clinicians, and there is notable diagreement between them. To handle these challenges, we propose OR-Soft, a method for ordinal regression using soft labels that reflect annotator rating distributions.

The code has two parts: (1) training and evaluating models and (2) computing the results in the paper from a set of trained models.

### Training

``src/run_experiment.py`` trains a single model (one method, one test fold, one random seed) and evaluates it on the validation and test sets. It uses [Hydra](https://hydra.cc) for configuration; the configuration files are in ``src/conf``. The method is set by the configuration file and command line overrides.

**Our method (OR-Soft):**

```
python src/run_experiment.py -cn default_config_ordinal dataset.soft_labels=true
```

OR-Soft is the OR-CNN ordinal regression loss with soft targets: the target for sub-task k is the fraction of clinicians who rated the image as more severe than class k. It is implemented in ``OrdinalCrossEntropyLoss`` in ``src/loss.py`` (``soft=True``).

**Baselines:**

| Baseline | Command |
|---|---|
| CE | ``python src/run_experiment.py -cn default_config dataset.soft_labels=false`` |
| CE-Soft | ``python src/run_experiment.py -cn default_config dataset.soft_labels=true`` |
| SORD-AE | ``python src/run_experiment.py -cn default_config dataset.sord_labels=true dataset.sord_dist_metric=absolute`` |
| SORD-SE | ``python src/run_experiment.py -cn default_config dataset.sord_labels=true dataset.sord_dist_metric=squared`` |
| OR-CNN | ``python src/run_experiment.py -cn default_config_ordinal dataset.soft_labels=false`` |
| CORAL | ``python src/run_experiment.py -cn default_config_ordinal dataset.soft_labels=false model.coral=true`` |
| CORAL-Soft | ``python src/run_experiment.py -cn default_config_ordinal dataset.soft_labels=true model.coral=true`` |
| CORN | ``python src/run_experiment.py -cn default_config_ordinal_CORN dataset.soft_labels=false loss.criterion.normalize_per_task=false`` |

The test fold is set with ``dataset.test_id_file=<file>`` (see [Data](#data)) and the random seed with ``seed=<int>``. Add ``experiment.do_test=true`` to evaluate on the test fold. Each run trains an ImageNet-pretrained ResNet-50 for 1000 epochs and keeps the model from the epoch with the lowest validation MAE (UW).

Each run writes its configuration, train/validation/test split (``splits.json``), checkpoints, predictions (``predictions/*.csv``), and metrics (``summary.json``) to the Hydra run directory (``outputs/<date>/<time>`` by default). Metrics are also logged to [Weights & Biases](https://wandb.ai); set ``wandb_mode=disabled`` to turn this off.

To run all of the experiments in the paper (9 methods x 5 test folds x 3 seeds), use ``scripts/run_table2.sh``. To check that everything is installed correctly, use ``scripts/smoke_test.sh``, which runs a short training run.

### Computing the results in the paper

``analysis/paper_results.py`` computes the tables, significance tests, and figures in the paper from the run directories of the trained models:

```
python analysis/paper_results.py --run-dirs outputs/*/*/
```

For each method and test fold, it averages the raw outputs of the three seeds, computes the evaluation metrics on the ensemble predictions, and reports the mean and standard deviation across the five test folds. It writes the tables (Tables 2-4), the paired t-tests (Appendix C), and the figures (Figures 3-5 and 7-9) to the ``results`` directory.

### Data

The vocal fold images are available under a data use agreement (email kmatton@mit.edu). The ``data`` directory describes the expected format of the images, the label file, and the test fold files.

### Code structure

* ``src/dataset.py``: loads the images and constructs the hard, soft, SORD, and ordinal labels from the clinician ratings.
* ``src/loss.py``: the loss functions. ``OrdinalCrossEntropyLoss`` implements our method, OR-Soft, as well as the ordinal regression baselines OR-CNN, CORAL, CORAL-Soft, and CORN; ``MyCrossEntropyLoss`` implements the CE, CE-Soft, and SORD baselines.
* ``src/models.py``, ``src/layers.py``: ResNet encoder with a linear output layer or a CORAL output layer (``CoralLayer`` is from [coral_pytorch](https://github.com/Raschka-research-group/coral-pytorch)).
* ``src/process_data.py``, ``src/custom_transforms.py``: image preprocessing (Appendix B.1) and data augmentation (Appendix B.2).
* ``src/eval_metrics.py``: metrics computed during training and model selection.
* ``src/eval_metrics2.py``: metrics used in the tables (ECE, AURC, Brier score, etc.), computed on the ensemble predictions.

## Citation

```
@inproceedings{matton2025phonotrauma,
  title     = {Classifying Phonotrauma Severity from Vocal Fold Images with Soft Ordinal Regression},
  author    = {Matton, Katie and Balaji, Purvaja and Ghasemzadeh, Hamzeh and Cooper, Jameson C. and Mehta, Daryush D. and Van Stan, Jarrad H. and Hillman, Robert E. and Picard, Rosalind and Guttag, John and Abulnaga, S. Mazdak},
  booktitle = {Proceedings of the 5th Machine Learning for Health Symposium (ML4H)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {297},
  year      = {2025}
}
```
